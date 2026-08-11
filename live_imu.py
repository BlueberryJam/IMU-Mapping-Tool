"""
live_imu.py - read and decode the ReXgen live-data stream over USB.

TRANSPORT (from Influx's own ReXgenAPIDemo; the path proven 5/5 in
02_Examples/02_live-data-streaming -- do not "improve" these signatures)

    DPUSBStartLiveData(1)        start streaming, channel 1
    DPUSBGetLiveData(0, buf)     read on channel 0 into a host buffer.
                                 The vendor demo used 512 bytes; dense
                                 configs (CAN + IMU, higher SamplingRate)
                                 can emit larger payloads, so this module
                                 uses a 4096-byte buffer.
                                 RETURN 0 == DATA PRESENT, >0 == no data.
                                 This is inverted from a normal status code.
    DPUSBStopLiveData(0)         stop

RECORD LAYOUT (corrected 2026-07-21 against a live device)
    buf[0:2]  little-endian PAYLOAD BYTE COUNT (not a record count).
              The vendor demo -- and older docs in this repo -- called this a
              record count "capped at 21". It is not. A device streaming 10
              channels emits header 120 == 10 records x 12 bytes; treating it
              as a record count and rejecting values over 21 discards nearly
              every buffer.
    records begin at offset 2; for each record at p:
        uid       = buf[p]   | buf[p+1] << 8
        dlc       = buf[p+3]
        timestamp = buf[p+4:p+8] little-endian / 100000  -> seconds
        payload   = buf[p+8 : p+8+dlc]
        advance     p += 8 + dlc
    Payloads are little-endian float32 ALREADY IN PHYSICAL UNITS
    (g, deg/s, deg) -- no scaling required.

CHANNEL UIDs ARE CONFIG-DEFINED, NOT FIXED. The IMU_GPS config uses accel
17/18/19; imu_config.xml uses 13/14/15 -- and 17 means AccelX in one and GyroY
in the other. Prefer decode_imu_channels() from the pulled RXC (same source
ReXdesk uses). resolve_axes() falls back to magnitude inference only when the
RXC has no ACCELEROMETER producers.

REQUIREMENT: the ACTIVE CONFIG must route IMU channels to USB via USB_MESSAGE
blocks. A config without them streams nothing -- that is a configuration
problem, not a code problem, and is the most common cause of "link up but zero
frames".
"""

from __future__ import annotations

import ctypes
import logging
import math
import struct
import time
from ctypes import c_ubyte, c_void_p
from dataclasses import dataclass, field

from imu_rxc import ImuChannels

U8 = c_ubyte
# Vendor demo used 512. Dense EDR configs (CAN catch-all + IMU) and higher
# SamplingRate pack more records per GetLiveData; undersizing this buffer
# overruns the ctypes array and wedges the DLL session ("ReXgen will not
# connect"). Header byte_count is still a u16, so 4 KiB is a safe host side.
BUF_SIZE = 4096
# Cap how many GetLiveData calls one poll() drains so a saturated FIFO cannot
# stall the worker forever.
DRAIN_MAX = 32

log = logging.getLogger("rexgen.live_imu")

# Best-known mappings, tried before falling back to inference.
KNOWN_MAPS = (
    {"name": "IMU_GPS", "accel": (17, 18, 19), "gyro": (20, 21, 22),
     "angles": (101, 102, 103)},
    {"name": "imu_config", "accel": (13, 14, 15), "gyro": (16, 17, 18),
     "angles": None},
)


@dataclass
class Sample:
    uid: int
    value: float
    timestamp: float


@dataclass(frozen=True)
class DecodeResult:
    """One GetLiveData buffer after decode."""
    samples: list[Sample]
    byte_count: int = 0
    truncated: bool = False


@dataclass
class ChannelStats:
    uid: int
    last: float = 0.0
    count: int = 0
    minimum: float = float("inf")
    maximum: float = float("-inf")
    recent: list[float] = field(default_factory=list)

    def push(self, value: float) -> None:
        self.last = value
        self.count += 1
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)
        self.recent.append(value)
        if len(self.recent) > 200:
            del self.recent[:-200]

    @property
    def mean(self) -> float:
        return sum(self.recent) / len(self.recent) if self.recent else 0.0


def decode_buffer(raw: bytes) -> DecodeResult:
    """Decode one live USB buffer into samples.

    HEADER SEMANTICS -- CORRECTED 2026-07-21 against a live device.
    The vendor demo (and this repo's own docs) describe buf[0:2] as a RECORD
    count "capped at 21". It is not: it is the PAYLOAD BYTE COUNT.

    Observed: a device streaming 10 channels emits header 120 == 10 records x
    12 bytes; another buffer read 216 == 18 records. Decoding it as a record
    count and rejecting anything over 21 discards nearly every buffer -- which
    cost ~99% of the sample rate before this was found.

    Each record is 8 header bytes + dlc payload bytes (12 total for a 4-byte
    float channel).

    If the header claims more bytes than fit in `raw`, decode what is present
    and set truncated=True so the caller can log buffer pressure.
    """
    if len(raw) < 2:
        return DecodeResult([])
    byte_count = raw[0] | (raw[1] << 8)
    if byte_count == 0:
        return DecodeResult([], byte_count=0)
    truncated = (2 + byte_count) > len(raw)
    # Never walk past the buffer, whatever the header claims.
    end = min(2 + byte_count, len(raw))

    samples, pos = [], 2
    while pos + 8 <= end:
        uid = raw[pos] | (raw[pos + 1] << 8)
        dlc = raw[pos + 3]
        ticks = int.from_bytes(raw[pos + 4:pos + 8], "little")
        payload = raw[pos + 8:pos + 8 + dlc]
        if dlc >= 4 and len(payload) >= 4:
            value = struct.unpack_from("<f", payload)[0]
            # Reject NaN/inf so one torn frame cannot poison the display.
            if value == value and abs(value) < 1e9:
                samples.append(Sample(uid, value, ticks / 100000.0))
        pos += 8 + dlc
    return DecodeResult(samples, byte_count=byte_count, truncated=truncated)


def resolve_axes(stats: dict[int, ChannelStats],
                 rxc: ImuChannels | None = None) -> dict | None:
    """Work out which UIDs carry accel X/Y/Z.

    Prefer the active RXC's ACCELEROMETER producers (ReXdesk's source of truth).
    Fall back to known config maps, then magnitude inference at rest.
    """
    if rxc is not None and rxc.accel is not None:
        ax, ay, az = rxc.accel
        magnitude = None
        if all(u in stats for u in rxc.accel):
            magnitude = math_magnitude(*(stats[u].mean for u in rxc.accel))
        angles = None
        if rxc.has_attitude:
            angles = (rxc.pitch, rxc.roll, rxc.yaw)
        return {
            "source": "RXC ACCELEROMETER blocks",
            "accel": rxc.accel,
            "gyro": rxc.gyro,
            "angles": angles,
            "magnitude": magnitude,
            "uncertain": False,
            "from_rxc": True,
        }

    seen = set(stats)

    # Known maps are a CONVENIENCE, never an override.
    #
    # They used to be returned on the first hit with a 0.5..1.6 magnitude gate,
    # which is far too loose to mean anything: on a ReXgen AIR the IMU_GPS map
    # (accel 17/18/19) picked up IMPACT plus two gyro channels, scored 1.199,
    # passed, and was reported as the accelerometer -- while the real triple sat
    # at 14/15/16 reading a textbook 0, 0, 1 g on a table.
    #
    # A stationary accelerometer reads 1 g to within a per cent or so, so the
    # gate is now tight, and every candidate (known and inferred) competes on
    # how close it lands to 1.0 rather than on being checked first.
    candidates = []
    for candidate in KNOWN_MAPS:
        if set(candidate["accel"]).issubset(seen):
            ax, ay, az = candidate["accel"]
            magnitude = math_magnitude(stats[ax].mean, stats[ay].mean,
                                       stats[az].mean)
            if abs(magnitude - 1.0) <= 0.08:
                candidates.append((abs(magnitude - 1.0), {
                    "source": f"known map ({candidate['name']})",
                    "accel": candidate["accel"],
                    "gyro": candidate.get("gyro"),
                    "angles": candidate.get("angles"),
                    "magnitude": magnitude}))

    # Inference: search triples for one whose magnitude is ~1 g at rest.
    #
    # Magnitude alone is not enough. A channel stuck at exactly 0.0 (routed but
    # never written) pairs with a single 1 g channel to give a near-perfect
    # 1.000 -- scoring BETTER than the genuine triple, whose small off-axis
    # components push it to ~1.012. Observed on a real device: (9,10,17) beat
    # the correct (8,9,10) that way. So dead channels are excluded outright and
    # contiguous UID runs are preferred, since X/Y/Z are consecutive in every
    # config seen so far.
    def is_dead(stat: ChannelStats) -> bool:
        return all(v == 0.0 for v in stat.recent)

    plausible = sorted(
        uid for uid, stat in stats.items()
        if stat.count >= 3 and abs(stat.mean) <= 16.0 and not is_dead(stat))

    best = None
    for i in range(len(plausible)):
        for j in range(i + 1, len(plausible)):
            for k in range(j + 1, len(plausible)):
                trio = (plausible[i], plausible[j], plausible[k])
                magnitude = math_magnitude(*(stats[u].mean for u in trio))
                error = abs(magnitude - 1.0)
                if error >= 0.25:
                    continue
                contiguous = (trio[1] == trio[0] + 1 and trio[2] == trio[1] + 1)

                # IMPACT (the magnitude channel) must sit IMMEDIATELY AFTER the
                # triple -- 8,9,10 -> 11 on the ReXgen 2, 14,15,16 -> 17 on the
                # AIR.
                #
                # This breaks a nasty ambiguity: resting near one axis makes
                # "the other two components plus IMPACT" another ~1 g
                # contiguous triple, and it can score BETTER than the real one.
                # On the AIR stood on end, (Y, Z, IMPACT) = (15,16,17) beat the
                # correct (14,15,16) and drove the mesh from a bogus attitude.
                #
                # Merely looking for SOME channel equal to the magnitude does
                # not discriminate, because on that axis Accel X itself is
                # approximately |a| -- so the false triple finds a companion
                # too. The position is what separates them.
                follower = trio[2] + 1
                has_impact = (
                    contiguous and follower in stats
                    and abs(stats[follower].mean - magnitude) < 0.01)

                score = (0 if has_impact else 1,
                         0 if contiguous else 1,
                         error)
                if best is None or score < best[0]:
                    best = (score, trio, magnitude, contiguous)

    if best:
        _, trio, magnitude, contiguous = best
        how = "contiguous UIDs, " if contiguous else "non-contiguous, "
        # Contiguous triples are ranked ahead of a known map at equal error, so
        # a real measurement beats a stale table.
        candidates.append((abs(magnitude - 1.0) - (0.01 if contiguous else 0.0),
                           {"source": f"inferred ({how}~1 g at rest)",
                            "accel": trio, "gyro": None, "angles": None,
                            "magnitude": magnitude,
                            "uncertain": not contiguous}))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]
    return None


def math_magnitude(x: float, y: float, z: float) -> float:
    return (x * x + y * y + z * z) ** 0.5


def name_channels(stats: dict[int, ChannelStats],
                  accel: tuple[int, int, int] | None,
                  attitude: dict | None,
                  rxc: ImuChannels | None = None) -> dict[int, str]:
    """Human names for the live channels, matching ReXdesk's own labels.

    Prefer labels from the pulled RXC producer blocks. Otherwise names are
    inferred from each channel's role -- UIDs are config-defined, so uid 17 is
    AccelX in one config and Orientation YAW in another.
    """
    names: dict[int, str] = {}
    if rxc is not None and rxc.names:
        names.update(rxc.names)

    if accel:
        for uid, axis in zip(accel, "XYZ"):
            names.setdefault(uid, f"Accel {axis}")

        # Structural layout, verified on both products (see resolve_attitude):
        #   a..a+2 accel, a+3 IMPACT, a+4..a+6 gyro, a+7..a+9 attitude.
        base = accel[0]
        block = {base + 3: "Accel IMPACT",
                 base + 4: "Gyro X", base + 5: "Gyro Y", base + 6: "Gyro Z",
                 base + 7: "Orient PITCH", base + 8: "Orient ROLL",
                 base + 9: "Orient YAW"}
        if all(uid in stats for uid in block):
            for uid, label in block.items():
                names.setdefault(uid, label)
            return {uid: names.get(uid, f"uid {uid}") for uid in stats}

    if attitude:
        for key, label in (("pitch", "Orient PITCH"), ("roll", "Orient ROLL"),
                           ("yaw", "Orient YAW")):
            uid = attitude.get(key)
            if uid is not None:
                names.setdefault(uid, label)

    # IMPACT is the magnitude of the accel triple -- identify it by value
    # rather than position, since it is the one channel that must equal |a|.
    if accel and all(u in stats for u in accel):
        magnitude = math_magnitude(*(stats[u].mean for u in accel))
        for uid, stat in stats.items():
            if uid in names:
                continue
            if abs(stat.mean - magnitude) < 0.05 and magnitude > 0.2:
                names[uid] = "Accel IMPACT"
                break

    # YAW FIRST, and by VALUE not position.
    #
    # Yaw is not reliably adjacent to roll: a ReXdesk capture shows the order
    # Accel, IMPACT, YAW, Gyro, PITCH, ROLL, with yaw sitting BEFORE the gyros.
    # Claiming the gyros first then calling the leftover "yaw" gets that layout
    # wrong -- the first run of three consecutive unnamed UIDs swallows yaw and
    # two real gyro channels.
    #
    # Without a heading source yaw is pinned at exactly 0.0 while the gyros
    # always carry noise, so a dead-zero channel identifies it. Once a
    # magnetometer is fitted that stops working, and the elimination pass at
    # the bottom takes over.
    def is_dead(stat: ChannelStats) -> bool:
        return bool(stat.recent) and all(v == 0.0 for v in stat.recent)

    dead = [u for u in sorted(stats)
            if u not in names and is_dead(stats[u])]
    if len(dead) == 1:
        names[dead[0]] = "Orient YAW"

    # Gyro: the first run of three consecutive still-unnamed UIDs.
    unnamed = sorted(u for u in stats if u not in names)
    for start in range(len(unnamed) - 2):
        trio = unnamed[start:start + 3]
        if trio[1] == trio[0] + 1 and trio[2] == trio[1] + 1:
            for uid, axis in zip(trio, "XYZ"):
                names.setdefault(uid, f"Gyro {axis}")
            break

    # Anything still unclaimed, and alone, must be yaw.
    if "Orient YAW" not in names.values():
        leftover = [u for u in sorted(stats) if u not in names]
        if len(leftover) == 1:
            names[leftover[0]] = "Orient YAW"

    for uid in stats:
        names.setdefault(uid, f"uid {uid}")
    return names


def yaw_uid_from_names(names: dict[int, str]) -> int | None:
    """The UID that name_channels concluded is yaw, if any."""
    for uid, label in names.items():
        if label == "Orient YAW":
            return uid
    return None


def resolve_attitude(stats: dict[int, ChannelStats],
                     accel: tuple[int, int, int] | None,
                     rxc: ImuChannels | None = None) -> dict | None:
    """Find the device's own Pitch/Roll/Yaw channels.

    Prefer ORIENTATION blocks from the pulled RXC. Otherwise use the structural
    layout counting from the accel triple, then value-matching as a last resort.

    Verified layout on both products, counting from the accel triple:
        a..a+2 accel, a+3 IMPACT, a+4..a+6 gyro, a+7..a+9 pitch/roll/yaw
    AIR: 14,15,16 / 17 / 18,19,20 / 21,22,23
    ReXgen 2: 8,9,10 / 11 / 12,13,14 / 15,16,17
    """
    if rxc is not None and rxc.has_attitude:
        pitch_uid, roll_uid, yaw_uid = rxc.pitch, rxc.roll, rxc.yaw
        pitch_error = roll_error = 0.0
        if accel and all(u in stats for u in accel):
            ax, ay, az = (stats[u].mean for u in accel)
            want_pitch = math.degrees(
                math.atan2(ax, math.sqrt(ay * ay + az * az)))
            want_roll = math.degrees(math.atan2(ay, az))
            if pitch_uid in stats:
                pitch_error = abs(stats[pitch_uid].mean - want_pitch)
            if roll_uid in stats:
                roll_error = abs(stats[roll_uid].mean - want_roll)
        return {
            "pitch": pitch_uid, "roll": roll_uid, "yaw": yaw_uid,
            "pitch_error": pitch_error, "roll_error": roll_error,
            "source": "RXC ORIENTATION blocks",
            "confirmed": True,
            "structural": True,
            "from_rxc": True,
        }

    if not accel or not all(u in stats for u in accel):
        return None
    ax, ay, az = (stats[u].mean for u in accel)
    pitch = math.degrees(math.atan2(ax, math.sqrt(ay * ay + az * az)))
    roll = math.degrees(math.atan2(ay, az))

    base = accel[0]
    structural = (base + 7, base + 8, base + 9)
    if all(uid in stats for uid in structural):
        pitch_uid, roll_uid, yaw_uid = structural
        pitch_error = abs(stats[pitch_uid].mean - pitch)
        roll_error = abs(stats[roll_uid].mean - roll)
        tilted = max(abs(pitch), abs(roll)) > 10.0
        confirmed = tilted and pitch_error < 5.0 and roll_error < 15.0
        return {
            "pitch": pitch_uid, "roll": roll_uid, "yaw": yaw_uid,
            "pitch_error": pitch_error, "roll_error": roll_error,
            "source": ("structural (accel+7/8/9)" if confirmed
                       else "structural (accel+7/8/9), unconfirmed"),
            "confirmed": confirmed,
            "structural": True,
        }

    # Fallback only when the structural block is absent from the stream.
    # Pitch is well conditioned; roll widens near vertical (atan2 of noise).
    pitch_tolerance = max(1.0, 0.02 * abs(pitch))
    conditioning = max(math.cos(math.radians(pitch)), 0.05)
    roll_tolerance = min(max(1.0, 0.02 * abs(roll)) / conditioning, 20.0)

    # Never pick IMPACT or the gyro triple -- those live at a+3..a+6.
    forbidden = set(range(base + 3, base + 7)) | set(accel)

    best = None
    for uid in sorted(stats):
        nxt = uid + 1
        if uid in forbidden or nxt in forbidden or nxt not in stats:
            continue
        pitch_error = abs(stats[uid].mean - pitch)
        roll_error = abs(stats[nxt].mean - roll)
        if pitch_error > pitch_tolerance or roll_error > roll_tolerance:
            continue
        score = pitch_error + roll_error
        if best is None or score < best[0]:
            best = (score, uid, nxt, pitch_error, roll_error)

    if best is None:
        return None
    _score, pitch_uid, roll_uid, pitch_error, roll_error = best

    return {
        "pitch": pitch_uid,
        "roll": roll_uid,
        "yaw": None,
        "pitch_error": pitch_error,
        "roll_error": roll_error,
        "source": "adjacent pair matched against gravity-derived angles",
        "structural": False,
        "confirmed": True,
    }


class LiveSession:
    """Start/poll/stop a live-data session. Use as a context manager."""

    def __init__(self, dll: ctypes.CDLL):
        self.dll = dll
        self._bind()
        self.started = False
        self.start_rc = -1
        self.last_byte_count = 0
        self.last_drain_reads = 0
        self._buf = (U8 * BUF_SIZE)()
        self._last_trunc_log = 0.0
        self._last_pressure_log = 0.0

    def _bind(self) -> None:
        d = self.dll
        d.DPUSBStartLiveData.restype = U8
        d.DPUSBStartLiveData.argtypes = [U8]
        d.DPUSBStopLiveData.restype = U8
        d.DPUSBStopLiveData.argtypes = [U8]
        d.DPUSBGetLiveData.restype = U8
        d.DPUSBGetLiveData.argtypes = [U8, c_void_p]

    def start(self, settle: float = 0.35, passes: int = 1) -> None:
        """Start streaming.

        PRE-CLEAN IS ESSENTIAL. A previous session that was not torn down
        cleanly leaves the device in a state where DPUSBStartLiveData returns
        rc=0 but no frames ever arrive -- producing an alternating
        data / no-data pattern across consecutive runs. Stopping both
        channels and settling before StartLiveData fixes that.

        Default is a single quick clean (ReXdesk-like). Pass passes=2 and a
        longer settle when recovering from a wedged session.
        """
        for _pass in range(max(1, passes)):
            for channel in (0, 1):
                try:
                    self.dll.DPUSBStopLiveData(channel)
                except OSError:
                    pass
            time.sleep(settle / max(1, passes))

        rc = int(self.dll.DPUSBStartLiveData(1))
        # rc is not a reliable success code here; the real test is whether
        # frames arrive. Record it but do not abort on non-zero.
        self.start_rc = rc
        self.started = True
        log.info("DPUSBStartLiveData rc=%s (buf=%d)", rc, BUF_SIZE)
        # Tiny pause so the first GetLiveData is not empty solely because the
        # device has not primed the buffer yet. Keep this short -- the viewer
        # polls in a loop anyway.
        time.sleep(0.05)

    def _warn_truncated(self, byte_count: int) -> None:
        now = time.monotonic()
        if now - self._last_trunc_log < 2.0:
            return
        self._last_trunc_log = now
        log.warning(
            "live USB buffer truncated: header claims %d payload bytes, "
            "host buffer holds %d (BUF_SIZE=%d)",
            byte_count, BUF_SIZE - 2, BUF_SIZE)

    def _warn_drain_pressure(self) -> None:
        now = time.monotonic()
        if now - self._last_pressure_log < 2.0:
            return
        self._last_pressure_log = now
        log.warning(
            "live USB FIFO still full after %d GetLiveData drains "
            "(last byte_count=%d)",
            DRAIN_MAX, self.last_byte_count)

    def poll(self) -> list[Sample]:
        """Drain up to DRAIN_MAX pending reads. Returns [] when none waiting."""
        if not self.started:
            return []
        samples: list[Sample] = []
        truncated_any = False
        max_byte_count = 0
        reads = 0
        for _ in range(DRAIN_MAX):
            ctypes.memset(self._buf, 0, BUF_SIZE)
            rc = int(self.dll.DPUSBGetLiveData(0, ctypes.byref(self._buf)))
            if rc != 0:          # NOTE: 0 means data present. Inverted.
                break
            reads += 1
            result = decode_buffer(bytes(self._buf))
            samples.extend(result.samples)
            if result.byte_count > max_byte_count:
                max_byte_count = result.byte_count
            if result.truncated:
                truncated_any = True
        else:
            # Hit the drain cap while the FIFO still had data.
            self._warn_drain_pressure()

        self.last_byte_count = max_byte_count
        self.last_drain_reads = reads
        if truncated_any:
            self._warn_truncated(max_byte_count)
        return samples

    def stop(self) -> None:
        """Stop both channels -- starting uses 1, reading uses 0."""
        if self.started:
            try:
                for channel in (0, 1):
                    self.dll.DPUSBStopLiveData(channel)
            finally:
                self.started = False

    def __enter__(self) -> "LiveSession":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def main() -> int:
    """CLI: stream for a few seconds and report which channels arrived."""
    import argparse
    import sys
    sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    from device_ident import find_dll

    ap = argparse.ArgumentParser(description="Probe the live IMU stream")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--dll", default=None)
    args = ap.parse_args()

    if struct.calcsize("P") * 8 != 32:
        print("BLOCKED: needs 32-bit Python (py -3-32).")
        return 2
    dll_path = args.dll or find_dll()
    if not dll_path:
        print("BLOCKED: RGUSBdrv.dll not found.")
        return 2

    dll = ctypes.CDLL(dll_path)
    dll.DeviceIsReady.restype = U8
    dll.DeviceIsReady.argtypes = []
    if int(dll.DeviceIsReady()) <= 0:
        print("BLOCKED: no device ready (is ReXdesk closed?).")
        return 2

    print(f"Streaming for {args.seconds:.0f}s ...")
    stats: dict[int, ChannelStats] = {}
    frames = 0
    with LiveSession(dll) as session:
        print(f"  DPUSBStartLiveData rc = {session.start_rc}")
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            for sample in session.poll():
                stats.setdefault(sample.uid, ChannelStats(sample.uid)).push(
                    sample.value)
                frames += 1
            time.sleep(0.002)

    print(f"\n  samples decoded : {frames}")
    if not stats:
        print("\n  NO DATA.")
        print("  Almost always the active config: it must route IMU channels")
        print("  to USB via USB_MESSAGE blocks. A config without them streams")
        print("  nothing. Push the IMU example config and retry.")
        return 1

    print(f"  channels seen   : {len(stats)}\n")
    print(f"  {'UID':>5}  {'n':>6}  {'last':>10}  {'mean':>10}  {'min':>10}  {'max':>10}")
    for uid in sorted(stats):
        s = stats[uid]
        print(f"  {uid:>5}  {s.count:>6}  {s.last:>10.4f}  {s.mean:>10.4f}  "
              f"{s.minimum:>10.4f}  {s.maximum:>10.4f}")

    mapping = resolve_axes(stats)
    print()
    if mapping:
        print(f"  ACCEL MAPPING : {mapping['accel']}  ({mapping['source']})")
        print(f"  rest magnitude: {mapping['magnitude']:.3f} g  (expect ~1.0)")
    else:
        print("  ACCEL MAPPING : could not resolve automatically.")
        print("  Pick the three channels reading ~1 g total by hand in the viewer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
