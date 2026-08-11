"""
imu_rxc.py - locate and patch IMU mapping inside a ReXgen .rxc binary.

The logger pulls/pushes binary RXC, not XML. IMU faces and coordination frame
offsets are proven (block type 44). Manual offset / gyro-bias fields pack into
the bytes between the faces and the frame (see IMU_LAYOUT).

Only the Configuration GUID and the IMU_CONFIGURATION block are modified;
checksums are recalculated; any stray byte change is rejected.

Configs that already stream IMU producers but lack an IMU_CONFIGURATION
block (common on EDR XMLs) get a default block appended via
ensure_imu_mapping_block() so face/frame remapping can be sent.
"""

from __future__ import annotations

import hashlib
import math
import struct
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable


BLOCK_IMU = 44
BLOCK_CONFIG = 1
BLOCK_ACCEL = 24
BLOCK_GYRO = 25
BLOCK_ORIENT = 43

# Proven against validator_core / ReXdesk Live Data (Campaign 01+): axis byte
# at block+9 is 0/1/2 = X/Y/Z; IMPACT is 3. Orientation angle at block+10 is
# 0/1/2 = PITCH/ROLL/YAW (matches ReXConfig.xsd Orientation_Angle order).
AXIS_CODES = {0: "X", 1: "Y", 2: "Z", 3: "IMPACT"}
ANGLE_CODES = {0: "pitch", 1: "roll", 2: "yaw"}
ACCEL_AXIS_OFF = 9
ORIENT_ANGLE_OFF = 10

FACE_CODES = {
    "DEFAULT": 0,
    "FRONT": 1,
    "BACK": 2,
    "TOP": 3,
    "BOTTOM": 4,
    "LEFT": 5,
    "RIGHT": 6,
}
FACE_NAMES = {v: k for k, v in FACE_CODES.items()}

FRAME_CODES = {"FLU": 0, "FRD": 1}
FRAME_NAMES = {v: k for k, v in FRAME_CODES.items()}

FACE_VECTORS = {
    "FRONT": (1.0, 0.0, 0.0),
    "BACK": (-1.0, 0.0, 0.0),
    "LEFT": (0.0, 1.0, 0.0),
    "RIGHT": (0.0, -1.0, 0.0),
    "TOP": (0.0, 0.0, 1.0),
    "BOTTOM": (0.0, 0.0, -1.0),
}

# Chip-native enclosure faces when IMUXPlusFace/IMUZPlusFace are DEFAULT
# (ReXgen 2 IMU: +X ribbed/connector end, +Y left, +Z sticker/top).
DEFAULT_X_FACE = "FRONT"
DEFAULT_Y_FACE = "LEFT"
DEFAULT_Z_FACE = "TOP"

# Absolute offsets within an IMU_CONFIGURATION block (type 44, v1, len >= 39).
# Faces at +9/+10 and frame at +37 are device-proven. The middle fields fit the
# remaining 26 bytes exactly as bool + 3 floats + bool + 3 floats.
IMU_OFF_PHYS = 8
IMU_OFF_XFACE = 9
IMU_OFF_ZFACE = 10
IMU_OFF_USE_OFFSET = 11
IMU_OFF_ROLL = 12
IMU_OFF_PITCH = 16
IMU_OFF_YAW = 20
IMU_OFF_USE_BIAS = 24
IMU_OFF_GYRO_X = 25
IMU_OFF_GYRO_Y = 29
IMU_OFF_GYRO_Z = 33
IMU_OFF_FRAME = 37
IMU_MIN_LENGTH = 39


@dataclass(frozen=True)
class RxcBlock:
    offset: int
    block_type: int
    version: int
    length: int
    uid: int


@dataclass(frozen=True)
class ImuMapping:
    uid: int
    x_plus_face: str
    z_plus_face: str
    frame: str
    use_manual_offset: bool = False
    roll_offset: float = 0.0
    pitch_offset: float = 0.0
    yaw_offset: float = 0.0
    use_manual_gyro_bias: bool = False
    gyro_x_bias: float = 0.0
    gyro_y_bias: float = 0.0
    gyro_z_bias: float = 0.0

    def faces_frame(self) -> tuple[str, str, str]:
        return (self.x_plus_face, self.z_plus_face, self.frame)

    def summary(self) -> str:
        return f"{self.x_plus_face}/{self.z_plus_face}/{self.frame}"


@dataclass(frozen=True)
class ImuChannels:
    """Producer UIDs decoded from ACCELEROMETER / GYRO / ORIENTATION blocks.

    This is how ReXdesk names live channels: the stream carries only UIDs; the
    active RXC says which UID is Accel X vs Orient PITCH. UIDs change per
    config; the block types and axis/angle fields do not.
    """
    accel: tuple[int, int, int] | None = None
    gyro: tuple[int, int, int] | None = None
    impact: int | None = None
    pitch: int | None = None
    roll: int | None = None
    yaw: int | None = None
    # uid -> display label ("Accel X", "Orient PITCH", ...)
    names: dict[int, str] = field(default_factory=dict)

    @property
    def has_accel(self) -> bool:
        return self.accel is not None

    @property
    def has_attitude(self) -> bool:
        return self.pitch is not None and self.roll is not None

    def summary(self) -> str:
        parts = []
        if self.accel:
            parts.append(f"accel={self.accel[0]}/{self.accel[1]}/{self.accel[2]}")
        if self.gyro:
            parts.append(f"gyro={self.gyro[0]}/{self.gyro[1]}/{self.gyro[2]}")
        if self.has_attitude:
            parts.append(f"pry={self.pitch}/{self.roll}/{self.yaw}")
        return " ".join(parts) if parts else "no IMU producers"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def walk_rxc(data: bytes) -> list[RxcBlock]:
    blocks: list[RxcBlock] = []
    pos = 0
    while pos + 8 <= len(data):
        block_type, version, length, uid = struct.unpack_from("<HHHH", data, pos)
        if length < 9 or pos + length > len(data):
            raise ValueError(f"invalid RXC block at offset {pos}: length={length}")
        blocks.append(RxcBlock(pos, block_type, version, length, uid))
        pos += length
    if pos != len(data):
        raise ValueError(f"RXC contains {len(data) - pos} trailing byte(s)")
    if not blocks or blocks[0].block_type != BLOCK_CONFIG:
        raise ValueError("RXC does not start with a Configuration block")
    return blocks


def checksum_ok(data: bytes, block: RxcBlock) -> bool:
    end = block.offset + block.length
    return (sum(data[block.offset:end - 1]) & 0xFF) == data[end - 1]


def _fix_checksum(data: bytearray, block: RxcBlock) -> None:
    end = block.offset + block.length
    data[end - 1] = sum(data[block.offset:end - 1]) & 0xFF


def find_imu_block(blocks: list[RxcBlock]) -> RxcBlock | None:
    return next((b for b in blocks if b.block_type == BLOCK_IMU), None)


def _next_free_uid(blocks: list[RxcBlock]) -> int:
    """Pick a UID that does not collide with any existing RXC block."""
    used = {b.uid for b in blocks}
    candidate = (max(used) + 1) if used else 44
    while candidate in used or candidate == 0:
        candidate += 1
    return candidate


def build_imu_configuration_block(mapping: ImuMapping) -> bytes:
    """Serialize one v1 IMU_CONFIGURATION block (type 44, length 39)."""
    validate_mapping(mapping)
    imu = bytearray(IMU_MIN_LENGTH)
    struct.pack_into("<HHHH", imu, 0, BLOCK_IMU, 1, IMU_MIN_LENGTH, mapping.uid)
    imu[IMU_OFF_PHYS] = 0
    imu[IMU_OFF_XFACE] = FACE_CODES[mapping.x_plus_face]
    imu[IMU_OFF_ZFACE] = FACE_CODES[mapping.z_plus_face]
    _write_bool(imu, IMU_OFF_USE_OFFSET, mapping.use_manual_offset)
    _write_f32(imu, IMU_OFF_ROLL, mapping.roll_offset)
    _write_f32(imu, IMU_OFF_PITCH, mapping.pitch_offset)
    _write_f32(imu, IMU_OFF_YAW, mapping.yaw_offset)
    _write_bool(imu, IMU_OFF_USE_BIAS, mapping.use_manual_gyro_bias)
    _write_f32(imu, IMU_OFF_GYRO_X, mapping.gyro_x_bias)
    _write_f32(imu, IMU_OFF_GYRO_Y, mapping.gyro_y_bias)
    _write_f32(imu, IMU_OFF_GYRO_Z, mapping.gyro_z_bias)
    imu[IMU_OFF_FRAME] = FRAME_CODES[mapping.frame]
    imu[IMU_MIN_LENGTH - 1] = sum(imu[:IMU_MIN_LENGTH - 1]) & 0xFF
    return bytes(imu)


def ensure_imu_mapping_block(
        data: bytes,
        mapping: ImuMapping | None = None,
) -> tuple[bytes, ImuMapping, bool]:
    """Guarantee an IMU_CONFIGURATION block is present in the RXC.

    Returns ``(rxc_bytes, mapping, injected)``. If a usable block already
    exists, ``injected`` is False and the decoded mapping is returned.
    Otherwise a default (or caller-supplied) block is appended.
    """
    blocks = walk_rxc(data)
    existing = find_imu_block(blocks)
    if existing is not None:
        decoded = decode_imu_mapping(data, existing)
        if decoded is None:
            raise ValueError(
                f"IMU_CONFIGURATION block at offset {existing.offset} "
                "is present but unreadable")
        return data, decoded, False

    used = {b.uid for b in blocks}
    if mapping is None:
        mapping = ImuMapping(
            uid=_next_free_uid(blocks),
            x_plus_face="DEFAULT",
            z_plus_face="DEFAULT",
            frame="FLU",
        )
    elif mapping.uid in used:
        mapping = replace(mapping, uid=_next_free_uid(blocks))

    out = data + build_imu_configuration_block(mapping)
    # Validate the extended stream still walks cleanly.
    walk_rxc(out)
    decoded = decode_imu_mapping(out)
    if decoded is None:
        raise AssertionError("injected IMU_CONFIGURATION block failed to decode")
    return out, decoded, True


def _read_bool(data: bytes, off: int) -> bool:
    return data[off] != 0


def _read_f32(data: bytes, off: int) -> float:
    return struct.unpack_from("<f", data, off)[0]


def _write_bool(buf: bytearray, off: int, value: bool) -> None:
    buf[off] = 1 if value else 0


def _write_f32(buf: bytearray, off: int, value: float) -> None:
    struct.pack_into("<f", buf, off, float(value))


def decode_imu_mapping(data: bytes, block: RxcBlock | None = None) -> ImuMapping | None:
    """Decode IMU mapping from RXC bytes. Returns None if no usable block."""
    if block is None:
        try:
            blocks = walk_rxc(data)
        except ValueError:
            return None
        block = find_imu_block(blocks)
    if block is None or block.version != 1 or block.length < IMU_MIN_LENGTH:
        return None
    base = block.offset
    x_code = data[base + IMU_OFF_XFACE]
    z_code = data[base + IMU_OFF_ZFACE]
    fr_code = data[base + IMU_OFF_FRAME]
    return ImuMapping(
        uid=block.uid,
        x_plus_face=FACE_NAMES.get(x_code, "UNKNOWN"),
        z_plus_face=FACE_NAMES.get(z_code, "UNKNOWN"),
        frame=FRAME_NAMES.get(fr_code, "UNKNOWN"),
        use_manual_offset=_read_bool(data, base + IMU_OFF_USE_OFFSET),
        roll_offset=_read_f32(data, base + IMU_OFF_ROLL),
        pitch_offset=_read_f32(data, base + IMU_OFF_PITCH),
        yaw_offset=_read_f32(data, base + IMU_OFF_YAW),
        use_manual_gyro_bias=_read_bool(data, base + IMU_OFF_USE_BIAS),
        gyro_x_bias=_read_f32(data, base + IMU_OFF_GYRO_X),
        gyro_y_bias=_read_f32(data, base + IMU_OFF_GYRO_Y),
        gyro_z_bias=_read_f32(data, base + IMU_OFF_GYRO_Z),
    )


def decode_imu_channels(data: bytes,
                        blocks: list[RxcBlock] | None = None) -> ImuChannels:
    """Resolve Accel/Gyro/Orient UIDs from RXC producer blocks (ReXdesk way).

    Live USB frames carry only a UID + float. Channel meaning comes from the
    ACCELEROMETER (24), GYRO (25) and ORIENTATION (43) blocks in the active
    config — the same source ReXdesk uses for Live Data labels.
    """
    if blocks is None:
        try:
            blocks = walk_rxc(data)
        except ValueError:
            return ImuChannels()

    accel_by_axis: dict[str, int] = {}
    gyro_by_axis: dict[str, int] = {}
    angle_by_name: dict[str, int] = {}
    impact: int | None = None
    names: dict[int, str] = {}

    for block in blocks:
        if block.block_type in (BLOCK_ACCEL, BLOCK_GYRO):
            if block.offset + ACCEL_AXIS_OFF >= len(data):
                continue
            axis_code = data[block.offset + ACCEL_AXIS_OFF]
            axis = AXIS_CODES.get(axis_code)
            if axis is None:
                continue
            if block.block_type == BLOCK_ACCEL:
                if axis == "IMPACT":
                    impact = block.uid
                    names[block.uid] = "Accel IMPACT"
                else:
                    accel_by_axis[axis] = block.uid
                    names[block.uid] = f"Accel {axis}"
            else:
                if axis in "XYZ":
                    gyro_by_axis[axis] = block.uid
                    names[block.uid] = f"Gyro {axis}"
        elif block.block_type == BLOCK_ORIENT:
            if block.offset + ORIENT_ANGLE_OFF >= len(data):
                continue
            angle_code = data[block.offset + ORIENT_ANGLE_OFF]
            angle = ANGLE_CODES.get(angle_code)
            if angle is None:
                continue
            angle_by_name[angle] = block.uid
            names[block.uid] = f"Orient {angle.upper()}"

    accel = None
    if all(a in accel_by_axis for a in "XYZ"):
        accel = (accel_by_axis["X"], accel_by_axis["Y"], accel_by_axis["Z"])
    gyro = None
    if all(a in gyro_by_axis for a in "XYZ"):
        gyro = (gyro_by_axis["X"], gyro_by_axis["Y"], gyro_by_axis["Z"])

    return ImuChannels(
        accel=accel,
        gyro=gyro,
        impact=impact,
        pitch=angle_by_name.get("pitch"),
        roll=angle_by_name.get("roll"),
        yaw=angle_by_name.get("yaw"),
        names=names,
    )


def inspect_rxc(data_or_path: bytes | str | Path) -> dict:
    data = (data_or_path if isinstance(data_or_path, bytes)
            else Path(data_or_path).read_bytes())
    blocks = walk_rxc(data)
    cfg = blocks[0]
    imu = find_imu_block(blocks)
    channels = decode_imu_channels(data, blocks)
    result = {
        "bytes": len(data),
        "sha256": sha256_bytes(data),
        "guid_hex": data[cfg.offset + 8:cfg.offset + 24].hex(),
        "block_count": len(blocks),
        "checksums_ok": all(checksum_ok(data, b) for b in blocks),
        "imu": None,
        "channels": channels,
    }
    mapping = decode_imu_mapping(data, imu)
    if mapping is not None:
        result["imu"] = mapping
    return result


def validate_orientation(x_plus: str, z_plus: str, frame: str) -> None:
    if x_plus not in FACE_CODES or z_plus not in FACE_CODES:
        raise ValueError("unknown device face")
    if frame not in FRAME_CODES:
        raise ValueError("frame must be FLU or FRD")
    # Rexdesk allows mixed DEFAULT + a concrete face (e.g. DEFAULT/RIGHT).
    # Either face DEFAULT means "no axis remap" (identity) — do not reject.
    if x_plus == "DEFAULT" or z_plus == "DEFAULT":
        return
    x, z = FACE_VECTORS[x_plus], FACE_VECTORS[z_plus]
    if abs(sum(a * b for a, b in zip(x, z))) > 1e-9:
        raise ValueError("X+ and Z+ faces must be perpendicular")


def validate_mapping(mapping: ImuMapping) -> None:
    validate_orientation(mapping.x_plus_face, mapping.z_plus_face, mapping.frame)
    for name, value in (
        ("roll_offset", mapping.roll_offset),
        ("pitch_offset", mapping.pitch_offset),
        ("yaw_offset", mapping.yaw_offset),
        ("gyro_x_bias", mapping.gyro_x_bias),
        ("gyro_y_bias", mapping.gyro_y_bias),
        ("gyro_z_bias", mapping.gyro_z_bias),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")


def resolved_faces(mapping: ImuMapping) -> tuple[str, str, str]:
    """Enclosure faces for remapped +X/+Y/+Z (DEFAULT expands to chip axes).

    Y is never stored on the device; it is derived as cross(Z+, X+) (FRD flips
    Y and Z). Both-DEFAULT returns the chip-native FRONT/LEFT/TOP triad.
    Display/helpers only — stored config may still say DEFAULT.
    """
    x = mapping.x_plus_face
    z = mapping.z_plus_face
    frame = mapping.frame
    if x == "DEFAULT" and z == "DEFAULT":
        return DEFAULT_X_FACE, DEFAULT_Y_FACE, DEFAULT_Z_FACE
    if x == "DEFAULT":
        x = DEFAULT_X_FACE
    if z == "DEFAULT":
        z = DEFAULT_Z_FACE
    validate_orientation(x, z, frame)
    y_vec = cross(FACE_VECTORS[z], FACE_VECTORS[x])
    if frame == "FRD":
        y_vec = tuple(-v for v in y_vec)
    y, _ = nearest_face(y_vec)
    return x, y, z


def mappings_match(expected: ImuMapping, actual: ImuMapping,
                   *, tol: float = 1e-3) -> list[str]:
    """Return a list of field mismatch descriptions (empty = match)."""
    mismatches: list[str] = []

    def check(name: str, a, b, is_float: bool = False) -> None:
        if is_float:
            if abs(float(a) - float(b)) > tol:
                mismatches.append(f"{name}: want {a}, got {b}")
        elif a != b:
            mismatches.append(f"{name}: want {a}, got {b}")

    check("IMUXPlusFace", expected.x_plus_face, actual.x_plus_face)
    check("IMUZPlusFace", expected.z_plus_face, actual.z_plus_face)
    check("CoordinationFrame", expected.frame, actual.frame)
    check("UseManualOffset", expected.use_manual_offset, actual.use_manual_offset)
    check("RollManualOffset", expected.roll_offset, actual.roll_offset, True)
    check("PitchManualOffset", expected.pitch_offset, actual.pitch_offset, True)
    check("YawManualOffset", expected.yaw_offset, actual.yaw_offset, True)
    check("UseManualGyroBiasCompensation",
          expected.use_manual_gyro_bias, actual.use_manual_gyro_bias)
    check("GyroXBias", expected.gyro_x_bias, actual.gyro_x_bias, True)
    check("GyroYBias", expected.gyro_y_bias, actual.gyro_y_bias, True)
    check("GyroZBias", expected.gyro_z_bias, actual.gyro_z_bias, True)
    return mismatches


# --------------------------------------------------------- UI value layer
#
# The panel edits text, the device stores float32, and the path between them
# runs pull -> decode -> spin boxes -> rebuild -> patch. Every hop is a chance
# for a value to come back changed, and the send-time verify cannot see it:
# it compares the device against the same rebuilt mapping, so a transform
# applied on the way out is confirmed rather than caught.
#
# Two rules keep that path honest, and both live here rather than in the GUI
# so they can be tested without a display:
#
#   * a stored value is exactly what the device holds -- any convention
#     adaptation belongs at capture time (build_auto_mapping), never here;
#   * a field the operator did not touch is written back bit-identical, so
#     pulling a config and sending it straight back is a no-op rather than a
#     quiet rewrite to display precision (0.9223456 -> 0.922).

FIELD_DECIMALS = 3


def mapping_to_fields(mapping: ImuMapping, *,
                      decimals: int = FIELD_DECIMALS) -> dict[str, object]:
    """Panel values for a mapping: faces/frame as-is, numbers as text."""
    def text(value: float) -> str:
        return f"{value:.{decimals}f}"

    return {
        "x_plus_face": mapping.x_plus_face,
        "z_plus_face": mapping.z_plus_face,
        "frame": mapping.frame,
        "use_manual_offset": bool(mapping.use_manual_offset),
        "roll_offset": text(mapping.roll_offset),
        "pitch_offset": text(mapping.pitch_offset),
        "yaw_offset": text(mapping.yaw_offset),
        "use_manual_gyro_bias": bool(mapping.use_manual_gyro_bias),
        "gyro_x_bias": text(mapping.gyro_x_bias),
        "gyro_y_bias": text(mapping.gyro_y_bias),
        "gyro_z_bias": text(mapping.gyro_z_bias),
    }


def reconcile_field(text: str, held: float | None, *,
                    decimals: int = FIELD_DECIMALS) -> float:
    """Value to store for a box showing `text`, given it was rendered from
    `held`.

    `held` wins whenever `text` is merely its rounded display form: that is an
    untouched field, and rewriting it would trade the stored precision for the
    panel's. Unparseable text is treated the same way -- keep the value the box
    came from rather than silently zeroing it.

    The corollary is that an edit finer than the display cannot be entered
    (typing 5.9291 over a held 5.92903 keeps the held value). At 3 decimals
    that is 0.001 deg or deg/s, well under what the box can show.
    """
    try:
        typed = float(str(text).strip())
    except (TypeError, ValueError):
        return 0.0 if held is None else held
    if held is None or not math.isfinite(held):
        return typed
    if f"{held:.{decimals}f}" == f"{typed:.{decimals}f}":
        return held
    return typed


def mapping_from_fields(fields: dict[str, object], *, uid: int,
                        held: ImuMapping | None = None,
                        decimals: int = FIELD_DECIMALS) -> ImuMapping:
    """Rebuild a mapping from panel values.

    `held` is the mapping the fields were rendered from, and is what makes a
    pull/send round trip lossless -- see reconcile_field.
    """
    def number(key: str) -> float:
        return reconcile_field(fields.get(key, ""),
                               None if held is None else getattr(held, key),
                               decimals=decimals)

    return ImuMapping(
        uid=uid,
        x_plus_face=str(fields.get("x_plus_face", "DEFAULT")),
        z_plus_face=str(fields.get("z_plus_face", "DEFAULT")),
        frame=str(fields.get("frame", "FLU")),
        use_manual_offset=bool(fields.get("use_manual_offset", False)),
        roll_offset=number("roll_offset"),
        pitch_offset=number("pitch_offset"),
        yaw_offset=number("yaw_offset"),
        use_manual_gyro_bias=bool(fields.get("use_manual_gyro_bias", False)),
        gyro_x_bias=number("gyro_x_bias"),
        gyro_y_bias=number("gyro_y_bias"),
        gyro_z_bias=number("gyro_z_bias"),
    )


# ------------------------------------------------- post-send physical check
#
# mappings_match() proves the BYTES landed. It cannot prove the device does
# with them what this tool assumed, and firmware is not consistent about it.
# This tool stores the tilt and bias it MEASURED, on the convention that the
# consumer subtracts them (see level_offset). Builds exist that ADD both
# instead (3.89.10: vadd.f32 at 0x36F22 for the manual offset, 0x36E96 for the
# gyro bias), and there a calibration doubles the error it was meant to
# remove: a 5.9 deg mount tilt, stored as +5.929, came back at 11.8 deg
# parked.
#
# The sign is therefore not assumed here. Given a parked reading either side
# of a send, both models are scored against what the device actually did and
# the better fit is reported. Nothing is negated automatically: the
# convention has to be settled once, in firmware, not guessed per unit.

CONVENTION_SUBTRACTS = "subtracts"
CONVENTION_ADDS = "adds"
CONVENTION_UNKNOWN = "inconclusive"


@dataclass(frozen=True)
class ApplyCheck:
    """How the device applied a calibration, measured rather than assumed."""
    convention: str
    summary: str
    lines: tuple[str, ...] = ()
    worse: bool = False              # a channel's reading grew, not shrank

    @property
    def conclusive(self) -> bool:
        return self.convention in (CONVENTION_SUBTRACTS, CONVENTION_ADDS)


def effective_offsets(mapping: ImuMapping | None) -> tuple[float, float, float]:
    """(roll, pitch, yaw) the device is really applying -- zeros when off."""
    if mapping is None or not mapping.use_manual_offset:
        return (0.0, 0.0, 0.0)
    return (mapping.roll_offset, mapping.pitch_offset, mapping.yaw_offset)


def effective_gyro_bias(mapping: ImuMapping | None
                        ) -> tuple[float, float, float]:
    """(x, y, z) gyro bias the device is really applying -- zeros when off."""
    if mapping is None or not mapping.use_manual_gyro_bias:
        return (0.0, 0.0, 0.0)
    return (mapping.gyro_x_bias, mapping.gyro_y_bias, mapping.gyro_z_bias)


def calibration_deltas(before: ImuMapping | None, after: ImuMapping
                       ) -> tuple[tuple[float, float, float],
                                  tuple[float, float, float]]:
    """((roll, pitch, yaw), (gx, gy, gz)) CHANGE between two mappings.

    The change, not the new values: the device applies the stored number rather
    than an increment, so only the change shows up in the readings and only the
    change is a valid input to infer_apply_convention.

    A cleared flag counts as zero on that side, which makes turning a
    calibration off a negative delta (and testable), while editing the numbers
    behind an unticked box is no change at all.
    """
    offsets = tuple(new - old
                    for new, old in zip(effective_offsets(after),
                                        effective_offsets(before)))
    bias = tuple(new - old
                 for new, old in zip(effective_gyro_bias(after),
                                     effective_gyro_bias(before)))
    return offsets, bias


def _wrap180(deg: float) -> float:
    """Fold an angle difference into (-180, 180] so 179 -> -179 reads as 2."""
    folded = math.fmod(deg + 180.0, 360.0)
    if folded <= 0.0:
        folded += 360.0
    return folded - 180.0


def infer_apply_convention(samples: Iterable[tuple[str, float | None,
                                                   float | None, float]],
                           *, wrap: bool = True,
                           noise: float = 1.0) -> ApplyCheck:
    """Score "the device subtracted it" against "the device added it".

    ``samples`` are ``(label, before, after, applied)`` in the channel's own
    units: degrees for Orient pitch/roll, deg/s for a gyro bias. ``before``
    and ``after`` are parked readings either side of the send.

    ``applied`` must be the CHANGE in the stored value -- new minus whatever
    the device already held -- not the new value. The firmware applies the
    stored number rather than an increment, so both models only stay valid
    across a re-calibration if the caller passes the delta.

    ``noise`` is how far a parked channel may wander between the two readings
    before a fit stops counting as clean. A sample whose delta is inside that
    noise is dropped: writing 0.1 deg cannot separate the two conventions,
    and scoring it anyway would put a confident sign claim on screen from
    nothing.
    """
    usable = []
    for label, before, after, applied in samples:
        if before is None or after is None:
            continue
        if not all(math.isfinite(v) for v in (before, after, applied)):
            continue
        if abs(applied) <= max(noise, 1e-9):
            continue
        usable.append((label, float(before), float(after), float(applied)))
    if not usable:
        return ApplyCheck(CONVENTION_UNKNOWN,
                          "nothing changed by enough to show the sign")

    def diff(a: float, b: float) -> float:
        return _wrap180(a - b) if wrap else a - b

    lines: list[str] = []
    err_sub = err_add = span = 0.0
    worse = False
    for label, before, after, applied in usable:
        one_sub = abs(diff(after, before - applied))
        one_add = abs(diff(after, before + applied))
        err_sub += one_sub
        err_add += one_add
        span += abs(applied)
        if abs(after) > abs(before) + noise:
            worse = True
        lines.append(
            f"{label}: {before:+.2f} -> {after:+.2f} after writing "
            f"{applied:+.3f} (subtract model out by {one_sub:.2f}, "
            f"add model out by {one_add:.2f})")

    # The two models are 2x|applied| apart, so a clean fit puts one of them
    # near zero and the other near that gap. Allow the parked noise per
    # channel plus half the gap before a model stops being the obvious one.
    tol = noise * len(usable) + 0.5 * span
    sub_fits = err_sub <= tol
    add_fits = err_add <= tol
    if sub_fits and not add_fits:
        return ApplyCheck(
            CONVENTION_SUBTRACTS,
            "device subtracted the calibration, as this tool assumes",
            tuple(lines), worse)
    if add_fits and not sub_fits:
        return ApplyCheck(
            CONVENTION_ADDS,
            "device ADDED the calibration — stored values would have to be "
            "negated on this build",
            tuple(lines), worse)
    if sub_fits and add_fits:
        return ApplyCheck(CONVENTION_UNKNOWN,
                          "change too small to separate the two conventions",
                          tuple(lines), worse)
    return ApplyCheck(
        CONVENTION_UNKNOWN,
        "neither convention explains the reading — did the device move, or "
        "did faces change in the same send?",
        tuple(lines), worse)


def cross(a: Iterable[float], b: Iterable[float]) -> tuple[float, float, float]:
    ax, ay, az = a
    bx, by, bz = b
    return (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)


def orientation_basis(x_plus: str, z_plus: str,
                      frame: str = "FLU") -> tuple[tuple[float, ...], ...]:
    """Columns of the remapped axes expressed in the device-case frame."""
    validate_orientation(x_plus, z_plus, frame)
    # Mixed DEFAULT (e.g. DEFAULT/RIGHT from Rexdesk) => identity, same as
    # remapped_accel_to_case: either face DEFAULT turns remapping off.
    if x_plus == "DEFAULT" or z_plus == "DEFAULT":
        return (
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    x = FACE_VECTORS[x_plus]
    z = FACE_VECTORS[z_plus]
    y = cross(z, x)
    if frame == "FRD":
        y = tuple(-v for v in y)
        z = tuple(-v for v in z)
    return (x, y, z)


def remap_active(mapping: ImuMapping) -> bool:
    """True when the logger is actually remapping axes for this mapping.

    Either face DEFAULT means no remap (see orientation_basis), and the device
    then streams raw chip axes rather than face-derived ones -- which decides
    how the host must convert the live accel. Not a display detail.
    """
    return (mapping.x_plus_face != "DEFAULT"
            and mapping.z_plus_face != "DEFAULT")


def _mat_mul(a: tuple[tuple[float, ...], ...],
             b: tuple[tuple[float, ...], ...]) -> tuple[tuple[float, ...], ...]:
    """3x3 multiply matching mesh3d.mat_mul (row-major)."""
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def _rotz(deg: float) -> tuple[tuple[float, ...], ...]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def _roty(deg: float) -> tuple[tuple[float, ...], ...]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def _rotx(deg: float) -> tuple[tuple[float, ...], ...]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def remapped_to_case_matrix(mapping: ImuMapping) -> tuple[tuple[float, ...], ...]:
    """3x3 taking remapped-frame vectors into the enclosure/case frame.

    Columns of orientation_basis are the remapped +X/+Y/+Z directions in case
    coordinates, so case = M @ remapped with M built from those columns.
    """
    cols = orientation_basis(mapping.x_plus_face, mapping.z_plus_face,
                             mapping.frame)
    return tuple(
        tuple(cols[col][row] for col in range(3))
        for row in range(3)
    )


def transform_vec(m: tuple[tuple[float, ...], ...],
                  v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def remapped_accel_to_case(mapping: ImuMapping,
                           accel: tuple[float, float, float]
                           ) -> tuple[float, float, float]:
    """Rotate an *output-frame* accel vector back into enclosure/case coords.

    Inverse of the FACE REMAP ONLY. The live USB accelerometer stream is an
    output-frame vector -- the logger remaps those channels, not just Orient --
    so the viewer applies this to the stream before posing the mesh or
    detecting the mount.

    Manual Offset is deliberately NOT undone here, because the firmware does
    not apply it to the accelerometer. Measured on
    REX03_A1_B014_SN0004248 (fw 3.89.10 RC), parked, FRONT/TOP/FLU, offsets on
    with pitch +20 vs offsets off: accel identical to 0.03 deg
    (+0.0049,+0.0191,+1.0157 vs +0.0044,+0.0192,+1.0159). A 20 deg rotation
    would have put ~0.34 g on X and dropped Z to 0.94. The offsets land on the
    Orient angles alone.

    Two consequences. The mesh is posed from the true physical gravity even on
    a calibrated unit, and re-running auto-detect there recomputes the same
    offsets instead of drifting toward zero.

    An earlier note here claimed the face remap did not reach the accel
    channels, from a bench check that changed Z Plus Face while X Plus Face
    stayed DEFAULT. Either face DEFAULT disables the remap (see
    orientation_basis), so that check could not have moved the stream.
    """
    return transform_vec(remapped_to_case_matrix(mapping), accel)


# --------------------------------------------------------------- auto-mount
# Detect the axis remap from how the device physically sits in a vehicle.
#
# A PARKED vehicle gives the IMU exactly one reference: gravity. That fixes the
# UP direction (hence the Z Plus Face) but says nothing about which way is
# FORWARD -- two devices lying flat but rotated 90 deg read identical gravity.
# So detect_mount_up() resolves the up face from gravity alone, and the caller
# supplies the forward face (the user picks it). See viewer.py auto-detect flow.

FACE_OPPOSITE = {
    "FRONT": "BACK", "BACK": "FRONT",
    "LEFT": "RIGHT", "RIGHT": "LEFT",
    "TOP": "BOTTOM", "BOTTOM": "TOP",
}


def _vec_normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(sum(c * c for c in v))
    if n < 1e-12:
        return v
    return tuple(c / n for c in v)


def nearest_face(vec: tuple[float, float, float]) -> tuple[str, float]:
    """Enclosure face whose axis best matches `vec` (device-case frame).

    Returns (face_name, cosine). cosine == 1.0 is a perfect match; lower means
    the device is mounted tilted off that face by acos(cosine) degrees.
    """
    u = _vec_normalize(vec)
    best_face, best_dot = "TOP", -2.0
    for face, fv in FACE_VECTORS.items():
        d = sum(a * b for a, b in zip(u, fv))
        if d > best_dot:
            best_face, best_dot = face, d
    return best_face, best_dot


def perpendicular_faces(face: str) -> list[str]:
    """The four faces at right angles to `face` -- its axis and the opposite
    removed. These are the valid forward-face choices once up is known."""
    drop = {face, FACE_OPPOSITE.get(face)}
    return [f for f in FACE_VECTORS if f not in drop]


@dataclass(frozen=True)
class MountDetection:
    """Result of reading a parked device's gravity vector."""
    up_face: str
    up_cos: float                       # 1.0 = perfectly seated on that face
    gravity_case: tuple[float, float, float]
    forward_candidates: list[str]

    @property
    def tilt_deg(self) -> float:
        """How far the up face is tilted from true vertical, in degrees."""
        return math.degrees(math.acos(max(-1.0, min(1.0, self.up_cos))))


def detect_mount_up(accel_case: tuple[float, float, float]) -> MountDetection:
    """Resolve the UP face from a stationary accelerometer sample (in g).

    At rest the accelerometer reads +1 g along the up axis (specific force
    opposes gravity), so the normalised sample points at the up face directly.
    """
    up_face, up_cos = nearest_face(accel_case)
    return MountDetection(
        up_face=up_face,
        up_cos=up_cos,
        gravity_case=_vec_normalize(accel_case),
        forward_candidates=perpendicular_faces(up_face),
    )


def level_offset(x_plus_face: str, z_plus_face: str, frame: str,
                 accel_sensor: tuple[float, float, float]
                 ) -> tuple[float, float, float]:
    """Residual (roll, pitch, yaw) offsets in degrees to make the remapped
    frame read level, given the real (tilted) mounting.

    Snapping to whole faces ignores the few degrees of slop in a real mount.
    This finds the roll/pitch that cancel that leftover tilt so a parked, level
    vehicle reads pitch=roll=0 after the remap. Yaw is unobservable from gravity
    (no heading reference) and is always 0.

    ``accel_sensor`` must be in the RAW sensor/body frame the firmware applies
    Manual Offset in (the live USB accel stream). Do NOT pass a host-side
    enclosure/case vector -- on the AIR the case is Rz(-90°) from the chip
    (viewer.CHIP_MOUNT), and computing the offset there swaps roll and pitch
    in the values the logger needs (Orient stays tilted after Apply).

    Sign convention matches mapping_preview_matrix() / the firmware Orient
    channels (level_offset then re-project reads flat).
    """
    tmp = ImuMapping(uid=0, x_plus_face=x_plus_face, z_plus_face=z_plus_face,
                     frame=frame)
    m = remapped_to_case_matrix(tmp)            # cols = output axes in sensor
    a = _vec_normalize(accel_sensor)
    # case -> output components: g_out = M^T @ a
    gx = m[0][0] * a[0] + m[1][0] * a[1] + m[2][0] * a[2]
    gy = m[0][1] * a[0] + m[1][1] * a[1] + m[2][1] * a[2]
    gz = m[0][2] * a[0] + m[1][2] * a[1] + m[2][2] * a[2]
    # Level output gravity is +Z for FLU, -Z for FRD (accel reads +1 g up).
    s = 1.0 if frame == "FLU" else -1.0
    roll = math.asin(max(-1.0, min(1.0, -s * gy)))
    pitch = math.atan2(s * gx, s * gz)
    return (math.degrees(roll), math.degrees(pitch), 0.0)


def build_auto_mapping(uid: int, forward_face: str, up_face: str, frame: str,
                       *,
                       accel_sensor: tuple[float, float, float] | None = None,
                       use_manual_offset: bool = False,
                       use_manual_gyro_bias: bool = False,
                       gyro_bias: tuple[float, float, float] | None = None,
                       ) -> ImuMapping:
    """Assemble an ImuMapping from a detected mount.

    X Plus Face is the forward face, Z Plus Face is the up face (true for both
    FLU and FRD -- the frame flip is applied downstream in orientation_basis).

    Manual offset and gyro bias are ONLY computed when their flags are set, so
    an unticked box leaves those fields off/zero, exactly as the untouched
    device had them. `gyro_bias` is the stationary gyro mean (deg/s).

    ``accel_sensor`` is the RAW USB accelerometer sample (sensor/body frame the
    firmware applies Manual Offset in). Do not pass the host enclosure/case
    vector -- on AIR that swaps roll/pitch (viewer.CHIP_MOUNT). Face detection
    (detect_mount_up) still uses the enclosure frame separately.

    Captured values are quantised to the precision the panel and ReXdesk's XML
    both use (FIELD_DECIMALS). That keeps the number on screen identical to the
    number on the device, and it is what makes a later pull/send cycle a
    byte-level no-op. 0.001 deg and 0.001 deg/s are far below sensor noise.
    """
    roll = pitch = yaw = 0.0
    if use_manual_offset and accel_sensor is not None:
        roll, pitch, yaw = (
            round(v, FIELD_DECIMALS) for v in
            level_offset(forward_face, up_face, frame, accel_sensor))
    gx = gy = gz = 0.0
    if use_manual_gyro_bias and gyro_bias is not None:
        gx, gy, gz = (round(v, FIELD_DECIMALS) for v in gyro_bias)
    mapping = ImuMapping(
        uid=uid,
        x_plus_face=forward_face,
        z_plus_face=up_face,
        frame=frame,
        use_manual_offset=use_manual_offset,
        roll_offset=roll,
        pitch_offset=pitch,
        yaw_offset=yaw,
        use_manual_gyro_bias=use_manual_gyro_bias,
        gyro_x_bias=gx,
        gyro_y_bias=gy,
        gyro_z_bias=gz,
    )
    validate_mapping(mapping)
    return mapping


def mapping_preview_matrix(mapping: ImuMapping) -> tuple[tuple[float, ...], ...]:
    """Body-frame basis for drawing remapped XYZ arrows on the enclosure.

    Columns are remapped +X/+Y/+Z in case coordinates. Optional manual offsets
    are composed on top when enabled.
    """
    preview = remapped_to_case_matrix(mapping)
    if not mapping.use_manual_offset:
        return preview
    offsets = _mat_mul(
        _mat_mul(_rotz(mapping.yaw_offset), _roty(mapping.pitch_offset)),
        _rotx(mapping.roll_offset),
    )
    return _mat_mul(preview, offsets)


def compose_attitude(base: tuple[tuple[float, ...], ...],
                     mapping: ImuMapping | None) -> tuple[tuple[float, ...], ...]:
    """Apply mapping preview on top of a live gravity attitude matrix."""
    if mapping is None:
        return base
    return _mat_mul(base, mapping_preview_matrix(mapping))


def patch_imu_mapping(base: bytes, mapping: ImuMapping,
                      identity: str = "imu-mapping-tool") -> tuple[bytes, dict]:
    """Patch Config GUID + IMU mapping fields (injecting the block if absent)."""
    validate_mapping(mapping)
    # EDR-style configs often lack IMU_CONFIGURATION; append a default first.
    # After this, base always contains a patchable block and length is stable.
    base, ensured, _injected = ensure_imu_mapping_block(base, mapping)
    if ensured.uid != mapping.uid:
        mapping = replace(mapping, uid=ensured.uid)

    blocks = walk_rxc(base)
    cfg = next(b for b in blocks if b.block_type == BLOCK_CONFIG)
    imu = find_imu_block(blocks)
    if cfg.version != 8 or cfg.length < 25:
        raise ValueError(
            f"unsupported Configuration block v{cfg.version}/len{cfg.length}")
    if not imu or imu.version != 1 or imu.length < IMU_MIN_LENGTH:
        raise ValueError(
            "a v1 IMUConfiguration block of at least 39 bytes is required")

    out = bytearray(base)
    stable_id = uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"{identity}:{sha256_bytes(base)}:"
        f"{mapping.x_plus_face}:{mapping.z_plus_face}:{mapping.frame}:"
        f"{mapping.use_manual_offset}:{mapping.roll_offset}:"
        f"{mapping.pitch_offset}:{mapping.yaw_offset}:"
        f"{mapping.use_manual_gyro_bias}:{mapping.gyro_x_bias}:"
        f"{mapping.gyro_y_bias}:{mapping.gyro_z_bias}",
    )
    out[cfg.offset + 8:cfg.offset + 24] = stable_id.bytes_le
    _fix_checksum(out, cfg)

    ib = imu.offset
    out[ib + IMU_OFF_XFACE] = FACE_CODES[mapping.x_plus_face]
    out[ib + IMU_OFF_ZFACE] = FACE_CODES[mapping.z_plus_face]
    _write_bool(out, ib + IMU_OFF_USE_OFFSET, mapping.use_manual_offset)
    _write_f32(out, ib + IMU_OFF_ROLL, mapping.roll_offset)
    _write_f32(out, ib + IMU_OFF_PITCH, mapping.pitch_offset)
    _write_f32(out, ib + IMU_OFF_YAW, mapping.yaw_offset)
    _write_bool(out, ib + IMU_OFF_USE_BIAS, mapping.use_manual_gyro_bias)
    _write_f32(out, ib + IMU_OFF_GYRO_X, mapping.gyro_x_bias)
    _write_f32(out, ib + IMU_OFF_GYRO_Y, mapping.gyro_y_bias)
    _write_f32(out, ib + IMU_OFF_GYRO_Z, mapping.gyro_z_bias)
    out[ib + IMU_OFF_FRAME] = FRAME_CODES[mapping.frame]
    _fix_checksum(out, imu)

    patched = bytes(out)
    parsed = inspect_rxc(patched)
    if not parsed["checksums_ok"]:
        raise AssertionError("generated RXC failed checksum validation")

    allowed = set(range(cfg.offset, cfg.offset + cfg.length)) | set(
        range(imu.offset, imu.offset + imu.length))
    stray = [i for i, (a, b) in enumerate(zip(base, patched))
             if a != b and i not in allowed]
    if len(patched) != len(base) or stray:
        raise AssertionError(
            "IMU mapping patch changed data outside approved blocks")

    decoded = parsed.get("imu")
    if decoded is None:
        raise AssertionError("patched RXC lost its IMU block")
    if (decoded.x_plus_face != mapping.x_plus_face
            or decoded.z_plus_face != mapping.z_plus_face
            or decoded.frame != mapping.frame):
        raise AssertionError("patched faces/frame did not round-trip")
    return patched, parsed


def build_minimal_rxc(mapping: ImuMapping | None = None,
                      uid: int = 18,
                      *,
                      accel: tuple[int, int, int] | None = None,
                      gyro: tuple[int, int, int] | None = None,
                      attitude: tuple[int, int, int] | None = None,
                      impact: int | None = None) -> bytes:
    """Synthetic RXC for unit tests (Config v8 + IMU v1 [+ optional sensors])."""
    if mapping is None:
        mapping = ImuMapping(
            uid=uid,
            x_plus_face="DEFAULT",
            z_plus_face="DEFAULT",
            frame="FLU",
        )
    validate_mapping(mapping)

    # Configuration block: 8 header + 16 GUID + 1 checksum padding area.
    # Length 25 is the minimum accepted by patch_imu_mapping.
    cfg = bytearray(25)
    struct.pack_into("<HHHH", cfg, 0, BLOCK_CONFIG, 8, 25, 1)
    cfg[8:24] = uuid.uuid4().bytes_le
    cfg[24] = sum(cfg[:24]) & 0xFF

    parts: list[bytes] = [bytes(cfg)]

    def _axis_block(block_type: int, block_uid: int, axis_code: int) -> bytes:
        # Matches device layout: length 21, PhysicalNumber at +8, Axis at +9.
        buf = bytearray(21)
        struct.pack_into("<HHHH", buf, 0, block_type, 1, 21, block_uid)
        buf[8] = 0
        buf[9] = axis_code
        struct.pack_into("<H", buf, 10, 100)           # SamplingRate
        struct.pack_into("<ff", buf, 12, 16.0, -16.0)  # RangeHi / RangeLow
        buf[20] = sum(buf[:20]) & 0xFF
        return bytes(buf)

    def _orient_block(block_uid: int, angle_code: int) -> bytes:
        # Matches device layout: length 14, Angle at +10.
        buf = bytearray(14)
        struct.pack_into("<HHHH", buf, 0, BLOCK_ORIENT, 1, 14, block_uid)
        buf[8] = 0                                    # PhysicalNumber
        buf[9] = 0                                    # CalculationMethod
        buf[10] = angle_code
        struct.pack_into("<H", buf, 11, 100)           # SamplingRate
        buf[13] = sum(buf[:13]) & 0xFF
        return bytes(buf)

    if accel is not None:
        for axis_code, block_uid in enumerate(accel):
            parts.append(_axis_block(BLOCK_ACCEL, block_uid, axis_code))
    if impact is not None:
        parts.append(_axis_block(BLOCK_ACCEL, impact, 3))
    if gyro is not None:
        for axis_code, block_uid in enumerate(gyro):
            parts.append(_axis_block(BLOCK_GYRO, block_uid, axis_code))
    if attitude is not None:
        for angle_code, block_uid in enumerate(attitude):
            parts.append(_orient_block(block_uid, angle_code))

    imu = build_imu_configuration_block(mapping)
    parts.append(imu)

    return b"".join(parts)
