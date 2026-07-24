"""
imu_rxc.py - locate and patch IMU mapping inside a ReXgen .rxc binary.

The logger pulls/pushes binary RXC, not XML. IMU faces and coordination frame
offsets are proven (block type 44). Manual offset / gyro-bias fields pack into
the bytes between the faces and the frame (see IMU_LAYOUT).

Only the Configuration GUID and the IMU_CONFIGURATION block are modified;
checksums are recalculated; any stray byte change is rejected.
"""

from __future__ import annotations

import hashlib
import math
import struct
import uuid
from dataclasses import dataclass, field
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
    if x_plus == "DEFAULT" or z_plus == "DEFAULT":
        if x_plus != z_plus:
            raise ValueError("DEFAULT must be used for both faces")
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


def cross(a: Iterable[float], b: Iterable[float]) -> tuple[float, float, float]:
    ax, ay, az = a
    bx, by, bz = b
    return (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)


def orientation_basis(x_plus: str, z_plus: str,
                      frame: str = "FLU") -> tuple[tuple[float, ...], ...]:
    """Columns of the remapped axes expressed in the device-case frame."""
    validate_orientation(x_plus, z_plus, frame)
    if x_plus == "DEFAULT":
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
    """Convert a remapped accelerometer sample into enclosure/case coordinates."""
    if mapping.x_plus_face == "DEFAULT":
        return accel
    return transform_vec(remapped_to_case_matrix(mapping), accel)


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
    """Patch only Config GUID, IMU mapping fields, and their checksums."""
    validate_mapping(mapping)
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
    parts.append(bytes(imu))

    return b"".join(parts)
