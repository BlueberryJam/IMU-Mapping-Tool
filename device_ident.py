"""
device_ident.py - identify which ReXgen model is attached over USB.

DETECTION RULE (derived empirically, then confirmed against RexDB)
    Byte 0 of the EEPROM page-2 manufacturing serial record -- the "version
    byte", the NN in the REXnn_.. serial -- selects the product line:

        3       -> ReXgen AIR      (REX03..., 4G modem fitted)
        any other decoded value -> ReXgen 2 / IMU body (non-modem)

    Examples seen on the bench: REX03 (AIR), REX19 and REX01 (non-modem).
    Unfamiliar future codes still get the non-modem body; the viewer dropdown
    can override per serial.

    HW settings are NOT used for this decision: capability fields that once
    looked like a modem cross-check are also populated on plain IMU units.

WHAT DOES *NOT* WORK (all tested, all identical across both models)
    * firmware version     - both 3.89.7 RC
    * GetMicroType         - both 1
    * DPGetFirmwareVersionWiFi - both return the 65533/0xFFFD "no module"
                             sentinel. It queries a WI-FI module; the AIR is
                             4G, so it correctly reports no Wi-Fi and tells
                             you nothing about the model. Do not use it.

CONFIDENCE
    One unit per model, from different batches (B014 2023 vs B020 2026), so a
    difference could in principle be batch-related rather than model-related.
    The version byte is the primary automatic rule; the viewer can override it
    per unit, and that choice is remembered by manufacturing serial in
    device_type_overrides.json.
"""

from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
from ctypes import POINTER, byref, c_ubyte, c_ushort, c_void_p
from dataclasses import dataclass, field

U8 = c_ubyte

DLL_SEARCH = (
    r"C:\Program Files (x86)\Influx Technology\ReXdesk\RGUSBdrv.dll",
    r"C:\Program Files\Influx Technology\ReXdesk\RGUSBdrv.dll",
)

# Some sites run ReXdesk from a version manager rather than Program Files.
VERSION_MANAGER_ROOT = os.path.expanduser(
    r"~\Documents\Rexdesk Ver\RexdeskVerLauncher\library\rexdesk\installs")

# Manual device-type corrections, keyed by formatted manufacturing serial
# (e.g. REX01_A1_B003_SN0001683). Written when the viewer dropdown overrides
# the version-byte guess; reapplied on every IdentReader.read() so hot-swaps
# and relaunches keep the user's choice.
OVERRIDES_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "device_type_overrides.json")


# --------------------------------------------------------------- model table

@dataclass(frozen=True)
class Model:
    key: str
    name: str
    short: str
    has_modem: bool
    note: str


# Two visual identities the app renders: the 4G AIR body, and the ReXgen 2 / IMU
# body (used for every non-modem unit). Which one a device gets is decided by
# model_for_version() below.
AIR = Model("air", "ReXgen AIR", "AIR", True,
            "REX03 / 4G-equipped line")
REXGEN2 = Model("rexgen2", "ReXgen 2 / IMU", "ReXgen 2", False,
                "non-modem ReXgen (logger / IMU)")

# Only used when no serial could be read at all - a genuinely unknown device.
UNKNOWN = Model("unknown", "Unidentified ReXgen", "UNKNOWN", False,
                "no serial record could be read")


def model_for_version(version: int | None) -> Model:
    """Best automatic guess of the product line from the serial's version byte.

    Grounded in the manufacturing database (RexDB.db, 809 units): the 4G modem is
    fitted ONLY on the REX03 / AIR line (all 25 REX03 units have it; 0 of 781
    REX00/01/02 units do). So the version byte is a reliable modem signal - unlike
    probing individual HW-settings bytes, which are populated on plain IMU units
    too and previously produced false 'modem present' readings.

    Every valid serial therefore resolves to a real device (never 'Unidentified').
    Unknown / future version bytes default to the non-modem ReXgen 2 body and can
    be corrected with the device-type override in the viewer; that correction is
    remembered per serial in device_type_overrides.json.
    """
    return AIR if version == 3 else REXGEN2


def _models_by_key() -> dict[str, Model]:
    return {AIR.key: AIR, REXGEN2.key: REXGEN2}


def load_model_overrides() -> dict[str, str]:
    """Return {serial: model.key} from the sidecar JSON, or {} if missing/bad."""
    try:
        with open(OVERRIDES_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError, TypeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if k and v}


def remembered_model(serial: str) -> Model | None:
    """Look up a previously saved manual override for this manufacturing serial."""
    if not serial:
        return None
    key = load_model_overrides().get(serial)
    return _models_by_key().get(key) if key else None


def save_model_override(serial: str, model: Model) -> bool:
    """Persist that `serial` should use `model` next time it is plugged in.

    Returns True when the override is already stored or was written. False if
    the serial/model is invalid or the sidecar JSON could not be written.
    """
    if not serial or model is UNKNOWN:
        return False
    overrides = load_model_overrides()
    if overrides.get(serial) == model.key:
        return True
    overrides[serial] = model.key
    try:
        with open(OVERRIDES_PATH, "w", encoding="utf-8") as fh:
            json.dump(overrides, fh, indent=2, sort_keys=True)
            fh.write("\n")
    except OSError:
        return False
    return True


def apply_remembered_model(ident: Identity) -> Identity:
    """If this serial was manually typed before, replace the version-byte guess."""
    remembered = remembered_model(ident.serial)
    if remembered is not None:
        ident.model = remembered
        ident.model_is_guess = False
    return ident


HW_LAYOUT_FALLBACK = [2, 8, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1]


@dataclass
class Identity:
    model: Model
    version_byte: int | None = None
    serial: str = ""
    firmware: str = ""
    numeric_serial: int | None = None
    partitions: int | None = None
    hw_fields: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    ready: bool = False
    # True when `model` was inferred from the version byte rather than confirmed.
    # The viewer surfaces a device-type override so the user can correct a wrong
    # guess; setting it there flips this to False.
    model_is_guess: bool = False

    @property
    def is_known(self) -> bool:
        return self.model is not UNKNOWN

    def summary(self) -> str:
        head = f"{self.model.name}"
        if self.serial:
            head += f"  [{self.serial}]"
        return head


def find_dll() -> str | None:
    for path in DLL_SEARCH:
        if os.path.isfile(path):
            return path
    # Fall back to the newest install under a ReXdesk version manager.
    if os.path.isdir(VERSION_MANAGER_ROOT):
        candidates = []
        for name in os.listdir(VERSION_MANAGER_ROOT):
            path = os.path.join(VERSION_MANAGER_ROOT, name, "RGUSBdrv.dll")
            if os.path.isfile(path):
                candidates.append((name, path))
        if candidates:
            # Version-sort so 1.2.72.0 beats 1.2.9.0.
            def key(item):
                try:
                    return tuple(int(p) for p in item[0].split("."))
                except ValueError:
                    return (0,)
            candidates.sort(key=key)
            return candidates[-1][1]
    return None


class IdentReader:
    """Minimal read-only identity reader. Opens the DLL, reads, closes."""

    def __init__(self, dll_path: str | None = None):
        bits = struct.calcsize("P") * 8
        if bits != 32:
            raise RuntimeError(
                f"{bits}-bit Python; RGUSBdrv.dll is x86. Use `py -3-32`.")
        path = dll_path or find_dll()
        if not path:
            raise RuntimeError(
                "RGUSBdrv.dll not found. Install ReXdesk or pass an explicit path.")
        self.dll_path = path
        self.dll = ctypes.CDLL(path)
        self._bind()

    def _bind(self):
        d = self.dll
        d.DeviceIsReady.restype = U8
        d.DeviceIsReady.argtypes = []
        d.DPGetSerialNumber.restype = U8
        d.DPGetSerialNumber.argtypes = [c_void_p]
        d.GetEEPROMPageFormat.restype = U8
        d.GetEEPROMPageFormat.argtypes = [U8, c_void_p]
        d.DPGetHWSettings.restype = U8
        d.DPGetHWSettings.argtypes = [c_void_p]
        d.DPGetFirmwareVersion.restype = U8
        d.DPGetFirmwareVersion.argtypes = [
            POINTER(c_ushort), POINTER(U8), POINTER(U8), POINTER(U8)]
        d.DPGetRexgenInfo.restype = U8
        d.DPGetRexgenInfo.argtypes = [POINTER(U8), POINTER(ctypes.c_uint32)]

    def is_ready(self) -> bool:
        return int(self.dll.DeviceIsReady()) > 0

    def _hw_layout(self) -> list[int]:
        buf = (U8 * 128)()
        if int(self.dll.GetEEPROMPageFormat(3, byref(buf))) == 0:
            sizes = [b for b in bytes(buf)[:24] if b]
            if sizes and sum(sizes) <= 128:
                return sizes
        return HW_LAYOUT_FALLBACK

    def read(self) -> Identity:
        ident = Identity(model=UNKNOWN)
        ident.ready = self.is_ready()
        if not ident.ready:
            ident.warnings.append(
                "DeviceIsReady() == 0 - no device, or ReXdesk holds the USB handle.")
            return ident

        # --- serial record: the primary discriminator ---
        raw_buf = (U8 * 128)()
        if int(self.dll.DPGetSerialNumber(byref(raw_buf))) == 0:
            raw = bytes(raw_buf)
            version = raw[0]
            location = raw[2]
            batch = int.from_bytes(raw[4:6], "little", signed=True)
            number = int.from_bytes(raw[6:10], "little", signed=True)
            ident.version_byte = version
            ident.serial = f"REX{version:02d}_A{location}_B{batch:03d}_SN{number:07d}"
            ident.model = model_for_version(version)
            ident.model_is_guess = True
            apply_remembered_model(ident)
        else:
            ident.warnings.append("DPGetSerialNumber failed; model unknown.")

        # --- hardware settings: read for diagnostics/display only ---
        # NB: individual HW-settings bytes are NOT used to infer the modem. They
        # are populated on plain IMU units too (verified on REX01_A1_B005_SN0002022,
        # a no-modem unit, where 5/6 of the old "modem hint" fields were set),
        # which previously produced false "modem present" readings. The modem is
        # decided by the version byte in model_for_version().
        hw_buf = (U8 * 128)()
        if int(self.dll.DPGetHWSettings(byref(hw_buf))) == 0:
            raw = bytes(hw_buf)
            offset = 0
            for index, width in enumerate(self._hw_layout()):
                if offset + width > len(raw):
                    break
                ident.hw_fields[f"hw_f{index:02d}"] = int.from_bytes(
                    raw[offset:offset + width], "little")
                offset += width

        # --- context ---
        major, minor, branch, fw_type = c_ushort(), U8(), U8(), U8()
        if int(self.dll.DPGetFirmwareVersion(
                byref(major), byref(minor), byref(branch), byref(fw_type))) == 0:
            release = ("", "A", "B", "RC")
            suffix = (release[fw_type.value] if fw_type.value < 4
                      else f"?{fw_type.value}")
            ident.firmware = (
                f"{major.value}.{minor.value}.{branch.value} {suffix}".strip())

        parts, numeric = U8(), ctypes.c_uint32()
        if int(self.dll.DPGetRexgenInfo(byref(parts), byref(numeric))) == 0:
            ident.partitions = parts.value
            ident.numeric_serial = numeric.value

        return ident


def identify(dll_path: str | None = None) -> Identity:
    return IdentReader(dll_path).read()


def main() -> int:
    try:
        ident = identify(sys.argv[1] if len(sys.argv) > 1 else None)
    except RuntimeError as exc:
        print(f"BLOCKED: {exc}")
        return 2

    print("=" * 60)
    print(f"  {ident.summary()}")
    print("=" * 60)
    print(f"  version byte   : {ident.version_byte}")
    print(f"  firmware       : {ident.firmware or 'n/a'}")
    print(f"  numeric serial : {ident.numeric_serial}")
    print(f"  partitions     : {ident.partitions}")
    print(f"  modem fitted   : {ident.model.has_modem} "
          f"({'inferred from version byte' if ident.model_is_guess else 'set'})")
    print(f"  note           : {ident.model.note}")
    if ident.hw_fields:
        fields = ", ".join(f"{k}={v}" for k, v in ident.hw_fields.items())
        print(f"  hw fields      : {fields}")
    for warning in ident.warnings:
        print(f"  WARNING        : {warning}")
    return 0 if ident.is_known else 1


if __name__ == "__main__":
    sys.exit(main())
