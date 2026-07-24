"""
identify_device.py - READ-ONLY identity probe. Dumps every field that could
possibly distinguish one ReXgen model from another.

WHY THIS EXISTS
    Capture a full identity dump per unit so new variants can be compared with
    compare_identity.py. Model detection itself lives in device_ident.py:
    version byte 3 -> AIR, any other decoded version -> ReXgen 2 / IMU body
    (overrideable in the viewer). This probe uses the same rule.

    Do NOT use DPGetFirmwareVersionWiFi for detection: it queries a Wi-Fi
    module. The AIR is 4G, so both models return the 65533 "no module"
    sentinel. An earlier probe treated that as a discriminator and was wrong.

WHAT IT TOUCHES
    Nothing. Every call below is a read. No config is pushed, no EEPROM is
    written, no log is deleted. Safe to run on production hardware.

USAGE
    py -3-32 identify_device.py --label rexgen2
    py -3-32 identify_device.py --label air
    (or just double-click run_identify.bat, which prompts for the label)

Requires 32-bit Python and ReXdesk CLOSED (it holds an exclusive USB handle).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import sys
import time
from ctypes import POINTER, byref, c_ubyte, c_uint32, c_ushort, c_void_p
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from device_ident import model_for_version  # noqa: E402

DLL_SEARCH = (
    r"C:\Program Files (x86)\Influx Technology\ReXdesk\RGUSBdrv.dll",
    r"C:\Program Files\Influx Technology\ReXdesk\RGUSBdrv.dll",
)

U8 = c_ubyte

# EEPROM page-2 field widths that decode the manufacturing serial record.
# Proven on the bench unit; see 01_Documentation/.../dpgetrexgeninfo.md
SERIAL_LAYOUT = [2, 2, 2, 4, 10, 30]


def find_dll() -> str | None:
    for path in DLL_SEARCH:
        if os.path.isfile(path):
            return path
    return None


def ascii_field(raw: bytes) -> str:
    """Printable-ASCII prefix of a fixed-width EEPROM text field."""
    out = []
    for byte in raw:
        if 32 <= byte < 127:
            out.append(chr(byte))
        elif byte in (0, 0xFF):
            break
        else:
            break
    return "".join(out).strip()


class Probe:
    """Every read is independently guarded.

    An export that exists on the ReXgen 2 may be absent or may behave
    differently on the AIR -- that difference is itself a result worth
    recording, so a failure is captured rather than raised.
    """

    def __init__(self, dll_path: str):
        self.dll = ctypes.CDLL(dll_path)
        self.results: dict[str, object] = {}

    def _bind(self, name: str, argtypes, restype):
        try:
            fn = getattr(self.dll, name)
        except AttributeError:
            return None
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    def record(self, key: str, value):
        self.results[key] = value

    def fail(self, key: str, exc: Exception, note: str = ""):
        self.results[key] = {
            "error": f"{type(exc).__name__}: {exc}",
            "note": note or "export missing, or call raised",
        }

    # ---------------------------------------------------------------- probes

    def device_ready(self):
        try:
            fn = self._bind("DeviceIsReady", [], U8)
            if fn is None:
                return self.record("DeviceIsReady", {"error": "export not found"})
            # Sample repeatedly: the value is known to be 6 (not 1) on a healthy
            # ReXgen 2, and instability here is itself diagnostic.
            self.record("DeviceIsReady", [int(fn()) for _ in range(3)])
        except Exception as exc:
            self.fail("DeviceIsReady", exc)

    def rexgen_info(self):
        try:
            fn = self._bind("DPGetRexgenInfo", [POINTER(U8), POINTER(c_uint32)], U8)
            if fn is None:
                return self.record("DPGetRexgenInfo", {"error": "export not found"})
            parts, serial = U8(), c_uint32()
            rc = int(fn(byref(parts), byref(serial)))
            self.record("DPGetRexgenInfo", {
                "rc": rc, "partitions": parts.value, "numeric_serial": serial.value})
        except Exception as exc:
            self.fail("DPGetRexgenInfo", exc)

    def micro_type(self):
        """Bench value on the ReXgen 2 is 1. A different MCU would show here."""
        try:
            fn = self._bind("GetMicroType", [POINTER(U8)], U8)
            if fn is None:
                return self.record("GetMicroType", {"error": "export not found"})
            micro = U8()
            rc = int(fn(byref(micro)))
            self.record("GetMicroType", {"rc": rc, "micro_type": micro.value})
        except Exception as exc:
            self.fail("GetMicroType", exc)

    def firmware(self):
        try:
            fn = self._bind(
                "DPGetFirmwareVersion",
                [POINTER(c_ushort), POINTER(U8), POINTER(U8), POINTER(U8)], U8)
            if fn is None:
                return self.record("DPGetFirmwareVersion", {"error": "export not found"})
            major, minor, branch, fw_type = c_ushort(), U8(), U8(), U8()
            rc = int(fn(byref(major), byref(minor), byref(branch), byref(fw_type)))
            release = ("", "A", "B", "RC")
            suffix = release[fw_type.value] if fw_type.value < 4 else f"?{fw_type.value}"
            self.record("DPGetFirmwareVersion", {
                "rc": rc,
                "major": major.value, "minor": minor.value,
                "branch": branch.value, "fw_type": fw_type.value,
                "formatted": f"{major.value}.{minor.value}.{branch.value} {suffix}".strip(),
            })
        except Exception as exc:
            self.fail("DPGetFirmwareVersion", exc)

    def comms_module(self):
        """Record DPGetFirmwareVersionWiFi -- NOT a model discriminator.

        Both the AIR (4G) and the ReXgen 2 return major=65533 (0xFFFD): the
        call queries a Wi-Fi module, which neither product has. Kept as a probe
        so a future unit with real Wi-Fi would show up in compare_identity.py,
        but the printed verdict must not key off it.
        """
        try:
            fn = self._bind(
                "DPGetFirmwareVersionWiFi",
                [POINTER(c_ushort), POINTER(U8), POINTER(U8), POINTER(U8)], U8)
            if fn is None:
                return self.record("comms_module", {"error": "export not found"})
            major, minor, branch, fw_type = c_ushort(), U8(), U8(), U8()
            rc = int(fn(byref(major), byref(minor), byref(branch), byref(fw_type)))

            plausible = rc == 0 and 0 < major.value < 1000 and fw_type.value <= 3
            self.record("comms_module", {
                "rc": rc,
                "major": major.value, "minor": minor.value,
                "branch": branch.value, "fw_type": fw_type.value,
                "major_hex": f"0x{major.value:04X}",
                "plausible_version": plausible,
                "matches_no_wifi_sentinel": major.value == 65533,
                "interpretation": (
                    "Wi-Fi firmware answered (unexpected on AIR / ReXgen 2)"
                    if plausible
                    else "no Wi-Fi module (65533 sentinel) -- not a model signal"),
            })
        except Exception as exc:
            self.fail("comms_module", exc)

    def speculative(self, name: str):
        """Run ONE undocumented call whose signature is a guess.

        These are called with an out-pointer, which is the safe assumption: if
        the function actually takes no arguments a cdecl callee simply ignores
        the pushed argument, whereas calling a pointer-taking function with no
        arguments makes it dereference whatever was on the stack -- which
        segfaults. An earlier version of this probe did exactly that.

        Even so, these run in a throwaway subprocess (see run_speculative), so
        a crash costs one result rather than the whole run.
        """
        try:
            fn = self._bind(name, [POINTER(U8)], U8)
            if fn is None:
                return self.record(name, {"error": "export not found"})
            out = U8()
            rc = int(fn(byref(out)))
            self.record(name, {"rc": rc, "out_value": out.value,
                               "signature_assumed": "u8 fn(u8* out)"})
        except Exception as exc:
            self.fail(name, exc)

    def eeprom_pages(self):
        """Pages 0..3 raw. Page 2 carries the manufacturing serial record."""
        try:
            fn = self._bind("GetEEPROMPageFormat", [U8, c_void_p], U8)
            if fn is None:
                return self.record("eeprom_pages", {"error": "export not found"})
            pages = {}
            for page in range(4):
                buf = (U8 * 128)()
                rc = int(fn(page, byref(buf)))
                pages[f"page_{page}"] = {
                    "rc": rc,
                    "hex": bytes(buf).hex(),
                    "field_sizes_first6": list(bytes(buf[:6])),
                }
            self.record("eeprom_pages", pages)
        except Exception as exc:
            self.fail("eeprom_pages", exc)

    def serial_record(self):
        """The decoded manufacturing serial -- the model discriminator.

        Byte 0 (version) is the NN in REXnn_...: 3 = AIR, any other decoded
        value = ReXgen 2 / IMU body (same rule as model_for_version).
        """
        try:
            fn = self._bind("DPGetSerialNumber", [c_void_p], U8)
            layout_fn = self._bind("GetEEPROMPageFormat", [U8, c_void_p], U8)
            if fn is None or layout_fn is None:
                return self.record("serial_record", {"error": "export not found"})

            layout = (U8 * 128)()
            layout_rc = int(layout_fn(2, byref(layout)))
            sizes = list(bytes(layout[:6]))

            raw_buf = (U8 * 128)()
            serial_rc = int(fn(byref(raw_buf)))
            raw = bytes(raw_buf)

            entry = {
                "rc": serial_rc,
                "layout_rc": layout_rc,
                "field_sizes": sizes,
                "layout_matches_known": sizes == SERIAL_LAYOUT,
                "raw_hex": raw.hex(),
                "decoded": None,
            }

            # Decode with the known layout even if the sizes differ, so an AIR
            # with a different record still yields something comparable.
            if serial_rc == 0:
                version = raw[0]
                location = raw[2]
                batch = int.from_bytes(raw[4:6], "little", signed=True)
                number = int.from_bytes(raw[6:10], "little", signed=True)
                entry["decoded"] = {
                    "version_byte": version,
                    "location": location,
                    "batch": batch,
                    "number": number,
                    "sn_short": ascii_field(raw[10:20]),
                    "sn_long": ascii_field(raw[20:50]),
                    "formatted": f"REX{version:02d}_A{location}_B{batch:03d}_SN{number:07d}",
                }
            self.record("serial_record", entry)
        except Exception as exc:
            self.fail("serial_record", exc)

    def hw_settings(self):
        """128-byte hardware/calibration page. READ ONLY -- never written here."""
        try:
            fn = self._bind("DPGetHWSettings", [c_void_p], U8)
            if fn is None:
                return self.record("DPGetHWSettings", {"error": "export not found"})
            buf = (U8 * 128)()
            rc = int(fn(byref(buf)))
            self.record("DPGetHWSettings", {"rc": rc, "hex": bytes(buf).hex()})
        except Exception as exc:
            self.fail("DPGetHWSettings", exc)

    def log_count(self):
        try:
            fn = self._bind("DPSDLogCount", [c_void_p], U8)
            if fn is None:
                return self.record("DPSDLogCount", {"error": "export not found"})
            count = ctypes.c_short(0)
            rc = int(fn(byref(count)))
            self.record("DPSDLogCount", {"rc": rc, "log_count": count.value})
        except Exception as exc:
            self.fail("DPSDLogCount", exc)

    def export_surface(self):
        """Which of the identity-relevant exports this DLL/device pair resolves.

        The DLL is the same file either way, so this mostly confirms the binding
        set -- but a model that omits an export would show up as a difference.
        """
        names = [
            "DeviceIsReady", "DPGetRexgenInfo", "GetMicroType",
            "DPGetFirmwareVersion", "GetEEPROMPageFormat", "DPGetSerialNumber",
            "DPGetHWSettings", "DPSDLogCount", "DPConfigFileData",
            "DPUSBStartLiveData", "DPUSBGetLiveData", "DPUSBStopLiveData",
            "GetAccelerometerData", "GetGyroData", "GetIMUData",
        ]
        present = {}
        for name in names:
            present[name] = hasattr(self.dll, name)
        self.record("export_present", present)

    def active_config(self, out_path: str):
        """Pull the active config. Reveals which IMU channels the device exposes."""
        try:
            fn = self._bind("DPConfigFileData", [ctypes.c_char_p], U8)
            if fn is None:
                return self.record("active_config", {"error": "export not found"})
            rc = int(fn(out_path.encode("mbcs") + b"\x00"))
            entry = {"rc": rc, "path": out_path, "exists": os.path.isfile(out_path)}
            if entry["exists"]:
                entry["size_bytes"] = os.path.getsize(out_path)
            self.record("active_config", entry)
        except Exception as exc:
            self.fail("active_config", exc)


# Undocumented exports whose signatures are guesses. Each is run in its own
# subprocess so a bad guess cannot take the whole probe down.
SPECULATIVE = ("GetConnected", "CANBusCount", "IsDeviceLocked")


def run_speculative(dll_path: str, name: str) -> dict:
    """Call one speculative export in a throwaway subprocess."""
    import subprocess
    cmd = [sys.executable, os.path.abspath(__file__),
           "--single", name, "--dll", dll_path, "--label", "_single"]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return {"error": "timed out", "note": "call hung -- signature likely wrong"}

    if done.returncode != 0:
        return {
            "error": f"subprocess exited {done.returncode}",
            "crashed": True,
            "note": ("call crashed the process -- the assumed signature is "
                     "wrong, or the export is not callable on this device"),
        }
    for line in done.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                pass
    return {"error": "no result emitted", "stdout": done.stdout[-400:]}


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only ReXgen identity probe")
    ap.add_argument("--label", required=True,
                    help="name for this device, e.g. rexgen2 or air")
    ap.add_argument("--dll", default=None, help="path to RGUSBdrv.dll")
    ap.add_argument("--single", default=None,
                    help=argparse.SUPPRESS)  # internal: run one probe, emit JSON
    args = ap.parse_args()

    # ---- internal single-probe mode (spawned by run_speculative) ----
    if args.single:
        dll_path = args.dll or find_dll()
        if not dll_path:
            print(json.dumps({"error": "dll not found"}))
            return 2
        probe = Probe(dll_path)
        probe.speculative(args.single)
        print(json.dumps(probe.results.get(args.single, {"error": "no result"})))
        return 0

    bits = struct.calcsize("P") * 8
    print("=" * 66)
    print("ReXgen identity probe (READ-ONLY)")
    print(f"label  : {args.label}")
    print(f"python : {sys.version.split()[0]} ({bits}-bit)")
    print(f"time   : {datetime.now().isoformat(timespec='seconds')}")
    print("=" * 66)

    if bits != 32:
        print(f"\nBLOCKED: this is {bits}-bit Python. RGUSBdrv.dll is x86.")
        print("         Re-run with:  py -3-32 identify_device.py --label "
              f"{args.label}")
        return 2

    dll_path = args.dll or find_dll()
    if not dll_path:
        print("\nBLOCKED: RGUSBdrv.dll not found. Pass one with --dll, or install")
        print("         ReXdesk. Searched:")
        for path in DLL_SEARCH:
            print(f"           {path}")
        return 2
    print(f"dll    : {dll_path}\n")

    try:
        probe = Probe(dll_path)
    except OSError as exc:
        print(f"BLOCKED: could not load the DLL: {exc}")
        if getattr(exc, "winerror", None) == 193:
            print("         (architecture mismatch -- use 32-bit Python)")
        return 2

    out_dir = os.path.join(HERE, "identity")
    os.makedirs(out_dir, exist_ok=True)
    cfg_path = os.path.join(out_dir, f"{args.label}_active_config.rxc")

    out_file = os.path.join(out_dir, f"identity_{args.label}.json")

    def save():
        """Write after every stage so a crash still leaves usable evidence."""
        # Keep captures shareable: store DLL basename + install folder name,
        # not a full machine path. Config path is relative to this repo.
        dll_dir = os.path.basename(os.path.dirname(dll_path))
        payload = {
            "label": args.label,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "dll_path": os.path.join(dll_dir, os.path.basename(dll_path)),
            "dll_size": os.path.getsize(dll_path),
            "python": sys.version,
            "probes": probe.results,
        }
        # Prefer a repo-relative path for the pulled config when it lives under
        # identity/; leave other locations as basename only.
        cfg = payload["probes"].get("active_config")
        if isinstance(cfg, dict) and cfg.get("path"):
            cfg_path_stored = cfg["path"]
            try:
                cfg["path"] = os.path.relpath(cfg_path_stored, HERE)
            except ValueError:
                cfg["path"] = os.path.basename(cfg_path_stored)
        with open(out_file, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    # Known-good signatures, proven elsewhere in this repo. Safe to run inline.
    for stage in (probe.export_surface, probe.device_ready, probe.rexgen_info,
                  probe.micro_type, probe.firmware, probe.comms_module,
                  probe.serial_record, probe.eeprom_pages, probe.hw_settings,
                  probe.log_count):
        stage()
        save()

    probe.active_config(cfg_path)
    save()

    # Guessed signatures -- isolated, so a crash costs one result, not the run.
    print("  probing undocumented exports (isolated)...")
    for name in SPECULATIVE:
        result = run_speculative(dll_path, name)
        probe.record(name, result)
        flag = "crashed" if result.get("crashed") else (
            "ok" if "rc" in result else result.get("error", "?"))
        print(f"    {name:<22} {flag}")
        save()

    ready = probe.results.get("DeviceIsReady")
    if isinstance(ready, list) and not any(ready):
        print("WARNING: DeviceIsReady returned 0 on every sample.")
        print("         Either no device is attached, or ReXdesk is still running")
        print("         and holding the exclusive USB handle. Close it and re-run.\n")

    save()

    # ------------------------------------------------------------- summary
    print("-" * 66)
    print("HEADLINE FIELDS (these are what tell the models apart)")
    print("-" * 66)

    def show(label, value):
        print(f"  {label:<26} {value}")

    serial = probe.results.get("serial_record") or {}
    decoded = serial.get("decoded") if isinstance(serial, dict) else None
    if decoded:
        show("serial version byte", decoded["version_byte"])
        show("serial formatted", decoded["formatted"])
        show("sn_short / sn_long", f"{decoded['sn_short']!r} / {decoded['sn_long']!r}")
    else:
        show("serial record", "NOT DECODED (see JSON)")

    micro = probe.results.get("GetMicroType") or {}
    if isinstance(micro, dict):
        show("micro type", micro.get("micro_type", "n/a"))
    firmware = probe.results.get("DPGetFirmwareVersion") or {}
    if isinstance(firmware, dict):
        show("firmware", firmware.get("formatted", "n/a"))
    info = probe.results.get("DPGetRexgenInfo") or {}
    if isinstance(info, dict):
        show("numeric serial", info.get("numeric_serial", "n/a"))
        show("partitions", info.get("partitions", "n/a"))
    hw = probe.results.get("DPGetHWSettings") or {}
    if isinstance(hw, dict) and "hex" in hw:
        show("hw settings (first 32B)", hw["hex"][:64])

    # ------------------------------------------------- model verdict
    print()
    print("-" * 66)
    print("MODEL VERDICT  (serial version byte -- same rule as device_ident)")
    print("-" * 66)

    if decoded and decoded.get("version_byte") is not None:
        version = decoded["version_byte"]
        model = model_for_version(version)
        show("serial version byte", version)
        show("model", model.name)
        show("note", model.note)
        if version == 3:
            print(f"\n  >>> {model.name}  (version byte 3 = AIR / modem line)")
        else:
            print(f"\n  >>> {model.name}  (non-3 version byte -> non-modem body; "
                  "correct with the viewer device dropdown if wrong)")
    else:
        print("  serial record not decoded -- see JSON")

    # Wi-Fi query is recorded for diffs, but never used for the verdict.
    comms = probe.results.get("comms_module") or {}
    if isinstance(comms, dict) and "major" in comms:
        print()
        show("Wi-Fi fw major", f"{comms['major']}  ({comms['major_hex']})")
        show("Wi-Fi note", comms.get("interpretation", "n/a"))

    if decoded and decoded.get("formatted") == "REX03_A1_B014_SN0003905":
        print()
        print("  !! This serial is the recorded ReXgen AIR bench unit")
        print("     (REX03 = version byte 3 = AIR). Older docs that labelled")
        print("     it ReXgen 2 / IMU were wrong.")

    print()
    print("-" * 66)
    print(f"Full dump written to:\n  {out_file}")
    print()
    print("NEXT: run on another unit with a different --label, then")
    print("      compare_identity.py the two JSON files to confirm or")
    print("      extend the version-byte rule.")
    print("-" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
