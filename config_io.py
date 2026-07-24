"""
config_io.py - pull / push active ReXgen configuration over USB.

Pull : DPConfigFileData(path)           -> writes binary .rxc to disk
Push : DPReconfigureFile(path, &status) -> Unicode path (proven for IMU remaps)

SendConfiguration is intentionally NOT used: on this DLL it access-violates
when called from ctypes. Orientation bench scripts all use DPReconfigureFile.

ReXdesk must be closed (exclusive USB handle).
"""

from __future__ import annotations

import ctypes
import os
import struct
import tempfile
import time
from ctypes import POINTER, byref, c_char_p, c_short, c_ubyte, c_wchar_p
from pathlib import Path

from device_ident import find_dll

U8 = c_ubyte

CONFIG_STATUS = {
    0: "Configuration OK",
    1: "Bad Config",
}


class ConfigIOError(RuntimeError):
    """USB config pull/push failed."""


def _ansi_path(path: str) -> bytes:
    """ANSI NUL-terminated path for DPConfigFileData."""
    return path.encode("mbcs") + b"\x00"


class ConfigIO:
    """Thin ctypes wrapper around DPConfigFileData / DPReconfigureFile."""

    def __init__(self, dll_path: str | None = None, dll=None):
        bits = struct.calcsize("P") * 8
        if bits != 32:
            raise ConfigIOError(
                f"{bits}-bit Python; RGUSBdrv.dll is x86. Use `py -3-32`.")
        # Prefer a dedicated CDLL load for config I/O. Sharing the live-stream
        # handle has been fine for pulls, but push is safer on a clean bind.
        path = dll_path or (getattr(dll, "_name", None) if dll else None) or find_dll()
        if not path:
            raise ConfigIOError(
                "RGUSBdrv.dll not found. Install ReXdesk or pass a path.")
        self.dll_path = path
        self.dll = ctypes.CDLL(path) if dll is None else dll
        # When the caller passes the live-session DLL, still re-bind the
        # config exports with the signatures we need.
        self._bind()

    def _bind(self) -> None:
        d = self.dll
        d.DeviceIsReady.restype = U8
        d.DeviceIsReady.argtypes = []

        if not hasattr(d, "DPConfigFileData"):
            raise ConfigIOError("DLL missing DPConfigFileData export")
        d.DPConfigFileData.restype = U8
        d.DPConfigFileData.argtypes = [c_char_p]

        if not hasattr(d, "DPReconfigureFile"):
            raise ConfigIOError("DLL missing DPReconfigureFile export")
        # CharSet.Unicode in the vendor C# binding -> c_wchar_p here.
        d.DPReconfigureFile.restype = U8
        d.DPReconfigureFile.argtypes = [c_wchar_p, POINTER(c_short)]

    def is_ready(self) -> bool:
        return self.dll.DeviceIsReady() > 0

    def wait_ready(self, timeout: float = 8.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.is_ready():
                return True
            time.sleep(0.2)
        return False

    def pull(self, out_path: str | Path | None = None) -> Path:
        """Pull the active config to `out_path` (temp file if omitted)."""
        if not self.wait_ready(5.0):
            raise ConfigIOError(
                "No ReXgen on USB (or ReXdesk still open — close it and retry)")

        if out_path is None:
            fd, name = tempfile.mkstemp(prefix="rexgen_pull_", suffix=".rxc")
            os.close(fd)
            out_path = Path(name)
        else:
            out_path = Path(out_path)

        try:
            if out_path.exists():
                out_path.unlink()
        except OSError:
            pass

        path_str = str(out_path.resolve())
        rc = int(self.dll.DPConfigFileData(_ansi_path(path_str)))
        if not out_path.is_file() or out_path.stat().st_size <= 0:
            raise ConfigIOError(
                f"DPConfigFileData failed (rc={rc}); no RXC written. "
                "Close ReXdesk, replug the logger, and retry.")
        return out_path

    def push(self, rxc_path: str | Path) -> None:
        """Push a binary .rxc via DPReconfigureFile (Unicode path)."""
        rxc_path = Path(rxc_path)
        if not rxc_path.is_file():
            raise ConfigIOError(f"RXC not found: {rxc_path}")
        if not self.wait_ready(5.0):
            raise ConfigIOError(
                "No ReXgen on USB (or ReXdesk still open — close it and retry)")

        path_str = str(rxc_path.resolve())
        status = c_short(-32768)
        try:
            # Pass a Python str; ctypes converts with c_wchar_p.
            res = int(self.dll.DPReconfigureFile(path_str, byref(status)))
        except OSError as exc:
            raise ConfigIOError(
                f"DPReconfigureFile crashed ({exc}). "
                "Stop live streaming, close ReXdesk, and retry."
            ) from exc
        if res != 0:
            raise ConfigIOError(
                f"DPReconfigureFile USB error (res={res}). "
                "Close ReXdesk and retry.")
        if status.value != 0:
            label = CONFIG_STATUS.get(status.value, f"status {status.value}")
            raise ConfigIOError(f"DPReconfigureFile rejected: {label}")

    def pull_bytes(self) -> bytes:
        path = self.pull()
        try:
            return path.read_bytes()
        finally:
            try:
                path.unlink()
            except OSError:
                pass
