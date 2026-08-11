"""
viewer.py - ReXgen orientation viewer.

Detects which ReXgen model is attached, draws a low-poly 3D mesh of it, and
rotates that mesh live from the device's own IMU so the current axis mapping is
visible at a glance.

    py -3-32 viewer.py            (or double-click run_viewer.bat)

Requires 32-bit Python, tkinter, and ReXdesk CLOSED.

DESIGN NOTE FOR THE EMBEDDED PORT
    The DLL is polled on a worker thread and samples reach the UI through a
    Queue; tkinter is touched only from the main thread. mesh3d.py has no
    tkinter import at all -- it only emits create_polygon/create_line/
    create_text calls -- so retargeting the render at another canvas means
    reimplementing three methods, not rewriting the maths.
"""

from __future__ import annotations

import datetime
import logging
import math
import os
import queue
import struct
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import ttk

import ctypes
from ctypes import c_ubyte

import mesh3d
from config_io import ConfigIO, ConfigIOError
from device_ident import (AIR, REXGEN2, IdentReader, Identity, find_dll,
                          save_model_override)
from imu_rxc import (CONVENTION_ADDS, CONVENTION_SUBTRACTS, DEFAULT_X_FACE,
                     DEFAULT_Y_FACE, DEFAULT_Z_FACE,
                     FACE_CODES, FRAME_CODES, ImuChannels, ImuMapping,
                     build_auto_mapping, calibration_deltas,
                     decode_imu_channels, decode_imu_mapping, detect_mount_up,
                     ensure_imu_mapping_block,
                     infer_apply_convention, mapping_from_fields,
                     mapping_preview_matrix, mapping_to_fields,
                     mappings_match, patch_imu_mapping, remap_active,
                     remapped_accel_to_case, resolved_faces, transform_vec,
                     validate_mapping)
from live_imu import (ChannelStats, LiveSession, name_channels,
                      resolve_attitude, resolve_axes, yaw_uid_from_names)

# The GPU path is optional. If PyOpenGL/pyopengltk are missing, or no FBX model
# is present, the viewer silently stays on the dependency-free Tk renderer --
# the tool must still run on a locked-down bench PC with no pip installs.
try:
    import fbx_loader
    import gl_render
    _GL_IMPORT_ERROR = None
except Exception as _exc:                             # noqa: BLE001
    fbx_loader = gl_render = None
    _GL_IMPORT_ERROR = f"{type(_exc).__name__}: {_exc}"

# Detailed models, looked up next to this file and then in Downloads. Several
# filenames are accepted per device so a re-export under a slightly different
# name does not silently drop the tool back to the primitive mesh.
MODEL_FILES = {
    "air": ("Air_low.fbx", "ReXgen_Air.fbx", "Air.fbx"),
    "rexgen2": ("Rexgen2_IMU.fbx", "Rexgen2_low.fbx", "ReXgen2.fbx"),
}
MODEL_SEARCH = (
    os.path.dirname(os.path.abspath(__file__)),
    os.path.join(os.path.expanduser("~"), "Downloads"),
)

# Per-model orientation correction, degrees about X, Y, Z. Use when an export's
# axes do not line up with the IMU frame (+X along the body toward the
# connector, +Y across, +Z out of the top face). Dial a value in live with the
# arrow keys, then record it here.
MODEL_ROTATION = {
    # GEOMETRY ONLY. This rotates the enclosure mesh from the FBX's own axes
    # into the enclosure/face frame the faces, nav cube and arrows use. It must
    # NOT be applied to accel: getting to that frame from the stream is
    # accel_stream_to_case's job, and rotating both sides cancels out, leaving
    # a mesh that can be wrong with no way to dial it right.
    #
    # AIR: Air_low.fbx has its long axis on X with BOTH FAKRA at +X (blue -Y,
    # red +Y) and the vehicle connector at -X. The face frame puts +X at the
    # connector end (FRONT, same convention as the ReXgen 2), so the model
    # needs turning end-for-end: 180 deg about Z, which also swaps red/blue.
    #
    # The -90 that used to sit here is real but belongs to the chip, not the
    # FBX -- it is CHIP_MOUNT below. Applied to the mesh it put the model 90
    # deg out whenever the accel path was right.
    #
    # AIR Accel X/Y/Z is the dedicated ICM-20600; bench flat (logo up) reads
    # Z~+1. The Ublox M8U frame on AIR is NOT that stream -- it is shown as an
    # optional dotted overlay (same X, flipped Y and Z). ReXgen 2 has no
    # Ublox; do not invent a second frame there.
    "air": (0.0, 0.0, 180.0),
    # ReXgen 2 needs no correction -- confirmed by the three-pose test
    # (+X out the ribbed end, +Y left, +Z out the sticker face).
    "rexgen2": (0.0, 0.0, 0.0),
}

# Rotation from the IMU CHIP axes into the enclosure/face frame, per model.
#
# The logger only applies this when a real face remap is configured. With
# DEFAULT (or one face DEFAULT) it skips the face pipeline entirely and streams
# raw chip axes, so the host has to apply the mount itself -- see
# accel_stream_to_case.
#
# AIR: measured on REX03_A1_B014_SN0004248. With DEFAULT set, lifting the
# connector end tilts Accel +Y, but the connector is the FRONT (+X) face, so
# the chip sits -90 deg about Z from the enclosure. ReXgen 2: chip and
# enclosure agree (+X out the ribbed/connector end), so identity.
CHIP_MOUNT = {
    "air": (0.0, 0.0, -90.0),
    "rexgen2": (0.0, 0.0, 0.0),
}


def find_model(model_key: str) -> str | None:
    """First existing candidate for `model_key`, searched by folder then name."""
    names = MODEL_FILES.get(model_key) or ()
    for folder in MODEL_SEARCH:
        for name in names:
            candidate = os.path.join(folder, name)
            if os.path.isfile(candidate):
                return candidate
    return None


def model_names(model_key: str) -> str:
    return " / ".join(MODEL_FILES.get(model_key) or ("model",))

# ---- palette ----------------------------------------------------------
# Neutral grey shell (Blender-style), with each device adopting its Influx
# product colour (PRODUCT_* below) as its identity + interaction accent.
BG = "#303030"      # editor background (neutral grey)
PANEL = "#3d3d3d"   # panel / region / fields / table
HEADER = "#232323"  # top header bar (darker than the editor)
VHEAD = "#282828"   # 3D-viewport header strip (Blender-style, sits on the view)
ACTIVE = "#4772b3"  # toggle-ON highlight behind an icon (Blender select blue)
HOVER = "#4a4a4a"   # subtle raise on hover (matches the ttk button hover)
FG = "#e6e9ef"      # primary text
MUTED = "#a1a1a1"   # secondary text
PRIMARY = "#4FA31A"  # Influx green -- reserved for the brand kicker/logo
WARN = "#f5a25d"
GOOD = "#6ed08a"
BAD = "#e06d6d"

# Product identity colours (Influx brand, 400 UI stops).
PRODUCT_AIR = "#3555D4"     # Cornflower Blue -- REXGEN Air, REXBRIDGE
PRODUCT_REXGEN = "#CCA800"  # Mikado Yellow  -- REXGEN, REXGEN 2, REBEL
ACCENT = PRODUCT_AIR        # fallback accent; per-device value is self.accent


def product_color(model) -> str:
    """Brand product colour for a device: the AIR is Cornflower Blue, every
    other ReXgen is Mikado Yellow."""
    return PRODUCT_AIR if getattr(model, "has_modem", False) else PRODUCT_REXGEN


def on_accent(bg_hex: str) -> str:
    """Legible text colour for a filled product-colour chip: dark on the
    light Mikado Yellow, brand light-grey on the darker blues."""
    r, g, b = (int(bg_hex[i:i + 2], 16) for i in (1, 3, 5))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#091512" if luminance > 140 else FG

# ---- typography -------------------------------------------------------
# One sans family (Segoe UI) for labels and headings, one mono (Consolas)
# for aligned numeric readouts -- both ship with Windows. A single small,
# uniform scale, Blender-style, in place of the previous ad-hoc mix of
# eight different sizes. Change a role here and it changes everywhere.
UI = "Segoe UI"
MONO = "Consolas"

F_TINY    = (UI, 8)             # dense secondary labels
F_TINY_B  = (UI, 8, "bold")     # dense headers
F_LABEL   = (UI, 9)             # standard label
F_HEAD    = (UI, 10, "bold")    # section / panel / overlay header
F_TITLE   = (UI, 11, "bold")    # model / badge title
F_SPLASH  = (UI, 15, "bold")    # waiting-splash headline

M_TINY    = (MONO, 8)           # dense numeric
M_LABEL   = (MONO, 9)           # standard numeric / identity string
M_VALUE   = (MONO, 13)          # readout value
M_VALUE_B = (MONO, 13, "bold")  # readout value, emphasised
M_SPLASH  = (MONO, 22, "bold")  # waiting-splash glyph

# Light display smoothing only. Channel readouts stay raw; the mesh / arcs /
# attitude readout get a soft spike gate + EMA so single-sample glitches and
# high-frequency jitter do not dominate. Keep alpha high enough that real
# hand tilts still feel immediate -- this is not a heavy low-pass.
DISPLAY_SMOOTH_ALPHA = 0.32       # weight on new sample (1.0 = raw)
SPIKE_MAX_DEG = 20.0              # max angle step accepted per UI tick
SPIKE_MAX_G = 0.28                # max accel-component step per UI tick


# --------------------------------------------------------------- debug log

# One log, next to this file, TRUNCATED on every launch. Deliberately not
# rotated or timestamped into separate files: the point is a single current
# trace for diagnosing the session you are in, not an archive that accumulates.
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "viewer_debug.log")
LOG_SNAPSHOT_SECONDS = 2.0      # periodic state dump; events log immediately

# Hard ceiling so a session left running overnight cannot fill the disk. At
# roughly 1.4 MB/hour of snapshots this is about three hours of detail; past it
# the periodic dump stops but EVENTS (device swaps, re-resolutions, errors)
# keep logging, because those are the parts worth having.
LOG_MAX_BYTES = 5 * 1024 * 1024

log = logging.getLogger("rexgen.viewer")


def setup_log() -> str:
    """Open a fresh log, discarding the previous run's."""
    # One FileHandler on the parent logger; viewer + live_imu both propagate.
    parent = logging.getLogger("rexgen")
    parent.setLevel(logging.DEBUG)
    for handler in list(parent.handlers):
        parent.removeHandler(handler)
        handler.close()
    for name in ("rexgen.viewer", "rexgen.live_imu"):
        lg = logging.getLogger(name)
        for old in list(lg.handlers):
            lg.removeHandler(old)
            # Do not close here: older runs may have shared one FileHandler.
        lg.setLevel(logging.DEBUG)
        lg.propagate = True
    handler = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter(
        "%(asctime)s.%(msecs)03d  %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S"))
    parent.addHandler(handler)
    parent.propagate = False

    log.info("=== ReXgen Orientation Viewer ===")
    log.info("python      : %s (%d-bit)", sys.version.split()[0],
             struct.calcsize("P") * 8)
    log.info("started     : %s", datetime.datetime.now().isoformat(
        timespec="seconds"))
    log.info("log         : %s (recreated each launch)", LOG_PATH)
    return LOG_PATH


def gravity_angles(ax: float, ay: float, az: float) -> tuple[float, float]:
    """Pitch/roll in degrees from an accelerometer triple.

    Identical to validator_core.gravity_angles() so this viewer agrees with the
    existing orientation validation toolchain.

    Pitch is principal-range [-90, +90]. Past vertical that folds back and the
    surplus appears as a ~180 deg jump in roll -- see unwrap_pitch_roll().
    """
    pitch = math.degrees(math.atan2(ax, math.sqrt(ay * ay + az * az)))
    roll = math.degrees(math.atan2(ay, az))
    return pitch, roll


def _norm180(degrees: float) -> float:
    """Wrap to (-180, 180]."""
    return (degrees + 180.0) % 360.0 - 180.0


def euler_matrix(degrees: tuple) -> tuple | None:
    """XYZ-Euler rotation as a mesh3d Mat3, or None when there is nothing to do.

    Same convention as gl_render._rotation_matrix, so the mesh baked on the GPU
    and any host-side vector rotation agree.
    """
    rx, ry, rz = degrees
    if all(abs(a) < 1e-9 for a in (rx, ry, rz)):
        return None
    return mesh3d.mat_mul(
        mesh3d.rot_z(rz), mesh3d.mat_mul(mesh3d.rot_y(ry), mesh3d.rot_x(rx)))


def accel_stream_to_case(accel: tuple, device_mapping: ImuMapping | None,
                         chip_mount: tuple = (0.0, 0.0, 0.0)) -> tuple:
    """Live USB accel -> enclosure/case frame, undoing what the logger applied.

    THE STREAM IS NOT RAW. The logger applies IMUXPlusFace/IMUZPlusFace to the
    accelerometer channels, not just to the Orient channels. Measured on
    REX03_A1_B014_SN0004248 (fw 3.89.10 RC) lying flat with BACK/RIGHT/FLU on
    the device: Accel = (-0.009, -1.015, -0.022), i.e. 1 g on -Y, which a
    board-mounted chip cannot produce while the board is horizontal. Undoing
    the remap gives (0.009, 0.022, 1.015) -- flat, up face TOP.

    An earlier bench check concluded the opposite ("changing Z Plus Face left
    Accel Z at +1 g"). It changed Z Plus Face only, leaving X Plus Face at
    DEFAULT -- and either face DEFAULT disables the remap outright
    (orientation_basis), so the firmware was not remapping anything and the
    stream could not have moved.

    TWO CASES, because the logger is not symmetric about this:

    * remap configured -> the stream came out of the face pipeline, which has
      already accounted for how the chip sits in the box. Undoing the mapping
      lands directly in the enclosure frame.
    * DEFAULT (or one face DEFAULT) -> the pipeline is skipped and the raw chip
      axes are streamed, mount and all, so CHIP_MOUNT has to be applied here.

    Same device, flat, proves it: BACK/RIGHT streams 1 g on -Y, DEFAULT streams
    1 g on +Z. Miss the second case and the model tilts 90 deg out on a
    default-configured AIR (lift the connector, the LEFT face rises).

    Pass the mapping the LOGGER currently holds, not the edited UI one.
    """
    if device_mapping is not None and remap_active(device_mapping):
        return remapped_accel_to_case(device_mapping, accel)
    mount = euler_matrix(chip_mount)
    if mount is None:
        return accel
    return transform_vec(mount, accel)


def unwrap_pitch_roll(pitch: float, roll: float,
                      prev_pitch: float | None = None,
                      prev_roll: float | None = None) -> tuple[float, float]:
    """Lift principal Euler into a continuous pitch through +/-90.

    Standard pitch/roll (device Orient channels and gravity_angles) keep pitch
    in [-90, +90]. Tip past vertical and the SAME attitude is reported with
    pitch folding back toward 0 and roll jumping by ~180 -- the flip in
    viewer_debug.log. The other Euler representation of that attitude is:

        pitch' =  180 - pitch   (pitch >= 0)
        pitch' = -180 - pitch   (pitch <  0)
        roll'  = roll + 180

    Pick whichever candidate is closest to the previous continuous frame so a
    pure pitch-over reads ...88, 90, 95, 100... instead of ...88, 90, 85 + R180.

    Pitch is weighted much more than roll: roll's +/-180 wrap makes the
    short-arc roll distance look tiny (5 deg -> -180 is only ~5 deg of wrap)
    so an unweighted score wrongly keeps the folded principal form.
    """
    alt_pitch = (180.0 - pitch) if pitch >= 0.0 else (-180.0 - pitch)
    alt_roll = _norm180(roll + 180.0)
    principal = (pitch, _norm180(roll))
    alternate = (alt_pitch, alt_roll)
    if prev_pitch is None or prev_roll is None:
        return principal

    def drift(candidate: tuple[float, float]) -> float:
        return (abs(_angle_delta(prev_pitch, candidate[0])) * 4.0
                + abs(_angle_delta(prev_roll, candidate[1])))

    return alternate if drift(alternate) < drift(principal) else principal


def continuous_gravity_angles(ax: float, ay: float, az: float,
                              prev_pitch: float | None = None
                              ) -> tuple[float, float]:
    """Pitch/roll from accel with pitch free to pass +/-90.

    pitch = atan2(ax, az) spans (-180, 180], so a pure pitch-over keeps
    climbing instead of folding at vertical. Roll uses the gravity component
    orthogonal to that pitch so it stays near 0 through the tip (atan2(ay, az)
    would jump to +/-180 there and recreate the flip).
    """
    pitch = math.degrees(math.atan2(ax, az))
    if prev_pitch is not None:
        pitch = prev_pitch + _angle_delta(prev_pitch, pitch)
    roll = math.degrees(math.atan2(ay, math.hypot(ax, az)))
    return pitch, roll


def _angle_delta(prev: float, new: float) -> float:
    """Shortest signed degree delta, handling the ±180 wrap."""
    return (new - prev + 180.0) % 360.0 - 180.0


def _clamp_angle_step(prev: float, new: float, max_step: float) -> float:
    delta = _angle_delta(prev, new)
    if abs(delta) > max_step:
        delta = math.copysign(max_step, delta)
    return prev + delta


def _ema_angle(prev: float, new: float, alpha: float) -> float:
    return prev + alpha * _angle_delta(prev, new)


def _clamp_step(prev: float, new: float, max_step: float) -> float:
    delta = new - prev
    if abs(delta) > max_step:
        return prev + math.copysign(max_step, delta)
    return new


def _ema_scalar(prev: float, new: float, alpha: float) -> float:
    return prev + alpha * (new - prev)


class Poller(threading.Thread):
    """Polls the live stream on a worker thread and queues decoded samples."""

    # How long stop() waits for the USB worker to leave DPUSB* calls.
    # Racing IdentReader / ConfigIO while this thread is still inside the
    # DLL wedges the handle (rc=6, permanent no-frames).
    JOIN_TIMEOUT = 5.0

    def __init__(self, dll, out: queue.Queue, *, aggressive_clean: bool = False):
        super().__init__(daemon=True)
        self.dll = dll
        self.out = out
        self._stop = threading.Event()
        self.error: str | None = None
        # Stronger USB pre-clean after a config change. passes=2 + longer
        # settle matches the wedged-session recovery path in live_imu.
        self.aggressive_clean = aggressive_clean

    def run(self) -> None:
        try:
            session = LiveSession(self.dll)
            if self.aggressive_clean:
                session.start(settle=1.0, passes=2)
            else:
                session.start()
            try:
                self.out.put(("started", session.start_rc))
                while not self._stop.is_set():
                    samples = session.poll()
                    if samples:
                        # Occasional density breadcrumb for high-rate configs.
                        if (session.last_drain_reads > 1
                                or session.last_byte_count >= 400):
                            log.debug(
                                "live drain reads=%d byte_count=%d samples=%d",
                                session.last_drain_reads,
                                session.last_byte_count, len(samples))
                        self.out.put(("data", samples))
                    else:
                        # Yield briefly; polling flat-out starves the UI thread.
                        self._stop.wait(0.002)
            finally:
                session.stop()
        except Exception as exc:                      # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            self.out.put(("error", self.error))

    def _alive(self) -> bool | None:
        """is_alive() that survives a dead OS thread handle.

        Python 3.14 raises RuntimeError from the thread handle once the OS
        thread is gone. None means "cannot tell" -- treat as stopped.
        """
        try:
            return self.is_alive()
        except RuntimeError:
            return None

    def stop(self, join_timeout: float | None = None) -> None:
        """Signal the worker to exit and wait until the live session is gone.

        Joining matters: starting a new LiveSession (or IdentReader) while the
        old thread is still inside DPUSBStopLiveData races the USB handle and
        reproduces the 'rc=0 but no frames' failure mode.

        NOTHING here may raise. Send calls this to free the handle, so an
        escaping RuntimeError aborts the send before the push is scheduled and
        leaves the panel disabled with the stream already stopped -- the app
        looks frozen and the USB dead, with only a console traceback to say
        why.
        """
        if join_timeout is None:
            join_timeout = self.JOIN_TIMEOUT
        self._stop.set()
        if threading.current_thread() is self:
            return
        alive = self._alive()
        if alive is None:
            log.warning("poller is_alive() failed; treating as stopped")
            return
        if not alive:
            return
        try:
            self.join(timeout=join_timeout)
        except RuntimeError:
            # Dead handle again ("Failed joining thread"). The stop flag is
            # set and the worker closes its session on the way out, so the
            # handle still gets released.
            log.warning("poller join failed; treating as stopped")
            return
        if self._alive():
            log.error("poller still alive after %.1fs join - USB handle busy",
                      join_timeout)


# ---- viewport-header widgets ------------------------------------------
# Blender-style icon toggles for the 3D viewport header. Every icon is drawn
# natively on a small Canvas by a paint function -- no image assets, no font
# glyphs (the bench PC's fonts are not guaranteed), and it stays crisp at any
# DPI. This is the same native-drawing approach as the Influx logomark in the
# app header.

# Each icon paints inside a fixed 12px box whose top-left is (PAD, PAD) on a
# BTN_SIZE canvas, so all icons share one optical size and centre.
BTN_SIZE = 26
_PAD = 7                 # margin from the button edge to the icon box
_I0 = _PAD               # icon box left / top
_I1 = BTN_SIZE - _PAD    # icon box right / bottom (== 19 for a 26px button)
_IC = BTN_SIZE / 2       # icon box centre


def _icon_pause(cv: tk.Canvas, color: str) -> None:
    """Two bars -- 'freeze the stream'."""
    cv.create_rectangle(_I0 + 1, _I0, _I0 + 3, _I1, fill=color, outline="")
    cv.create_rectangle(_I1 - 3, _I0, _I1 - 1, _I1, fill=color, outline="")


def _icon_play(cv: tk.Canvas, color: str) -> None:
    """Right-pointing triangle -- 'resume the stream'."""
    cv.create_polygon(_I0 + 1, _I0, _I0 + 1, _I1, _I1, _IC,
                      fill=color, outline="")


def _icon_grid(cv: tk.Canvas, color: str) -> None:
    """A 3x3 hatch -- the ground grid."""
    for f in (1 / 3, 2 / 3):
        x = _I0 + (_I1 - _I0) * f
        y = _I0 + (_I1 - _I0) * f
        cv.create_line(x, _I0, x, _I1, fill=color)
        cv.create_line(_I0, y, _I1, y, fill=color)
    cv.create_rectangle(_I0, _I0, _I1, _I1, outline=color)


def _icon_arc(cv: tk.Canvas, color: str) -> None:
    """A protractor: two radii from a corner and the arc joining their ends
    -- the firmware attitude arcs."""
    ox, oy = _I0, _I1                                  # origin bottom-left
    r = _I1 - _I0
    # Arc bbox is centred on the origin so the quarter-circle sweeps through
    # the ends of the two radii, inside the icon box.
    cv.create_arc(ox - r, oy - r, ox + r, oy + r,
                  start=0, extent=90, style="arc", outline=color)
    cv.create_line(ox, oy, ox + r, oy, fill=color)     # base radius (right)
    cv.create_line(ox, oy, ox, oy - r, fill=color)     # upright radius (up)


def _icon_triad(cv: tk.Canvas, color: str) -> None:
    """Three axes from a common origin, dotted -- the Ublox triad overlay."""
    ox, oy = _I0, _I1                                  # origin bottom-left
    cv.create_line(ox, oy, ox, _I0, fill=color, dash=(2, 1))       # up
    cv.create_line(ox, oy, _I1, oy, fill=color, dash=(2, 1))       # right
    cv.create_line(ox, oy, _I1 - 1, _I0 + 1, fill=color, dash=(2, 1))  # depth


def _icon_gpu(cv: tk.Canvas, color: str) -> None:
    """A chip with pins -- the active renderer (GPU vs software)."""
    a, b = _I0 + 2, _I1 - 2
    cv.create_rectangle(a, a, b, b, outline=color)
    cv.create_rectangle(a + 3, a + 3, b - 3, b - 3, outline=color)
    for f in (1 / 3, 2 / 3):                           # pins on all four sides
        p = a + (b - a) * f
        cv.create_line(p, _I0 - 1, p, a, fill=color)
        cv.create_line(p, b, p, _I1 + 1, fill=color)
        cv.create_line(_I0 - 1, p, a, p, fill=color)
        cv.create_line(b, p, _I1 + 1, p, fill=color)


def _icon_cube(cv: tk.Canvas, color: str) -> None:
    """A wireframe cube -- the device model, next to the device dropdown."""
    d = 3
    a, b = _I0 + 1, _I1 - d
    cv.create_rectangle(a, a + d, b, b + d, outline=color)          # front face
    cv.create_line(a, a + d, a + d, a, fill=color)                  # top-left
    cv.create_line(b, a + d, b + d, a, fill=color)                  # top-right
    cv.create_line(a + d, a, b + d, a, fill=color)                  # top edge
    cv.create_line(b + d, a, b + d, b, fill=color)                  # right edge


class _Tooltip:
    """A small delayed hover label -- icons need a name on first encounter.

    A Toplevel (not a child widget), so it composites over anything including
    the OpenGL frame, and never fights the view for layout.
    """

    def __init__(self, widget: tk.Widget, text: str, delay: int = 500):
        self.widget = widget
        self.text = text
        self.delay = delay
        self._after: str | None = None
        self._tip: tk.Toplevel | None = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<Button-1>", self._hide, add="+")

    def set_text(self, text: str) -> None:
        self.text = text
        if self._tip is not None:          # refresh a visible tip in place
            self._hide()

    def _schedule(self, _event=None) -> None:
        self._cancel()
        self._after = self.widget.after(self.delay, self._show)

    def _cancel(self) -> None:
        if self._after is not None:
            try:
                self.widget.after_cancel(self._after)
            except tk.TclError:
                pass
            self._after = None

    def _show(self) -> None:
        if self._tip is not None or not self.text:
            return
        try:
            x = self.widget.winfo_rootx()
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        except tk.TclError:
            return
        self._tip = tk.Toplevel(self.widget)
        self._tip.wm_overrideredirect(True)
        self._tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self._tip, text=self.text, bg=HEADER, fg=FG,
                 font=F_TINY, padx=6, pady=2, bd=0).pack()

    def _hide(self, _event=None) -> None:
        self._cancel()
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None


class IconButton(tk.Canvas):
    """Flat, Blender-style viewport-header button with a native-drawn icon.

    Supports a persistent on/off ``active`` state (fills with the select-blue
    highlight), a hover lift, a disabled state, and a tooltip. The icon is a
    paint function so a single button can swap glyphs (Freeze <-> Resume).
    """

    def __init__(self, parent, paint, command, *, tooltip: str = "",
                 bg: str = VHEAD):
        super().__init__(parent, width=BTN_SIZE, height=BTN_SIZE, bg=bg,
                         highlightthickness=0, bd=0, takefocus=0)
        self._paint = paint
        self._command = command
        self._base_bg = bg
        self._active = False
        self._enabled = True
        self._hover = False
        # Bind our own handlers first: a plain bind() replaces existing bindings
        # for a sequence, so the tooltip (which adds with "+") must be attached
        # afterwards or its Enter/Leave/Click handlers would be wiped out.
        self.bind("<Button-1>", self._on_click)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self._tip = _Tooltip(self, tooltip) if tooltip else None
        self._render()

    # -- public state ---------------------------------------------------
    def set_active(self, active: bool) -> None:
        if active != self._active:
            self._active = active
            self._render()

    def set_enabled(self, enabled: bool) -> None:
        if enabled != self._enabled:
            self._enabled = enabled
            self._render()

    def set_paint(self, paint) -> None:
        self._paint = paint
        self._render()

    def set_tooltip(self, text: str) -> None:
        if self._tip is not None:
            self._tip.set_text(text)

    # -- events ---------------------------------------------------------
    def _on_click(self, _event=None):
        if self._enabled and self._command is not None:
            self._command()

    def _on_enter(self, _event=None):
        self._hover = True
        self.configure(cursor="hand2" if self._enabled else "arrow")
        self._render()

    def _on_leave(self, _event=None):
        self._hover = False
        self._render()

    # -- drawing --------------------------------------------------------
    def _render(self) -> None:
        self.delete("all")
        if not self._enabled:
            fill, icon = self._base_bg, "#5a5a5a"
        elif self._active:
            fill = ACTIVE
            icon = "#ffffff"
        elif self._hover:
            fill, icon = HOVER, FG
        else:
            fill, icon = self._base_bg, MUTED
        if fill != self._base_bg:
            self.create_rectangle(1, 1, BTN_SIZE - 1, BTN_SIZE - 1,
                                  fill=fill, outline="")
        self._paint(self, icon)


class ViewerApp:
    def __init__(self, root: tk.Tk, ident: Identity, dll,
                 model_override: str | None = None,
                 dll_path: str | None = None):
        self.root = root
        self.ident = ident
        self.dll = dll
        self.dll_path = dll_path or find_dll()
        # Hot-swap watch state.
        self._last_sample_count = 0
        self._quiet_since = None
        self._reidentifying = False
        self._ever_streamed = False
        self._stream_restarts = 0
        self._poller_wait_tries = 0
        self._stream_t0 = time.monotonic()
        self.device_ready = bool(ident.ready)
        self.waiting_frame = None
        self._last_texture_report = None
        self._log_capped = False
        self.queue: queue.Queue = queue.Queue()
        self.stats: dict[int, ChannelStats] = {}
        self.axes: tuple[int, int, int] | None = None
        self.axis_source = "waiting for data"
        self.attitude_channels = None
        self.channel_names: dict[int, str] = {}
        self.smoothed = (0.0, 0.0)
        self._filt_angles = None          # FW (roll, pitch, yaw) after display filter
        self._filt_accel = None           # accel triple after display filter
        self._host_filt_pr = None         # host continuous (pitch, roll)
        self._host_pr = (0.0, 0.0)
        self._fw_yaw = None
        self._prev_mesh_attitude = None
        self.frozen = False
        self.show_grid = True
        self.show_arcs = True
        self.show_ublox_axes = False   # AIR only; dotted Ublox triad
        self.show_nav_cube = True      # labelled orientation cube (corner)
        self.sample_count = 0

        # Active RXC + IMU remapping (pulled from the logger; only this block
        # is patched on Send). None until a successful pull; missing block 44
        # is injected locally so remapping can still be sent.
        self._pulled_rxc: bytes | None = None
        self._imu_mapping: ImuMapping | None = None
        # True when we appended an IMU_CONFIGURATION that is not yet on device.
        self._imu_block_injected = False
        # Mapping currently loaded on the logger (drives live-accel→mesh).
        # Edited dropdowns may differ until Send succeeds.
        self._device_imu_mapping: ImuMapping | None = None
        # Accel/gyro/orient UIDs from the pulled RXC (ReXdesk source of truth).
        self._rxc_channels: ImuChannels | None = None
        self._imu_dirty = False
        self._imu_busy = False
        # Live state shared between the auto-detect dialog and its preview.
        self._auto_ctx: dict | None = None
        # Parked readings taken just before a send, and the pending check that
        # scores them against the readings after it (see _calibration_baseline).
        self._imu_calib_check: dict | None = None
        self._imu_calib_after: str | None = None

        # After a config push the logger often needs many seconds before USB
        # live frames return. Suppress quiet-watch re-identify until then.
        self._stream_grace_until = 0.0

        # Kick USB streaming before FBX/UI work so the device can prime while
        # the window builds (ReXdesk feels instant partly for this reason).
        self.poller = Poller(dll, self.queue)
        if self.device_ready:
            self.poller.start()

        self.mesh = mesh3d.device_mesh(ident.model.key)

        # Renderer selection. The GPU path needs both the libraries and a model
        # file; either missing falls back to the software renderer.
        # An explicit --model wins over the per-device lookup. Needed when you
        # want to preview a model for a device that is not the one attached.
        self.model_path = model_override or find_model(ident.model.key)
        self.model_is_override = bool(
            model_override and model_override != find_model(ident.model.key))
        self.gl_mesh = None
        self.gl_error = _GL_IMPORT_ERROR
        if gl_render is not None and self.model_path:
            try:
                self.gl_mesh = fbx_loader.load(self.model_path)
            except Exception as exc:                  # noqa: BLE001
                self.gl_error = f"{type(exc).__name__}: {exc}"
        elif gl_render is not None and not self.model_path:
            self.gl_error = (f"no {model_names(ident.model.key)} found next to "
                             "viewer.py or in Downloads")
        self.model_rotation = list(
            MODEL_ROTATION.get(ident.model.key, (0.0, 0.0, 0.0)))
        self.renderer_kind = "gl" if self.gl_mesh is not None else "tk"
        log.info("model       : %s", self.model_path or "none (primitive mesh)")
        log.info("mesh rotate : %s", tuple(self.model_rotation))
        log.info("renderer    : %s%s", self.renderer_kind,
                 f"  (gl unavailable: {self.gl_error})" if self.gl_error else "")
        if self.gl_mesh is not None:
            log.info("geometry    : %d triangles, %d materials",
                     self.gl_mesh.triangle_count, len(self.gl_mesh.materials))

        root.title(f"ReXgen Orientation Viewer [UI v14] - {ident.model.name}")
        root.configure(bg=BG)
        root.geometry("1000x620")
        root.minsize(860, 560)

        self._build()
        root.after(33, self._tick)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ UI

    def _load_wordmark(self, model) -> "tk.PhotoImage | None":
        """The product wordmark image for a device, or None if the asset is
        missing. PNGs live in assets/ next to this file; Tk 8.6 reads PNG
        natively so no Pillow is needed at runtime."""
        name = "rexgen_air.png" if getattr(model, "has_modem", False) \
            else "rexgen_2.png"
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "assets", name)
        try:
            return tk.PhotoImage(file=path)
        except Exception as exc:  # missing/unsupported -> text fallback
            log.warning("wordmark load failed (%s): %s", path, exc)
            return None

    def _apply_wordmark(self, model) -> None:
        """Show the device's product wordmark, or fall back to its name in the
        product colour if the image is unavailable."""
        img = self._load_wordmark(model)
        if img is not None:
            self.wordmark_img = img           # keep a ref so Tk doesn't GC it
            self.wordmark_lbl.configure(image=img, text="")
        else:
            self.wordmark_img = None
            self.wordmark_lbl.configure(
                image="", text=f"  {model.name.upper()}  ",
                fg=on_accent(self.accent), bg=self.accent, font=F_TITLE)

    def _on_model_override(self, _event=None) -> None:
        """User picked a device type from the header dropdown.

        The choice is remembered against this unit's manufacturing serial so the
        next plug-in (or hot-swap back to this SN) reuses AIR / ReXgen 2 without
        needing the dropdown again.
        """
        model = self._model_choices.get(self.model_var.get())
        if model is None or model.key == self.ident.model.key:
            return
        log.info("device type override: %s -> %s (manual, SN %s)",
                 self.ident.model.name, model.name, self.ident.serial or "?")
        self._apply_model(model, manual=True)

    def _apply_model(self, model, manual: bool = False) -> None:
        """Adopt `model` for the CURRENT device: reload mesh, wordmark, colour
        and title without touching the stream or channel state. Shared by the
        manual override dropdown; the physical-swap path (_switch_device) does
        the same visual work plus a full channel reset."""
        self.ident.model = model
        self.ident.model_is_guess = not manual
        if manual:
            if not save_model_override(self.ident.serial, model):
                log.warning("could not write device_type_overrides.json for %s",
                            self.ident.serial or "?")
                self.status.configure(
                    text="device type applied, but override file could not be saved",
                    fg=WARN)
        if getattr(self, "model_var", None) is not None:
            self.model_var.set(model.name)

        self.mesh = mesh3d.device_mesh(model.key)
        self.model_path = find_model(model.key)
        self.model_rotation = list(
            MODEL_ROTATION.get(model.key, (0.0, 0.0, 0.0)))
        self.gl_mesh = None
        if gl_render is not None and self.model_path:
            try:
                self.gl_mesh = fbx_loader.load(self.model_path)
            except Exception as exc:                  # noqa: BLE001
                self.gl_error = f"{type(exc).__name__}: {exc}"
        elif gl_render is not None:
            self.gl_error = (f"no {model_names(model.key)} found next to "
                             "viewer.py or in Downloads")
        self.renderer_kind = "gl" if self.gl_mesh is not None else "tk"

        self.accent = product_color(model)
        self._apply_wordmark(model)
        self.accent_stripe.configure(bg=self.accent)
        self.root.title(
            f"ReXgen Orientation Viewer [UI v14] - {model.name}")
        # The ublox overlay is AIR-only; drop it when moving to a ReXgen 2.
        if not model.has_modem:
            self.show_ublox_axes = False
        self._build_view()
        self._update_renderer_button()
        self._update_arcs_button()
        self._update_ublox_button()
        self._update_rotation_label()

    def _build(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        HOVER = "#4a4a4a"   # subtle raise on hover, Blender-style
        DISABLED = "#555555"
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=FG, font=F_LABEL)
        style.configure("Panel.TLabel", background=PANEL, foreground=FG,
                        font=F_LABEL)

        # Flat buttons -- no chiselled clam border, just a fill that lifts
        # on hover, like Blender's operator buttons.
        style.configure("TButton", background=PANEL, foreground=FG,
                        font=F_LABEL, padding=(8, 3), relief="flat",
                        borderwidth=0, focuscolor=BG)
        style.map("TButton",
                  background=[("active", HOVER), ("disabled", BG)],
                  foreground=[("disabled", DISABLED)])

        # Dark, borderless dropdowns and number fields in place of the stock
        # chunky ttk widgets -- this is the biggest visible shift.
        for cls in ("TCombobox", "TSpinbox"):
            style.configure(
                cls, fieldbackground=PANEL, background=PANEL, foreground=FG,
                arrowcolor=MUTED, bordercolor=PANEL, lightcolor=PANEL,
                darkcolor=PANEL, insertcolor=FG, font=F_LABEL,
                padding=(5, 3), relief="flat", borderwidth=0)
            style.map(
                cls,
                fieldbackground=[("readonly", PANEL), ("disabled", BG)],
                foreground=[("disabled", DISABLED)],
                arrowcolor=[("disabled", DISABLED), ("active", FG)],
                bordercolor=[("focus", ACCENT)],
                lightcolor=[("focus", ACCENT)],
                darkcolor=[("focus", ACCENT)])
        style.configure("TSpinbox", arrowsize=11)

        style.configure("TCheckbutton", background=BG, foreground=FG,
                        font=F_LABEL, focuscolor=BG,
                        indicatorbackground=PANEL, indicatorforeground=ACCENT,
                        bordercolor=PANEL)
        style.map("TCheckbutton",
                  background=[("active", BG)],
                  indicatorbackground=[("selected", ACCENT),
                                       ("disabled", BG)])

        # Match the Combobox dropdown list to the dark theme.
        self.root.option_add("*TCombobox*Listbox.background", PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.font", "{%s} 9" % UI)

        # Blender-style: dense rows, small tabular font, quiet headings.
        style.configure("Treeview", background=PANEL, foreground=FG,
                        fieldbackground=PANEL, borderwidth=0,
                        font=M_LABEL, rowheight=18)
        style.configure("Treeview.Heading", background=BG, foreground=MUTED,
                        font=F_TINY_B, relief="flat")
        style.map("Treeview.Heading", background=[("active", HOVER)])

        # Each device adopts its Influx product colour as its identity accent.
        self.accent = product_color(self.ident.model)

        # ---- header ----
        header = tk.Frame(self.root, bg=HEADER)
        header.pack(fill="x", side="top")
        # Influx logomark -- the official 3x3 grid symbol, drawn natively so
        # it stays crisp at any DPI with no image asset or extra dependency.
        # The mark's green is fixed (brand rule: the logomark never recolours;
        # only the accompanying wordmark's text colour changes).
        mark = tk.Canvas(header, width=20, height=20, bg=HEADER,
                         highlightthickness=0, bd=0)
        for r in range(3):
            for c in range(3):
                x, y = c * 7, r * 7      # 6px square + 1px gap == 3x3 grid
                mark.create_rectangle(x, y, x + 6, y + 6,
                                      fill=PRIMARY, outline="")
        mark.pack(side="left", padx=(12, 10), pady=8)
        # Product wordmark -- the real REXGEN Air / REXGEN 2 logotype, rendered
        # from the brand SVG onto the header colour. One label, swapped by
        # image on hot-swap; falls back to coloured text if the PNG is missing
        # (e.g. a stripped-down bench copy without the assets folder).
        self.wordmark_lbl = tk.Label(header, bg=HEADER)
        self.wordmark_lbl.pack(side="left", padx=(2, 0), pady=8)
        self._apply_wordmark(self.ident.model)
        self.ident_lbl = tk.Label(
            header,
            text=f"   {self.ident.serial}   fw {self.ident.firmware}",
            bg=HEADER, fg=MUTED, font=M_LABEL)
        self.ident_lbl.pack(side="left")
        self.status = tk.Label(header, text="starting stream...", bg=HEADER,
                               fg=WARN, font=M_LABEL)
        self.status.pack(side="right", padx=12)
        # Device-type override. The model is an automatic guess from the serial's
        # version byte (see device_ident.model_for_version); this lets the user
        # correct it - e.g. force AIR vs ReXgen 2 - if the guess is ever wrong.
        # Corrections are stored per SN in device_type_overrides.json and reused
        # on the next plug-in of that unit. The dropdown itself lives in the 3D
        # viewport header now (Blender-style), not squeezed into this top bar.
        self._model_choices = {AIR.name: AIR, REXGEN2.name: REXGEN2}
        self.model_var = tk.StringVar(value=self.ident.model.name)
        # Product-colour accent stripe under the header -- the strongest,
        # simplest brand cue, and it recolours per device.
        self.accent_stripe = tk.Frame(self.root, bg=self.accent, height=2)
        self.accent_stripe.pack(fill="x", side="top")

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True)

        # ---- 3D canvas ----
        # View-widget handles must exist before the viewport header is built:
        # the header's initial state calls (e.g. _update_ublox_button) touch
        # self.glview, and _build_view has not run yet.
        self._drag_origin: tuple[int, int] | None = None
        self.canvas = None
        self.glview = None
        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True)
        # Blender-style viewport header: a thin toolbar strip pinned to the top
        # edge of the 3D view carrying the view toggles and the device
        # dropdown. It is a SIBLING above view_host, not a widget placed on top
        # of it -- Tk widgets do not reliably composite over the OpenGL frame on
        # Windows (see _build_view), and Blender's own viewport header sits on
        # the view's edge exactly this way.
        self._build_viewport_header(left)
        self.view_host = tk.Frame(left, bg=BG)
        self.view_host.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        # Last laid-out view size. Fresh canvas/GL widgets report 1x1 until
        # Tk finishes geometry; without this the first swap frames project
        # into a 50x50 corner of the real widget.
        self._last_view_size: tuple[int, int] = (640, 480)
        self._build_view()

        # ---- right panel ----
        # ---- right panel, scrollable ----
        # The readouts, mapping controls and channel table together overflow a
        # short window, so the panel lives inside a Canvas that scrolls. The
        # 3D view keeps its own area and its own wheel binding for zoom.
        right_outer = tk.Frame(body, bg=BG, width=360)
        right_outer.pack(side="right", fill="y")
        right_outer.pack_propagate(False)

        right_scroll = ttk.Scrollbar(right_outer, orient="vertical")
        right_scroll.pack(side="right", fill="y")
        right_canvas = tk.Canvas(right_outer, bg=BG, highlightthickness=0,
                                 yscrollcommand=right_scroll.set)
        right_canvas.pack(side="left", fill="both", expand=True)
        right_scroll.configure(command=right_canvas.yview)

        right = tk.Frame(right_canvas, bg=BG)
        panel_window = right_canvas.create_window((0, 0), window=right,
                                                  anchor="nw")

        def _resize_scrollregion(_event=None):
            right_canvas.configure(scrollregion=right_canvas.bbox("all"))

        def _match_width(event):
            # Keep the inner frame as wide as the canvas so nothing is clipped
            # horizontally and no sideways scrolling is needed.
            right_canvas.itemconfigure(panel_window, width=event.width)

        right.bind("<Configure>", _resize_scrollregion)
        right_canvas.bind("<Configure>", _match_width)

        def _panel_wheel(event):
            right_canvas.yview_scroll(
                int(-event.delta / 120) if abs(event.delta) >= 120
                else -event.delta, "units")

        # Bound only while the pointer is over the panel, so the wheel still
        # zooms the 3D view everywhere else.
        def _bind_wheel(_event=None):
            right_canvas.bind_all("<MouseWheel>", _panel_wheel)
            right_canvas.bind_all("<Button-4>",
                                  lambda e: right_canvas.yview_scroll(-1, "units"))
            right_canvas.bind_all("<Button-5>",
                                  lambda e: right_canvas.yview_scroll(1, "units"))

        def _unbind_wheel(_event=None):
            right_canvas.unbind_all("<MouseWheel>")
            right_canvas.unbind_all("<Button-4>")
            right_canvas.unbind_all("<Button-5>")

        right_outer.bind("<Enter>", _bind_wheel)
        right_outer.bind("<Leave>", _unbind_wheel)
        self._refresh_scrollregion = _resize_scrollregion
        self._panel_wheel = _panel_wheel

        # FW vs host comparison -- pitch / yaw / roll, coloured like the arcs.
        PITCH_C = "#5dff8f"   # green  (Y)
        YAW_C = "#6db4ff"     # blue   (Z)
        ROLL_C = "#ff5d5d"    # red    (X)
        cmp = tk.Frame(right, bg=BG)
        cmp.pack(anchor="w", fill="x", padx=14, pady=(14, 0))
        hdr = (("", MUTED), ("pitch", PITCH_C), ("yaw", YAW_C), ("roll", ROLL_C))
        for col, (text, colour) in enumerate(hdr):
            tk.Label(cmp, text=text, bg=BG, fg=colour,
                     font=M_LABEL, width=8 if col else 5,
                     anchor="e" if col else "w").grid(
                         row=0, column=col, sticky="e" if col else "w")
        self.fw_p_lbl = tk.Label(cmp, text="--", bg=BG, fg=PITCH_C,
                                 font=M_VALUE_B, width=8,
                                 anchor="e")
        self.fw_y_lbl = tk.Label(cmp, text="--", bg=BG, fg=YAW_C,
                                 font=M_VALUE_B, width=8,
                                 anchor="e")
        self.fw_r_lbl = tk.Label(cmp, text="--", bg=BG, fg=ROLL_C,
                                 font=M_VALUE_B, width=8,
                                 anchor="e")
        self.host_p_lbl = tk.Label(cmp, text="--", bg=BG, fg=PITCH_C,
                                   font=M_VALUE, width=8, anchor="e")
        self.host_y_lbl = tk.Label(cmp, text="--", bg=BG, fg=YAW_C,
                                   font=M_VALUE, width=8, anchor="e")
        self.host_r_lbl = tk.Label(cmp, text="--", bg=BG, fg=ROLL_C,
                                   font=M_VALUE, width=8, anchor="e")
        tk.Label(cmp, text="FW", bg=BG, fg=self.accent,
                 font=M_VALUE_B, width=5, anchor="w").grid(
                     row=1, column=0, sticky="w")
        self.fw_p_lbl.grid(row=1, column=1, sticky="e")
        self.fw_y_lbl.grid(row=1, column=2, sticky="e")
        self.fw_r_lbl.grid(row=1, column=3, sticky="e")
        tk.Label(cmp, text="calc", bg=BG, fg=FG,
                 font=M_VALUE, width=5, anchor="w").grid(
                     row=2, column=0, sticky="w")
        self.host_p_lbl.grid(row=2, column=1, sticky="e")
        self.host_y_lbl.grid(row=2, column=2, sticky="e")
        self.host_r_lbl.grid(row=2, column=3, sticky="e")
        # Keep a handle so older redraw paths that touched attitude_lbl
        # still have something to update if needed.
        self.attitude_lbl = self.fw_p_lbl
        tk.Label(right,
                 text="FW = firmware (arcs)    calc = accel in mapped frame",
                 bg=BG, fg=MUTED, font=F_TINY).pack(anchor="w", padx=14)

        # Accelerometer readout as a Blender-style value table: one segmented
        # row per axis with the label on the left and the value right-aligned.
        # The magnitude row is labelled "a" (no bars).
        tk.Label(right, text="accelerometer", bg=BG, fg=MUTED,
                 font=F_TINY).pack(anchor="w", padx=14, pady=(14, 4))
        accel_tbl = tk.Frame(right, bg=BG)
        accel_tbl.pack(fill="x", padx=14)
        self._accel_vals = {}
        for key, label in (("x", "X"), ("y", "Y"), ("z", "Z"), ("a", "mag")):
            row = tk.Frame(accel_tbl, bg=PANEL)
            row.pack(fill="x", pady=(0, 1))       # 1px gaps -> segmented look
            tk.Label(row, text=label, bg=PANEL, fg=MUTED, font=M_LABEL,
                     width=3, anchor="w").pack(side="left", padx=(8, 0))
            val = tk.Label(row, text="--", bg=PANEL, fg=FG, font=M_LABEL,
                           anchor="e")
            val.pack(side="right", padx=(0, 8), pady=2)
            self._accel_vals[key] = val

        # ---- IMU remapping (enclosure faces / frame from device RXC) ----
        self._build_imu_remap_panel(right)

        # ---- axis mapping (channel UIDs) ----
        # Hidden: auto-inference is enough for the remapping workflow. Widgets
        # stay created so resolve/sync paths keep working; just not packed.
        axis_map = tk.Frame(right, bg=BG)
        # axis_map.pack(...)  intentionally omitted
        tk.Label(axis_map, text="AXIS MAPPING", bg=BG, fg=MUTED,
                 font=F_TINY_B).pack(anchor="w", padx=14,
                                                    pady=(16, 2))
        self.map_lbl = tk.Label(axis_map, text="resolving...", bg=BG, fg=WARN,
                                font=M_LABEL, justify="left")
        self.map_lbl.pack(anchor="w", padx=14)

        # Missing-texture and mesh-rotation diagnostics are DELIBERATELY not
        # shown in the panel -- they are developer information and only clutter
        # the view for an end user. Both still go to the console, so the
        # mesh-align keys keep their feedback and a missing texture is still
        # traceable.

        picker = tk.Frame(axis_map, bg=BG)
        picker.pack(anchor="w", padx=14, pady=6)
        self.axis_vars = {}
        for i, axis in enumerate("XYZ"):
            tk.Label(picker, text=f"{axis}:", bg=BG, fg=FG,
                     font=M_LABEL).grid(row=0, column=i * 2, padx=(0, 2))
            var = tk.StringVar(value="-")
            combo = ttk.Combobox(picker, textvariable=var, width=5,
                                 state="readonly", values=["-"])
            combo.grid(row=0, column=i * 2 + 1, padx=(0, 8))
            combo.bind("<<ComboboxSelected>>", self._on_manual_map)

            # A ttk Combobox changes its SELECTION on mouse-wheel by class
            # binding. With the panel scrollable, scrolling past these
            # dropdowns silently rewrote the axis mapping -- it set Y and Z to
            # the same channel, which pinned roll at exactly 45 deg and
            # dropped |a| to 0.6. Scroll the panel instead and stop the event
            # before the class binding sees it.
            def _wheel_scrolls_panel_only(event):
                self._panel_wheel(event)
                return "break"

            combo.bind("<MouseWheel>", _wheel_scrolls_panel_only)
            combo.bind("<Button-4>", _wheel_scrolls_panel_only)
            combo.bind("<Button-5>", _wheel_scrolls_panel_only)
            self.axis_vars[axis] = (var, combo)

        # ---- channel table ----
        tk.Label(right, text="LIVE CHANNELS", bg=BG, fg=MUTED,
                 font=F_TINY_B).pack(anchor="w", padx=14,
                                                    pady=(12, 2))
        self.tree = ttk.Treeview(right, columns=("uid", "value", "n"),
                                 show="headings", height=11)
        for col, label, width in (("uid", "channel", 120),
                                  ("value", "value", 100),
                                  ("n", "count", 60)):
            self.tree.heading(col, text=label)
            self.tree.column(col, width=width,
                             anchor="w" if col == "uid" else "e")
        self.tree.pack(fill="x", padx=14, pady=(0, 8))

        # The Freeze / Grid / Renderer / Arcs / Ublox toggles used to sit here
        # under the channel table; they now live as icon buttons in the 3D
        # viewport header (see _build_viewport_header), Blender-style.
        self._update_rotation_label()

        # Mesh-alignment keys. Bound on the root so they work whichever view
        # widget has focus.
        for key, axis in (("x", 0), ("y", 1), ("z", 2)):
            self.root.bind(f"<KeyPress-{key}>",
                           lambda e, a=axis: self._nudge_model(a, 90))
            self.root.bind(f"<KeyPress-{key.upper()}>",
                           lambda e, a=axis: self._nudge_model(a, -90))

        # Pull IMU mapping once the window is up (stream can keep priming).
        if self.device_ready:
            self.root.after(400, self._pull_imu_mapping)

    def _build_imu_remap_panel(self, parent: tk.Frame) -> None:
        """Right-panel controls matching the ReXdesk IMU remapping UI."""
        # Everything nests in a highlightable box so unsent edits can be framed
        # in the product colour (blue for AIR, yellow for ReXgen 2). The border
        # is 2px always -- painted BG (invisible) when clean, accent when dirty
        # -- so toggling it never shifts the layout.
        box = tk.Frame(parent, bg=BG, highlightthickness=2,
                       highlightbackground=BG, highlightcolor=BG, bd=0)
        box.pack(fill="x", pady=(0, 2))
        self.imu_remap_box = box
        parent = box
        tk.Label(parent, text="IMU REMAPPING", bg=BG, fg=MUTED,
                 font=F_TINY_B).pack(anchor="w", padx=14,
                                                    pady=(16, 2))
        self.imu_status_lbl = tk.Label(
            parent, text="not pulled yet", bg=BG, fg=MUTED,
            font=M_TINY, justify="left", wraplength=310)
        self.imu_status_lbl.pack(anchor="w", padx=14)

        faces = list(FACE_CODES.keys())
        frames = list(FRAME_CODES.keys())

        row1 = tk.Frame(parent, bg=BG)
        row1.pack(anchor="w", padx=14, pady=(8, 4), fill="x")
        self.imu_x_var = tk.StringVar(value="DEFAULT")
        self.imu_z_var = tk.StringVar(value="DEFAULT")
        self.imu_frame_var = tk.StringVar(value="FLU")
        self._imu_face_combos = []
        for col, (label, var, values) in enumerate((
            ("IMU X Plus Face", self.imu_x_var, faces),
            ("IMU Z Plus Face", self.imu_z_var, faces),
            ("Coordination Frame", self.imu_frame_var, frames),
        )):
            cell = tk.Frame(row1, bg=BG)
            cell.grid(row=0, column=col, padx=(0, 10), sticky="w")
            tk.Label(cell, text=label, bg=BG, fg=MUTED,
                     font=F_TINY).pack(anchor="w")
            combo = ttk.Combobox(cell, textvariable=var, values=values,
                                 state="disabled", width=10)
            combo.pack(anchor="w", pady=(2, 0))
            combo.bind("<<ComboboxSelected>>", self._on_imu_ui_changed)
            self._bind_combo_wheel(combo)
            self._imu_face_combos.append(combo)

        # Y is derived (cross Z×X); Rexdesk has no Y Plus Face field.
        y_cell = tk.Frame(row1, bg=BG)
        y_cell.grid(row=0, column=3, padx=(0, 10), sticky="w")
        tk.Label(y_cell, text="IMU Y Plus Face", bg=BG, fg=MUTED,
                 font=F_TINY).pack(anchor="w")
        self.imu_y_lbl = tk.Label(y_cell, text=DEFAULT_Y_FACE, bg=PANEL, fg=FG,
                                  font=M_TINY, width=10, anchor="w",
                                  padx=4, pady=2)
        self.imu_y_lbl.pack(anchor="w", pady=(2, 0))

        # Manual offsets
        self.imu_use_offset = tk.BooleanVar(value=False)
        off_chk = ttk.Checkbutton(
            parent, text="Use Manual Offset",
            variable=self.imu_use_offset,
            command=self._on_imu_offset_toggle)
        off_chk.pack(anchor="w", padx=14, pady=(8, 2))

        off_row = tk.Frame(parent, bg=BG)
        off_row.pack(anchor="w", padx=14, pady=(0, 4), fill="x")
        self.imu_roll_var = tk.StringVar(value="0.000")
        self.imu_pitch_var = tk.StringVar(value="0.000")
        self.imu_yaw_var = tk.StringVar(value="0.000")
        self._imu_offset_spins = []
        for col, (label, var) in enumerate((
            ("Roll Offset", self.imu_roll_var),
            ("Pitch Offset", self.imu_pitch_var),
            ("Yaw Offset", self.imu_yaw_var),
        )):
            cell = tk.Frame(off_row, bg=BG)
            cell.grid(row=0, column=col, padx=(0, 10), sticky="w")
            tk.Label(cell, text=label, bg=BG, fg=MUTED,
                     font=F_TINY).pack(anchor="w")
            spin = ttk.Spinbox(cell, textvariable=var, from_=-360.0, to=360.0,
                               increment=0.1, width=10,
                               command=self._on_imu_ui_changed)
            spin.pack(anchor="w", pady=(2, 0))
            spin.bind("<FocusOut>", self._on_imu_ui_changed)
            spin.bind("<Return>", self._on_imu_ui_changed)
            self._imu_offset_spins.append(spin)

        # The stored number is the tilt/bias as MEASURED, on the convention
        # that the device subtracts it. Some builds add it instead, doubling
        # the error, so say so here rather than leaving the sign to be
        # guessed. Send measures which way this unit went (README).
        tk.Label(parent,
                 text=("offsets and biases are stored as measured — the "
                       "device must subtract them\nSend checks which way this "
                       "firmware applied them"),
                 bg=BG, fg=MUTED, font=F_TINY, justify="left").pack(
                     anchor="w", padx=14, pady=(0, 2))

        # Gyro bias
        self.imu_use_bias = tk.BooleanVar(value=False)
        bias_chk = ttk.Checkbutton(
            parent, text="Use Manual Gyro Bias Compensation",
            variable=self.imu_use_bias,
            command=self._on_imu_bias_toggle)
        bias_chk.pack(anchor="w", padx=14, pady=(8, 2))

        bias_row = tk.Frame(parent, bg=BG)
        bias_row.pack(anchor="w", padx=14, pady=(0, 4), fill="x")
        self.imu_gx_var = tk.StringVar(value="0.000")
        self.imu_gy_var = tk.StringVar(value="0.000")
        self.imu_gz_var = tk.StringVar(value="0.000")
        self._imu_bias_spins = []
        for col, (label, var) in enumerate((
            ("Gyro X Bias", self.imu_gx_var),
            ("Gyro Y Bias", self.imu_gy_var),
            ("Gyro Z Bias", self.imu_gz_var),
        )):
            cell = tk.Frame(bias_row, bg=BG)
            cell.grid(row=0, column=col, padx=(0, 10), sticky="w")
            tk.Label(cell, text=label, bg=BG, fg=MUTED,
                     font=F_TINY).pack(anchor="w")
            spin = ttk.Spinbox(cell, textvariable=var, from_=-1000.0, to=1000.0,
                               increment=0.001, width=10,
                               command=self._on_imu_ui_changed)
            spin.pack(anchor="w", pady=(2, 0))
            spin.bind("<FocusOut>", self._on_imu_ui_changed)
            spin.bind("<Return>", self._on_imu_ui_changed)
            self._imu_bias_spins.append(spin)

        # Auto-detect the remap from how the device is physically mounted.
        # Gravity fixes the up face; the user picks forward in the dialog.
        auto = tk.Frame(parent, bg=BG)
        auto.pack(anchor="w", padx=14, pady=(10, 0), fill="x")
        self.imu_auto_btn = ttk.Button(
            auto, text="Auto-detect mounting…",
            command=self._auto_detect_mounting, state="disabled")
        self.imu_auto_btn.pack(side="left")

        actions = tk.Frame(parent, bg=BG)
        actions.pack(anchor="w", padx=14, pady=(8, 4), fill="x")
        self.imu_pull_btn = ttk.Button(actions, text="Pull from logger",
                                       command=self._pull_imu_mapping)
        self.imu_pull_btn.pack(side="left")
        self.imu_send_btn = ttk.Button(actions, text="Send mapping",
                                       command=self._send_imu_mapping,
                                       state="disabled")
        self.imu_send_btn.pack(side="left", padx=6)
        self.imu_dirty_lbl = tk.Label(actions, text="", bg=BG, fg=WARN,
                                      font=M_TINY)
        self.imu_dirty_lbl.pack(side="left", padx=4)

        self._set_imu_controls_enabled(False)
        self._on_imu_offset_toggle()
        self._on_imu_bias_toggle()

    def _bind_combo_wheel(self, combo: ttk.Combobox) -> None:
        """Panel scroll must not change combobox selection."""
        def _wheel_scrolls_panel_only(event):
            if hasattr(self, "_panel_wheel"):
                self._panel_wheel(event)
            return "break"

        combo.bind("<MouseWheel>", _wheel_scrolls_panel_only)
        combo.bind("<Button-4>", _wheel_scrolls_panel_only)
        combo.bind("<Button-5>", _wheel_scrolls_panel_only)

    def _set_imu_controls_enabled(self, enabled: bool) -> None:
        combo_state = "readonly" if enabled else "disabled"
        for combo in getattr(self, "_imu_face_combos", ()):
            combo.configure(state=combo_state)
        ready = enabled and self._imu_mapping is not None and not self._imu_busy
        if hasattr(self, "imu_send_btn"):
            self.imu_send_btn.configure(state="normal" if ready else "disabled")
        # Auto-detect needs a pulled config to patch and a live stream for
        # gravity; the same "mapping present, not busy" gate as Send.
        if hasattr(self, "imu_auto_btn"):
            self.imu_auto_btn.configure(
                state="normal" if ready and self.device_ready else "disabled")
        self._on_imu_offset_toggle()
        self._on_imu_bias_toggle()

    def _set_imu_dirty_style(self, dirty: bool) -> None:
        """Frame the remap box and fill the Send button in the product colour
        while there are unsent edits, so it is obvious nothing is on the device
        yet. Colour is per-device (self.accent): blue AIR, yellow ReXgen 2."""
        box = getattr(self, "imu_remap_box", None)
        if box is not None:
            edge = self.accent if dirty else BG
            box.configure(highlightbackground=edge, highlightcolor=edge)
        btn = getattr(self, "imu_send_btn", None)
        if btn is not None:
            if dirty:
                style = ttk.Style()
                style.configure("Dirty.TButton", background=self.accent,
                                foreground=on_accent(self.accent),
                                font=F_LABEL, padding=(8, 3), relief="flat",
                                borderwidth=0, focuscolor=self.accent)
                style.map("Dirty.TButton",
                          background=[("active", self.accent),
                                      ("disabled", BG)],
                          foreground=[("disabled", "#555555")])
                btn.configure(style="Dirty.TButton")
            else:
                btn.configure(style="TButton")

    def _on_imu_offset_toggle(self, *_args) -> None:
        use = bool(self.imu_use_offset.get()) and self._imu_mapping is not None
        state = "normal" if use else "disabled"
        for spin in getattr(self, "_imu_offset_spins", ()):
            spin.configure(state=state)
        self._on_imu_ui_changed()

    def _on_imu_bias_toggle(self, *_args) -> None:
        use = bool(self.imu_use_bias.get()) and self._imu_mapping is not None
        state = "normal" if use else "disabled"
        for spin in getattr(self, "_imu_bias_spins", ()):
            spin.configure(state=state)
        self._on_imu_ui_changed()

    def _imu_field_vars(self) -> dict[str, tk.Variable]:
        """The panel widget behind each mapping field (see imu_rxc fields)."""
        return {
            "x_plus_face": self.imu_x_var,
            "z_plus_face": self.imu_z_var,
            "frame": self.imu_frame_var,
            "use_manual_offset": self.imu_use_offset,
            "roll_offset": self.imu_roll_var,
            "pitch_offset": self.imu_pitch_var,
            "yaw_offset": self.imu_yaw_var,
            "use_manual_gyro_bias": self.imu_use_bias,
            "gyro_x_bias": self.imu_gx_var,
            "gyro_y_bias": self.imu_gy_var,
            "gyro_z_bias": self.imu_gz_var,
        }

    def _mapping_from_ui(self) -> ImuMapping | None:
        """Panel values as a mapping, via the tested pure field layer.

        `_imu_mapping` goes in as `held` because it is what the boxes were
        rendered from -- pulled, sent, or just auto-detected. The boxes show 3
        decimals, so rebuilding from their text alone would round the stored
        value on every send, whether or not anyone touched it.
        """
        if self._imu_mapping is None:
            return None
        fields = {key: var.get() for key, var in self._imu_field_vars().items()}
        return mapping_from_fields(fields, uid=self._imu_mapping.uid,
                                   held=self._imu_mapping)

    def _update_y_face_label(self, mapping: ImuMapping | None = None) -> None:
        """Refresh the read-only Y face: DEFAULT when remap off, else derived."""
        lbl = getattr(self, "imu_y_lbl", None)
        if lbl is None:
            return
        if mapping is None:
            mapping = self._mapping_from_ui()
        if mapping is None:
            lbl.configure(text="—")
            return
        if (mapping.x_plus_face == "DEFAULT"
                or mapping.z_plus_face == "DEFAULT"):
            # Remap inactive — keep DEFAULT visible, do not invent a face.
            lbl.configure(text="DEFAULT")
            return
        try:
            _x, y, _z = resolved_faces(mapping)
            lbl.configure(text=y)
        except ValueError:
            lbl.configure(text="—")

    def _default_mapping_note(self, mapping: ImuMapping) -> str | None:
        """Status note when DEFAULT means remapping is not applied."""
        if (mapping.x_plus_face == "DEFAULT"
                or mapping.z_plus_face == "DEFAULT"):
            return "DEFAULT present — mapping not applied"
        return None

    def _apply_mapping_to_ui(self, mapping: ImuMapping | None) -> None:
        if mapping is None:
            self.imu_status_lbl.configure(
                text="no IMU_CONFIGURATION on device", fg=WARN)
            self.imu_send_btn.configure(state="disabled")
            self.imu_dirty_lbl.configure(text="")
            self._set_imu_dirty_style(False)
            if getattr(self, "imu_y_lbl", None) is not None:
                self.imu_y_lbl.configure(text="—")
            return
        self._imu_suppress = True
        try:
            variables = self._imu_field_vars()
            for key, value in mapping_to_fields(mapping).items():
                variables[key].set(value)
            self._imu_dirty = bool(getattr(self, "_imu_block_injected", False))
            self.imu_dirty_lbl.configure(
                text="unsaved" if self._imu_dirty else "")
            self._set_imu_dirty_style(self._imu_dirty)
            self._update_y_face_label(mapping)
            if getattr(self, "_imu_block_injected", False):
                self.imu_status_lbl.configure(
                    text="IMU mapping added — send to apply on device",
                    fg=WARN)
            else:
                note = self._default_mapping_note(mapping)
                self.imu_status_lbl.configure(
                    text=note or "", fg=WARN if note else MUTED)
            self._set_imu_controls_enabled(True)
        finally:
            self._imu_suppress = False

    def _draw_frame_triad(self, c: tk.Canvas, frd: bool) -> None:
        """Little F/L/U (FLU) or F/R/D (FRD) triad, in the axis colours.

        Classic isometric layout (120° in screen space): one axis vertical,
        the other two ~30° below/above the horizontal — matching textbook
        XYZ triad diagrams, not a perspective camera view.
        """
        c.delete("all")
        w, h = int(c["width"]), int(c["height"])
        ox, oy = w // 2, h // 2
        # Equal length; cos/sin 30° for the slanted pair.
        length = 24
        hx = int(round(length * 0.866))   # cos 30°
        hy = int(round(length * 0.5))     # sin 30°
        # Keep letters clear of the arrowheads and the canvas edge.
        gap = 14

        def arrow(dx, dy, colour, letter):
            c.create_line(ox, oy, ox + dx, oy + dy, fill=colour, width=2,
                          arrow="last", arrowshape=(8, 10, 4))
            if dx == 0:
                lx, ly = ox, oy + dy + (-gap if dy < 0 else gap)
            else:
                # Push the label further along the same ray as the axis.
                scale = (length + gap) / length
                lx = ox + int(round(dx * scale))
                ly = oy + int(round(dy * scale))
            c.create_text(lx, ly, text=letter, fill=colour, font=F_TINY_B)

        if frd:
            # D vertical down; F / R mirrored above the horizontal.
            arrow(hx, -hy, "#ff5d5d", "F")                   # forward (X)
            arrow(-hx, -hy, "#5dff8f", "R")                  # right (Y)
            arrow(0, length, "#6db4ff", "D")                 # down (Z)
        else:
            # U vertical up; F / L ~30° below horizontal (textbook XYZ).
            arrow(hx, hy, "#ff5d5d", "F")                    # forward (X)
            arrow(-hx, hy, "#5dff8f", "L")                   # left (Y)
            arrow(0, -length, "#6db4ff", "U")                # up (Z)

    def _draw_frame_switch(self, c: tk.Canvas, frd: bool) -> None:
        """Grey sliding toggle: FLU (left) <-> FRD (right)."""
        c.delete("all")
        cy = int(c["height"]) // 2
        track_l, track_r, r = 40, 78, 9
        track = "#555555"
        c.create_oval(track_l - r, cy - r, track_l + r, cy + r,
                      fill=track, outline="")
        c.create_oval(track_r - r, cy - r, track_r + r, cy + r,
                      fill=track, outline="")
        c.create_rectangle(track_l, cy - r, track_r, cy + r,
                           fill=track, outline="")
        kx, kr = (track_r if frd else track_l), 7
        c.create_oval(kx - kr, cy - kr, kx + kr, cy + kr,
                      fill="#d0d0d0", outline="")
        c.create_text(24, cy, text="FLU", anchor="e",
                      fill=(MUTED if frd else FG), font=F_TINY_B)
        c.create_text(94, cy, text="FRD", anchor="w",
                      fill=(FG if frd else MUTED), font=F_TINY_B)

    def _on_imu_ui_changed(self, *_args) -> None:
        if getattr(self, "_imu_suppress", False):
            return
        if self._imu_mapping is None or self._pulled_rxc is None:
            return
        edited = self._mapping_from_ui()
        if edited is None:
            return
        # Dirty means "differs from what is actually on the logger", compared
        # field-by-field -- NOT "this handler fired". It runs on every combobox
        # select, spinbox edit, and (crucially) whenever controls are re-enabled
        # after a pull, which re-fires the offset/bias toggles. Blindly setting
        # dirty here flagged a freshly-pulled, unchanged mapping as "unsaved".
        device = self._device_imu_mapping
        dirty = device is None or bool(mappings_match(device, edited))
        try:
            validate_mapping(edited)
            note = self._default_mapping_note(edited)
            if note is not None:
                self.imu_status_lbl.configure(text=note, fg=WARN)
                self._update_y_face_label(edited)
            else:
                _rx, ry, _rz = resolved_faces(edited)
                verb = "preview" if dirty else "on device"
                self.imu_status_lbl.configure(
                    text=(f"{verb}  {edited.x_plus_face}/"
                          f"{edited.z_plus_face}/{edited.frame}  "
                          f"(Y={ry})"),
                    fg=FG if dirty else GOOD)
                self.imu_y_lbl.configure(text=ry)
        except ValueError as exc:
            self.imu_status_lbl.configure(text=str(exc), fg=BAD)
            self.imu_send_btn.configure(state="disabled")
            self._update_y_face_label(edited)
            return
        self._imu_mapping = edited
        self._normalise_imu_fields(edited)
        self._imu_dirty = dirty
        self.imu_dirty_lbl.configure(text="unsaved" if dirty else "")
        if not self._imu_busy:
            self.imu_send_btn.configure(state="normal")
        self._set_imu_dirty_style(dirty)
        self._redraw_static()

    def _normalise_imu_fields(self, mapping: ImuMapping) -> None:
        """Redraw any box whose text is not the value that will be sent.

        Unparseable or over-precise text keeps the held value (see
        reconcile_field), so without this an emptied box would quietly still
        mean 5.929. Safe to call from the change handler: it only fires on
        commit (Return / focus-out / arrows), never mid-typing.
        """
        variables = self._imu_field_vars()
        self._imu_suppress = True
        try:
            for key, value in mapping_to_fields(mapping).items():
                var = variables[key]
                if isinstance(value, str) and var.get() != value:
                    var.set(value)
        finally:
            self._imu_suppress = False

    def _usb_busy_reason(self) -> str | None:
        """Block pull/send while another op owns the USB handle.

        Racing ConfigIO against a live Poller wedges RGUSBdrv (rc=6, no
        RXC written). Re-identify also owns the handle. Post-config stream
        grace is intentionally NOT blocked here — Send right after Pull is
        normal; settle delays + poller join cover that case.
        """
        if self._imu_busy:
            return "USB busy - wait for the current pull/send to finish"
        if self._reidentifying:
            return "USB busy - device re-identify in progress"
        return None

    def _pull_imu_mapping(self) -> None:
        blocked = self._usb_busy_reason()
        if blocked is not None:
            self.imu_status_lbl.configure(text=blocked, fg=WARN)
            return
        if not self.device_ready:
            self.imu_status_lbl.configure(text="no device", fg=WARN)
            return
        self._imu_busy = True
        self.imu_status_lbl.configure(text="pulling config...", fg=WARN)
        self.imu_pull_btn.configure(state="disabled")
        self.imu_send_btn.configure(state="disabled")
        self.imu_auto_btn.configure(state="disabled")
        self.root.update_idletasks()

        was_streaming = self._poller_alive()
        if was_streaming:
            self.poller.stop()
        # Longer settle than before: software-renderer PCs (no OpenGL) are
        # slower to drain USB worker teardown, which otherwise surfaces as
        # DPConfigFileData rc=6 / no RXC written.
        self.root.after(600, lambda: self._finish_pull_imu(was_streaming, 0))

    def _finish_pull_imu(self, restart_stream: bool, tries: int = 0) -> None:
        if self._poller_alive():
            # stop() already waited JOIN_TIMEOUT; give the UI loop more time
            # before giving up. Never pull while the worker still owns USB.
            if tries < 50:
                self.root.after(
                    100, lambda: self._finish_pull_imu(restart_stream, tries + 1))
                return
            log.error("poller still alive after stop - refusing pull "
                      "(USB race)")
            self.imu_status_lbl.configure(
                text="USB busy - close ReXdesk / retry pull", fg=BAD)
            self._imu_busy = False
            self.imu_pull_btn.configure(state="normal")
            if self._imu_mapping is not None:
                self.imu_send_btn.configure(state="normal")
                if self.device_ready:
                    self.imu_auto_btn.configure(state="normal")
            return
        try:
            io = ConfigIO(dll_path=self.dll_path)
            path = io.pull()
            try:
                data = path.read_bytes()
            finally:
                # Bytes live in memory; drop the tempfile so pulls do not pile up.
                try:
                    path.unlink()
                except OSError:
                    pass
            data, mapping, injected = ensure_imu_mapping_block(data)
            self._pulled_rxc = data
            self._imu_mapping = mapping
            self._imu_block_injected = injected
            # Until a verified send, the logger only has the mapping if it
            # was already present in the pulled RXC.
            self._device_imu_mapping = None if injected else mapping
            channels = decode_imu_channels(data)
            self._apply_rxc_channels(channels)
            self._prev_mesh_attitude = None
            self._apply_mapping_to_ui(mapping)
            if injected:
                log.info("pulled RXC had no IMU_CONFIGURATION — injected "
                         "default uid=%s (%d bytes)", mapping.uid, len(data))
            else:
                log.info("pulled IMU mapping: %s/%s/%s uid=%s (%d bytes)",
                         mapping.x_plus_face, mapping.z_plus_face,
                         mapping.frame, mapping.uid, len(data))
            if channels.has_accel:
                log.info("RXC channels: %s", channels.summary())
            else:
                log.warning("pulled RXC has no ACCELEROMETER XYZ producers "
                            "- falling back to live inference")
            try:
                self._redraw_static()
            except Exception:                         # noqa: BLE001
                # Mapping is already applied; a preview failure must not
                # disable face controls or look like a failed USB pull.
                log.exception("preview redraw after IMU pull failed")
            else:
                if not injected:
                    # Keep the DEFAULT "mapping not applied" note from
                    # _apply_mapping_to_ui; only replace status when remapping
                    # is actually active.
                    note = self._default_mapping_note(mapping)
                    if note is None:
                        self.imu_status_lbl.configure(
                            text=f"pulled  {mapping.summary()}", fg=GOOD)
                self._set_imu_controls_enabled(True)
        except Exception as exc:                      # noqa: BLE001
            log.exception("IMU config pull failed")
            self.imu_status_lbl.configure(text=str(exc), fg=BAD)
            # Keep editing enabled if a mapping did land before the failure.
            if self._imu_mapping is None:
                self._set_imu_controls_enabled(False)
            else:
                self._set_imu_controls_enabled(True)
            # rc=6 / no RXC written means the USB handle is wedged. Starting
            # live data on top of that often locks it until a replug — skip
            # the automatic stream restart so the next pull can retry clean.
            err = str(exc).lower()
            if "rc=6" in err or "no rxc written" in err:
                restart_stream = False
                self.status.configure(
                    text="USB wedged after config pull — close ReXdesk, "
                         "replug logger, then Pull again",
                    fg=BAD)
        finally:
            self._release_imu_controls()
            if restart_stream and self.device_ready:
                self._stream_grace_until = time.monotonic() + 20.0
                self.root.after(800, self._restart_live_after_config)

    def _send_imu_mapping(self) -> None:
        blocked = self._usb_busy_reason()
        if blocked is not None:
            self.imu_status_lbl.configure(text=blocked, fg=WARN)
            return
        if self._pulled_rxc is None or self._imu_mapping is None:
            self.imu_status_lbl.configure(
                text="pull a config before sending", fg=WARN)
            return
        edited = self._mapping_from_ui()
        if edited is None:
            return
        try:
            validate_mapping(edited)
        except ValueError as exc:
            self.imu_status_lbl.configure(text=str(exc), fg=BAD)
            return

        # Snapshot the parked channels while the stream is still up. Once the
        # send lands, these are the only way to tell whether the device
        # subtracted the calibration (what this tool stores) or added it (what
        # firmware 3.89.10 does) — see imu_rxc.infer_apply_convention.
        self._cancel_calibration_check()
        self._imu_calib_check = self._calibration_baseline(edited)

        self._imu_busy = True
        self.imu_status_lbl.configure(text="sending mapping...", fg=WARN)
        self.imu_pull_btn.configure(state="disabled")
        self.imu_send_btn.configure(state="disabled")
        self.imu_auto_btn.configure(state="disabled")
        self.root.update_idletasks()

        # Stop live stream so the USB handle is free for DPReconfigureFile.
        was_streaming = self._poller_alive()
        try:
            if was_streaming:
                self.poller.stop()
        except Exception:                             # noqa: BLE001
            # The panel is already disabled and _imu_busy is set, so anything
            # thrown between here and the scheduled push locks the IMU panel
            # for the rest of the session. Hand the buttons back and bring the
            # stream up rather than dying into the console.
            log.exception("stopping live poller before send failed")
            self.imu_status_lbl.configure(
                text="could not free the USB handle - retry send", fg=BAD)
            self._release_imu_controls()
            if was_streaming and self.device_ready:
                self.root.after(800, self._restart_live_after_config)
            return
        # Longer settle than pull — push is pickier about a quiet USB handle.
        self.root.after(
            900, lambda: self._finish_send_imu(edited, was_streaming, 0))

    # ------------------------------------------- calibration sign check
    #
    # The send path already re-pulls and compares every field (mappings_match),
    # which proves the bytes landed. It says nothing about what the device DOES
    # with them, and that is the open question: this tool stores the tilt and
    # bias it measured, some firmware adds them instead of subtracting, and
    # there the calibration doubles the error it was meant to remove. Neither
    # side of that is guessed here — the parked channels are read before and
    # after the send and the two conventions are scored.
    #
    # Advisory only. It must never block a send or a stream restart: the same
    # USB handle has to survive DPReconfigureFile, and a diagnostic is not
    # worth a wedged session.

    def _calibration_baseline(self, edited: ImuMapping) -> dict | None:
        """Parked readings plus the calibration change about to be written.

        None when there is nothing to check — no calibration change in this
        send, or no live channel to score it against.

        The deltas are new-minus-current, not the new values: the firmware
        applies the stored number, so only the change is visible in the
        readings, and only the change is a valid input to the two models.
        """
        on_device = self._device_imu_mapping
        (d_roll, d_pitch, _d_yaw), d_gyro = calibration_deltas(on_device,
                                                              edited)
        if (max(abs(d_roll), abs(d_pitch)) < 0.05
                and max(abs(v) for v in d_gyro) < 0.005):
            return None
        orient = self._current_orient_means()
        gyro = self._current_gyro_means()
        if orient is None and gyro is None:
            log.info("calibration check skipped: no Orient/gyro channels live")
            return None
        orient_uids = self._orient_uids() if orient is not None else None
        gyro_uids = (tuple(self._rxc_channels.gyro)
                     if gyro is not None and self._rxc_channels is not None
                     else None)
        watched = list(orient_uids or ()) + list(gyro_uids or ())
        return {
            "orient": orient,
            "gyro": gyro,
            # Pinned so the "after" reading cannot come from different channels
            # than the "before" one: a re-pull or a re-resolve between the two
            # would otherwise be scored as if the device had moved.
            "orient_uids": orient_uids,
            "gyro_uids": gyro_uids,
            "offset_delta": (d_roll, d_pitch),
            "gyro_delta": d_gyro,
            "counts": {u: self.stats[u].count for u in watched
                       if u in self.stats},
            "faces_changed": (
                on_device is None
                or on_device.x_plus_face != edited.x_plus_face
                or on_device.z_plus_face != edited.z_plus_face
                or on_device.frame != edited.frame),
        }

    def _cancel_calibration_check(self) -> None:
        if self._imu_calib_after is not None:
            try:
                self.root.after_cancel(self._imu_calib_after)
            except Exception:                         # noqa: BLE001
                pass
            self._imu_calib_after = None
        self._imu_calib_check = None

    def _poll_calibration_check(self, tries: int = 0) -> None:
        """Wait for the recent window to refill with post-send samples.

        ChannelStats.mean is a 200-sample rolling window, so reading it too
        early averages the calibration in with the readings from before it.
        """
        self._imu_calib_after = None
        check = self._imu_calib_check
        if check is None:
            return
        if not self.device_ready:
            log.info("calibration check dropped: device went away")
            self._imu_calib_check = None
            return
        fresh = [self.stats[u].count - c for u, c in check["counts"].items()
                 if u in self.stats]
        if fresh and min(fresh) >= 150:
            self._evaluate_calibration_check()
            return
        if tries < 60:                                # ~1 min of 1 s polls
            self._imu_calib_after = self.root.after(
                1000, lambda: self._poll_calibration_check(tries + 1))
            return
        if fresh and min(fresh) >= 40:
            self._evaluate_calibration_check()
            return
        log.info("calibration check gave up: only %s new samples after the "
                 "send", min(fresh) if fresh else 0)
        self._imu_calib_check = None

    def _evaluate_calibration_check(self) -> None:
        check = self._imu_calib_check
        self._imu_calib_check = None
        if check is None:
            return
        if self._orient_uids() != check["orient_uids"]:
            log.info("calibration check: Orient channels changed since the "
                     "baseline (%s -> %s) — not comparable",
                     check["orient_uids"], self._orient_uids())
            check = {**check, "orient": None}
        d_roll, d_pitch = check["offset_delta"]
        samples = []
        orient_after = (self._channel_means(check["orient_uids"])
                        if check["orient_uids"] else None)
        if check["orient"] is not None and orient_after is not None:
            samples.append(("Orient PITCH", check["orient"][0],
                            orient_after[0], d_pitch))
            samples.append(("Orient ROLL", check["orient"][1],
                            orient_after[1], d_roll))
        angles = infer_apply_convention(samples, noise=1.0)

        gyro_uids = check["gyro_uids"]
        gyro_after = (self._channel_means(gyro_uids, minimum=1)
                      if gyro_uids else None)
        if gyro_uids and self._rxc_channels is not None and tuple(
                self._rxc_channels.gyro or ()) != tuple(gyro_uids):
            log.info("calibration check: gyro channels changed since the "
                     "baseline — not comparable")
            gyro_after = None
        if check["gyro"] is not None and gyro_after is not None:
            # Rates, not angles: no ±180 folding, and a tighter noise floor.
            bias = infer_apply_convention(
                [(f"Gyro {axis}", before, after, delta)
                 for axis, before, after, delta in zip(
                     "XYZ", check["gyro"], gyro_after, check["gyro_delta"])],
                wrap=False, noise=0.15)

        for label, result in (("offsets", angles), ("gyro bias", bias)):
            if result is None:
                continue
            log.info("calibration check (%s): %s [%s]", label,
                     result.summary, result.convention)
            for line in result.lines:
                log.info("  %s", line)
        if check["faces_changed"]:
            log.info("  note: faces/frame changed in the same send, so the "
                     "baseline moved too — send offsets alone to be sure")

        verdicts = [r for r in (angles, bias) if r is not None]
        if self._imu_busy:
            # A pull/send started while this was settling — the log has the
            # arithmetic; do not fight the status line for it.
            return
        if any(r.convention == CONVENTION_ADDS for r in verdicts):
            self.imu_status_lbl.configure(
                text=("⚠ device ADDED the calibration — negate the values "
                      "(README: sign convention)"),
                fg=BAD)
        elif any(r.worse for r in verdicts):
            self.imu_status_lbl.configure(
                text="⚠ calibration made the parked reading worse — see log",
                fg=WARN)
        elif all(r.convention == CONVENTION_SUBTRACTS for r in verdicts):
            self.imu_status_lbl.configure(
                text="✓ calibration verified on the live channels", fg=GOOD)

    def _release_imu_controls(self) -> None:
        """Clear the busy flag and re-enable whatever the state allows."""
        self._imu_busy = False
        self.imu_pull_btn.configure(state="normal")
        if self._imu_mapping is not None:
            self.imu_send_btn.configure(state="normal")
            if self.device_ready:
                self.imu_auto_btn.configure(state="normal")

    def _poller_alive(self) -> bool:
        try:
            return self.poller.is_alive()
        except RuntimeError:
            return False

    def _finish_send_imu(self, edited: ImuMapping, restart_stream: bool,
                         tries: int = 0) -> None:
        if self._poller_alive():
            if tries < 50:
                self.root.after(100, lambda: self._finish_send_imu(
                    edited, restart_stream, tries + 1))
                return
            log.error("poller still alive after stop - refusing send "
                      "(USB race)")
            self.imu_status_lbl.configure(
                text="USB busy - close ReXdesk / retry send", fg=BAD)
            self._release_imu_controls()
            return

        push_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "_push_mapping.rxc")
        dll_path = self.dll_path
        pulled = self._pulled_rxc

        def worker() -> None:
            result: dict = {"ok": False, "pushed": False, "error": None,
                            "decoded": None, "verify": None,
                            "mismatches": None}
            try:
                patched, _parsed = patch_imu_mapping(pulled, edited)
                with open(push_path, "wb") as fh:
                    fh.write(patched)
                io = ConfigIO(dll_path=dll_path)
                log.info("pushing IMU mapping via DPReconfigureFile (%s)",
                         push_path)
                io.push(push_path)
                result["pushed"] = True

                # Double-check on device: settle, re-pull, compare every field.
                # Retry once if the first pull is stale (device still applying).
                decoded = None
                verify = b""
                mismatches: list[str] = []
                for attempt in (1, 2):
                    time.sleep(0.8 if attempt == 1 else 1.5)
                    verify_path = io.pull()
                    try:
                        verify = verify_path.read_bytes()
                    finally:
                        try:
                            verify_path.unlink()
                        except OSError:
                            pass
                    decoded = decode_imu_mapping(verify)
                    if decoded is None:
                        mismatches = ["re-pull found no IMU_CONFIGURATION block"]
                        log.warning("verify attempt %d: no IMU block", attempt)
                        continue
                    mismatches = mappings_match(edited, decoded)
                    if not mismatches:
                        break
                    log.warning("verify attempt %d mismatch: %s",
                                attempt, "; ".join(mismatches))

                result["verify"] = verify or None
                result["decoded"] = decoded
                result["mismatches"] = mismatches
                if decoded is None or mismatches:
                    detail = "; ".join(mismatches) if mismatches else "unknown"
                    # Push already landed on the logger. Keep the re-pull bytes
                    # so the UI can sync to what the device actually has.
                    if decoded is None:
                        # Device accepted something but dropped the IMU block
                        # — treat as unsupported remapping.
                        result["error"] = "IMU not supported"
                        result["imu_unsupported"] = True
                    else:
                        result["error"] = (
                            f"pushed OK but device verify failed ({detail})")
                    log.error("%s", result["error"])
                else:
                    result["ok"] = True
                    log.info("IMU mapping sent and verified on device: %s",
                             decoded.summary())
            except Exception as exc:                  # noqa: BLE001
                log.exception("IMU config push failed")
                err = str(exc)
                # DPReconfigureFile "Bad Config" / reject after injecting an
                # IMU_CONFIGURATION block → device does not accept remapping.
                low = err.lower()
                if ("bad config" in low or "rejected" in low
                        or "dpreconfigurefile" in low):
                    result["error"] = "IMU not supported"
                    result["imu_unsupported"] = True
                else:
                    result["error"] = err
            finally:
                try:
                    if os.path.isfile(push_path):
                        os.unlink(push_path)
                except OSError:
                    pass
            self.root.after(0, lambda: self._complete_send_imu(
                result, restart_stream))

        threading.Thread(target=worker, daemon=True,
                         name="imu-config-push").start()

    def _restart_live_after_config(self) -> None:
        """Bring live IMU back after a pull/push without racing quiet-watch."""
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        # Give the logger time to finish applying the new RXC before StartLive.
        self._stream_grace_until = time.monotonic() + 20.0
        self._quiet_since = None
        self._ever_streamed = False
        self._stream_restarts = 0
        self._reidentifying = False
        self.status.configure(
            text="restarting live stream after config...", fg=WARN)
        log.info("restarting live stream after config (20s grace)")
        self.poller = Poller(self.dll, self.queue, aggressive_clean=True)
        self.poller.start()
        self._stream_t0 = time.monotonic()
        self._last_sample_count = self.sample_count

    def _complete_send_imu(self, result: dict, restart_stream: bool) -> None:
        try:
            if result.get("ok") and result.get("decoded") is not None:
                self._pulled_rxc = result["verify"]
                self._imu_mapping = result["decoded"]
                self._device_imu_mapping = result["decoded"]
                self._imu_block_injected = False
                if result.get("verify"):
                    self._apply_rxc_channels(
                        decode_imu_channels(result["verify"]))
                self._prev_mesh_attitude = None
                decoded = result["decoded"]
                self._apply_mapping_to_ui(decoded)
                try:
                    fwd_face = resolved_faces(decoded)[0]
                except ValueError:
                    fwd_face = decoded.x_plus_face
                self.imu_status_lbl.configure(
                    text=(f"✓ Forward = {fwd_face}  ·  set on device "
                          f"({decoded.summary()})"),
                    fg=GOOD)
                self.imu_dirty_lbl.configure(text="")
            elif result.get("imu_unsupported"):
                self.imu_status_lbl.configure(
                    text="IMU not supported", fg=BAD)
                self.imu_dirty_lbl.configure(text="")
                log.warning("device rejected IMU mapping push")
            elif result.get("pushed") and result.get("verify"):
                # Logger accepted the push; verify disagreed or was stale.
                # Sync UI to the re-pull so we do not keep editing against a
                # base RXC the device no longer has.
                self._pulled_rxc = result["verify"]
                decoded = result.get("decoded")
                if decoded is not None:
                    self._imu_mapping = decoded
                    self._device_imu_mapping = decoded
                    self._imu_block_injected = False
                    self._apply_rxc_channels(
                        decode_imu_channels(result["verify"]))
                    self._prev_mesh_attitude = None
                    self._apply_mapping_to_ui(decoded)
                self.imu_status_lbl.configure(
                    text=result.get("error") or "pushed; verify mismatched",
                    fg=WARN)
                self.imu_dirty_lbl.configure(text="re-check")
            else:
                self.imu_status_lbl.configure(
                    text=result.get("error") or "send failed", fg=BAD)
                err = (result.get("error") or "").lower()
                if "rc=6" in err or "no rxc written" in err:
                    # Same wedge as pull: do not restart live on a dead handle.
                    restart_stream = False
                    self.status.configure(
                        text="USB wedged after config send — close ReXdesk, "
                             "replug logger, then retry",
                        fg=BAD)
        finally:
            self._release_imu_controls()
            if restart_stream and self.device_ready:
                # Delay restart so DPReconfigureFile can fully settle.
                self._stream_grace_until = time.monotonic() + 20.0
                self.root.after(1500, self._restart_live_after_config)
                if result.get("ok") and self._imu_calib_check is not None:
                    # Only start looking once the restart grace has passed.
                    self._imu_calib_after = self.root.after(
                        22000, self._poll_calibration_check)
                else:
                    self._cancel_calibration_check()
            else:
                # No stream coming back — nothing to measure the sign against.
                self._cancel_calibration_check()

    # --------------------------------------------------- auto-detect mounting

    def _current_raw_accel_means(self) -> tuple[float, float, float] | None:
        """Mean accel per axis (g) exactly as the USB stream carries it.

        This is the logger's OUTPUT frame, not the raw chip frame: the device
        applies its face remap here too (see accel_stream_to_case). It is the
        frame the firmware applies Manual Offset / Orient in, which is why the
        level-offset path wants this vector rather than the mesh/case one.
        """
        if not self.axes:
            return None
        if not all(u in self.stats and self.stats[u].count >= 10
                   for u in self.axes):
            return None
        return tuple(self.stats[u].mean for u in self.axes)

    def _current_accel_means(self) -> tuple[float, float, float] | None:
        """Mean accel per axis (g) in the enclosure/case (mesh) frame.

        USB samples with the device's face remap undone and the per-model
        chip-mounting rotation applied (_accel_for_mesh). This is the physical
        "which way is the box lying" vector, so it is what detect_mount_up /
        face names / the nav cube need -- NOT level_offset, which works in the
        firmware's output frame.
        """
        stream = self._current_raw_accel_means()
        if stream is None:
            return None
        return self._accel_for_mesh(stream)

    def _current_gyro_means(self) -> tuple[float, float, float] | None:
        """Mean gyro per axis (deg/s) from the pulled RXC's gyro UIDs, or None
        if the stream carries no gyro triple."""
        gyro = self._rxc_channels.gyro if self._rxc_channels else None
        if not gyro or not all(u in self.stats for u in gyro):
            return None
        return tuple(self.stats[u].mean for u in gyro)

    def _orient_uids(self) -> tuple[int, int] | None:
        """(pitch, roll) Orient UIDs named by the pulled config, or None.

        Deliberately the config's ORIENTATION producers and not
        `attitude_channels`: that can fall back to picking a pair whose VALUES
        currently match host-computed gravity (see live_imu.resolve_attitude),
        and a calibration moves exactly the values it matched on. The sign
        check scores channels the config named, or it scores nothing.
        """
        channels = self._rxc_channels
        if channels is None or not channels.has_attitude:
            return None
        if channels.pitch is None or channels.roll is None:
            return None
        return (channels.pitch, channels.roll)

    def _channel_means(self, uids, minimum: int = 10
                       ) -> tuple[float, ...] | None:
        """Recent-window means for `uids`, or None until all have data."""
        stats = [self.stats.get(u) for u in uids]
        if any(s is None or len(s.recent) < minimum for s in stats):
            return None
        return tuple(s.mean for s in stats)

    def _current_orient_means(self) -> tuple[float, float] | None:
        """Mean Orient (pitch, roll) in degrees over the recent window."""
        uids = self._orient_uids()
        if uids is None:
            return None
        means = self._channel_means(uids)
        return None if means is None else (means[0], means[1])

    def _auto_detect_mounting(self) -> None:
        """Read the parked device's gravity and open the confirm dialog.

        Gravity fixes the UP face; the user chooses FORWARD in the dialog, and
        nothing is written until they press Apply.
        """
        if self._imu_busy:
            return
        if not self.device_ready:
            self.imu_status_lbl.configure(text="no device", fg=WARN)
            return
        if self._imu_mapping is None or self._pulled_rxc is None:
            self.imu_status_lbl.configure(
                text="pull a config before auto-detect", fg=WARN)
            return
        accel = self._current_accel_means()
        if accel is None:
            self.imu_status_lbl.configure(
                text="no live accelerometer yet - wait for the stream", fg=WARN)
            return
        accel_raw = self._current_raw_accel_means()
        gyro = self._current_gyro_means()
        mag = math.sqrt(sum(c * c for c in accel))
        det = detect_mount_up(accel)
        log.info("auto-detect: up=%s tilt=%.1f mag=%.3f gyro=%s",
                 det.up_face, det.tilt_deg, mag, gyro)
        self._open_auto_detect_dialog(det, accel, accel_raw, mag, gyro)

    def _recent_spread(self, uids, *, last_n: int | None = 50) -> float | None:
        """Largest peak-to-peak swing across `uids` over the recent window.

        A steady signal barely moves; motion shows up as spread. This is what
        tells "still" from "moving" -- NOT the absolute reading, since a
        stationary MEMS gyro sits at its bias (often several °/s) and a
        stationary accel channel sits at whatever gravity component it sees.

        `last_n` limits the check to the freshest samples so a jostle while
        mounting does not keep the warning alive for the whole 200-sample
        history (~2 s). None = use the full recent buffer.
        """
        spreads = []
        for u in uids:
            if u not in self.stats or len(self.stats[u].recent) < 5:
                continue
            recent = self.stats[u].recent
            window = recent if last_n is None else recent[-last_n:]
            if len(window) < 5:
                continue
            spreads.append(max(window) - min(window))
        return max(spreads) if spreads else None

    def _auto_detect_warnings(self, det, mag, gyro,
                              *, use_bias: bool = False) -> list[str]:
        msgs: list[str] = []
        if not 0.85 <= mag <= 1.15:
            msgs.append(f"gravity is {mag:.2f} g, not ~1.0 - make sure the "
                        "device is still before applying.")
        # Motion = the samples are CHANGING, seen as accel spread. The gyro's
        # non-zero rest value is bias (what gyro-bias comp captures), not
        # movement, so it must never trigger a "moving" warning.
        # Use ~0.5 s of freshest samples so waiting with the dialog open works.
        accel_pp = self._recent_spread(self.axes, last_n=50) if self.axes else None
        if accel_pp is not None and accel_pp > 0.12:
            msgs.append(f"accelerometer is swinging ±{accel_pp / 2:.02f} g "
                        "- something is moving; let it settle before applying.")
        if det.tilt_deg > 35.0:
            msgs.append(f"the up face is {det.tilt_deg:.0f}° off vertical "
                        "- park on level ground so up is unambiguous.")
        # Gyro bias capture: a stationary MEMS often sits at several deg/s
        # (bias itself — seen ~7–10 on the bench). Reject motion via sample
        # *spread*, not mean magnitude. Only treat a huge mean as "spinning".
        if use_bias and gyro is not None:
            gyro_uids = (self._rxc_channels.gyro
                         if self._rxc_channels is not None else None)
            gyro_pp = (self._recent_spread(gyro_uids, last_n=50)
                       if gyro_uids else None)
            if gyro_pp is not None and gyro_pp > 8.0:
                msgs.append(
                    f"gyro is swinging ±{gyro_pp / 2:.1f} deg/s "
                    "- wait until it settles before writing bias.")
            else:
                gmag = math.sqrt(sum(c * c for c in gyro))
                if gmag > 80.0:
                    msgs.append(
                        f"gyro mean is {gmag:.0f} deg/s - device looks like "
                        "it is spinning; untick gyro bias or hold still.")
        return msgs

    def _open_auto_detect_dialog(self, det, accel, accel_raw, mag, gyro) -> None:
        frame = self.imu_frame_var.get()
        use_offset = bool(self.imu_use_offset.get())
        use_bias = bool(self.imu_use_bias.get())
        uid = self._imu_mapping.uid

        win = tk.Toplevel(self.root)
        win.title("Auto-detect mounting")
        win.configure(bg=BG)
        win.transient(self.root)
        win.resizable(False, False)
        pad = 16

        tk.Label(win, text="DETECTED FROM GRAVITY", bg=BG, fg=MUTED,
                 font=F_TINY_B).pack(anchor="w", padx=pad, pady=(pad, 2))
        up_lbl = tk.Label(win, text=f"UP face:  {det.up_face}", bg=BG,
                          fg=self.accent, font=F_HEAD)
        up_lbl.pack(anchor="w", padx=pad)
        gravity_lbl = tk.Label(
            win,
            text=(f"tilt {det.tilt_deg:.1f}° off vertical    "
                  f"gravity {mag:.2f} g"),
            bg=BG, fg=MUTED, font=F_TINY)
        gravity_lbl.pack(anchor="w", padx=pad)

        warn_frame = tk.Frame(win, bg=BG)
        warn_frame.pack(anchor="w", fill="x", padx=pad)

        tk.Label(win, text="WHICH FACE POINTS FORWARD?", bg=BG, fg=MUTED,
                 font=F_TINY_B).pack(anchor="w", padx=pad, pady=(14, 2))
        tk.Label(win, text="(the vehicle's direction of travel)", bg=BG,
                 fg=MUTED, font=F_TINY).pack(anchor="w", padx=pad)

        current = self._imu_mapping.x_plus_face
        default_fwd = (current if current in det.forward_candidates
                       else det.forward_candidates[0])
        fwd_var = tk.StringVar(value=default_fwd)
        radios = tk.Frame(win, bg=BG)
        radios.pack(anchor="w", padx=pad, pady=(4, 0))
        for face in det.forward_candidates:
            tk.Radiobutton(
                radios, text=face, value=face, variable=fwd_var,
                command=lambda: self._refresh_auto_preview(),
                bg=BG, fg=FG, selectcolor=PANEL, activebackground=BG,
                activeforeground=FG, font=F_LABEL, anchor="w",
                highlightthickness=0, bd=0).pack(side="left", padx=(0, 10))

        # Coordinate frame: FLU vs FRD, as a grey switch with a live triad so
        # the acronyms are self-explanatory. Feeds ctx["frame"] -> preview/Apply.
        tk.Label(win, text="COORDINATE FRAME", bg=BG, fg=MUTED,
                 font=F_TINY_B).pack(anchor="w", padx=pad, pady=(14, 2))
        frame_var = tk.StringVar(value=frame)
        frame_row = tk.Frame(win, bg=BG)
        frame_row.pack(anchor="w", padx=pad, fill="x")
        frame_switch = tk.Canvas(frame_row, width=118, height=26, bg=BG,
                                 highlightthickness=0, cursor="hand2")
        frame_switch.pack(side="left", pady=(2, 0))
        frame_triad = tk.Canvas(frame_row, width=120, height=100, bg=PANEL,
                                highlightthickness=0)
        frame_triad.pack(side="left", padx=(16, 0))
        frame_legend = tk.Label(frame_row, text="", bg=BG, fg=FG,
                                font=F_TINY, justify="left")
        frame_legend.pack(side="left", anchor="n", padx=(10, 0))

        def render_frame_ui():
            frd = frame_var.get() == "FRD"
            self._draw_frame_switch(frame_switch, frd)
            self._draw_frame_triad(frame_triad, frd)
            frame_legend.configure(
                text=("FRD\nForward\nRight\nDown" if frd
                      else "FLU\nForward\nLeft\nUp"))

        def toggle_frame(_event=None):
            frame_var.set("FLU" if frame_var.get() == "FRD" else "FRD")
            if self._auto_ctx is not None:
                self._auto_ctx["frame"] = frame_var.get()
            render_frame_ui()
            self._refresh_auto_preview()

        frame_switch.bind("<Button-1>", toggle_frame)
        render_frame_ui()

        # Same flags as ReXdesk / the side panel — toggled here so Apply does
        # not depend on remembering to tick them on the main form first.
        tk.Label(win, text="OPTIONAL COMPENSATION", bg=BG, fg=MUTED,
                 font=F_TINY_B).pack(anchor="w", padx=pad, pady=(14, 2))
        offset_var = tk.BooleanVar(value=use_offset)
        bias_var = tk.BooleanVar(value=use_bias)
        ttk.Checkbutton(
            win, text="Use Manual Offset",
            variable=offset_var,
            command=lambda: self._on_auto_flag_toggle(),
        ).pack(anchor="w", padx=pad, pady=(2, 0))
        tk.Label(win, text="auto-level residual tilt into roll/pitch offsets",
                 bg=BG, fg=MUTED, font=F_TINY).pack(anchor="w", padx=pad + 20)
        ttk.Checkbutton(
            win, text="Use Manual Gyro Bias Compensation",
            variable=bias_var,
            command=lambda: self._on_auto_flag_toggle(),
        ).pack(anchor="w", padx=pad, pady=(8, 0))
        tk.Label(win, text="write the stationary gyro mean as bias (zero drift)",
                 bg=BG, fg=MUTED, font=F_TINY).pack(anchor="w", padx=pad + 20)
        tk.Label(win,
                 text=("both are captured as measured, for a device that "
                       "SUBTRACTS them.\nafter Apply the parked channels are "
                       "re-read to confirm it did."),
                 bg=BG, fg=MUTED, font=F_TINY, justify="left").pack(
                     anchor="w", padx=pad + 20, pady=(6, 0))

        tk.Label(win, text="RESULT", bg=BG, fg=MUTED,
                 font=F_TINY_B).pack(anchor="w", padx=pad, pady=(14, 2))
        preview_lbl = tk.Label(win, text="", bg=PANEL, fg=FG, font=M_TINY,
                               justify="left", anchor="w", padx=10, pady=8)
        preview_lbl.pack(fill="x", padx=pad)

        # Closure state the preview and Apply share. Live poll refreshes
        # accel/gyro/up so waiting with the dialog open clears settle warnings.
        # accel = mesh/case (face detect); accel_raw = sensor frame (offsets).
        self._auto_ctx = {
            "det": det, "accel": accel, "accel_raw": accel_raw, "gyro": gyro,
            "frame": frame,
            "uid": uid, "use_offset": use_offset, "use_bias": use_bias,
            "offset_var": offset_var, "bias_var": bias_var,
            "fwd_var": fwd_var, "preview_lbl": preview_lbl, "mapping": None,
            "win": win, "up_lbl": up_lbl, "gravity_lbl": gravity_lbl,
            "warn_frame": warn_frame, "radios": radios, "poll_after": None,
        }
        self._refresh_auto_warnings()
        self._refresh_auto_preview()
        self._schedule_auto_detect_poll()

        btns = tk.Frame(win, bg=BG)
        btns.pack(fill="x", padx=pad, pady=(14, pad))

        def on_cancel(_event=None):
            self._cancel_auto_detect_poll()
            self._auto_ctx = None
            try:
                win.grab_release()
            except tk.TclError:
                pass
            win.destroy()

        def on_apply():
            ctx = self._auto_ctx
            # Prefer the freshest settled reading for offsets/bias.
            if ctx is not None:
                self._refresh_auto_detect_sample(rebuild_radios=False)
                self._refresh_auto_preview()
            mapping = ctx.get("mapping") if ctx else None
            warnings = []
            if ctx is not None:
                mag_now = math.sqrt(sum(c * c for c in ctx["accel"]))
                warnings = self._auto_detect_warnings(
                    ctx["det"], mag_now, ctx["gyro"],
                    use_bias=bool(ctx.get("use_bias")))
            if warnings:
                self._refresh_auto_warnings()
                return
            self._cancel_auto_detect_poll()
            self._auto_ctx = None
            try:
                win.grab_release()
            except tk.TclError:
                pass
            win.destroy()
            if mapping is not None:
                self._apply_auto_mapping(mapping)

        ttk.Button(btns, text="Apply to device", command=on_apply).pack(
            side="right")
        ttk.Button(btns, text="Cancel", command=on_cancel).pack(
            side="right", padx=(0, 8))
        win.protocol("WM_DELETE_WINDOW", on_cancel)
        win.bind("<Escape>", on_cancel)

        # Modal: centre on the parent and take the grab once it is mapped.
        win.update_idletasks()
        px = self.root.winfo_rootx() + (self.root.winfo_width()
                                        - win.winfo_width()) // 2
        py = self.root.winfo_rooty() + 80
        win.geometry(f"+{max(px, 0)}+{max(py, 0)}")
        win.grab_set()
        win.focus_set()

    def _dismiss_auto_detect(self, reason: str | None = None) -> None:
        """Close the auto-detect dialog if open (hot-swap / teardown)."""
        ctx = self._auto_ctx
        if not ctx:
            return
        self._cancel_auto_detect_poll()
        win = ctx.get("win")
        self._auto_ctx = None
        if win is not None:
            try:
                win.grab_release()
            except tk.TclError:
                pass
            try:
                if win.winfo_exists():
                    win.destroy()
            except tk.TclError:
                pass
        if reason:
            log.info("auto-detect dismissed: %s", reason)
            self.imu_status_lbl.configure(text=reason, fg=WARN)

    def _cancel_auto_detect_poll(self) -> None:
        ctx = self._auto_ctx
        if not ctx:
            return
        after_id = ctx.get("poll_after")
        if after_id is not None:
            try:
                self.root.after_cancel(after_id)
            except (tk.TclError, ValueError):
                pass
            ctx["poll_after"] = None

    def _schedule_auto_detect_poll(self) -> None:
        ctx = self._auto_ctx
        if not ctx:
            return
        self._cancel_auto_detect_poll()
        ctx["poll_after"] = self.root.after(300, self._poll_auto_detect)

    def _poll_auto_detect(self) -> None:
        ctx = self._auto_ctx
        if not ctx:
            return
        win = ctx.get("win")
        try:
            if win is None or not win.winfo_exists():
                self._auto_ctx = None
                return
        except tk.TclError:
            self._auto_ctx = None
            return
        self._refresh_auto_detect_sample(rebuild_radios=True)
        self._refresh_auto_warnings()
        self._refresh_auto_preview()
        self._schedule_auto_detect_poll()

    def _refresh_auto_detect_sample(self, *, rebuild_radios: bool) -> None:
        """Pull a fresh accel mean into the open auto-detect dialog."""
        ctx = self._auto_ctx
        if not ctx:
            return
        accel = self._current_accel_means()
        if accel is None:
            return
        accel_raw = self._current_raw_accel_means()
        gyro = self._current_gyro_means()
        det = detect_mount_up(accel)
        mag = math.sqrt(sum(c * c for c in accel))
        prev = ctx["det"]
        ctx["det"] = det
        ctx["accel"] = accel
        ctx["accel_raw"] = accel_raw
        ctx["gyro"] = gyro
        ctx["up_lbl"].configure(text=f"UP face:  {det.up_face}")
        ctx["gravity_lbl"].configure(
            text=(f"tilt {det.tilt_deg:.1f}° off vertical    "
                  f"gravity {mag:.2f} g"))
        if rebuild_radios and det.up_face != prev.up_face:
            self._rebuild_auto_forward_radios(det)

    def _rebuild_auto_forward_radios(self, det) -> None:
        ctx = self._auto_ctx
        if not ctx:
            return
        radios = ctx.get("radios")
        if radios is None:
            return
        for child in radios.winfo_children():
            child.destroy()
        cur = ctx["fwd_var"].get()
        if cur not in det.forward_candidates:
            ctx["fwd_var"].set(det.forward_candidates[0])
        for face in det.forward_candidates:
            tk.Radiobutton(
                radios, text=face, value=face, variable=ctx["fwd_var"],
                command=lambda: self._refresh_auto_preview(),
                bg=BG, fg=FG, selectcolor=PANEL, activebackground=BG,
                activeforeground=FG, font=F_LABEL, anchor="w",
                highlightthickness=0, bd=0).pack(side="left", padx=(0, 10))

    def _sync_auto_flags_from_ui(self) -> None:
        """Copy dialog checkboxes into `_auto_ctx` flags used by preview/Apply."""
        ctx = self._auto_ctx
        if not ctx:
            return
        offset_var = ctx.get("offset_var")
        bias_var = ctx.get("bias_var")
        if offset_var is not None:
            ctx["use_offset"] = bool(offset_var.get())
        if bias_var is not None:
            ctx["use_bias"] = bool(bias_var.get())

    def _on_auto_flag_toggle(self) -> None:
        self._sync_auto_flags_from_ui()
        self._refresh_auto_warnings()
        self._refresh_auto_preview()

    def _refresh_auto_warnings(self) -> None:
        ctx = self._auto_ctx
        if not ctx:
            return
        self._sync_auto_flags_from_ui()
        frame = ctx.get("warn_frame")
        if frame is None:
            return
        for child in frame.winfo_children():
            child.destroy()
        mag = math.sqrt(sum(c * c for c in ctx["accel"]))
        for msg in self._auto_detect_warnings(
                ctx["det"], mag, ctx["gyro"],
                use_bias=bool(ctx.get("use_bias"))):
            tk.Label(frame, text=f"⚠  {msg}", bg=BG, fg=WARN, font=F_TINY,
                     wraplength=360, justify="left").pack(
                         anchor="w", pady=(4, 0))
        settled = not frame.winfo_children()
        if settled:
            tk.Label(frame, text="settled — ready to apply", bg=BG, fg=GOOD,
                     font=F_TINY).pack(anchor="w", pady=(4, 0))

    def _refresh_auto_preview(self) -> None:
        ctx = self._auto_ctx
        if not ctx:
            return
        self._sync_auto_flags_from_ui()
        fwd = ctx["fwd_var"].get()
        try:
            mapping = build_auto_mapping(
                ctx["uid"], fwd, ctx["det"].up_face, ctx["frame"],
                accel_sensor=ctx.get("accel_raw") or ctx["accel"],
                use_manual_offset=ctx["use_offset"],
                use_manual_gyro_bias=ctx["use_bias"],
                gyro_bias=ctx["gyro"])
        except ValueError as exc:
            ctx["mapping"] = None
            ctx["preview_lbl"].configure(text=str(exc), fg=BAD)
            return
        ctx["mapping"] = mapping
        lines = [f"X+ = {mapping.x_plus_face}     Z+ = {mapping.z_plus_face}"
                 f"     frame = {mapping.frame}"]
        if ctx["use_offset"]:
            lines.append(
                f"manual offset (auto-level):  roll {mapping.roll_offset:+.2f}"
                f"  pitch {mapping.pitch_offset:+.2f}  yaw "
                f"{mapping.yaw_offset:+.2f}  deg")
        else:
            lines.append("manual offset:  off")
        if ctx["use_bias"]:
            if ctx["gyro"] is not None:
                lines.append(
                    f"gyro bias:  x {mapping.gyro_x_bias:+.3f}  "
                    f"y {mapping.gyro_y_bias:+.3f}  "
                    f"z {mapping.gyro_z_bias:+.3f}  deg/s")
            else:
                lines.append("gyro bias:  on, but no gyro channel in the "
                             "stream - leaving 0")
        else:
            lines.append("gyro bias:  off")
        ctx["preview_lbl"].configure(text="\n".join(lines), fg=FG)

    def _apply_auto_mapping(self, mapping: ImuMapping) -> None:
        """Load an auto-detected mapping into the panel and send it, reusing the
        same patch/push/verify path as the manual Send."""
        self._imu_mapping = mapping
        self._apply_mapping_to_ui(mapping)
        self._imu_dirty = True
        self.imu_dirty_lbl.configure(text="unsaved (auto-detected)")
        self._set_imu_dirty_style(True)
        self._redraw_static()
        log.info("auto-detected mapping queued for send: %s (offset=%s bias=%s)",
                 mapping.summary(), mapping.use_manual_offset,
                 mapping.use_manual_gyro_bias)
        self._send_imu_mapping()

    # -------------------------------------------------------------- events

    # ------------------------------------------------------- view swapping

    def _build_viewport_header(self, parent: tk.Frame) -> None:
        """Blender-style toolbar strip on the top edge of the 3D viewport.

        Carries the view toggles (as native-drawn icon buttons) and the device
        dropdown, moved off the cramped app header and out of the right panel.
        Lives directly in ``parent`` (the left column), above ``view_host``, so
        it survives renderer swaps -- which rebuild only ``view_host``.
        """
        bar = tk.Frame(parent, bg=VHEAD)
        bar.pack(fill="x", side="top")
        # A 1px line under the strip reads as the seam between header and view.
        tk.Frame(parent, bg=HEADER, height=1).pack(fill="x", side="top")

        left = tk.Frame(bar, bg=VHEAD)
        left.pack(side="left", padx=6, pady=3)

        def add_icon(paint, command, tooltip):
            btn = IconButton(left, paint, command, tooltip=tooltip)
            btn.pack(side="left", padx=1)
            return btn

        # Order mirrors the old two-row cluster: playback, then overlays, then
        # renderer -- grouped with a hair of extra space between groups.
        self.freeze_btn = add_icon(_icon_pause, self._toggle_freeze,
                                   "Freeze stream")
        tk.Frame(left, bg=VHEAD, width=8).pack(side="left")
        self.grid_btn = add_icon(_icon_grid, self._toggle_grid, "Grid floor")
        self.arcs_btn = add_icon(_icon_arc, self._toggle_arcs,
                                 "Firmware attitude arcs")
        self.ublox_btn = add_icon(_icon_triad, self._toggle_ublox_axes,
                                  "Ublox triad (AIR)")
        self.navcube_btn = add_icon(_icon_cube, self._toggle_nav_cube,
                                    "Orientation cube")
        tk.Frame(left, bg=VHEAD, width=8).pack(side="left")
        self.renderer_btn = add_icon(_icon_gpu, self._toggle_renderer,
                                     "Renderer")

        # Device-type override, right-aligned like Blender's header dropdowns.
        right = tk.Frame(bar, bg=VHEAD)
        right.pack(side="right", padx=8, pady=3)
        dev_mark = tk.Canvas(right, width=BTN_SIZE, height=BTN_SIZE, bg=VHEAD,
                             highlightthickness=0, bd=0)
        _icon_cube(dev_mark, MUTED)
        dev_mark.pack(side="left", padx=(0, 8))
        self.model_combo = ttk.Combobox(
            right, textvariable=self.model_var, state="readonly",
            values=list(self._model_choices), width=14)
        self.model_combo.pack(side="left")
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_override)
        self._bind_combo_wheel(self.model_combo)

        # Paint the initial ON/OFF state onto the fresh buttons.
        self.freeze_btn.set_active(self.frozen)
        self.grid_btn.set_active(self.show_grid)
        self.navcube_btn.set_active(self.show_nav_cube)
        self._update_arcs_button()
        self._update_ublox_button()
        self._update_renderer_button()

    def _build_view(self) -> None:
        """Create the active view widget inside view_host.

        The two renderers deliberately show different geometry: the GPU path
        draws the detailed FBX enclosure, the software path a primitive box.
        Feeding 5,288 triangles to the Tk canvas renders at ~10 fps on a
        low-spec laptop, so the fallback keeps its own low-poly mesh.
        """
        # Drop references BEFORE destroy so a concurrent tick/redraw cannot
        # call into a half-dead OpenGLFrame (that path hard-crashes on Windows).
        # Free GPU resources first while the context is still alive.
        old_gl = self.glview
        self.canvas = None
        self.glview = None
        if old_gl is not None:
            try:
                old_gl.release_gl_resources()
            except Exception:                         # noqa: BLE001
                log.debug("GL resource release failed", exc_info=True)
        for child in list(self.view_host.winfo_children()):
            try:
                child.destroy()
            except tk.TclError:
                pass

        # No device: show a waiting message instead of a view. Done by
        # replacing the widget rather than overlaying one, because a Tk label
        # placed on top of an OpenGL frame does not reliably composite on
        # Windows.
        if not self.device_ready:
            waiting = tk.Frame(self.view_host, bg=BG)
            waiting.pack(fill="both", expand=True)
            # Plain ASCII only -- an exotic glyph risks a missing-font box on
            # the bench PC, and it broke a cp1252 console during testing.
            tk.Label(waiting, text="[ ---- ]", bg=BG, fg=self.accent,
                     font=M_SPLASH).pack(pady=(0, 10))
            tk.Label(waiting, text="Plug in a ReXgen", bg=BG, fg=FG,
                     font=F_SPLASH).pack()
            tk.Label(waiting,
                     text="waiting for a device on USB...",
                     bg=BG, fg=MUTED, font=F_LABEL).pack(pady=(8, 18))
            tk.Label(waiting,
                     text=("ReXdesk must be CLOSED - it holds the USB handle\n"
                           "the viewer will pick the device up automatically"),
                     bg=BG, fg=MUTED, font=M_LABEL,
                     justify="center").pack()
            self.waiting_frame = waiting
            return

        if self.renderer_kind == "gl" and self.gl_mesh is not None:
            try:
                width, height = self._view_size(self.view_host)
                self.glview = gl_render.GLView(
                    self.view_host, self.gl_mesh,
                    model_path=self.model_path,
                    model_rotation=self.model_rotation,
                    width=width, height=height)
                self.glview.pack(fill="both", expand=True)
                # Do NOT bind <Configure> on the GL widget. OpenGLFrame already
                # redraws on resize; calling tkExpose from our handler re-enters
                # the GL context mid-configure and hard-crashes on Windows.
                self.glview.show_grid = self.show_grid
                self.glview.show_arcs = self.show_arcs
                self.glview.show_ublox_axes = (
                    self.show_ublox_axes and self.ident.model.has_modem)
                self.glview.show_nav_cube = self.show_nav_cube
                self._bind_mouse(self.glview)
                # The report is only populated once GL has initialised, so
                # check again shortly after the first frame.
                self.root.after(400, self._update_texture_status)
                return
            except Exception as exc:                  # noqa: BLE001
                self.gl_error = f"{type(exc).__name__}: {exc}"
                self.renderer_kind = "tk"
                for child in self.view_host.winfo_children():
                    child.destroy()

        self.canvas = tk.Canvas(self.view_host, bg=BG, highlightthickness=0,
                                cursor="fleur")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_view_configure)
        self.renderer = mesh3d.Renderer(self.canvas)
        self._bind_mouse(self.canvas)

    def _view_size(self, widget) -> tuple[int, int]:
        """Pixel size for projection -- never trust a freshly packed 1x1."""
        try:
            width = int(widget.winfo_width())
            height = int(widget.winfo_height())
        except tk.TclError:
            return self._last_view_size
        if width >= 32 and height >= 32:
            self._last_view_size = (width, height)
            return width, height
        # Widget not laid out yet: use the already-sized host, then the cache.
        try:
            host_w = int(self.view_host.winfo_width())
            host_h = int(self.view_host.winfo_height())
        except tk.TclError:
            return self._last_view_size
        if host_w >= 32 and host_h >= 32:
            self._last_view_size = (host_w, host_h)
            return host_w, host_h
        return self._last_view_size

    def _on_view_configure(self, event) -> None:
        """Tk canvas only: redraw once the new widget receives its real size."""
        if event.width < 32 or event.height < 32:
            return
        if self.renderer_kind != "tk" or self.canvas is None:
            return
        prev = self._last_view_size
        self._last_view_size = (int(event.width), int(event.height))
        if self._last_view_size != prev:
            self._redraw_static()

    def _bind_mouse(self, widget) -> None:
        widget.bind("<ButtonPress-1>", self._on_drag_start)
        widget.bind("<B1-Motion>", self._on_drag)
        widget.bind("<ButtonRelease-1>", self._on_drag_end)
        widget.bind("<Double-Button-1>", self._on_reset_view)
        # Windows/macOS deliver <MouseWheel>; X11 uses buttons 4 and 5.
        widget.bind("<MouseWheel>", self._on_wheel)
        widget.bind("<Button-4>", lambda e: self._zoom(1.1))
        widget.bind("<Button-5>", lambda e: self._zoom(1 / 1.1))

    @property
    def _camera(self):
        """Whichever renderer owns the camera right now, or None."""
        if self.renderer_kind == "gl":
            return self.glview
        return getattr(self, "renderer", None)

    def _toggle_renderer(self) -> None:
        # Read the outgoing camera BEFORE flipping the kind -- _camera resolves
        # against renderer_kind, so flipping first looks up the widget that has
        # not been built yet.
        old = self._camera
        if self.renderer_kind == "gl":
            target = "tk"
        else:
            if self.gl_mesh is None:
                self._report_gl_unavailable()
                return
            target = "gl"

        camera = None
        if old is not None:
            camera = (old.azimuth, old.elevation, old.zoom)

        self.renderer_kind = target
        self._build_view()

        # Carry the camera across so the swap is not disorienting.
        new = self._camera
        if new is not None and camera is not None:
            new.azimuth, new.elevation, new.zoom = camera
            new._update_view()
        self._update_renderer_button()
        self._update_arcs_button()
        self._update_ublox_button()
        # Force a layout pass so a fresh Tk canvas has a real size before the
        # first paint. Do not poke OpenGL here -- its first expose must come
        # from OpenGLFrame after the context exists (calling tkExpose during
        # update_idletasks/Configure hard-crashes on Windows).
        self.root.update_idletasks()
        if self.renderer_kind == "tk":
            self._redraw_static()
            self.root.after_idle(self._redraw_static)
        elif self.glview is not None:
            # Cache size only; let the widget paint itself.
            self._view_size(self.glview)

    def _report_gl_unavailable(self) -> None:
        from tkinter import messagebox
        lines = [
            "Detailed FBX view needs OpenGL packages in 32-bit Python.",
            "The app still works with the software renderer; IMU pull/send",
            "are unaffected — but always install OpenGL via run_viewer.bat",
            "(or the command below) into py -3-32, never plain 64-bit pip.",
            "",
            f"Reason: {self.gl_error or 'unknown'}",
            "",
            "Install with:",
            "    py -3-32 -m pip install -r requirements-gl.txt",
            "",
            "Keep the .fbx files next to viewer.py (or in Downloads).",
            "Then fully restart the viewer (close this window first).",
        ]
        messagebox.showinfo("OpenGL renderer unavailable", chr(10).join(lines))

    def _nudge_model(self, axis: int, degrees: float) -> None:
        """Rotate the MESH only, in 90-degree steps, to align it with the IMU.

        This corrects the model, never the measurement -- pitch/roll and the
        XYZ readout are untouched. Once the mesh matches the physical unit,
        copy the printed value into MODEL_ROTATION so it persists.
        """
        if self.renderer_kind != "gl" or self.glview is None:
            return
        self.model_rotation[axis] = (self.model_rotation[axis] + degrees) % 360
        rotation = tuple(self.model_rotation)
        self.glview.model_rotation = rotation
        self.glview._prepare_geometry()
        self.glview._ready = False          # geometry changed; re-upload
        message = (f'MODEL_ROTATION["{self.ident.model.key}"] = '
                   f'({rotation[0]:.0f}, {rotation[1]:.0f}, {rotation[2]:.0f})')
        print(message)
        log.info("mesh nudged: %s", message)
        self._update_rotation_label()
        self._redraw_static()

    def _update_rotation_label(self) -> None:
        """Console only -- see the note in _build about developer diagnostics."""
        rot = self.model_rotation
        if any(abs(a) > 1e-6 for a in rot):
            print(f"mesh rotation {rot[0]:.0f},{rot[1]:.0f},{rot[2]:.0f}")

    def _device_angles(self) -> tuple:
        """(roll, pitch, yaw) straight from the device, in degrees.

        Returns None per axis only when the device does not stream that
        channel at all, so the renderer can hide that arc.

        YAW IS FULLY WIRED UP but reads a constant 0.0 on current hardware:
        rotation about the vertical axis cannot be observed from gravity, so it
        needs a magnetometer or fused GNSS heading. That is expected, not a
        fault. The arc is left live deliberately -- when a unit with a heading
        source arrives it will start moving with no code change.
        """
        channels = self.attitude_channels

        def read(key):
            if not channels:
                return None
            uid = channels.get(key)
            if uid is None or uid not in self.stats:
                return None
            return self.stats[uid].last

        roll, pitch, yaw = read("roll"), read("pitch"), read("yaw")

        # FALL BACK to the host-derived angles when the device channels are not
        # resolved. The arcs are the primary readout -- they must never simply
        # vanish, which is what happened when resolution failed and all three
        # angles came back None. Yaw has no gravity-derived equivalent, so it
        # stays absent rather than being faked as 0.
        if pitch is None or roll is None:
            if self.axes and all(u in self.stats for u in self.axes):
                ax, ay, az = (self.stats[u].last for u in self.axes)
                derived_pitch, derived_roll = gravity_angles(ax, ay, az)
                if pitch is None:
                    pitch = derived_pitch
                if roll is None:
                    roll = derived_roll

        return (roll, pitch, yaw)

    def _filter_device_angles(self) -> tuple:
        """Spike-gate + EMA the firmware Orient angles for the arcs / FW readout.

        These are principal Euler as the device reports them (pitch in
        [-90, +90]). They intentionally are NOT unwrapped -- the green/red/blue
        arcs exist to show what the firmware is sending, side-by-side with the
        host mesh which uses the continuous accel path.
        """
        roll, pitch, yaw = self._device_angles()
        if pitch is None or roll is None:
            return (roll, pitch, yaw)

        yaw_v = 0.0 if yaw is None else yaw
        if self._filt_angles is None:
            self._filt_angles = (roll, pitch, yaw_v)
        else:
            fr, fp, fy = self._filt_angles
            roll = _clamp_angle_step(fr, roll, SPIKE_MAX_DEG)
            pitch = _clamp_angle_step(fp, pitch, SPIKE_MAX_DEG)
            yaw_v = _clamp_angle_step(fy, yaw_v, SPIKE_MAX_DEG)
            a = DISPLAY_SMOOTH_ALPHA
            self._filt_angles = (
                _ema_angle(fr, roll, a),
                _ema_angle(fp, pitch, a),
                _ema_angle(fy, yaw_v, a),
            )
        fr, fp, fy = self._filt_angles
        return (fr, fp, None if yaw is None else fy)

    def _accel_output_frame(self, accel: tuple) -> tuple:
        """Live accel projected into the edited mapping's OUTPUT frame.

        Recover the enclosure frame from the stream, then re-apply the EDITED
        mapping the way the firmware would, so "calc" previews what the device
        will report after Send. With no pending edit the two cancel and calc
        tracks FW.

        The inverse of accel_stream_to_case, including its asymmetry: an edited
        mapping that leaves either face DEFAULT means the logger will stream
        raw chip axes, so the mount is put back rather than a face remap.

        MODEL_ROTATION must NOT appear here: this is a firmware-frame
        prediction, not a picture.
        """
        case = accel_stream_to_case(accel, self._stream_mapping(),
                                    self._chip_mount())
        mapping = self._imu_mapping
        if mapping is not None and remap_active(mapping):
            try:
                m = mapping_preview_matrix(mapping)   # cols = output axes
            except ValueError:
                return case
            # Output components: M^T @ case.
            return (
                m[0][0] * case[0] + m[1][0] * case[1] + m[2][0] * case[2],
                m[0][1] * case[0] + m[1][1] * case[1] + m[2][1] * case[2],
                m[0][2] * case[0] + m[1][2] * case[1] + m[2][2] * case[2],
            )
        mount = euler_matrix(self._chip_mount())
        if mount is None:
            return case
        # Back to chip axes: the transpose undoes the mount.
        return (
            mount[0][0] * case[0] + mount[1][0] * case[1] + mount[2][0] * case[2],
            mount[0][1] * case[0] + mount[1][1] * case[1] + mount[2][1] * case[2],
            mount[0][2] * case[0] + mount[1][2] * case[1] + mount[2][2] * case[2],
        )

    def _host_display_angles(self, accel: tuple) -> tuple[float, float]:
        """Continuous pitch/roll in the edited mapping's OUTPUT frame.

        Projected into the remapped frame first (see _accel_output_frame) so
        the readout matches what the logger will report, not the raw chip axes.
        """
        ax, ay, az = self._accel_output_frame(accel)
        prev = getattr(self, "_host_filt_pr", None)
        if prev is None:
            pitch, roll = continuous_gravity_angles(ax, ay, az)
            self._host_filt_pr = (pitch, roll)
            return pitch, roll
        fp, fr = prev
        pitch, roll = continuous_gravity_angles(ax, ay, az, fp)
        pitch = _clamp_angle_step(fp, pitch, SPIKE_MAX_DEG)
        roll = _clamp_angle_step(fr, roll, SPIKE_MAX_DEG)
        a = DISPLAY_SMOOTH_ALPHA
        pitch = _ema_angle(fp, pitch, a)
        roll = _ema_angle(fr, roll, a)
        self._host_filt_pr = (pitch, roll)
        return pitch, roll

    def _smoothed_angles(self) -> tuple:
        """Firmware angles for the arcs (filter runs once per tick)."""
        if self._filt_angles is not None:
            fr, fp, fy = self._filt_angles
            raw_yaw = self._device_angles()[2]
            return (fr, fp, None if raw_yaw is None else fy)
        return self._device_angles()

    def _smoothed_accel(self, accel: tuple) -> tuple:
        """Light spike-gate + EMA on the accel triple used to pose the mesh."""
        if self._filt_accel is None:
            self._filt_accel = accel
            return accel
        fx, fy, fz = self._filt_accel
        ax, ay, az = accel
        ax = _clamp_step(fx, ax, SPIKE_MAX_G)
        ay = _clamp_step(fy, ay, SPIKE_MAX_G)
        az = _clamp_step(fz, az, SPIKE_MAX_G)
        a = DISPLAY_SMOOTH_ALPHA
        self._filt_accel = (
            _ema_scalar(fx, ax, a),
            _ema_scalar(fy, ay, a),
            _ema_scalar(fz, az, a),
        )
        return self._filt_accel

    def _update_attitude_label(self) -> None:
        """No on-screen readout -- uid / arc colour mapping is developer-only."""
        return

    # --------------------------------------------------------- device swap

    def _log_snapshot(self) -> None:
        """Periodic state dump: the things worth knowing when something looks
        wrong on screen but the cause is not obvious."""
        if self._log_capped:
            return
        try:
            if os.path.getsize(LOG_PATH) > LOG_MAX_BYTES:
                self._log_capped = True
                log.warning("log reached %d MB - periodic snapshots stopped, "
                            "events still logged", LOG_MAX_BYTES // (1024 * 1024))
                return
        except OSError:
            pass

        if not self.axes or not all(u in self.stats for u in self.axes):
            log.debug("no accel triple yet | channels seen: %s",
                      sorted(self.stats) or "none")
            return

        ax, ay, az = (self.stats[u].last for u in self.axes)
        magnitude = math.sqrt(ax * ax + ay * ay + az * az)
        host_pitch, host_roll = gravity_angles(ax, ay, az)
        prev = self._filt_angles
        cont_pitch, cont_roll = continuous_gravity_angles(
            ax, ay, az, None if prev is None else prev[1])
        roll, pitch, yaw = self._device_angles()

        log.debug(
            "accel(%s) = %+.4f %+.4f %+.4f  |a|=%.4f  [%s]",
            ",".join(str(u) for u in self.axes), ax, ay, az, magnitude,
            self.axis_source)
        log.debug(
            "  host  pitch=%+8.3f roll=%+8.3f (principal %+0.3f / %+0.3f) | "
            "device pitch=%s roll=%s yaw=%s",
            cont_pitch, cont_roll, host_pitch, host_roll,
            f"{pitch:+8.3f}" if pitch is not None else "   none",
            f"{roll:+8.3f}" if roll is not None else "   none",
            f"{yaw:+8.3f}" if yaw is not None else "   none")
        if prev is not None:
            log.debug(
                "  FW arcs pitch=%+8.3f roll=%+8.3f | host pitch=%+8.3f roll=%+8.3f",
                prev[1], prev[0], cont_pitch, cont_roll)

        if self.attitude_channels:
            log.debug("  attitude channels: pitch=uid%s roll=uid%s yaw=uid%s (%s)",
                      self.attitude_channels.get("pitch"),
                      self.attitude_channels.get("roll"),
                      self.attitude_channels.get("yaw"),
                      self.attitude_channels.get("source", "?"))

        # Same matrix the mesh uses (with temporal yaw), not a fresh
        # shortest-arc seed -- that one can flip X sign frame-to-frame in
        # the log even when the on-screen model is continuous.
        matrix = self._prev_mesh_attitude
        if matrix is None:
            matrix = mesh3d.attitude_with_yaw((ax, ay, az), self._heading_yaw())
        if matrix is not None:
            for name, vec in (("+X", (1, 0, 0)), ("+Y", (0, 1, 0)),
                              ("+Z", (0, 0, 1))):
                world = mesh3d.transform(matrix, vec)
                log.debug("  sensor %s -> world (%+.4f,%+.4f,%+.4f)%s",
                          name, world[0], world[1], world[2],
                          "  UP" if world[2] > 0.7 else
                          ("  DOWN" if world[2] < -0.7 else ""))

        camera = self._camera
        if camera is not None:
            log.debug("  camera az=%+.1f el=%+.1f zoom=%.2f",
                      camera.azimuth, camera.elevation, camera.zoom)
        log.debug("  mesh rotation=%s  renderer=%s  samples=%d",
                  tuple(self.model_rotation), self.renderer_kind,
                  self.sample_count)
        if self.channel_names:
            log.debug("  channels: %s", ", ".join(
                f"{uid}={self.channel_names[uid]}"
                for uid in sorted(self.channel_names)))

    def _try_attach(self) -> None:
        """Look for a device while none is attached.

        Safe to probe continuously here because there is no live session
        holding the USB handle -- that is only true in this state.
        """
        try:
            ident = IdentReader(self.dll_path).read()
        except Exception:                             # noqa: BLE001
            return
        if not ident.ready:
            return
        self.device_ready = True
        self._switch_device(ident)

    def _watch_for_device_change(self) -> None:
        """Recover a dead stream, and notice a hot-swapped device.

        Two different failures share the "no samples" symptom and must NOT
        be handled the same way:

        1. Stream died AFTER data had been flowing -- device unplugged or
           swapped. Tear down and re-identify.
        2. Stream never produced a frame after start -- usually the
           rc=0-but-no-frames wedge from an unclean previous session.
           Bounce the live session ONLY. Calling IdentReader here races the
           driver and makes the wedge permanent for the rest of the run.
        """
        if self._reidentifying:
            return
        if getattr(self, "_imu_busy", False):
            # Pull/push owns the USB handle; do not bounce the live session.
            return
        if time.monotonic() < getattr(self, "_stream_grace_until", 0.0):
            # Config just pushed/pulled — live frames often take 10+ s to return.
            return
        if not self.device_ready:
            self._try_attach()
            return
        if self.sample_count != self._last_sample_count:
            self._last_sample_count = self.sample_count
            self._quiet_since = None
            if self.sample_count > 0:
                self._ever_streamed = True
                self._stream_restarts = 0
            return
        now = time.monotonic()
        if self._quiet_since is None:
            self._quiet_since = now
            return
        quiet_for = now - self._quiet_since

        if self._ever_streamed:
            if quiet_for < 3.0:
                return
            self._quiet_since = None
            self._reidentify()
            return

        # Never saw a frame. The device sometimes needs ~10-12 s after
        # StartLiveData before the first buffer arrives; restarting at 6 s was
        # killing sessions that were about to produce data (and stacking three
        # of those made startup look "ages" slower than ReXdesk).
        if quiet_for < 14.0:
            return
        self._quiet_since = None
        self._restart_stream("no frames after start")

    def _restart_stream(self, reason: str) -> None:
        """Stop/start the live session without re-reading identity."""
        if self._stream_restarts >= 3:
            # Bouncing the USB session 3x did not help, so the fault is more
            # likely the device than the handle: unplugged, hot-swapped, or
            # wedged firmware. Escalate to a full re-identify -- that adopts a
            # swapped-in unit (or drops to the waiting screen if it is gone)
            # instead of freezing on the old model and logging "gave up"
            # forever, which is exactly what stranded a hot-swap before.
            log.warning("stream restarts exhausted (%s) - re-identifying",
                        reason)
            self.status.configure(
                text="no data - re-identifying device...", fg=WARN)
            self._stream_restarts = 0
            self._reidentify()
            return
        self._stream_restarts += 1
        self._reidentifying = True
        self._poller_wait_tries = 0
        log.warning("restarting live session (%s) attempt %d/3",
                    reason, self._stream_restarts)
        self.status.configure(
            text=f"restarting stream ({self._stream_restarts}/3)...", fg=WARN)
        self.poller.stop()
        self.root.after(250, self._finish_stream_restart)

    def _finish_stream_restart(self) -> None:
        if self._poller_alive():
            self._poller_wait_tries += 1
            if self._poller_wait_tries < 50:
                self.root.after(100, self._finish_stream_restart)
                return
            log.error("poller still alive after stop - refusing stream "
                      "restart (USB race)")
            self._reidentifying = False
            self._poller_wait_tries = 0
            self.status.configure(
                text="USB busy - waiting before retry...", fg=WARN)
            # Do not start a second LiveSession on a live handle. Try a full
            # re-identify later once the worker has had more time to die.
            self.root.after(2000, lambda: self._restart_stream(
                "retry after busy poller"))
            return
        self._reidentifying = False
        self._poller_wait_tries = 0
        # Drop any stale queue messages from the dead session.
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        # Stronger USB pre-clean only on recovery -- cold start stays fast.
        self.poller = Poller(self.dll, self.queue, aggressive_clean=True)
        self.poller.start()

    def _reidentify(self) -> None:
        self._reidentifying = True
        self._poller_wait_tries = 0
        log.info("stream quiet after data - re-identifying")
        self.status.configure(text="stream quiet - re-identifying...", fg=WARN)
        self.poller.stop()
        # Extra settle after the worker has released the handle; IdentReader
        # racing a still-live session returns rc=7.
        self.root.after(600, self._finish_reidentify)

    def _finish_reidentify(self) -> None:
        if self._poller_alive():
            self._poller_wait_tries += 1
            if self._poller_wait_tries < 50:
                self.root.after(200, self._finish_reidentify)
                return
            log.error("poller still alive after stop - refusing re-identify "
                      "(USB race)")
            self._poller_wait_tries = 0
            self._reidentifying = False
            self.status.configure(
                text="USB busy - will retry when quiet...", fg=WARN)
            return
        self._poller_wait_tries = 0
        try:
            ident = IdentReader(self.dll_path).read()
        except Exception as exc:                      # noqa: BLE001
            self.status.configure(text=f"re-identify failed: {exc}", fg=BAD)
            log.exception("re-identify failed")
            ident = None

        if ident is not None and ident.ready:
            if ident.serial and ident.serial != self.ident.serial:
                # Never let a switch failure leave _reidentifying stuck True --
                # that would silently disable the watchdog for the rest of the
                # run and strand the next hot-swap.
                try:
                    self._switch_device(ident)
                finally:
                    self._reidentifying = False
                return
        if ident is None or not ident.ready:
            # Device has gone. Drop back to the waiting screen rather than
            # leaving a frozen model on display.
            self.device_ready = False
            self._ever_streamed = False
            self.status.configure(text="no device - waiting", fg=WARN)
            self._build_view()
            self._reidentifying = False
            return

        # Same device: just restart streaming.
        log.info("same device after quiet - restarting stream")
        self._reidentifying = False
        self._last_sample_count = self.sample_count
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        self.poller = Poller(self.dll, self.queue)
        self.poller.start()

    def _switch_device(self, ident: Identity) -> None:
        """Adopt a different attached unit: new model, clean channel state."""
        self._dismiss_auto_detect("device changed — auto-detect cancelled")
        # A pending sign check belongs to the unit that has just gone.
        self._cancel_calibration_check()
        self.device_ready = True
        log.info("device attached: %s -> %s (%s)", self.ident.serial or "none",
                 ident.serial, ident.model.name)
        self.ident = ident

        # Everything channel-related belongs to the old unit's config.
        self.stats.clear()
        self.axes = None
        self.axis_source = "waiting for data"
        self.attitude_channels = None
        self.channel_names = {}
        self.sample_count = 0
        self._last_sample_count = 0
        self._ever_streamed = False
        self._stream_restarts = 0
        self._prev_mesh_attitude = None
        self._filt_angles = None
        self._filt_accel = None
        self._host_filt_pr = None
        self._host_pr = (0.0, 0.0)
        self._fw_yaw = None
        self.smoothed = (0.0, 0.0)
        self._pulled_rxc = None
        self._imu_mapping = None
        self._imu_block_injected = False
        self._device_imu_mapping = None
        self._rxc_channels = None
        self._imu_dirty = False
        self._apply_mapping_to_ui(None)
        self._set_imu_controls_enabled(False)
        for row in self.tree.get_children():
            self.tree.delete(row)

        # Reload the mesh for the new model.
        self.mesh = mesh3d.device_mesh(ident.model.key)
        self.model_path = find_model(ident.model.key)
        self.model_rotation = list(
            MODEL_ROTATION.get(ident.model.key, (0.0, 0.0, 0.0)))
        self.gl_mesh = None
        if gl_render is not None and self.model_path:
            try:
                self.gl_mesh = fbx_loader.load(self.model_path)
            except Exception as exc:                  # noqa: BLE001
                self.gl_error = f"{type(exc).__name__}: {exc}"
        elif gl_render is not None:
            self.gl_error = (f"no {model_names(ident.model.key)} found next to "
                             "viewer.py or in Downloads")
        self.renderer_kind = "gl" if self.gl_mesh is not None else "tk"

        # New device -> its Influx product colour becomes the identity accent
        # and its product wordmark replaces the previous one.
        self.accent = product_color(ident.model)
        self._apply_wordmark(ident.model)
        self.accent_stripe.configure(bg=self.accent)
        if getattr(self, "model_var", None) is not None:
            self.model_var.set(ident.model.name)   # keep override dropdown in sync
        self.ident_lbl.configure(
            text=f"   {ident.serial}   fw {ident.firmware}")
        self.root.title(f"ReXgen Orientation Viewer [UI v14] - {ident.model.name}")

        # Ublox overlay is AIR-only; clear it when swapping to a ReXgen 2.
        if not ident.model.has_modem:
            self.show_ublox_axes = False
        self._build_view()
        self._update_renderer_button()
        self._update_arcs_button()
        self._update_ublox_button()
        self._update_rotation_label()
        if getattr(self, "poller", None) is not None and self._poller_alive():
            self.poller.stop()
        self.poller = Poller(self.dll, self.queue)
        self.poller.start()
        self.root.after(500, self._pull_imu_mapping)

    def _update_texture_status(self) -> None:
        """Console only -- see the note in _build about developer diagnostics.

        Reported once per view build rather than every frame, so it does not
        spam the console while streaming.
        """
        if self.renderer_kind != "gl" or self.glview is None:
            return
        report = getattr(self.glview, "texture_report", [])
        if not report or report == self._last_texture_report:
            return
        self._last_texture_report = report

        missing = sorted({f for _n, f, s in report if s == "MISSING"})
        if missing:
            folder = os.path.dirname(self.model_path or "") or "the model folder"
            print(f"missing textures ({len(missing)}): {', '.join(missing)}")
            print(f"  place them in {folder}")
        loaded = [r for r in report if r[2] not in ("MISSING", "skipped")]
        if loaded:
            print(f"textures loaded: {len(loaded)}")

    def _update_renderer_button(self) -> None:
        btn = getattr(self, "renderer_btn", None)
        if btn is None:
            return
        gl = self.renderer_kind == "gl"
        btn.set_active(gl)
        btn.set_tooltip("Renderer: OpenGL (GPU) — click for software"
                        if gl else
                        "Renderer: Tk software — click for OpenGL")

    def _update_arcs_button(self) -> None:
        btn = getattr(self, "arcs_btn", None)
        if btn is None:
            return
        btn.set_enabled(True)
        btn.set_active(self.show_arcs)
        btn.set_tooltip("Firmware attitude arcs: ON" if self.show_arcs
                        else "Firmware attitude arcs: OFF")

    def _on_drag_start(self, event) -> None:
        self._drag_origin = (event.x, event.y)

    def _on_drag(self, event) -> None:
        if self._drag_origin is None:
            return
        dx = event.x - self._drag_origin[0]
        dy = event.y - self._drag_origin[1]
        self._drag_origin = (event.x, event.y)
        # 0.4 deg per pixel is roughly a full turn across a wide canvas.
        self._camera.orbit(-dx * 0.4, -dy * 0.4)
        self._redraw_static()

    def _on_drag_end(self, _event) -> None:
        self._drag_origin = None

    def _on_wheel(self, event) -> None:
        # Windows reports delta in multiples of 120; macOS sends small values.
        steps = event.delta / 120.0 if abs(event.delta) >= 120 else event.delta
        self._zoom(1.12 ** steps)

    def _zoom(self, factor: float) -> None:
        self._camera.zoom_by(factor)
        self._redraw_static()

    def _on_reset_view(self, _event=None) -> None:
        self._camera.reset_view()
        self._redraw_static()

    def _redraw_static(self) -> None:
        """Repaint immediately using the last attitude.

        Without this the view only updates on the next 33 ms tick, which makes
        dragging feel laggy -- and when the stream is frozen or stalled it
        would not update at all.
        """
        # Stale after_idle / Configure callbacks can fire after a renderer
        # swap destroyed the widget -- bail before touching GL/Tk.
        if self.renderer_kind == "gl":
            widget = self.glview
        else:
            widget = self.canvas
        if widget is None:
            return
        try:
            if not widget.winfo_exists():
                return
        except tk.TclError:
            return

        accel = None
        if self.axes and all(u in self.stats for u in self.axes):
            # Prefer the filtered triple so orbit/zoom redraws match the live mesh.
            accel = self._filt_accel or tuple(
                self.stats[u].last for u in self.axes)
        self._draw(*self.smoothed, accel)

    def _toggle_freeze(self) -> None:
        self.frozen = not self.frozen
        self.freeze_btn.set_paint(_icon_play if self.frozen else _icon_pause)
        self.freeze_btn.set_active(self.frozen)
        self.freeze_btn.set_tooltip("Resume stream" if self.frozen
                                    else "Freeze stream")

    def _toggle_arcs(self) -> None:
        self.show_arcs = not self.show_arcs
        if self.glview is not None:
            self.glview.show_arcs = self.show_arcs
        self._update_arcs_button()
        self._redraw_static()

    def _toggle_ublox_axes(self) -> None:
        """AIR only: show/hide the dotted Ublox triad (ICM Y/Z flipped)."""
        if not self.ident.model.has_modem:
            return
        self.show_ublox_axes = not self.show_ublox_axes
        if self.glview is not None:
            self.glview.show_ublox_axes = self.show_ublox_axes
        self._update_ublox_button()
        self._redraw_static()

    def _update_ublox_button(self) -> None:
        btn = getattr(self, "ublox_btn", None)
        if btn is None:
            return
        if not self.ident.model.has_modem:
            self.show_ublox_axes = False
            btn.set_active(False)
            btn.set_enabled(False)
            btn.set_tooltip("Ublox triad: not available on this device")
            if self.glview is not None:
                self.glview.show_ublox_axes = False
            return
        btn.set_enabled(True)
        btn.set_active(self.show_ublox_axes)
        btn.set_tooltip("Ublox triad (AIR): ON" if self.show_ublox_axes
                        else "Ublox triad (AIR): OFF")

    def _toggle_grid(self) -> None:
        self.show_grid = not self.show_grid
        self.grid_btn.set_active(self.show_grid)
        self.grid_btn.set_tooltip("Grid floor: ON" if self.show_grid
                                  else "Grid floor: OFF")
        if self.glview is not None:
            self.glview.show_grid = self.show_grid
        self._redraw_static()

    def _toggle_nav_cube(self) -> None:
        self.show_nav_cube = not self.show_nav_cube
        self.navcube_btn.set_active(self.show_nav_cube)
        self.navcube_btn.set_tooltip("Orientation cube: ON" if self.show_nav_cube
                                     else "Orientation cube: OFF")
        if self.glview is not None:
            self.glview.show_nav_cube = self.show_nav_cube
        self._redraw_static()

    def _apply_rxc_channels(self, channels: ImuChannels) -> None:
        """Lock axis/attitude UIDs to the pulled RXC (overrides inference)."""
        self._rxc_channels = channels
        if not channels.has_accel:
            return
        self.axes = channels.accel
        self.axis_source = "RXC ACCELEROMETER blocks"
        self._sync_pickers()
        if channels.has_attitude:
            self.attitude_channels = {
                "pitch": channels.pitch,
                "roll": channels.roll,
                "yaw": channels.yaw,
                "pitch_error": 0.0,
                "roll_error": 0.0,
                "source": "RXC ORIENTATION blocks",
                "confirmed": True,
                "structural": True,
                "from_rxc": True,
            }
        self.channel_names = dict(channels.names)
        if self.stats:
            self.channel_names = name_channels(
                self.stats, self.axes, self.attitude_channels, channels)

    def _on_manual_map(self, _event=None) -> None:
        chosen = []
        for axis in "XYZ":
            value = self.axis_vars[axis][0].get()
            if not value.isdigit():
                return
            chosen.append(int(value))

        # X, Y and Z must be three DIFFERENT channels. Reusing one collapses
        # the triple: with Y == Z, |a| falls to ~0.6 and roll sticks at exactly
        # 45 deg. Refuse it rather than display nonsense.
        if len(set(chosen)) != 3:
            self.map_lbl.configure(
                fg=BAD,
                text=("X, Y and Z must be three different channels.\n"
                      "Reverted - pull config again to restore RXC axes."))
            if self.axes:
                self._sync_pickers()          # put the good values back
            return

        self.axes = tuple(chosen)
        self.axis_source = "set manually"
        # The attitude channels were resolved against the old triple.
        self.attitude_channels = None
        self.channel_names = {}

    def _on_close(self) -> None:
        self._cancel_calibration_check()
        try:
            self.poller.stop()
        except Exception:                             # noqa: BLE001
            pass
        self.root.destroy()

    # ---------------------------------------------------------------- loop

    def _tick(self) -> None:
        drained = 0
        while True:
            try:
                kind, payload = self.queue.get_nowait()
            except queue.Empty:
                break
            if kind == "data":
                for sample in payload:
                    self.stats.setdefault(
                        sample.uid, ChannelStats(sample.uid)).push(sample.value)
                    self.sample_count += 1
                drained += len(payload)
                if not self._ever_streamed and self.sample_count > 0:
                    self._ever_streamed = True
                    self._stream_restarts = 0
                    log.info("first frames after %.1fs",
                             time.monotonic() - self._stream_t0)
            elif kind == "started":
                self._stream_t0 = time.monotonic()
                log.info("DPUSBStartLiveData rc=%s - polling for frames", payload)
                self.status.configure(
                    text="waiting for frames...",
                    fg=WARN)
            elif kind == "error":
                self.status.configure(text=f"stream error: {payload}", fg=BAD)

        if self.axes is None and len(self.stats) >= 3:
            mapping = resolve_axes(self.stats, self._rxc_channels)
            if mapping:
                self.axes = tuple(mapping["accel"])
                self.axis_source = mapping["source"]
                self._sync_pickers()

        # RE-VALIDATE a resolved mapping -- but ONLY non-structural ones.
        #
        # Structural (accel+7/8/9) is the real layout on both products. Clearing
        # it because fused attitude lags raw gravity during a tilt is what made
        # the mesh glitch: the fallback then locked onto Gyro Y/Z and drove the
        # view from noise, even while sitting still afterwards.
        #
        # Adjacent-pair matches can genuinely be wrong (locked in near level),
        # so those still get checked -- but only once the device is fairly
        # still, otherwise motion lag looks like disagreement.
        if self.attitude_channels and self.axes:
            if (not self.attitude_channels.get("structural")
                    and not self.attitude_channels.get("from_rxc")):
                if all(u in self.stats for u in self.axes):
                    ax, ay, az = (self.stats[u].mean for u in self.axes)
                    magnitude = math.sqrt(ax * ax + ay * ay + az * az)
                    want_pitch, want_roll = gravity_angles(ax, ay, az)
                    still = (0.90 <= magnitude <= 1.10
                             and max(abs(want_pitch), abs(want_roll)) > 15.0)
                    if still:
                        got_pitch = self.stats.get(
                            self.attitude_channels["pitch"])
                        got_roll = self.stats.get(
                            self.attitude_channels["roll"])
                        if got_pitch and got_roll:
                            bad = (abs(got_pitch.mean - want_pitch) > 20.0
                                   or abs(got_roll.mean - want_roll) > 30.0)
                            if bad:
                                log.warning(
                                    "non-structural attitude disagrees with "
                                    "gravity (want pitch %+.2f roll %+.2f, "
                                    "got %+.2f/%+.2f) - re-resolving",
                                    want_pitch, want_roll,
                                    got_pitch.mean, got_roll.mean)
                                self.attitude_channels = None
                                self.channel_names = {}

        # Prefer structural / RXC whenever available, even if a weaker match
        # was locked in earlier (e.g. gyros matched near level).
        if self.axes and (
                self.attitude_channels is None
                or not self.attitude_channels.get("structural")):
            found = resolve_attitude(
                self.stats, self.axes, self._rxc_channels)
            if found and (self.attitude_channels is None
                          or found.get("structural")):
                prev = self.attitude_channels
                changed = (
                    prev is None
                    or prev.get("pitch") != found.get("pitch")
                    or prev.get("roll") != found.get("roll")
                    or bool(found.get("structural")) != bool(
                        prev.get("structural")))
                self.attitude_channels = found
                if changed:
                    log.info(
                        "attitude resolved: pitch=uid%s roll=uid%s yaw=uid%s "
                        "(%s, errors %.3f/%.3f deg)",
                        found["pitch"], found["roll"], found["yaw"],
                        found.get("source", "?"),
                        found["pitch_error"], found["roll_error"])
                    self._update_attitude_label()
                    self.channel_names = name_channels(
                        self.stats, self.axes, self.attitude_channels,
                        self._rxc_channels)
                    yaw = yaw_uid_from_names(self.channel_names)
                    if yaw is not None and found.get("yaw") is None:
                        self.attitude_channels["yaw"] = yaw
                        self._update_attitude_label()
        if self.axes and self.stats:
            self.channel_names = name_channels(
                self.stats, self.axes, self.attitude_channels,
                self._rxc_channels)

        self._refresh()
        now = time.monotonic()
        if now - getattr(self, "_last_watch", 0.0) > 1.0:
            self._last_watch = now
            self._watch_for_device_change()
        if now - getattr(self, "_last_log", 0.0) > LOG_SNAPSHOT_SECONDS:
            self._last_log = now
            try:
                self._log_snapshot()
            except Exception:                         # noqa: BLE001
                log.exception("snapshot failed")
        self.root.after(33, self._tick)

    def _sync_pickers(self) -> None:
        uids = [str(u) for u in sorted(self.stats)]
        for index, axis in enumerate("XYZ"):
            var, combo = self.axis_vars[axis]
            combo.configure(values=uids)
            if self.axes:
                var.set(str(self.axes[index]))

    def _refresh(self) -> None:
        if self.sample_count:
            self.status.configure(
                text=f"streaming - {self.sample_count} samples", fg=GOOD)

        # ---- channel table ----
        existing = set(self.tree.get_children())
        for uid in sorted(self.stats):
            stat = self.stats[uid]
            row = f"r{uid}"
            label = self.channel_names.get(uid, f"uid {uid}")
            values = (label, f"{stat.last:+.4f}", stat.count)
            if row in existing:
                self.tree.item(row, values=values)
            else:
                self.tree.insert("", "end", iid=row, values=values)
                self._sync_pickers()
                # New rows change the panel height; recompute the scrollregion.
                if hasattr(self, "_refresh_scrollregion"):
                    self.root.after_idle(self._refresh_scrollregion)

        # ---- attitude ----
        if not self.axes or not all(u in self.stats for u in self.axes):
            self.map_lbl.configure(text="no accel triple resolved yet",
                                   fg=WARN)
            return

        ax, ay, az = (self.stats[u].last for u in self.axes)
        magnitude = math.sqrt(ax * ax + ay * ay + az * az)

        if not self.frozen:
            # FW Orient angles -> arcs + FW side of the comparison readout.
            # Host continuous angles -> comparison only. Mesh stays on accel.
            fw_roll, fw_pitch, fw_yaw = self._filter_device_angles()
            host_pitch, host_roll = self._host_display_angles((ax, ay, az))
            if fw_pitch is not None and fw_roll is not None:
                self.smoothed = (fw_pitch, fw_roll)
            self._host_pr = (host_pitch, host_roll)
            self._fw_yaw = fw_yaw
            draw_accel = self._smoothed_accel((ax, ay, az))
        else:
            draw_accel = self._filt_accel or (ax, ay, az)

        fw_p, fw_r = self.smoothed
        fw_y = getattr(self, "_fw_yaw", None)
        host_p, host_r = getattr(self, "_host_pr", (fw_p, fw_r))
        # Host pitch is tracked continuously (can pass +/-90 and wind past
        # +/-180 after a full flip). Wrap only for the readout so a full turn
        # shows ~0 again next to FW, and the columns stay fixed-width.
        host_p = _norm180(host_p)
        host_r = _norm180(host_r)
        self.fw_p_lbl.configure(text=f"{fw_p:+.2f}")
        self.fw_y_lbl.configure(
            text="--" if fw_y is None else f"{fw_y:+.2f}")
        self.fw_r_lbl.configure(text=f"{fw_r:+.2f}")
        self.host_p_lbl.configure(text=f"{host_p:+.2f}")
        # Host path is gravity-only — no heading, so yaw stays blank.
        self.host_y_lbl.configure(text="--")
        self.host_r_lbl.configure(text=f"{host_r:+.2f}")
        self._accel_vals["x"].configure(text=f"{ax:+.4f} g")
        self._accel_vals["y"].configure(text=f"{ay:+.4f} g")
        self._accel_vals["z"].configure(text=f"{az:+.4f} g")
        self._accel_vals["a"].configure(text=f"{magnitude:.4f} g")

        colour = GOOD if 0.85 <= magnitude <= 1.15 else WARN
        self.map_lbl.configure(
            text=(f"X=uid{self.axes[0]}  Y=uid{self.axes[1]}  "
                  f"Z=uid{self.axes[2]}\n{self.axis_source}"),
            fg=colour)

        self._draw(*self.smoothed, draw_accel)

    def _heading_yaw(self) -> float:
        """Yaw for the mesh: 0 unless a live heading source is streaming.

        Orient YAW reads a hard 0.0 on current hardware (no magnetometer).
        That must not be treated as a measured heading -- the yaw axis stays
        locked. As soon as the channel carries real variation, it is used.
        """
        channels = self.attitude_channels
        if not channels:
            return 0.0
        uid = channels.get("yaw")
        if uid is None or uid not in self.stats:
            return 0.0
        stat = self.stats[uid]
        if not stat.recent:
            return 0.0
        if all(abs(v) < 1e-6 for v in stat.recent):
            return 0.0
        return stat.last

    def _chip_mount(self) -> tuple:
        """This model's chip-to-enclosure rotation (see CHIP_MOUNT)."""
        return CHIP_MOUNT.get(self.ident.model.key, (0.0, 0.0, 0.0))

    def _stream_mapping(self) -> ImuMapping | None:
        """The mapping the LOGGER is applying to the live stream right now.

        Deliberately not `_imu_mapping`: that follows the UI and changes on
        every dropdown edit, while the stream only changes after a verified
        Send. None until a pull confirms what the device holds.
        """
        return self._device_imu_mapping

    def _accel_for_mesh(self, accel: tuple) -> tuple:
        """Live accel to the mesh body frame (enclosure / chip-aligned).

        Undo whatever the logger applied (accel_stream_to_case): the face
        remap when one is configured, otherwise the chip mount. Without this a
        flat AIR configured BACK/RIGHT streams 1 g on -Y and the mesh is drawn
        standing on its side.

        MODEL_ROTATION is deliberately NOT applied here. It belongs to the
        mesh vertices alone (see the note there); rotating gravity by it too
        cancels it out and hides a misaligned model.

        The mesh must always mirror the physical device. The remap belongs to
        the XYZ arrows (_axis_basis), which move as the mapping changes.
        """
        return accel_stream_to_case(accel, self._stream_mapping(),
                                    self._chip_mount())

    def _mesh_attitude(self, accel: tuple | None):
        """Body->world matrix for posing the mesh.

        Tilt from accelerometer (continuous through a vertical flip); yaw
        locked unless a real heading streams. Remapped live accel is converted
        into the mesh body frame so the enclosure faces the right way; the
        coloured XYZ triad still shows the remapped axes (`_axis_basis`).
        """
        if accel is None:
            return self._prev_mesh_attitude or mesh3d.IDENTITY
        body_accel = self._accel_for_mesh(accel)
        matrix = mesh3d.attitude_with_yaw(
            body_accel, self._heading_yaw(), self._prev_mesh_attitude)
        if matrix is None:
            return self._prev_mesh_attitude or mesh3d.IDENTITY
        if not self.frozen:
            self._prev_mesh_attitude = matrix
        return matrix

    def _axis_basis(self):
        """Body-frame basis for the XYZ triad from the edited IMU mapping.

        Face remap plus manual level offset (when enabled), in the case frame.
        Shared by the body arrows and the corner FWD/LEFT/UP triad so both
        show the same leveled output axes.

        No MODEL_ROTATION: the mesh is rotated into this same case frame at
        load, so the arrows are already in it.
        """
        if self._imu_mapping is None:
            return None
        try:
            return mapping_preview_matrix(self._imu_mapping)
        except ValueError as exc:
            # Never let a bad/odd mapping crash orbit/zoom redraws.
            log.debug("axis preview skipped: %s", exc)
            return None

    def _axis_forward_face(self) -> str | None:
        """Enclosure face the current mapping calls forward (+X), for the tag."""
        if self._imu_mapping is None:
            return None
        try:
            return resolved_faces(self._imu_mapping)[0]
        except ValueError:
            return None

    def _draw(self, pitch: float, roll: float, accel: tuple) -> None:
        attitude = self._mesh_attitude(accel)
        axis_basis = self._axis_basis()
        axis_forward_face = self._axis_forward_face()
        # Gravity arrow must use the same body frame as the attitude matrix.
        body_accel = self._accel_for_mesh(accel) if accel is not None else None

        if self.renderer_kind == "gl" and self.glview is not None:
            try:
                if not self.glview.winfo_exists():
                    return
            except tk.TclError:
                return
            self.glview.set_attitude(pitch, roll)
            self.glview.set_attitude_matrix(attitude)
            self.glview.set_axis_basis(axis_basis)
            # Same leveled basis as the body arrows (face remap + offset).
            self.glview.set_world_triad_basis(axis_basis)
            self.glview.set_axis_forward_face(axis_forward_face)
            self.glview.set_gravity(body_accel)
            self.glview.set_attitude_angles(*self._smoothed_angles())
            self.glview.show_grid = self.show_grid
            self.glview.show_ublox_axes = (
                self.show_ublox_axes and self.ident.model.has_modem)
            self.glview.show_nav_cube = self.show_nav_cube
            try:
                self.glview.tkExpose(None)
            except Exception as exc:                  # noqa: BLE001
                # A GL failure mid-run must not kill the tool -- drop back.
                self.gl_error = f"{type(exc).__name__}: {exc}"
                self.renderer_kind = "tk"
                self._build_view()
                self._update_renderer_button()
                self._update_arcs_button()
                self._update_ublox_button()
            return

        canvas = self.canvas
        if canvas is None:
            return
        canvas.delete("all")
        width, height = self._view_size(canvas)

        self.renderer.draw(self.mesh, attitude, width, height,
                           show_axes=True, gravity=body_accel,
                           show_grid=self.show_grid,
                           show_ublox_axes=(
                               self.show_ublox_axes
                               and self.ident.model.has_modem),
                           axis_basis=axis_basis,
                           world_triad_basis=axis_basis,
                           axis_forward_face=axis_forward_face,
                           show_arcs=self.show_arcs,
                           attitude_angles=self._smoothed_angles(),
                           show_nav_cube=self.show_nav_cube)

        legend = "X red   Y green   Z blue   g dashed"
        if self.show_ublox_axes and self.ident.model.has_modem:
            legend += "   uXYZ dotted (Ublox)"
        canvas.create_text(
            12, height - 30, anchor="w",
            text=legend,
            fill=MUTED, font=M_LABEL)
        canvas.create_text(
            12, height - 14, anchor="w",
            text="drag orbit    wheel zoom    double-click reset",
            fill=MUTED, font=M_LABEL)
        canvas.create_text(
            width - 12, height - 14, anchor="e",
            text=(f"az {self.renderer.azimuth:6.1f}  "
                  f"el {self.renderer.elevation:6.1f}  "
                  f"x{self.renderer.zoom:.2f}"),
            fill=MUTED, font=M_LABEL)
        if self.frozen:
            canvas.create_text(width - 12, 16, anchor="e", text="FROZEN",
                               fill=WARN, font=F_HEAD)


def _set_window_icon(root: "tk.Tk") -> None:
    """Set the IMU window icon (title bar / taskbar / alt-tab).

    Uses the multi-resolution .ico on Windows; falls back to the PNG via
    iconphoto if that fails. Missing/broken asset just leaves Tk's default -
    the icon is cosmetic, never worth crashing the viewer over.
    """
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
    ico = os.path.join(base, "imu_icon.ico")
    try:
        if os.path.isfile(ico):
            root.iconbitmap(default=ico)
            return
    except Exception as exc:  # noqa: BLE001
        log.warning("iconbitmap failed (%s): %s", ico, exc)
    png = os.path.join(base, "imu_icon.png")
    try:
        if os.path.isfile(png):
            img = tk.PhotoImage(file=png)
            root._imu_icon = img          # keep a ref so Tk does not GC it
            root.iconphoto(True, img)
    except Exception as exc:  # noqa: BLE001
        log.warning("iconphoto failed (%s): %s", png, exc)


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="ReXgen orientation viewer")
    parser.add_argument("dll", nargs="?", default=None,
                        help="path to RGUSBdrv.dll (auto-located if omitted)")
    parser.add_argument("--model", default=None,
                        help="FBX to render, overriding the per-device lookup")
    parser.add_argument("--software", action="store_true",
                        help="force the dependency-free Tk renderer")
    args = parser.parse_args()

    setup_log()
    log.info("args        : %s", vars(args))

    if struct.calcsize("P") * 8 != 32:
        print("BLOCKED: needs 32-bit Python. Run:  py -3-32 viewer.py")
        log.error("wrong interpreter bitness")
        return 2

    if args.software:
        global gl_render, _GL_IMPORT_ERROR
        gl_render = None
        _GL_IMPORT_ERROR = "--software was passed"

    if args.model and not os.path.isfile(args.model):
        print(f"BLOCKED: model not found: {args.model}")
        return 2

    dll_path = args.dll or find_dll()
    if not dll_path:
        print("BLOCKED: RGUSBdrv.dll not found.")
        return 2

    try:
        ident = IdentReader(dll_path).read()
    except RuntimeError as exc:
        print(f"BLOCKED: {exc}")
        return 2

    # A missing device is NOT a startup failure. The window opens on a waiting
    # screen and attaches as soon as one appears -- which suits swapping units
    # far better than refusing to launch.
    if not ident.ready:
        print("No device attached - opening and waiting for one.")
        log.warning("no device at startup - waiting")
        for warning in ident.warnings:
            print(f"  {warning}")
            log.warning("  %s", warning)
    else:
        print(f"Detected: {ident.summary()}")
        log.info("detected    : %s", ident.summary())
        log.info("  model=%s version_byte=%s fw=%s partitions=%s",
                 ident.model.name, ident.version_byte, ident.firmware,
                 ident.partitions)
        for warning in ident.warnings:
            print(f"  WARNING: {warning}")
            log.warning("  %s", warning)
    log.info("dll         : %s", dll_path)

    dll = ctypes.CDLL(dll_path)
    dll.DeviceIsReady.restype = c_ubyte
    dll.DeviceIsReady.argtypes = []

    root = tk.Tk()
    _set_window_icon(root)
    ViewerApp(root, ident, dll, model_override=args.model,
              dll_path=dll_path)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
