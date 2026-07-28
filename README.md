# 06_Device-Viewer

Plug in a ReXgen, identify the model automatically, and watch a low-poly 3D mesh
of it rotate live with the device — pitch, roll, and raw accelerometer XYZ, so
the current axis mapping is visible at a glance.

Self-contained and dependency-free (pure Python + tkinter, no numpy/matplotlib)
so it can be lifted into an embedded 32-bit window later.

![ReXgen Orientation Viewer](assets/viewer_screenshot.png)

## Run it

Double-click **`run_viewer.bat`**, or:

```bat
py -3-32 viewer.py
```

## Renderers

Two, with an explicit **Renderer** button in the app — no silent magic.

| | OpenGL (default) | Tk (fallback) |
|---|---|---|
| Geometry | FBX (`Air_low` / `Rexgen2_IMU`) | procedural enclosure matched to each FBX |
| Measured | **1.8 ms/frame — 553 fps** | ~40 ms/frame — ~25 fps |
| Anti-aliasing | yes (2× supersampled) | none — Tk cannot |
| Hidden surfaces | real depth buffer | painter's algorithm |
| Overlays | arcs, world triad, axes, gravity | same overlays (arcs / FWD·LEFT·UP / axes / g) |
| Dependencies | PyOpenGL, pyopengltk, Pillow, numpy | none |

The GPU path renders **14× more geometry at 22× the framerate**. On a laptop 5×
slower than this bench that is still ~110 fps. It needs both the OpenGL packages
**and** an FBX next to `viewer.py` (or in `Downloads`). Without the model file
the tool stays on the Tk renderer and says why — intentional for locked-down
benches that only ship the Python sources.

```bat
py -3-32 -m pip install PyOpenGL pyopengltk Pillow numpy
```

The Tk renderer is kept deliberately: the tool must still run on a locked-down
bench PC with no pip installs. If the libraries or the model file are missing it
falls back automatically and says why. Force it with `--software`.

Tk keeps its own low-poly meshes (feeding the full FBX to the canvas is ~10 fps
on a low-spec laptop) but they follow the same IMU-aligned proportions as the
FBX: AIR long-axis on +Y with FAKRAs/antennas on −Y; ReXgen 2 long-axis on +X
with charger on +X and metal/gold on −X.

### Anti-aliasing, and why it is done this way

`pyopengltk` creates its context with the legacy `ChoosePixelFormat`, which has
no multisample path (MSAA needs `wglChoosePixelFormatARB`) and requests only a
16-bit depth buffer. Rather than patch that, every frame is drawn into an
offscreen framebuffer at 2× resolution with a 24-bit depth attachment and
blitted down with linear filtering. That gives AA on any driver and fixes the
depth precision at the same time. Set `SUPERSAMPLE = 1` in `gl_render.py` to
disable it.

### Models

Looked up next to `viewer.py`, then in `Downloads`. Several filenames are
accepted per device, so a re-export under a slightly different name does not
silently drop the tool back to the primitive mesh.

| Device | Accepted filenames | In use | Triangles | Measured |
|---|---|---|---|---|
| ReXgen AIR | `Air_low.fbx`, `ReXgen_Air.fbx`, `Air.fbx` | `Air_low.fbx` | 5,288 | 513 fps |
| ReXgen 2 / IMU | `Rexgen2_IMU.fbx`, `Rexgen2_low.fbx`, `ReXgen2.fbx` | `Rexgen2_IMU.fbx` | 14,308 | 328 fps |

Override with `--model path\to\file.fbx` to preview a model for a device that is
not the one attached. Note the on-screen mesh is then **not** the attached
device.

`fbx_loader.py` is a ~250-line binary FBX reader (positions, normals, UVs,
per-polygon materials). No animation, skinning or scene-graph transforms —
static meshes only, and **binary FBX only**, not ASCII.

### Textures

The FBX references 18 external PNGs on `E:\ReXgen Connect\...` — BaseColor,
Metallic, Normal and Roughness sets. **Those files are not on this machine**, so
materials currently render with flat colours derived from the FBX diffuse values
and material names (`LED Green`, `FAKRA RED`, `SIM CARD` …).

Copy the `*_BaseColor.png` files next to the model to get true colours. Only the
BaseColor maps matter — Metallic/Normal/Roughness need a PBR shader this
renderer does not have.

> The `ReXGen Stylized_*` textures in OneDrive Marketing belong to a **different
> model with different UVs** and will map incorrectly. Do not use them.

## View controls

| Action | Control |
|---|---|
| Orbit around the object centre | **left-drag** |
| Zoom in / out | **mouse wheel** |
| Reset the view | **double-click** |

Current azimuth / elevation / zoom are shown bottom-right. Elevation is clamped
just short of the poles (−179°..−1°) because the up-vector degenerates there and
the view flips through itself as you drag past. Zoom clamps to 0.2×..8×.

The camera orbits the **view matrix**, which is separate from the device
attitude — so moving the camera never changes the reported pitch/roll, and you
can inspect the axis mapping from any angle while the device keeps streaming.
Dragging works even when the stream is frozen or stalled.

## How the two models are told apart

**Byte 0 of the EEPROM page-2 serial record** — the `NN` in `REXnn_...` —
is the automatic rule in `device_ident.model_for_version()`:

| version byte | Model | Example |
|---|---|---|
| **3** | ReXgen AIR (4G modem line) | `REX03_A1_B014_SN0003905` |
| **any other** (0, 1, 2, 19, …) | ReXgen 2 / IMU body (non-modem) | `REX19_…`, `REX01_…` |

Only REX03 carries the 4G modem in the manufacturing database (RexDB), so the
version byte is treated as a modem / product-line signal — not as a closed
list of known codes. Future or unfamiliar version bytes still get a real mesh
(the non-modem body); the viewer’s **device** dropdown can correct a wrong
guess, and that choice is remembered per manufacturing serial in
`device_type_overrides.json`.

`DPGetHWSettings` is **not** used for detection. An earlier build treated
populated capability fields as a “modem present” cross-check; those fields
also appear on plain IMU units (verified on a REX01), which produced false
AIR readings. HW bytes are still dumped by `identify_device.py` for diffs,
but they do not drive the model.

### What does NOT distinguish them — all tested, all identical

| Field | Both models |
|---|---|
| Firmware | `3.89.7 RC` (bench pair; other units may differ) |
| `GetMicroType` | `1` |
| `DPGetFirmwareVersionWiFi` | often `65533` / `0xFFFD` |

`DPGetFirmwareVersionWiFi` queries a **Wi-Fi** module. The AIR is **4G**, so it
correctly reports "no Wi-Fi" and tells you nothing about the model. Do not use it
for detection — an earlier version of this tool did, and was wrong.

> **Confidence:** modem vs non-modem follows the manufacturing serial version
> byte (REX03 only for AIR). Body mesh for non-3 codes is the ReXgen 2 /
> IMU enclosure; override in the viewer if a future product line needs a
> different picture. `UNKNOWN` is reserved for “no serial could be read”,
> not for unfamiliar version bytes.

> **Documentation conflict:** `REX03_A1_B014_SN0003905` is labelled
> "ReXgen 2 / IMU" throughout `01_Documentation/` and all 47 campaign sign-off
> records. That is wrong — `REX03` is the **AIR**. Sign-off `F003` also drew a
> conclusion from a Wi-Fi query aimed at a 4G device.

## Files

| File | Role |
|---|---|
| `viewer.py` | The app — detection, live stream, 3D view, channel table. |
| `device_ident.py` | Model detection. `model_for_version()`: byte 3 → AIR, else → ReXgen 2 body; per-SN overrides in `device_type_overrides.json`. |
| `mesh3d.py` | Software 3D renderer. **No tkinter import** — retarget by reimplementing three `draw_*` calls. |
| `live_imu.py` | Live-stream transport and decoding. Also runs standalone to dump channels. |
| `identify_device.py` | Read-only identity probe. Dumps everything that could differ between models. |
| `compare_identity.py` | Diffs two probe captures and ranks candidate discriminators. |

## Two corrections to the documented API

Both were found against hardware here and matter for anything built on the live
stream.

**1. The live-buffer header is a BYTE COUNT, not a record count.**
The vendor demo — and this repo's docs, `imu_final.py` and `live_data_test.py` —
describe `buf[0:2]` as a record count "capped at 21". It is the payload byte
count. A device streaming 10 channels emits header `120` = 10 records × 12 bytes.
Treating it as a record count and rejecting values over 21 discards nearly every
buffer: **60 samples in 5 s before the fix, ~2,950 in 3 s after** (~50×).

**2. A live session must be pre-cleaned before starting.**
If a previous session was not torn down cleanly, `DPUSBStartLiveData` returns
`rc=0` but no frames ever arrive — giving an alternating data / no-data pattern
across consecutive runs. Calling `DPUSBStopLiveData` on **both** channels (0 and
1) and settling ~0.4 s before starting makes streaming reliable every time.
`LiveSession.start()` does this with a short settle (~0.35 s); recovery from a
wedged session uses a stronger double-stop clean.

## Axis mapping

Channel UIDs are **config-defined, not fixed** — `imu_config.xml` uses accel
13/14/15, the IMU_GPS config uses 17/18/19, and the unit on this bench streams
8/9/10. UID `17` means AccelX in one config and GyroY in another, so nothing is
hardcoded.

`resolve_axes()` tries known config maps, then infers: at rest the accel triple
has magnitude ≈ 1 g. It excludes channels stuck at exactly `0.0` and prefers
contiguous UID runs — without that a dead channel pairs with a single 1 g channel
to score a "perfect" 1.000 and beat the real triple. Observed on this device:
`(9,10,17)` beat the correct `(8,9,10)` that way.

**The viewer always shows every live channel and lets you override the mapping**
with the X/Y/Z pickers. Auto-detection is a convenience, not an authority.

## Prerequisites

1. **32-bit Python** — `RGUSBdrv.dll` is x86. Install with `py install 3-32`.
2. **Close ReXdesk** — exclusive USB handle. The `.bat` files do this.
3. **DLL** — auto-located, including under a ReXdesk **version manager**
   (`Documents\Rexdesk Ver\...\installs\<version>\`), not just `Program Files`.
4. **The active config must route IMU channels to USB** via `USB_MESSAGE` blocks.
   A config without them streams nothing — a configuration problem, not a code
   problem, and the most common cause of "link up but zero frames".

## Not yet done

- A future product line with a non-3 version byte and a different enclosure
  still needs a new mesh key (today non-3 always draws the ReXgen 2 body).
- Gyro and device-computed Pitch/Roll/Yaw channels (UIDs 101–103 in some configs)
  are decoded but not yet used; the viewer derives attitude from gravity only, so
  yaw is always 0 and fast rotation shows accelerometer lag.
- The mesh is a generic enclosure with an antenna stub for the AIR, not a
  dimensionally accurate model of either product.
