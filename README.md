# ReXgen Orientation Viewer

Plug in a ReXgen and watch a 3D model of it follow the live IMU. The point is to
see how the device is oriented (pitch, roll, accelerometer XYZ) and to check or
change the IMU face remapping before writing it back to the logger.

![ReXgen Orientation Viewer](assets/viewer_screenshot.png)

## Run it

Double-click **`run_viewer.bat`**, or:

```bat
py -3-32 viewer.py
```

## Prerequisites

1. **32-bit Python.** `RGUSBdrv.dll` is x86. Install with `py install 3-32`.
2. **Close ReXdesk.** It holds an exclusive USB handle. The `.bat` files close it
   for you.
3. **DLL location.** The tool finds `RGUSBdrv.dll` under Program Files or a
   ReXdesk version manager path
   (`Documents\Rexdesk Ver\...\installs\<version>\`).
4. **USB_MESSAGE blocks in the active config.** Without them the link can come
   up but no frames arrive. That is a config issue, not a bug in the viewer.

Optional GPU packages (OpenGL path):

```bat
py -3-32 -m pip install PyOpenGL pyopengltk Pillow numpy
```

## View controls

| Action | Control |
|---|---|
| Orbit | left-drag |
| Zoom | mouse wheel |
| Reset view | double-click |

Azimuth, elevation, and zoom are shown bottom-right. Elevation stays just short
of the poles (-179° to -1°) so the up-vector does not flip. Zoom is limited to
0.2× to 8×.

The camera is independent of device attitude, so orbiting never changes the
reported pitch/roll. You can inspect the mapping from any angle while data keeps
streaming. Dragging still works if the stream is frozen.

## Axis mapping

Channel UIDs come from the device config, not from fixed numbers.
`imu_config.xml` may use accel 13/14/15, an IMU_GPS config may use 17/18/19, and
the bench unit here streams 8/9/10. UID `17` can mean AccelX in one config and
GyroY in another, so nothing is hardcoded.

`resolve_axes()` tries known config maps, then infers from gravity: at rest the
accel triple has magnitude near 1 g. It skips channels stuck at exactly `0.0`
and prefers contiguous UID runs. Without that, a dead channel plus one real 1 g
channel can score a perfect 1.000 and beat the real triple. On this device,
`(9,10,17)` once beat the correct `(8,9,10)` that way.

The viewer lists every live channel and lets you override X/Y/Z. Auto-detection
is a starting point, not the final word.

IMU remapping (faces and FLU/FRD) can be pulled from the logger, edited in the
UI, auto-detected from gravity, and sent back.

## How the two models are told apart

Detection uses **byte 0 of the EEPROM page-2 serial** (the `NN` in `REXnn_...`)
via `device_ident.model_for_version()`:

| Version byte | Model | Example |
|---|---|---|
| **3** | ReXgen AIR (4G modem line) | `REX03_A1_B014_SN0003905` |
| **any other** (0, 1, 2, 19, …) | ReXgen 2 / IMU body | `REX19_…`, `REX01_…` |

Only REX03 has the 4G modem in RexDB, so byte 3 means AIR and everything else
gets the non-modem body. Unknown future codes still get a mesh. The device
dropdown can correct a wrong guess; that choice is stored per serial in
`device_type_overrides.json`.

`DPGetHWSettings` is not used. An earlier build treated populated capability
fields as “modem present”, but plain IMU units (including a REX01) set those
too and were misread as AIR. `identify_device.py` still dumps HW bytes for
diffs; they do not pick the model.

### What does not distinguish them

Checked on hardware; both models match:

| Field | Both models |
|---|---|
| Firmware | `3.89.7 RC` (this bench pair; others may differ) |
| `GetMicroType` | `1` |
| `DPGetFirmwareVersionWiFi` | often `65533` / `0xFFFD` |

`DPGetFirmwareVersionWiFi` asks a Wi-Fi module. The AIR is 4G, so “no Wi-Fi”
says nothing about the product line. An earlier version of this tool used that
call and got it wrong.

`UNKNOWN` means no serial could be read, not “unfamiliar version byte”.

**Docs note:** `REX03_A1_B014_SN0003905` is labelled “ReXgen 2 / IMU” in
`01_Documentation/` and the campaign sign-offs. That is incorrect; REX03 is the
AIR. Sign-off `F003` also drew a conclusion from a Wi-Fi query on a 4G device.

## Files

| File | Role |
|---|---|
| `viewer.py` | Main app: detection, live stream, 3D view, remapping UI |
| `device_ident.py` | Model detection and per-serial overrides |
| `imu_rxc.py` | IMU_CONFIGURATION parse/build and face math |
| `mesh3d.py` | Software renderer (no tkinter import) |
| `gl_render.py` | OpenGL renderer |
| `live_imu.py` | Live-stream transport; also usable standalone |
| `identify_device.py` | Read-only identity probe |
| `compare_identity.py` | Diffs two probe captures |

## Live stream API notes

Two hardware findings that matter for anything built on the live stream:

1. **The live-buffer header is a byte count, not a record count.** Vendor demos
   (and older docs here) treat `buf[0:2]` as a record count capped at 21. It is
   the payload size in bytes. Ten channels give header `120` (10 × 12). Treating
   that as a record count and rejecting values over 21 drops almost every
   buffer. Before the fix: about 60 samples in 5 s. After: about 2,950 in 3 s.

2. **Clean the previous session before starting.** If a prior session was not
   stopped cleanly, `DPUSBStartLiveData` can return `rc=0` with no frames.
   Call `DPUSBStopLiveData` on channels 0 and 1, wait about 0.4 s, then start.
   `LiveSession.start()` does a short settle (~0.35 s); recovery from a wedged
   session uses a stronger double-stop.

## Rendering (optional detail)

OpenGL is the default when the packages and an FBX are available. Otherwise the
app falls back to a Tk software renderer and says so. Use the **Renderer**
button to switch, or force software with `--software`.

The Tk path exists so locked-down bench PCs can run with no pip installs. Its
meshes match the FBX proportions (AIR long-axis on +Y; ReXgen 2 on +X) but stay
simple enough for a software canvas.

| | OpenGL | Tk fallback |
|---|---|---|
| Geometry | FBX (`Air_low` / `Rexgen2_IMU`) | procedural enclosure |
| Speed (this bench) | ~1.8 ms/frame (~553 fps) | ~40 ms/frame (~25 fps) |
| Anti-aliasing | 2× supersample | none |
| Dependencies | PyOpenGL, pyopengltk, Pillow, numpy | none |

Anti-aliasing is done with an offscreen 2× framebuffer because `pyopengltk`
uses legacy `ChoosePixelFormat` (no MSAA, 16-bit depth). Set `SUPERSAMPLE = 1`
in `gl_render.py` to turn that off.

### Models

FBX files are looked up next to `viewer.py`, then in Downloads. Several names
are accepted per device:

| Device | Accepted filenames | In use | Triangles |
|---|---|---|---|
| ReXgen AIR | `Air_low.fbx`, `ReXgen_Air.fbx`, `Air.fbx` | `Air_low.fbx` | 5,288 |
| ReXgen 2 / IMU | `Rexgen2_IMU.fbx`, `Rexgen2_low.fbx`, `ReXgen2.fbx` | `Rexgen2_IMU.fbx` | 14,308 |

`--model path\to\file.fbx` previews a different mesh; the on-screen body then
may not match the attached device.

`fbx_loader.py` reads binary FBX only (positions, normals, UVs, materials). No
animation or skinning.

### Textures

The FBX points at BaseColor / Metallic / Normal / Roughness PNGs that are often
missing locally. Without them, materials use flat colours from the FBX diffuse
values and names (`LED Green`, `FAKRA RED`, and so on).

Copy `*_BaseColor.png` next to the model for real colours. Metallic / Normal /
Roughness need a PBR path this renderer does not have. Do not use the
`ReXGen Stylized_*` Marketing textures; they belong to another model with
different UVs.

## Not yet done

- A future non-3 product with a different enclosure still needs its own mesh key
  (non-3 currently always draws the ReXgen 2 body).
- Gyro and device Pitch/Roll/Yaw channels (UIDs 101–103 in some configs) are
  decoded but unused. Attitude comes from gravity only, so yaw stays 0 and fast
  motion shows accel lag.
- The meshes are simplified enclosures, not dimensionally accurate product
  models.
