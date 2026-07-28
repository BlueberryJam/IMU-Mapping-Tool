# ReXgen Orientation Viewer

Plug in a ReXgen, identify the model automatically, and watch a 3D mesh of it
rotate live with the device. Pitch, roll, and accelerometer XYZ make the current
axis mapping visible at a glance. You can also pull, edit, and send the IMU face
remapping back to the logger.

![ReXgen Orientation Viewer](assets/viewer_screenshot.png)

---

## Prerequisites

1. **ReXdesk installed.** It provides the USB driver. You do not need to find or
   copy any DLL yourself; the app picks it up automatically.
2. **32-bit Python.** Required because the USB driver is x86.
   Install with `py install 3-32` if you do not already have it.
3. **Device config.** The active config on the unit must route IMU channels to
   USB (`USB_MESSAGE` blocks). Without that you get a link but zero frames.
   That is a configuration issue, not an app bug.

Optional: OpenGL packages for the detailed FBX view (see First run). Without
them the app still runs on a built-in software renderer.

---

## First run

1. Install 32-bit Python if needed:
   ```bat
   py install 3-32
   ```
   Check with `py -3-32 --version`.

2. Open a terminal in this folder (the one that contains `viewer.py` and
   `run_viewer.bat`).

3. Optional, for the detailed 3D view:
   ```bat
   py -3-32 -m pip install -r requirements-gl.txt
   ```
   Skip this if the PC cannot use pip. The app will use the software renderer.

4. Save any open ReXdesk work. ReXdesk holds an exclusive USB handle.

5. Plug in the ReXgen over USB.

6. Double-click **`run_viewer.bat`**
   - It closes ReXdesk if it is still open.
   - It finds `RGUSBdrv.dll` and starts the viewer under 32-bit Python.
   - If no device is attached yet, the window waits and attaches when one
     appears.

Or from a command prompt in this folder:

```bat
py -3-32 viewer.py
```

Force the software renderer:

```bat
py -3-32 viewer.py --software
```

### Confirm it is working

- The header shows the device serial / firmware and `streaming - N samples`.
- The 3D model moves when you tilt the logger.
- Accelerometer values update on the right.

---

## IMU remapping

In the **IMU REMAPPING** panel:

1. Click **Pull from logger**
2. Review **X Plus Face**, **Z Plus Face**, and **Coordination Frame**
   (FLU = Forward / Left / Up, FRD = Forward / Right / Down)
3. Edit if needed, or use **Auto-detect mounting...** with the device held still
4. Click **Send mapping** to write changes back

Notes:

- **DEFAULT** on a face means remapping is not applied (chip axes as-shipped).
- Y is derived from X and Z; you do not set it directly.
- Unsaved edits are highlighted until you send.

---

## View controls

| Action | Control |
|---|---|
| Orbit | left-drag |
| Zoom | mouse wheel |
| Reset view | double-click |

The camera is separate from device attitude, so orbiting never changes the
reported pitch / roll. Dragging still works if the stream is frozen.

Toolbar icons: freeze stream, grid, renderer switch, and (AIR only) Ublox triad.

---

## If something goes wrong

| Symptom | Likely cause | What to try |
|---|---|---|
| Viewer will not start | No 32-bit Python | `py install 3-32` then `py -3-32 --version` |
| Blocked / no device | ReXdesk still open, or nothing plugged in | Save work, run `run_viewer.bat` again, replug USB |
| `RGUSBdrv.dll NOT FOUND` | ReXdesk missing | Install ReXdesk |
| Link up but zero frames | Config has no `USB_MESSAGE` IMU routing | Load a config that streams IMU over USB |
| Simple model instead of detailed FBX | OpenGL packages or FBX missing | Install `requirements-gl.txt`; keep the `.fbx` files next to `viewer.py` |
| Wrong product body on screen | Serial version guess wrong | Use the device dropdown (remembered per serial) |

---

## How AIR vs ReXgen 2 is chosen

From the manufacturing serial (`REXnn_...`):

| Version byte (`nn`) | Model shown |
|---|---|
| `03` | ReXgen AIR |
| anything else | ReXgen 2 / IMU body |

The device dropdown can correct a wrong guess. That choice is stored per serial.

---

## Project files

| File | Role |
|---|---|
| `run_viewer.bat` | Closes ReXdesk if needed, then launches under 32-bit Python |
| `viewer.py` | Main app: detection, live stream, 3D view, remapping UI |
| `requirements-gl.txt` | Optional OpenGL packages |
| `device_ident.py` | Model detection and per-serial overrides |
| `imu_rxc.py` | IMU mapping read / write |
| `live_imu.py` | USB live stream |
| `config_io.py` | Pull / push device config |
| `gl_render.py` | OpenGL renderer |
| `mesh3d.py` | Software renderer |
| `fbx_loader.py` | Binary FBX reader |
| `Air_low.fbx`, `Rexgen2_IMU.fbx` | Detailed enclosure models |
| `assets/` | Window icon and product wordmarks |
| `identify_device.py` | Read-only identity probe |
| `compare_identity.py` | Diffs two probe captures |

---

## Notes for developers

### Renderers

OpenGL is the default when packages and an FBX are available. Otherwise the app
uses a pure Python + tkinter fallback with no third-party packages. Switch with
the **Renderer** button, or force Tk with `--software`.

| | OpenGL | Tk fallback |
|---|---|---|
| Geometry | FBX (`Air_low` / `Rexgen2_IMU`) | procedural enclosure |
| Dependencies | PyOpenGL, pyopengltk, Pillow, numpy | none |

FBX files are looked up next to `viewer.py`, then in Downloads. Several names
are accepted per device. Binary FBX only. Use `--model path\to\file.fbx` to
preview a different mesh.

Without BaseColor textures next to the FBX, materials use flat colours from the
FBX diffuse values.

### Axis mapping

Channel UIDs are config-defined, not fixed. One config may use accel 13/14/15,
another 17/18/19. The viewer infers from gravity at rest and always lets you
override X/Y/Z. Auto-detection is a starting point, not the final word.

### Live stream API

1. The live-buffer header (`buf[0:2]`) is a **byte count**, not a record count.
2. Stop both live channels and wait ~0.4 s before starting a new session, or you
   can get `rc=0` with no frames.

### Known limits

- Attitude is from accelerometer gravity, so yaw stays 0.
- Meshes are simplified, not dimensionally exact.
- A future non-`03` product with a different enclosure needs its own mesh key.
