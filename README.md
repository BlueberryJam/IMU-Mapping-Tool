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
3. **OpenGL packages (highly recommended).** Needed for the detailed FBX
   enclosure and the smoothest USB/config path. `run_viewer.bat` installs them
   into 32-bit Python automatically if they are missing.
4. **Device config.** The active config on the unit must route IMU channels to
   USB (`USB_MESSAGE` blocks). Without that you get a link but zero frames.
   That is a configuration issue, not an app bug.

Without OpenGL packages the app still runs on a built-in software renderer, but
a complete install is the expected setup for customers.

---

## First run

1. Install 32-bit Python if needed:
   ```bat
   py install 3-32
   ```
   Check with `py -3-32 --version`.

2. Open a terminal in this folder (the one that contains `viewer.py` and
   `run_viewer.bat`).

3. Install OpenGL packages into **32-bit** Python (also done automatically by
   the bat on launch):
   ```bat
   py -3-32 -m pip install -r requirements-gl.txt
   ```

   **Important:** use `py -3-32 -m pip`, not plain `pip` or `python -m pip`.
   Plain pip often installs into 64-bit Python while the viewer runs under
   32-bit — that produces `No module named 'numpy'` / “OpenGL renderer
   unavailable” even though you just installed the packages.

4. Save any open ReXdesk work. ReXdesk holds an exclusive USB handle.

5. Plug in the ReXgen over USB.

6. Double-click **`run_viewer.bat`**
   - It closes ReXdesk if it is still open.
   - It checks 32-bit Python and installs OpenGL deps if missing.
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
- Switching to the GPU renderer should show the detailed FBX enclosure (no
  “OpenGL renderer unavailable” dialog).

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

### Sign convention for Manual Offset and Gyro Bias

**This tool stores what it measured.** Auto-detect writes the mount tilt into
Roll / Pitch Offset and the stationary gyro mean into the bias fields, as read.
That is only correct if the device **subtracts** them.

Some firmware builds **add** them instead (seen on `3.89.10`), which doubles the
error the calibration was meant to remove: a 5.9° mount tilt stored as `+5.929`
reads about 11.8° parked, and a gyro bias comes back doubled. Which way a build
behaves is a firmware question, so nothing is negated automatically here.

**Send measures which way your device went.** The parked Orient and gyro
channels are read before the send and again after, and both conventions are
scored against what actually changed:

| After Send | Meaning | What to do |
|---|---|---|
| `✓ calibration verified on the live channels` | Device subtracted, as stored | Nothing |
| `⚠ device ADDED the calibration` | This firmware adds | Negate Roll / Pitch Offset and all three biases by hand, send again, confirm the parked reading now sits near zero |
| nothing shown | Not testable — no Orient/gyro in the stream, offsets too small to tell apart, or the device moved | Re-check parked, offsets only |

The full arithmetic goes to the log either way. The check is advisory: it never
blocks a send.

Changing faces in the same send moves the baseline too, so the verdict may come
back inconclusive. To test the sign on its own, send the faces first, then the
offsets.

### Manual Offset only moves the Orient angles

Measured on firmware `3.89.10 RC`: a 20° pitch offset left the accelerometer
channels unchanged to within 0.03°. The face remap does reach the accel
channels; the offsets do not.

So after a calibration the 3D model and **Auto-detect mounting** still follow the
physical device — only the logged pitch / roll change — and re-running
auto-detect on a calibrated unit recomputes the same offsets instead of drifting
toward zero.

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
| `No module named 'numpy'` / OpenGL dialog | Packages in wrong Python | `py -3-32 -m pip install -r requirements-gl.txt` then fully restart the viewer |
| Blocked / no device | ReXdesk still open, or nothing plugged in | Save work, run `run_viewer.bat` again, replug USB |
| `DPConfigFileData failed (rc=6); no RXC written` | USB handle wedged (ReXdesk open, or race during pull) | Close ReXdesk, replug the logger, run `run_viewer.bat`, wait for streaming, then Pull again |
| `RGUSBdrv.dll NOT FOUND` | ReXdesk missing | Install ReXdesk |
| Link up but zero frames | Config has no `USB_MESSAGE` IMU routing | Load a config that streams IMU over USB |
| Simple model instead of detailed FBX | OpenGL packages or FBX missing | Install with `py -3-32 -m pip`; keep the `.fbx` files next to `viewer.py` |
| Wrong product body on screen | Serial version guess wrong | Use the device dropdown (remembered per serial) |

AI / assisted installs: see **`AGENTS.md`** (must use `py -3-32`, not plain pip).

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
| `run_viewer.bat` | Closes ReXdesk, ensures OpenGL deps on 32-bit Python, launches viewer |
| `AGENTS.md` | Install rules for AI / assisted setup |
| `viewer.py` | Main app: detection, live stream, 3D view, remapping UI |
| `requirements-gl.txt` | Highly recommended OpenGL packages |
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

See `live_imu.py` and the comments on `Poller` in `viewer.py`. Config pull/push
must not race the live worker — that surfaces as `DPConfigFileData` `rc=6`.
