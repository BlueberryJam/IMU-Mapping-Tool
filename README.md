# ReXgen Orientation Viewer

A Windows desktop tool for ReXgen / ReXgen AIR loggers with an IMU.

Plug the device in, watch a live 3D model follow its orientation, check which
way Forward / Left / Up point, then edit the IMU remapping and send it back to
the logger.

![ReXgen Orientation Viewer](assets/viewer_screenshot.png)

---

## What you need

| Requirement | Why |
|---|---|
| Windows PC | The USB driver is Windows-only |
| ReXdesk installed | Supplies `RGUSBdrv.dll` |
| **32-bit Python 3** | The DLL is x86. 64-bit Python will not work |
| A ReXgen / AIR with IMU | USB connected |
| A device config that streams IMU over USB | Needs `USB_MESSAGE` blocks |

Optional (for the higher-quality 3D view):

- OpenGL Python packages (see step 3 below)
- The FBX model files that ship with this repo (`Air_low.fbx`, `Rexgen2_IMU.fbx`)

Without the optional packages the app still runs, using a simpler software renderer.

---

## Install (step by step)

### 1. Install 32-bit Python

Open a terminal and run:

```bat
py install 3-32
```

Check it worked:

```bat
py -3-32 --version
```

You should see a Python 3.x version. If `py` is not found, install the Python
launcher from [python.org](https://www.python.org/downloads/) and tick
**“Install launcher for all users”**.

### 2. Get this project

Clone or download the repo, then open a terminal in the project folder
(the folder that contains `viewer.py` and `run_viewer.bat`).

```bat
cd path\to\IMU-Mapping-Tool
```

### 3. Install optional OpenGL packages (recommended)

This gives the detailed FBX 3D model. Skip this step if the PC cannot use pip;
the app will fall back to the software renderer.

```bat
py -3-32 -m pip install -r requirements-gl.txt
```

That installs:

- `PyOpenGL`
- `pyopengltk`
- `Pillow`
- `numpy`

### 4. Confirm ReXdesk is installed

The tool needs `RGUSBdrv.dll`. It looks in:

1. `C:\Program Files (x86)\Influx Technology\ReXdesk\`
2. `C:\Program Files\Influx Technology\ReXdesk\`
3. A ReXdesk version-manager install under
   `Documents\Rexdesk Ver\...\installs\<version>\`

If ReXdesk is not installed, install it first.

---

## First run (step by step)

### 1. Save any ReXdesk work, then close ReXdesk

ReXdesk holds an exclusive USB lock. Two programs cannot talk to the logger at
once.

### 2. Plug in the logger over USB

Power it on and wait until Windows sees it.

### 3. Start the viewer

**Easiest:** double-click `run_viewer.bat`

That script will:

1. Force-close ReXdesk if it is still open
2. Find `RGUSBdrv.dll`
3. Launch the viewer with 32-bit Python

**Or** from a terminal in the project folder:

```bat
py -3-32 viewer.py
```

(Pass the DLL path as an argument if you are not using the `.bat` file and the
auto-find fails.)

### 4. Confirm it is streaming

In the header you should see the device serial / firmware and a status like
`streaming - N samples`.

The 3D model should move when you tilt the logger. Accelerometer X/Y/Z values
update on the right.

### 5. Pull the current IMU mapping (optional)

In **IMU REMAPPING**:

1. Click **Pull from logger**
2. Review X Plus Face, Z Plus Face, and Coordination Frame (FLU / FRD)
3. Edit if needed
4. Click **Send mapping** to write changes back

**Auto-detect mounting...** can suggest faces from gravity when the device is
held still.

---

## Using the 3D view

| Action | Control |
|---|---|
| Orbit | left-drag |
| Zoom | mouse wheel |
| Reset view | double-click |

The camera is separate from the device attitude. Moving the view does not change
pitch / roll readings.

Use the toolbar icons to freeze the stream, toggle the grid, switch renderer,
and (on AIR) show the Ublox triad.

---

## If something goes wrong

| Symptom | Likely cause | What to try |
|---|---|---|
| Viewer will not start | No 32-bit Python | `py install 3-32` then `py -3-32 --version` |
| Blocked / no device | ReXdesk still open, or nothing plugged in | Close ReXdesk, replug USB, run `run_viewer.bat` again |
| `RGUSBdrv.dll NOT FOUND` | ReXdesk missing or unusual install path | Install ReXdesk, or pass the DLL path to `viewer.py` |
| Link up but zero frames | Active config has no `USB_MESSAGE` IMU routing | Load a config that streams IMU channels over USB |
| Simple grey box instead of detailed model | OpenGL packages or FBX missing | Run step 3 of Install; keep `Air_low.fbx` / `Rexgen2_IMU.fbx` next to `viewer.py` |
| Wrong product body on screen | Serial version guess wrong | Use the device dropdown; the choice is remembered for that serial |

Force the software renderer:

```bat
py -3-32 viewer.py --software
```

---

## IMU remapping (what the right panel does)

The logger stores which enclosure face is +X / +Z and whether the frame is
**FLU** (Forward, Left, Up) or **FRD** (Forward, Right, Down).

- **DEFAULT** on a face means remapping is not applied (chip axes as-shipped).
- Y is derived from X and Z; you do not set it directly.
- Unsaved edits are highlighted until you **Send mapping**.

Channel UIDs for accel / gyro come from the device config and are not fixed
numbers. The viewer can infer them from gravity, and you can override them if
needed.

---

## How AIR vs ReXgen 2 is chosen

From the manufacturing serial (`REXnn_...`):

| Version byte (`nn`) | Model shown |
|---|---|
| `03` | ReXgen AIR |
| anything else | ReXgen 2 / IMU body |

The dropdown can override a wrong guess.

---

## Project files

| File | Role |
|---|---|
| `run_viewer.bat` | Recommended launcher |
| `viewer.py` | Main app |
| `requirements-gl.txt` | Optional OpenGL packages |
| `device_ident.py` | Model detection |
| `imu_rxc.py` | IMU mapping read / write |
| `live_imu.py` | USB live stream |
| `gl_render.py` / `mesh3d.py` | OpenGL and software 3D |
| `Air_low.fbx` / `Rexgen2_IMU.fbx` | 3D models |

---

## Notes for developers

### Live stream API

1. The live-buffer header (`buf[0:2]`) is a **byte count**, not a record count.
2. Always stop both live channels and wait ~0.4 s before starting a new session,
   or you can get `rc=0` with no frames.

### Rendering

OpenGL is used when packages and an FBX are available; otherwise Tk. Switch with
the Renderer button or `--software`.

| | OpenGL | Tk fallback |
|---|---|---|
| Geometry | FBX | procedural enclosure |
| Dependencies | see `requirements-gl.txt` | none |

FBX lookup: next to `viewer.py`, then Downloads. Binary FBX only.

### Known limits

- Attitude is from accelerometer gravity, so yaw stays 0.
- Meshes are simplified, not dimensionally exact.
- A future non-`03` product with a different enclosure needs its own mesh key.
