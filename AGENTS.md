# Agent / AI install notes — ReXgen Orientation Viewer

Follow this file when installing or fixing the viewer for a customer.

## Hard rules

1. **Always use 32-bit Python** via the Windows launcher:
   ```bat
   py -3-32 -c "import struct; print(struct.calcsize('P')*8)"
   ```
   Must print `32`. If missing: `py install 3-32`.

2. **Never use plain `pip`, `python -m pip`, or 64-bit Python** for this project.
   Those install into the wrong environment. The viewer always launches with
   `py -3-32`, so packages must go there too:
   ```bat
   py -3-32 -m pip install -r requirements-gl.txt
   ```

3. **OpenGL packages are highly recommended** (PyOpenGL, pyopengltk, Pillow,
   numpy + the `.fbx` models next to `viewer.py`). Without them the app runs
   on a software renderer, but that path is slower and customers have hit
   USB/`DPConfigFileData rc=6` pain after incomplete installs. Prefer a
   complete install.

4. **Preferred launch:** double-click `run_viewer.bat`. It:
   - closes ReXdesk (exclusive USB handle)
   - checks `py -3-32`
   - auto-installs OpenGL deps into that interpreter if missing
   - starts the viewer

5. **ReXdesk must be closed** before pull/send. Save work first — the bat
   force-closes it.

## Verify before saying "fixed"

```bat
py -3-32 -c "import OpenGL, pyopengltk, PIL, numpy; print('GL OK')"
py -3-32 -c "import struct; assert struct.calcsize('P')*8==32"
```

Title bar should show `[UI v14]`. Streaming samples should increase when the
logger is tilted. The OpenGL dialog must not appear when switching renderer
(after a full restart of the app).

## Do not

- Install deps with `pip install numpy` (or any package) without `py -3-32 -m`
- Tell the user missing OpenGL is fatal — it is not, but complete install is
  expected
- Leave ReXdesk running while debugging USB / `rc=6` errors
- Patch random Python installs until `py -3-32 -c "import numpy"` works

## Symptoms → cause

| Symptom | Likely cause |
|---|---|
| `No module named 'numpy'` / OpenGL dialog | Packages missing from **32-bit** env (often installed to 64-bit) |
| `DPConfigFileData failed (rc=6); no RXC written` | USB handle race / ReXdesk open / wedged session — close ReXdesk, replug, restart via `run_viewer.bat` |
| Simple box instead of detailed enclosure | OpenGL packages or `.fbx` missing |
| `RGUSBdrv.dll NOT FOUND` | ReXdesk not installed |
