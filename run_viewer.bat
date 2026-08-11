@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ================================================================
echo  ReXgen Orientation Viewer
echo ================================================================
echo.

echo [1] Closing ReXdesk (it holds an exclusive USB handle)...
echo     WARNING: force-closes ReXdesk - save any open work first.
taskkill /IM ReXdesk.exe /F >nul 2>&1
if errorlevel 1 (echo     ReXdesk was not running - good.) else (echo     ReXdesk closed.)
ping -n 3 127.0.0.1 >nul

echo.
echo [2] Checking 32-bit Python...
py -3-32 -c "import struct; assert struct.calcsize('P')*8==32" >nul 2>&1
if errorlevel 1 (
  echo     32-bit Python not found.
  echo     Install with:  py install 3-32
  echo     Then re-run this bat. Do NOT use plain "python" or 64-bit pip.
  echo.
  pause
  endlocal
  exit /b 2
)
for /f "delims=" %%V in ('py -3-32 -c "import sys; print(sys.version.split()[0])"') do set "PYVER=%%V"
echo     py -3-32 OK  ^(!PYVER!^)

echo.
echo [3] OpenGL packages ^(highly recommended^)...
rem Must install into the SAME 32-bit interpreter the viewer uses.
rem Plain "pip install" often hits 64-bit Python and leaves this env empty.
py -3-32 -c "import OpenGL, pyopengltk, PIL, numpy" >nul 2>&1
if errorlevel 1 (
  echo     Missing one or more of: PyOpenGL, pyopengltk, Pillow, numpy
  echo     Installing into 32-bit Python via requirements-gl.txt ...
  py -3-32 -m pip install -r "%~dp0requirements-gl.txt"
  if errorlevel 1 (
    echo.
    echo     WARNING: OpenGL install failed. Viewer will use the software
    echo     renderer. IMU remapping still works; detailed FBX view will not.
    echo     Fix later with:
    echo         py -3-32 -m pip install -r requirements-gl.txt
    echo.
  ) else (
    py -3-32 -c "import OpenGL, pyopengltk, PIL, numpy" >nul 2>&1
    if errorlevel 1 (
      echo     WARNING: packages still missing after pip. Using software renderer.
    ) else (
      echo     OpenGL packages OK.
    )
  )
) else (
  echo     OpenGL packages OK.
)

echo.
echo [4] Locating RGUSBdrv.dll...
set "DLL="
if exist "C:\Program Files (x86)\Influx Technology\ReXdesk\RGUSBdrv.dll" set "DLL=C:\Program Files (x86)\Influx Technology\ReXdesk\RGUSBdrv.dll"
if not defined DLL if exist "C:\Program Files\Influx Technology\ReXdesk\RGUSBdrv.dll" set "DLL=C:\Program Files\Influx Technology\ReXdesk\RGUSBdrv.dll"

rem Many benches run ReXdesk from the version manager instead of Program Files.
rem Take the highest-numbered install that actually contains the DLL.
if not defined DLL (
  set "VMROOT=%USERPROFILE%\Documents\Rexdesk Ver\RexdeskVerLauncher\library\rexdesk\installs"
  if exist "!VMROOT!" (
    for /f "delims=" %%D in ('dir /b /ad "!VMROOT!" 2^>nul') do (
      if exist "!VMROOT!\%%D\RGUSBdrv.dll" set "DLL=!VMROOT!\%%D\RGUSBdrv.dll"
    )
  )
)

if not defined DLL (
  echo     RGUSBdrv.dll NOT FOUND - is ReXdesk installed?
  echo.
  pause
  endlocal
  exit /b 1
)
echo     !DLL!

echo.
echo [5] Launching viewer under 32-bit Python...
py -3-32 viewer.py "!DLL!"
set "RC=%errorlevel%"
if "%RC%"=="2" (
  echo.
  echo   BLOCKED - see the message above. Usual causes:
  echo     * 32-bit Python missing      ^(run: py install 3-32^)
  echo     * ReXdesk still running
  echo     * no device attached
  echo     * OpenGL packages installed into the wrong ^(64-bit^) Python
  echo.
  pause
  endlocal
  exit /b %RC%
)
if not "%RC%"=="0" (
  echo.
  echo   Viewer exited with code %RC%.
  echo.
  pause
  endlocal
  exit /b %RC%
)
endlocal
exit /b 0
