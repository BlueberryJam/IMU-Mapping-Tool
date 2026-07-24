@echo off
setlocal
cd /d "%~dp0"

echo ================================================================
echo  ReXgen identity probe - READ ONLY (nothing is written to device)
echo ================================================================
echo.
echo  Run this ONCE PER DEVICE:
echo    - plug in ONE ReXgen only
echo    - give it a label when asked (e.g. rexgen2  or  air)
echo.

set "LABEL="
set /p LABEL=Label for the device now plugged in:
if not defined LABEL (
  echo.
  echo  No label given - aborting.
  goto done
)

rem Strip spaces so the label is filename-safe.
set "LABEL=%LABEL: =_%"

echo.
echo [1] Closing ReXdesk (it holds an exclusive USB handle)...
echo     WARNING: force-closes ReXdesk - save any open work first.
taskkill /IM ReXdesk.exe /F >nul 2>&1
if errorlevel 1 (echo     ReXdesk was not running - good.) else (echo     ReXdesk closed.)

rem The driver can hold its handle briefly after the process exits.
ping -n 3 127.0.0.1 >nul

echo.
echo [2] Locating RGUSBdrv.dll...
set "DLL="
if exist "C:\Program Files (x86)\Influx Technology\ReXdesk\RGUSBdrv.dll" set "DLL=C:\Program Files (x86)\Influx Technology\ReXdesk\RGUSBdrv.dll"
if not defined DLL if exist "C:\Program Files\Influx Technology\ReXdesk\RGUSBdrv.dll" set "DLL=C:\Program Files\Influx Technology\ReXdesk\RGUSBdrv.dll"
if not defined DLL for /f "delims=" %%F in ('dir /s /b "C:\Program Files (x86)\RGUSBdrv.dll" 2^>nul') do set "DLL=%%F"
if not defined DLL (
  echo     RGUSBdrv.dll NOT FOUND - is ReXdesk installed?
  goto done
)
echo     %DLL%

echo.
echo [3] Probing under 32-bit Python...
echo ----------------------------------------------------------------
py -3-32 identify_device.py --label "%LABEL%" --dll "%DLL%"
set "RC=%errorlevel%"
echo ----------------------------------------------------------------
echo   exit code: %RC%

if "%RC%"=="2" (
  echo.
  echo   BLOCKED - see the message above. Most likely causes:
  echo     * 32-bit Python not installed  ^(get it from python.org^)
  echo     * ReXdesk still running
  echo     * no device attached
)

:done
echo.
echo Results are in the  identity\  folder next to this script.
echo Run again with the OTHER device and a different label, then send
echo both identity_*.json files back.
echo.
pause
endlocal
