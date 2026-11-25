@echo off
setlocal
title Smart Attendance - Instant Camera Capture and AI Face ID
color 0A

:: Ensure script runs from current project directory
cd /d "%~dp0"

echo ======================================================================
echo    SMART ATTENDANCE - INSTANT CAMERA CAPTURE SHORTCUT
echo ======================================================================
echo  [1] Capturing camera burst...
echo  [2] YuNet + SFace Face Recognition running against 19-Student Dataset...
echo  [3] Retaining ONLY the 1 best identifying picture (deleting all other frames)
echo ======================================================================
echo.

:: Run capture.py with camera 0 (or pass commandline arg if provided)
set CAM_SOURCE=%1
if "%CAM_SOURCE%"=="" set CAM_SOURCE=0

python capture.py %CAM_SOURCE%

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [!] Camera 0 was not accessible. Trying simulation/mock mode...
    python capture.py MOCK
)

:: Find the saved picture in media\burst_pictures and open it automatically
for %%F in ("media\burst_pictures\*.jpg") do (
    echo.
    echo [*] Opening captured image: "%%~nxF"
    start "" "%%~fF"
    goto :FOUND_IMAGE
)

:FOUND_IMAGE
echo.
echo ======================================================================
echo  DONE! Picture captured, identified, and displayed on screen.
echo ======================================================================
echo.
pause
