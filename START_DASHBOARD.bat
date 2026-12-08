@echo off
setlocal
title Smart Attendance Dashboard Server (ESP32 + Database + AI)
cd /d "%~dp0"

echo ======================================================================
echo   SMART ATTENDANCE SYSTEM - DATABASE + DASHBOARD + ESP32 CAMERA
echo ======================================================================
echo.
echo   Dashboard URL (This PC): http://127.0.0.1:8000/
echo   ESP32 Target Endpoint  : http://10.17.174.39:8000/api/camera/instant-capture/
echo.
echo   Starting Django server on 0.0.0.0:8000 ...
echo ======================================================================
echo.

start "" "http://127.0.0.1:8000/"
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" manage.py runserver 0.0.0.0:8000
) else (
    python manage.py runserver 0.0.0.0:8000
)
pause
