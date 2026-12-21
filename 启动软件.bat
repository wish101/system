@echo off
chcp 65001 >nul
title ToothCraft Crown Studio
set "ROOT=%~dp0"
> "%ROOT%.venv\pyvenv.cfg" echo home = %ROOT%python_base
>> "%ROOT%.venv\pyvenv.cfg" echo include-system-site-packages = false
>> "%ROOT%.venv\pyvenv.cfg" echo version = 3.13.14
cd /d "%ROOT%toothcraft_app"
echo.
echo  ==========================================================
echo   ToothCraft Crown Studio
echo   Browser: http://127.0.0.1:8765/
echo   Keep this window open while using the app.
echo  ==========================================================
echo.
start "" "http://127.0.0.1:8765/"
"%ROOT%.venv\Scripts\python.exe" app.py
echo.
echo  Server stopped.
pause
