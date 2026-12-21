@echo off
chcp 65001 >nul
title ToothCraft Crown Studio - Finetuned Crown Model
cd /d "C:\Users\wisho\Downloads\system-main\system-main\toothcraft_app"
echo.
echo  ==========================================================
echo   ToothCraft Crown Studio  (Finetuned Model v1)
echo   Browser: http://127.0.0.1:8765/
echo   Keep this window open while using the app.
echo   Close this window (or press Ctrl+C) to stop the server.
echo  ==========================================================
echo.
start "" "http://127.0.0.1:8765/"
"C:\Users\wisho\Downloads\system-main\system-main\.venv\Scripts\python.exe" app.py
echo.
echo  Server stopped.
pause
