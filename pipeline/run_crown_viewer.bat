@echo off
setlocal
set "PYTHON=python"
if exist "%~dp0..\.venv\Scripts\python.exe" set "PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not "%~1"=="" (
    "%PYTHON%" -X utf8 "%~dp0visualize.py" viewer %*
) else (
    "%PYTHON%" -X utf8 "%~dp0visualize.py" demo "%~dp0..\data\crown_demo.html"
    if not errorlevel 1 start "" "%~dp0..\data\crown_demo.html"
)
if errorlevel 1 pause
