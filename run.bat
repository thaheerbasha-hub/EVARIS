@echo off
cd /d "%~dp0"
echo Starting Mark LVII Assistant...
".venv\Scripts\python.exe" main.py
if errorlevel 1 (
    echo.
    echo An error occurred while running Mark LVII.
    pause
)
