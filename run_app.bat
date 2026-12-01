@echo off
title AI Face and Mood Detection - Web Application
color 0A

echo ================================================================
echo   AI-Based Face and Mood Detection System
echo   Launching Flask Web Application...
echo ================================================================
echo.

cd /d "%~dp0"

:: Start browser after 2 seconds in background
start "" /b cmd /c "timeout /t 2 >nul & start http://127.0.0.1:5000"

:: Run Flask app
python app.py

pause
