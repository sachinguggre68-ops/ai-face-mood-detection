@echo off
title AI Face and Mood Detection - Setup Environment
color 0F

echo ================================================================
echo   AI-Based Face and Mood Detection System
echo   One-Click Environment Setup & Dependency Installation
echo ================================================================
echo.

cd /d "%~dp0"

echo [1/3] Checking Python installation...
python --version
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not added to PATH!
    echo Please install Python 3.9+ from https://www.python.org/
    pause
    exit /b 1
)

echo.
echo [2/3] Installing required packages from requirements.txt...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [WARNING] Some packages failed to install. Continuing...
)

echo.
echo [3/3] Verifying system test suite...
python test_system.py

echo.
echo ================================================================
echo   Setup Complete!
echo   You can now run:
echo     - run_app.bat         (to launch web app)
echo     - train_model.bat     (to retrain CNN model)
echo     - evaluate_model.bat  (to evaluate on test set)
echo ================================================================
pause
