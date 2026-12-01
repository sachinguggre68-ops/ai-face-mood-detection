@echo off
title AI Face and Mood Detection - Model Evaluator
color 0E

echo ================================================================
echo   AI-Based Face and Mood Detection System
echo   Evaluating Model on FER-2013 Unseen Test Set...
echo ================================================================
echo.

cd /d "%~dp0"

:: Run evaluation
python evaluate_model.py

echo.
echo Opening Confusion Matrix visualization...
if exist "training_results\confusion_matrix.png" (
    start "" "training_results\confusion_matrix.png"
)

pause
