@echo off
title AI Face and Mood Detection - Model Trainer
color 0B

echo ================================================================
echo   AI-Based Face and Mood Detection System
echo   Training EmotionCNN Model on FER-2013 Dataset...
echo ================================================================
echo.

cd /d "%~dp0"

:: Check if dataset exists, if not prepare it
if not exist "dataset\train\happy" (
    echo [INFO] Dataset split folders not detected. Running prepare_dataset.py...
    python prepare_dataset.py
    echo.
)

:: Run training
python -u train_model.py

echo.
echo ================================================================
echo   Training Process Completed!
echo   Best weights saved in models/emotion_model.pt
echo   History graphs saved in training_results/
echo ================================================================
pause
