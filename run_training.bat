@echo off
echo Starting STT Model Training...
call venv\Scripts\activate
python scripts/train_stt.py
if errorlevel 1 (
    echo.
    echo Training failed with error code %errorlevel%
    pause
    exit /b %errorlevel%
)
echo.
echo Training completed successfully.
pause
