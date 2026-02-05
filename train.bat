@echo off
REM Training Launcher
REM Ensures environment is configured before starting training

cd /d "%~dp0"
call setup_env.bat

echo.
echo Starting Training...
echo -------------------
python scripts/train.py --config config/default_config.yaml

pause
