@echo off
REM Stop COCO dataset download and configure environment properly

echo ========================================
echo Configuring Environment for New Folder
echo ========================================
echo.

REM Get the directory where this script is located
set PROJECT_DIR=%~dp0

REM Set all cache directories to project folder
set TORCH_HOME=%PROJECT_DIR%.cache\torch
set TRANSFORMERS_CACHE=%PROJECT_DIR%.cache\transformers
set HF_HOME=%PROJECT_DIR%.cache\huggingface
set ULTRALYTICS_CONFIG_DIR=%PROJECT_DIR%.cache\ultralytics
set TIMM_CACHE_DIR=%PROJECT_DIR%.cache\timm
set TORCH_MODEL_ZOO=%PROJECT_DIR%.cache\torch\hub

REM Prevent any external dataset downloads
set DOWNLOAD_DATASETS=0

echo Environment Variables Set:
echo   PROJECT_DIR=%PROJECT_DIR%
echo   TORCH_HOME=%TORCH_HOME%
echo   TIMM_CACHE_DIR=%TIMM_CACHE_DIR%
echo.

REM Create cache directories
echo Creating cache directories...
if not exist "%PROJECT_DIR%.cache" mkdir "%PROJECT_DIR%.cache"
if not exist "%TORCH_HOME%" mkdir "%TORCH_HOME%"
if not exist "%TRANSFORMERS_CACHE%" mkdir "%TRANSFORMERS_CACHE%"
if not exist "%HF_HOME%" mkdir "%HF_HOME%"
if not exist "%ULTRALYTICS_CONFIG_DIR%" mkdir "%ULTRALYTICS_CONFIG_DIR%"
if not exist "%TIMM_CACHE_DIR%" mkdir "%TIMM_CACHE_DIR%"
if not exist "%TORCH_MODEL_ZOO%" mkdir "%TORCH_MODEL_ZOO%"

echo.
echo ✓ All cache directories created in: %PROJECT_DIR%.cache\
echo.
echo ========================================
echo Environment Ready!
echo ========================================
echo.
echo All model downloads will stay within "New folder"
echo.
echo To run training:
echo   python scripts/train.py --config config/default_config.yaml
echo.
echo To run evaluation:
echo   python scripts/comprehensive_evaluate.py --student_checkpoint checkpoints/best_model.pth
echo.

cmd /k
