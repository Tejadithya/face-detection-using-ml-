@echo off
echo === Face Detection Project Setup ===
echo.

echo [1/3] Installing Python dependencies...
pip install -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo ERROR: Failed to install dependencies.
    exit /b 1
)

echo.
echo [2/3] Downloading model weights...
python download_models.py
if %ERRORLEVEL% neq 0 (
    echo ERROR: Failed to download models.
    exit /b 1
)

echo.
echo [3/3] Running test detection on sample.jpg...
python face_detection.py --image sample.jpg --output result.jpg --no-display
if %ERRORLEVEL% neq 0 (
    echo ERROR: Face detection test failed.
    exit /b 1
)

echo.
echo === Setup complete! ===
echo.
echo Usage:
echo   python face_detection.py                  - Webcam detection
echo   python face_detection.py -i sample.jpg  - Detect in image
echo   jupyter notebook face_detection.ipynb     - Interactive tutorial
