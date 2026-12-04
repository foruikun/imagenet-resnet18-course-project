@echo off
setlocal
cd /d "%~dp0"
echo ResNet18 baseline: installing Python 3.12 GPU environment.
echo This downloads dependencies, not model weights or ImageNet data.
py -3.12 --version >nul 2>&1
if errorlevel 1 goto missing_python
if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --force-reinstall torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto failed
".venv\Scripts\python.exe" run_baseline.py doctor
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import torch; assert torch.cuda.is_available(), 'CUDA is not available. Check the NVIDIA driver and GPU wheel.'; print(torch.cuda.get_device_name(0))"
if errorlevel 1 goto failed
echo Installation finished. Verify cuda_available is true before formal training.
echo Open this folder in VS Code and run run_baseline.py, or use start_windows.bat.
pause
exit /b 0
:missing_python
echo Python 3.12 launcher not found. Install Python 3.12 from https://www.python.org/downloads/
echo Enable Python Launcher and Add Python to PATH, then run this file again.
pause
exit /b 1
:failed
echo Installation did not finish. Read the error above. Do not start formal training yet.
pause
exit /b 1
