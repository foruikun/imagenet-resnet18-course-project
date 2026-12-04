@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto missing_env
".venv\Scripts\python.exe" run_baseline.py
pause
exit /b
:missing_env
echo Run install_windows_gpu.bat first, or follow the manual setup in the README.
pause
exit /b 1
