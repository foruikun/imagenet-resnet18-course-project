@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto no_environment
".venv\Scripts\python.exe" run_e4.py
pause
exit /b
:no_environment
echo Open run_e4.py in VS Code and select the same Python environment used for B0.
echo This update does not reinstall or change the baseline environment.
pause
exit /b 1
