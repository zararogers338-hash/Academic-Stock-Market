@echo off
chcp 65001 >nul
echo ==================================================
echo Academic Stock Market System v5 - Install
echo ==================================================
python --version >nul 2>&1
if %errorlevel% neq 0 (echo Error: Python not found & pause & exit /b 1)
pip install -r requirements.txt
echo Done! Run start.bat to launch.
pause
