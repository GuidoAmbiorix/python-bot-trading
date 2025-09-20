@echo off
echo Advanced Trading Bot v3.0
echo ========================
echo.
echo Checking requirements...
python --version
echo.
echo Starting Trading Bot...
echo.
cd /d "%~dp0"
python main.py
pause