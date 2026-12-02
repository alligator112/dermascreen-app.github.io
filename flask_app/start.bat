@echo off
setlocal
cd /d "%~dp0.."
if not defined PORT set PORT=5000
echo DermaScreen: http://127.0.0.1:%PORT%
"%~dp0..\venv\Scripts\python.exe" "%~dp0app.py"
pause
