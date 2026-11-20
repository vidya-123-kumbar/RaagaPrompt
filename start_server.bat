@echo off
cd /d "%~dp0"
python -m uvicorn main:app --port 8005
pause
