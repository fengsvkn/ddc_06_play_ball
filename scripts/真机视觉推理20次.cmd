@echo off
chcp 65001 >nul
"C:\Users\fengc\anaconda3\python.exe" -X utf8 "%~dp0launch_s600_vision.py" --actuate --trials 20
pause
