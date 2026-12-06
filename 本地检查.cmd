@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not defined KENDAMA_PYTHON set "KENDAMA_PYTHON=python"
if not exist ".venv\Scripts\python.exe" (
  "%KENDAMA_PYTHON%" -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -u run.py check
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -u run.py replay
if errorlevel 1 goto failed
echo.
echo 检查完成。视频和日志在 runs\replay；本脚本没有连接机械臂。
start "" "runs\replay"
pause
exit /b 0
:failed
echo.
echo 检查未完成，请保留上面的报错。
pause
exit /b 1
