@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto failed
)
".venv\Scripts\python.exe" -c "import glfw, moderngl, numpy, PIL" >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
)
".venv\Scripts\python.exe" viewer.py %*
if not errorlevel 1 exit /b 0
:failed
echo Failed to start. Check Python 3.11, requirements.txt and OpenGL 4.5 support.
pause
exit /b 1
