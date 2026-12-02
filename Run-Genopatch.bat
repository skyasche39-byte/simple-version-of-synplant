@echo off
setlocal EnableExtensions

rem Double-click this to run a demo. The window stays open.
if /I not "%~1"=="KEEPOPEN" (
    cmd /k "%~f0" KEEPOPEN
    exit /b
)

title Genopatch Engine
cd /d "%~dp0"

set "PY=%USERPROFILE%\Desktop\Python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PY%" set "PY=python"

echo Using: %PY%
echo Installing packages if needed, then opening the pygame GUI.
echo First Evolve may train a tiny net; later runs reuse out\patchnet.npz
echo.

"%PY%" -m pip install -q -r "%~dp0requirements.txt"
"%PY%" "%~dp0genopatch.py"
echo.
echo Exit code: %ERRORLEVEL%
echo.
pause
endlocal
