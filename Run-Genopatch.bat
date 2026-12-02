@echo off
setlocal EnableExtensions

rem Double-click this to run the enhanced neural-ensemble demo. The window stays open.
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
echo Enhanced mode trains a neural ensemble and searches from multiple gene predictions.
echo.

"%PY%" -m pip install -q -r "%~dp0requirements.txt"
"%PY%" "%~dp0advanced_genopatch.py"
echo.
echo Exit code: %ERRORLEVEL%
echo.
pause
endlocal
