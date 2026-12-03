@echo off
setlocal EnableExtensions

rem Double-click to run five-layer Genopatch with adjustable search settings.
if /I not "%~1"=="KEEPOPEN" (
    cmd /k "%~f0" KEEPOPEN
    exit /b
)

title Genopatch Engine
cd /d "%~dp0"

set "PY=%USERPROFILE%\Desktop\Python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PY%" set "PY=python"

if not exist "%~dp0training_audio" mkdir "%~dp0training_audio"
echo Using: %PY%
echo Installing packages if needed, then opening settings and the GUI.
echo Fast defaults: 16 training examples, 2 epochs, one neural proposal.
echo The larger settings you choose may take longer than one minute.
echo.

"%PY%" -m pip install -q -r "%~dp0requirements.txt"
"%PY%" "%~dp0run_longform.py"
echo.
echo Exit code: %ERRORLEVEL%
echo.
pause
endlocal
