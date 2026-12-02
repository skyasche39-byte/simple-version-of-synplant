@echo off
setlocal EnableExtensions

rem Double-click to run the enhanced three-layer, long-audio version.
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
echo Installing packages if needed, then opening the pygame GUI.
echo Enhanced mode supports up to 60-second references and three 48-gene layers.
echo Put labeled WAV/AIFF plus matching 144-gene JSON files in training_audio.
echo.

"%PY%" -m pip install -q -r "%~dp0requirements.txt"
"%PY%" "%~dp0longform_genopatch.py"
echo.
echo Exit code: %ERRORLEVEL%
echo.
pause
endlocal
