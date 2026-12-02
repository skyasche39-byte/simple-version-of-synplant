@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem Keep the window open when double-clicked. Explorer starts .bat files
rem with "cmd /c", which closes the window the instant anything fails.
if /I not "%~1"=="KEEPOPEN" (
    cmd /k "%~f0" KEEPOPEN
    exit /b
)

title Install Python for Genopatch
cd /d "%~dp0"

set "PY_VER=3.12.10"
set "DEST=%USERPROFILE%\Desktop\Python"
set "WORKDIR=%~dp0PythonSetup"
set "LOG=%~dp0PythonInstallLog.txt"
set "REQ=%~dp0requirements.txt"
set "ENGINE=%~dp0genopatch.py"

if /I "%PROCESSOR_ARCHITECTURE%"=="ARM64" (
    set "INSTALLER=python-%PY_VER%-arm64.exe"
) else (
    set "INSTALLER=python-%PY_VER%-amd64.exe"
)
set "URL=https://www.python.org/ftp/python/%PY_VER%/%INSTALLER%"
set "SETUP=%WORKDIR%\%INSTALLER%"

echo. > "%LOG%"
call :log "=== Python %PY_VER% installer (genopatch-engine) ==="
call :log "This folder:  %~dp0"
call :log "Destination:  %DEST%"
call :log "Download:     %URL%"
call :log "Log file:     %LOG%"
call :log ""

if exist "%DEST%\python.exe" (
    call :log "Python is already at %DEST%\python.exe"
    goto :after_install
)

mkdir "%WORKDIR%" 2>nul

call :log "Downloading installer with curl..."
curl.exe -L --fail --retry 3 --output "%SETUP%" "%URL%"
if errorlevel 1 (
    call :log "curl failed, trying PowerShell instead..."
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri '%URL%' -OutFile '%SETUP%' -UseBasicParsing"
)

if not exist "%SETUP%" (
    call :log "ERROR: installer file was not downloaded."
    call :log "Check your internet connection, then run this file again."
    goto :hold
)

for %%A in ("%SETUP%") do (
    call :log "Downloaded: %%~fA  size=%%~zA bytes"
    if %%~zA LSS 1000000 (
        call :log "ERROR: download looks too small (%%~zA bytes). File is probably not the installer."
        goto :hold
    )
)

call :log "Running official installer into Desktop\Python ..."
"%SETUP%" /passive InstallAllUsers=0 PrependPath=1 Include_pip=1 Include_test=0 Include_launcher=1 InstallLauncherAllUsers=0 Shortcuts=0 AssociateFiles=1 TargetDir="%DEST%"
set "INST_ERR=!errorlevel!"
call :log "Installer exit code: !INST_ERR!"

:after_install
if not exist "%DEST%\python.exe" (
    call :log "ERROR: python.exe was not found at %DEST%"
    call :log "If a Python setup window is still open, finish it there."
    call :log "Also check: %LOCALAPPDATA%\Programs\Python"
    goto :hold
)

call :log ""
call :log "Installed OK."
"%DEST%\python.exe" --version >> "%LOG%" 2>&1
"%DEST%\python.exe" --version
"%DEST%\python.exe" -m pip --version >> "%LOG%" 2>&1
"%DEST%\python.exe" -m pip --version

if exist "%REQ%" (
    call :log ""
    call :log "Installing genopatch packages from %REQ%"
    "%DEST%\python.exe" -m pip install --upgrade pip
    "%DEST%\python.exe" -m pip install -r "%REQ%"
    if errorlevel 1 call :log "WARNING: pip install reported an error. Python itself is still installed."
)

call :log ""
call :log "Done. You can run:"
call :log "  %DEST%\python.exe"
if exist "%ENGINE%" (
    call :log "Example:"
    call :log "  %DEST%\python.exe %ENGINE% --self-test"
)

:hold
echo.
echo -------------------------------------------
echo This window will stay open.
echo Full log saved to:
echo   %LOG%
echo -------------------------------------------
echo.
pause
exit /b 0

:log
echo %~1
echo %~1>> "%LOG%"
goto :eof
