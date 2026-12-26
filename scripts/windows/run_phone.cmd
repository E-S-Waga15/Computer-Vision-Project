@echo off
setlocal
cd /d "%~dp0..\.."
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
echo Phone-as-webcam: connect it first (DroidCam / Iriun / Camo).
echo Type the camera number (use scripts\windows\list_cameras.cmd to see them).
set /p IDX="Camera index [1]: "
if "%IDX%"=="" set IDX=1
%PY% -u -m ar_wordsearch --source %IDX% --words words.txt %*
if errorlevel 1 pause
