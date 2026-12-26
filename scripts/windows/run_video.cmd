@echo off
cd /d "%~dp0..\.."
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
if "%~1"=="" (echo Drag a video file onto this script, or: run_video.cmd video.mp4 & pause & exit /b 1)
%PY% -u -m ar_wordsearch --source "%~1" --words words.txt
if errorlevel 1 pause
