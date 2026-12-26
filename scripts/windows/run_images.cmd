@echo off
cd /d "%~dp0..\.."
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
if "%~1"=="" (echo Drag an image folder or an image onto this script. & pause & exit /b 1)
echo Space = next image. Add --delay 1500 to advance automatically.
%PY% -u -m ar_wordsearch --source "%~1" --words words.txt
if errorlevel 1 pause
