@echo off
cd /d "%~dp0..\.."
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
echo Starting Word Search on camera 0 (add --mirror if the image is flipped)...
%PY% -u -m ar_wordsearch --source 0 --words words.txt %*
if errorlevel 1 pause
