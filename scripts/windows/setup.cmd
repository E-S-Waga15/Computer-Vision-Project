@echo off
cd /d "%~dp0..\.."
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
echo Installing requirements...
%PY% -m pip install -r requirements.txt
echo.
echo Running unit tests...
%PY% -m unittest -v
echo.
echo If every test says ok you are ready. Next: scripts\windows\run_camera.cmd or scripts\windows\run_video.cmd
pause
