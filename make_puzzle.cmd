@echo off
cd /d "%~dp0"
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
echo Usage example: make_puzzle.cmd 12 CAMERA PIXEL KERNEL FILTER EDGE --absent ZEBRAX
%PY% make_puzzle.py %*
pause
