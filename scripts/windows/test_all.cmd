@echo off
cd /d "%~dp0..\.."
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
%PY% -m unittest -v
%PY% tools\compare_t6.py
pause
