@echo off
title Card Painter
cd /d "%~dp0"
set PY=
where py >nul 2>nul && set PY=py
if not defined PY where python >nul 2>nul && set PY=python
if not defined PY goto nopython
%PY% -c "import numpy, PIL" >nul 2>nul || %PY% -m pip install --user pillow numpy
%PY% card_painter.py --update
%PY% card_painter.py
if errorlevel 1 pause
exit /b
:nopython
echo Python was not found on this PC.
echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH", then run START.bat again.
pause
