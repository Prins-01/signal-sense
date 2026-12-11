@echo off
rem Double-click to start the SIGNAL-SENSE dashboard on Windows (needs Python 3.12 from python.org).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
pause
