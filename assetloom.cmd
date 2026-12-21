@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\assetloom-win.ps1" %*
exit /b %ERRORLEVEL%
