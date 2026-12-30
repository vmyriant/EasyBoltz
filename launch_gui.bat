@echo off
title EasyBoltz
python "%~dp0main.py" %*
if errorlevel 1 (
    echo.
    echo Application exited with an error. Press any key to close.
    pause >nul
)
