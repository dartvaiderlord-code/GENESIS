@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
    python laboratory.py
) else (
    py -3 laboratory.py
)
if errorlevel 1 pause
