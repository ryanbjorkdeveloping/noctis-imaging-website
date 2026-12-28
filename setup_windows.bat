@echo off
rem Windows setup.   setup_windows.bat [--cpu] [--minimal]
cd /d "%~dp0"
py -3.11 --version >nul 2>&1
if errorlevel 1 (
  echo Python 3.11 is required. Install it with:
  echo   winget install Python.Python.3.11
  echo then open a new terminal and run this again.
  exit /b 1
)
py -3.11 setup_env.py %*
exit /b %errorlevel%
