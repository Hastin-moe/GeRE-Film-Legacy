@echo off
setlocal
set "ROOT=%~dp0"
set "VENV_PY=%ROOT%..\.venv\Scripts\python.exe"
if not exist "%VENV_PY%" set "VENV_PY=%ROOT%.venv\Scripts\python.exe"
set "PYTHONPATH=%ROOT%"
"%VENV_PY%" -m photo_cull_film --selftest
if errorlevel 1 (
    echo [FAIL] Selftest failed.
    pause
    exit /b 1
)
echo [OK] Selftest passed.
pause
