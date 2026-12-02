@echo off
setlocal
set "ROOT=%~dp0"
set "VENV_PY=%ROOT%..\.venv\Scripts\python.exe"
if not exist "%VENV_PY%" set "VENV_PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERROR] Python 3.13 .venv not found. Run uv venv --python 3.13 first.
    pause
    exit /b 1
)
set "PYTHONPATH=%ROOT%"
"%VENV_PY%" -m photo_cull_film %*
