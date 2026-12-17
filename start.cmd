@echo off
setlocal
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"

set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
  echo [1/3] Creating Python virtual environment...
  where py >nul 2>nul
  if errorlevel 1 (
    python -m venv .venv || goto :fail
  ) else (
    py -3.12 -m venv .venv 2>nul || py -3 -m venv .venv || python -m venv .venv || goto :fail
  )
)

"%VENV_PY%" -c "import fastapi, uvicorn, langchain, langchain_ollama, langchain_experimental, pydantic_settings, pypdf, sqlalchemy" >nul 2>nul
if errorlevel 1 (
  echo [2/3] Installing dependencies...
  if exist ".env" (
    "%VENV_PY%" -m pip install --disable-pip-version-check -r requirements-full.txt || goto :fail
  ) else (
    "%VENV_PY%" -m pip install --disable-pip-version-check -r requirements.txt || goto :fail
  )
)

if exist ".env" (
  "%VENV_PY%" -c "import pymilvus, pymysql" >nul 2>nul
  if errorlevel 1 (
    echo [2b/3] Installing Milvus / MySQL dependencies...
    "%VENV_PY%" -m pip install --disable-pip-version-check -r requirements-full.txt || goto :fail
  )
)

echo [3/3] Starting service...
"%VENV_PY%" -B launch.py
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
echo Startup failed. Check Python 3.11/3.12, network and README.
pause
exit /b 1
