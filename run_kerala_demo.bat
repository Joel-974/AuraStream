@echo off
title AuraStream Kerala Geospatial Demo
echo ========================================================================
echo   AURASTREAM — KERALA DISASTER COMMAND & GEOSPATIAL ROUTING DEMO
echo ========================================================================
set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
cd /d "%REPO_DIR%"

if exist "%REPO_DIR%\.pkgs" (
    set "PYTHONPATH=%REPO_DIR%\.pkgs;%REPO_DIR%"
) else (
    set "PYTHONPATH=%REPO_DIR%"
)
if "%HF_HOME%"=="" set "HF_HOME=d:\hf_cache"
if "%OLLAMA_MODELS%"=="" set "OLLAMA_MODELS=D:\ollama_models"

echo [1/4] Starting FastAPI Command & Ingestion API on http://localhost:8000...
start "AuraStream API & Dashboard" cmd /k "cd /d "%REPO_DIR%" && set PYTHONPATH=%PYTHONPATH% && python -m uvicorn ingestion.api.main:app --host 0.0.0.0 --port 8000"

timeout /t 3 /nobreak >nul

echo [2/4] Starting Intelligence Worker...
start "AuraStream Intelligence Worker" cmd /k "cd /d "%REPO_DIR%" && set PYTHONPATH=%PYTHONPATH% && set HF_HOME=%HF_HOME% && python -m ingestion.worker.main"

timeout /t 2 /nobreak >nul

echo [3/4] Starting Geospatial Routing Worker...
start "AuraStream Geospatial Worker" cmd /k "cd /d "%REPO_DIR%" && set PYTHONPATH=%PYTHONPATH% && python -m geospatial.worker"

timeout /t 3 /nobreak >nul

echo [4/4] Running database migration, seeding Kerala resources, and streaming demo...
echo       Dashboard URL: http://localhost:8000/dashboard
echo.
python -m scripts.demo_kerala --delay 2.0 --api http://127.0.0.1:8000

echo.
echo ========================================================================
echo   DEMO STREAM COMPLETE — Open http://localhost:8000/dashboard
echo ========================================================================
pause
