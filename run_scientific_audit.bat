@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "TOKENIZERS_PARALLELISM=false"
if "%~1"=="" (
    python -m scripts.scientific_queue paper
) else (
    python -m scripts.scientific_queue %*
)
exit /b %ERRORLEVEL%
