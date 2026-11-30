@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "TOKENIZERS_PARALLELISM=false"
python -m scripts.scientific_queue %*
exit /b %ERRORLEVEL%
