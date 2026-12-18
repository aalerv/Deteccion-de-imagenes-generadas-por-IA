@echo off
REM Arranca la API en http://127.0.0.1:8000 (documentacion en /docs).
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m uvicorn api:app --host 127.0.0.1 --port 8000
