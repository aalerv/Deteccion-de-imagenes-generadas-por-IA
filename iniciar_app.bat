@echo off
setlocal
REM Arranca la app de Streamlit del detector y la abre en el navegador.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] No se encuentra el entorno virtual en "%~dp0.venv".
    echo Crealo con:  python -m venv .venv  y  .venv\Scripts\pip install -r requirements.txt
    goto :fallo
)
if not exist "modelos\detector.pt" (
    echo [ERROR] Falta el modelo "modelos\detector.pt".
    echo Entrenalo con:  .venv\Scripts\python scripts\entrenar_app.py
    goto :fallo
)
echo Arrancando la app en http://localhost:8501 . Cierra esta ventana para pararla.
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless false --browser.gatherUsageStats false
if errorlevel 1 goto :fallo
exit /b 0

:fallo
echo.
pause
exit /b 1
