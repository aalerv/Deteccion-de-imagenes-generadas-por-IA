@echo off
setlocal
REM Arranca la API del detector y abre la documentacion interactiva en el navegador.
REM Se puede lanzar con doble clic desde el Explorador.
cd /d "%~dp0"
if not defined PUERTO set "PUERTO=8000"
set "URL=http://127.0.0.1:%PUERTO%"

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

REM Si la API ya esta abierta (otra ventana), solo se abre el navegador.
curl.exe -s -o nul -m 3 "%URL%/salud"
if not errorlevel 1 (
    echo La API ya esta en marcha en %URL%. Abriendo %URL%/docs ...
    start "" "%URL%/docs"
    ping -n 4 127.0.0.1 >nul
    exit /b 0
)

echo Arrancando la API en %URL%  (documentacion: %URL%/docs)
echo La primera vez tarda un poco en cargar el modelo. Cierra esta ventana para pararla.
echo.
REM Abre el navegador cuando la API responda (en segundo plano).
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 180;$i++){try{Invoke-WebRequest '%URL%/salud' -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process '%URL%/docs'; break}catch{Start-Sleep 1}}"

".venv\Scripts\python.exe" -m uvicorn api:app --host 127.0.0.1 --port %PUERTO%
if errorlevel 1 (
    echo.
    echo [ERROR] La API se ha detenido con un error. Si el puerto %PUERTO% esta ocupado por otro programa,
    echo cierralo o arranca con otro puerto: set PUERTO=8001 y vuelve a lanzar este archivo.
    goto :fallo
)
exit /b 0

:fallo
echo.
pause
exit /b 1
