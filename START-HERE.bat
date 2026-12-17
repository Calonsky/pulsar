@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion

echo.
echo   ██████  ██    ██ ██      ███████  █████  ██████
echo   ██   ██ ██    ██ ██      ██      ██   ██ ██   ██
echo   ██████  ██    ██ ██      ███████ ███████ ██████
echo   ██      ██    ██ ██           ██ ██   ██ ██   ██
echo   ██       ██████  ███████ ███████ ██   ██ ██   ██
echo.
echo   Modelli AI enormi sul tuo PC normale.
echo.

set PULSAR_DIR=%~dp0
set PYTHON=

:: Cerca Python 3.10+
for %%P in (python3.12 python3.11 python3.10 python3 python) do (
    where %%P >nul 2>&1
    if !errorlevel! == 0 (
        for /f "tokens=*" %%V in ('%%P -c "import sys; print(sys.version_info[:2] >= (3,10))" 2^>nul') do (
            if "%%V"=="True" (
                set PYTHON=%%P
                goto :found_python
            )
        )
    )
)

:not_found
echo [ERRORE] Python 3.10+ non trovato.
echo.
echo Scarica Python da: https://www.python.org/downloads/
echo Assicurati di spuntare "Add Python to PATH" durante l'installazione.
echo.
pause
exit /b 1

:found_python
echo [OK] Python trovato: %PYTHON%

:: Installa dipendenze
echo [..] Verifico dipendenze...
%PYTHON% -c "import customtkinter, PIL, psutil, requests, tqdm" >nul 2>&1
if errorlevel 1 (
    echo [...] Installo dipendenze...
    %PYTHON% -m pip install -r "%PULSAR_DIR%requirements.txt" --quiet --user
    echo [OK] Dipendenze installate
) else (
    echo [OK] Dipendenze OK
)

echo.
echo [...] Avvio Pulsar GUI...
echo.

cd /d "%PULSAR_DIR%"
%PYTHON% -m launcher.main_gui %*

if errorlevel 1 (
    echo.
    echo [ERRORE] Pulsar si e' fermato con un errore.
    pause
)
