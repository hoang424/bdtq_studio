@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY_EXE="
set "PY_ARGS="

if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    python --version >nul 2>&1
    if not errorlevel 1 (
        set "PY_EXE=python"
    ) else (
        py -3 --version >nul 2>&1
        if not errorlevel 1 (
            set "PY_EXE=py"
            set "PY_ARGS=-3"
        ) else if exist "%USERPROFILE%\anaconda3\python.exe" (
            set "PY_EXE=%USERPROFILE%\anaconda3\python.exe"
        ) else if exist "C:\ProgramData\anaconda3\python.exe" (
            set "PY_EXE=C:\ProgramData\anaconda3\python.exe"
        ) else if exist "C:\Anaconda3\python.exe" (
            set "PY_EXE=C:\Anaconda3\python.exe"
        ) else if exist "%USERPROFILE%\miniconda3\python.exe" (
            set "PY_EXE=%USERPROFILE%\miniconda3\python.exe"
        ) else if exist "C:\ProgramData\miniconda3\python.exe" (
            set "PY_EXE=C:\ProgramData\miniconda3\python.exe"
        )
    )
)

if "%PY_EXE%"=="" (
    echo [BDTQDL Studio] Khong tim thay Python 3 hoac Anaconda tren may.
    echo Vui long cai dat Python 3.10+ ^(nho tich "Add Python to PATH"^) hoac Anaconda roi chay lai.
    if not "%~1"=="--check-only" pause
    exit /b 1
)

"%PY_EXE%" %PY_ARGS% launch.py %*
set "EXIT_CODE=%errorlevel%"
if not "%~1"=="--check-only" pause
exit /b %EXIT_CODE%
