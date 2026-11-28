@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY_CMD="
python --version >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=python"
) else (
    py -3 --version >nul 2>&1
    if not errorlevel 1 (
        set "PY_CMD=py -3"
    )
)

if not exist ".venv\Scripts\python.exe" (
    if "%PY_CMD%"=="" (
        echo [BDTQDL Studio] Khong tim thay Python 3 trong PATH.
        echo Vui long cai dat Python 3.10+ ^(nho tich "Add Python to PATH"^) roi chay lai.
        pause
        exit /b 1
    )
    echo [BDTQDL Studio] Dang khoi tao moi truong ao Python...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [BDTQDL Studio] Loi khi tao moi truong ao .venv.
        pause
        exit /b 1
    )
)

.venv\Scripts\python.exe -c "import fastapi, uvicorn, pandas, numpy, openpyxl, plotly, matplotlib, seaborn, sklearn, scipy, umap" >nul 2>&1
if errorlevel 1 (
    echo [BDTQDL Studio] Dang cai dat cac thu vien trong requirements.txt...
    .venv\Scripts\python.exe -m pip install --upgrade pip >nul 2>&1
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [BDTQDL Studio] Loi khi cai dat thu vien. Hay kiem tra mang hoac phien ban Python.
        pause
        exit /b 1
    )
)

echo [BDTQDL Studio] Dang mo trinh duyet tai http://127.0.0.1:8000 ...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
