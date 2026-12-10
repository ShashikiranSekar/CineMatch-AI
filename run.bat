@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=python"
if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" -c "import pandas, streamlit, sklearn, plotly" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_EXE=venv\Scripts\python.exe"
    )
)

echo Launching CineMatch AI using %PYTHON_EXE%...
"%PYTHON_EXE%" -m streamlit run app/main.py
endlocal
