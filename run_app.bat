@echo off
REM Double-click to open the BESS dashboard in your browser. Close this window to stop it.
cd /d "%~dp04_battery_trading"
where uv >nul 2>nul
if %errorlevel%==0 (
    uv run --project "%~dp0." python -m streamlit run app.py
) else (
    python -m streamlit run app.py
)
pause
