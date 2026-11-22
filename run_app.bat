@echo off
REM Double-click to open the BESS dashboard in your browser. Close this window to stop it.
cd /d "%~dp04_batterie_trading"
python -m streamlit run app.py
pause
