@echo off
cd /d "%~dp0"
start "" cmd /c "python -m streamlit run app.py --server.port=8501 --server.headless=true --browser.gatherUsageStats=false"
timeout /t 5 /nobreak >nul
start "" http://localhost:8501
