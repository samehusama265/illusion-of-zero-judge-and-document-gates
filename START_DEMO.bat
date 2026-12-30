@echo off
title QuillBot demo - do not close this window
cd /d "%~dp0"
echo Starting Ollama...
start "" /min ollama serve
timeout /t 8 /nobreak >nul
echo Starting the demo. The page opens in about 12 seconds: http://localhost:8501
start "" /min cmd /c "timeout /t 12 /nobreak >nul & start http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run code\demo.py
pause
