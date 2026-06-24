@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
echo Starting Talk2Mind...
streamlit run app\streamlit_app.py
pause
