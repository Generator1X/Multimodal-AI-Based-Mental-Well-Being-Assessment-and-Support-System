# Talk2Mind — One-click launcher
Set-Location $PSScriptRoot
& ".\venv\Scripts\Activate.ps1"
Write-Host "Starting Talk2Mind at http://localhost:8501"
streamlit run app\streamlit_app.py
