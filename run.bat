@echo off
echo Starting Credit AI Flask app...
cd /d %~dp0
python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python backend\app.py
pause
