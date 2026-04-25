@echo off
echo Starting Credit AI Telegram Bot...
cd /d %~dp0
if not exist .venv (
    python -m venv .venv
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if "%TELEGRAM_BOT_TOKEN%"=="" (
    echo.
    echo ERROR: TELEGRAM_BOT_TOKEN is not set.
    echo Example:
    echo set TELEGRAM_BOT_TOKEN=123456:ABCDEF
    echo run_bot.bat
    echo.
    pause
    exit /b 1
)
python backend\bot.py
pause
