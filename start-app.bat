@echo off
cd /d "%~dp0"
echo Starting Cambridge Soaring Forecast...
start http://127.0.0.1:5180
npm run dev -- --host 127.0.0.1 --port 5180 --strictPort
pause
