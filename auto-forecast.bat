@echo off
rem Run by Windows Task Scheduler every morning ("Soaring forecast"). Output goes to forecast_log.txt
cd /d "%~dp0"
echo ==== %date% %time% >> forecast_log.txt
"%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m soaring_engine.local_forecast >> forecast_log.txt 2>&1
if errorlevel 1 exit /b 1
"%LOCALAPPDATA%\Programs\Python\Python312\python.exe" scripts\publish_site.py >> forecast_log.txt 2>&1
exit /b %errorlevel%
