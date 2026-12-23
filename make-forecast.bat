@echo off
rem Builds a fresh soaring forecast on this PC. About 8 minutes: the free data feed only allows a slow download
cd /d "%~dp0"
"%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m soaring_engine.local_forecast
pause
