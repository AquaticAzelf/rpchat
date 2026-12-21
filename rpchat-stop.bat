@echo off
taskkill /IM rpchat-server.exe /F >nul 2>&1
if errorlevel 1 (
  echo rpchat was not running.
) else (
  echo rpchat stopped.
)
timeout /t 2 >nul
