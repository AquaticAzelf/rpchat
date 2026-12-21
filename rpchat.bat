@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist ".portable-target\release\rpchat-server.exe" (
  echo rpchat-server.exe not found. Build it first:
  echo   . .\scripts\env.ps1
  echo   cargo build --release --manifest-path app\Cargo.toml -p rpchat-server --features vulkan
  pause
  exit /b 1
)

rem Any llama.cpp-compatible GGUF works: pass one as the first argument,
rem or drop it in models\. No model is preferred - the app is model-agnostic.
set "MODEL=%~1"
if not defined MODEL if exist "models\model.gguf" set "MODEL=models\model.gguf"
if not defined MODEL (
  for %%F in (models\*.gguf) do if not defined MODEL set "MODEL=%%F"
)
if not defined MODEL (
  echo No GGUF model found. Pass one: rpchat.bat path\to\model.gguf
  echo or drop a .gguf into models\.
  pause
  exit /b 1
)

echo Using model: %MODEL%
start "rpchat server" /min ".portable-target\release\rpchat-server.exe" --model "%MODEL%" --port 8787 --ctx 12288 --gpu-layers 99 --data-dir app-data --flash-attn on --kv-type q8_0

rem Wait until the server answers (model load can take a while), then open.
set /a tries=0
:waitloop
powershell -NoProfile -Command "try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8787/api/health -TimeoutSec 2) | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
  set /a tries+=1
  if !tries! geq 60 (
    echo Server did not answer in time. Check the minimized window for errors.
    pause
    exit /b 1
  )
  timeout /t 2 /nobreak >nul
  goto waitloop
)
start "" "http://127.0.0.1:8787"
exit /b 0
