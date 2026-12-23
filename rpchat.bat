@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

rem Prefer an exe shipped next to this script (release zip), then local builds.
set "EXE="
if exist "rpchat-server.exe" set "EXE=rpchat-server.exe"
if not defined EXE if exist "target\release\rpchat-server.exe" set "EXE=target\release\rpchat-server.exe"
if not defined EXE if exist ".portable-target\release\rpchat-server.exe" set "EXE=.portable-target\release\rpchat-server.exe"
if not defined EXE (
  echo rpchat-server.exe not found next to this script.
  echo Grab a release from https://github.com/AquaticAzelf/rpchat/releases
  echo or build it: cargo build --release -p rpchat-server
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
  echo or drop a .gguf into models\. Models live on Hugging Face,
  echo for example a roleplay tune of Qwen or Llama.
  pause
  exit /b 1
)

echo Using model: %MODEL%
rem GPU acceleration: the tuned config (--gpu-layers 99 --flash-attn on) only
rem applies to a Vulkan build; detect it by the backend's symbols in the exe.
rem A CPU-only build ignores --gpu-layers and is faster without flash-attn,
rem so it keeps the plain defaults.
set "GPU_ARGS="
findstr /m /c:"ggml_vulkan" "%EXE%" >nul 2>&1 && set "GPU_ARGS=--gpu-layers 99 --flash-attn on"
start "rpchat server" /min %EXE% --model "%MODEL%" --port 8787 --ctx 12288 %GPU_ARGS% --data-dir app-data

rem Wait until the server answers (model load can take a while), then open.
set /a tries=0
:waitloop
powershell -NoProfile -Command "try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8787/api/health -TimeoutSec 2) | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
  set /a tries+=1
  if !tries! geq 90 (
    echo Server did not answer in time. Check the minimized window for errors.
    pause
    exit /b 1
  )
  timeout /t 2 /nobreak >nul
  goto waitloop
)
start "" "http://127.0.0.1:8787"
exit /b 0
