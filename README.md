# rpchat

A fast, local-first roleplay chat app in Rust. Bring your own GGUF model (any llama.cpp-compatible file) and chat with characters in your browser.

No accounts, no cloud, no telemetry. One small server binary, one static web UI, your model on your machine.

## Features

- **Streaming chat** with per-reply stats (tokens, tok/s, cached context)
- **Characters** - create, edit, save, delete; starter roster included
- **Chats** - persistent sessions with load/delete/import; survives restarts
- **Message actions** - regenerate, continue, edit-and-truncate
- **Sampler controls** - temperature, top-p, min-p, max tokens, repeat penalty, DRY; named presets
- **World info** - per-character lorebook entries injected on keyword match (`.txt` import supported)
- **You profile** - name, pronouns, in-story description sent with each chat; `{{user}}` / `{{char}}` templates
- **Writing styles** - roleplay, literary, cinematic, terse, lewd registers
- **Character helper** - let the local model draft or improve a character (Generate / Improve with a steer field)
- **Export / import** - chat JSON/TXT; character cards (incl. `chara_card_v2`); TavernAI `.jsonl` chats
- **Themes and display options** - 8 accent colors, density, font, line height, motion, auto-scroll

## Requirements

- Windows (the launcher scripts are .bat; the server itself is cross-platform)
- A GGUF model file (e.g. from Hugging Face)
- To build: Rust + a C++ toolchain (llama.cpp is compiled as a dependency), or grab a release binary if one is published

## Quick start

### From a release (no build)

1. Download `rpchat-windows.zip` from the [latest release](https://github.com/AquaticAzelf/rpchat/releases) and unzip it anywhere.
2. Put a GGUF model in `models\` (any llama.cpp-compatible file, e.g. from Hugging Face).
3. Double-click `rpchat.bat` - it finds the model, starts the server and opens the browser.

### From source

1. Build:

   ```
   cargo build --release -p rpchat-server
   ```

   (For a GPU build add `--features vulkan` on a machine with the Vulkan SDK.)

2. Run:

   ```
   target\release\rpchat-server.exe --model path\to\your.gguf
   ```

   or use `rpchat.bat path\to\your.gguf` which also opens the browser.

3. Open http://127.0.0.1:8787

## Server options

```
--model PATH      (required)
--port N          8787
--host ADDR       127.0.0.1 (loopback only unless --allow-remote)
--ctx N           16384
--threads N       0 = auto (physical cores - 1)
--gpu-layers N    0 (CPU); needs a --features vulkan build for offload
--batch N --ubatch N --flash-attn auto|on|off --kv-type f16|q8_0|f32
--offload-kqv true|false --mlock true|false
--frontend DIR    static UI directory
--data-dir DIR    ./app-data (sessions, characters, KV states)
```

## Layout

- `rpchat-core` - llama.cpp binding wrapper: streaming generation, incremental prefix-verified sessions, KV persistence, samplers, exact n-gram speculative decoding
- `rpchat-server` - axum HTTP API + SSE + static UI
- `frontend/` - vanilla HTML/CSS/JS (no build step)
- `frontend-variants/` - alternative visual worlds of the same app (design showcase)

## License

The app code is released under the MIT license (see `LICENSE`). llama.cpp (via `llama-cpp-2`) keeps its own MIT license. Model files you load are governed by their own licenses.
