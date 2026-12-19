# rpchat frontend

Vanilla HTML/CSS/JS, no build step, no external network assets. Served by
`rpchat-server` (see `app/rpchat-server/src/main.rs` for the API).

## World

**Metro map typography.** Flat colour tiles on near-black, giant light
lowercase headlines cropped at their edges, one accent colour owning every
live state, zero chrome. The world lends only type, palette, density and one
signature move; the layout stays a standard chat product - sidebar, banner,
transcript, composer, tabbed settings modal.

Mode: **operate**. Read as a working roleplay chat first, a metro sign second.

## Signature move

**Navigation as tiles, and the active chat floods its tile with the accent.**
Every save slot and character in the rail is a flat tile; the open chat turns
fully accent (with ink type) and stays that way. The same accent owns every
live state: streaming reply border and caret, primary actions, focus rings,
context meter, last-reply rate, selected settings tab.

## Palette tokens

| Token | Value | Role |
| --- | --- | --- |
| `--ground` | `#131316` | page ground |
| `--tile` | `#1f2025` | flat tile surface |
| `--tile-2` | `#26272d` | hover / raised tile |
| `--line` | `#34353c` | hairline rules |
| `--paper` | `#f1eee6` | inverse sign panel (user messages) |
| `--ink` | `#0b0b0d` | type on paper and accent |
| `--text` | `#f1eee6` | primary type |
| `--text-2` | `#b8b5ad` | secondary type |
| `--text-3` | `#8c8982` | muted type |
| `--accent` | `#ff5a1f` | the one accent: every live state (8 themes in Display tab) |
| `--accent-ink` | `#160a04` | type on the accent tile |

Accent themes (Display -> Theme): orange (default), cyan, lime, magenta,
violet, blue, teal, gold - each swaps `--accent*` only.

Semantic colours (`--ok`, `--warn`, `--err`) appear only where they carry
meaning (health dot, error line), never as decoration.

Type: Bahnschrift (DIN transit lettering) for display, Segoe UI for the
interface, system mono for data. System fonts only - no network assets.

## Features

Chats as save-slot tiles (load/delete), character roster CRUD, first-message
greeting, streaming replies with per-reply stats, regenerate / continue /
edit-and-truncate actions, sampler controls + presets + advanced knobs
(repeat penalty, DRY), world-info entries per character (with .txt import),
"You" profile (name/pronouns/description injected into new chats,
`{{user}}`/`{{char}}` templates), writing-style presets, reply length,
reminder + avatar per character, character Generate/Improve helper, export
chat JSON/TXT, import character (incl. chara_card_v2) and chat (incl.
TavernAI jsonl), density / font size / chat font / line height / stats /
reduce-motion / auto-scroll toggles, context meter, keyboard shortcuts, Data
management tab, and a topbar shutdown button.

## File map

- `index.html` - the app shell and tabbed settings modal (Sampler, Character,
  You, World info, Display, Presets, Data).
- `style.css` - the whole design system: tokens, tiles, cropped headlines,
  message panels, composer, settings modal, density and compact layouts,
  accent themes.
- `app.js` - the app logic: API client, SSE streaming, session/character
  management, settings wiring.
- `README.md` - this file.

## Run

Serve this directory as the frontend, for example:

```
cargo run --release -p rpchat-server -- --model app/test-models/<model>.gguf --frontend app/frontend-variants/metro-typographic-tiles
```

Then open `http://127.0.0.1:8787/`. Opening `index.html` directly works for
static inspection; server data calls will fail quietly offline.

## Themes and display options (2026-12-16)

- Display -> Theme: 8 accent hues (orange default, cyan, lime, magenta,
  violet, blue, teal, gold). Swaps the one accent across the UI; persists
  in localStorage (`rpchat.display.v1`).
- Display: chat font (sans/serif/mono), line height, show reply stats,
  reduce motion, density, font size, auto-scroll - all persisted.
- Sampler -> Advanced: repeat penalty, repeat last n, DRY multiplier and
  DRY base (forwarded to the server's sampler fields).
- Character tab: Generate / Improve buttons draft a character with the
  local model via POST /api/generate.
