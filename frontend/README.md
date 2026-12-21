# rpchat frontend

Vanilla HTML/CSS/JS with no build step and no network assets. `rpchat-server`
serves this directory and owns the API (see `app/rpchat-server/src/main.rs`).

## World

Metro map typography: flat colour tiles on near-black, giant light lowercase
headlines cropped at their edges, one accent that owns every live state, and no
decorative chrome. The world lends type, palette, density and a single signature
move. The layout stays a familiar chat product: sidebar, banner, transcript,
composer, tabbed settings.

Mode: **operate**. Read as a working roleplay chat first, a metro sign second.

## Signature move

**Navigation as tiles.** Every save slot and character in the rail is a flat
tile, and the open chat floods its tile with the accent. The same accent owns
every live state: the streaming reply border and caret, primary actions, focus
rings, the context meter, the last-reply rate and the selected settings tab.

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
| `--text-3` | `#94918a` | muted type |
| `--accent` | `#ff5a1f` | the one accent: every live state (8 themes in Display) |
| `--accent-ink` | `#160a04` | type on the accent tile |

Accent themes in Display -> Theme: orange (default), cyan, lime, magenta,
violet, blue, teal, gold. Each swaps the accent family only; ground and surfaces
stay put.

Semantic colours (`--ok`, `--err`) appear only where they carry meaning: the
health dot, the error line, destructive actions.

Type: Bahnschrift (DIN transit lettering) for display, Segoe UI for the
interface, system mono for data and stats. System fonts only.

## Features

- Save-slot tiles for chats, with load and delete (confirmed).
- Character roster with create, save and delete.
- Streaming replies with a stop button and per-reply stats.
- Regenerate, continue, and edit-and-truncate actions on messages.
- Sampler controls, named presets, and advanced knobs for repeat penalty, DRY,
  stop sequences and seed.
- World info per character, including .txt lorebook import.
- "You" profile (name, pronouns, description), with `{{user}}` and `{{char}}`
  templates in character fields.
- Writing-style presets and reply length.
- Reminder and avatar URL per character.
- Generate / Improve helper that drafts a character with the local model.
- Export chat as JSON or TXT. Import character cards (chara_card_v2 included)
  and chats (TavernAI jsonl included).
- Display options: density, font size, chat font, line height, reply stats,
  reduce motion, auto-scroll and eight accent themes.
- Context meter, keyboard shortcuts, a Data tab for cleanup, and a topbar
  shutdown button.

## Model

The server loads one GGUF at launch:

```
cargo run --release --manifest-path app\Cargo.toml -p rpchat-server -- --model models\nyx-rp-small-4b-q4_k_m.gguf
```

`--model` is how a model gets picked. The UI reads the loaded file from
`/api/health` and shows its name in the rail and in Settings -> Display. Nothing
in the page switches models.

## Run

From the repo root:

```
cargo run --release --manifest-path app\Cargo.toml -p rpchat-server -- --model models\nyx-rp-small-4b-q4_k_m.gguf --frontend app\frontend
```

Then open `http://127.0.0.1:8787/`. The server also finds this frontend on its
own when run from the repo, so `--frontend` is only needed when it lives
elsewhere. Opening `index.html` directly works for static inspection; data calls
fail quietly offline.

The port defaults to 8787 and data goes to `./app-data` unless `--data-dir`
says otherwise.

## Sampler extras and display options

- Sampler -> Advanced -> Stop sequences: comma separated literal strings,
  sent as `sampler.stop_seqs` with every chat, regenerate and continue request.
- Sampler -> Advanced -> Seed: 0 leaves the field out so the server picks a
  seed; any other value is sent as `sampler.seed`.
- Both stick in localStorage (`rpchat.sampler.v1`) along with the rest of the
  sampler.
- Display -> Model: read-only file name of the loaded GGUF, full path on hover.
- Display -> Theme: eight accent hues, persisted in `rpchat.display.v1`.
- Display also holds chat font (sans/serif/mono), line height, show reply
  stats, reduce motion, density, font size and auto-scroll.
- Character tab: Generate and Improve draft a character with the local model
  through POST /api/generate. Improve needs a direction in the Steer field.

## File map

- `index.html` - the app shell and tabbed settings modal (Sampler, Character,
  You, World info, Display, Presets, Data).
- `style.css` - the whole design system: tokens, tiles, cropped headlines,
  message panels, composer, settings modal, density and compact layouts,
  accent themes.
- `app.js` - the app logic: API client, SSE streaming, session and character
  management, settings wiring.
- `README.md` - this file.
