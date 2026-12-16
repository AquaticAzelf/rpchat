# rpchat - metro typographic tiles

A self-contained rpchat frontend variant. Same app, same features, same
endpoints - a different visual world.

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
| `--ground` | `#0b0b0d` | page ground, near-black |
| `--tile` | `#16161a` | flat tile surface |
| `--tile-2` | `#1d1d22` | hover / raised tile |
| `--line` | `#2a2a30` | hairline rules |
| `--paper` | `#f1eee6` | inverse sign panel (user messages, banner bullet) |
| `--ink` | `#0b0b0d` | type on paper and accent |
| `--text` | `#f1eee6` | primary type |
| `--text-2` | `#b8b5ad` | secondary type |
| `--text-3` | `#8c8982` | muted type, still >=4.5:1 on ground |
| `--accent` | `#ff5a1f` | the one accent: every live state |
| `--accent-ink` | `#160a04` | type on the accent tile |

Semantic colours (`--ok`, `--warn`, `--err`) appear only where they carry
meaning (health dot, error line), never as decoration.

Type: Bahnschrift (DIN transit lettering) for display, Segoe UI for the
interface, system mono for data. System fonts only - no network assets.

## File map

- `index.html` - the app shell and tabbed settings modal, ids unchanged from
  `app/frontend/index.html`; only the app mark and the empty-state diagram are
  redrawn as transit-line SVG.
- `style.css` - the whole metro design system: tokens, tiles, cropped
  headlines, message panels, composer, settings modal, density and compact
  layouts.
- `app.js` - identical to `app/frontend/app.js`; no id or behaviour changes.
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
