# boarding-pass-gate-board

Travel ephemera for rpchat: airport gate boards and segmented boarding passes.

## World

High-contrast neutral panels: a near-black gate-board rail against warm travel-document
paper, ink hairlines, perforated dividers, and tabular figures everywhere a number
appears. One alert colour (signal vermilion) is reserved for changes and errors -
nothing else on the screen spends it.

Type does the world's talking: a condensed signage sans (Bahnschrift stack) for names,
labels and board rows; the platform body sans for prose; a mono for codes, times and
figures. Layout, navigation and controls stay standard web components: sidebar, buttons,
inputs, sliders, tabs, selects and a native dialog.

## Signature move

1. **Save slots as a live gate board.** Sessions are re-sorted by recency on every render.
   When a row's message count or timestamp changes, the row is re-flagged in the alert
   colour - it flashes once and then holds a `changed` flag and alert edge until that
   chat is opened or deleted.
2. **The open chat as a segmented boarding pass.** The header is one perforated strip
   with notched edges: passenger (character name and setting), context meter, last-reply
   rate, a barcode stub and the settings control.

## Palette tokens

| Token | Value | Job |
| --- | --- | --- |
| `--paper` | `#f1eee6` | warm document ground |
| `--paper-deep` | `#e7e2d6` | user-message counterfoil |
| `--panel` | `#faf8f2` | composer, settings sheet |
| `--ink` | `#16181c` | text, borders, primary actions |
| `--ink-soft` | `#33373e` | secondary text |
| `--muted` | `#5b5f67` | labels and meta (5.5:1 on paper) |
| `--line` / `--line-mid` / `--line-strong` | ink at 16 / 26 / 40% | hairlines, perforations |
| `--board` | `#101215` | gate-board rail |
| `--board-panel` | `#191c20` | board rows |
| `--board-hover` | `#23272c` | row hover |
| `--board-text` | `#f1eee6` | board text |
| `--board-muted` | `#a3a099` | board meta (7.2:1 on board) |
| `--alert` | `#b32d17` | changes and errors on paper |
| `--alert-bright` | `#ff5a36` | changes on the dark board |
| `--ok-bright` | `#57a879` | health lamp (semantic state) |

Fonts: `--font-sign` (Bahnschrift / Arial Narrow / Segoe UI), `--font-body`
(Segoe UI / system-ui), `--font-data` (Cascadia Mono / Consolas).

## File map

- `index.html` - shell, gate-board rail, boarding-pass header, transcript, composer,
  settings dialog. Same element ids as the base app.
- `style.css` - the full travel-ephemera system: tokens, rail, pass, transcript,
  composer, settings sheet, compact density, responsive stack.
- `app.js` - base app with three small additive changes, all in the sessions code:
  1. `renderSessions()` sorts `sessionsCache` by `updated_ms` (gate-board rerank),
  2. it snapshots row signatures and marks changed rows `gate-changed` / `gate-fresh`,
     holding the alert flag in `gateChanged`,
  3. `loadSession()` clears a chat's flag once it is opened.
  No element ids, endpoints or features were changed.
- `README.md` - this file.

## States

Hover, focus, disabled, streaming (static caret), empty transcript with opener chips,
empty save-slot list, error line in the alert colour, and changed gate rows are all
styled. Verified with `node --check`, an id audit against `index.html`, and a DOM
geometry/contrast pass in the browser at 1440, 1100, 900 and 760 px.
