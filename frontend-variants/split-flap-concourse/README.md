# split-flap-concourse

rpchat UI variant - a departure-board concourse for a roleplay chat app.

**World:** A concourse departures board. Matte black flap cells sit on a
brushed-steel ground; condensed white sans type, amber row lamps. The board is
the material, not the layout: sidebar, banner, transcript and composer stay
standard web components in their usual places.

**Signature move:** Chat history is a departures board. Every time the board
refreshes (session list re-renders), each row's text cascades in per character -
a stepped flap reveal with a flutter, staggered row by row down the list. A
streaming reply lights an amber lamp on its speaker plate, pulsing while tokens
arrive.

## Palette tokens

| Token | Value | Job |
| --- | --- | --- |
| `--steel-850` | `#25292c` | brushed-steel ground |
| `--steel-900` | `#1e2123` | rail panel |
| `--flap-950` | `#0a0b0c` | matte black flap cells, inputs |
| `--flap-face` | gradient `#1a1c1e → #0a0b0d → #121416` | flap cell face with centre seam |
| `--white` | `#f1eee7` | board type |
| `--white-soft` | `#c7c3ba` | secondary type |
| `--white-muted` | `#9d998f` | meta type (≥4.5:1 on cells and rail) |
| `--amber` | `#f5a623` | row lamps, primary action, selection, live stats |
| `--amber-ink` | `#1a1204` | ink on amber buttons |
| `--red` | `#ef8a7e` | error line |
| `--green` | `#8fbf92` | server-health lamp |

Type: `--font-board` (Bahnschrift / DIN Alternate / Arial Narrow) for board
chrome, `--font-ui` for prose, `--font-mono` for stats and numbers.

## File map

- `index.html` - same structure and every element id as the base
  `app/frontend/index.html`; brand mark and empty-state scene redrawn as a
  split-flap board.
- `style.css` - the concourse world: steel ground, flap cells, amber lamps,
  cascade + lamp motion.
- `app.js` - verbatim copy of `app/frontend/app.js`. No ids changed, no logic
  changed; the cascade is CSS-driven on the board's re-render.
- `README.md` - this file.

## Checks

- `node --check app.js`
- id audit: every `getElementById` id in `app.js` exists in `index.html`
- no external network assets; icons are authored inline SVG, one stroke.
- static render checked via file:// (server calls fail offline and degrade
  quietly to starter roster and "model unavailable", as expected).
