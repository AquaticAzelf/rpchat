# pulp-paperback-press

1950s mass-market paperback: aged cream stock, black ink, one spot colour (vermilion), pulp display caps over an oldstyle serif body, tight column density, worn-edge feel.

## Signature move

**The edition block.** Every reply's stats are reprinted as a spot-colour price circle (tok/s) beside a colophon slug (`Edition · tokens · cached · fed · seconds`), the way a paperback reprints its printing history on the copyright page.

**Chats as a contents page.** The session list is set as a table of contents: numbered entries, titles in display serif, line counts and times as page references, entries separated by dotted rules, the open chat stamped solid vermilion.

## Palette tokens

| Token | Value | Job |
| --- | --- | --- |
| `--paper` | `#f2e8d0` | aged cream stock, page ground |
| `--paper-2` | `#eadfc2` | rail, user-note blocks, composer |
| `--paper-3` | `#e3d5b4` | hover fills, keycaps |
| `--ink` | `#1f1b14` | black ink: body, rules, display |
| `--ink-muted` | `#5f553f` | secondary text (6.0:1 on paper) |
| `--spot` | `#b8341c` | the one spot colour: primary action, selection, edition block, focus |
| `--spot-deep` | `#9c2a12` | the same ink, heavier impression for small text |
| `--rule` / `--rule-strong` | `rgba(31,27,20,.22)` / `.45` | hairlines, double rules |

Type roles: Georgia display caps (titles, mastheads, speaker plates), Palatino Linotype oldstyle body, Courier New for stats and numerals.

## File map

- `index.html` - the app shell, markup copied from `app/frontend/index.html` with the copy and vermilion accents retuned to this world; every element id kept.
- `style.css` - the paperback-press stylesheet; layout, navigation and controls stay standard web components.
- `app.js` - the upstream `app/frontend/app.js`, unchanged. No ids were renamed.
- `README.md` - this file.

## Checks

- `node --check app.js`
- scripted id audit: all 50 ids referenced by app.js exist in index.html (71 ids total, no duplicates)
- no external network assets; fonts are system stacks; icons are the authored SVGs already in the app
- verified via Playwright at 1440x900 and 860x800: desktop, narrow, settings modal, chat, streaming/error/shortcut states
