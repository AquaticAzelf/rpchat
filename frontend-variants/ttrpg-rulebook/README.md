# ttrpg-rulebook

Fantasy rulebook spread: rpchat as a working product bound like a hand-set
rulebook - parchment stock, iron-gall ink, rubricated red, chapter numerals on
rules, marginalia notes, and a two-column opening spread.

## Signature move

- **Characters as stat-block cards.** The roster renders each character as a
  stat block: name as the block title in small caps, setting as a labelled
  attribute, initials in a wax-seal medallion, framed by a double rule. The
  Character tab continues the sheet with name / persona / setting / first
  message laid out as attribute rows.
- **Dice-glyph stat footer.** Reply stats are set on a ruled line in oldstyle
  small-cap figures, led by a drawn d20 glyph (an inline SVG, not an emoji).

## Palette tokens

| Token | Value | Use |
| --- | --- | --- |
| `--parchment-hi` | `#f7efdd` | composer, settings sheet, roster cards |
| `--parchment` | `#f1e7d0` | page ground, inputs |
| `--parchment-lo` | `#e7dabe` | left rail (verso page), read-aloud boxes |
| `--parchment-deep` | `#ddccab` | scrollbar thumbs, pressed tints |
| `--ink` | `#2b2116` | body text |
| `--ink-soft` | `#4e4030` | secondary text |
| `--ink-muted` | `#66563f` | captions, marginalia |
| `--rule` | `#8a3223` | rubricated red: rules, numerals, primary action |
| `--rule-deep` | `#5c1d14` | speaker names, hover, rate figures |
| `--rule-soft` | `rgba(92, 29, 20, 0.35)` | stat-foot rules |
| `--gold` | `#8d6f3a` | reserved ornament tone |
| `--green` | `#3d6a4c` | model-online dot |
| `--amber` | `#7d5a1b` | streaming state |
| `--red` | `#9c2f22` | error line |

Type: Book Antiqua / Palatino Linotype / Georgia for display and UI; a mono
stack only for keyboard keys. Body text meets 4.5:1 or better on every ground.

## File map

- `index.html` - single page shell: rail (sessions, characters, files), banner,
  transcript, composer, settings dialog. A d20 mark and an open-tome empty
  scene are authored inline SVG.
- `style.css` - the whole world: parchment ground, rulebook typography,
  stat-block cards, dice footer, chapter numerals, marginalia, responsive
  spread.
- `app.js` - copied unchanged from `app/frontend/`; no ids or behaviour were
  modified. All chat, session, character, preset, world-info, export/import,
  display and shortcut features run as in the base frontend.
- `README.md` - this note.

Operate mode: the world lends type, palette, density and the signature move
only; layout, navigation and controls remain standard web components.
