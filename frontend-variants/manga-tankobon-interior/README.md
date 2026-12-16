# manga-tankobon-interior

A variant of the rpchat frontend: the screen as a page from a printed manga
tankobon. Mode: **operate** - the world lends type, palette, density and one
signature move; the sidebar, banner, transcript, composer and tabbed settings
modal stay standard web components.

## World

Black ink on warm tankobon stock. Screentone halftones are CSS dot fields,
frames are double-ruled panels, and the only colour is the vermilion of a
hanko seal. Chat entries are lettered: each reply is an outlined speech
balloon and each of your lines is a screentoned caption box, with the speaker
name plate hanging off the balloon border as its tail tag - black for the
character, seal red for you. Reading stays left to right.

## Signature move

Focus lines radiate around the balloon while a reply streams
(`.msg.streaming::before`, a masked `repeating-conic-gradient` that boils in
steps), plus an ink-block caret at the end of the growing line.

## Palette tokens

| Token | Value | Use |
|---|---|---|
| `--paper` | `#f5f0e2` | tankobon stock, app ground |
| `--paper-raised` | `#fbf8ee` | balloons, modal, composer |
| `--paper-deep` | `#eae2cd` | hover fills |
| `--ink` | `#17140f` | ink: type, rules, frames |
| `--ink-soft` | `#45402f` | secondary text (8:1 on paper) |
| `--ink-muted` | `#5b5443` | hints, meta (5.9:1 on paper) |
| `--seal` | `#b3361f` | the one accent: active tab, live rate, streaming, focus, selection |
| `--green` / `--amber` / `--red` | `#2f6b3c` / `#7d5410` / `#a8271a` | meaning only: health, warnings, errors |

Type roles: Yu Mincho / Georgia for display lettering, Yu Gothic UI / Segoe UI
for interface text, Cascadia Mono / Consolas for stats and numerals.

## File map

- `index.html` - the app shell and the tabbed settings modal, same element
  ids as the main frontend.
- `style.css` - the whole design: paper and ink tokens, screentone fields,
  balloon and caption lettering, focus lines, rail as a contents page,
  settings modal as a volume appendix.
- `app.js` - copied unchanged from `app/frontend/app.js`; no id was renamed.
- `README.md` - this file.

## Notes

- No external network assets or fonts; everything is system type, CSS and
  inline SVG.
- `node --check app.js` passes; every `getElementById` id in app.js exists in
  index.html.
- Open `index.html` directly for a static look. Without the server the data
  lists show their quiet "needs an updated server" notes and the four starter
  character cards; chat, streaming, save slots and settings need the local
  rpchat-server behind it.
