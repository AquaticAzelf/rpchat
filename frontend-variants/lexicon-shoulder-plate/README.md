# lexicon-shoulder-plate

rpchat frontend variant: a 19th-century illustrated lexicon. Engraving black
on warm cream stock, with the one rubric red quarantined inside bordered
plates. Three serif sizes, strict measure, and the transcript set as a
two-column glossary entry (speaker headword in the margin, definition in the
measure).

## Signature move

- **Running-head guide words** recomputed from the first and last chat entry
  visible in the transcript, the way a lexicon's running head names the first
  and last headword on the page. Updates live on scroll, on streamed tokens,
  and on rebuild (`updateGuide` / `scheduleGuide` in `app.js`).
- **Shoulder thumb index**: the right margin carries cut tabs (staggered
  widths) for each initial in the character roster; the current character's
  tab is inked solid, and clicking a tab loads that character
  (`renderThumbIndex` in `app.js`).

## Palette tokens

| Token | Value | Role |
| --- | --- | --- |
| `--cream` | `#f2ead8` | page stock |
| `--cream-2` | `#ece2cc` | index margin (sidebar) |
| `--ink` | `#211b12` | engraving black, rules, type |
| `--ink-2` | `#4d4333` | secondary text (8.1:1 on cream) |
| `--ink-3` | `#6b5f4a` | placeholders (5.2:1 on cream) |
| `--rubric` | `#8f3220` | rubric red, only inside bordered plates (6.6:1) |
| `--green` | `#3f6a45` | model-ok fill inside the bordered status mark |

Type: `Palatino Linotype` (display) and `Georgia` (body), both local serif
stacks - no external font assets. Three sizes only: 26 / 15 / 12 px, plus the
adjustable message size (`--msg-font`, the Display settings slider).

## File map

- `index.html` - same shell as the base app, plus the running-head `.guide`
  bar, the `.reading` wrapper, and the `.thumb-index` shoulder nav.
- `style.css` - the lexicon world: cream/ink palette, double-rule plates,
  two-column entries, quotation slips for user lines, index-tab settings.
- `app.js` - the base app unchanged except: the guide-word running head, the
  character thumb index, and copy tweaks ("Chats" vocabulary, "No chats yet").
  No element ids were changed.
- `README.md` - this file.

## Notes

- Every feature and endpoint of the base app is kept: chat SSE streaming with
  stats, sessions, character CRUD, presets, regenerate/continue/edit, world
  info, export/import, density/font/auto-scroll, context meter, shortcuts.
- Serve `index.html` from the rpchat server (or any static host pointed at
  this directory) - no build step and no external network assets.
