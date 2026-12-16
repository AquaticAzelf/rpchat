# rpchat - storyboard notebook

A self-contained variant of the rpchat frontend. Same app, same endpoints,
same element ids as `app/frontend` - only the visual world changes.

## World

**A director's storyboard notebook.** Warm drawing paper, graphite ink, and
one blue-pencil accent. Every reply is drawn as a shot: a rectangular panel
framed in pencil, numbered in the margin, with mono camera notes for its
stats. The screen still reads as a working chat product first - standard
sidebar, buttons, inputs, sliders, tabs and selects - the notebook only lends
type, palette, density and its signature move.

## Signature move

Each assistant reply is a **numbered storyboard panel** - `shot 01`, `shot 02`
... in the transcript margin (the greeting is the `est.` establishing panel) -
and the per-reply stats sit in the panel's **margin camera-note column**
(`cam` + tok/s, generated, cached, fed tokens, elapsed) at wide sizes, dropping
to a ruled note line under the text on narrow screens. While a reply streams,
the panel carries a dashed blue "take in progress" frame.

## Palette tokens

| Token | Value | Job |
| --- | --- | --- |
| `--paper` | `#f1e9d7` | warm drawing paper ground |
| `--paper-raised` | `#f8f2e4` | panels, composer, modal |
| `--paper-sunk` | `#e9e0cb` | sidebar margin, user notes, inputs |
| `--paper-deep` | `#e0d5ba` | hover wash |
| `--ink` | `#24221d` | graphite body text |
| `--ink-soft` | `#4a463c` | secondary text, panel frames |
| `--ink-muted` | `#665f50` | annotations, placeholders (4.8:1 on paper) |
| `--blue` | `#2d5984` | blue pencil: primary action, live state, shot numbers |
| `--green` | `#3d6447` | healthy model dot |
| `--red` | `#9c3423` | error line, destructive hover |
| `--amber` | `#7d5219` | reserved semantic state |

Type roles: serif display and reading face (Palatino Linotype / Georgia),
system sans for interface controls, mono for annotations, stats and counts.
Density: notebook-tight - 760px message stage, ruled sidebar, compact rail.

## File map

- `index.html` - the app shell and the tabbed settings modal, same ids as
  `app/frontend/index.html` (favicon and SVG accent colours re-inked to this
  world).
- `style.css` - the whole storyboard world: paper palette, panel frames, shot
  numbering, camera-note stats column, settings sheet, responsive rules.
- `app.js` - byte-identical to `app/frontend/app.js`; no ids were changed.
- `README.md` - this file.

## Run

Serve this directory as the frontend, for example:

```
cargo run --release -p rpchat-server -- --model app/test-models/<model>.gguf --frontend app/frontend-variants/storyboard-notebook
```

Then open `http://127.0.0.1:8787/`. Opening `index.html` directly also renders
the static states; server-backed lists and chat show their quiet degradation
notes until the backend answers.
