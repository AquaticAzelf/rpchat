# rpchat frontend

Vanilla HTML/CSS/JS, no build step, no external network assets or fonts.
Served by `rpchat-server` (see `app/rpchat-server/src/main.rs` for the API
and the frontend-directory resolution rules).

## Direction

World: **visual novel save screen** - a night reading room where every chat
is a save slot. Mode: **operate**. The world lends only four things, never
layout, navigation or controls:

- **Palette**: deep indigo night ground, warm ivory type, one coral accent for
  the primary action, selection and live stats. Muted semantic colours
  (green/amber/red) sit on top only where they carry meaning.
- **Type**: a system display serif for character names, scene titles and name
  plates; system sans for the interface; system mono for stats readouts.
- **Density**: comfortable, generous, dialogue-box rhythm.
- **One signature move**: the dialogue box with a speaker **name plate** that
  re-identifies per speaker - the character's name for assistant entries,
  "You" for user entries - plus chat history as **VN save-slot cards** in the
  sidebar (slot number, character monogram, title, line count, timestamp).

The screen still reads as a working chat product first: a standard sidebar,
buttons, inputs, sliders, tabs and selects, with a soft indigo vignette as the
only atmosphere.

## File map

- `index.html` - app shell (sidebar, banner, transcript, composer) and the
  tabbed settings modal.
- `style.css` - the whole design system: palette and type tokens, shell,
  save-slot cards, name-plate dialogue boxes, settings modal.
- `app.js` - chat/SSE logic, characters, sessions, presets, world info,
  display prefs, import/export, shortcuts and the modal/tab wiring.
- `README.md` - this file.

## Layout

- **Left sidebar**: app mark, model health dot, context meter, New chat, save
  slots (load on click, delete per slot), character roster (select fills the
  banner and the character form), and chat-file actions plus the last-reply
  rate in the footer.
- **Centre**: compact 72px title banner (monogram medallion, serif character
  name, setting line, gear), the transcript, and the composer.
- **Settings modal** (gear in the banner): accessible tabs - Sampler,
  Character, World info, Display, Presets. Closes on Esc, backdrop click or X.
  There is no right rail.

## Features

- Chat over SSE with a per-reply mono stats footer (tok/s, tokens, cached,
  fed, elapsed) and the same rate in the sidebar.
- Save slots from the server: numbered card per chat with monogram, title,
  line count and timestamp; click to load (character, sampler and messages
  restored), delete per slot. New chat resets the server session and clears
  the transcript.
- Characters from the server roster (name and setting per card, click fills
  the banner and the form). New clears the card, Save creates or updates it,
  Delete removes it - all in the Character tab. When the server has no
  character endpoints yet, four starter cards are shown locally with a quiet
  note.
- Character card: name, persona, setting and first message. The first message
  shows as the character greeting bubble while a chat is empty.
- Sampler: temperature, top p, min p and max tokens with synced sliders and
  number inputs (defaults 0.8 / 0.95 / 0.05 / 256), plus named presets saved in
  this browser - save the current values, click to apply, delete to remove.
- Message actions: Regenerate and Continue under the last assistant reply,
  both streaming into that dialogue box (Continue appends, preserving text).
  Edit under each of your messages puts the line back in the composer and
  truncates the conversation before it, ready to resend.
- World info: per-character entries (comma-separated keys, content, enabled
  toggle) stored in this browser under the character name and sent with every
  chat request when enabled.
- Export and import: Export JSON and Export TXT download the current chat.
  Import character reads a JSON card with tolerant field names (`name`,
  `persona` or `description`, `setting`, `first_message` or `first_mes`) into
  the form. Import chat posts an exported chat to the server and loads it.
- Display settings, saved in this browser: Comfortable or Compact density,
  transcript font-size slider, auto-scroll toggle.
- Context meter in the sidebar: last reply fed plus cached tokens against the
  context size from health, as a bar and a mono readout.
- Keyboard: Enter sends, Shift+Enter adds a line, Esc stops a reply (closing
  the shortcuts panel or settings modal first), Ctrl/Cmd+K focuses the message
  box, `?` opens the shortcuts panel.

## API used

- `GET /api/health` - model name, health dot, context size when reported.
- `GET /api/characters`, `POST /api/characters`, `DELETE /api/characters/{id}`
  - character roster.
- `GET /api/sessions`, `GET /api/session/{id}`, `DELETE /api/session/{id}`,
  `POST /api/session/import` - save slots: list, load, delete, import. New
  sessions are created implicitly by the first chat message or by import, so
  `POST /api/session` is not needed by the UI.
- `POST /api/chat` - SSE streaming reply, with the character card, sampler and
  enabled world info.
- `POST /api/chat/regenerate`, `POST /api/chat/continue` - SSE replacement and
  continuation of the last reply.
- `POST /api/chat/truncate` - drops messages from an edited line onward.
- `POST /api/reset` - ends the server-side session for New chat.

If an endpoint is missing (older server), the affected buttons and lists show
a quiet "Needs an updated server" note and the core chat keeps working.

## Run

From the repo root, after `. .\scripts\env.ps1`:

```
cargo run --release -p rpchat-server -- --model app/test-models/<model>.gguf --frontend app/frontend
```

Then open `http://127.0.0.1:8787/`. The server also finds this directory by
default from the repo root, from `app/`, or relative to the executable; it
exits with a clear error listing what it tried if `index.html` is nowhere to
be found.

## Behaviour notes

- The character card applies when a chat session is created on the server
  (first message). Editing it later does not change a running chat; start a
  new chat to apply a new card. The Character tab says so.
- Stop closes the stream in this tab. The core has no cancel hook, so the
  reply may still finish on the server and will be part of the history on the
  next turn. The UI says this when Stop is pressed.
- New chat resets the server session, clears the transcript and forgets the
  session id, so the next message creates a fresh session with the current
  character card.
- Sampler presets, world info and display settings live in this browser only
  (localStorage). Generation is serialized by the server: one reply at a time.

## Design

Design is governed by the **impeccable** skill (Apache-2.0), vendored under
`.agents/skills/impeccable`. The earlier unslop pass is no longer used; its
audit notes were replaced by this direction and the current build.
