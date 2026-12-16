# rpchat frontend

- Product: Local roleplay chat with a character you configure yourself, streamed token by token from a model on your own machine.
- Character: calm, exact, warm at the edges.
- World: a night workshop bench — graphite neutrals tinted warm, one amber accent kept for the send action, the lamp dots and the live rate readouts.
- Moments: the character banner with its night-workshop scene strip, the empty-state hero with lamp and open notebook, and the warm paper transcript panel.
- Signature: a mono `tok/s` plus cached-token readout under every assistant reply, and the same rate in the sidebar after each turn.

Vanilla HTML/CSS/JS, no build step, no external network assets or fonts.
Served by `rpchat-server` (see `app/rpchat-server/src/main.rs` for the
API and the frontend-directory resolution rules).

## Unslop audit of the previous screen

Found against `references/signs.md`, one line each:

- Layout: the first screen was a lone text line in a capped column with a large dead band, so the page read as empty (user feedback) — no composed first screen, no product moment.
- Visuals: no visual at all, which avoided filler but left the screen with nothing only this product would show.
- Type: one sans size carried everything; character names, the empty headline and roles had no hierarchy of their own.
- Components: message rows were plain labels over cards, with no avatar column and no hairline rhythm; the wordmark had no mark.
- Copy: the empty state was a placeholder sentence rather than a plain headline naming the product.
- Already clean and kept: warm graphite ramp with one amber accent, no hue gradients, glows, gradient text or emoji, 16px lucide-style icons at one stroke, 4px spacing, sentence case, named transitions, mono tabular stats.

## Passes applied (in order)

1. Spacing: whole shell rebuilt on the 4px grid — 264px left rail, fluid centre, 288px right rail; 36px navigation rows with 4px gaps; panel padding 16, page padding 24; equal rows share one height and gap.
2. Color: kept the warm dark ramp (`#12110f` deepest, `#161513` page, `#1c1a18` card, `#262421` raised) with three text roles and hairlines at 8%. Amber `#e39a3b` is reserved for the primary action, lamp dots, live rate and meter fill (7.8:1 on the page, dark text on amber 7.3:1). The transcript is the one rich surface: a warm paper sheet (`#f4ecdb`, ink `#241d15`, accent ink `#7d5110` at 5.9:1 on paper) with a faint neutral dot grain. No hue gradients, glows or coloured shadows; the only shadows are an inset top highlight on active rows and one soft neutral shadow under the floating shortcuts popover.
3. Icons: one inline lucide-style set at 16px, stroke 1.5, text-role colour — pencil (new chat, edit), send plane, stop square, sliders, user, book, eye, refresh, play, download, upload, save, trash, close. No emoji anywhere.
4. Copy: sentence case throughout, short labels, no exclamation marks, headlines and subheads without trailing periods. The empty hero headline names the product plainly: "Roleplay chat with your own character".
5. Type: system sans for the interface, a system serif stack (Georgia, Times New Roman) for display only — banner name, empty headline, monogram medallions and role names — and system mono with tabular figures for stats, counts and the context readout. Weights 400–500, no tracking on small text.
6. Layout: real app shell filling the viewport — left rail (mark, model health, context meter, New chat, chats, character roster, chat-file actions, last-reply rate), centre column (character banner, paper transcript, composer), right rail (collapsible character, sampler, world info and display panels). Under 900px everything stacks in reading order and the roster scrolls sideways.
7. Details: nested radii (16px panels and paper, 12px roster rows and entries, 8px controls, round monogram medallions by nature); counts as quiet mono text; keycap styling in the shortcuts popover; active rows are a surface step with a hairline highlight, not a glow.
8. Visuals: no generated images and no filler. The richness is built in code where the product lives — an inline-SVG night-workshop strip (window and moon, shelves, one amber lamp dot) behind the character banner, an SVG lamp-and-notebook scene in the empty state, serif monogram medallions, and the paper transcript with hairline rules between messages.
9. Motion: one ease-out curve, 140ms feedback transitions on named properties, a single 240ms fade-and-rise for new messages, a calm static streaming caret, and no pulsing, looping or layout animation. `prefers-reduced-motion` removes the entrance and transitions.

## Features

- Chat over SSE with per-reply mono stats footer (tok/s, tokens, cached, fed, elapsed) and the same rate in the sidebar.
- Chats list from the server: name and message count per row, click to load a session (character, sampler and messages restored), delete per row. New chat resets the server session and clears the transcript.
- Characters from the server roster (name and setting per row, click fills the banner and the form). New clears the card, Save creates or updates it, Delete removes it. When the server has no character endpoints yet, four starter cards are shown locally with a quiet note.
- Character card: name, persona, setting and first message. The first message shows as the character greeting bubble while a chat is empty.
- Sampler: temperature, top p, min p and max tokens with synced sliders and number inputs (defaults 0.8 / 0.95 / 0.05 / 256), plus named presets saved in this browser — save the current values, click to apply, delete to remove.
- Message actions: Regenerate and Continue under the last assistant reply, both streaming into that bubble (Continue appends, preserving the text). Edit under each of your messages puts the line back in the composer and truncates the conversation before it, ready to resend.
- World info: per-character entries (comma-separated keys, content, enabled toggle) stored in this browser under the character name and sent with every chat request when enabled.
- Export and import: Export JSON and Export TXT download the current chat. Import character reads a JSON card with tolerant field names (`name`, `persona` or `description`, `setting`, `first_message` or `first_mes`) into the form. Import chat posts an exported chat to the server and loads it.
- Display settings, saved in this browser: Comfortable or Compact density, transcript font-size slider, and an auto-scroll toggle.
- Context meter in the sidebar: last reply fed plus cached tokens against the context size from health, as a bar and a mono readout.
- Keyboard: Enter sends, Shift+Enter adds a line, Esc stops a reply (and closes the shortcuts panel first), Ctrl/Cmd+K focuses the message box, `?` opens the shortcuts panel.

## API used

- `GET /api/health` — model name, health dot, context size when reported.
- `GET /api/characters`, `POST /api/characters`, `DELETE /api/characters/{id}` — character roster.
- `GET /api/sessions`, `GET /api/session/{id}`, `DELETE /api/session/{id}`, `POST /api/session/import` — chat list, load, delete, import. New sessions are created implicitly by the first chat message or by import, so `POST /api/session` is not needed by the UI.
- `POST /api/chat` — SSE streaming reply, with the character card, sampler and enabled world info.
- `POST /api/chat/regenerate`, `POST /api/chat/continue` — SSE replacement and continuation of the last reply.
- `POST /api/chat/truncate` — drops messages from an edited line onward.
- `POST /api/reset` — ends the server-side session for New chat.

If the new endpoints are missing (older server), the affected buttons and lists show a quiet "Needs an updated server" note and the core chat keeps working.

## Run

From the repo root, after `. .\scripts\env.ps1`:

```
cargo run --release -p rpchat-server -- --model app/test-models/<model>.gguf --frontend app/frontend
```

Then open `http://127.0.0.1:8787/`. The server also finds this
directory by default from the repo root, from `app/`, or relative to
the executable; it exits with a clear error listing what it tried if
`index.html` is nowhere to be found.

## Behaviour notes

- The character card applies when a chat session is created on the
  server (first message). Editing it later does not change a running
  chat; start a new chat to apply a new card. The panel says so.
- Stop closes the stream in this tab. The core has no cancel hook, so
  the reply may still finish on the server and will be part of the
  history on the next turn. The UI says this when Stop is pressed.
- New chat resets the server session, clears the transcript and
  forgets the session id, so the next message creates a fresh session
  with the current character card.
- Sampler presets, world info and display settings live in this
  browser only (localStorage). Generation is serialized by the
  server: one reply at a time.

Design credit: unslop by Damir Sokolovsky (@heydamir),
https://heydamir.design/unslop, licensed CC BY 4.0. Keep this credit
in copies and adaptations.
