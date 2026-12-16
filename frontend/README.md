# rpchat frontend

Vanilla HTML/CSS/JS, no build step, no external network assets or fonts.
Served by `rpchat-server` (see `app/rpchat-server/src/main.rs` for the
API and the frontend-directory resolution rules).

## Direction

- Product: Local roleplay chat with a character you configure yourself, streamed token by token from a model on your own machine.
- Character: calm, exact, warm at the edges.
- World: a night workshop bench — graphite neutrals tinted warm, one amber accent kept for the send action and the live rate readouts.
- Moments: the per-reply footer stats read like bench instruments — tokens, generation rate and cache hits in mono under every reply.
- Signature: a mono `tok/s` plus cached-token readout under every assistant reply, and the same rate in the header after each turn.

Design rules follow the unslop skill (credit below): 4px spacing grid,
one tinted neutral ramp, three text roles, hairline borders, sentence
case labels, 16px lucide-style line icons at one stroke, system fonts
with a mono for figures. No gradients (beyond neutral surface steps),
glows, emoji or shouty copy.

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
- Sampler defaults are the spec preset: temp 0.8, top_p 0.95,
  min_p 0.05, max_tokens 256. Generation is serialized by the server:
  one reply at a time.

Design credit: unslop by Damir Sokolovsky (@heydamir),
https://heydamir.design/unslop, licensed CC BY 4.0. Keep this credit
in copies and adaptations.
