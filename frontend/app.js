// rpchat frontend: vanilla JS, no build step.
// Talks to rpchat-server: POST /api/chat (SSE over fetch, since
// EventSource cannot POST), POST /api/reset, GET /api/health.
// All reply text is inserted with textContent, never innerHTML.

"use strict";

const $ = (id) => document.getElementById(id);

const transcript = $("transcript");
const messageInput = $("messageInput");
const sendBtn = $("sendBtn");
const stopBtn = $("stopBtn");
const newChatBtn = $("newChatBtn");
const composer = $("composer");
const errorLine = $("errorLine");
const liveRate = $("liveRate");
const healthDot = $("healthDot");
const modelName = $("modelName");

let sessionId = null;
let controller = null;
let streaming = false;
let stoppedByUser = false;

// ------------------------------------------------------------------ misc

function basename(path) {
  const parts = String(path).split(/[\\/]/).filter(Boolean);
  return parts.length ? parts[parts.length - 1] : String(path);
}

function showError(text) {
  errorLine.textContent = text;
  errorLine.hidden = false;
}

function hideError() {
  errorLine.textContent = "";
  errorLine.hidden = true;
}

function scrollTranscript(force) {
  const distance =
    transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight;
  if (force || distance < 120) {
    transcript.scrollTop = transcript.scrollHeight;
  }
}

function updateControls() {
  stopBtn.disabled = !streaming;
  sendBtn.disabled = streaming || !messageInput.value.trim();
}

// ---------------------------------------------------------------- sampler

function bindPair(rangeId, numberId) {
  const range = $(rangeId);
  const number = $(numberId);
  range.addEventListener("input", () => {
    number.value = range.value;
  });
  number.addEventListener("change", () => {
    const v = parseFloat(number.value);
    if (Number.isFinite(v)) {
      const clamped = Math.min(
        parseFloat(range.max),
        Math.max(parseFloat(range.min), v),
      );
      range.value = String(clamped);
      number.value = String(clamped);
    }
  });
}

bindPair("tempRange", "tempNumber");
bindPair("topPRange", "topPNumber");
bindPair("minPRange", "minPNumber");

function numberValue(id, fallback) {
  const v = parseFloat($(id).value);
  return Number.isFinite(v) ? v : fallback;
}

function readSampler() {
  const maxTokens = parseInt($("maxTokens").value, 10);
  return {
    temp: numberValue("tempNumber", 0.8),
    top_p: numberValue("topPNumber", 0.95),
    min_p: numberValue("minPNumber", 0.05),
    max_tokens: Number.isFinite(maxTokens) && maxTokens > 0 ? maxTokens : 256,
  };
}

// ---------------------------------------------------------------- health

async function loadHealth() {
  try {
    const resp = await fetch("/api/health");
    if (!resp.ok) throw new Error("health " + resp.status);
    const data = await resp.json();
    healthDot.classList.add("ok");
    modelName.textContent = basename(data.model_path || "model");
    modelName.title = data.model_path || "";
  } catch (_) {
    healthDot.classList.remove("ok");
    modelName.textContent = "model unavailable";
    modelName.title = "";
  }
}

// ------------------------------------------------------------- transcript

function makeEmptyState() {
  const p = document.createElement("p");
  p.className = "empty-state";
  p.textContent = "No messages yet — write the first line below";
  return p;
}

function clearEmptyState() {
  const empty = transcript.querySelector(".empty-state");
  if (empty) empty.remove();
}

function addMessage(roleLabel, text, isUser) {
  clearEmptyState();
  const root = document.createElement("div");
  root.className = "msg" + (isUser ? " user" : "");
  const role = document.createElement("div");
  role.className = "msg-role";
  role.textContent = roleLabel;
  const body = document.createElement("div");
  body.className = "msg-body";
  body.textContent = text;
  root.append(role, body);
  transcript.append(root);
  scrollTranscript(true);
  return { root, body };
}

function addStatsNote(root, text) {
  const line = document.createElement("div");
  line.className = "msg-stats";
  line.textContent = text;
  root.append(line);
}

function addStats(root, stats) {
  const line = document.createElement("div");
  line.className = "msg-stats";
  const rate = document.createElement("span");
  rate.className = "rate";
  rate.textContent = Number(stats.tok_per_sec || 0).toFixed(1) + " tok/s";
  const rest = document.createElement("span");
  const elapsed =
    stats.elapsed_ms != null ? " · " + (stats.elapsed_ms / 1000).toFixed(1) + " s" : "";
  rest.textContent =
    " · " +
    (stats.gen_tokens ?? 0) +
    " tokens · " +
    (stats.cached_tokens ?? 0) +
    " cached · " +
    (stats.fed_tokens ?? 0) +
    " fed" +
    elapsed;
  line.append(rate, rest);
  root.append(line);
}

// ------------------------------------------------------------------- chat

function parseEventBlock(block) {
  let name = "message";
  const dataLines = [];
  for (const line of block.split("\n")) {
    if (line.startsWith(":")) continue; // keep-alive comment
    if (line.startsWith("event:")) name = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).replace(/^ /, ""));
  }
  if (!dataLines.length) return null;
  try {
    return { name, data: JSON.parse(dataLines.join("\n")) };
  } catch (_) {
    return null;
  }
}

async function sendMessage() {
  if (streaming) return;
  const text = messageInput.value.trim();
  if (!text) return;

  hideError();
  const assistantLabel = $("charName").value.trim() || "Assistant";
  addMessage("You", text, true);
  const assistant = addMessage(assistantLabel, "", false);
  assistant.root.classList.add("streaming");
  messageInput.value = "";
  streaming = true;
  stoppedByUser = false;
  controller = new AbortController();
  updateControls();
  liveRate.textContent = "streaming";

  const payload = {
    session_id: sessionId,
    character: {
      name: $("charName").value,
      persona: $("charPersona").value,
      setting: $("charSetting").value,
    },
    message: text,
    sampler: readSampler(),
  };

  let finished = false;
  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (!resp.ok) {
      let detail = "Request failed (" + resp.status + ")";
      try {
        const err = await resp.json();
        if (err && err.error) detail = String(err.error);
      } catch (_) {}
      throw new Error(detail);
    }
    if (!resp.body) throw new Error("Streaming is not available in this browser");

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      buffer = buffer.replace(/\r\n/g, "\n");
      let cut;
      while ((cut = buffer.indexOf("\n\n")) >= 0) {
        const block = buffer.slice(0, cut);
        buffer = buffer.slice(cut + 2);
        const ev = parseEventBlock(block);
        if (!ev) continue;
        if (ev.name === "token" && typeof ev.data.text === "string") {
          assistant.body.textContent += ev.data.text;
          scrollTranscript(false);
        } else if (ev.name === "done") {
          if (typeof ev.data.reply === "string") {
            assistant.body.textContent = ev.data.reply;
          }
          if (ev.data.session_id) sessionId = String(ev.data.session_id);
          if (ev.data.stats) {
            addStats(assistant.root, ev.data.stats);
            liveRate.textContent =
              Number(ev.data.stats.tok_per_sec || 0).toFixed(1) + " tok/s";
          }
          finished = true;
        } else if (ev.name === "error") {
          throw new Error(String(ev.data.message || "Generation failed"));
        }
      }
      if (finished) break;
    }
    if (!finished) {
      throw new Error("Stream ended before the reply finished");
    }
  } catch (err) {
    if (stoppedByUser || (err && err.name === "AbortError")) {
      showError(
        "Stopped in this tab — the reply may still finish on the server and will be in the history",
      );
      addStatsNote(assistant.root, "stream closed");
    } else {
      showError(err && err.message ? String(err.message) : "Something went wrong");
    }
  } finally {
    assistant.root.classList.remove("streaming");
    streaming = false;
    controller = null;
    updateControls();
    messageInput.focus();
  }
}

stopBtn.addEventListener("click", () => {
  stoppedByUser = true;
  if (controller) controller.abort();
});

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage();
});

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendMessage();
  }
});

messageInput.addEventListener("input", updateControls);

// --------------------------------------------------------------- new chat

newChatBtn.addEventListener("click", async () => {
  if (controller) {
    stoppedByUser = true;
    controller.abort();
  }
  const sid = sessionId;
  sessionId = null;
  streaming = false;
  transcript.replaceChildren(makeEmptyState());
  hideError();
  liveRate.textContent = "— tok/s";
  updateControls();
  if (sid) {
    try {
      await fetch("/api/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sid }),
      });
    } catch (_) {
      // Server session may already be gone; the local chat is cleared.
    }
  }
  messageInput.focus();
});

// ------------------------------------------------------------------- init

loadHealth();
updateControls();
messageInput.focus();
