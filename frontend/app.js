// rpchat frontend: vanilla JS, no build step.
// Talks to rpchat-server: POST /api/chat (SSE over fetch), regenerate and
// continue variants, POST /api/reset, GET /api/health, plus the character,
// session, import and truncate endpoints. All reply text is inserted with
// textContent, never innerHTML; the only innerHTML strings are static
// inline SVG icons built in this file.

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
const contextFill = $("contextFill");
const contextReadout = $("contextReadout");
const rosterList = $("rosterList");
const rosterNote = $("rosterNote");
const sessionList = $("sessionList");
const sessionsNote = $("sessionsNote");
const charName = $("charName");
const charPersona = $("charPersona");
const charSetting = $("charSetting");
const charFirstMessage = $("charFirstMessage");
const bannerName = $("bannerName");
const bannerSetting = $("bannerSetting");
const bannerMonogram = $("bannerMonogram");
const settingsModal = $("settingsModal");
const settingsBtn = $("settingsBtn");
const exportJsonBtn = $("exportJsonBtn");
const exportTxtBtn = $("exportTxtBtn");

const PRESET_KEY = "rpchat.presets.v1";
const WORLDINFO_KEY = "rpchat.worldinfo.v1";
const DISPLAY_KEY = "rpchat.display.v1";

const ICON_PATHS = {
  pencil:
    '<path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/>',
  refresh:
    '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/>',
  play: '<path d="m6 4 14 8-14 8Z"/>',
  x: '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
};

function makeIcon(paths) {
  const span = document.createElement("span");
  span.className = "icon-wrap";
  span.innerHTML =
    '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    paths +
    "</svg>";
  return span;
}

function makeButton(className, iconPaths, label, ariaLabel) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = className;
  if (iconPaths) btn.append(makeIcon(iconPaths));
  const text = document.createElement("span");
  text.textContent = label;
  btn.append(text);
  if (ariaLabel) btn.setAttribute("aria-label", ariaLabel);
  return btn;
}

let sessionId = null;
let controller = null;
let streaming = false;
let stoppedByUser = false;
let ctxLen = null;
let lastCtxUsed = 0;
let currentCharacterId = null;
let characters = [];
let sessionsCache = [];
let characterBaseline = "";

// Pristine clone of the empty-state hero, captured before anything can
// clear it, so New chat can restore it exactly.
const emptySource = transcript.querySelector(".empty-state");
const emptyClone = emptySource ? emptySource.cloneNode(true) : null;

const BUILTIN_ROSTER = [
  {
    id: null,
    name: "Mira",
    persona:
      "Night-shift archivist in a harbour library. Plain-spoken and dry, notices small changes, keeps answers short unless the story earns more.",
    setting:
      "Harbour library after closing. Rain on high windows, shelves of uncatalogued letters, one desk lamp left on.",
    first_message:
      "The library is dark except for one lamp. Mira looks up from a stack of letters. You came about the harbour list, did you not?",
  },
  {
    id: null,
    name: "Theo",
    persona:
      "Former lighthouse keeper, now host of a small coastal radio show. Warm, unhurried, asks one question at a time.",
    setting:
      "Coastal radio studio at 2 a.m. Storm against the glass, a kettle cooling, requests coming in over a crackling line.",
    first_message:
      "Static, then a voice close to the microphone. You are through to Night Light. Who is calling, and what is keeping you awake?",
  },
  {
    id: null,
    name: "Juno",
    persona:
      "Cartographer riding a night train across salt flats. Precise with maps, softens when talking about home.",
    setting:
      "Night train, single carriage lit amber. Salt flats beyond the glass, timetable pinned above the door.",
    first_message:
      "The carriage sways. Juno folds the map along its creases. Sit. We have until the salt flats to decide where this train is going.",
  },
  {
    id: null,
    name: "Wren",
    persona:
      "Clock repairer who takes apart broken things to learn how they were loved. Gentle, curious, sparing with words.",
    setting:
      "Back room of a clock shop after hours. Two dozen clocks disagreeing quietly, tools laid out on green felt.",
    first_message:
      "A clock stops mid-tick as you enter. Wren sets down a screwdriver. Describe the sound it made before it failed.",
  },
  {
    id: null,
    name: "Vesper",
    persona:
      "Burlesque dancer turned private lounge hostess. Teasing, confident, says exactly what she wants and expects the same back. Fully explicit once the scene turns; all characters are adults.",
    setting:
      "Velvet back room of a harbour lounge after midnight. Low amber light, a chaise longue, champagne gone warm.",
    first_message:
      "Vesper sets down two glasses and looks you over without pretending not to. \"The last show ended an hour ago. You didn't come for the show, did you?\"",
  },
];

// ------------------------------------------------------------------ storage

function readStorage(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw);
  } catch (_) {
    return fallback;
  }
}

function writeStorage(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch (_) {
    // Storage can be unavailable; the app still works for this tab.
  }
}

// -------------------------------------------------------------------- misc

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

function initials(name) {
  const words = String(name || "")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (!words.length) return "—";
  return words
    .slice(0, 2)
    .map((w) => w[0].toUpperCase())
    .join("");
}

function needsServerText(what) {
  return what + " needs a newer server version.";
}

// ------------------------------------------------------------- display prefs

const displayPrefs = Object.assign(
  {
    density: "comfortable",
    fontSize: 15,
    autoScroll: true,
    accent: "orange",
    fontFamily: "sans",
    lineHeight: 1.55,
    showStats: true,
    reduceMotion: false,
  },
  readStorage(DISPLAY_KEY, {}),
);

function saveDisplayPrefs() {
  writeStorage(DISPLAY_KEY, displayPrefs);
}

function applyDisplayPrefs() {
  const sel = $("densitySelect");
  const range = $("fontSizeRange");
  const out = $("fontSizeValue");
  const toggle = $("autoScrollToggle");
  sel.value = displayPrefs.density === "compact" ? "compact" : "comfortable";
  range.value = String(displayPrefs.fontSize);
  out.textContent = String(displayPrefs.fontSize);
  toggle.checked = !!displayPrefs.autoScroll;
  document.documentElement.dataset.accent = displayPrefs.accent || "orange";
  document.querySelectorAll(".theme-swatch").forEach((b) => {
    b.setAttribute(
      "aria-checked",
      String(b.dataset.accent === (displayPrefs.accent || "orange")),
    );
  });
  const fontStack =
    displayPrefs.fontFamily === "serif"
      ? "Georgia, 'Times New Roman', serif"
      : displayPrefs.fontFamily === "mono"
        ? "ui-monospace, 'Cascadia Mono', Consolas, monospace"
        : "";
  if (fontStack) {
    document.documentElement.style.setProperty("--msg-font-family", fontStack);
  } else {
    document.documentElement.style.removeProperty("--msg-font-family");
  }
  const lh = Number(displayPrefs.lineHeight) || 1.55;
  document.documentElement.style.setProperty("--msg-line-height", String(lh));
  const lhRange = $("lineHeightRange");
  const lhOut = $("lineHeightValue");
  if (lhRange) lhRange.value = String(lh);
  if (lhOut) lhOut.textContent = lh.toFixed(2);
  const ff = $("fontFamilySelect");
  if (ff) ff.value = displayPrefs.fontFamily || "sans";
  const st = $("showStatsToggle");
  if (st) st.checked = displayPrefs.showStats !== false;
  const rm = $("reduceMotionToggle");
  if (rm) rm.checked = !!displayPrefs.reduceMotion;
  document.body.classList.toggle("hide-stats", displayPrefs.showStats === false);
  document.body.classList.toggle("reduce-motion", !!displayPrefs.reduceMotion);
  document.body.classList.toggle("density-compact", sel.value === "compact");
  document.documentElement.style.setProperty(
    "--msg-font",
    displayPrefs.fontSize + "px",
  );
}

$("densitySelect").addEventListener("change", (e) => {
  displayPrefs.density = e.target.value;
  saveDisplayPrefs();
  applyDisplayPrefs();
});

$("fontSizeRange").addEventListener("input", (e) => {
  displayPrefs.fontSize = parseInt(e.target.value, 10) || 15;
  saveDisplayPrefs();
  applyDisplayPrefs();
});

$("autoScrollToggle").addEventListener("change", (e) => {
  displayPrefs.autoScroll = e.target.checked;
  saveDisplayPrefs();
});

document.querySelectorAll(".theme-swatch").forEach((b) => {
  b.addEventListener("click", () => {
    displayPrefs.accent = b.dataset.accent;
    saveDisplayPrefs();
    applyDisplayPrefs();
  });
});

function bindDisplayOption(id, key, reader) {
  const el = $(id);
  if (!el) return;
  el.addEventListener("input", () => {
    displayPrefs[key] = reader(el);
    saveDisplayPrefs();
    applyDisplayPrefs();
  });
}

bindDisplayOption("fontFamilySelect", "fontFamily", (el) => el.value);
bindDisplayOption("lineHeightRange", "lineHeight", (el) => parseFloat(el.value) || 1.55);
bindDisplayOption("showStatsToggle", "showStats", (el) => el.checked);
bindDisplayOption("reduceMotionToggle", "reduceMotion", (el) => el.checked);

// ------------------------------------------------------------- you profile

const YOU_KEY = "rpchat.you.v1";
const REMINDERS_KEY = "rpchat.reminders.v1";
const AVATARS_KEY = "rpchat.avatars.v1";
const youPrefs = Object.assign(
  { name: "", pronouns: "", description: "" },
  readStorage(YOU_KEY, {}),
);

function saveYouPrefs() {
  writeStorage(YOU_KEY, youPrefs);
}

function applyYouPrefs() {
  $("youName").value = youPrefs.name || "";
  $("youPronouns").value = youPrefs.pronouns || "";
  $("youDescription").value = youPrefs.description || "";
}

[
  ["youName", "name"],
  ["youPronouns", "pronouns"],
  ["youDescription", "description"],
].forEach(([id, key]) => {
  $(id).addEventListener("input", (e) => {
    youPrefs[key] = e.target.value;
    saveYouPrefs();
  });
});
applyYouPrefs();

function substituteTemplates(text) {
  const charNow = charName.value.trim() || "the character";
  const userName = (youPrefs.name || "").trim() || "you";
  return String(text || "")
    .replace(/\{\{\s*char\s*\}\}/gi, charNow)
    .replace(/\{\{\s*user\s*\}\}/gi, userName);
}

function userIdentityLine() {
  const name = (youPrefs.name || "").trim();
  const pronouns = (youPrefs.pronouns || "").trim();
  const desc = (youPrefs.description || "").trim();
  if (!name && !pronouns && !desc) return "";
  const head = name
    ? "The person you are talking to is " + name
    : "The person you are talking to is the user";
  const pron = pronouns ? " (" + pronouns + ")" : "";
  return head + pron + (desc ? ". " + desc : ".");
}

function scrollTranscript(force) {
  if (!displayPrefs.autoScroll) return;
  const distance =
    transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight;
  if (force || distance < 120) {
    transcript.scrollTop = transcript.scrollHeight;
  }
}

function updateControls() {
  stopBtn.disabled = !streaming;
  sendBtn.disabled = streaming || !messageInput.value.trim();
  const hasMessages = realMessages().length > 0;
  exportJsonBtn.disabled = streaming || !hasMessages;
  exportTxtBtn.disabled = streaming || !hasMessages;
  transcript
    .querySelectorAll(".msg-actions .btn")
    .forEach((b) => {
      b.disabled = streaming;
    });
}

// ------------------------------------------------------------------ sampler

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
bindPair("repeatPenaltyRange", "repeatPenaltyNumber");
bindPair("dryMultiplierRange", "dryMultiplierNumber");
bindPair("dryBaseRange", "dryBaseNumber");

function numberValue(id, fallback) {
  const v = parseFloat($(id).value);
  return Number.isFinite(v) ? v : fallback;
}

function readSampler() {
  const maxTokens = parseInt($("maxTokens").value, 10);
  const seed = parseInt($("seedInput").value, 10);
  const stopSeqs = $("stopSeqs")
    .value.split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const sampler = {
    temp: numberValue("tempNumber", 0.8),
    top_p: numberValue("topPNumber", 0.95),
    min_p: numberValue("minPNumber", 0.05),
    max_tokens: Number.isFinite(maxTokens) && maxTokens > 0 ? maxTokens : 256,
    repeat_penalty: numberValue("repeatPenaltyNumber", 1.0),
    repeat_last_n: Number.isFinite(parseInt($("repeatLastN").value, 10))
      ? parseInt($("repeatLastN").value, 10)
      : 64,
    dry_multiplier: numberValue("dryMultiplierNumber", 0.0),
    dry_base: numberValue("dryBaseNumber", 1.75),
    stop_seqs: stopSeqs,
  };
  // Seed 0 means "let the server pick", so it is left out entirely.
  if (Number.isFinite(seed) && seed > 0) sampler.seed = seed;
  return sampler;
}

function setPair(rangeId, numberId, value) {
  if (value == null || !Number.isFinite(Number(value))) return;
  $(rangeId).value = String(value);
  $(numberId).value = String(value);
}

function applySampler(s) {
  if (!s || typeof s !== "object") return;
  setPair("tempRange", "tempNumber", s.temp);
  setPair("topPRange", "topPNumber", s.top_p != null ? s.top_p : s.topP);
  setPair("minPRange", "minPNumber", s.min_p != null ? s.min_p : s.minP);
  const mt = s.max_tokens != null ? s.max_tokens : s.maxTokens;
  if (mt != null && Number.isFinite(Number(mt))) {
    $("maxTokens").value = String(mt);
  }
  setPair("repeatPenaltyRange", "repeatPenaltyNumber", s.repeat_penalty);
  if (s.repeat_last_n != null) $("repeatLastN").value = String(s.repeat_last_n);
  setPair("dryMultiplierRange", "dryMultiplierNumber", s.dry_multiplier);
  setPair("dryBaseRange", "dryBaseNumber", s.dry_base);
  // Stop sequences and seed are client-side extras: a server session or an
  // older preset that lacks them leaves the sticky values alone.
  if (Array.isArray(s.stop_seqs)) {
    $("stopSeqs").value = s.stop_seqs.join(", ");
  }
  if (s.seed != null && Number.isFinite(Number(s.seed))) {
    $("seedInput").value = String(s.seed);
  }
}

// ------------------------------------------------------------------- health

function updateContextMeter() {
  if (ctxLen && ctxLen > 0) {
    const pct = Math.min(100, (lastCtxUsed / ctxLen) * 100);
    contextFill.style.width = pct.toFixed(1) + "%";
    contextReadout.textContent =
      lastCtxUsed.toLocaleString("en-US") +
      " / " +
      ctxLen.toLocaleString("en-US");
  } else if (lastCtxUsed > 0) {
    contextReadout.textContent = lastCtxUsed.toLocaleString("en-US") + " tokens";
  } else {
    contextReadout.textContent = "—";
  }
}

function updateContext(stats) {
  lastCtxUsed =
    (Number(stats.fed_tokens) || 0) + (Number(stats.cached_tokens) || 0);
  updateContextMeter();
}

async function loadHealth() {
  const modelInfoName = $("modelInfoName");
  try {
    const resp = await fetch("/api/health");
    if (!resp.ok) throw new Error("health " + resp.status);
    const data = await resp.json();
    healthDot.classList.add("ok");
    const file = basename(data.model_path || "model");
    modelName.textContent = file;
    modelName.title = data.model_path || "";
    if (modelInfoName) {
      modelInfoName.textContent = file;
      modelInfoName.title = data.model_path || "";
    }
    const ctx =
      data.context_length != null
        ? data.context_length
        : data.ctx_len != null
          ? data.ctx_len
          : data.max_context != null
            ? data.max_context
            : data.context != null
              ? data.context
              : null;
    ctxLen = ctx != null && Number.isFinite(Number(ctx)) ? Number(ctx) : null;
    updateContextMeter();
  } catch (_) {
    healthDot.classList.remove("ok");
    modelName.textContent = "model unknown";
    modelName.title = "";
    if (modelInfoName) {
      modelInfoName.textContent = "Not connected";
      modelInfoName.title = "Start the server to load a model";
    }
  }
}

// --------------------------------------------------------------- characters

function syncBanner() {
  const name = charName.value.trim();
  bannerName.textContent = name || "No character yet";
  bannerName.title = name || "";
  const setting = charSetting.value.trim();
  bannerSetting.textContent = setting || "No setting written yet";
  const avatars = readStorage(AVATARS_KEY, {});
  const avatar = avatars[name] || "";
  bannerMonogram.replaceChildren();
  if (avatar) {
    const img = document.createElement("img");
    img.alt = "";
    img.src = avatar;
    img.addEventListener("error", () => {
      bannerMonogram.textContent = initials(name);
    });
    bannerMonogram.append(img);
  } else {
    bannerMonogram.textContent = initials(name);
  }
}

function currentCharacterObject() {
  const obj = {
    name: charName.value,
    persona: charPersona.value,
    setting: charSetting.value,
    first_message: charFirstMessage.value,
  };
  if (currentCharacterId) obj.id = currentCharacterId;
  return obj;
}

function buildPromptExtras() {
  const reminder = ($("charReminder")?.value || "").trim();
  const style = $("writingStyle")?.value || "roleplay";
  const styleLine =
    {
      roleplay: "",
      literary:
        "Write in literary prose: precise word choice, controlled rhythm, no filler.",
      cinematic:
        "Write cinematically: strong staging, brief punchy sentences, show only what matters.",
      terse:
        "Keep replies terse: short sentences, minimal narration, dialogue-forward.",
      lewd:
        "Adult scenes are explicit: name body parts and acts directly (breasts, nipples, cock, pussy, clit, ass, cum, and the like) - never euphemisms like member, flower, core, heat, or 'entered her'. All characters are adults.",
      "lewd-raw":
        "Adult scenes are graphic and unfiltered: direct anatomical and crude words, full physical detail, arousal sounds and scent, positions updated on every movement. All characters are adults. Never fade to black.",
      "lewd-story":
        "Write fully explicit adult story scenes, start to finish: sustained sexual narrative across the whole reply (build-up, acts, aftermath), direct anatomical vocabulary with no euphemisms, physical positions and contact updated on every significant movement, sounds, breath, scent, and interior feeling woven through action and dialogue. All characters are consenting adults. Never fade to black, never skip the scene, never write the user's lines.",
    }[style] || "";
  const n = parseInt($("replyLength")?.value || "0", 10) || 0;
  const lenLine = n > 0 ? "Keep each reply to about " + n + " paragraph(s)." : "";
  return {
    identity: userIdentityLine(),
    style: [styleLine, lenLine].filter(Boolean).join(" "),
    reminder,
  };
}

function characterPayload() {
  // Raw card only - the server composes identity/style/reminder from
  // prompt_extras (sent top-level with each request), so stored personas
  // never accumulate duplicates.
  return {
    name: substituteTemplates(charName.value),
    persona: substituteTemplates(charPersona.value),
    setting: substituteTemplates(charSetting.value),
    first_message: substituteTemplates(charFirstMessage.value),
  };
}

function applyCharacter(entry) {
  if (!entry) return;
  charName.value = entry.name || "";
  charPersona.value = entry.persona || "";
  charSetting.value = entry.setting || "";
  charFirstMessage.value = entry.first_message || "";
  const key = charName.value.trim();
  $("charReminder").value = key ? readStorage(REMINDERS_KEY, {})[key] || "" : "";
  $("charAvatarUrl").value = key ? readStorage(AVATARS_KEY, {})[key] || "" : "";
  currentCharacterId = entry.id || null;
  syncBanner();
  renderRoster();
  loadWorldInfoFor(charName.value.trim());
  renderGreeting();
  markCharacterClean();
}

function clearCharacterForm() {
  charName.value = "";
  charPersona.value = "";
  charSetting.value = "";
  charFirstMessage.value = "";
  currentCharacterId = null;
  syncBanner();
  renderRoster();
  loadWorldInfoFor("");
  renderGreeting();
  markCharacterClean();
}

// A card switch replaces every field, so guard edits that were never saved.
function characterFormSnapshot() {
  return ["charName", "charPersona", "charSetting", "charFirstMessage"]
    .map((id) => $(id).value)
    .join("\u0000");
}

function markCharacterClean() {
  characterBaseline = characterFormSnapshot();
}

function confirmDiscardCharacter() {
  if (characterFormSnapshot() === characterBaseline) return true;
  return confirm("Discard unsaved changes to this character?");
}

function renderRoster() {
  const activeName = charName.value.trim();
  rosterList.replaceChildren();
  characters.forEach((entry, index) => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "roster-item" + (entry.name === activeName && activeName ? " active" : "");
    if (entry.name === activeName && activeName) btn.setAttribute("aria-current", "true");
    btn.dataset.rosterIndex = String(index);
    const mono = document.createElement("span");
    mono.className = "monogram monogram-small";
    mono.setAttribute("aria-hidden", "true");
    mono.textContent = initials(entry.name);
    const text = document.createElement("span");
    text.className = "roster-text";
    const nm = document.createElement("span");
    nm.className = "roster-name";
    nm.textContent = entry.name || "Unnamed";
    const st = document.createElement("span");
    st.className = "roster-setting";
    st.textContent = entry.setting || "No setting";
    text.append(nm, st);
    btn.append(mono, text);
    btn.addEventListener("click", () => {
      if (!confirmDiscardCharacter()) return;
      hideError();
      applyCharacter(entry);
    });
    li.append(btn);
    rosterList.append(li);
  });
}

async function loadCharacters() {
  try {
    const resp = await fetch("/api/characters");
    if (!resp.ok) throw new Error("characters " + resp.status);
    const data = await resp.json();
    const list = Array.isArray(data.characters) ? data.characters : [];
    characters = list.length ? list : BUILTIN_ROSTER.slice();
    rosterNote.hidden = true;
    rosterNote.textContent = "";
  } catch (_) {
    characters = BUILTIN_ROSTER.slice();
    rosterNote.textContent = "The server has no character list. Showing the starter cards.";
    rosterNote.hidden = false;
  }
  renderRoster();
  if (characters.length && !charName.value.trim()) {
    applyCharacter(characters[0]);
  }
}

$("newCharacterBtn").addEventListener("click", () => {
  if (!confirmDiscardCharacter()) return;
  hideError();
  clearCharacterForm();
  charName.focus();
});

$("saveCharacterBtn").addEventListener("click", async () => {
  if (!charName.value.trim()) {
    showError("Name the character first.");
    charName.focus();
    return;
  }
  hideError();
  try {
    const resp = await fetch("/api/characters", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ character: currentCharacterObject() }),
    });
    if (!resp.ok) throw new Error("save character " + resp.status);
    const data = await resp.json();
    const saved = data.character || null;
    if (saved && saved.name) {
      currentCharacterId = saved.id || currentCharacterId;
      const at = characters.findIndex(
        (c) =>
          (saved.id && c.id === saved.id) ||
          c.name.toLowerCase() === String(saved.name).toLowerCase(),
      );
      if (at >= 0) characters[at] = saved;
      else characters.unshift(saved);
      renderRoster();
    } else {
      await loadCharacters();
    }
    loadWorldInfoFor(charName.value.trim());
    markCharacterClean();
  } catch (_) {
    showError(needsServerText("Saving characters"));
  }
});

$("deleteCharacterBtn").addEventListener("click", async () => {
  if (!currentCharacterId) {
    showError("This character isn't saved yet.");
    return;
  }
  if (
    !confirm(
      'Delete "' +
        (charName.value.trim() || "this character") +
        '"? This cannot be undone.',
    )
  ) {
    return;
  }
  hideError();
  try {
    const resp = await fetch("/api/characters/" + encodeURIComponent(currentCharacterId), {
      method: "DELETE",
    });
    if (!resp.ok) throw new Error("delete character " + resp.status);
    characters = characters.filter((c) => c.id !== currentCharacterId);
    clearCharacterForm();
    renderRoster();
  } catch (_) {
    showError(needsServerText("Deleting characters"));
  }
});

charName.addEventListener("input", () => {
  syncBanner();
  renderRoster();
});
charName.addEventListener("change", () => {
  loadWorldInfoFor(charName.value.trim());
});
charSetting.addEventListener("input", syncBanner);
charFirstMessage.addEventListener("input", renderGreeting);

// ------------------------------------------------------------------ presets

let presets = readStorage(PRESET_KEY, []);
if (!Array.isArray(presets)) presets = [];

function savePresets() {
  writeStorage(PRESET_KEY, presets);
}

function renderPresets() {
  const list = $("presetList");
  const note = $("presetNote");
  list.replaceChildren();
  note.hidden = presets.length > 0;
  presets.forEach((preset, index) => {
    const li = document.createElement("li");
    li.className = "preset-row";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-item";
    const nm = document.createElement("span");
    nm.className = "preset-name";
    nm.textContent = preset.name;
    const vals = document.createElement("span");
    vals.className = "preset-values";
    vals.textContent =
      preset.temp +
      " · " +
      preset.top_p +
      " · " +
      preset.min_p +
      " · " +
      preset.max_tokens;
    btn.append(nm, vals);
    btn.addEventListener("click", () => applySampler(preset));
    const del = makeButton("icon-btn", ICON_PATHS.x, "", "Delete preset " + preset.name);
    del.addEventListener("click", () => {
      presets.splice(index, 1);
      savePresets();
      renderPresets();
    });
    li.append(btn, del);
    list.append(li);
  });
}

$("savePresetBtn").addEventListener("click", () => {
  const nameInput = $("presetName");
  const name = nameInput.value.trim();
  if (!name) {
    showError("Give the preset a name first.");
    nameInput.focus();
    return;
  }
  hideError();
  const entry = Object.assign({ name }, readSampler());
  const at = presets.findIndex(
    (p) => p.name.toLowerCase() === name.toLowerCase(),
  );
  if (at >= 0) presets[at] = entry;
  else presets.push(entry);
  savePresets();
  renderPresets();
  nameInput.value = "";
});

// --------------------------------------------------------------- world info

let worldInfoStore = readStorage(WORLDINFO_KEY, {});
if (!worldInfoStore || typeof worldInfoStore !== "object") worldInfoStore = {};
let worldInfoName = "";
let worldInfoEntries = [];

function persistWorldInfo() {
  if (!worldInfoName) return;
  worldInfoStore[worldInfoName] = worldInfoEntries;
  writeStorage(WORLDINFO_KEY, worldInfoStore);
}

function loadWorldInfoFor(name) {
  worldInfoName = (name || "").trim();
  const stored = worldInfoName ? worldInfoStore[worldInfoName] : [];
  worldInfoEntries = Array.isArray(stored)
    ? stored.map((e) => ({
        keys: Array.isArray(e.keys) ? e.keys.slice() : [],
        content: e.content || "",
        enabled: e.enabled !== false,
      }))
    : [];
  renderWorldInfo();
}

function renderWorldInfo() {
  const list = $("worldInfoList");
  list.replaceChildren();
  worldInfoEntries.forEach((entry, index) => {
    const li = document.createElement("li");
    li.className = "worldinfo-entry";

    const keysInput = document.createElement("input");
    keysInput.type = "text";
    keysInput.className = "text-input";
    keysInput.placeholder = "Keys, comma separated";
    keysInput.setAttribute("aria-label", "World info keys");
    keysInput.value = entry.keys.join(", ");
    keysInput.addEventListener("input", () => {
      entry.keys = keysInput.value
        .split(",")
        .map((k) => k.trim())
        .filter(Boolean);
      persistWorldInfo();
    });

    const contentInput = document.createElement("textarea");
    contentInput.className = "text-input";
    contentInput.rows = 2;
    contentInput.placeholder = "World info text";
    contentInput.setAttribute("aria-label", "World info text");
    contentInput.value = entry.content;
    contentInput.addEventListener("input", () => {
      entry.content = contentInput.value;
      persistWorldInfo();
    });

    const enabledLabel = document.createElement("label");
    enabledLabel.className = "check-row";
    const enabledBox = document.createElement("input");
    enabledBox.type = "checkbox";
    enabledBox.checked = entry.enabled;
    enabledBox.setAttribute("aria-label", "World info enabled");
    enabledBox.addEventListener("change", () => {
      entry.enabled = enabledBox.checked;
      persistWorldInfo();
    });
    const enabledText = document.createElement("span");
    enabledText.textContent = "Enabled";
    enabledLabel.append(enabledBox, enabledText);

    const foot = document.createElement("div");
    foot.className = "wi-enabled-row";
    const del = makeButton("icon-btn", ICON_PATHS.x, "", "Delete world info entry");
    del.addEventListener("click", () => {
      worldInfoEntries.splice(index, 1);
      persistWorldInfo();
      renderWorldInfo();
    });
    foot.append(enabledLabel, del);

    li.append(keysInput, contentInput, foot);
    list.append(li);
  });
}

$("addWorldInfoBtn").addEventListener("click", () => {
  worldInfoEntries.push({ keys: [], content: "", enabled: true });
  persistWorldInfo();
  renderWorldInfo();
  const inputs = $("worldInfoList").querySelectorAll(".worldinfo-entry .text-input");
  if (inputs.length) inputs[inputs.length - 2].focus();
});

function collectWorldInfo() {
  return worldInfoEntries
    .filter((e) => e.enabled && e.content && e.content.trim())
    .map((e) => ({
      keys: e.keys.slice(),
      content: substituteTemplates(e.content),
      enabled: true,
    }));
}

// -------------------------------------------------------------- transcript

function makeEmptyState() {
  if (emptyClone) return emptyClone.cloneNode(true);
  const p = document.createElement("p");
  p.className = "empty-state";
  p.textContent = "No messages yet. Write the first line below";
  return p;
}

function clearEmptyState() {
  transcript
    .querySelectorAll(".empty-state, .greeting")
    .forEach((el) => el.remove());
}

function realMessages() {
  return Array.from(transcript.querySelectorAll(".msg:not(.greeting)"));
}

function removeAssistantActions() {
  transcript
    .querySelectorAll(".msg-actions.assistant-actions")
    .forEach((el) => el.remove());
}

// Signature move, half two: every entry is a dialogue box under a speaker
// name plate that re-identifies per speaker - the character's name for the
// assistant, "You" for the user.
function buildMessage(roleLabel, text, isUser) {
  const root = document.createElement("article");
  root.className = "msg" + (isUser ? " user" : " assistant");
  root.dataset.msgIndex = String(realMessages().length);

  const plate = document.createElement("div");
  plate.className = "msg-plate";
  const role = document.createElement("span");
  role.className = "msg-role";
  role.textContent = isUser ? "You" : roleLabel || "Assistant";
  plate.append(role);

  const box = document.createElement("div");
  box.className = "msg-box";
  const main = document.createElement("div");
  main.className = "msg-main";
  const body = document.createElement("div");
  body.className = "msg-body";
  body.textContent = text;
  main.append(body);
  box.append(main);

  if (isUser) {
    const wrap = document.createElement("div");
    wrap.className = "msg-actions user-actions";
    const editBtn = makeButton("btn btn-small", ICON_PATHS.pencil, "Edit");
    editBtn.addEventListener("click", () => {
      editUserMessage(root, text);
    });
    wrap.append(editBtn);
    main.append(wrap);
  }

  root.append(plate, box);
  return { root, main, body };
}

function addMessage(roleLabel, text, isUser) {
  clearEmptyState();
  if (!isUser) removeAssistantActions();
  const refs = buildMessage(roleLabel, text, isUser);
  transcript.append(refs.root);
  scrollTranscript(true);
  return refs;
}

function renderGreeting() {
  transcript.querySelectorAll(".greeting").forEach((el) => el.remove());
  const first = substituteTemplates(charFirstMessage.value).trim();
  if (!first || realMessages().length) return;
  const label = charName.value.trim() || "Assistant";
  // Scripted openings: [AI]: / [USER]: lines render as alternating bubbles.
  const parts = [];
  const marker = /^\[(ai|user)\]\s*:?\s*/i;
  let current = null;
  for (const line of first.split(/\r?\n/)) {
    const m = line.match(marker);
    if (m) {
      current = { who: m[1].toLowerCase(), lines: [line.slice(m[0].length)] };
      parts.push(current);
    } else if (current) {
      current.lines.push(line);
    } else {
      current = { who: "ai", lines: [line] };
      parts.push(current);
    }
  }
  const scripted = parts.length > 1;
  for (const part of scripted ? parts : [{ who: "ai", lines: first.split(/\r?\n/) }]) {
    const text = part.lines.join("\n").trim();
    if (!text) continue;
    const isUser = part.who === "user";
    const refs = buildMessage(isUser ? "You" : label, text, isUser);
    refs.root.classList.add("greeting");
    refs.root.removeAttribute("data-msg-index");
    transcript.append(refs.root);
  }
}

function addStatsNote(main, text) {
  const line = document.createElement("div");
  line.className = "msg-stats";
  line.textContent = text;
  main.append(line);
}

function addStats(main, stats) {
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
  main.append(line);
}

function attachAssistantActions(refs) {
  removeAssistantActions();
  const wrap = document.createElement("div");
  wrap.className = "msg-actions assistant-actions";

  const regenBtn = makeButton("btn btn-small", ICON_PATHS.refresh, "Regenerate");
  regenBtn.addEventListener("click", async () => {
    if (streaming || !sessionId) return;
    hideError();
    refs.main.querySelectorAll(".msg-stats").forEach((el) => el.remove());
    removeAssistantActions();
    refs.body.textContent = "";
    const ok = await streamReply(
      "/api/chat/regenerate",
      {
        session_id: sessionId,
        sampler: readSampler(),
        prompt_extras: buildPromptExtras(),
        worldinfo: collectWorldInfo(),
      },
      refs,
    );
    if (ok) attachAssistantActions(refs);
    messageInput.focus();
  });

  const contBtn = makeButton("btn btn-small", ICON_PATHS.play, "Continue");
  contBtn.addEventListener("click", async () => {
    if (streaming || !sessionId) return;
    hideError();
    refs.main.querySelectorAll(".msg-stats").forEach((el) => el.remove());
    removeAssistantActions();
    const ok = await streamReply(
      "/api/chat/continue",
      {
        session_id: sessionId,
        sampler: readSampler(),
        prompt_extras: buildPromptExtras(),
        worldinfo: collectWorldInfo(),
      },
      refs,
    );
    if (ok) attachAssistantActions(refs);
    messageInput.focus();
  });

  wrap.append(regenBtn, contBtn);
  refs.main.append(wrap);
  updateControls();
}

function rebuildTranscript(messages, assistantLabel) {
  transcript.replaceChildren();
  let lastAssistant = null;
  (messages || []).forEach((m) => {
    const role = String(m.role || "");
    const isUser = /^user|^you$/i.test(role);
    const label = isUser ? "You" : assistantLabel || role || "Assistant";
    const refs = buildMessage(label, m.content != null ? m.content : m.text || "", isUser);
    if (!isUser) {
      lastAssistant = refs;
    }
    transcript.append(refs.root);
  });
  if (lastAssistant) attachAssistantActions(lastAssistant);
  if (!realMessages().length) {
    transcript.append(makeEmptyState());
    renderGreeting();
  }
  reindexMessages();
  scrollTranscript(true);
}

function reindexMessages() {
  realMessages().forEach((el, i) => {
    el.dataset.msgIndex = String(i);
  });
}

async function editUserMessage(root, text) {
  const idx = parseInt(root.dataset.msgIndex || "0", 10);
  messageInput.value = text;
  updateControls();
  if (!sessionId) {
    showError("This line is in the message box. Send it to continue.");
    messageInput.focus();
    return;
  }
  try {
    const resp = await fetch("/api/chat/truncate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, keep_messages: idx }),
    });
    if (!resp.ok) throw new Error("truncate " + resp.status);
    const data = await resp.json();
    const kept = Array.isArray(data.messages) ? data.messages : null;
    if (kept) {
      rebuildTranscript(kept, charName.value.trim() || "Assistant");
    } else {
      truncateDomFrom(idx);
    }
    hideError();
  } catch (_) {
    truncateDomFrom(idx);
    showError(
      needsServerText("Editing earlier lines") + " The line is in the message box.",
    );
  }
  messageInput.value = text;
  updateControls();
  messageInput.focus();
}

function truncateDomFrom(idx) {
  realMessages().forEach((el, i) => {
    if (i >= idx) el.remove();
  });
  if (!realMessages().length && !transcript.querySelector(".empty-state")) {
    transcript.prepend(makeEmptyState());
  }
  reindexMessages();
  renderGreeting();
}

// Every chip inserts at the cursor, whether it starts a scene or nudges one.
function insertIntoComposer(text) {
  const start = messageInput.selectionStart ?? messageInput.value.length;
  const end = messageInput.selectionEnd ?? start;
  messageInput.value =
    messageInput.value.slice(0, start) + text + messageInput.value.slice(end);
  messageInput.focus();
  messageInput.selectionStart = messageInput.selectionEnd = start + text.length;
  updateControls();
}

transcript.addEventListener("click", (event) => {
  const chip = event.target.closest ? event.target.closest(".chip") : null;
  if (!chip || !chip.dataset.opener) return;
  insertIntoComposer(chip.dataset.opener);
});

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

function stopStreaming() {
  stoppedByUser = true;
  if (controller) controller.abort();
}

async function streamReply(url, payload, refs) {
  streaming = true;
  stoppedByUser = false;
  controller = new AbortController();
  refs.root.classList.add("streaming");
  updateControls();
  liveRate.textContent = "streaming";
  let finished = false;
  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (!resp.ok) {
      let detail = "The server returned " + resp.status + ".";
      try {
        const err = await resp.json();
        if (err && err.error) detail = String(err.error);
      } catch (_) {}
      throw new Error(detail);
    }
    if (!resp.body) throw new Error("This browser can't stream replies. Try a current Chrome, Firefox or Edge.");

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
          refs.body.textContent += ev.data.text;
          scrollTranscript(false);
        } else if (ev.name === "done") {
          if (typeof ev.data.reply === "string") {
            refs.body.textContent = ev.data.reply;
          }
          if (ev.data.session_id) sessionId = String(ev.data.session_id);
          if (ev.data.stats) {
            addStats(refs.main, ev.data.stats);
            liveRate.textContent =
              Number(ev.data.stats.tok_per_sec || 0).toFixed(1) + " tok/s";
            updateContext(ev.data.stats);
          }
          finished = true;
        } else if (ev.name === "error") {
          throw new Error(String(ev.data.message || "Generation failed."));
        }
      }
      if (finished) break;
    }
    if (!finished) {
      throw new Error("The stream ended before the reply finished. Try again.");
    }
    return true;
  } catch (err) {
    if (stoppedByUser || (err && err.name === "AbortError")) {
      showError("Stopped. The partial reply stays in the chat.");
      addStatsNote(refs.main, "stream closed");
    } else {
      showError(
        err && err.message
          ? String(err.message)
          : "The request failed. Check the server and try again.",
      );
    }
    return false;
  } finally {
    refs.root.classList.remove("streaming");
    streaming = false;
    controller = null;
    updateControls();
  }
}

async function sendMessage() {
  if (streaming) return;
  const text = messageInput.value.trim();
  if (!text) return;

  hideError();
  const assistantLabel = charName.value.trim() || "Assistant";
  addMessage("You", text, true);
  const assistant = addMessage(assistantLabel, "", false);
  const userText = messageInput.value.trim();
  messageInput.value = "";

  const payload = {
    session_id: sessionId,
    character: characterPayload(),
    message: userText,
    sampler: readSampler(),
    worldinfo: collectWorldInfo(),
    prompt_extras: buildPromptExtras(),
  };

  const ok = await streamReply("/api/chat", payload, assistant);
  if (ok) {
    attachAssistantActions(assistant);
    refreshSessions();
  }
  messageInput.focus();
}

stopBtn.addEventListener("click", stopStreaming);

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

// ----------------------------------------------------------------- sessions

// Signature move, half one: chat history as VN save-slot cards - slot
// number, character monogram, title, line count and timestamp.
function formatSlotTime(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n <= 0) return "";
  const date = new Date(n);
  if (Number.isNaN(date.getTime())) return "";
  const now = new Date();
  if (date.toDateString() === now.toDateString()) {
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }
  const sameYear = date.getFullYear() === now.getFullYear();
  return date.toLocaleDateString(
    [],
    sameYear
      ? { month: "short", day: "numeric" }
      : { month: "short", day: "numeric", year: "numeric" },
  );
}

function renderSessions() {
  sessionList.replaceChildren();
  const countEl = $("sessionsCount");
  if (countEl) countEl.textContent = sessionsCache.length ? String(sessionsCache.length) : "";
  if (!sessionsCache.length) {
    const li = document.createElement("li");
    li.className = "session-empty";
    li.textContent = "No save slots yet";
    sessionList.append(li);
    return;
  }
  sessionsCache.forEach((s, index) => {
    const li = document.createElement("li");
    li.className = "slot-row";

    const btn = document.createElement("button");
    btn.type = "button";
    const active = String(s.id) === String(sessionId || "");
    btn.className = "session-item" + (active ? " active" : "");
    if (active) btn.setAttribute("aria-current", "true");

    const no = document.createElement("span");
    no.className = "slot-no";
    no.setAttribute("aria-hidden", "true");
    no.textContent = String(index + 1).padStart(2, "0");

    const mono = document.createElement("span");
    mono.className = "monogram monogram-small slot-mono";
    mono.setAttribute("aria-hidden", "true");
    mono.textContent = initials(s.name || "Untitled");

    const text = document.createElement("span");
    text.className = "slot-text";
    const nm = document.createElement("span");
    nm.className = "session-name";
    nm.textContent = s.name || "Untitled chat";
    const meta = document.createElement("span");
    meta.className = "slot-meta";
    const count = document.createElement("span");
    count.className = "session-count";
    const lines = Number(s.messages != null ? s.messages : 0) || 0;
    count.textContent = lines + (lines === 1 ? " line" : " lines");
    meta.append(no, count);
    const time = formatSlotTime(s.updated_ms);
    if (time) {
      const t = document.createElement("span");
      t.className = "slot-time";
      t.textContent = time;
      meta.append(t);
    }
    text.append(nm, meta);
    btn.append(mono, text);
    btn.addEventListener("click", () => loadSession(s.id));

    const del = makeButton("icon-btn slot-del", ICON_PATHS.x, "", "Delete chat " + (s.name || ""));
    del.addEventListener("click", async (event) => {
      event.stopPropagation();
      await deleteSession(s.id, s.name || "Untitled chat");
    });

    li.append(btn, del);
    sessionList.append(li);
  });
}

async function loadSessions() {
  try {
    const resp = await fetch("/api/sessions");
    if (!resp.ok) throw new Error("sessions " + resp.status);
    const data = await resp.json();
    sessionsCache = Array.isArray(data.sessions) ? data.sessions : [];
    sessionsNote.hidden = true;
    sessionsNote.textContent = "";
  } catch (_) {
    sessionsCache = [];
    sessionsNote.textContent = "Could not load chats. Check that the server is running.";
    sessionsNote.hidden = false;
  }
  renderSessions();
}

function refreshSessions() {
  loadSessions();
}

async function deleteSession(id, name) {
  if (
    !confirm(
      'Delete "' + (name || "this chat") + '"? This cannot be undone.',
    )
  ) {
    return;
  }
  try {
    const resp = await fetch("/api/session/" + encodeURIComponent(id), {
      method: "DELETE",
    });
    if (!resp.ok) throw new Error("delete session " + resp.status);
    if (String(id) === String(sessionId || "")) {
      resetSessionLocal();
    }
    await loadSessions();
  } catch (_) {
    showError(needsServerText("Deleting chats"));
  }
}

async function loadSession(id) {
  if (streaming) return;
  hideError();
  try {
    const resp = await fetch("/api/session/" + encodeURIComponent(id));
    if (!resp.ok) throw new Error("session " + resp.status);
    const data = await resp.json();
    sessionId = String(data.id != null ? data.id : id);
    if (data.character) {
      applyCharacter({
        id: data.character.id || null,
        name: data.character.name || "",
        persona: data.character.persona || "",
        setting: data.character.setting || "",
        first_message: data.character.first_message || "",
      });
    }
    if (data.sampler) applySampler(data.sampler);
    rebuildTranscript(
      Array.isArray(data.messages) ? data.messages : [],
      charName.value.trim() || "Assistant",
    );
    renderSessions();
  } catch (_) {
    showError(needsServerText("Loading chats"));
  }
}

function resetSessionLocal() {
  sessionId = null;
  transcript.replaceChildren(makeEmptyState());
  renderGreeting();
  hideError();
  liveRate.textContent = "— tok/s";
  lastCtxUsed = 0;
  updateContextMeter();
  updateControls();
  renderSessions();
}

newChatBtn.addEventListener("click", async () => {
  if (
    realMessages().length > 0 &&
    !confirm("Start a new chat? The current one is cleared from its save slot.")
  ) {
    return;
  }
  if (controller) stopStreaming();
  const sid = sessionId;
  resetSessionLocal();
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
  refreshSessions();
  messageInput.focus();
});

// -------------------------------------------------------------- export/import

function collectTranscriptData() {
  return realMessages().map((el) => {
    const isUser = el.classList.contains("user");
    const body = el.querySelector(".msg-body");
    return {
      role: isUser ? "user" : "assistant",
      content: body ? body.textContent : "",
    };
  });
}

function downloadFile(filename, text, type) {
  const blob = new Blob([text], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 800);
}

$("exportJsonBtn").addEventListener("click", () => {
  const messages = collectTranscriptData();
  if (!messages.length) {
    showError("No messages to export yet");
    return;
  }
  hideError();
  const data = {
    format: "rpchat-export-v1",
    character: characterPayload(),
    messages,
  };
  downloadFile("rpchat-chat.json", JSON.stringify(data, null, 2), "application/json");
});

$("exportTxtBtn").addEventListener("click", () => {
  const messages = collectTranscriptData();
  if (!messages.length) {
    showError("No messages to export yet");
    return;
  }
  hideError();
  const assistantLabel = charName.value.trim() || "Assistant";
  const text =
    messages
      .map((m) => (m.role === "user" ? "You" : assistantLabel) + ": " + m.content)
      .join("\n\n") + "\n";
  downloadFile("rpchat-chat.txt", text, "text/plain");
});

function pickFile(inputId) {
  $(inputId).click();
}

$("importChatBtn").addEventListener("click", () => pickFile("importChatInput"));
$("importCharacterBtn").addEventListener("click", () =>
  pickFile("importCharacterInput"),
);

function firstField(obj, names) {
  for (const name of names) {
    if (obj && obj[name] != null && String(obj[name]) !== "") return String(obj[name]);
  }
  return "";
}

function characterFromImported(data) {
  let src =
    data && typeof data.character === "object" && data.character
      ? data.character
      : data;
  if (
    src &&
    typeof src === "object" &&
    src.data &&
    typeof src.data === "object" &&
    (src.spec != null || src.name == null)
  ) {
    src = src.data; // chara_card_v2 wraps the card in `data`
  }
  if (!src || typeof src !== "object") return null;
  return {
    id: src.id || null,
    name: firstField(src, ["name", "char_name", "character_name"]),
    persona: firstField(src, [
      "persona",
      "personality",
      "description",
      "desc",
    ]),
    setting: firstField(src, ["setting", "scenario", "world", "context"]),
    first_message: firstField(src, [
      "first_message",
      "first_mes",
      "firstMessage",
      "greeting",
      "opening",
    ]),
  };
}

async function readJsonFile(file) {
  const text = await file.text();
  return JSON.parse(text);
}

$("importCharacterInput").addEventListener("change", async (event) => {
  const file = event.target.files && event.target.files[0];
  event.target.value = "";
  if (!file) return;
  try {
    const data = await readJsonFile(file);
    const entry = characterFromImported(data);
    if (!entry || (!entry.name && !entry.persona)) {
      throw new Error("not a character");
    }
    hideError();
    applyCharacter(entry);
  } catch (_) {
    showError("That file does not look like a character card");
  }
});

$("importChatInput").addEventListener("change", async (event) => {
  const file = event.target.files && event.target.files[0];
  event.target.value = "";
  if (!file) return;
  try {
    const text = await file.text();
    let data;
    if (/\.jsonl$/i.test(file.name || "")) {
      // TavernAI-style chat log: one JSON message per line.
      const messages = text
        .split(/\r?\n/)
        .filter((l) => l.trim())
        .map((line) => {
          const m = JSON.parse(line);
          return {
            role: m.is_user ? "user" : "assistant",
            content: String(m.mes != null ? m.mes : m.content || ""),
          };
        });
      data = { messages };
    } else {
      data = JSON.parse(text);
    }
    const entry = characterFromImported(data) || {
      name: "",
      persona: "",
      setting: "",
      first_message: "",
    };
    const rawMessages =
      (data && (data.messages || data.chat || data.history)) || [];
    const messages = (Array.isArray(rawMessages) ? rawMessages : []).map((m) => ({
      role: String(m.role || "assistant"),
      content: m.content != null ? String(m.content) : String(m.text || ""),
    }));
    const resp = await fetch("/api/session/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        character: {
          name: entry.name,
          persona: entry.persona,
          setting: entry.setting,
          first_message: entry.first_message,
        },
        messages,
      }),
    });
    if (!resp.ok) throw new Error("import chat " + resp.status);
    const result = await resp.json();
    hideError();
    if (result.session_id) {
      await loadSession(result.session_id);
      refreshSessions();
    }
  } catch (_) {
    showError(needsServerText("Importing chats"));
  }
});

// ---------------------------------------------------------- settings modal

const settingsTabs = Array.from(settingsModal.querySelectorAll('[role="tab"]'));
const settingsPanels = settingsTabs.map((tab) => $(tab.getAttribute("aria-controls")));

function selectSettingsTab(tab, focus) {
  settingsTabs.forEach((t, i) => {
    const selected = t === tab;
    t.setAttribute("aria-selected", selected ? "true" : "false");
    t.tabIndex = selected ? 0 : -1;
    if (settingsPanels[i]) settingsPanels[i].hidden = !selected;
  });
  if (focus) tab.focus();
}

settingsTabs.forEach((tab, i) => {
  tab.addEventListener("click", () => selectSettingsTab(tab, false));
  tab.addEventListener("keydown", (event) => {
    let next = null;
    if (event.key === "ArrowRight") next = settingsTabs[(i + 1) % settingsTabs.length];
    else if (event.key === "ArrowLeft") next = settingsTabs[(i - 1 + settingsTabs.length) % settingsTabs.length];
    else if (event.key === "Home") next = settingsTabs[0];
    else if (event.key === "End") next = settingsTabs[settingsTabs.length - 1];
    if (next) {
      event.preventDefault();
      selectSettingsTab(next, true);
    }
  });
});

function openSettings() {
  if (!settingsModal.open) settingsModal.showModal();
  const active =
    settingsTabs.find((t) => t.getAttribute("aria-selected") === "true") ||
    settingsTabs[0];
  selectSettingsTab(active, true);
}

settingsBtn.addEventListener("click", openSettings);
$("settingsClose").addEventListener("click", () => settingsModal.close());
settingsModal.addEventListener("click", (event) => {
  if (event.target === settingsModal) settingsModal.close();
});
settingsModal.addEventListener("close", () => settingsBtn.focus());

selectSettingsTab(settingsTabs[0], false);

// --------------------------------------------------------------- shortcuts

const shortcutsBtn = $("shortcutsBtn");
const shortcutsPopover = $("shortcutsPopover");

function setShortcutsOpen(open, restoreFocus) {
  shortcutsPopover.hidden = !open;
  shortcutsBtn.setAttribute("aria-expanded", String(open));
  if (open) $("shortcutsClose").focus();
  else if (restoreFocus) shortcutsBtn.focus();
}

function toggleShortcuts() {
  setShortcutsOpen(shortcutsPopover.hidden, false);
}

shortcutsBtn.addEventListener("click", toggleShortcuts);
$("shortcutsClose").addEventListener("click", () => {
  setShortcutsOpen(false, true);
});

document.addEventListener("keydown", (event) => {
  // The settings dialog owns Esc and focus while it is open.
  if (settingsModal.open) return;
  if (event.key === "Escape") {
    if (!shortcutsPopover.hidden) {
      setShortcutsOpen(false, true);
      return;
    }
    if (streaming) stopStreaming();
    return;
  }
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    messageInput.focus();
    return;
  }
  if (event.key === "?") {
    const tag = (document.activeElement && document.activeElement.tagName) || "";
    if (!/INPUT|TEXTAREA|SELECT/.test(tag)) {
      event.preventDefault();
      toggleShortcuts();
    }
  }
});

// ------------------------------------------------------------------- init

applyDisplayPrefs();
renderPresets();
characters = BUILTIN_ROSTER.slice();
renderRoster();
syncBanner();
loadWorldInfoFor("");
loadHealth();
loadCharacters();
loadSessions();
updateControls();
messageInput.focus({ preventScroll: true });

// ------------------------------------------------- character AI helper
function extractJson(text) {
  const s = String(text || "").replace(/```(?:json)?/gi, "");
  let start = s.indexOf("{");
  while (start >= 0) {
    let depth = 0;
    let inString = false;
    let esc = false;
    for (let i = start; i < s.length; i++) {
      const ch = s[i];
      if (inString) {
        if (esc) esc = false;
        else if (ch === "\\") esc = true;
        else if (ch === '"') inString = false;
        continue;
      }
      if (ch === '"') inString = true;
      else if (ch === "{") depth++;
      else if (ch === "}") {
        depth--;
        if (depth === 0) {
          const raw = s.slice(start, i + 1);
          for (const candidate of [raw, repairJson(raw)]) {
            try {
              return JSON.parse(candidate);
            } catch (_) {}
          }
          break;
        }
      }
    }
    if (depth > 0) {
      const tail = s.slice(start);
      for (const candidate of [tail + "}", repairJson(tail) + "}"]) {
        try {
          return JSON.parse(candidate);
        } catch (_) {}
      }
    }
    start = s.indexOf("{", start + 1);
  }
  return null;
}

function repairJson(raw) {
  let out = raw;
  // raw newlines/tabs inside string literals become escapes
  let fixed = "";
  let inString = false;
  let esc = false;
  for (const ch of out) {
    if (inString) {
      if (esc) {
        fixed += ch;
        esc = false;
        continue;
      }
      if (ch === "\\") {
        fixed += ch;
        esc = true;
        continue;
      }
      if (ch === '"') {
        inString = false;
        fixed += ch;
        continue;
      }
      if (ch === "\n") fixed += "\\n";
      else if (ch === "\r") fixed += "";
      else if (ch === "\t") fixed += "\\t";
      else fixed += ch;
      continue;
    }
    if (ch === '"') inString = true;
    fixed += ch;
  }
  // trailing commas before closers
  return fixed.replace(/,\s*([}\]])/g, "$1");
}

async function generateOnce(prompt, system, maxTokens) {
  const res = await fetch("/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt,
      system,
      max_tokens: maxTokens,
      sampler: Object.assign(readSampler(), { max_tokens: maxTokens }),
    }),
  });
  if (res.status === 404 || res.status === 405) {
    const err = new Error("AI drafting needs a newer server version.");
    err.needsServer = true;
    throw err;
  }
  if (!res.ok) {
    let detail = "HTTP " + res.status;
    try {
      const eb = await res.json();
      if (eb && (eb.error || eb.message)) detail = String(eb.error || eb.message);
    } catch (_) {}
    throw new Error(detail);
  }
  const data = await res.json();
  return String(data.reply || "");
}

async function characterHelper(mode) {
  const note = $("characterHelperNote");
  const fields = {
    name: $("charName").value.trim(),
    persona: $("charPersona").value.trim(),
    setting: $("charSetting").value.trim(),
    first_message: $("charFirstMessage").value.trim(),
  };
  const system =
    "You are a roleplay character designer. Output raw JSON only - no markdown, no fences, no prose. Keys: name, persona, setting, first_message.";
  const steer = ($("characterSteer")?.value || "").trim();
  const steerLine = steer ? "\nDirection: " + steer : "";
  const anyField =
    fields.name || fields.persona || fields.setting || fields.first_message;
  const prompt =
    mode === "improve"
      ? "Improve this roleplay character in the given direction. Keep its identity but make everything richer and more specific." +
        steerLine +
        "\nCurrent: " +
        JSON.stringify(fields)
      : anyField
        ? "This roleplay character is a work in progress. Keep every detail the author already wrote, improve it where it can be sharper, and fill EVERY empty field with rich, specific content that fits the rest." +
          steerLine +
          "\nCurrent: " +
          JSON.stringify(fields)
        : "Invent a completely original roleplay character, nothing constrained." +
          steerLine +
          ". Make it specific and alive, not generic.";
  note.hidden = false;
  note.textContent = "Drafting with the local model…";
  const gBtn = $("generateCharacterBtn");
  const iBtn = $("improveCharacterBtn");
  if (gBtn) gBtn.disabled = true;
  if (iBtn) iBtn.disabled = true;
  try {
    let card = extractJson(await generateOnce(prompt, system, 384));
    if (!card) {
      note.textContent = "The draft came back malformed. Retrying with a stricter prompt…";
      card = extractJson(
        await generateOnce(
          prompt + "\nReply with ONLY the JSON object, starting with { and ending with }.",
          system,
          384,
        ),
      );
    }
    if (!card) throw new Error("no JSON in reply");
    // Second pass: critique and expand the draft - the practical stand-in
    // for a thinking model, which this non-thinking GGUF cannot be.
    note.textContent = "Refining the draft…";
    const refine =
      "Refine this roleplay character. Keep every fact. Rules: persona 120-160 words - who they are, how they speak, what they want, one contradiction, one quoted example line; setting 2-3 concrete sentences; first_message 3-5 sentences with action and dialogue. Reply with ONLY the JSON.\nDraft: " +
      JSON.stringify(card);
    const refined = extractJson(await generateOnce(refine, system, 512));
    const merged = Object.assign({}, card, refined || {});
    // Third pass: if the persona is still thin, expand ONLY it and keep
    // everything else from the merged card (the "doesn't touch persona"
    // failure this targets).
    const words = (t) => String(t || "").split(/\s+/).filter(Boolean).length;
    if (words(merged.persona) < 100) {
      note.textContent = "Deepening the persona…";
      const expand =
        "Rewrite ONLY the persona of this roleplay character as 120-160 words: who they are, how they speak, what they want, one contradiction, one quoted example line of dialogue. Reply with ONLY the JSON {\"persona\": \"...\"}, nothing else.\nCharacter: " +
        JSON.stringify({ name: merged.name, persona: merged.persona, setting: merged.setting });
      const deeper = extractJson(await generateOnce(expand, system, 320));
      if (deeper && words(deeper.persona) > words(merged.persona)) {
        merged.persona = deeper.persona;
      }
    }
    if (merged.name) $("charName").value = merged.name;
    if (merged.persona) $("charPersona").value = merged.persona;
    if (merged.setting) $("charSetting").value = merged.setting;
    if (merged.first_message) $("charFirstMessage").value = merged.first_message;
    syncBanner();
    renderGreeting();
    renderRoster();
    note.textContent = "Drafted and refined. Review it, then Save.";
  } catch (err) {
    note.textContent =
      err && err.needsServer
        ? err.message
        : "The draft failed: " + (err && err.message ? err.message : err);
  } finally {
    if (gBtn) gBtn.disabled = false;
    syncImproveGate();
  }
}
$("generateCharacterBtn").addEventListener("click", () => characterHelper("generate"));
$("improveCharacterBtn").addEventListener("click", () => characterHelper("improve"));

// Improve only makes sense with a direction: gate it on the steer field.
function syncImproveGate() {
  const btn = $("improveCharacterBtn");
  const steer = $("characterSteer");
  if (!btn || !steer) return;
  const hasDirection = !!steer.value.trim();
  btn.disabled = !hasDirection;
  btn.title = hasDirection
    ? "Let the local model sharpen the current fields in that direction"
    : "Type a direction first: colder, lewder, more playful…";
}
$("characterSteer").addEventListener("input", syncImproveGate);
syncImproveGate();

// ------------------------------- character extras (reminder, avatar, style)

$("charReminder").addEventListener("input", (e) => {
  const key = charName.value.trim();
  if (!key) return;
  const map = readStorage(REMINDERS_KEY, {});
  map[key] = e.target.value;
  writeStorage(REMINDERS_KEY, map);
});

$("charAvatarUrl").addEventListener("input", (e) => {
  const key = charName.value.trim();
  if (!key) return;
  const map = readStorage(AVATARS_KEY, {});
  map[key] = e.target.value.trim();
  writeStorage(AVATARS_KEY, map);
  syncBanner();
});

// Reply length is a friendly face for max tokens (roughly 110 tokens a paragraph).
$("replyLength").addEventListener("change", (e) => {
  const n = parseInt(e.target.value, 10) || 0;
  if (n > 0) {
    $("maxTokens").value = String(n * 110);
    $("maxTokens").dispatchEvent(new Event("change", { bubbles: true }));
  }
});

// Lorebook import: one fact per line; keys guessed from the line, entries
// start disabled so an import never silently changes the prompt.
$("importLorebookBtn").addEventListener("click", () => pickFile("importLorebookInput"));
$("importLorebookInput").addEventListener("change", async (event) => {
  const file = event.target.files && event.target.files[0];
  event.target.value = "";
  if (!file) return;
  const text = await file.text();
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  for (const line of lines) {
    const words = Array.from(
      new Set((line.toLowerCase().match(/[a-z][a-z'-]{3,}/g) || []).slice(0, 6)),
    ).slice(0, 2);
    worldInfoEntries.push({ keys: words, content: line, enabled: false });
  }
  persistWorldInfo();
  renderWorldInfo();
});

// Quick insert chips above the composer.
document.querySelectorAll(".composer-shortcuts .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    insertIntoComposer(chip.dataset.insert || "");
  });
});

// ------------------------------------------------------------ data management

function dataNote(text) {
  const note = $("dataNote");
  note.hidden = false;
  note.textContent = text;
}

function showShutdownScreen() {
  document.body.replaceChildren();
  const screen = document.createElement("div");
  screen.className = "shutdown-screen";
  const title = document.createElement("h1");
  title.textContent = "Chat closed";
  const note = document.createElement("p");
  note.textContent = "The server has shut down. You can close this tab.";
  screen.append(title, note);
  document.body.append(screen);
}

$("clearChatsBtn").addEventListener("click", async () => {
  if (!confirm("Delete every chat? This cannot be undone.")) return;
  try {
    const res = await fetch("/api/sessions");
    const data = await res.json();
    for (const s of data.sessions || []) {
      await fetch("/api/session/" + encodeURIComponent(s.id), { method: "DELETE" });
    }
    dataNote("All chats deleted. Reloading…");
    setTimeout(() => location.reload(), 600);
  } catch (_) {
    dataNote("Could not clear chats.");
  }
});

$("clearCharactersBtn").addEventListener("click", async () => {
  if (!confirm("Delete every saved character? This cannot be undone.")) return;
  try {
    const res = await fetch("/api/characters");
    const data = await res.json();
    for (const c of data.characters || []) {
      await fetch("/api/characters/" + encodeURIComponent(c.id), { method: "DELETE" });
    }
    dataNote("All characters deleted. Reloading…");
    setTimeout(() => location.reload(), 600);
  } catch (_) {
    dataNote("Could not clear characters.");
  }
});

$("clearLocalBtn").addEventListener("click", () => {
  if (!confirm("Clear this browser's local data? Presets, world info, theme and your profile go with it.")) return;
  Object.keys(localStorage)
    .filter((k) => k.startsWith("rpchat."))
    .forEach((k) => localStorage.removeItem(k));
  dataNote("Local data cleared. Reloading…");
  setTimeout(() => location.reload(), 600);
});

$("shutdownTopBtn").addEventListener("click", async () => {
  if (!confirm("Shut down the app server? A reply that is still streaming will be lost.")) return;
  try {
    await fetch("/api/shutdown", { method: "POST" });
  } catch (_) {}
  showShutdownScreen();
});

// ------------------------------------------------------------- sticky sampler
// General RP defaults (repeat 1.1, last n 128, DRY 0.8) - model-agnostic;
// every change is saved here and restored at load.
const SAMPLER_KEY = "rpchat.sampler.v1";
const savedSampler = readStorage(SAMPLER_KEY, null);
if (savedSampler) applySampler(savedSampler);
document.querySelectorAll("#samplerPanel input").forEach((el) => {
  el.addEventListener("change", () => writeStorage(SAMPLER_KEY, readSampler()));
});
