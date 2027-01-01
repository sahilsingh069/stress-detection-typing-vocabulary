"use strict";

importScripts("recent.js");

const DAY = 86400000;
const DEFAULTS = { history: [], lastResult: null, saveSites: false, savePages: true, personalize: false };
const LEVELS = ["Low", "Medium", "High"];
const local = chrome.storage.local;
const session = chrome.storage.session;

// A burst, a deletion and the expiry alarm can all arrive at once. Serialize
// read-modify-write operations so an older snapshot cannot undo a deletion.
let queue = local.setAccessLevel({ accessLevel: "TRUSTED_CONTEXTS" });
function enqueue(fn) {
  const job = queue.then(fn);
  queue = job.catch(() => console.warn("Cadence could not complete a local operation."));
  return job;
}

chrome.runtime.onInstalled.addListener(({ reason }) => enqueue(async () => {
  // Retire preferences from earlier versions while preserving saved readings.
  await local.remove(["enabled", "pausedSites", "nudges", "lastNudge", "lastNudgeBand",
    "highOnly", "repeatMinutes"]);
  await refresh();
  if (reason === "install") await chrome.tabs.create({ url: "dashboard.html" });
}));
chrome.runtime.onStartup.addListener(() => enqueue(refresh));
chrome.alarms.onAlarm.addListener(({ name }) => {
  if (name === "refresh-level") enqueue(refresh);
});
chrome.tabs.onRemoved.addListener(id => enqueue(() => forget(id)));
// Also drop a grant on reload if the old document was discarded without pagehide.
chrome.tabs.onUpdated.addListener((id, change) => {
  if (change.status === "loading") enqueue(async () => {
    const doc = (await session.get(String(id)))[id]?.doc;
    if (doc && !await sendToPage(id, doc, "status").catch(() => false)) await forget(id);
  });
});

function prune(history, now) {
  return history.filter(h => h.t > now - 30 * DAY && h.t <= now).slice(-5000);
}

async function refresh() {
  const s = await local.get(DEFAULTS);
  const now = Date.now();
  const history = prune(s.history, now);
  const lastResult = history.at(-1)?.t === s.lastResult?.t ? s.lastResult : null;
  if (history.length !== s.history.length || lastResult !== s.lastResult) {
    await local.set({ history, lastResult });
  }
  let expiry = history.length ? history[0].t + 30 * DAY : Infinity;
  const active = await session.get(null);
  for (const [key, state] of Object.entries(active)) {
    if (!state.doc) continue;
    let reading = state.reading;
    if (reading?.saved && !history.some(h => h.t === reading.t)) reading = null;
    const level = reading && StressRecent.latest([reading], now);
    if (!level && state.reading) await session.set({ [key]: { doc: state.doc } });
    if (level) expiry = Math.min(expiry, reading.t + StressRecent.WINDOW_MS);
    await render(Number(key), level, reading?.live);
  }
  if (Number.isFinite(expiry)) await chrome.alarms.create("refresh-level", { when: expiry + 1000 });
  else await chrome.alarms.clear("refresh-level");
}

async function render(tabId, level, live = false, active = true) {
  const title = level ? `Cadence · ${level.label} signal · ${level.score}/100`
    : active ? "Cadence · Waiting for context" : "Cadence";
  const icon = level
    ? { imageData: Object.fromEntries([16, 20, 24, 32, 40, 48].map(size =>
      [size, StressRecent.icon(level.label, size)])) }
    : { path: chrome.runtime.getManifest().action.default_icon };
  try {
    if (level) await chrome.action.setBadgeBackgroundColor({ tabId, color: level.color });
    await Promise.all([
      chrome.action.setIcon({ ...icon, tabId }),
      chrome.action.setBadgeText({ tabId, text: level?.text || "" }),
      chrome.action.setTitle({ tabId, title: live ? title + " · Live preview" : title }),
    ]);
  } catch (error) {
    if (await chrome.tabs.get(tabId).catch(() => null)) throw error;
  }
}

async function show(id, doc, reading) {
  await session.set({ [id]: { doc, reading } });
  await render(id, reading && StressRecent.latest([reading]), reading?.live);
  if (reading) {
    const when = reading.t + StressRecent.WINDOW_MS + 1000;
    const alarm = await chrome.alarms.get("refresh-level");
    if (!alarm || alarm.scheduledTime > when) await chrome.alarms.create("refresh-level", { when });
  }
}

async function forget(id) {
  const key = String(id);
  const state = (await session.get(key))[key];
  if (!state) return;
  await session.remove(key);
  await render(id, null, false, false);
  return state.doc;
}

// Whitelist the numeric model outputs. Never persist a message or DOM data.
function modelPart(part) {
  if (!part) return null;
  const probs = Object.fromEntries(LEVELS.map(l => [l, part.probs[l]]));
  const values = Object.values(probs);
  if (values.some(p => !Number.isFinite(p) || p < 0 || p > 1) ||
      Math.abs(values.reduce((a,b) => a+b) - 1) > 1e-6) throw Error("Invalid estimate");
  const label = LEVELS.reduce((a,b) => probs[b] > probs[a] ? b : a);
  return { label, probs, unclear: !!part.unclear };
}

function reasonOf(value) {
  return Object.hasOwn(StressRecent.reasons, value) ? value : "general";
}

async function save(result, host, id, doc) {
  const typingModel = modelPart(result.typing);
  const textModel = modelPart(result.text);
  if (!textModel) throw Error("Incomplete estimate");
  const s = await local.get(DEFAULTS);
  // Existing history uses millisecond timestamps as keys. Do not create
  // future timestamps when several dashboard requests arrive together.
  while (s.history.at(-1)?.t === Date.now()) await new Promise(resolve => setTimeout(resolve, 1));
  const t = Date.now();
  const reason = reasonOf(result.reason);
  if (host && !s.savePages) return show(id, doc, { t, probs: textModel.probs, reason });
  const site = !host ? "Check-in" : s.saveSites ? host : "Private page";
  // Short bursts scored at chance on held-out people. Keep rhythm separate.
  const entry = { t, site, label: StressRecent.describe(textModel.probs), probs: textModel.probs, version: "3.5", reason };
  const r = result.rhythm;
  if (s.personalize && r && Number.isInteger(r.gap) && r.gap > 0 && r.gap < 2000 &&
      Number.isInteger(r.corrections) && r.corrections >= 0 && r.corrections <= 100) {
    entry.rhythm = { gap: r.gap, corrections: r.corrections };
  }
  const history = prune([...s.history, entry], t);
  await local.set({ history, lastResult: { ...entry, typingModel, textModel } });
  if (host) await session.set({ [id]: { doc, reading: { t, probs: entry.probs, reason, saved: true } } });
  await refresh();
  return t;
}

const sendToPage = (id, documentId, type, origin) =>
  chrome.tabs.sendMessage(id, { type, origin }, { documentId });

async function stop(id) {
  const doc = await forget(id);
  if (doc) await sendToPage(id, doc, "stop").catch(() => {});
}

async function route(msg, sender) {
  if (sender.id !== chrome.runtime.id) return;
  const id = sender.tab?.id;
  if (sender.url?.startsWith(chrome.runtime.getURL(""))) {
    switch (msg.type) {
      case "start": {
        if (!/^https?:\/\//.test(msg.origin)) throw Error("Not a web page");
        const [{ documentId }] = await chrome.scripting.executeScript({
          target: { tabId: msg.tabId }, files: ["model.js", "engine.js", "content.js"],
        });
        if (!await sendToPage(msg.tabId, documentId, "start", msg.origin)) throw Error("Page changed");
        try {
          await show(msg.tabId, documentId, null);
        } catch (error) {
          await sendToPage(msg.tabId, documentId, "stop").catch(() => {});
          throw error;
        }
        return true;
      }
      case "stop": return stop(msg.tabId);
      case "stopAll": {
        const ids = Object.keys(await session.get(null));
        return Promise.all(ids.map(key => stop(Number(key))));
      }
      case "checkin": return save(msg.result, null);
      case "rate":
      case "remove":
      case "resetRhythm": {
        const s = await local.get(DEFAULTS);
        if (msg.type === "resetRhythm") {
          for (const h of s.history) delete h.rhythm;
          if (s.lastResult) delete s.lastResult.rhythm;
          await local.set({ ...s, personalize: false });
          return;
        }
        const entry = s.history.find(h => h.t === msg.t);
        if (!entry) throw Error("Reading expired");
        if (msg.type === "remove") {
          s.history = s.history.filter(h => h !== entry);
          if (s.lastResult?.t === msg.t) s.lastResult = null;
        } else {
          if (msg.rating !== null && !LEVELS.includes(msg.rating)) throw Error("Unknown rating");
          entry.rating = msg.rating;
          if (s.lastResult?.t === msg.t) s.lastResult.rating = msg.rating;
        }
        await local.set({ history: s.history, lastResult: s.lastResult });
        return refresh();
      }
      case "clear": {
        for (const [key, state] of Object.entries(await session.get(null))) {
          if (!state.doc) continue;
          await sendToPage(Number(key), state.doc, "reset").catch(() => {});
          await show(Number(key), state.doc, null);
        }
        await local.set({ history: [], lastResult: null });
        return refresh();
      }
    }
  }
  if (sender.frameId !== 0 || !sender.documentId ||
      (await session.get(String(id)))[id]?.doc !== sender.documentId) return;
  if (msg.type === "end") return forget(id);
  if (msg.type === "preview") return show(id, sender.documentId,
    { t: Date.now(), probs: modelPart(msg.text).probs, reason: reasonOf(msg.reason), live: true });
  if (msg.type === "discard") return show(id, sender.documentId, null);
  if (msg.type === "estimate") return save(msg.result, new URL(sender.url).hostname, id, sender.documentId);
}

chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  enqueue(() => route(msg, sender)).then(value => reply({ ok: true, value }), () => reply({ ok: false }));
  return true;
});
