"use strict";

importScripts("recent.js");

const DAY = 86400000;
const DEFAULTS = { history: [], lastResult: null, saveSites: false };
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
    const doc = (await session.get(String(id)))[id];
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
  const level = StressRecent.latest(history, now);
  const { preview } = await session.get("preview");
  const live = preview && StressRecent.latest([preview], now);
  if (preview && !live) await session.remove("preview");
  await render(live || level, !!live);
  // Wake for whichever expires first, including when no new typing arrives.
  const expiry = Math.min(history.length ? history[0].t + 30 * DAY : Infinity,
    (live || level) ? (live || level).t + StressRecent.WINDOW_MS : Infinity);
  if (Number.isFinite(expiry)) await chrome.alarms.create("refresh-level", { when: expiry + 1000 });
  else await chrome.alarms.clear("refresh-level");
}

async function render(level, live = false) {
  const title = level ? `Cadence · ${level.label} signal · ${level.score}/100` : "Cadence";
  const icon = level
    ? { imageData: Object.fromEntries([16, 20, 24, 32, 40, 48].map(size =>
      [size, StressRecent.icon(level.label, size)])) }
    : { path: chrome.runtime.getManifest().action.default_icon };
  if (level) await chrome.action.setBadgeBackgroundColor({ color: level.color });
  await Promise.all([
    chrome.action.setIcon(icon),
    chrome.action.setBadgeText({ text: level?.text || "" }),
    chrome.action.setTitle({ title: live ? title + " · Live preview" : title }),
  ]);
}

// Keep rapid updates out of local history. Only the authorized document that
// produced a preview may cancel it. A completed reading supersedes it.
async function preview(documentId, part) {
  const { probs } = modelPart(part);
  const entry = { documentId, t: Date.now(), probs };
  await session.set({ preview: entry });
  await render(StressRecent.latest([entry]), true);
  await chrome.alarms.create("refresh-level", { when: entry.t + StressRecent.WINDOW_MS + 1000 });
}

async function discard(documentId) {
  if (documentId && (await session.get("preview")).preview?.documentId === documentId) {
    await session.remove("preview");
    await refresh();
  }
}

async function forget(id) {
  const key = String(id);
  const doc = (await session.get(key))[key];
  await session.remove(key);
  await discard(doc);
  return doc;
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

async function save(result, host) {
  const typingModel = modelPart(result.typing);
  const textModel = modelPart(result.text);
  if (!textModel) throw Error("Incomplete estimate");
  const s = await local.get(DEFAULTS);
  const t = Date.now();
  const site = !host ? "Check-in" : s.saveSites ? host : "Private page";
  // Short bursts scored at chance on held-out people. Keep rhythm separate.
  const entry = { t, site, label: StressRecent.describe(textModel.probs), probs: textModel.probs, version: "3.4" };
  const history = prune([...s.history, entry], t);
  await local.set({ history, lastResult: { ...entry, typingModel, textModel } });
  await session.remove("preview");
  await refresh();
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
          await session.set({ [msg.tabId]: documentId });
        } catch (error) {
          await sendToPage(msg.tabId, documentId, "stop").catch(() => {});
          throw error;
        }
        return true;
      }
      case "stop": return stop(msg.tabId);
      case "stopAll": {
        const ids = Object.keys(await session.get(null)).filter(key => key !== "preview");
        return Promise.all(ids.map(key => stop(Number(key))));
      }
      case "checkin": return save(msg.result, null);
      case "clear":
        await session.remove("preview");
        await local.set({ history: [], lastResult: null });
        return refresh();
    }
  }
  if (sender.frameId !== 0 || !sender.documentId ||
      (await session.get(String(id)))[id] !== sender.documentId) return;
  if (msg.type === "end") return forget(id);
  if (msg.type === "preview") return preview(sender.documentId, msg.text);
  if (msg.type === "discard") return discard(sender.documentId);
  if (msg.type === "estimate") return save(msg.result, new URL(sender.url).hostname);
}

chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  enqueue(() => route(msg, sender)).then(() => reply({ ok: true }), () => reply({ ok: false }));
  return true;
});
