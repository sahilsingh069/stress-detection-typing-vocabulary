"use strict";

importScripts("recent.js");

const DAY = 86400000;
const DEFAULTS = {
  history: [], lastResult: null, saveSites: false, nudges: false,
  lastNudge: 0, lastNudgeBand: null, highOnly: false, repeatMinutes: 10,
};
const BADGES = { Low: ["LOW", "#207868"], Medium: ["MED", "#99600B"], High: ["HIGH", "#B7495C"] };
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
  // Automatic collection and default-on nudges from 2.x do not carry over.
  await local.remove(["enabled", "pausedSites"]);
  if (!(await chrome.permissions.contains({ permissions: ["notifications"] }))) {
    await local.set({ nudges: false });
  }
  await refresh();
  if (reason === "install") await chrome.tabs.create({ url: "dashboard.html" });
}));
chrome.runtime.onStartup.addListener(() => enqueue(refresh));
chrome.alarms.onAlarm.addListener(({ name }) => {
  if (name === "refresh-level") enqueue(refresh);
});
chrome.permissions.onRemoved.addListener(({ permissions }) => {
  if (permissions?.includes("notifications")) enqueue(() => local.set({ nudges: false }));
});
chrome.tabs.onRemoved.addListener(id => enqueue(() => session.remove(String(id))));
// Also drop a grant on reload if the old document was discarded without pagehide.
chrome.tabs.onUpdated.addListener((id, change) => {
  if (change.status === "loading") enqueue(async () => {
    const doc = (await session.get(String(id)))[id];
    if (doc && !await sendToPage(id, doc, "status").catch(() => false)) await session.remove(String(id));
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
  if (s.lastNudge && s.lastNudge <= now - 30 * DAY) {
    await local.remove(["lastNudge", "lastNudgeBand"]);
  }
  const level = StressRecent.smooth(history, now);
  const [text, color] = level ? BADGES[level.label] : [""];
  if (color) await chrome.action.setBadgeBackgroundColor({ color });
  await chrome.action.setBadgeText({ text });
  // Retention must also work when no new estimates arrive.
  const expiry = StressRecent.nextExpiry(history, now) ?? (history[0]?.t + 30 * DAY);
  if (expiry) await chrome.alarms.create("refresh-level", { when: expiry + 1000 });
  else await chrome.alarms.clear("refresh-level");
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
  const entry = { t, site, label: StressRecent.describe(textModel.probs), probs: textModel.probs, version: "3.2" };
  const history = prune([...s.history, entry], t);
  await local.set({ history, lastResult: { ...entry, typingModel, textModel } });
  // Alerts describe the new page reading. The badge is a rolling average.
  if (host) await remind(entry, s);
  await refresh();
}

function reminderDue(entry, s) {
  if (!s.nudges || entry.label === "Low" || entry.site === "Check-in") return false;
  if (s.highOnly && entry.label !== "High") return false;
  if (entry.label === "High" && s.lastNudgeBand === "Medium") return true;
  const minutes = [1, 5, 10, 30].includes(s.repeatMinutes) ? s.repeatMinutes : DEFAULTS.repeatMinutes;
  return !s.lastNudge || entry.t - s.lastNudge >= minutes * 60000;
}

function showNotification(id, title, message) {
  return chrome.notifications.create(id, {
    type: "basic", iconUrl: "icons/icon128.png", title, message,
  });
}

async function remind(entry, s) {
  if (!reminderDue(entry, s)) return;
  try {
    await showNotification("cadence-break", entry.label + " signal in your latest writing",
      entry.label === "High" ? "Would you like to take a short break?"
        : "Your score is in the middle range. Take a moment to check in with yourself.");
    await local.set({ lastNudge: entry.t, lastNudgeBand: entry.label });
  } catch {
    // A temporary delivery error should neither disable reminders nor start a cooldown.
    if (!await chrome.permissions.contains({ permissions: ["notifications"] })) {
      await local.set({ nudges: false });
    }
  }
}

const sendToPage = (id, documentId, type, origin) =>
  chrome.tabs.sendMessage(id, { type, origin }, { documentId });

async function stop(id) {
  const key = String(id);
  const doc = (await session.get(key))[key];
  await session.remove(key);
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
        const ids = Object.keys(await session.get(null));
        return Promise.all(ids.map(key => stop(Number(key))));
      }
      case "checkin": return save(msg.result, null);
      case "testReminder":
        if (!(await local.get({ nudges: false })).nudges) throw Error("Notifications disabled");
        return showNotification("cadence-test", "Cadence test reminder",
          "This is a preview. No estimate was recorded.");
      case "clear":
        await local.set({ history: [], lastResult: null, lastNudge: 0, lastNudgeBand: null });
        return refresh();
    }
  }
  if (sender.frameId !== 0 || !sender.documentId ||
      (await session.get(String(id)))[id] !== sender.documentId) return;
  if (msg.type === "end") return session.remove(String(id));
  if (msg.type === "estimate") return save(msg.result, new URL(sender.url).hostname);
}

chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  enqueue(() => route(msg, sender)).then(() => reply({ ok: true }), () => reply({ ok: false }));
  return true;
});
