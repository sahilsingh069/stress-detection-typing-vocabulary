"use strict";

const $ = id => document.getElementById(id);
let tabId, origin;

function weeklyActivity(history) {
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const counts = Array(7).fill(0);
  for (const { t } of history) {
    const day = new Date(t);
    day.setHours(0, 0, 0, 0);
    const age = Math.round((today - day) / 86400000);
    if (age >= 0 && age < 7) counts[6 - age]++;
  }
  const n = counts.reduce((a,b) => a+b, 0);
  $("saved").textContent = n ? n + (n === 1 ? " estimate" : " estimates") + " in 7 days"
    : history.length ? "No estimates this week" : "No saved estimates yet";
  $("week").hidden = !n;
  $("week").replaceChildren(...counts.map(count => {
    const bar = document.createElement("i");
    if (count) bar.style.height = (100 * count / Math.max(...counts)) + "%";
    return bar;
  }));
}

async function load() {
  const { history } = await chrome.storage.local.get({ history: [] });
  const [tab] = await chrome.tabs.query({ active:true, currentWindow:true });
  const state = tab && (await chrome.storage.session.get(String(tab.id)))[tab.id];
  const reading = state?.reading;
  const recent = state ? reading && StressRecent.latest([reading]) : StressRecent.latest(history);
  const live = recent && reading?.live;
  $("idleLogo").hidden = !!recent;
  $("activeLogo").hidden = !recent;
  if (recent) drawLogo($("activeLogo"), recent.label);
  $("window").textContent = live ? "Live preview" : state ? "On this page" : recent ? "Last saved reading" : "Private check-in";
  $("level").textContent = recent ? recent.label + " signal" : state ? "Waiting for context" : "Take a moment";
  $("details").hidden = !recent;
  if (recent) {
    $("score").textContent = recent.score + " / 100";
    $("method").textContent = !state && history.at(-1).site === "Check-in" ? "Check-in" : "Website";
  }
  const previous = history.at(-1);
  const record = state && recent ? reading : previous;
  $("latest").hidden = !record;
  if (record) {
    const minutes = Math.floor((Date.now() - record.t) / 60000);
    $("when").textContent = live ? "Live" : minutes > 59 ? new Date(record.t).toLocaleDateString() :
      minutes ? minutes + " min ago" : "Just now";
    $("text").textContent = StressRecent.describe(record.probs);
    $("source").textContent = state && recent ? "This page" : "Last saved";
    $("reason").textContent = StressRecent.reasons[record.reason] || "Earlier reading.";
  }
  weeklyActivity(history);
}

function describe(active, saveSites, savePages) {
  $("active").checked = active;
  $("message").textContent = active
    ? "Active until reload. Purple means more context needed. Try “I feel calm”."
    : !savePages ? "Page history off. Uses new words and key timing until reload. Avoid sensitive pages."
    : "Uses new words and key timing until reload. Saves estimates" +
      (saveSites ? " and the site name" : " without the site name") + " locally. Avoid sensitive pages.";
}

async function init() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const url = tab?.url && new URL(tab.url);
  if (!url || !/^https?:$/.test(url.protocol) || url.hostname === "chromewebstore.google.com") {
    $("site").textContent = "Unavailable on this tab";
    $("message").textContent = "Open a website to use page analysis. You can still write a private check-in here.";
    return;
  }
  origin = url.origin;
  tabId = tab.id;
  $("site").textContent = $("site").title = url.hostname;
  const { saveSites, savePages } = await chrome.storage.local.get({ saveSites: false, savePages: true });
  const active = await chrome.tabs.sendMessage(tabId, { type:"status" }, { frameId:0 }).catch(() => false);
  describe(!!active, saveSites, savePages);
  $("active").disabled = false;
  $("active").onchange = async () => {
    $("active").disabled = true;
    const on = $("active").checked;
    try {
      await command(on ? "start" : "stop", { tabId, origin });
      describe(on, saveSites, savePages);
      load();
    } catch {
      $("active").checked = !on;
      $("message").textContent = "Chrome could not change access. Reload the page to end any active session.";
    } finally { $("active").disabled = false; }
  };
}

for (const page of ["checkin","history","settings"]) {
  $(page).onclick = () => chrome.tabs.create({ url: "dashboard.html#" + (page === "history" ? "week" : page) });
}
chrome.storage.onChanged.addListener((changes, area) => { if (area === "local" || changes[tabId]) load(); });
init();
load();
setInterval(load, 10000);
