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
  const { history, lastResult } = await chrome.storage.local.get({ history: [], lastResult: null });
  const { preview } = await chrome.storage.session.get("preview");
  const live = preview && StressRecent.latest([preview]);
  const recent = live || StressRecent.latest(history);
  $("idleLogo").hidden = !!recent;
  $("activeLogo").hidden = !recent;
  if (recent) drawLogo($("activeLogo"), recent.label);
  $("window").textContent = live ? "Live preview" : recent ? "Latest reading" : "Private check-in";
  $("level").textContent = recent ? recent.label + " signal" : "Take a moment";
  $("details").hidden = !recent;
  if (recent) {
    $("score").textContent = recent.score + " / 100";
    $("method").textContent = !live && history.at(-1).site === "Check-in" ? "Check-in" : "Website";
  }
  $("latest").hidden = !!live || !recent || !lastResult;
  if (!live && recent && lastResult) {
    const minutes = Math.floor((Date.now() - lastResult.t) / 60000);
    $("when").textContent = minutes ? minutes + " min ago" : "Just now";
    $("text").textContent = lastResult.textModel ? StressRecent.describe(lastResult.textModel.probs) : "No text";
    $("typing").textContent = lastResult.typingModel ? signalLabel(lastResult.typingModel) : "No rhythm data";
  }
  weeklyActivity(history);
}

function describe(active, saveSites) {
  $("active").checked = active;
  $("message").textContent = active
    ? "Active until reload. Try “I feel calm” or type 8 English words. The logo updates as you type."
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
  const { saveSites } = await chrome.storage.local.get({ saveSites: false });
  const active = await chrome.tabs.sendMessage(tabId, { type:"status" }, { frameId:0 }).catch(() => false);
  describe(!!active, saveSites);
  $("active").disabled = false;
  $("active").onchange = async () => {
    $("active").disabled = true;
    const on = $("active").checked;
    try {
      await command(on ? "start" : "stop", { tabId, origin });
      describe(on, saveSites);
    } catch {
      $("active").checked = !on;
      $("message").textContent = "Chrome could not change access. Reload the page to end any active session.";
    } finally { $("active").disabled = false; }
  };
}

for (const page of ["checkin","history","settings"]) {
  $(page).onclick = () => chrome.tabs.create({ url: "dashboard.html#" + (page === "history" ? "week" : page) });
}
chrome.storage.onChanged.addListener((changes, area) => { if (area === "local" || changes.preview) load(); });
init();
load();
setInterval(load, 10000);
