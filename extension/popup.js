"use strict";

const $ = id => document.getElementById(id);
let tabId, origin;

async function load() {
  const { history, lastResult } = await chrome.storage.local.get({ history: [], lastResult: null });
  const recent = StressRecent.smooth(history);
  $("level").textContent = recent ? recent.label : "No estimate yet";
  $("method").textContent = recent ? recent.n + (recent.n === 1 ? " reading" : " readings averaged") : "Start a private check-in";
  $("details").hidden = !recent;
  $("bars").replaceChildren();
  if (!recent) return;
  for (const label of ["Low","Medium","High"]) {
    const row = document.createElement("div");
    row.className = "bar";
    const name = document.createElement("span");
    name.textContent = label;
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    const value = document.createElement("span");
    value.textContent = fill.style.width = Math.round(recent.probs[label]*100) + "%";
    fill.style.background = "var(--" + label.toLowerCase() + ")";
    track.append(fill);
    row.append(name,track,value);
    $("bars").append(row);
  }
  $("typing").textContent = signalLabel(lastResult?.typingModel);
  $("text").textContent = signalLabel(lastResult?.textModel);
  const mins = Math.floor((Date.now() - history.at(-1).t)/60000);
  $("when").textContent = mins ? mins + " min ago" : "Just now";
}

function describe(active, saveSites) {
  $("active").checked = active;
  $("message").textContent = active
    ? "Active until reload or navigation. Type 15 keys and 3 English words in a text box, then pause for 2 seconds."
    : "Analyze new words and key timing in text fields until reload. Save estimates" +
      (saveSites ? " and the site name" : " without the site name") + " locally. Avoid sensitive pages.";
}

async function init() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const url = tab?.url && new URL(tab.url);
  if (!url || !/^https?:$/.test(url.protocol) || url.hostname === "chromewebstore.google.com") {
    $("site").textContent = "Unavailable on this tab";
    $("message").textContent = "Open a regular website to enable page analysis, or use a private check-in below.";
    return;
  }
  origin = url.origin;
  tabId = tab.id;
  $("site").textContent = url.hostname;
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
  $(page).onclick = () => chrome.tabs.create({ url: "dashboard.html#" + page });
}
chrome.storage.onChanged.addListener((_,area) => { if (area === "local") load(); });
init();
load();
setInterval(load, 10000);
