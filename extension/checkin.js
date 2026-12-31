"use strict";

const journal = $("journal");
const examples = [
  "I had a long walk with my friends after lunch. It felt good to be outside and I am happy we had time to talk.",
  "I am so stressed about work. I barely slept last night and I keep worrying that I will miss the deadline.",
];
let exampleIndex = 0;
let sample = false;
let events = [];
let prediction = null;

function resetResult() {
  prediction = null;
  $("save").hidden = true;
  $("feedback").textContent = "";
  $("text").textContent = $("typing").textContent = "—";
  $("requirements").classList.remove("error");
  const words = StressEngine.wordCount(journal.value);
  $("words").textContent = words + (words === 1 ? " word" : " words");
  $("keys").textContent = events.length + (events.length === 1 ? " keystroke" : " keystrokes");
  meter(null, words >= STRESS_MODEL.minWords ? "Ready to analyze" : "Waiting for input");
}

function analyze() {
  if (StressEngine.wordCount(journal.value) < STRESS_MODEL.minWords) {
    $("requirements").classList.add("error");
    $("feedback").textContent = "Add at least three English words to get an estimate.";
    journal.focus();
    return;
  }
  const result = StressEngine.predict(journal.value, events);
  prediction = result;
  meter(result.fused);
  $("text").textContent = signalLabel(result.text);
  $("typing").textContent = result.typing ? signalLabel(result.typing) : "Too few keys";
  $("save").hidden = sample;
  $("feedback").textContent = sample ? "Sample text only. This example stays out of your history."
    : result.typing ? "Vocabulary contributes 75%. Short typing samples are unreliable." : "Based on vocabulary alone.";
}

journal.addEventListener("keydown", e => {
  if (!e.isTrusted || e.repeat || e.isComposing || e.ctrlKey || e.altKey || e.metaKey) return;
  if (e.key.length !== 1 && e.key !== "Backspace" && e.key !== "Enter") return;
  const t = performance.now();
  if (events.length && t - events.at(-1).t >= 2000) events = [];
  events.push({ ev: "down", key: e.key === "Backspace" ? e.key : "", t });
  if (events.length > 400) events.shift();
});
journal.addEventListener("input", () => {
  sample = false;
  if (!journal.value) events = [];
  resetResult();
});
$("analyze").onclick = analyze;
$("sample").onclick = () => {
  if (!sample && journal.value && !confirm("Replace your writing with an example?")) return;
  sample = true;
  events = [];
  journal.value = examples[exampleIndex++ % examples.length];
  resetResult();
  analyze();
};
$("reset").onclick = () => {
  journal.value = "";
  sample = false;
  events = [];
  resetResult();
  journal.focus();
};
$("save").onclick = async () => {
  if (!prediction || sample) return;
  const result = prediction;
  $("save").disabled = true;
  try {
    await command("checkin", { result });
    if (prediction !== result) return;
    $("save").hidden = true;
    $("feedback").textContent = "Estimate saved to history. Your writing was left out.";
  } catch {
    $("feedback").textContent = "Save failed. Please try again.";
  } finally { $("save").disabled = false; }
};
$("help").onclick = $("how").onclick = () => $("about").showModal();

async function settings() {
  const { saveSites, nudges } = await chrome.storage.local.get({ saveSites: false, nudges: false });
  $("saveSites").checked = saveSites;
  $("nudges").checked = nudges;
  const count = Object.keys(await chrome.storage.session.get(null)).length;
  $("activeCount").textContent = count ? "Analyzing " + plural(count, "page") : "No pages are being analyzed.";
  $("stopAll").disabled = !count;
}
$("saveSites").onchange = e => chrome.storage.local.set({ saveSites: e.target.checked });
$("nudges").onchange = async e => {
  const enabled = e.target.checked && await chrome.permissions.request({ permissions: ["notifications"] });
  $("notice").textContent = e.target.checked && !enabled ? "Notifications are blocked. Break suggestions are off." : "";
  $("nudges").checked = enabled;
  await chrome.storage.local.set({ nudges: enabled });
};
$("stopAll").onclick = () => command("stopAll");
$("delete").onclick = () => $("clear").click();
chrome.storage.onChanged.addListener(() => { if (!$("settings").hidden) settings(); });

function routePage() {
  hideTip();
  const target = location.hash.slice(1);
  const view = target === "history" ? target : ["settings","privacy"].includes(target) ? "settings" : "checkin";
  for (const section of document.querySelectorAll("main > section")) section.hidden = section.id !== view;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === "#" + view) {
      link.setAttribute("aria-current", "page");
      document.title = "Cadence · " + link.textContent;
    } else link.removeAttribute("aria-current");
  }
  $("date").textContent = new Date().toLocaleDateString("en-US", { weekday:"long", month:"long", day:"numeric" });
  if (view === "settings") { $("notice").textContent = ""; settings(); load(); }
  if (view === "history") {
    if (activeRange !== "custom") period = periodFor(activeRange);
    load();
  }
  if (target === "privacy") $("privacy").scrollIntoView();
  else window.scrollTo(0,0);
}
setupMeter();
resetResult();
routePage();
window.addEventListener("hashchange", routePage);
