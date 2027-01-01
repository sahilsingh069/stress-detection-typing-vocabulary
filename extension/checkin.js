"use strict";

const journal = $("journal");
const examples = [
  "I had a long walk with my friends after lunch. It felt good to be outside and I am happy we had time to talk.",
  "I have a presentation tomorrow and I still need to finish writing my notes.",
  "I am so stressed about work. I barely slept last night and I keep worrying that I will miss the deadline.",
];
let exampleIndex = 0;
let sample = false;
let events = [];
let prediction = null;

let gaps = [];
const bars = Array.from({length: 32}, () => document.createElement("i"));
$("wave").append(...bars);

function showRhythm() {
  gaps = events.slice(1).map((e, i) => e.t - events[i].t).filter(gap => gap > 0);
  const latest = gaps.slice(-bars.length);
  bars.forEach((bar, i) => {
    const gap = latest[i];
    bar.classList.toggle("filled", !!gap);
    bar.style.height = gap ? (5 + Math.min(21, Math.round(gap / 20))) + "px" : "4px";
  });
  const left = STRESS_MODEL.minKeys - events.length;
  const corrections = events.filter(e => e.key === "Backspace").length;
  $("rhythmHint").textContent = sample ? "Samples use vocabulary alone. Type your own entry to see rhythm."
    : !events.length ? "Type 15 keys without a 2-second pause to see your pace."
    : left > 0 ? "Type " + left + " more " + (left === 1 ? "key" : "keys") + " in this burst to see your pace."
    : "Latest burst · " + plural(corrections, "backspace") + " · Taller bars show longer gaps.";
}

function resetResult() {
  prediction = null;
  $("quickRating").hidden = true;
  $("save").hidden = true;
  $("comparison").hidden = true;
  $("feedback").textContent = "";
  $("text").textContent = $("typing").textContent = "—";
  $("text").removeAttribute("data-tone");
  $("requirements").classList.remove("error");
  const words = StressEngine.wordCount(journal.value);
  const ready = !!StressEngine.readingText(journal.value);
  $("words").textContent = plural(words, "word");
  $("keys").textContent = plural(events.length, "keystroke");
  $("progress").max = STRESS_MODEL.minWords;
  $("progress").value = ready ? STRESS_MODEL.minWords : words;
  $("progressText").textContent = ready ? "Ready to analyze"
    : words >= STRESS_MODEL.minWords ? "Describe your own current feeling" : !words ? "Describe a feeling or write 8 words" : "Describe a feeling or add " + plural(STRESS_MODEL.minWords - words, "word");
  showRhythm();
  meter(null, ready ? "Ready to analyze" : "Waiting for input");
}

function analyze() {
  const words = StressEngine.wordCount(journal.value);
  if (!StressEngine.readingText(journal.value)) {
    $("requirements").classList.add("error");
    $("feedback").textContent = words >= 8 ? StressRecent.reasons.uncertain : "Try “I feel calm”, “मैं ठीक हूँ” or 8 English words about yourself.";
    journal.focus();
    return;
  }
  const result = StressEngine.predict(journal.value, events);
  prediction = result;
  meter(result.text);
  $("progressText").textContent = sample ? "Sample analyzed" : "Analysis complete";
  const label = StressRecent.describe(result.text.probs);
  $("text").textContent = label;
  $("text").dataset.tone = label;
  const sorted = [...gaps].sort((a, b) => a - b);
  const mid = sorted.length / 2;
  $("typing").textContent = result.typing && sorted.length
    ? Math.round((sorted[Math.floor(mid)] + sorted[Math.ceil(mid)-1]) / 2) + " ms" : "Too few keys";
  $("comparison").hidden = !result.typing;
  if (result.typing) {
    $("comparison").textContent = "Research comparison · Rhythm alone gave " + signalLabel(result.typing)
      + ". The earlier 75% text and 25% rhythm blend would score " + StressRecent.score(result.fused.probs)
      + " with this vocabulary model. Only the text score counts toward history.";
  }
  $("save").hidden = sample;
  $("feedback").textContent = sample ? "Example only. This reading stays out of history."
    : StressRecent.reasons[result.reason] + (label === "Medium" ? " The estimate is uncertain." : words < 20 ? " Short entries are less reliable." : "");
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
    const savedAt = await command("checkin", { result });
    if (prediction !== result) return;
    $("save").hidden = true;
    $("feedback").textContent = "Saved without your writing. How did you feel?";
    $("quickRating").dataset.time = savedAt;
    $("quickRating").hidden = false;
    ratingButtons($("quickRating"), { t: savedAt });
  } catch {
    $("feedback").textContent = "Save failed. Please try again.";
  } finally { $("save").disabled = false; }
};
$("help").onclick = $("how").onclick = () => $("about").showModal();

async function settings() {
  const { saveSites, personalize, savePages } = await chrome.storage.local.get({ saveSites: false, personalize: false, savePages: true });
  $("personalize").checked = personalize;
  $("savePages").checked = savePages;
  $("saveSites").disabled = !savePages;
  $("saveSites").checked = saveSites;
  const count = Object.keys(await chrome.storage.session.get(null)).length;
  $("activeCount").textContent = count ? "Analyzing " + plural(count, "page") : "No pages are being analyzed.";
  $("stopAll").disabled = !count;
}
$("personalize").onchange = async e => {
  if (e.target.checked) return chrome.storage.local.set({ personalize: true });
  if (!confirm("Erase all saved typing summaries and turn off your baseline?")) return settings();
  await command("resetRhythm");
};
$("savePages").onchange = e => chrome.storage.local.set({ savePages: e.target.checked });
$("saveSites").onchange = e => chrome.storage.local.set({ saveSites: e.target.checked });
$("stopAll").onclick = () => command("stopAll");
$("delete").onclick = () => $("clear").click();
chrome.storage.onChanged.addListener((changes, area) => {
  if (!$("settings").hidden) settings();
  if (area !== "local" || !changes.history || $("quickRating").hidden) return;
  const entry = changes.history.newValue.find(h => h.t === Number($("quickRating").dataset.time));
  if (entry) ratingButtons($("quickRating"), entry);
  else {
    $("quickRating").hidden = true;
    $("feedback").textContent = "This reading is no longer saved.";
  }
});

function routePage() {
  hideTip();
  const target = location.hash.slice(1);
  if (target === "week") activeRange = "7";
  const view = target === "history" || target === "week" ? "history" : ["settings","privacy"].includes(target) ? "settings" : "checkin";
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
