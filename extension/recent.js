/*
  The "recent level": the average of the last few estimates from the last 10 minutes.
  Shared by the badge and the popup, and always worked out from the time now, so an old
  estimate can never be shown as recent.
*/
(() => {
  "use strict";

  const WINDOW_MS = 10 * 60 * 1000;   // estimates older than this are ignored
  const COUNT = 5;                    // average of the last N bursts
  const LEVELS = ["Low", "Medium", "High"];

  // Retain half of Medium only for earlier versions' three-way probabilities.
  function score(probs) {
    return Math.round(100 * (probs.High + 0.5 * (probs.Medium || 0)));
  }

  // These are display bands for the rounded score, not three training labels.
  function band(value) {
    return value <= 40 ? "Low" : value <= 60 ? "Medium" : "High";
  }

  function describe(probs) {
    return band(score(probs));
  }

  function recentOf(history, now = Date.now()) {
    return history.filter((h) => now - h.t <= WINDOW_MS).slice(-COUNT);
  }

  function smooth(history, now = Date.now()) {
    const recent = recentOf(history, now);
    if (!recent.length) return null;
    const probs = Object.fromEntries(LEVELS.map((l) => [
      l, recent.reduce((s, h) => s + (h.probs[l] || 0), 0) / recent.length,
    ]));
    const label = describe(probs);
    return { label, probs, n: recent.length };
  }

  /** When the level can next change with no new typing, or null if nothing is recent. */
  function nextExpiry(history, now = Date.now()) {
    const recent = recentOf(history, now);
    return recent.length ? Math.min(...recent.map((h) => h.t)) + WINDOW_MS : null;
  }

  globalThis.StressRecent = { WINDOW_MS, smooth, nextExpiry, score, describe, band };
})();
