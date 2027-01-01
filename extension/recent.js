// Shared by the action icon, popup, check-in and history views.
(() => {
  "use strict";

  const WINDOW_MS = 10 * 60 * 1000;   // estimates older than this are ignored
  const styles = {
    Low:    { text: "LOW",  color: "#148153", heights: [2, 4, 6, 4, 2] },
    Medium: { text: "MED",  color: "#B56900", heights: [3, 7, 10, 6, 3] },
    High:   { text: "HIGH", color: "#CA3947", heights: [6, 10, 13, 9, 5] },
  };

  // Draw the same Cadence waveform at each display density. The amplitude
  // changes along with the color and Chrome adds a separate text badge.
  function icon(label, size) {
    const { color, heights } = styles[label];
    const ctx = new OffscreenCanvas(size, size).getContext("2d");
    ctx.scale(size / 20, size / 20);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(0, 0, 20, 20, 5);
    ctx.fill();
    ctx.fillStyle = "#fff";
    heights.forEach((height, i) => {
      ctx.beginPath();
      ctx.roundRect(3 + i * 3, 10 - height / 2, 2, height, 1);
      ctx.fill();
    });
    return ctx.getImageData(0, 0, size, size);
  }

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

  function latest(history, now = Date.now()) {
    const entry = history.at(-1);
    if (!entry || entry.t > now || now - entry.t >= WINDOW_MS) return null;
    const label = describe(entry.probs);
    return { label, score: score(entry.probs), t: entry.t, ...styles[label] };
  }

  const reasons = {
    direct: "The model used a direct description of how you feel.",
    current: "The latest description of your feelings took priority over earlier wording.",
    negation: "A negated stress phrase was interpreted as relief.",
    recovery: "The wording suggests a return to calm.",
    translated: "A supported Hindi or Hinglish phrase was matched to an English example.",
    general: "The model used vocabulary, word fragments and sentiment across the passage.",
    uncertain: "More context is needed. Try describing how you feel right now.",
  };

  function baseline(history, before = Infinity) {
    const rows = history.filter(h => h.t < before && h.rhythm).slice(-30);
    const median = key => {
      const a = rows.map(h => h.rhythm[key]).sort((a,b) => a-b);
      return Math.round((a[Math.floor((a.length-1)/2)] + a[Math.floor(a.length/2)])/2);
    };
    return rows.length < 5 ? { n: rows.length } :
      { n: rows.length, gap: median("gap"), corrections: median("corrections") };
  }

  globalThis.StressRecent = { reasons, baseline, WINDOW_MS, latest, icon, score, describe, band };
})();
