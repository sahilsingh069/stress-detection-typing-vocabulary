"use strict";
function decorate() {
  document.querySelectorAll("[data-icon]").forEach(node => {
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const use = document.createElementNS(icon.namespaceURI, "use");
    icon.setAttribute("class", "icon");
    icon.setAttribute("aria-hidden", "true");
    use.setAttribute("href", "assets/icons.svg#" + node.dataset.icon);
    icon.append(use);
    node.prepend(icon);
    delete node.dataset.icon;
  });
}

async function command(type, args = {}) {
  const response = await chrome.runtime.sendMessage({ type, ...args });
  if (!response?.ok) throw Error("Command failed");
  return response.value;
}

function drawLogo(canvas, label) {
  canvas.getContext("2d").putImageData(StressRecent.icon(label, canvas.width), 0, 0);
}

function signalLabel(part) {
  return part ? part.unclear ? "Unclear" : part.label : "—";
}

function setupMeter() {
  const ticks = document.querySelector("#ticks");
  for (let i = 0; i <= 60; i++) {
    const tick = document.createElementNS("http://www.w3.org/2000/svg", "path");
    tick.setAttribute("d", "M 130 12 v 17");
    tick.setAttribute("transform", "rotate(" + (i * 3 - 90) + " 130 130)");
    const band = StressRecent.band(Math.round(i * 100 / 60));
    tick.setAttribute("stroke", {Low: "#46b79f", Medium: "#e8ad52", High: "#dd7987"}[band]);
    ticks.append(tick);
  }
}

function meter(estimate, placeholder) {
  const score = estimate && StressRecent.score(estimate.probs);
  const reading = document.getElementById("reading");
  reading.textContent = estimate ? score : "—";
  reading.dataset.ready = Boolean(estimate);
  document.getElementById("level").textContent = estimate ? StressRecent.describe(estimate.probs) + " signal" : placeholder;
  for (const item of document.querySelectorAll("[data-band]")) {
    item.classList.toggle("selected", !!estimate && item.dataset.band === StressRecent.band(score));
  }
  const pointer = document.getElementById("pointer");
  pointer.style.visibility = estimate ? "visible" : "hidden";
  pointer.setAttribute("transform", "rotate(" + ((score || 0) * 1.8 - 90) + " 130 130)");
}
decorate();
document.querySelectorAll("canvas[data-logo]").forEach(canvas => drawLogo(canvas, canvas.dataset.logo));
