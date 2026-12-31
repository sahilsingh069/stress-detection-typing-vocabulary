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
    tick.setAttribute("stroke", i < 20 ? "#55bbaa" : i < 40 ? "#edb064" : "#e98288");
    ticks.append(tick);
  }
}

function meter(estimate, placeholder) {
  const score = estimate && Math.round(100 * (estimate.probs.High + estimate.probs.Medium / 2));
  document.getElementById("reading").textContent = estimate ? score : "—";
  document.getElementById("level").textContent = estimate ? estimate.label + " estimate" : placeholder;
  const pointer = document.getElementById("pointer");
  pointer.style.visibility = estimate ? "visible" : "hidden";
  pointer.setAttribute("transform", "rotate(" + ((score || 0) * 1.8 - 90) + " 130 130)");
}
decorate();
