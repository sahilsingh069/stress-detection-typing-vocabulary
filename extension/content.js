// Runs in Chrome's isolated world, in the top document of a user-selected tab.
// Raw characters and timing samples never leave this script's in-memory burst.
(() => {
  "use strict";
  if (globalThis.cadenceInstalled) return;
  globalThis.cadenceInstalled = true;

  let controller, burst, timer;
  const sensitive = /pass(word|code)?|secret|token|otp|one.time|verif|security|pin\b|card|credit|debit|cc-|cv[vc]|iban|account|email|e-mail|username|phone|address|postal|ssn|national.id|aadhaar|auth/i;

  function allowed(el) {
    if (!el?.isConnected || el.readOnly || el.disabled) return false;
    if (!(el.tagName === "TEXTAREA" || el.isContentEditable ||
        (el.tagName === "INPUT" && ["text", "search"].includes(el.type)))) return false;
    if (el.closest('[autocomplete="off" i], [aria-disabled="true"], [aria-readonly="true"]') ||
        el.form?.querySelector('input[type="password"], [autocomplete*="cc-" i]')) return false;
    return !["autocomplete", "name", "id", "placeholder", "aria-label", "inputmode"]
      .some(attr => sensitive.test(el.getAttribute(attr) || ""));
  }

  function reset() {
    clearTimeout(timer);
    burst = null;
  }

  function stop() {
    reset();
    controller?.abort();
    controller = null;
  }

  function flush() {
    const b = burst;
    reset();
    if (!controller || !b || b.events.length < STRESS_MODEL.minKeys || !allowed(b.el)) return;
    const text = b.chars.join("");
    if (StressEngine.wordCount(text) < STRESS_MODEL.minWords) return;
    const result = StressEngine.predict(text, b.events);
    try {
      chrome.runtime.sendMessage({ type: "estimate", result }).catch(stop);
    } catch { stop(); }
  }

  function keydown(e) {
    if (!e.isTrusted || e.repeat || e.isComposing || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key.length !== 1 && !["Backspace", "Enter"].includes(e.key)) return;
    const el = e.composedPath()[0];
    if (!chrome.runtime?.id) return stop();
    if (!allowed(el)) return reset();
    if (burst && burst.el !== el) flush();
    burst ??= { el, events: [], chars: [] };
    const back = e.key === "Backspace";
    burst.events.push({ ev: "down", key: back ? "Backspace" : "", t: performance.now() });
    if (back) burst.chars.pop();
    else burst.chars.push(e.key === "Enter" ? "\n" : e.key);
    clearTimeout(timer);
    if (burst.events.length >= 400) return flush();
    // Score a complete entry promptly. Keep the longer grace period for short
    // fragments so a brief pause before word eight does not erase the draft.
    const ready = burst.events.length >= STRESS_MODEL.minKeys &&
      StressEngine.wordCount(burst.chars.join("")) >= STRESS_MODEL.minWords;
    timer = setTimeout(flush, ready ? 1000 : 2000);
  }

  chrome.runtime.onMessage.addListener((msg, sender, reply) => {
    if (sender.id !== chrome.runtime.id) return;
    if (msg.type === "start" && location.origin === msg.origin && !controller) {
      controller = new AbortController();
      const { signal } = controller;
      document.addEventListener("keydown", keydown, { capture: true, signal });
      document.addEventListener("visibilitychange", () => { if (document.hidden) flush(); }, { signal });
      window.addEventListener("pagehide", () => {
        stop();
        chrome.runtime.sendMessage({ type: "end" }).catch(() => {});
      }, { signal });
    }
    if (msg.type === "stop") stop();
    reply(!!controller);
  });
})();
