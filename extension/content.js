// Runs in Chrome's isolated world, in the top document of a user-selected tab.
// Raw characters and timing samples never leave this script's in-memory burst.
(() => {
  "use strict";
  if (globalThis.cadenceInstalled) return;
  globalThis.cadenceInstalled = true;

  let controller, burst, timer, previewTimer;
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

  function send(message) {
    try {
      chrome.runtime.sendMessage(message).catch(stop);
    } catch { stop(); }
  }

  function reset(discard = true) {
    clearTimeout(timer);
    clearTimeout(previewTimer);
    const hadPreview = burst?.previewed;
    burst = null;
    if (discard && hadPreview) send({ type: "discard" });
  }

  function stop() {
    reset();
    controller?.abort();
    controller = null;
  }

  function preview() {
    if (!controller || !burst || !allowed(burst.el)) return reset();
    const reading = burst.reading;
    if (!reading) {
      if (burst.previewed) send({ type: "discard" });
      burst.previewed = false;
      return;
    }
    const probs = StressEngine.textProbs(reading);
    const score = Math.round(100 * probs.High);
    if (burst.previewed && score === burst.score && burst.reason === burst.shownReason) return;
    burst.previewed = true;
    burst.score = score;
    burst.shownReason = burst.reason;
    send({ type: "preview", text: { probs }, reason: burst.reason });
  }

  function flush() {
    if (!controller || !burst || !allowed(burst.el)) return reset();
    const result = StressEngine.predict(burst.chars.join(""), burst.events);
    if (!result.text) return reset();
    reset(false);
    send({ type: "estimate", result });
  }

  function keydown(e) {
    if (!e.isTrusted || e.isComposing || (e.repeat && e.key !== "Backspace")) return;
    if (e.metaKey || e.ctrlKey || e.altKey) {
      if (["v", "x", "z", "Backspace", "Delete"].includes(e.key)) reset();
      return;
    }
    if (e.key === "Delete") send({ type: "discard" });
    if (["Home", "End", "Delete"].includes(e.key) || e.key.startsWith("Arrow")) return reset();
    if (e.key.length !== 1 && !["Backspace", "Enter"].includes(e.key)) return;
    const el = e.composedPath()[0];
    if (!chrome.runtime?.id) return stop();
    if (!allowed(el)) return reset();
    if (burst && burst.el !== el) flush();
    // Never read existing field text. A replacement or moved caret starts
    // fresh so deleted words cannot influence the next statement.
    const selected = el.isContentEditable ? !document.getSelection()?.isCollapsed
      : el.selectionStart !== el.selectionEnd;
    if (selected || (burst && burst.caret !== el.selectionStart)) reset();
    const back = e.key === "Backspace";
    if (!burst) send({ type: "discard" });
    if (back && !burst) return;
    burst ??= { el, events: [], chars: [] };
    burst.events.push({ ev: "down", key: back ? "Backspace" : "", t: performance.now() });
    if (back) burst.chars.pop();
    else burst.chars.push(e.key === "Enter" ? "\n" : e.key);
    if (!burst.chars.length) return reset();
    if (!el.isContentEditable) burst.caret = el.selectionStart + (back ? -1 : 1);
    schedule(e.key);
  }

  function schedule(key) {
    clearTimeout(timer);
    clearTimeout(previewTimer);
    if (burst.events.length >= 400) return flush();
    // Show whole words during continuous typing, or the last word after a
    // brief pause. Only the completed burst contributes to history.
    const next = StressEngine.context(burst.chars.join(""));
    burst.reading = next.phrase;
    burst.reason = next.reason;
    timer = setTimeout(flush, burst.reading ? 1000 : 2000);
    if (/[\s.!?,;]/.test(key) || key === "Enter") preview();
    else previewTimer = setTimeout(preview, 140);
  }

  chrome.runtime.onMessage.addListener((msg, sender, reply) => {
    if (sender.id !== chrome.runtime.id) return;
    if (msg.type === "start" && location.origin === msg.origin && !controller) {
      controller = new AbortController();
      const { signal } = controller;
      document.addEventListener("keydown", keydown, { capture: true, signal });
      document.addEventListener("compositionstart", e => {
        if (!e.isTrusted) return;
        const el = e.composedPath()[0];
        if (!allowed(el) || burst?.el !== el || el.selectionStart !== el.selectionEnd) reset();
        clearTimeout(timer);
        clearTimeout(previewTimer);
        if (!burst) send({ type: "discard" });
      }, { capture: true, signal });
      document.addEventListener("compositionend", e => {
        const el = e.composedPath()[0];
        if (!e.isTrusted) return;
        if (!allowed(el) || !e.data || e.data.length > 400) return reset();
        if (burst?.el !== el) reset();
        burst ??= { el, events: [], chars: [] };
        burst.chars.push(...e.data);
        burst.caret = el.selectionStart;
        if (burst.chars.length >= 400) return flush();
        schedule("");
      }, { capture: true, signal });
      for (const event of ["paste","cut","drop"]) {
        document.addEventListener(event, e => {
          if (!e.isTrusted) return;
          reset();
          send({ type: "discard" });
        }, { capture:true, signal });
      }
      document.addEventListener("visibilitychange", () => { if (document.hidden) flush(); }, { signal });
      window.addEventListener("pagehide", () => {
        stop();
        chrome.runtime.sendMessage({ type: "end" }).catch(() => {});
      }, { signal });
    }
    if (msg.type === "stop") stop();
    if (msg.type === "reset") reset(false);
    reply(!!controller);
  });
})();
