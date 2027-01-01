// Exercise the packaged extension as a user in a disposable Chrome for Testing profile.
// See extension/README.md for setup. No real site, account or profile is used.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");

async function run() {
  const ext = path.resolve(process.argv[2] || "extension");
  const screenshots = path.resolve("dist/store");
  fs.mkdirSync(screenshots, { recursive: true });
  const ctx = await chromium.launchPersistentContext("", {
    channel: "chromium", headless: true, viewport: { width: 1280, height: 800 },
    args: ["--enable-unsafe-extension-debugging", "--disable-extensions-except=" + ext, "--load-extension=" + ext],
  });
  ctx.setDefaultTimeout(7000);
  const errors = [];
  ctx.on("weberror", e => errors.push(e.error().message));
  ctx.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
  try {
    const worker = ctx.serviceWorkers()[0] || await ctx.waitForEvent("serviceworker");
    const id = new URL(worker.url()).hostname;
    const dashURL = "chrome-extension://" + id + "/dashboard.html";
    const dash = ctx.pages().find(p => p.url() === dashURL) || await ctx.waitForEvent("page");
    await dash.waitForURL(dashURL);
    const read = () => worker.evaluate(() => chrome.storage.local.get(null));
    let tabId;
    const badge = () => worker.evaluate(tabId => chrome.action.getBadgeText(tabId ? {tabId} : {}),tabId);
    const title = () => worker.evaluate(tabId => chrome.action.getTitle({tabId}),tabId);
    const state = () => worker.evaluate(async id => (await chrome.storage.session.get(String(id)))[id],tabId);
    const until = async (predicate) => {
      for (let i = 0; i < 70; i++) {
        if (await predicate()) return;
        await dash.waitForTimeout(100);
      }
      assert.fail("Timed out waiting for " + predicate);
    };
    const count = n => until(async () => ((await read()).history || []).length === n);
    const capture = async name => {
      await dash.evaluate(() => document.fonts.ready);
      await dash.mouse.move(0,0);
      await dash.screenshot({ path: path.join(screenshots, name + ".png"), animations: "disabled" });
    };
    const nav = async name => {
      await dash.click('nav a[href="#' + name + '"]');
      await dash.locator("#" + name).waitFor();
    };
    await dash.locator("#checkin").waitFor();
    await capture("check-in");
    await dash.click("#sample");
    assert.equal(await dash.isVisible("#save"), false);
    assert.equal(await dash.textContent("#text"), "Low");
    await dash.click("#sample");
    assert.equal(await dash.textContent("#text"), "Medium");
    assert.equal(await dash.textContent(".bands .selected"), "Medium 41–60");
    await capture("example");
    await dash.click("#sample");
    assert.equal(await dash.textContent("#text"), "High");
    await dash.click("#reset");
    await dash.click("#analyze");
    assert.match(await dash.textContent("#feedback"), /8 English words/);
    await dash.fill("#journal", "I am very");
    await dash.click("#analyze");
    assert.equal(await dash.isVisible("#save"),false);
    assert.equal(await dash.textContent("#reading"),"—");
    for (const [phrase, expected] of [
      ["Im very panicking and streessed", "High"], ["I am not stressed", "Low"],
      ["I am cooll", "Low"], ["I was panicking but now feeling calm", "Low"], ["I'm not calm", "High"], ["I feel relaxed now", "Low"],
      ["I am stressed but now I feel calm", "Low"], ["I am calm but I am stressed", "High"],
    ]) {
      await dash.fill("#journal", phrase);
      await dash.click("#analyze");
      assert.equal(await dash.textContent("#text"), expected, phrase);
    }
    await dash.fill("#journal", "I enjoy this quiet day and a walk outside");
    await dash.click("#analyze");
    assert.equal(await dash.textContent("#typing"), "Too few keys");
    await dash.click("#reset");
    const phrase = "I love taking a long walk outside after lunch";
    await dash.locator("#journal").pressSequentially(phrase, {delay: 10});
    await dash.click("#analyze");
    assert.doesNotMatch(await dash.textContent("#typing"), /Too few|—/);
    await dash.click("#help");
    assert.match(await dash.textContent("#comparison"), /Rhythm alone/);
    await dash.click("#about button");
    const textScore = await dash.evaluate(() => StressEngine.textProbs(document.getElementById("journal").value).High);
    assert.equal(await dash.textContent("#reading"), String(Math.round(100 * textScore)));
    await count(0);
    await dash.click("#save");
    await count(1);
    await dash.waitForFunction(() => document.querySelector("#save").hidden);
    await dash.locator("#quickRating button").nth(1).click();
    await until(async () => (await read()).history[0].rating === "Medium");
    assert.equal((await read()).history[0].site,"Check-in");
    assert.equal((await read()).history[0].probs.High, textScore);
    assert.deepEqual(await dash.evaluate(() =>
      [0, 0.4, 0.4049, 0.405, 0.41, 0.5, 0.6, 0.6049, 0.605, 0.61, 1].map(High => StressRecent.describe({High}))),
      ["Low","Low","Low","Medium","Medium","Medium","Medium","Medium","High","High","High"]);
    assert.equal(await badge(), ""); // private check-in never leaks to websites

    // Chrome's test-only action API opens the real popup with activeTab.
    const page = await ctx.newPage();
    await page.route("http://127.0.0.1/**", r => r.fulfill({ contentType: "text/html",
      body: '<textarea></textarea><input type="password"><input autocomplete="cc-number"><input autocomplete="one-time-code"><input type="email"><iframe srcdoc="<textarea></textarea>"></iframe>' }));
    await page.goto("http://127.0.0.1/test");
    tabId = await worker.evaluate(async url => (await chrome.tabs.query({})).find(t => t.url === url)?.id, page.url());
    const cdp = await ctx.browser().newBrowserCDPSession();
    async function toggle(on) {
      await page.bringToFront();
      const {targetInfos} = await cdp.send("Target.getTargets", {filter:[{type:"tab"}]});
      const {targetId} = targetInfos.find(t => t.url === page.url());
      await cdp.send("Extensions.triggerAction", {id, targetId});
      await dash.waitForFunction(() => chrome.extension.getViews({type:"popup"})[0]
        ?.document.querySelector("#active")?.disabled === false);
      tabId = await worker.evaluate(async () => (await chrome.tabs.query({active:true,currentWindow:true}))[0].id);
      const was = await dash.evaluate(() => {
        const button = chrome.extension.getViews({type:"popup"})[0].document.querySelector("#active");
        const doc = button.ownerDocument;
        const latest = doc.getElementById("latest");
        if (!latest.hidden) {
          latest.open = true;
          if (doc.body.offsetHeight > 600) throw Error("Expanded popup overflows Chrome");
          latest.open = false;
        }
        const old = button.checked;
        button.click();
        return old;
      });
      assert.equal(was, !on);
      await dash.waitForFunction(on => {
        const button = chrome.extension.getViews({type:"popup"})[0]?.document.querySelector("#active");
        return button && !button.disabled && button.checked === on;
      }, on);
      await dash.evaluate(() => chrome.extension.getViews({type:"popup"})[0].close());
    }
    const type = field => page.locator(field).pressSequentially(phrase);
    await type("textarea");
    await page.waitForTimeout(2200);
    await count(1);
    await toggle(true);
    for (const input of await page.locator("input").all()) await input.pressSequentially(phrase);
    await page.frameLocator("iframe").locator("textarea").pressSequentially(phrase);
    await page.waitForTimeout(2200);
    await count(1);
    await type("textarea");
    await count(2);
    const stored = await read();
    assert.equal(stored.history.at(-1).site, "Private page");
    assert.ok(!JSON.stringify(stored).includes(phrase));
    assert.ok(!JSON.stringify(stored).includes("127.0.0.1"));
    await toggle(false);
    await type("textarea");
    await page.waitForTimeout(2200);
    await count(2);

    await dash.bringToFront();
    await nav("settings");
    await dash.check("#saveSites");
    await toggle(true);
    await type("textarea");
    await count(3);
    assert.equal((await read()).history.at(-1).site, "127.0.0.1");
    await page.reload();
    await until(() => dash.evaluate(async () => !Object.keys(await chrome.storage.session.get(null)).length));
    await type("textarea");
    await page.waitForTimeout(2200);
    await count(3);
    await toggle(true);
    await dash.bringToFront();
    await dash.click("#stopAll");
    await dash.waitForFunction(() => document.querySelector("#stopAll").disabled);
    await dash.uncheck("#saveSites");
    await capture("settings");
    await nav("history");
    await dash.locator("#timeline svg").waitFor();
    await dash.click('[data-range="7"]');
    await dash.locator("#heat").waitFor();
    await dash.click("button.siterow");
    await dash.click("#siteChip");
    await dash.goto(dashURL + "#week");
    await dash.locator('[data-range="7"].on').waitFor();
    await dash.click("summary");
    await dash.locator("#table td").first().waitFor();
    await dash.setViewportSize({width:390,height:844});
    for (const name of ["history","settings","checkin"]) {
      await nav(name);
      assert.equal(await dash.evaluate(() => document.documentElement.scrollWidth),390,name);
    }
    await dash.setViewportSize({width:1280,height:800});
    await nav("history");
    dash.once("dialog", dlg => dlg.accept());
    await dash.click("#clear");
    await count(0);
    await dash.locator("#empty").waitFor();
    assert.equal((await read()).lastResult,null);
    assert.equal(await badge(),"");
    // A previous reading must not dilute the current indicator.
    const manifest = await worker.evaluate(() => chrome.runtime.getManifest());
    assert.ok(![...manifest.permissions, ...(manifest.optional_permissions || [])].includes("notifications"));
    assert.equal(await title(), "Cadence");
    const medium = "I have a presentation tomorrow and I still need to finish writing my notes.";
    const high = "I am worried and feel overwhelmed by the pressure at work today.";
    const field = page.locator("textarea");
    async function live(text, expected, priorCount) {
      await field.pressSequentially(text);
      const end = Date.now();
      for (let i = 0; i < 80 && await badge() !== expected; i++) await page.waitForTimeout(10);
      await worker.evaluate(() => queue);
      const elapsed = Date.now() - end;
      assert.equal(await badge(), expected, text);
      assert.ok(elapsed < 650, "Live indicator took " + elapsed + "ms");
      const preview = (await state()).reading;
      assert.ok(preview.live && !JSON.stringify(preview).includes(text));
      assert.match(await title(), /Live preview/);
      assert.equal(((await read()).history || []).length, priorCount);
      console.log("Last key to " + expected + " preview:", elapsed, "ms");
    }
    const write = async (text, expected, label, color) => {
      await live(text, label === "Medium" ? "MED" : label.toUpperCase(), expected - 1);
      await count(expected);
      await worker.evaluate(() => queue);
      assert.equal((await state()).reading?.live, undefined);
      const entry = (await read()).history.at(-1);
      assert.equal(entry.label, label);
      assert.equal(await badge(), label === "Medium" ? "MED" : label.toUpperCase());
      assert.equal(await title(),
        "Cadence · " + label + " signal · " + Math.round(100 * entry.probs.High) + "/100");
      assert.deepEqual(await worker.evaluate(tabId => chrome.action.getBadgeBackgroundColor({tabId}), tabId), color);
    };
    await toggle(true);
    // The first reading, a change in the same sentence and a selection
    // replacement must all update before the burst commits to history.
    await live("Im very panicking and streessed", "HIGH", 0);
    assert.equal(await worker.evaluate(() => chrome.action.getBadgeText({})), "");
    await live(" but now I feel calm", "LOW", 0);
    await field.selectText();
    await live("I'm stressed", "HIGH", 0);
    await field.selectText();
    await live("I am cooll", "LOW", 0);
    await field.selectText();
    await field.press("Backspace");
    await until(async () => await badge() === "");
    await count(0);
    await live("I am stressed", "HIGH", 0);
    await field.selectText();
    await live("I am doing fine", "LOW", 0);
    await field.selectText();
    await live("I am slightly anxious", "HIGH", 0);
    await field.selectText();
    await live("I am not feeling stressed anymore", "LOW", 0);
    await field.selectText();
    await field.pressSequentially("I am writing a report about stress detection");
    await page.waitForTimeout(250);
    assert.equal(await badge(), "");
    assert.match(await title(), /Waiting/);
    await field.selectText();
    await write(medium, 1, "Medium", [181,105,0,255]);
    await write(high, 2, "High", [202,57,71,255]);
    await write("I am not stressed anymore", 3, "Low", [20,129,83,255]);
    // Catch a regression where a debounce only ran after typing stopped.
    await field.pressSequentially("I am stressed ");
    await field.pressSequentially("about", { delay: 60 });
    assert.equal(await badge(), "HIGH");
    await field.selectText();
    await field.press("Backspace");
    await until(async () => await badge() === "");
    await count(3);
    await dash.bringToFront();
    await nav("settings");
    assert.equal(await dash.locator("canvas[data-logo]").count(), 3);
    await dash.click("#stopAll");
    await nav("history");
    await dash.locator("#mixLegend .bg-Medium").waitFor();
    assert.match(await dash.textContent("#mixLegend"), /Medium .*\(1\)/);
    dash.once("dialog", dlg => dlg.accept());
    await dash.click("#clear");
    await count(0);
    await until(async () => await badge() === "");
    assert.equal(await title(), "Cadence");
    await nav("settings");
    await dash.check("#personalize");
    await nav("checkin");
    await dash.evaluate(async () => {
      for (let i=0; i<6; i++) {
        const events = Array.from({length:25},(_,j)=>({ev:"down",key:"",t:j*(120+i*10)}));
        await command("checkin",{result: StressEngine.predict("I feel calm now",events)});
      }
    });
    await nav("history");
    await dash.locator(".paceCard").first().waitFor();
    await dash.setViewportSize({width:390,height:844});
    assert.equal(await dash.evaluate(() => document.documentElement.scrollWidth),390);
    await dash.setViewportSize({width:1280,height:800});
    assert.match(await dash.textContent("#paceStats"), /Usual 140 ms/);
    await dash.locator("#records .ratings button").first().click();
    await until(async () => (await read()).history.at(-1).rating === "Low");
    const download = dash.waitForEvent("download");
    await dash.click("#export");
    const csv = fs.readFileSync(await (await download).path(),"utf8");
    assert.match(csv,/self_rating/);
    assert.ok(!csv.includes("Check-in"));
    dash.once("dialog", dlg => dlg.accept());
    await dash.locator("#records .ghost").first().click();
    await count(5);
    await nav("settings");
    dash.once("dialog", dlg => dlg.accept());
    await dash.uncheck("#personalize");
    await until(async () => (await read()).history.every(h => !h.rhythm));
    await dash.uncheck("#savePages");
    await toggle(true);
    await field.selectText();
    await live("mujhe tension hai", "HIGH", 5);
    await page.waitForTimeout(1100);
    assert.equal(await badge(),"HIGH");
    await count(5);
    await worker.evaluate(async id => {
      const s = (await session.get(String(id)))[id];
      s.reading.t -= 11 * 60000;
      await session.set({[id]:s});
      await enqueue(refresh);
    },tabId);
    assert.equal(await badge(),"");
    await toggle(false);
    await dash.bringToFront();
    await nav("history");
    dash.once("dialog", dlg => dlg.accept());
    await dash.click("#clear");
    await count(0);
    // Concurrent responses share one worker queue. Clear must win over prior saves.
    const batch = await dash.evaluate(async () => {
      const result = StressEngine.predict("A calm and peaceful afternoon with my friends", []);
      const save = () => command("checkin", { result });
      await Promise.all(Array.from({length: 8}, save));
      const n = (await chrome.storage.local.get("history")).history.length;
      await Promise.all([save(), command("clear")]);
      return n;
    });
    assert.equal(batch, 8);
    await count(0);

    // Move fixture timestamps instead of depending on the browser's wall clock.
    const expiry = await worker.evaluate(async () => {
      const now = Date.now();
      const old = {t:now - 31 * 86400000, label:"Low", probs:{Low:1,Medium:0,High:0}};
      const stale = { ...old, t:now - 11 * 60000 };
      await chrome.storage.local.set({ history:[old,stale], lastResult:stale });
      await enqueue(refresh);
      const alarm = await chrome.alarms.get("refresh-level");
      const retained = (await chrome.storage.local.get("history")).history;
      const badge = await chrome.action.getBadgeText({});
      await chrome.storage.local.set({history:[old],lastResult:old});
      await enqueue(refresh);
      const cap = prune(Array.from({length:5002}, () => stale), now).length;
      return { cap, badge, onlyStale: retained.length === 1 && retained[0].t === stale.t,
        alarm: alarm.scheduledTime === stale.t + 30 * 86400000 + 1000 };
    });
    assert.deepEqual(expiry,{ cap:5000, badge:"", onlyStale:true, alarm:true });
    await count(0);
    assert.equal((await read()).lastResult,null);
    await nav("settings");
    await dash.click('a[href="privacy.html"]');
    await dash.waitForURL("**/privacy.html");
    assert.match(await dash.textContent("h1"), /privacy policy/i);
    assert.deepEqual(errors,[]);
    console.log("PASS — first run, check-ins, live popup, consent, sensitive fields, frames, privacy, reload, stop, history, responsive layout, toolbar indicators, expiry, deletion, concurrent saves, retention and privacy policy");
  } finally {
    await ctx.close();
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
