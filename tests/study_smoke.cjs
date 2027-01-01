// Run against a disposable browser with fictional input. No study files are downloaded.
const { chromium } = require("playwright");
const { pathToFileURL } = require("node:url");
const assert = require("node:assert/strict");
const path = require("node:path");

(async () => {
  const browser = await chromium.launch({channel:"chromium",headless:true});
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(5000);
    const errors = [];
    page.on("pageerror", e=>errors.push(e.message));
    await page.goto(pathToFileURL(path.resolve("collector/typing_collector.html")).href);
    async function start(id, expected) {
      await page.fill("#pid",id);
      await page.check("#consent");
      await page.click("#btnStart");
      assert.equal(await page.textContent("#briefCond"), expected);
      await page.click("#btnBegin");
      await page.locator("#entry").pressSequentially("A fictional paragraph long enough to check the timing and withdrawal controls.");
      await page.click("#btnDone");
    }
    await start("P01","Relaxed");
    page.once("dialog",d=>d.accept());
    await Promise.all([page.waitForEvent("load"),page.click("#withdraw")]);
    await page.locator("#s-consent").waitFor();
    assert.deepEqual(await page.evaluate(()=>[state.sessions.length,state.blockSessions.length,localStorage.length]),[0,0,0]);
    await start("P02","Time pressure");
    for (let i=0;i<10;i++) {
      if (i===5) {
        await page.click("#btnBegin");
        await page.locator("#entry").pressSequentially("A second fictional paragraph to test the copy task without any time pressure.");
        await page.click("#btnDone");
      } else if (i>0) {
        if (i===1 || i===6) await page.click("#btnBegin");
        await page.waitForSelector("#reply:enabled");
        await page.locator("#reply").pressSequentially("The weekend was nice and quiet.");
        await page.click("#btnSend");
      }
      await page.locator("#scaleStress button").nth(i%3).click();
      await page.locator("#scaleIntensity button").first().click();
      await page.locator("#scalePressure button").first().click();
      await page.click("#btnNext");
    }
    await page.locator("#s-done").waitFor();
    const report = await page.evaluate(()=>({
      ratings:state.sessions.map(s=>s.self_report_stress),
      events:keystrokesCsv(state.participant,state.sessions),
      backup:localStorage.getItem("stress_recorder_backup_v2")
    }));
    assert.deepEqual(report.ratings,Array.from({length:10},(_,i)=>["Low","Medium","High"][i%3]));
    assert.match(report.events,/Character,stroke-/);
    assert.doesNotMatch(report.events,/Key[A-Z]|,down,[a-zA-Z],/);
    assert.equal(report.backup,null);
    assert.deepEqual(errors,[]);
    console.log("PASS — withdrawal, both task orders, 10 separate ratings, masked keys and memory-only data");
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1});
