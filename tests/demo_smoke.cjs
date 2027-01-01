// Run against a local Flask instance. Only the explicit research comparison
// is allowed to send an input to the local API.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const url = process.argv[2] || "http://127.0.0.1:8765";
(async()=>{
  const b = await chromium.launch({channel:"chromium", headless:true});
  try {
    const p=await b.newPage();
    p.setDefaultTimeout(5000);
    const requests=[], errors=[];
    p.on("pageerror",e=>errors.push(e.message));
    p.on("request",r=>{ if (r.method()==="POST") requests.push(r.url()); });
    await p.goto(url);
    for (const [phrase, label] of [["I am not stressed","Low"],["I am panicking","High"],
      ["I have a presentation tomorrow and I still need to finish writing my notes.","Medium"],
      ["मैं ठीक हूँ","Low"],["My friend is stressed about an exam tomorrow","Waiting"]]) {
      await p.fill("#box",phrase);
      await p.waitForFunction(label=>document.querySelector("#reading").textContent.startsWith(label),label);
    }
    assert.deepEqual(requests,[]);
    assert.deepEqual(errors,[]);
    console.log("PASS — same scoring in the demo, no predictions sent by default");
  } finally { await b.close(); }
})().catch(e=>{console.error(e);process.exitCode=1});
