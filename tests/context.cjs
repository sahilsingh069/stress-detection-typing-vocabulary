// Designed examples for regression testing. No clinical or accuracy claims.
const assert = require("node:assert/strict");
require("../extension/model.js");
require("../extension/engine.js");
require("../extension/recent.js");
const cases = {
  High: ["I am very stressed", "Im very panicking and streessed", "I am slightly anxious",
    "I feel overwhelmed", "I feel calm but now I am worried", "I'm not calm", "I'm worried",
    "मैं परेशान हूँ", "मुझे घबराहट हो रही है", "mujhe tension hai", "main bahut pareshan hu"],
  Low: ["I am doing fine", "I am not feeling stressed anymore", "I feel a little better",
    "I am not really stressed", "I feel calm after being stressed", "I am cooll",
    "I have no stress at all right now", "I feel stressed but now I'm calm",
    "I was stressed yesterday but everything is fine now", "I am happy", "All good",
    "मैं ठीक हूँ", "मुझे तनाव नहीं है", "ab main theek hoon", "mujhe tension nahi hai"],
  Medium: ["I have a presentation tomorrow and I still need to finish writing my notes."],
  Waiting: ["", "I am", "I was stressed yesterday", "I am less stressed now",
    "I am writing a report about stress detection", "My friend is stressed about an exam tomorrow",
    'My friend said "I am stressed" after the exam.', "यह एक किताब है", "I am very"],
};
for (const [expected, drafts] of Object.entries(cases)) {
  for (const draft of drafts) {
    const result = StressEngine.predict(draft, []);
    const actual = result.text ? StressRecent.describe(result.text.probs) : "Waiting";
    assert.equal(actual, expected, draft);
    assert.ok(StressRecent.reasons[result.reason]);
  }
}
console.log("PASS", Object.values(cases).flat().length, "context examples");
