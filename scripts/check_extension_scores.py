"""Compare the raw model with the extension's input rules on Dreaddit."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import config

RUN = """
require("./extension/model.js");
require("./extension/engine.js");
const texts = JSON.parse(require("fs").readFileSync(0, "utf8"));
const results = texts.map(text => [
  StressEngine.textProbs(text).High,
  StressEngine.predict(text, []).text?.probs.High ?? null,
]);
process.stdout.write(JSON.stringify(results));
"""


def main():
    test = pd.read_csv(config.DREADDIT_TEST_PATH)
    completed = subprocess.run(
        [os.environ.get("ENGINE_NODE") or "node", "-e", RUN], cwd=ROOT,
        input=json.dumps(test.text.tolist()), capture_output=True, text=True, check=True,
    )
    scores = json.loads(completed.stdout)
    for name, column in zip(("Base model", "Extension"), zip(*scores, strict=True), strict=True):
        pairs = [(score, y) for score, y in zip(column, test.label, strict=True) if score is not None]
        correct = sum((score >= .5) == y for score, y in pairs)
        print(f"{name} {correct}/{len(pairs)} correct ({correct/len(pairs):.2%}), "
              f"{len(test)-len(pairs)} skipped")


if __name__ == "__main__":
    main()
