# Cadence · Typing Stress Estimator

Cadence is the Chrome demo for the UPES research project. It uses the bundled JavaScript models. No server, Python installation, account, API key or training files are needed to use it.

## Install in desktop Chrome

1. Open `chrome://extensions` in Chrome 116 or later.
2. Turn on **Developer mode** and choose **Load unpacked**.
3. Select the **extension** directory containing `manifest.json`. If you received a Cadence release ZIP, extract it and select the extracted directory instead.
4. Pin **Cadence** from Chrome's extensions menu. Keep that directory in place.

If you previously loaded this same folder, click **Reload** on the extension card and refresh open websites. The 3.2 release starts with no pages active. Existing estimates from earlier versions may include site names. Remove them under **Settings → Delete history**.

![Check-in with a built-in sample](../docs/chrome/example.png)

## A one-minute demo

- **Try a sample** on the Check-in page. Click again for Medium, then once more for High. Samples use vocabulary alone and stay out of history.
- **Clear** and type several sentences in English. Select **Analyze**. Only **Save to history** stores the check-in estimate.
- **Analyze this page** in the toolbar popup lets you test a regular website. In an ordinary text area, type at least 15 keys and eight English words in a single burst. Pause for one second after reaching both minimums. Shorter fragments get a two-second grace period. The badge updates and the estimate is saved. A burst also ends at 400 keys or when the document is hidden.
- **History** shows the score and class distribution, timeline, source breakdown, weekday heatmap and data tables. Use **7 days** for the heatmap. Select a source to filter when more than one is present.
- **Settings** lets you stop all active pages, optionally record hostnames, request break reminders or delete history. Reminders are off by default. Turn them on under **Settings → Break reminders** and grant Chrome notification permission. Use **Send test** to check delivery.

Page mode stops when switched off, when you leave the document, or on reload. Sites can navigate without replacing the document. Turn it off manually on those sites. Chrome's internal pages and some protected sites cannot run extensions. Iframes, pasted page text, custom editors and composition input may be skipped. Do not enable analysis on sensitive sites.

## When reminders appear

The first Medium or High website estimate triggers a reminder when enabled. Low scores, sample text and private check-ins never trigger automatic notifications. Choose **High only** to skip Medium alerts. Repeat reminders wait 10 minutes by default, adjustable to 1, 5, 10 or 30 minutes. High can follow a Medium reminder immediately. There is no delayed queue of stale alerts.

Reminders use the latest page reading. The badge uses a recent average, so its band can differ. The notification shows the band without the site name or words. System settings can delay or hide it.

![Cadence popup](../docs/chrome/popup.png)

## Interpreting results

| Surface | Meaning |
|---|---|
| Check-in | At least eight space-separated words containing Latin letters. The model analyzes the full draft. The rhythm chart shows up to 32 recent gaps. |
| Score | The text model's High probability multiplied by 100. This describes the writing and cannot measure a person's stress percentage. |
| Toolbar | LOW at 0–40, MED at 41–60 and HIGH at 61–100 after rounding. Medium is a middle score from a binary model. The badge averages up to five saved readings from the last ten minutes. It disappears when the window expires. |
| Typing rhythm | Median milliseconds between key presses for the latest 15–400 key burst. Longer bars mean longer pauses. Open the information button after analyzing to compare the experimental typing and blended models. |
| Vocabulary | 77.34% binary accuracy and 0.773 macro F1 on 715 official Dreaddit test excerpts. See [the benchmark and limitations](../docs/chrome/BENCHMARK.md). |
| Earlier history | Existing scores are preserved. History applies current bands to stored scores. New estimates use text only because typing alone performed near chance on unseen people. |

These experimental estimates are for self-reflection. They cannot diagnose stress. The higher-scoring transformer experiments in the research report run separately.

## Privacy and implementation

The popup requests a single page session. Chrome injects the packaged model, engine and listener only into the selected top-level document. It processes new typing in memory and sends model outputs to the service worker. The worker accepts estimates from the authorized document and writes a restricted set of fields. The local history cap is 30 days or 5,000 entries, whichever comes first. See the [privacy policy](privacy.html) and [release guide](../docs/chrome/RELEASE.md).

`export_extension_model.py` regenerates model.js. The Python parity tests check that the JavaScript calculations reproduce the corresponding Python models. The release package already includes the weights.

## Build and verify from the repository root

Python 3.9+ suffices to package the tracked runtime files. Run the browser test with Node 22+ and Playwright. The commands below use a temporary dependency directory under the ignored dist folder.

```bash
python3 scripts/package_extension.py
unzip -oq dist/Cadence-3.2.0.zip -d dist/test-release
npm install --prefix dist/qa playwright@1.66.1
node dist/qa/node_modules/playwright/cli.js install chromium --no-shell
NODE_PATH="$PWD/dist/qa/node_modules" node tests/chrome_smoke.cjs dist/test-release
```

The test runs Chrome for Testing in an isolated disposable profile and intercepts desktop notification requests before system delivery. It opens the real toolbar popup using Chrome's test-only debugging API and exercises a local fixture. It also creates 1280 × 800 store screenshots in `dist/store/`. Test dependencies and browser flags are never included in the ZIP.

With research dependencies and datasets installed, run `python -m unittest discover -s tests` to check the Python pipelines and model parity.
