# Cadence · Typing Stress Estimator

Cadence is the Chrome demo for the UPES research project. It uses the bundled JavaScript models. No server, Python installation, account, API key or training files are needed to use it.

## Install in desktop Chrome

1. Open `chrome://extensions` in Chrome 116 or later.
2. Turn on **Developer mode** and choose **Load unpacked**.
3. Select the **extension** directory containing `manifest.json`. If you received a Cadence release ZIP, extract it and select the extracted directory instead.
4. Pin **Cadence** from Chrome's extensions menu. Keep that directory in place.

If you previously loaded this same folder, click **Reload** on the extension card and refresh open websites. The 3.5 release starts with no pages active. Existing estimates from earlier versions may include site names. Remove them under **Settings → Delete history**.

![Check-in with a built-in sample](../docs/chrome/example.png)

## A one-minute demo

- **Try a sample** on the Check-in page. Click again for Medium, then once more for High. Samples use vocabulary alone and stay out of history.
- **Clear** and type several sentences in English. Select **Analyze**. Only **Save to history** stores the check-in estimate.
- **Analyze this page** in the toolbar popup lets you test a regular website. In an ordinary text area, type “I am stressed” followed by “but now I feel calm”. The logo should switch from HIGH to LOW. Cadence previews the reading at word boundaries or after a 140 ms pause. A one-second pause saves the estimate if website history is on. Incomplete fragments get a two-second grace period. A burst also ends at 400 keys or when the document is hidden.
- **History** shows the score and class distribution, timeline, source breakdown, weekday heatmap and data tables. Use **7 days** for the heatmap. Select a source to filter when more than one is present.
- **Settings** explains the logo, lets you stop all active pages, optionally record hostnames or delete history.

Page mode stops when switched off, when you leave the document, or on reload. Sites can navigate without replacing the document. Turn it off manually on those sites. Chrome's internal pages and some protected sites cannot run extensions. Iframes, pasted page text, custom editors and composition input may be skipped. Do not enable analysis on sensitive sites.

## Personal controls

- **Personal typing baseline** is off by default. Turn it on in Settings to store median key gaps and correction percentages. The sixth eligible saved reading can be compared with the preceding five. History uses up to 30 prior eligible readings across sources. Turning the baseline off removes these summaries.
- **Save website estimates** can be disabled for live-only use. Check-ins always require an explicit save. Deleting individual readings removes their ratings too.
- **Reading journal** lets you assign a private rating and compare it to the band. Select it again to remove it. Export writes the filtered timestamps, scores, bands, ratings and optional rhythm summaries to a CSV on your computer. Keep that file private. Deleting history cannot erase exported files.
- **Language** is primarily English. Selected statements such as “मैं ठीक हूँ” and “mujhe tension hai” use English equivalents. This is limited phrase matching. Native input methods vary. Try the check-in for unsupported editors.

## Reading the icon

Pin Cadence from Chrome’s Extensions menu. The waveform changes color and height with a live preview on enabled pages. Each enabled tab shows only its own reading. The popup labels older saved results separately. Hover over the logo to see the level and score. Cadence sends no desktop notifications.

![Low, Medium and High toolbar icons](../docs/chrome/indicator.png)

The logo returns to purple on a new draft, on insufficient context, after ten minutes or when you clear history. Samples and unsaved drafts leave the toolbar unchanged.

![Cadence popup](../docs/chrome/popup.png)

## Interpreting results

| Surface | Meaning |
|---|---|
| Check-in | Use a direct statement like “I feel happy” or at least eight English words. Cadence emphasizes the latest recognized statement of how you feel. It handles some extra letters and negations. The rhythm chart shows up to 32 recent gaps. |
| Score | The text model's High probability multiplied by 100. This describes the writing and cannot measure a person's stress percentage. |
| Toolbar | LOW at 0–40, MED at 41–60 and HIGH at 61–100 after rounding. Medium is a middle score from a binary model. The badge previews new readings and shows the current tab’s band for up to ten minutes. |
| Typing rhythm | Median milliseconds between key presses for the latest 15–400 key burst. Longer bars mean longer pauses. Open the information button after analyzing to compare the experimental typing and blended models. |
| Vocabulary | The base model achieved 77.34% binary accuracy and 0.773 macro F1 on 715 official Dreaddit test excerpts. Short statements have no separate accuracy estimate. See [the benchmark and limitations](../docs/chrome/BENCHMARK.md). |
| Earlier history | Existing scores are preserved. History applies current bands to stored scores. New estimates use text only because typing alone performed near chance on unseen people. |

These experimental estimates are for self-reflection. They cannot diagnose stress. The higher-scoring transformer experiments in the research report run separately.

## Privacy and implementation

The popup requests a single page session. Chrome injects the packaged model, engine and listener only into the selected top-level document. It processes new typing in memory and sends model outputs to the service worker. The worker accepts estimates from the authorized document and writes a restricted set of fields. The local history cap is 30 days or 5,000 entries, whichever comes first. See the [privacy policy](privacy.html) and [release guide](../docs/chrome/RELEASE.md).

`export_extension_model.py` regenerates model.js. The Python parity tests check that the JavaScript calculations reproduce the corresponding Python models. The release package already includes the weights.

## Build and verify from the repository root

Python 3.9+ suffices to package the tracked runtime files. Run the browser test with Node 22+ and Playwright. The commands below use a temporary dependency directory under the ignored dist folder.

```bash
python3 scripts/package_extension.py
unzip -oq dist/Cadence-3.5.0.zip -d dist/test-release
npm install --prefix dist/qa playwright@1.66.1
node dist/qa/node_modules/playwright/cli.js install chromium --no-shell
node tests/context.cjs
NODE_PATH="$PWD/dist/qa/node_modules" node tests/chrome_smoke.cjs dist/test-release
NODE_PATH="$PWD/dist/qa/node_modules" node tests/study_smoke.cjs
```

The test runs Chrome for Testing in an isolated disposable profile and checks all three color bands, hover text and badge expiry. It opens the real toolbar popup using Chrome's test-only debugging API and exercises a local fixture. It also creates 1280 × 800 store screenshots in `dist/store/`. Test dependencies and browser flags are never included in the ZIP.

With research dependencies and datasets installed, run `python -m unittest discover -s tests` to check the Python pipelines and model parity.
