# Cadence · Typing Stress Estimator

Cadence is the Chrome demo for the UPES research project. It uses the bundled JavaScript models. No server, Python installation, account, API key or training files are needed to use it.

## Install in desktop Chrome

1. Open `chrome://extensions` in Chrome 116 or later.
2. Turn on **Developer mode** and choose **Load unpacked**.
3. Select the **extension** directory containing `manifest.json`. If you received a Cadence release ZIP, extract it and select the extracted directory instead.
4. Pin **Cadence** from Chrome's extensions menu. Keep that directory in place.

If you previously loaded this same folder, click **Reload** on the extension card and refresh open websites. The 3.0 release starts with no pages active. Existing estimates from earlier versions may include site names. Remove them under **Settings → Delete history**.

![Check-in with a built-in sample](../docs/chrome/example.png)

## A one-minute demo

- **Try a sample** on the Check-in page. Click again for a contrasting example. Samples use vocabulary alone and stay out of history.
- **Clear** and type several sentences in English. Select **Analyze**. Only **Save to history** stores the check-in estimate.
- **Analyze this page** in the toolbar popup lets you test a regular website. In an ordinary text area, type at least 15 keys and three English words without a two-second pause. Then pause for two seconds. The badge updates and the estimate is saved. A burst also ends at 400 keys or when the document is hidden.
- **History** shows the score and class distribution, timeline, source breakdown, weekday heatmap and data tables. Use **7 days** for the heatmap. Select a source to filter when more than one is present.
- **Settings** lets you stop all active pages, optionally record hostnames, request break reminders or delete history. Reminders require notification permission and three consecutive High page estimates in ten minutes. They are limited to one per 30 minutes.

Page mode stops when switched off, when you leave the document, or on reload. Sites can navigate without replacing the document. Turn it off manually on those sites. Chrome's internal pages and some protected sites cannot run extensions. Iframes, pasted page text, custom editors and composition input may be skipped. Do not enable analysis on sensitive sites.

## Interpreting results

| Surface | Meaning |
|---|---|
| Check-in | At least three space-separated tokens containing Latin letters. The text model uses the entire draft. Rhythm uses up to 400 keys from the latest burst, with a minimum of 15. |
| Score | 100 × (High weight + 0.5 × Medium weight). It is a model summary, never a measured stress percentage. |
| Toolbar | LOW, MED or HIGH is the strongest class after averaging up to five saved estimates from the last ten minutes. The badge disappears when the window expires. |
| Typing rhythm | Unclear means no class reached 50%. The model performed at chance on short bursts from unseen people. |
| Vocabulary | The classical model scored 0.761 macro F1 in the Dreaddit experiment. Its training domain was Reddit. It has only Low and High classes. |
| Combined | 75% vocabulary and 25% rhythm. Medium cannot win a single combined prediction. Live page mode requires enough vocabulary and skips typing-only predictions. Older history can include typing-only results. |

These experimental estimates are for self-reflection. They cannot diagnose stress. The higher-scoring transformer experiments in the research report run separately.

## Privacy and implementation

The popup requests a single page session. Chrome injects the packaged model, engine and listener only into the selected top-level document. It processes new typing in memory and sends model outputs to the service worker. The worker accepts estimates from the authorized document and writes a restricted set of fields. The local history cap is 30 days or 5,000 entries, whichever comes first. See the [privacy policy](privacy.html) and [release guide](../docs/chrome/RELEASE.md).

`export_extension_model.py` regenerates model.js. The Python parity tests check that the JavaScript calculations reproduce the corresponding Python models. The release package already includes the weights.

## Build and verify from the repository root

Python 3.9+ suffices to package the tracked runtime files. Run the browser test with Node 22+ and Playwright. The commands below use a temporary dependency directory under the ignored dist folder.

```bash
python3 scripts/package_extension.py
unzip -oq dist/Cadence-3.0.0.zip -d dist/test-release
npm install --prefix dist/qa playwright@1.66.1
node dist/qa/node_modules/playwright/cli.js install chromium --no-shell
NODE_PATH="$PWD/dist/qa/node_modules" node tests/chrome_smoke.cjs dist/test-release
```

The test runs Chrome for Testing in an isolated disposable profile. It opens the real toolbar popup using Chrome's test-only debugging API and exercises a local fixture. It also creates 1280 × 800 store screenshots in `dist/store/`. Test dependencies and browser flags are never included in the ZIP.

With research dependencies and datasets installed, run `python -m unittest discover -s tests` to check the Python pipelines and model parity.
