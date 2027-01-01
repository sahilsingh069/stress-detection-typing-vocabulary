# Stress Level Detection Using Typing Behavior and Text Vocabulary

Major Project, School of Computer Science, UPES Dehradun
Guided by Dr. Souvik Dev

| Name | SAP ID |
|---|---|
| Anshuman Tiwari | 500123925 |
| Sahil Panwar | 500124268 |
| Royal Bisht | 500124730 |

Cadence explores how English vocabulary and typing patterns relate to stress. The Chrome extension scores writing locally, displays three bands and compares typing rhythm with the user's earlier readings. The research pipelines test whether adding typing data helps on people the model has never seen.

## Try Cadence in Chrome

Open `chrome://extensions`, enable **Developer mode**, choose **Load unpacked**, and select [extension/](extension/). Pin **Cadence** and choose **Try a sample**. You can also enable analysis on a single page from the toolbar. Inference runs locally without a server or Python. The pinned logo changes color and shows LOW, MED or HIGH as you type. Try “I am stressed” followed by “I feel calm now” on a page you enable. Hover over the icon to see the score.

[Install and demo](extension/README.md) · [Browser model results](docs/chrome/BENCHMARK.md) · [Chrome Web Store release guide](docs/chrome/RELEASE.md) · [Privacy policy](extension/privacy.html)

![Cadence showing an example check-in](docs/chrome/example.png)

## New in 3.5

The indicator belongs to the enabled tab. Purple means the draft needs more context. Short statements, negation, recovery and some Hindi and Hinglish phrases use local context rules. Each reading has a brief explanation. Settings lets you switch off page history and opt in to a typing baseline. In History, rate a reading, delete it or export the filtered view without hostnames.

The [3.5 evaluation](docs/chrome/BENCHMARK.md) covers the packaged classifier, limitations and a new paired comparison on 23 SWELL participants. The optional Flask fusion experiment is separate from the default demo. The [study collector](docs/Data_Collection_Protocol.md) now asks for one rating per answer and keeps new sessions in memory.

## Research results

The search results below are historical runs. The 3.5 search code removes pooled key-pair references and cross-person median filling. Earlier search numbers should not be attributed to that revision without a fresh run.


| Component | State |
|---|---|
| Text vocabulary pipeline (Dreaddit) | Working: 76.2% accuracy, 0.762 macro F1 (majority baseline 52.3%) |
| Stronger text model (official Dreaddit split, `run_text_search.py`) | Done: DeBERTa + ELECTRA ensemble chosen on a development set, 81.5% accuracy, 0.814 macro F1, AUC 0.900 (classical 0.761; earlier ensemble 0.808) |
| Typing pipeline on Kaggle keystroke set | Below baseline: best 0.553 macro F1, 0.629 accuracy vs 0.639. 2 participants, cross-user macro F1 0.401 |
| SWELL-KW typing pipeline (`run_swell.py`) | Done (25 people, new participants held out): 3-class macro F1 0.424 vs 0.333 chance; neutral vs time pressure 0.596 vs 0.500. Weak but real signal |
| Paired experiment on SWELL-KW raw logs (`run_swell_paired.py`) | Done (23 people): no stress task significant after correction; fusion shows no measurable gain |
| EmoSurv, second paired dataset (`run_emosurv.py`) | Done (about 80 people, emotion labels): Dreaddit model transfers untrained (AUC 0.669); typing near chance on anger vs calm (0.519); fusion shows no gain |
| Typing search, nested (`run_typing_search.py`) | Done, per block on unseen people: keystrokes 3-class 0.506 vs 0.333 chance (corrected p = 0.02); with mouse and apps, neutral vs time pressure 0.764 (corrected p = 0.01). Neutral was always first. The earlier 0.776 from `run_improve.py` fell to 0.625 (not significant) |
| Fusion search, nested (`run_fusion_search.py`) | Done: across 12 comparisons, combining never measurably beat the better single stream |
| Burst model (`run_burst_model.py`) | Done: single bursts are at chance on unseen people (3-class 0.323 vs 0.333), so typing is shown separately |
| Leakage test (`run_leakage.py`) | Done: the same SWELL logs score 0.524 with people held out and 0.816 with random folds over overlapping windows |
| Extended evaluation (`run_evaluation.py`) | Done: AUC, MCC, calibration, confidence intervals, significance tests, learning curves (`outputs/evaluation/`) |
| Data collector v3.5 (chat interview) | Built and tested end to end in Chrome; no participant data collected |
| Paired experiment on own data (`run_paired.py`) | Built and tested; runs if own data is collected |
| Demo web app (`app/server.py`) | Working; typing model from SWELL-KW bursts (25 people), at chance on unseen people and labelled as such |
| Chrome extension (`extension/`) | Cadence 3.5 runs locally with private check-ins, per-page opt-in, a color-coded toolbar icon and a 30-day history dashboard |

The search scripts above run separately (`docs/RUN_ORDER.md`). The main suite runs with `python run_final.py`. Run `python run_personal_eval.py --source swell` and `python scripts/check_extension_scores.py` separately for 3.5. The main suite writes
`outputs/final_report.md` stating what ran and what was skipped.

## Repository layout

```
config.py                       paths, label maps, model settings, input allow-lists
dataio/loaders.py               loaders: SWELL-KW, Dreaddit, Kaggle, own data, synthetic stand-ins
dataio/swell_raw.py             downloads and parses SWELL-KW raw logs into paired windows
dataio/emosurv.py               loads EmoSurv and documents its traps
features/
  typing_features.py            keystroke events -> window or per-session features
  interaction_features.py       mouse, idle and app-switch features
  text_features.py              text -> sentiment and lexical features
modeling/
  classifiers.py                LR / RF / SVM, typing, text and early-fusion pipelines
  evaluation.py                 metrics, confusion matrices, participant-grouped CV
  fusion.py                     late fusion, max-confidence, stacking
run_final.py                    runs every experiment the available data supports
run_midterm.py                  Dreaddit text + Kaggle typing, grid-searched
run_swell.py                    SWELL-KW typing experiment (participants held out)
run_personal_eval.py            compare text, typing and past-only baselines on paired observations
run_paired.py                   own collected data: typing vs text vs every fusion
run_swell_paired.py             the same comparison on SWELL-KW raw keystroke logs
run_evaluation.py               extended metrics, confidence intervals, significance tests
run_emosurv.py                  EmoSurv: typing, text transfer and fusion on unseen people
run_improve.py                  per-person comparison and other pre-listed improvements
run_leakage.py                  the same data under random and person-held-out splits
run_transformer.py              optional transformer comparison (extra dependencies)
run_text_ensemble.py            ensemble of the classical model and two transformers
run_text_search.py              transformer search on a development set, test set scored once
run_text_embed.py               sentence embeddings and pretrained scores for the fusion search
run_typing_search.py            nested search over typing options, with permutation tests
run_fusion_search.py            nested comparison of typing, text and combined
run_burst_model.py              typing model on short bursts, as the extension sees them
run_typing.py / run_text.py     single-pipeline runners
run_fusion.py                   late-fusion mechanism demo on unpaired data
train_demo.py                   trains the models the demo app uses
run_browser_eval.py             compares the original and 3.1 browser text models on Dreaddit
export_extension_model.py       exports the text and burst models to extension/model.js
app/server.py, app/static/      local server + demo web app (type -> live stress estimate)
extension/                      Chrome extension: real-time feedback, runs in the browser
collector/typing_collector.html browser tool for collecting paired typing + text data
data/                           local datasets (not committed; see data/README.md)
docs/reports/                   progress report, walkthrough, agenda, decision log
docs/Data_Collection_Protocol.md   how to run a participant session
docs/presentation/              presentation script and synopsis material
docs/research/references.md     papers compared with, and how each was evaluated
outputs/                        regenerated models, CSVs, charts and reports (not committed)
tests/                          regression tests
```

## Quick start

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('vader_lexicon')"

# everything the current data supports, plus the final report
python run_final.py

# the demo and real-time feedback
python train_demo.py
python app/server.py            # open http://127.0.0.1:8765
# The Chrome extension works independently. See the installation guide above.
```

Step-by-step commands are in [`docs/RUN_ORDER.md`](docs/RUN_ORDER.md).

## Datasets

| Dataset | Modality | Source | Script |
|---|---|---|---|
| Dreaddit | Text | Public, Turcan and McKeown (2019) | `run_midterm.py`, `run_text.py` |
| Kaggle "Stress Detection by Keystroke, App and Mouse Changes" | Typing | Kaggle | `run_midterm.py`, `run_typing.py` |
| SWELL-KW (Koldijk et al., 2014) | Typing / interaction | Open on DANS, CC BY-NC-SA 4.0 (see `data/README.md`) | `run_swell.py` |
| EmoSurv (Maalej and Kallel, 2020) | Both, **paired**; emotion labels | [IEEE DataPort](https://doi.org/10.21227/eae6-pk42), research use, no redistribution | `run_emosurv.py` |
| Own collected sessions | Both, **paired** | `collector/typing_collector.html` | `run_paired.py` |

We found no dataset released as paired typing and text labelled for stress. EmoSurv pairs
them under emotion labels. SWELL-KW comes closest for stress: its raw logs (`python -m dataio.swell_raw`) record every key and timestamp, so both
can be rebuilt, which `run_swell_paired.py` does. The collector adds what those logs lack:
key-hold times, self-reported labels per answer and conversational text.

## Collecting your own data

Open `collector/typing_collector.html` in a browser (works offline; see
[`docs/Data_Collection_Protocol.md`](docs/Data_Collection_Protocol.md)). Each participant
does four blocks:

| Block | Condition | Task |
|---|---|---|
| 1 | Relaxed | Copy a short passage, no timer |
| 2 | Relaxed | Chat: answer 4 everyday questions, no timer |
| 3 | Time pressure | Copy a matched passage in 75 s |
| 4 | Time pressure | Chat: 4 more questions, 30 s per answer |

The table shows the order for odd-numbered participant IDs. Even numbers start with the two timed tasks. Participants rate their stress after each copy task and each answer. The questions come from one neutral pool and the
passages are matched, both randomly assigned to conditions, to reduce topic bias.
Every chat answer becomes its own sample. Put the downloaded `sessions_*.csv` and
`keystrokes_*.csv` in `data/own/` and run `python run_paired.py` (or `run_final.py`).

Participant data is git-ignored. It contains raw keystrokes and typed text, so it should not
be committed to any repository.

## Evaluation

Accuracy, macro precision, macro recall, macro F1 and the majority-class baseline for every
model. Macro averages matter because the classes are imbalanced and accuracy alone hides
majority-class prediction.

Wherever participants are identifiable (SWELL-KW, own data) the test data is **whole
held-out participants**: a random split would let the model recognise people instead of
stress. On own data the models see only an explicit allow-list of inputs; condition, timing
limits, counts and self-ratings never reach them. Reasons for every choice are in
[`docs/reports/Decision_Log.md`](docs/reports/Decision_Log.md).

## Documentation

| File | Purpose |
|---|---|
| `docs/RUN_ORDER.md` | Every command, in order |
| `docs/Data_Collection_Protocol.md` | Running participant sessions |
| `docs/reports/Final_Report.md` | Final report, with all results from public data |
| `docs/reports/Progress_Report.md` | Mid-term progress report (figures as presented) |
| `docs/reports/Technical_Walkthrough.md` | Every concept and decision explained, with a self-test |
| `docs/reports/Mentor_Agenda.md` | Decisions and feedback to raise with the mentor |
| `docs/reports/Decision_Log.md` | What was decided, on what evidence, and what was rejected |
| `docs/presentation/` | Presentation script and synopsis material |

## Known limitations

- The Kaggle typing dataset has two participants and masked keys, so it cannot generalise
  across people and cannot support the vocabulary stream.
- Dreaddit is binary (stress / no stress) and Reddit text may not transfer to other typing
  contexts; `run_paired.py` measures that transfer on our own answers.
- Labels are self-reported (own data) or condition-based (SWELL-KW), each with its own bias.
- On the paired data of both SWELL-KW and EmoSurv, fusion shows no measurable gain over the
  better single modality.
- EmoSurv's labels are emotions, not stress.
- On a single burst, typing is at chance on unseen people, and both the demo and the extension
  say so. The significant typing scores need a whole work block and the person's own typing.
- Cadence 3.5 uses a local text classifier with 77.34% accuracy and 0.773 macro F1 on the official Dreaddit test set.
  Its Low (0–40), Medium (41–60) and High (61–100) bands summarize a binary prediction. Typing rhythm is shown separately. [Details and limitations](docs/chrome/BENCHMARK.md).

---

## What actually happens when you run it

The experiment scripts are command-line programs. They print progress in the terminal and
save results as files (CSVs, Markdown reports, PNG charts) in `outputs/`. No window opens.

Three things run in a browser:

- `collector/typing_collector.html`: the data-collection tool. Double-click it; no server needed.
- The demo: run `python app/server.py`, then open `http://127.0.0.1:8765`. It runs only on your
  computer and stores nothing.
- The Chrome extension (`extension/`, see its README): load the folder in Chrome, with no server
  or Python. It offers private check-ins and a live estimate badge on pages you enable.

No internet connection is needed after setup, except for the optional transformer comparison,
which downloads model weights once.
