# Cadence 3.5 model results

The Chrome extension runs a local binary text classifier. On the 715 official Dreaddit test excerpts, the new recipe classified **553 correctly**. The previous recipe classified **544 correctly** when fitted on the same training rows.

| Official test metric | Original text recipe | Cadence 3.1 |
|---|---:|---:|
| Accuracy | 76.08% | 77.34% |
| Macro F1 | 0.7605 | 0.7732 |
| ROC AUC | 0.8526 | 0.8644 |
| Log loss (lower is better) | 0.4735 | 0.4643 |
| False High predictions | 88 | 80 |
| Missed High labels | 83 | 82 |

The 1.26 percentage point accuracy difference is modest. A paired bootstrap over Reddit post IDs with 2,000 resamples gave a 95% interval of **−0.98 to +3.50 percentage points**. This benchmark does not establish a consistent improvement across new populations. It measures agreement with labels on Reddit excerpts. It cannot establish how accurately Cadence estimates an individual's current stress.

## What changed

- The prior export trained on both public CSV files. For a fair comparison, both recipes above were retrained on only the 2,838 official training excerpts. The 3.1 model weights shipped with Cadence 3.5 also use only those rows.
- We explored word, word-pair and character TF-IDF features, with different vocabulary filters, linguistic weights and regularization. We used five training folds grouped by post ID, shuffled with seed 42. The highest pooled development macro F1 was 0.7827 versus 0.7608 for the original pipeline. The same development folds informed model selection, so the official test comparison is more informative.
- The selected logistic regression combines word unigrams and bigrams seen in at least three training excerpts, within-word character sequences of length three through five seen in at least ten, and standardized linguistic features scaled by 0.08. Its two TF-IDF branches are normalized separately. All run locally in JavaScript.
- On the project's SWELL-KW evaluation, the three-class single-burst rhythm model scored 0.323 macro F1 against a chance reference of 0.333 on unseen participants. It remains available for research comparison. Neither it nor the 75/25 blend affects new scores or badges. The 81.5% transformer ensemble in the research report is separate.

## Base model display bands

The accuracy comparison above uses the binary decision at 0.5 on every excerpt. The extension rounds the High probability multiplied by 100 to a whole number, then assigns one of three display bands. The test set has only two reference labels, so three-class accuracy is unknown.

| Display band | Rounded score | Test excerpts | Labeled stressed | Share labeled stressed |
|---|---:|---:|---:|---:|
| Low | 0–40 | 267 | 45 | 16.9% |
| Medium | 41–60 | 147 | 70 | 47.6% |
| High | 61–100 | 301 | 254 | 84.4% |

Medium is a useful way to flag ambiguous writing. Its test excerpts split almost evenly between the two reference labels. These descriptive results cannot establish an optimal cutoff or validate a clinical scale. To evaluate actual Low, Medium and High stress, collect independent three-level self-reports and evaluate on held-out participants.

## Cadence 3.5 in the browser

The toolbar previews a reading at word boundaries or after a 140 ms pause. It clears on a fresh draft. The extension uses a context selection step before the local English model. Rules recognize some current first-person statements and negations, skip some quotations, third-party mentions and research topics, and translate a small set of Hindi and Hinglish statements into English equivalents. Long narratives normally use the original text. The trained weights are unchanged.

| Path on the same official split | Correct / scored | Coverage | Binary accuracy on scored examples | Macro F1 |
|---|---:|---:|---:|---:|
| 3.4 interface | 554 / 715 | 100% | 77.48% | 0.7747 |
| 3.5 interface | 551 / 713 | 99.72% | 77.28% | 0.7726 |

Two inputs received no score. Counting every skipped input as a miss gives 551/715. This revision addresses short-message failures and gives up a small amount of benchmark accuracy. The test median is 81 words. Only two excerpts contain fewer than 20 words. Three texts match training texts exactly despite disjoint post IDs. The official split is retained for comparison. The designed examples in `tests/context.cjs` test behavior and cannot establish real-world accuracy, especially for multilingual writing.

## Does personal history help?

A fresh 3.5 run used 263 five-minute English writing windows from 23 SWELL participants with whole people held out. Each model used a fixed logistic regression pipeline. The personal variant adds differences from each person's preceding 5–30 windows for the median key gap and correction rate. 155 windows had enough history. Missing differences were imputed within training folds. Intervals resample participants and compare each model to text on the same predictions.

| Model | Three-class macro F1 | Difference from text, 95% bootstrap interval |
|---|---:|---:|
| Text | 0.3706 | Reference |
| Typing | 0.3975 | +0.0268 [−0.0595, +0.0987] |
| Combined | 0.3700 | −0.0006 [−0.0601, +0.0502] |
| Combined plus prior rhythm | 0.3636 | −0.0071 [−0.0708, +0.0503] |

The labels describe task conditions. Neutral always came first. This comparison uses research pipelines and longer windows than Chrome. It does not demonstrate a reliable gain from personalization. Chrome shows the comparison separately. No new participants or three-level personal stress labels were collected for this release.

## Reproduce

With the project dependencies, NLTK VADER lexicon, Node and local research datasets installed, run these commands from the repository root. The model parity test also requires the SWELL-KW logs. Use Python 3.12 for the VADER summation behavior used in the JavaScript port.

```bash
python run_personal_eval.py --source swell
python run_browser_eval.py --cv
python run_browser_eval.py
python export_extension_model.py
python -m unittest tests.test_engine_parity
```

The evaluation scripts compare the two fixed recipes. For the extension input rules, run `python scripts/check_extension_scores.py`. Run the [Chrome test](../../extension/README.md#build-and-verify-from-the-repository-root) separately to verify the extension interface and permissions.
