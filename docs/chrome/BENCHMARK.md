# Cadence 3.4 model results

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

- The prior export trained on both public CSV files. For a fair comparison, both recipes above were retrained on only the 2,838 official training excerpts. The 3.1 model weights shipped with Cadence 3.4 also use only those rows.
- We explored word, word-pair and character TF-IDF features, with different vocabulary filters, linguistic weights and regularization. We used five training folds grouped by post ID, shuffled with seed 42. The highest pooled development macro F1 was 0.7827 versus 0.7608 for the original pipeline. The same development folds informed model selection, so the official test comparison is more informative.
- The selected logistic regression combines word unigrams and bigrams seen in at least three training excerpts, within-word character sequences of length three through five seen in at least ten, and standardized linguistic features scaled by 0.08. Its two TF-IDF branches are normalized separately. All run locally in JavaScript.
- On the project's SWELL-KW evaluation, the three-class single-burst rhythm model scored 0.323 macro F1 against a chance reference of 0.333 on unseen participants. It remains available for research comparison. Neither it nor the 75/25 blend affects new scores or badges. The 81.5% transformer ensemble in the research report is separate.

## What a user sees

The accuracy comparison above uses the binary decision at 0.5 on every excerpt. The extension rounds the High probability multiplied by 100 to a whole number, then assigns one of three display bands. The test set has only two reference labels, so three-class accuracy is unknown.

| Display band | Rounded score | Test excerpts | Labeled stressed | Share labeled stressed |
|---|---:|---:|---:|---:|
| Low | 0–40 | 267 | 45 | 16.9% |
| Medium | 41–60 | 147 | 70 | 47.6% |
| High | 61–100 | 301 | 254 | 84.4% |

Medium is a useful way to flag ambiguous writing. Its test excerpts split almost evenly between the two reference labels. These descriptive results cannot establish an optimal cutoff or validate a clinical scale. To evaluate actual Low, Medium and High stress, collect independent three-level self-reports and evaluate on held-out participants.

The toolbar previews new scores at word boundaries or after a 140 ms pause. A one-second pause saves the final estimate. The latest saved estimate remains visible for ten minutes without averaging earlier scores.

The table above describes the base model on unmodified excerpts. In 3.4, the interface can focus on a later explicit statement of how the writer feels and normalize some spelling variants and negations before scoring. Running the complete extension scoring path on the same 715 excerpts gave 554 correct binary predictions (77.48%). This one-example difference is inconclusive. The test does not evaluate rapid changes in mood or short self-descriptions.

Cadence accepts recognized short descriptions such as “I feel calm”. Otherwise it requires at least eight space-delimited words containing Latin letters. The training median was 80 words and just five training excerpts had fewer than eight whitespace-delimited words. All test excerpts passed the UI length check. Both the minimum and middle band are interface choices, without clinical validation. The app may still misread negation, quotation, sarcasm or language outside its training domain.

## Reproduce

With the project dependencies, NLTK VADER lexicon, Node and local research datasets installed, run these commands from the repository root. The model parity test also requires the SWELL-KW logs. Use Python 3.12 for the VADER summation behavior used in the JavaScript port.

```bash
python run_browser_eval.py --cv
python run_browser_eval.py
python export_extension_model.py
python -m unittest tests.test_engine_parity
```

The evaluation scripts compare the two fixed recipes. For the extension input rules, run `python scripts/check_extension_scores.py`. Run the [Chrome test](../../extension/README.md#build-and-verify-from-the-repository-root) separately to verify the extension interface and permissions.
