"""Compare the original browser recipe and Cadence 3.1 on the same official split.

Use --cv for grouped validation on the training set alone. The default compares
fixed recipes on the published Dreaddit test set. This is a text benchmark only.
"""
import argparse
import json
import re

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

import config
from modeling import browser_text, classifiers


def metrics(y, p):
    pred = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(accuracy=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"),
                auc=roc_auc_score(y, p), log_loss=log_loss(y, p),
                false_high=int(fp), missed_high=int(fn), correct=int(tn + tp))


def main(cv=False):
    train = browser_text.official_split(config.DREADDIT_TRAIN_PATH)
    x = browser_text.design(train.text)
    cols = list(x.columns[1:])
    models = {
        "original": classifiers.build_text_pipeline(classifiers.get_estimators()["LogisticRegression"], cols),
        "cadence_3_1": browser_text.pipeline(cols),
    }
    if cv:
        target = train
        splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42)
                      .split(x, train.label, train.post_id))
    else:
        target = browser_text.official_split(config.DREADDIT_TEST_PATH)
        test = browser_text.design(target.text)
    y = target.label.to_numpy()
    report = dict(train_rows=len(train), evaluated_rows=len(y), mode="grouped_cv" if cv else "official_test")
    predictions = []
    for name, model in models.items():
        if cv:
            prob = cross_val_predict(model, x, train.stress_label, cv=splits, method="predict_proba")
        else:
            prob = model.fit(x, train.stress_label).predict_proba(test)
        high = prob[:, sorted(train.stress_label.unique()).index("High")]
        report[name] = metrics(y, high)
        predictions.append((high >= .5).astype(int))
        if name == "cadence_3_1":
            words = target.text.map(lambda t: sum(bool(re.search("[a-zA-Z]", w)) for w in t.split()))
            eligible = words.to_numpy() >= browser_text.MIN_WORDS
            rounded = np.floor(100 * high + .5)
            # UI bands are a postprocessing rule. Dreaddit has no Medium truth label.
            report["checkin_display"] = {"too_short": int((~eligible).sum())}
            for label, mask in [("Low", rounded <= 40), ("Medium", (rounded > 40) & (rounded <= 60)),
                                ("High", rounded > 60)]:
                selected = eligible & mask
                report["checkin_display"][label] = {
                    "count": int(selected.sum()), "labeled_high": int(y[selected].sum())
                }
    # Bootstrap posts together so multiple excerpts of one post stay together.
    group, _ = target.post_id.factorize()
    n = int(group.max() + 1)
    diff = (predictions[1] == y).astype(int) - (predictions[0] == y).astype(int)
    draw = np.random.default_rng(42).integers(0, n, size=(2000, n))
    gains = np.bincount(group, weights=diff)[draw].sum(1) / np.bincount(group)[draw].sum(1)
    report["accuracy_delta_ci95"] = np.quantile(gains, [.025, .975]).tolist()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--cv", action="store_true")
    main(args.parse_args().cv)
