"""Past-only personal baselines on paired sessions, with people held out.

Use --source swell for condition labels, own for self-ratings, synthetic only
for a dry run. The full SWELL sessions use longer windows than Chrome.
"""
import argparse
import numpy as np
import pandas as pd

import config
from dataio import loaders, swell_raw
from modeling import classifiers, evaluation, extended_eval
from run_paired import build_matrix


def add_history(frame):
    """Both the current and every earlier reading must be in the same person's stream."""
    df = frame.copy()
    df["window"] = df.session_id.str.extract(r"_W(\d+)$", expand=False).fillna(0).astype(int)
    if "turn" not in df:
        df["turn"] = 0
    df = df.sort_values(["participant_id", "block", "turn", "window"]).reset_index(drop=True)
    for name in ("median_flight_ms", "backspace_rate"):
        past = df.groupby("participant_id")[name].transform(
            lambda x: x.shift(1).rolling(30, min_periods=5).median())
        df["delta_" + name] = df[name] - past
    return df


def evaluate(frame, source):
    df = add_history(frame)
    df = df[df.task_type.isin(config.OWN_TEXT_TASKS) & df.text.str.strip().ne("")].reset_index(drop=True)
    x, ling, timing = build_matrix(df)
    delta = ["delta_median_flight_ms", "delta_backspace_rate"]
    x[delta] = df[delta]
    y = df.stress_label.astype(str)
    groups = df.participant_id.to_numpy()
    cv = evaluation.group_cv(y, groups)
    if cv is None or y.nunique() < 2:
        raise ValueError("Collect more participants and labels before evaluation.")
    folds = list(cv.split(x, y, groups))
    if any(y.iloc[a].nunique() != y.nunique() for a, _ in folds):
        raise ValueError("Every training fold must include every class. Collect more examples.")
    lr = classifiers.get_estimators()["LogisticRegression"]
    models = {
        "text": classifiers.build_text_pipeline(lr, ling),
        "typing": classifiers.build_typing_pipeline(lr),
        "combined": classifiers.build_early_fusion_pipeline(lr, ling, timing),
        "combined_with_history": classifiers.build_early_fusion_pipeline(lr, ling, timing + delta),
    }
    rows, recalls = [], []
    for name, model in models.items():
        prob, classes = evaluation.oof_proba(model, x[timing] if name == "typing" else x, y, groups, folds)
        pred = np.asarray(classes)[prob.argmax(1)]
        if name == "text":
            reference = pred
        diff = extended_eval.bootstrap_f1_difference(y, pred, reference, groups=groups)
        m = extended_eval.full_metrics(y, prob, classes)
        rows.append(dict(model=name, people=len(set(groups)), n=len(df),
                         history_available=int(df[delta].notna().all(axis=1).sum()),
                         macro_f1=m["f1_macro"], vs_text=diff["difference"],
                         low=diff["lo"], high=diff["hi"]))
        recalls.append(extended_eval.per_class_table(y, prob, classes).assign(model=name))
    out = config.OUTPUT_DIR / "personal" / source
    out.mkdir(exist_ok=True, parents=True)
    scores = pd.DataFrame(rows).round(4)
    scores.to_csv(out / "metrics.csv", index=False)
    pd.concat(recalls).to_csv(out / "per_class.csv", index=False)
    print(source, "— synthetic data is for testing only" if source == "synthetic" else "")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["swell", "own", "synthetic"], required=True)
    source = parser.parse_args().source
    load = {"swell": swell_raw.load_paired, "own": loaders.load_own_paired,
            "synthetic": loaders.load_synthetic_paired_frame}[source]
    evaluate(load(), source)
