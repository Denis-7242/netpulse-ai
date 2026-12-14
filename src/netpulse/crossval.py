"""TIME-SERIES CROSS-VALIDATION (rolling origin). One short test window can be unluckily calm or unluckily wild.
Here the models are trained on everything BEFORE a block and tested on that block, then the block moves forward.
Each fold only ever trains on the past. Results are reported as mean +/- spread over folds."""
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score

from netpulse.models import classification, prediction

LABELS = classification.LABELS


def make_folds(n, folds=4, first_train=0.40, gap=2):
    """Index ranges (train_end, test_start, test_end). The first 40% is only ever training data."""
    start = int(n * first_train)
    block = (n - start) // folds
    out = []
    for k in range(folds):
        t0 = start + k * block
        t1 = n if k == folds - 1 else t0 + block
        out.append((t0 - gap, t0, t1))
    return out


def run_cv(df, folds=4, gap=2, fast=False, use_torch=True):
    """df = chronological feature table (from add_features). Returns one row per (fold, task, model)."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    n_est = 30 if fast else 200
    torch_ok = False
    if use_torch:
        try:
            from netpulse.models import lstm
            torch_ok = True
        except Exception:
            pass
    rows = []
    for k, (a, t0, t1) in enumerate(make_folds(len(df), folds, gap=gap), start=1):
        tr, te = df.iloc[:a], df.iloc[t0:t1]
        info = {"fold": k, "train_rows": len(tr), "test_rows": len(te),
                "test_from": te.timestamp.min(), "test_to": te.timestamp.max()}

        preds = {"Naive (latency now)": te["latency_ms"].to_numpy(),
                 "Random Forest": prediction.predict(prediction.train(tr, n_estimators=n_est), te),
                 "Random Forest (change)": prediction.predict(prediction.train(tr, n_estimators=n_est, mode="change"), te),
                 "XGBoost": prediction.predict(prediction.train_xgb(tr), te),
                 "XGBoost (change)": prediction.predict(prediction.train_xgb(tr, mode="change"), te)}
        if torch_ok:
            cut = int(len(tr) * 0.8)
            m = lstm.train(tr.iloc[:cut], tr.iloc[cut:], epochs=3 if fast else 40)
            preds["LSTM"] = lstm.predict(m, te)
            m2 = lstm.train(tr.iloc[:cut], tr.iloc[cut:], epochs=3 if fast else 40, mode="change")
            preds["LSTM (change)"] = lstm.predict(m2, te)
        valid = te[prediction.TARGET].notna().to_numpy()
        if torch_ok:
            valid = valid & ~np.isnan(preds["LSTM"])
        y = te[prediction.TARGET].to_numpy()[valid]
        for name, p in preds.items():
            r = prediction._scores(y, p[valid])
            rows.append({**info, "task": "Latency prediction", "model": name, "MAE": r["MAE"], "RMSE": r["RMSE"]})

        yc = te[classification.TARGET]
        cp = {"Naive (condition now)": te["condition"],
              "Random Forest": classification.predict(classification.train(tr, n_estimators=n_est), te),
              "SVM": classification.predict(classification.train_svm(tr), te)}
        n_poor = int((yc == "Poor").sum())
        for name, p in cp.items():
            rep = classification_report(yc, p, labels=LABELS, output_dict=True, zero_division=0)
            rows.append({**info, "task": "Future condition", "model": name, "accuracy": float((yc == p).mean()),
                         "macro_F1": f1_score(yc, p, average="macro", labels=LABELS, zero_division=0),
                         "Poor_recall": rep["Poor"]["recall"] if n_poor else np.nan,
                         "Poor_precision": rep["Poor"]["precision"] if (p == "Poor").any() else np.nan,
                         "poor_in_test": n_poor})
    return pd.DataFrame(rows)


def summarise(folds_df):
    """Mean, spread and 'folds better than naive' per model."""
    out = []
    for task, naive, metric, lower_better in [("Latency prediction", "Naive (latency now)", "MAE", True),
                                              ("Future condition", "Naive (condition now)", "macro_F1", False)]:
        t = folds_df[folds_df.task == task]
        base = t[t.model == naive].set_index("fold")[metric]
        for model, g in t.groupby("model", sort=False):
            g = g.set_index("fold")
            better = int(((g[metric] < base) if lower_better else (g[metric] > base)).sum()) if model != naive else np.nan
            row = {"task": task, "model": model, "folds": len(g), "better_than_naive_folds": better}
            for c in [c for c in g.columns if c in ("MAE", "RMSE", "accuracy", "macro_F1", "Poor_recall", "Poor_precision")]:
                if g[c].notna().any():
                    row[f"{c}_mean"], row[f"{c}_sd"] = g[c].mean(), g[c].std(ddof=0)
            out.append(row)
    return pd.DataFrame(out)
