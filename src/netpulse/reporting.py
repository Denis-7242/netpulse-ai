"""Turn reports/model_comparison_<source>.csv into markdown tables and draft sentences for the report."""
import numpy as np
import pandas as pd

ORDER = {"Latency prediction": ["Naive (latency now)", "Random Forest", "Random Forest (change)", "XGBoost", "XGBoost (change)", "LSTM", "LSTM (change)"],
         "Future condition": ["Naive (condition now)", "Random Forest", "SVM"],
         "Anomaly detection": ["Isolation Forest", "Autoencoder"]}


def _md(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _f(v, nd=2):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def _task(df, name):
    t = df[df.task == name].copy()
    t["_o"] = t.model.map({m: i for i, m in enumerate(ORDER[name])})
    return t.sort_values("_o").drop(columns="_o")


def build_tables(df):
    out = []
    p = _task(df, "Latency prediction")
    out += ["### 5.1 Latency prediction, 10 minutes ahead", "",
            _md(["Model", "MAE (ms)", "RMSE (ms)", "R²"], [[r.model, _f(r.MAE), _f(r.RMSE), _f(r.R2)] for r in p.itertuples()]), ""]
    c = _task(df, "Future condition")
    out += ["### 5.2 Network condition, 10 minutes ahead", "",
            _md(["Model", "Accuracy", "Macro-F1", "Poor precision", "Poor recall"],
                [[r.model, _f(r.accuracy, 3), _f(r.macro_F1, 3), _f(r.Poor_precision, 3), _f(r.Poor_recall, 3)] for r in c.itertuples()]), ""]
    a = _task(df, "Anomaly detection")
    out += ["### 5.3 Anomaly detection", "",
            _md(["Detector", "Readings flagged (%)", "Agreement with Isolation Forest"],
                [[r.model, _f(r.flagged_pct, 1), "not applicable" if r.model == "Isolation Forest" else _f(getattr(r, "agreement_with_IF", np.nan), 2)]
                 for r in a.itertuples()]), ""]
    return "\n".join(out)


def draft_sentences(df):
    """Factual one-liners to start the Results text. Always check them against the tables."""
    s = []
    p = _task(df, "Latency prediction")
    naive, models = p.iloc[0], p.iloc[1:]
    if len(models):
        best = models.loc[models.MAE.idxmin()]
        gain = 100 * (naive.MAE - best.MAE) / naive.MAE
        s.append(f"{best.model} had the lowest latency error (MAE {best.MAE:.1f} ms), "
                 + (f"{gain:.0f}% lower than the naive baseline ({naive.MAE:.1f} ms)." if gain > 0
                    else f"but it did not beat the naive baseline ({naive.MAE:.1f} ms)."))
    c = _task(df, "Future condition")
    base, mods = c.iloc[0], c.iloc[1:]
    if len(mods):
        best = mods.loc[mods.macro_F1.idxmax()]
        s.append(f"For condition, {best.model} reached macro-F1 {best.macro_F1:.2f} against {base.macro_F1:.2f} for the naive baseline; "
                 f"it caught {100 * best.Poor_recall:.0f}% of Poor periods with {100 * best.Poor_precision:.0f}% of its Poor warnings correct.")
    a = _task(df, "Anomaly detection")
    if len(a) == 2 and not np.isnan(a.iloc[1].get("agreement_with_IF", np.nan)):
        s.append(f"The two detectors flagged {a.iloc[0].flagged_pct:.1f}% and {a.iloc[1].flagged_pct:.1f}% of readings, "
                 f"with {100 * a.iloc[1].agreement_with_IF:.0f}% overlap between their flagged moments.")
    return s


def build_cv_tables(summary):
    """Markdown tables for the cross-validated results (mean +/- spread over folds)."""
    def pm(r, c, nd):
        m, s = r.get(f"{c}_mean", np.nan), r.get(f"{c}_sd", np.nan)
        return "n/a" if pd.isna(m) else f"{m:.{nd}f} ± {s:.{nd}f}"
    out = []
    p = summary[summary.task == "Latency prediction"]
    k = int(p.folds.max())
    out += [f"### Cross-validated latency prediction ({k} folds, mean ± spread)", "",
            _md(["Model", "MAE (ms)", "RMSE (ms)", "Folds better than naive (MAE)"],
                [[r["model"], pm(r, "MAE", 1), pm(r, "RMSE", 1),
                  "baseline" if pd.isna(r["better_than_naive_folds"]) else f"{int(r['better_than_naive_folds'])} of {int(r['folds'])}"]
                 for _, r in p.iterrows()]), ""]
    c = summary[summary.task == "Future condition"]
    out += [f"### Cross-validated condition prediction ({int(c.folds.max())} folds, mean ± spread)", "",
            _md(["Model", "Accuracy", "Macro-F1", "Poor recall", "Folds better than naive (macro-F1)"],
                [[r["model"], pm(r, "accuracy", 3), pm(r, "macro_F1", 3), pm(r, "Poor_recall", 2),
                  "baseline" if pd.isna(r["better_than_naive_folds"]) else f"{int(r['better_than_naive_folds'])} of {int(r['folds'])}"]
                 for _, r in c.iterrows()]), ""]
    return "\n".join(out)
