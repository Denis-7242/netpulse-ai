"""WHY did the model forecast this? SHAP splits one forecast into per-feature contributions (in ms),
and describe_feature() turns feature names into plain English for administrators."""
import re
import numpy as np
import pandas as pd

STEP_MIN = 5
METRIC = {"latency_ms": "latency", "jitter_ms": "jitter", "packet_loss_pct": "packet loss",
          "throughput_mbps": "throughput", "bandwidth_util_pct": "bandwidth use"}


def describe_feature(name, step=STEP_MIN):
    if name in ("hour_sin", "hour_cos"):
        return "time of day"
    if name == "is_weekend":
        return "weekend"
    if name == "latency_max6":
        return f"peak latency in the last {6 * step} minutes"
    if name in METRIC:
        return f"current {METRIC[name]}"
    m = re.fullmatch(r"(.+)_(mean|std)(\d+)", name)
    if m and m.group(1) in METRIC:
        base, kind, w = m.groups()
        what = "average" if kind == "mean" else "variability of"
        return f"{what} {METRIC[base]} over the last {int(w) * step} minutes"
    m = re.fullmatch(r"(.+)_lag(\d+)", name)
    if m and m.group(1) in METRIC:
        return f"{METRIC[m.group(1)]} {int(m.group(2)) * step} minutes ago"
    m = re.fullmatch(r"(.+)_diff1", name)
    if m and m.group(1) in METRIC:
        return f"change in {METRIC[m.group(1)]} since the previous reading"
    return name


def make_explainer(model):
    """model = {'model': fitted tree model, 'features': [...]}. Returns None if SHAP is unavailable."""
    try:
        import shap
        return shap.TreeExplainer(model["model"])
    except Exception:
        return None


def explain_row(model, explainer, row, k=5):
    """Top-k drivers of the forecast for ONE reading (a one-row DataFrame).
    contribution_ms > 0 pushes the forecast UP, < 0 pushes it DOWN. Also returns the baseline (average forecast)."""
    feats = model["features"]
    X = row[feats]
    if explainer is not None:
        sv = np.asarray(explainer.shap_values(X)).reshape(-1)
        base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    else:   # fallback: global importance (no direction), so be honest about it
        sv = np.asarray(model["model"].feature_importances_, dtype=float)
        base = np.nan
    out = pd.DataFrame({"feature": feats, "meaning": [describe_feature(f) for f in feats],
                        "value": X.iloc[0].to_numpy(), "contribution_ms": sv})
    out = out.reindex(out.contribution_ms.abs().sort_values(ascending=False).index).head(k).reset_index(drop=True)
    return out, base


def sentence(r):
    if r["contribution_ms"] >= 0:
        return f"{r['meaning'].capitalize()} pushes the forecast up by about {abs(r['contribution_ms']):.0f} ms"
    return f"{r['meaning'].capitalize()} pulls the forecast down by about {abs(r['contribution_ms']):.0f} ms"
