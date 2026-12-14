"""OBJECTIVES 3, 4, 6: train every model, evaluate on the SAME unseen test data, save tables + figures.
   python scripts/prepare_data.py --source synthetic   (first)
   python scripts/compare_models.py --source synthetic"""
import argparse
import time
import warnings
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from netpulse import config as C
from netpulse.models import anomaly, classification, prediction

warnings.filterwarnings("ignore")
p = argparse.ArgumentParser()
p.add_argument("--source", choices=["synthetic", "ping"], default="synthetic")
p.add_argument("--min-train", type=int, default=300,
               help="minimum training rows. Lower it only for a DRY RUN to check the code on real data; never report those results.")
a = p.parse_args()
S = a.source
FIG, MOD = C.ROOT / "reports" / "figures", C.MODELS_DIR
FIG.mkdir(parents=True, exist_ok=True); MOD.mkdir(exist_ok=True)

rd = lambda n: pd.read_csv(C.PROCESSED_DIR / f"{S}_{n}.csv", parse_dates=[C.TIME_COL])
tr, va, te = rd("train"), rd("val"), rd("test")
print(f"[{S}] train/val/test = {len(tr)}/{len(va)}/{len(te)}")
if len(tr) < a.min_train:
    raise SystemExit(f"Only {len(tr)} training rows (need {a.min_train}, about {int(a.min_train / 0.7)} clean rows in total). "
                     "Collect more, then re-run prepare_data.py.")
if a.min_train < 300:
    print("\n*** DRY RUN: too little data for real conclusions. Do NOT put these numbers in the report. ***")

try:
    import torch
    from netpulse.models import autoencoder, lstm
    HAVE_TORCH = True
except Exception as e:
    print(f"(PyTorch unavailable: {e}. Skipping LSTM and autoencoder.)")
    HAVE_TORCH = False

BLUE, GREY, RED, GREEN, AMBER = "#3b6fd4", "#8a94a6", "#d64545", "#2a9d6f", "#e0a526"
timer = lambda t0: round(time.time() - t0, 1)
rows = []

# ======================================================== A. PREDICTION (latency 10 min ahead)
print("\n[A] Latency prediction")
preds, secs = {}, {}
t0 = time.time(); rf = prediction.train(tr); secs["Random Forest"] = timer(t0); preds["Random Forest"] = prediction.predict(rf, te)
t0 = time.time(); xg = prediction.train_xgb(tr); secs["XGBoost"] = timer(t0); preds["XGBoost"] = prediction.predict(xg, te)
t0 = time.time(); rfc_ = prediction.train(tr, mode="change"); secs["Random Forest (change)"] = timer(t0); preds["Random Forest (change)"] = prediction.predict(rfc_, te)
t0 = time.time(); xgc_ = prediction.train_xgb(tr, mode="change"); secs["XGBoost (change)"] = timer(t0); preds["XGBoost (change)"] = prediction.predict(xgc_, te)
joblib.dump(rf, MOD / f"{S}_rf_regressor.joblib"); joblib.dump(xg, MOD / f"{S}_xgb_regressor.joblib")
if HAVE_TORCH:
    t0 = time.time(); ls = lstm.train(tr, va); secs["LSTM"] = timer(t0); preds["LSTM"] = lstm.predict(ls, te)
    torch.save(ls["net"].state_dict(), MOD / f"{S}_lstm.pt")
    t0 = time.time(); lsc = lstm.train(tr, va, mode="change"); secs["LSTM (change)"] = timer(t0); preds["LSTM (change)"] = lstm.predict(lsc, te)
preds = {"Naive (latency now)": te["latency_ms"].to_numpy(), **preds}
secs["Naive (latency now)"] = 0.0

valid = te[prediction.TARGET].notna().to_numpy()
if HAVE_TORCH:
    valid = valid & ~np.isnan(preds["LSTM"])          # same rows for everyone = fair comparison
y = te[prediction.TARGET].to_numpy()[valid]
pred_tbl = []
for name, pr in preds.items():
    r = prediction._scores(y, pr[valid]); r["train_s"] = secs[name]
    pred_tbl.append({"model": name, **r})
    rows.append({"task": "Latency prediction", "model": name, "MAE": r["MAE"], "RMSE": r["RMSE"], "R2": r["R2"], "train_s": r["train_s"]})
print(pd.DataFrame(pred_tbl).round(3).to_string(index=False))

# ======================================================== C. CLASSIFICATION (future condition)
print("\n[C] Future-condition classification")
t0 = time.time(); rfc = classification.train(tr); s_rf = timer(t0)
t0 = time.time(); svm = classification.train_svm(tr); s_svm = timer(t0)
joblib.dump(rfc, MOD / f"{S}_rf_classifier.joblib"); joblib.dump(svm, MOD / f"{S}_svm_classifier.joblib")
yc = te[classification.TARGET]
cpreds = {"Naive (condition now)": te["condition"], "Random Forest": classification.predict(rfc, te), "SVM": classification.predict(svm, te)}
csec = {"Naive (condition now)": 0.0, "Random Forest": s_rf, "SVM": s_svm}
cls_tbl = []
for name, pr in cpreds.items():
    rep = classification.f1_score(yc, pr, average="macro", labels=classification.LABELS, zero_division=0)
    rd_ = classification_report(yc, pr, labels=classification.LABELS, output_dict=True, zero_division=0)
    r = {"model": name, "accuracy": (yc == pr).mean(), "macro_F1": rep, "Poor_precision": rd_["Poor"]["precision"],
         "Poor_recall": rd_["Poor"]["recall"], "train_s": csec[name]}
    cls_tbl.append(r)
    rows.append({"task": "Future condition", **r})
print(pd.DataFrame(cls_tbl).round(3).to_string(index=False))

# ======================================================== B. ANOMALY DETECTION
print("\n[B] Anomaly detection")
iso = anomaly.train(tr); iso_pred, iso_sc = anomaly.predict(iso, te), anomaly.score(iso, te)
joblib.dump(iso, MOD / f"{S}_isolation_forest.joblib")
an_tbl = [{"model": "Isolation Forest", **anomaly.evaluate(iso, te)}]
flags = {"Isolation Forest": iso_pred}
if HAVE_TORCH:
    ae = autoencoder.train(tr); ae_pred = autoencoder.predict(ae, te)
    flags["Autoencoder"] = ae_pred
    r = {"model": "Autoencoder", **autoencoder.evaluate(ae, te)}
    both, either = ((iso_pred == 1) & (ae_pred == 1)).sum(), ((iso_pred == 1) | (ae_pred == 1)).sum()
    r["agreement_with_IF"] = both / either if either else np.nan      # label-free: do the two methods find the same moments?
    an_tbl.append(r)
for r in an_tbl:
    rows.append({"task": "Anomaly detection", **r})
print(pd.DataFrame(an_tbl).round(3).to_string(index=False))

res = pd.DataFrame(rows)
res["dry_run"] = a.min_train < 300      # recorded in the file so a dry run can never be mistaken for real results
res["train_rows"] = len(tr)
res.to_csv(C.ROOT / "reports" / f"model_comparison_{S}.csv", index=False)

# ======================================================== FIGURES
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 130})

# 1. error bars
names = [r["model"] for r in pred_tbl]
fig, ax = plt.subplots(figsize=(7, 3.6)); x = np.arange(len(names)); w = 0.38
ax.bar(x - w / 2, [r["MAE"] for r in pred_tbl], w, label="MAE", color=BLUE)
ax.bar(x + w / 2, [r["RMSE"] for r in pred_tbl], w, label="RMSE", color=GREY)
for i, r in enumerate(pred_tbl):
    ax.text(i - w / 2, r["MAE"], f'{r["MAE"]:.1f}', ha="center", va="bottom", fontsize=8)
    ax.text(i + w / 2, r["RMSE"], f'{r["RMSE"]:.1f}', ha="center", va="bottom", fontsize=8)
ax.set_xticks(x, names, rotation=30, ha="right"); ax.set_ylabel("Error (ms), lower is better"); ax.legend(frameon=False)
ax.set_title("Latency prediction error on unseen test data")
fig.tight_layout(); fig.savefig(FIG / f"prediction_errors_{S}.png"); plt.close(fig)

# 2. forecast overlay
tt = te[C.TIME_COL][valid].reset_index(drop=True) + pd.Timedelta(minutes=10)
n = min(250, len(tt)); fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(tt[:n], y[:n], color="black", lw=1.4, label="Actual")
for (name, pr), col in zip([(k, v) for k, v in preds.items() if k != "Naive (latency now)"], [BLUE, GREEN, AMBER, RED, "#8a5cd1", "#17a2b8"]):
    ax.plot(tt[:n], pr[valid][:n], lw=1.1, color=col, label=name, alpha=0.9)
ax.set_ylabel("Latency (ms)"); ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8); ax.set_title("Forecast vs actual (first part of test period)")
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / f"forecast_overlay_{S}.png"); plt.close(fig)

# 3. feature importance (+ SHAP)
imp = prediction.importances(rf, 12)[::-1]
fig, ax = plt.subplots(figsize=(7, 4)); ax.barh([k for k, _ in imp], [v for _, v in imp], color=BLUE)
ax.set_xlabel("Importance"); ax.set_title("What drives the latency forecast (Random Forest)")
fig.tight_layout(); fig.savefig(FIG / f"feature_importance_{S}.png"); plt.close(fig)
try:
    import shap
    sample = te[xg["features"]].sample(min(400, len(te)), random_state=0)
    sv = shap.TreeExplainer(xg["model"]).shap_values(sample)
    shap.summary_plot(sv, sample, show=False, max_display=12)
    plt.title("SHAP: how each feature pushes the forecast (XGBoost)")
    plt.tight_layout(); plt.savefig(FIG / f"shap_summary_{S}.png"); plt.close()
    print("saved SHAP summary")
except Exception as e:
    print("(SHAP skipped:", e, ")")

# 4. confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
for ax, name in zip(axes, ["Random Forest", "SVM"]):
    cm = confusion_matrix(yc, cpreds[name], labels=classification.LABELS)
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks(range(3), classification.LABELS); ax.set_yticks(range(3), classification.LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(name)
fig.suptitle("Condition 10 minutes ahead"); fig.tight_layout(); fig.savefig(FIG / f"confusion_{S}.png"); plt.close(fig)

# 5. anomaly timeline
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.plot(te[C.TIME_COL], te["latency_ms"], color=GREY, lw=0.9)
mk = {"Isolation Forest": ("x", RED, 38), "Autoencoder": ("o", AMBER, 22)}
for name, fl in flags.items():
    s = te[fl == 1]; m_, c_, sz = mk[name]
    ax.scatter(s[C.TIME_COL], s["latency_ms"], marker=m_, color=c_, s=sz, label=f"{name} ({int(fl.sum())})", facecolors="none" if m_ == "o" else c_)
ax.set_ylabel("Latency (ms)"); ax.legend(frameon=False); ax.set_title("Moments flagged as anomalous")
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / f"anomalies_{S}.png"); plt.close(fig)
print(f"\nSaved: reports/model_comparison_{S}.csv and figures in reports/figures/")
