"""Train + evaluate the three baseline models and save them.
  python scripts/train_baselines.py --source synthetic     (or: --source ping)"""
import argparse
import joblib
import pandas as pd
from netpulse import config as C
from netpulse.models import anomaly, classification, prediction

p = argparse.ArgumentParser()
p.add_argument("--source", choices=["synthetic", "ping"], default="synthetic")
a = p.parse_args()

rd = lambda n: pd.read_csv(C.PROCESSED_DIR / f"{a.source}_{n}.csv", parse_dates=[C.TIME_COL])
tr, va, te = rd("train"), rd("val"), rd("test")
print(f"train/val/test rows: {len(tr)}/{len(va)}/{len(te)}\n")
C.MODELS_DIR.mkdir(exist_ok=True)
rows = []

# --- A. prediction
m = prediction.train(tr)
for name, res in [("Naive (latency now)", prediction.evaluate_naive(te)), ("Random Forest", prediction.evaluate(m, te))]:
    rows.append({"task": "Latency prediction", "model": name, **res})
joblib.dump(m, C.MODELS_DIR / f"{a.source}_rf_regressor.joblib")
print("Top features for latency prediction:")
for f, v in prediction.importances(m, 6):
    print(f"   {f:28s} {v:.3f}")

# --- B. anomaly
m = anomaly.train(tr)
rows.append({"task": "Anomaly detection", "model": "Isolation Forest", **anomaly.evaluate(m, te)})
joblib.dump(m, C.MODELS_DIR / f"{a.source}_isolation_forest.joblib")

# --- C. classification
m = classification.train(tr)
for name, res in [("Naive (condition now)", classification.evaluate_naive(te)), ("Random Forest", classification.evaluate(m, te))]:
    conf = res.pop("confusion")
    rows.append({"task": "Future condition", "model": name, **res})
    print(f"\nConfusion matrix, {name} (rows=actual, cols=predicted; order Good/Fair/Poor):\n{conf}")
joblib.dump(m, C.MODELS_DIR / f"{a.source}_rf_classifier.joblib")

res = pd.DataFrame(rows)
(C.ROOT / "reports").mkdir(exist_ok=True)
res.to_csv(C.ROOT / "reports" / f"baseline_results_{a.source}.csv", index=False)
pd.set_option("display.width", 200)
print("\n=== TEST-SET RESULTS ===")
print(res.round(3).to_string(index=False))
