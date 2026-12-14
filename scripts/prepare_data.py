"""Raw data -> clean -> features -> train/val/test files.
  python scripts/prepare_data.py --source synthetic
  python scripts/prepare_data.py --source ping --freq 5min --horizon 2"""
import argparse
import pandas as pd
from netpulse import config as C
from netpulse.data.cleaning import clean, load_ping_log
from netpulse.data.split import time_split
from netpulse.features.engineering import add_features, feature_columns

p = argparse.ArgumentParser()
p.add_argument("--source", choices=["synthetic", "ping"], default="synthetic")
p.add_argument("--freq", default="5min")
p.add_argument("--labels", choices=["absolute", "relative"], default=None,
               help="absolute = fixed ms thresholds; relative = vs this network's own normal (default: relative for ping)")
p.add_argument("--start", default=None, help="only use data from this date, e.g. 2026-12-06")
p.add_argument("--horizon", type=int, default=2, help="steps ahead to predict (2 x 5min = 10 min)")
a = p.parse_args()
labels = a.labels or ("relative" if a.source == "ping" else "absolute")

if a.source == "synthetic":
    raw = pd.read_csv(C.PROCESSED_DIR / "synthetic_dev.csv", parse_dates=[C.TIME_COL])
else:
    raw = load_ping_log(C.RAW_DIR / "ping_log.csv")
if a.start:
    raw = raw[raw[C.TIME_COL] >= pd.Timestamp(a.start)]
print(f"raw rows: {len(raw)}")

cl = clean(raw, freq=a.freq)
print(f"after cleaning: {len(cl)} rows  ({cl[C.TIME_COL].min()} -> {cl[C.TIME_COL].max()})")

df = add_features(cl, horizon=a.horizon, label_mode=labels)
print(f"labels: {labels}  ->  Good <= {df.good_latency_thr.iloc[0]:.0f} ms, Poor > {df.poor_latency_thr.iloc[0]:.0f} ms or loss > {C.FAIR_MAX_LOSS}%")
tr, va, te = time_split(df, gap=a.horizon)
print(f"features: {len(feature_columns(df))}   train/val/test = {len(tr)}/{len(va)}/{len(te)}")
print("condition mix (current):", df[C.CONDITION_LABEL].value_counts(normalize=True).round(3).to_dict())

for name, part in [("train", tr), ("val", va), ("test", te)]:
    part.to_csv(C.PROCESSED_DIR / f"{a.source}_{name}.csv", index=False)
print(f"saved to {C.PROCESSED_DIR}")
