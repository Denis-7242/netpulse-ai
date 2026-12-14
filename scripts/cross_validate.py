"""Rolling-origin (time-series) cross-validation: a fairer test on a SHORT dataset than one test window.
   python scripts/prepare_data.py --source ping --start 2026-12-06      (first)
   python scripts/cross_validate.py --source ping --folds 4"""
import argparse
import warnings
import pandas as pd
from netpulse import config as C
from netpulse.crossval import run_cv, summarise
from netpulse.reporting import build_cv_tables

warnings.filterwarnings("ignore")
p = argparse.ArgumentParser()
p.add_argument("--source", choices=["synthetic", "ping"], default="ping")
p.add_argument("--folds", type=int, default=4)
p.add_argument("--min-rows", type=int, default=300, help="minimum usable rows in total")
a = p.parse_args()

rd = lambda n: pd.read_csv(C.PROCESSED_DIR / f"{a.source}_{n}.csv", parse_dates=[C.TIME_COL])
df = pd.concat([rd("train"), rd("val"), rd("test")]).sort_values(C.TIME_COL).reset_index(drop=True)
print(f"[{a.source}] {len(df)} usable rows, {a.folds} folds")
if len(df) < a.min_rows:
    raise SystemExit(f"Only {len(df)} usable rows (need {a.min_rows}). Collect more, then re-run prepare_data.py.")

folds = run_cv(df, folds=a.folds)
info = folds.drop_duplicates("fold")[["fold", "train_rows", "test_rows", "test_from", "test_to"]]
print("\nFolds (each trains only on data BEFORE its test block):")
print(info.to_string(index=False))

summary = summarise(folds)
summary["total_rows"] = len(df)
(C.ROOT / "reports").mkdir(exist_ok=True)
folds.to_csv(C.ROOT / "reports" / f"cv_folds_{a.source}.csv", index=False)
summary.to_csv(C.ROOT / "reports" / f"cv_summary_{a.source}.csv", index=False)
text = build_cv_tables(summary)
(C.ROOT / "reports" / f"cv_tables_{a.source}.md").write_text(text)
print("\n" + text)
if a.source == "synthetic":
    print("NOTE: synthetic results are for checking the code only.")
print(f"Saved: reports/cv_folds_{a.source}.csv, cv_summary_{a.source}.csv, cv_tables_{a.source}.md")
