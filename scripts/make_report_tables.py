"""Turn the comparison results into report-ready markdown tables and draft sentences.
   python scripts/make_report_tables.py --source ping
Output: printed, and saved to reports/report_tables_<source>.md  (paste into section 5 of the report)."""
import argparse
import pandas as pd
from netpulse import config as C
from netpulse.reporting import build_cv_tables, build_tables, draft_sentences

p = argparse.ArgumentParser()
p.add_argument("--source", choices=["synthetic", "ping"], default="ping")
p.add_argument("--allow-dry-run", action="store_true", help="only to look at the layout; never paste the numbers into the report")
a = p.parse_args()
path = C.ROOT / "reports" / f"model_comparison_{a.source}.csv"
if not path.exists():
    raise SystemExit(f"{path} not found. Run: python scripts/compare_models.py --source {a.source}")
df = pd.read_csv(path)
if "dry_run" in df and df["dry_run"].astype(bool).any() and not a.allow_dry_run:
    raise SystemExit(f"STOP: {path.name} comes from a DRY RUN ({int(df.train_rows.iloc[0])} training rows). "
                     "Its numbers must not go in the report. Collect more data, re-run compare_models.py WITHOUT --min-train, then try again.")
if "dry_run" not in df:
    print("(This results file has no dry-run marker. Re-run compare_models.py to be sure it is a full run.)\n")
banner = "> **DRY RUN: DO NOT USE THESE NUMBERS.**\n\n" if "dry_run" in df and df["dry_run"].astype(bool).any() else ""
text = banner + build_tables(df) + "\n### Draft sentences (check each against the tables)\n\n" + "\n".join(f"- {s}" for s in draft_sentences(df)) + "\n"
cv = C.ROOT / "reports" / f"cv_summary_{a.source}.csv"
if cv.exists():
    text += "\n## Cross-validated results (preferred on short datasets)\n\n" + build_cv_tables(pd.read_csv(cv))
(C.ROOT / "reports" / f"report_tables_{a.source}.md").write_text(text)
print(text)
if a.source == "synthetic":
    print("NOTE: synthetic results are for checking the code only. Do not put them in the report.")
