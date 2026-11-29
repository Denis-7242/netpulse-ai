from netpulse import config as C
from netpulse.data.synthetic import make_synthetic

C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
df = make_synthetic()
out = C.PROCESSED_DIR / "synthetic_dev.csv"
df.to_csv(out, index=False)
print(f"Wrote {len(df)} rows to {out}\n{df[C.CONDITION_LABEL].value_counts()}")
