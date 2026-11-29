# NetPulse AI

Machine learning-based network performance prediction and anomaly detection system.


## Quick start
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                  # makes `import netpulse` work everywhere

# Generate DEV-ONLY synthetic data so everyone can start coding today
python scripts/make_synthetic.py

# Collect REAL data from your own network (leave running, see docs/DATA_DECISION.md)
python scripts/collect_metrics.py --interval 60
```

## Structure
| Folder | Purpose |
|---|---|
| `data/raw` | Original data, never edited by hand |
| `data/processed` | Cleaned/feature-engineered data |
| `notebooks` | EDA and experiments (name: `01_nancy_eda.ipynb`) |
| `src/netpulse/data` | Loading, collection, cleaning |
| `src/netpulse/features` | Feature engineering, labelling |
| `src/netpulse/models` | Prediction, anomaly, classification models |
| `src/netpulse/alerts` | Alert and recommendation logic |
| `app` | Streamlit dashboard |
| `models` | Saved trained models (not committed) |
| `reports` | Report drafts, figures, results tables |
| `docs` | Roles, data decision, git rules |

See `docs/` for roles, git workflow and the data decision.
