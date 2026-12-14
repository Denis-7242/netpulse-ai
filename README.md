# NetPulse AI

**Machine learning-based network performance prediction and anomaly detection.**
NetPulse AI learns how a network normally behaves, forecasts problems before users feel them,
flags unusual behaviour, and turns the results into plain-language alerts and recommendations.

**Group 1:** Kituu Nancy Nzambi · Lewis Mwamgi Mbage · Mwenda Denis Murithi · Edna Musau Muthoki

---

## What it does

| Capability | How | Output |
|---|---|---|
| **Collect** real measurements | System `ping` to several hosts every minute | latency, jitter, packet loss |
| **Predict** performance | Random Forest, XGBoost, LSTM | latency 10 minutes ahead |
| **Detect anomalies** | Isolation Forest, Autoencoder | unusual moments, scored |
| **Classify condition** | Random Forest, SVM | Good / Fair / Poor 10 minutes ahead, plus a degradation-risk % |
| **Alert and advise** | Transparent, rule-based | merged alert episodes with recommended actions |
| **Visualise** | Streamlit dashboard | overview, forecast, anomalies, risk, alerts, history |
| **Remember** | SQLite | saved alert history |

Every model is compared against a **naive baseline** ("10 minutes from now looks like now"), because a model
that cannot beat that guess is not useful.

## How it works

```
 ping collector ──► clean ──► features + labels ──► time-based split ──► train ──► evaluate ──► dashboard + alerts
 (raw CSV)         5-min      rolling stats, lags,   oldest 70% train     3 tasks    vs naive      Streamlit + SQLite
                   buckets    time of day            next 15% val         × models   baseline
                                                     newest 15% test
```

Key design decisions (all explained in the report):

- **Time-based split, never shuffled.** Oldest data trains, newest data tests, with a small gap between sets so
  nothing leaks from the future.
- **Gap-aware features.** If the collector was off, rolling windows and lags never reach across the hole.
- **Predict the future condition, not the current one.** The condition label is a rule on latency and loss, so
  "classifying" it from the same columns would be circular.
- **Relative labels.** Good/Poor are judged against *this network's own normal level* (Good up to 1.5× normal,
  Poor beyond 2.5×, packet loss above 3%), so the system works on a fast campus link and a slow hotspot alike.
  Fixed thresholds (50 / 120 ms) are available for comparison.

## Quick start

Requires Python 3.10+ and the `ping` command (standard on Linux, macOS and Windows).

```bash
git clone <your-repo-url> && cd netpulse-ai
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                    # makes `import netpulse` work everywhere
pytest                              # all tests should pass
```

### Try it immediately on practice data

```bash
python scripts/make_synthetic.py                        # fake labelled data (development only)
python scripts/prepare_data.py --source synthetic       # clean -> features -> train/val/test
python scripts/compare_models.py --source synthetic     # train + compare every model, save tables and charts
streamlit run app/streamlit_app.py                      # open the dashboard
```

> Synthetic data only proves the code works. **Never report its numbers as findings.**

### Use your own network (the real thing)

**1. Start collecting** (Linux, keeps running after you close the terminal and stops the laptop sleeping):

```bash
nohup systemd-inhibit --what=sleep:idle --why="NetPulse" \
    python scripts/collect_metrics.py --interval 60 > collector.log 2>&1 &
```

On Windows/macOS simply run `python scripts/collect_metrics.py --interval 60` in a terminal and keep the machine
awake. Data is appended to `data/raw/ping_log.csv`; restarting never loses anything.

Check it is alive: `tail -n 3 data/raw/ping_log.csv` (newest row should be under two minutes old).

**2. Wait for enough unbroken data.** The full comparison needs **300 training rows** (about 430 clean rows,
roughly 36 hours). Two to three days is better, because daily patterns need to repeat.
Collect on **one network only**; if you change networks, use `--start` to keep a single one.

**3. Run the pipeline on it:**

```bash
python scripts/prepare_data.py --source ping --start 2026-12-06
python scripts/compare_models.py --source ping
```

On a short dataset (a few days), also run `python scripts/cross_validate.py --source ping`: it trains on the past and tests on several later windows, so one unusually calm or wild stretch cannot decide the result. Add `--min-train 150` to `compare_models.py` for a **dry run** that checks the code works on your data. A dry run
prints a warning because its numbers are not usable.

All commands in order: [`docs/RUN_ORDER.md`](docs/RUN_ORDER.md).

## Dashboard

`streamlit run app/streamlit_app.py`. The sidebar switches between synthetic and real data, picks the period
(default: the unseen test period, so results are honest) and filters alerts by severity.

| Tab | Shows |
|---|---|
| Overview | current condition, latency, loss, forecast, degradation risk, timeline with anomalies, latest critical alerts |
| Forecast | predicted vs actual latency, error vs the naive baseline, and "Why this forecast?": the top drivers of any forecast in plain English (SHAP) |
| Anomalies | latency/loss scatter, top flagged moments |
| Risk & condition | degradation-risk curve, condition mix, confusion matrix |
| Alerts | merged alert episodes with recommendations, CSV download, save to SQLite |
| History | busiest hours, daily trends, saved alert history |

## Models

| Task | Models | Metrics |
|---|---|---|
| Latency prediction (10 min ahead) | Naive baseline, Random Forest, XGBoost, LSTM | MAE, RMSE, R² |
| Future condition (Good/Fair/Poor) | Naive baseline, Random Forest, SVM | accuracy, macro-F1, Poor precision/recall, confusion matrix |
| Anomaly detection | Isolation Forest, Autoencoder | flagged %, and precision/recall/F1/ROC-AUC when labels exist; agreement between the two detectors |

Explainability: Random Forest feature importance and SHAP (XGBoost) are saved as figures.

`compare_models.py` evaluates every model on the **same unseen rows** and writes:

- `reports/model_comparison_<source>.csv`: the results table
- `reports/figures/*.png`: prediction errors, forecast overlay, feature importance, SHAP, confusion matrices, anomaly timeline

## Alerts

Rule-based on purpose, so an administrator can read, trust and tune every rule (`src/netpulse/alerts/rules.py`):

| Alert | Trigger | Severity |
|---|---|---|
| Forecast congestion | forecast latency above the Poor threshold | Warning; Critical above 2× |
| Degradation risk | chance of Poor ≥ 50% | Warning; Critical ≥ 80% |
| Anomaly (loss / latency spike / jitter) | detector flags the moment; cause is named | Warning; Critical if loss or latency is Poor-level |
| High packet loss | loss above 3% | Warning; Critical above 9% |

Consecutive alerts of the same kind merge into one episode so a long congestion event is one alert, not twelve.

## Project structure

```
netpulse-ai/
├── app/streamlit_app.py          dashboard
├── scripts/
│   ├── collect_metrics.py        real-data collector
│   ├── make_synthetic.py         practice data
│   ├── prepare_data.py           clean -> features -> split
│   ├── compare_models.py         train + compare all models, save tables and figures
│   ├── cross_validate.py         rolling-origin cross-validation (fairer on short datasets)
│   ├── make_report_tables.py     results CSV -> markdown tables + draft sentences for the report
│   └── train_baselines.py        quick baseline-only run
├── src/netpulse/
│   ├── config.py                 shared names and thresholds
│   ├── pipeline.py               one-call pipeline used by the dashboard
│   ├── storage.py                SQLite alert history
│   ├── explain.py                SHAP explanations in plain English
│   ├── reporting.py              results tables for the report
│   ├── crossval.py               time-series cross-validation
│   ├── data/                     collector, cleaning, split, synthetic data
│   ├── features/                 feature engineering, condition labels
│   ├── models/                   prediction, classification, anomaly, lstm, autoencoder
│   └── alerts/rules.py          alert and recommendation rules
├── notebooks/01_eda.ipynb        exploratory analysis
├── tests/                        pytest suite
├── docs/                         roles, data decision, git workflow, run order
├── data/                         raw / processed / external (not committed)
├── models/                       saved models (not committed)
└── reports/                      result tables and figures
```

## Data

- **Collected data:** latency, jitter and packet loss to `8.8.8.8` and `1.1.1.1`, once a minute, aggregated into
  5-minute buckets (averaged across hosts). Short gaps (up to 15 minutes) are interpolated; longer gaps are left
  as gaps. A failed round (100% loss) keeps its loss figure, because an outage is information.
- **Not measured:** throughput. The collector uses `ping` only. Mention this as a limitation.
- **Public datasets** (MAWI, CAIDA, M-Lab, UNSW-NB15, CICIDS2017) are assessed in
  [`docs/DATA_DECISION.md`](docs/DATA_DECISION.md); MAWI/CAIDA are raw packet traces without latency or loss labels,
  so they are not the main source.

## Testing

```bash
pytest
```

Covers ping parsing, cleaning, gap-safe feature construction (features use only the past; targets are the
future), the chronological split, relative labelling, all models, the alert rules and the dashboard.

## Results

Results from real data are generated, not hand-written. After a full run, see
`reports/model_comparison_ping.csv` and `reports/figures/`, and copy the figures into the report.

## Limitations

- Measurements come from one laptop on one network, so they reflect that device's own load and Wi-Fi.
- Latency to public DNS servers is a proxy for user experience, not a direct measure of it.
- Collection time is short; daily and weekly patterns need several days or weeks to show reliably.
- Anomalies in real data are unlabelled, so detectors are judged by agreement and by inspection unless a
  labelled public dataset is used.
- Poor/Good labels depend on the chosen thresholds (documented in `config.py`).

## Team and workflow

Roles are in [`docs/ROLES.md`](docs/ROLES.md); the branch and pull-request routine is in
[`docs/GIT_WORKFLOW.md`](docs/GIT_WORKFLOW.md). Never commit data files, trained models or credentials
(`.gitignore` already excludes data and models).



streamlit run app/streamlit_app.py