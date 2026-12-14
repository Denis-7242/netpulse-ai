# Run order (copy-paste)

Always start with:  `cd ~/AI-Projects/netpulse-ai && source .venv/bin/activate`

| # | What | Command |
|---|---|---|
| 0 | Collect real data (leave running, Ubuntu terminal) | `nohup systemd-inhibit --what=sleep:idle --why="NetPulse" python scripts/collect_metrics.py --interval 60 > collector.log 2>&1 &` |
| 1 | Check collector is alive | `tail -n 3 data/raw/ping_log.csv` (newest row should be < 2 min old) |
| 2 | Practice data | `python scripts/make_synthetic.py` |
| 3 | Clean + features + split | `python scripts/prepare_data.py --source synthetic`  (or `--source ping`) |
| 4 | EDA | open `notebooks/01_eda.ipynb` in VS Code, Run All |
| 5 | Compare all models | `python scripts/compare_models.py --source synthetic`  (or `--source ping`) |
| 5a | Cross-validation (use on SHORT datasets; tests on several later windows) | `python scripts/cross_validate.py --source ping --folds 4` |
| 5b | Report-ready tables | `python scripts/make_report_tables.py --source synthetic`  (or `--source ping`) |
| 6 | Dashboard | `streamlit run app/streamlit_app.py` |
| 7 | Tests | `pytest` |

Outputs: `reports/model_comparison_<source>.csv` (tables) and `reports/figures/*.png` (charts for the report).

## Rules
- Results from `synthetic` are only for checking the code works. Report results from `ping` (real) data only.
- Real data needs about 25 continuous hours before the models mean anything; 3 to 7 days is much better.
- If a number looks too good, check for leakage (a feature that secretly contains the answer).

## Slow or changing networks (read this if your network is not ~20 ms)
- Fixed labels assume a healthy network (Good <= 50 ms, Poor > 120 ms). On a network that normally sits at 200 ms,
  everything is "Poor" and there is nothing to predict.
- `--labels relative` judges the network against ITS OWN normal level (default for `--source ping`).
- Never mix two different networks (e.g. campus and a hotspot) in one dataset. Use `--start` to keep only one:
  `python scripts/prepare_data.py --source ping --start 2026-12-06`
- The dashboard has the same two options in its sidebar when "Real measurements" is selected.
