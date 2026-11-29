# Roles

| Member | Reg No | Main role | Owns (code) | Owns (report) |
|---|---|---|---|---|
| Kituu Nancy Nzambi | CT202/118932/24 | Data lead | `src/netpulse/data`, `features`, EDA notebooks | Data description, preprocessing, EDA |
| Lewis Mwamgi Mbage | CT202/118931/24 | Prediction lead | `src/netpulse/models/prediction` (RF, XGBoost, LSTM) | Forecasting method and results |
| Mwenda Denis Murithi | CT202/204170/23 | Anomaly + classification lead | `models/anomaly`, `models/classification` | Anomaly and classification method and results |
| Edna Musau Muthoki | CT202/118935/24 | App lead | `app/`, `src/netpulse/alerts`, database | System design, dashboard, alerts, testing |

Shared: everyone writes their own report section, and the group reviews together.
(Swap roles if you prefer, just record the final version here.)

## Interface contract (agree this early to avoid integration pain)
- Input to every model: a pandas DataFrame with columns from `netpulse.config`.
- Each model module exposes `train(df) -> model`, `predict(model, df) -> DataFrame`, `evaluate(model, df) -> dict`.
- Trained models are saved with `joblib` into `models/`.

## Meetings
Weekly 30-minute sync. Each person says: done, doing next, blocked.
