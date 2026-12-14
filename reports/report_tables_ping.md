### 5.1 Latency prediction, 10 minutes ahead

| Model | MAE (ms) | RMSE (ms) | R² |
| --- | --- | --- | --- |
| Naive (latency now) | 44.96 | 74.92 | -0.78 |
| Random Forest | 106.87 | 141.86 | -5.38 |
| Random Forest (change) | 58.53 | 76.53 | -0.86 |
| XGBoost | 124.44 | 145.76 | -5.73 |
| XGBoost (change) | 72.98 | 98.15 | -2.05 |
| LSTM | 140.31 | 143.98 | -5.57 |
| LSTM (change) | 44.94 | 74.57 | -0.76 |

### 5.2 Network condition, 10 minutes ahead

| Model | Accuracy | Macro-F1 | Poor precision | Poor recall |
| --- | --- | --- | --- | --- |
| Naive (condition now) | 0.643 | 0.621 | 0.722 | 0.667 |
| Random Forest | 0.486 | 0.380 | 0.595 | 0.641 |
| SVM | 0.571 | 0.396 | 0.579 | 0.846 |

### 5.3 Anomaly detection

| Detector | Readings flagged (%) | Agreement with Isolation Forest |
| --- | --- | --- |
| Isolation Forest | 0.0 | not applicable |
| Autoencoder | 10.0 | 0.00 |

### Draft sentences (check each against the tables)

- LSTM (change) had the lowest latency error (MAE 44.9 ms), 0% lower than the naive baseline (45.0 ms).
- For condition, SVM reached macro-F1 0.40 against 0.62 for the naive baseline; it caught 85% of Poor periods with 58% of its Poor warnings correct.
- The two detectors flagged 0.0% and 10.0% of readings, with 0% overlap between their flagged moments.

## Cross-validated results (preferred on short datasets)

### Cross-validated latency prediction (4 folds, mean ± spread)

| Model | MAE (ms) | RMSE (ms) | Folds better than naive (MAE) |
| --- | --- | --- | --- |
| Naive (latency now) | 158.0 ± 189.0 | 305.7 ± 345.7 | baseline |
| Random Forest | 145.2 ± 132.8 | 296.9 ± 321.2 | 2 of 4 |
| Random Forest (change) | 123.9 ± 137.8 | 269.3 ± 317.5 | 2 of 4 |
| XGBoost | 148.5 ± 136.1 | 295.7 ± 325.3 | 2 of 4 |
| XGBoost (change) | 133.6 ± 144.7 | 288.0 ± 332.6 | 2 of 4 |
| LSTM | 174.8 ± 110.6 | 313.3 ± 299.0 | 2 of 4 |
| LSTM (change) | 130.8 ± 154.0 | 267.6 ± 308.0 | 3 of 4 |

### Cross-validated condition prediction (4 folds, mean ± spread)

| Model | Accuracy | Macro-F1 | Poor recall | Folds better than naive (macro-F1) |
| --- | --- | --- | --- | --- |
| Naive (condition now) | 0.655 ± 0.120 | 0.521 ± 0.103 | 0.45 ± 0.26 | baseline |
| Random Forest | 0.577 ± 0.189 | 0.382 ± 0.049 | 0.35 ± 0.26 | 0 of 4 |
| SVM | 0.623 ± 0.167 | 0.412 ± 0.083 | 0.34 ± 0.37 | 1 of 4 |
