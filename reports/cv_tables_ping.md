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
