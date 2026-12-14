"""TASK B (deep learning) - AUTOENCODER anomaly detector. A small neural network is trained to rebuild NORMAL readings
through a narrow bottleneck. Odd moments can't be rebuilt well, so a large reconstruction error = anomaly."""
import numpy as np
import torch
from torch import nn
from netpulse.models.anomaly import CANDIDATES, evaluate_from


def _prep(df, feats):
    X = df[feats].to_numpy(float)
    return np.sign(X) * np.log1p(np.abs(X))      # tames the huge spikes


def _error(m, df):
    Z = torch.tensor((_prep(df, m["features"]) - m["mu"]) / m["sd"], dtype=torch.float32)
    with torch.no_grad():
        return ((m["net"](Z) - Z) ** 2).mean(1).numpy()


def train(df, contamination=0.02, epochs=60, lr=5e-3, seed=42):
    torch.manual_seed(seed)
    feats = [c for c in CANDIDATES if c in df]
    X = _prep(df, feats)
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
    Z = torch.tensor(np.nan_to_num((X - mu) / sd), dtype=torch.float32)
    n = Z.shape[1]
    net = nn.Sequential(nn.Linear(n, 16), nn.ReLU(), nn.Linear(16, 3), nn.ReLU(),
                        nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, n))
    opt, loss_fn = torch.optim.Adam(net.parameters(), lr=lr), nn.MSELoss()
    for _ in range(epochs):
        perm = torch.randperm(len(Z))
        for b in range(0, len(Z), 256):
            j = perm[b:b + 256]
            opt.zero_grad(); loss_fn(net(Z[j]), Z[j]).backward(); opt.step()
    net.eval()
    m = {"net": net, "features": feats, "mu": mu, "sd": sd}
    m["threshold"] = float(np.quantile(_error(m, df), 1 - contamination))
    return m


def score(m, df):
    return _error(m, df)


def predict(m, df):
    return (score(m, df) > m["threshold"]).astype(int)


def evaluate(m, df):
    return evaluate_from(df, predict(m, df), score(m, df))
