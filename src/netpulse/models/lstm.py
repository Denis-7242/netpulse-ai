"""TASK A (deep learning) - LSTM forecaster. Looks at the last `seq_len` readings (1 hour at 5-min steps) as a
SEQUENCE and predicts latency `horizon` steps ahead. Sequences never cross a data gap (uses the `segment` column)."""
import numpy as np
import torch
from torch import nn
from netpulse.models.prediction import TARGET, _scores

SEQ_LEN = 12
BASE = ["latency_ms", "jitter_ms", "packet_loss_pct", "throughput_mbps", "bandwidth_util_pct"]


class _Net(nn.Module):
    def __init__(self, n_in, hidden=48):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def _cols(df):
    return [c for c in BASE if c in df] + ["hour_sin", "hour_cos"]


def make_sequences(df, cols, seq_len=SEQ_LEN):
    vals, seg = df[cols].to_numpy(float), df["segment"].to_numpy()
    idx = [i for i in range(seq_len - 1, len(df)) if seg[i - seq_len + 1] == seg[i]]
    X = np.stack([vals[i - seq_len + 1:i + 1] for i in idx]).astype(np.float32) if idx else np.empty((0, seq_len, len(cols)), np.float32)
    return X, np.array(idx, dtype=int)


def train(df, val_df=None, epochs=40, lr=2e-3, seed=42, patience=6, verbose=False, mode="level"):
    torch.manual_seed(seed); np.random.seed(seed)
    cols = _cols(df)
    X, idx = make_sequences(df, cols)
    y = df[TARGET].to_numpy(float)[idx]
    if mode == "change":
        y = np.log1p(y) - np.log1p(df["latency_ms"].to_numpy(float)[idx])
    ok = ~np.isnan(y)
    X, y = X[ok], y[ok]
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    ymu, ysd = y.mean(), y.std() + 1e-6
    norm = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
    Xt, yt = norm(X), torch.tensor((y - ymu) / ysd, dtype=torch.float32)

    Xv = yv = None
    if val_df is not None:
        Xv_, iv = make_sequences(val_df, cols)
        yv_ = val_df[TARGET].to_numpy(float)[iv]
        if mode == "change":
            yv_ = np.log1p(yv_) - np.log1p(val_df["latency_ms"].to_numpy(float)[iv])
        k = ~np.isnan(yv_)
        if k.sum() > 10:
            Xv, yv = norm(Xv_[k]), torch.tensor((yv_[k] - ymu) / ysd, dtype=torch.float32)

    net, loss_fn = _Net(len(cols)), nn.SmoothL1Loss()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for b in range(0, len(Xt), 128):
            j = perm[b:b + 128]
            opt.zero_grad(); loss_fn(net(Xt[j]), yt[j]).backward(); opt.step()
        if Xv is not None:
            net.eval()
            with torch.no_grad():
                v = loss_fn(net(Xv), yv).item()
            if verbose: print(f"epoch {ep + 1:2d} val loss {v:.4f}")
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {k_: t.clone() for k_, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience: break
    if best_state: net.load_state_dict(best_state)
    net.eval()
    return {"net": net, "cols": cols, "mu": mu, "sd": sd, "ymu": ymu, "ysd": ysd, "mode": mode}


def predict(m, df):
    """One value per row; NaN for the first rows of each segment (not enough history yet)."""
    X, idx = make_sequences(df, m["cols"])
    out = np.full(len(df), np.nan)
    if len(idx):
        with torch.no_grad():
            p = m["net"](torch.tensor((X - m["mu"]) / m["sd"], dtype=torch.float32)).numpy()
        out[idx] = p * m["ysd"] + m["ymu"]
        if m.get("mode") == "change":
            out[idx] = np.clip(np.expm1(np.log1p(df["latency_ms"].to_numpy(float)[idx]) + out[idx]), 0, None)
    return out


def evaluate(m, df):
    p = predict(m, df)
    ok = ~np.isnan(p) & df[TARGET].notna().to_numpy()
    return _scores(df[TARGET].to_numpy()[ok], p[ok])
