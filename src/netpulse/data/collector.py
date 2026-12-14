"""Collect real latency / jitter / packet-loss measurements with the system `ping`.
Works on Windows, Linux and macOS. No extra packages needed."""
import csv
import platform
import re
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

TIME_RE = re.compile(r"time[=<]\s*([\d.]+)\s*ms", re.IGNORECASE)


def parse_ping(output: str, sent: int):
    """Return (avg_latency_ms, jitter_ms, loss_pct) from raw ping output."""
    # Duplicate replies ("DUP!") appear on unstable links; counting them would give NEGATIVE packet loss.
    clean_lines = [ln for ln in output.splitlines() if "DUP" not in ln.upper()]
    times = [float(t) for t in TIME_RE.findall("\n".join(clean_lines))]
    received = min(len(times), sent)
    loss = max(0.0, 100.0 * (sent - received) / sent)
    if not times:
        return None, None, 100.0
    jitter = statistics.pstdev(times) if len(times) > 1 else 0.0
    return statistics.mean(times), jitter, loss


def ping_once(host: str, count: int = 10, timeout_s: int = 30):
    flag = "-n" if platform.system().lower() == "windows" else "-c"
    try:
        out = subprocess.run(["ping", flag, str(count), host], capture_output=True,
                             text=True, timeout=timeout_s).stdout
    except (subprocess.TimeoutExpired, FileNotFoundError):
        out = ""
    return parse_ping(out, count)


def collect(hosts, interval_s=60, count=10, out_file="data/raw/ping_log.csv", max_rows=None):
    path = Path(out_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    n = 0
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "host", "latency_ms", "jitter_ms", "packet_loss_pct"])
        while max_rows is None or n < max_rows:
            for h in hosts:
                lat, jit, loss = ping_once(h, count)
                w.writerow([datetime.now().isoformat(timespec="seconds"), h, lat, jit, loss])
                f.flush()
                n += 1
            time.sleep(interval_s)
