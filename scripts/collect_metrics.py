"""Log real network metrics. Leave it running on a laptop for days/weeks.
Usage: python scripts/collect_metrics.py --interval 60 --hosts 8.8.8.8 1.1.1.1"""
import argparse
from netpulse.data.collector import collect

p = argparse.ArgumentParser()
p.add_argument("--hosts", nargs="+", default=["8.8.8.8", "1.1.1.1"])
p.add_argument("--interval", type=int, default=60, help="seconds between rounds")
p.add_argument("--count", type=int, default=10, help="pings per measurement")
p.add_argument("--out", default="data/raw/ping_log.csv")
a = p.parse_args()
print(f"Collecting from {a.hosts} every {a.interval}s -> {a.out}  (Ctrl+C to stop)")
collect(a.hosts, a.interval, a.count, a.out)
