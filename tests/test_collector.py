from netpulse.data.collector import parse_ping

LINUX = """64 bytes from 8.8.8.8: icmp_seq=1 ttl=117 time=12.3 ms
64 bytes from 8.8.8.8: icmp_seq=2 ttl=117 time=14.1 ms
64 bytes from 8.8.8.8: icmp_seq=3 ttl=117 time=13.0 ms"""
WIN = "Reply from 8.8.8.8: bytes=32 time=21ms TTL=117\nReply from 8.8.8.8: bytes=32 time<1ms TTL=117"

def test_linux():
    lat, jit, loss = parse_ping(LINUX, sent=4)
    assert round(lat, 1) == 13.1 and loss == 25.0

def test_windows():
    lat, jit, loss = parse_ping(WIN, sent=2)
    assert loss == 0.0 and lat > 0

def test_all_lost():
    assert parse_ping("Request timed out.", sent=5) == (None, None, 100.0)


def test_duplicate_replies_never_give_negative_loss():
    dup = ("64 bytes from x: icmp_seq=1 ttl=60 time=300 ms\n64 bytes from x: icmp_seq=1 ttl=60 time=310 ms (DUP!)\n"
           "64 bytes from x: icmp_seq=2 ttl=60 time=320 ms\n64 bytes from x: icmp_seq=2 ttl=60 time=330 ms (DUP!)")
    lat, jit, loss = parse_ping(dup, sent=2)
    assert loss == 0.0 and lat == 310.0


def test_cleaning_rescues_negative_loss_rows():
    import numpy as np, pandas as pd
    from netpulse.data.cleaning import clean
    raw = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=4, freq="5min"), "host": "x",
                        "latency_ms": [20, 400, 22, 21], "jitter_ms": 2.0, "packet_loss_pct": [0, -30.0, 0, 0]})
    out = clean(raw, freq="5min")
    assert len(out) == 4 and out.packet_loss_pct.min() == 0 and out.latency_ms.max() == 400
