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
