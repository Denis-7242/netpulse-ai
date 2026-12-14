"""SQLite storage for alert history (built in to Python, no server needed)."""
import sqlite3
import pandas as pd
from netpulse import config as C

DB_PATH = C.ROOT / "data" / "netpulse.db"


def save_alerts(alerts, source):
    DB_PATH.parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        con.execute("CREATE TABLE IF NOT EXISTS alerts (source TEXT, start TEXT, end TEXT, severity TEXT, type TEXT,"
                    " points INT, detail TEXT, recommendation TEXT)")
        con.execute("DELETE FROM alerts WHERE source=?", (source,))
        a = alerts.copy()
        a["source"] = source
        a[["start", "end"]] = a[["start", "end"]].astype(str)
        a[["source", "start", "end", "severity", "type", "points", "detail", "recommendation"]].to_sql(
            "alerts", con, if_exists="append", index=False)
    return len(alerts)


def load_alerts(source):
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as con:
        try:
            return pd.read_sql("SELECT * FROM alerts WHERE source=? ORDER BY start DESC", con, params=(source,))
        except Exception:
            return pd.DataFrame()
