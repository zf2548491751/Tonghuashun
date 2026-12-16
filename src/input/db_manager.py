"""
src/input/db_manager.py — SQLite Local Market Cache & Trading Calendar Alignment.

Schema:
  etf_daily_bars (symbol, trade_date) PRIMARY KEY:
    open_raw, close_raw, open_hfq, close_hfq, volume
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = ROOT_DIR / "config" / "settings.yaml"
DEFAULT_DB_PATH = ROOT_DIR / "data" / "etf_market.db"

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS etf_daily_bars (
    symbol      TEXT NOT NULL,
    trade_date  TEXT NOT NULL,
    open_raw    REAL NOT NULL,
    close_raw   REAL NOT NULL,
    open_hfq    REAL NOT NULL,
    close_hfq   REAL NOT NULL,
    volume      REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (symbol, trade_date)
);
CREATE INDEX IF NOT EXISTS idx_etf_bars_date ON etf_daily_bars (trade_date);
"""


def load_settings(settings_path: str | Path = DEFAULT_SETTINGS_PATH) -> dict[str, Any]:
    path = Path(settings_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    path = Path(db_path)
    conn = get_connection(path)
    try:
        conn.executescript(SCHEMA_DDL)
        conn.commit()
    finally:
        conn.close()
    return path


def upsert_daily_bars(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    """Upsert standardized ETF daily bar records into `etf_daily_bars`."""
    batch = [
        (
            str(r["symbol"]).strip(),
            str(r["trade_date"])[:10],
            float(r["open_raw"]),
            float(r["close_raw"]),
            float(r["open_hfq"]),
            float(r["close_hfq"]),
            float(r.get("volume", 0.0) or 0.0),
        )
        for r in rows
    ]
    if not batch:
        return 0
    with conn:
        conn.executemany(
            """
            INSERT INTO etf_daily_bars (
                symbol, trade_date, open_raw, close_raw, open_hfq, close_hfq, volume
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, trade_date) DO UPDATE SET
                open_raw  = excluded.open_raw,
                close_raw = excluded.close_raw,
                open_hfq  = excluded.open_hfq,
                close_hfq = excluded.close_hfq,
                volume    = excluded.volume
            """,
            batch,
        )
    return len(batch)


def get_cached_date_range(conn: sqlite3.Connection, symbol: str) -> tuple[str | None, str | None, int]:
    row = conn.execute(
        "SELECT MIN(trade_date) AS mn, MAX(trade_date) AS mx, COUNT(*) AS cnt FROM etf_daily_bars WHERE symbol = ?",
        (str(symbol).strip(),),
    ).fetchone()
    if not row or int(row["cnt"]) == 0:
        return None, None, 0
    return str(row["mn"]), str(row["mx"]), int(row["cnt"])


def load_aligned_market_panels(
    conn: sqlite3.Connection,
    symbols: list[str],
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Load aligned panels (`open_raw`, `close_raw`, `open_hfq`, `close_hfq`, `volume`)
    indexed by sorted `pd.DatetimeIndex` (union of exchange trading dates for `symbols`).

    Notes:
    - Raw open & volume are NOT forward-filled so suspended/missing bars remain detectable.
    - `close_raw_mtm` (forward-filled close_raw) is provided separately for mark-to-market
      valuation of already-held shares on rare single-ETF suspension days.
    - `close_hfq` is forward-filled ONLY after first valid observation for continuous indicator windows.
    """
    placeholders = ",".join("?" for _ in symbols)
    params: list[Any] = [str(s) for s in symbols]
    where = [f"symbol IN ({placeholders})"]
    if start_date:
        where.append("trade_date >= ?")
        params.append(str(start_date)[:10])
    if end_date:
        where.append("trade_date <= ?")
        params.append(str(end_date)[:10])

    sql = f"""
        SELECT symbol, trade_date, open_raw, close_raw, open_hfq, close_hfq, volume
          FROM etf_daily_bars
         WHERE {' AND '.join(where)}
         ORDER BY trade_date ASC, symbol ASC
    """
    df = pd.read_sql_query(sql, conn, params=params)
    if df.empty:
        empty = pd.DataFrame(index=pd.DatetimeIndex([]), columns=symbols, dtype=float)
        return {
            "open_raw": empty.copy(),
            "close_raw": empty.copy(),
            "close_raw_mtm": empty.copy(),
            "open_hfq": empty.copy(),
            "close_hfq": empty.copy(),
            "volume": empty.copy(),
        }

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    panels: dict[str, pd.DataFrame] = {}
    for col in ("open_raw", "close_raw", "open_hfq", "close_hfq", "volume"):
        piv = df.pivot(index="trade_date", columns="symbol", values=col).sort_index()
        piv = piv.reindex(columns=symbols)
        panels[col] = piv.astype(float)

    panels["close_raw_mtm"] = panels["close_raw"].ffill()
    panels["close_hfq"] = panels["close_hfq"].ffill()
    return panels
