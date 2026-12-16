"""
src/output/paper_db.py — Physically Isolated SQLite WAL Storage for Live Paper Trading (`data/etf_paper.db`).

STRICT ISOLATION GUARANTEE:
- Uses dedicated `data/etf_paper.db` (NEVER writes to offline backtest DB `data/etf_market.db`).
- 7 self-contained tables so GitHub Actions Release `live-db` persists everything in 1 file:
  1. paper_market_bars     (symbol, trade_date)
  2. paper_trade_calendar  (trade_date)
  3. paper_accounts        (account_id)
  4. paper_positions       (account_id, symbol)
  5. paper_orders          (order_id)
  6. paper_daily_nav       (account_id, trade_date)
  7. notification_log      (event_date, event_type, account_id)
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PAPER_DB_PATH = ROOT_DIR / "data" / "etf_paper.db"
BJ_TZ = timezone(timedelta(hours=8))

PAPER_ACCOUNTS_SPEC: tuple[dict[str, Any], ...] = (
    {
        "account_id": "method_c_monthly",
        "display_name": "账户1·方法C月频(主力)",
        "strategy_name": "方法C_60日低波平价",
        "initial_capital": 10000.0,
        "fee_rate_one_way": 0.0005,
        "min_commission_yuan": 5.0,
        "drift_threshold": 0.10,
    },
    {
        "account_id": "combo_ab_weekly",
        "display_name": "账户2·组合AB周频(低回撤对照)",
        "strategy_name": "组合AB_动量+均线避险",
        "initial_capital": 10000.0,
        "fee_rate_one_way": 0.0005,
        "min_commission_yuan": 5.0,
        "drift_threshold": 0.10,
    },
)

PAPER_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS paper_market_bars (
    symbol      TEXT NOT NULL,
    trade_date  TEXT NOT NULL,
    open_raw    REAL NOT NULL,
    close_raw   REAL NOT NULL,
    open_hfq    REAL NOT NULL,
    close_hfq   REAL NOT NULL,
    volume      REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (symbol, trade_date)
);
CREATE INDEX IF NOT EXISTS idx_paper_bars_date ON paper_market_bars (trade_date);

CREATE TABLE IF NOT EXISTS paper_trade_calendar (
    trade_date      TEXT PRIMARY KEY,
    is_trading_day  INTEGER NOT NULL CHECK(is_trading_day IN (0, 1))
);

CREATE TABLE IF NOT EXISTS paper_accounts (
    account_id          TEXT PRIMARY KEY,
    display_name        TEXT NOT NULL,
    strategy_name       TEXT NOT NULL,
    initial_capital     REAL NOT NULL DEFAULT 10000.0,
    cash                REAL NOT NULL DEFAULT 10000.0,
    fee_rate_one_way    REAL NOT NULL DEFAULT 0.0005,
    min_commission_yuan REAL NOT NULL DEFAULT 5.0,
    drift_threshold     REAL NOT NULL DEFAULT 0.10,
    total_fees          REAL NOT NULL DEFAULT 0.0,
    rebalance_count     INTEGER NOT NULL DEFAULT 0,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_positions (
    account_id  TEXT NOT NULL,
    symbol      TEXT NOT NULL,
    shares      INTEGER NOT NULL DEFAULT 0,
    avg_cost    REAL NOT NULL DEFAULT 0.0,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (account_id, symbol)
);

CREATE TABLE IF NOT EXISTS paper_orders (
    order_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id          TEXT NOT NULL,
    signal_date         TEXT NOT NULL,
    exec_date           TEXT,
    symbol              TEXT NOT NULL,
    side                TEXT NOT NULL CHECK(side IN ('BUY', 'SELL')),
    est_shares          INTEGER NOT NULL DEFAULT 0,
    filled_shares       INTEGER NOT NULL DEFAULT 0,
    ref_close_raw       REAL NOT NULL DEFAULT 0.0,
    filled_open_raw     REAL,
    gross_amt           REAL NOT NULL DEFAULT 0.0,
    fee_amt             REAL NOT NULL DEFAULT 0.0,
    target_weights_json TEXT NOT NULL DEFAULT '{}',
    status              TEXT NOT NULL DEFAULT 'PENDING' CHECK(status IN ('PENDING', 'FILLED', 'SKIPPED')),
    note                TEXT,
    created_at          TEXT NOT NULL,
    filled_at           TEXT
);
CREATE INDEX IF NOT EXISTS idx_paper_orders_acct_sig ON paper_orders (account_id, signal_date, status);

CREATE TABLE IF NOT EXISTS paper_daily_nav (
    account_id      TEXT NOT NULL,
    trade_date      TEXT NOT NULL,
    cash            REAL NOT NULL,
    market_value    REAL NOT NULL,
    total_asset     REAL NOT NULL,
    cum_return_pct  REAL NOT NULL,
    drawdown_pct    REAL NOT NULL,
    holdings_json   TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (account_id, trade_date)
);

CREATE TABLE IF NOT EXISTS notification_log (
    event_date      TEXT NOT NULL,
    event_type      TEXT NOT NULL CHECK(event_type IN ('REBALANCE', 'WEEKLY_REPORT')),
    account_id      TEXT NOT NULL,
    title           TEXT NOT NULL,
    sent_channels   TEXT NOT NULL DEFAULT '{}',
    sent_at         TEXT NOT NULL,
    PRIMARY KEY (event_date, event_type, account_id)
);
"""


def now_bj_str() -> str:
    return datetime.now(BJ_TZ).strftime("%Y-%m-%d %H:%M:%S")


def get_paper_connection(db_path: str | Path = DEFAULT_PAPER_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    return conn


def init_paper_db(db_path: str | Path = DEFAULT_PAPER_DB_PATH) -> Path:
    """Create all 7 paper-trading tables and seed the 2 isolated paper accounts if absent."""
    path = Path(db_path)
    conn = get_paper_connection(path)
    try:
        conn.executescript(PAPER_DDL)
        ts = now_bj_str()
        with conn:
            for spec in PAPER_ACCOUNTS_SPEC:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO paper_accounts (
                        account_id, display_name, strategy_name, initial_capital, cash,
                        fee_rate_one_way, min_commission_yuan, drift_threshold,
                        total_fees, rebalance_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0.0, 0, ?, ?)
                    """,
                    (
                        spec["account_id"],
                        spec["display_name"],
                        spec["strategy_name"],
                        spec["initial_capital"],
                        spec["initial_capital"],
                        spec["fee_rate_one_way"],
                        spec["min_commission_yuan"],
                        spec["drift_threshold"],
                        ts,
                        ts,
                    ),
                )
        conn.commit()
    finally:
        conn.close()
    return path


def upsert_paper_bars(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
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
            INSERT INTO paper_market_bars (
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


def upsert_trade_calendar(conn: sqlite3.Connection, cal_rows: Iterable[tuple[str, int]]) -> int:
    batch = [(str(d)[:10], int(flag)) for d, flag in cal_rows]
    if not batch:
        return 0
    with conn:
        conn.executemany(
            """
            INSERT INTO paper_trade_calendar (trade_date, is_trading_day)
            VALUES (?, ?)
            ON CONFLICT(trade_date) DO UPDATE SET is_trading_day = excluded.is_trading_day
            """,
            batch,
        )
    return len(batch)


def load_paper_panels(
    conn: sqlite3.Connection,
    symbols: list[str],
    *,
    up_to_date: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load aligned market panels from `paper_market_bars` strictly truncated at `trade_date <= up_to_date`."""
    placeholders = ",".join("?" for _ in symbols)
    params: list[Any] = list(symbols)
    where = [f"symbol IN ({placeholders})"]
    if up_to_date:
        where.append("trade_date <= ?")
        params.append(str(up_to_date)[:10])

    df = pd.read_sql_query(
        f"""
        SELECT symbol, trade_date, open_raw, close_raw, open_hfq, close_hfq, volume
          FROM paper_market_bars
         WHERE {' AND '.join(where)}
         ORDER BY trade_date ASC, symbol ASC
        """,
        conn,
        params=params,
    )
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
        panels[col] = piv.reindex(columns=symbols).astype(float)
    panels["close_raw_mtm"] = panels["close_raw"].ffill()
    panels["close_hfq"] = panels["close_hfq"].ffill()
    return panels


def get_account(conn: sqlite3.Connection, account_id: str) -> dict[str, Any]:
    row = conn.execute("SELECT * FROM paper_accounts WHERE account_id = ?", (account_id,)).fetchone()
    if row is None:
        raise KeyError(f"Paper account not found: {account_id}")
    return dict(row)


def get_positions(conn: sqlite3.Connection, account_id: str) -> dict[str, dict[str, Any]]:
    rows = conn.execute(
        "SELECT symbol, shares, avg_cost FROM paper_positions WHERE account_id = ? AND shares > 0",
        (account_id,),
    ).fetchall()
    return {str(r["symbol"]): {"shares": int(r["shares"]), "avg_cost": float(r["avg_cost"])} for r in rows}


def has_orders_for_signal_date(conn: sqlite3.Connection, account_id: str, signal_date: str) -> bool:
    """Idempotency guard: returns True if any order already exists for (account_id, signal_date)."""
    row = conn.execute(
        "SELECT 1 FROM paper_orders WHERE account_id = ? AND signal_date = ? LIMIT 1",
        (account_id, signal_date),
    ).fetchone()
    return row is not None


def has_any_historical_orders(conn: sqlite3.Connection, account_id: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM paper_orders WHERE account_id = ? LIMIT 1",
        (account_id,),
    ).fetchone()
    return row is not None


def has_notification_been_sent(
    conn: sqlite3.Connection,
    event_date: str,
    event_type: str,
    account_id: str,
) -> bool:
    row = conn.execute(
        "SELECT 1 FROM notification_log WHERE event_date = ? AND event_type = ? AND account_id = ? LIMIT 1",
        (event_date, event_type, account_id),
    ).fetchone()
    return row is not None


def record_notification_sent(
    conn: sqlite3.Connection,
    event_date: str,
    event_type: str,
    account_id: str,
    title: str,
    sent_channels: dict[str, bool],
) -> None:
    with conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO notification_log (
                event_date, event_type, account_id, title, sent_channels, sent_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event_date,
                event_type,
                account_id,
                title,
                json.dumps(sent_channels, ensure_ascii=False),
                now_bj_str(),
            ),
        )
