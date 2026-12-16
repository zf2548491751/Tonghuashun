"""
src/input/data_loader.py — AkShare Primary + BaoStock / Sina Graceful Fallback ETF Loader.

Compliance Rules:
- Always checks local SQLite cache (`data/etf_market.db`) first unless `force_refresh=True`.
- Polite rate limit >= 0.5s between remote requests.
- Strictly fetches BOTH unadjusted (`raw`) and backward-adjusted (`hfq`) daily bars.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.input.db_manager import (
    DEFAULT_DB_PATH,
    get_cached_date_range,
    get_connection,
    init_db,
    upsert_daily_bars,
)

logger = logging.getLogger(__name__)

_LAST_REQ_TS: float = 0.0
BJ_TZ = timezone(timedelta(hours=8))


def _polite_wait(min_interval: float = 0.6) -> None:
    global _LAST_REQ_TS
    now = time.monotonic()
    wait_s = max(0.5, float(min_interval))
    if _LAST_REQ_TS > 0.0 and (now - _LAST_REQ_TS) < wait_s:
        time.sleep(wait_s - (now - _LAST_REQ_TS))
    _LAST_REQ_TS = time.monotonic()


def _exchange_prefix(symbol: str) -> str:
    """Infer SH/SZ prefix for A-share ETF 6-digit code."""
    s = str(symbol).strip()
    if s.startswith(("5", "6", "9")):
        return "sh"
    return "sz"


def _fetch_akshare_em(
    symbol: str,
    start_date: str,
    end_date: str,
    min_interval: float = 0.6,
) -> pd.DataFrame | None:
    """Primary source: AkShare EastMoney `fund_etf_hist_em` for both raw ('') and hfq ('hfq')."""
    try:
        import akshare as ak
    except ImportError:
        logger.warning("akshare is not installed; skipping EastMoney primary loader.")
        return None

    sd = start_date.replace("-", "")
    ed = end_date.replace("-", "")

    try:
        _polite_wait(min_interval)
        df_raw = ak.fund_etf_hist_em(symbol=symbol, period="daily", start_date=sd, end_date=ed, adjust="")
        _polite_wait(min_interval)
        df_hfq = ak.fund_etf_hist_em(symbol=symbol, period="daily", start_date=sd, end_date=ed, adjust="hfq")
    except Exception as exc:
        logger.warning("AkShare EastMoney failed for %s: %s", symbol, exc)
        return None

    if df_raw is None or df_raw.empty or df_hfq is None or df_hfq.empty:
        return None

    raw_norm = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(df_raw["日期"]).dt.strftime("%Y-%m-%d"),
            "open_raw": pd.to_numeric(df_raw["开盘"], errors="coerce"),
            "close_raw": pd.to_numeric(df_raw["收盘"], errors="coerce"),
            "volume": pd.to_numeric(df_raw["成交量"], errors="coerce").fillna(0.0),
        }
    )
    hfq_norm = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(df_hfq["日期"]).dt.strftime("%Y-%m-%d"),
            "open_hfq": pd.to_numeric(df_hfq["开盘"], errors="coerce"),
            "close_hfq": pd.to_numeric(df_hfq["收盘"], errors="coerce"),
        }
    )
    merged = pd.merge(raw_norm, hfq_norm, on="trade_date", how="inner").dropna(
        subset=["open_raw", "close_raw", "open_hfq", "close_hfq"]
    )
    merged["symbol"] = str(symbol)
    return merged.sort_values("trade_date").reset_index(drop=True)


def _fetch_baostock(
    symbol: str,
    start_date: str,
    end_date: str,
    min_interval: float = 0.6,
) -> pd.DataFrame | None:
    """Graceful fallback: BaoStock daily k-data (`adjustflag='3'` raw + `adjustflag='1'` hfq)."""
    try:
        import baostock as bs
    except ImportError:
        logger.warning("baostock is not installed; skipping BaoStock fallback.")
        return None

    bs_code = f"{_exchange_prefix(symbol)}.{symbol}"
    lg = bs.login()
    if str(getattr(lg, "error_code", "1")) != "0":
        logger.warning("BaoStock login failed: %s", getattr(lg, "error_msg", ""))
        return None

    try:
        def _query(adj_flag: str) -> pd.DataFrame:
            _polite_wait(min_interval)
            rs = bs.query_history_k_data_plus(
                bs_code,
                "date,open,close,volume",
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag=adj_flag,
            )
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            return pd.DataFrame(rows, columns=rs.fields) if rows else pd.DataFrame()

        df_raw = _query("3")
        df_hfq = _query("1")
    except Exception as exc:
        logger.warning("BaoStock query failed for %s: %s", symbol, exc)
        return None
    finally:
        try:
            bs.logout()
        except Exception:
            pass

    if df_raw.empty or df_hfq.empty:
        return None

    raw_norm = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(df_raw["date"]).dt.strftime("%Y-%m-%d"),
            "open_raw": pd.to_numeric(df_raw["open"], errors="coerce"),
            "close_raw": pd.to_numeric(df_raw["close"], errors="coerce"),
            "volume": pd.to_numeric(df_raw["volume"], errors="coerce").fillna(0.0),
        }
    )
    hfq_norm = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(df_hfq["date"]).dt.strftime("%Y-%m-%d"),
            "open_hfq": pd.to_numeric(df_hfq["open"], errors="coerce"),
            "close_hfq": pd.to_numeric(df_hfq["close"], errors="coerce"),
        }
    )
    merged = pd.merge(raw_norm, hfq_norm, on="trade_date", how="inner").dropna(
        subset=["open_raw", "close_raw", "open_hfq", "close_hfq"]
    )
    merged["symbol"] = str(symbol)
    return merged.sort_values("trade_date").reset_index(drop=True)


def _fetch_akshare_sina(
    symbol: str,
    start_date: str,
    end_date: str,
    min_interval: float = 0.6,
) -> pd.DataFrame | None:
    """Secondary fallback: AkShare Sina ETF daily history (raw; uses raw as hfq fallback only if EM+BaoStock fail)."""
    try:
        import akshare as ak
    except ImportError:
        return None

    sina_sym = f"{_exchange_prefix(symbol)}{symbol}"
    try:
        _polite_wait(min_interval)
        df = ak.fund_etf_hist_sina(symbol=sina_sym)
    except Exception as exc:
        logger.warning("AkShare Sina failed for %s: %s", symbol, exc)
        return None

    if df is None or df.empty:
        return None

    norm = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"),
            "open_raw": pd.to_numeric(df["open"], errors="coerce"),
            "close_raw": pd.to_numeric(df["close"], errors="coerce"),
            "volume": pd.to_numeric(df["volume"], errors="coerce").fillna(0.0),
        }
    )
    norm = norm[(norm["trade_date"] >= start_date) & (norm["trade_date"] <= end_date)].dropna(
        subset=["open_raw", "close_raw"]
    )
    if norm.empty:
        return None
    norm["open_hfq"] = norm["open_raw"]
    norm["close_hfq"] = norm["close_raw"]
    norm["symbol"] = str(symbol)
    return norm.sort_values("trade_date").reset_index(drop=True)


def sync_etf_universe_to_db(
    symbols: list[str],
    *,
    start_date: str,
    end_date: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    min_request_interval_sec: float = 0.6,
    force_refresh: bool = False,
) -> dict[str, dict[str, Any]]:
    """
    Ensure all symbols in `symbols` are cached in SQLite `etf_daily_bars` for [start_date, end_date].
    Uses local SQLite cache unless `force_refresh=True` or cache does not cover `start_date`.
    """
    init_db(db_path)
    eff_end = end_date or datetime.now(BJ_TZ).strftime("%Y-%m-%d")
    conn = get_connection(db_path)
    report: dict[str, dict[str, Any]] = {}

    try:
        for sym in symbols:
            mn, mx, cnt = get_cached_date_range(conn, sym)
            # Consider cache fresh if not force_refresh, covers near start_date, and has >= 250 bars
            if (
                not force_refresh
                and cnt >= 250
                and mn is not None
                and mx is not None
                and mn <= (pd.Timestamp(start_date) + pd.Timedelta(days=15)).strftime("%Y-%m-%d")
            ):
                report[sym] = {"source": "sqlite_cache", "rows": cnt, "min_date": mn, "max_date": mx}
                continue

            source_used = "none"
            df = _fetch_akshare_em(sym, start_date, eff_end, min_interval=min_request_interval_sec)
            if df is not None and not df.empty:
                source_used = "akshare_em"
            else:
                df = _fetch_baostock(sym, start_date, eff_end, min_interval=min_request_interval_sec)
                if df is not None and not df.empty:
                    source_used = "baostock"
                else:
                    df = _fetch_akshare_sina(sym, start_date, eff_end, min_interval=min_request_interval_sec)
                    if df is not None and not df.empty:
                        source_used = "akshare_sina"

            if df is not None and not df.empty:
                written = upsert_daily_bars(conn, df.to_dict("records"))
                mn2, mx2, cnt2 = get_cached_date_range(conn, sym)
                report[sym] = {
                    "source": source_used,
                    "written": written,
                    "rows": cnt2,
                    "min_date": mn2,
                    "max_date": mx2,
                }
            else:
                report[sym] = {
                    "source": "failed_using_cache",
                    "rows": cnt,
                    "min_date": mn,
                    "max_date": mx,
                }
                logger.error("All remote sources failed for %s (cached rows=%d).", sym, cnt)
    finally:
        conn.close()

    return report
