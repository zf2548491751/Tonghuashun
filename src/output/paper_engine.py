"""
src/output/paper_engine.py — Daily Post-Close Paper Trading Engine (Strictly T Signal -> T+1 Open Fill).

Implements all Phase 2 rules & edge-case guards:
1. Official A-share trading calendar check (BaoStock primary -> AkShare Sina fallback) cached in `paper_trade_calendar`:
   - Non-trading days exit cleanly with zero error.
   - Holiday-aware week-end & month-end detection (e.g. Thursday before a Friday holiday).
2. Incremental market bar sync (BaoStock primary -> AkShare fallback) into `paper_market_bars`:
   - Strict completeness check: ALL 5 ETFs MUST have today's bar (`trade_date == today`);
     if any ETF is missing today's bar, logs warning and exits cleanly without generating signals.
3. T+1 atomic batch fill:
   - Groups `PENDING` orders by `(account_id, signal_date)` where `signal_date < today`.
   - Recomputes exact 100-share integer lots from `target_weights_json` using today's REAL `open_raw`
     (sell first, then buy, min 5 RMB commission per non-zero order) in a single transaction.
4. Daily NAV & drawdown update at today's `close_raw`.
5. Post-close signal generation with:
   - Same-day idempotency guard (`has_orders_for_signal_date`).
   - Day-0 cold-start initial entry (triggers immediately when account has 0 positions & 0 historical orders).
   - 10% weight drift buffer (skips rebalance silently when held symbols == target symbols and max drift < 10%).
   - Zero-share filter (never writes 0-share orders; tracks uninvested defensive cash for clear WeChat display).
"""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.input.data_loader import _fetch_akshare_em, _fetch_akshare_sina, _fetch_baostock
from src.output.notifier import (
    ETF_NAME_MAP,
    format_rebalance_card,
    format_weekly_paper_report,
    send_dedup_notification,
)
from src.output.paper_db import (
    DEFAULT_PAPER_DB_PATH,
    PAPER_ACCOUNTS_SPEC,
    get_account,
    get_paper_connection,
    get_positions,
    has_any_historical_orders,
    has_orders_for_signal_date,
    init_paper_db,
    load_paper_panels,
    now_bj_str,
    upsert_paper_bars,
    upsert_trade_calendar,
)
from src.process.backtest_engine import calc_lot_shares
from src.process.strategies import (
    DEFAULT_RISK_SYMBOLS,
    DEFAULT_SAFE_SYMBOL,
    weights_combo_ab_momentum_ma_defense,
    weights_method_c_low_vol_parity,
)

logger = logging.getLogger(__name__)
BJ_TZ = timezone(timedelta(hours=8))


# ---------------------------------------------------------------------------
# 1. Official A-Share Trading Calendar (BaoStock primary -> AkShare fallback)
# ---------------------------------------------------------------------------

def sync_trade_calendar_for_year(conn: sqlite3.Connection, ref_date: str) -> int:
    """Ensure `paper_trade_calendar` covers [ref_year-1 .. ref_year+1] using BaoStock / AkShare."""
    yr = int(ref_date[:4])
    start_d = f"{yr}-01-01"
    end_d = f"{yr + 1}-01-31"

    row = conn.execute(
        "SELECT COUNT(*) AS cnt FROM paper_trade_calendar WHERE trade_date >= ? AND trade_date <= ?",
        (start_d, f"{yr}-12-31"),
    ).fetchone()
    if row and int(row["cnt"]) >= 300:
        return 0

    cal_rows: list[tuple[str, int]] = []
    # Primary: BaoStock official SSE trading calendar
    try:
        import baostock as bs

        lg = bs.login()
        if str(getattr(lg, "error_code", "1")) == "0":
            try:
                rs = bs.query_trade_dates(start_date=start_d, end_date=end_d)
                while rs.error_code == "0" and rs.next():
                    r = rs.get_row_data()
                    cal_rows.append((str(r[0])[:10], int(r[1])))
            finally:
                bs.logout()
    except Exception as exc:
        logger.warning("BaoStock trade calendar failed: %s", exc)

    # Fallback: AkShare Sina historical trading calendar
    if not cal_rows:
        try:
            import akshare as ak

            df_cal = ak.tool_trade_date_hist_sina()
            open_set = set(pd.to_datetime(df_cal["trade_date"]).dt.strftime("%Y-%m-%d"))
            for dt in pd.date_range(start_d, end_d, freq="D"):
                ds = dt.strftime("%Y-%m-%d")
                cal_rows.append((ds, 1 if ds in open_set else 0))
        except Exception as exc:
            logger.warning("AkShare trade calendar fallback failed: %s", exc)

    if cal_rows:
        return upsert_trade_calendar(conn, cal_rows)
    return 0


def is_trading_day(conn: sqlite3.Connection, date_str: str) -> bool:
    row = conn.execute(
        "SELECT is_trading_day FROM paper_trade_calendar WHERE trade_date = ?",
        (date_str,),
    ).fetchone()
    if row is not None:
        return int(row["is_trading_day"]) == 1
    # Fallback if calendar table unavailable: Mon-Fri
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    return dt.weekday() < 5


def get_next_trading_day(conn: sqlite3.Connection, date_str: str) -> str | None:
    row = conn.execute(
        "SELECT trade_date FROM paper_trade_calendar WHERE trade_date > ? AND is_trading_day = 1 ORDER BY trade_date ASC LIMIT 1",
        (date_str,),
    ).fetchone()
    if row is not None:
        return str(row["trade_date"])
    return None


def is_last_trading_day_of_week(conn: sqlite3.Connection, date_str: str) -> bool:
    if not is_trading_day(conn, date_str):
        return False
    nxt = get_next_trading_day(conn, date_str)
    cur_dt = datetime.strptime(date_str, "%Y-%m-%d")
    if nxt is None:
        return cur_dt.weekday() == 4
    nxt_dt = datetime.strptime(nxt, "%Y-%m-%d")
    return cur_dt.isocalendar()[:2] != nxt_dt.isocalendar()[:2]


def is_last_trading_day_of_month(conn: sqlite3.Connection, date_str: str) -> bool:
    if not is_trading_day(conn, date_str):
        return False
    nxt = get_next_trading_day(conn, date_str)
    cur_dt = datetime.strptime(date_str, "%Y-%m-%d")
    if nxt is None:
        return (cur_dt + timedelta(days=1)).month != cur_dt.month
    nxt_dt = datetime.strptime(nxt, "%Y-%m-%d")
    return (cur_dt.year, cur_dt.month) != (nxt_dt.year, nxt_dt.month)


# ---------------------------------------------------------------------------
# 2. Incremental Market Bar Sync (BaoStock Primary -> AkShare Fallback)
# ---------------------------------------------------------------------------

def sync_paper_market_bars(
    conn: sqlite3.Connection,
    symbols: list[str],
    *,
    today_bj: str,
    min_interval: float = 0.6,
) -> dict[str, str]:
    """
    Incrementally sync 5 ETFs into `paper_market_bars`:
    - First run (< 80 bars cached): fetches last 160 calendar days for 60d volatility warmup.
    - Regular daily run: fetches last 14 calendar days.
    Prioritizes BaoStock (stable post-19:00 BJ), gracefully falls back to AkShare EM / Sina.
    """
    end_d = today_bj
    today_dt = datetime.strptime(today_bj, "%Y-%m-%d")
    sources: dict[str, str] = {}

    for sym in symbols:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt, MAX(trade_date) AS mx FROM paper_market_bars WHERE symbol = ?",
            (sym,),
        ).fetchone()
        cnt = int(row["cnt"]) if row else 0
        mx = str(row["mx"]) if (row and row["mx"]) else None

        if mx is not None and mx >= today_bj and cnt >= 80:
            sources[sym] = "paper_db_cache"
            continue

        lookback_days = 160 if cnt < 80 else 14
        start_d = (today_dt - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

        df = _fetch_baostock(sym, start_d, end_d, min_interval=min_interval)
        src = "baostock"
        if df is None or df.empty:
            df = _fetch_akshare_em(sym, start_d, end_d, min_interval=min_interval)
            src = "akshare_em"
        if df is None or df.empty:
            df = _fetch_akshare_sina(sym, start_d, end_d, min_interval=min_interval)
            src = "akshare_sina"

        if df is not None and not df.empty:
            upsert_paper_bars(conn, df.to_dict("records"))
            sources[sym] = src
        else:
            sources[sym] = "failed"
    return sources


def check_all_symbols_have_today_bar(
    conn: sqlite3.Connection,
    symbols: list[str],
    today_bj: str,
) -> tuple[bool, list[str]]:
    """Strict completeness guard: verify ALL 5 ETFs have a valid bar for `today_bj`."""
    missing: list[str] = []
    for sym in symbols:
        row = conn.execute(
            "SELECT open_raw, close_raw FROM paper_market_bars WHERE symbol = ? AND trade_date = ?",
            (sym, today_bj),
        ).fetchone()
        if row is None or row["open_raw"] is None or row["close_raw"] is None:
            missing.append(sym)
    return (len(missing) == 0), missing


# ---------------------------------------------------------------------------
# 3. T+1 Atomic Batch Fill (Exact Open Price, Sell-First, 100-Share Lots, Min 5 RMB)
# ---------------------------------------------------------------------------

def execute_pending_batches_at_open(
    conn: sqlite3.Connection,
    *,
    today_bj: str,
    panels: dict[str, pd.DataFrame],
    all_symbols: list[str],
) -> list[dict[str, Any]]:
    """
    Atomically settle all `PENDING` order batches with `signal_date < today_bj`
    at today's REAL `open_raw` (sell first, then buy, 100-share floor, min_commission_yuan).
    """
    dt = pd.Timestamp(today_bj)
    open_raw = panels["open_raw"]
    close_raw_mtm = panels["close_raw_mtm"]
    volume = panels["volume"]

    batches = conn.execute(
        """
        SELECT DISTINCT account_id, signal_date
          FROM paper_orders
         WHERE status = 'PENDING'
           AND signal_date < ?
         ORDER BY signal_date ASC, account_id ASC
        """,
        (today_bj,),
    ).fetchall()

    filled_summaries: list[dict[str, Any]] = []
    ts = now_bj_str()

    for b in batches:
        acct_id = str(b["account_id"])
        sig_date = str(b["signal_date"])
        acct = get_account(conn, acct_id)
        pos_map = get_positions(conn, acct_id)
        holdings = {s: pos_map.get(s, {}).get("shares", 0) for s in all_symbols}
        avg_costs = {s: pos_map.get(s, {}).get("avg_cost", 0.0) for s in all_symbols}

        pend_rows = conn.execute(
            "SELECT * FROM paper_orders WHERE account_id = ? AND signal_date = ? AND status = 'PENDING'",
            (acct_id, sig_date),
        ).fetchall()
        if not pend_rows:
            continue

        target_weights: dict[str, float] = json.loads(str(pend_rows[0]["target_weights_json"] or "{}"))
        fee_rate = float(acct["fee_rate_one_way"])
        min_comm = float(acct["min_commission_yuan"])
        cash = float(acct["cash"])
        total_fees = float(acct["total_fees"])
        reb_cnt = int(acct["rebalance_count"])

        def _is_tradeable(sym: str) -> bool:
            if sym not in open_raw.columns or dt not in open_raw.index:
                return False
            op = open_raw.at[dt, sym]
            vol = volume.at[dt, sym] if (sym in volume.columns and dt in volume.index) else 0.0
            return bool(pd.notna(op) and float(op) > 0.0 and pd.notna(vol) and float(vol) > 0.0)

        tradeable = {s: _is_tradeable(s) for s in all_symbols}

        # Compute open equity at today's real open_raw
        open_equity = cash
        for s in all_symbols:
            sh = holdings[s]
            if sh <= 0:
                continue
            px = float(open_raw.at[dt, s]) if tradeable[s] else float(close_raw_mtm.at[dt, s])
            open_equity += sh * px

        desired_shares: dict[str, int] = {}
        for s in all_symbols:
            if not tradeable[s]:
                desired_shares[s] = holdings[s]
                continue
            w = float(target_weights.get(s, 0.0))
            if w <= 1e-12:
                desired_shares[s] = 0
            else:
                desired_shares[s] = calc_lot_shares(
                    open_equity * w,
                    float(open_raw.at[dt, s]),
                    fee_rate=fee_rate,
                    lot_size=100,
                    min_commission_yuan=min_comm,
                )

        # Map existing pending orders by (symbol, side) for in-place update
        pend_by_key = {(str(r["symbol"]), str(r["side"])): int(r["order_id"]) for r in pend_rows}
        touched_order_ids: set[int] = set()
        batch_traded = False
        batch_fees = 0.0
        batch_fills = 0

        with conn:
            # 1) SELLS first
            for s in all_symbols:
                delta = desired_shares[s] - holdings[s]
                if delta < 0 and tradeable[s]:
                    sell_sh = -delta
                    px = float(open_raw.at[dt, s])
                    gross = sell_sh * px
                    fee = max(gross * fee_rate, min_comm)
                    cash += gross - fee
                    total_fees += fee
                    batch_fees += fee
                    holdings[s] -= sell_sh
                    if holdings[s] == 0:
                        avg_costs[s] = 0.0
                    batch_traded = True
                    batch_fills += 1
                    oid = pend_by_key.get((s, "SELL"))
                    if oid is not None:
                        touched_order_ids.add(oid)
                        conn.execute(
                            """
                            UPDATE paper_orders
                               SET exec_date = ?, filled_shares = ?, filled_open_raw = ?,
                                   gross_amt = ?, fee_amt = ?, status = 'FILLED', filled_at = ?
                             WHERE order_id = ?
                            """,
                            (today_bj, sell_sh, px, round(gross, 4), round(fee, 4), ts, oid),
                        )
                    else:
                        conn.execute(
                            """
                            INSERT INTO paper_orders (
                                account_id, signal_date, exec_date, symbol, side,
                                est_shares, filled_shares, ref_close_raw, filled_open_raw,
                                gross_amt, fee_amt, target_weights_json, status, note, created_at, filled_at
                            ) VALUES (?, ?, ?, ?, 'SELL', ?, ?, ?, ?, ?, ?, ?, 'FILLED', 'open_recalc', ?, ?)
                            """,
                            (
                                acct_id, sig_date, today_bj, s, sell_sh, sell_sh, px, px,
                                round(gross, 4), round(fee, 4), json.dumps(target_weights), ts, ts,
                            ),
                        )

            # 2) BUYS second (largest target weight first)
            buy_cands = [
                (s, desired_shares[s] - holdings[s])
                for s in all_symbols
                if desired_shares[s] > holdings[s] and tradeable[s]
            ]
            buy_cands.sort(key=lambda x: (-float(target_weights.get(x[0], 0.0)), x[0]))
            for s, want_sh in buy_cands:
                px = float(open_raw.at[dt, s])
                max_aff = calc_lot_shares(
                    cash, px, fee_rate=fee_rate, lot_size=100, min_commission_yuan=min_comm
                )
                buy_sh = min(want_sh, max_aff)
                if buy_sh <= 0:
                    continue
                gross = buy_sh * px
                fee = max(gross * fee_rate, min_comm)
                old_sh = holdings[s]
                old_cost = avg_costs[s]
                new_sh = old_sh + buy_sh
                avg_costs[s] = ((old_sh * old_cost) + gross + fee) / new_sh
                holdings[s] = new_sh
                cash -= gross + fee
                total_fees += fee
                batch_fees += fee
                batch_traded = True
                batch_fills += 1
                oid = pend_by_key.get((s, "BUY"))
                if oid is not None:
                    touched_order_ids.add(oid)
                    conn.execute(
                        """
                        UPDATE paper_orders
                           SET exec_date = ?, filled_shares = ?, filled_open_raw = ?,
                               gross_amt = ?, fee_amt = ?, status = 'FILLED', filled_at = ?
                         WHERE order_id = ?
                        """,
                        (today_bj, buy_sh, px, round(gross, 4), round(fee, 4), ts, oid),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO paper_orders (
                            account_id, signal_date, exec_date, symbol, side,
                            est_shares, filled_shares, ref_close_raw, filled_open_raw,
                            gross_amt, fee_amt, target_weights_json, status, note, created_at, filled_at
                        ) VALUES (?, ?, ?, ?, 'BUY', ?, ?, ?, ?, ?, ?, ?, 'FILLED', 'open_recalc', ?, ?)
                        """,
                        (
                            acct_id, sig_date, today_bj, s, buy_sh, buy_sh, px, px,
                            round(gross, 4), round(fee, 4), json.dumps(target_weights), ts, ts,
                        ),
                    )

            # Mark any remaining untouched PENDING orders in this batch as SKIPPED (e.g. suspended or unaffordable at open)
            for r in pend_rows:
                oid = int(r["order_id"])
                if oid not in touched_order_ids:
                    conn.execute(
                        """
                        UPDATE paper_orders
                           SET exec_date = ?, status = 'SKIPPED', note = 'suspended_or_zero_lot_at_open', filled_at = ?
                         WHERE order_id = ?
                        """,
                        (today_bj, ts, oid),
                    )

            # Persist updated positions & account state
            for s in all_symbols:
                if holdings[s] > 0:
                    conn.execute(
                        """
                        INSERT INTO paper_positions (account_id, symbol, shares, avg_cost, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(account_id, symbol) DO UPDATE SET
                            shares = excluded.shares, avg_cost = excluded.avg_cost, updated_at = excluded.updated_at
                        """,
                        (acct_id, s, int(holdings[s]), round(avg_costs[s], 6), ts),
                    )
                else:
                    conn.execute(
                        "DELETE FROM paper_positions WHERE account_id = ? AND symbol = ?",
                        (acct_id, s),
                    )

            if batch_traded:
                reb_cnt += 1
            conn.execute(
                """
                UPDATE paper_accounts
                   SET cash = ?, total_fees = ?, rebalance_count = ?, updated_at = ?
                 WHERE account_id = ?
                """,
                (round(cash, 4), round(total_fees, 4), reb_cnt, ts, acct_id),
            )

        filled_summaries.append(
            {
                "account_id": acct_id,
                "signal_date": sig_date,
                "exec_date": today_bj,
                "fills": batch_fills,
                "fees": round(batch_fees, 2),
                "cash_after": round(cash, 2),
            }
        )
    return filled_summaries


# ---------------------------------------------------------------------------
# 4. End-of-Day NAV Update & Post-Close Signal Generation
# ---------------------------------------------------------------------------

def update_daily_nav(
    conn: sqlite3.Connection,
    *,
    account_id: str,
    today_bj: str,
    panels: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Compute and upsert today's end-of-day NAV, cumulative return, and drawdown."""
    dt = pd.Timestamp(today_bj)
    close_raw_mtm = panels["close_raw_mtm"]
    acct = get_account(conn, account_id)
    pos_map = get_positions(conn, account_id)

    cash = float(acct["cash"])
    init_cap = float(acct["initial_capital"])
    mv = 0.0
    holdings_brief: dict[str, int] = {}
    for sym, info in pos_map.items():
        sh = int(info["shares"])
        if sh > 0:
            px = float(close_raw_mtm.at[dt, sym]) if (sym in close_raw_mtm.columns and dt in close_raw_mtm.index) else float(info["avg_cost"])
            mv += sh * px
            holdings_brief[sym] = sh

    total_asset = cash + mv
    cum_ret_pct = ((total_asset / init_cap) - 1.0) * 100.0 if init_cap > 0 else 0.0

    # Peak asset across history (including initial capital)
    peak_row = conn.execute(
        "SELECT MAX(total_asset) AS pk FROM paper_daily_nav WHERE account_id = ? AND trade_date < ?",
        (account_id, today_bj),
    ).fetchone()
    prev_peak = float(peak_row["pk"]) if (peak_row and peak_row["pk"] is not None) else init_cap
    peak = max(prev_peak, init_cap, total_asset)
    dd_pct = ((total_asset / peak) - 1.0) * 100.0 if peak > 0 else 0.0

    with conn:
        conn.execute(
            """
            INSERT INTO paper_daily_nav (
                account_id, trade_date, cash, market_value, total_asset,
                cum_return_pct, drawdown_pct, holdings_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(account_id, trade_date) DO UPDATE SET
                cash           = excluded.cash,
                market_value   = excluded.market_value,
                total_asset    = excluded.total_asset,
                cum_return_pct = excluded.cum_return_pct,
                drawdown_pct   = excluded.drawdown_pct,
                holdings_json  = excluded.holdings_json
            """,
            (
                account_id,
                today_bj,
                round(cash, 2),
                round(mv, 2),
                round(total_asset, 2),
                round(cum_ret_pct, 2),
                round(dd_pct, 2),
                json.dumps(holdings_brief, ensure_ascii=False),
            ),
        )
    return {
        "account_id": account_id,
        "total_asset": round(total_asset, 2),
        "cash": round(cash, 2),
        "market_value": round(mv, 2),
        "cum_return_pct": round(cum_ret_pct, 2),
        "drawdown_pct": round(dd_pct, 2),
        "holdings": holdings_brief,
    }


def evaluate_post_close_signal_for_account(
    conn: sqlite3.Connection,
    *,
    account_id: str,
    today_bj: str,
    panels: dict[str, pd.DataFrame],
    risk_symbols: list[str] = DEFAULT_RISK_SYMBOLS,
    safe_symbol: str = DEFAULT_SAFE_SYMBOL,
    mom_window: int = 20,
    ma_window: int = 20,
    vol_window: int = 60,
    annual_days: int = 250,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Evaluate whether `account_id` should generate T+1 pending rebalance orders on `today_bj`:
      - Idempotency: skips if orders for (account_id, today_bj) already exist.
      - Schedule:
        * Cold-start initial entry (0 positions & 0 historical orders) triggers immediately.
        * Otherwise: `method_c_monthly` triggers ONLY on last trading day of month;
          `combo_ab_weekly` triggers ONLY on last trading day of week.
      - 10% drift buffer: skips silently if held symbol set == target symbol set and max drift < threshold.
      - Zero-share filter: omits 0-share orders (e.g. 511360 when < 1 lot) and reports uninvested safe cash.
    """
    acct = get_account(conn, account_id)
    if not dry_run and has_orders_for_signal_date(conn, account_id, today_bj):
        return {"account_id": account_id, "action": "SKIP_IDEMPOTENT"}

    pos_map = get_positions(conn, account_id)
    is_cold_start = (len(pos_map) == 0) and (not has_any_historical_orders(conn, account_id))

    if not is_cold_start:
        if account_id == "method_c_monthly" and not is_last_trading_day_of_month(conn, today_bj):
            return {"account_id": account_id, "action": "SKIP_NOT_SCHEDULED"}
        if account_id == "combo_ab_weekly" and not is_last_trading_day_of_week(conn, today_bj):
            return {"account_id": account_id, "action": "SKIP_NOT_SCHEDULED"}

    # Strictly causal close_hfq truncated at date <= today_bj
    dt = pd.Timestamp(today_bj)
    close_hfq_upto_t = panels["close_hfq"].loc[panels["close_hfq"].index <= dt]
    close_raw_mtm = panels["close_raw_mtm"]

    if account_id == "method_c_monthly":
        target_weights = weights_method_c_low_vol_parity(
            close_hfq_upto_t, risk_symbols, safe_symbol, vol_window=vol_window
        )
    else:
        target_weights = weights_combo_ab_momentum_ma_defense(
            close_hfq_upto_t,
            risk_symbols,
            safe_symbol,
            top_k=2,
            mom_window=mom_window,
            ma_window=ma_window,
            annual_days=annual_days,
        )

    all_symbols = risk_symbols + [safe_symbol]
    holdings = {s: pos_map.get(s, {}).get("shares", 0) for s in all_symbols}
    cash = float(acct["cash"])
    ref_px = {
        s: float(close_raw_mtm.at[dt, s]) if (s in close_raw_mtm.columns and dt in close_raw_mtm.index and pd.notna(close_raw_mtm.at[dt, s])) else 0.0
        for s in all_symbols
    }
    total_asset = cash + sum(holdings[s] * ref_px[s] for s in all_symbols)

    # 10% weight drift buffer check (never skips cold-start)
    drift_thr = float(acct["drift_threshold"])
    if not is_cold_start and drift_thr > 0.0 and total_asset > 0.0:
        held_syms = {s for s, sh in holdings.items() if sh > 0}
        tgt_syms = {s for s, w in target_weights.items() if float(w) > 1e-12}
        if held_syms and held_syms == tgt_syms:
            max_drift = max(
                abs((holdings[s] * ref_px[s]) / total_asset - float(target_weights[s]))
                for s in tgt_syms
            )
            if max_drift < drift_thr:
                return {
                    "account_id": account_id,
                    "action": "SKIP_DRIFT_BUFFER",
                    "max_drift": round(max_drift, 4),
                    "target_weights": target_weights,
                }

    # Estimate T+1 orders at ref_close_raw (strictly filtering out 0-share orders!)
    fee_rate = float(acct["fee_rate_one_way"])
    min_comm = float(acct["min_commission_yuan"])
    desired_est: dict[str, int] = {}
    uninvested_safe_cash = 0.0
    for s in all_symbols:
        w = float(target_weights.get(s, 0.0))
        if w <= 1e-12 or ref_px[s] <= 0.0:
            desired_est[s] = 0
        else:
            est_sh = calc_lot_shares(
                total_asset * w, ref_px[s], fee_rate=fee_rate, lot_size=100, min_commission_yuan=min_comm
            )
            desired_est[s] = est_sh
            if s == safe_symbol and est_sh == 0:
                uninvested_safe_cash += total_asset * w

    sell_orders: list[dict[str, Any]] = []
    buy_orders: list[dict[str, Any]] = []
    for s in all_symbols:
        delta = desired_est[s] - holdings[s]
        if delta < 0:
            sell_orders.append({"symbol": s, "side": "SELL", "est_shares": -delta, "ref_close_raw": ref_px[s]})
        elif delta > 0:
            buy_orders.append({"symbol": s, "side": "BUY", "est_shares": delta, "ref_close_raw": ref_px[s]})

    all_orders = sell_orders + buy_orders
    if not all_orders:
        return {
            "account_id": account_id,
            "action": "SKIP_NO_EFFECTIVE_ORDERS",
            "target_weights": target_weights,
            "uninvested_safe_cash": round(uninvested_safe_cash, 2),
        }

    # Persist PENDING orders (strictly non-zero est_shares)
    if not dry_run:
        ts = now_bj_str()
        tw_json = json.dumps(target_weights, ensure_ascii=False)
        with conn:
            for o in all_orders:
                conn.execute(
                    """
                    INSERT INTO paper_orders (
                        account_id, signal_date, symbol, side, est_shares,
                        ref_close_raw, target_weights_json, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                    """,
                    (
                        account_id,
                        today_bj,
                        o["symbol"],
                        o["side"],
                        int(o["est_shares"]),
                        float(o["ref_close_raw"]),
                        tw_json,
                        ts,
                    ),
                )

    title, body = format_rebalance_card(
        account_name=str(acct["display_name"]),
        signal_date=today_bj,
        sell_orders=sell_orders,
        buy_orders=buy_orders,
        uninvested_safe_cash=uninvested_safe_cash,
        total_asset=total_asset,
    )
    return {
        "account_id": account_id,
        "action": "SIGNAL_CREATED",
        "is_cold_start": is_cold_start,
        "target_weights": target_weights,
        "sell_orders": sell_orders,
        "buy_orders": buy_orders,
        "uninvested_safe_cash": round(uninvested_safe_cash, 2),
        "title": title,
        "body": body,
    }


def build_weekly_report_payload(
    conn: sqlite3.Connection,
    *,
    report_date: str,
    panels: dict[str, pd.DataFrame],
) -> tuple[str, str]:
    """Assemble weekly summary comparing Account 1 (Method C) and Account 2 (Combo AB)."""
    dt = pd.Timestamp(report_date)
    week_start = (datetime.strptime(report_date, "%Y-%m-%d") - timedelta(days=dt.weekday())).strftime("%Y-%m-%d")
    summaries: list[dict[str, Any]] = []

    for spec in PAPER_ACCOUNTS_SPEC:
        aid = spec["account_id"]
        acct = get_account(conn, aid)
        pos_map = get_positions(conn, aid)
        nav_row = conn.execute(
            "SELECT * FROM paper_daily_nav WHERE account_id = ? ORDER BY trade_date DESC LIMIT 1",
            (aid,),
        ).fetchone()
        max_dd_row = conn.execute(
            "SELECT MIN(drawdown_pct) AS mdd FROM paper_daily_nav WHERE account_id = ?",
            (aid,),
        ).fetchone()
        reb_wk_row = conn.execute(
            """
            SELECT 1 FROM paper_orders
             WHERE account_id = ?
               AND (signal_date >= ? OR exec_date >= ?)
             LIMIT 1
            """,
            (aid, week_start, week_start),
        ).fetchone()

        total_asset = float(nav_row["total_asset"]) if nav_row else float(acct["cash"])
        cum_ret = float(nav_row["cum_return_pct"]) if nav_row else 0.0
        max_dd = float(max_dd_row["mdd"]) if (max_dd_row and max_dd_row["mdd"] is not None) else 0.0
        pos_desc = [
            f"{ETF_NAME_MAP.get(sym, sym)} {info['shares']}份"
            for sym, info in sorted(pos_map.items())
            if info["shares"] > 0
        ]
        summaries.append(
            {
                "account_id": aid,
                "display_name": str(acct["display_name"]),
                "total_asset": total_asset,
                "cash": float(acct["cash"]),
                "cum_return_pct": cum_ret,
                "max_dd_pct": max_dd,
                "positions_desc": pos_desc,
                "rebalanced_this_week": reb_wk_row is not None,
                "rebalance_count": int(acct["rebalance_count"]),
                "total_fees": float(acct["total_fees"]),
            }
        )

    return format_weekly_paper_report(report_date=report_date, account_summaries=summaries)


# ---------------------------------------------------------------------------
# 5. End-to-End Daily Paper Runner
# ---------------------------------------------------------------------------

def run_daily_paper_cycle(
    *,
    today_bj: str | None = None,
    db_path: str | Path = DEFAULT_PAPER_DB_PATH,
    risk_symbols: list[str] = DEFAULT_RISK_SYMBOLS,
    safe_symbol: str = DEFAULT_SAFE_SYMBOL,
    sync_remote: bool = True,
    send_push: bool = True,
) -> dict[str, Any]:
    """
    Execute one complete post-close paper trading cycle for `today_bj`:
      1. Calendar check (skip non-trading days).
      2. Incremental bar sync + strict 5-ETF completeness check for `today_bj`.
      3. Settle prior PENDING batches at today's real `open_raw`.
      4. Update daily NAV & drawdown for both accounts.
      5. Generate post-close signals + send deduplicated Rebalance Cards.
      6. On last trading day of week, send deduplicated Weekly Paper Report.
    """
    init_paper_db(db_path)
    eff_today = today_bj or datetime.now(BJ_TZ).strftime("%Y-%m-%d")
    all_symbols = list(risk_symbols) + [safe_symbol]

    conn = get_paper_connection(db_path)
    try:
        if sync_remote:
            sync_trade_calendar_for_year(conn, eff_today)

        if not is_trading_day(conn, eff_today):
            logger.info("%s is NOT an A-share trading day; exiting cleanly.", eff_today)
            return {"status": "NON_TRADING_DAY", "date": eff_today}

        sync_sources: dict[str, str] = {}
        if sync_remote:
            sync_sources = sync_paper_market_bars(conn, all_symbols, today_bj=eff_today)

        complete, missing_syms = check_all_symbols_have_today_bar(conn, all_symbols, eff_today)
        if not complete:
            logger.warning(
                "Post-close data incomplete for %s (missing: %s); skipping fills & signals safely.",
                eff_today,
                missing_syms,
            )
            return {
                "status": "DATA_INCOMPLETE",
                "date": eff_today,
                "missing_symbols": missing_syms,
                "sync_sources": sync_sources,
            }

        panels = load_paper_panels(conn, all_symbols, up_to_date=eff_today)

        # Step A: Execute yesterday's pending rebalance batches at today's real open_raw
        fills = execute_pending_batches_at_open(
            conn, today_bj=eff_today, panels=panels, all_symbols=all_symbols
        )

        # Step B: Update daily NAV at today's close_raw
        navs = [
            update_daily_nav(conn, account_id=spec["account_id"], today_bj=eff_today, panels=panels)
            for spec in PAPER_ACCOUNTS_SPEC
        ]

        # Step C: Evaluate post-close signals for both accounts
        signals: list[dict[str, Any]] = []
        pushes_sent = 0
        for spec in PAPER_ACCOUNTS_SPEC:
            sig = evaluate_post_close_signal_for_account(
                conn,
                account_id=spec["account_id"],
                today_bj=eff_today,
                panels=panels,
                risk_symbols=risk_symbols,
                safe_symbol=safe_symbol,
                dry_run=False,
            )
            signals.append(sig)
            if sig["action"] == "SIGNAL_CREATED" and send_push:
                ok = send_dedup_notification(
                    conn,
                    event_date=eff_today,
                    event_type="REBALANCE",
                    account_id=spec["account_id"],
                    title=sig["title"],
                    body=sig["body"],
                    dry_run=False,
                )
                if ok:
                    pushes_sent += 1

        # Step D: On last trading day of the week (holiday-aware!), send Weekly Paper Report
        weekly_sent = False
        if is_last_trading_day_of_week(conn, eff_today) and send_push:
            w_title, w_body = build_weekly_report_payload(conn, report_date=eff_today, panels=panels)
            weekly_sent = send_dedup_notification(
                conn,
                event_date=eff_today,
                event_type="WEEKLY_REPORT",
                account_id="ALL",
                title=w_title,
                body=w_body,
                dry_run=False,
            )
            if weekly_sent:
                pushes_sent += 1

        return {
            "status": "OK",
            "date": eff_today,
            "sync_sources": sync_sources,
            "fills": fills,
            "navs": navs,
            "signals": signals,
            "weekly_report_sent": weekly_sent,
            "pushes_sent": pushes_sent,
        }
    finally:
        conn.close()
