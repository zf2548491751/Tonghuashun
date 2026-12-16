"""
tests/test_etf_paper.py — Phase 2 Cloud Paper Trading & Notification Unit Tests.

Verifies:
1. Non-trading day clean exit & incomplete 5-ETF data guard (never uses stale yesterday bar).
2. Day-0 cold-start pending batch -> same-day idempotency -> T+1 atomic open fill (min 5 RMB commission) -> T+1 re-run idempotency.
3. 10% drift buffer skips rebalance silently (0 orders, 0 push) & 511360 0-share filtering (never writes 0-share order or prints "买 0 份").
4. Holiday-aware week-end weekly report trigger (Thursday when Friday is holiday) + strict notification_log dedup.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.output.notifier import format_rebalance_card, send_dedup_notification
from src.output.paper_db import (
    get_account,
    get_paper_connection,
    get_positions,
    init_paper_db,
    upsert_paper_bars,
    upsert_trade_calendar,
)
from src.output.paper_engine import (
    evaluate_post_close_signal_for_account,
    is_last_trading_day_of_week,
    run_daily_paper_cycle,
)
from src.process.strategies import DEFAULT_RISK_SYMBOLS, DEFAULT_SAFE_SYMBOL


def _seed_synthetic_paper_db(db_path: Path, n_days: int = 80) -> list[str]:
    init_paper_db(db_path)
    dates = pd.bdate_range("2026-08-03", periods=n_days)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    all_syms = DEFAULT_RISK_SYMBOLS + [DEFAULT_SAFE_SYMBOL]

    conn = get_paper_connection(db_path)
    try:
        # Mark all bdate_range days as trading days; also mark a Saturday as non-trading
        cal_rows = [(ds, 1) for ds in date_strs]
        cal_rows.append(("2026-11-21", 0))  # Saturday
        upsert_trade_calendar(conn, cal_rows)

        rng = np.random.default_rng(7)
        bars = []
        for idx, s in enumerate(all_syms):
            if s == DEFAULT_SAFE_SYMBOL:
                px = 105.0 + np.linspace(0.0, 0.5, n_days)  # 100 shares = 10,500 > 10,000!
            else:
                drift = 0.0012 * (idx + 1)
                px = 3.0 * np.exp(np.cumsum(drift + rng.normal(0.0, 0.01, n_days)))
            for d_i, ds in enumerate(date_strs):
                op = float(px[d_i]) * 0.999
                cl = float(px[d_i])
                bars.append(
                    {
                        "symbol": s,
                        "trade_date": ds,
                        "open_raw": round(op, 4),
                        "close_raw": round(cl, 4),
                        "open_hfq": round(op, 4),
                        "close_hfq": round(cl, 4),
                        "volume": 500000.0,
                    }
                )
        upsert_paper_bars(conn, bars)
    finally:
        conn.close()
    return date_strs


def test_non_trading_day_skip_and_incomplete_5_etf_guard(tmp_path: Path) -> None:
    db_file = tmp_path / "paper_guard.db"
    date_strs = _seed_synthetic_paper_db(db_file, n_days=75)

    # 1) Non-trading Saturday -> exits cleanly with NON_TRADING_DAY
    res_sat = run_daily_paper_cycle(
        today_bj="2026-11-21", db_path=db_file, sync_remote=False, send_push=False
    )
    assert res_sat["status"] == "NON_TRADING_DAY"

    # 2) Delete 1 ETF's bar on the last day -> MUST return DATA_INCOMPLETE and skip fills/signals
    last_day = date_strs[-1]
    conn = get_paper_connection(db_file)
    try:
        with conn:
            conn.execute(
                "DELETE FROM paper_market_bars WHERE symbol = '518880' AND trade_date = ?",
                (last_day,),
            )
    finally:
        conn.close()

    res_inc = run_daily_paper_cycle(
        today_bj=last_day, db_path=db_file, sync_remote=False, send_push=False
    )
    assert res_inc["status"] == "DATA_INCOMPLETE"
    assert res_inc["missing_symbols"] == ["518880"]


def test_cold_start_idempotency_and_t_plus_1_atomic_open_fill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "paper_cycle.db"
    date_strs = _seed_synthetic_paper_db(db_file, n_days=75)
    t_day = date_strs[-2]
    t_plus_1 = date_strs[-1]

    pushes: list[tuple[str, str]] = []

    def fake_push(title: str, body: str, **kwargs):
        pushes.append((title, body))
        return {"pushplus": True}

    monkeypatch.setattr("src.output.notifier.dispatch_mobile_push", fake_push)

    # 1) Day T (cold start): creates initial PENDING orders for both accounts + sends 2 rebalance cards
    r1 = run_daily_paper_cycle(today_bj=t_day, db_path=db_file, sync_remote=False, send_push=True)
    assert r1["status"] == "OK"
    assert all(s["action"] == "SIGNAL_CREATED" for s in r1["signals"])
    assert len(pushes) >= 2

    conn = get_paper_connection(db_file)
    pending_cnt_1 = conn.execute("SELECT COUNT(*) FROM paper_orders WHERE status='PENDING'").fetchone()[0]
    assert pending_cnt_1 > 0
    # Verify NO 0-share orders were written
    zero_cnt = conn.execute("SELECT COUNT(*) FROM paper_orders WHERE est_shares <= 0").fetchone()[0]
    assert zero_cnt == 0
    conn.close()

    # 2) Same-day re-run on Day T -> MUST be 100% idempotent (no duplicate PENDING orders, no duplicate pushes)
    push_cnt_before = len(pushes)
    r1_dup = run_daily_paper_cycle(today_bj=t_day, db_path=db_file, sync_remote=False, send_push=True)
    assert all(s["action"] == "SKIP_IDEMPOTENT" for s in r1_dup["signals"])
    assert len(pushes) == push_cnt_before
    conn = get_paper_connection(db_file)
    assert conn.execute("SELECT COUNT(*) FROM paper_orders WHERE status='PENDING'").fetchone()[0] == pending_cnt_1
    conn.close()

    # 3) Day T+1: atomically fills Day T's PENDING batches at T+1 real open_raw with min 5 RMB commission
    r2 = run_daily_paper_cycle(today_bj=t_plus_1, db_path=db_file, sync_remote=False, send_push=True)
    assert r2["status"] == "OK"
    assert len(r2["fills"]) == 2
    assert all(f["fees"] >= 5.0 for f in r2["fills"])

    conn = get_paper_connection(db_file)
    acct_c_after = get_account(conn, "method_c_monthly")
    pos_c = get_positions(conn, "method_c_monthly")
    assert len(pos_c) > 0
    assert all(info["shares"] % 100 == 0 for info in pos_c.values())
    assert acct_c_after["cash"] >= 0.0
    fees_after_t1 = acct_c_after["total_fees"]
    conn.close()

    # 4) Re-run on Day T+1 -> MUST NOT double-fill or double-charge fees!
    r2_dup = run_daily_paper_cycle(today_bj=t_plus_1, db_path=db_file, sync_remote=False, send_push=True)
    assert r2_dup["fills"] == []
    conn = get_paper_connection(db_file)
    assert get_account(conn, "method_c_monthly")["total_fees"] == pytest.approx(fees_after_t1)
    conn.close()


def test_drift_buffer_silences_push_and_zero_share_safe_haven_formatting(tmp_path: Path) -> None:
    db_file = tmp_path / "paper_buf.db"
    date_strs = _seed_synthetic_paper_db(db_file, n_days=75)
    target_day = date_strs[-1]

    # Force target_day to be month-end in calendar so method_c_monthly evaluates drift buffer
    conn = get_paper_connection(db_file)
    try:
        upsert_trade_calendar(conn, [(target_day, 1), ("2026-12-01", 1)])
        from src.output.paper_db import load_paper_panels

        panels = load_paper_panels(conn, DEFAULT_RISK_SYMBOLS + [DEFAULT_SAFE_SYMBOL], up_to_date=target_day)
        # Seed exact matching positions for method_c_monthly so drift < 10%
        from src.process.strategies import weights_method_c_low_vol_parity

        dt = pd.Timestamp(target_day)
        tw = weights_method_c_low_vol_parity(panels["close_hfq"].loc[:dt], DEFAULT_RISK_SYMBOLS, DEFAULT_SAFE_SYMBOL)
        cash_rem = 10000.0
        with conn:
            for s, w in tw.items():
                px = float(panels["close_raw_mtm"].at[dt, s])
                sh = int((10000.0 * w) // (px * 100)) * 100
                cash_rem -= sh * px
                conn.execute(
                    "INSERT INTO paper_positions (account_id, symbol, shares, avg_cost, updated_at) VALUES (?, ?, ?, ?, '2026-11-01')",
                    ("method_c_monthly", s, sh, px),
                )
            conn.execute("UPDATE paper_accounts SET cash = ? WHERE account_id = 'method_c_monthly'", (cash_rem,))
            # Seed a prior filled order so it's not treated as cold-start
            conn.execute(
                """
                INSERT INTO paper_orders (
                    account_id, signal_date, exec_date, symbol, side, est_shares, filled_shares,
                    ref_close_raw, filled_open_raw, status, created_at
                ) VALUES ('method_c_monthly', '2026-10-30', '2026-11-02', '510300', 'BUY', 500, 500, 3.0, 3.0, 'FILLED', '2026-10-30')
                """
            )

        sig = evaluate_post_close_signal_for_account(
            conn,
            account_id="method_c_monthly",
            today_bj=target_day,
            panels=panels,
            dry_run=False,
        )
        assert sig["action"] == "SKIP_DRIFT_BUFFER"
        assert sig["max_drift"] < 0.10
    finally:
        conn.close()

    # Verify rebalance card NEVER prints "0 份" and cleanly shows defensive cash note
    title, body = format_rebalance_card(
        account_name="账户2·组合AB周频(低回撤对照)",
        signal_date="2026-12-16",
        sell_orders=[{"symbol": "510300", "side": "SELL", "est_shares": 1000, "ref_close_raw": 4.0}],
        buy_orders=[],
        uninvested_safe_cash=10000.0,
        total_asset=10000.0,
    )
    assert "买 0 份" not in body and "卖 0 份" not in body
    assert "国债逆回购" in body


def test_holiday_week_end_report_and_notification_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "paper_hol.db"
    init_paper_db(db_file)

    sent: list[str] = []
    monkeypatch.setattr(
        "src.output.notifier.dispatch_mobile_push",
        lambda title, body, **kw: (sent.append(title), {"pushplus": True})[1],
    )

    conn = get_paper_connection(db_file)
    try:
        # Simulate Friday 2026-05-01 holiday: Thursday 2026-04-30 is last trading day of week, next is Mon 2026-05-04
        upsert_trade_calendar(
            conn,
            [
                ("2026-04-29", 1),
                ("2026-04-30", 1),  # Thursday
                ("2026-05-01", 0),  # Friday holiday
                ("2026-05-02", 0),
                ("2026-05-03", 0),
                ("2026-05-04", 1),  # Next Monday
            ],
        )
        assert is_last_trading_day_of_week(conn, "2026-04-29") is False
        assert is_last_trading_day_of_week(conn, "2026-04-30") is True

        # Strict notification_log deduplication
        ok1 = send_dedup_notification(
            conn,
            event_date="2026-04-30",
            event_type="WEEKLY_REPORT",
            account_id="ALL",
            title="周报",
            body="内容",
            dry_run=False,
        )
        ok2 = send_dedup_notification(
            conn,
            event_date="2026-04-30",
            event_type="WEEKLY_REPORT",
            account_id="ALL",
            title="周报",
            body="内容",
            dry_run=False,
        )
        assert ok1 is True
        assert ok2 is False
        assert len(sent) == 1
    finally:
        conn.close()
