"""
tests/test_etf_backtest.py — Core Unit Tests for A-Share ETF 2-Year Offline Backtest Sandbox.

Covers the 4 mandatory assertions in ETF_QUANT_SPEC.md Section 6:
1. Zero Look-Ahead Bias: tampering with T+1 and future close prices MUST NOT alter T's target weights;
   execution price MUST strictly equal T+1 open_raw.
2. 100-Share Integer Lot Rounding: 10,000 RMB & 3.33 RMB price -> shares multiple of 100 & cash >= 0.
3. Transaction Fee Accounting: single buy & sell deduct exact 0.05% one-way (0.1% round-trip) from cash
   and record cumulative fees.
4. Defensive Safe-Haven Switch: synthetic downtrend where all 4 risk ETFs break below MA20 ->
   Method B and Combo AB allocate 100% target weight to `511360`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.process.backtest_engine import calc_lot_shares, run_backtest
from src.process.strategies import (
    DEFAULT_RISK_SYMBOLS,
    DEFAULT_SAFE_SYMBOL,
    blend_weights,
    generate_strategy_signal_schedule,
    weights_combo_ab_momentum_ma_defense,
    weights_method_b_ma20_defense,
)


def _make_synthetic_panels(n_days: int = 90) -> tuple[dict[str, pd.DataFrame], pd.DatetimeIndex]:
    dates = pd.bdate_range("2024-08-01", periods=n_days)
    syms = DEFAULT_RISK_SYMBOLS + [DEFAULT_SAFE_SYMBOL]
    rng = np.random.default_rng(42)

    close_hfq_data = {}
    open_raw_data = {}
    close_raw_data = {}
    vol_data = {}
    for idx, s in enumerate(syms):
        if s == DEFAULT_SAFE_SYMBOL:
            c = 100.0 + np.linspace(0.0, 0.8, n_days)
        else:
            drift = 0.0008 * (idx + 1)
            c = 3.0 * np.exp(np.cumsum(drift + rng.normal(0.0, 0.012, n_days)))
        close_hfq_data[s] = c
        open_raw_data[s] = c * 0.998
        close_raw_data[s] = c
        vol_data[s] = np.full(n_days, 1_000_000.0)

    panels = {
        "open_raw": pd.DataFrame(open_raw_data, index=dates),
        "close_raw": pd.DataFrame(close_raw_data, index=dates),
        "close_raw_mtm": pd.DataFrame(close_raw_data, index=dates),
        "open_hfq": pd.DataFrame(open_raw_data, index=dates),
        "close_hfq": pd.DataFrame(close_hfq_data, index=dates),
        "volume": pd.DataFrame(vol_data, index=dates),
    }
    return panels, dates


def test_zero_lookahead_and_t_plus_1_open_execution() -> None:
    panels, dates = _make_synthetic_panels(90)
    eval_dates = dates[65:]  # 25 trading days after 65-day warmup

    for strat in ("方法A_20日动量轮动", "方法B_20日均线防守", "方法C_60日低波平价", "组合AB_动量+均线避险"):
        sched_orig = generate_strategy_signal_schedule(strat, panels["close_hfq"], eval_dates)
        exec_dates = sorted(sched_orig.keys())
        assert len(exec_dates) >= 2
        target_exec = exec_dates[1]  # T+1 execution date for a mid-eval rebalance

        # Tamper wildly with close_hfq ON AND AFTER target_exec (T+1 onward)
        tampered_hfq = panels["close_hfq"].copy()
        tampered_hfq.loc[tampered_hfq.index >= target_exec, :] *= 50.0
        sched_tamp = generate_strategy_signal_schedule(strat, tampered_hfq, eval_dates)

        # Target weights for target_exec (computed from date <= T) MUST be 100% identical!
        assert sched_tamp[target_exec] == pytest.approx(sched_orig[target_exec])

    # Verify execution price strictly equals T+1 open_raw (NOT T close_raw and NOT T+1 close_raw)
    t_plus_1 = eval_dates[0]
    panels["open_raw"].loc[t_plus_1, "510300"] = 4.123
    panels["close_raw"].loc[t_plus_1, "510300"] = 4.567
    panels["close_raw_mtm"].loc[t_plus_1, "510300"] = 4.567

    sched_once = {t_plus_1: {"510300": 1.0}}
    res = run_backtest("基准1_沪深300死拿", sched_once, panels, eval_dates, initial_capital=10000.0)
    assert len(res.trades) == 1
    assert res.trades[0]["date"] == t_plus_1.strftime("%Y-%m-%d")
    assert res.trades[0]["price"] == pytest.approx(4.123)


def test_100_share_integer_lot_rounding_and_nonnegative_cash() -> None:
    shares = calc_lot_shares(target_cash=10000.0, open_raw=3.33, fee_rate=0.0005, lot_size=100)
    assert shares % 100 == 0
    assert shares == 3000  # 3000 * 3.33 * 1.0005 = 9994.995 <= 10000.0; 3100 would exceed 10000

    dates = pd.bdate_range("2025-01-02", periods=2)
    panels = {
        "open_raw": pd.DataFrame({"510300": [3.33, 3.33]}, index=dates),
        "close_raw": pd.DataFrame({"510300": [3.33, 3.33]}, index=dates),
        "close_raw_mtm": pd.DataFrame({"510300": [3.33, 3.33]}, index=dates),
        "open_hfq": pd.DataFrame({"510300": [3.33, 3.33]}, index=dates),
        "close_hfq": pd.DataFrame({"510300": [3.33, 3.33]}, index=dates),
        "volume": pd.DataFrame({"510300": [500000.0, 500000.0]}, index=dates),
    }
    res = run_backtest(
        "lot_test",
        {dates[0]: {"510300": 1.0}},
        panels,
        dates,
        initial_capital=10000.0,
        fee_rate_one_way=0.0005,
        lot_size=100,
    )
    assert res.trades[0]["shares"] == 3000
    assert float(res.cash_series.iloc[0]) >= 0.0
    expected_cash = 10000.0 - 3000 * 3.33 * 1.0005
    assert float(res.cash_series.iloc[0]) == pytest.approx(expected_cash, abs=1e-6)


def test_round_trip_0_1_pct_fee_deduction() -> None:
    dates = pd.bdate_range("2025-01-02", periods=3)
    # Flat price = 2.00 across all 3 days; buy on Day 0, sell all on Day 1
    panels = {
        "open_raw": pd.DataFrame({"510300": [2.00, 2.00, 2.00]}, index=dates),
        "close_raw": pd.DataFrame({"510300": [2.00, 2.00, 2.00]}, index=dates),
        "close_raw_mtm": pd.DataFrame({"510300": [2.00, 2.00, 2.00]}, index=dates),
        "open_hfq": pd.DataFrame({"510300": [2.00, 2.00, 2.00]}, index=dates),
        "close_hfq": pd.DataFrame({"510300": [2.00, 2.00, 2.00]}, index=dates),
        "volume": pd.DataFrame({"510300": [500000.0, 500000.0, 500000.0]}, index=dates),
    }
    schedule = {
        dates[0]: {"510300": 1.0},  # buys 4900 shares (4900 * 2.0 * 1.0005 = 9804.90 <= 10000)
        dates[1]: {},               # sells all 4900 shares at 2.00
    }
    res = run_backtest(
        "fee_test",
        schedule,
        panels,
        dates,
        initial_capital=10000.0,
        fee_rate_one_way=0.0005,
        lot_size=100,
    )
    assert len(res.trades) == 2
    bought_gross = 4900 * 2.00  # 9800.0
    expected_round_trip_fee = bought_gross * 0.001  # 0.05% buy + 0.05% sell = 0.1% = 9.80 RMB
    assert res.total_fees == pytest.approx(expected_round_trip_fee, abs=1e-4)
    assert float(res.nav_series.iloc[-1]) == pytest.approx(10000.0 - expected_round_trip_fee, abs=1e-4)
    assert float(res.cash_series.iloc[-1]) == pytest.approx(10000.0 - expected_round_trip_fee, abs=1e-4)


def test_all_below_ma20_switches_100pct_to_safe_haven_511360() -> None:
    dates = pd.bdate_range("2025-01-02", periods=30)
    # Construct strictly declining series for all 4 risk ETFs so close_hfq < MA20 and momentum < 0
    df_down = pd.DataFrame(
        {
            s: np.linspace(5.0, 3.0, 30) for s in DEFAULT_RISK_SYMBOLS
        },
        index=dates,
    )
    df_down[DEFAULT_SAFE_SYMBOL] = np.linspace(100.0, 100.2, 30)

    w_b = weights_method_b_ma20_defense(df_down, DEFAULT_RISK_SYMBOLS, DEFAULT_SAFE_SYMBOL, ma_window=20)
    w_ab = weights_combo_ab_momentum_ma_defense(
        df_down, DEFAULT_RISK_SYMBOLS, DEFAULT_SAFE_SYMBOL, top_k=2, mom_window=20, ma_window=20
    )

    assert w_b == {DEFAULT_SAFE_SYMBOL: pytest.approx(1.0)}
    assert w_ab == {DEFAULT_SAFE_SYMBOL: pytest.approx(1.0)}


def test_rebalance_drift_buffer_skips_minor_drift_with_zero_trades() -> None:
    dates = pd.bdate_range("2025-01-02", periods=3)
    # Day 0: buy 50%/50% of 510300 & 159915 at 2.00 each (2400 shares each = 4800+4800 = 9600 gross)
    # Day 1: 510300 rises slightly to 2.15 (~51.7% weight, drift < 10%) while target stays 50%/50%
    panels = {
        "open_raw": pd.DataFrame({"510300": [2.00, 2.15, 2.15], "159915": [2.00, 2.00, 2.00]}, index=dates),
        "close_raw": pd.DataFrame({"510300": [2.00, 2.15, 2.15], "159915": [2.00, 2.00, 2.00]}, index=dates),
        "close_raw_mtm": pd.DataFrame({"510300": [2.00, 2.15, 2.15], "159915": [2.00, 2.00, 2.00]}, index=dates),
        "open_hfq": pd.DataFrame({"510300": [2.00, 2.15, 2.15], "159915": [2.00, 2.00, 2.00]}, index=dates),
        "close_hfq": pd.DataFrame({"510300": [2.00, 2.15, 2.15], "159915": [2.00, 2.00, 2.00]}, index=dates),
        "volume": pd.DataFrame({"510300": [500000.0] * 3, "159915": [500000.0] * 3}, index=dates),
    }
    schedule = {
        dates[0]: {"510300": 0.5, "159915": 0.5},
        dates[1]: {"510300": 0.5, "159915": 0.5},
    }
    res_no_buf = run_backtest("no_buf", schedule, panels, dates, initial_capital=10000.0, rebalance_drift_threshold=0.0)
    res_buf = run_backtest("with_buf", schedule, panels, dates, initial_capital=10000.0, rebalance_drift_threshold=0.10)

    # Without buffer, Day 1 rebalances; with 10% buffer, Day 1 is completely skipped!
    assert res_no_buf.rebalance_count == 2
    assert res_buf.rebalance_count == 1
    assert len(res_buf.trades) == 2  # only Day 0 initial buys
    assert res_buf.total_fees < res_no_buf.total_fees


def test_min_commission_5_yuan_per_order_exact_deduction() -> None:
    dates = pd.bdate_range("2025-01-02", periods=3)
    # Small order: buy 50% of 10,000 -> ~5,000 RMB (0.05% would be 2.50 RMB, MUST charge 5.00 RMB min!)
    panels = {
        "open_raw": pd.DataFrame({"510300": [2.00, 2.00, 2.00]}, index=dates),
        "close_raw": pd.DataFrame({"510300": [2.00, 2.00, 2.00]}, index=dates),
        "close_raw_mtm": pd.DataFrame({"510300": [2.00, 2.00, 2.00]}, index=dates),
        "open_hfq": pd.DataFrame({"510300": [2.00, 2.00, 2.00]}, index=dates),
        "close_hfq": pd.DataFrame({"510300": [2.00, 2.00, 2.00]}, index=dates),
        "volume": pd.DataFrame({"510300": [500000.0] * 3}, index=dates),
    }
    schedule = {
        dates[0]: {"510300": 0.5},  # 2400 shares = 4800 RMB gross -> min 5.00 RMB buy fee
        dates[1]: {},               # sell 2400 shares = 4800 RMB gross -> min 5.00 RMB sell fee
    }
    res = run_backtest(
        "min5_test",
        schedule,
        panels,
        dates,
        initial_capital=10000.0,
        fee_rate_one_way=0.0005,
        min_commission_yuan=5.0,
    )
    assert len(res.trades) == 2
    assert res.trades[0]["fee"] == pytest.approx(5.0)
    assert res.trades[1]["fee"] == pytest.approx(5.0)
    assert res.total_fees == pytest.approx(10.0)
    assert float(res.nav_series.iloc[-1]) == pytest.approx(9990.0)


def test_biweekly_monthly_triggers_and_dual_core_weight_blending() -> None:
    panels, dates = _make_synthetic_panels(130)
    eval_dates = dates[65:]  # 65 business days (~13 weeks, ~3 months)

    s_w = generate_strategy_signal_schedule("组合AB_动量+均线避险", panels["close_hfq"], eval_dates)
    s_2w = generate_strategy_signal_schedule("组合AB_双周频", panels["close_hfq"], eval_dates)
    s_m = generate_strategy_signal_schedule("组合AB_月频", panels["close_hfq"], eval_dates)
    s_dc_m = generate_strategy_signal_schedule("双核拼接_月频", panels["close_hfq"], eval_dates)
    s_dc_hyb = generate_strategy_signal_schedule("双核拼接_双周混合", panels["close_hfq"], eval_dates)

    # Trigger count strictly decreases: weekly > biweekly > monthly
    assert len(s_w) > len(s_2w) > len(s_m) >= 3
    # Monthly dual-core fires on exact same dates as monthly Combo AB
    assert set(s_dc_m.keys()) == set(s_m.keys())
    # Hybrid dual-core fires on exact union of monthly & biweekly dates
    assert set(s_dc_hyb.keys()) == (set(s_m.keys()) | set(s_2w.keys()))

    # Verify blended weights sum <= 1.0 and preserve safe-haven allocation
    w_c = {"510300": 0.25, "159915": 0.15, "513100": 0.20, "518880": 0.40}
    w_ab_def = {"518880": 0.50, DEFAULT_SAFE_SYMBOL: 0.50}
    merged = blend_weights(w_c, w_ab_def, alpha=0.5)
    assert sum(merged.values()) <= 1.0 + 1e-9
    assert sum(merged.values()) == pytest.approx(1.0)
    assert merged["518880"] == pytest.approx(0.45)
    assert merged[DEFAULT_SAFE_SYMBOL] == pytest.approx(0.25)

    for w_dict in list(s_dc_m.values()) + list(s_dc_hyb.values()):
        assert sum(w_dict.values()) <= 1.0 + 1e-9


