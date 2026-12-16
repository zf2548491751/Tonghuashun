"""
src/process/strategies.py — 6 Orthogonal ETF Rotation Strategies (+ Method A Top1 Reference).

Zero Look-Ahead Guarantee:
- Every strategy function receives ONLY `close_hfq_upto_t` sliced with `index <= signal_date`.
- Rebalance signals are computed after market close on `signal_date` (T)
  and executed at `open_raw` on the next trading day (T+1) by `backtest_engine.py`.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.process.indicators import calc_ma, calc_momentum_score, calc_volatility

DEFAULT_RISK_SYMBOLS: list[str] = ["510300", "159915", "513100", "518880"]
DEFAULT_SAFE_SYMBOL: str = "511360"


def _is_period_end(dates: pd.DatetimeIndex, idx: int, freq: str) -> bool:
    """
    Return True if `dates[idx]` is the last exchange trading day of its week / month / quarter.
    Uses only the calendar dates (never future prices).
    """
    if idx >= len(dates) - 1:
        return False
    cur = dates[idx]
    nxt = dates[idx + 1]
    if freq == "W":
        return cur.isocalendar()[:2] != nxt.isocalendar()[:2]
    if freq == "M":
        return (cur.year, cur.month) != (nxt.year, nxt.month)
    if freq == "Q":
        return (cur.year, (cur.month - 1) // 3) != (nxt.year, (nxt.month - 1) // 3)
    raise ValueError(f"Unsupported frequency: {freq}")


def weights_benchmark_hs300(
    close_hfq_upto_t: pd.DataFrame,
    risk_symbols: list[str],
    safe_symbol: str,
) -> dict[str, float]:
    """基准1_沪深300死拿: 100% in 510300."""
    target = "510300" if "510300" in risk_symbols else risk_symbols[0]
    return {target: 1.0}


def weights_benchmark_equal_weight(
    close_hfq_upto_t: pd.DataFrame,
    risk_symbols: list[str],
    safe_symbol: str,
) -> dict[str, float]:
    """基准2_四资产等权季平衡: 25% each in 4 risk ETFs."""
    w = 1.0 / len(risk_symbols)
    return {s: w for s in risk_symbols}


def weights_method_a_momentum(
    close_hfq_upto_t: pd.DataFrame,
    risk_symbols: list[str],
    safe_symbol: str,
    *,
    top_k: int = 2,
    window: int = 20,
    annual_days: int = 250,
) -> dict[str, float]:
    """方法A_20日动量轮动: top_k risk ETFs by 20-day log-linear regression score, equal weight."""
    scores: list[tuple[str, float]] = []
    for sym in risk_symbols:
        if sym not in close_hfq_upto_t.columns:
            continue
        sc = calc_momentum_score(close_hfq_upto_t[sym], window=window, annual_days=annual_days)
        if np.isfinite(sc):
            scores.append((sym, sc))
    if not scores:
        return {safe_symbol: 1.0}
    scores.sort(key=lambda x: (-x[1], x[0]))
    picks = [s for s, _ in scores[: max(1, int(top_k))]]
    w = 1.0 / len(picks)
    return {s: w for s in picks}


def weights_method_b_ma20_defense(
    close_hfq_upto_t: pd.DataFrame,
    risk_symbols: list[str],
    safe_symbol: str,
    *,
    ma_window: int = 20,
) -> dict[str, float]:
    """
    方法B_20日均线防守:
    Each risk ETF has 25% quota; hold if close_hfq > MA20, else shift its 25% quota to safe_symbol.
    """
    quota = 1.0 / len(risk_symbols)
    weights: dict[str, float] = {}
    safe_weight = 0.0
    for sym in risk_symbols:
        if sym not in close_hfq_upto_t.columns:
            safe_weight += quota
            continue
        ser = close_hfq_upto_t[sym].dropna()
        ma_val = calc_ma(ser, window=ma_window)
        if not ser.empty and np.isfinite(ma_val) and float(ser.iloc[-1]) > ma_val:
            weights[sym] = quota
        else:
            safe_weight += quota
    if safe_weight > 1e-12:
        weights[safe_symbol] = round(safe_weight, 10)
    return weights


def weights_method_c_low_vol_parity(
    close_hfq_upto_t: pd.DataFrame,
    risk_symbols: list[str],
    safe_symbol: str,
    *,
    vol_window: int = 60,
) -> dict[str, float]:
    """方法C_60日低波平价: inverse 60-day return volatility weighting across 4 risk ETFs."""
    inv_vols: dict[str, float] = {}
    for sym in risk_symbols:
        if sym not in close_hfq_upto_t.columns:
            continue
        v = calc_volatility(close_hfq_upto_t[sym], window=vol_window)
        if np.isfinite(v) and v > 1e-8:
            inv_vols[sym] = 1.0 / v
    if not inv_vols:
        w = 1.0 / len(risk_symbols)
        return {s: w for s in risk_symbols}
    total_inv = sum(inv_vols.values())
    return {s: val / total_inv for s, val in inv_vols.items()}


def weights_combo_ab_momentum_ma_defense(
    close_hfq_upto_t: pd.DataFrame,
    risk_symbols: list[str],
    safe_symbol: str,
    *,
    top_k: int = 2,
    mom_window: int = 20,
    ma_window: int = 20,
    annual_days: int = 250,
) -> dict[str, float]:
    """
    组合AB_动量+均线避险（主力候选）:
    Rank risk ETFs by 20d momentum score descending; inspect top 2 (50% quota each).
    Buy a candidate ONLY if Score > 0 AND close_hfq > MA20;
    any unallocated quota (50% or 100%) shifts to `safe_symbol` (511360).
    """
    scored: list[tuple[str, float]] = []
    for sym in risk_symbols:
        if sym not in close_hfq_upto_t.columns:
            continue
        sc = calc_momentum_score(close_hfq_upto_t[sym], window=mom_window, annual_days=annual_days)
        if np.isfinite(sc):
            scored.append((sym, sc))
    if not scored:
        return {safe_symbol: 1.0}

    scored.sort(key=lambda x: (-x[1], x[0]))
    candidates = scored[: max(1, int(top_k))]
    quota = 1.0 / len(candidates)

    weights: dict[str, float] = {}
    safe_weight = 0.0
    for sym, sc in candidates:
        ser = close_hfq_upto_t[sym].dropna()
        ma_val = calc_ma(ser, window=ma_window)
        if sc > 0.0 and (not ser.empty) and np.isfinite(ma_val) and float(ser.iloc[-1]) > ma_val:
            weights[sym] = quota
        else:
            safe_weight += quota
    if safe_weight > 1e-12:
        weights[safe_symbol] = round(safe_weight, 10)
    return weights


def blend_weights(
    w_a: dict[str, float],
    w_b: dict[str, float],
    *,
    alpha: float = 0.5,
) -> dict[str, float]:
    """
    Merge two target weight dictionaries: W = alpha * w_a + (1 - alpha) * w_b.
    Preserves safe-haven weights cleanly and drops zero/tiny entries.
    """
    a = float(alpha)
    b = 1.0 - a
    merged: dict[str, float] = {}
    for sym in set(w_a.keys()) | set(w_b.keys()):
        val = a * float(w_a.get(sym, 0.0)) + b * float(w_b.get(sym, 0.0))
        if val > 1e-12:
            merged[sym] = round(val, 10)
    return merged


def _biweekly_end_indices(dates: pd.DatetimeIndex) -> set[int]:
    """Return indices of every 2nd week-end trading day (strictly calendar-based, zero price look-ahead)."""
    week_ends = [i for i in range(len(dates) - 1) if _is_period_end(dates, i, "W")]
    return {week_ends[k] for k in range(1, len(week_ends), 2)}


def generate_strategy_signal_schedule(
    strategy_name: str,
    close_hfq: pd.DataFrame,
    eval_dates: pd.DatetimeIndex,
    *,
    risk_symbols: list[str] = DEFAULT_RISK_SYMBOLS,
    safe_symbol: str = DEFAULT_SAFE_SYMBOL,
    mom_window: int = 20,
    ma_window: int = 20,
    vol_window: int = 60,
    annual_days: int = 250,
) -> dict[pd.Timestamp, dict[str, float]]:
    """
    Build a mapping `{exec_date (T+1): target_weights}` for `strategy_name`.

    Strictly causal:
    - For the very first evaluation day `eval_dates[0]`, computes signal using ONLY
      `close_hfq.loc[close_hfq.index < eval_dates[0]]` (strictly prior warmup close!).
    - For subsequent rebalance dates, computes signal on period-end day `T = eval_dates[i]`
      using ONLY `close_hfq.loc[close_hfq.index <= T]` and schedules execution on `T+1 = eval_dates[i+1]`.
    """
    if len(eval_dates) == 0:
        return {}

    strategy_map: dict[str, tuple[str, Callable[[pd.DataFrame], dict[str, float]]]] = {
        "基准1_沪深300死拿": (
            "ONCE",
            lambda df: weights_benchmark_hs300(df, risk_symbols, safe_symbol),
        ),
        "基准2_四资产等权季平衡": (
            "Q",
            lambda df: weights_benchmark_equal_weight(df, risk_symbols, safe_symbol),
        ),
        "方法A_20日动量轮动": (
            "W",
            lambda df: weights_method_a_momentum(
                df, risk_symbols, safe_symbol, top_k=2, window=mom_window, annual_days=annual_days
            ),
        ),
        "方法A_Top1参考": (
            "W",
            lambda df: weights_method_a_momentum(
                df, risk_symbols, safe_symbol, top_k=1, window=mom_window, annual_days=annual_days
            ),
        ),
        "方法B_20日均线防守": (
            "W",
            lambda df: weights_method_b_ma20_defense(df, risk_symbols, safe_symbol, ma_window=ma_window),
        ),
        "方法C_60日低波平价": (
            "M",
            lambda df: weights_method_c_low_vol_parity(df, risk_symbols, safe_symbol, vol_window=vol_window),
        ),
        "组合AB_动量+均线避险": (
            "W",
            lambda df: weights_combo_ab_momentum_ma_defense(
                df,
                risk_symbols,
                safe_symbol,
                top_k=2,
                mom_window=mom_window,
                ma_window=ma_window,
                annual_days=annual_days,
            ),
        ),
        "组合AB_双周频": (
            "2W",
            lambda df: weights_combo_ab_momentum_ma_defense(
                df,
                risk_symbols,
                safe_symbol,
                top_k=2,
                mom_window=mom_window,
                ma_window=ma_window,
                annual_days=annual_days,
            ),
        ),
        "组合AB_月频": (
            "M",
            lambda df: weights_combo_ab_momentum_ma_defense(
                df,
                risk_symbols,
                safe_symbol,
                top_k=2,
                mom_window=mom_window,
                ma_window=ma_window,
                annual_days=annual_days,
            ),
        ),
        "双核拼接_月频": (
            "M",
            lambda df: blend_weights(
                weights_method_c_low_vol_parity(df, risk_symbols, safe_symbol, vol_window=vol_window),
                weights_combo_ab_momentum_ma_defense(
                    df,
                    risk_symbols,
                    safe_symbol,
                    top_k=2,
                    mom_window=mom_window,
                    ma_window=ma_window,
                    annual_days=annual_days,
                ),
                alpha=0.5,
            ),
        ),
    }

    # Special hybrid schedule: Method C updates monthly, Combo AB updates biweekly;
    # on every trigger date (union of month-end & biweekly-end), merge latest causal W_C & W_AB (50/50).
    if strategy_name == "双核拼接_双周混合":
        schedule: dict[pd.Timestamp, dict[str, float]] = {}
        prior_hist = close_hfq.loc[close_hfq.index < eval_dates[0]]
        cur_w_c = weights_method_c_low_vol_parity(prior_hist, risk_symbols, safe_symbol, vol_window=vol_window)
        cur_w_ab = weights_combo_ab_momentum_ma_defense(
            prior_hist,
            risk_symbols,
            safe_symbol,
            top_k=2,
            mom_window=mom_window,
            ma_window=ma_window,
            annual_days=annual_days,
        )
        schedule[eval_dates[0]] = blend_weights(cur_w_c, cur_w_ab, alpha=0.5)

        biweekly_idxs = _biweekly_end_indices(eval_dates)
        for i in range(len(eval_dates) - 1):
            is_m = _is_period_end(eval_dates, i, "M")
            is_2w = i in biweekly_idxs
            if not (is_m or is_2w):
                continue
            sig_date = eval_dates[i]
            exec_date = eval_dates[i + 1]
            hist_upto_t = close_hfq.loc[close_hfq.index <= sig_date]
            if is_m:
                cur_w_c = weights_method_c_low_vol_parity(
                    hist_upto_t, risk_symbols, safe_symbol, vol_window=vol_window
                )
            if is_2w:
                cur_w_ab = weights_combo_ab_momentum_ma_defense(
                    hist_upto_t,
                    risk_symbols,
                    safe_symbol,
                    top_k=2,
                    mom_window=mom_window,
                    ma_window=ma_window,
                    annual_days=annual_days,
                )
            schedule[exec_date] = blend_weights(cur_w_c, cur_w_ab, alpha=0.5)
        return schedule

    if strategy_name not in strategy_map:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    freq, weight_fn = strategy_map[strategy_name]
    schedule = {}

    # Initial entry on eval_dates[0] open using strictly prior warmup history (< eval_dates[0])
    prior_hist = close_hfq.loc[close_hfq.index < eval_dates[0]]
    schedule[eval_dates[0]] = weight_fn(prior_hist)

    if freq == "ONCE":
        return schedule

    biweekly_idxs = _biweekly_end_indices(eval_dates) if freq == "2W" else set()
    for i in range(len(eval_dates) - 1):
        trigger = (i in biweekly_idxs) if freq == "2W" else _is_period_end(eval_dates, i, freq)
        if trigger:
            sig_date = eval_dates[i]
            exec_date = eval_dates[i + 1]
            hist_upto_t = close_hfq.loc[close_hfq.index <= sig_date]
            schedule[exec_date] = weight_fn(hist_upto_t)

    return schedule
