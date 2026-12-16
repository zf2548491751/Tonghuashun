"""
src/output/metrics.py — Quantitative Performance Metrics & Quarterly Return Breakdown.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.process.backtest_engine import BacktestResult


def compute_drawdown_series(nav: pd.Series) -> pd.Series:
    """Compute dynamic drawdown series (negative fractions, e.g. -0.12 = -12%)."""
    if nav.empty:
        return pd.Series(dtype=float)
    running_peak = nav.cummax()
    return (nav / running_peak) - 1.0


def compute_strategy_metrics(
    res: BacktestResult,
    *,
    initial_capital: float = 10000.0,
    risk_free_rate: float = 0.02,
    annual_days: int = 250,
) -> dict[str, Any]:
    """
    Compute full performance metrics for a single BacktestResult:
      - total_return_pct, cagr_pct, max_drawdown_pct, sharpe_ratio, calmar_ratio,
        rebalance_count, total_fees, final_asset.
    """
    nav = res.nav_series
    if nav.empty:
        return {
            "strategy_name": res.strategy_name,
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "calmar_ratio": 0.0,
            "rebalance_count": 0,
            "total_fees": 0.0,
            "final_asset": initial_capital,
        }

    final_asset = float(nav.iloc[-1])
    total_ret = (final_asset / float(initial_capital)) - 1.0

    # Calendar years elapsed (fallback to trading days / 250 if single-day)
    cal_days = (nav.index[-1] - nav.index[0]).days
    years = max(cal_days / 365.25, len(nav) / float(annual_days), 1.0 / float(annual_days))
    cagr = (final_asset / float(initial_capital)) ** (1.0 / years) - 1.0 if final_asset > 0 else -1.0

    # Prepend initial capital to capture first-day open-to-close drawdown accurately
    full_curve = pd.concat(
        [pd.Series([float(initial_capital)], index=[nav.index[0] - pd.Timedelta(days=1)]), nav]
    )
    dd = compute_drawdown_series(full_curve)
    max_dd = float(dd.min())  # <= 0.0

    daily_rets = full_curve.pct_change().dropna()
    rf_daily = float(risk_free_rate) / float(annual_days)
    excess = daily_rets - rf_daily
    std_d = float(daily_rets.std(ddof=1)) if len(daily_rets) >= 2 else 0.0
    sharpe = (float(excess.mean()) / std_d) * math.sqrt(float(annual_days)) if std_d > 1e-12 else 0.0

    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    return {
        "strategy_name": res.strategy_name,
        "total_return_pct": round(total_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "sharpe_ratio": round(sharpe, 2),
        "calmar_ratio": round(calmar, 2),
        "rebalance_count": int(res.rebalance_count),
        "total_fees": round(float(res.total_fees), 2),
        "final_asset": round(final_asset, 2),
    }


def compute_quarterly_returns(
    results: list[BacktestResult],
    *,
    initial_capital: float = 10000.0,
) -> pd.DataFrame:
    """
    Build a DataFrame of quarterly returns (%) indexed by quarter label (e.g. '2024Q4', '2025Q1')
    with one column per strategy.
    """
    q_cols: dict[str, dict[str, float]] = {}
    all_quarters: set[str] = set()

    for res in results:
        nav = res.nav_series
        if nav.empty:
            q_cols[res.strategy_name] = {}
            continue
        periods = nav.index.to_period("Q")
        q_map: dict[str, float] = {}
        prev_end_val = float(initial_capital)
        for q_label, grp in nav.groupby(periods, sort=True):
            end_val = float(grp.iloc[-1])
            q_ret = ((end_val / prev_end_val) - 1.0) * 100.0 if prev_end_val > 0 else 0.0
            q_str = str(q_label)
            q_map[q_str] = round(q_ret, 2)
            all_quarters.add(q_str)
            prev_end_val = end_val
        q_cols[res.strategy_name] = q_map

    sorted_q = sorted(all_quarters)
    data = {
        name: [q_cols[name].get(q, float("nan")) for q in sorted_q]
        for name in [r.strategy_name for r in results]
    }
    return pd.DataFrame(data, index=sorted_q)
