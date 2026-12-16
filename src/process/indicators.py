"""
src/process/indicators.py — Pure, Strictly Causal ETF Technical Indicators.

All functions operate EXCLUSIVELY on backward-adjusted (`close_hfq`) series
truncated at `date <= T` by the caller. Zero look-ahead bias.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def calc_momentum_score(
    close_hfq: pd.Series,
    *,
    window: int = 20,
    annual_days: int = 250,
) -> float:
    """
    20-day log-linear regression momentum score:
      Fit ln(close_hfq) on t in {0, 1, ..., window - 1} -> slope beta, R^2.
      Score = (exp(annual_days * beta) - 1) * R^2.
    Returns NaN if fewer than `window` valid positive prices are available.
    """
    s = pd.to_numeric(close_hfq, errors="coerce").dropna()
    if len(s) < window:
        return float("nan")
    vals = s.iloc[-window:].to_numpy(dtype=np.float64)
    if np.any(vals <= 0.0):
        return float("nan")

    y = np.log(vals)
    t = np.arange(window, dtype=np.float64)
    t_mean = t.mean()
    y_mean = y.mean()
    dt = t - t_mean
    dy = y - y_mean
    ss_tt = float(np.dot(dt, dt))
    ss_yy = float(np.dot(dy, dy))
    if ss_tt <= 0.0 or ss_yy <= 1e-18:
        return 0.0

    cov_ty = float(np.dot(dt, dy))
    beta = cov_ty / ss_tt
    r2 = (cov_ty * cov_ty) / (ss_tt * ss_yy)
    r2 = float(np.clip(r2, 0.0, 1.0))

    # Clamp exponent gently to prevent overflow on pathological synthetic data
    ann_exp = float(np.clip(annual_days * beta, -20.0, 20.0))
    return float((math.exp(ann_exp) - 1.0) * r2)


def calc_ma(close_hfq: pd.Series, *, window: int = 20) -> float:
    """Simple moving average of the last `window` backward-adjusted closes."""
    s = pd.to_numeric(close_hfq, errors="coerce").dropna()
    if len(s) < window:
        return float("nan")
    return float(s.iloc[-window:].mean())


def calc_volatility(close_hfq: pd.Series, *, window: int = 60) -> float:
    """Sample standard deviation of the last `window` daily simple returns."""
    s = pd.to_numeric(close_hfq, errors="coerce").dropna()
    rets = s.pct_change().dropna()
    if len(rets) < window:
        return float("nan")
    vol = float(rets.iloc[-window:].std(ddof=1))
    return vol if np.isfinite(vol) else float("nan")
