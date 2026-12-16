"""
src/process/backtest_engine.py — Daily ETF Matching Engine (T+1 Open, 100-Share Lots, Full Fees).

Hard Rules:
- Initial capital: 10,000.00 RMB.
- All orders execute at `open_raw` on T+1 (sell first, then buy).
- Minimum lot size: 100 shares (floor rounding); leftover cash remains uninvested (0% interest).
- One-way fee rate c = 0.0005 (0.1% round-trip covering commission + slippage).
- Suspended / missing-price symbols on T+1 are skipped (existing holdings unchanged).
- Daily portfolio NAV valued at end-of-day `close_raw` (+ cash).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    strategy_name: str
    nav_series: pd.Series                  # Daily total asset value (RMB), indexed by eval_dates
    norm_nav_series: pd.Series             # Normalized NAV starting at 1.0000
    cash_series: pd.Series                 # Daily ending cash (RMB)
    rebalance_count: int                   # Number of days with at least one executed trade
    total_fees: float                      # Cumulative commissions/slippage paid (RMB)
    trades: list[dict[str, Any]] = field(default_factory=list)


def calc_lot_shares(
    target_cash: float,
    open_raw: float,
    fee_rate: float = 0.0005,
    lot_size: int = 100,
    min_commission_yuan: float = 0.0,
) -> int:
    """
    Compute 100-share integer lot quantity affordable by `target_cash` at `open_raw`,
    accounting for both percentage fee `fee_rate` and minimum per-order commission `min_commission_yuan`.
    """
    if target_cash <= 0.0 or open_raw <= 0.0 or not np.isfinite(open_raw):
        return 0
    eff_cash = float(target_cash)
    min_comm = max(0.0, float(min_commission_yuan))
    if eff_cash <= min_comm:
        return 0
    lot_px = float(open_raw) * int(lot_size)
    if lot_px <= 0.0:
        return 0
    # Upper bound ignoring min_comm, then decrement if min_comm pushes total cost over target_cash
    lots = int(math.floor(eff_cash / (lot_px * (1.0 + float(fee_rate)))))
    while lots > 0:
        gross = lots * lot_px
        fee = max(gross * float(fee_rate), min_comm)
        if gross + fee <= eff_cash + 1e-9:
            return lots * int(lot_size)
        lots -= 1
    return 0


def run_backtest(
    strategy_name: str,
    schedule: dict[pd.Timestamp, dict[str, float]],
    panels: dict[str, pd.DataFrame],
    eval_dates: pd.DatetimeIndex,
    *,
    initial_capital: float = 10000.0,
    fee_rate_one_way: float = 0.0005,
    lot_size: int = 100,
    rebalance_drift_threshold: float = 0.0,
    min_commission_yuan: float = 0.0,
) -> BacktestResult:
    """
    Execute a deterministic day-by-day backtest over `eval_dates`.
    """
    open_raw = panels["open_raw"]
    close_raw_mtm = panels["close_raw_mtm"]
    volume = panels["volume"]
    all_symbols = list(open_raw.columns)

    cash = float(initial_capital)
    holdings: dict[str, int] = {s: 0 for s in all_symbols}
    total_fees = 0.0
    rebalance_count = 0
    trades: list[dict[str, Any]] = []

    nav_vals: list[float] = []
    cash_vals: list[float] = []

    def _is_tradeable(dt: pd.Timestamp, sym: str) -> bool:
        if sym not in open_raw.columns or dt not in open_raw.index:
            return False
        op = open_raw.at[dt, sym]
        vol = volume.at[dt, sym] if (sym in volume.columns and dt in volume.index) else 0.0
        return bool(pd.notna(op) and float(op) > 0.0 and pd.notna(vol) and float(vol) > 0.0)

    for dt in eval_dates:
        # 1. Execute scheduled rebalance at today's open_raw (signal was generated on T-1 close)
        if dt in schedule:
            target_weights = schedule[dt]
            tradeable = {s: _is_tradeable(dt, s) for s in all_symbols}

            # Portfolio total value at open (tradeable use open_raw; untradeable use latest MTM close)
            open_equity = cash
            open_px_map: dict[str, float] = {}
            for s in all_symbols:
                if tradeable[s]:
                    px = float(open_raw.at[dt, s])
                else:
                    px = float(close_raw_mtm.at[dt, s]) if (s in close_raw_mtm.columns and pd.notna(close_raw_mtm.at[dt, s])) else 0.0
                open_px_map[s] = px
                sh = holdings[s]
                if sh > 0:
                    open_equity += sh * px

            # Optional rebalance drift buffer: skip rebalance if held symbols == target symbols
            # AND every symbol's actual weight deviation from target is strictly < threshold
            skip_due_to_buffer = False
            drift_thr = float(rebalance_drift_threshold or 0.0)
            if drift_thr > 0.0 and open_equity > 0.0:
                held_syms = {s for s, sh in holdings.items() if sh > 0}
                tgt_syms = {s for s, w in target_weights.items() if float(w) > 1e-12}
                if held_syms and held_syms == tgt_syms:
                    max_drift = max(
                        abs((holdings[s] * open_px_map[s]) / open_equity - float(target_weights[s]))
                        for s in tgt_syms
                    )
                    if max_drift < drift_thr:
                        skip_due_to_buffer = True

            if skip_due_to_buffer:
                # No trades executed on this rebalance date
                eod_equity = cash
                for s, sh in holdings.items():
                    if sh > 0:
                        px_c = close_raw_mtm.at[dt, s]
                        if pd.notna(px_c):
                            eod_equity += sh * float(px_c)
                nav_vals.append(eod_equity)
                cash_vals.append(cash)
                continue

            min_comm = max(0.0, float(min_commission_yuan))

            # Compute desired integer shares for tradeable symbols; locked symbols keep current shares
            desired_shares: dict[str, int] = {}
            for s in all_symbols:
                if not tradeable[s]:
                    desired_shares[s] = holdings[s]
                    continue
                w = float(target_weights.get(s, 0.0))
                if w <= 1e-12:
                    desired_shares[s] = 0
                else:
                    px = float(open_raw.at[dt, s])
                    desired_shares[s] = calc_lot_shares(
                        open_equity * w,
                        px,
                        fee_rate=fee_rate_one_way,
                        lot_size=lot_size,
                        min_commission_yuan=min_comm,
                    )

            day_traded = False

            # 1a. Execute SELLS first to free up cash
            for s in all_symbols:
                delta = desired_shares[s] - holdings[s]
                if delta < 0 and tradeable[s]:
                    sell_sh = -delta
                    px = float(open_raw.at[dt, s])
                    gross = sell_sh * px
                    fee = max(gross * float(fee_rate_one_way), min_comm)
                    cash += gross - fee
                    total_fees += fee
                    holdings[s] -= sell_sh
                    day_traded = True
                    trades.append(
                        {
                            "date": dt.strftime("%Y-%m-%d"),
                            "symbol": s,
                            "side": "SELL",
                            "shares": sell_sh,
                            "price": px,
                            "gross": round(gross, 4),
                            "fee": round(fee, 4),
                        }
                    )

            # 1b. Execute BUYS second (strictly capped by available cash in 100-share lots)
            buy_candidates = [
                (s, desired_shares[s] - holdings[s])
                for s in all_symbols
                if desired_shares[s] > holdings[s] and tradeable[s]
            ]
            # Deterministic order (largest target weight first)
            buy_candidates.sort(key=lambda x: (-float(target_weights.get(x[0], 0.0)), x[0]))
            for s, want_sh in buy_candidates:
                px = float(open_raw.at[dt, s])
                max_afford = calc_lot_shares(
                    cash,
                    px,
                    fee_rate=fee_rate_one_way,
                    lot_size=lot_size,
                    min_commission_yuan=min_comm,
                )
                buy_sh = min(want_sh, max_afford)
                if buy_sh <= 0:
                    continue
                gross = buy_sh * px
                fee = max(gross * float(fee_rate_one_way), min_comm)
                cash -= gross + fee
                total_fees += fee
                holdings[s] += buy_sh
                day_traded = True
                trades.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "symbol": s,
                        "side": "BUY",
                        "shares": buy_sh,
                        "price": px,
                        "gross": round(gross, 4),
                        "fee": round(fee, 4),
                    }
                )

            if day_traded:
                rebalance_count += 1

        # 2. Mark-to-market daily ending NAV at close_raw
        eod_equity = cash
        for s, sh in holdings.items():
            if sh > 0:
                px_c = close_raw_mtm.at[dt, s]
                if pd.notna(px_c):
                    eod_equity += sh * float(px_c)
        nav_vals.append(eod_equity)
        cash_vals.append(cash)

    nav_series = pd.Series(nav_vals, index=eval_dates, name=strategy_name, dtype=float)
    norm_nav = nav_series / float(initial_capital)
    cash_series = pd.Series(cash_vals, index=eval_dates, name=f"{strategy_name}_cash", dtype=float)

    return BacktestResult(
        strategy_name=strategy_name,
        nav_series=nav_series,
        norm_nav_series=norm_nav,
        cash_series=cash_series,
        rebalance_count=rebalance_count,
        total_fees=round(total_fees, 4),
        trades=trades,
    )
