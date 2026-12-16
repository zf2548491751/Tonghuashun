"""
scripts/run_dual_core_test.py — Frequency Reduction + Dual-Core Blending Stress Test.

Compares 6 schemes under BOTH fee regimes (Zero-Min 0.05% vs Min 5 RMB Commission),
reusing local SQLite cache `data/etf_market.db` (zero remote network calls):
  1. 组合AB_周频(10%缓冲)
  2. 组合AB_双周频(10%缓冲)
  3. 组合AB_月频(10%缓冲)
  4. 方法C_月频低波平价(10%缓冲)
  5. 双核拼接_月频(50%C+50%AB·10%缓冲)
  6. 双核拼接_双周混合(50%C+50%AB·10%缓冲)

Outputs:
  - Terminal printout of Table 1 (5Y dual-fee), Table 2 (5Y yearly @ min5), Table 3 (2Y @ min5)
  - data/etf_dual_core_report.md
  - data/etf_dual_core_curve.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_stress_test import (
    EVAL_START_5Y,
    FETCH_START_5Y,
    _format_yearly_combined_md,
    compute_yearly_return_and_dd,
)
from src.input.db_manager import (
    DEFAULT_SETTINGS_PATH,
    get_connection,
    load_aligned_market_panels,
    load_settings,
)
from src.output.reporter import (
    _format_markdown_summary,
    build_summary_table_df,
    plot_nav_and_drawdown,
)
from src.process.backtest_engine import BacktestResult, run_backtest
from src.process.strategies import generate_strategy_signal_schedule

SCHEMES: list[tuple[str, str]] = [
    ("组合AB_动量+均线避险", "组合AB_周频(10%缓冲)"),
    ("组合AB_双周频", "组合AB_双周频(10%缓冲)"),
    ("组合AB_月频", "组合AB_月频(10%缓冲)"),
    ("方法C_60日低波平价", "方法C_月频(10%缓冲)"),
    ("双核拼接_月频", "双核拼接_月频(50C+50AB)"),
    ("双核拼接_双周混合", "双核拼接_双周混合(50C+50AB)"),
]


def _run_suite(
    panels: dict[str, pd.DataFrame],
    eval_dates: pd.DatetimeIndex,
    *,
    risk_symbols: list[str],
    safe_symbol: str,
    initial_capital: float,
    fee_rate: float,
    lot_size: int,
    mom_w: int,
    ma_w: int,
    vol_w: int,
    ann_days: int,
    min_commission_yuan: float,
    name_suffix: str = "",
) -> list[BacktestResult]:
    out: list[BacktestResult] = []
    for base_key, disp_name in SCHEMES:
        sched = generate_strategy_signal_schedule(
            base_key,
            panels["close_hfq"],
            eval_dates,
            risk_symbols=risk_symbols,
            safe_symbol=safe_symbol,
            mom_window=mom_w,
            ma_window=ma_w,
            vol_window=vol_w,
            annual_days=ann_days,
        )
        res = run_backtest(
            f"{disp_name}{name_suffix}",
            sched,
            panels,
            eval_dates,
            initial_capital=initial_capital,
            fee_rate_one_way=fee_rate,
            lot_size=lot_size,
            rebalance_drift_threshold=0.10,
            min_commission_yuan=min_commission_yuan,
        )
        out.append(res)
    return out


def run_dual_core_pipeline(
    *,
    settings_path: str | Path = DEFAULT_SETTINGS_PATH,
) -> dict[str, Any]:
    cfg = load_settings(settings_path)
    risk_symbols = [str(item["symbol"]) for item in cfg["universe"]["risk_assets"]]
    safe_symbol = str(cfg["universe"]["safe_haven"]["symbol"])
    all_symbols = risk_symbols + [safe_symbol]

    eval_start_2y = str(cfg["dates"]["eval_start"])
    eval_end = cfg["dates"].get("eval_end")
    db_path = ROOT_DIR / str(cfg["data_source"]["db_path"])
    if not db_path.exists():
        raise FileNotFoundError(f"Local cache {db_path} not found. Run scripts/run_stress_test.py first.")

    bt_cfg = cfg["backtest"]
    initial_capital = float(bt_cfg["initial_capital"])
    fee_rate = float(bt_cfg["fee_rate_one_way"])
    lot_size = int(bt_cfg["lot_size"])
    rf = float(bt_cfg["risk_free_rate"])

    sp_cfg = cfg["strategy_params"]
    mom_w = int(sp_cfg["momentum_window"])
    ma_w = int(sp_cfg["ma_window"])
    vol_w = int(sp_cfg["vol_window"])
    ann_days = int(sp_cfg["annual_trading_days"])

    conn = get_connection(db_path)
    try:
        panels = load_aligned_market_panels(conn, all_symbols, start_date=FETCH_START_5Y, end_date=eval_end)
    finally:
        conn.close()

    all_dates = panels["close_hfq"].index
    eval_dates_5y = all_dates[all_dates >= pd.Timestamp(EVAL_START_5Y)]
    eval_dates_2y = all_dates[all_dates >= pd.Timestamp(eval_start_2y)]

    # 5-Year results under BOTH fee modes
    res_5y_min5 = _run_suite(
        panels, eval_dates_5y,
        risk_symbols=risk_symbols, safe_symbol=safe_symbol,
        initial_capital=initial_capital, fee_rate=fee_rate, lot_size=lot_size,
        mom_w=mom_w, ma_w=ma_w, vol_w=vol_w, ann_days=ann_days,
        min_commission_yuan=5.0, name_suffix="｜低5元",
    )
    res_5y_free = _run_suite(
        panels, eval_dates_5y,
        risk_symbols=risk_symbols, safe_symbol=safe_symbol,
        initial_capital=initial_capital, fee_rate=fee_rate, lot_size=lot_size,
        mom_w=mom_w, ma_w=ma_w, vol_w=vol_w, ann_days=ann_days,
        min_commission_yuan=0.0, name_suffix="｜免五",
    )

    # Interleave min5 & free rows for side-by-side Table 1 readability
    interleaved_5y: list[BacktestResult] = []
    for r_m5, r_fr in zip(res_5y_min5, res_5y_free):
        interleaved_5y.append(r_m5)
        interleaved_5y.append(r_fr)

    df_t1 = build_summary_table_df(
        interleaved_5y, initial_capital=initial_capital, risk_free_rate=rf, annual_days=ann_days
    )
    md_t1 = _format_markdown_summary(df_t1)

    # Table 2: 2022~2026 Yearly Return / Intra-year MaxDD (Min 5 RMB mode)
    # Use clean short names for yearly table columns
    res_5y_min5_clean = [
        BacktestResult(
            strategy_name=r.strategy_name.replace("｜低5元", ""),
            nav_series=r.nav_series,
            norm_nav_series=r.norm_nav_series,
            cash_series=r.cash_series,
            rebalance_count=r.rebalance_count,
            total_fees=r.total_fees,
            trades=r.trades,
        )
        for r in res_5y_min5
    ]
    df_yr_ret, df_yr_dd = compute_yearly_return_and_dd(res_5y_min5_clean, initial_capital=initial_capital)
    md_t2 = _format_yearly_combined_md(df_yr_ret, df_yr_dd)

    # Table 3: Recent 2-Year (2024-12-16 ~ 2026-12-15) under Min 5 RMB mode
    res_2y_min5 = _run_suite(
        panels, eval_dates_2y,
        risk_symbols=risk_symbols, safe_symbol=safe_symbol,
        initial_capital=initial_capital, fee_rate=fee_rate, lot_size=lot_size,
        mom_w=mom_w, ma_w=ma_w, vol_w=vol_w, ann_days=ann_days,
        min_commission_yuan=5.0, name_suffix="",
    )
    df_t3 = build_summary_table_df(
        res_2y_min5, initial_capital=initial_capital, risk_free_rate=rf, annual_days=ann_days
    )
    md_t3 = _format_markdown_summary(df_t3)

    # Plot 5-year curves (Min 5 RMB mode — the real small-capital battleground)
    out_dir = ROOT_DIR / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = plot_nav_and_drawdown(
        res_5y_min5_clean, out_dir / "etf_dual_core_curve.png", initial_capital=initial_capital
    )

    report_path = out_dir / "etf_dual_core_report.md"
    report_md = "\n".join(
        [
            "# 小资金 A 股 ETF 降频省佣金 + 双核拼接补充回测报告",
            "",
            "- **数据来源**：直接复用本地 `data/etf_market.db`（零网络请求、零调参，严格 T+1 `open_raw` 成交 + 100 份取整 + 10% 权重缓冲带）",
            f"- **5 年评估区间**：`{eval_dates_5y[0].strftime('%Y-%m-%d')} ~ {eval_dates_5y[-1].strftime('%Y-%m-%d')}`（{len(eval_dates_5y)} 交易日）",
            f"- **近 2 年评估区间**：`{eval_dates_2y[0].strftime('%Y-%m-%d')} ~ {eval_dates_2y[-1].strftime('%Y-%m-%d')}`（{len(eval_dates_2y)} 交易日）",
            "",
            "## 表 1：2022~2026 跨牛熊 5 年主表（最低 5 元佣金 vs 免五并排对比）",
            "",
            md_t1,
            "",
            "## 表 2：2022~2026 分年度收益 / 年内最大回撤（最低 5 元佣金口径）",
            "",
            md_t2,
            "",
            "## 表 3：近 2 年（2024-12-16 ~ 2026-12-15）速览表（最低 5 元佣金口径）",
            "",
            md_t3,
            "",
            f"![5年降频与双核拼接净值对比图（最低5元佣金）]({png_path.name})",
            "",
        ]
    )
    report_path.write_text(report_md, encoding="utf-8")

    print("\n================ 表 1：2022~2026 跨牛熊 5 年主表（最低5元佣金 vs 免五） ================")
    print(md_t1)
    print("\n================ 表 2：2022~2026 分年度收益 / 年内最大回撤（最低5元佣金） ================")
    print(md_t2)
    print("\n================ 表 3：近 2 年速览表（2024-12-16 ~ 2026-12-15｜最低5元佣金） ================")
    print(md_t3)
    print(f"\n报告已落盘：\n  - {report_path}\n  - {png_path}")

    return {"df_t1": df_t1, "df_t2_ret": df_yr_ret, "df_t2_dd": df_yr_dd, "df_t3": df_t3}


def main() -> None:
    parser = argparse.ArgumentParser(description="ETF Frequency Reduction & Dual-Core Blending Backtest")
    parser.add_argument("--settings", default=str(DEFAULT_SETTINGS_PATH))
    args = parser.parse_args()
    run_dual_core_pipeline(settings_path=args.settings)


if __name__ == "__main__":
    main()
