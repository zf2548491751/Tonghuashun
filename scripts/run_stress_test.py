"""
scripts/run_stress_test.py — Small-Capital ETF Live Stress Test & 2022-2026 5-Year Bear-Market Audit.

Tests (zero parameter tuning — fixed 20d momentum, 20d MA, 60d volatility):
1. Table 1 (2-Year Small-Capital Stress Test, 2024-12-16 ~ latest):
   - 组合AB（原版·免五）
   - 组合AB（加10%缓冲带·免五）
   - 组合AB（加10%缓冲带·最低5元佣金）
   - 组合AB（原版·最低5元佣金，附对照）
2. Table 2 (5-Year Bull/Bear Audit, 2022-01-04 ~ latest, warmup from 2021-08-01):
   - All 6 strategies + 组合AB（加10%缓冲带·免五）+ 组合AB（加10%缓冲带·最低5元佣金）
   - Yearly return (%) & intra-year max drawdown (%) for 2022 / 2023 / 2024 / 2025 / 2026.

Outputs:
  - data/etf_stress_test_report.md
  - data/etf_5y_curve.png
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.data_loader import sync_etf_universe_to_db
from src.input.db_manager import (
    DEFAULT_SETTINGS_PATH,
    get_connection,
    load_aligned_market_panels,
    load_settings,
)
from src.output.metrics import compute_drawdown_series, compute_strategy_metrics
from src.output.reporter import (
    _format_markdown_summary,
    build_summary_table_df,
    plot_nav_and_drawdown,
)
from src.process.backtest_engine import BacktestResult, run_backtest
from src.process.strategies import generate_strategy_signal_schedule

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_stress_test")

FETCH_START_5Y = "2021-08-01"
EVAL_START_5Y = "2022-01-04"


def compute_yearly_return_and_dd(
    results: list[BacktestResult],
    *,
    initial_capital: float = 10000.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (yearly_return_pct_df, yearly_max_dd_pct_df) indexed by calendar year."""
    ret_map: dict[str, dict[int, float]] = {}
    dd_map: dict[str, dict[int, float]] = {}
    all_years: set[int] = set()

    for res in results:
        nav = res.nav_series
        ret_map[res.strategy_name] = {}
        dd_map[res.strategy_name] = {}
        if nav.empty:
            continue
        prev_end = float(initial_capital)
        for yr, grp in nav.groupby(nav.index.year, sort=True):
            yr_int = int(yr)
            all_years.add(yr_int)
            end_val = float(grp.iloc[-1])
            ret_map[res.strategy_name][yr_int] = round(((end_val / prev_end) - 1.0) * 100.0, 2) if prev_end > 0 else 0.0
            # Intra-year max drawdown starting from previous year's closing NAV
            yr_curve = pd.concat(
                [pd.Series([prev_end], index=[grp.index[0] - pd.Timedelta(days=1)]), grp]
            )
            dd_min = float(compute_drawdown_series(yr_curve).min()) * 100.0
            dd_map[res.strategy_name][yr_int] = round(dd_min, 2)
            prev_end = end_val

    years_sorted = sorted(all_years)
    names = [r.strategy_name for r in results]
    df_ret = pd.DataFrame(
        {n: [ret_map[n].get(y, float("nan")) for y in years_sorted] for n in names},
        index=[str(y) for y in years_sorted],
    )
    df_dd = pd.DataFrame(
        {n: [dd_map[n].get(y, float("nan")) for y in years_sorted] for n in names},
        index=[str(y) for y in years_sorted],
    )
    return df_ret, df_dd


def _format_yearly_combined_md(df_ret: pd.DataFrame, df_dd: pd.DataFrame) -> str:
    cols = list(df_ret.columns)
    lines = [
        "| 年份 | " + " | ".join(cols) + " |",
        "| :--- | " + " | ".join(":---:" for _ in cols) + " |",
    ]
    for yr in df_ret.index:
        cells = []
        for c in cols:
            r_v = df_ret.at[yr, c]
            d_v = df_dd.at[yr, c]
            if pd.notna(r_v) and pd.notna(d_v):
                cells.append(f"{r_v:+.2f}% / {d_v:.2f}%")
            else:
                cells.append("—")
        lines.append(f"| {yr} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_stress_test_pipeline(
    *,
    settings_path: str | Path = DEFAULT_SETTINGS_PATH,
    force_refresh: bool = False,
) -> dict[str, Any]:
    cfg = load_settings(settings_path)
    risk_symbols = [str(item["symbol"]) for item in cfg["universe"]["risk_assets"]]
    safe_symbol = str(cfg["universe"]["safe_haven"]["symbol"])
    all_symbols = risk_symbols + [safe_symbol]

    eval_start_2y = str(cfg["dates"]["eval_start"])
    eval_end = cfg["dates"].get("eval_end")
    db_path = ROOT_DIR / str(cfg["data_source"]["db_path"])
    min_interval = float(cfg["data_source"].get("min_request_interval_sec", 0.6))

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

    logger.info("Backfilling ETF universe back to %s (reusing SQLite cache)...", FETCH_START_5Y)
    sync_info = sync_etf_universe_to_db(
        all_symbols,
        start_date=FETCH_START_5Y,
        end_date=eval_end,
        db_path=db_path,
        min_request_interval_sec=min_interval,
        force_refresh=force_refresh,
    )

    conn = get_connection(db_path)
    try:
        panels = load_aligned_market_panels(conn, all_symbols, start_date=FETCH_START_5Y, end_date=eval_end)
    finally:
        conn.close()

    all_dates = panels["close_hfq"].index
    eval_dates_2y = all_dates[all_dates >= pd.Timestamp(eval_start_2y)]
    eval_dates_5y = all_dates[all_dates >= pd.Timestamp(EVAL_START_5Y)]

    # =========================================================================
    # Table 1: 2-Year Small-Capital Stress Test (Buffer + Min 5 RMB Commission)
    # =========================================================================
    sched_ab_2y = generate_strategy_signal_schedule(
        "组合AB_动量+均线避险",
        panels["close_hfq"],
        eval_dates_2y,
        risk_symbols=risk_symbols,
        safe_symbol=safe_symbol,
        mom_window=mom_w,
        ma_window=ma_w,
        vol_window=vol_w,
        annual_days=ann_days,
    )
    res_2y_stress: list[BacktestResult] = [
        run_backtest(
            "组合AB（原版·免五）",
            sched_ab_2y, panels, eval_dates_2y,
            initial_capital=initial_capital, fee_rate_one_way=fee_rate, lot_size=lot_size,
            rebalance_drift_threshold=0.0, min_commission_yuan=0.0,
        ),
        run_backtest(
            "组合AB（加10%缓冲带·免五）",
            sched_ab_2y, panels, eval_dates_2y,
            initial_capital=initial_capital, fee_rate_one_way=fee_rate, lot_size=lot_size,
            rebalance_drift_threshold=0.10, min_commission_yuan=0.0,
        ),
        run_backtest(
            "组合AB（加10%缓冲带·最低5元佣金）",
            sched_ab_2y, panels, eval_dates_2y,
            initial_capital=initial_capital, fee_rate_one_way=fee_rate, lot_size=lot_size,
            rebalance_drift_threshold=0.10, min_commission_yuan=5.0,
        ),
        run_backtest(
            "组合AB（原版·最低5元佣金对照）",
            sched_ab_2y, panels, eval_dates_2y,
            initial_capital=initial_capital, fee_rate_one_way=fee_rate, lot_size=lot_size,
            rebalance_drift_threshold=0.0, min_commission_yuan=5.0,
        ),
    ]
    df_t1 = build_summary_table_df(
        res_2y_stress, initial_capital=initial_capital, risk_free_rate=rf, annual_days=ann_days
    )
    md_t1 = _format_markdown_summary(df_t1)

    # =========================================================================
    # Table 2: 5-Year Bull/Bear Audit (2022-01-04 ~ latest)
    # =========================================================================
    base_strats_5y = [
        ("基准1_沪深300死拿", "基准1_沪深300死拿", 0.0, 0.0),
        ("基准2_四资产等权季平衡", "基准2_四资产等权季平衡", 0.0, 0.0),
        ("方法A_20日动量轮动", "方法A_20日动量轮动", 0.0, 0.0),
        ("方法B_20日均线防守", "方法B_20日均线防守", 0.0, 0.0),
        ("方法C_60日低波平价", "方法C_60日低波平价", 0.0, 0.0),
        ("组合AB_动量+均线避险", "组合AB_原版(免五)", 0.0, 0.0),
        ("组合AB_动量+均线避险", "组合AB_10%缓冲(免五)", 0.10, 0.0),
        ("组合AB_动量+均线避险", "组合AB_10%缓冲(低5元)", 0.10, 5.0),
    ]
    sched_cache: dict[str, dict[pd.Timestamp, dict[str, float]]] = {}
    res_5y: list[BacktestResult] = []
    for base_name, disp_name, drift_thr, min_c in base_strats_5y:
        if base_name not in sched_cache:
            sched_cache[base_name] = generate_strategy_signal_schedule(
                base_name,
                panels["close_hfq"],
                eval_dates_5y,
                risk_symbols=risk_symbols,
                safe_symbol=safe_symbol,
                mom_window=mom_w,
                ma_window=ma_w,
                vol_window=vol_w,
                annual_days=ann_days,
            )
        res_5y.append(
            run_backtest(
                disp_name,
                sched_cache[base_name],
                panels,
                eval_dates_5y,
                initial_capital=initial_capital,
                fee_rate_one_way=fee_rate,
                lot_size=lot_size,
                rebalance_drift_threshold=drift_thr,
                min_commission_yuan=min_c,
            )
        )

    df_t2 = build_summary_table_df(
        res_5y, initial_capital=initial_capital, risk_free_rate=rf, annual_days=ann_days
    )
    md_t2 = _format_markdown_summary(df_t2)
    df_yr_ret, df_yr_dd = compute_yearly_return_and_dd(res_5y, initial_capital=initial_capital)
    md_yearly = _format_yearly_combined_md(df_yr_ret, df_yr_dd)

    # Save 5-year chart & Markdown report
    out_dir = ROOT_DIR / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_5y = plot_nav_and_drawdown(res_5y, out_dir / "etf_5y_curve.png", initial_capital=initial_capital)

    src_lines = [
        f"  - `{sym}`: source=`{info.get('source')}`, rows={info.get('rows')}, range=`{info.get('min_date')} ~ {info.get('max_date')}`"
        for sym, info in sync_info.items()
    ]
    report_path = out_dir / "etf_stress_test_report.md"
    report_md = "\n".join(
        [
            "# 小资金 A 股 ETF 实盘抗压体检报告（缓冲带 + 最低5元佣金 + 2022~2026 跨牛熊5年校验）",
            "",
            "- **策略参数**：严格保持 20日动量 / 20日均线 / 60日波动率 固定默认整数，零调参。",
            f"- **2 年评估区间**：`{eval_dates_2y[0].strftime('%Y-%m-%d')} ~ {eval_dates_2y[-1].strftime('%Y-%m-%d')}`（{len(eval_dates_2y)} 交易日）",
            f"- **5 年评估区间**：`{eval_dates_5y[0].strftime('%Y-%m-%d')} ~ {eval_dates_5y[-1].strftime('%Y-%m-%d')}`（{len(eval_dates_5y)} 交易日，热身起点 `{FETCH_START_5Y}`）",
            "- **数据缓存状态**：",
            *src_lines,
            "",
            "## 表 1：近 2 年小资金实盘压测表（10% 调仓缓冲带 & 最低 5 元佣金）",
            "",
            md_t1,
            "",
            "## 表 2：2022~2026 跨牛熊 5 年体检表",
            "",
            md_t2,
            "",
            "## 表 2 附表：2022~2026 分年度收益率 / 年内最大回撤（格式：`年度收益% / 年内MaxDD%`）",
            "",
            md_yearly,
            "",
            f"![2022-2026 5年净值与回撤对比图]({png_5y.name})",
            "",
        ]
    )
    report_path.write_text(report_md, encoding="utf-8")

    print("\n================ 表 1：近 2 年小资金实盘压测表 ================")
    print(md_t1)
    print("\n================ 表 2：2022~2026 跨牛熊 5 年体检表 ================")
    print(md_t2)
    print("\n================ 2022~2026 分年度收益 / 年内最大回撤 ================")
    print(md_yearly)
    print(f"\n报告已落盘：\n  - {report_path}\n  - {png_5y}")

    return {
        "df_t1": df_t1,
        "df_t2": df_t2,
        "df_yr_ret": df_yr_ret,
        "df_yr_dd": df_yr_dd,
        "report_path": report_path,
        "png_5y": png_5y,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ETF Small-Capital Stress Test & 5-Year Bear Market Audit")
    parser.add_argument("--refresh", action="store_true", help="Force re-fetch ETF data from remote APIs")
    parser.add_argument("--settings", default=str(DEFAULT_SETTINGS_PATH))
    args = parser.parse_args()
    run_stress_test_pipeline(settings_path=args.settings, force_refresh=args.refresh)


if __name__ == "__main__":
    main()
