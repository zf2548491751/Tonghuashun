"""
scripts/run_2y_backtest.py — One-Click 2-Year Offline A-Share ETF Rotation Backtest Entrypoint.

Usage:
    python scripts/run_2y_backtest.py
    python scripts/run_2y_backtest.py --refresh
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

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
from src.output.reporter import export_all_outputs
from src.process.backtest_engine import BacktestResult, run_backtest
from src.process.strategies import generate_strategy_signal_schedule

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_2y_backtest")

STRATEGY_ORDER: list[str] = [
    "基准1_沪深300死拿",
    "基准2_四资产等权季平衡",
    "方法A_20日动量轮动",
    "方法A_Top1参考",
    "方法B_20日均线防守",
    "方法C_60日低波平价",
    "组合AB_动量+均线避险",
]


def run_2y_pipeline(
    *,
    settings_path: str | Path = DEFAULT_SETTINGS_PATH,
    force_refresh: bool = False,
) -> dict:
    cfg = load_settings(settings_path)
    risk_symbols = [str(item["symbol"]) for item in cfg["universe"]["risk_assets"]]
    safe_symbol = str(cfg["universe"]["safe_haven"]["symbol"])
    all_symbols = risk_symbols + [safe_symbol]

    fetch_start = str(cfg["dates"]["fetch_start"])
    eval_start = str(cfg["dates"]["eval_start"])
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

    logger.info("Syncing ETF universe (%s) from %s ...", all_symbols, fetch_start)
    sync_info = sync_etf_universe_to_db(
        all_symbols,
        start_date=fetch_start,
        end_date=eval_end,
        db_path=db_path,
        min_request_interval_sec=min_interval,
        force_refresh=force_refresh,
    )

    conn = get_connection(db_path)
    try:
        panels = load_aligned_market_panels(conn, all_symbols, start_date=fetch_start, end_date=eval_end)
    finally:
        conn.close()

    all_dates = panels["close_hfq"].index
    if all_dates.empty:
        raise RuntimeError("No ETF historical bars loaded in SQLite; cannot run backtest.")

    eval_dates = all_dates[all_dates >= pd.Timestamp(eval_start)]
    if eval_dates.empty:
        raise RuntimeError(f"No trading dates found on or after eval_start={eval_start}.")

    actual_eval_start = eval_dates[0].strftime("%Y-%m-%d")
    actual_eval_end = eval_dates[-1].strftime("%Y-%m-%d")
    logger.info(
        "Running 2-year backtest over %d trading days (%s ~ %s)...",
        len(eval_dates),
        actual_eval_start,
        actual_eval_end,
    )

    results: list[BacktestResult] = []
    for strat_name in STRATEGY_ORDER:
        schedule = generate_strategy_signal_schedule(
            strat_name,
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
            strat_name,
            schedule,
            panels,
            eval_dates,
            initial_capital=initial_capital,
            fee_rate_one_way=fee_rate,
            lot_size=lot_size,
        )
        results.append(res)

    out = export_all_outputs(
        results,
        eval_start=actual_eval_start,
        eval_end=actual_eval_end,
        data_sync_info=sync_info,
        output_dir=ROOT_DIR / "data",
        initial_capital=initial_capital,
        risk_free_rate=rf,
        annual_days=ann_days,
    )

    print("\n================ 2 年 A 股 ETF 多策略回测横向对比总表 ================")
    print(f"评估区间：{actual_eval_start} ~ {actual_eval_end}（共 {len(eval_dates)} 个交易日）")
    print(out["md_summary"])
    print("\n【诊断结论】")
    print(out["diagnosis"])
    print(f"\n报告已落盘：\n  - {out['report_md_path']}\n  - {out['nav_csv_path']}\n  - {out['curve_png_path']}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="A-Share Small-Capital ETF 2-Year Offline Backtest")
    parser.add_argument("--refresh", action="store_true", help="Force re-fetch ETF data from remote APIs")
    parser.add_argument("--settings", default=str(DEFAULT_SETTINGS_PATH))
    args = parser.parse_args()
    run_2y_pipeline(settings_path=args.settings, force_refresh=args.refresh)


if __name__ == "__main__":
    main()
