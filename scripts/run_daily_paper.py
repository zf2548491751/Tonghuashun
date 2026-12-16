"""
scripts/run_daily_paper.py — Daily Post-Close ETF Paper Trading & WeChat Push Entrypoint.

Usage:
    python scripts/run_daily_paper.py --once        # Regular daily 19:00 BJ run (idempotent)
    python scripts/run_daily_paper.py --test        # Print & optionally push preview cards (ZERO writes to DB/dedup)
    python scripts/run_daily_paper.py --test --no-push  # Terminal preview only
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.db_manager import DEFAULT_SETTINGS_PATH, load_settings
from src.output.notifier import (
    dispatch_mobile_push,
    format_rebalance_card,
    format_weekly_paper_report,
)
from src.output.paper_db import DEFAULT_PAPER_DB_PATH
from src.output.paper_engine import run_daily_paper_cycle

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_daily_paper")
BJ_TZ = timezone(timedelta(hours=8))


def run_test_preview(*, send_push: bool = True) -> None:
    """
    Generate realistic preview samples of:
      1) Rebalance Signal Card (showing SELL, BUY, and 511360 uninvested defensive cash note — zero 0-share rows)
      2) Weekly Paper Report Card (comparing Account 1 Method C vs Account 2 Combo AB)
    Strictly ZERO writes to `etf_paper.db` or `notification_log`.
    """
    today_bj = datetime.now(BJ_TZ).strftime("%Y-%m-%d")

    reb_title, reb_body = format_rebalance_card(
        account_name="账户2·组合AB周频(低回撤对照)",
        signal_date=today_bj,
        sell_orders=[
            {"symbol": "510300", "side": "SELL", "est_shares": 1200, "ref_close_raw": 3.950},
        ],
        buy_orders=[
            {"symbol": "518880", "side": "BUY", "est_shares": 800, "ref_close_raw": 6.120},
        ],
        uninvested_safe_cash=5020.0,
        total_asset=10185.40,
    )

    wk_title, wk_body = format_weekly_paper_report(
        report_date=today_bj,
        account_summaries=[
            {
                "display_name": "账户1·方法C月频(主力)",
                "total_asset": 10342.80,
                "cash": 412.50,
                "cum_return_pct": 3.43,
                "max_dd_pct": -1.85,
                "positions_desc": ["黄金ETF 600份", "沪深300ETF 700份", "纳指ETF 1300份", "创业板ETF 500份"],
                "rebalanced_this_week": False,
                "rebalance_count": 1,
                "total_fees": 20.00,
            },
            {
                "display_name": "账户2·组合AB周频(低回撤对照)",
                "total_asset": 10185.40,
                "cash": 5210.40,
                "cum_return_pct": 1.85,
                "max_dd_pct": -1.12,
                "positions_desc": ["黄金ETF 800份"],
                "rebalanced_this_week": True,
                "rebalance_count": 2,
                "total_fees": 25.00,
            },
        ],
    )

    print("\n================ [样稿 1：调仓信号卡片预览] ================")
    print(reb_title)
    print(reb_body)
    print("============================================================")

    print("\n================ [样稿 2：每周五晚纸面周报预览] ================")
    print(wk_title)
    print(wk_body)
    print("================================================================")

    if send_push:
        r1 = dispatch_mobile_push(f"[预览] {reb_title}", reb_body)
        r2 = dispatch_mobile_push(f"[预览] {wk_title}", wk_body)
        print("Push dispatch results:", {"rebalance_preview": r1, "weekly_preview": r2})
    else:
        print("(--no-push set; skipped mobile push dispatch)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily Post-Close A-Share ETF Paper Trading Runner")
    parser.add_argument("--once", action="store_true", help="Run one idempotent daily paper trading pass")
    parser.add_argument("--test", action="store_true", help="Print & optionally send preview cards (no DB writes)")
    parser.add_argument("--no-push", action="store_true", help="Disable mobile push dispatch")
    parser.add_argument("--date", default=None, help="Override target Beijing date YYYY-MM-DD (default: today)")
    parser.add_argument("--db", default=str(DEFAULT_PAPER_DB_PATH))
    parser.add_argument("--settings", default=str(DEFAULT_SETTINGS_PATH))
    args = parser.parse_args()

    if args.test:
        run_test_preview(send_push=not args.no_push)
        return

    cfg = load_settings(args.settings)
    risk_symbols = [str(item["symbol"]) for item in cfg["universe"]["risk_assets"]]
    safe_symbol = str(cfg["universe"]["safe_haven"]["symbol"])

    res = run_daily_paper_cycle(
        today_bj=args.date,
        db_path=args.db,
        risk_symbols=risk_symbols,
        safe_symbol=safe_symbol,
        sync_remote=True,
        send_push=not args.no_push,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
