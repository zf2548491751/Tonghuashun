"""
src/output/notifier.py — Mobile Push Notifier (PushPlus / Bark) & Plain-Chinese ETF Templates.

Hard Red-Line Compliance:
- NEVER hardcodes secrets; reads PUSHPLUS_TOKEN and BARK_PUSH_URL strictly from environment
  (with Windows HKCU\\Environment fallback for local CLI testing).
- Strictly deduplicated by `notification_log` (event_date, event_type, account_id).
"""
from __future__ import annotations

import logging
import os
import sqlite3
from typing import Any

import requests

from src.output.paper_db import has_notification_been_sent, record_notification_sent

logger = logging.getLogger(__name__)
PUSHPLUS_API_URL = "https://www.pushplus.plus/send"

ETF_NAME_MAP: dict[str, str] = {
    "510300": "沪深300ETF",
    "159915": "创业板ETF",
    "513100": "纳指ETF",
    "518880": "黄金ETF",
    "511360": "短融ETF",
}


def _get_env_with_windows_fallback(var_name: str) -> str:
    val = os.environ.get(var_name, "")
    if val:
        return val
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
                reg_val, _ = winreg.QueryValueEx(key, var_name)
                if reg_val:
                    return str(reg_val)
        except OSError:
            pass
    return ""


def dispatch_mobile_push(
    title: str,
    body: str,
    *,
    bark_url: str | None = None,
    pushplus_token: str | None = None,
    timeout: int = 12,
) -> dict[str, bool]:
    """
    Send push notification to configured PushPlus and/or Bark channels.
    Returns {} cleanly without error if neither env var is set.
    """
    eff_bark = (bark_url if bark_url is not None else _get_env_with_windows_fallback("BARK_PUSH_URL")).strip()
    eff_pp = (pushplus_token if pushplus_token is not None else _get_env_with_windows_fallback("PUSHPLUS_TOKEN")).strip()

    results: dict[str, bool] = {}

    if eff_bark:
        try:
            resp = requests.post(
                eff_bark,
                json={"title": title, "body": body, "group": "ETF纸面跟盘"},
                timeout=timeout,
            )
            ok = 200 <= resp.status_code < 300
            results["bark"] = ok
            if not ok:
                logger.warning("Bark push HTTP %d: %s", resp.status_code, resp.text[:120])
        except requests.RequestException as exc:
            logger.warning("Bark push failed: %s", exc)
            results["bark"] = False

    if eff_pp:
        try:
            resp = requests.post(
                PUSHPLUS_API_URL,
                json={"token": eff_pp, "title": title, "content": body, "template": "txt"},
                timeout=timeout,
            )
            ok = 200 <= resp.status_code < 300
            if ok:
                try:
                    ok = int(resp.json().get("code", 200)) == 200
                except ValueError:
                    pass
            results["pushplus"] = ok
            if not ok:
                logger.warning("PushPlus push HTTP %d: %s", resp.status_code, resp.text[:120])
        except requests.RequestException as exc:
            logger.warning("PushPlus push failed: %s", exc)
            results["pushplus"] = False

    return results


def format_rebalance_card(
    *,
    account_name: str,
    signal_date: str,
    sell_orders: list[dict[str, Any]],
    buy_orders: list[dict[str, Any]],
    uninvested_safe_cash: float = 0.0,
    total_asset: float = 10000.0,
) -> tuple[str, str]:
    """
    Build ultra-concise plain-Chinese Rebalance Signal Card.
    Never displays 0-share orders; clearly notes uninvested defensive cash (e.g. 511360 < 1 lot).
    """
    title = f"🔔 ETF调仓信号｜{account_name}（{signal_date}盘后）"
    lines: list[str] = [
        f"账户：{account_name}（当前资产 ¥{total_asset:,.2f}）",
        f"信号日：{signal_date} 收盘后触发（已通过 10% 权重缓冲带校验）",
    ]

    if sell_orders:
        s_parts = [
            f"{ETF_NAME_MAP.get(o['symbol'], o['symbol'])}({o['symbol']}) 卖 {int(o['est_shares'])} 份(参考价 {float(o['ref_close_raw']):.3f})"
            for o in sell_orders
            if int(o.get("est_shares", 0)) > 0
        ]
        if s_parts:
            lines.append("卖出：" + "；".join(s_parts))
    else:
        lines.append("卖出：无")

    if buy_orders:
        b_parts = [
            f"{ETF_NAME_MAP.get(o['symbol'], o['symbol'])}({o['symbol']}) 买 {int(o['est_shares'])} 份(参考价 {float(o['ref_close_raw']):.3f})"
            for o in buy_orders
            if int(o.get("est_shares", 0)) > 0
        ]
        if b_parts:
            lines.append("买入：" + "；".join(b_parts))
        else:
            lines.append("买入：无（全部转入现金避险）")
    else:
        lines.append("买入：无（全部转入现金避险）")

    if uninvested_safe_cash >= 100.0:
        lines.append(
            f"避险现金：约 ¥{uninvested_safe_cash:,.0f}（短融ETF单手超额，自动保留现金/实盘可做国债逆回购）"
        )

    lines.append("操作提示：请于次一交易日 9:30 开盘前后先卖后买（纸面库将在次日盘后按真实开盘价自动结算）。")
    return title, "\n".join(lines)


def format_weekly_paper_report(
    *,
    report_date: str,
    account_summaries: list[dict[str, Any]],
) -> tuple[str, str]:
    """
    Build concise Friday (or week's last trading day) 19:00 Beijing Paper Trading Weekly Report.
    """
    title = f"📊 ETF纸面周报｜{report_date} 双账户净值与持仓"
    lines: list[str] = [f"【ETF 纸面跟盘周报｜截至 {report_date} 收盘】"]

    for s in account_summaries:
        pos_list = s.get("positions_desc") or ["空仓/现金"]
        reb_txt = "本周有调仓" if s.get("rebalanced_this_week") else "本周静默(未触发/缓冲带拦截)"
        lines.append("")
        lines.append(
            f"▪ {s['display_name']}：资产 ¥{s['total_asset']:,.2f}｜"
            f"累计 {s['cum_return_pct']:+.2f}%｜最大回撤 {s['max_dd_pct']:.2f}%"
        )
        lines.append(f"  持仓：{'、'.join(pos_list)}｜现金 ¥{s['cash']:,.2f}")
        lines.append(f"  本周动态：{reb_txt}｜累计调仓 {s['rebalance_count']} 次｜累计佣金 ¥{s['total_fees']:.2f}")

    return title, "\n".join(lines)


def send_dedup_notification(
    conn: sqlite3.Connection,
    *,
    event_date: str,
    event_type: str,
    account_id: str,
    title: str,
    body: str,
    dry_run: bool = False,
) -> bool:
    """
    Send push notification with strict SQLite `notification_log` deduplication.
    In `dry_run=True` (--test) mode, NEVER writes to `notification_log`.
    """
    if not dry_run and has_notification_been_sent(conn, event_date, event_type, account_id):
        logger.info("Skipping duplicate %s notification for %s (%s).", event_type, account_id, event_date)
        return False

    res = dispatch_mobile_push(title, body)
    sent_ok = any(res.values())
    if not dry_run and sent_ok:
        record_notification_sent(conn, event_date, event_type, account_id, title, res)
    return sent_ok
