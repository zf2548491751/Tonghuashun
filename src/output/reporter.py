"""
src/output/reporter.py — Terminal Summary Table, Markdown Report, CSV Export & Matplotlib Chart.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.output.metrics import (
    compute_drawdown_series,
    compute_quarterly_returns,
    compute_strategy_metrics,
)
from src.process.backtest_engine import BacktestResult


def _configure_chinese_font() -> None:
    """Configure Matplotlib to render Chinese labels cleanly on Windows/Linux without tofu boxes."""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def build_summary_table_df(
    results: list[BacktestResult],
    *,
    initial_capital: float = 10000.0,
    risk_free_rate: float = 0.02,
    annual_days: int = 250,
) -> pd.DataFrame:
    rows = [
        compute_strategy_metrics(
            r,
            initial_capital=initial_capital,
            risk_free_rate=risk_free_rate,
            annual_days=annual_days,
        )
        for r in results
    ]
    return pd.DataFrame(rows)


def _format_markdown_summary(summary_df: pd.DataFrame) -> str:
    lines = [
        "| 策略名称 | 总收益率(%) | 年化CAGR(%) | 最大回撤(%) | 夏普比率 | 卡玛比率 | 调仓次数 | 累计手续费(元) | 期末总资产(元) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_df.itertuples(index=False):
        lines.append(
            f"| {r.strategy_name} | {r.total_return_pct:+.2f}% | {r.cagr_pct:+.2f}% | "
            f"{r.max_drawdown_pct:.2f}% | {r.sharpe_ratio:.2f} | {r.calmar_ratio:.2f} | "
            f"{r.rebalance_count} | {r.total_fees:.2f} | ¥{r.final_asset:,.2f} |"
        )
    return "\n".join(lines)


def _format_markdown_quarterly(q_df: pd.DataFrame) -> str:
    cols = list(q_df.columns)
    lines = [
        "| 季度 | " + " | ".join(cols) + " |",
        "| :--- | " + " | ".join(":---:" for _ in cols) + " |",
    ]
    for q_label, row in q_df.iterrows():
        vals = [f"{v:+.2f}%" if pd.notna(v) else "—" for v in row]
        lines.append(f"| {q_label} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _generate_diagnosis(summary_df: pd.DataFrame, initial_capital: float) -> str:
    if summary_df.empty:
        return "暂无回测结果。"

    best_ret = summary_df.loc[summary_df["total_return_pct"].idxmax()]
    min_dd = summary_df.loc[summary_df["max_drawdown_pct"].idxmax()]  # closest to 0 (least negative)
    best_sharpe = summary_df.loc[summary_df["sharpe_ratio"].idxmax()]

    b1 = summary_df[summary_df["strategy_name"] == "基准1_沪深300死拿"]
    b2 = summary_df[summary_df["strategy_name"] == "基准2_四资产等权季平衡"]
    b1_ret = float(b1["total_return_pct"].iloc[0]) if not b1.empty else 0.0
    b2_ret = float(b2["total_return_pct"].iloc[0]) if not b2.empty else 0.0

    beat_both = summary_df[
        (~summary_df["strategy_name"].str.startswith("基准"))
        & (summary_df["total_return_pct"] > b1_ret)
        & (summary_df["total_return_pct"] > b2_ret)
    ]["strategy_name"].tolist()
    beat_txt = "、".join(beat_both) if beat_both else "暂无主动策略同时跑赢两条基准"

    max_fee_row = summary_df.loc[summary_df["total_fees"].idxmax()]
    max_fee_pct = (float(max_fee_row["total_fees"]) / float(initial_capital)) * 100.0

    return "\n".join(
        [
            f"- **收益冠军**：`{best_ret['strategy_name']}` 累计收益率 **{best_ret['total_return_pct']:+.2f}%**（年化 **{best_ret['cagr_pct']:+.2f}%**，期末资产 **¥{best_ret['final_asset']:,.2f}**）。",
            f"- **回撤控制最佳**：`{min_dd['strategy_name']}` 最大回撤仅 **{min_dd['max_drawdown_pct']:.2f}%**；风险调整后收益（夏普比率）最高为 `{best_sharpe['strategy_name']}`（夏普 **{best_sharpe['sharpe_ratio']:.2f}**，卡玛 **{best_sharpe['calmar_ratio']:.2f}**）。",
            f"- **跑赢双基准情况**：同时跑赢沪深300死拿（{b1_ret:+.2f}%）与四资产等权季平衡（{b2_ret:+.2f}%）的主动策略：{beat_txt}。",
            f"- **小资金摩擦成本体检**：全周期手续费最高的是 `{max_fee_row['strategy_name']}`，累计 **{max_fee_row['total_fees']:.2f} 元**（占初始本金 **{max_fee_pct:.2f}%**，共调仓 {int(max_fee_row['rebalance_count'])} 次），小资金 100 份整手取整与双边 0.1% 成本已完整计入。",
        ]
    )


def plot_nav_and_drawdown(
    results: list[BacktestResult],
    out_png: Path,
    *,
    initial_capital: float = 10000.0,
) -> Path:
    """Save 2-panel Matplotlib figure (top: normalized NAV curves, bottom: dynamic drawdown)."""
    _configure_chinese_font()
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 8.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    palette = ["#64748b", "#0ea5e9", "#f97316", "#eab308", "#10b981", "#8b5cf6", "#ef4444"]

    for idx, res in enumerate(results):
        color = palette[idx % len(palette)]
        is_main = res.strategy_name == "组合AB_动量+均线避险"
        is_bench = res.strategy_name.startswith("基准")
        lw = 2.6 if is_main else (1.5 if is_bench else 1.8)
        ls = "--" if is_bench else "-"

        ax1.plot(
            res.norm_nav_series.index,
            res.norm_nav_series.values,
            label=res.strategy_name,
            color=color,
            linewidth=lw,
            linestyle=ls,
        )
        dd_pct = compute_drawdown_series(res.nav_series) * 100.0
        ax2.plot(
            dd_pct.index,
            dd_pct.values,
            label=res.strategy_name,
            color=color,
            linewidth=lw * 0.85,
            linestyle=ls,
        )

    ax1.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax1.set_title("小资金 A 股 ETF 多资产轮动（2 年离线回测｜T+1 开盘价 + 100份取整 + 双边0.1%费率）", fontsize=13, fontweight="bold")
    ax1.set_ylabel("累计净值（起点 = 1.0000）", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", ncol=2, fontsize=9, frameon=True)

    ax2.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax2.set_ylabel("动态回撤 (%)", fontsize=10)
    ax2.set_xlabel("交易日期", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def export_all_outputs(
    results: list[BacktestResult],
    *,
    eval_start: str,
    eval_end: str,
    data_sync_info: dict[str, Any],
    output_dir: Path,
    initial_capital: float = 10000.0,
    risk_free_rate: float = 0.02,
    annual_days: int = 250,
) -> dict[str, Any]:
    """Export terminal table, Markdown report, daily normalized NAV CSV, and 2-panel PNG chart."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_df = build_summary_table_df(
        results,
        initial_capital=initial_capital,
        risk_free_rate=risk_free_rate,
        annual_days=annual_days,
    )
    q_df = compute_quarterly_returns(results, initial_capital=initial_capital)

    # 1. Export daily normalized NAV CSV (start normalized to 1.0000)
    nav_df = pd.DataFrame({r.strategy_name: r.norm_nav_series.round(4) for r in results})
    nav_df.index.name = "trade_date"
    nav_csv_path = output_dir / "etf_2y_nav.csv"
    nav_df.to_csv(nav_csv_path, encoding="utf-8-sig")

    # 2. Plot 2-panel NAV & Drawdown PNG
    png_path = plot_nav_and_drawdown(results, output_dir / "etf_2y_curve.png", initial_capital=initial_capital)

    # 3. Export Markdown Report
    md_summary = _format_markdown_summary(summary_df)
    md_quarterly = _format_markdown_quarterly(q_df)
    diagnosis = _generate_diagnosis(summary_df, initial_capital=initial_capital)

    src_lines = [
        f"  - `{sym}`: source=`{info.get('source')}`, rows={info.get('rows')}, range=`{info.get('min_date')} ~ {info.get('max_date')}`"
        for sym, info in data_sync_info.items()
    ]
    md_content = "\n".join(
        [
            "# 小资金 A 股 ETF 多资产轮动（2 年离线回测对比报告）",
            "",
            f"- **评估区间**：`{eval_start}` 至 `{eval_end}`（前约 4 个月仅作 20日/60日指标冷启动热身，不计收益）",
            f"- **撮合铁律**：初始本金 **¥{initial_capital:,.2f}**｜T 日收盘后仅用 `date <= T` 的 `close_hfq` 算信号｜T+1 日 `open_raw` 先卖后买｜100 份整数手向下取整｜单边 `0.05%`（双边 `0.1%`）费率",
            "- **数据来源与缓存状态**：",
            *src_lines,
            "",
            "## 一、核心收益与风控横向对比总表",
            "",
            md_summary,
            "",
            "## 二、按季度收益率拆解（%）",
            "",
            md_quarterly,
            "",
            "## 三、自动诊断结论",
            "",
            diagnosis,
            "",
            f"![净值与回撤对比图]({png_path.name})",
            "",
        ]
    )
    report_md_path = output_dir / "etf_2y_report.md"
    report_md_path.write_text(md_content, encoding="utf-8")

    return {
        "summary_df": summary_df,
        "quarterly_df": q_df,
        "report_md_path": report_md_path,
        "nav_csv_path": nav_csv_path,
        "curve_png_path": png_path,
        "md_summary": md_summary,
        "diagnosis": diagnosis,
    }
