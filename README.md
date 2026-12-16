# 小资金 A 股 ETF 多资产轮动量化系统（离线回测 + 云端纸面跟盘）

> 详细战略定调、实证结论与操作红线请先阅读 [PROJECT_CONTEXT.md](./PROJECT_CONTEXT.md) 与 [AGENTS.md](./AGENTS.md)。

## 1. 环境准备（独立 Python 3.12）

```powershell
conda create -p E:\conda_envs\etf_quant python=3.12 -y
& 'E:\conda_envs\etf_quant\python.exe' -m pip install akshare baostock pandas numpy matplotlib pytest pyyaml requests
```

## 2. 常用本地命令速查

```powershell
# 1. 运行全部单元测试
& 'E:\conda_envs\etf_quant\python.exe' -m pytest -v

# 2. 预览调仓卡片与周五周报样稿（不改写账本与去重标记）
& 'E:\conda_envs\etf_quant\python.exe' scripts/run_daily_paper.py --test --no-push
& 'E:\conda_envs\etf_quant\python.exe' scripts/run_daily_paper.py --test

# 3. 执行一次本地盘后纸面跟盘（自动判断交易日、增量拉数、T+1撮合、更新净值与推送）
& 'E:\conda_envs\etf_quant\python.exe' scripts/run_daily_paper.py --once

# 4. 离线历史回测（2 年 / 5 年压测 / 双核对比）
& 'E:\conda_envs\etf_quant\python.exe' scripts/run_2y_backtest.py
& 'E:\conda_envs\etf_quant\python.exe' scripts/run_stress_test.py
& 'E:\conda_envs\etf_quant\python.exe' scripts/run_dual_core_test.py
```

## 3. GitHub Actions 云端自动化配置

工作流定义在 `.github/workflows/etf_paper_tracker.yml`（每个周一至周五 `11:00 UTC` = **北京时间 19:00** 自动运行）：

1. **配置 GitHub Secrets**（仓库 `Settings -> Secrets and variables -> Actions`，至少配置一项即可）：
   - `PUSHPLUS_TOKEN`：PushPlus 微信推送 Token
   - `BARK_PUSH_URL`：Bark iOS 推送完整 URL
2. **数据持久化**：
   - 实时纸面库 `data/etf_paper.db` 永不提交进 Git 历史（已由 `.gitignore` 严格忽略），每次运行通过 GitHub Release `live-db` 自动下载与覆写上传；每周五自动向 `db-backups` 归档一份 12 周滚动快照。
3. **60 天防休眠提醒**：
   - GitHub 会在仓库连续 **60 天无新 commit** 时自动暂停定时 Workflow；建议每 1~2 个月在 GitHub Actions 页面点击一次 `Enable workflow` 或提交一次文档更新以保持定时任务活跃。
