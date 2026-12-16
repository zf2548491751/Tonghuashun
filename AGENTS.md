# AGENTS.md — 本地编程 AI 操作规范与硬红线（A 股 ETF 量化项目）

> 在修改本仓库任何代码前，请先阅读 [PROJECT_CONTEXT.md](./PROJECT_CONTEXT.md) 了解阶段 1 实证定调、锁定参数、三层架构与分阶段路线图。

---

## 1. 绝对不可逾越的 6 条硬红线

1. **严禁跨项目污染与混用 Python 环境**：
   - 本项目严格限定于 `E:\Pycharm\Tonghuashun`，**严禁**读取、修改或污染用户原有的 NBA 量化仓库（`E:\Pycharm\Gaming`）及原有 Python 3.10 环境（`E:\conda_envs\aedrl`）。
   - 本项目固定使用独立 Python 3.12 环境：**`E:\conda_envs\etf_quant\python.exe`**。
2. **严禁泄露密钥或提交数据库与运行大产物**：
   - 严禁在任何受 Git 跟踪的文件（含 `.md` / `.py` / `.yaml` / `.yml`）中写入明文 `PUSHPLUS_TOKEN`、`BARK_PUSH_URL` 或其他敏感凭证；所有密钥必须通过环境变量或 GitHub Secrets 注入。
   - 严禁将 `data/*.db`、`data/*.db-wal`、`data/*.db-shm`、`data/*.db.bak*`、`data/*.csv`、`data/*.png`、`data/*.md` 等运行产物提交进 Git 历史。
3. **严禁破坏离线回测库与实时纸面库的物理隔离**：
   - 离线历史回测库 `data/etf_market.db` 与后续阶段 2 实时纸面库 `data/etf_paper.db` 必须**严格物理隔离**。
   - 严禁向实时纸面库写入离线回测数据或单元测试假数据（单测必须使用内存或 `tmp_path` 临时目录）。
4. **严禁引入未来函数与复权/不复权混用**：
   - 所有策略信号必须在 T 日收盘后严格截断 `date <= T` 计算，**统一在 T+1 日开盘价 `open_raw` 先卖后买成交**；严禁使用 T 日收盘价穿越成交。
   - 计算涨跌幅、动量、均线、波动率等指标**只能使用后复权价（`close_hfq`）**；计算 100 份整数手买入量、手续费、现金余额与每日资产估值**只能使用不复权价（`open_raw` / `close_raw`）**。
5. **严禁过拟合调参、破坏锁定规则或接入自动真钱交易**：
   - 未经用户明确指令，**严禁**对 2022~2026 历史样本做网格搜索调参（保持 20 日动量 / 20 日均线 / 60 日波动率不变）。
   - **严禁**将 `组合AB` 降频至双周频或月频（已在 2022 熊市证伪会暴亏 -40%~-44%）；**严禁**擅自移除 `10%` 权重缓冲带。
   - **严禁**接入任何券商自动真钱下单接口（同花顺/QMT/Ptrade 自动实盘下单均在禁止之列）。
6. **严禁高频暴力爬取或绕过数据源反爬机制**：
   - 免费行情接口请求间隔必须 `>= 0.5s` 且优先读取本地 SQLite 缓存。
   - 遇东方财富/第三方接口限流、断连或校验门，**只能优雅降级至 BaoStock / 新浪或跳过**，严禁编写绕过/破解脚本。

---

## 2. 每次修改代码的 4 步交付闭环

1. **全量回归测试**：运行 `& 'E:\conda_envs\etf_quant\python.exe' -m pytest -v`，确保现有全部测试（当前 **7/7**）100% 通过；若新增核心策略、风控或撮合逻辑，必须同步补充对应的单元测试。
2. **忽略规则与敏感信息自检**：检查 `.gitignore` 生效状态（若已初始化 Git 则执行 `git status` 与 `git diff`），确认无 `.db*` / `.csv` / `.png` 产物、无明文密钥混入。
3. **同步更新变更日志**：若涉及策略规则、撮合引擎、数据源、云端调度或核心模块改动，必须在 `PROJECT_CONTEXT.md` 第 6 节【变更日志】顶部按日期倒序追加一行记录。
4. **按需提交推送**：仅在测试全绿且用户明确要求提交/推送时，才执行 `git commit` 与 `git push`。

---

## 3. 常用只读与测试命令速查

```powershell
# 1. 运行全量单元测试（当前 7/7 PASSED）
& 'E:\conda_envs\etf_quant\python.exe' -m pytest -v

# 2. 运行近 2 年离线回测（优先复用本地 data/etf_market.db；加 --refresh 强制更新）
& 'E:\conda_envs\etf_quant\python.exe' scripts/run_2y_backtest.py

# 3. 运行近 2 年小资金压测 + 2022~2026 跨牛熊 5 年体检
& 'E:\conda_envs\etf_quant\python.exe' scripts/run_stress_test.py

# 4. 运行降频省佣金 + 双核拼接双费率对比（纯读本地缓存，零网络请求）
& 'E:\conda_envs\etf_quant\python.exe' scripts/run_dual_core_test.py
```
