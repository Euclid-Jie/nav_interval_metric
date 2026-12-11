# nav_interval_metric

一个用于净值序列指标计算的轻量工具集，当前支持：

- 净值曲线规范化（自动识别周频/日频，校准到交易日）
- 区间收益率、区间年化、波动率、最大回撤、夏普、卡玛等指标计算
- 交易日历（工作日 − 法定休市日），带覆盖边界校验与自动核对脚本

适合以 Git submodule 的方式集成到上层项目中，也可直接作为独立脚本运行。

## 目录结构

```
nav_interval_metric/
├─ nav_metric.py                  # 核心类：NavMetric、IntervalReturnETC
├─ utils.py                       # 交易日历、曲线分析、回撤工具
├─ Chinese_special_holiday.txt    # 节假日表（交易日历的数据源）
├─ scripts/update_calendar.py     # 用真实指数行情反查/补录节假日表
├─ scripts/sync_official_holidays.py  # 用官方公告预置下一年 + 覆盖期体检
├─ test_nav_metric.py             # 指标计算测试
├─ test_calendar_snapshot.py      # 交易日历快照测试（历史事实金标准）
├─ test_update_calendar.py        # 更新脚本的纯逻辑测试
└─ test_sync_official_holidays.py  # 公告解析 / 合并 / 覆盖体检测试
```

## 环境依赖

- Python 3.9+（代码里用了 `dict[str, float]` 这类内建泛型注解）
- numpy, pandas
- 可选：`requests`（`--source csindex`）、`sqlalchemy` + `pymysql`（`--source bench_basic_data`）、`pytest`（跑测试）

```powershell
python -m pip install -U numpy pandas
python -m pip install -U pytest requests      # 想跑测试 / 用中证数据源时
```

## 交易日历与节假日维护

### 日历怎么来的

> A 股交易日 = 工作日 − 法定休市日

`Chinese_special_holiday.txt` **只记录工作日里的休市日**（周末休市由 `freq="B"` 排除，
沪深历史上周末从不交易）。文件头部有两行元数据：

```
# coverage: 2015-01-01..2026-12-31   声明: 这段区间内没有未录入的休市日
# verified: 2026-11-30               事实: 这一天之前已被真实行情核对过
```

- **`coverage` 是告警边界。** 超出它去算交易日会 `warnings.warn`（`strict=True` 时抛
  `CalendarCoverageError`）。有这道闸，"忘了更新日历"会变成一条可见告警，而不是把
  节假日悄悄当成交易日、把周/月锚点整体搞偏。
- **`verified` 只是事实记录**，由 `scripts/update_calendar.py` 用真实指数行情反查得出，
  不触发告警（行情天然滞后于国务院公告，拿它告警只会变成噪音）。

### 在代码里怎么问

```python
import numpy as np
from utils import TradingCalendar   # 父仓用 submodule 时：from nav_interval_metric.utils import ...

cal = TradingCalendar()                       # 缺省 = 全量覆盖区间
cal.is_trading(np.datetime64("2027-01-01"))   # False（元旦）
cal.next(np.datetime64("2026-12-31"))         # 2027-01-04
cal.prev(np.datetime64("2027-01-04"))         # 2026-12-31
cal.nth_in_week(np.datetime64("2026-03-04"), 2)   # 2026-03-03 —— 本周第二个交易日
cal.week_days(np.datetime64("2027-02-10"))    # 春节整周休市 -> 空数组
cal.is_tentative(np.datetime64("2028-01-03")) # True，已超出 coverage
```

### 自动核对 / 补录

```powershell
# 只看差异（dry-run）
python scripts/update_calendar.py

# 写回文件，同时推进 verified / coverage
python scripts/update_calendar.py --write

# 适合流水线：有差异就退出码 1
python scripts/update_calendar.py --check
```

原理：拿一根从不缺失的宽基指数日行情，把「工作日」和「有行情的日子」做差，得到这段
区间内**真实**的休市日集合，再和文件比对——`漏录` 必须补，`多余` 默认拒绝自动删
（删除通常是历史误录，需要人工确认 `--allow-deletions`）。

数据源：

| `--source` | 需要凭据 | 覆盖 | 说明 |
|---|---|---|---|
| `csindex`（默认） | 否 | 2015 至今 | `www.csindex.com.cn` 公开接口，GitHub Actions 里可直接跑 |
| `bench_basic_data` | 是 | 2018 至今 | 自建库 `intern.bench_basic_data`，凭据只从 `.env` / 环境变量读 |

两个坑已经在脚本里处理掉了，改脚本时别退回去：

1. **中证接口会回显非交易日的 `startDate`**。从 2026-05-01 起请求，会得到一条 `20260501`
   的记录。脚本固定前后各加 `--pad-days`（默认 10 天）padding，再丢弃可信窗口外的行。
2. **中证接口对个别休市日返回零成交量占位行**（实测 `2018-06-18` 端午：
   `tradingVol=0, open=NaN`）。脚本用成交量 > 0 作为"真成交"的门槛。

### 为什么这一步在 CI 里

节假日表被多个父仓共用，谁都不该为它单独跑脚本。`.github/workflows/update-holiday.yml`
每天（北京时间 09:10）跑**两条互补的链路**：

| 链路 | 方向 | 数据源 | 动哪一行 |
|---|---|---|---|
| `update_calendar.py` | 往回看 | csindex 000905 日行情 | `verified`（+补录漏掉的休市日） |
| `sync_official_holidays.py` | 往前看 | 上交所《年度休市安排》 | `coverage`（+预置下一年休市日） |

- 日历没变 → 什么都不做（所以不会每天产生提交）
- 发现有漏录的休市日 → 自动补录、跑测试、提交并推送，然后触发
  `deploy-holiday.yml` 部署到 Zeus

`verified` 默认向下取到**上一个月末**再写盘（`--verified-exact` 可关掉），否则"已核对
到哪天"每天都会变，会天天产生一个空提交。

> 注意：用 `GITHUB_TOKEN` 推的提交不会触发其他 workflow（防递归），所以
> `update-holiday.yml` 里是显式 `uses: ./.github/workflows/deploy-holiday.yml`，
> 不是靠 push 事件级联。

### 新一年的假期怎么办

**行情只能核对已经发生过的日子**：新年一开始，中证行情当然还没有，所以「
`update_calendar.py` 会自动补录」这件事对**未来**完全不成立。如果不管，`coverage`
一到年底，所有父仓推算未来锚点时就会整套变成 tentative（`open_calendar_web` 里表现为
产品开放日全部打上"待定"）。

所以有第二条链路 `scripts/sync_official_holidays.py`，它走**正向预置**：

```
休市日 ⊇ (官方公布的放假区间 ∩ 工作日)
```

```powershell
# 只体检（不联网）：coverage 离今天不足 60 天就退出码 1
python scripts/sync_official_holidays.py --check-coverage

# 预置下一年（目标年份缺省 = coverage 终点的下一年）
python scripts/sync_official_holidays.py            # 只看差异
python scripts/sync_official_holidays.py --write    # 写回

# 国务院通知发布更早，但没有固定地址，所以得手动指页面
python scripts/sync_official_holidays.py \
  --notice-url https://www.gov.cn/zhengce/content/202611/content_7085101.htm --write
```

两个数据源，按「谁先发布用谁」排序：

| 源 | 发布节奏 | 语义 | 说明 |
|---|---|---|---|
| `sse` 上交所《年度休市安排》 | 每年 12 月下旬 | **市场休市**（终值） | 页面地址固定，CI 用它，无需人工 |
| `statecouncil` 国务院办公厅通知 | 每年 11 月上旬 | 放假安排（**下界**） | 早一个多月，但地址不固定，需 `--notice-url` |

为什么国务院源只能当下界：**「放假」不等于「休市」**。已知反例是 2024 年除夕
（2024-02-09）—— 国务院只写"鼓励弹性休假"，沪深交易所却实际休市了。所以
`sync_official_holidays.py` 只做**增**（add-only）：表里已有、公告没提的日子一律保留，
只把它们列出来供人核对。

> 2024-02-09（除夕）这个"公告没有、行情确认有"的先例由
> `test_sync_official_holidays.py` 钉住，改合并逻辑时会立刻变红。

写盘时 `verified` 和 `source` **一概不动** —— 那两行归 `update_calendar.py` 管。两个脚本
都只把 `coverage` 往前推（`max`），所以在同一次 CI 里连续跑不会互相拆台。

解析结果先过一道合理性闸门（7 个节日条目齐不齐、工作日休市日是否落在 14~25 天、
春节是否有 ≥3 个工作日休假），不过关就**拒绝写盘**并退出码 3 —— 把可疑数据声明成
`coverage` 事实，比不更新危险得多。

## 作为 Submodule 集成

在你的主仓库中添加本仓库为子模块（将 `<repo-url>` 替换为实际地址）：

```powershell
git submodule add <repo-url> nav_interval_metric
git submodule update --init --recursive
```

更新子模块到最新提交：

```powershell
cd nav_interval_metric
git fetch; git checkout <target-commit-or-branch>
cd ../..
git add nav_interval_metric        # 在主仓库提交子模块指针更新
git commit -m "chore: bump nav_interval_metric"
```

移除子模块（可选）：

```powershell
git rm -f nav_interval_metric
# 再清理 .git/config 与 .gitmodules 里相关段落（如存在）
```

### 导入方式

推荐的写法是把子模块当包导入：

```python
from nav_interval_metric.nav_metric import NavMetric, IntervalReturnETC
from nav_interval_metric.utils import generate_trading_date
```

`nav_metric.py` 里保留了 `try: from .utils import ...` 的相对导入，兼容直接把它当
顶层模块用（`sys.path.append("path/to/nav_interval_metric")` 后 `from nav_metric import
NavMetric`）的老写法。**新代码请用包导入**：工作区里存在多份同名 `utils.py`
（例如 `nav_analysis/utils.py` 也定义了 `generate_trading_date`），顶层导入有串味的风险。

## 数据格式要求

- CSV 至少包含以下列：
  - `日期`：能被 `pandas.to_datetime` 解析的日期
  - `累计净值`：数值型净值
- 仅支持 2020-01-01 及以后的数据；更早数据会被自动截断。
- 若存在缺失交易日的净值：
  - 默认静默 `dropna`（只保留与交易日历对齐上的点）；
  - `ffillna=True` 时对缺失做前向填充，并给出 `warnings.warn`。

## 快速上手

```python
from pathlib import Path
import numpy as np
import pandas as pd
from nav_metric import NavMetric, IntervalReturnETC

nav_data_path = Path(r"data/SAHC74_合骥睿源2000增强1号.csv")
nav_df = pd.read_csv(nav_data_path)
nav_df["日期"] = pd.to_datetime(nav_df["日期"])

metric = NavMetric(
    name=nav_data_path.stem,
    nav=nav_df["累计净值"].to_numpy(dtype=np.float64),
    date=nav_df["日期"].to_numpy(dtype="datetime64[D]"),
    # freq=None 表示自动识别（日/周）；也可手动指定 "D" 或 "W"
    # ffillna=True 可在出现缺失时前向填充
)
print(metric, metric.as_of, metric.trading_calendar_coverage)

intervals = [
    IntervalReturnETC("年收益", np.datetime64("2024-12-31"), np.datetime64("2025-09-30")),
    IntervalReturnETC("季度收益", np.datetime64("2025-06-30"), np.datetime64("2025-09-30")),
]
for result in metric.calculate_interval_return(intervals):
    print(result.as_dict())        # 已带 as_of
```

仓库根目录还有一个自包含的示例（不依赖任何 CSV，直接造一条净值序列）：

```powershell
python nav_metric.py
```

## API 概览

### `utils`

- `generate_trading_date(begin_date=2015-01-04, end_date=None, *, strict=False)`
  - 返回 `(交易日, 每周最后一个交易日)`，两个 `datetime64[D]` 只读数组
  - `end_date=None` 表示**调用当天**（不是 import 时刻）
  - 超出节假日表 `coverage` 时告警；`strict=True` 抛 `CalendarCoverageError`
  - 首/末周可能是"截至 `end_date` 的当周最后交易日"
- `class TradingCalendar(begin=None, end=None, *, strict=False)` —— **随机访问视图**
  - 构造即快照：缺省区间是 `CALENDAR_FLOOR..coverage.end`；数组仍是缓存只读的
  - `is_trading(d)` / `next(d, inclusive=False)` / `prev(d, inclusive=False)` —— 都是二分，O(log n)
  - `week_days(d)` —— `d` 所在 ISO 周（周一~周日）的全部交易日；整周休市时返回**空数组**
  - `nth_in_week(d, n)` —— 「每周第 n 个交易日」，`n` 为负则从周末倒着数
  - `is_tentative(d)` —— `d` 是否超出 `coverage`（下游据此打"待定"标记）
  - `between(begin, end)` / `count(begin, end)` / `days` / `weekly` / `first` / `last`
  - 超出构造区间的查询返回 `None`，不会静默跑到别处去

  > 父仓**不要再自己在外面包一层**。`generate_trading_date` 是「区间 → 数组」的接口，
  > 而开放日/估值日推算真正要问的是「这天开不开市」「本周第几个交易日」。
  > 以前每个父仓都得重写一遍这层，且 `tentative` 的语义两边各写一份。
- `get_calendar_coverage() -> CalendarCoverage`
  - 字段 `begin / end / verified / path / declared`，以及 `covers(date)`、`difference(date)`、`describe()`
- `calendar_path()` / `clear_calendar_cache()`
  - 环境变量 `NAV_INTERVAL_METRIC_CALENDAR` 可指向另一份日历（父仓换市场时用）
- `curve_analysis(nav, date, risk_free_rate=0.02) -> dict[str, float]`
- `drawdown_stats(nav, date) -> (drawdown, DataFrame)`

### `nav_metric`

- `class IntervalReturnETC(NamedTuple)`
  - 字段：`name`, `start_date`, `end_date`, `interval_return`, `interval_annual_return`,
    `interval_annual_vol`, `interval_MDD`, `interval_sharpe`, `interval_karma`, `as_of`
  - `update(...)` 返回新实例；`as_dict()` 铺平成 dict（日期转字符串，带 `as_of`）
- `class NavMetric(name, nav, date, freq=None, ffillna=False)`
  - 属性：`nav`, `date`, `begin_date`, `end_date`, `freq`, `base_metric_dict`,
    `as_of`, `trading_calendar_coverage`, `calendar_verified`
  - `calculate_interval_return(intervals) -> list[IntervalReturnETC]`
    - 区间落在净值范围外、或端点不在净值序列里时，指标留 `NaN`，但 `as_of` 一定填上
  - 实现要点：频率自动识别——与交易日重合度 ≥ 0.9 视为日频，否则周频
