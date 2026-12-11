#!/usr/bin/env python
"""用真实指数交易日反查节假日表, 并维护 ``Chinese_special_holiday.txt`` 的覆盖元数据.

思路
----
节假日表记的是「工作日里的休市日」, 这个信息没法从行情"正向"读出来, 但可以
**反向核对**::

    A 股交易日 = 工作日 − 休市日

拿一根从不缺失的宽基指数的日行情, 把「工作日」和「有行情的日子」做差, 就得到
这段区间内**真实**的休市日集合, 再和文件比对:

* ``漏录``: 行情显示没交易, 文件里也没有 → 将来会把它当成交易日 → **必须补**
* ``多余``: 文件说休市, 但行情显示那天有交易 → **必须删** (默认拒绝自动删)

行情天然滞后于国务院公告, 所以本工具不负责"预知明年假期", 它的作用是
**让遗漏在行情到达后自动被发现并修好**. 提前录入的那部分靠文件头 ``coverage``
声明, 脚本只负责把 ``verified`` (已被行情核对到的日期) 往后推, 并在能够确定时
把 ``coverage`` 往前推.

数据源
------
``--source csindex`` (默认, 无需凭据, 适合 GitHub Actions)
    中证指数官网 ``csindex-home/perf/index-perf`` 接口.

    ⚠️ 这个接口有一个坑: 请求的 ``startDate`` 如果本身不是交易日, 会被**回显**
    成一条假数据 (例如从 2026-05-01 起请求, 会得到一条 20260501 的记录).
    本脚本固定前后各加 ``--pad-days`` 天 padding, 再丢弃可信窗口外的行,
    假影因此永远落在窗口外; 另外还会显式丢掉 ``== startDate`` 的首行兜底.

``--source bench_basic_data`` (本地, 需要数据库)
    ``intern.bench_basic_data`` (MySQL). 注意该表存在整行重复, 已用 ``DISTINCT``.
    凭据只从 ``.env`` / 环境变量读, 不落盘, 不打印.

用法
----
::

    python scripts/update_calendar.py                          # 只看差异 (dry-run)
    python scripts/update_calendar.py --write                   # 写回文件
    python scripts/update_calendar.py --check                   # 有差异则退出码 1
    python scripts/update_calendar.py --source bench_basic_data # 用数据库核对

退出码
------
* ``0``: 无差异 / 已按预期写入
* ``1``: ``--check`` 且发现差异
* ``2``: 发现疑似行情缺口 (加 ``--force`` 可越过)
* ``3``: 需要删除节假日但没给 ``--allow-deletions``
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import utils  # noqa: E402  (必须在 sys.path 调整之后)

assert Path(utils.__file__).resolve().parent == REPO_ROOT, (
    f"加载到了别的 utils: {utils.__file__}; 请确认没有别的同名模块抢占 sys.path"
)

#: 一个"正常"的连续休市最多几天 (春节+调休最长约 6 个工作日), 超过就怀疑是数据缺口
MAX_PLAUSIBLE_GAP = 10

#: 中证接口的起止日期若是非交易日会被回显, 用 padding 把假影推到可信窗口之外
PADDING_DAYS = 10

CSINDEX_URL = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
CSINDEX_UA = "nav_interval_metric-calendar/1.0 (+https://github.com/)"


def _csindex_date(date: np.datetime64) -> str:
    """datetime64 -> 中证接口要的 YYYYMMDD."""
    return str(np.datetime64(date, "D")).replace("-", "")


def _parse_csindex_dates(values: Iterable[str]) -> np.ndarray:
    """中证接口返回 YYYYMMDD, 必须显式指定格式 (numpy 直接转型会解出乱码日期)."""
    return pd.to_datetime(list(values), format="%Y%m%d").values.astype("M8[D]")


def _csindex_traded(row: dict) -> bool:
    """中证对部分休市日会返回 ``tradingVol=0 / open=NaN`` 的占位行 (如 2018-06-18).

    真实交易日成交量总是 > 0, 所以拿成交量当"是否真成交"的门槛.
    """
    volume = row.get("tradingVol")
    if volume is None or (isinstance(volume, float) and pd.isna(volume)):
        close = row.get("close")
        return close is not None and not pd.isna(close) and float(close) > 0
    return float(volume) > 0

HEADER_TEMPLATE = """\
# nav_interval_metric 交易日历 (法定休市日)
#
# 只记录「工作日中的休市日」: 周末休市由 pd.date_range(freq="B") 排除.
# 换行用 LF, 编码 UTF-8 (不带 BOM), 一行一个 YYYY-MM-DD, 升序.
#
# 本文件由 scripts/update_calendar.py 生成, 不要手改.
# 唯一的例外是 coverage: 想在行情到达之前预置下一年假期时,
# 手工把 coverage 的终点提前挪到下一年年底 (脚本只会往前推, 不会后退).
#
# coverage: {coverage_begin}..{coverage_end}   声明: 这段区间内没有未录入的休市日
# verified: {verified}   事实: 这一天之前已被真实行情核对过
# source: {source}
"""


@dataclass
class CalendarDiff:
    """文件与真实行情之间的差异."""

    begin: np.datetime64
    end: np.datetime64
    missing_holidays: list[np.datetime64] = field(default_factory=list)
    extra_holidays: list[np.datetime64] = field(default_factory=list)
    suspicious: list[tuple[np.datetime64, np.datetime64]] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.missing_holidays and not self.extra_holidays

    def describe(self) -> str:
        lines = [f"核对区间 {self.begin} .. {self.end}"]
        if self.missing_holidays:
            lines.append(f"漏录 {len(self.missing_holidays)} 天 (行情显示休市, 表里没有):")
            lines += [f"  + {d}" for d in self.missing_holidays]
        if self.extra_holidays:
            lines.append(f"多余 {len(self.extra_holidays)} 天 (行情显示有交易, 表里标了休市):")
            lines += [f"  - {d}" for d in self.extra_holidays]
        for start, stop in self.suspicious:
            lines.append(f"  ! 疑似行情缺口 {start} .. {stop} (连续无数据, 未自动处理)")
        if self.clean:
            lines.append("无差异")
        return "\n".join(lines)


# ---------------------------------------------------------------- 纯逻辑部分


def weekdays_between(begin: np.datetime64, end: np.datetime64) -> np.ndarray:
    """区间内的工作日 (含端点)."""
    if begin > end:
        return np.array([], dtype="datetime64[D]")
    return pd.date_range(begin, end, freq="B").values.astype("datetime64[D]")


def diff_calendar(
    holidays: Iterable[np.datetime64],
    trading_days: Iterable[np.datetime64],
    begin: np.datetime64,
    end: np.datetime64,
) -> CalendarDiff:
    """比对「文件里的休市日」与「行情里的交易日」.

    只在 ``[begin, end]`` 内比对 —— 这个区间必须已被行情完整覆盖, 否则行情没到的
    日子会被误判成"休市".
    """
    begin = np.datetime64(begin, "D")
    end = np.datetime64(end, "D")
    weekdays = weekdays_between(begin, end)
    trading = np.intersect1d(
        np.unique(np.asarray(list(trading_days), dtype="datetime64[D]")), weekdays
    )
    holiday_arr = np.unique(np.asarray(list(holidays), dtype="datetime64[D]"))

    silent = np.setdiff1d(weekdays, trading)  # 工作日但行情里没有 -> 休市
    diff = CalendarDiff(begin=begin, end=end)
    diff.extra_holidays = [d for d in holiday_arr if np.isin(d, trading)]
    diff.missing_holidays = [d for d in silent if not np.isin(d, holiday_arr)]

    # 连续缺失太长 -> 更像行情缺口而不是假期, 单独报出来给人看
    positions = np.searchsorted(weekdays, silent)
    runs: list[tuple[np.datetime64, np.datetime64]] = []
    for index, day in enumerate(silent):
        if index == 0 or positions[index] != positions[index - 1] + 1:
            runs.append((day, day))
        else:
            runs[-1] = (runs[-1][0], day)
    diff.suspicious = [
        (start, stop)
        for start, stop in runs
        if int(np.searchsorted(weekdays, stop) - np.searchsorted(weekdays, start)) + 1
        > MAX_PLAUSIBLE_GAP
    ]
    return diff


def quantize_verified(verified: np.datetime64) -> np.datetime64:
    """把 verified 向下取到「上一个月末」.

    目的: ``verified`` 如果逐日推进, 每天跑一次自动更新就会每天产生一个提交;
    取到月末后一年只变 12 次, 而信息量几乎不损 (日历是年/季度级别的产物).
    """
    month_start = np.datetime64(verified, "M").astype("M8[D]")
    return month_start - np.timedelta64(1, "D")


def complete_coverage_end(verified: np.datetime64) -> np.datetime64:
    """给定"行情核对到哪天", 推出可以声明覆盖到哪一年的年底.

    只有这一年的最后一个工作日都已被行情覆盖, 才敢把覆盖声明推进到年底.
    """
    """给定"行情核对到哪天", 推出可以声明覆盖到哪一年的年底.

    只有这一年的最后一个工作日都已被行情覆盖, 才敢把覆盖声明推进到年底.
    """
    verified = np.datetime64(verified, "D")
    year = np.datetime64(str(verified.astype("datetime64[Y]")))
    year_end = (year + np.timedelta64(1, "Y")).astype("M8[D]") - np.timedelta64(1, "D")
    last_weekday = pd.date_range(year.astype("M8[D]"), year_end, freq="B")[-1].date()
    if verified >= np.datetime64(last_weekday):
        return year_end
    return (year.astype("M8[D]") - np.timedelta64(1, "D"))


def render_calendar(
    holidays: Iterable[np.datetime64],
    coverage_begin: np.datetime64,
    coverage_end: np.datetime64,
    verified: np.datetime64,
    source: str,
) -> str:
    """生成文件内容 (头部 + 升序去重的休市日)."""
    dates = sorted({str(np.datetime64(d, "D")) for d in holidays})
    header = HEADER_TEMPLATE.format(
        coverage_begin=coverage_begin,
        coverage_end=coverage_end,
        verified=verified,
        source=source,
    )
    return header + "\n".join(dates) + "\n"


# ---------------------------------------------------------------- 数据源


def _http_json(url: str, params: dict, attempts: int = 3, timeout: int = 30) -> dict:
    try:
        import requests
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("--source csindex 需要 requests: pip install requests") from exc

    error: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            response = requests.get(
                url, params=params, timeout=timeout, headers={"User-Agent": CSINDEX_UA}
            )
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # noqa: BLE001 - 网络/解析问题统一重试
            error = exc
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    raise SystemExit(f"拉取 {url} 失败 ({params}): {error}")


def fetch_csindex_trading_days(
    codes: Sequence[str], begin: np.datetime64, end: np.datetime64
) -> tuple[np.ndarray, str]:
    """从中证指数官网取交易日 (无凭据, 可在 GitHub Actions 里跑)."""
    request_begin = np.datetime64(begin, "D") - np.timedelta64(PADDING_DAYS, "D")
    request_end = np.datetime64(end, "D") + np.timedelta64(PADDING_DAYS, "D")
    collected: list[np.datetime64] = []

    for code in codes:
        payload = _http_json(
            CSINDEX_URL,
            {
                "indexCode": code.split(".")[0],
                "startDate": _csindex_date(request_begin),
                "endDate": _csindex_date(request_end),
            },
        )
        rows = payload.get("data") or []
        if not rows:
            raise SystemExit(f"中证接口对 {code} 返回空数据 ({payload.get('msg')!r})")
        placeholders = [r["tradeDate"] for r in rows if not _csindex_traded(r)]
        if placeholders:
            print(
                f"[warn] {code} 有 {len(placeholders)} 天零成交量占位行 (休市日), 已忽略: "
                f"{placeholders[:10]}"
            )
            rows = [r for r in rows if _csindex_traded(r)]
        dates = _parse_csindex_dates(r["tradeDate"] for r in rows)
        # 兜底: startDate 不是交易日时会被回显成一条假数据, 显式丢掉
        if dates.size and dates[0] == request_begin:
            dates = dates[1:]
        collected.extend(dates.tolist())

    dates = np.unique(np.array(collected, dtype="M8[D]"))
    weekend = dates[pd.to_datetime(dates).weekday >= 5]
    if weekend.size:
        print(f"[warn] 行情里出现周末日期 {len(weekend)} 天, 已忽略: {[str(d) for d in weekend[:5]]}")
        dates = np.setdiff1d(dates, weekend)
    # 只保留可信窗口内的数据, padding 段一律丢弃
    dates = dates[(dates >= begin) & (dates <= end)]
    if dates.size == 0:
        raise SystemExit(f"中证接口在 {begin}..{end} 没有 {'/'.join(codes)} 的有效行情")
    source = f"csindex.com.cn {'/'.join(codes)}"
    return dates, source


def _find_env_file(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        return path if path.exists() else None
    override = os.environ.get("NAV_INTERVAL_METRIC_ENV_FILE")
    if override and Path(override).expanduser().exists():
        return Path(override).expanduser().resolve()
    for candidate in (REPO_ROOT / ".env", REPO_ROOT.parent / ".env", Path.cwd() / ".env"):
        if candidate.exists():
            return candidate
    return None


def db_config(env_file: Optional[str]) -> dict[str, str]:
    """凭据来源: 进程环境变量优先, 其次 .env. 只返回必要的键, 不打印值."""
    config = {
        "host": os.environ.get("SQL_HOST", ""),
        "user": os.environ.get("SQL_USER", "") or "dev",
        "password": os.environ.get("SQL_PASSWORDS", ""),
    }
    path = _find_env_file(env_file)
    if path is not None:
        try:
            from dotenv import dotenv_values
        except ImportError:  # 没装 python-dotenv 时手工解析
            values = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip('"').strip("'")
        else:
            values = dotenv_values(path)
        config["host"] = config["host"] or (values.get("SQL_HOST") or "")
        if not os.environ.get("SQL_USER"):
            config["user"] = values.get("SQL_USER") or config["user"]
        config["password"] = config["password"] or (values.get("SQL_PASSWORDS") or "")

    missing = [key for key in ("host", "password") if not config.get(key)]
    if missing:
        raise SystemExit(
            "缺少数据库凭据: "
            + ", ".join("SQL_" + key.upper() for key in missing)
            + "\n请用 --env-file 指到含 SQL_HOST/SQL_PASSWORDS 的 .env, "
            "或改用 --source csindex (无需凭据)."
        )
    return config


def fetch_bench_trading_days(
    codes: Sequence[str], begin: np.datetime64, end: np.datetime64, env_file: Optional[str]
) -> tuple[np.ndarray, str]:
    """从 ``intern.bench_basic_data`` 取交易日 (只读单条 SELECT)."""
    try:
        import sqlalchemy
        from sqlalchemy.engine import URL
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("需要 sqlalchemy + pymysql: pip install sqlalchemy pymysql") from exc

    config = db_config(env_file)
    engine = sqlalchemy.create_engine(
        URL.create(
            "mysql+pymysql",
            username=config["user"],
            password=config["password"],
            host=config["host"],
            port=3306,
            database="intern",
            query={"charset": "utf8mb4"},
        ),
        pool_pre_ping=True,
    )
    placeholders = ", ".join(f":c{i}" for i in range(len(codes)))
    statement = sqlalchemy.text(
        f"SELECT DISTINCT `date` FROM bench_basic_data "
        f"WHERE code IN ({placeholders}) AND `date` BETWEEN :begin AND :end ORDER BY `date`"
    )
    params = {f"c{i}": code for i, code in enumerate(codes)}
    params.update({"begin": str(begin), "end": str(end)})
    with engine.connect() as connection:
        rows = connection.execute(statement, params).scalars().all()

    dates = np.array([str(d) for d in rows], dtype="M8[D]")
    if dates.size == 0:
        raise SystemExit(f"bench_basic_data 在 {begin}..{end} 没有 {'/'.join(codes)} 的行情")
    source = f"intern.bench_basic_data {'/'.join(codes)}"
    return dates, source


# ---------------------------------------------------------------- 主流程


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用真实指数交易日核对/补录节假日表",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source",
        default="csindex",
        choices=["csindex", "bench_basic_data"],
        help="行情来源, 缺省 csindex (无需凭据)",
    )
    parser.add_argument(
        "--code",
        action="append",
        default=None,
        metavar="CODE",
        help="指数代码, 可重复; 缺省 000905.SH (中证500)",
    )
    parser.add_argument("--env-file", default=None, help="含 SQL_HOST/SQL_PASSWORDS 的 .env")
    parser.add_argument("--from-year", type=int, default=2015, help="核对起始年份, 缺省 2015")
    parser.add_argument("--until", default=None, help="核对截止日, 缺省=今天")
    parser.add_argument("--write", action="store_true", help="写回节假日表")
    parser.add_argument("--check", action="store_true", help="有差异时退出码 1")
    parser.add_argument("--force", action="store_true", help="忽略'疑似行情缺口'的告警")
    parser.add_argument(
        "--allow-deletions",
        action="store_true",
        help="允许从表里删除节假日 (默认拒绝: 删除需要人工确认)",
    )
    parser.add_argument(
        "--verified-exact",
        action="store_true",
        help="verified 写精确日期而非上一个月末 (默认取整以免自动提交过于频繁)",
    )
    parser.add_argument("--calendar", default=None, help="节假日表路径, 缺省用 utils 的定位规则")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    codes = args.code or ["000905.SH"]

    if args.calendar:
        os.environ[utils.CALENDAR_ENV_VAR] = args.calendar
    calendar_file = utils.calendar_path()
    holidays, coverage = utils._load_calendar()
    holidays = list(holidays)

    begin = np.datetime64(f"{args.from_year}-01-01")
    requested_end = np.datetime64(args.until) if args.until else np.datetime64(
        pd.Timestamp.today().normalize().date()
    )
    fetch = fetch_csindex_trading_days if args.source == "csindex" else (
        lambda c, b, e: fetch_bench_trading_days(c, b, e, args.env_file)
    )
    trading, source = fetch(codes, begin, requested_end)

    # 行情没覆盖的区段一律不参与比对, 否则会被误判成"休市"
    end = min(requested_end, np.datetime64(trading[-1], "D"))
    data_begin = max(begin, np.datetime64(trading[0], "D"))
    if data_begin > begin:
        print(f"[warn] 行情从 {trading[0]} 开始, {begin}..{data_begin} 无法核对, 跳过")
    if end < requested_end:
        print(f"[warn] 行情只到 {trading[-1]}, 核对区间截断到 {end}")
    begin = data_begin

    diff = diff_calendar(holidays, trading, begin, end)
    print(f"节假日表 {calendar_file}")
    print(f"行情来源 {source}")
    print(diff.describe())

    if args.check and not diff.clean:
        return 1
    if diff.suspicious and not args.force:
        print(
            f"\n[error] 发现 {len(diff.suspicious)} 段疑似行情缺口, 可能是数据源本身缺失, "
            "不是假期.\n        确认无误后加 --force 重跑."
        )
        return 2
    if diff.extra_holidays and not args.allow_deletions:
        print(
            f"\n[error] 有 {len(diff.extra_holidays)} 天需要从节假日表里删除, "
            "这往往是历史误录, 需要人工确认.\n        确认后加 --allow-deletions 重跑."
        )
        return 3

    if diff.clean:
        print("\n节假日表与行情一致.")
    else:
        extra = {str(d) for d in diff.extra_holidays}
        merged = sorted(
            {str(np.datetime64(d, "D")) for d in holidays} - extra
            | {str(d) for d in diff.missing_holidays}
        )
        print(f"\n合并后 {len(merged)} 条 (原有 {len(holidays)} 条)")
        _per_year_table(merged)
        holidays = [np.datetime64(d) for d in merged]

    if not args.write:
        print("\n(dry-run) 确认无误后加 --write 写回")
        return 0

    _write(holidays, coverage, end, source, exact=args.verified_exact)
    return 0


def _per_year_table(dates: Iterable[str]) -> None:
    dates = list(dates)
    if not dates:
        return
    # 不用 resample("YE"): 那个别名 pandas 2.2 才有, 而 pandas 2.1 是最后一个
    # 支持 Python 3.9 的版本, 父仓也可能还在旧 pandas 上。
    counts = pd.Series(pd.to_datetime(dates).year).value_counts().sort_index()
    print("\n逐年休市日: " + ", ".join(f"{year}={int(n)}" for year, n in counts.items()))


def write_lf(path: Path, text: str) -> None:
    """按 LF 写盘.

    不能用 ``Path.write_text(..., newline="\\n")``: 那个参数是 Python 3.10 才加的,
    而本仓声称支持 3.9; 也不能不指定 newline —— Windows 上会把 LF 翻成 CRLF,
    让 ``git diff`` 整篇变红 (日历表是要人看 diff 的)。
    """
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _write(
    holidays: Sequence[np.datetime64],
    coverage: utils.CalendarCoverage,
    verified: np.datetime64,
    source: str,
    exact: bool = False,
) -> None:
    stored = np.datetime64(verified, "D") if exact else quantize_verified(verified)
    auto_end = complete_coverage_end(verified)
    coverage_end = max(np.datetime64(coverage.end), auto_end)
    text = render_calendar(holidays, coverage.begin, coverage_end, stored, source)
    write_lf(utils.calendar_path(), text)
    utils.clear_calendar_cache()
    print(
        f"\n已写入 {utils.calendar_path()}: {len(set(map(str, holidays)))} 条, "
        f"coverage {coverage.begin}..{coverage_end}, verified {stored}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
