"""交易日历与曲线指标工具.

交易日历 = 「工作日 − 中国法定休市日」. 休市日数据源是仓库根目录的
``Chinese_special_holiday.txt``: **只记工作日里的休市日**, 周末休市由
``pd.date_range(freq="B")`` 排除 (沪深历史上周末从不交易).

文件头部带有两行元数据, 用于区分"声明覆盖"与"事实核对"::

    # coverage: 2015-01-01..2026-12-31   ← 声明: 这段区间内没有未录入的休市日
    # verified: 2026-06-05               ← 事实: 这一天之前已被真实行情核对过

``coverage`` 是**告警边界**: 超出它去算交易日会 ``warnings.warn``
(``strict=True`` 时抛 ``CalendarCoverageError``), 这样"忘了更新日历"就变成
一条可见告警, 而不是把节假日悄悄当成交易日.

``verified`` 只是事实记录 (由 ``scripts/update_calendar.py`` 用
``intern.bench_basic_data`` 的指数行情反查得出), 不触发告警——行情天然滞后于
日历声明, 拿它告警只会变成噪音.

两个键都由 ``scripts/update_calendar.py`` 维护, 格式变化时只需改 ``_parse_calendar_header``.
"""

import os
import re
import warnings
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

__all__ = [
    "CalendarCoverage",
    "CalendarCoverageError",
    "calendar_path",
    "clear_calendar_cache",
    "get_calendar_coverage",
    "generate_trading_date",
    "drawdown_stats",
    "curve_analysis",
]

CALENDAR_FILENAME = "Chinese_special_holiday.txt"
CALENDAR_ENV_VAR = "NAV_INTERVAL_METRIC_CALENDAR"

#: 日历下界: 节假日表从 2015-01-01 起录, 第一个工作日是 2015-01-04
CALENDAR_FLOOR = np.datetime64("2015-01-04")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# 头部元数据后面允许跟人类注释, 所以不锚定行尾
_COVERAGE_RE = re.compile(
    r"^coverage:\s*(\d{4}-\d{2}-\d{2})\s*\.\.\s*(\d{4}-\d{2}-\d{2})\b"
)
_VERIFIED_RE = re.compile(r"^verified:\s*(\d{4}-\d{2}-\d{2})\b")


class CalendarCoverageError(ValueError):
    """请求的日期超出节假日表的声明覆盖范围."""


class CalendarCoverage(NamedTuple):
    """节假日表的覆盖元数据.

    attributes:
        begin: 声明覆盖的起点 (含)
        end: 声明覆盖的终点 (含), 即"这之前我都录全了"
        verified: 最后一个被真实行情核对过的日期, 未知时 ``None``
        path: 节假日表路径
        declared: 文件里是否带有 ``# coverage`` 头部 (旧格式文件为 ``False``)
    """

    begin: np.datetime64
    end: np.datetime64
    verified: Optional[np.datetime64]
    path: str
    declared: bool = True

    @property
    def as_of(self) -> np.datetime64:
        """这个日历"最靠得住"的日期: 有核对记录就用它, 否则用声明终点."""
        return self.end if self.verified is None else self.verified

    def covers(self, date: np.datetime64) -> bool:
        return self.begin <= date <= self.end

    def difference(self, date: np.datetime64) -> Optional[int]:
        """返回 ``date`` 越过覆盖终点的天数, 在覆盖内返回 ``None``."""
        if date <= self.end:
            return None
        return int((date - self.end).astype("timedelta64[D]").astype(int))

    def describe(self) -> str:
        verified = "未核对" if self.verified is None else str(self.verified)
        return (
            f"交易日历 {self.begin}..{self.end} (verified={verified}) "
            f"来源 {self.path}"
        )

    def __repr__(self) -> str:
        return (
            f"CalendarCoverage(begin={self.begin}, end={self.end}, "
            f"verified={self.verified}, declared={self.declared})"
        )


def calendar_path() -> Path:
    """节假日表路径; 可用 ``NAV_INTERVAL_METRIC_CALENDAR`` 环境变量覆盖."""
    override = os.environ.get(CALENDAR_ENV_VAR)
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parent / CALENDAR_FILENAME


def _parse_calendar(text: str, path: str) -> Tuple[NDArray[np.datetime64], CalendarCoverage]:
    """解析节假日表: ``#`` 开头是元数据/注释, 其余每行一个 ``YYYY-MM-DD``."""
    holidays: list[str] = []
    coverage_begin = coverage_end = verified = None

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = line.lstrip("#").strip()
            if match := _COVERAGE_RE.match(body):
                coverage_begin, coverage_end = match.groups()
            elif match := _VERIFIED_RE.match(body):
                verified = match.group(1)
            continue
        if not _DATE_RE.match(line):
            raise ValueError(f"{path}:{lineno}: 无法解析的行 {line!r}, 期望 YYYY-MM-DD")
        holidays.append(line)

    if not holidays:
        raise ValueError(f"{path}: 节假日表为空")

    dates = np.array(holidays, dtype="datetime64[D]")
    _, counts = np.unique(dates, return_counts=True)
    if dates.size != counts.size:
        duplicated = sorted({str(d) for d, n in zip(np.unique(dates), counts) if n > 1})
        raise ValueError(f"{path}: 存在重复日期 {duplicated}")

    dates = np.sort(dates)
    if coverage_begin is None or coverage_end is None:
        # 旧格式 (无头部): 只能按实际数据推一个保守下界, 不告警
        coverage_begin = str(dates[0])
        coverage_end = str(dates.astype("datetime64[Y]").max() + np.timedelta64(1, "Y") - np.timedelta64(1, "D"))
        declared = False
    else:
        declared = True

    coverage = CalendarCoverage(
        begin=np.datetime64(coverage_begin),
        end=np.datetime64(coverage_end),
        verified=None if verified is None else np.datetime64(verified),
        path=path,
        declared=declared,
    )
    coverage = coverage._replace(begin=min(coverage.begin, dates[0]))
    return dates, coverage


@lru_cache(maxsize=8)
def _load_calendar_cached(path: str, mtime: float) -> Tuple[NDArray[np.datetime64], CalendarCoverage]:
    text = Path(path).read_text(encoding="utf-8-sig")
    return _parse_calendar(text, path)


def _load_calendar() -> Tuple[NDArray[np.datetime64], CalendarCoverage]:
    """读取节假日表 (按 path+mtime 缓存, 文件被重写后自动失效)."""
    path = calendar_path()
    try:
        mtime = path.stat().st_mtime
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"找不到节假日表 {path}; 可用环境变量 {CALENDAR_ENV_VAR} 指定其他路径"
        ) from exc
    return _load_calendar_cached(str(path), mtime)


def clear_calendar_cache() -> None:
    """清空日历缓存 (测试与"刚改完文件"的场景用)."""
    _load_calendar_cached.cache_clear()
    _build_calendar.cache_clear()


def get_calendar_coverage() -> CalendarCoverage:
    """当前节假日表的覆盖元数据."""
    return _load_calendar()[1]


def _warn_coverage(coverage: CalendarCoverage, begin: np.datetime64, end: np.datetime64) -> None:
    late = coverage.difference(end)
    if late is not None:
        warnings.warn(
            f"请求的交易日历到 {end}, 但节假日表只声明覆盖到 {coverage.end} "
            f"(超出 {late} 天); 这段时间内法定休市日会被当成交易日导致周/月锚点偏移. "
            f"请更新 {coverage.path} (可用 scripts/update_calendar.py).",
            UserWarning,
            stacklevel=3,
        )
    if begin < coverage.begin:
        warnings.warn(
            f"请求的交易日历从 {begin} 开始, 早于节假日表覆盖起点 {coverage.begin}; "
            f"这段区间的交易日不可信.",
            UserWarning,
            stacklevel=3,
        )


@lru_cache(maxsize=64)
def _build_calendar(
    begin: np.datetime64, end: np.datetime64, path: str, mtime: float
) -> Tuple[NDArray[np.datetime64], NDArray[np.datetime64]]:
    """实际构造日历; ``(path, mtime)`` 让缓存随文件更新而失效."""
    holidays = _load_calendar_cached(path, mtime)[0]

    working = pd.date_range(begin, end, freq="B").values.astype("datetime64[D]")
    trading = np.setdiff1d(working, holidays)
    if trading.size:
        # 每周最后一个交易日: 周五休市则自动落到周四, 整周休市则整周不出现
        weekly = (
            pd.Series(trading)
            .groupby(pd.PeriodIndex(pd.to_datetime(trading), freq="W"))
            .max()
            .to_numpy(dtype="datetime64[D]")
        )
        weekly = weekly[~np.isnat(weekly)]
    else:
        weekly = trading

    trading.setflags(write=False)
    weekly.setflags(write=False)
    return trading, weekly


def generate_trading_date(
    begin_date: np.datetime64 = CALENDAR_FLOOR,
    end_date: Optional[np.datetime64] = None,
    *,
    strict: bool = False,
) -> Tuple[NDArray[np.datetime64], NDArray[np.datetime64]]:
    """生成交易日序列与周度锚点.

    params:
        begin_date: 起始日期 (含), 不早于 2015-01-04
        end_date: 结束日期 (含), ``None`` 表示调用当天 (不再是 import 时刻)
        strict: 超出节假日表声明覆盖范围时抛 ``CalendarCoverageError`` 而非告警
    return:
        (交易日, 每周最后一个交易日)

    首/末周可能是"截至 ``end_date`` 的当周最后交易日", 即当前未走完的那一周.
    返回的数组是只读的, 请勿原地修改 (缓存共享).
    """
    if end_date is None:
        end_date = np.datetime64(pd.Timestamp.today().normalize().date())
    begin_date = np.datetime64(begin_date, "D")
    end_date = np.datetime64(end_date, "D")

    if begin_date < CALENDAR_FLOOR:
        raise ValueError(
            f"交易日历起始 {begin_date} 早于系统下界 {CALENDAR_FLOOR}, 仅支持 2015-01-04 以后"
        )
    if begin_date >= end_date:
        raise ValueError(f"begin_date({begin_date}) 必须早于 end_date({end_date})")

    path = calendar_path()
    try:
        mtime = path.stat().st_mtime
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"找不到节假日表 {path}; 可用环境变量 {CALENDAR_ENV_VAR} 指定其他路径"
        ) from exc
    _, coverage = _load_calendar_cached(str(path), mtime)
    if strict and (coverage.difference(end_date) is not None or begin_date < coverage.begin):
        raise CalendarCoverageError(
            f"请求区间 {begin_date}..{end_date} 超出节假日表覆盖 {coverage.begin}..{coverage.end}"
        )
    _warn_coverage(coverage, begin_date, end_date)

    return _build_calendar(begin_date, end_date, str(path), mtime)


def drawdown_stats(
    nav: np.ndarray, date: np.ndarray
) -> Tuple[Optional[NDArray[np.float64]], pd.DataFrame]:
    assert len(nav) == len(date), "nav和date长度不一致, 请检查bench_data是否更新"
    cummax = np.maximum.accumulate(nav)
    drawdown = (nav - cummax) / cummax
    if drawdown.min() == 0:
        return None, pd.DataFrame()
    drawdown_infos = []
    idx = 0
    while idx < len(drawdown) - 1:
        if drawdown[idx] < 0:
            drawdown_info = {}
            drawdown_info["drawdown_start_date"] = date[idx - 1]
            drawdown_info["max_drawdown"] = drawdown[idx]
            drawdown_info["max_drawdown_date"] = date[idx]
            while drawdown[idx] < 0:
                if drawdown[idx] < drawdown_info["max_drawdown"]:
                    drawdown_info["max_drawdown"] = drawdown[idx]
                    drawdown_info["max_drawdown_date"] = date[idx]
                if idx == len(drawdown) - 1:
                    break
                idx += 1
            drawdown_info["drawdown_end_date"] = date[idx]
            drawdown_infos.append(drawdown_info)
        else:
            idx += 1
    if drawdown[-1] < 0:
        drawdown_infos[-1]["drawdown_end_date"] = np.datetime64("NaT")

    drawdown_infos = pd.DataFrame(drawdown_infos)
    drawdown_infos["max_drawdown_days"] = (
        drawdown_infos["max_drawdown_date"] - drawdown_infos["drawdown_start_date"]
    )
    drawdown_infos["drawdown_fix_days"] = (
        drawdown_infos["drawdown_end_date"] - drawdown_infos["max_drawdown_date"]
    )
    return (
        drawdown,
        drawdown_infos[
            [
                "max_drawdown",
                "drawdown_start_date",
                "max_drawdown_date",
                "max_drawdown_days",
                "drawdown_end_date",
                "drawdown_fix_days",
            ]
        ],
    )


def calculate_karma_ratio(annual_return: float, max_drawdown: float) -> float:
    if max_drawdown == 0:
        return np.inf
    return annual_return / (-1 * max_drawdown)


def curve_analysis(
    nav: NDArray[np.float64],
    date: NDArray[np.datetime64],
    risk_free_rate: float = 0.02,
) -> dict[str, float]:
    assert nav.ndim == 1, "nav维度不为1"
    assert np.isnan(nav).sum() == 0, "nav中有nan"
    assert len(nav) > 2, "nav不足两条, 无法计算"
    result = {"区间收益率": nav[-1] / nav[0] - 1}
    result["年化收益率"] = (1 + result["区间收益率"]) ** (
        365 / (date[-1] - date[0]).astype("timedelta64[D]").astype(int)
    ) - 1
    rtn = np.log(nav[1:] / nav[:-1])
    result["区间波动率"] = np.std(rtn, ddof=1)
    result["年化波动率"] = result["区间波动率"] * np.sqrt(
        len(rtn) * 365 / (date[-1] - date[1]).astype("timedelta64[D]").astype(int)
    )
    result["夏普比率"] = (result["年化收益率"] - risk_free_rate) / result["年化波动率"]
    cummax = np.maximum.accumulate(nav)
    result["最大回撤"] = np.min((nav - cummax) / cummax)
    result["卡玛比率"] = calculate_karma_ratio(result["年化收益率"], result["最大回撤"])
    return result
