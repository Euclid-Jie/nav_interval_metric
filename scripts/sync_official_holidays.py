#!/usr/bin/env python
"""把「下一年的休市安排」提前预置进节假日表, 并体检覆盖期。

为什么需要这个脚本
------------------
``update_calendar.py`` 是**反向核对**: 拿真实行情反推休市日, 天然滞后一个交易日。
它保证历史不错, 但回答不了"明年 1 月 4 日算不算交易日"—— 行情还没到。
覆盖期一到年底, 下游所有"推算未来"的逻辑就整套变成 tentative。

本脚本走**正向预置**::

    休市日 ⊇ (官方公布的放假区间 ∩ 工作日)

数据源按「谁先发布用谁」排序:

``sse`` (上交所《年度休市安排》)
    唯一直接给出**市场**休市日的源, 语义最准。每年 12 月下旬发布下一年安排
    (2026 年的通知发布于 2025-12-22)。页面地址固定、无需搜索, 拿到即是终值。

``statecouncil`` (国务院办公厅《部分节假日安排的通知》)
    每年 11 月上旬发布, 比交易所早一个多月, 但**语义是"放假"不是"休市"**。
    绝大多数年份两者重合, 已知例外是 2024 年除夕 (2024-02-09): 国务院只
    "鼓励弹性休假", 交易所却实际休市。所以这个源只当**下界**。

于是两个源都只做"增"(add-only): 表里已有、官方公告没提的日子一律保留。
那种日子通常已经被行情核对过 (2024-02-09 就是), 删掉等于把真的改错。

``coverage`` 会推进到目标年份的 12 月 31 日; ``verified`` 与 ``source`` 一概不动
—— 那两行归 ``update_calendar.py`` 管, 这里只是把"声明"往前挪。

用法
----
::

    python scripts/sync_official_holidays.py                 # 只看差异 (dry-run)
    python scripts/sync_official_holidays.py --write          # 写回文件
    python scripts/sync_official_holidays.py --year 2027      # 指定年份
    python scripts/sync_official_holidays.py --source sse     # 只用交易所源
    python scripts/sync_official_holidays.py --check-coverage # 只做覆盖体检

退出码
------
* ``0``: 成功 (可能已写入), 或该年份公告尚未发布 (属于正常等待)
* ``1``: ``--check-coverage`` 且覆盖期已进入告警窗口
* ``2``: 拉取/解析失败
* ``3``: 解析结果没通过合理性检查 (拒绝把可疑数据写进表)
"""

from __future__ import annotations

import argparse
import html as html_module
import os
import re
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import utils  # noqa: E402  (必须在 sys.path 调整之后)
import update_calendar as uc  # noqa: E402  (共用 render_calendar / write_lf / weekdays_between)

write_lf = uc.write_lf

assert Path(utils.__file__).resolve().parent == REPO_ROOT, (
    f"加载到了别的 utils: {utils.__file__}; 请确认没有别的同名模块抢占 sys.path"
)

#: 上交所《年度休市安排》: 页面地址固定, 永远展示"当前已公布的最新年份"
SSE_URL = "https://www.sse.com.cn/disclosure/dealinstruc/closed/"

#: 国务院通知没有固定地址 (content_id 随机), 所以只能把页面地址传进来。
#: 在 www.gov.cn 搜『关于YYYY年部分节假日安排的通知』就能找到当期那篇。

UA = "nav_interval_metric-calendar/1.0 (+https://github.com/)"

#: 一年里应当出现 7 个放假块; 少了说明解析漏了
EXPECTED_HOLIDAYS = ("元旦", "春节", "清明", "劳动", "端午", "中秋", "国庆")

#: 正常年份"工作日里的休市日"约 15~22 天。超出这个范围基本是解析错了。
PLAUSIBLE_RANGE = (14, 25)

#: coverage 终点进入这个窗口就告警: 国务院 11 月上旬发通知, 60 天意味着
#: 从 11 月 1 日起就盯着, 给"公告没到 / 解析坏了"留出反应时间。
DEFAULT_MIN_HORIZON = 60

_PAREN_RE = re.compile(r"[（(][^）)]*[）)]")
# "1月1日" / "1月1日至3日" / "12月31日至1月2日" (后一个日期可省月份)
_RANGE_RE = re.compile(
    r"(\d{1,2})\s*月\s*(\d{1,2})\s*日"
    r"(?:\s*[至到]\s*(?:(\d{1,2})\s*月\s*)?(\d{1,2})\s*日)?"
)
_ITEM_RE = re.compile(r"([一二三四五六七])、\s*([^：:\n]{1,8})[：:]")
_SOURCE_LINE_RE = re.compile(r"^#\s*source:\s*(.+?)\s*$", re.M)


# ---------------------------------------------------------------- 数据结构


@dataclass(frozen=True)
class HolidayBlock:
    """官方公告里的一个放假区间 (可能落在周末, 展开时再过滤)."""

    name: str
    begin: np.datetime64
    end: np.datetime64

    def __str__(self) -> str:
        if self.begin == self.end:
            return f"{self.name} {self.begin}"
        return f"{self.name} {self.begin}..{self.end}"


@dataclass
class OfficialNotice:
    """一次成功解析的官方公告."""

    source: str
    year: int
    url: str
    blocks: list[HolidayBlock]

    def closures(self) -> list[np.datetime64]:
        """公告里的放假区间 ∩ 工作日."""
        return closures_from_blocks(self.blocks)


# ---------------------------------------------------------------- 纯逻辑


def closures_from_blocks(blocks: Iterable[HolidayBlock]) -> list[np.datetime64]:
    """把放假区间展开成「工作日里的休市日」, 升序去重.

    周末休市由 ``pd.date_range(freq="B")`` 的语义承担, 表里不记周末 —— 这跟
    ``Chinese_special_holiday.txt`` 的约定完全一致, 别在这里破例。
    """
    collected: list[np.datetime64] = []
    for block in blocks:
        days = uc.weekdays_between(block.begin, block.end)
        collected.extend(days.tolist())
    if not collected:
        return []
    return np.unique(np.array(collected, dtype="M8[D]")).tolist()


def _strip_parentheses(text: str) -> str:
    """去掉 ``（周五）`` / ``（农历除夕、周五）`` 这类注解, 只留日期与动词."""
    return _PAREN_RE.sub("", text)


def parse_date_range(text: str, year: int) -> Optional[tuple[np.datetime64, np.datetime64]]:
    """从一段中文里抽出 ``M月D日[至( M月) D日]``.

    ``year`` 是公告标题里的年份; 跨年的区间 (如「12月31日至1月2日」) 会自动
    把起点回退到上一年。日期用 ``datetime.date`` 校验, 因为 numpy 对
    ``2027-02-30`` 这种不存在的日期**不会报错**, 会静默造出一个偏移的日期。
    """
    match = _RANGE_RE.search(_strip_parentheses(text))
    if match is None:
        return None
    begin_month, begin_day = int(match.group(1)), int(match.group(2))
    end_month = int(match.group(3)) if match.group(3) else begin_month
    end_day = int(match.group(4)) if match.group(4) else begin_day
    begin_year = year - 1 if end_month < begin_month else year
    try:
        begin = np.datetime64(date(begin_year, begin_month, begin_day))
        end = np.datetime64(date(year, end_month, end_day))
    except ValueError as exc:
        raise ValueError(f"公告里的日期不合法 ({exc}): {text!r}") from exc
    if end < begin:
        raise ValueError(f"区间起止颠倒: {begin}..{end} ({text!r})")
    return begin, end


def _parse_blocks(
    bodies: Iterable[tuple[str, str]], year: int, keyword: str
) -> list[HolidayBlock]:
    """``(名称, 正文)`` 列表 -> 区间列表. ``keyword`` 是"放假"或"休市".

    正文里往往一句话说明区间、下一句说"调休上班"或"周末休市", 所以只取**含
    ``keyword`` 且不含"上班"的那一句**, 避免把补班日也算进休市。
    """
    blocks: list[HolidayBlock] = []
    for name, body in bodies:
        sentence = _pick_sentence(body, keyword)
        parsed = parse_date_range(sentence or body, year)
        if parsed is None:
            raise ValueError(f"{name} 的正文里找不到日期区间: {body!r}")
        blocks.append(HolidayBlock(name=name, begin=parsed[0], end=parsed[1]))
    return blocks


def _pick_sentence(body: str, keyword: str) -> Optional[str]:
    """挑出描述休假区间的那一句."""
    for sentence in _strip_parentheses(body).split("。"):
        if keyword in sentence and "上班" not in sentence:
            return sentence
    return None


# ---------------------------------------------------------------- 解析: 国务院

_NOTICE_YEAR_RE = re.compile(r"现将\s*(\d{4})\s*年")
_NOTICE_BODY_END = ("鼓励", "特此通知", "节假日期间")


def parse_statecouncil(html: str, url: str = "") -> OfficialNotice:
    """解析国务院办公厅《部分节假日安排的通知》正文."""
    text = _html_to_text(html)
    year_match = _NOTICE_YEAR_RE.search(text)
    if year_match is None:
        raise ValueError("正文里找不到『现将 YYYY 年…』, 页面结构可能变了")
    year = int(year_match.group(1))

    body = _notice_body(text, year_match.end())
    markers = list(_ITEM_RE.finditer(body))
    if not markers:
        raise ValueError("正文里找不到『一、元旦：』这类条目, 页面结构可能变了")

    bodies: list[tuple[str, str]] = []
    for index, marker in enumerate(markers):
        stop = markers[index + 1].start() if index + 1 < len(markers) else len(body)
        bodies.append((marker.group(2).strip(), body[marker.end() : stop]))

    return OfficialNotice(
        source="statecouncil",
        year=year,
        url=url,
        blocks=_parse_blocks(bodies, year, keyword="放假"),
    )


def _notice_body(text: str, start: int) -> str:
    """截取"通知如下"之后的条目区, 到收尾套话之前."""
    body = text[start:]
    stops = [body.find(word) for word in _NOTICE_BODY_END]
    stops = [pos for pos in stops if pos > 0]
    return body[: min(stops)] if stops else body


# ---------------------------------------------------------------- 解析: 上交所

_SSE_YEAR_RE = re.compile(r"(\d{4})\s*年休市安排")
_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
_CELL_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.S)


def parse_sse(html: str, url: str = SSE_URL) -> OfficialNotice:
    """解析上交所《年度休市安排》页面.

    结构极稳: ``<strong>2026年休市安排</strong>`` 后面是一张两列表, 左列节日名
    右列「1月1日（星期四）至1月3日（星期六）休市，1月5日（星期一）起照常开市」。
    右列里还会跟一句"另外，1月4日（星期日）为周末休市", 所以只取**第一个"休市"
    之前**的那段文本, 天然绕开"周末休市"和"照常开市"。
    """
    year_match = _SSE_YEAR_RE.search(html)
    if year_match is None:
        raise ValueError("页面里找不到『YYYY年休市安排』, 上交所可能改了版式")
    year = int(year_match.group(1))

    table_start = year_match.end()
    bodies: list[tuple[str, str]] = []
    for row in _ROW_RE.findall(html[table_start:]):
        cells = _CELL_RE.findall(row)
        if len(cells) < 2:
            continue
        name = _html_to_text(cells[0]).strip().rstrip("：:")
        text = _html_to_text(cells[1]).strip()
        cut = text.find("休市")
        if cut <= 0:
            continue
        bodies.append((name, text[:cut]))

    if not bodies:
        raise ValueError("『YYYY年休市安排』表里没解析出任何休市区间")
    return OfficialNotice(
        source="sse",
        year=year,
        url=url,
        blocks=_parse_blocks(bodies, year, keyword="休市"),
    )


def _html_to_text(html: str) -> str:
    """去掉标签与实体, 把 ``<p>``/``<td>`` 变成换行边界 (两个解析器都靠这个分段)."""
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", "\x00", text)
    text = html_module.unescape(text)
    return text.replace("\x00", "\n").replace("\xa0", " ")


# ---------------------------------------------------------------- 合理性检查


def validate_notice(notice: OfficialNotice) -> list[str]:
    """返回问题列表; 空列表表示可以写盘.

    这是"宁可红也不写脏数据"的闸门 —— 一旦解析偏了, 下游所有区间锚点会整体错位,
    而且 ``coverage`` 会把这个错误**声明**成事实, 比不更新危险得多。
    """
    problems: list[str] = []
    names = " ".join(block.name for block in notice.blocks)
    missing = [name for name in EXPECTED_HOLIDAYS if name not in names]
    if missing:
        problems.append(f"缺少节日条目: {missing} (只解析到 {[b.name for b in notice.blocks]})")

    closures = notice.closures()
    low, high = PLAUSIBLE_RANGE
    if not low <= len(closures) <= high:
        problems.append(
            f"{notice.year} 年工作日休市日 {len(closures)} 天, 不在合理区间 {low}~{high}"
        )

    for block in notice.blocks:
        if block.begin.astype("datetime64[Y]").astype(int) + 1970 > notice.year:
            problems.append(f"{block.name} 起点 {block.begin} 落在 {notice.year} 年之后")

    spring = [block for block in notice.blocks if "春节" in block.name]
    if spring:
        spring_days = uc.weekdays_between(spring[0].begin, spring[0].end)
        if spring_days.size < 3:
            problems.append(f"春节只有 {spring_days.size} 个工作日休假, 明显偏少")
    return problems


# ---------------------------------------------------------------- 合并 / 写盘


def merge_closures(
    existing: Iterable[np.datetime64], derived: Iterable[np.datetime64]
) -> tuple[list[np.datetime64], list[np.datetime64], list[np.datetime64]]:
    """add-only 合并. 返回 ``(合并结果, 新增, 公告未提但表里已有)``.

    第三个返回值是**故意保留**的: 官方"放假"公告漏掉的休市日 (2024 除夕) 会被
    这里列出来, 但绝不删除 —— 它通常已被真实行情确认。
    """
    existing_set = {np.datetime64(d, "D") for d in existing}
    derived_set = {np.datetime64(d, "D") for d in derived}
    added = sorted(derived_set - existing_set)
    kept = sorted(existing_set - derived_set)
    return sorted(existing_set | derived_set), added, kept


def year_end(year: int) -> np.datetime64:
    return np.datetime64(date(year, 12, 31))


def coverage_horizon(coverage_end: np.datetime64, today: Optional[np.datetime64] = None) -> int:
    """coverage 终点距今天还有几天 (已过期则为负)."""
    if today is None:
        today = np.datetime64(date.today())
    return int((np.datetime64(coverage_end, "D") - np.datetime64(today, "D")).astype(int))


def horizon_problem(
    coverage: utils.CalendarCoverage,
    today: Optional[np.datetime64] = None,
    min_days: int = DEFAULT_MIN_HORIZON,
) -> Optional[str]:
    """覆盖期是否进入告警窗口; 没问题返回 ``None``."""
    remaining = coverage_horizon(coverage.end, today)
    if remaining < min_days:
        return (
            f"交易日历只覆盖到 {coverage.end} (还剩 {remaining} 天, 阈值 {min_days}), "
            f"超出该日期的一切推算都会变成 tentative。\n"
            f"        请用 scripts/sync_official_holidays.py 预置下一年假期, "
            f"或手工把文件头 coverage 推到下一年年底。"
        )
    return None


# ---------------------------------------------------------------- 抓取


def fetch_text(url: str, attempts: int = 3, timeout: int = 30) -> str:
    """抓 HTML. 用标准库而不是 requests —— 这条链路零额外依赖, 本地也能跑."""
    error: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": UA, "Referer": "https://www.sse.com.cn/"},
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
            return raw.decode("utf-8", "replace")
        except Exception as exc:  # noqa: BLE001 - 网络问题统一重试
            error = exc
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    raise SystemExit(f"拉取 {url} 失败: {error}")


def _source_line(path: Path) -> str:
    """读出现有的 ``# source: ...``; 本脚本不改它, 原样带回去."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return "unknown"
    match = _SOURCE_LINE_RE.search(text)
    return match.group(1) if match else "unknown"


# ---------------------------------------------------------------- 主流程


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用官方公告预置下一年休市日, 并体检 coverage 覆盖期",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source",
        default="auto",
        choices=["auto", "sse", "statecouncil"],
        help="数据源; auto = 先用上交所, 没有目标年份再退回国务院",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="目标年份, 缺省 = coverage 终点的下一年",
    )
    parser.add_argument(
        "--notice-url",
        default=None,
        help="国务院通知的网页地址; 给了就跳过上交所, 直接解析这个页面",
    )
    parser.add_argument("--calendar", default=None, help="节假日表路径, 缺省用 utils 的定位规则")
    parser.add_argument("--write", action="store_true", help="写回节假日表")
    parser.add_argument(
        "--check-coverage",
        action="store_true",
        help="只做覆盖体检 (不联网), 进入告警窗口则退出码 1",
    )
    parser.add_argument(
        "--min-horizon",
        type=int,
        default=DEFAULT_MIN_HORIZON,
        help=f"覆盖期告警阈值(天), 缺省 {DEFAULT_MIN_HORIZON}",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.calendar:
        os.environ[utils.CALENDAR_ENV_VAR] = args.calendar
    calendar_file = utils.calendar_path()
    holidays, coverage = utils._load_calendar()
    today = np.datetime64(date.today())

    if args.check_coverage:
        print(coverage.describe())
        problem = horizon_problem(coverage, today, args.min_horizon)
        if problem is None:
            print(f"覆盖期还剩 {coverage_horizon(coverage.end, today)} 天, 正常.")
            return 0
        print(f"\n[error] {problem}")
        return 1

    target = args.year or (int(str(coverage.end)[:4]) + 1)
    print(coverage.describe())
    print(f"目标年份 {target}")

    notice = _load_notice(args, target)
    if notice is None:
        print(
            f"\n{target} 年的官方安排还没发布 (国务院通常 11 月上旬, 交易所通常 12 月下旬).\n"
            "无需处理, 明天再试。"
        )
        problem = horizon_problem(coverage, today, args.min_horizon)
        if problem is not None:
            print(f"\n[error] {problem}")
            return 1
        return 0

    problems = validate_notice(notice)
    if problems:
        print(f"\n[error] {notice.year} 年公告的解析结果没通过合理性检查, 拒绝写盘:")
        for item in problems:
            print(f"  - {item}")
        return 3

    derived = notice.closures()
    print(f"数据源 {notice.source}: {notice.url}")
    for block in notice.blocks:
        count = uc.weekdays_between(block.begin, block.end).size
        print(f"  {block.name:<6} {block.begin} ~ {block.end}  ({count} 个工作日)")

    merged, added, kept = merge_closures(holidays, derived)
    # kept 只报目标年份内的: 别人的年份本来就不在这份公告的管辖范围里
    kept = [x for x in kept if int(str(x)[:4]) == notice.year]
    print(f"\n{notice.year} 年工作日休市日 {len(derived)} 天")
    if added:
        print(f"新增 {len(added)} 天: {', '.join(str(d) for d in added)}")
    else:
        print("无新增 (表里已经有了)")
    if kept:
        print(
            f"公告未提但表里已有 {len(kept)} 天 (保留, 通常已被行情核对): "
            f"{', '.join(str(d) for d in kept)}"
        )

    new_end = max(np.datetime64(coverage.end), year_end(notice.year))
    print(f"\ncoverage: {coverage.begin}..{coverage.end} -> {coverage.begin}..{new_end}")
    if not args.write:
        print("(dry-run) 确认无误后加 --write 写回")
        return 0

    if coverage.verified is None:
        print(
            "\n[error] 文件头缺少 # verified, 先跑一次 "
            "`python scripts/update_calendar.py --write` 再回来。"
        )
        return 1

    text = uc.render_calendar(
        merged, coverage.begin, new_end, coverage.verified, _source_line(calendar_file)
    )
    write_lf(calendar_file, text)
    utils.clear_calendar_cache()
    print(
        f"\n已写入 {calendar_file}: {len(merged)} 条, "
        f"coverage {coverage.begin}..{new_end}, verified {coverage.verified} (未改动)"
    )
    return 0


def _load_notice(args: argparse.Namespace, target: int) -> Optional[OfficialNotice]:
    """按来源优先级找目标年份的公告; 找不到返回 ``None`` (属于正常等待)."""
    if args.notice_url:
        return parse_statecouncil(fetch_text(args.notice_url), args.notice_url)

    if args.source in {"auto", "sse"}:
        notice = parse_sse(fetch_text(SSE_URL))
        if notice.year == target:
            return notice
        if args.source == "sse":
            print(
                f"[warn] 上交所页面对外公布的是 {notice.year} 年安排, "
                f"不是 {target} 年 (每年 12 月下旬才换)"
            )
            return None
        print(f"上交所页面当前公布 {notice.year} 年, 目标 {target} 年, 退回国务院源")

    if args.source in {"auto", "statecouncil"}:
        print(
            "国务院通知没有固定地址 (content_id 随机), 请用 --notice-url 指定页面;\n"
            "        地址可在 www.gov.cn 搜『关于{target}年部分节假日安排的通知』。".format(
                target=target
            )
        )
    return None


if __name__ == "__main__":
    raise SystemExit(main())
