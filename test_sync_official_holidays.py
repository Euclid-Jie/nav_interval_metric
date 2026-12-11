"""``scripts/sync_official_holidays.py`` 的纯逻辑测试 (不连网、不写真实日历).

三组事实来源, 全部**内联**在下面, 不打网络:

* ``NOTICE_2027`` / ``NOTICE_2024``: 国务院办公厅通知正文 (2027 年是抓下来的原文,
  2024 年是为了固定"除夕不计入放假"这个历史事实而写的最小复现)
* ``SSE_2026_TABLE``: 上交所《年度休市安排》表格 (抓下来的原文)

最强的一条断言是 ``test_statecouncil_2027_matches_known_closures``:
2027 = 工作日 261 天 − 休市 18 天 = 243 个交易日, 与上交所口径 / 交易所日历实现一致。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))

import sync_official_holidays as soh  # noqa: E402

import utils  # noqa: E402


def d(text: str) -> np.datetime64:
    return np.datetime64(text, "D")


# ------------------------------------------------------------------ 固定样本

NOTICE_2027 = """\
国务院办公厅关于2027年部分节假日安排的通知
国办发明电〔2026〕10号
经国务院批准，现将2027年元旦、春节、清明节、劳动节、端午节、中秋节和国庆节放假调休日期的具体安排通知如下。
一、元旦：1月1日（周五）至3日（周日）放假，共3天。
二、春节：2月5日（农历除夕、周五）至13日（农历正月初八、周六）放假调休，共9天。1月31日（周日）、2月14日（周日）上班。
三、清明节：4月3日（周六）至5日（周一）放假，共3天。
四、劳动节：5月1日（周六）至5日（周三）放假调休，共5天。5月8日（周六）上班。
五、端午节：6月9日（周三）放假，共1天。
六、中秋节：9月15日（周三）放假，共1天。
七、国庆节：10月1日（周五）至7日（周四）放假调休，共7天。9月26日（周日）、10月9日（周六）上班。
鼓励单位和个人结合落实带薪年休假等制度，实际形成较长假期，推动错峰出行。
"""

#: 2024 年的关键细节: 国务院只安排 2/10–2/17, 除夕 (2/9) 只"鼓励弹性休假",
#: 但沪深交易所实际 2/9 就休市了 —— 所以国务院推导只是**下界**。
NOTICE_2024 = """\
经国务院批准，现将2024年元旦、春节、清明节、劳动节、端午节、中秋节和国庆节放假调休日期的具体安排通知如下。
一、元旦：1月1日放假，共1天。
二、春节：2月10日至17日放假调休，共8天。2月4日（星期日）、2月18日（星期日）上班。
三、清明节：4月4日至6日放假调休，共3天。4月7日（星期日）上班。
四、劳动节：5月1日至5日放假调休，共5天。4月28日（星期日）、5月11日（星期六）上班。
五、端午节：6月10日放假，共1天。
六、中秋节：9月15日至17日放假调休，共3天。9月14日（星期六）上班。
七、国庆节：10月1日至7日放假调休，共7天。9月29日（星期日）、10月12日（星期六）上班。
鼓励单位和个人结合落实带薪年休假等制度，实际形成较长假期，推动错峰出行。
"""

SSE_2026_TABLE = """\
<strong>2026年休市安排</strong><br>
<table class="table">
  <tbody>
    <tr valign="top">
      <td>元旦：</td>
      <td>1月1日（星期四）至1月3日（星期六）休市，1月5日（星期一）起照常开市。另外，1月4日（星期日）为周末休市。</td>
    </tr>
    <tr valign="top">
      <td>春节：</td>
      <td>2月15日（星期日）至2月23日（星期一）休市，2月24日（星期二）起照常开市。另外，2月14日（星期六）、2月28日（星期六）为周末休市。</td>
    </tr>
    <tr valign="top">
      <td style="white-space: nowrap;">清明节：</td>
      <td>4月4日（星期六）至4月6日（星期一）休市，4月7日（星期二）起照常开市。</td>
    </tr>
    <tr valign="top">
      <td>劳动节：</td>
      <td>5月1日（星期五）至5月5日（星期二）休市，5月6日（星期三）起照常开市。另外，5月9日（星期六）为周末休市。</td>
    </tr>
    <tr valign="top">
      <td>端午节：</td>
      <td>6月19日（星期五）至6月21日（星期日）休市，6月22日（星期一）起照常开市。</td>
    </tr>
    <tr valign="top">
      <td>中秋节：</td>
      <td>9月25日（星期五）至9月27日（星期日）休市，9月28日（星期一）起照常开市。</td>
    </tr>
    <tr valign="top">
      <td>国庆节：</td>
      <td>10月1日（星期四）至10月7日（星期三）休市，10月8日（星期四）起照常开市。另外，9月20日（星期日）、10月10日（星期六）为周末休市。</td>
    </tr>
  </tbody>
</table>
"""

#: 2027 年工作日休市日 (18 天) —— 与交易所口径一致: 261 个工作日 − 18 = 243 个交易日
CLOSURES_2027 = [
    "2027-01-01",
    "2027-02-05",
    "2027-02-08",
    "2027-02-09",
    "2027-02-10",
    "2027-02-11",
    "2027-02-12",
    "2027-04-05",
    "2027-05-03",
    "2027-05-04",
    "2027-05-05",
    "2027-06-09",
    "2027-09-15",
    "2027-10-01",
    "2027-10-04",
    "2027-10-05",
    "2027-10-06",
    "2027-10-07",
]

#: 2026 年工作日休市日 (19 天), 行情已核对过, 属于历史事实
CLOSURES_2026 = [
    "2026-01-01",
    "2026-01-02",
    "2026-02-16",
    "2026-02-17",
    "2026-02-18",
    "2026-02-19",
    "2026-02-20",
    "2026-02-23",
    "2026-04-06",
    "2026-05-01",
    "2026-05-04",
    "2026-05-05",
    "2026-06-19",
    "2026-09-25",
    "2026-10-01",
    "2026-10-02",
    "2026-10-05",
    "2026-10-06",
    "2026-10-07",
]


def _strings(dates) -> list[str]:
    return [str(np.datetime64(x, "D")) for x in dates]


# ------------------------------------------------------------------ 解析


def test_statecouncil_2027_matches_known_closures():
    notice = soh.parse_statecouncil(NOTICE_2027)
    assert notice.year == 2027
    assert len(notice.blocks) == 7
    assert _strings(notice.closures()) == CLOSURES_2027
    assert soh.validate_notice(notice) == []


def test_statecouncil_2027_leaves_243_trading_days():
    """261 个工作日 − 18 个休市日 = 243 个交易日 (与交易所日历实现一致)."""
    notice = soh.parse_statecouncil(NOTICE_2027)
    weekdays = soh.uc.weekdays_between(d("2027-01-01"), d("2027-12-31"))
    assert weekdays.size - len(notice.closures()) == 243


def test_sse_2026_matches_file():
    """上交所公告与表里的 2026 段必须逐日一致 (表这一段已被行情核对过)."""
    notice = soh.parse_sse(SSE_2026_TABLE)
    assert notice.year == 2026
    assert _strings(notice.closures()) == CLOSURES_2026


def test_sse_ignores_weekend_clause():
    """『另外，1月4日（星期日）为周末休市』不能被当成工作日休市."""
    closures = _strings(soh.parse_sse(SSE_2026_TABLE).closures())
    assert "2026-01-04" not in closures


def test_statecouncil_2024_omits_new_years_eve():
    """历史事实: 2024 除夕 (2/9) 不在国务院放假安排里, 但交易所休市了."""
    closures = _strings(soh.parse_statecouncil(NOTICE_2024).closures())
    assert "2024-02-09" not in closures, "国务院 2024 年公告没有把除夕算作放假"
    assert "2024-02-12" in closures
    assert len(closures) == 19


def test_statecouncil_does_not_count_makeup_workdays():
    """『1月31日（周日）、2月14日（周日）上班』是补班日, 不该进休市日."""
    closures = _strings(soh.parse_statecouncil(NOTICE_2027).closures())
    assert "2027-01-31" not in closures
    assert "2027-02-14" not in closures


def test_single_day_block():
    block = soh.HolidayBlock("端午节", d("2027-06-09"), d("2027-06-09"))
    assert _strings(soh.closures_from_blocks([block])) == ["2027-06-09"]


def test_weekends_are_dropped():
    block = soh.HolidayBlock("春节", d("2027-02-05"), d("2027-02-13"))
    assert _strings(soh.closures_from_blocks([block])) == [
        "2027-02-05",
        "2027-02-08",
        "2027-02-09",
        "2027-02-10",
        "2027-02-11",
        "2027-02-12",
    ]


def test_year_rollover_range():
    """元旦区间可能跨年: 起点回退到上一年."""
    begin, end = soh.parse_date_range("12月31日至1月2日放假", 2027)
    assert str(begin) == "2026-12-31"
    assert str(end) == "2027-01-02"


def test_invalid_date_is_rejected():
    """numpy 对 2027-02-30 不报错, 所以必须用 datetime.date 校验."""
    with pytest.raises(ValueError, match="不合法"):
        soh.parse_date_range("2月30日至3月2日", 2027)


def test_missing_body_raises():
    with pytest.raises(ValueError):
        soh.parse_statecouncil("<html><p>这里什么也没有</p></html>")


# ------------------------------------------------------------------ 合理性闸门


def test_validate_rejects_missing_holiday():
    notice = soh.parse_statecouncil(NOTICE_2027)
    trimmed = soh.OfficialNotice(
        source=notice.source, year=notice.year, url=notice.url, blocks=notice.blocks[:-1]
    )
    assert any("缺少节日条目" in item for item in soh.validate_notice(trimmed))


def test_validate_rejects_absurd_count():
    one = soh.HolidayBlock("元旦", d("2027-01-01"), d("2027-01-01"))
    notice = soh.OfficialNotice("sse", 2027, "x", [one])
    problems = soh.validate_notice(notice)
    assert any("合理区间" in item for item in problems)


# ------------------------------------------------------------------ 合并


def test_merge_is_add_only():
    """2024 除夕这种"公告没有、行情确认有"的日子, 必须保留."""
    merged, added, kept = soh.merge_closures(
        existing=[d("2024-02-09"), d("2024-01-01")],
        derived=[d("2024-01-01"), d("2024-02-12")],
    )
    assert _strings(merged) == ["2024-01-01", "2024-02-09", "2024-02-12"]
    assert _strings(added) == ["2024-02-12"]
    assert _strings(kept) == ["2024-02-09"]


def test_merge_is_idempotent():
    first, _, _ = soh.merge_closures([], [d("2027-01-01")])
    second, added, kept = soh.merge_closures(first, [d("2027-01-01")])
    assert _strings(second) == _strings(first)
    assert not added and not kept


# ------------------------------------------------------------------ 覆盖体检


@pytest.mark.parametrize(
    "coverage_end, today, expected",
    [
        ("2026-12-31", "2026-12-11", 20),
        ("2027-12-31", "2026-12-11", 385),
        ("2026-01-01", "2026-12-11", -344),
    ],
)
def test_coverage_horizon(coverage_end, today, expected):
    assert soh.coverage_horizon(d(coverage_end), d(today)) == expected


def test_horizon_problem_trips_when_close():
    coverage = utils.CalendarCoverage(
        begin=d("2015-01-01"), end=d("2026-12-31"), verified=d("2026-11-30"),
        path="x.txt", declared=True,
    )
    assert soh.horizon_problem(coverage, d("2026-12-11")) is not None
    assert soh.horizon_problem(coverage, d("2026-01-01")) is None


# ------------------------------------------------------------------ 写盘


def _write_sample(path: Path) -> None:
    path.write_text(
        "# coverage: 2015-01-01..2026-12-31\n"
        "# verified: 2026-11-30\n"
        "# source: csindex.com.cn 000905.SH\n"
        "2024-02-09\n"
        "2026-01-01\n",
        encoding="utf-8",
    )


def _run_main(tmp_path, monkeypatch, argv, notice=NOTICE_2027):
    """在临时日历上跑 main; 把抓取换成本地样本, 全程不联网."""
    path = tmp_path / "cal.txt"
    _write_sample(path)
    monkeypatch.setenv(utils.CALENDAR_ENV_VAR, str(path))
    monkeypatch.setattr(soh, "fetch_text", lambda url, **kw: notice)
    utils.clear_calendar_cache()
    try:
        code = soh.main(["--notice-url", "https://example.invalid/n.htm"] + argv)
    finally:
        monkeypatch.delenv(utils.CALENDAR_ENV_VAR)
        utils.clear_calendar_cache()
    return code, path


def test_write_advances_coverage_and_preserves_metadata(tmp_path, monkeypatch):
    code, path = _run_main(tmp_path, monkeypatch, ["--write"])
    assert code == 0

    text = path.read_text(encoding="utf-8")
    assert "# coverage: 2015-01-01..2027-12-31" in text, "coverage 应推进到目标年份年底"
    assert "# verified: 2026-11-30" in text, "verified 归 update_calendar.py 管, 不许动"
    assert "# source: csindex.com.cn 000905.SH" in text, "source 行必须原样保留"
    assert "2024-02-09" in text, "表里原有、公告未提的日子不许删"
    assert "2027-02-05" in text
    assert "2027-10-07" in text

    parsed, coverage = utils._parse_calendar(text, str(path))
    assert coverage.end == d("2027-12-31")
    assert coverage.verified == d("2026-11-30")
    assert "2027-06-09" in _strings(parsed)
    assert "2026-01-01" in _strings(parsed), "原有 2026 段不能被覆盖掉"


def test_dry_run_does_not_touch_file(tmp_path, monkeypatch):
    path = tmp_path / "cal.txt"
    _write_sample(path)
    before = path.read_text(encoding="utf-8")
    code, _ = _run_main(tmp_path, monkeypatch, [])  # 不加 --write
    assert code == 0
    assert path.read_text(encoding="utf-8") == before


def test_check_coverage_mode_never_writes(tmp_path, monkeypatch):
    from datetime import date as _date

    class FrozenDate(_date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 11)

    path = tmp_path / "cal.txt"
    _write_sample(path)
    before = path.read_text(encoding="utf-8")
    monkeypatch.setenv(utils.CALENDAR_ENV_VAR, str(path))
    monkeypatch.setattr(soh, "date", FrozenDate)
    utils.clear_calendar_cache()
    try:
        # 样本 coverage 到 2026-12-31, 距今 20 天 < 60 -> 必须报警
        assert soh.main(["--check-coverage"]) == 1
    finally:
        monkeypatch.delenv(utils.CALENDAR_ENV_VAR)
        utils.clear_calendar_cache()
    assert path.read_text(encoding="utf-8") == before


def test_check_coverage_passes_when_horizon_is_long(tmp_path, monkeypatch):
    from datetime import date as _date

    class FrozenDate(_date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 11)

    path = tmp_path / "cal.txt"
    path.write_text(
        "# coverage: 2015-01-01..2027-12-31\n# verified: 2026-11-30\n2026-01-01\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(utils.CALENDAR_ENV_VAR, str(path))
    monkeypatch.setattr(soh, "date", FrozenDate)
    utils.clear_calendar_cache()
    try:
        assert soh.main(["--check-coverage"]) == 0
    finally:
        monkeypatch.delenv(utils.CALENDAR_ENV_VAR)
        utils.clear_calendar_cache()


def test_source_line_is_read_back(tmp_path):
    path = tmp_path / "cal.txt"
    _write_sample(path)
    assert soh._source_line(path) == "csindex.com.cn 000905.SH"
