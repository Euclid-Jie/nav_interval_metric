"""``scripts/update_calendar.py`` 的纯逻辑测试 (不连库、不联网)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))

import update_calendar as uc  # noqa: E402

import utils  # noqa: E402


def d(text: str) -> np.datetime64:
    return np.datetime64(text, "D")


# ------------------------------------------------------------------ 差异比对


def test_clean_when_file_matches_market():
    holidays = [d("2024-05-01"), d("2024-05-02")]
    trading = [d(x) for x in ["2024-04-29", "2024-04-30", "2024-05-03", "2024-05-06"]]
    diff = uc.diff_calendar(holidays, trading, d("2024-04-29"), d("2024-05-06"))
    assert diff.clean
    assert not diff.suspicious


def test_detects_missing_holiday():
    """行情说没交易, 表里没录 -> 必须补 (否则会被当成交易日)."""
    diff = uc.diff_calendar(
        holidays=[d("2024-05-01")],
        trading_days=[d("2024-04-29"), d("2024-04-30"), d("2024-05-03")],
        begin=d("2024-04-29"),
        end=d("2024-05-03"),
    )
    assert [str(x) for x in diff.missing_holidays] == ["2024-05-02"]


def test_detects_extra_holiday():
    """表里标了休市, 但行情显示有交易 -> 必须删."""
    diff = uc.diff_calendar(
        holidays=[d("2024-04-30"), d("2024-05-01")],
        trading_days=[d("2024-04-29"), d("2024-04-30")],
        begin=d("2024-04-29"),
        end=d("2024-05-01"),
    )
    assert [str(x) for x in diff.extra_holidays] == ["2024-04-30"]
    assert not diff.missing_holidays, "5/1 已录在表里, 不算漏录"


def test_holiday_in_file_that_market_skipped_is_clean():
    """表里录了 5/1 且行情也没交易 -> 一致, 不该报任何差异."""
    diff = uc.diff_calendar(
        holidays=[d("2024-05-01")],
        trading_days=[d("2024-04-29"), d("2024-04-30")],
        begin=d("2024-04-29"),
        end=d("2024-05-01"),
    )
    assert diff.clean


def test_weekend_gap_is_not_reported():
    """周末不参与比对 (已由 freq=B 排除), 不应被当成漏录."""
    diff = uc.diff_calendar(
        holidays=[],
        trading_days=[d("2024-05-06")],
        begin=d("2024-05-03"),
        end=d("2024-05-06"),
    )
    assert [str(x) for x in diff.missing_holidays] == ["2024-05-03"]


def test_long_gap_is_flagged_suspicious():
    """连续 10 个工作日以上没行情, 更像数据缺口而不是假期."""
    holidays: list[np.datetime64] = []
    trading = [d("2024-01-02"), d("2024-02-05")]
    diff = uc.diff_calendar(holidays, trading, d("2024-01-02"), d("2024-02-05"))
    assert diff.missing_holidays, "缺口里的工作日会被算成漏录"
    assert len(diff.suspicious) == 1
    assert diff.suspicious[0][0] == d("2024-01-03")


def test_spring_festival_gap_is_not_suspicious():
    """真实春节连休 (~6 个工作日) 不该被当成行情缺口."""
    holidays = [
        d(x)
        for x in [
            "2024-02-09",
            "2024-02-12",
            "2024-02-13",
            "2024-02-14",
            "2024-02-15",
            "2024-02-16",
        ]
    ]
    trading = [d("2024-02-08"), d("2024-02-19")]
    diff = uc.diff_calendar(holidays, trading, d("2024-02-08"), d("2024-02-19"))
    assert diff.clean
    assert not diff.suspicious


# ------------------------------------------------------------------ 覆盖推算


@pytest.mark.parametrize(
    "verified, expected",
    [
        ("2026-12-31", "2026-12-31"),  # 年底走完 -> 覆盖到年底
        ("2026-12-30", "2025-12-31"),  # 最后一天还没到 -> 只敢声明上一年
        ("2026-06-05", "2025-12-31"),
        ("2027-01-04", "2026-12-31"),
    ],
)
def test_complete_coverage_end(verified, expected):
    assert uc.complete_coverage_end(d(verified)) == d(expected)


def test_quantize_verified_to_previous_month_end():
    assert uc.quantize_verified(d("2026-12-08")) == d("2026-11-30")
    assert uc.quantize_verified(d("2026-12-31")) == d("2026-11-30")
    assert uc.quantize_verified(d("2026-01-15")) == d("2025-12-31")


def test_weekdays_between_skips_weekends():
    days = uc.weekdays_between(d("2024-05-02"), d("2024-05-07"))
    assert [str(x) for x in days] == ["2024-05-02", "2024-05-03", "2024-05-06", "2024-05-07"]


# ------------------------------------------------------------------ 文件渲染


def test_render_round_trips_through_parser(tmp_path):
    holidays = [d("2024-05-01"), d("2024-02-12"), d("2024-01-01")]
    text = uc.render_calendar(
        holidays, d("2015-01-01"), d("2024-12-31"), d("2024-11-30"), "unit-test"
    )
    path = tmp_path / "cal.txt"
    path.write_text(text, encoding="utf-8")

    parsed, coverage = utils._parse_calendar(text, str(path))
    assert [str(x) for x in parsed] == ["2024-01-01", "2024-02-12", "2024-05-01"]
    assert coverage.begin == d("2015-01-01")
    assert coverage.end == d("2024-12-31")
    assert coverage.verified == d("2024-11-30")
    assert coverage.declared


def test_render_is_sorted_and_deduped():
    text = uc.render_calendar(
        [d("2024-05-01"), d("2024-01-01"), d("2024-05-01")],
        d("2015-01-01"),
        d("2024-12-31"),
        d("2024-11-30"),
        "unit-test",
    )
    dates = [line for line in text.splitlines() if line and not line.startswith("#")]
    assert dates == ["2024-01-01", "2024-05-01"]


def test_old_format_file_without_header_still_parses(tmp_path):
    path = tmp_path / "old.txt"
    path.write_text("2024-01-01\n2024-05-01\n", encoding="utf-8")
    dates, coverage = utils._parse_calendar(path.read_text(encoding="utf-8"), str(path))
    assert len(dates) == 2
    assert not coverage.declared
    assert coverage.end == d("2024-12-31"), "旧格式应推导出'到最大年份年底'"


def test_duplicate_dates_are_rejected(tmp_path):
    path = tmp_path / "dup.txt"
    with pytest.raises(ValueError, match="重复"):
        utils._parse_calendar("2024-01-01\n2024-01-01\n", str(path))


def test_bad_line_is_rejected():
    with pytest.raises(ValueError, match="无法解析"):
        utils._parse_calendar("# coverage: 2024-01-01..2024-12-31\nnot-a-date\n", "x.txt")


# ------------------------------------------------------------------ 中证接口的脏数据


def test_csindex_placeholder_row_is_filtered():
    """实测: 中证对 2018-06-18 (端午) 返回 tradingVol=0 / open=NaN 的占位行."""
    placeholder = {"tradeDate": "20180618", "open": float("nan"), "close": 5483.95,
                   "changePct": 0.0, "tradingVol": 0.0}
    real = {"tradeDate": "20180615", "open": 5430.1, "close": 5483.94,
            "changePct": 0.4, "tradingVol": 9.2e9}
    assert not uc._csindex_traded(placeholder)
    assert uc._csindex_traded(real)


def test_csindex_date_format():
    assert uc._csindex_date(d("2026-05-01")) == "20260501"
    parsed = uc._parse_csindex_dates(["20260501", "20260506"])
    assert [str(x) for x in parsed] == ["2026-05-01", "2026-05-06"]
