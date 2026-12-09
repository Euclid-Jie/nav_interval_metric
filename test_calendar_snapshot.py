"""交易日历的快照/边界测试.

这里断言的是**历史事实** (某年 A 股有多少个交易日), 它们永远不会变,
所以不需要年年维护; 一旦有人误删/误加节假日, 或者改了周锚点算法,
这几条会立刻变红 —— 这就是"忘了更新日历"之外的另一个风险:
"悄悄改坏了日历".
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import utils

#: 已走完的年份: A 股交易日数 (历史事实, 不随维护变化)
TRADING_DAYS_PER_YEAR = {
    2015: 244,
    2016: 244,
    2017: 244,
    2018: 243,
    2019: 244,
    2020: 243,
    2021: 243,
    2022: 242,
    2023: 242,
    2024: 242,
    2025: 243,
}

#: 同上, 每年的周度锚点 (每周最后一个交易日) 个数
WEEKLY_ANCHORS_PER_YEAR = {
    2015: 52,
    2016: 50,
    2017: 51,
    2018: 51,
    2019: 51,
    2020: 52,
    2021: 52,
    2022: 50,
    2023: 50,
    2024: 51,
    2025: 53,
}

LAST_CLOSED_YEAR = max(TRADING_DAYS_PER_YEAR)


@pytest.fixture(scope="module")
def calendar():
    return utils.generate_trading_date(
        np.datetime64("2015-01-04"), np.datetime64(f"{LAST_CLOSED_YEAR}-12-31")
    )


@pytest.fixture(scope="module")
def everything():
    """到声明覆盖终点为止的完整日历."""
    coverage = utils.get_calendar_coverage()
    return utils.generate_trading_date(np.datetime64("2015-01-04"), coverage.end)


# ------------------------------------------------------------------ 历史快照


def _year_counts(dates: np.ndarray) -> dict[int, int]:
    """逐年计数.

    故意不用 ``resample("YE")``: 那个别名 pandas 2.2 才有, 而 pandas 2.1 是最后
    一个支持 Python 3.9 的版本 (实测 ``resample("YE")`` -> Invalid frequency),
    父仓也可能还在旧 pandas 上。
    """
    counts = pd.Series(pd.to_datetime(dates).year).value_counts().sort_index()
    return {int(year): int(n) for year, n in counts.items()}


def test_trading_days_per_year(calendar):
    trading, _ = calendar
    assert _year_counts(trading) == TRADING_DAYS_PER_YEAR


def test_weekly_anchors_per_year(calendar):
    _, weekly = calendar
    assert _year_counts(weekly) == WEEKLY_ANCHORS_PER_YEAR


def test_future_years_look_sane(everything):
    """还没走完的年份不做精确断言, 但每年 235~250 天必须成立."""
    trading, _ = everything
    for year, count in _year_counts(trading).items():
        if year > LAST_CLOSED_YEAR:
            assert 235 <= count <= 250, f"{year} 只有 {count} 个交易日, 日历可能坏了"


# ------------------------------------------------------------------ 结构性约束


def test_trading_dates_are_weekdays_sorted_unique(calendar):
    trading, _ = calendar
    assert trading.dtype == np.dtype("datetime64[D]")
    assert not np.isnat(trading).any()
    assert (pd.to_datetime(trading).weekday < 5).all()
    assert (np.diff(trading).astype(int) > 0).all(), "交易日必须严格递增且去重"


def test_weekly_is_subset_of_trading(calendar):
    trading, weekly = calendar
    assert np.isin(weekly, trading).all()


def test_weekly_is_last_trading_day_of_its_week(calendar):
    """每个周锚点必须是该 ISO 周内最后一个交易日 (周五休市则落周四)."""
    trading, weekly = calendar
    week_of = pd.Series(trading).groupby(
        pd.PeriodIndex(pd.to_datetime(trading), freq="W")
    ).max()
    assert np.array_equal(week_of.to_numpy(dtype="M8[D]"), weekly)


def test_first_week_is_not_dropped():
    """回归: 旧实现用 [1:] 无缘无故砍掉第一周的锚点."""
    _, weekly = utils.generate_trading_date(
        np.datetime64("2024-01-01"), np.datetime64("2024-03-31")
    )
    assert weekly[0] == np.datetime64("2024-01-05")


def test_full_holiday_week_produces_no_anchor():
    """2020-01-27 那一周 (春节延长) 整周休市, 不应产生周锚点.

    2020 春节: 1/23 是节前最后一个交易日, 1/27~1/31 整周休市,
    所以锚点应该从 1/23 直接跳到 2/7.
    """
    _, weekly = utils.generate_trading_date(
        np.datetime64("2020-01-20"), np.datetime64("2020-02-14")
    )
    assert weekly[0] == np.datetime64("2020-01-23")
    assert not (
        (weekly > np.datetime64("2020-01-23")) & (weekly < np.datetime64("2020-02-07"))
    ).any()


def test_returns_readonly_arrays(calendar):
    """日历是缓存的, 返回可写数组会让下游互相污染."""
    trading, weekly = calendar
    assert not trading.flags.writeable and not weekly.flags.writeable


def test_argument_validation():
    with pytest.raises(ValueError):
        utils.generate_trading_date(np.datetime64("2014-12-31"), np.datetime64("2015-01-10"))
    with pytest.raises(ValueError):
        utils.generate_trading_date(np.datetime64("2024-01-10"), np.datetime64("2024-01-10"))


def test_default_end_date_is_resolved_at_call_time():
    """旧实现的 end 默认值在 import 时求值, 长驻进程会冻结在启动那天."""
    signature_default = utils.generate_trading_date.__defaults__[1]
    assert signature_default is None
    today = np.datetime64(pd.Timestamp.today().normalize().date())
    trading, _ = utils.generate_trading_date(np.datetime64("2024-01-02"))
    assert trading[-1] <= today and trading[-1] >= today - np.timedelta64(10, "D")


# ------------------------------------------------------------------ 覆盖元数据


def test_calendar_file_parses_with_coverage_header():
    coverage = utils.get_calendar_coverage()
    assert coverage.declared, "节假日表缺少 # coverage 头, 请用 scripts/update_calendar.py 重写"
    assert coverage.begin <= np.datetime64("2015-01-01")
    assert coverage.verified is not None, "缺少 # verified 头"
    assert coverage.verified <= coverage.end


def test_holidays_are_weekdays_and_inside_coverage():
    holidays, coverage = utils._load_calendar()
    assert (pd.to_datetime(holidays).weekday < 5).all(), "假日表不该出现周末 (周末已由 freq=B 排除)"
    assert holidays.min() >= coverage.begin
    assert holidays.max() <= coverage.end


def test_coverage_covers_all_years_in_file():
    """文件里有某一年的假日, coverage 就必须覆盖到那一年年底, 否则告警形同虚设."""
    holidays, coverage = utils._load_calendar()
    last_year = int(str(holidays.astype("datetime64[Y]").max())[:4])
    assert coverage.end >= np.datetime64(f"{last_year}-12-31")


def test_warns_beyond_coverage():
    coverage = utils.get_calendar_coverage()
    beyond = coverage.end + np.timedelta64(90, "D")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        utils.generate_trading_date(np.datetime64("2024-01-02"), beyond)
    assert any("coverage" in str(w.message) or "覆盖" in str(w.message) for w in caught)


def test_strict_raises_beyond_coverage():
    coverage = utils.get_calendar_coverage()
    with pytest.raises(utils.CalendarCoverageError):
        utils.generate_trading_date(
            np.datetime64("2024-01-02"), coverage.end + np.timedelta64(1, "D"), strict=True
        )


def test_no_warning_inside_coverage():
    coverage = utils.get_calendar_coverage()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        utils.generate_trading_date(np.datetime64("2024-01-02"), coverage.verified)
    assert not [w for w in caught if issubclass(w.category, UserWarning)]


def test_custom_calendar_path_is_honoured(tmp_path, monkeypatch):
    """父仓想换一份日历 (比如港股) 时, 环境变量是唯一入口."""
    custom = tmp_path / "cal.txt"
    custom.write_text(
        "# coverage: 2024-01-01..2024-12-31\n# verified: 2024-12-31\n2024-05-01\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(utils.CALENDAR_ENV_VAR, str(custom))
    utils.clear_calendar_cache()
    try:
        trading, _ = utils.generate_trading_date(
            np.datetime64("2024-04-29"), np.datetime64("2024-05-03")
        )
        assert np.datetime64("2024-05-01") not in trading
        assert utils.get_calendar_coverage().end == np.datetime64("2024-12-31")
    finally:
        monkeypatch.delenv(utils.CALENDAR_ENV_VAR)
        utils.clear_calendar_cache()
