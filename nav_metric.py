import numpy as np
import pandas as pd
from typing import Literal, NamedTuple, Optional
from numpy.typing import NDArray

try:
    from .utils import (
        CalendarCoverage,
        curve_analysis,
        drawdown_stats,
        generate_trading_date,
        get_calendar_coverage,
    )
except ImportError:
    from utils import (  # type: ignore
        CalendarCoverage,
        curve_analysis,
        drawdown_stats,
        generate_trading_date,
        get_calendar_coverage,
    )
import warnings


class IntervalReturnETC(NamedTuple):
    """区间收益相关指标"""

    name: str
    start_date: np.datetime64
    end_date: np.datetime64
    interval_return: float = np.nan
    interval_annual_return: float = np.nan
    interval_annual_vol: float = np.nan
    interval_MDD: float = np.nan
    interval_sharpe: float = np.nan
    interval_karma: float = np.nan
    #: 指标对应的净值截止日; 由 NavMetric 填充, 便于下游在不看上下文时也知道 as_of
    as_of: Optional[np.datetime64] = None

    def __repr__(self):
        return f"[IntervalReturn] {self.name}({self.start_date} - {self.end_date}) , Rtn = {self.interval_return:.2%}, MDD = {self.interval_MDD:.2%}, Sharpe = {self.interval_sharpe:.2f}, Karma = {self.interval_karma:.2f}"

    def as_dict(self) -> dict[str, object]:
        """铺平成 dict, 日期转字符串, 带上 ``as_of`` 以便直接落库/吐 JSON."""
        return {
            "name": self.name,
            "start_date": str(self.start_date),
            "end_date": str(self.end_date),
            "as_of": None if self.as_of is None else str(self.as_of),
            "interval_return": self.interval_return,
            "interval_annual_return": self.interval_annual_return,
            "interval_annual_vol": self.interval_annual_vol,
            "interval_MDD": self.interval_MDD,
            "interval_sharpe": self.interval_sharpe,
            "interval_karma": self.interval_karma,
        }

    def update(
        self,
        interval_return: float,
        interval_annual_return: float = np.nan,
        interval_annual_vol: float = np.nan,
        interval_MDD: float = np.nan,
        interval_sharpe: float = np.nan,
        interval_karma: float = np.nan,
    ):
        return self._replace(
            interval_return=interval_return,
            interval_annual_return=interval_annual_return,
            interval_annual_vol=interval_annual_vol,
            interval_MDD=interval_MDD,
            interval_sharpe=interval_sharpe,
            interval_karma=interval_karma,
        )


class NavMetric:
    def __init__(
        self,
        name: str,
        nav: NDArray[np.float64],
        date: NDArray[np.datetime64],
        freq: Optional[Literal["W", "D"]] = None,
        ffillna: bool = False,
    ):
        """
        parmas:
            name: 净值名称
            nav: 净值序列
            date: 日期序列
            freq: 净值频率, 'W'表示周度, 'D'表示日度, 默认为None, 自动识别
            ffillna: 是否对缺失的净值进行前后填充, 谨慎使用填充, 默认False
        仅支持2020年1月1日以后的净值数据, 早于此自动截断
        """
        assert len(nav) == len(date), "净值和日期长度不一致"
        assert freq in [None, "W", "D"], "freq仅支持'W'或'D'或None"
        begin_idx = np.where(date >= np.datetime64("2020-01-01"))[0][0]
        nav = nav[begin_idx:]
        date = date[begin_idx:]

        self.name = name
        self.nav = nav
        self.date = date
        self.freq = freq
        self.ffillna = ffillna
        self.trading_calendar_coverage: CalendarCoverage = get_calendar_coverage()

        self.trade_date, self.weekly_trade_date = generate_trading_date(
            self.date[0] - np.timedelta64(10, "D"),
            self.date[-1] + np.timedelta64(5, "D"),
        )
        self.format_nav()
        self._date_index = {d: i for i, d in enumerate(self.date)}
        self.base_metric_dict = curve_analysis(self.nav, self.date)
        #: 净值序列的截止日, 即本对象所有指标共用的 as_of
        self.as_of = self.end_date
        #: 交易日历的核对边界 (verified=None 表示该日历从未与真实行情核对过)
        self.calendar_verified = self.trading_calendar_coverage.verified

    def __repr__(self):
        return f"Nav_metric(name={self.name}, freq={self.freq} begin_date={self.begin_date.astype('M8[D]')}, end_date={self.end_date.astype('M8[D]')}, as_of={self.as_of})"

    def format_nav(self, threshold: float = 0.9):
        """
        两种情形: 1. 用户指定freq; 2. 用户未指定freq, 自动识别
        自动识别时, 通过净值日期和交易日的重合度来判断
        当日度净值的完整度大于threshold时, 认为是日, 否则是周
        """
        if self.freq is None:
            span_date = self.trade_date[
                (self.trade_date >= self.date[0]) & (self.trade_date <= self.date[-1])
            ]
            if np.intersect1d(self.date, span_date).size / span_date.size >= threshold:
                self.freq = "D"
            else:
                self.freq = "W"
        nav_series = pd.Series(self.nav, index=self.date).reindex(
            self.weekly_trade_date if self.freq == "W" else self.trade_date,
        )
        if nav_series.isna().sum() > 0 and self.ffillna:
            warnings.warn(
                f"{self.name} 净值数据存在缺失, 共{nav_series.isna().sum()}个交易日缺失净值, 已进行前后填充",
                UserWarning,
            )
            nav_series = nav_series.ffill()

        nav_series = nav_series[
            (nav_series.index >= self.date[0]) & (nav_series.index <= self.date[-1])
        ]
        if self.ffillna:
            if nav_series.isna().sum() > 0:
                print(nav_series[nav_series.isna()])
                raise ValueError(f"{self.name} 净值数据开头存在缺失, 请检查数据完整性")
        else:
            nav_series = nav_series.dropna()
        self.nav = nav_series.values
        self.date = nav_series.index.values.astype("datetime64[D]")
        self.begin_date, self.end_date = self.date[0], self.date[-1]

    def drawdown_info(self):
        return drawdown_stats(self.nav, self.date)

    def calculate_interval_return(
        self, interval: list[IntervalReturnETC]
    ) -> list[IntervalReturnETC]:
        interval_return_list = []
        for interval_item in interval:
            if interval_item.start_date >= interval_item.end_date:
                raise ValueError(
                    f"interval {interval_item.name} 的 start_date 必须早于 end_date"
                )
            if (
                interval_item.start_date >= self.begin_date
                and interval_item.end_date <= self.end_date
                and interval_item.start_date in self.date
                and interval_item.end_date in self.date
            ):
                start_idx = self._date_index[interval_item.start_date]
                end_idx = self._date_index[interval_item.end_date]
                interval_nav = self.nav[start_idx : end_idx + 1]
                if len(interval_nav) <= 5:
                    interval_item = interval_item.update(
                        interval_return=interval_nav[-1] / interval_nav[0] - 1,
                        interval_MDD=np.nan,
                    )
                else:
                    interval_metric = curve_analysis(
                        interval_nav,
                        self.date[start_idx : end_idx + 1],
                    )
                    interval_item = interval_item.update(
                        interval_return=interval_metric["区间收益率"],
                        interval_annual_return=interval_metric["年化收益率"],
                        interval_annual_vol=interval_metric["年化波动率"],
                        interval_MDD=interval_metric["最大回撤"],
                        interval_sharpe=interval_metric["夏普比率"],
                        interval_karma=interval_metric["卡玛比率"],
                    )
            # 无论算没算出来, 都盖上 as_of, 避免下游拿到 NaN 时不知道截止到哪天
            interval_item = interval_item._replace(as_of=self.as_of)
            interval_return_list.append(interval_item)
        return interval_return_list

    @staticmethod
    def generate_intervals(
        last_day: np.datetime64, last_week_day: np.datetime64
    ) -> list[IntervalReturnETC]:
        """
        生成预设的区间列表
        params:
            last_day: 一般为过去的最近一周的最后一个交易日
            last_week_day: last_day 的上一个last_day, 用于计算当周
        return:
            返回预设的区间列表
        """
        _, weekly_trade_date = generate_trading_date(
            last_day - np.timedelta64(380, "D"),
            last_day.astype("datetime64[D]") + np.timedelta64(10, "D"),
        )
        recent_month_day = np.datetime64(
            weekly_trade_date[weekly_trade_date >= last_day - np.timedelta64(30, "D")][
                0
            ]
        )
        year_begin_day = np.datetime64(
            weekly_trade_date[weekly_trade_date >= last_day.astype("datetime64[Y]")][0]
        )
        recent_year_day = np.datetime64(
            weekly_trade_date[weekly_trade_date >= last_day - np.timedelta64(365, "D")][
                0
            ]
        )
        intervals = [
            IntervalReturnETC("recent_week", last_week_day, last_day),
            IntervalReturnETC("recent_month", recent_month_day, last_day),
            IntervalReturnETC("ytd", year_begin_day, last_day),
            IntervalReturnETC("recent_year", recent_year_day, last_day),
            IntervalReturnETC(
                "y2024", np.datetime64("2023-12-29"), np.datetime64("2024-12-27")
            ),
            IntervalReturnETC(
                "y2023", np.datetime64("2022-12-30"), np.datetime64("2023-12-29")
            ),
            IntervalReturnETC(
                "y2022", np.datetime64("2021-12-31"), np.datetime64("2022-12-30")
            ),
        ]
        return intervals


if __name__ == "__main__":
    # 自包含示例: 不依赖任何外部 CSV (data/ 目录不入库).
    # 用固定种子的随机游走造一条日频净值, 并在 2022 年下半年压出一段回撤,
    # 这样指标看起来像真的 (固定种子 -> 输出可复现).
    trading_date, _ = generate_trading_date(
        np.datetime64("2021-01-04"), np.datetime64("2025-11-21")
    )
    rng = np.random.default_rng(7)
    daily_return = rng.normal(0.0004, 0.009, trading_date.size)
    drawdown_window = (trading_date >= np.datetime64("2022-06-01")) & (
        trading_date < np.datetime64("2022-11-01")
    )
    daily_return[drawdown_window] -= 0.0025
    nav = 1.0 * np.cumprod(1 + daily_return)

    metric = NavMetric(name="demo", nav=nav, date=trading_date)
    print(metric)
    print(f"日历核对边界: {metric.trading_calendar_coverage.describe()}\n")

    base_interval = NavMetric.generate_intervals(
        last_week_day=np.datetime64("2025-11-14"),
        last_day=np.datetime64("2025-11-21"),
    )
    for interval in metric.calculate_interval_return(base_interval):
        print(interval)
    print("\n最深的几段回撤:")
    _, table = metric.drawdown_info()
    print(table.nsmallest(3, "max_drawdown").to_string(index=False))
