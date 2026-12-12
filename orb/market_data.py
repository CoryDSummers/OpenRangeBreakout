"""Load raw Massive minute bars, clean them, and build the trading calendar.

Copied (Nov 16, 2026) from the shared PML data pipeline
(~/PythonForMachineLearning/Project/DataProcessor.py), so this project runs on its
own. Only the data-layer helpers came over, not the volatility features.

Raw bars live in data/raw/<TICKER>.parquet: ticker, timestamp (UTC, bar start), open,
high, low, close, volume, vwap, transactions. 04:00-19:59 ET, split-adjusted at the
source (Massive `adjusted=true`), not dividend-adjusted.

Usage:
    from orb import market_data as md
    sessions, half_days, outages = md.market_calendar()
"""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).absolute().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "raw"

MARKET_TZ = "America/New_York"
SESSION_OPEN_MINUTE = 9 * 60 + 30   # 9:30 as minutes after midnight
SESSION_MINUTES = 390               # 9:30-16:00
CALENDAR_TICKER = "SPY"             # defines trading sessions
MIN_CALENDAR_BARS = 351             # fewer SPY bars (90% of 390) = feed outage
PRICE_COLUMNS = ["open", "high", "low", "close"]


def load_bars(ticker: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return pd.read_parquet(data_dir / f"{ticker}.parquet")


def minutes_since_open(timestamps: pd.Series) -> pd.Series:
    """0 = 9:30 bar ... 389 = 15:59 bar; negative or >= 390 is outside the session."""
    local = pd.to_datetime(timestamps, utc=True).dt.tz_convert(MARKET_TZ)
    return local.dt.hour * 60 + local.dt.minute - SESSION_OPEN_MINUTE


def filter_regular_hours(bars: pd.DataFrame) -> pd.DataFrame:
    """Keep weekday bars inside the session, with timestamps converted to ET."""
    bars = bars.copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True).dt.tz_convert(MARKET_TZ)
    minutes = minutes_since_open(bars["timestamp"])
    in_session = (minutes >= 0) & (minutes < SESSION_MINUTES)
    is_weekday = bars["timestamp"].dt.day_of_week < 5
    return bars[in_session & is_weekday]


def nyse_early_closes(years: set[int]) -> set[date]:
    """NYSE 13:00 closes: day after Thanksgiving, July 3 and Dec 24 when they are trading days.

    The bars can't show these: after-hours trading fills 13:00-16:00 on early-close days.
    """
    days = set()
    for year in years:
        nov1 = date(year, 11, 1)
        thanksgiving = nov1 + timedelta(days=(3 - nov1.weekday()) % 7 + 21)   # 4th Thursday
        days.add(thanksgiving + timedelta(days=1))
        if date(year, 7, 4).weekday() in (1, 2, 3, 4):    # July 4 on Tue-Fri
            days.add(date(year, 7, 3))
        if date(year, 12, 24).weekday() <= 3:             # Dec 24 on Mon-Thu
            days.add(date(year, 12, 24))
    return days


def market_calendar(data_dir: Path = DATA_DIR) -> tuple[list[date], list[date], list[date]]:
    """Full trading sessions, half-days and outage days, taken from CALENDAR_TICKER.

    An outage day is one where the calendar ticker has fewer than MIN_CALENDAR_BARS
    regular-hours bars: the data feed was down, not the market.
    """
    bars = filter_regular_hours(load_bars(CALENDAR_TICKER, data_dir))
    bars_per_day = bars.groupby(bars["timestamp"].dt.date).size()
    days = set(bars_per_day.index)
    half_days = days & nyse_early_closes({d.year for d in days})
    outages = set(bars_per_day.index[bars_per_day < MIN_CALENDAR_BARS]) - half_days
    return sorted(days - half_days - outages), sorted(half_days), sorted(outages)


def drop_bad_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Drop bars with a non-positive price, high < low or negative volume; dedupe timestamps."""
    prices = bars[PRICE_COLUMNS]
    bad = (prices <= 0).any(axis=1) | (bars["high"] < bars["low"]) | (bars["volume"] < 0)
    return bars[~bad].drop_duplicates("timestamp", keep="last")
