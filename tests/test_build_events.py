"""Tests for orb/build_events.py: trade labels on hand-built bars, and a leakage check.

Run from the project folder:
    python -m pytest
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from orb import build_events as be


# ---------------------------------------------------------------- label_trade

def bars(rows):
    """rows of (open, high, low, close) -> four float arrays."""
    a = np.array(rows, dtype=float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def test_long_target_first():
    # entry 100, stop 98 -> R = 2, target 103
    label, r, i, reason = be.label_trade(1, 100.0, 98.0, *bars([
        (100, 101, 99, 100.5), (100.5, 103.2, 100, 103), (103, 103, 97, 97)]))
    assert (label, r, i, reason) == (1, 1.5, 1, "target")


def test_long_stop_first():
    label, r, i, reason = be.label_trade(1, 100.0, 98.0, *bars([
        (100, 101, 99, 99.5), (99.5, 99.6, 97.9, 98.5), (98.5, 104, 98.5, 104)]))
    assert (label, i, reason) == (0, 1, "stop")
    assert r == pytest.approx(-1.0)


def test_both_in_one_bar_is_a_loss():
    label, r, i, reason = be.label_trade(1, 100.0, 98.0, *bars([
        (100, 103.5, 97.5, 101)]))
    assert (label, i, reason) == (0, 0, "both")
    assert r == pytest.approx(-1.0)


def test_gap_through_stop_fills_at_open():
    label, r, _, reason = be.label_trade(1, 100.0, 98.0, *bars([
        (100, 100.5, 99, 99.5), (97, 97.5, 96.5, 97)]))
    assert (label, reason) == (0, "stop")
    assert r == pytest.approx(-1.5)          # filled at 97, not 98


def test_time_exit_marks_to_last_close():
    label, r, i, reason = be.label_trade(1, 100.0, 98.0, *bars([
        (100, 101, 99, 100.5), (100.5, 102, 100, 101)]))
    assert (label, i, reason) == (0, 1, "time")
    assert r == pytest.approx(0.5)


def test_short_mirrors_long():
    # short: entry 100, stop 102 -> R = 2, target 97
    label, r, i, reason = be.label_trade(-1, 100.0, 102.0, *bars([
        (100, 101, 99, 99.5), (99.5, 100, 96.8, 97)]))
    assert (label, r, i, reason) == (1, 1.5, 1, "target")
    label, r, _, reason = be.label_trade(-1, 100.0, 102.0, *bars([
        (100, 102.1, 99.5, 101)]))
    assert (label, reason) == (0, "stop")
    assert r == pytest.approx(-1.0)


def test_find_signal_ignores_opening_range_bars():
    minute = np.arange(20)
    close = np.full(20, 100.0)
    close[17] = 101.0
    assert be.find_signal(minute, close, 100.5, 99.5) == (17, 1)
    close[18] = 99.0
    assert be.find_signal(minute, close, 100.5, 99.5) == (17, 1)   # first breakout only
    assert be.find_signal(minute, np.full(20, 100.0), 100.5, 99.5) is None


# ---------------------------------------------------------------- synthetic market

def weekdays(start: date, n: int) -> list[date]:
    days, d = [], start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def synthetic_raw(ticker: str, sessions: list[date], seed: int) -> pd.DataFrame:
    """Random-walk 1-minute bars, 04:00-15:59 ET, in the raw Massive layout."""
    rng = np.random.default_rng(seed)
    frames, price = [], 100.0
    minutes = np.arange(be.PREMARKET_START, be.FULL_CLOSE)
    for d in sessions:
        steps = rng.normal(0, 0.0008, len(minutes))
        steps[minutes < 0] *= 0.3
        close = price * np.exp(np.cumsum(steps))
        open_ = np.r_[price, close[:-1]]
        wiggle = np.abs(rng.normal(0, 0.0004, len(minutes))) * close
        high = np.maximum(open_, close) + wiggle
        low = np.minimum(open_, close) - wiggle
        volume = rng.integers(1_000, 50_000, len(minutes)).astype(float)
        volume[minutes < 0] /= 20
        local = pd.Timestamp(d).tz_localize(be.md.MARKET_TZ) + pd.to_timedelta(
            be.OPEN_MINUTE + minutes, unit="min")
        frames.append(pd.DataFrame({
            "ticker": ticker, "volume": volume, "vwap": (high + low + close) / 3,
            "open": open_, "close": close, "high": high, "low": low,
            "timestamp": local.tz_convert("UTC"), "transactions": (volume // 50).astype(int),
        }))
        price = close[-1] * np.exp(rng.normal(0, 0.005))   # overnight gap
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def market():
    sessions = weekdays(date(2025, 1, 6), 40)
    close_minute = {d: be.FULL_CLOSE for d in sessions}
    return sessions, close_minute


def build(raw, spy, sessions, close_minute):
    context = be.build_market_context(spy, close_minute)
    return be.build_ticker_events(raw, context, close_minute, sessions)


def test_events_are_built_after_warmup(market):
    sessions, close_minute = market
    events = build(synthetic_raw("AAA", sessions, 1), synthetic_raw("SPY", sessions, 2),
                   sessions, close_minute)
    assert len(events) > 5
    assert events["session"].min() > sessions[be.TRAIL_DAYS - 1]
    assert events["signal_minute"].ge(be.OR_BARS).all()
    assert events[be.FEATURES].notna().all().all()
    assert set(events["label"]) <= {0, 1}


@pytest.mark.parametrize("day_index", [-1, -5, -12])
def test_features_ignore_bars_after_the_signal(market, day_index):
    """Rescale every bar after the signal bar (that day and all later days, for the
    ticker and SPY). No feature on that event may change; the outcome may."""
    sessions, close_minute = market
    raw = synthetic_raw("AAA", sessions, 3)
    spy = synthetic_raw("SPY", sessions, 4)
    before = build(raw, spy, sessions, close_minute)
    event = before[before["session"] <= sessions[day_index]].iloc[-1]

    signal_time = (pd.Timestamp(event["session"]).tz_localize(be.md.MARKET_TZ)
                   + pd.Timedelta(minutes=be.OPEN_MINUTE + int(event["signal_minute"])))
    rng = np.random.default_rng(5)

    def perturb(frame):
        frame = frame.copy()
        later = frame["timestamp"] > signal_time
        scale = np.exp(rng.normal(0, 0.02, later.sum()))
        for col in ("open", "high", "low", "close", "vwap"):
            frame.loc[later, col] *= scale
        frame.loc[later, "volume"] *= rng.uniform(0.1, 10, later.sum())
        return frame

    after = build(perturb(raw), perturb(spy), sessions, close_minute)
    row_before = before[before["session"] == event["session"]][be.FEATURES]
    row_after = after[after["session"] == event["session"]][be.FEATURES]
    pd.testing.assert_frame_equal(row_before.reset_index(drop=True),
                                  row_after.reset_index(drop=True))
    # every earlier event is unchanged too, outcomes included
    earlier = before["session"] < event["session"]
    pd.testing.assert_frame_equal(before[earlier].reset_index(drop=True),
                                  after[after["session"] < event["session"]].reset_index(drop=True))


def test_split_tags_embargo_and_test():
    all_sessions = [date(2025, 12, 30), date(2025, 12, 31), date(2026, 1, 2), date(2026, 1, 5)]
    tags = be.tag_split(pd.Series(all_sessions), all_sessions)
    assert tags.tolist() == ["dev", "dev", "embargo", "test"]
