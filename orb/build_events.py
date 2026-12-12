"""Build one opening-range-breakout (ORB) event per ticker-day from raw 1-minute bars.

PML project (CS 4771): can a classifier pick out which opening range breakouts are
worth taking? This script makes the modelling table. It reads only the raw Massive
bars in data/raw/ (04:00-19:59 ET); calendar and bar cleaning are in market_data.py.
Nothing here depends on the Deep Learning volatility project.

Trade rules (fixed Oct 25, 2026, before any results):
    opening range   high / low of the 9:30-9:44 bars (at least MIN_OR_BARS present)
    signal          first 1-minute close outside the range at 9:45 or later, one per day
    entry           open of the next bar, which must come before the time exit
    stop            opposite side of the range; R = |entry - stop|. An entry that opens
                    through the stop is kept as a loss at -1 R (exit_reason entry_through_stop)
    target          TARGET_R * R from entry
    time exit       15:55 ET (close of the last bar before 15:55)
    label           1 = target hit first; 0 = stop first, both in one bar, or time exit

Features use bars stamped at or before the signal bar, plus earlier sessions only.
tests/test_build_events.py checks this by changing every later bar.

Most days have one event. A day has none if: the ticker has too few opening-range bars,
there is no close outside the range, no entry bar comes before 15:55, or the day is in
the first TRAIL_DAYS sessions (warm-up for the trailing statistics).

Output columns: ticker, session, split (dev / embargo / test), sector, asset_type,
the FEATURES below, and the outcome columns label, r_multiple, exit_reason,
exit_minute, entry, stop, target.

Usage:
    python -u -m orb.build_events
    python -u -m orb.build_events --tickers SPY AAPL NVDA --out data/events/trial.parquet
"""

import argparse
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from orb import market_data as md

PROJECT_DIR = md.PROJECT_DIR
UNIVERSE_PATH = PROJECT_DIR / "data" / "ticker_universe_150.csv"
OUT_PATH = PROJECT_DIR / "data" / "events" / "events.parquet"
MARKET_TICKER = "SPY"

OPEN_MINUTE = 9 * 60 + 30            # 9:30 ET as minutes after midnight
PREMARKET_START = 4 * 60 - OPEN_MINUTE   # 04:00 ET, in minutes since the open (-330)
FULL_CLOSE = 390                     # 16:00, minutes since open
HALF_DAY_CLOSE = 210                 # 13:00 early close
OR_BARS = 15                         # 9:30-9:44
MIN_OR_BARS = 10
TIME_EXIT = 385                      # 15:55, minutes since open
TARGET_R = 1.5
ATR_DAYS = 14
TRAIL_DAYS = 20                      # window for trailing medians and close-to-close vol
TEST_START = date(2026, 1, 2)        # first session of the locked test year
EMBARGO_SESSIONS = 1                 # sessions at the start of TEST_START used by nothing

FEATURES = [
    "direction", "signal_minute", "entry_delay",
    "or_width_log", "or_width_atr", "risk_atr", "breakout_strength",
    "gap_log", "gap_atr", "gap_dir",
    "or_rel_volume", "signal_rel_volume", "vwap_dist_atr",
    "pm_rel_volume", "pm_range_log", "pm_bars",
    "prev_return_dir", "prev_range_atr", "rv20",
    "spy_ret_dir", "spy_or_state", "spy_aligned", "spy_gap_log",
    "day_of_week",
]
OUTCOMES = ["label", "r_multiple", "exit_reason", "exit_minute", "entry", "stop", "target"]


# ---------------------------------------------------------------- bars and daily stats

def prepare_bars(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean raw bars and add `session` (ET date) and `minute` (minutes since 9:30)."""
    bars = md.drop_bad_bars(raw).sort_values("timestamp")
    local = pd.to_datetime(bars["timestamp"], utc=True).dt.tz_convert(md.MARKET_TZ)
    bars = bars.assign(
        session=local.dt.date.values,
        minute=(local.dt.hour * 60 + local.dt.minute - OPEN_MINUTE).values,
    )
    return bars[local.dt.day_of_week.values < 5].reset_index(drop=True)


def daily_stats(bars: pd.DataFrame, close_minute: dict[date, int]) -> pd.DataFrame:
    """One row per session in close_minute: today's pre-open facts + trailing statistics.

    Columns named prev_* / *_med / atr / rv20 use earlier sessions only. Of today's
    values only open, or_volume and pm_* are known at signal time (9:45 or later).
    """
    bars = bars[bars["session"].isin(close_minute)]
    closes_at = bars["session"].map(close_minute)
    regular = bars[(bars["minute"] >= 0) & (bars["minute"] < closes_at)]
    premarket = bars[(bars["minute"] >= PREMARKET_START) & (bars["minute"] < 0)]

    day = regular.groupby("session").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"),
    )
    day["or_volume"] = regular[regular["minute"] < OR_BARS].groupby("session")["volume"].sum()
    pm = premarket.groupby("session").agg(
        pm_volume=("volume", "sum"), pm_high=("high", "max"),
        pm_low=("low", "min"), pm_bars=("volume", "size"),
    )
    day = day.join(pm, how="left")
    day["pm_volume"] = day["pm_volume"].fillna(0.0)
    day["pm_bars"] = day["pm_bars"].fillna(0).astype(int)

    prev_close = day["close"].shift(1)
    true_range = np.maximum(day["high"], prev_close) - np.minimum(day["low"], prev_close)
    true_range = true_range.fillna(day["high"] - day["low"])
    log_return = np.log(day["close"] / prev_close)

    day["prev_close"] = prev_close
    day["atr"] = true_range.rolling(ATR_DAYS).mean().shift(1)
    day["rv20"] = log_return.rolling(TRAIL_DAYS).std().shift(1)
    day["prev_return"] = log_return.shift(1)
    day["prev_range"] = (day["high"] - day["low"]).shift(1)
    day["or_volume_med"] = day["or_volume"].rolling(TRAIL_DAYS).median().shift(1)
    day["pm_volume_med"] = day["pm_volume"].rolling(TRAIL_DAYS).median().shift(1)
    return day


# ---------------------------------------------------------------- trade rules

def opening_range(minute: np.ndarray, high: np.ndarray, low: np.ndarray):
    """(or_high, or_low, n_bars) from the 9:30-9:44 bars, or None if too few bars."""
    in_or = minute < OR_BARS
    if in_or.sum() < MIN_OR_BARS:
        return None
    return high[in_or].max(), low[in_or].min(), int(in_or.sum())


def find_signal(minute: np.ndarray, close: np.ndarray, or_high: float, or_low: float):
    """(bar index, direction) of the first close outside the range at 9:45+, or None."""
    after_or = minute >= OR_BARS
    outside = after_or & ((close > or_high) | (close < or_low))
    hits = np.flatnonzero(outside)
    if hits.size == 0:
        return None
    i = int(hits[0])
    return i, (1 if close[i] > or_high else -1)


def label_trade(direction: int, entry: float, stop: float, opens: np.ndarray,
                highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
                target_r: float = TARGET_R):
    """Walk the bars from the entry bar to the last bar before the time exit.

    Returns (label, r_multiple, exit index, exit reason). A short is handled by
    negating prices, so it runs through the same long-only logic. Fills are
    conservative: the target fills exactly at the target; the stop fills at the stop,
    or at the bar's open if the bar opens past it; a bar touching both is a loss.
    """
    if direction < 0:
        opens, highs, lows, closes = -opens, -lows, -highs, -closes
        entry, stop = -entry, -stop
    risk = entry - stop
    target = entry + target_r * risk
    n = len(opens)

    stop_hits = np.flatnonzero(lows <= stop)
    target_hits = np.flatnonzero(highs >= target)
    first_stop = int(stop_hits[0]) if stop_hits.size else n
    first_target = int(target_hits[0]) if target_hits.size else n

    if first_stop == n and first_target == n:
        return 0, (closes[-1] - entry) / risk, n - 1, "time"
    if first_stop <= first_target:
        fill = min(opens[first_stop], stop)
        reason = "both" if first_stop == first_target else "stop"
        return 0, (fill - entry) / risk, first_stop, reason
    return 1, target_r, first_target, "target"


# ---------------------------------------------------------------- market context

def build_market_context(raw_spy: pd.DataFrame, close_minute: dict[date, int]) -> dict:
    """Per session: SPY minute/close arrays, open, first breakout (minute, dir), gap."""
    bars = prepare_bars(raw_spy)
    day = daily_stats(bars, close_minute)
    context = {}
    for session, g in bars[(bars["minute"] >= 0)].groupby("session"):
        if session not in day.index:
            continue
        g = g[g["minute"] < close_minute[session]]
        minute, close = g["minute"].to_numpy(), g["close"].to_numpy()
        orr = opening_range(minute, g["high"].to_numpy(), g["low"].to_numpy())
        signal = find_signal(minute, close, orr[0], orr[1]) if orr else None
        context[session] = {
            "minute": minute, "close": close, "open": day.at[session, "open"],
            "break_minute": minute[signal[0]] if signal else np.inf,
            "break_dir": signal[1] if signal else 0,
            "gap_log": np.log(day.at[session, "open"] / day.at[session, "prev_close"]),
        }
    return context


def market_features(context: dict, session: date, signal_minute: int, direction: int) -> dict:
    """SPY state using SPY bars at or before the signal minute only."""
    spy = context.get(session)
    if spy is None:
        return {"spy_ret_dir": np.nan, "spy_or_state": np.nan,
                "spy_aligned": np.nan, "spy_gap_log": np.nan}
    upto = np.searchsorted(spy["minute"], signal_minute, side="right") - 1
    ret = np.log(spy["close"][upto] / spy["open"]) if upto >= 0 else 0.0
    state = spy["break_dir"] if spy["break_minute"] <= signal_minute else 0
    return {"spy_ret_dir": direction * ret, "spy_or_state": state,
            "spy_aligned": direction * state, "spy_gap_log": spy["gap_log"]}


# ---------------------------------------------------------------- events

def build_ticker_events(raw: pd.DataFrame, market: dict, close_minute: dict[date, int],
                        event_sessions: list[date], skips: Counter | None = None) -> pd.DataFrame:
    """All ORB events for one ticker. `skips` (if given) counts why days have no event."""
    skips = Counter() if skips is None else skips
    bars = prepare_bars(raw)
    day = daily_stats(bars, close_minute)
    regular = bars[(bars["minute"] >= 0) & (bars["minute"] < FULL_CLOSE)]
    by_session = {s: g for s, g in regular.groupby("session")}

    rows = []
    for session in event_sessions:
        g = by_session.get(session)
        if g is None or session not in day.index:
            skips["no_bars"] += 1
            continue
        stats = day.loc[session]
        if not np.isfinite([stats["atr"], stats["rv20"], stats["or_volume_med"],
                            stats["pm_volume_med"], stats["prev_close"]]).all():
            skips["warmup"] += 1
            continue

        minute = g["minute"].to_numpy()
        o, h, l, c = (g[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
        vol = g["volume"].to_numpy(dtype=float)
        vwap = g["vwap"].to_numpy(dtype=float)

        orr = opening_range(minute, h, l)
        if orr is None:
            skips["thin_or"] += 1
            continue
        or_high, or_low, n_or = orr
        if or_high <= or_low:
            skips["flat_or"] += 1
            continue
        signal = find_signal(minute, c, or_high, or_low)
        if signal is None:
            skips["no_breakout"] += 1
            continue
        s, direction = signal
        if s + 1 >= len(minute) or minute[s + 1] >= TIME_EXIT:
            skips["no_entry_bar"] += 1
            continue

        entry = o[s + 1]
        stop = or_low if direction > 0 else or_high
        risk = (entry - stop) * direction
        trade = slice(s + 1, int(np.searchsorted(minute, TIME_EXIT)))
        if risk <= 0:
            # The entry bar opened through the stop. The order was already placed at the
            # signal close, so the event stays: an immediate loss, booked at -1 R.
            label, r_mult, exit_i, reason = 0, -1.0, 0, "entry_through_stop"
        else:
            label, r_mult, exit_i, reason = label_trade(direction, entry, stop, o[trade],
                                                        h[trade], l[trade], c[trade])

        atr = stats["atr"]
        width = or_high - or_low
        upto = slice(0, s + 1)                          # bars known at the signal close
        session_vwap = np.sum(vwap[upto] * vol[upto]) / max(np.sum(vol[upto]), 1.0)
        gap = np.log(stats["open"] / stats["prev_close"])
        or_volume = vol[minute < OR_BARS].sum()
        row = {
            "session": session,
            "direction": direction,
            "signal_minute": int(minute[s]),
            "entry_delay": int(minute[s + 1] - minute[s] - 1),
            "or_width_log": np.log(or_high / or_low),
            "or_width_atr": width / atr,
            "risk_atr": direction * (c[s] - stop) / atr,   # signal close, not the later entry
            "breakout_strength": direction * (c[s] - (or_high if direction > 0 else or_low)) / width,
            "gap_log": gap,
            "gap_atr": (stats["open"] - stats["prev_close"]) / atr,
            "gap_dir": direction * gap,
            "or_rel_volume": np.log1p(or_volume) - np.log1p(stats["or_volume_med"]),
            "signal_rel_volume": np.log1p(vol[s]) - np.log1p(or_volume / n_or),
            "vwap_dist_atr": direction * (c[s] - session_vwap) / atr,
            "pm_rel_volume": np.log1p(stats["pm_volume"]) - np.log1p(stats["pm_volume_med"]),
            "pm_range_log": (np.log(stats["pm_high"] / stats["pm_low"])
                             if stats["pm_bars"] > 0 else 0.0),
            "pm_bars": int(stats["pm_bars"]),
            "prev_return_dir": direction * stats["prev_return"],
            "prev_range_atr": stats["prev_range"] / atr,
            "rv20": stats["rv20"],
            **market_features(market, session, int(minute[s]), direction),
            "day_of_week": session.weekday(),
            "label": label,
            "r_multiple": r_mult,
            "exit_reason": reason,
            "exit_minute": int(minute[trade][exit_i]),
            "entry": entry,
            "stop": stop,
            "target": entry + direction * TARGET_R * risk,
        }
        rows.append(row)
    return pd.DataFrame(rows, columns=["session", *FEATURES, *OUTCOMES])


def tag_split(sessions: pd.Series, all_sessions: list[date]) -> pd.Series:
    """dev before TEST_START; the first EMBARGO_SESSIONS test sessions are 'embargo'."""
    test_days = [d for d in all_sessions if d >= TEST_START]
    embargo = set(test_days[:EMBARGO_SESSIONS])
    return sessions.map(lambda d: "embargo" if d in embargo
                        else ("test" if d >= TEST_START else "dev"))


# ---------------------------------------------------------------- CLI

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tickers", nargs="+", help="default: every 'traded' ticker")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    return parser.parse_args()


def main():
    args = parse_args()
    universe = pd.read_csv(UNIVERSE_PATH).set_index("ticker")
    tickers = args.tickers or universe.index[universe["role"] == "traded"].tolist()
    missing = [t for t in tickers if not (md.DATA_DIR / f"{t}.parquet").exists()]
    if missing:
        sys.exit(f"no raw bars for: {' '.join(missing)}")

    sessions, half_days, outages = md.market_calendar()
    close_minute = {d: FULL_CLOSE for d in sessions + outages}
    close_minute.update({d: HALF_DAY_CLOSE for d in half_days})
    print(f"calendar: {len(sessions)} full sessions, {len(half_days)} half-days, "
          f"{len(outages)} outages", flush=True)

    market = build_market_context(md.load_bars(MARKET_TICKER), close_minute)
    frames, skips = [], Counter()
    for n, ticker in enumerate(tickers, 1):
        events = build_ticker_events(md.load_bars(ticker), market, close_minute, sessions, skips)
        events.insert(0, "ticker", ticker)
        frames.append(events)
        print(f"[{n}/{len(tickers)}] {ticker}: {len(events)} events", flush=True)

    events = pd.concat(frames, ignore_index=True)
    events.insert(2, "split", tag_split(events["session"], sessions))
    meta = universe.reindex(events["ticker"])
    events.insert(3, "sector", meta["sector"].fillna("ETF").to_numpy())
    events.insert(4, "asset_type", meta["asset_type"].to_numpy())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(args.out, index=False)
    print(f"\nwrote {len(events)} events to {args.out}", flush=True)
    print("days without an event: " + ", ".join(f"{k} {v}" for k, v in skips.most_common()))
    print(events["split"].value_counts().to_string())
    dev = events[events["split"] == "dev"]          # test outcomes stay unread until the end
    print(f"dev: win rate {dev['label'].mean():.3f}, mean R {dev['r_multiple'].mean():+.3f}")
    print(dev["exit_reason"].value_counts(normalize=True).to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()
