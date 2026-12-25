"""
Score past calls (scanner signals and logged decisions) against SPY.

Both returns come from freshly downloaded, adjusted prices. The price stored with
a call is not used: a split or dividend since then would distort the result.
"""
from bisect import bisect_left, bisect_right
from datetime import date, datetime, timedelta

import polars as pl

BENCHMARK = 'SPY'
DEFAULT_HORIZON_DAYS = 30


def call_date(moment: datetime) -> date:
    """First date whose close a call made at `moment` (New York time) could trade at."""
    day = moment.date()
    return day + timedelta(days=1) if moment.hour >= 16 else day


def score_call(direction: str, called_on: date, horizon_days: int,
               stock: pl.DataFrame | None, benchmark: pl.DataFrame | None,
               today: date) -> dict:
    """
    Entry is the first close on or after called_on; exit is the last close within
    horizon_days of entry, but at least one trading day later. Until that exit is
    in the past the call is 'open' and measured to the latest close.

    score_pct is positive when the call was right: stock minus SPY for a BUY,
    SPY minus stock for a SELL. A HOLD gets returns but no score.
    """
    out = {'status': 'no_data', 'entry_date': None, 'exit_date': None,
           'stock_return_pct': None, 'spy_return_pct': None,
           'score_pct': None, 'correct': None}
    if stock is None or benchmark is None:
        return out

    days = [d.date() for d in stock['Datetime'].to_list()]
    spy_days = [d.date() for d in benchmark['Datetime'].to_list()]
    entry = bisect_left(days, called_on)
    if called_on < days[0] or called_on < spy_days[0]:
        return out                      # older than the downloaded history
    if entry >= len(days):
        return {**out, 'status': 'open'}    # no close since the call yet

    if entry == len(days) - 1:          # entered on the latest close: nothing to measure
        return {**out, 'status': 'open', 'entry_date': str(days[entry])}

    end = days[entry] + timedelta(days=horizon_days)
    target = max(bisect_right(days, end) - 1, entry + 1)
    exit_ = min(target, len(days) - 1)
    completed = today > end and target < len(days) and days[exit_] < today

    def _return(closes, start, stop):
        return (closes[stop] / closes[start] - 1) * 100

    stock_ret = _return(stock['Close'], entry, exit_)
    spy_ret = _return(benchmark['Close'],
                      max(bisect_right(spy_days, days[entry]) - 1, 0),
                      max(bisect_right(spy_days, days[exit_]) - 1, 0))
    score = {'BUY': stock_ret - spy_ret, 'SELL': spy_ret - stock_ret}.get(direction)
    return {
        'status':           'completed' if completed else 'open',
        'entry_date':       str(days[entry]),
        'exit_date':        str(days[exit_]),
        'stock_return_pct': round(stock_ret, 2),
        'spy_return_pct':   round(spy_ret, 2),
        'score_pct':        None if score is None else round(score, 2),
        'correct':          score > 0 if completed and score is not None else None,
    }


def totals(scored: list[dict]) -> dict:
    """Hit rate and mean score over completed BUY and SELL calls only."""
    done = [s for s in scored if s['correct'] is not None]
    right = sum(s['correct'] for s in done)
    return {
        'calls':             len(scored),
        'completed_scored':  len(done),
        'correct':           right,
        'hit_rate_pct':      round(right / len(done) * 100, 1) if done else None,
        'average_score_pct': round(sum(s['score_pct'] for s in done) / len(done), 2)
                             if done else None,
    }
