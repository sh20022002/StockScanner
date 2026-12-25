"""
Build one symbol's analysis for the MCP server: verdict, how it was reached,
out-of-sample results and the caveats that go with them.
"""
import math
import re
import threading
from datetime import datetime

import polars as pl

import scanner
import scraping
import strategy

MIN_TRADES = 10
STALE_DAYS = 5

_SYMBOL = re.compile(r'[A-Z][A-Z0-9]{0,5}(-[A-Z]{1,2})?')

# yfinance keeps a download's state in module globals, so two at once mix up
# their results. Claude does call tools in parallel.
_download_lock = threading.Lock()


def normalise_symbol(raw: str) -> str:
    symbol = scraping.yahoo_symbol(raw)
    if not _SYMBOL.fullmatch(symbol):
        raise ValueError(f'{raw[:20]!r} is not a valid US ticker symbol.')
    return symbol


def load_prices(symbols: list[str]) -> dict[str, pl.DataFrame]:
    """Two years of daily bars with indicators. Symbols without data are absent."""
    with _download_lock:
        return scraping.batch_download(symbols, period=scanner.DEFAULT_PERIOD,
                                       interval='1d', quiet=True)


def evaluate(symbol: str, df: pl.DataFrame) -> tuple[str | None, list[dict]]:
    """(selected strategy, results), with the daily equity series included."""
    return strategy.Strategy(symbol).evaluate_strategies(
        df, timeframe='1d', train_fraction=scanner.TRAIN_FRACTION, record_equity=True)


def _num(value):
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), 2)


def _metrics(m: dict) -> dict:
    return {k: _num(m.get(k)) for k in
            ('roi', 'benchmark_roi', 'excess_roi', 'win_rate', 'trades', 'max_drawdown')}


def data_warnings(df: pl.DataFrame, now: datetime) -> list[str]:
    last = df['Datetime'][-1].date()
    out = []
    if last == now.date() and now.hour < 16:
        out.append("Today's bar is still forming; the verdict can change before the close.")
    if (now.date() - last).days > STALE_DAYS:
        out.append(f'Prices are old: the last bar is from {last}.')
    if len(df) < 200:
        out.append(f'Only {len(df)} daily bars, so the 200-day average is unavailable.')
    return out


def summarise(symbol: str, df: pl.DataFrame, best: str | None, results: list[dict],
              fundamentals: dict | None, now: datetime) -> dict:
    verdict = strategy.what_is_signal(best, results, scanner.DEFAULT_LOOKBACK,
                                      min_margin=scanner.DEFAULT_MIN_MARGIN)
    votes = strategy.strategy_votes(results, scanner.DEFAULT_LOOKBACK)
    names = {True: 'BUY', False: 'SELL', None: 'silent'}
    by_name = {r['strategy_func']: r for r in results}
    chosen = by_name.get(best)

    if verdict is None:
        decided_by = 'Nothing: no clear signal on the latest bar.'
    elif votes.get(best) is not None:
        decided_by = f'The selected strategy ({best}) fired on the latest bar.'
    else:
        decided_by = (f'A vote. The selected strategy ({best}) was silent, so its results '
                      'below did not produce this verdict, and the vote was not backtested.')

    warnings = data_warnings(df, now)
    if not fundamentals:
        warnings.append('No valuation data (P/E, EPS) came back from Yahoo.')
    if chosen:
        m = chosen['risk_metrics']
        if m['trades'] < MIN_TRADES:
            warnings.append(f"{best} made only {m['trades']} out-of-sample trades; "
                            'its results may be luck.')
        if m['excess_roi'] <= 0:
            warnings.append(f'{best} did not beat buy-and-hold out of sample.')

    def sma(window):
        return _num(df[f'SMA{window}'][-1])

    return {
        'symbol':       symbol,
        'last_bar':     str(df['Datetime'][-1].date()),
        'close':        _num(df['Close'][-1]),
        'verdict':      names[verdict] if verdict is not None else 'NO SIGNAL',
        'decided_by':   decided_by,
        'warnings':     warnings,
        'votes':        {name: names[v] for name, v in votes.items()},
        'selected_strategy': best,
        'selected_results': {
            'in_sample':     _metrics(chosen['train_metrics']),
            'out_of_sample': _metrics(chosen['risk_metrics']),
        } if chosen else None,
        'all_strategies_out_of_sample': {
            name: _metrics(r['risk_metrics']) for name, r in by_name.items()},
        'indicators': {
            'rsi': _num(df['RSI'][-1]), 'atr': _num(df['ATR'][-1]),
            'sma20': sma(20), 'sma50': sma(50), 'sma150': sma(150), 'sma200': sma(200)},
        'fundamentals': {k: _num(v) for k, v in fundamentals.items()}
                        if fundamentals else None,
    }


def analyse(symbols: list[str]) -> tuple[list[dict], dict[str, str]]:
    """(summaries in the order asked, {symbol: reason} for the ones that failed)"""
    prices = load_prices(symbols)
    fundamentals = scraping.get_fundamentals(list(prices), quiet=True)
    now = scraping.get_exchange_time()
    done, failed = [], {}
    for symbol in symbols:
        df = prices.get(symbol)
        if df is None:
            failed[symbol] = (f'No usable prices from Yahoo (unknown ticker, download '
                              f'failure, or under {scraping.MIN_BARS} daily bars).')
            continue
        best, results = evaluate(symbol, df)
        if not results:
            failed[symbol] = 'No strategy could be evaluated.'
            continue
        done.append(summarise(symbol, df, best, results, fundamentals.get(symbol), now))
    return done, failed
