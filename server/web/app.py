"""
SmarTraid monitor station — FastAPI + Server-Sent Events.

Run with:  python server/run.py
       or:  uvicorn server.web.app:app --reload   (from the repo root)

The scanner runs as a background asyncio task inside this process. Each new
signal is persisted (server/signal_log.py) and pushed to every connected
browser over /api/stream without the browser having to poll or the page having
to reload.
"""
import asyncio
import json
import logging
import math
import os
import statistics
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# rl.live (torch) must import before scraping/strategy (pandas) — on Windows
# this process has been observed to access-violate loading torch's c10.dll if
# pandas' compiled extensions initialise first. Import order is the fix; see
# the longer comment in server/rl/features.py.
try:
    import rl.live as rl_live
except Exception as _rl_import_error:      # torch/RL stack is optional
    rl_live = None
    logging.getLogger('smartraid.web').warning(
        'RL live-inference hook unavailable: %s', _rl_import_error)

import polars as pl

import hmm_forecast
import long_term_screen
import scanner
import scraping
import signal_log
import strategy
from web.auth import BasicAuthMiddleware

log = logging.getLogger('smartraid.web')

STATIC_DIR = Path(__file__).parent / 'static'

app = FastAPI(title='SmarTraid Monitor Station')
# No-op unless SMARTRAID_USER/SMARTRAID_PASSWORD are both set — see web/auth.py.
app.add_middleware(BasicAuthMiddleware)


# ---------------------------------------------------------------------------
# JSON safety
# ---------------------------------------------------------------------------

def _clean(obj):
    """
    Replace NaN/Infinity with None recursively.

    Python's json module happily emits the literals NaN/Infinity by default,
    which is not valid JSON and makes JS's JSON.parse throw. Backtests can
    legitimately produce NaN (e.g. a strategy with zero trades), so scrub it
    at the API boundary rather than upstream.
    """
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def json_ok(payload):
    return _clean(payload)


# ---------------------------------------------------------------------------
# Scanner state — one scanner per process, shared by every connected browser
# ---------------------------------------------------------------------------

class ScannerState:
    """
    RL has no on/off switch here on purpose: it is always blended into a scan
    whenever server/rl/checkpoints/best.pt exists. `rl_available` in status()
    reports whether that's currently true; there is no companion flag to
    disable it when it is.
    """
    def __init__(self):
        self.running       = False
        self.starting      = False    # a start request is still loading its universe
        self.stop_event: threading.Event | None = None   # set to end the current scan early
        self.symbols: list[str] = []
        self.timeframe      = scanner.DEFAULT_TIMEFRAME
        self.lookback        = scanner.DEFAULT_LOOKBACK
        self.min_margin      = scanner.DEFAULT_MIN_MARGIN
        self.exchange        = 'all'          # key into scraping.EXCHANGE_GROUPS
        self.sector: str | None = None        # None = every sector
        self.min_market_cap  = scraping.DEFAULT_MIN_MARKET_CAP
        self.last_scan_at: str | None = None
        self.last_scan_count = 0
        self.last_error: str | None = None
        self.is_scanning     = False    # True only while a scan is actually in flight
        self.task: asyncio.Task | None = None
        self.subscribers: set[asyncio.Queue] = set()

    def status(self) -> dict:
        return {
            'running':          self.running,
            'is_scanning':      self.is_scanning,
            'symbols_count':    len(self.symbols),
            'timeframe':        self.timeframe,
            'lookback':         self.lookback,
            'min_margin':       self.min_margin,
            'exchange':         self.exchange,
            'sector':           self.sector,
            'min_market_cap':   self.min_market_cap,
            'rl_available':     rl_live is not None and rl_live.model_available(),
            'scan_interval_s':  scanner.scan_interval_seconds(self.timeframe),
            'market_open':      scraping.is_nyse_open(),
            'last_scan_at':     self.last_scan_at,
            'last_scan_count':  self.last_scan_count,
            'last_error':       self.last_error,
        }


state = ScannerState()

# Cancelling the asyncio task doesn't end the worker thread its scan runs on, so
# a stopped scan can still be winding down when the next one starts. The next
# one waits here instead of running alongside it.
_scan_lock = threading.Lock()


async def broadcast(event: dict):
    dead = []
    for q in state.subscribers:
        try:
            q.put_nowait(event)
        except asyncio.QueueFull:
            dead.append(q)
    for q in dead:
        state.subscribers.discard(q)


def _should_scan_this_iteration(force_first: bool, timeframe: str) -> bool:
    """
    force_first makes the very first scan after (re)starting run
    unconditionally, even for an intraday timeframe with the market closed —
    otherwise starting the scanner outside market hours shows an empty feed
    until the market opens, which reads as broken rather than "waiting."
    Every scan after that first one goes back to the normal
    scanner.should_scan_now gating.

    Pulled out as a pure function so it's testable without spinning up the
    asyncio loop it drives — see server/tests/test_web.py.
    """
    return force_first or scanner.should_scan_now(timeframe)


def _lt_row_to_signal(row: dict) -> dict:
    """
    Adapt a long_term_screen.screen() row into the signal-dict shape the feed,
    history table and signal_log already expect. It's a pass/fail
    fundamentals screen, not a backtested strategy, so the ROI-ish fields
    genuinely don't apply — left None rather than faked as 0 (the frontend's
    fmtPct already renders None as '—').
    """
    return {
        **row,
        'direction':     'BUY',   # the screen only surfaces buy-quality candidates
        'timeframe':     '1d',
        'roi':           None,
        'benchmark_roi': None,
        'excess_roi':    None,
        'win_rate':      None,
        'trades':        None,
        'avg_roi':       None,
        'avg_win_rate':  None,
    }


def _run_scan_cycle(on_signal, stop_event: threading.Event | None = None) -> tuple[int, int]:
    """
    The actual work for one scan cycle: the 12-strategy technical scan plus
    the long-term value screen, run off the event loop thread (called via
    asyncio.to_thread from _scanner_loop).

    Each result is pushed through on_signal the moment it's computed, not
    batched until the whole cycle finishes — a full-universe scan can run for
    minutes, and holding every signal back until the last symbol completes is
    the opposite of "live." The long-term screen runs in this same cycle,
    right after the technical scan, reusing its batch-downloaded frames when
    the scanner's own timeframe is already daily (SMA150 has to mean the
    daily 150-bar average — see long_term_screen's module docstring — so a
    non-daily scanner timeframe pays for its own small daily download here
    instead of reusing frames that would give it the wrong indicator).

    Only one cycle runs at a time; stop_event ends it early.

    Returns (technical_signal_count, long_term_signal_count) for status
    bookkeeping.
    """
    with _scan_lock:
        return _run_scan_cycle_locked(on_signal, stop_event)


def _run_scan_cycle_locked(on_signal, stop_event) -> tuple[int, int]:
    # Copied up front: a stop/start mid-scan rewrites these on `state`.
    symbols, timeframe = state.symbols, state.timeframe
    lookback, min_margin = state.lookback, state.min_margin

    def _stopped() -> bool:
        return stop_event is not None and stop_event.is_set()

    if _stopped():
        return 0, 0

    def _on_technical_result(entry, df):
        if rl_live is not None:
            try:
                rl_live.annotate([entry], {entry['symbol']: df})
            except Exception as e:
                log.warning('RL annotate failed for %s: %s', entry.get('symbol'), e)
        on_signal(entry)

    found, stock_data = scanner.scan(
        symbols, timeframe=timeframe, lookback=lookback,
        min_margin=min_margin, quiet=True, return_data=True,
        on_result=_on_technical_result, stop_event=stop_event,
    )
    if _stopped():
        return len(found), 0

    lt_stock_data = stock_data if timeframe == '1d' else None
    try:
        lt_rows = long_term_screen.screen(symbols, stock_data=lt_stock_data, timeframe='1d')
    except Exception as e:
        log.warning('long-term value screen failed: %s', e)
        lt_rows = []
    for row in lt_rows:
        if _stopped():
            break
        entry = _lt_row_to_signal(row)
        try:
            on_signal(entry)
        except Exception as e:
            # scanner.scan() already isolates on_result failures per-symbol
            # (see scan()'s _emit) — this loop needs the same guarantee so
            # one bad push (a write failure, a broken subscriber) doesn't
            # drop every long-term row after it.
            log.warning('on_signal failed for %s: %s', entry.get('symbol'), e)

    return len(found), len(lt_rows)


async def _scanner_loop(stop_event: threading.Event):
    """Mirrors scanner semantics from the old Streamlit thread, as an asyncio task."""
    force_first_scan = True
    loop = asyncio.get_running_loop()

    def _on_signal(entry: dict):
        # Runs on _run_scan_cycle's worker thread (asyncio.to_thread), not the
        # event loop thread — signal_log's own lock is a plain threading.Lock
        # so its file I/O is fine here directly, but reaching state.subscribers
        # and pushing over SSE has to hop back onto the loop.
        #
        # Defensive on purpose: scanner.scan() already isolates on_result
        # failures per-symbol (see scan()'s _emit), but _run_scan_cycle's
        # long-term-screen loop calls this directly with no such wrapper —
        # one bad write (e.g. a transient Windows file-lock on
        # signals_log.json) must not abort the rest of that loop, let alone
        # the whole scan cycle.
        try:
            fresh = signal_log.add_signals([entry])
        except Exception as e:
            log.warning('failed to log signal for %s: %s', entry.get('symbol'), e)
            return
        for fresh_entry in fresh:
            fut = asyncio.run_coroutine_threadsafe(
                broadcast({'type': 'signal', 'data': json_ok(fresh_entry)}), loop)
            fut.add_done_callback(
                lambda f: f.exception() and log.warning('signal broadcast failed: %s', f.exception()))

    while state.running:
        try:
            if _should_scan_this_iteration(force_first_scan, state.timeframe):
                # is_scanning is its own broadcast, separate from the one after
                # the scan completes below, so a slow scan (batch download +
                # 12 strategies x however many symbols, plus the long-term
                # screen) shows as "in progress" for its actual duration
                # instead of only flipping on and off around a single status
                # push. Individual signals are pushed by _on_signal as they're
                # found during the scan below, not held back until it returns.
                state.is_scanning = True
                await broadcast({'type': 'status', 'data': json_ok(state.status())})
                try:
                    technical_count, lt_count = await asyncio.to_thread(
                        _run_scan_cycle, _on_signal, stop_event)
                    state.last_scan_at = datetime.now(timezone.utc).isoformat()
                    state.last_scan_count = technical_count + lt_count
                    state.last_error = None
                finally:
                    state.is_scanning = False
                await broadcast({'type': 'status', 'data': json_ok(state.status())})
                wait = scanner.scan_interval_seconds(state.timeframe)
            else:
                await broadcast({'type': 'status', 'data': json_ok(state.status())})
                wait = scanner.CLOSED_MARKET_SLEEP
        except Exception as e:
            log.exception('scanner loop error')
            state.last_error = str(e)
            await broadcast({'type': 'status', 'data': json_ok(state.status())})
            wait = scanner.scan_interval_seconds(state.timeframe)
        finally:
            force_first_scan = False

        for _ in range(wait):
            if not state.running:
                return
            await asyncio.sleep(1)


# ---------------------------------------------------------------------------
# Static frontend
# ---------------------------------------------------------------------------

app.mount('/static', StaticFiles(directory=str(STATIC_DIR)), name='static')


@app.get('/')
def index():
    return FileResponse(STATIC_DIR / 'index.html')


@app.get('/m')
def mobile():
    return FileResponse(STATIC_DIR / 'mobile.html')


# ---------------------------------------------------------------------------
# Scanner control
# ---------------------------------------------------------------------------

def _resolve_exchanges(exchange: str) -> tuple:
    if exchange not in scraping.EXCHANGE_GROUPS:
        raise HTTPException(400, f'Unknown exchange "{exchange}".')
    return scraping.EXCHANGE_GROUPS[exchange]


def _resolve_sector(sector: str | None) -> str | None:
    """'' (an empty query param/form field) and None both mean 'every sector'."""
    sector = sector or None
    if sector is not None and sector not in scraping.GICS_SECTORS:
        raise HTTPException(400, f'Unknown sector "{sector}".')
    return sector


@app.get('/api/status')
def get_status():
    return json_ok(state.status())


@app.post('/api/scanner/start')
async def start_scanner(body: dict):
    if state.running or state.starting:
        raise HTTPException(409, 'Scanner already running')

    exchange = body.get('exchange', 'all')
    exchanges = _resolve_exchanges(exchange)
    sector = _resolve_sector(body.get('sector'))

    try:
        min_market_cap = float(body.get('min_market_cap', scraping.DEFAULT_MIN_MARKET_CAP))
    except (TypeError, ValueError):
        raise HTTPException(400, 'min_market_cap must be a number')
    if min_market_cap < 0:
        raise HTTPException(400, 'min_market_cap must not be negative')

    state.starting = True
    try:
        equities = await asyncio.to_thread(
            scraping.get_us_equities, min_market_cap, exchanges, sector)
    except Exception as e:
        raise HTTPException(502, f'Failed to load the US equities universe: {e}')
    finally:
        state.starting = False
    symbols = [e['symbol'] for e in equities]
    if not symbols:
        raise HTTPException(400, 'No symbols matched that exchange/sector/market cap filter.')

    state.symbols        = symbols
    state.timeframe       = body.get('timeframe', scanner.DEFAULT_TIMEFRAME)
    state.lookback         = int(body.get('lookback', scanner.DEFAULT_LOOKBACK))
    state.min_margin       = int(body.get('min_margin', scanner.DEFAULT_MIN_MARGIN))
    state.exchange          = exchange
    state.sector            = sector
    state.min_market_cap   = min_market_cap
    state.running          = True
    state.last_error       = None
    state.stop_event       = threading.Event()
    state.task = asyncio.create_task(_scanner_loop(state.stop_event))

    await broadcast({'type': 'status', 'data': json_ok(state.status())})
    return json_ok(state.status())


@app.post('/api/scanner/stop')
async def stop_scanner():
    state.running = False
    # Cancelling state.task while it's mid-scan races the loop's own finally
    # block that clears this — set it directly so the broadcast below can't
    # report a stale "still scanning" the instant after Stop was clicked.
    state.is_scanning = False
    if state.stop_event:
        state.stop_event.set()
    if state.task:
        state.task.cancel()
        state.task = None
    await broadcast({'type': 'status', 'data': json_ok(state.status())})
    return json_ok(state.status())


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

@app.get('/api/signals')
def get_signals(direction: str | None = None, symbol: str | None = None,
                horizon: str | None = None,
                limit: int = Query(200, ge=1, le=500)):
    """
    horizon: 'long_term' or 'short_mid' (see scanner.investment_horizon).
    Signals logged before this field existed have no 'horizon' key and are
    excluded by either specific filter — only 'All' (the default) shows them.
    """
    signals = signal_log.load_signals()
    if direction and direction != 'All':
        signals = [s for s in signals if s.get('direction') == direction]
    if symbol:
        needle = symbol.upper()
        signals = [s for s in signals if needle in s.get('symbol', '')]
    if horizon and horizon != 'All':
        signals = [s for s in signals if s.get('horizon') == horizon]
    return json_ok(signals[:limit])


@app.get('/api/signals/summary')
def get_signals_summary():
    signals = signal_log.load_signals()
    buys  = [s for s in signals if s.get('direction') == 'BUY']
    sells = [s for s in signals if s.get('direction') == 'SELL']
    # Only backtested signals have an excess ROI. A long_term_value signal has
    # the key present but None (it's a pass/fail fundamentals screen, see
    # _lt_row_to_signal); counting it as 0 would drag the average towards 0.
    hist = [s['excess_roi'] for s in signals if s.get('excess_roi') is not None]
    return json_ok({
        'total':       len(signals),
        'buys':        len(buys),
        'sells':       len(sells),
        'tested':      len(hist),
        'beat_bench':  sum(1 for e in hist if e > 0),
        'avg_excess':  sum(hist) / len(hist) if hist else None,
        'excess_hist': hist,
    })


@app.delete('/api/signals')
def clear_signals():
    signal_log.save_signals([])
    return {'ok': True}


def sector_summary(signals: list[dict], sector_map: dict[str, str], today: str) -> list[dict]:
    """
    Group today's signals by sector, for the "Today's Signals by Sector" panel.

    Pulled out as a pure function so it's testable without spinning up the
    HTTP layer or hitting the sector map's own network call — see
    server/tests/test_web.py. `today` is a 'YYYY-MM-DD' string; signals whose
    time doesn't start with it are excluded. A symbol missing from sector_map
    (below the sector map's own market cap floor, or a delisting/rename
    the screener no longer carries) is grouped under 'Unknown' rather than
    silently dropped — the daily total across sectors should still add up to
    the actual number of signals today.

    Each row also carries `symbols` (deduplicated, first-seen order) — the
    dashboard's sector cards are clickable, and this is what lets a click
    jump straight to a stock from that sector without a second round trip.
    """
    todays = [s for s in signals if str(s.get('time', ''))[:10] == today]

    buckets: dict[str, dict] = {}
    for s in todays:
        sector = sector_map.get(s.get('symbol'), 'Unknown')
        b = buckets.setdefault(sector, {'sector': sector, 'total': 0, 'buys': 0,
                                        'sells': 0, 'tested': 0, 'beat_bench': 0, '_excess_sum': 0.0,
                                        'symbols': []})
        b['total'] += 1
        if s.get('direction') == 'BUY':
            b['buys'] += 1
        elif s.get('direction') == 'SELL':
            b['sells'] += 1
        excess = s.get('excess_roi')
        if excess is not None:   # None: never backtested, see get_signals_summary
            b['tested'] += 1
            b['_excess_sum'] += excess
            if excess > 0:
                b['beat_bench'] += 1
        symbol = s.get('symbol')
        if symbol and symbol not in b['symbols']:
            b['symbols'].append(symbol)

    rows = [{
        'sector':     b['sector'],
        'total':      b['total'],
        'buys':       b['buys'],
        'sells':      b['sells'],
        'tested':     b['tested'],
        'beat_bench': b['beat_bench'],
        'avg_excess': round(b['_excess_sum'] / b['tested'], 2) if b['tested'] else None,
        'symbols':    b['symbols'],
    } for b in buckets.values()]
    rows.sort(key=lambda r: -r['total'])
    return rows


def _most_recent_signal_day(signals: list[dict]) -> str | None:
    """The latest 'YYYY-MM-DD' among signals, or None if there are no signals at all."""
    days = [str(s['time'])[:10] for s in signals if s.get('time')]
    return max(days) if days else None


@app.get('/api/signals/sector-summary')
async def get_sector_summary():
    """
    Signals grouped by sector for the day they actually happened.

    "Today" is the NYSE-local date (scraping.get_exchange_time), matching
    what signals are actually keyed on. If today has no signals yet — the
    scanner hasn't run today, the market just opened, it's a weekend — this
    falls back to the most recent day that has any, so the panel shows the
    last real scan instead of sitting on "No signals yet today" all day
    every day until the next fresh signal happens to land. `is_today` in the
    response tells the frontend which case it's looking at.
    """
    today = scraping.get_exchange_time().strftime('%Y-%m-%d')
    signals = signal_log.load_signals()
    try:
        sector_map = await asyncio.to_thread(scraping.get_sector_map)
    except Exception as e:
        raise HTTPException(502, f'Failed to load the sector map: {e}')

    date_used = today
    rows = sector_summary(signals, sector_map, today)
    if not rows:
        fallback_day = _most_recent_signal_day(signals)
        if fallback_day and fallback_day != today:
            date_used = fallback_day
            rows = sector_summary(signals, sector_map, fallback_day)

    return json_ok({'date': date_used, 'is_today': date_used == today, 'sectors': rows})


# ---------------------------------------------------------------------------
# Symbol detail — candles, indicators, backtest table, verdict
# ---------------------------------------------------------------------------

@app.get('/api/universe')
async def get_universe(min_market_cap: float = scraping.DEFAULT_MIN_MARKET_CAP,
                       exchange: str = 'all', sector: str | None = None):
    """
    Symbol picker autocomplete — the same US-equities universe the scanner
    itself uses (same exchange/sector/market-cap filters), so 'pick a symbol
    and Analyse' covers whatever the scan covers. scraping.get_us_equities()
    caches this internally (6h TTL, keyed by all three filters), so repeated
    page loads don't re-hit Yahoo's screener.
    """
    exchanges = _resolve_exchanges(exchange)
    sector = _resolve_sector(sector)
    try:
        equities = await asyncio.to_thread(
            scraping.get_us_equities, min_market_cap, exchanges, sector)
    except Exception as e:
        raise HTTPException(502, f'Failed to load the US equities universe: {e}')
    return json_ok([{'name': e['name'], 'symbol': e['symbol']} for e in equities])


@app.get('/api/universe/count')
async def get_universe_count(min_market_cap: float = scraping.DEFAULT_MIN_MARKET_CAP,
                             exchange: str = 'all', sector: str | None = None):
    """
    Just the size of the universe an exchange/sector/market-cap filter
    resolves to — for the dashboard's slider to show a real number instead of
    a guess as the user drags it. Backed by the same cache as /api/universe,
    so this is cheap for any combination already looked up this session.
    """
    exchanges = _resolve_exchanges(exchange)
    sector = _resolve_sector(sector)
    try:
        equities = await asyncio.to_thread(
            scraping.get_us_equities, min_market_cap, exchanges, sector)
    except Exception as e:
        raise HTTPException(502, f'Failed to load the US equities universe: {e}')
    return {'count': len(equities), 'min_market_cap': min_market_cap}


@app.get('/api/long-term-screen')
async def get_long_term_screen(
    max_pe: float = long_term_screen.DEFAULT_MAX_PE,
    min_trend: float = long_term_screen.DEFAULT_MIN_TREND_RATIO,
    max_trend: float = long_term_screen.DEFAULT_MAX_TREND_RATIO,
    limit: int = 50,
):
    """
    On-demand long-term value screen: price above its SMA150 (uptrend) but
    not overextended, a reasonable trailing P/E, and positive EPS — ranked
    by a composite score. Runs against the scanner's current universe
    (state.symbols), same set Start/Stop scans.

    Deliberately its own button/endpoint rather than folded into the
    auto-scan loop: P/E and EPS come from scraping.get_fundamentals, a
    separate per-symbol network call the continuous scanner never needs to
    pay for on every cycle.
    """
    if not state.symbols:
        raise HTTPException(400, 'No symbols loaded — start the scanner or pick a universe first.')
    try:
        # Always daily bars: SMA150 means the standard 150-*day* moving
        # average here regardless of what timeframe the auto-scanner is
        # currently configured for (a 150-bar average of weekly/monthly
        # candles would be a 3-12 year lookback, not the same indicator).
        results = await asyncio.to_thread(
            long_term_screen.screen, state.symbols, timeframe='1d',
            max_pe=max_pe, min_trend_ratio=min_trend, max_trend_ratio=max_trend,
            quiet=True,
        )
    except Exception as e:
        raise HTTPException(502, f'Long-term screen failed: {e}')
    return json_ok(results[:limit])


def _candles(df: pl.DataFrame) -> list[dict]:
    out = []
    for row in df.iter_rows(named=True):
        ts = row['Datetime']
        out.append({
            'time':  int(ts.replace(tzinfo=timezone.utc).timestamp()),
            'open':  row['Open'], 'high': row['High'],
            'low':   row['Low'],  'close': row['Close'],
            'volume': row.get('Volume'),
        })
    return out


def _overlay_series(df: pl.DataFrame, columns: list[str]) -> dict:
    series = {}
    for col in columns:
        if col not in df.columns:
            continue
        pts = []
        for row in df.iter_rows(named=True):
            v = row[col]
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            ts = row['Datetime']
            pts.append({'time': int(ts.replace(tzinfo=timezone.utc).timestamp()), 'value': v})
        series[col] = pts
    return series


@app.get('/api/symbol/{symbol}')
async def get_symbol(symbol: str, interval: str = '1d', period: str = '2y',
                     overlays: str = 'SMA20,SMA50'):
    symbol = scraping.yahoo_symbol(symbol)

    def _fetch():
        data = scraping.get_stock_data(
            symbol, interval=interval, period=period,
            return_flags={'DF': True, 'INDICATORS': True,
                          'MAX_KEY': True, 'SUMMARY': True, 'DIVD': True, 'INFO': True})
        return data

    data = await asyncio.to_thread(_fetch)
    if not data or data.get('DF') is None or data['DF'].empty:
        raise HTTPException(404, f'No data for {symbol}')

    df_pl = pl.from_pandas(data['DF'], include_index=True)

    def _analyse():
        s = strategy.Strategy(symbol=symbol)
        best, results = s.evaluate_strategies(df_pl, timeframe=interval)
        return best, results

    best, results = await asyncio.to_thread(_analyse)
    verdict = strategy.what_is_signal(best, results, scanner.DEFAULT_LOOKBACK,
                                      min_margin=scanner.DEFAULT_MIN_MARGIN)

    best_signals = None
    if results:
        best_signals = next((r['signals'] for r in results
                             if r['strategy_func'] == best), results[0]['signals'])

    markers = []
    if best_signals is not None:
        for row in best_signals.iter_rows(named=True):
            if row['Buy_Signal']:
                markers.append({'time': int(row['Datetime'].replace(tzinfo=timezone.utc).timestamp()),
                                'position': 'belowBar', 'color': '#00c853',
                                'shape': 'arrowUp', 'text': 'BUY'})
            elif row['Sell_Signal']:
                markers.append({'time': int(row['Datetime'].replace(tzinfo=timezone.utc).timestamp()),
                                'position': 'aboveBar', 'color': '#ff1744',
                                'shape': 'arrowDown', 'text': 'SELL'})

    strategy_rows = []
    for r in results:
        rm, tm = r.get('risk_metrics', {}), r.get('train_metrics', {})
        strategy_rows.append({
            'strategy':      r['strategy_func'],
            'selected':      r['strategy_func'] == best,
            'train_roi':     tm.get('roi'),
            'roi':           rm.get('roi'),
            'benchmark_roi': rm.get('benchmark_roi'),
            'excess_roi':    rm.get('excess_roi'),
            'win_rate':      rm.get('win_rate'),
            'trades':        rm.get('trades'),
            'max_drawdown':  rm.get('max_drawdown'),
        })
    strategy_rows.sort(key=lambda r: (r['excess_roi'] is None, -(r['excess_roi'] or 0)))

    info = data.get('INFO', {}) or {}
    return json_ok({
        'symbol':   symbol,
        'interval': interval,
        'candles':  _candles(df_pl),
        'overlays': _overlay_series(df_pl, [c.strip() for c in overlays.split(',') if c.strip()]),
        'markers':  markers,
        'verdict':  {True: 'BUY', False: 'SELL', None: None}[verdict],
        'best_strategy': best,
        'strategies':    strategy_rows,
        'meta': {
            'last_close':       float(df_pl['Close'][-1]),
            'recommendation':   data.get('MAX_KEY'),
            'dividend':         data.get('DIVD'),
            'market_cap':       info.get('marketCap'),
            'business_summary': data.get('SUMMARY'),
            'sector':           info.get('sector'),
            'industry':         info.get('industry'),
            'employees':        info.get('fullTimeEmployees'),
            'website':          info.get('website'),
            'pe_ratio':         info.get('trailingPE'),
            'forward_pe_ratio': info.get('forwardPE'),
        },
    })


@app.get('/api/symbol/{symbol}/entry-price')
async def get_symbol_entry_price(symbol: str,
                                 direction: str = Query(..., pattern='^(BUY|SELL)$')):
    """
    A suggested limit price to get into a position, derived from the last
    ~10 days of hourly bars rather than the daily/weekly signal price — see
    strategy.suggest_entry_price for the reasoning.

    Kept as its own endpoint (same reasoning as /news and /signal-history):
    it needs a second, hourly-interval fetch that the main chart doesn't, so
    it shouldn't be able to slow down or break loading the chart itself.
    """
    symbol = scraping.yahoo_symbol(symbol)

    def _fetch():
        return scraping.get_stock_data(
            symbol, interval='1h', DAYS=10,
            return_flags={'DF': True, 'INDICATORS': True})

    data = await asyncio.to_thread(_fetch)
    df = data.get('DF')
    if df is None or df.empty:
        raise HTTPException(404, f'No hourly data for {symbol}')

    df_pl = pl.from_pandas(df, include_index=True)
    suggestion = strategy.suggest_entry_price(df_pl, direction)
    if suggestion is None:
        raise HTTPException(404, f'Not enough recent hourly history for {symbol}')

    return json_ok({'symbol': symbol, 'direction': direction, **suggestion})


def _project_future_times(times: list[datetime], horizon: int) -> list[int]:
    """
    `horizon` future bar timestamps (UTC epoch seconds) continuing past the
    last one in `times`, spaced by the median gap between the last ~10 bars.

    A median over a handful of samples rather than a fixed "+1 day" lets
    trading-day gaps (weekends, holidays) average out approximately instead
    of being modelled exactly — good enough for where a projected line lands
    on the chart, not a claim about which future dates are trading days.

    Pulled out as a pure function so it's testable without a network call —
    see server/tests/test_web.py.
    """
    if len(times) < 2 or horizon < 1:
        return []
    recent = times[-11:]
    deltas = [(recent[i] - recent[i - 1]).total_seconds() for i in range(1, len(recent))]
    step_seconds = statistics.median(deltas) if deltas else 86400.0
    last_ts = int(times[-1].replace(tzinfo=timezone.utc).timestamp())
    return [int(last_ts + step * step_seconds) for step in range(1, horizon + 1)]


@app.get('/api/symbol/{symbol}/hmm-projection')
async def get_symbol_hmm_projection(symbol: str, interval: str = '1d', period: str = '2y',
                                    horizon: int = Query(20, ge=1, le=120)):
    """
    Inline Gaussian-HMM regime detection + forward price projection
    (server/hmm_forecast.py) — fit fresh on request against whatever the
    chart is currently showing, not the legacy MongoDB-backed
    server/prediction.py (which needs a persisted, periodically-refit model
    this app has no database for).

    Soft-fails ('available': False) rather than raising when hmmlearn isn't
    installed or there's too little history to fit anything meaningful —
    this is an optional overlay, not something that should be able to break
    the rest of the symbol page the way a chart-data failure would.
    """
    symbol = scraping.yahoo_symbol(symbol)

    def _fetch():
        return scraping.get_stock_data(
            symbol, interval=interval, period=period,
            return_flags={'DF': True, 'INDICATORS': False})

    data = await asyncio.to_thread(_fetch)
    df = data.get('DF')
    if df is None or df.empty or len(df) < 2:
        return json_ok({'symbol': symbol, 'available': False})

    result = await asyncio.to_thread(
        hmm_forecast.fit_and_project, df['Close'].to_numpy(), horizon)
    if result is None:
        return json_ok({'symbol': symbol, 'available': False})

    future_times = _project_future_times(list(df.index.to_pydatetime()), horizon)
    for point, ts in zip(result['projection'], future_times):
        point['time'] = ts

    return json_ok({'symbol': symbol, 'available': True, **result})


@app.get('/api/symbol/{symbol}/news')
async def get_symbol_news(symbol: str, count: int = Query(10, ge=1, le=25)):
    """
    Latest news headlines for a symbol — a separate, slower fetch kept off the
    main /api/symbol/{symbol} response so a news hiccup can't break the chart
    that loads alongside it (same reasoning as /signal-history).
    """
    symbol = scraping.yahoo_symbol(symbol)
    try:
        news = await asyncio.to_thread(scraping.get_stock_news, symbol, count)
    except Exception as e:
        raise HTTPException(502, f'Failed to load news for {symbol}: {e}')
    return json_ok({'symbol': symbol, 'news': news})


def call_performance(signal_price: float | None, current_price: float | None,
                     direction: str | None) -> tuple[float | None, float | None]:
    """
    (price_change_pct, call_return_pct) since one past signal.

    call_return_pct is price_change_pct signed so a positive number always
    means the call was right: a BUY that went up, or a SELL that went down.
    Pulled out as a pure function so it's testable without spinning up the
    HTTP layer — see server/tests/test_web.py.
    """
    if not current_price or not signal_price:
        return None, None
    price_change_pct = (current_price - signal_price) / signal_price * 100
    call_return_pct = price_change_pct if direction == 'BUY' else -price_change_pct
    return price_change_pct, call_return_pct


@app.get('/api/symbol/{symbol}/signal-history')
async def get_symbol_signal_history(symbol: str):
    """
    Every past signal the scanner has recorded for one exact symbol, plus how
    each call actually performed — the real price move since that signal,
    signed so a positive number always means the call was right (a BUY that
    went up, or a SELL that went down).

    This is deliberately not a backtested or compounded equity curve: each
    entry's roi/excess_roi is the out-of-sample backtest metric AS SCORED AT
    THAT SCAN, already shown elsewhere. call_return_pct here is the one number
    on this page that isn't a backtest artifact — it's what the stock actually
    did afterward.
    """
    symbol = scraping.yahoo_symbol(symbol)
    signals = [s for s in signal_log.load_signals() if s.get('symbol') == symbol]
    signals.sort(key=lambda s: str(s.get('time', '')))   # chronological, oldest first

    current_price = await asyncio.to_thread(scraping.current_stock_price, symbol)

    enriched = []
    for s in signals:
        price_change_pct, call_return_pct = call_performance(
            s.get('price'), current_price, s.get('direction'))
        enriched.append({
            **s,
            'price_change_pct': price_change_pct,
            'call_return_pct':  call_return_pct,
        })

    return json_ok({
        'symbol':        symbol,
        'current_price': current_price,
        'signals':       enriched,
    })


# ---------------------------------------------------------------------------
# Live event stream
# ---------------------------------------------------------------------------

@app.get('/api/stream')
async def stream():
    queue: asyncio.Queue = asyncio.Queue(maxsize=100)
    state.subscribers.add(queue)

    async def gen():
        try:
            yield {'event': 'status', 'data': json.dumps(json_ok(state.status()))}
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                    yield {'event': event['type'], 'data': json.dumps(event['data'])}
                except asyncio.TimeoutError:
                    yield {'event': 'ping', 'data': '{}'}
        finally:
            state.subscribers.discard(queue)

    return EventSourceResponse(gen())
