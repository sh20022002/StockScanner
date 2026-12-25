"""
Tests for the MCP server and the modules behind it. No network: prices are
synthetic and batch_download is patched.

Run with: pytest server/tests/test_mcp.py -v
"""
import json
import os
import sys
from datetime import date, datetime, timedelta
from unittest.mock import patch

import anyio
import numpy as np
import polars as pl
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

pytest.importorskip('mcp')

import analysis
import charts
import decisions
import mcp_server
import performance
import scraping
import signal_log
from mcp import Client, StdioServerParameters, stdio_client

NOW = datetime(2026, 6, 1, 18, 0)      # a Monday, after the close


def bars(closes, end=NOW.date()) -> pl.DataFrame:
    """Weekday bars ending on `end`, one per close."""
    days, d = [], end
    while len(days) < len(closes):
        if d.weekday() < 5:
            days.append(datetime(d.year, d.month, d.day))
        d -= timedelta(days=1)
    closes = np.asarray(closes, dtype=float)
    opens = np.r_[closes[0], closes[:-1]]
    return pl.DataFrame({
        'Datetime': days[::-1], 'Open': opens, 'High': np.maximum(opens, closes) * 1.01,
        'Low': np.minimum(opens, closes) * 0.99, 'Close': closes,
        'Volume': np.full(len(closes), 1e6)})


def walk(n=400, seed=0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return scraping.compute_indicators(bars(100 * np.exp(np.cumsum(rng.normal(0, .02, n)))))


PRICES = {'AAPL': walk(seed=1), 'MSFT': walk(seed=2), 'NEWCO': walk(80, seed=3),
          'SPY': walk(seed=4)}


@pytest.fixture(autouse=True)
def offline(tmp_path):
    def download(symbols, **_):
        return {s: PRICES[s] for s in symbols if s in PRICES}
    with patch.object(scraping, 'batch_download', side_effect=download), \
         patch.object(scraping, 'get_fundamentals', return_value={}), \
         patch.object(scraping, 'get_exchange_time', return_value=NOW), \
         patch.object(decisions, 'DECISIONS_FILE', tmp_path / 'decisions.jsonl'), \
         patch.object(signal_log, 'SIGNALS_FILE', tmp_path / 'signals.json'):
        yield


def call(tool, **args):
    async def run():
        async with Client(mcp_server.mcp) as client:
            return await client.call_tool(tool, args)
    return anyio.run(run)


def ok(tool, **args):
    result = call(tool, **args)
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)


def error(tool, **args):
    result = call(tool, **args)
    assert result.is_error
    return result.content[0].text


class TestScoring:
    # Mon 4 May 2026 onwards; the stock gains 10%, SPY 4%.
    STOCK = bars([100, 100, 104, 106, 110, 110], end=date(2026, 5, 11))
    SPY   = bars([200, 200, 202, 204, 208, 208], end=date(2026, 5, 11))

    def score(self, direction, called=date(2026, 5, 5), horizon=5, today=date(2026, 6, 1)):
        return performance.score_call(direction, called, horizon, self.STOCK, self.SPY, today)

    def test_buy_is_right_when_the_stock_beats_spy(self):
        s = self.score('BUY')
        # Horizon ends on Sunday 10 May, so the exit is Friday's close.
        assert (s['entry_date'], s['exit_date']) == ('2026-05-05', '2026-05-08')
        assert (s['stock_return_pct'], s['spy_return_pct']) == (10.0, 4.0)
        assert (s['score_pct'], s['correct'], s['status']) == (6.0, True, 'completed')

    def test_sell_is_the_mirror_image(self):
        s = self.score('SELL')
        assert (s['score_pct'], s['correct']) == (-6.0, False)

    def test_hold_has_returns_but_no_score(self):
        s = self.score('HOLD')
        assert s['stock_return_pct'] == 10.0
        assert s['score_pct'] is None and s['correct'] is None

    def test_open_until_the_horizon_has_passed(self):
        s = self.score('BUY', horizon=60)
        assert (s['status'], s['correct'], s['exit_date']) == ('open', None, '2026-05-11')

    def test_weekend_call_enters_on_monday(self):
        assert self.score('BUY', called=date(2026, 5, 9))['entry_date'] == '2026-05-11'

    def test_short_horizon_over_a_weekend_still_spans_a_trading_day(self):
        s = self.score('BUY', called=date(2026, 5, 8), horizon=1)
        assert (s['entry_date'], s['exit_date']) == ('2026-05-08', '2026-05-11')

    def test_no_close_yet_and_too_old(self):
        assert self.score('BUY', called=date(2026, 5, 12))['status'] == 'open'
        assert self.score('BUY', called=date(2020, 1, 1))['status'] == 'no_data'
        assert performance.score_call('BUY', date(2026, 5, 5), 5, None, self.SPY,
                                      date(2026, 6, 1))['status'] == 'no_data'

    def test_no_result_until_a_trading_day_has_passed(self):
        s = self.score('BUY', called=date(2026, 5, 11), today=date(2026, 5, 11))
        assert (s['status'], s['entry_date'], s['score_pct']) == ('open', '2026-05-11', None)

    def test_call_after_the_close_starts_the_next_day(self):
        assert performance.call_date(datetime(2026, 5, 5, 15, 59)) == date(2026, 5, 5)
        assert performance.call_date(datetime(2026, 5, 5, 16, 0)) == date(2026, 5, 6)

    def test_totals_ignore_open_and_hold_calls(self):
        t = performance.totals([self.score('BUY'), self.score('SELL'), self.score('SELL'),
                                self.score('HOLD'), self.score('BUY', horizon=60)])
        assert (t['calls'], t['completed_scored'], t['correct']) == (5, 3, 1)
        assert (t['hit_rate_pct'], t['average_score_pct']) == (33.3, -2.0)
        assert performance.totals([])['hit_rate_pct'] is None


class TestDecisionLog:
    GOOD = {'logged_at': '2026-05-01T10:00:00', 'symbol': 'AAPL', 'verdict': 'BUY',
            'reasoning': 'שלום', 'horizon_days': 10}

    def test_round_trip(self):
        decisions.append(self.GOOD)
        decisions.append({**self.GOOD, 'symbol': 'MSFT'})
        records, skipped = decisions.load()
        assert [r['symbol'] for r in records] == ['AAPL', 'MSFT']
        assert records[0] == self.GOOD and skipped == 0

    def test_damaged_lines_are_skipped_and_never_swallow_the_next_record(self):
        bad = ['not json', '[]', '{}', json.dumps({**self.GOOD, 'verdict': 'MAYBE'}),
               json.dumps({**self.GOOD, 'horizon_days': 9999}),
               json.dumps({**self.GOOD, 'logged_at': 'yesterday'}), '{"symbol": "AA']
        decisions.DECISIONS_FILE.write_text('\n'.join(bad), encoding='utf-8')
        decisions.append(self.GOOD)
        assert decisions.load() == ([self.GOOD], len(bad))


class TestAnalysis:
    @pytest.mark.parametrize('raw,expected', [('aapl', 'AAPL'), (' brk.b ', 'BRK-B')])
    def test_valid_symbols(self, raw, expected):
        assert analysis.normalise_symbol(raw) == expected

    @pytest.mark.parametrize('raw', ['', '../etc', 'AAPL MSFT', '^GSPC', 'TOOLONGNAME', '1A', 'A\n;B'])
    def test_invalid_symbols(self, raw):
        with pytest.raises(ValueError):
            analysis.normalise_symbol(raw)

    def test_analyze_symbol(self):
        a = ok('analyze_symbol', symbol='aapl')
        assert a['symbol'] == 'AAPL' and a['last_bar'] == '2026-06-01'
        assert a['verdict'] in ('BUY', 'SELL', 'NO SIGNAL')
        assert len(a['votes']) == len(a['all_strategies_out_of_sample']) == 12
        assert 'equity' not in a['selected_results']['out_of_sample']

    def test_vote_is_explained_and_not_credited_to_the_selected_strategy(self):
        df = PRICES['AAPL']
        best, results = analysis.evaluate('AAPL', df)
        for r in results:
            fire = r['strategy_func'] != best
            r['signals'] = r['signals'].with_columns(
                pl.lit(fire).alias('Buy_Signal'), pl.lit(False).alias('Sell_Signal'))
        a = analysis.summarise('AAPL', df, best, results, None, NOW)
        assert a['verdict'] == 'BUY'
        assert a['decided_by'].startswith('A vote.')
        assert a['votes'][best] == 'silent'

    def test_data_warnings(self):
        df = PRICES['AAPL']
        assert analysis.data_warnings(df, NOW) == []
        assert 'forming' in analysis.data_warnings(df, NOW.replace(hour=11))[0]
        assert 'old' in analysis.data_warnings(df, NOW + timedelta(days=6))[0]
        assert '80 daily bars' in analysis.data_warnings(PRICES['NEWCO'], NOW)[0]

    def test_short_history_has_no_sma200(self):
        assert ok('analyze_symbol', symbol='NEWCO')['indicators']['sma200'] is None

    def test_unknown_and_invalid_symbols_give_readable_errors(self):
        assert 'No usable prices' in error('analyze_symbol', symbol='ZZZZ')
        assert 'not a valid' in error('analyze_symbol', symbol='../x')

    def test_compare_keeps_going_when_one_fails(self):
        c = ok('compare_symbols', symbols=['MSFT', 'ZZZZ', 'AAPL', 'msft'])
        assert [s['symbol'] for s in c['stocks']] == ['MSFT', 'AAPL']
        assert list(c['failed']) == ['ZZZZ']

    def test_compare_limits(self):
        error('compare_symbols', symbols=['AAPL'])
        error('compare_symbols', symbols=['AAPL'] * 11)

    def test_news_drops_unsafe_links(self):
        items = [{'title': 'a', 'publisher': 'p', 'published_at': None, 'link': 'javascript:x'},
                 {'title': 'b', 'publisher': 'p', 'published_at': None, 'link': 'https://e.com'}]
        with patch.object(scraping, 'get_stock_news', return_value=items):
            news = ok('get_news', symbol='AAPL')['external_headlines']
        assert [n['link'] for n in news] == [None, 'https://e.com']


class TestRecordAndReview:
    def test_log_then_review(self):
        saved = ok('log_decision', symbol='aapl', verdict='BUY', reasoning='cheap')
        assert saved['price'] == round(PRICES['AAPL']['Close'][-1], 2)
        r = ok('review_decisions')
        assert r['decisions'][0]['symbol'] == 'AAPL'
        assert r['decisions'][0]['status'] == 'open'
        assert ok('review_decisions', symbol='MSFT')['decisions'] == []

    def test_old_decision_is_scored(self):
        decisions.append({**TestDecisionLog.GOOD, 'logged_at': '2026-03-02T10:00:00'})
        r = ok('review_decisions')
        assert r['decisions'][0]['status'] == 'completed'
        assert r['totals']['completed_scored'] == 1

    @pytest.mark.parametrize('bad', [{'verdict': 'MAYBE'}, {'horizon_days': 0},
                                     {'horizon_days': 366}, {'reasoning': 'x' * 2001},
                                     {'reasoning': ''}, {'symbol': 'ZZZZ'}])
    def test_invalid_decisions_are_not_saved(self, bad):
        error('log_decision', **{'symbol': 'AAPL', 'verdict': 'BUY', 'reasoning': 'r', **bad})
        assert decisions.load() == ([], 0)

    def test_signals(self):
        assert 'Run a scan' in ok('get_signals')['note']
        signal_log.save_signals([
            {'time': '2026-03-02 00:00:00', 'symbol': 'AAPL', 'direction': 'BUY', 'price': 1.0},
            {'time': '2026-04-02 00:00:00', 'symbol': 'MSFT', 'direction': 'SELL', 'price': 1.0},
            {'time': 'garbage', 'symbol': 'AAPL', 'direction': 'BUY'}])
        s = ok('get_signals')
        assert [c['symbol'] for c in s['signals']] == ['MSFT', 'AAPL']
        assert s['totals']['completed_scored'] == 2


class TestCharts:
    @staticmethod
    def image(**args):
        result = call('plot_chart', **args)
        assert not result.is_error, result.content
        text, image = result.content
        assert image.mime_type == 'image/png'
        return text.text

    def test_price_and_equity(self):
        assert 'AAPL closed at' in self.image(kind='price', symbol='AAPL')
        assert 'macd returned' in self.image(kind='equity', symbol='AAPL', strategy='macd')

    def test_price_with_short_history(self):
        assert '80 daily bars' in self.image(kind='price', symbol='NEWCO')

    def test_track_record(self):
        assert 'No past calls' in call('plot_chart', kind='track_record').content[0].text
        decisions.append({**TestDecisionLog.GOOD, 'logged_at': '2026-03-02T10:00:00'})
        assert 'of 1 finished' in self.image(kind='track_record')

    def test_track_record_says_when_older_calls_are_left_out(self):
        signal_log.save_signals([
            {'time': '2026-03-02 00:00:00', 'symbol': 'AAPL', 'direction': 'BUY', 'price': 1.0}
        ] * (charts.MAX_CALLS + 5))
        assert 'newest 25 of 30' in self.image(kind='track_record')

    @pytest.mark.parametrize('height', [4, 11, 20])
    def test_subtitle_stays_below_the_title_at_any_height(self, height):
        fig, (ax,) = charts._figure(height)
        charts._title(ax, 'Title', 'Subtitle')
        fig.canvas.draw()
        # The title ends in a blank line, so its text is the top half of its box.
        title = ax._left_title.get_window_extent()
        assert ax.texts[0].get_window_extent().y1 <= title.y0 + title.height / 2

    def test_errors(self):
        assert 'needs a symbol' in error('plot_chart', kind='price')
        assert 'Unknown strategy' in error('plot_chart', kind='equity', symbol='AAPL', strategy='x')


def test_real_process_survives_prints_and_works_from_any_folder(tmp_path, caplog):
    """Start the server as Claude does. Existing modules print(), which must not
    reach stdout: that is the protocol channel."""
    server_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    launcher = tmp_path / 'launch.py'
    launcher.write_text(
        'import runpy, sys\n'
        f'sys.path.insert(0, {server_dir!r})\n'
        'import scraping\n'
        'def noisy(*a, **k):\n'
        "    print('stray output')\n"
        '    return []\n'
        'scraping.get_stock_news = noisy\n'
        f'runpy.run_path({os.path.join(server_dir, "mcp_server.py")!r}, run_name="__main__")\n',
        encoding='utf-8')

    async def run():
        params = StdioServerParameters(command=sys.executable, args=[str(launcher)],
                                       cwd=str(tmp_path))
        with anyio.fail_after(90):
            async with Client(stdio_client(params)) as client:
                tools = await client.list_tools()
                news = await client.call_tool('get_news', {'symbol': 'AAPL'})
                return {t.name for t in tools.tools}, news
    names, news = anyio.run(run)
    assert names == {'analyze_symbol', 'compare_symbols', 'get_news', 'get_signals',
                     'plot_chart', 'log_decision', 'review_decisions'}
    assert json.loads(news.content[0].text)['external_headlines'] == []
    assert 'Failed to parse' not in caplog.text
