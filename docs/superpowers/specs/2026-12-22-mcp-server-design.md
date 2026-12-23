# SmarTraid MCP server with charts: design

Date: 2026-12-22. Status: approved. Steps 1 to 4 built; step 5 has a local,
uncommitted test server waiting to be tried in Claude Desktop.

## Goal

Let Claude (Desktop and Code, on this PC) analyse stocks with SmarTraid's own
data and backtests, draw charts, and keep a record of its verdicts that can be
checked later. Claude acts as a skeptical analyst. It never places trades.

## Out of scope

- Placing trades, or any broker connection
- Starting full-market scans (these stay in the dashboard)
- The RL agent and the HMM projection
- Hosting online, the Claude website and mobile
- Dashboard redesign and scan performance (separate projects)

## Architecture

Claude starts `server/mcp_server.py` as a local process (stdio). It imports the
existing analysis modules directly and does not need the dashboard running.

| File | Responsibility |
|---|---|
| `server/mcp_server.py` (new) | Tool definitions, input validation, error messages |
| `server/analysis.py` (new) | Builds the analysis for one or more symbols |
| `server/charts.py` (new) | Data in, PNG bytes out. No downloads |
| `server/decisions.py` (new) | Appends and reads `server/decisions.jsonl` |
| `server/performance.py` (new) | Scores a past call against SPY; used for signals and decisions |
| `server/strategy.py` (changed) | Reports how a verdict was reached; optional equity series |
| `server/scanner.py` (changed) | Labels vote-decided signals correctly |
| `server/scraping.py`, `server/rl/features.py` (changed) | Moving-average fix |

`decisions.jsonl` is added to `.gitignore`. `mcp` and `matplotlib` are added to
`requirements.txt`, pinned to versions checked against the existing pins. The
README gets setup steps for Claude Desktop and Claude Code.

## Tools

All analysis uses daily bars and two years of history.

| Tool | Input | Returns |
|---|---|---|
| `analyze_symbol` | `symbol` | Verdict and how it was decided, each strategy's vote, in-sample and out-of-sample results, buy-and-hold result, fundamentals, warnings |
| `compare_symbols` | 2 to 10 symbols | A compact version of the above per symbol; symbols that failed are listed with the reason |
| `get_news` | `symbol`, `count` (1 to 20, default 10) | Headline, publisher, date, link |
| `get_signals` | optional `symbol`, `limit` (1 to 100, default 20) | Signals recorded by the dashboard, with their scores |
| `plot_chart` | `kind`, `symbol`, optional `strategy` | PNG plus a short text summary |
| `log_decision` | `symbol`, `verdict` (BUY, SELL, HOLD), `reasoning`, `horizon_days` (1 to 365, default 30) | The saved record |
| `review_decisions` | optional `symbol` | Each decision with its score, plus totals |

`log_decision` is the only tool that writes. Its description tells Claude to use
it only when the user wants the verdict recorded.

### Charts

- `price`: candles, volume, SMA20/50/200, and the selected strategy's buy/sell
  markers. Signals recorded by the dashboard get a distinct marker.
- `equity`: the strategy against buy-and-hold, both starting at 100. It covers
  only the out-of-sample period, so it matches the reported results.
  `strategy` defaults to the one selected on training data.
- `track_record`: scores of past signals and decisions, visually separated. If
  `symbol` is omitted, it covers all symbols. With no records it returns a
  message instead of an empty chart. The signal log is currently empty.

`symbol` is required for `price` and `equity`.

### Warnings

Each analysis includes the last bar's date and warns when:

- the last daily bar is still forming (it is today's, before 16:00 New York time)
- the last bar is more than 5 calendar days old
- there are fewer than 200 bars, so SMA200 is unavailable
- the selected strategy made fewer than 10 out-of-sample trades
- the selected strategy did not beat buy-and-hold

### Scoring past calls

One function scores both signals and decisions:

- Entry is the first daily close on or after the call's date (the next day for
  calls made after 16:00 New York time). Exit is the last close within the
  horizon, counted from entry, and at least one trading day later. Until then the
  latest close is used and the score is marked `open`.
- Stock and SPY returns both come from freshly downloaded adjusted prices.
  Stored prices are shown but not used, because later splits and dividends
  would distort the result.
- BUY scores stock minus SPY. SELL scores SPY minus stock. HOLD shows the
  returns but does not count as right or wrong.
- Totals count only completed calls. Signals have no horizon of their own, so
  they use 30 days.

## Fixes included

### 1. Vote-decided signals carry the wrong strategy

`what_is_signal` falls back to a vote when the selected strategy is silent, but
`analyse_symbol` still reports the silent strategy's name and results.

- New `strategy_votes` returns every strategy's vote, and `what_is_signal` uses
  it. A verdict came from a vote when the selected strategy cast none.
- Vote-decided signals get the strategy name `combined`. Their ROI, win rate
  and trade count are the averages of the strategies that voted for the winning
  side. This describes the voters; it is not a backtest of the vote, and the
  MCP output says so.
- Signals already logged are not rewritten.

### 2. Long averages without enough history

SMA50, 100, 150 and 200 are currently averages of whatever bars exist. They
become empty until the full window is available.

- SMA20 stays as it is. The scanner requires 50 bars, so its latest value is
  always a full average, and existing tests expect a value for every bar.
- `rl/features.py` uses SMA50 and SMA150, directly and through the `ma` rule
  flags, and the saved model was trained on the old values. It fills in partial
  averages first so its inputs stay identical. A test proves this.
- Expected change: the long-term screen skips stocks with under 150 bars, and
  the moving-average strategy no longer trades on its first 149 bars, so some
  backtest results and signals will change.

## Equity series

`backtest_strategy` gains `record_equity=False`. When on, metrics also include
the daily value of the strategy and of buy-and-hold, both after costs. The final
points must match the reported `roi` and `benchmark_roi`. When off, output is
unchanged, so scans are unaffected.

## Safety and errors

- Symbols must match a strict pattern before use. Counts, horizons and enums are
  range-checked. Reasoning is limited to 2,000 characters.
- News and company text come from outside. They are returned in clearly labelled
  fields, and the server instructions tell Claude to treat them as data.
- Existing modules use `print`, which would corrupt the stdio protocol. The SDK
  sends that output to stderr; line buffering keeps leftovers from escaping at
  shutdown.
- yfinance downloads are not thread-safe and Claude calls tools in parallel, so
  price downloads take turns.
- Download failures return a plain error naming the symbol. Tools never fill in
  missing numbers.
- Each decision is one appended line, so several Claude apps can write to the
  file. Unreadable lines are skipped and counted in the review.

## Interactive charts

After the PNG version works, build the smallest possible interactive chart and
open it in Claude Desktop from the local server.

- If it renders: `plot_chart` also gets an interactive view for `price` and
  `equity`, using the chart library already in the repo, bundled so nothing
  loads from the internet. The PNG remains for Claude and for other apps.
- If it does not: stop, record the finding here, and keep PNG only.

This check needs the user to look at Claude Desktop.

## Testing

Tests come first for each step and use fixed data, not live downloads.

- Fix 1: a silent selected strategy with a winning vote reports `combined`
- Fix 2: averages are empty before their window; RL features are unchanged
- Equity: final points match reported results; default output is unchanged
- Scoring: BUY, SELL, HOLD, open and completed calls, weekends, splits
- Decisions: save and read back, damaged lines, invalid input
- Charts: each kind gives a valid PNG; no records gives a message. The images
  are also checked by eye
- Server: a real subprocess is started, tools are listed and called, and printed
  output does not break the protocol
- The full existing suite passes, plus one manual run with live data

## Build order

1. The two fixes
2. Analysis, news and signal tools, with scoring
3. PNG charts and the equity series
4. Decision log and review
5. Interactive chart test, then the full version if it works

Each step is usable and tested before the next begins.
