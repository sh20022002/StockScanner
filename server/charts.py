"""PNG charts for the MCP server. Takes data, returns bytes; downloads nothing."""
import io

import numpy as np
import polars as pl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

SURFACE, INK, MUTED, GRID = '#ffffff', '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
UP, DOWN = BLUE, '#ec4647'

PRICE_BARS = 180
MAX_CALLS = 25


def _figure(height: float, ratios=(1,)):
    fig = Figure(figsize=(11, height), dpi=110, facecolor=SURFACE, layout='constrained')
    axes = fig.subplots(len(ratios), 1, squeeze=False,
                        gridspec_kw={'height_ratios': ratios})[:, 0]
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(axis='y', color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        for side in ax.spines.values():
            side.set_visible(False)
    return fig, axes


def _title(ax, title: str, subtitle: str):
    ax.set_title(f'{title}\n', loc='left', color=INK, fontsize=14, fontweight='bold')
    # Offset in points: a share of the axes would reach the title on tall charts.
    ax.annotate(subtitle, (0, 1), xycoords='axes fraction', xytext=(0, 6),
                textcoords='offset points', color=MUTED, fontsize=9.5)


def _date_axis(ax, dates: list):
    """Bars sit at 0..n-1 so weekends leave no gaps; label about eight of them."""
    ticks = np.unique(np.linspace(0, len(dates) - 1, 8).astype(int))
    ax.set_xticks(ticks, [f'{dates[i]:%d %b %y}' for i in ticks])


def _end_labels(ax, x: float, labels: list[tuple[float, str]]):
    """Name each line at its right end, nudged apart where they would overlap."""
    low, high = ax.get_ylim()
    gap = (high - low) * 0.045
    y = -np.inf
    for value, text in sorted(labels):
        y = max(value, y + gap)
        ax.text(x, y, text, color=INK, fontsize=9, va='center', clip_on=False)


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    return buf.getvalue()


def price_png(symbol: str, df: pl.DataFrame, signals: pl.DataFrame, strategy_name: str,
              recorded: list[dict]) -> bytes:
    """Candles, volume, averages, one strategy's signals and the dashboard's own."""
    offset = max(len(df) - PRICE_BARS, 0)
    df, signals = df[offset:], signals[offset:]
    dates = df['Datetime'].to_list()
    o, h, l, c = (df[k].to_numpy() for k in ('Open', 'High', 'Low', 'Close'))
    x = np.arange(len(df))
    up = c >= o

    fig, (ax, vol) = _figure(7.5, (4, 1))
    # Rising candles are hollow, falling ones filled, so colour is not the only cue.
    ax.vlines(x, l, np.minimum(o, c), color=np.where(up, UP, DOWN), linewidth=0.9)
    ax.vlines(x, np.maximum(o, c), h, color=np.where(up, UP, DOWN), linewidth=0.9)
    body = np.maximum(np.abs(c - o), (h.max() - l.min()) * 0.001)
    ax.bar(x, body, bottom=np.minimum(o, c), width=0.62, linewidth=0.9,
           color=np.where(up, SURFACE, DOWN), edgecolor=np.where(up, UP, DOWN))

    handles, ends = [], [(c[-1], f'Close {c[-1]:,.2f}')]
    for window, colour in ((20, AQUA), (50, ORANGE), (200, '#6a4ce2')):
        values = df[f'SMA{window}'].cast(pl.Float64).to_numpy()
        if np.isnan(values).all():
            continue
        handles += ax.plot(x, values, color=colour, linewidth=1.4, label=f'SMA{window}')
        ends.append((values[-1], f'SMA{window}'))

    pad = (h.max() - l.min()) * 0.035
    for column, marker, y in (('Buy_Signal', '^', l - pad), ('Sell_Signal', 'v', h + pad)):
        hit = signals[column].fill_null(False).to_numpy()
        ax.scatter(x[hit], y[hit], marker=marker, s=52, color=INK,
                   edgecolor=SURFACE, linewidth=1, zorder=4)
    handles.append(Line2D([], [], marker='^', color=INK, linestyle='', label=f'{strategy_name} buy'))
    handles.append(Line2D([], [], marker='v', color=INK, linestyle='', label=f'{strategy_name} sell'))

    index = {str(d.date()): i for i, d in enumerate(dates)}
    logged = [(index[s['time'][:10]], s['direction']) for s in recorded
              if str(s.get('time'))[:10] in index]
    for i, direction in logged:
        ax.annotate(direction, (i, l[i] - 2 * pad), ha='center', va='top', fontsize=8,
                    color=INK, bbox={'boxstyle': 'round', 'fc': '#fff3cd', 'ec': MUTED, 'lw': 0.7})
    if logged:
        handles.append(Line2D([], [], marker='s', color='#fff3cd', markeredgecolor=MUTED,
                              linestyle='', label='Recorded by scanner'))

    _end_labels(ax, len(df) + 1, ends)
    ax.legend(handles=handles, loc='upper left', ncols=len(handles), frameon=False,
              fontsize=9, labelcolor=INK)
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + (high - low) * 0.08)     # room for the legend
    _title(ax, f'{symbol} daily price',
           f'{dates[0]:%d %b %Y} to {dates[-1]:%d %b %Y}, USD. '
           'Hollow blue candles closed up, filled red closed down.')

    vol.bar(x, df['Volume'].to_numpy(), width=0.62, color='#b9b9b9')
    vol.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f'{v / 1e6:,.0f}M' if v >= 1e6 else f'{v / 1e3:,.0f}K' if v else '0'))
    vol.set_ylabel('Volume', color=MUTED, fontsize=9)
    ax.tick_params(labelbottom=False)
    for a in (ax, vol):
        a.set_xlim(-1, len(df))
    _date_axis(vol, dates)
    return _png(fig)


def equity_png(symbol: str, strategy_name: str, dates: list, metrics: dict) -> bytes:
    """Growth of 100 in one strategy against holding the stock."""
    fig, (ax,) = _figure(5.5)
    x = np.arange(len(dates))
    ends = []
    for key, label, colour in (('equity', strategy_name, BLUE),
                               ('benchmark_equity', 'Buy and hold', ORANGE)):
        values = metrics[key]
        ax.plot(x, values, color=colour, linewidth=1.6, label=label)
        ends.append((values[-1], f'{label} {values[-1]:,.1f}'))
    ax.axhline(100, color=MUTED, linewidth=1, linestyle=(0, (6, 4)), zorder=1)
    ax.set_xlim(0, len(dates) - 1)
    _end_labels(ax, len(dates) + 0.5, ends)
    ax.legend(loc='upper left', frameon=False, fontsize=9, labelcolor=INK)
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + (high - low) * 0.1)
    _date_axis(ax, dates)
    _title(ax, f'{symbol}: {strategy_name} against buy and hold',
           f'Value of 100 after costs, {dates[0]:%d %b %Y} to {dates[-1]:%d %b %Y}. '
           f"Unseen data only, {metrics['trades']} trades.")
    return _png(fig)


def track_record_png(groups: dict[str, list[dict]]) -> bytes:
    """
    One bar per scored call, newest on top, one panel per group. Each call needs
    symbol, direction, entry_date, status and score_pct.
    """
    groups = {name: sorted(calls, key=lambda s: s['entry_date'])[-MAX_CALLS:]
              for name, calls in groups.items() if calls}
    sizes = [max(len(calls), 3) for calls in groups.values()]
    fig, axes = _figure(1.6 * len(sizes) + 0.32 * sum(sizes), sizes)
    limit = max(abs(s['score_pct']) for calls in groups.values() for s in calls) or 1
    for ax, (name, calls) in zip(axes, groups.items()):
        ax.grid(False)
        ax.grid(axis='x', color=GRID, linewidth=0.7)
        for y, s in enumerate(calls):
            value, done = s['score_pct'], s['status'] == 'completed'
            colour = UP if value > 0 else DOWN
            ax.barh(y, value, height=0.6, color=colour if done else SURFACE,
                    edgecolor=colour, linewidth=1.2)
            ax.annotate(f'{value:+.1f}%', (value, y), xytext=(5 if value >= 0 else -5, 0),
                        textcoords='offset points', va='center', color=INK, fontsize=9,
                        ha='left' if value >= 0 else 'right')
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_yticks(range(len(calls)),
                      [f"{s['entry_date']}  {s['symbol']}  {s['direction']}" for s in calls],
                      color=INK)
        ax.set_ylim(-0.7, max(len(calls), 3) - 0.3)
        ax.set_xlim(-limit * 1.2, limit * 1.2)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:+g}%' if v else '0%'))
        _title(ax, name, 'Result against SPY; right of zero means the call was right. '
                         'Filled bars are finished, outlined bars are still open.')
    return _png(fig)
