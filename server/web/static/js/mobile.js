/* Phone-first client for /m — vanilla JS, no build step, no CDN.
   Talks to the same FastAPI app as the desktop dashboard (see
   server/web/static/js/api.js for the endpoint shapes this mirrors). */
(function () {
  'use strict';

  // ── tiny fetch helper ────────────────────────────────────────────────

  async function apiCall(path, options) {
    const res = await fetch(path, {
      headers: { 'Content-Type': 'application/json' },
      ...(options || {}),
    });
    let body = null;
    try { body = await res.json(); } catch (_) { /* no/invalid JSON body */ }
    if (!res.ok) {
      const detail = (body && body.detail) || res.statusText || ('HTTP ' + res.status);
      throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
    }
    return body;
  }

  const apiGet  = (path) => apiCall(path);
  const apiPost = (path, payload) => apiCall(path, { method: 'POST', body: JSON.stringify(payload || {}) });

  // ── DOM refs ─────────────────────────────────────────────────────────

  const el = {
    connPill:    document.getElementById('conn-pill'),
    connLabel:   document.getElementById('conn-label'),
    scanPill:    document.getElementById('scan-pill'),
    scanLabel:   document.getElementById('scan-label'),
    scanBtn:     document.getElementById('scan-toggle-btn'),
    scanError:   document.getElementById('scan-error'),
    chips:       document.getElementById('filter-chips'),
    list:        document.getElementById('signals-list'),
    listEmpty:   document.getElementById('signals-empty'),
    listView:    document.getElementById('list-view'),
    detailView:  document.getElementById('detail-view'),
    backBtn:     document.getElementById('back-btn'),
    detailSymbol:      document.getElementById('detail-symbol'),
    detailError:       document.getElementById('detail-error'),
    detailSummary:     document.getElementById('detail-summary'),
    detailHistory:     document.getElementById('detail-history'),
    detailHistoryEmpty:document.getElementById('detail-history-empty'),
    detailNews:        document.getElementById('detail-news'),
    detailNewsEmpty:   document.getElementById('detail-news-empty'),
  };

  const state = {
    filter: 'All',           // 'All' | 'BUY' | 'SELL'
    signals: [],
    scannerRunning: false,
  };

  // ── small formatters ─────────────────────────────────────────────────

  function fmtPrice(v) {
    return (v === null || v === undefined || Number.isNaN(v)) ? '—' : '$' + Number(v).toFixed(2);
  }

  function fmtPct(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return '—';
    const n = Number(v);
    return (n > 0 ? '+' : '') + n.toFixed(2) + '%';
  }

  function fmtTime(v) {
    if (!v) return '—';
    // Signal times are 'YYYY-MM-DD HH:MM:SS' strings; show them as typed
    // rather than reparsing through Date() (avoids TZ surprises in a WebView).
    const s = String(v);
    return s.length > 16 ? s.slice(0, 16) : s;
  }

  function setText(node, text) {
    node.textContent = (text === null || text === undefined) ? '—' : String(text);
  }

  // Returns the URL if it is an absolute http(s) URL, else '#'. Use for every
  // untrusted value assigned to href/src.
  function safeHttpUrl(raw) {
    try {
      const u = new URL(raw);
      return (u.protocol === 'https:' || u.protocol === 'http:') ? u.href : '#';
    } catch (e) {
      return '#';
    }
  }

  // ── status / connection pills ───────────────────────────────────────

  function renderStatus(status) {
    state.scannerRunning = !!status.running;
    el.scanBtn.dataset.running = String(state.scannerRunning);
    el.scanBtn.textContent = state.scannerRunning ? 'Stop Scan' : 'Start Scan';

    let scanState = 'stopped';
    let scanText = 'stopped';
    if (status.running) {
      scanState = status.is_scanning ? 'scanning' : 'running';
      scanText = status.is_scanning ? 'scanning…' : 'running';
    }
    el.scanPill.dataset.state = scanState;
    setText(el.scanLabel, scanText);
  }

  function setConn(connState, label) {
    el.connPill.dataset.state = connState;
    setText(el.connLabel, label);
  }

  // ── signals list ─────────────────────────────────────────────────────

  function matchesFilter(signal) {
    return state.filter === 'All' || signal.direction === state.filter;
  }

  function signalRow(signal) {
    const li = document.createElement('li');
    li.className = 'm-signal-row';
    li.dataset.symbol = signal.symbol || '';

    const main = document.createElement('div');
    main.className = 'm-signal-main';
    const symbolEl = document.createElement('span');
    symbolEl.className = 'm-signal-symbol';
    setText(symbolEl, signal.symbol);
    const timeEl = document.createElement('span');
    timeEl.className = 'm-signal-time';
    setText(timeEl, fmtTime(signal.time));
    main.appendChild(symbolEl);
    main.appendChild(timeEl);

    const side = document.createElement('div');
    side.className = 'm-signal-side';
    const dirEl = document.createElement('span');
    dirEl.className = 'm-signal-dir';
    dirEl.dataset.dir = signal.direction || '';
    setText(dirEl, signal.direction);
    const priceEl = document.createElement('span');
    priceEl.className = 'm-signal-price';
    setText(priceEl, fmtPrice(signal.price));
    side.appendChild(dirEl);
    side.appendChild(priceEl);

    li.appendChild(main);
    li.appendChild(side);
    return li;
  }

  function renderList() {
    el.list.textContent = '';
    const rows = state.signals.filter(matchesFilter);
    el.listEmpty.hidden = rows.length > 0;
    for (const signal of rows) {
      el.list.appendChild(signalRow(signal));
    }
  }

  function prependSignal(signal) {
    state.signals.unshift(signal);
    if (matchesFilter(signal)) {
      el.listEmpty.hidden = true;
      el.list.insertBefore(signalRow(signal), el.list.firstChild);
    }
  }

  async function loadSignals() {
    try {
      const signals = await apiGet('/api/signals?limit=200');
      state.signals = Array.isArray(signals) ? signals : [];
      renderList();
    } catch (e) {
      // Non-fatal — the SSE stream will still deliver live signals; leave
      // whatever was already rendered in place.
      console.warn('Failed to load signals:', e.message);
    }
  }

  // ── scan start/stop ──────────────────────────────────────────────────

  function showScanError(message) {
    setText(el.scanError, message);
    el.scanError.hidden = false;
  }

  function clearScanError() {
    el.scanError.hidden = true;
  }

  async function toggleScan() {
    clearScanError();
    el.scanBtn.disabled = true;
    try {
      if (state.scannerRunning) {
        const status = await apiPost('/api/scanner/stop');
        renderStatus(status);
      } else {
        const status = await apiPost('/api/scanner/start', {});
        renderStatus(status);
      }
    } catch (e) {
      showScanError(e.message);
    } finally {
      el.scanBtn.disabled = false;
    }
  }

  // ── filter chips ─────────────────────────────────────────────────────

  function setFilter(filter) {
    state.filter = filter;
    for (const chip of el.chips.querySelectorAll('.m-chip')) {
      chip.classList.toggle('is-active', chip.dataset.filter === filter);
    }
    renderList();
  }

  // ── detail view ──────────────────────────────────────────────────────

  function summaryItem(label, value, tone) {
    const item = document.createElement('div');
    item.className = 'm-summary-item';
    const labelEl = document.createElement('span');
    labelEl.className = 'm-summary-label';
    setText(labelEl, label);
    const valueEl = document.createElement('span');
    valueEl.className = 'm-summary-value';
    if (tone) valueEl.dataset.tone = tone;
    setText(valueEl, value);
    item.appendChild(labelEl);
    item.appendChild(valueEl);
    return item;
  }

  function renderSummary(data) {
    el.detailSummary.textContent = '';
    const meta = data.meta || {};
    const verdict = data.verdict;
    const verdictTone = verdict === 'BUY' ? 'green' : (verdict === 'SELL' ? 'red' : null);
    const items = [
      ['Last price', fmtPrice(meta.last_close), null],
      ['Verdict', verdict || '—', verdictTone],
      ['Strategy', data.best_strategy || '—', null],
      ['Sector', meta.sector || '—', null],
      ['Industry', meta.industry || '—', null],
      ['P/E ratio', meta.pe_ratio != null ? Number(meta.pe_ratio).toFixed(2) : '—', null],
      ['Market cap', meta.market_cap != null ? Number(meta.market_cap).toLocaleString() : '—', null],
      ['Recommendation', meta.recommendation || '—', null],
    ];
    for (const [label, value, tone] of items) {
      el.detailSummary.appendChild(summaryItem(label, value, tone));
    }
  }

  function historyRow(entry) {
    const li = document.createElement('li');
    li.className = 'm-history-row';

    const left = document.createElement('span');
    setText(left, fmtTime(entry.time) + ' · ' + (entry.strategy || '—'));

    const right = document.createElement('span');
    right.className = 'm-signal-dir';
    right.dataset.dir = entry.direction || '';
    setText(right, (entry.direction || '—') + ' ' + fmtPct(entry.call_return_pct));

    li.appendChild(left);
    li.appendChild(right);
    return li;
  }

  function renderHistory(payload) {
    el.detailHistory.textContent = '';
    const signals = (payload && payload.signals) || [];
    el.detailHistoryEmpty.hidden = signals.length > 0;
    // Newest first for the detail view (the endpoint returns oldest first).
    for (const entry of signals.slice().reverse()) {
      el.detailHistory.appendChild(historyRow(entry));
    }
  }

  function newsRow(item) {
    const li = document.createElement('li');
    li.className = 'm-news-row';

    const link = document.createElement('a');
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    // News links come from a third-party feed: only allow http(s), so a
    // javascript:/data: URL can't run script in the page's origin.
    link.href = safeHttpUrl(item.link);
    setText(link, item.title);

    const meta = document.createElement('span');
    meta.className = 'm-news-meta';
    setText(meta, item.publisher || '');

    li.appendChild(link);
    li.appendChild(meta);
    return li;
  }

  function renderNews(payload) {
    el.detailNews.textContent = '';
    const news = (payload && payload.news) || [];
    el.detailNewsEmpty.hidden = news.length > 0;
    for (const item of news) {
      el.detailNews.appendChild(newsRow(item));
    }
  }

  async function loadDetail(symbol) {
    el.detailError.hidden = true;
    el.detailSummary.textContent = '';
    el.detailHistory.textContent = '';
    el.detailNews.textContent = '';
    setText(el.detailSymbol, symbol);

    const [summaryResult, historyResult, newsResult] = await Promise.allSettled([
      apiGet('/api/symbol/' + encodeURIComponent(symbol)),
      apiGet('/api/symbol/' + encodeURIComponent(symbol) + '/signal-history'),
      apiGet('/api/symbol/' + encodeURIComponent(symbol) + '/news'),
    ]);

    if (summaryResult.status === 'fulfilled') {
      renderSummary(summaryResult.value);
    } else {
      setText(el.detailError, summaryResult.reason.message);
      el.detailError.hidden = false;
    }
    renderHistory(historyResult.status === 'fulfilled' ? historyResult.value : null);
    renderNews(newsResult.status === 'fulfilled' ? newsResult.value : null);
  }

  // ── view switching + Android back-button support ────────────────────

  function showListView() {
    el.detailView.hidden = true;
    el.listView.hidden = false;
  }

  function showDetailView(symbol) {
    el.listView.hidden = true;
    el.detailView.hidden = false;
    loadDetail(symbol);
  }

  function openDetail(symbol) {
    history.pushState({ view: 'detail', symbol }, '', '#' + encodeURIComponent(symbol));
    showDetailView(symbol);
  }

  window.addEventListener('popstate', (event) => {
    const s = event.state;
    if (s && s.view === 'detail') {
      showDetailView(s.symbol);
    } else {
      showListView();
    }
  });

  // ── SSE live stream ───────────────────────────────────────────────────

  function connectStream() {
    const stream = new EventSource('/api/stream');

    stream.onopen = () => setConn('connected', 'connected');
    stream.onerror = () => setConn('disconnected', 'disconnected');

    stream.addEventListener('status', (event) => {
      try { renderStatus(JSON.parse(event.data)); } catch (_) { /* ignore malformed push */ }
    });

    stream.addEventListener('signal', (event) => {
      try { prependSignal(JSON.parse(event.data)); } catch (_) { /* ignore malformed push */ }
    });

    stream.addEventListener('ping', () => setConn('connected', 'connected'));
  }

  // ── wiring ───────────────────────────────────────────────────────────

  function init() {
    history.replaceState({ view: 'list' }, '', location.pathname);

    el.scanBtn.addEventListener('click', toggleScan);
    el.backBtn.addEventListener('click', () => history.back());

    el.chips.addEventListener('click', (event) => {
      const chip = event.target.closest('.m-chip');
      if (chip) setFilter(chip.dataset.filter);
    });

    el.list.addEventListener('click', (event) => {
      const row = event.target.closest('.m-signal-row');
      if (row && row.dataset.symbol) openDetail(row.dataset.symbol);
    });

    apiGet('/api/status').then(renderStatus).catch((e) => console.warn('status load failed:', e.message));
    loadSignals();
    connectStream();
  }

  document.addEventListener('DOMContentLoaded', init);
})();
