"""Append-only log of the verdicts Claude was asked to record (one JSON per line)."""
import json
import threading
from datetime import datetime
from pathlib import Path

DECISIONS_FILE = Path(__file__).parent / 'decisions.jsonl'
VERDICTS = ('BUY', 'SELL', 'HOLD')

_lock = threading.Lock()


def append(record: dict):
    line = json.dumps(record, ensure_ascii=False) + '\n'
    with _lock, open(DECISIONS_FILE, 'a+b') as fh:
        # A write cut short leaves no newline; don't glue this record onto it.
        if fh.tell():
            fh.seek(-1, 2)
            if fh.read(1) != b'\n':
                line = '\n' + line
        fh.write(line.encode('utf-8'))


def load() -> tuple[list[dict], int]:
    """(records oldest first, number of unreadable lines skipped)"""
    if not DECISIONS_FILE.exists():
        return [], 0
    records, skipped = [], 0
    for line in DECISIONS_FILE.read_bytes().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line.decode('utf-8'))
            datetime.fromisoformat(r['logged_at'])
            if (not isinstance(r['symbol'], str) or r['verdict'] not in VERDICTS
                    or not 1 <= int(r['horizon_days']) <= 365):
                raise ValueError('invalid record')
            records.append(r)
        except (ValueError, KeyError, TypeError):
            skipped += 1
    return records, skipped
