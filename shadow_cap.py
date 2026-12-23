"""Shadow-only daily entry cap: forward evidence, no effect on live orders.

Each morning trader.py --open calls record_shadow_cap() with the buys it
placed. We log which of them a "top N by upside_pct per day" cap would have
excluded. Nothing here ever changes, filters or reorders the live order list.
Later, report() joins state/shadow_cap.json to the trade journal and compares
realized results of excluded vs kept trades.

    python shadow_cap.py     # print the excluded-vs-kept report
"""
from __future__ import annotations

import json
import os

SHADOW_CAP_FILE = 'state/shadow_cap.json'
TRADE_JOURNAL_FILE = 'history/trade_journal.json'
DEFAULT_DAILY_CAP = 50


def split_by_cap(rows: list[dict], cap: int) -> tuple[list[str], list[str]]:
    """Return (kept, excluded) tickers: top `cap` rows by upside_pct are kept.

    The input list is not modified. Ties keep input order (stable sort).
    """
    cap = max(0, int(cap))
    ranked = sorted(rows, key=lambda r: float(r.get('upside_pct', 0)), reverse=True)
    return [r['ticker'] for r in ranked[:cap]], [r['ticker'] for r in ranked[cap:]]


def _load(path: str) -> list[dict]:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []


def record_shadow_cap(placed_rows: list[dict], date: str, cap: int = DEFAULT_DAILY_CAP,
                      path: str | None = None) -> dict | None:
    """Append one record for `date`; no-op (returns None) if the date exists
    already or nothing was placed. Does not mutate placed_rows."""
    if not placed_rows:
        return None
    path = path or SHADOW_CAP_FILE
    records = _load(path)
    if any(r.get('date') == date for r in records):
        return None
    _, excluded = split_by_cap(placed_rows, cap)
    record = {
        'date': date,
        'cap': int(cap),
        'placed': [r['ticker'] for r in placed_rows],
        'excluded': excluded,
    }
    records.append(record)
    directory = os.path.dirname(path) or '.'
    os.makedirs(directory, exist_ok=True)
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(records, f, indent=4)
    os.replace(tmp, path)
    return record


def _summ(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        'count': n,
        'mean_pct': round(sum(r['pnl_pct'] for r in rows) / n, 2) if n else 0.0,
        'usd': round(sum(r['pnl_usd'] for r in rows), 4),
    }


def report(records: list[dict], journal: list[dict]) -> dict:
    """Realized P&L of excluded vs kept trades, joined on (entry_date, ticker).

    Only closed trades (journal rows) are counted; open ones appear later.
    """
    excluded_keys, kept_keys = set(), set()
    for rec in records:
        ex = set(rec.get('excluded', []))
        for t in rec.get('placed', []):
            (excluded_keys if t in ex else kept_keys).add((rec['date'], t))
    ex_rows, kept_rows = [], []
    for row in journal:
        key = (row.get('entry_date'), row.get('ticker'))
        if key in excluded_keys:
            ex_rows.append(row)
        elif key in kept_keys:
            kept_rows.append(row)
    return {'days': len(records), 'excluded': _summ(ex_rows), 'kept': _summ(kept_rows)}


def main() -> None:
    rep = report(_load(SHADOW_CAP_FILE), _load(TRADE_JOURNAL_FILE))
    print(f"Shadow cap report over {rep['days']} day(s)")
    for k in ('excluded', 'kept'):
        s = rep[k]
        print(f"  {k:9s} n={s['count']:4d}  mean={s['mean_pct']:+.2f}%  P&L=${s['usd']:+.4f}")


if __name__ == '__main__':
    main()
