from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import shadow_cap
import trader


def rows(n, start=100.0):
    # upside descending with index: T0 highest
    return [{'ticker': f'T{i}', 'upside_pct': start - i, 'buy_high': 10.0, 'sell_low': 11.0}
            for i in range(n)]


class SplitTests(unittest.TestCase):
    def test_cap_not_binding(self):
        kept, ex = shadow_cap.split_by_cap(rows(5), 50)
        self.assertEqual(len(kept), 5)
        self.assertEqual(ex, [])

    def test_cap_binding(self):
        kept, ex = shadow_cap.split_by_cap(rows(60), 50)
        self.assertEqual((len(kept), len(ex)), (50, 10))

    def test_ranking_by_upside_not_input_order(self):
        shuffled = [{'ticker': 'LOW', 'upside_pct': 1.0}, {'ticker': 'HIGH', 'upside_pct': 9.0},
                    {'ticker': 'MID', 'upside_pct': 5.0}]
        kept, ex = shadow_cap.split_by_cap(shuffled, 2)
        self.assertEqual(kept, ['HIGH', 'MID'])
        self.assertEqual(ex, ['LOW'])

    def test_input_not_mutated(self):
        data = [{'ticker': 'A', 'upside_pct': 1}, {'ticker': 'B', 'upside_pct': 2}]
        before = copy.deepcopy(data)
        shadow_cap.split_by_cap(data, 1)
        self.assertEqual(data, before)


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, 'state', 'shadow_cap.json')

    def test_writes_record(self):
        rec = shadow_cap.record_shadow_cap(rows(4), '2026-01-02', 3, self.path)
        self.assertEqual(rec, {'date': '2026-01-02', 'cap': 3,
                               'placed': ['T0', 'T1', 'T2', 'T3'], 'excluded': ['T3']})
        self.assertEqual(json.load(open(self.path)), [rec])

    def test_idempotent_per_date_and_appends_new_dates(self):
        shadow_cap.record_shadow_cap(rows(4), '2026-01-02', 3, self.path)
        again = shadow_cap.record_shadow_cap(rows(6), '2026-01-02', 3, self.path)
        self.assertIsNone(again)
        shadow_cap.record_shadow_cap(rows(2), '2026-01-05', 3, self.path)
        data = json.load(open(self.path))
        self.assertEqual([r['date'] for r in data], ['2026-01-02', '2026-01-05'])
        self.assertEqual(len(data[0]['placed']), 4)

    def test_nothing_placed_writes_nothing(self):
        self.assertIsNone(shadow_cap.record_shadow_cap([], '2026-01-02', 3, self.path))
        self.assertFalse(os.path.exists(self.path))


class ReportTests(unittest.TestCase):
    def test_journal_join(self):
        records = [{'date': '2026-01-02', 'cap': 1, 'placed': ['A', 'B'], 'excluded': ['B']}]
        journal = [
            {'entry_date': '2026-01-02', 'ticker': 'A', 'pnl_pct': 2.0, 'pnl_usd': 0.04},
            {'entry_date': '2026-01-02', 'ticker': 'B', 'pnl_pct': -5.0, 'pnl_usd': -0.10},
            {'entry_date': '2026-01-02', 'ticker': 'B', 'pnl_pct': -1.0, 'pnl_usd': -0.02},
            {'entry_date': '2026-01-03', 'ticker': 'B', 'pnl_pct': 9.0, 'pnl_usd': 1.0},  # other day
            {'entry_date': '2026-01-02', 'ticker': 'C', 'pnl_pct': 9.0, 'pnl_usd': 1.0},  # not placed
        ]
        rep = shadow_cap.report(records, journal)
        self.assertEqual(rep['excluded'], {'count': 2, 'mean_pct': -3.0, 'usd': -0.12})
        self.assertEqual(rep['kept'], {'count': 1, 'mean_pct': 2.0, 'usd': 0.04})
        self.assertEqual(rep['days'], 1)

    def test_empty(self):
        rep = shadow_cap.report([], [])
        self.assertEqual(rep['excluded']['count'], 0)
        self.assertEqual(rep['kept']['mean_pct'], 0.0)


class LiveUnchangedTests(unittest.TestCase):
    """run_open must place exactly the same buys with the cap tiny or huge."""

    def _run(self, cap, n=5):
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, 'shadow_cap.json')
        client = MagicMock()
        client.get_account.return_value.buying_power = 1000.0
        calls = []
        fake = MagicMock()
        fake.get_trading_client.return_value = client
        fake.get_positions.return_value = {}
        fake.place_limit_buy.side_effect = lambda *a, **k: (calls.append(a[1:]), MagicMock(id='x'))[1]
        cfg = {'max_per_trade_usd': 2.0, 'max_position_usd': 8.0, 'shadow': {'daily_cap': cap}}
        loads = {trader.CONFIG_FILE: cfg}
        with patch.object(trader, 'alpaca_client', fake), \
             patch.object(shadow_cap, 'SHADOW_CAP_FILE', path), \
             patch('trader.time.sleep'), patch('trader.today_str', return_value='2026-01-02'), \
             patch('trader.save_json'), \
             patch('trader.load_json', side_effect=lambda p, d: copy.deepcopy(loads.get(p, d))), \
             patch('trader.load_todays_signals', return_value=(rows(n), '2026-01-01')):
            trader.run_open(dry_run=False)
        return calls, path

    def test_live_orders_identical_and_shadow_logged(self):
        small, path_small = self._run(2)
        big, _ = self._run(500)
        self.assertEqual(small, big)
        self.assertEqual([c[0] for c in small], [f'T{i}' for i in range(5)])
        rec = json.load(open(path_small))[0]
        self.assertEqual(rec['excluded'], ['T2', 'T3', 'T4'])
        self.assertEqual(rec['cap'], 2)

    def test_shadow_failure_does_not_break_open(self):
        with patch.object(shadow_cap, 'record_shadow_cap', side_effect=OSError('boom')):
            calls, _ = self._run(2)
        self.assertEqual(len(calls), 5)


if __name__ == '__main__':
    unittest.main()
