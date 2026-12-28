"""In-memory typesetting checks. No solver, clock, or result files."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from . import tables


def contrast():
    # Arithmetic fixture for the formatter only. The operands are unitless.
    seeds = []
    for idx, factor in enumerate((2, 1, 4)):
        leg = dict(groups=1, quality=1, retries=0, late=0)
        seeds.append(dict(seed=idx, complete_path=True, reset=dict(leg, median_ms=factor),
                          warm=dict(leg, median_ms=2)))
    pooled = dict(groups=3, quality=3, retries=0, late=0)
    return dict(seeds=seeds, updates_per_arm=3, reset=pooled.copy(), warm=pooled.copy(),
                eligible=True, qualified_ratio=1., qualified_range=[.5, 2.])


class RecoveryTable(unittest.TestCase):
    def test_median_and_full_path_rule(self):
        row = contrast()
        self.assertEqual(tables.checked_ratio(row, 1, True), '1.00 [0.50--2.00]')
        self.assertEqual(tables.checked_ratio(row, 1), '1.00')
        row['seeds'][0]['complete_path'] = False
        with self.assertRaisesRegex(ValueError, 'qualification'):
            tables.checked_ratio(row, 1)
        row.update(eligible=False, qualified_ratio=None, qualified_range=None)
        self.assertEqual(tables.checked_ratio(row, 1), tables.DASH)
        row['qualified_ratio'] = 1.
        with self.assertRaisesRegex(ValueError, 'unqualified'):
            tables.checked_ratio(row, 1)

    def test_failed_is_final_not_first(self):
        row = contrast()
        row['reset']['retries'] = 1
        row['warm']['quality'] -= 1
        row['warm']['late'] += 2
        self.assertEqual(tables.counts(row, 'retries'), '1/0')
        self.assertEqual(tables.counts(row, 'failed'), '0/1')
        self.assertEqual(tables.counts(row, 'late'), '0/2')

    def test_reject_unpaired_or_altered_results(self):
        for k, value in [('qualified_ratio', .25), ('qualified_range', None),
                         ('updates_per_arm', 2), ('seeds', [])]:
            row = contrast()
            row[k] = value
            with self.assertRaises(ValueError):
                tables.checked_ratio(row, 1)
        row = contrast()
        row['reset']['retries'] += 1
        with self.assertRaisesRegex(ValueError, 'invalid count'):
            tables.checked_ratio(row, 1)

    def test_layout_uses_both_event_types_and_all_horizons(self):
        skeleton = dict(schema=1, complete=True, combined_timing=True,
                        profile=dict(timed=True, smoke=False,
                                     configuration=dict(deadline_ns=30_000_000)),
                        totals=dict(updates=dict(groups=5664)),
                        ratios=[dict(scenario=s, form=f, N=n, window=w, eligible=False)
                                for s, _, e in tables.TASKS for f in tables.FORMS
                                for n in (10,20,30,40) for w in ('updates', e)])
        with patch.object(tables, 'checked_ratio', return_value=tables.DASH) as ratio, \
                patch.object(tables, 'counts', return_value='R/W'):
            tex = tables.render(skeleton, 'layout')
            self.assertEqual(ratio.call_count, 32)
            self.assertEqual([c.args[0]['window'] for c in ratio.call_args_list[1::2]],
                             ['jump']*8 + ['at']*8)
            self.assertEqual(tex.count(r'R/W & R/W & R/W'), 16)
            self.assertIn(r'\label{tab:recovery}', tex)
            self.assertIn('120mm', tex)
            self.assertIn(r'\footnotesize', tex)
            for change in ('partial','smoke','duplicate','missing'):
                bad = deepcopy(skeleton)
                if change == 'partial':
                    bad['combined_timing'] = False
                elif change == 'smoke':
                    bad['profile']['smoke'] = True
                elif change == 'duplicate':
                    bad['ratios'].append(bad['ratios'][0])
                else:
                    bad['ratios'].pop()
                with self.assertRaises(ValueError):
                    tables.render(bad, 'invalid')

    def test_export_refuses_reuse(self):
        src, out = Mock(spec=Path), Mock(spec=Path)
        src.read_bytes.return_value = b'{}'
        out.mkdir.side_effect = FileExistsError
        with patch.object(tables, 'render', return_value='layout'):
            with self.assertRaises(FileExistsError):
                tables.export(src, out)
        out.mkdir.assert_called_once_with(parents=True, exist_ok=False)


if __name__ == '__main__':
    unittest.main()
