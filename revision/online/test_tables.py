"""Layout and rejection checks. An optional real-data check reads a guarded summary."""
import copy
import json
import os
from pathlib import Path
import unittest

from .tables import LABELS, RULES, body, events, render, rms

REAL = os.getenv('RICO_ONLINE_SUMMARY')


class TestTables(unittest.TestCase):
    def test_zero_based_decisions_and_one_based_exits(self):
        self.assertEqual(events([None, 0, 119], 1), '--/1/120')
        self.assertEqual(events([1, None, 120]), '1/--/120')
        self.assertEqual(events([None, None, None]), '--/--/--')

    def test_rounding_and_range_order(self):
        self.assertEqual(rms(dict(minimum=1., median=2., maximum=3.), 2),
                         r'2.00\,[1.00--3.00]')
        self.assertEqual(rms(dict(minimum=1., median=1., maximum=1.00001), 3), '1.000')
        for maximum in (float('nan'),float('inf'),.1):
            with self.assertRaises(ValueError):
                rms(dict(minimum=1., median=2., maximum=maximum), 2)

    def test_layout_only(self):
        # Empty bodies exercise TeX structure without supplying benchmark results.
        tex = body([], [], 120, 3)
        self.assertIn(r'\label{tab:online}', tex)
        self.assertEqual(tex.count(r'\begin{table}'), 1)
        self.assertEqual(tex.count(r'\begin{tabular*}'), 2)
        self.assertIn(r'\footnotesize', tex)
        self.assertIn(r'\linewidth>147mm', tex)
        preview = body([], [], 120, 1, preview=True)
        self.assertNotIn(r'\label{tab:online}', preview)
        self.assertIn('Partial preview', preview)

    def test_no_untimed_or_partial_article_table(self):
        for preview in (True, False):
            with self.assertRaisesRegex(ValueError, 'timed guard'):
                render(dict(timed=False), preview)
            with self.assertRaisesRegex(ValueError, 'timed guard'):
                render(dict(timed=True, guards=None), preview)
        with self.assertRaisesRegex(ValueError, 'partial guarded'):
            render(dict(timed=True, guards=dict(count=1), trials={'0':{}}, eligible=False))

    @unittest.skipUnless(REAL, 'set RICO_ONLINE_SUMMARY to the audited summary to verify real rows')
    def test_real_guarded_record(self):
        d = json.loads(Path(REAL).read_text())
        preview = not d['eligible']
        tex = render(d, preview)
        lines = [line.split(' & ') for line in tex.splitlines()
                 if line.split(' & ')[0] in LABELS.values()]
        self.assertEqual(len(lines), 9)
        for index,(arm,label) in enumerate(LABELS.items()):
            row = lines[index]
            self.assertEqual(row[0], label)
            actual = d['unique_by_arm'][arm]
            cols = ('n','shared','invalid','late','valid_late')
            self.assertEqual(list(map(int, row[1:6])), [actual[k] for k in cols])
            pairs = sorted((r for r in d['paired'] if r['arm']==arm),key=lambda r:r['run'])
            self.assertEqual(row[7], '/'.join('--' if r['first_decision_t'] is None else
                                                str(1+r['first_decision_t']) for r in pairs))
            for j, policy in enumerate(RULES):
                exposure = lines[3+index*2+j]
                obs = d['policies'][arm][policy]['observed']
                self.assertEqual(exposure[:3],[label, RULES[policy], f"{obs['held']}/{obs['n']}"])
        corrupted = copy.deepcopy(d)
        corrupted['policy_exposures'] += 1
        with self.assertRaisesRegex(ValueError, 'incorrect total'):
            render(corrupted, preview)


if __name__ == '__main__':
    unittest.main()
