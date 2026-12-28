"""Input invariants and recorded-output checks. These tests never start a clock."""
from collections import Counter
import math
import os
from pathlib import Path
import unittest

import numpy as np

from . import polygon, mixed, supervisor, provenance
from .audit_qps import assessment


class PolygonSchedule(unittest.TestCase):
    def test_pairing_and_roster(self):
        rows = list(polygon.schedule())
        self.assertEqual(rows, list(polygon.schedule()))
        self.assertEqual(len(rows), 88*103)
        self.assertEqual(len(polygon.SOLVERS), 11)
        self.assertEqual(len(set(polygon.SOLVERS)), 11)
        counts = Counter((i,n,m,s) for i,n,m,s in rows)
        self.assertEqual(set(counts.values()), {1})
        self.assertEqual({i for i,_,_,_ in rows}, set(range(-3,100)))
        for i in range(-3,100):
            tasks = [(n,m,s) for j,n,m,s in rows if i==j]
            self.assertEqual(set(tasks), {(n,m,s) for n in polygon.CASES
                                         for m in ('outer','inner') for s in polygon.SOLVERS})

    def test_round_corner_and_vertices(self):
        def test(force):
            return polygon.cone_excess([0.]*18+list(force)+[0.,0.,5.])
        self.assertAlmostEqual(test([3.,-3.,5.]), 3*(math.sqrt(2)-1))
        self.assertEqual(test([0.,0.,5.]), 0.)
        self.assertEqual(test([3.,0.,5.]), 0.)
        self.assertGreater(test([0.,0.,-1.]), .5)

    def test_archive_manifest(self):
        doc = provenance.read(provenance.ROOT/'results/v3.json')
        self.assertEqual(doc['matched_rows'], 82)
        self.assertEqual(set(doc['tables']), {str(i) for i in range(3,13)})
        self.assertEqual(sum(x['matched_rows'] for x in doc['tables'].values()), 82)
        root = provenance.ROOT.parent/'reproducibility'
        entries = {Path(p).name:d for d,p in (s.split() for s in (root/'paper_tables.sha256')
                                               .read_text().splitlines() if s and not s.startswith('#'))}
        self.assertEqual(entries, doc['fragments'])


@unittest.skipUnless(os.getenv('RICO_STRESS_DATA'), 'supply the accepted stress data folder')
class PolygonReferences(unittest.TestCase):
    def test_fixed_blocks_and_costs(self):
        folder = Path(os.environ['RICO_STRESS_DATA'])
        tasks = polygon.inputs(folder)
        self.assertEqual(len(tasks), 8)
        for name in polygon.CASES:
            outer,inner = (tasks[name,m] for m in ('outer','inner'))
            k = (len(outer['q'])-18)//3
            self.assertIn(k,(3,4))
            self.assertEqual(len(outer['h']),6*k+24)
            self.assertEqual(len(inner['h']),18*k+24)
            self.assertGreaterEqual(inner['ref']['f'],outer['ref']['f']-1.e-8)
            for d in (outer,inner):
                x = np.array(d['ref']['x'])
                self.assertTrue(assessment(d,x)['eligible'])
            self.assertLess(polygon.cone_excess(inner['ref']['x']),1.e-8)
            self.assertGreater(polygon.cone_excess(outer['ref']['x']),1.)


@unittest.skipUnless(os.getenv('RICO_MIXED_DATA') and os.getenv('RICO_STRESS_DATA'),
                     'supply both recorded streams')
class MixedEvidence(unittest.TestCase):
    def test_each_routing_decision(self):
        base = Path(os.environ['RICO_STRESS_DATA'])
        calls = Path(os.environ['RICO_MIXED_DATA'])
        audited = mixed.verify(base,calls)
        r = supervisor.inspect(base,calls,audited)
        self.assertEqual(set(r['rows']),set(mixed.SOLVERS))
        for s,e in audited['rows'].items():
            x = r['rows'][s]
            self.assertEqual(sum(y['count'] for y in r['distinct_misses']
                                 if y['solver']==s and y['route']=='primary'),
                             e['all']['accepted_but_outside_screen'])
            self.assertLessEqual(x['primary_on_time']+x['backup_on_time'], e['all']['n'])
        audited['rows']['daqp']['all']['delivered_in_budget'] += 1
        with self.assertRaisesRegex(ValueError,'deadline count'):
            supervisor.inspect(base,calls,audited)


if __name__=='__main__':
    unittest.main()
