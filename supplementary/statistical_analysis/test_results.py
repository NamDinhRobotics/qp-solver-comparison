"""Consistency checks for the archived supplement, independent of current CPU speed."""
from pathlib import Path
import unittest

from .tables import read,render


class PublishedChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=Path(__file__).resolve().parents[1]/'results'
        cls.data=read(cls.folder)

    def test_rebuild_summary(self):
        self.assertEqual((self.folder/'README.md').read_text(),render(self.data))

    def test_measured_call_totals(self):
        c=self.data['crossover']
        self.assertEqual(sum(z['measured'] for z in c['totals'].values()),c['attempts'])
        self.assertEqual(c['attempts'],3*5*17*11*2*7)
        m=self.data['matched']
        self.assertEqual(len(m['comparisons']),80)
        self.assertEqual(sum(v[arm]['expected'] for v in m['comparisons'].values()
                             for arm in ['reset','warm']),144000)
        self.assertEqual(sum(v['n'] for t in m['table6'].values() for v in t.values()),3300)
        i=self.data['interface']['cases']
        self.assertEqual(sum(v['attempts'] for c in i.values() for v in c['paths'].values()),1800)
        records=[v for c in self.data['hotstart']['cases'] for v in c['records'].values()]
        self.assertEqual(sum(v['n']+v.get('paired_fresh',{}).get('n',0) for v in records),4800)
        structured=self.data['structured']['tables']
        self.assertEqual(sum(v['n_attempted'] for t in structured.values() for v in t.values()),5625)
        robot=self.data['go2']
        self.assertEqual(robot['switch_slots'],4*8*11*15*3)
        self.assertEqual(robot['measured_slots'],(4*9+3)*11*15*3)

    def test_screen_and_uncertainty(self):
        for task in self.data['matched']['comparisons'].values():
            passed=all(task[arm]['ok']==900 and task[arm]['outside']==0 for arm in ('warm','reset'))
            self.assertEqual(passed,task['eligible'])
            self.assertEqual(passed,task.get('screened_ratio') is not None)
        for row in self.data['guards']:
            self.assertGreaterEqual(row['wait_samples'],24)
            self.assertGreater(row['measure_samples'],0)
            self.assertEqual(row['throttle_ms'],0)
            self.assertLess(row['max_package_C'],90)
        self.assertEqual(self.data['statistics']['draws'],5000)
        self.assertEqual(len(self.data['guards']),6)
