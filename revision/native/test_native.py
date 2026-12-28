"""Functional tests. These never start a timer, reader, measurement job or native binary."""
import math
import unittest

import numpy as np

from .design import (ALL, BITS, FAST, PHASES, PIVOT, SLOTS, SWEEP, ablations,
                     inputs, sequence, sparse, specs)
from .quality import quantiles


class DesignTests(unittest.TestCase):
    def test_full_counts_and_disjoint_shards(self):
        expected = dict(zip(PHASES,(6210,240,50000,10000)))
        for phase in PHASES:
            plans = {s['name']:p for s,p in specs(phase)}
            self.assertEqual(sum((p[:,3]>=0).sum() for p in plans.values()),expected[phase])
            names=[]
            for i in range(SLOTS[phase]):
                for spec,part in specs(phase,slot=i):
                    names.append(spec['name'])
                    np.testing.assert_array_equal(plans[spec['name']],part)
            self.assertCountEqual(names,plans.keys())

    def test_sweep_pairing_and_randomization(self):
        for case, plan in specs('sweep'):
            self.assertIn(case['n'],[*range(8,25),30,40])
            if case['yaw']:
                self.assertIn(case['n'],(10,14,20,40))
            for i in range(-2,5):
                cells=plan[plan[:,3]==i]
                self.assertCountEqual([tuple(r[:2]) for r in cells],
                                      [(k,j) for k in SWEEP for j in range(3)])
            self.assertFalse(np.array_equal(plan[plan[:,3]==0,:2],plan[plan[:,3]==1,:2]))

    def test_ablation_neighbourhoods(self):
        observed = {}
        for case, plan in specs('ablate'):
            measured=plan[plan[:,3]>=0]
            observed.setdefault(case['n'],[]).extend(measured[:,2].tolist())
        self.assertEqual(set(observed),{10,40})
        for masks in observed.values():
            self.assertCountEqual(masks,ablations()*3)
        self.assertEqual(len(ablations()),40)
        for anchor in (0,ALL,PIVOT,ALL^PIVOT):
            for i in range(len(BITS)):
                self.assertIn(anchor ^ (1<<i),ablations())

    def test_long_sequences_are_contiguous(self):
        for phase in ('tail-fast','tail-hot'):
            for spec,plan in specs(phase):
                if phase=='tail-fast':
                    self.assertEqual((spec['n'],plan[0,0]),FAST[spec['slot']])
                else:
                    self.assertEqual(plan[0,3],-4)
                    self.assertTrue(np.all(plan[:,0]==5))
                np.testing.assert_array_equal(plan[-10000:,3],np.arange(10000))

    def test_paced_mpc_breaks_preserve_all_10000_steps(self):
        from .analyze import after_cooldown
        for phase in ('tail-fast', 'tail-hot'):
            for spec, plan in specs(phase):
                if spec['n'] == 0:
                    continue
                index = plan[:, 3]
                cooled = after_cooldown(index)
                np.testing.assert_array_equal(index[cooled], np.arange(100, 10000, 100))
                self.assertEqual(int(((index >= 0) & ~cooled).sum()), 9901)
                counts = np.bincount(index[index >= 0] // 100)
                np.testing.assert_array_equal(counts, np.full(100, 100))

    def test_actual_perturbation_has_no_off_by_one(self):
        q=inputs(10,0,0.)['q']
        gs=sequence(q,10004)
        np.testing.assert_array_equal(gs[0],q)
        for r in (0,2,3,102,10002):
            for i in (0,7,119):
                self.assertAlmostEqual(gs[r+1,i],q[i]*(1.+.001*math.sin(.1*r+i)),places=12)

    def test_equivalence_in_physical_coordinates(self):
        for n,seed,yaw in ((10,0,0.),(14,1,.09),(20,2,.15),(40,0,-.12)):
            a=inputs(n,seed,yaw)
            A=sparse(a,'A')
            G=sparse(a,'G')
            P=sparse(a,'P')
            free=a['x0']
            constants=[]
            for u in (np.zeros(n*12),np.ones(n*12),np.sin(np.arange(n*12))):
                y=free
                states=[]
                for step in u.reshape(n,12):
                    y=np.einsum('ij,j->i',a['lin_A'],y)+np.einsum('ij,j->i',a['lin_B'],step)
                    states.append(y)
                z=np.r_[np.concatenate(states),u]
                np.testing.assert_allclose(A@z,a['sb'],rtol=0.,atol=2.e-12)
                np.testing.assert_allclose(G@z,np.einsum('ij,j->i',a['G'],u),rtol=0.,atol=1.e-14)
                sparse_cost=.5*np.sum(z*(P@z))+np.sum(a['sq']*z)
                condensed_cost=.5*np.einsum('i,ij,j',u,a['P'],u)+np.sum(a['q']*u)
                constants.append(sparse_cost-condensed_cost)
            self.assertLess(float(np.ptp(constants)),1.e-9)
            np.testing.assert_array_equal(a['h'],a['sh'])

    def test_rare_latency_order_statistic(self):
        q=quantiles(range(1,10001))
        self.assertEqual((q['median'],q['p99'],q['p999'],q['max']),(5000.5,9900.,9990.,10000.))

    def test_export_layout_tracks_the_locked_design(self):
        from . import tables
        actual = [n for n, _ in FAST]+[40]
        self.assertEqual(actual,[n for n, _ in tables.ARMS])
        self.assertEqual(tables.HORIZONS, (*range(8, 25), 30, 40))
        masks = {b ^ (1<<i) for b in tables.BACKGROUND for i in range(len(BITS))}
        self.assertEqual(sorted(masks), ablations())
        from .design import SOLVERS
        self.assertEqual({SOLVERS[i] for i in SWEEP}, set(tables.SPARSE)|set(tables.DENSE))

    def test_export_keeps_direction_at_rounding_boundary(self):
        from . import tables
        self.assertEqual(tables.ratio(math.nextafter(1.,0.)), '$<1$')
        self.assertEqual(tables.ratio(math.nextafter(1.,2.)), '$>1$')
        self.assertEqual(tables.ratio(1.), '1.000')
        self.assertEqual(tables.ratio(None), tables.DASH)

    def test_reject_unknown_shards(self):
        for phase,count in SLOTS.items():
            with self.assertRaises(ValueError):
                list(specs(phase,slot=count))


class CpuMapTests(unittest.TestCase):
    # These fixtures describe placement only. They never create timing values.
    @staticmethod
    def make(phase, cpu, *, pace='periodic', binary='same', run=0):
        return (None, dict(phase=phase, build={'binary':binary}, run=run, pace=pace,
                           environment={'affinity':[cpu]}, smoke=False),
                dict(state='eligible',cpu=cpu))

    def test_strict_parser(self):
        from .analyze import parse_cpu_map, validate_cpu_map
        self.assertEqual(parse_cpu_map('tails=12,ablate=10,sweep=0'),
                         {'sweep':0, 'ablate':10, 'tails':12})
        for value in ('', 'sweep=4', 'sweep=4,ablate=12,tails=-1', 'sweep=4,ablate=12,tails=2.0',
                      'sweep=4,ablate=12,tail-fast=4,tail-hot=12', 'sweep=4,ablate=12,tails=4,tails=4',
                      'sweep=4,ablate=12,tails=4,extra=8'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_cpu_map(value)
        with self.assertRaises(ValueError):
            validate_cpu_map(dict(sweep=True,ablate=12,tails=4))

    def test_one_cpu_unless_explicit(self):
        from .analyze import campaign
        single = [self.make(p,4) for p in PHASES]
        self.assertEqual(campaign(single)[1],dict(sweep=4,ablate=4,tails=4))
        for t in (4,12,18):
            m = dict(sweep=4,ablate=12,tails=t)
            recordings = [self.make(p,c) for p,c in zip(PHASES,(4,12,t,t))]
            with self.assertRaises(ValueError):
                campaign(recordings)
            self.assertEqual(campaign(recordings,m)[1],m)
            with self.assertRaises(ValueError):
                campaign(recordings,dict(m,ablate=4))

    def test_reject_split_groups_and_other_campaigns(self):
        from .analyze import campaign
        m = dict(sweep=4,ablate=12,tails=4)
        base = [self.make(p,c) for p,c in zip(PHASES,(4,12,4,4))]
        for wrong in (self.make('ablate',4), self.make('sweep',12), self.make('tail-fast',12),
                      self.make('tail-hot',12), self.make('ablate',12,binary='different'),
                      self.make('ablate',12,run=1), self.make('tail-hot',4,pace='recovery')):
            with self.assertRaises(ValueError):
                campaign(base+[wrong],m)
        conflict = self.make('ablate',12)
        conflict[1]['environment']['affinity']=[4]
        with self.assertRaises(ValueError):
            campaign(base+[conflict],m)

    def test_exporter_validates_the_guard_and_labels_each_table(self):
        from types import SimpleNamespace
        from . import tables
        assignment = dict(sweep=4,ablate=12,tails=12)
        def observation(p,c):
            _,meta,guard = self.make(p,c)
            return dict(phase=p,guard=guard,environment=meta['environment'],
                        run=0,pace='periodic',binary='same')
        rows = [observation(p,c) for p,c in zip(PHASES,(4,12,12,12))]
        summary = dict(recordings=rows,cpu_map=assignment,cpu_policy='explicit',
                       run=0,pace='periodic',binary='same')
        data = SimpleNamespace(summary=summary,audit_hash='',summary_hash='')
        self.assertEqual(tables.cpu_assignment(summary),assignment)
        for name,group in tables.TABLE_GROUP.items():
            tab = tables.Table(name,'Placement check.','l',['Group'],[],group)
            self.assertIn(f'Linux logical CPU~{assignment[group]}',tab.render(data))
        for wrong in (dict(summary,cpu_policy='single'), dict(summary,pace='continuous'),
                      dict(summary,recordings=rows+[observation('tail-hot',4)]),
                      dict(recordings=rows),dict(summary,cpu_map=dict(assignment,tails=4))):
            with self.assertRaises(ValueError):
                tables.cpu_assignment(wrong)


if __name__=='__main__':
    unittest.main()
