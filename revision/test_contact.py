"""Run python -B -m revision.test_contact --stress-data STRESS_DATA.

No robot package, URDF download or performance measurement is needed.
"""
import argparse
import hashlib
import math
import os
from pathlib import Path
import unittest

import clarabel
import numpy as np
import scipy.sparse as sp

from . import contact as c


def conic_check(d):
    """Independently encode (mu*fz, fx, fy) in an exact second-order cone."""
    k = (len(d['q'])-18)//3
    keep = np.r_[np.tile([False,False,False,False,True,True], k), np.ones(24,dtype=bool)]
    rows = np.zeros((3*k,len(d['q'])))
    for j in range(k):
        i = 3*j
        rows[i,20+i] = -.6
        rows[i+1,18+i] = rows[i+2,19+i] = -1.
    A = sp.csc_matrix(np.vstack((d['A'],d['G'][keep],rows)))
    b = np.r_[d['b'],d['h'][keep],np.zeros(3*k)]
    cones = [clarabel.ZeroConeT(len(d['b'])),clarabel.NonnegativeConeT(int(keep.sum()))]
    cones.extend(clarabel.SecondOrderConeT(3) for _ in range(k))
    cfg = clarabel.DefaultSettings()
    cfg.verbose = False
    cfg.tol_feas = cfg.tol_gap_abs = cfg.tol_gap_rel = 1e-11
    return clarabel.DefaultSolver(sp.csc_matrix(d['P']),d['q'],A,b,cones,cfg).solve()


class ContactTests(unittest.TestCase):
    source = os.environ.get('RICO_STRESS_DATA')

    @classmethod
    def setUpClass(cls):
        if not cls.source:
            raise unittest.SkipTest('supply --stress-data or set RICO_STRESS_DATA')
        cls.cases, _ = c.load_snapshots(Path(cls.source))
        cls.results = c.analyze(Path(cls.source))

    def test_nested_geometry_and_invariant_rows(self):
        for d, _ in self.cases.values():
            k = len(d['meta']['feet'])
            original = {key:hashlib.sha256(d[key].tobytes()).digest() for key in c.KEYS}
            vertices = np.empty((0,2))
            for sides in c.SIDES:
                p = c.inner_polygon(d,sides)
                self.assertEqual(set(p),set(c.KEYS))
                for key in ('P','q','A','b'):
                    np.testing.assert_array_equal(d[key],p[key])
                for key in ('G','h'):
                    np.testing.assert_array_equal(d[key][-24:],p[key][-24:])
                self.assertEqual(p['G'].shape, (k*(sides+2)+24,len(p['q'])))
                for i in range(k):
                    block = slice(i*(sides+2),(i+1)*(sides+2))
                    G = p['G'][block]
                    columns = slice(18+3*i,21+3*i)
                    np.testing.assert_array_equal(G[-2:],d['G'][6*i+4:6*i+6])
                    np.testing.assert_array_equal(p['h'][block],np.r_[np.zeros(sides),250.,-5.])
                    np.testing.assert_array_equal(np.delete(G,columns,axis=1),0.)
                    np.testing.assert_array_equal(G[:,columns],p['G'][:sides+2,18:21])
                axes = p['G'][:sides,18:20]
                slope = -p['G'][:sides,20]
                np.testing.assert_allclose(slope,.6*math.cos(math.pi/sides),rtol=0,atol=1e-14)
                if sides==4:
                    np.testing.assert_array_equal(axes,d['G'][:4,18:20])
                    np.testing.assert_allclose(slope,.6/math.sqrt(2),rtol=0,atol=1e-14)
                else:
                    self.assertLessEqual(float(np.max(vertices@axes.T-slope)),1e-12)
                angle = 2*np.pi*np.arange(sides)/sides + (np.pi/4 if sides==4 else 0.)
                vertices = .6*np.column_stack((np.cos(angle),np.sin(angle)))
                gap = vertices@axes.T-slope
                self.assertLessEqual(float(np.max(gap)),1e-12)
                np.testing.assert_array_equal((np.abs(gap)<1e-12).sum(axis=1),2)
            self.assertEqual(original,{key:hashlib.sha256(d[key].tobytes()).digest() for key in c.KEYS})

    def test_16_sides_with_and_without_feasible_initial_point(self):
        for d, rest in self.cases.values():
            p = c.inner_polygon(d)
            well = c.verified_reference(p,rest)
            np.testing.assert_allclose(p['A']@rest,p['b'],atol=1e-9,rtol=0)
            self.assertLessEqual(float(np.max(p['G']@rest-p['h'])),1e-9)
            # The original loaded solution violates the new cone approximation.
            wrong = d['ref']['x']
            self.assertGreater(float(np.max(p['G']@wrong-p['h'])),1e-7)
            for seed in (None,wrong):
                computed = c.verified_reference(p,seed)
                self.assertEqual(computed['active'],well['active'])
                np.testing.assert_allclose(computed['x'],well['x'],rtol=0,atol=1e-8)

    def test_every_variant_and_active_joint(self):
        self.assertEqual(len(self.cases),4)
        self.assertEqual(self.results['simultaneous_counts'],dict(
            outer_square=4,inner_4=1,inner_8=3,inner_16=3,inner_32=3,inner_64=3,circle=4))
        for name, case in self.results['cases'].items():
            q = case['variants']
            d, _ = self.cases[name]
            for i, foot in enumerate(case['feet']):
                self.assertEqual(foot,('FL','FR','RL','RR')[i])
                J = d['A'][6+3*i:9+3*i,6:18]
                np.testing.assert_array_equal(np.flatnonzero(np.any(abs(J)>1e-10,axis=0)),
                                              np.arange(3*i,3*i+3))
            np.testing.assert_array_equal(case['limits_Nm'],[23.7,23.7,45.43]*4)
            self.assertGreater(q['outer_square']['peak_cone_ratio'],1.)
            self.assertEqual(len(q['outer_square']['friction_faces']),3)
            if len(case['feet'])==3:
                self.assertAlmostEqual(q['outer_square']['peak_cone_ratio'],math.sqrt(2),places=10)
            for key, v in q.items():
                self.assertTrue(v['friction_faces'])
                if key!='outer_square':
                    self.assertGreaterEqual(v['min_cone_margin_N'],-1e-8)
                self.assertLessEqual(max(v['witness']['residuals'].values()),1e-8)
                self.assertLessEqual(abs(v['witness']['gap']),1e-7)
                if v['simultaneous']:
                    self.assertEqual(v['torque_bounds'],['RL_thigh'])
                    self.assertAlmostEqual(v['torque_Nm'][7],23.7,places=7)
                if key=='inner_16':
                    self.assertEqual(v['simultaneous'],name!='nominal_0123_push')
                if key=='inner_4':
                    self.assertEqual(v['simultaneous'],name=='tall_012_push')

    def test_independent_second_order_cones(self):
        for name,(d,_) in self.cases.items():
            exact = self.results['cases'][name]['variants']['circle']
            sol = conic_check(d)
            self.assertIn(str(sol.status),('Solved','AlmostSolved'))
            gap = abs(sol.obj_val-exact['witness']['f'])
            force = c.norm(np.asarray(sol.x)[18:]-np.asarray(exact['witness']['x'])[18:])
            self.assertLess(gap,1e-6)
            self.assertLess(force,1e-3)
            self.assertLess(sol.r_prim,1e-8)
            self.assertLess(sol.r_dual,1e-8)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stress-data',type=Path,required=True)
    ContactTests.source = parser.parse_args().stress_data
    unittest.main(argv=['contact'],verbosity=2)
