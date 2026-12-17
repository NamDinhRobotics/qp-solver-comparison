"""Evidence, equivalence, reference and cohort checks for the corrected runs."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import types
import unittest

import numpy as np
import repro_measurement as rm
import reviewer as check


class Review(unittest.TestCase):
    def test_changing_roster_cannot_imply_a_within_solver_crossover(self):
        def ok(t, passes=True):
            return dict(status='ok', median_ms=t, passes=passes)
        rows={}
        for n in [10,20]:
            rows[f'srbd_mpc_sparse_N{n}']={'a':ok(2), 'b':dict(status='error')}
            rows[f'srbd_mpc_condensed_N{n}']={'a':ok(4), 'b':ok(n/8,False)}
        result=check.ratios(rows,[10,20])
        self.assertLess(result['10']['available']['ratio'],1.)
        self.assertGreater(result['20']['available']['ratio'],1.)
        for case in result.values():
            self.assertEqual(case['common']['ratio'],2)
            self.assertEqual(case['available_screen']['ratio'],2)
            self.assertEqual(case['within'],{'a':2})

    def test_no_shared_success_has_no_ratio(self):
        a={'status':'ok','median_ms':2,'passes':True}
        rows={'srbd_mpc_sparse_N2':{'a':a},'srbd_mpc_condensed_N2':{'b':a}}
        results=check.ratios(rows,[2])['2']
        self.assertIsNone(results['fixed_screen']['ratio'])
        self.assertIsNone(results['common']['ratio'])

    def test_reference_reconstructs_cost_after_condensing(self):
        for n in (2,10):
            d,s,r=check.model_reference(n)
            self.assertLess(max(r['kkt_residuals'].values()),1e-9)
            self.assertLess(abs(r['mapping_error']),1e-8)
            u=np.tile([0,0,29.43],4*n)
            self.assertAlmostEqual(float(max(d['G']@u-d['h'])),-17.658,places=10)

    def test_corrupted_prospective_data_stop_review(self):
        with TemporaryDirectory() as path:
            root=Path(path)
            (root/'run_manifest.json').write_text(json.dumps(dict(
                state='complete', profile='full',kind='prospective_measurement',
                stages=dict(python=dict(state='ok',sha256=hashlib.sha256(b'{}').hexdigest())))))
            (root/'results.json').write_text('{"tampered": true}')
            with self.assertRaisesRegex(ValueError,'SHA256'):
                check.load_verified(root)

    def test_saves_distinct_primal_snapshots(self):
        p=types.SimpleNamespace(P=np.eye(1),q=np.array([0.]),G=None,h=None,A=None,b=None)
        x=np.array([0.])
        def solved(prob):
            x[0]+=1
            return types.SimpleNamespace(found=True,x=x)
        row,_=rm.measure(p,solved,2,0,record_primal=True)
        self.assertEqual([r['x'] for r in row['attempts']],[[1.],[2.]])
        check.verify_row(row,2)
        row['median_ms']+=1
        with self.assertRaisesRegex(ValueError,'median_ms'):
            check.verify_row(row,2)

    def test_historical_wbc_acceleration_labels(self):
        import wbc_urdf
        d=dict(meta=dict(nv=6,n_contacts=1,weight_N=10.),
               A=np.zeros((1,9)),b=np.zeros(1),G=np.zeros((1,9)),h=np.ones(1))
        out=wbc_urdf.diagnose(d,np.arange(9,dtype=float))
        self.assertEqual(out['base_lin_acc'],[0.,1.,2.])
        self.assertEqual(out['base_ang_acc'],[3.,4.,5.])
        self.assertEqual(out['max_ineq_violation'],0.)
        self.assertEqual(out['max_signed_Gx_minus_h'],-1.)
