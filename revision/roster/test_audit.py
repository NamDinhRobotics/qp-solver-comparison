"""Unit tests on generated, untimed MPC problems. No latency samples."""
import unittest
import numpy as np
from . import audit
from .design import PATHS, HORIZONS, FORMS, dense, problem, schedule
from .quality import assess, reference


def tasks(n,seed):
    return [{k:dense(v).copy() for k,v in problem(n,seed,f).items() if v is not None} for f in FORMS]


class JointReference(unittest.TestCase):
    def test_pairing_all_horizons(self):
        for n in HORIZONS:
            c,s = tasks(n,1)
            ref = reference(c,s)
            self.assertEqual(ref['N'],n)
            self.assertLess(max(ref['sparse_residuals'].values()),1.e-8)
            self.assertLess(max(ref['condensed_residuals'].values()),1.e-8)
            for form,x in [('sparse',ref['X']+ref['u']),('condensed',ref['u'])]:
                row = assess(c,s,ref,np.array(x),form)
                self.assertTrue(row['quality'] and row['restored'] and row['first'])
                self.assertEqual(row['force_N'],0.)
            changed = np.array(ref['X']+ref['u'])
            changed[0] += 1.
            invalid = assess(c,s,ref,changed,'sparse')
            self.assertFalse(invalid['quality'])
            self.assertLess(invalid['D'],1.e-13)
            self.assertGreater(invalid['V'],1.e-7)

    def test_detect_nonmatching_coordinates(self):
        c,s = tasks(20,2)
        c['q'][0] += .01
        with self.assertRaisesRegex(ValueError,'elimination'):
            reference(c,s)
        c,s = tasks(10,0)
        s['G'][0,0] += 1.
        with self.assertRaisesRegex(ValueError,'polytopes'):
            reference(c,s)

    def test_exact_status_and_missing_form(self):
        sparse_rejection = dict(solver='quadprog',form='sparse',status=None,error='ProblemError: problem has sparse matrices',
                               unsupported=True,found=False)
        audit.check_result(sparse_rejection)
        with self.assertRaisesRegex(ValueError, 'unsupported path'):
            audit.check_result(dict(sparse_rejection,unsupported=False,error=None))
        osqp = dict(solver='osqp',form='sparse',status='solved',error=None,unsupported=False,found=True)
        audit.check_result(osqp)
        audit.check_result(dict(osqp,status='solved inaccurate',found=False))
        with self.assertRaisesRegex(ValueError,'disagreement'):
            audit.check_result(dict(osqp,status='solved inaccurate'))
        audit.check_result(dict(osqp,solver='proxqp',status='QPSolverOutput.PROXQP_SOLVED'))
        audit.check_result(dict(osqp,solver='cvxopt',status='unknown',found=False))
        audit.check_result(dict(osqp,solver='cvxopt',status='optimal'))
        with self.assertRaisesRegex(ValueError,'disagreement'):
            audit.check_result(dict(osqp,solver='cvxopt',status='not optimal'))

    def test_no_unpaired_ratios(self):
        records = {(n,j,f,s):dict(passes={'quality':False})
                   for n in HORIZONS for j in range(3) for f,s in PATHS}
        for fixed in (False,True):
            d = audit.compare(records,audit.ALL,'quality',fixed)
            self.assertEqual(d['incomplete'],list(HORIZONS))
            self.assertEqual(d['crossings'],[])
            self.assertTrue(all(r['median'] is None for r in d['curve']))

    def test_roster_and_strata(self):
        self.assertEqual([len(set(s)) for s in audit.POOLS.values()],[11,13,14,14,16])
        self.assertEqual(set(audit.ALL)-set(audit.POOLS['without_pair']),{'qpmad','eiquadprog'})
        for seed in range(3):
            attempts = schedule(seed)
            self.assertEqual(len(attempts),3591)
            self.assertEqual(sum(step>=0 for _,step,_,_ in attempts),2565)
            self.assertEqual(sum(step>=0 and form=='sparse' and solver=='quadprog'
                                 for _,step,form,solver in attempts),95)


if __name__=='__main__':
    unittest.main()
