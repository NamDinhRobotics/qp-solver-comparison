"""In-memory fixtures only. These tests invoke neither solvers nor clocks."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reviewer_warm as review
import warmstart_controlled as warm
import repro_measurement as rm
import seed_study


def _leg(ms, persistent=False, error=0., fail=False):
    def step(i, phase):
        row = dict(index=i, phase=phase, ms=ms, status='ok', solver_declared_success=True,
                   objective=error, first_control_N=[error]*12, rel_ineq_violation=0.,
                   constraint_violation_N=0., iterations=3)
        if fail:
            return dict(index=i,phase=phase,ms=ms,status='not_found',solver_declared_success=False)
        return row
    return dict(attempts=[step(i,'measurement') for i in range(1 if fail else 2)],
                initialization=[step(0,'initialization')] if persistent else [],
                complete=not fail, n_expected=2, n_attempted=1 if fail else 2,
                n_ok=0 if fail else 2, n_failed=int(fail), n_unattempted=int(fail),
                median_ms=None if fail else ms, median_iters=3)


def _native(s):
    return dict(cold=_leg(6.),reset=_leg(2.,True),
                warm=None if s=='PIQP' else _leg(1.,True,1e-3 if s=='OSQP' else 0.)), {}


def _generic(P,G,h,qs,s):
    return dict(cold=_leg(5.),warm=_leg(4.,fail=s=='proxqp'),n_guessed=int(s!='proxqp'))


def _sequence():
    P, G, h, qs = np.eye(12), np.eye(12), np.full(12,250.), [np.zeros(12) for _ in range(2)]
    checks = warm.numerical_reference(P,G,h,qs)
    fingerprint = rm.problem_fingerprint(SimpleNamespace(P=P,G=G,h=h,q=np.stack(qs)))
    p = dict(seed=0,horizon=1,steps=2,sigma=1e-4,median_rel_step=.01,problem_hashes=fingerprint,
             reference_attempts=[dict(step=i,exitflag=1,**r) for i,r in enumerate(checks['steps'])])
    runners = {s:(lambda *args,s=s:_native(s)) for s in review.SOLVERS}
    with patch.dict(warm.RUNNERS,runners,clear=True), patch.object(warm,'legs_generic',_generic):
        results,_ = warm.measure(P,G,h,qs,1,[0.,0.],checks)
    def probe(*args, check_termination, include_cold):
        return dict(reset=_leg(3.,True),warm=_leg(1.,True,1e-3 if check_termination==1 else 0.)), {}
    with patch.object(warm,'legs_osqp',probe):
        intervals = warm.osqp_check_termination_probe(P,G,h,qs,checks=checks)
    return dict(perturbation=p, step=.01, reference_checks=checks, reference_objectives=[0.,0.],
                results=results, osqp_check_termination=intervals)


def _family():
    rows = []
    for a,b in [(1.,2.),(2.,1.),(1.,1.)]:
        row = {s:rm.missing_solver(1) for s in rm.EXPECTED_SOLVERS}
        for name,t in [('daqp',a),('quadprog',b),('piqp',3.)]:
            r = dict(index=0, phase='measurement', ms=t, status='ok', solver_found=True,
                     objective=0., rel_ineq_violation=1e-4 if name=='piqp' else 0.,
                     rel_eq_violation=None,rel_bound_violation=None)
            row[name] = dict(attempts=[r], warmup=[], n_expected=1, n_attempted=1, n_ok=1,
                             n_failed=0, warmup_failed=0, status='ok', median_ms=t, found=True)
        rows.append(row)
    summary = seed_study.summarise_family(rows)
    return dict(per_seed=rows, summary=summary, separated_pairs=seed_study.separated(summary)[1])


def _fixture():
    seq = _sequence()
    main = dict(schema=4,horizon=1,steps=2,reps=1,obj_tol=1e-6,feas_tol=1e-7,sweep=[seq])
    seeds = [0,1,2]
    by_seed = {str(s):copy.deepcopy(seq) for s in seeds}
    for s in seeds:
        by_seed[str(s)]['perturbation']['seed'] = s
    summary = {}
    for s in review.SOLVERS:
        summary[s] = {}
        for k in ('setup_reuse','warm_start'):
            val = seq['results'][s][k]
            summary[s][k] = dict(median=val,min=val,max=val,n_seeds=3 if val else 0,complete=bool(val))
            if not val:
                summary[s][k]['missing_seeds'] = seeds
    seed = dict(schema=4,seeds=seeds,horizon=1,ws_steps=2,ws_sigma=1e-4,repeats=1,warmup=0,
                warmstart=dict(per_seed=by_seed,summary=summary), families={'wbc':_family(),'cond_N1':_family()})
    return main,seed


class WarmReviewer(unittest.TestCase):
    def test_recompute_acceptance_and_rejections(self):
        w,s = _fixture()
        report = review.summarize(w,s)
        json.dumps(report,allow_nan=False)
        row = report['sweep'][0]
        self.assertEqual(row['native']['DAQP']['setup_reuse'],3.)
        self.assertIsNone(row['native']['PIQP']['legs']['warm'])
        self.assertIsNone(row['native']['PIQP']['warm_start'])
        self.assertEqual(row['native']['OSQP']['status'],'quality_mismatch')
        self.assertIsNone(row['native']['OSQP']['warm_start'])
        self.assertEqual(row['initvals']['ProxQP']['status'],'failed')
        self.assertIsNone(row['initvals']['ProxQP']['speedup'])
        self.assertEqual(row['osqp']['25']['warm_start'],3.)
        self.assertIsNone(row['osqp']['1']['warm_start'])
        self.assertEqual(report['counts']['initvals']['n_unattempted'],1)
        self.assertEqual(report['counts']['native']['n_outside_numerical_gate'],2)
        self.assertEqual(report['counts']['native']['n_expected'],22)

    def test_midranks_and_reversals(self):
        fam = review.summarize(*_fixture())['seed']['families']['wbc']
        self.assertEqual(fam['ranks_by_seed']['2']['daqp'],1.5)
        self.assertEqual(fam['rank_reversals'],[dict(pair=['daqp','quadprog'],
                                                     first_faster_seeds=[0],second_faster_seeds=[1])])
        self.assertEqual(fam['common_meeting_primal_target'],['daqp','quadprog'])
        self.assertIn('osqp',fam['excluded'])

    def test_reject_modified_first_step_and_initialization(self):
        for section in ('attempts','initialization'):
            w,s = _fixture()
            leg = w['sweep'][0]['osqp_check_termination']['1']['warm']['repetitions'][0]
            leg[section][0]['first_control_N'][11] = 10.
            with self.assertRaisesRegex(ValueError,'force error'):
                review.summarize(w,s)

    def test_reject_unearned_ratio_or_wrong_eligibility(self):
        w,s = _fixture()
        w['sweep'][0]['results']['OSQP']['warm_start'] = 5.
        with self.assertRaisesRegex(ValueError,'warm_start'):
            review.summarize(w,s)
        w,s = _fixture()
        w['sweep'][0]['osqp_check_termination']['1']['ratio_valid'] = True
        with self.assertRaisesRegex(ValueError,'eligibility'):
            review.summarize(w,s)

    def test_reject_bad_reference_and_seed_count(self):
        w,s = _fixture()
        w['sweep'][0]['reference_checks']['steps'][1]['kkt_residuals']['stationarity_inf'] = 1.
        with self.assertRaisesRegex(ValueError,'KKT'):
            review.summarize(w,s)
        w,s = _fixture()
        s['families']['wbc']['per_seed'][0]['daqp']['n_ok'] = 0
        with self.assertRaisesRegex(ValueError,'seed n_ok'):
            review.summarize(w,s)


if __name__ == '__main__':
    unittest.main()
