"""Regression tests for observed failures, plus optional real-backend oracles.

No historical result is used as an oracle for a prospective runtime. The
small real QP has an analytic KKT solution. Tests never modify stored JSON.
"""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import repro_measurement as rm
import warmstart_controlled as warm

HAS_QPSOLVERS=importlib.util.find_spec('qpsolvers') is not None


def problem():
    return types.SimpleNamespace(P=np.eye(1),q=np.array([-2.]),G=-np.eye(1),h=np.zeros(1),A=None,b=None,lb=None,ub=None)


def valid_solution(x=2.):
    return types.SimpleNamespace(found=True,x=np.array([x]),extras={})


def leg(objective=-2.,ms=1.,status='ok',n=2):
    attempts=[dict(status=status,ms=ms,objective=objective,rel_ineq_violation=0.,rel_eq_violation=None,iterations=2) for _ in range(n)]
    return dict(complete=status=='ok',attempts=attempts,median_ms=ms,initialization=[],n_expected=n,n_attempted=n)


class MeasurementRegression(unittest.TestCase):
    def test_mutated_reused_solution_retains_each_objective(self):
        shared=valid_solution()
        xs=iter((1.,2.,3.))
        def solve(_):
            shared.x[0]=next(xs)
            return shared
        record,_=rm.measure(problem(),solve,3,0)
        self.assertEqual([a['objective'] for a in record['attempts']],[-1.5,-2.,-1.5])
        self.assertEqual(record['n_ok'],3)

    def test_mutating_backend_is_detected_without_contaminating_next_solver(self):
        p=problem();before=rm.problem_fingerprint(p)
        def mutating(qp):
            qp.q[0]=-3.
            return valid_solution(3.)
        row,_=rm.measure(p,mutating,2,0)
        self.assertFalse(row['input_integrity']['unchanged'])
        self.assertEqual(row['n_ok'],0)
        self.assertFalse(row['found'])
        self.assertEqual(row['attempts'][0]['status'],'invalid_input_mutation')
        self.assertEqual(rm.problem_fingerprint(p),before)
        following,_=rm.measure(p,lambda qp:valid_solution(2.),1,0)
        self.assertEqual(following['attempts'][0]['objective'],-2.)
        self.assertTrue(following['found'])

    def test_bound_violation_cannot_be_hidden(self):
        p=problem();p.lb=np.array([3.]);p.ub=np.array([np.inf])
        value=rm.check(p,valid_solution(2.))
        self.assertAlmostEqual(value['rel_bound_violation'],1./3.)
        self.assertGreater(rm.primal_violation(value),0)

    def test_warmup_failure_blocks_complete_success(self):
        seq=iter([types.SimpleNamespace(found=False,x=None),valid_solution(),valid_solution()])
        row,_=rm.measure(problem(),lambda _:next(seq),2,1)
        self.assertEqual(row['n_ok'],2)
        self.assertEqual(row['warmup_failed'],1)
        self.assertFalse(row['found'])
        self.assertNotIn('median_ms',row)
        self.assertEqual(row['warmup'][0]['phase'],'warmup')

    def test_nonfinite_json_does_not_create_or_replace_target(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'result.json'
            with self.assertRaises(ValueError):rm.write_json_new(path,{'x':float('nan')})
            self.assertFalse(path.exists())
            path.write_bytes(b'original measurements\n')
            with self.assertRaises(FileExistsError):rm.write_json_new(path,{'new':True})
            self.assertEqual(path.read_bytes(),b'original measurements\n')

    def test_atomic_publication_refuses_racing_writer(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'result.json'
            real_link=os.link
            def race(src,dest):
                Path(dest).write_text('other writer')
                return real_link(src,dest)
            with patch.object(rm.os,'link',side_effect=race):
                with self.assertRaises(FileExistsError):rm.write_json_new(path,{'new':True})
            self.assertEqual(path.read_text(),'other writer')
            self.assertEqual(len(list(Path(d).iterdir())),1)

    def test_fingerprint_storage_layout_independent_and_sensitive(self):
        p=problem();a=rm.problem_fingerprint(p)
        p.P=np.asfortranarray(p.P)
        self.assertEqual(rm.problem_fingerprint(p),a)
        p.q=np.array([-2.00001])
        self.assertNotEqual(rm.problem_fingerprint(p)['q'],a['q'])

    def test_common_seed_ranks_use_common_cohort_and_ties(self):
        rows=[{'A':{'found':True,'median_ms':1},'B':{'found':True,'median_ms':1},'C':{'found':True,'median_ms':.5}},
              {'A':{'found':True,'median_ms':1},'B':{'found':True,'median_ms':1},'C':{'found':False}}]
        rank=lambda r: sorted([k for k in r if r[k]['found']],key=lambda k:r[k]['median_ms'])
        got=rm.common_seed_summary(rows,rank)
        self.assertEqual(set(got),{'A','B'})
        self.assertEqual(got['A']['rank_min'],1.5)
        self.assertEqual(got['B']['rank_max'],1.5)

    def test_numerical_reference_needs_two_other_agreeing_solvers(self):
        self.assertIsNone(rm.independent_reference({'self':0.,'other':0.},excluded='self')[0])
        value,used,_=rm.independent_reference({'self':10.,'b':1.,'c':1.,'bad':float('nan')},excluded='self')
        self.assertEqual(value,1.)
        self.assertEqual(set(used),{'b','c'})
        self.assertIsNone(rm.independent_reference({'b':1.,'c':1.1})[0])


class WarmRegression(unittest.TestCase):
    def setUp(self):
        self.P=np.eye(1);self.G=-np.eye(1);self.h=np.zeros(1)
        self.qs=[np.array([-2.]),np.array([-2.])]
        self.ref=[-2.,-2.]

    def test_first_repetition_bad_later_good_does_not_erase_error(self):
        runs=iter([{'cold':leg(),'reset':leg(ms=.5),'warm':leg(objective=-1.,ms=.2)},
                   {'cold':leg(),'reset':leg(ms=.5),'warm':leg(ms=.2)}])
        with patch.dict(warm.RUNNERS,{'DAQP':lambda *args:(next(runs),{})},clear=True),patch.object(warm,'legs_generic',side_effect=RuntimeError('stub generic unavailable')):
            out,_=warm.measure(self.P,self.G,self.h,self.qs,2,self.ref)
        row=out['DAQP']
        self.assertFalse(row['obj_ok'])
        self.assertEqual(row['status'],'quality_mismatch')
        self.assertEqual(row['obj_gap_vs_reference']['warm'],.5)
        for key in ('warm_start','setup_reuse','total'):self.assertIsNone(row[key])
        self.assertEqual(len(row['repetitions']),2)

    def test_failure_in_one_repetition_is_not_dropped(self):
        runs=iter([{'cold':leg(),'reset':leg(status='not_found'),'warm':leg()},
                   {'cold':leg(),'reset':leg(),'warm':leg()}])
        with patch.dict(warm.RUNNERS,{'DAQP':lambda *args:(next(runs),{})},clear=True),patch.object(warm,'legs_generic',side_effect=RuntimeError('stub')):
            out,_=warm.measure(self.P,self.G,self.h,self.qs,2,self.ref)
        row=out['DAQP']
        self.assertFalse(row['complete']);self.assertIsNone(row['warm_start'])
        self.assertEqual(row['repetitions'][0]['legs']['reset']['attempts'][0]['status'],'not_found')

    def test_invalid_initialization_never_reuses_state(self):
        calls=[]
        result=warm._collect(self.P,self.G,self.h,self.qs,lambda q:calls.append(q),lambda r:r,
                             initialization={'status':'not_found'})
        self.assertFalse(result['complete']);self.assertEqual(result['n_unattempted'],2)
        self.assertEqual(calls,[])

    def test_invalid_step_stops_persistent_chain_and_is_retained(self):
        calls=[]
        def solve(q):
            calls.append(q)
            return None,'failed',False,0
        result=warm._collect(self.P,self.G,self.h,self.qs,solve,lambda x:x)
        self.assertEqual(result['n_attempted'],1)
        self.assertEqual(result['n_failed'],1)
        self.assertEqual(result['n_unattempted'],1)
        self.assertEqual(result['attempts'][0]['solver_status'],'failed')

    def test_failed_daqp_trajectory_cannot_generate_next_state(self):
        model=types.SimpleNamespace(setup=lambda *a:(1,0.),solve=lambda:(np.zeros(12),0.,-1,{}))
        fake=types.SimpleNamespace(Model=lambda:model)
        with patch.dict(sys.modules,{'daqp':fake}):
            with self.assertRaisesRegex(ValueError,'reference trajectory'):
                warm.closed_loop_sequence(steps=2,horizon=1)

    def test_failed_daqp_update_cannot_solve_stale_problem(self):
        calls=[]
        class Model:
            def setup(self,*args):return (1,0.)
            def solve(self):
                calls.append('solve')
                return np.array([2.]),-2.,1,{}
            def update(self,*args):return -1
        with patch.dict(sys.modules,{'daqp':types.SimpleNamespace(Model=Model)}):
            result,_=warm.legs_daqp(self.P,self.G,self.h,self.qs)
        self.assertEqual(len(calls),4) # two cold calls and two initialization calls
        for name in ('reset','warm'):
            self.assertFalse(result[name]['complete'])
            self.assertEqual(result[name]['n_attempted'],1)
            self.assertIn('DAQP update',result[name]['attempts'][0]['error'])

    def test_reference_requires_primal_feasibility(self):
        model=types.SimpleNamespace(setup=lambda *a:(1,0.),solve=lambda:(np.array([-1.]),0.,1,{}))
        with patch.dict(sys.modules,{'daqp':types.SimpleNamespace(Model=lambda:model)}):
            with self.assertRaisesRegex(ValueError,'primal violation'):
                warm.reference_objectives(self.P,self.G,self.h,self.qs)


@unittest.skipUnless(HAS_QPSOLVERS,'qpsolvers not installed')
class AdapterRegression(unittest.TestCase):
    def test_run_bench_last_success_does_not_rescue_failed_attempt(self):
        import run_bench
        p=problem();d={k:getattr(p,k) for k in ('P','q','G','h','A','b')}
        seq=iter([types.SimpleNamespace(found=False,x=None),valid_solution()])
        with patch.object(run_bench,'solve_problem',side_effect=lambda *a,**k:next(seq)),patch.object(run_bench.qpsolvers,'available_solvers',['daqp']):
            result=run_bench.bench_instance(d,['daqp'],2,warmup=0)['daqp']
        self.assertEqual(result['n_ok'],1);self.assertFalse(result['found'])
        self.assertNotIn('median_ms',result)

    def test_missing_reference_keeps_raw_measurements_and_null_scores(self):
        import matched_tolerance as matched
        p=problem();d={k:getattr(p,k) for k in ('P','q','G','h','A','b')}
        d['P_dense']=d['P'];d['G_dense']=d['G'];d['A_dense']=None
        out={}
        with patch.object(matched.qpsolvers,'available_solvers',['daqp']),patch.object(matched,'solve_problem',return_value=valid_solution()),contextlib.redirect_stdout(io.StringIO()):
            matched.run(d,True,'tiny',out,repeats=2,warmup=0)
        result=out['tiny']
        self.assertIsNone(result['reference'])
        row=result['rows']['daqp']['matched']
        self.assertEqual(row['n_ok'],2);self.assertIsNone(row['subopt'])
        self.assertFalse(row['reference_available'])

    def test_reference_rejects_infeasible_found_solution(self):
        import matched_tolerance as matched
        from qpsolvers import Problem
        p=Problem(np.eye(1),np.array([-2.]),-np.eye(1),np.zeros(1))
        diagnostics={}
        with patch.object(matched.qpsolvers,'available_solvers',['daqp']),patch.object(matched,'solve_problem',return_value=valid_solution(-1.)):
            reference,_,_=matched.reference(p,diagnostics=diagnostics)
        self.assertIsNone(reference)
        self.assertEqual(diagnostics['daqp']['status'],'infeasible_residual')

    def test_urdf_diagnostic_labels_follow_pinocchio_tangent_order(self):
        import wbc_urdf
        x=np.array([1.,2.,3.,4.,5.,6.,0.,0.,10.])
        d=dict(meta={'nv':6,'n_contacts':1,'weight_N':10.},A=np.zeros((1,9)),b=np.zeros(1),G=np.zeros((1,9)),h=np.ones(1))
        result=wbc_urdf.diagnose(d,x)
        self.assertEqual(result['base_lin_acc'],[1.,2.,3.])
        self.assertEqual(result['base_ang_acc'],[4.,5.,6.])

    @unittest.skipUnless(importlib.util.find_spec('pinocchio') is not None,'Pinocchio not installed')
    def test_pinocchio_free_flyer_tangent_order_with_actual_library(self):
        import pinocchio as pin
        model=pin.Model()
        jid=model.addJoint(0,pin.JointModelFreeFlyer(),pin.SE3.Identity(),'base')
        data=model.createData();q=pin.neutral(model)
        pin.forwardKinematics(model,data,q,np.arange(1.,7.),np.arange(11.,17.))
        np.testing.assert_array_equal(data.a[jid].linear,np.array([11.,12.,13.]))
        np.testing.assert_array_equal(data.a[jid].angular,np.array([14.,15.,16.]))

    def test_all_eleven_backends_against_analytic_kkt_solution(self):
        import qpsolvers
        from qpsolvers import Problem,solve_problem
        missing=set(rm.EXPECTED_SOLVERS)-set(qpsolvers.available_solvers)
        if missing:self.skipTest('all eleven required: missing '+','.join(sorted(missing)))
        P=np.diag([2.,4.]);q=np.array([-2.,-8.]);G=np.array([[-1.,0.],[0.,-1.],[1.,1.]])
        p=Problem(P,q,G,np.array([0.,0.,2.]))
        optimum=np.array([1./3.,5./3.])
        expected=-25./3.
        for solver in rm.EXPECTED_SOLVERS:
            with self.subTest(solver=solver):
                row,_=rm.measure(p,solve_problem,2,1,solver=solver)
                self.assertEqual(row['n_ok'],2)
                self.assertTrue(row['found'])
                # Default methods intentionally have different stopping tests;
                # this catches wrong problems/status while exposing residuals.
                for attempt in row['attempts']:
                    self.assertLess(abs(attempt['objective']-expected),.02)
                    self.assertLess(rm.primal_violation(attempt),.01)


if __name__=='__main__':unittest.main()
