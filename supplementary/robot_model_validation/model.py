"""Build the public Go2 model and store all QP inputs and KKT witnesses."""
from pathlib import Path
import os
import numpy as np

import problems
from reference_qp import solve
from wbc_urdf import _feet_frames, _set_posture
from .protocol import (CASES, FEET, FIELDS, GO2_HASH, POSES, SUPPORT, digest,
                       objective, reference_metrics)


def load():
    import pinocchio as pin
    path = Path(os.environ.get('GO2_URDF', Path.home() / '.cache/robot_descriptions'
                               / 'unitree_ros/robots/go2_description/urdf/go2_description.urdf'))
    if not path.is_file():
        raise FileNotFoundError('Set GO2_URDF to the pinned go2_description.urdf (see README)')
    if digest(path) != GO2_HASH:
        raise ValueError('Unexpected Go2 model SHA-256')
    model = pin.buildModelFromUrdf(str(path.resolve()), pin.JointModelFreeFlyer())
    if model.nv != 18 or _feet_frames(model) != [f + '_foot' for f in FEET]:
        raise ValueError('Unexpected model dimensions or foot names')
    return model


def go2(model, pose, code, fixed=False):
    import pinocchio as pin
    if code not in SUPPORT:
        raise ValueError('Unspecified contact set')
    data = model.createData()
    thigh, calf, target = POSES[pose]
    q = _set_posture(model, pin.neutral(model), thigh, calf)
    stance = [int(i) for i in code]
    released = sorted(set(range(4)) - set(stance))
    for j in released:
        # Retract a released foot with a bent knee, keeping the stance fixed.
        for joint, delta in [('thigh', .07), ('calf', -.14)]:
            jid = model.getJointId(FEET[j] + '_' + joint + '_joint')
            q[model.joints[jid].idx_q] += delta
    if np.any(q[7:] < model.lowerPositionLimit[7:]) or np.any(q[7:] > model.upperPositionLimit[7:]):
        raise ValueError('Joint position outside URDF range')
    ids = [model.getFrameId(f + '_foot') for f in FEET]
    pin.framesForwardKinematics(model, data, q)
    q[2] -= min(data.oMf[ids[i]].translation[2] for i in stance)
    v = np.zeros(model.nv)
    pin.computeAllTerms(model, data, q, v)
    M = np.array(data.M, dtype=float)
    M = (M + M.T) * .5
    nle = np.array(pin.nonLinearEffects(model, data, q, v), dtype=float)
    pin.computeJointJacobians(model, data, q)
    pin.updateFramePlacements(model, data)
    pts = np.array([data.oMf[i].translation for i in ids])
    if (len(np.unique(pts.round(9), axis=0)) != 4 or np.abs(pts[stance, 2]).max() > 1e-8
            or np.any(pts[released, 2] < 1e-3)):
        raise ValueError('Coincident frames or invalid ground contact')
    J = np.vstack([pin.getFrameJacobian(model, data, ids[i], pin.LOCAL_WORLD_ALIGNED)[:3]
                   for i in stance])
    nf = J.shape[0]
    nv = model.nv
    if target is None:
        target = np.random.default_rng(0).normal(0., .5, 6)
    desired = np.r_[target, np.zeros(nv-6)]
    W = np.diag(np.r_[np.full(6, 10.), np.ones(nv-6)])
    P = np.diag(np.r_[W.diagonal(), np.full(nf, 1e-4)])
    linear = np.r_[-W @ desired, np.zeros(nf)]
    A = np.block([[M[:6], -J[:, :6].T], [J, np.zeros((nf, nf))]])
    b = np.r_[-nle[:6], np.zeros(nf)]  # v=0 implies Jdot v=0
    Cf, hf = problems._friction_block(.6, 5., 250.)
    friction = np.zeros((2*nf, nv+nf))
    friction[:, nv:] = np.kron(np.eye(len(stance)), Cf)
    T = np.hstack((M[6:], -J[:, 6:].T))
    limits = np.full(nv-6, 33.5) if fixed else model.effortLimit[6:].copy()
    G = np.vstack((friction, T, -T))
    h = np.r_[np.tile(hf, len(stance)), limits - nle[6:], limits + nle[6:]]
    if np.linalg.matrix_rank(J) != nf or np.linalg.matrix_rank(A) != len(b):
        raise ValueError('Rank deficient support')
    meta = dict(model='go2', pose=pose, feet=[FEET[i] for i in stance],
                released=[FEET[i] for i in released], tangent_target=desired.tolist(),
                joint_limit_policy='fixed' if fixed else 'URDF', limits_Nm=limits.tolist(),
                q_model=q.tolist(), all_feet_xyz_m=pts.tolist(), contact_rank=nf,
                contact_condition=float(np.linalg.cond(J)), equality_rank=len(b),
                weight_N=float(sum(i.mass for i in model.inertias) * 9.81))
    return dict(P=P, q=linear, G=G, h=h, A=A, b=b, meta=meta)


def witness(d):
    # Clarabel proposes active rows only. Reconstruct the solution and
    # multipliers independently and verify primal and dual KKT conditions.
    inp = dict(d, **{k+'_dense': d[k] for k in ('P','A','G')})
    hint = solve(inp, inp['q'], with_primal=True)
    x = np.asarray(hint['x'])
    active = np.flatnonzero(np.abs(d['G'] @ x - d['h']) <= 1e-7)
    C = np.vstack((d['A'], d['G'][active]))
    mult = np.linalg.lstsq(C.T, -(d['P'] @ x + d['q']), rcond=None)[0]
    y = mult[:len(d['b'])]
    z = np.zeros(len(d['h']))
    z[active] = mult[len(y):]
    errors = reference_metrics(d, x, y, z)
    if max(errors.values()) > 1e-8:
        raise ValueError(f'Invalid reference {errors}')
    return dict(x=x.tolist(), y=y.tolist(), z=z.tolist(), kkt=errors,
                objective=objective(d,x), active=active.tolist(),
                total_normal_N=float(x[20::3].sum()))


def build():
    s = problems.wbc_id(seed=0)
    out = {'synthetic': {k: s.get(k+'_dense', s[k]) for k in FIELDS}}
    out['synthetic']['meta'] = dict(model='synthetic', seed=0, feet=list(FEET))
    model = load()
    for p in ['nominal', 'crouched']:
        out['fixed_'+p] = go2(model, p, '0123', fixed=True)
    for p in POSES:
        for name, code in zip(CASES[p], SUPPORT):
            if name not in out:
                out[name] = go2(model, p, code)
    for d in out.values():
        d['reference'] = witness(d)
    return out
