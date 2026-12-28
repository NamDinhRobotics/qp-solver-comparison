"""Unforced small-signal period maps for the three prescribed dropout schedules."""
import argparse
import json
from pathlib import Path

import numpy as np

from .__main__ import check_same, dump_json, sha, verify
from .audit import (C, H, Q, R, independent_model, need, norm, step)
from .model import (ANGLE_LIMIT, DESIRED, HORIZON, MPC, PHASES, schedule)


def policy_blocks(A, B):
    """Affine map from the planning state to all inputs by dynamic programming."""
    S, s = np.zeros_like(Q), np.zeros(13)
    local = []
    for _ in range(HORIZON):
        W, w = Q + S, s - Q @ DESIRED
        gain = np.linalg.solve(R + B.T @ W @ B, -B.T @ np.column_stack((W @ A, w)))
        local.append(gain)
        S = A.T @ W @ (A + B @ gain[:, :13])
        s = A.T @ (w + W @ B @ gain[:, 13])
    # Last column represents the affine offset for constant gravity.
    Y = np.eye(13)
    Y[12, 12] = DESIRED[12]
    blocks = []
    for gain in reversed(local):
        U = gain[:, :13] @ Y
        U[:, -1] += gain[:, 13]
        blocks.append(U)
        Y = A @ Y + B @ U
    return np.vstack(blocks)


def tick_maps(kind, A, B, blocks):
    # Coordinates [12 physical state entries, backup command(s), affine 1].
    memory = 36 if kind == 'buffer' else 12
    on, lost = np.eye(13+memory), np.eye(13+memory)
    on[:12] = 0.
    on[:12, :12] = A[:12, :12] + B[:12] @ blocks[:12, :12]
    on[:12, -1] = A[:12, 12]*DESIRED[12] + B[:12] @ blocks[:12, -1]
    saved = blocks[12:48] if kind == 'buffer' else blocks[:12]
    on[12:-1, 12:-1] = 0.
    on[12:-1, :12], on[12:-1, -1] = saved[:, :12], saved[:, -1]
    lost[:12, :12] = A[:12, :12]
    lost[:12, 12:24] = B[:12]
    lost[:12, -1] = A[:12, 12] * DESIRED[12]
    if kind == 'buffer':
        lost[12:-1, 12:-1] = np.eye(memory, k=12)
    return on, lost


def direct_period(controller, kind, mask, start):
    """Independent nonlinear-policy check, solving every constrained QP."""
    x = np.r_[start[:12], DESIRED[12]]
    saved = start[12:].copy()
    slack = np.inf
    states = []
    for lost in mask:
        plan, _ = controller.solve(x)
        if lost:
            command = saved[:12]
            if kind == 'buffer':
                saved = np.r_[saved[12:], np.zeros(12)]
        else:
            command = plan[0]
            saved = plan[1:4].ravel() if kind == 'buffer' else command
        slack = min(slack, np.min(H - plan @ C.T), np.min(H - C @ command))
        x = step(x, command, np.zeros(3))
        states.append(x)
    need(slack > 1.e-6 and norm(np.array(states)[:, :3]) < ANGLE_LIMIT,
         'orbit or derivative probes left the interior small-angle model')
    return np.r_[x[:12], saved], float(slack), np.array(states)


def inspect(controller, kind, A, B, blocks):
    on, lost = tick_maps(kind, A, B, blocks)
    period = PHASES[kind]
    phases = []
    for phase in range(period):
        mask = schedule(kind, phase)[:period]
        product = np.eye(len(on))
        for loss in mask:
            product = (lost if loss else on) @ product
        M, offset = product[:-1, :-1], product[:-1, -1]
        point = np.linalg.solve(np.eye(len(M))-M, offset)
        end, slack, states = direct_period(controller, kind, mask, point)
        error = norm(end - point)
        need(error < 1.e-8, 'constrained orbit failed closure check')
        if phase == 0:
            # Check all coordinates of the augmented phase-zero Jacobian.
            h = 1.e-5
            slopes = []
            for perturbation in h*np.eye(len(M)):
                plus = direct_period(controller, kind, mask, point+perturbation)[0]
                minus = direct_period(controller, kind, mask, point-perturbation)[0]
                slopes.append((plus-minus)/(2*h))
            discrepancy = norm(np.array(slopes).T-M)
            need(discrepancy <= 1.e-5, 'period derivative check failed')
        rho = float(max(abs(np.linalg.eigvals(M))))
        phases.append(dict(phase=phase, radius=rho, radius_per_step=rho**(1/period),
                           orbit_closure_residual=error, min_slack_N=slack,
                           min_height_m=float(states[:, 5].min()),
                           max_height_m=float(states[:, 5].max())))
    spread = max(p['radius'] for p in phases) - min(p['radius'] for p in phases)
    need(spread < 1.e-9, 'cyclic phase shift changed the spectrum')
    return dict(period=period, augmented_dimension=len(M), phases=phases,
                radius=phases[0]['radius'], radius_per_step=phases[0]['radius_per_step'],
                phase_spread=spread, max_jacobian_error_phase_zero=discrepancy)


def calculate(source):
    verify(source)
    A, B = independent_model()
    controller = MPC()
    blocks = policy_blocks(A, B)
    expected = np.column_stack((controller.K[:, :12],
                                controller.K[:, 12]*DESIRED[12] + controller.c))
    need(norm(expected - blocks) < 1.e-6, 'dynamic programming gain check failed')
    return dict(scope='Unforced local periodic orbits with loss pattern repeated indefinitely',
                script_sha256=sha(Path(__file__)), manifest_sha256=sha(source/'manifest.json'),
                max_block_error=norm(expected-blocks),
                policies={name: inspect(controller, name, A, B, blocks)
                          for name in ['isolated', 'burst', 'buffer']})


def verify_output(old, new):
    # Central differences vary with round-off across BLAS implementations.
    # Both runs must satisfy the same derivative threshold individually.
    for name in new['policies']:
        key = 'max_jacobian_error_phase_zero'
        error = old['policies'][name][key]
        need(0. <= error <= 1.e-5, 'recorded derivative check out of bounds')
        old['policies'][name][key] = new['policies'][name][key]
    check_same(old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='feedback recording directory')
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument('--out', type=Path, help='new JSON file')
    arg.add_argument('--verify', type=Path, help='existing JSON file')
    args = parser.parse_args()
    result = calculate(args.input)
    if args.out:
        dump_json(args.out, result)
    else:
        verify_output(json.loads(args.verify.read_text()), result)
    for name, d in result['policies'].items():
        print(name, 'period', d['period'], 'radius', d['radius'],
              'root', d['radius_per_step'], 'Jacobian error', d['max_jacobian_error_phase_zero'])


if __name__ == '__main__':
    main()
