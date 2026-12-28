# Delayed and dropped commands in a closed SRBD loop

This sensitivity study asks how command availability affects a particular receding-horizon feedback law. It imposes delivery schedules on the same simulated plant. Each policy observes its own state after applying its own commands. Disturbances, initialization, controller weights and horizon are common. The experiment uses no solver timing samples and cannot estimate the probability that any solver will miss a deadline.

## Reproduce and audit

Run from the repository root in the Python 3.12 environment in [REPRODUCIBILITY.md](../../REPRODUCIBILITY.md). The collector needs NumPy and SciPy. The independent sparse regression test also needs Clarabel. No additional robot model or GPU is required.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
python -B -m unittest revision.closed_loop.test_closed_loop -v
work=$(mktemp -d)
python -B -m revision.closed_loop --out "$work/feedback"
python -B -m revision.closed_loop --verify "$work/feedback"
python -B -m revision.closed_loop.periodic --input "$work/feedback" --out "$work/periodic.json"
python -B -m revision.closed_loop.periodic --input "$work/feedback" --verify "$work/periodic.json"
~~~

The output directory must be new. The collector writes the following files, reads them back and rechecks the runs. Keep this directory to use the verification command separately.

- **replays.npz** holds the common force sequence and six arrays per episode. For instance, `burst_07_state` includes the initial state, `burst_07_start` contains each planning state and `burst_07_command` gives the actual input. The remaining suffixes are `plan`, `multiplier` and `planned_losses`. Plans include discarded candidates. Loss masks span the intended 120 transitions.
- **episodes.csv** reports one row per policy and phase, including completion, marker crossing, observed metrics and metrics over a common prefix.
- **summary.json** groups the episode data, gives matched differences between two burst policies, reports residual maxima and records the local feedback calculation.
- **manifest.json** records versions and SHA-256 digests. The verifier expects the same simulation and generator sources. It reads arrays with pickle disabled, checks the full key set, recalculates the summary and verifies each CSV entry.

## Plant and controller

The plant follows [problems.py](../../problems.py) with four fixed contact arms, zero nominal yaw, a 12 kg body and inertia diagonal $(0.07,0.26,0.24)$ kg m². The feet are at $(\pm0.19,\pm0.11,-0.30)$ m relative to the centre of mass. The state $x=(\theta,p,\omega,v,g)$ contains three small angles, position, angular velocity, linear velocity and $g=-9.81$ m/s². Each input $u$ stacks four three-axis ground reaction forces. A forward Euler step takes $\Delta t=0.03$ s. Let $A,B$ be the nominal transition matrices.

The 3.6 s standing experiment starts at the reference $r$, with $p=(0,0,0.30)$ m and zero angles and velocities. The standing reference replaces the forward motion used in the benchmark instance. Four horizontal pulses act 0.03 m above the centre of mass. Each lasts four steps or 120 ms. The maximum force is $\sqrt{244}$ N, approximately 13.3% of the body weight. These are specified test inputs, without measured disturbance data.

| First step, zero based | Force in N |
| --- | --- |
| 12 | (14, 0, 0) |
| 43 | (0, −15, 0) |
| 76 | (−10, 12, 0) |
| 100 | (11, 9, 0) |

At transition $t$, the actuator applies $a_t$. The external force $f_t$ with arm $b=(0,0,0.03)$ m contributes only to the rate increments in this discretization.

$$
x_{t+1}=A x_t+B a_t+
\Delta t\,(0_3,0_3,I^{-1}(b\times f_t),f_t/m,0).
$$

The controller has full state information but no preview of disturbances. Given planning state $y_t$, it solves the following problem at every tick, including ticks with a discarded command.

$$
\min_{u_0,\ldots,u_{N-1}}\ \tfrac12\sum_{j=0}^{N-1}
\left[(z_{j+1}-r)^\top Q(z_{j+1}-r)+u_j^\top R u_j\right],
\qquad z_0=y_t,\quad z_{j+1}=Az_j+Bu_j,\quad C u_j\le h .
$$

The horizon is $N=10$. Each foot satisfies $|u_x|,|u_y|\le0.6u_z$ and $5\le u_z\le250$ N. We use $Q=\mathrm{diag}(20,20,5,10,10,50,0.5,0.5,0.2,1,1,1,0)+10^{-6}I$ and $R=10^{-5}I$. The positive input weight gives a unique minimizing plan $U_t$. A Cholesky factorization gives the free optimum as an affine function of $y_t$. If any inequality is violated, the controller computes a dual active-set correction. This implementation supplies a common control law across delivery policies.

## Command delivery

The initial fallback is an equal share of body weight at the four feet, with zero horizontal forces. Before the first accepted plan, every fallback block is this hover input. Plan indices start at zero. Unless indicated, $y_t=x_t$.

| Policy | Applied command | Phase set |
| --- | --- | --- |
| immediate | $a_t=U_t[0]$ | one run |
| late | $a_t=U_{t-1}[0]$ with one full tick of delay | one run |
| predict | Same one-tick delay, planning from $y_t=Ax_t+B a_t$ | one run |
| isolated | Hold the last accepted first input on a loss when $t\bmod10=\phi$ | 0 through 9 |
| burst | Hold the last accepted first input when $(t-\phi)\bmod30<3$ | 0 through 29 |
| buffer | Same losses as burst, apply $U_s[t-s]$ from the most recent accepted step $s$ on each loss | 0 through 29 |

For the loss policies, an on-time input is always $U_t[0]$. A discarded plan cannot update the stored fallback. All loss schedules have 12 losses in 120 ticks. A periodic burst may straddle the observation window. The two one-tick delay policies lose no packets. The 73 episodes enumerate phases of deterministic schedules. The phase ranges describe dependence on alignment with the pushes and provide no sampling-based confidence intervals.

## Checks and interpretation

A diagnostic marker stops an episode at its first post-transition state with any absolute angle component above 0.10 rad. The criterion limits extrapolation of the small-angle model. It was chosen for the simulation after exploratory checks and has no interpretation as a fall or safety threshold. The crossing step is one-based. The CSV reports the observed trajectory through that step. The summary compares all policies on the longest common prefix ending strictly before any crossing and separately reports complete 120-step episodes. An absent full result is recorded as null. Pairwise buffer-minus-hold differences use completed matching burst phases.

Position and attitude RMS use the Euclidean norm of the three post-transition errors, in mm and degrees respectively. The peak angle marker uses the largest absolute component in radians. Realized costs sum the same stage expression as the controller using actual $x_{t+1}$ and $a_t$. Tracking and input penalties are retained separately because supporting body weight contributes even at rest. A candidate plan counts as active if any force inequality has slack at most $10^{-6}$ N.

The verifier reconstructs Newton–Euler balance directly from foot geometry and checks each state transition, prediction, command and loss mask. It rebuilds the prediction model from basis vectors. For every plan, including a discarded one, a backward costate recursion checks stationarity in the original stage variables. It also checks primal feasibility of both planned and applied forces, dual nonnegativity and complementarity. The absolute tolerance is $10^{-8}$ in the respective unscaled quantities. The tests additionally use a sparse explicit-state Clarabel solve for every active plan and one interior plan per policy. The tolerance on all force components is $10^{-4}$ N.

For the local calculation, backward dynamic programming independently recovers the unconstrained first-input gain. The verifier solves for a fixed point and checks that the entire nominal plan has strictly positive force slack. The position at this fixed point can differ slightly from the target because the controller penalizes absolute force. For fixed gravity, write $F,L$ for the physical 12-state plant matrices and $K$ for the first-input derivative, including its sign. In deviation coordinates the immediate map is $F+LK$. The stale and predicted maps on the augmented state and pending command are respectively

$$
\begin{bmatrix} F&L\\ K&0\end{bmatrix},
\qquad
\begin{bmatrix} F&L\\ KF&KL\end{bmatrix}.
$$

The second factors as $[I\ \ K^\top]^\top [F\ \ L]$, so its nonzero spectrum equals the immediate map's. This fact refers to the unforced local model. Unknown disturbances still create prediction error. These radii cannot establish behavior of a nonlinear robot, active constraints away from equilibrium or arbitrary switching schedules.

## Periodic loss patterns

The optional last two commands compute and recheck the local effect of each prescribed loss schedule repeated indefinitely with no pushes. The analysis starts on the schedule's periodic orbit, separate from the finite experiment's initial hover fallback. Backward dynamic programming and a forward sweep give the affine map from each planning state to every nominal force block. These maps are cross-checked against the condensed coefficients.

For isolated and burst holds, augment the physical state by the 12 stored force components. For buffering, append 36 components for the next three planned commands. On receipt, apply the first command and replace the stored state. On a loss, reuse the held force or shift the buffer by one block. The empty buffer suffix is zero-padded and is always overwritten before use under these masks. The resulting augmented one-step map is affine on an interior trajectory. Write the ordered product over one period $T$ as $w_{t+T}=M w_t+d$. Solve $(I-M)w_\star=d$ for the periodic state. A shift of mask phase cyclically permutes the matrix factors, leaving the nonzero spectrum unchanged. A buffered plan can have a nonconstant periodic orbit because a finite-horizon plan need not keep applying its first input.

The script checks every phase for orbit closure and strict positive force slack by rerunning the actual constrained controller and the independent plant update. It also compares the phase-zero matrix with central differences in each augmented coordinate. The finite-difference accuracy check allows $10^{-5}$ absolute error in each entry. Both recorded and recomputed differences must meet this threshold since their small round-off errors depend on the BLAS implementation. The JSON records the period radius $\rho(M)$ and the normalized value $\rho(M)^{1/T}$ for cross-period comparison. A value below one describes local asymptotic decay over repeated unforced periods under that exact schedule. It cannot bound transient error or predict response to pushes.

The design omits contact changes, actuator dynamics, estimator errors, finite communication queues, hardware and model identification. It isolates sensitivity to imposed delays and losses. Solver speed, stability guarantees for the robot, admissible delay bounds and hardware safety require separate evidence.
