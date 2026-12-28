# Fixed command latency near standing

This offline calculation studies one question. How does a **constant**
delay between sampling the state and switching to the new force change
the local closed-loop dynamics? It uses the standing controller with
horizons 10 and 40. It collects no service times.

Run from the repository root in the revision environment. Choose a new
JSON filename in an existing directory.

```sh
python -B -m unittest revision.actuation.test_actuation
python -B -m revision.actuation --out NEW_FILE.json
```

## Assumptions and gain

The state is exact, the contacts and lever arms are fixed and there are
no external pushes. The 12 kg body, inertia, gravity, 30 ms sample period,
tracking weights, force penalty and square limits come from the
[standing study](../closed_loop/README.md). The controller always predicts
with forward Euler and computes its first command from the present state.
There is no delay compensation, loss or hold beyond the specified delay.

For each horizon the program builds the prediction matrices $S_x,S_u$.
With reference stack $r$, full initial state $s$ including gravity,
and repeated stage weights $\bar Q,\bar R$, the free force plan is

$$
U = -(S_u^\top\bar Q S_u+\bar R)^{-1} S_u^\top\bar Q(S_xs-r).
$$

A Cholesky solve computes the affine law. An independent backward
Riccati recursion starts with zero extra terminal cost and adds the
state penalty on each successor, including the last predicted state.
Its first command is checked against the condensed result, including
the constant term. At horizon ten the existing standing recursion
provides a further check. Absorbing constant gravity into the offset
gives $u_k=Kx_k+c$, where $x$ contains only the 12 physical coordinates.
The derivative $K$ includes its sign. Each model must have a stationary
point with equal vertical support, zero velocity and a strictly interior
plan at every stage. The predicted force margins are retained.

## One switch per tick

Write $x=(q,v)$, with six angular and positional coordinates followed
by their rates. In the linearized continuous model,
$\dot q=v$ and $\dot v=D u+a_g$, where $D$ maps the four contact
forces to angular and linear acceleration and $a_g$ is gravity.
For a sample duration $T=0.03$ s and a fixed delay $d\in[0,T]$, the
old input acts on $[0,d)$ and the new one on $[d,T)$. Both plants take
the form

$$
x_{k+1}=F x_k+B_o u_{k-1}+B_n u_k+g,\qquad
F=\begin{bmatrix}I&TI\\0&I\end{bmatrix}.
$$

**Euler** performs one forward step on the time-weighted average force.
Its coordinate update is independent of the timing of the two forces
inside that tick.

$$
B_o=\begin{bmatrix}0\\dD\end{bmatrix},\quad
B_n=\begin{bmatrix}0\\(T-d)D\end{bmatrix},\quad
g=\begin{bmatrix}0\\T a_g\end{bmatrix}.
$$

**ZOH** integrates each constant-force interval exactly for the
linearized model. Earlier acceleration acts on position for longer.

$$
B_o=\begin{bmatrix}d(T-d/2)D\\dD\end{bmatrix},\quad
B_n=\begin{bmatrix}(T-d)^2D/2\\(T-d)D\end{bmatrix},\quad
g=\begin{bmatrix}T^2a_g/2\\T a_g\end{bmatrix}.
$$

The equilibrium is independent of the delay because a constant input
gives the same sum $B_o+B_n$ for all $d$. In deviation coordinates
the augmented state $(\delta x_k,\delta u_{k-1})$ has the 24 by 24 map

$$
M(d)=\begin{bmatrix}F+B_n K&B_o\\K&0\end{bmatrix}.
$$

At zero delay the nonzero eigenvalues equal those of $F+B_n K$.
At a full period the map is the uncompensated one-tick delay with
upper blocks $F,B_o$. Both endpoints are checked for each plant.

## Numerical evidence and scope

The file contains `horizons` keyed by `10` and `40`, each with the first
affine law (last column is $c$), gain checks and `plants.euler` and
`plants.zoh`. At every sampled delay the Euler formula is checked
against the weighted discrete control matrix. The exact formula is
checked by composing two 25 by 25 matrix exponentials for the 13-state
model with gravity and 12 held force entries. The second interval
starts with the state from the first interval and a new force.
Both checks use a plant assembled from independent force and moment
balances. The program compares the full affine maps, operating point
and spectral radii obtained using each method for constructing the gain.
`max_discrepancies` records the worst discrepancies across the grid and
refinement points.

The grid spans 0 to 30 ms inclusive in 0.1 ms increments. Each sampled
sign change of $\rho(M)-1$ is bisected to a bracket no wider than
0.001 ms. The output retains both the original and refined endpoints.
An exactly unit intermediate value yields a point bracket.
`near_unity` also reports samples within $10^{-8}$ of one.
`sign_disagreements` flags any different side of one in the independent
calculation. These floating-point checks cannot rule out tangencies,
multiple crossings between samples or additional stable intervals.

A radius below one concerns local asymptotic decay for the specified
constant delay and strictly interior policy. It does not bound transient
error. Exact integration here concerns only the fixed linear model.
The [measured feedback experiment](../online/README.md) discards late
commands and applies accepted commands for a full simulated tick.
Solver service time omits sensing, scheduling and actuator latency.
Its distribution cannot be substituted into the constant-delay map to
obtain a stability guarantee or a deployable deadline. Variable delays,
misses, saturation, estimator errors and changing contacts require
additional analysis.
