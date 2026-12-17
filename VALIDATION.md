# Supplementary validation of the QP solver comparison

**Scope.** These are new measurements on one Intel Linux host after the submitted comparison. The input archive, original tables and figures remain unchanged. The extension adds HPIPM and qpSWIFT for a targeted comparison. It does not benchmark every solver in every study. The historical paper covers 14 solvers. The combined code covers 16 distinct solvers.

[Full numerical tables](supplementary/results/README.md) · [Protocol](supplementary/PROTOCOL.md) · [Reproduction and offline checks](REPRODUCIBILITY.md) · [Indexed results](supplementary/results/index.json)

![Solver choice changes the crossover. The OSQP ratio changes when the stopping tolerance is tightened.](supplementary/results/sensitivity.svg)

The shaded areas and bars show pointwise 95% bootstrap intervals. Panel A gives medians over 15 run-by-seed comparisons. The green curve uses the eight solvers with complete calls in both forms across all horizons. The orange curve adds separately measured generation time to the best available solve time. Panel B uses 60-step sequences, five seeds, three runs, σ = 2×10⁻⁵ and termination checks at every iteration. An open symbol means at least one step missed the external quality screen.

## What the measurements establish

### 1. The crossover depends on the candidate set

For each integer horizon from 8 to 24 the time ratio divides the best condensed median by the best sparse median within a paired block. The estimate crosses one between **13 and 14** with the available Python solvers, consistent with the interpolation in Figure 3. The pointwise intervals include one at N = 12, 13 and 14. In 254 of 255 blocks the condensed winner was quadprog. PIQP won all 255 sparse blocks. Limiting both forms to the complete common roster moves the crossing to **9–10**. Screening for numerical quality gives the same two brackets with a smaller fixed roster. PIQP favors sparse throughout this sweep. DAQP favors condensed throughout. Selecting a solver and a formulation jointly is important for interpreting Figure 7.

With the generator included as a proxy the crossing is **22–23**. This sums two separate medians. It excludes sensor processing and other control work and depends on the generator implementation. The experiment neither times a dedicated online condensing algorithm nor captures the savings from caching a model. See [the sweep and solver-specific curves](supplementary/results/crossover.json).

### 2. Warm-start gains depend on the requested accuracy

Table 8 reported a 6.49× reset-to-warm ratio at a particular small step. At the same noise parameter the median step is 0.1262% for seed 0. It varies from 0.1047% to 0.1431% across seeds. Both arms use the same check interval and tolerance. The measured interval covers the linear-term update and solve. The common quality screen requires normalized constraint violation ≤10⁻⁷ and relative objective distance ≤10⁻⁶ for every step. Stationarity, complementarity, dual sign and first-command errors are separate diagnostics.

| Check interval | Both tolerances | Reset / warm [95%] | Outside screen, reset / warm | Maximum component error, reset / warm (N) |
|---|---|---|---|---|
| 25 | 10⁻³ | 1.000 [0.960, 1.009] | 225 / 51 | 2.072 / 2.111 |
| 1 | 10⁻³ | 5.719 [4.379, 5.822] | 900 / 402 | 5.323 / 9.094 |
| 1 | 10⁻⁷ | 2.173 [1.840, 2.232] | 0 / 0 | 0.00912 / 0.01046 |
| 1 | 10⁻⁹ | 1.731 [1.470, 1.755] | 0 / 0 | 0.00010 / 0.00011 |

Every row has 900 steps per arm. All 144,000 OSQP steps returned solved. Only 40 of the 80 parameter comparisons passed the screen on every step in both arms. A raw timing ratio such as 6.49× is specific to a setting. It does not demonstrate a gain at a shared accuracy target.

The Table 6 extension also excludes the tested solver from the reference consensus and checks the achieved primal residual separately. On sparse N = 40, the matched settings met the 10⁻⁹ primal threshold on 15/75 OSQP, 45/75 ProxQP and 0/75 QPALM calls. All three reported success on 75/75. The unsupported sparse quadprog calls remain visible. [All tolerance settings, counts and diagnostics](supplementary/results/matched.json).

### 3. Python and C++ with one OSQP binary

All 1,800 timed calls passed the numerical and pairing checks. Direct Python fresh / C++ fresh ratios ranged from **1.008 to 1.067** across the five inputs. The persistent ratio ranged from 0.9985 to 1.013. Starting from dense data through qpsolvers gave 1.113 to 1.260 relative to fresh C++. These are differences between call paths with their respective setup and conversion costs. The original 2.2–3.3× comparison also changed implementations from quadprog to eiquadprog. The OSQP control cannot identify the cause of that difference. Ratios from different solvers and machines should not be multiplied. [Paired results](supplementary/results/interface.json).

### 4. Compare qpOASES on the actual changing linear term

The archived hot objective used the original linear term when scoring a perturbed solve. The corrected native harness scores the actual term and alternates which method runs first. Each of 1,200 hot and fresh pairs matched by input index. Relative objective distance to independently solved perturbed optima was at most 2.701×10⁻¹¹. Maximum normalized violation across pairs was below 1.89×10⁻¹⁴.

For N = 40 and seed 0, default and MPC fixed-input cold medians were 4168.57 ms and 19.38 ms, a factor of **215.13** compared with the historical 228.41. With changed inputs the MPC fresh median was 246.63 ms and hot median 23.08 ms, a separate **10.68×** comparison. The hot p99 was 32.53 ms and 5 of 100 calls exceeded 30 ms. A median within budget gives no deadline guarantee. Only the first seed has 100 steps. [Full native records and independent optima](supplementary/results/hotstart.json).

### 5. HPIPM and qpSWIFT change the candidate set

At N = 40 the median cold times, starting from prepared formats, were 2.379 ms for qpSWIFT, 3.220 ms for PIQP and 4.890 ms for HPIPM balance. The paired PIQP / qpSWIFT ratio was 1.353 [1.349, 1.366]. qpSWIFT was fastest in this comparison at all four MPC horizons. Its direct sparse C adapter has a different timer boundary from the original qpsolvers benchmark. The comparison leaves the historical Python ranking intact within that roster.

HPIPM speed_abs reported status 1 on all 225 N = 40 attempts. Raising only its iteration cap to 100 produced 225 eligible calls at each MPC horizon. On WBC only 90 of 225 passed the screen with this increased cap. Both configurations remain in the results. [Configuration and quality checks](supplementary/results/structured.json).

### 6. WBC across postures and support changes

The model study covers 31 unique QPs with four Go2 postures, two to four supporting feet and three control cases. The 15,840 calls immediately after support changes include 10,350 that passed the screen. DAQP, quadprog and PIQP were the fastest three eligible solvers in that order at every support count. DAQP passed 1,440/1,440 calls after switches and had a run-by-posture median of 0.03138 ms [0.03036, 0.03227]. The experiment uses fresh solves on zero-velocity snapshots. It gives no evidence about impact dynamics, gait stability or hardware safety. [Posture and support breakdown](supplementary/results/go2.json).

### 7. Uncertainty and failure accounting

All six recording blocks passed the [load checks](supplementary/results/guards.json). The 493 five-second measurement samples reached 87 °C with zero recorded target throttle increments. The design includes 218,100 measured attempts across the six studies, including failures, excluding warmups. Repeated calls are correlated. The 5,000 resamples preserve pairing by run and seed or posture, use nested rounds for the interface comparison and circular ten-step blocks for the native sequences. Estimates describe these inputs and this host. Three repetitions provide limited information about variation between runs. No other host was measured in this supplement. [Intervals](supplementary/results/statistics.json) · [Source and environment fingerprints](supplementary/results/provenance.json).

The portable evidence archive contains 492 files plus their checksum list. Its SHA-256 is `43a47a2f5aad4a75f0876279ab941126768d421df1e209cbd5f20516e1a5ece6`. The source tree contains the numerical summaries. The 164,073,005-byte raw archive is separate. The supplied launcher can generate an independent campaign.
