# Supplementary experiments for the submitted QP comparison

The base is 7bdd5cc. Historical replay is separate. All new numbers use a new run directory.
No retuning after observing timings. Numerical failures, timeouts and unsupported interfaces
stay visible. Exclude interrupted or contaminated timing blocks, retain their logs and rerun
the block in a new directory. Use single-thread BLAS and pin workers to one allowed physical
performance core. See quiet.py for the host checks, including the sibling.

* G1 covers every integer N from 8 to 24, five seeds, 11 Python backends and both forms.
  Each of three jobs randomizes seed/horizon order and solver/form order. Two warmups, seven
  measured repetitions. Report median cold wrapper time with final solution returned, generator
  cost separately and the sum as a proxy for building from scratch. A solver must succeed in
  every measured call and warmup to enter the speed comparison. Also screen each measured
  call at relative constraint residual 1e-7 and objective distance 1e-6 on common condensed
  controls. Show available winners, a single fixed common panel and individual paired results.
* G2 uses the original 60-step N=10 trajectories with all five sigma values and seeds 0..4.
  OSQP intervals 1,5,10,25 and eps_abs=eps_rel in 1e-3,1e-5,1e-7,1e-9. Compare reset
  vs warm at a fixed interval and tolerance. Retain raw timing ratios even if the quality
  gate fails, but label them ineligible for equal-quality claims. Record KKT conditions
  and first-action errors. Repeat the leave-one-out Table 6 check at N=40 and WBC.
* G3 uses one OSQP shared library across C++, Python and qpsolvers where available.
  Compare paired calls on four condensed horizons and WBC, three runs of 20 rounds.
* G4 repeats the corrected native experiment for all four dense horizons and WBC with
  both qpOASES presets and matched fresh solves for every perturbed vector. Seed 0 uses
  the complete 100-step original perturbation pattern after three warmups. Seeds 1 and 2
  use the first ten measured steps as variation checks. Keep seed 0 tail evidence separate.
* G5 compares structured HPIPM, sparse qpSWIFT and PIQP on identical sparse data and WBC.
  Preserve the original speed_abs setting in addition to a separately labelled 100-iteration cap.
* G6 compares fixed-limit controls and four Go2 posture series with eight support changes
  per sweep. Zero-velocity snapshots. This study makes no claim about impact dynamics.
* G7 resamples the paired data in G1–G6 with 5,000 draws, preserving whole runs and
  problem/trajectory identities where possible. Report percentile 95% intervals and raw
  counts. These are descriptive intervals based on a small realized design. No hardware
  generalization, worst-case guarantees or significance claims from solver ranks.
