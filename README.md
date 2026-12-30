# LoopClose: a 2D pose-graph SLAM back end in C++

A robot that drives around builds up error in where it thinks it is. When it recognises a place it
has seen before (a loop closure), that error can be pulled out of the whole path at once. This repo
is the part that does that: it takes the poses and the measurements between them, and finds the
poses that fit all measurements best.

Written from scratch in C++17 with Eigen, and checked against GTSAM, the standard library for this.

## What is in it

- `src/posegraph.cpp`: Gauss-Newton and Levenberg-Marquardt on SE(2), analytic Jacobians, the
  normal equations built as a sparse matrix and solved with a sparse Cholesky factorisation
  (Eigen `SimplicialLDLT`; the fill-reducing ordering is computed once and reused).
- Robust kernels (Huber and DCS) for false loop closures.
- `tests/test_posegraph.cpp`: Jacobians against numeric derivatives at 200 random points,
  convergence to the truth on a noise-free graph, the fixed pose stays fixed, kernel weights, and a
  false loop closure that the robust kernel must survive.
- `scripts/bench.py`: the benchmark. Both solvers get the same problem, read by GTSAM's own
  parser, and **both answers are scored by GTSAM's cost function**, so the comparison does not
  depend on this code being right.

## Results (`out/report.json`, 2 CPU cores, GTSAM 4.3.0)

**city10000** (10,000 poses, 64,311 constraints, sample data shipped with GTSAM):

| Solver | Final cost (chi2) | Iterations | Time |
|---|---|---|---|
| Start | 55,206,296 | | |
| This repo, Gauss-Newton | 289.73476 | 12 | 0.92 s |
| GTSAM, Gauss-Newton | 289.73476 | 9 | 1.23 s |
| GTSAM, Levenberg-Marquardt | 289.73476 | 8 | 1.19 s |
| This repo, Levenberg-Marquardt | 289.73477 | 89 | 7.05 s |

Same cost as GTSAM to 8 digits, and the two sets of poses differ by 1.3 cm RMS.

**False loop closures** on city10000: random wrong "I have been here before" constraints are added.
Error is the position RMS against the solution of the clean graph.

| False loop closures | Plain least squares | DCS robust kernel |
|---|---|---|
| 0 | 0.00 m | 0.00 m |
| 20 | 46.8 m | 0.03 m |
| 50 | 48.3 m | 0.02 m |
| 100 | 50.0 m | 0.03 m |
| 200 | 50.9 m | 18.6 m (fails) |

## Where it falls short

- **Levenberg-Marquardt is slow here**: 89 iterations and 7 s on city10000 against GTSAM's 8
  iterations. The damping schedule is the simple one (times or divided by 10).
- **w20000** (20,061 poses, 26,831 constraints, poor starting guess): no solver finished. GTSAM's
  Levenberg-Marquardt reached cost 1,155 in its 100 iterations (30 s); this repo reached 2,655 in
  200 iterations (11 s). GTSAM's Gauss-Newton diverged, and so did this repo's (5,603). A better
  starting guess is the missing piece.
- **DCS breaks at 200 false loop closures** (0.3% of constraints). The Huber kernel did not help at
  all from this starting guess (it even moved the clean graph's answer by 9.8 m), so it is in the
  code but not recommended.
- 2D only. No front end: the constraints come from a file, nothing here detects loop closures.
- The timing compares a single-threaded binary with GTSAM called from Python on the same machine,
  best of 3 runs each. It is one machine and one dataset.
- The ground-truth file that ships next to city10000 does not match this graph (GTSAM's own
  optimum is 68 m from it), so no error against ground truth is reported.

## Run it

```
pip install gtsam numpy pytest
./run.sh
```
