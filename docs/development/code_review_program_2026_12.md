# Code review and performance program, December 2026

A multi-session review of PyTex's major components for accuracy and internal consistency, with
EBSD performance as the first target. Each tranche reviews one area, fixes what it finds with a
test that fails on the previous code, and records measured evidence. A later session resumes from
this page, the [active progress ledger](active_task_progress.md) and git history.

Started 2026-12-27 by Claude (cloud session) on base `18121a1`.

## Tranches and coverage

Weights reflect each area's size and its scientific consequence. "Done" is the share of the
tranche's review checklist completed, not a claim that the area is free of defects.

| Tranche | Area | Weight | Done | Status |
| --- | --- | ---: | ---: | --- |
| T1 | EBSD: maps, segmentation, grain statistics, boundaries, cleanup, CSL, GND, import speed | 20% | 75% | in progress |
| T2 | Core: orientation, symmetry, Euler conventions, misorientation, fundamental regions | 15% | 10% | partial (shared EBSD kernels only) |
| T3 | Orientation relationships, transformation, parent reconstruction (Collins gap) | 20% | 0% | planned |
| T4 | Texture: ODF, kernels, harmonics, pole and inverse pole figures | 15% | 0% | planned |
| T5 | Diffraction and TEM: XRD, SAED, CBED, Kikuchi, stage geometry | 15% | 0% | planned |
| T6 | Adapters, file readers, app services and workbench consistency | 15% | 0% | planned |
| | **Program total** | 100% | **16.5%** | |

Program total is the weighted sum: 0.20 x 75% + 0.15 x 10% = 16.5%.

### T1 checklist

| Item | State |
| --- | --- |
| Benchmark harness for every EBSD step, synthetic and measured | done |
| Import (Euler to quaternion) | optimized, equivalence to 2.2e-16 |
| Small-grain merge | optimized, label-for-label reference test |
| Majority smoothing | optimized, point-by-point reference test |
| Grain medoids with stray members | optimized, exact-sum test against full group search |
| Symmetry-operator conversion per grain | cached |
| CSL classification | angle-bound pruning, unpruned reference test |
| Neighbour misorientation kernel | quaternion path, full-precision raw angles |
| Grain mean / GOS order dependence | bug fixed, failing-before test |
| Boundary segment lengths (8-connectivity, hexagonal) | bug fixed, failing-before tests |
| KAM-based GND length scale at order > 1 | bug fixed, failing-before test |
| GROD, GAM, KAM semantics | reviewed, consistent with documentation |
| Grain shape (perimeter, ellipse, area, ECD) | reviewed, no defect found |
| ANG / CTF / OH5 header semantics | not yet reviewed |
| EBSD plotting overlays, app EBSD services | not yet reviewed |
| Measured-map benchmark (Collins CTF) | not yet run |
| 1,000,000-point scale run | not yet run |

## Results by tranche

### T1, session 1 (2026-12-27)

See the summary report below for timings. Bugs fixed: three accuracy defects (boundary length,
order-dependent grain mean, GND kernel length). Performance: the two dominant costs were
quadratic or per-point Python work and are now linear vectorized passes.

## Next steps

1. Finish T1: vendor header semantics, overlays and app services; a measured-map benchmark; a
   1,000,000-point run.
2. T2: Euler conventions round trips, fundamental-region keys, disorientation axis conventions
   against MTEX tables, `mean_orientation` convergence.
3. T3: the Collins measured-parent gap (Sigma-3 merging, grain-mean voting, threshold).
