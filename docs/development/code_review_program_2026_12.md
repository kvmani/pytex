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
| T1 | EBSD: maps, segmentation, grain statistics, boundaries, cleanup, CSL, GND, import, overlays | 20% | 100% | complete (sessions 1-2) |
| T2 | Core: orientation, symmetry, Euler conventions, misorientation, fundamental regions | 15% | 100% | complete (session 2) |
| T3 | Orientation relationships, transformation, parent reconstruction (Collins gap) | 20% | 100% | complete (session 3) |
| T4 | Texture: ODF, kernels, harmonics, pole and inverse pole figures | 15% | 100% | complete (session 4) |
| T5 | Diffraction and TEM: XRD, SAED, CBED, Kikuchi, stage geometry | 15% | 100% | complete (session 4) |
| T6 | Adapters, file readers, app services and workbench consistency | 15% | 100% | complete (session 4) |
| | **Program total** | 100% | **100%** | |

Program total is the weighted sum: 0.20 x 100% + 0.15 x 100% + 0.20 x 100% + 0.15 x 100% + 0.15 x 100% + 0.15 x 100% = 100%.

### T1 checklist

| Item | State |
| --- | --- |
| Benchmark harness for every EBSD step, synthetic and measured | done |
| Import (Euler to quaternion) | optimized; agreement 2.2e-16 |
| Small-grain merge | optimized; label-for-label reference test |
| Majority smoothing | optimized; point-by-point reference test |
| Grain medoids with stray members | optimized; exact-sum test against the full group search |
| Symmetry-operator conversion per grain | cached |
| CSL classification | angle-bound pruning; unpruned reference test; identical on 2441 measured boundaries |
| Neighbour misorientation kernel | quaternion path; full-precision raw angles |
| Grain mean / GOS order dependence | **bug fixed**; failing-before test |
| Boundary segment lengths (8-connectivity, hexagonal) | **bug fixed**; failing-before tests |
| Boundary overlay geometry (matplotlib, workbench) | **bug fixed**; one shared face construction |
| KAM-based GND length scale at order > 1 | **bug fixed**; failing-before test |
| GROD, GAM, KAM semantics; neighbour shells; labelling | reviewed; consistent with documentation |
| Grain shape (perimeter, ellipse, area, ECD) | reviewed; no defect found |
| ANG / CTF units, sentinels, phase columns | reviewed; no defect found |
| Vendor Euler frame vs map frame | finding moved to T6: kept as vendor frame, documented only in metadata |
| Measured-map benchmark (Collins CTF) | done |
| 1,000,000-point run | done |
| Per-grain mean / GOS and spike replacement at 10^6 points | batched; equivalence tests against the scalar methods |
| Medoid of very large grains | exact sub-quadratic search (trimed); identical index, ties included |
| OH5 reader | reviewed; no defect found; one open question for the owner (below) |

### T2 checklist

| Item | State |
| --- | --- |
| `mean_orientation` start and order dependence | **bug fixed**; failing-before test |
| Disorientation axis convention (grain exchange) | **gap closed**: opt-in `grain_exchange`, default documented |
| `Misorientation.disorientation` speed | batched, 29x, same representative |
| Euler round trips at both poles, all conventions | **bug fixed**; failing-before tests |
| Fundamental-region keys under symmetry | reviewed; 0.2% rounding-boundary splits, documented |
| Maximum disorientation per group (Mackenzie bounds) | checked on 200,000 samples per group; within bounds |
| Symmetry group construction, Laue/proper groups, point-group tables | checked for all 32 groups: orders, closure, Laue classes; sectors tile exactly |
| Representation conversions over 0-180 degrees | **bugs fixed** (Rodrigues-Frank near 180, homochoric near 0, axis); failing-before tests |
| `isclose`/`allclose` relative-tolerance audit (90 sites) | done; two result-changing sites fixed, mean convergence restored to 1e-12 |
| Specimen symmetry in fundamental-region projection | checked: keys invariant under specimen x crystal operators |

### T3 checklist

| Item | State |
| --- | --- |
| Variant model `g_child = g_parent V^T` against measured data | verified on Collins: median misfit 3.3 deg (KS) against AZtecCrystal's parents; transposed form 49 deg |
| Parent reconstruction vote and refinement under child symmetry | **bug fixed**: only `C V_0` was proposed; failing-before tests |
| Boundary-based OR refinement under re-stored children | **bug fixed**: 0.8 deg drift; boundaries canonicalized; failing-before tests |
| Branch invariance of `or_deviation`, `fit_orientation_relationship`, `identify_orientation_relationship` | checked: invariant to 1e-13 |
| Sigma-3 twins sharing variants | diagnosed; neighbour tie-break added (failing-before test); residual is a grain-level resolution limit |
| Vote cost and memory | k-d tree support count: linear memory, identical partitions |
| Intervariant angle sets (KS, NW, Burgers) and variant counts | match Morito 2003, Gey & Humbert 2002; KS numbering deviation already documented |
| Pixel-level parent assignment (Collins twin gap) | tried: naive best-neighbour per pixel is worse (30-36 % vs 37-43 % within 3 deg); a spatially regularized method is a new capability, moved to the roadmap |
| GT and Pitsch definitions | pinned by their parallelisms and the published 2.40 / 5.26 deg distances from KS in `test_transformation.py`; intervariant sets follow |
| Variant selection and transformation-texture prediction | no such surface exists; the workbench's variant-list parser silently accepted reversed ranges (**bug fixed**, failing-before test) |

### T4 checklist

| Item | State |
| --- | --- |
| ODF m.r.d. normalization under crystal symmetry | **bug fixed**: nearest-equivalent kernel read a random texture as the group order (24 for `m-3m`), and callers divided by it; full symmetrized sum, random = 1.00 for 4 groups x 3 kernels; failing-before tests |
| Specimen symmetry in `ODF.evaluate` | **bug fixed**: ignored; now imposed (failing-before test) |
| Gaussian / Abel-Poisson evaluation on query sets | **bug fixed**: crashed (broadcasting); O(N) Chebyshev recurrence, 6e-14 of the old formula |
| Kernel normalization over SO(3) | **bug fixed** for von Mises-Fisher (integral 2e-5 to 0.17); all four integrate to 1 at 3-60 deg, K(hw) = K(0)/2 |
| Pole response of a kernel ODF | **bug fixed**: SO(3) kernel used on the sphere; exact Radon transform for Gaussian and Abel-Poisson (AP peak 56.8 vs true 31.3 before); test against the fibre integral |
| Friedel's law in pole figures | **bug fixed**: folding the angle into [0, 90] deg was 5-15 % off at 50 deg halfwidth; exact h / -h average |
| Ghost correction optimizer | **bug fixed**: default `ftol` stopped at a strictly feasible point (+0.001 m.r.d.); now reaches the minimum-norm boundary |
| Component fitting against a kernel ODF | **bug fixed**: random cubic texture read 16 % spurious components; planted 30 % Copper failed to converge; failing-before test |
| ODF sections (plotting builder) | **bug fixed**: Euclidean Euler distance without symmetry; failing-before test |
| Evaluation cost | exact pruning of symmetry copies; 2,000 x 5,000 `m-3m`: dVP 0.96 s (was 4.65 s without the symmetrized sum), Gaussian 3.6 s (crashed) |
| Harmonic ODF pole-figure forward model | **bug fixed**: kernel-smoothed quadrature sum, 0.43-1.21 m.r.d. for a uniform ODF at the default step; now the closed-form fibre mean (exact to 6e-15 against sampled fibres); flat figures invert to 1 to 1e-9; failing-before tests |
| Preferred-orientation factors from a harmonic ODF | **bug fixed**: divided an m.r.d. density by a kernel's random level, factors 163x too large; failing-before test |
| Pole-figure residual reports | **bug fixed**: ignored the figure's Friedel flag; 0.17 m.r.d. false residual in 222; failing-before test |
| Harmonic symmetry invariance and unitarity of the raw basis | checked: invariant to 1e-15; `U(AB) = U(A)U(B)` to 1e-12 (pinned) |
| Harmonic basis memory | **fixed**: all symmetry copies evaluated at once (about 8 GB at bandlimit 16, `m-3m` x `mmm`; killed in this container); accumulated per block, identical to 4e-16, bandlimit 16 now runs in 2.4 GB |
| Inverse pole figures | checked for all 11 Laue groups: reduced direction equivalent to `g^T y`; sector area `4 pi / 2|G|`; Haar-random orientations fill the sector as folded uniform directions do |
| Component volume fractions | checked: random ODF `times_random` 0.93-1.10 (support noise); planted 30 % Cube reads 0.312 against 0.314. Convention noted: only crystal-symmetry balls are counted, so a component with distinct specimen-symmetry variants (Brass) reports one variant |
| Kearns factors | checked: analytic anchors already pinned (random 1/3, triad sum 1, girdle 1/2, Kearns 1965 table); the kernel shrinkage is a ratio of the SO(3) kernel, unaffected by the vMF normalization fix |

### T5 checklist

| Item | State |
| --- | --- |
| Powder intensities (structure factors, form factors, Lorentz-polarization, multiplicity) | checked: identical to pymatgen's `XRDCalculator` for Si, NaCl, Mg, GaAs, ZnO, BaTiO3, quartz and a triclinic cell |
| Radiation wavelengths | checked: Bearden (1967) K-alpha values |
| Debye-Waller factor | checked: `exp(-B |g|^2/4)` with `|g| = 1/d` in all five places, `exp(-B |g|^2/2)` on intensity in Rietveld; the SAED docstring stated `16 pi^2` and is corrected |
| Families and multiplicities | **bug fixed**: orbits under the rotations only, half the family for the 10 point groups with mirrors and no centre; GaAs `{024}` listed as two families of 12; pole figures, Kikuchi band counts, Kearns and fibre families short the same way. Point-group orbits now; failing-before tests |
| Aberration corrections, Scherrer, Williamson-Hall, extrapolation functions | checked against their derivations (displacement, transparency, refraction, zero shift) |
| Diffraction elastic constants | checked: Reuss equals the closed form for cubic Fe to every digit; Kroner linear in Gamma with `3 S1 + 1/2 S2 = 1/(3K)` and `1/2 S2(1/5) = 1/(2 G_Kroner)` (6.064 per TPa both) |
| Electron wavelength and interaction constant | checked: one implementation; 0.025079 A and 7.2884e-4 /(V A) at 200 kV (Kirkland) |
| Extinction distances | checked: within 1-5 % of Williams and Carter Table 13.1 for Al, Cu, Au, Si at 100 kV (parametrization spread) |
| SAED geometry | checked: zone law, `R = L lambda / d` to 1e-13 mm, interplanar angles and handedness for cubic, hexagonal (four-index) and triclinic zones; the HOLZ-exclusion claim of the default selection corrected |
| Kikuchi geometry | checked: band normals, zone axes, Bragg angles to 1e-16; edges at `n.r = +-sin(theta_B)`, centre lines at 0 |
| Dynamical theory, multislice, HOLZ, stage kinematics, TEM navigation and calibration | checked by reading against the existing invariant tests (two-beam closed form, conservation, Hermiticity, Bloch-multislice convergence, abTEM parity, exact Bragg on HOLZ lines, random-direction round trips); no defect found |
| Powder family enumeration cost | **fixed**: one reflection at a time; vectorized, identical lists for 16 phases x 3 models x 2 windows, 14-18x faster |
| Le Bail refinement cost | **fixed**: every reflection tested every scan point per model evaluation; bisected windows, bit-identical cells, 2.2-2.8x faster |

### T6 checklist

| Item | State |
| --- | --- |
| orix orientation and Miller conversions | checked: default `lab2crystal` export equals orix `from_euler`; Cartesian plane and direction errors <= 3.5e-14 for cubic, hexagonal and triclinic cells |
| orix symmetry export | **bug fixed**: the rotation subgroup was exported (`m-3m` -> `432`, `6mm` -> `6`); 21 of 32 groups changed on a round trip. Full group, matched by operations; every symbol in every setting round-trips |
| Point-group settings (found through the orix probe; core) | **bug fixed**: one fixed setting per group; for every monoclinic CIF, `P-4m2`, `P312`, `P31m`, `P-31m`, `Pm2m`/`P2mm` and every `P-6m2` the stored operators were not symmetries of the structure. Settings from spglib's operations; `-6m2` is the International Tables group |
| EBSD scan readers: symmetry codes | **bug fixed**: EDAX code 20 (b unique) read as c-unique `2/m`; `.ctf` Laue 2 now reads its unique axis from the cell. Laue-agreement check caught the wrong exception |
| EBSD scan readers: Euler frame, phase column | checked and documented: vendor frame, no remapping, as orix; the `.ang` phase column is used only for multiphase files and matched against the declared phase IDs |
| Laue binding of non-centrosymmetric phases | decided and documented: the declared point group's rotations govern reduction (orix, MTEX); a Laue-class phase is the explicit choice for pattern-resolution analysis |
| XRDML units | **bug fixed**: `<counts>` divided by counting time, `<intensities>` not; powder values labelled `counts` after division |
| LaboTex `.ppf`/`.epf` | checked: alpha as tilt from the normal and beta as azimuth, as documented and validated on open data |
| kikuchipy bridge | checked: orientations through the verified orix path; orix point-group names now all resolve to the same PyTex group |
| abTEM bridge | checked analytically (abTEM not installed, 3 runtime tests skip): C10 = PyTex defocus, both phase shifts `pi C10 lambda q^2`; focal-spread factor `sqrt(2)` |
| Workbench services against the library | checked: boundary reports carry angles only, which grain exchange leaves unchanged, so no `grain_exchange` change is needed; the ODF derivation now reproduces the ODF exactly; monoclinic phases take their unique axis from the cell and an inconsistent symmetry is refused |

## Summary report: T6, session 4 (2026-12-28)

**Aim.** Review the adapters (orix, kikuchipy, abTEM, LaboTex, XRDML, scan files) and the
workbench services for convention and unit consistency with the core.

**Done.** T6 is complete (100%); the review program stands at 100%.

| Finding | Size | Resolution |
| --- | --- | --- |
| One fixed point-group setting | every monoclinic CIF, `P-4m2`, `P312`, `P31m`, `P-31m`, `Pm2m`, `P2mm`, `P-6m2`: operators not symmetries of the structure, so reduction, families, sectors and misorientations wrong | `setting_rotation`, setting symbols, `from_point_group_operations`; CIF phases equal spglib's operations for 21 structures, and rhombohedral axes |
| orix bridge exported rotation subgroups | 21 of 32 groups changed on a round trip | full group by operations; 51 symbols x 2 settings round-trip |
| EDAX code 20, `.ctf` Laue 2 | b-unique monoclinic scans got a c-unique two-fold | `12/m1` from code 20; cell angles fix the `.ctf` axis |
| XRDML intensity units | same measurement differed by the counting time between XRDML versions; cps labelled counts | one unit per file, Poisson counts kept where valid |
| Three regressions (T4, T5, maintainer caption) | contract round trip, ODF derivation peak, caption | bisected and fixed; tests unchanged |

**Proof of correctness.** For 21 structures (all monoclinic unique-axis cases, orthorhombic
`m2m`/`2mm`, `-4m2`, `312`, `31m`, `-31m`, `-6m2`, `-62m`, `6mm`, `-43m`) the symmetry operators
equal the operations spglib finds, element by element; 14 of those cases fail on the previous code.
Every point-group symbol in every setting, and in a general orientation, round-trips through orix
with the same operation set. Two XRDML files with the same counts in the 1.x and 2.x elements
read identically (6 cases, all failing before).

**Evidence.** Commits `c5c62a6` and the commit closing T6. Lanes: point groups, symmetry, lattice,
adapters, scan files, EBSD and app (46 app files, 2,104 passed before the two pre-existing failures
were fixed); a 57-file symmetry-consumer lane with integration and parity (1,774 passed); XRDML,
LaboTex, Kearns, texture-analysis, XRD and documentation policy (545 passed). Ruff, mypy and
repository integrity clean. No full suite or CI run.

**Open, outside the review.** A setting no symbol names (rhombohedral axes) survives in a
`SymmetrySpec` but not through a workbench `PhaseSpec`, which stores a symbol. The vendor
Euler-to-map rotation is left to an explicit `FrameTransform`, because the files do not state it.

## Summary report: T5, session 4 (2026-12-28)

**Aim.** Review `pytex.diffraction` and `pytex.tem` for accuracy and consistency against reference
values and independent implementations, and time the hot paths.

**Done.** T5 is complete (100%); the program stands at 85%.

| Finding | Size | Resolution |
| --- | --- | --- |
| Families were rotation orbits, not point-group orbits | 10 of 32 point groups (sphalerite, wurtzite, BaTiO3): half the poles in a `{hkl}` pole figure, powder lines split into two half-multiplicity families, Kikuchi band counts halved | `SymmetrySpec.point_group_operators`; Miller, powder, pole-figure, Kikuchi, Kearns and fibre families use it; equal to `PointGroup` for all 32 groups |
| Powder family enumeration | 0.2-1 s per pattern, repeated in indexing, Le Bail and phase identification | vectorized; Si 0.98 s to 58 ms, quartz 174 to 10 ms |
| Le Bail profile windows | quartz test 193 s | bisected windows, all evaluated at once; 61 s, bit-identical |
| Two docstrings | SAED Debye-Waller written with `16 pi^2`; default selection said to exclude HOLZ | corrected |

**Proof of correctness.** Powder intensities equal pymatgen's for 8 structures spanning all lattice
systems; Reuss and Kroner elastic constants equal their closed forms; extinction distances within
1-5 % of Williams and Carter; SAED and Kikuchi geometry exact to rounding. After the family fix a
`-43m` pole figure equals its Laue class's, `{120}` has 12 planes in `-43m` as in `m-3m` (6 in
`23`), and powder multiplicities match International Tables for `4/m`, `4/mmm`, `4mm`, `m-3`,
`m-3m`, `-43m`.

**Evidence.** Commit closing T5. Lanes: diffraction and TEM (45 files, 1,209 passed, 2 skipped,
264 s against 580 s for the 41-file baseline before the changes) and families (72 files, 2,114
passed); 2 new test files, 42 cases, 37
failing on the previous code (the 5 that pass check centrosymmetric groups the bug never touched).
Ruff, mypy and repository integrity clean. No full suite or CI run.

**Open, outside the review.** Kinematic SAED intensities use the documented atomic-number proxy,
with no fall-off of the electron scattering factor with angle; a tabulated model would be new
capability. The Le Bail stack is still dense (61 s for quartz); a sparse stack would change the
summation order and so the last digits. Whether EBSD orientations of a `-43m` or `6mm` phase
should be reduced by the Laue class's rotations, since a Kikuchi pattern is nearly centrosymmetric,
is a policy question for T6.

## Summary report: T4, session 4 (2026-12-28)

**Aim.** Review `pytex.texture` (kernel and harmonic ODFs, pole and inverse pole figures, ghosts,
components, Kearns factors) for accuracy and consistency, and time the hot paths.

**Done.** T4 is complete (100%); the program stands at 70%.

| Finding | Size | Resolution |
| --- | --- | --- |
| Kernel ODF read a random texture as about the group order | 24 m.r.d. for `m-3m` (Abel-Poisson 14.6, tails lost); callers divided by it | full symmetrized sum over crystal and specimen copies; random reads 1.00 for every group and kernel |
| Specimen symmetry ignored by `ODF.evaluate` | an `mmm` or axial ODF evaluated as triclinic | imposed |
| Gaussian / Abel-Poisson evaluation crashed; vMF unnormalized | every set query; integral 2e-5 to 0.17 | recurrence evaluation; all four kernels integrate to 1 |
| Kernel pole figures used the SO(3) kernel on the sphere | Abel-Poisson peak 56.8 vs true 31.3 | exact Radon transform |
| Friedel's law by angle folding | 5-15 % off at a 50 deg halfwidth | exact h / -h average |
| Harmonic pole figures from a kernel-smoothed quadrature sum | uniform ODF predicted 0.43-1.21 m.r.d. at the defaults | closed-form fibre mean, exact to 6e-15 |
| Ghost correction stopped early | minimum +0.001 m.r.d., larger odd part than needed | `ftol` below the objective scale; on the boundary |
| Component fit, section builder, PO factors, residual reports | 16 % spurious components; Euler-distance sections; PO factors x163 (harmonic); 0.17 m.r.d. false residual | symmetrized design; orientation sections; m.r.d. respected; Friedel flag followed |

**Proof of improvement.** Flat pole figures now invert to a harmonic ODF of 1 to 1e-9 (was
0.885-1.045). A planted 30 % Copper + 70 % random texture fits as 0.300 / 0.697 (did not converge);
a random cubic texture fits as 99.8 % random (84 %). On the synthetic ghost case the correction cuts
the distance to the true ODF by 60 % (48 % before) and leaves the measured figures unchanged to
4e-16 (1e-3 m.r.d. before).

**Performance.** Kernel ODF, 2,000 queries x 5,000 support orientations under `m-3m`: de la Vallee
Poussin 0.96 s (4.65 s for the old nearest-copy code, which was wrong), Gaussian 3.6 s (crashed);
exact pruning of symmetry copies, within 2e-15 of the full sum. Harmonic inversion at bandlimit 8:
10.7 s against 15.4 s; bandlimit 16 runs in 2.4 GB (out of memory before). Ghost-correction tests
6 s against 17 s. The axial workbench analysis costs 11 s against 3.9 s, because it now imposes all
144 specimen operators that the old code ignored.

**Evidence.** Commits `27d051c`, `1fa43a1` and the closing commit. Texture lane 1,145 passed
(texture, harmonics, ghosts, Kearns, app texture, plotting, contracts, XRD, worked examples,
documentation policy); 12 new test functions (49 cases), each failing on the previous code except
the structural unitarity and pruning checks. Ruff, mypy and repository integrity clean. No full suite or CI run.

**Open, outside the review.** Volume fractions count crystal-symmetry balls only (documented); a
convention option for specimen-symmetry variants would be new capability. Harmonic inversion at
bandlimit 16 takes 99 s, dominated by evaluating about 7,000 raw terms on the quadrature.

## Summary report: T3, session 3 (2026-12-28)

**Aim.** Review orientation relationships, variants and parent reconstruction, and explain why
PyTex missed the measured austenite of the Collins et al. field that AZtecCrystal recovers.

**Done.** T3 is complete (100%); the program stands at 55%.

| Finding | Size | Resolution |
| --- | --- | --- |
| Reconstruction used only the stored child branch (`C V_0`) | planted parents with scrambled branches: 25 fragments up to 48 deg off; Collins largest parent 13.0 deg off | every distinct parent `C R_r V_0` proposed and aligned; now exact on planted data, 0.60 deg on Collins |
| OR refinement depended on the stored branches | 0.8 deg on Collins boundaries | boundaries canonicalized under child symmetry; identical across re-branchings |
| Sigma-3 twins merge (6 of 24 KS variants shared) | 25 % of the Collins map assigned to the wrong twin | neighbour tie-break (+1.4 to +9.8 points in 4 of 6 settings); rest needs pixel-level assignment |
| Vote memory after the fix | est. 4 GB at 1,000 grains in one cluster | k-d tree count: 21 MB, 2.8 s; same partitions |

**Measured effect on Collins (pixel agreement with AZtecCrystal on the same grid).** Before:
0-2 % of child pixels within 3 deg of AZtecCrystal's parent. After: about 40 % within 3 deg and
52-62 % within 5 deg, median 3.1-4.1 deg. Orientation-only screen: the largest parent moved from
12.97 to 0.60 deg (nominal KS) and 0.36 deg (refined OR) from a measured austenite grain.

**Evidence.** Commits `24f49a7`, `769cad0` and the closing commit. Lanes: 649 and 243 passed, 0 failed;
10 new tests, all failing on the previous code except the brute-force equivalence test. Ruff and
mypy clean. No full suite or CI run.

## Summary report: T2, session 2 (2026-12-28)

**Aim.** Review the core orientation layer (means, disorientation, Euler conventions,
fundamental regions) for accuracy and consistency.

**Done.** T2 is complete (100%); the program stands at 35%.

| Finding | Size | Resolution |
| --- | --- | --- |
| `mean_orientation` depended on member order | up to 2.7 deg (cubic), 4.0 deg (hexagonal) with 10% strays | order-independent robust start; failing-before tests |
| Euler angles near `Phi = 180` deg | zyz (Matthies) 180 deg wrong; Bunge 2e-5 deg | `atan2` Phi, symmetric threshold, correct zyz pole formula; failing-before tests |
| Disorientation axis outside the conventional sector | about 50% of axes; `m` and `m^-1` disagreed | opt-in `grain_exchange=True`; default's doubled sector documented |
| Fundamental-region keys split at rounding boundaries | about 0.2% of cubic rows | documented; tolerance comparison recommended |
| Rodrigues-Frank near 180 deg; homochoric/cubochoric near 0; `Rotation.axis` | 1e-3 deg; whole rotation below 1e-6 deg; axis below 2e-8 rad | absolute half-turn test, Taylor series, `|v|` axis; all kinds round-trip to 2e-12 deg |
| Mean convergence test effectively 1e-5, not 1e-12 | iteration could stop after a 0.5 deg move | `rtol=0` in both mean routines |

**Performance.** `Misorientation.disorientation` 9.9 s -> 0.34 s on 520 misorientations (29x,
same representative to 2.2e-16). `mean_orientation` costs 30-60% more for its robust start.

**Evidence.** Commits `ba8a7f1`, `682da1b`, `c47c5f1`, `fd95c95`, `c43089d` and the closing documentation commit.
Targeted lanes: 934 + 58, 822 and 803 passed, 0 failed. Ruff and mypy clean. No full suite or
CI run.

## Summary report: T1, session 2 (2026-12-28)

**Aim.** Finish T1: the remaining per-grain Python loops at 10^6 points, the quadratic medoid,
and the OH5 reader.

**Done.** T1 is complete (100%); the program stands at 21.5%.

| Step (1,000,000 points) | Session 1 (s) | Session 2 (s) | Speed-up |
| --- | ---: | ---: | ---: |
| Grain mean orientations | 6.2 | 2.2 | 2.9x |
| GOS | 11.6 | 2.2 | 5.3x |
| Spike removal | 17.0 | 3.4 | 5.0x |
| Whole 17-step workflow | about 117 | 57 | 2.0x |

| Medoid of one grain | full row sums (s) | trimed (s) | same index |
| --- | ---: | ---: | --- |
| 20,000 members, 0.5 degree spread | 0.70 | 0.13 | yes |
| 20,000 members, 5 degree spread | 0.64 | 0.13 | yes |
| 100,000 members | about 17 (extrapolated) | 1.6 | not run in full |
| 1,000,000 members (a single-crystal map) | about 1,750 (extrapolated) | 52 | not run in full |

How: one batched mean iteration per phase reproduces `mean_orientation` for every grain or
spike neighbourhood (same start, branch choice and per-set stopping rule). The medoid of a
certified grain uses the exact trimed search (Newling and Fleuret, AISTATS 2017): triangle
inequality bounds skip rows that cannot be the minimum or tie with it.

**Evidence.** Commit `2d8bcad` (batching) and its successor (medoid). New tests: 16 batched
equivalence cases (pass on the previous code too, so they pin unchanged results), 12 trimed
cases against the full row sums plus an exact mirror-tie case. Targeted lanes: 554 and 518
passed, 0 failed. Ruff and mypy clean (213 files). No full suite or CI run.

**OH5 reader.** Consistent with the measured OIM 8.6 file recorded in the 2026-08-20 ledger
entry. I tried and reverted one change: treating a `-1` phase value as proof of zero-based
numbering in `.ang` files. orix 0.15 writes phase `1` with `-1` for unindexed points, so `-1`
proves nothing, and the existing single-phase policy is deliberate. **Open question for the
owner:** whether OIM 8 writes *multiphase* `.ang` phase columns zero-based. The only measured
evidence is single-phase. If it does, the `.ang` reader would drop phase 1 and relabel phase 2
in those files. Settling it needs one real multiphase OIM 8 `.ang` file.

## Summary report: T1, session 1 (2026-12-27)

**Aim.** Review the EBSD subsystem for accuracy and consistency, fix defects, and remove the
performance bottlenecks that made EBSD work slow on real map sizes.

**Done.** 90% of the T1 checklist. That is 19.5% of the whole program.

**Bugs fixed, each with a test that fails on the previous code.**

| Defect | Size of the error | Fix |
| --- | --- | --- |
| Diagonal (8-connected) contacts counted their centre distance as a boundary face | straight boundary 3.5x too long; length-weighted CSL and boundary fractions biased | corner contacts contribute zero length |
| Hexagonal boundary faces measured as centre spacing | 1.73x too long | Voronoi face length (`dx / sqrt(3)` on a regular grid) |
| Grain mean orientation and GOS depended on point order | up to 2.6 degrees between orderings of the same grain | branch iteration starts at the grain medoid |
| Matplotlib boundary overlay drew centre-to-centre lines | every face drawn across the boundary instead of along it | shared `face_endpoints()` used by both renderers |
| KAM-based GND ignored `kam_order` | density 1.47x high at order 2, 1.98x at order 3 | divides by the kernel's mean offset length |

**Performance.** Seeded synthetic map at 300 x 300 (90,000 points, 1,534 grains, 1% noise),
best of two runs, base `18121a1` against the new code on the same machine. Timings vary by
about 30% between runs, so only ratios well above that are claimed.

| Step | Before (s) | After (s) | Speed-up |
| --- | ---: | ---: | ---: |
| CTF import | 15.35 | 0.113 | 136x |
| Small-grain merge (`min_size=5`) | > 2,640 (not finished in 44 min) | 1.40 | > 1,900x |
| Majority smoothing | 6.69 | 1.24 | 5.4x |
| CSL classification | 1.83 | 0.50 | 3.7x |
| KAM, first shell | 0.48 | 0.15 | 3.2x |
| GROD map | 0.125 | 0.043 | 2.9x |
| Segmentation | 1.69 | 0.70 | 2.4x |
| Grain mean orientations | 1.10 | 0.52 | 2.1x |
| KAM, second shell | 0.87 | 0.44 | 2.0x |
| GOS | 1.57 | 0.89 | 1.8x |
| Spike removal | 1.60 | 0.95 | 1.7x |
| Boundary network, grain graph | 0.19, 0.33 | 0.16, 0.24 | no change beyond noise |

At 100 x 100 the merge went from 44.5 s to 0.40 s and import from 3.1 s to 0.03 s. A
1,000,000-point map (6,666 seeded grains) now runs every step: import 1.7 s, segmentation
7.6 s, merge 16.6 s, smoothing 20.3 s, CSL 7.1 s, and about 2 minutes for the whole workflow.
Before, import alone took about 3 minutes, and the merge could not finish on a 90,000-point map.

On the measured Collins et al. martensite map (16,252 points), import fell from 3.4 s to
0.033 s and CSL from 0.25 s to 0.12 s. KAM, GROD and GAM agree with the base commit to 1e-15,
and all 2,441 boundaries receive the same Sigma and deviation.

**Evidence.** Commits `d97d0c4` and its successor on `main`. 912 targeted tests passed for step
1 and 1,244 for step 2, with 0 failures (6 skips are by design in `test_app_manifest`). Ruff and
mypy are clean on 213 files. The 9 EBSD browser tests pass, run with the pinned
`@playwright/test` against the preinstalled Chromium. No full suite or CI run was made.

**Not done in T1.** OH5 reader review. At 10^6 points, spike removal (17 s) and the per-grain
mean and GOS loops (6 and 12 s) still run in Python per grain and are the next performance
target. The exact medoid is quadratic in grain size, which matters for grains of 10^5 pixels.

## Next steps

The review program is complete. Outside it:

1. Roadmap (new capability): spatially regularized pixel-level parent assignment (graph cut or MRF
   over child pixels) to close the Collins twin gap.
2. A full base-lane run (`python -m pytest`) and the hosted CI gate before the next release; this
   program ran targeted lanes only.
3. Carry a general `setting_rotation` through the workbench `PhaseSpec` (rhombohedral axes), and
   a tabulated electron scattering factor for kinematic SAED intensities.
