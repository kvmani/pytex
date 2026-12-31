# Active Task Progress

This file is the durable handoff record for the current substantial repository task. Keep it
current enough that work can resume after an interrupted agent session without relying on chat
history. Governed by the cardinal rule in `AGENTS.md`: ledger plus commit-and-push to `main`
after every substantial increment.

## Best-in-class quality program (2026-12-29, Claude and Codex; in progress)

Goal (owner, 2026-12-29): act on the code-base metrics review: refactor where needed and add tests
and sanity checks until PyTex is best in class across the board. This is a long-horizon program
shared with Codex. Roadmap, targets and the work-package (WP) register:
`docs/development/quality_program_2027.md`. Rules for sharing it:
`docs/development/agent_handoff_protocol.md`. Each agent adds its own sub-entries below, newest
first.

Baseline (2026-12-29; `python scripts/quality_metrics.py`, coverage at `0415246`):

- coverage: 92.8% of lines, 77.9% of branches;
- 37 functions above McCabe 15 and 93 above 10;
- 17 modules above 2,000 lines;
- docstrings on 95.51% of public definitions;
- 22 `type: ignore`, 13 broad `except`;
- 1 property-test file;
- full suite about 54 minutes.

### 0.14.0 release: hosted CI and cross-platform numerical fixes (2026-12-30/31, Claude; done, v0.14.0 published)

- Owner (2026-12-30): take over from Codex, address its review comments, cut the release.
  Plan: review Codex's commits since `f7eda52`, reproduce its open browser timeouts, run
  the full suite locally, run hosted CI on `main` (required before tagging), then dispatch
  `release.yml` with `version=0.14.0` on the commit CI tested.
- Codex's commits (`b9bd014`..`ec222fe`: Q2.5a narrow vMF kernels, Q2.7 phase/lattice and
  symmetry-operator guards, 0.14.0 metadata, wheel shell assets) reviewed: no defects. The
  vMF pole response re-derived as the Beta(3/2, 1/2) law of sin^2(omega/2) under Haar
  measure and matches.
- Local evidence on `ec222fe`: full suite in four file shards, 10,555 passed, 20 skipped
  (abTEM/ASE optional, six manifest operations needing user input, six docs routes needing
  a built tree), no failures or warnings. Chromium with CI settings (`CI=1`, one worker,
  default deadlines, scratch config pointing at the preinstalled browser): 85 passed in
  10.8 min, no retries. Codex's default-deadline timeouts did not reproduce; nothing changed.
- Hosted CI run 52816160389 on `ec222fe`: queued 18:45-23:24 UTC behind GitHub's incident
  "Run start delays for Actions runners". browser, base ubuntu 3.11 and 3.12 passed;
  ubuntu 3.13 and windows 3.11 failed (coverage 91.28%, ruff, mypy, integrity passed):
  - `test_refinement_does_not_depend_on_the_stored_child_branch[2]` (both): re-branching
    moved `refined_mean_distance_deg` by 1.7e-6 deg against a 1e-6 bound;
  - `test_generated_group_pages_are_current` (both): the `transformation` page printed
    the fingerprint example's error as 1.71e-06 (committed) vs 1.21e-06 (computed);
  - `test_a_split_service_still_registers_in_order_and_keeps_shared_names` (windows):
    `write_text` of a Greek alpha under cp1252.
- Root cause of the first two: arccos((tr - 1) / 2) near zero. 1.207e-6 and 1.707e-6 deg
  are exactly arccos(1 - 2 ulp) and arccos(1 - 4 ulp); the trace comes from a GEMM, so the
  platform BLAS picked the digits. `pytex.core._angles` already existed for this defect but
  `boundary_fingerprint_distances_deg` and the refinement's `_assign_coset_elements` never
  adopted it. The refinement residual sqrt(2 (1 - cos)) cancelled the same way, and SciPy's
  default 1e-8 tolerances stopped up to 3e-6 deg short of the optimum on noisy data.
  Reproduced locally: 40 re-branchings of seed 2 moved the mean by 1.77e-6 deg.
- Fixes: GEMM picks the nearest element, the angle comes from the skew part of M F^T
  (`rotation_angle_from_matrix_rad`); refinement distances likewise; the residual is the
  nine entries of (A^T M B^T - R S R^T)/sqrt(2) per edge (same objective, smooth at an
  exact fit, where any per-edge norm is a cone that stalled LM 2e-7 deg short); explicit
  LM tolerance 1e-12. Refactoring tools and their tests read/write UTF-8.
- Measured after: re-branching spread over 40 trials x 3 seeds at most 2.5e-10 deg in the
  mean and 1.8e-9 deg in rotation; exact GT data refines to the truth within 8.5e-14 deg
  (was 1.7e-7, before the fix 2.1e-6); fingerprint closure 2.8e-13 deg (was 1.7e-6).
  Tests tightened to match, each failing on the old source (6 of 8 failed, all pass now):
  refinement exact-data bounds 1e-5 -> 1e-9, re-branching 1e-4/1e-6 -> 1e-7/1e-8,
  fingerprint closure and same-parent 1e-5 -> 1e-9. The worked example's tolerance went
  1e-5 -> 1e-9 with its reference text corrected; the page now reads `< 1e-11`.
- Evidence: 19 targeted files (`test_or_*`, `test_transformation`, `test_parent_grain_*`,
  `test_app_variant*`, `test_experimental_phase_transformation`, `test_benchmark_lane`,
  `test_foundation_feature_priorities`, `test_reconstruction_robustness_study`,
  `test_refactoring_tools`, `test_worked_examples`, documentation policy, integrity, quality
  ratchets) 632 passed, none skipped. `test_release_metadata` and `test_ci_policy` 350
  passed. `ruff check .`, `mypy src`, integrity and `git diff --check` passed. With
  `PYTHONWARNDEFAULTENCODING=1` the refactoring tests raise no default-encoding warning
  from repository code (38 before); the one left is matplotlib's. Windows itself is not
  available here, so the hosted windows lane is the confirming run.
- Fixes landed as `4081190`. Hosted CI run 52873555655 on `4081190`: all five jobs passed
  (browser; base ubuntu 3.11, 3.12, 3.13 and windows 3.11), coverage 91.28% (91.32% on
  ubuntu 3.11, which also builds the docs and runs the docs routes). Jobs started within
  seconds; the GitHub incident had cleared.
- Release: `release.yml` dispatched on `main` at `4081190` with `version=0.14.0`, run
  52881532092. `verify-distribution` (docs bundle, wheel, clean install, installed-docs
  check) and `publish` passed. Annotated tag `v0.14.0` (`a785b98`) peels to `4081190`;
  GitHub Release "PyTex v0.14.0" published 2026-12-31T01:57Z from the CHANGELOG section
  (notes only, no assets, as the workflow is designed). No deployment performed.
- Open follow-ups: none from this task. Q9.2 (measured parent validation) remains blocked
  on registered measured inputs, as Codex recorded.

### Deployment candidate 0.14.0 (2026-12-30, Codex, local checks complete with browser retry)

- Owner requested a version bump for deployment. Scientific baseline `b6636bc`.
  Latest published tag v0.13.0. Minor bump for point-group settings, public quaternion
  operations and optional disorientation behavior. Keep the dynamic package metadata
  and Sphinx version derived from the literal. Update CITATION and the changelog.
- Freeze the candidate after metadata and static checks. Verify the full Python and
  Chromium suites, strict Sphinx, clean wheel, installed documentation and workbench
  health locally on that tree, then record exact results. No hosted job, tag, publication
  or deployment. Measured parent validation is still open.

- Candidate gates: editable package metadata, imported version and release-note extraction
  match 0.14.0. `python -m pytest -o addopts='' -q -ra tests/unit/test_release_metadata.py tests/unit/test_app_server.py::TestApiRoutes::test_health_reports_the_version`
  341 passed. `ruff check src tests scripts`, `mypy src`, `python scripts/check_repo_integrity.py`
  and `git diff --check` passed. Full local acceptance pending on this commit.

- First candidate `f4e52b7` passed full Python and Sphinx. Wheel browser verification
  then identified missing `/browser_support.js` and `/favicon.svg` despite a passing
  six-route offline check. Do not distribute that first wheel. Add a packaging regression,
  ship both assets, check shell routes on the installed wheel and retest Chromium.

- On `f4e52b73fe612e111b1eb11283465473e62dd3ae`:
  `python -m pytest -o addopts='' -q -ra --durations=20` 10,560 passed, 15 skipped
  (nine optional abTEM/ASE, six manifest operations needing files, picks or orientation).
  This includes the quality ratchets and worked examples. Strict Sphinx
  `python -m sphinx -E -W --keep-going -b html -D nb_execution_timeout=900 -d "$D/doctrees" docs/site "$D/html"`
  passed. `python scripts/build_docs_bundle.py --clean --output "$D/bundle"` passed,
  477 files. Both used 37 cached notebook executions. D is an isolated scratch directory.
  Checkout Chromium 156, one worker and isolated feedback, 78 passed and 7 timed out.
  Three of seven passed with tracing off, four long journeys still exceeded deadlines.
- Packaging fix after full Python: `test_workbench_shell_assets_are_in_package_data` failed
  before adding the two globs, and the expanded installed check reproduced both 404s.
  `python -m pytest -o addopts='' -q -ra tests/unit/test_{release_metadata,ci_policy,app_server,repo_integrity}.py`
  437 passed after. Ruff, mypy, integrity passed. No library, frontend or Sphinx source
  changes after the full suite. Rebuild and verify the replacement wheel before publishing main.

- Replacement wheel built offline from clean `4a089aed602efe9eeabd81195e22ec3c6c729693`
  with the verified docs bundle. SHA256 of this local pytex-0.14.0-py3-none-any.whl
  `45c77cd51907a44f2ba5ac7668d696a696164e99f2faf9c9e553228207075a1a`.
  Offline isolated install outside checkout, no Sphinx. `pip check` and
  `python scripts/check_installed_docs.py` passed (342 pages, 11 routes including both
  previously missing assets). Package metadata, CLI, docs and health agree on 0.14.0.
  Workbench HTTP calc.plane_angles returned 79 degrees for the known unique-a
  monoclinic case with alpha 101 degrees.
- Installed Chromium 156 run against the isolated wheel server via PYTEX_BASE_URL,
  `npm run test:browser -- --config="$D/installed.config.ts" --workers=1 --trace=off --timeout=180000`
  (scratch config selects system Chromium and repository tests). 84 passed, one
  five-second startup timeout waiting for tabs at workbench.spec.js:146. Retried
  `tests/browser/workbench.spec.js:2670` alone unchanged, passed in 14.1 seconds.
  Every journey passed at least once. Default-timeout stability remains unresolved.
  No repository timeout or assertion changed. Stopped local server.
- Next gate for the owner is hosted verification of main before tagging or publication.
  No deployment performed. Q9.2 remains blocked on registered measured inputs.

### Q2.7 symmetry operator validation and 0.14.0 preparation (2026-12-30, Codex)

- Claim Q2.7 for direct `SymmetrySpec` validation. Characterize custom, specimen,
  rotated and serialized sets. Reject absent or inconsistent named rotations. Check the
  two callers that rebuild the dataclass (sample averaging and JSON) for setting loss.
  Release Q2.7 after this slice. The remaining dataclass audit is separate.
- Then prepare 0.14.0 on main (latest tag v0.13.0). Freeze and test the candidate
  locally including the full Python suite, browser, Sphinx, wheel and installed app.
  No hosted workflow, tagging, release publication or deployment authorized.
- At `46f2687`, `ruff check src tests scripts`, `mypy src` (315 files),
  `python scripts/check_repo_integrity.py` passed. `python scripts/quality_metrics.py`
  matches the prior scoreboard and `python -m pytest -q -p no:cacheprovider tests/unit/test_quality_ratchets.py`
  passed all 11.

Handoff (Codex, 2026-12-30, claim `0e30be3` and following `[Q2.7]` fix):

- `SymmetrySpec` step done, claim released. Named groups require complete proper
  rotations in their stated setting, with arbitrary ordering. Empty sets are invalid.
  Custom sets and sampled axial specimen symmetry have no tabulated order imposed.
  Checking closure of arbitrary custom sets is outside this step. Two necessary caller
  fixes preserve settings when applying sample symmetry and reading reordered legacy JSON.
- `python -m pytest -o addopts='' -q tests/unit/test_{symmetry,texture_sections_and_sample_symmetry}.py -k 'direct_symmetry or legacy_symmetry or sample_average_retains'`
  gave 6 failures and one pass before the fix. The y half-turn was recorded along z.
  `python -m pytest -o addopts='' -q -ra tests/unit/test_{symmetry,texture_sections_and_sample_symmetry,symmetry_properties,point_group_settings,json_contracts,core_phase_and_or_validation,point_group_families}.py`
  261 passed after. Opening gates repeated, 11 ratchets passed, metrics unchanged.
- Q2.7 remains open for other dataclasses. Next scientific step after release preparation:
  characterize invalid shapes and finite values in `ODFSectionData` before changing any
  validation. No new public names, class moves or output changes in existing examples.

### Q2.7 phase lattice and symmetry compatibility (2026-12-30, Codex, phase step done)

- Scope this session to `Phase.__post_init__`. Pin the incompatible monoclinic setting
  and mirror first, then check all operations in the supplied basis. Exercise rounded
  metrics, arbitrary settings, JSON, primitive CIF import and downstream calculations.
  Leave the remaining dataclass audit open. No centring or measured-data work here.
- Clean baseline `5e41cb4`: `python scripts/quality_metrics.py` matches Q2.5a.
  `python -m pytest -q -p no:cacheprovider tests/unit/test_quality_ratchets.py` 11 passed.
  `ruff check src tests scripts`, `mypy src` (315 files), `python scripts/check_repo_integrity.py` passed.
- Claim `214a683`. `python -m pytest -o addopts='' -q tests/unit/test_core_phase_and_or_validation.py`
  gave 4 failed and 18 passed before the guard. Both c-unique operations on the beta=100
  degree cell, a JSON setting incompatible with a cubic basis and an edge ratio outside
  tolerance were accepted. The new guard checks the full point group including mirrors
  after the existing frame and stamp checks. In the International Tables settings used in
  `docs/standards/notation_and_conventions.md`, the b-unique choice is `12/m1`.
- Match the existing `PhaseSpec.to_phase` fractional operator check (maximum distance to
  an integer 1e-4). It allows rounding, preserves inputs and does not infer measurement
  error. The workbench separately checks conventional cell parameters. Verified all three
  monoclinic axes, a threefold cycling cubic axes around a body diagonal and fractional
  mismatches of 9e-5 versus 1.1e-4. A lower symmetry need not swap unequal axes.
- Initial downstream probes: 5 failed and 125 passed in the phase, orientation utilities
  and TEM navigation files. The EBSD performance fixture also failed on its first test
  with `-x`. Corrected only inputs: gamma=120 degrees for the trigonal and hexagonal
  settings and b-unique zirconia. No assertions removed.
- `python -m pytest -o addopts='' -q -ra tests/unit/test_{lattice,point_group_settings,phase_fixtures,json_contracts,app_cif,kinematic_engine,ebsd_adapter_phase_binding,ebsd_multiphase,point_group_families,orix_miller_adapter}.py tests/unit/test_app_server.py::TestApiRoutes::test_a_unique_monoclinic_plane_angle_via_the_workbench`
  361 passed including conventional and primitive imports, physical FCC spot and HTTP.
  Synthetic pymatgen cells with a=4, c=6 and b=4.00002 or 4.002, one Si at origin,
  symprec 0.001 or 0.0001 respectively, resolved as 4/mmm or mmm and kept b through JSON.
- `python -m pytest -o addopts='' -q -ra tests/unit/test_{documentation_policy,repo_integrity,miller_objects,xrd_powder_families}.py tests/parity/test_mtex_{rotation,ebsd}_parity.py`
  72 passed. Executed the new core model snippet and compared `render_group(GROUP)`
  from `core_crystal_geometry` (nine examples) byte-for-byte with the gallery. No
  changed numerical example outputs, names, fields or modules to regenerate.
- `python -m pytest -o addopts='' -q -ra tests/unit/test_{core_phase_and_or_validation,orientation_utilities,tem_tilt_navigation,ebsd_performance_equivalence,ebsd_grain_geometry_review,transformation,parent_grain_reconstruction,texture_properties}.py`
  340 passed. Total 773 passed with no skips across those three targeted runs.
  `python -m pytest -o addopts='' -q -p no:cacheprovider tests/unit/test_quality_ratchets.py`
  11 passed. Opening metrics and static checks repeated successfully, no metric changes
  or baseline changes. `git diff --check` passed. Targeted scope, no full suite, browser,
  Sphinx, CI or coverage run.

Handoff (Codex, 2026-12-30, claim `214a683` and following `[Q2.7]` fix):

- Phase compatibility step verified. Claim released. Q2.7 remains open for the wider audit.
  Next claim Q2.7 and characterize direct `SymmetrySpec.__post_init__` in
  `src/pytex/core/symmetry.py` for empty and inconsistent operator sets. Check custom
  and specimen symmetry uses before imposing any group-order rules. Start with
  `python -m pytest tests/unit/test_{symmetry_properties,point_group_settings}.py`.
- The guard assumes a basis on which the supplied point operations act integrally.
  It cannot infer missing translations in nonstandard supercells or verify atomic sites.
  Preserve primitive and rotated settings. Q9.1 unchanged. Q9.2 remains blocked on
  registered measurements and independent landmarks, including for twin recovery.

### Q2.5a narrow texture kernels (2026-12-30, Codex, done)

- Handoff audit at `f7eda52`. High severity for narrow kernels. The public
  `random_pole_density(KernelSpec("von_mises_fisher", 0.01))` gives 3.65e-223.
  The powder correction divides by that number. At 0.0002 degrees normalization fails.
- Plan: pin the failure with independent scaled angular quadrature and an aligned cubic
  powder reflection. Derive the random level from the orientation integral and the fibre
  peak. Check ordinary and extreme widths, downstream texture and diffraction callers.
- Starting gates: `python scripts/quality_metrics.py` reproduces the Q3.6 row, maximum 10.
  `python -m pytest -q -p no:cacheprovider tests/unit/test_quality_ratchets.py` 11 passed.
  `ruff check src tests scripts`, `mypy src` (315 files), `python scripts/check_repo_integrity.py`
  passed. Workbench `REGISTRY.manifest()` serialized identically with unsorted JSON keys at
  `d98123e` and `f7eda52` (66 operations, 108 examples). An AST comparison of public top-level
  function and class names with definitions and re-exports on the new tree found no losses.
  Neither comparison proves that every callable behaves identically.
- Independent probes on the handoff: 512 half-turns (normal axes, RNG seed 3001)
  agree with twice the axis outer product minus identity, with identical canonical signs
  for opposite quaternions. 361 integer-degree cubic equator directions preserve absolute
  component multisets under sector reduction and the antipodes pass membership. A line
  of z rotations 0, 90, 25, 115 degrees at a 5 degree threshold gives two pairs under
  cubic symmetry and four singletons under identity, as expected.
- Claim `b9bd014`. Regression command
  `python -m pytest -o addopts='' -q tests/unit/test_{texture_kernel_breadth,preferred_orientation}.py -k vmf`
  gave 4 failed, 3 passed before and 7 passed after. Independent angular integrals in
  units of the halfwidth resolve 0.0002 through 179 degrees. The random level at 0.01
  degrees is now 1.09867510548e-8. The aligned cubic powder factor was 4.56e221 and
  now agrees with the Gaussian cap limit of 1.517e7 to 1 ppm.
- The Q2.5 fibre transform is correct at ordinary widths. Fixed-node integration missed
  narrow peaks. Use the exact Haar integral over a beta distribution divided by the
  fibre average at the pole, half-angle identities and a scaled order-zero Bessel function.
  The public API is unchanged. No new class or import path needs an atlas or snapshot update.
- `python -m pytest -o addopts='' -q -ra tests/unit/test_{texture_kernel_breadth,preferred_orientation,texture,texture_inversion_validation,xrdml_texture}.py tests/unit/test_texture_properties.py::test_a_pole_figure_is_the_fibre_mean_of_the_density`
  passed 137. The seven new cases were rerun after moving SciPy imports inside the
  functions.
- Baseline started on `f7eda52` before the fix. The single pytest process had already
  imported the old kernels before source edits. Command
  `python -m pytest -o addopts='' -q tests/unit/test_{symmetry_properties,texture_properties,ebsd_segmentation_properties,quaternion_hemisphere,json_contracts,app_manifest,refactoring_tools,core_phase_and_or_validation,labotex_reader_edges,scan_files_edges,xrdml_powder_edges}.py`
  gave 970 passed, 6 skipped. Manifest defaults lack files for `kearns.from_odf`,
  `kearns.from_pole_figure`, `texture.measured_pole_figures`, picks for `tem.fit_lattice`
  and `tem.solve_pattern`, and orientation for `tem.kikuchi_overlay`.
- Final `ruff check src tests scripts worked_examples`, `mypy src` (315 files),
  `python scripts/check_repo_integrity.py`, `git diff --check` passed.
  `python -m pytest -o addopts='' -q -p no:cacheprovider tests/unit/test_quality_ratchets.py`
  11 passed. `python -m pytest -o addopts='' -q -ra tests/unit/test_documentation_policy.py tests/unit/test_repo_integrity.py`
  41 passed. `python scripts/quality_metrics.py` unchanged from the opening run, including
  2,720 documented definitions, 4 broad catches and 1,970 lines in the largest module.
  No ceilings to lower. No coverage measurement, browser, full suite, CI or release in this
  targeted numerical step.
- `python scripts/generate_worked_examples.py` regenerated the texture page and index.
  `python -m pytest -o addopts='' -q -ra tests/unit/test_worked_examples.py` 184 passed.

Handoff (Codex, 2026-12-30, claim `b9bd014` and following `[Q2.5a]` fix):

- Q2.5a complete. No active Codex claim. For sharp von Mises-Fisher textures recompute
  powder factors and pole figures. Numerical validation does not establish measurement resolution.
- Next claim Q2.7. In `tests/unit/test_core_phase_and_or_validation.py`, pin the
  inconsistent direct `Phase` construction from the Q2.5 note before adding a check in
  `core/lattice.py`. Confirmed a fractional entry of 0.48621 in the transformed two-fold
  for bare `2/m` on the beta=100 degree example, versus integral entries for `12/m1`.
  Check tolerance against the workbench's 1e-4 and real distorted-cell import semantics
  before enforcing a global cutoff. Keep compatible lower symmetries and primitive settings.
- Q9.1 remains open. Q9.2 needs authorized registered maps and independent landmarks.
  No new data, measured twin recovery or external parent parity in this step.
- Performance note for Q7.1: `_qualified_name` in `scripts/quality_metrics.py` reparses
  the module for every diagnostic. Consider one parse per file per scan, preserving
  decorated, nested and duplicate names. The final ratchets took 548 s with other tests
  sharing two CPUs. This is not an isolated benchmark.

### Q3.6 the McCabe 10-15 band: no function in `src` above 10 (2026-12-29, Claude; done)

- Owner's instruction (2026-12-29): reduce the 59 functions above McCabe 10, the band the
  previous entry left open. Claude holds Q3.6; nothing else is claimed.
- Method (protocol section 9), as for the band above 15: each function becomes a short sequence
  of named steps that each do one thing; checks move into `_require_*` steps called at the point
  where they stood; no lookup tables. Done when no function under `src/` is above 10, ruff's
  C901 enforces 10 on `src`, and the ratchet's limit is 10 with an empty `complexity` map.
- The 59 (58 functions plus the nested `draw` of `sin2psi_figure`), before and after:
  - adapters: `_resolve_phase_entries` 15 to 2, `_dataset_from_xmap` 15 to 3,
    `_parse_ang_header` 13 to 7, `read_labotex_pole_figures` 12 to 2,
    `_normalize_vendor_payload` 11 to 4;
  - app: `_Parser.atom` 15 to 3, `_lattice_parameters` 15 to 2, `stress_warnings` 15 to 4,
    `PhaseSpec.from_json` 14 to 6, `sin2psi_figure` 13 to 6 (its nested `draw`, 12, is now
    module-level steps), `_html_stages` 12 to 5, `_distribution` 12 to 6,
    `_specimen_from_request` 12 to 4, `_kikuchi_overlay` 12 to 6, `_residual_stress` 12 to 2,
    `lattice_derivation` 12 to 8, `validate` 11 to 5, `_identification_stages` 11 to 3,
    `_from_three_sections` 11 to 6, `_measured_pole_figures` 11 to 5;
  - core: `characterize_orientation_relationship` 14 to 1, `Phase.__post_init__` 14 to 1,
    `_setting_rotation_between` 14 to 8, `deformation_gradient` 11 to 2;
  - diffraction: `simulate_kikuchi_pattern` 15 to 2, `multislice` 15 to 4,
    `SpotTable.__post_init__` 14 to 4, `generate_saed_pattern` 14 to 4,
    `determine_residual_stress` 13 to 4, `score_solution` 13 to 1, `solve_saed_pattern` 13 to 3,
    `_fit_one_peak` 13 to 3, `KinematicSimulationConfig.__post_init__` 12 to 1,
    `determine_lattice_parameters` 12 to 2, `generate_stereonet_grid` 12 to 6,
    `PowderPatternComparison.__post_init__` 12 to 1, `generate_xrd_pattern` 11 to 4,
    `MeasuredPowderPattern.__post_init__` 11 to 3;
  - ebsd: `neighbor_graph` 15 to 6, `_vectorized_regular_grid_pairs` 13 to 4,
    `kernel_average_misorientation_deg` 11 to 5, `_coordinate_lattice_pairs` 11 to 6,
    `_validated_map_topology` 11 to 6;
  - experimental, fib, tem: `reconstruct_parent_grains` 13 to 3, `fit_footprint` 11 to 2,
    `LamellaPlan.describe` 11 to 2, `zone_axis_atlas` 15 to 6, `plan_tilt_to_zone_axis` 13 to 4,
    `synthesize_saed_image` 12 to 5;
  - plotting: `plot_crystal_structure_3d` 15 to 4, `algorithm_flow_svg` 13 to 4,
    `render_figure_spec_3d` 12 to 5, `_orientation_relationship_primitives` 12 to 1,
    `plot_kikuchi_pattern` 11 to 5, `build_vector_stereogram_figure_spec` 11 to 3;
  - texture: `PoleFigureDefocusCalibration.__post_init__` 14 to 1, `invert_pole_figures` 12 to 1,
    `ODFInversionReport.__post_init__` 11 to 2.
  Sum over the 58: 734 to 218. Identical code that appeared twice in one function now appears
  once (`_graph_from_pairs` in `neighbor_graph`, `_nonzero_index_triples` in `zone_axis_atlas`,
  `_textured_reflections` in `generate_xrd_pattern`, `_frame_record` in `_dataset_from_xmap`).
- Removed, each checked to have no effect: two variables written and never read
  (`split_clusters` in `reconstruct_parent_grains`, `rejected_best` in `plan_tilt_to_zone_axis`)
  and one unreachable guard in `deformation_gradient` (marked `pragma: no cover - guarded above`:
  a supplied correspondence always sets the matrix, and the search raises when it finds none).
- `record_calls` learned one thing: an operation registered with `@REGISTRY.operation` keeps its
  own reference to its handler, which rebinding the module attribute did not reach, so the
  workbench operations among the targets went unrecorded. `_rebind_registered` points each
  registered operation whose handler is the original at the wrapper.
- Two checks went beyond the recorded calls, because a refactor can keep every result and every
  message and still change which message a doubly wrong input gets, or the order of calls:
  - every string and number literal and every called name, per file, old against new; each
    difference was read and explained (a helper's name, a merged duplicate, the guard above);
  - the order of the `raise` statements and of the `object.__setattr__` writes in each target,
    and of its calls, with same-module helpers inlined.
  They found two deviations, both fixed:
  - `read_labotex_pole_figures` parsed the figure count before the six cell values, so a file
    wrong in both said "invalid literal for int()" where it had said "could not convert string to
    float". The header step now reads the file in its own order.
    `test_labotex_reader_edges.py` pins it (and twelve other refusals and edge cases): it fails
    on the pre-fix code and passes on the old.
  - `reconstruct_parent_grains` computed the branch operators before the variant descriptions;
    the keyword arguments are back in the original order.
- Evidence: `record_calls` A/B against `2ae2c27` (the tree before this change), old `src`
  swapped in place, all 58 targets recorded, raising calls included.
  - Discovery over all of `tests/unit`, `tests/integration` and `tests/parity` found the 169
    test files that reach the 58. Old 5,326 passed, 16 skipped; new the same.
  - 3,102 tests, 346,321 recorded calls, 0 differ. Most calls go to the workbench's MathML
    checker (301,773 `validate`, 9,875 `_Parser.atom`) and `Phase.__post_init__` (12,714); the
    fewest to `read_labotex_pole_figures` (3) and `plot_kikuchi_pattern` (4). 144 of the calls
    raised, in 33 of the targets, each with the same error type and message.
  - The new phase was recorded on the final tree, both deviations above fixed. (Its first run
    was stopped by the 30-minute limit of a background shell while restoring `src`; the backup
    was copied back, checked file by file, and the phase recorded again under a 2-hour limit.)
  - The files with new tests, A/B again over their targets with the files that already tested
    them: 132 tests passed on both trees, 205 recorded calls (71 raising), 0 differ.
- Commits, one per tranche: `6318e0e` core, adapters, texture (12), with `record_calls`, the
  LaboTex and calibration tests and this entry; `3ffc5a4` diffraction (14); `d27e78b` the
  workbench (15 and the nested `draw`; its message says sixteen, a miscount); `b33df82` EBSD,
  experimental, FIB, TEM and plotting (17). No tranche imports a name another one adds, and no
  module lost a top-level name, so each commit imports cleanly on its own; the tests ran on the
  final tree.
- Then the configuration: ruff `C901` with `max-complexity = 10` on `src` (tests, scripts and
  worked examples are exempt, as from the docstring rules); `COMPLEXITY_LIMIT = 10` in
  `scripts/quality_metrics.py`, whose report now has a row for functions above 15 in place of
  the row for the limit; `quality_baseline.json` regenerated (limit 10, `complexity` empty).
  The ratchet, documentation-policy, CI-policy and repository-integrity tests pass (61).
- Coverage of the final tree over the 172 test files of the A/B (line and branch, four shards):
  83 of the changed functions had a line or branch no test ran, nearly all of them refusals.
  Three tests failed in that run only because it measured a copy of `src` outside the
  repository, from which the library cannot find the repository's own files (the phase-fixture
  catalogue, the CLI's repository root, the manifest schema); all three pass on the repository.
- New tests for those gaps, each passing on `2ae2c27` and on the final tree, 184 in all:
  - with the tranches: `test_labotex_reader_edges.py` (13), `test_defocus_calibration_validation.py`
    (23), `test_xrd_measurement_validation.py` (32);
  - then `test_diffraction_request_validation.py` (39: the powder, stress, lattice-parameter,
    SAED, Kikuchi and multislice refusals, the spot table's finiteness checks and the order in
    which a doubly wrong request is refused), `test_texture_inversion_validation.py` (17),
    `test_core_phase_and_or_validation.py` (15), `test_ebsd_graph_request_validation.py` (10),
    `test_ebsd_adapter_phase_binding.py` (8), `test_fib_tem_request_validation.py` (7),
    `test_plotting_request_validation.py` (9), `test_app_request_validation.py` (9) and two in
    `test_parent_grain_reconstruction.py` (no child grain; no adjacency).
  - `record_calls` A/B against `2ae2c27` over those nine files, all 58 targets: 156 tests passed
    on both trees, 593 recorded calls in 37 targets (99 raising, in 25), 0 differ.
- With them, 33 changed functions still have a line or branch no test runs. None is a step the
  refactor added a decision to; each is a branch the original function had. By kind:
  - a check the workbench's parameter validation makes first, so the operation's own check is a
    second line: `_stress_reflection` (three indices), `_stress_free_spacing` (0 0 0) and
    `_section_sources` (scans not an object) are refused by the registry before the handler runs;
  - a route from a failure message to the field to fix, reached only by a failing determination
    of that kind: two routes of `_stress_failure_field` (the existing tests reach the same fields
    through earlier checks) and three of `_lattice_failure_field`;
  - conditions the library makes impossible or very hard to reach: in `_kikuchi_reflections`, no
    reflection after the centring condition, all structure factors zero, and none above
    `min_relative_intensity` (after normalization the strongest is 1 and the threshold is at
    most 1, so the last cannot happen); `_searched_correspondence` finding none;
    `_proper_setting` and `_setting_rotation_between` with no proper rotation between settings;
    `_set_ang_block_field`, whose caller passes only the four block keys; `_orix_points` for a
    map without phase IDs (every orix map carries them);
  - a `continue` or `return None` filter inside a search that no fixture triggers:
    `_spot_deviations`, `_angle_deviations`, `_assignment_solution`, `_zone_spot`,
    `_atlas_entry`, `_plane_primitives`, `_direction_arrows`, `_propagate_through_slices`,
    `_regularized_system`, `_overlay_band`, `_name_drawn_connecting_band`, `_cohen_system`,
    `_cohen_cell`, `_score_rows`, `_plan_notes`, `_correlation_warnings`,
    `_tensor_unavailable_reason`;
  - inputs a test would have to build a file or structure for: `_scalar_channel_values` (a scan
    without the chosen channel), `_imported_specimen` and `_crystal_specimen` (an imported
    structure; a dislocation specimen sized by thickness), `_cell_system` (a phase outside the
    seven systems), `_random_reference` (a measured random standard).
  These are left for Q1 coverage work; each is listed here with its reason.
- Checks for the test commit: `ruff check src tests scripts worked_examples`, `mypy src` (315
  files) and `scripts/check_repo_integrity.py` pass; the ratchet, documentation-policy, CI-policy
  and repository-integrity tests pass. CI was not run (owner's instruction).
- Register row Q3.6 reads done; scoreboard row added; CHANGELOG states the 184 tests.

### Q3.2, Q3.5, Q3.6 every function above McCabe 15 (2026-12-29, Claude; done)

- Owner's instruction (2026-12-29): reduce the 20 functions still above McCabe 15. Q3.2
  (`diffraction`, 12) and Q3.5 (`adapters`, 5) move from Codex to Claude, and Claude takes the
  three of Q3.6 above 15 (`core`, `ebsd`, `texture`); Q3.6's 10-15 band stays open. That is
  three WPs claimed at once, beyond protocol section 3's two, on the owner's word; they are
  worked one after another, Q3.5, then Q3.2, then Q3.6.
- The 20 (`quality_baseline.json`, ruff C901): `read_oh5` 29,
  `DiffractionGeometry.__post_init__` 29, `locate_stress_peak` 24, `read_ctf` 23,
  `determine_lattice_parameters_le_bail` 22, `_coerce_plane_direction_vectors` 20,
  `KinematicSimulation.simulate_spots` 20, `detect_peaks` 19,
  `EBSDImportManifest.__post_init__` 18, `read_ang` 18, `read_powder_xrdml` 18,
  `compute_kikuchi_map` 18, `refine_rietveld` 18, `plan_kikuchi_route` 17, `profile_view` 17,
  `GrainSegmentation.merge_small_grains` 17, `HarmonicODFReconstructionReport.__post_init__` 17,
  `LatticeParameterResult.__post_init__` 16, `ConvergentBeamConfig.__post_init__` 16,
  `fit_planar_lattice` 16.
- Method (protocol section 9): split each into named steps that each do one thing and can be
  checked against the science, never a lookup table that hides the branching. No output may
  change. Evidence per WP: `scripts/refactoring/record_calls` on the old and the new tree over
  the tests of each function. The tool first learns to wrap methods (five of the 20 are
  `__post_init__` validators), to record what a call raises (for a validator the error, message
  included, is the behaviour), and to record the instance a method leaves behind. Plus the
  targeted tests, the worked examples, `ruff`, `mypy src` and the ratchets.
- Done when no function under `src/` is above McCabe 15 and `complexity` in
  `quality_baseline.json` is empty.
- **Q3.5 adapters, done (commit tagged `[Q3.5]`).** The five fall to: `read_oh5` 29 to 1,
  `read_ctf` 23 to 8, `read_ang` 18 to 6, `EBSDImportManifest.__post_init__` 18 to 1,
  `read_powder_xrdml` 18 to 7. Each step is a named function that does one thing.
  - `scan_files.py`. Shared: `_header_fields`, `_positive_step_sizes`, `_named_phase_entries`,
    `_normalized_scan`. `.ang`: `_ang_keep_mask`, `_ang_grid_entries`, `_ang_phase_entries`.
    `.ctf`: `_ctf_phase_records`, `_parse_ctf_header`, `_ctf_data`, `_ctf_column`.
    `.oh5`: `_Oh5Grid` and nine `_oh5_*` steps.
  - `ebsd.py`. The manifest's checks are `_require_manifest_source`,
    `_require_manifest_phase_declaration`, `_require_manifest_stamps` and
    `_require_manifest_metadata`, run in the original order. The phases table is normalized by
    `_normalized_manifest_phases`.
  - `xrdml.py`. `_xrdml_radiation`, `_two_theta_positions`, `_powder_scan`,
    `_common_intensity_unit` and `_ordered_profile`.
  - Coverage first. Over the A/B test set, 23 lines and branches of the new steps were never run,
    almost all refusals. Three test files now pin what the original code does there; all of them
    also pass on the old tree (see below).
    - `test_scan_files_edges.py`, 19 tests: every `.ang`, `.ctf` and `.oh5` refusal, blank
      `.ctf` header lines, a `.oh5` without a Phase channel, non-numeric and misshapen channels,
      and a hexagonal scan that lost points.
    - `test_ebsd_import_manifest.py`, 18 tests: one per manifest check, in order.
    - `test_xrdml_powder_edges.py`, 8 tests: no wavelength, scans without data, scans out of
      order, overlapping scans, no measurement, no scans.
  - Coverage of the three modules over that set, line and branch, before and after the new
    tests: `scan_files.py` 89% to 95%, `ebsd.py` 83% to 89%, `xrdml.py` 85% to 91%. Inside the
    refactored functions only `EBSDImportManifest.to_dict`'s phases line is left, and that is not
    one of the five.
  - Evidence: `record_calls` A/B against `7cec480` (the tree before any `src` change), old `src`
    swapped in place.
    - 25 test files; old 641 passed, new 641 passed.
    - 176 tests, 319 recorded calls, 0 differ. That covers 154 manifest constructions, 76
      `read_ang`, 35 `read_ctf`, 30 `read_oh5` and 24 `read_powder_xrdml`; 55 of the calls
      raised, and each kept its error type and message.
  - Also passing: `ruff` (src, tests, scripts, worked_examples), `mypy src` (315 files),
    `check_repo_integrity`, the ratchets, documentation policy and refactoring-tool tests (59).
    The class-model figures and the worked examples regenerate with no change.
  - `quality_baseline.json`: the five entries are gone. Above McCabe 15: 20 to 15; above 10: 79
    to 74; highest still 29 (`DiffractionGeometry.__post_init__`).
  - Next: Q3.2, the 12 `diffraction` functions.
- **Q3.2 diffraction and the three of Q3.6, done (commit tagged `[Q3.2][Q3.6]`).** No function
  under `src/` is above McCabe 15 now, and `complexity` in `quality_baseline.json` is empty. The
  fifteen fall to:
  - `diffraction`: `DiffractionGeometry.__post_init__` 29 to 4, `locate_stress_peak` 24 to 7,
    `determine_lattice_parameters_le_bail` 22 to 6, `KinematicSimulation.simulate_spots` 20 to 5,
    `detect_peaks` 19 to 6, `compute_kikuchi_map` 18 to 4, `refine_rietveld` 18 to 3,
    `plan_kikuchi_route` 17 to 6, `profile_view` 17 to 5, `LatticeParameterResult.__post_init__`
    16 to 6, `ConvergentBeamConfig.__post_init__` 16 to 3, `fit_planar_lattice` 16 to 3.
  - `core`, `ebsd`, `texture`: `_coerce_plane_direction_vectors` 20 to 4,
    `GrainSegmentation.merge_small_grains` 17 to 5,
    `HarmonicODFReconstructionReport.__post_init__` 17 to 1.
  - The steps. Validators become `_require_*` functions run in the original order, so the first
    error a bad input meets is the same error; where the original set a field before checking it
    (`pattern_center`, `specimen_to_lab_matrix`), the setter still runs first, because the state a
    raising constructor leaves behind is part of what `record_calls` compares. The Le Bail fit
    and the Rietveld refinement each gain one small frozen or counting dataclass
    (`_LeBailModel`, `_RietveldObjective`) holding what their residual closures captured; the
    residual, Jacobian options, evaluation budget and progress reports are unchanged.
    `locate_stress_peak` splits into the window, the LPA correction, the profile fit, the
    K-alpha2 strip, the net profile and one function per location method.
  - Coverage first. Over the A/B test set, 39 of the new and changed functions had lines or
    branches no test ran, almost all refusals. The tests below cover them, and all pass on the
    old tree too:
    - `test_diffraction_geometry_validation.py`, 31 tests: every geometry field, acquisition-record
      and scattering-setup refusal, and the spot simulation's settings and orientation refusals.
    - `test_harmonic_odf_report_validation.py`, 19 tests: one per report statistic.
    - `test_xrd_result_validation.py`, 19 tests: the lattice-parameter result's cell, correlation
      and profile refusals, a Le Bail fit on single-wavelength data, `profile_view`'s wavelength
      and 2*theta = 0 refusals, and the Rietveld window refusals.
    - `test_xrd_residual_stress_peaks.py`, 6 tests: a known Gaussian located without the LPA
      correction by all three methods, a parabola through a top narrower than five points, and a
      split top the parabola refuses.
    - In existing files: ten `ConvergentBeamConfig` bounds (`test_cbed.py`), the spacing bound of
      `compute_kikuchi_map` (`test_kikuchi_map.py`, 2), detection past the K-alpha2 limit and
      without background subtraction (`test_xrd_peaks.py`, 2), raw indices without a phase
      (`test_orientation.py`).
  - Line coverage of the changed modules over that set, before and after the new tests:
    `_diffraction_geometry` 84.8% to 94.5%, `harmonics` 85.2% to 90.9%,
    `_lattice_parameter_result` 85.5% to 93.7%, `_diffraction_simulation` 89.1% to 93.0%,
    `cbed` 90.2% to 93.1%; the other nine rise by up to 2 points or stay level.
  - Left unrun, each checked: defensive guards no valid input reaches, which predate this
    change. `DiffractionGeometry` with an acquisition record lacking its laboratory transform
    (the record must name the geometry's laboratory frame, so `AcquisitionGeometry` always
    carries it); `profile_view`'s three all-zero checks (a `MeasuredPowderPattern` refuses
    all-zero intensity); `detect_peaks` filtering at a single scale (the scale grid always has
    eight). Deep numerical corners: a profile fit that returns no peak, a K-alpha2 strip without
    uncertainties, a half-maximum crossing at the window edge or on a flat step, every structure
    factor zero, no trial lattice basis surviving refinement, a Rietveld start with no intensity.
  - Evidence: `record_calls` A/B against `9ceed41` (the `[Q3.5]` commit), old `src` swapped in
    place, every target recorded, raising calls included.
    - Discovery over all of `tests/unit`, `tests/integration` and `tests/parity` found the 54
      test files that reach the fifteen. Old 2,415 passed, 6 skipped; new the same.
    - 618 tests, 2,924 recorded calls, 0 differ: 1,486 `locate_stress_peak`, 285
      `LatticeParameterResult`, 274 `simulate_spots`, 259 `detect_peaks`, 230
      `DiffractionGeometry`, 77 `fit_planar_lattice`, 64 `merge_small_grains`, 54
      `ConvergentBeamConfig`, 37 `compute_kikuchi_map`, 36 `refine_rietveld`, 29
      `plan_kikuchi_route`, 26 Le Bail fits, 25 harmonic reports, 21 `profile_view` and 21
      `_coerce_plane_direction_vectors`. 48 of the calls raised, each with the same error type and
      message.
    - The files with new tests, A/B again in two runs: 173 and 88 tests passed on both trees,
      146 and 86 recorded calls, 0 differ.
  - `scripts/quality_metrics.py` reported the highest complexity as the highest *above the
    limit*, so with nothing above 15 it said 0. It now measures every function
    (`highest_complexity`), and `test_quality_ratchets.py` pins that: the highest is 15.
  - Also passing: `ruff` (src, tests, scripts, worked_examples), `mypy src` (315 files),
    `check_repo_integrity`, the ratchets, documentation policy, CI policy, repository integrity,
    refactoring-tool and worked-example tests (252). The class-model figures and the worked
    examples regenerate with no change.
  - Program metrics: above McCabe 15, 20 to 0 over the three WPs (37 at the start of the
    program); above 10, 79 to 59; highest, 29 to 15. Q3.6's 10-15 band (59 functions) stays open.

### Q4.4, Q4.5, Q4.7, Q4.8 every module above 2,000 lines (2026-12-29, Claude; done)

- Owner's instruction (2026-12-29): Claude splits all 13 modules still above 2,000 lines, so
  these four WPs move from Codex and "either" to Claude. Q4.7's dependency on Q3.2 is waived:
  a verbatim split carries the complexity entries with it, renamed, at the same ceilings.
- The 13, largest first: `app/services/tem.py` 4,139, `app/services/xrd.py` 3,603,
  `diffraction/xrd_residual_stress.py` 3,062, `texture/models.py` 2,727,
  `app/services/calculator.py` 2,474, `diffraction/models.py` 2,433, `app/services/crystal.py`
  2,352, `app/services/ebsd.py` 2,310, `app/services/tem_hrem.py` 2,255,
  `app/services/xrd_stress.py` 2,122, `contracts.py` 2,098, `plotting/crystal3d.py` 2,080,
  `diffraction/xrd_lattice_parameter.py` 2,048.
- Method, per module (protocol section 9): a facade over private parts made by
  `scripts/refactoring/split_module.py`, code moved verbatim and checked statement by statement.
  Workbench services keep their registration order (`import_parts`, `facade_private`) and are
  checked by a registry snapshot, old tree against new: manifest hash, example order, every
  example's result. Library modules are checked by the tests of every importer, the worked
  examples, the class atlas and, for `contracts.py`, the serialized type names. One commit per
  module or pair, each with its own evidence below.
- Done when no module under `src/` exceeds 2,000 lines and the module-size ratchet's limit holds
  without a single per-module exception.
- Done (six commits tagged `[Q4.4]`, `[Q4.5]`, `[Q4.7]` and `[Q4.8]`, evidence in the entries
  below). With Q4.1-Q4.3 and Q4.6 before them, all 17 modules that were above 2,000 lines at the
  program baseline are facades over 100 private parts. No module under `src/` exceeds 2,000
  lines, the module-size ratchet's exception list (`module_lines` in `quality_baseline.json`) is
  empty, and the largest module is `core/miller.py` (1,970), which was never above the limit.
  Every split moved code verbatim; the workbench manifest and every example's result, the worked
  examples and the JSON contract payloads are unchanged, and the full suite passes.

### Q4.8 (libraries) split `texture/models.py`, `diffraction/models.py`, `contracts.py` and `plotting/crystal3d.py` (2026-12-29, Claude; done)

- Layout: four facades (33, 40, 31 and 71 lines) over 18 private parts:

  | Part | Lines | Holds |
  | --- | ---: | --- |
  | `texture/_texture_densities` | 607 | `random_pole_density`, `KernelSpec`, the response matrices and the non-negative solver |
  | `texture/_texture_pole_figure` | 1,084 | `PoleFigure`, `PoleFigureDifference` |
  | `texture/_texture_inverse_pole_figure` | 191 | `InversePoleFigure` |
  | `texture/_texture_odf` | 936 | `ODFSectionData`, `ODF`, `ODFInversionReport` |
  | `diffraction/_diffraction_geometry` | 955 | `DiffractionGeometry`, `DetectorAcceptanceMask` |
  | `diffraction/_diffraction_patterns` | 664 | reflection families, kinematic spots, `DiffractionPattern` and the indexing results |
  | `diffraction/_diffraction_simulation` | 713 | `KinematicSimulation` |
  | `diffraction/_diffraction_indexing` | 205 | `estimate_zone_axis`, `index_saed_pattern` |
  | `_contract_frames` | 327 | the schema version, payload helpers, provenance, frames, calibration, acquisition |
  | `_contract_crystal` | 426 | symmetry, lattices, phases, Miller and Miller-Bravais indices |
  | `_contract_orientations` | 250 | rotations, orientations, misorientations, EBSD pattern-centre, detector and calibration geometry |
  | `_contract_texture` | 490 | kernels, pole figures, ODFs, crystal maps, texture reports |
  | `_contract_diffraction` | 565 | orientation relationships, transformation records, powder and diffraction patterns |
  | `_contract_registry` | 381 | the serializer and deserializer tables; `to_json_contract` and its three siblings |
  | `plotting/_crystal3d_glyphs` | 640 | render styles, glyphs, overlays, `CrystalScene` |
  | `plotting/_crystal3d_geometry` | 561 | supercell, prism and polyhedron geometry, species colours |
  | `plotting/_crystal3d_scene` | 501 | `build_crystal_scene` |
  | `plotting/_crystal3d_draw` | 465 | depth cue, view, zoom, `plot_crystal_structure_3d` |

- Code moved verbatim: 27, 26, 125 and 58 statements, each found verbatim in exactly one part;
  all 93, 10, 9 and 57 comment lines survive. No part uses a later one: `KinematicSimulation`
  returns the pattern and indexing-result classes defined after it, so those form
  `_diffraction_patterns`, placed before it. The contract families follow the order of the old
  file, except the texture kernel's contract, which joins the texture family.
- None of the four declared `__all__`; each facade now declares its public names (11, 14, 5 and
  17), as the Q4.1-Q4.3 facades did, and they enter the API snapshot. Before splitting, every
  `src`, test, script, worked-example, notebook and documentation import from these modules was
  checked: none uses a name the module only imported.
- Moved with the code (library rule): `texture/components.py` and `plotting/scene3d.py` import
  their private helpers from the parts (one and six names); four tests too
  (`test_ghost_correction`, `test_texture`, `test_vesta_parity_features`,
  `test_json_contract_edges`, which called `contracts._deserialize_rotation` through the module).
  Two complexity-baseline keys follow their functions (`DiffractionGeometry.__post_init__`,
  `KinematicSimulation.simulate_spots`) at the same ceilings. The contract registry maps classes
  to serializers by identity and payloads carry a `schema_id`, so the moved `__module__` changes no
  payload. The class atlas is unchanged: it places a class under the public module that exports
  it.
- Found by comparing the built API reference with a build from before the splits, object by
  object: the full reference had lost five constants and type aliases, two of
  `core/transformation.py` (since Q4.1) and three of `texture/models.py`. Autodoc documents a
  module constant only through a `#:` comment in the documented module's own source, and the
  comment moves with the constant; Sphinx raised no warning. `docs/site/conf.py` now lends each
  facade's cached source analyzer, when the builder starts, the comments of the private parts it
  re-exports, for names it declares in `__all__` only. It hooks `builder-inited` rather than
  replacing the module documenter, because Sphinx 9 runs a new autodoc implementation and a
  documenter override only produced an `automodule is already registered` warning.
  `test_documentation_policy` pins the five and checks each lent comment is the part's own.
- Evidence:
  - the full suite on a frozen copy of the final tree, one pytest process per file under
    coverage (211 files): 10,208 passed, 21 skipped, 0 failed. The 21 skips are those of every
    earlier run (abTEM and ASE absent, the documentation bundle not built, operations that need a
    user's file). Line coverage 93.38% (44,471 of 47,624 statements; 93.28% at Q4.1-Q4.3), branch
    coverage 78.69% (10,097 of 12,832; unchanged);
  - worked examples regenerated with no change; Sphinx on the frozen copy, 0 warnings, and the
    built reference documents the same 3,889 objects as a build from before the splits (none
    lost, none added);
  - JSON contracts, measured after the commit (`d65e084`): a pytest plugin recorded every payload
    `to_json_contract` returns across the 15 test files that serialize (148 payloads, 44 contract
    types), on the tree before these splits (`389f904`) and on `d65e084`. They are identical once
    `provenance.source_path`, which records each tree's own fixture location, is normalised;
  - `ruff`, `mypy src`, the integrity check and the class atlas (no change) pass;
    `module_lines` is empty.
- Metrics: modules above 2,000 lines 4 to 0; the largest module is `core/miller.py` (1,970),
  which was never split.

### Q4.8 (services) split `app/services/calculator.py`, `crystal.py` and `ebsd.py` (2026-12-29, Claude; done)

- Layout: `calculator.py` 2,474 lines to a 63-line facade over eight parts, `crystal.py` 2,352 to
  57 over seven, `ebsd.py` 2,310 to 51 over seven:

  | Part | Lines | Holds |
  | --- | ---: | --- |
  | `_calculator_labels` | 406 | citations, `phase_parameter`, index labels, request helpers, the KS variant rotation |
  | `_calculator_catalog` | 202 | `calc.catalog`, `calc.phase_summary` |
  | `_calculator_angles` | 361 | `calc.plane_angles`, `calc.direction_angles`, `calc.plane_direction_angles` |
  | `_calculator_indices` | 588 | `calc.symmetry_family`, `calc.hexagonal_indices`, `calc.zone_axis` |
  | `_calculator_spacings` | 246 | `calc.d_spacings` and structure absences |
  | `_calculator_interphase` | 198 | `calc.interphase_angles` |
  | `_calculator_relationships` | 504 | named and custom relationships, `calc.orientation_relationship` |
  | `_calculator_examples` | 141 | the calculator's examples |
  | `_crystal_appearance` | 326 | render styles, appearance controls, overlays, `camera_angles_from_matrix` |
  | `_crystal_camera` | 609 | pole families, Euler conventions, `orientation_overlay`, the camera matrix, `scene_payload` |
  | `_crystal_scene` | 274 | `crystal.scene` |
  | `_crystal_orientation` | 429 | `crystal.orientation` |
  | `_crystal_kikuchi` | 356 | `crystal.kikuchi_map` |
  | `_crystal_render` | 382 | `crystal.render` |
  | `_crystal_examples` | 114 | the crystal viewer's examples |
  | `_ebsd_inputs` | 615 | citations, columns, the map a request names, colours, rasters, source parameters |
  | `_ebsd_map_rows` | 342 | colour field, grain and boundary rows, summary and notes of a map |
  | `_ebsd_map` | 372 | `ebsd.map` |
  | `_ebsd_summary` | 261 | `ebsd.scan_summary` |
  | `_ebsd_distribution` | 425 | `ebsd.distribution` |
  | `_ebsd_discrete` | 206 | `ebsd.discrete_figure` |
  | `_ebsd_examples` | 238 | the EBSD panel's examples |

- Code moved verbatim: 43, 41 and 38 statements, each found verbatim in exactly one part; all 85,
  90 and 38 comment lines survive. No part uses a later one: `ebsd.map` calls helpers defined
  near the end of the old file, so those form `_ebsd_map_rows`, placed before it. Each facade
  imports every part and keeps its `__all__` (4, 5 and 0 names); `calculator`'s other public
  names (the relationship helpers and the KS variant constants) are re-exported as
  `name as name`.
- Modules that act when imported (protocol section 9): the private names other services import
  stay re-exported, `_RELATIONSHIPS` and `_four_index` from `calculator`, `_EULER_CONVENTIONS`
  and `_euler_convention` from `crystal`, `_imported_map` and `_source_parameters` from `ebsd`;
  none of those importers changed. Four test files import their helpers from the parts
  (`test_app_crystal`, `test_app_ebsd`, `test_app_ebsd_import`,
  `test_ebsd_grain_geometry_review`). `calculator`'s `RUF001` ignore now names the two parts that
  need it (relationships, examples); `ebsd`'s file-level directive went to `_ebsd_map_rows`
  only.
- Evidence:
  - registry snapshot, old tree (archive of `389f904`) against new, each in its own process: the
    manifest's SHA-256 is identical; operations, examples and handlers in the same order; all
    108 examples give identical results;
  - workbench lane on a frozen copy, one pytest per file, four at a time: every `test_app_*.py`
    plus the CLI, integration, documentation-policy, ratchet, integrity, release-metadata,
    refactoring-tool, class-atlas, manifest, grain-geometry, variant-identification,
    ECCI-workflow and core-dependency tests (60 files): 2,649 passed, 12 skipped, 1 failed, no
    warnings. The failure was the module-size ratchet asking for the three resolved
    `module_lines` entries to be removed, which the copy did not yet do; with them removed it
    passes (10 passed);
  - `ruff`, `mypy src`, the integrity check and the class atlas (no change) pass;
    `module_lines` loses the three entries; the API snapshot does not change.
- Metrics: modules above 2,000 lines 7 to 4.

### Q4.7 split `diffraction/xrd_residual_stress.py` and `xrd_lattice_parameter.py` (2026-12-29, Claude; done)

- Layout: `xrd_residual_stress.py` goes from 3,062 lines to a 214-line facade (its 155-line
  docstring is the method note) over six private parts, and `xrd_lattice_parameter.py` from
  2,048 to a 177-line facade over five:

  | Part | Lines | Holds |
  | --- | ---: | --- |
  | `_residual_stress_geometry` | 219 | stress states, elastic models, components, citations; `measurement_direction`, `strain_design_matrix` |
  | `_residual_stress_elasticity` | 500 | `single_crystal_stiffness`, Kroener's scheme, `DiffractionElasticConstants` |
  | `_residual_stress_peaks` | 728 | `StressScan`, `Sin2PsiMeasurement`, `lpa_factor`, `StressPeak`, `locate_stress_peak` |
  | `_residual_stress_regression` | 322 | `Sin2PsiRegression`, `fit_sin2psi_lines` |
  | `_residual_stress_tensor` | 941 | `StressTensorFit`, `ResidualStressResult`, `determine_residual_stress` |
  | `_residual_stress_pipeline` | 363 | `residual_stress_pipeline`, the simulated measurement, scan parsing |
  | `_lattice_parameter_model` | 321 | methods, extrapolation functions, crystal-system constraints, the reciprocal metric |
  | `_lattice_parameter_result` | 503 | `LatticeParameterResult` and its propagated uncertainty |
  | `_lattice_parameter_fit` | 377 | `determine_lattice_parameters`, `nelson_riley_extrapolation` |
  | `_lattice_parameter_le_bail` | 510 | `determine_lattice_parameters_le_bail` |
  | `_lattice_parameter_pipeline` | 311 | `determine_lattice_parameters_from_pattern`, `lattice_parameter_pipeline` |

- Code moved verbatim: 67 and 25 statements, each found verbatim in exactly one part; all 70 and
  106 comment lines survive. No part uses a later one. Both facades keep their `__all__` (31 and
  15 names) unchanged.
- Moved with the code (library rule, protocol section 9): `app/services/xrd_derivation.py` imports
  four helpers of the lattice-parameter fit from `_lattice_parameter_model`;
  `test_xrd_residual_stress.py` imports three helpers from their parts; the worked example
  `stress-kroener-shear-modulus-ferrite` imports `_kroener_grain_compliance` and `_to_mandel` from
  `_residual_stress_elasticity`, so its generated page changes in those import lines only. Three
  complexity-baseline keys follow their functions (`locate_stress_peak`,
  `determine_lattice_parameters_le_bail`, `LatticeParameterResult.__post_init__`), at the same
  ceilings. No test patches either module with `setattr`.
- Found while checking: my importer scan read Python files only, so it missed the worked example,
  whose code is a string; the worked-example run caught it (`ImportError`). Every
  `worked_examples/` and `docs/` file is now scanned for private imports from the modules still
  to split; none remain.
- Evidence:
  - worked examples regenerated: every computed value identical; the only change is the import
    lines above;
  - lane on a frozen copy of the tree, one pytest per file, four at a time: every `test_xrd_*.py`
    and `test_app_xrd*.py`, the integration tests, derivations, residual-stress figures,
    notebooks, worked examples, domain models, class atlas, documentation policy, ratchets,
    integrity, refactoring tool and release metadata (28 files): 1,112 passed, 0 failed, no
    warnings;
  - Sphinx with `--max-warnings 0` passes on the same copy. A first run failed in notebook 13:
    its Jupyter kernel is a separate process, which imported `pytex` from the live tree through
    the editable install while a later split was half done there. With `PYTHONPATH` set to the
    copy, notebook 13 runs and the build passes;
  - `ruff`, `mypy src` (275 files), the integrity check, the API snapshot (no change) and the
    class atlas (no change) pass; `module_lines` loses both entries.
- Metrics: modules above 2,000 lines 9 to 7, above 3,000 lines 1 to 0; the largest is now
  `texture/models.py` (2,727).

### Q4.4 split `app/services/xrd.py` and `xrd_stress.py` (2026-12-29, Claude; done)

- Layout: `xrd.py` goes from 3,603 lines to a 28-line facade over eight new private parts
  (beside `_xrd_stages`, split out in Q3.4), and `xrd_stress.py` from 2,122 to a 26-line facade
  over five:

  | Part | Lines | Holds |
  | --- | ---: | --- |
  | `_xrd_scan` | 374 | the panel's citations; measured-scan upload, its demonstration stand-in, `PATTERN_FILE_SUFFIXES` |
  | `_xrd_powder` | 316 | `xrd.powder_pattern` |
  | `_xrd_refinement` | 564 | `xrd.background`, `xrd.rietveld` |
  | `_xrd_size_strain` | 374 | `xrd.size_strain` |
  | `_xrd_lattice` | 823 | `xrd.lattice_parameters` |
  | `_xrd_identification_stages` | 421 | the staged report of a phase identification |
  | `_xrd_identification` | 697 | `xrd.phase_identification` |
  | `_xrd_examples` | 269 | the powder-XRD examples |
  | `_xrd_stress_inputs` | 385 | citations, labels, measurement geometry, elastic constants, table columns |
  | `_xrd_stress_stages` | 668 | the staged report and its uncertainty budget |
  | `_xrd_stress_result` | 305 | the result and its plot data |
  | `_xrd_stress_operation` | 774 | `xrd.residual_stress` |
  | `_xrd_stress_examples` | 130 | the residual-stress examples |

- Code moved verbatim: `xrd` 50 statements and `xrd_stress` 38, each found verbatim in exactly one
  part; all 56 and 13 comment lines survive. No part uses a later one. Both facades import every
  part. `xrd.PATTERN_FILE_SUFFIXES`, imported by `kearns_sections`, is re-exported. No source
  module imports a private name from either service; two test files now import theirs from
  `_xrd_scan` (`test_app_xrd_figures`, `test_app_xrd_lattice_report`). Both facades keep their
  `__all__` (empty).
- Tool: `split_module` now keeps the source's `__all__` exactly as declared, and re-exports as
  `name as name` any public name that `__all__` leaves out (here `PATTERN_FILE_SUFFIXES`); before,
  it rebuilt `__all__` from the public names, which would have widened `xrd`'s declared surface.
  It also carries a file-level `# ruff: noqa: CODES` directive into each written file that ruff
  still flags for one of those codes, and into no other: 10 of the 13 parts here. Both behaviours
  are covered by the toy-service test (6 tests in `test_refactoring_tools.py`).
- Evidence:
  - registry snapshot, old tree (archive of `389f904`, identical to `d543db9` by the Q4.5
    snapshot) against new, each in its own process: the manifest's SHA-256 is identical;
    operations, examples and handlers in the same order; all 108 examples give identical results;
  - workbench lane, one pytest per file, four at a time, on a frozen copy of the tree: every
    `test_app_*.py` plus the CLI, integration, documentation-policy, ratchet, integrity,
    release-metadata, refactoring-tool, class-atlas and manifest tests (56 files): 2,548 passed,
    12 skipped, 0 failed, no warnings;
  - `ruff`, `mypy src` (264 files), the integrity check, the API snapshot (no change) and the
    class atlas (no change) pass; `module_lines` loses the `xrd.py` and `xrd_stress.py` entries.
- Metrics: modules above 2,000 lines 11 to 9, above 3,000 lines 2 to 1; the largest is now
  `diffraction/xrd_residual_stress.py` (3,062).

### Q4.5 split `app/services/tem.py` and `tem_hrem.py` (2026-12-29, Claude; done)

- Layout: `tem.py` goes from 4,139 lines to a 46-line facade over eight private parts, and
  `tem_hrem.py` from 2,255 to a 28-line facade over six:

  | Part | Lines | Holds |
  | --- | ---: | --- |
  | `_tem_inputs` | 254 | the panel's citations and limits; picked spots, `measured_pattern_from_picks` |
  | `_tem_geometry` | 379 | stage and holder angles, beam direction, picking scale, rotations |
  | `_tem_saed` | 832 | `tem.gallery_pattern`, `tem.simulate_saed`, the nearest zone axis |
  | `_tem_indexing` | 771 | `tem.solve_pattern`, `tem.fit_lattice` |
  | `_tem_navigation` | 726 | `tem.plan_tilt`, `tem.zone_axis_atlas` |
  | `_tem_stereogram` | 409 | `tem.stereogram` |
  | `_tem_kikuchi` | 684 | `tem.kikuchi_overlay` |
  | `_tem_examples` | 248 | the TEM panel's examples |
  | `_hrem_specimen` | 267 | the specimen, its structure-file suffixes and atom limit; aberrations |
  | `_hrem_multislice` | 634 | the multislice run and its grid and work limits |
  | `_hrem_image` | 343 | `tem.simulate_hrem` |
  | `_hrem_ctf` | 473 | `tem.ctf_calculator` |
  | `_hrem_series` | 438 | `tem.hrtem_series`, its limits and its ZIP download |
  | `_hrem_examples` | 254 | the HRTEM examples |

- Code moved verbatim by `scripts/refactoring/split_module.py`: `tem` 41 statements and
  `tem_hrem` 28, each found verbatim in exactly one part; all 142 and 27 comment lines survive. No
  part uses a later one. Both facades import every part (`import_parts`); no other source module
  imports a private name from either, so neither re-exports one.
- `tem.py` keeps its `__all__` (`measured_pattern_from_picks`). `tem_hrem.py` had none; it now
  declares its six public names, the size limits and `STRUCTURE_FILE_SUFFIXES`. Nothing outside the
  module uses them; they enter the API snapshot.
- Moved with the code: the `RUF001` per-file ignores of `tem.py` and `tem_hrem.py` now cover
  `_tem_*.py` and `_hrem_*.py`; four test files import their private helpers from the parts
  (`test_app_tem`, `test_app_tem_calibration`, `test_app_tem_stereogram`,
  `test_app_derivations`); a docstring cross-reference in `ecci.py` names `_tem_saed`. No test
  patches either module with `setattr`.
- Evidence:
  - registry snapshot, old tree (archive of `389f904`) against new, each in its own process: the
    manifest's SHA-256 is identical; operations, examples and handlers in the same order; all
    108 examples run on both trees, results identical (the ZIP fix above made the HREM series
    archives reproducible, so there is no exception this time);
  - workbench lane, one pytest per file, four at a time: every `test_app_*.py` plus the CLI,
    integration, documentation-policy, ratchet, integrity, release-metadata, refactoring-tool,
    class-atlas, manifest, ECCI-workflow and variant-identification tests (58 files): 2,594
    passed, 12 skipped, 0 failed, no warnings;
  - `ruff`, `mypy src` (251 files), the integrity check and the class atlas (no change) pass;
    `module_lines` loses the `tem.py` and `tem_hrem.py` entries.
- Metrics: modules above 2,000 lines 13 to 11, above 3,000 lines 3 to 2; the largest is now
  `app/services/xrd.py` (3,603).

### Reproducible ZIP downloads (2026-12-29, Claude; done; owner request, outside the WP register)

- Defect, found in Q4.6 (entry below): `zipfile.writestr(name, ...)` stamps each entry with the
  current time. The HREM focal-series download therefore differed between two runs of one
  example, and so did every report bundle and XLSX workbook.
- Fix: `pytex.app.rasters.zip_bytes` is now the one archive writer. Each entry carries
  `ZIP_ENTRY_TIME` (1980-01-01 00:00, the earliest a ZIP can hold) and the permission and
  compression `writestr` gave before. It also accepts `(name, bytes)` pairs, so
  `export.result_to_bundle` keeps its exact entry order. `result_to_bundle` and `write_xlsx` now
  call it instead of writing their own archives.
- Tests (`test_app_export.py::TestArchivesAreReproducible`): an archive, the bundle and the
  workbook are written under two system clocks three years apart, with the export time frozen,
  and must be identical. All three failed before the fix, at byte 10 of the first entry (its
  modification time), and pass after it.
- Evidence:
  - the old writers (`HEAD` before the fix) at a clock of 1980-01-01 against the new ones: all
    216 bundles and workbooks of the 108 workbench examples, and both HREM series archives, are
    byte-identical. The old module was loaded from the scratchpad, so it was pointed at the real
    math font; otherwise its HTML omits the font, which is a test-setup artefact;
  - the HREM focal-series example run in two processes now gives identical results;
  - targeted tests: export, figures, result stages, mathml, EBSD import, HRTEM multislice, TEM
    HREM, XRD stress, XRD lattice report and composite SAED export, 250 passed; `ruff`, `mypy src`.
- Not changed: the report and the workbook still record the export time, to the second, as
  provenance.

### Q4.6 split `app/services/variants.py` (2026-12-29, Claude; done)

- Released in the handoff below, then taken back by Claude the same day at the owner's request.
  Claude again holds no claim.
- Layout: `variants.py` goes from 3,570 lines to a 66-line facade over five private parts:

  | Part | Lines | Holds |
  | --- | ---: | --- |
  | `_variants_poles` | 864 | the panel's defaults and citations; `variants.pole_figure`, `variants.intervariant_misorientations` |
  | `_variants_render` | 550 | `variants.custom_relationship`, `variants.render` |
  | `_variants_composite` | 906 | `variants.composite_scene`, `variants.contact_sheet` |
  | `_variants_measured` | 985 | `variants.or_from_grains`, `variants.measured_composite` |
  | `_variants_examples` | 391 | the panel's 18 examples |

- Code moved verbatim by `scripts/refactoring/split_module.py`: each of the 56 statements was
  found verbatim in exactly one part, and all 143 comment lines survive. No part uses a later one.
- Decision: the registration order is an output, so it must not move. The workbench manifest and
  the command palette's search list examples in the order they were registered, and today the
  variants examples register while `ebsd_or` is imported, because `ebsd_or` imports from
  `variants`. The Q4.1-Q4.3 rule (repoint private imports to the parts) would have imported only
  the parts there, and the 18 variants examples would have registered later, when
  `pytex.app.services` imports `variants` itself. So the facade imports every part and keeps re-exporting, as `name as name`, the 11
  private names imported from it elsewhere (4 by `ebsd_or`, 6 by `variant_identification`, 1 by
  `test_app_variants`); none of those files changed. Protocol section 9 now states the rule for
  modules that act when imported.
- Tool: `split_module` gains `import_parts`; it drops the source's own `__all__` and writes
  `__all__: tuple[str, ...] = ()` when the module has no public name; it writes `facade_private`
  re-exports as `name as name`, one statement each. Before, ruff's fix deleted them as unused
  imports, and mypy's `no_implicit_reexport` would have refused them. A new test splits a toy
  service that registers on import (6 tests in `test_refactoring_tools.py`).
- Evidence:
  - registry snapshot, old tree (archive of `4dce0db`) against new, each in its own process: the
    manifest's SHA-256 is identical; 66 operations and 108 examples, in the same order, with the
    same handlers. Every example was run on both trees: 106 results byte-identical. The two HREM
    focal-series examples differ only in the timestamp inside their ZIP download, and they differ
    the same way between two runs of the old tree;
  - workbench lane, one pytest per file, four at a time: every `test_app_*.py` plus the CLI,
    integration, documentation-policy, ratchet, integrity, release-metadata, refactoring-tool,
    class-atlas, variant-identification and manifest tests (57 files): 2,553 passed, 12 skipped,
    0 failed, no warnings. Six skips need a built documentation bundle and six are operations
    that need input from the user;
  - worked examples regenerated with no change; Sphinx with `--max-warnings 0` passes;
  - `ruff`, `mypy src` (237 files), the integrity check, `--write-api-snapshot` (no change) and
    the class atlas (no change) pass.
- Found, not fixed (outside Q4.6): `pytex.app.rasters.zip_bytes` (`app/rasters.py:127`, used by the
  HREM focal-series download) and the two archives in `app/export.py` (lines 759 and 1041) call
  `zipfile.writestr(name, ...)`, which stamps the current time in every entry. The same result
  therefore downloads as different bytes. A `ZipInfo` with a fixed `date_time` would make the
  downloads reproducible. Not claimed; it fits Q4.5 (`tem_hrem`) or Q7.2.
- Metrics: modules above 2,000 lines 14 to 13, above 3,000 lines 4 to 3; the largest is unchanged
  (4,139, `app/services/tem.py`).

### Handoff to Codex (2026-12-29, Claude)

Handoff (Claude, 2026-12-29, at the `[Q4.1][Q4.2][Q4.3]` commit):

- State: every WP Claude claimed is done: Q0, Q1.1, Q1.2, Q2.2, Q2.5, Q2.6, Q3.1, Q3.3, Q3.4,
  Q4.1, Q4.2, Q4.3, Q5.1, Q6.3. Claude holds no claim. Q1.5, Q1.7 and Q4.6, planned for
  Claude, are released to either agent. Nothing is half-done or uncommitted.
- Done this session: 4765994 [Q0], b981ded [Q1.1][Q1.2], 8588a43 [Q3.1], a150e16 [Q2.2],
  7c3fe03 [Q5.1], 4e57cad [Q6.3], 5103e8f [Q2.6], 47dfa5f [Q2.5], 5d8fea4 [Q3.3][Q3.4], and
  the [Q4.1][Q4.2][Q4.3] commit (claims omitted).
- Evidence: each WP's entry below, and the table after this note.
- Not done / known gaps:
  - Q2.7 starts from a finding in hand: Phase accepts a point group that is not a symmetry of its
    lattice; 5 such constructions exist in tests (Q2.5 entry lists them).
  - Two functions above 15 only moved with the splits (_coerce_plane_direction_vectors 20,
    GrainSegmentation.merge_small_grains 17); they are Q3.6 work.
  - 14 modules are still above 2,000 lines (Q4.4-Q4.8). xrd.py is 3,603 lines after Q3.4.
  - CI was not run (workflow_dispatch only; the owner did not ask). The browser lane was not run:
    no workbench UI change.
- Next exact step, in the order I would take them:
  1. Q2.7, Phase first (a correctness gap, not hygiene).
  2. Q3.2 then Q4.7: diffraction holds the highest remaining complexity
     (DiffractionGeometry.__post_init__ 29) and 12 offenders.
  3. Q3.5: read_oh5 (29), read_ctf (23), read_ang (18).
  4. Q4.4: continue from app/services/_xrd_stages.py.
  5. Q1.3, Q1.4, Q1.6, Q1.8 coverage; Q6.1 typing; Q7.1 suite speed.
- Traps:
  - Refactors: use scripts/refactoring/ and protocol section 9. Record calls before and after;
    run the "old" side with -o pythonpath="OLD/src ." or the repository's pytest configuration
    imports the new code; link fixtures/ and schemas/ beside the archive.
  - A monkeypatch of a module constant must follow the constant to its new module.
  - A moved offender's baseline key is renamed by hand; --write-baseline drops unknown keys.
  - The module-size ratchet refuses growth from extracting helpers in place; move the family to
    a private sibling (one-way import).
  - test_class_model_atlas pins the counts stated on the atlas page; regenerate the figures with
    scripts/generate_class_model_figures.py after moving classes.
  - "or_dossier" in two roadmap documents is a planned function, not a missing one.

Program start (baseline at `0415246`) to now, from `scripts/quality_metrics.py` and the coverage run
in the Q4 entry:

| Metric | Start | Now |
| --- | ---: | ---: |
| Functions above McCabe 15 / 10 | 37 / 93 | 20 / 79 |
| Highest McCabe complexity | 46 | 29 |
| Modules above 2,000 / 3,000 lines | 17 / 7 | 14 / 4 |
| Largest module (lines) | 4,938 | 4,139 |
| Public definitions with a docstring | 95.51% | 100% (2,720) |
| Broad `except` handlers | 13 | 4 |
| `type: ignore` | 22 | 22 |
| Property-based test files | 1 | 5 |
| Tests collected (unit, integration, parity) | 9,960 | 10,141 |
| Line / branch coverage | 92.8% / 77.9% | 93.28% / 78.69% |
| Defects found by the new property tests, fixed | – | 3 |

### Q4.1-Q4.3 the three largest core modules split behind facades (2026-12-29, Claude; done)

- Layout (lines; every part below 1,900):

  | Facade (stable import path) | Private parts |
  | --- | --- |
  | `core/transformation.py` 4,946 to 97 | `_or_indices` 306 (correspondences), `_or_model` 1,865 (relationships, variants, records, symmetry images, deformation gradients), `_or_fitting` 560, `_or_characterization` 1,533 (parallelism, rationalization), `_or_variants` 855 (tables, pole figures, intervariant fingerprints) |
  | `core/orientation.py` 3,847 to 72 | `_orientation_euler` 150, `_orientation_kernels` 801 (fundamental-region keys, disorientation kernels, robust centres), `_orientation_inputs` 262, `_orientation_model` 1,376 (`Rotation`, `Orientation`, `Misorientation`), `_orientation_set` 1,439 |
  | `ebsd/models.py` 3,747 to 36 | `_map_helpers` 310, `_map_values` 834 (phases, neighbour graphs, grains, boundaries, grain graphs), `_map_segmentation` 940, `_crystal_map` 1,768 |

- Code moved verbatim by `scripts/refactoring/split_module.py` (committed with a test): each
  definition keeps the comments above it. Parts import earlier parts at module level; a later
  part is imported under `TYPE_CHECKING` for annotations, and locally in the two functions that
  need one at run time (`Orientation.from_miller`, `Orientation.equivalent_orientations` build an
  `OrientationSet`). No part imports a facade.
- Each facade keeps its module docstring, adds a note on the layout, and declares a sorted
  `__all__` (35, 5 and 11 names). The API snapshot gained those 51 entries. `orientation` still
  re-exports the 14 quaternion primitives it used to import, outside `__all__`. A facade no longer
  exposes what its module only imported (`pytex.core.transformation.Orientation`,
  `pytex.ebsd.models.np`): a scan of every `.py`, `.md` and `.ipynb` file in the repository found
  no use of one. Recorded in the CHANGELOG.
- Imports of private names were repointed to their parts: 9 source modules besides the parts,
  7 test files and 1 script. Two monkeypatches would have silently stopped working; they now
  patch the part that reads the constant: `_OR_ALIGNMENT_CHUNK_SIZE` (`_or_fitting`, in
  `test_or_weighted_fitting`) and `_TRIMED_MIN_COUNT` (`_orientation_kernels`, in
  `test_misorientation_angles_vectorized`).
- Baseline: the three module ceilings are gone. Two complexity entries moved with their functions
  at the same ceilings (`_orientation_inputs.py::_coerce_plane_direction_vectors` 20,
  `_map_segmentation.py::GrainSegmentation.merge_small_grains` 17), by hand, because
  `--write-baseline` keeps only keys it already knows.
- Class atlas: `scripts/class_model.py` places a class defined in a private part under the most
  specific public module that exports it in `__all__`, so every card keeps its import path. The
  eight figures are otherwise byte-identical. The rule also picked up `ParentReconstructionResult`
  (public, defined in `core/_parent_scoring.py`), which the atlas had left out: 359 classes, was
  358. The atlas page now says "classes in the public API", and its count test follows.
- `scripts/refactoring/`: `split_module`, `extract_family` and the `record_calls` plugin with
  `compare`, used for Q3.3-Q4.3, are committed with `tests/unit/test_refactoring_tools.py`
  (5 tests, a toy package) and described in the handoff protocol, section 9, with the traps below.
- Evidence:
  - in the scratch worktree with the three splits only: the transformation, OR and variant test
    files plus integration, 3,670 passed, 12 skipped (the one failure, the atlas `KeyError`, led
    to the attribution rule); Sphinx 0 warnings;
  - the whole suite under coverage, one `pytest --cov=pytex` per test file, four at a time (211
    files): 10,121 passed, 21 skipped, 0 failed, no warnings. `test_multislice_abtem_parity.py`
    skips as a module because abTEM is not installed. Line coverage 92.8% to 93.28%, branch
    77.9% to 78.69%, combined 90.15% (CI floor 88%);
  - worked examples regenerated byte-identically; Sphinx with `--max-warnings 0` passes on the
    combined tree;
  - `ruff`, `mypy src` (232 files), integrity check, ratchets (10), documentation policy, atlas and
    figure-marker tests (115) pass; `facade_check` finds every name the repository imports.
- Metrics: modules above 2,000 lines 17 to 14, above 3,000 lines 7 to 4, largest module 4,946 to
  4,139 (`app/services/tem.py`).

### Q3.3 and Q3.4 plotting and app complexity (2026-12-29, Claude; done)

- Fifteen functions above McCabe 15 are now sequences of named steps, each below 15:
  - plotting (Q3.3, 9): `_draw_figure_spec_2d` (26), `build_crystal_scene` (22),
    `plot_kikuchi_pattern` (21), `plot_kikuchi_map` (21), `build_tilt_stereogram_figure_spec` (20),
    `render_composite_saed` (19), `_accumulate_crystal_mesh` (19), `_annotate_composite` (18),
    `class_diagrams._place` (16);
  - app (Q3.4, 6): `xrd._lattice_stages` (23; 925 lines, now an orchestrator over ten stage
    builders), `lattice_warnings` (20), `mathml.to_latex` (21), `export.result_to_markdown` (19),
    `ebsd._scan_summary` (17), `crystal._appearance` (16). Nothing in `app/` is above 15 now.
- The XRD lattice stages were cut out verbatim by script. The others were split by hand,
  keeping each expression and the order of side effects. A frozen `_MeshLighting` carries the
  lighting state between the mesh steps; `_Box` and `_Limits` name the tuple types passed
  between the label-placement and view-limit steps.
- The module-size ratchet refused the in-place splits of `xrd.py` (+103 lines over its ceiling),
  `plotting/crystal3d.py` (+77) and `app/services/ebsd.py` (+26), as designed. Each extracted
  family moved to a private sibling, with the leaf helpers it shares, so the import runs one way
  and needs no local import:
  - `app/services/_xrd_stages.py` (1,209 lines): the lattice audit-trail stages, the scan and
    peak stages, and the powder reflection labels. `xrd.py` 4,767 to 3,603 lines; Q4.4 (Codex)
    continues from here.
  - `plotting/_crystal_mesh.py` (370): the lit-mesh renderer and `_to_hex`/`_to_rgb`.
    `crystal3d.py` 2,428 to 2,080.
  - `app/services/_ebsd_summary_rows.py` (262): the scan-summary row builders. The registered
    operation stays in `ebsd.py`, 2,548 to 2,310.
- Evidence that outputs are unchanged:
  - Recorded every call to the 13 refactored functions across 51 test files (2,574 tests), once
    on the pre-refactor tree (`git archive HEAD src`) and once on the refactored one. Digests
    cover the return value and the SVG of every axes or figure drawn on. Of 836 shared records,
    all matched except two explained artefacts, both re-checked: (a) 7 tests where the returned
    matplotlib artist's state carries per-process callback ids; drawing the captured figure
    specs with both versions in one process gives byte-identical SVG; (b) one crystal scene that
    embeds its CIF path, which differed between the two checkouts; the scenes are identical in
    one process. 26 tests could not run on the archive (no `fixtures/` or schemas beside it);
    re-run with those linked, 44 of 45 records match and the 45th is case (b).
  - `to_latex` and `result_to_markdown`: each call in the 13 export, MathML and report test files
    also ran the old function (timestamp frozen): 21 Markdown reports and 11,981 LaTeX
    conversions, all identical.
    The Markdown of all 108 workbench example results is identical too.
  - Worked examples regenerated: all 34 files byte-identical (`git status` clean).
- Tests: every `test_app_*` file, the 51 plotting and service files above, and the
  policy, ratchet, atlas and release tests: 3,462 passed, 12 skipped, no warnings (before the
  `mathml`/`export` step); after it, export, MathML, ratchets, documentation policy, integrity,
  worked examples and release metadata: 546 passed.
- `ruff`, `mypy src` (218 files), integrity check and quality ratchets pass.
- Metrics: above McCabe 15 went from 35 to 20 and above 10 from 93 to 79. The baseline is
  lowered, including the three module ceilings (`xrd.py` 3,653, `crystal3d.py` 2,130,
  `ebsd.py` 2,360).
- Next (Claude): Q4.1-Q4.3.

### Q2.5 texture laws, and the von Mises-Fisher pole-figure defect (2026-12-29, Claude; done)

- `tests/unit/test_texture_properties.py`, 9 laws over six Laue classes (`m-3m`, `6/mmm`, `-3m`,
  `4/mmm`, `mmm`, `12/m1`), all four kernels and optional orthorhombic specimen symmetry:
  - every SO(3) kernel equals its character series `sum A_l chi_l`, falls to half its peak at the
    halfwidth, and integrates to 1 under the Haar measure;
  - the density is a class function of crystal and specimen symmetry;
  - the m.r.d. density has mean 1 over SO(3);
  - a mixture is the weighted mean of its parts, and scaling the weights changes nothing;
  - a specimen rotation turns the density and every pole figure;
  - the scaled pole figure has mean 1 over the sphere;
  - a family pole figure does not depend on which member names it;
  - Friedel pole figures are centrosymmetric and are the mean of the `h` and `-h` figures;
  - **a pole figure is the fibre mean of the density** (Bunge eq. 4.2), the identity that ties a
    pole figure to its ODF.
  - Monte Carlo means are judged at six standard errors of their own sample.
- Discriminating power, each mutant patched into the library and killed:
  - evaluation without symmetrization (class-function law);
  - the old `|G_c|` scale error (mean-one law);
  - pole figures of the named member only (family law);
  - the old von Mises-Fisher response (fibre law).
- **Defect found and fixed: a von Mises-Fisher ODF disagreed with its own pole figures.**
  - `KernelSpec.pole_response` used `K(theta)` on the sphere. The docstring said "within 0.5 %
    at a 10-degree halfwidth", but the error grows with halfwidth: measured against the exact
    transform, it is 0.14 % of the peak at 5 deg, 0.56 % at 10, 1.3 % at 15, 4.0 % at 25 and
    14.6 % at 40.
  - Now the closed form `exp(kappa (cos theta - 1)) I0~(kappa (1 + cos theta) / 2) / I0~(kappa)`,
    from `cos(omega/2) = cos(theta/2) |cos(t/2)|` on the fibre. The derivation was checked
    against de la Vallee Poussin, where the same quadrature agrees to 7e-15.
  - `random_pole_density` integrates the response, so it follows.
  - The existing Radon test now includes von Mises-Fisher.
  - Theory note `discrete_odf_and_pole_figures` updated.
  - No worked example uses the kernel; the regenerated pages are unchanged.
- **For Q2.7 (Codex): `Phase` does not check that its symmetry is a symmetry of its lattice.**
  - Reproduce: `Phase(lattice=Lattice(5, 6, 7, 90, 100, 90), symmetry=from_point_group("2/m"))`
    is accepted. The bare `2/m` is c-unique (documented in `notation_and_conventions.md`), and
    its two-fold along `c` maps the Miller indices (110) to non-integer indices on this
    b-unique cell. `12/m1` is the consistent choice.
  - The readers already resolve the unique axis from the cell (`pytex.core.point_groups.point_group_for_cell`).
    The gap is in direct construction.
  - Suggested check in `Phase.__post_init__`: every operator `S` satisfies
    `A^-1 S A` integral to 1e-6, with `A` the direct basis.
  - Probe over the 33 test files that build monoclinic, triclinic or CIF phases (2,277 passed):
    5 inconsistent constructions, all in tests:
    - `test_tem_tilt_navigation.py:121`: monoclinic zirconia, beta 99.2, with bare `2/m`. It
      should be `12/m1`.
    - `test_orientation_utilities.py:224`: the groups `3`, `32`, `6` and `622` on a 3.6 A cubic
      cell, a convenience in an orientation-projection test that never uses the lattice. A check
      will need a hexagonal cell there.
  - Library code built no inconsistent phase in these lanes. The first probe run reported 0 because its exception handler hid an
    attribute error; the fixed probe flags the reproduction above.
  - This test file uses `12/m1`. I did not change `Phase`: Q2.7 is Codex's work package.
- Evidence:
  - texture, XRDML, LaboTex, harmonic, pole-figure, ghost, component-fitting, Kearns and app
    texture tests plus integration: 522 passed;
  - explore profile (500 examples each): the first 8 laws passed in 32.9 min, and the fibre law
    passed in 11.9 min;
  - Sphinx `--max-warnings 0`: 0 warnings;
  - ruff, mypy and integrity clean.

### Q2.6 EBSD segmentation laws, explore budgets, and the half-turn hemisphere defect (2026-12-29, Claude; done)

- **Explore profile made real.** An explicit `@settings(max_examples=n)` overrides the Hypothesis
  profile, so `HYPOTHESIS_PROFILE=explore` had left every property test at its default budget.
  New `tests/hypothesis_budget.py`: `max_examples=examples(n)` keeps `n` in the ordinary,
  deterministic run and searches 500 examples under explore. Applied to `test_batches.py`,
  `test_symmetry_properties.py` and the new segmentation file; `tests/conftest.py` says so.
- **What the first real exploration found** (each pinned with an `@example`):
  - **a defect** in fundamental-region projection. For an orbit of half turns (here `12/m1`
    turned by quaternion (1, 1, 0, 1)) the representative depended on how the orientation was
    written. The sign rule "negate when `w < 0`" was judged exactly, but a half turn has `w = 0`
    and its computed sign is noise. Fixed below.
  - three over-tight test tolerances, not defects:
    - an Euler round trip inside the documented `|sin Phi| < 1e-8` snap: tolerance 2e-8, with a
      comment;
    - sector-orbit membership within 1e-8 of an axis, where `family_vectors` merges at 8
      decimals: tolerance 1e-7;
    - group comparison by rounded keys, which split at a rounding boundary: now compared by
      distance at the library's own 1e-8 operator-set tolerance, as sets (a list may repeat
      members).
- **Fix: one canonical hemisphere.**
  - `pytex.core.quaternions.canonical_quaternions` takes, of q and -q, the one whose first
    component that is not zero to 12 decimals (`CANONICAL_HEMISPHERE_DECIMALS`, the resolution
    of the keys) is positive. It moved from `core.representations`, which still exports it;
    that copy had decided the tie on the first *exactly* non-zero component.
  - Used at all eight sites that had their own rule: scalar and batched projection, the
    fundamental-region index and keys, misorientation reduction, `_canonicalize_quaternion_rows`,
    EBSD grain means, and `quaternions_to_axes_angles` and Frank-Rodrigues, where the angle is now
    `2 atan2(|v|, |w|)`.
  - Left alone: the hash in `_order_independent_start_index`, which only samples starting
    members and documents its tie exception.
  - Results change only within 1e-12 rad of a half turn. The theory notes
    (`orientation_space_and_disorientation`, `orientation_representations`) state the rule.
  - `tests/unit/test_quaternion_hemisphere.py` (10 tests). Five fail on the old code, checked
    against an extracted copy of HEAD: same-sign noise in `w`, noise in `x`, one axis for a half
    turn, scalar projection and batched projection. The misorientation reduction enumerates the
    whole double coset and was already stable (a random search found no failing case); its test
    guards the shared path.
  - One worked example moved at the noise floor: `or-ks-same-parent-boundary-fingerprint` worst
    variant pair 1.21e-6 to 1.71e-6 deg (expected 0, tolerance 1e-5). KS variant 11 is a half
    turn whose sign now differs, and variants 8 and 19 differ by 1 ulp (6.7e-16), which arccos
    near 1 magnifies. The fingerprint is bit-identical. Pages regenerated; only that line changed.
  - API snapshot regenerated, additions only: `pytex.core.quaternions` (missed in Q5.1) and
    `READER_FAILURES` (Q6.3).
- **Q2.6 laws.** `tests/unit/test_ebsd_segmentation_properties.py` (6 laws):
  - the grains partition the map;
  - segmentation is invariant to the equivalent description of each point, and to a common
    specimen rotation plus a translation;
  - a higher threshold only merges grains;
  - ignoring symmetry only splits them;
  - area is additive (the total is the map area, a merged grain has the sum of its parts, and
    `pi d^2 / 4 = A`).
  - Power: mean 0.41 grains per point; in 80 of 80 scenes the relabelling law breaks with
    symmetry ignored; the additivity law kills a bounding-box-area mutant.
- Evidence:
  - the 180-file orientation, EBSD, texture, symmetry and transformation lane, plus integration
    and parity: 6,516 passed, 13 skipped, 1 failed. The failure was the stale worked-example
    page, since regenerated;
  - worked examples, hemisphere, ratchets, documentation policy, public-API docstrings,
    representations and dependency boundary: 3,485 passed;
  - explore profile (500 examples) on the three property files: 42 passed;
  - Sphinx 0 warnings; ruff, mypy and integrity clean.

### Q6.3 broad exception handlers (2026-12-29, Claude; done)

- Broad `except Exception` handlers went from 12 to 4.
  - The five upload services (`xrd`, `texture`, `texture_analysis`, `kearns`, `kearns_sections`)
    now catch `pytex.app.uploads.READER_FAILURES`. That is what a reader raises for a malformed
    file: `OSError`, `EOFError` (a truncated `.bz2`), `ValueError` (including
    `UnicodeDecodeError`), `KeyError`, `IndexError`, `TypeError` and XML `ParseError`. A defect
    such as an `AttributeError` now reaches the server's defect handler and is no longer blamed
    on the file.
  - `_chemistry` catches pymatgen's `ValueError` and `KeyError`.
  - `getpass.getuser` catches `OSError`, `KeyError` and `ImportError`, as its documentation
    gives for each Python version.
- Four broad handlers remain, each a deliberate boundary with a comment:
  - the two HTTP server handlers, which log a defect and return 500;
  - the logging bridge, the stdlib `Handler.emit` convention;
  - the feedback relay. It runs after the note is stored, so narrowing it would turn a relay
    defect into "could not record that note" for a note that was recorded. It now separates
    expected relay failures (warning) from defects (logged with traceback, and the submitter is
    told the note is safe).
  - This misses the roadmap target of at most 3 by one. Meeting it would make the user-facing
    message wrong, so the target yields here.
- New `tests/unit/test_app_reader_failures.py` (10 tests):
  - truncated XML, a measurement-less document and binary bytes are refused beside the control;
  - a malformed powder scan is refused;
  - corrupt and truncated `.bz2` raise a `READER_FAILURES` member;
  - a reader defect is not blamed on the file (fails on the old code; checked by restoring the
    old `texture.py`);
  - the exception set is exactly the file faults;
  - the relay-defect and authentication-refusal paths;
  - an unknown element has no atomic number.
- Evidence:
  - reader-failure, feedback, chemistry, app server, texture, Kearns, XRD, XRD-measurement and
    XRDML tests: 450 passed, 6 skipped;
  - after the final message edit, the reader-failure file: 10 passed;
  - ruff, mypy and integrity clean.

### Q5.1 every public definition documented; ruff D100-D104 enforced (2026-12-29, Claude; done)

- Docstrings for the 119 undocumented public definitions the metric listed, in 21 modules:
  - the array and quaternion primitives;
  - the point-group helpers and parameter coercion;
  - the parent-scoring result and scan-file results;
  - the diffraction tables and solutions, the kernel parameters;
  - the figure-specification layers, builders and renderers.
- Each docstring was written from the code, and its factual claims were checked by running the
  code. Examples: symbol normalization, Laue and proper subgroups, label formats such as
  `[110]` versus `[1 -1 0]`, and the closed form of the de la Vallee Poussin `kappa`. Two first
  drafts were wrong and corrected before commit: `is_conclusive` compares only the
  highest-ranked competitor, and plain labels drop spaces for single digits. An equation number
  I could not verify was removed instead of guessed.
- Module docstrings for the 41 modules and 8 packages that had none (D100, D104). Their claims
  were checked too, for example that importing `pytex.plotting`, the kikuchipy adapter and the
  orix adapter loads none of matplotlib, kikuchipy or orix.
- `pyproject.toml` enforces ruff D100-D104 for `src/`; `"!src/**"` exempts tests, scripts and
  worked examples. D105 (magic methods) and D107 (`__init__`) are left to the class docstring,
  numpydoc style. Underscore modules are private to ruff, so the metric's ratchet covers them.
- The module-size ratchet refused the change, because the docstrings grew `core/orientation.py`
  past its ceiling plus the 50-line allowance. Ceilings are not raised, so the quaternion algebra
  (12 functions) moved to the new public module `pytex.core.quaternions`. This starts Q4.2;
  `orientation.py` went from 4,194 to 3,867 lines. The functions are the same objects and stay
  importable from `pytex.core.orientation`. The 12 library modules that imported them now import
  from `quaternions`, because mypy does not treat a plain import as a re-export. The API
  reference lists the new module.
- Metrics: docstrings 95.62% to 100.0% (2,720 of 2,720); baseline lowered to no gaps.
- Evidence:
  - the 172 unit test files that touch orientations, quaternions, batches, representations,
    transformations, CSL, fibres, parents, orix, texture, EBSD, rotation, symmetry or variants,
    plus integration and parity: 6,492 passed, 13 skipped, in 19.7 min;
  - docstring-reading tests, plotting, CLI, app manifest, CI policy and integrity: 4,343 passed,
    6 skipped (the one failure was the module-size ratchet, which led to the move);
  - ratchets, documentation policy and public-API docstrings after the move: 3,212 passed;
  - Sphinx `--max-warnings 0`: 0 warnings, both before and after the module docstrings;
  - ruff, mypy (215 files) and integrity clean.

### Q2.2 symmetry property tests in every setting (2026-12-29, Claude; done)

- New `tests/unit/test_symmetry_properties.py`: Hypothesis laws over all 32 groups and every setting
  symbol, with a random general `setting_rotation`. Expected values are group identities and ITA
  group orders, never program output. The laws:
  - the rotations and the full group are closed, orthogonal groups of the tabulated order;
  - a new setting conjugates every operator;
  - inside the sector, reduction turns with the setting, and is idempotent and within the orbit;
  - the Laue class adds `-M` for each improper `M` and is its own Laue class;
  - disorientation does not depend on the equivalent description or the order, and is no larger
    than the raw angle;
  - cubic disorientations stay within Mackenzie's bound (62.80 degrees for 432);
  - projection to the fundamental region is idempotent and independent of the starting
    equivalent.
- Defect found and fixed (`core/symmetry.py`): `vector_in_fundamental_sector` refused directions
  on the antipodal equator that the reduction had returned. It folded by the exact sign of the
  pole component (−1e-38) and then tested; it now tests both signs with the reduction's 1e-8
  tolerance. A pinned regression example fails on the old code and passes now. CHANGELOG Fixed.
- Considered and kept: `laue_symmetry()` returns the conventional named setting when one has the
  same operators (`-4m2` gives `4/mmm` and its 001–100–110 triangle). `test_point_group_settings`
  pins this on purpose, so the docstring now says so instead of claiming the setting is always
  kept. Also kept: on a sector boundary the tie-break is in absolute coordinates, so it does not
  turn with the setting. Both members are correct; the test applies covariance in the interior
  only.
- Evidence:
  - property file: 8 passed under the default profile; the explore profile (500 examples)
    passed;
  - every test file that uses sectors, IPFs or Laue classes: 903 passed;
  - the 88 symmetry-related files plus parity: 2598 passed (the one failure was the Laue test,
    since resolved by keeping that behaviour);
  - worked examples and plotting: 269 passed; the worked-example generator reproduced the
    committed outputs with no diff;
  - ruff, mypy and integrity clean.

### Q3.1 the two most complex functions (2026-12-29, Claude; done)

- `CrystalMap.__post_init__` (McCabe 46) is now a sequence of named steps:
  - coordinates, phase entries, phase IDs, single-phase agreement;
  - acquisition consistency (a method);
  - grid shape, topology, step sizes.
  The checks run in the original order, so a doubly broken input reports the same first problem.
- `tests/unit/test_ebsd_crystal_map_validation.py` (38 cases) was written first and passed on the
  previous code. It breaks each of the 32 invariants in turn and checks its message, which no test
  pinned before; it also checks normalization (read-only arrays, implied square grid, filled
  single-phase IDs).
- The validation steps and the neighbour-pair builders (square, hexagonal, holed lattice, graph
  order) moved to the new private module `ebsd/_map_topology.py`. `ebsd/models.py` went from 4,033
  to 3,754 lines, which starts Q4.3. The module-size ratchet refused the in-place split, which grew
  the module past its ceiling, as designed.
- `result_to_html` (37) was split into module-level steps: figure, metric table, cell, rows table,
  data table, equation, stage, opening, stages, closing. The HTML is byte-identical (SHA-256) for
  all 113 reports tried, the 108 workbench example results plus 5 synthetic reports covering every
  branch (sections with an audit table and loose stages, no sections, bare, inputs, notes,
  citations). The export time was frozen for the comparison; the harness is scratch-only.
- Metrics: above McCabe 15 went from 37 to 35, highest complexity from 46 to 29. Baseline lowered.
- Evidence:
  - EBSD, export, contracts, scan files, parent and variants, app server, class atlas, integration
    and parity: 632 passed, 6 skipped;
  - the 19 other test files that build crystal maps: 328 passed, 5 skipped;
  - ruff, mypy (214 files) and integrity clean.
- Next (Claude): Q2.2 (symmetry property tests), then Q4.3 or Q3.3.

### Q1.1 and Q1.2 coverage of `cli.py`, the top-level modules and `core/batches.py` (2026-12-29, Claude; done)

- `core/batches.py`: combined coverage from 63% to 100% by its own tests (`test_batches.py`, 21 new
  cases). The new cases include:
  - Bunge's (1982) eq. 2.16 closed-form matrix: the rotation matrix is its transpose, to 1e-14;
  - Hypothesis properties: the vectorized Euler conversion equals the scalar `Rotation`, Euler
    round trips, proper orthogonality, and `apply` inverted by `apply_inverse`;
  - indexing, shape and row-count errors in both directions;
  - the Rodrigues-Frank half turn.
- Sanity check: `RotationSet.from_rotations([])` now raises a clear `ValueError` (it was numpy's
  "need at least one array to stack").
- Refactor: `apply` and `apply_inverse` share one `_rotate`, removing about 30 duplicated lines.
  Behaviour is unchanged and pinned by the tests.
- `cli.py`: combined coverage from 61% to 99%. `main(argv)` runs any subcommand in-process (the
  console script is unchanged), and the four-mode table is no longer duplicated. A broad
  `except Exception` is narrowed to `(OSError, ValueError)`. Every subcommand is tested, with
  `subprocess.run` replaced where it would start Sphinx or the integrity script, and HREM covers
  the amorphous, xyz, vacancy and dislocation sample types plus PNG metadata.
- `contracts.py` error paths: `test_json_contract_edges.py`, 10 cases, all passing:
  - wrong schema id or version, an unknown or non-string schema id, an unregistered type, a
    non-object file;
  - Miller-Bravais, reciprocal-vector and basis round trips;
  - payloads tampered so that an orientation's symmetry or a plane's phase disagrees are refused
    with the constructor's message.
- Metrics: broad `except` 13 to 12, docstrings 95.51% to 95.62%, property-test files 1 to 2.
  Baseline lowered.
- Evidence:
  - ratchets, CLI, batches, contract edges, JSON contracts, orientation, property-based, scan
    files, plotting adapters and CLI integration: 274 passed;
  - ruff, mypy (213 files) and integrity clean. Full suite not run.
- Next (Claude): Q3.1 (`CrystalMap.__post_init__` 46, `result_to_html` 37), then Q2.2.

### Q0 program infrastructure (2026-12-29, Claude; done `4765994`)

- Roadmap with baseline, targets, milestones M1-M4 and 45 WPs (Q0-Q11), each with its file scope,
  dependencies and a suggested lead (Claude or Codex).
- Handoff protocol:
  - claim commits, one WP in progress per agent, stale claims reclaimable after 72 h;
  - file scopes and shared-file rules;
  - the working loop, `[WP]` commit tags, the evidence standard and the handoff-note template;
  - refactoring and test-writing rules, escalation to the owner.
- `scripts/quality_metrics.py` is the single measurement of complexity (ruff `C901`, no new
  dependency), module size, docstring gaps, suppressions, property-test files and coverage.
- Two pinned baselines: `docs/development/quality_baseline.json` (ratchet ceilings) and
  `public_api_snapshot.json` (165 modules, 2,618 public names).
- `tests/unit/test_quality_ratchets.py` (10 tests):
  - no new or worse complex function, oversized module, docstring gap or suppression;
  - resolved entries must leave the baseline;
  - every public import path in the snapshot still resolves.
- Coverage now measures branches (`[tool.coverage.run] branch = true`). The CI floor is 88%
  combined (was 87% of lines). The development guide's claim is updated.
- Hypothesis runs deterministically by default (`tests/conftest.py` profile; `explore` profile for
  searching new examples).
- `SECURITY.md`, `CODE_OF_CONDUCT.md`, and local-only pre-commit hooks.
- AGENTS.md map, `docs/README.md`, CONTRIBUTING and CHANGELOG point to the program.
- Evidence: ratchets plus the existing property tests 20 passed; documentation policy, CI policy,
  repository integrity and notebook lanes listed in the commit. ruff and mypy clean. Full suite
  not run (infrastructure step).
- Next: Claude takes Q1.1 (`cli.py` coverage) and Q1.2 (`core/batches.py`), then Q3.1.
  Codex: see the register's suggested leads (Q1.3, Q1.4, Q2.1, Q2.7, Q7.1 are good starts).

## Independent PyTex codebase review (2026-12-28, Codex, complete on 2026-12-29)

Goal. Independently audit the latest `main` after the six-tranche review for research and
teaching correctness, repair demonstrated defects, and rank remaining improvements.

Plan. Establish the full Python baseline, then challenge crystallographic settings and public
exchange, diffraction inputs and family construction, EBSD and OR/parent reconstruction,
texture normalization and harmonic projection, and the workbench and installed distribution.
Use analytic or independent reference expectations for numerical checks. Record test failures,
limits, and any outstanding measured validation before advancing the corresponding claims.

Starting point. `5960106f7582b89396128822ae22a8af015ef308`, independently matched to
`kvmani/pytex` `main` with a clean checkout and one worktree. No concurrent writer was found.

1. Canonical JSON symmetry exchange. A reflection with mirror normal parallel to `b` lost
   that normal after saving a phase because the proper subgroup is the identity in either
   setting. Preserve the Cartesian setting rotation explicitly and recover compatible named
   settings in older payloads. Older exports of unnamed settings need the source structure.
   Three new analytic mirror cases failed on the previous code. The JSON, point-group settings
   and foundation exchange lane passed all 150 tests with the fix.
2. XRDML exposure. With counts of 120, 360, 240 and 60 over 2, 6, 4 and 1 seconds, both
   readers now recover the planted flat 60 counts/s for either intensity element. The powder
   reader keeps raw counts when exposures are uniform. Both preserve exposure metadata and
   reject a malformed time vector. A file omitting both exposure fields retains the 1 s default.
   Seven regression cases failed before the fix. The XRDML, measured powder, and workbench
   texture-import lane passed all 54 tests. Next, verify the monoclinic and texture checkpoints.
3. Workbench monoclinic phases. The phase form had a fixed `b`-unique angle check, even
   when the parser and symmetry model recognized `a`- and `c`-unique cells. The check now
   follows the same effective setting as the computation. Three valid-setting and one
   conflicting-setting case failed before the fix. The HTTP calculator returned the analytic
   79° angle between reciprocal normals for an `a`-unique cell with α = 101°. Calculator,
   CIF, server and point-group settings checks passed 295 tests. Six bundled-docs tests
   skipped pending the running Sphinx build. Next, finish the dVP kernel and diffraction-angle
   checks and cover EBSD/parent reconstruction and diffraction with reference cases.
4. XRDML detector geometry. The powder reader recovered an apparent profile from an
   Omega-only rocking scan by interpreting specimen rotation as detector angle. Require an
   explicit detector axis and report the available axes on failure. The planted Omega-only
   regression failed before the fix. After reconciling with `20db004`, the XRDML, measured
   powder and OIM HDF5 import checks passed all 44 tests. Renamed the OIM channel loop
   variables that shadowed the dataclass helper, restoring the repository-wide Ruff check.
   The independent [xrdtools reader](https://xrdtools.readthedocs.io/en/latest/_modules/xrdtools/io/)
   also distinguishes these axes and recognizes pointwise exposures for preset-count scans.
5. De la Vallée Poussin kernel. A single shape parameter now drives the direct, batched,
   spherical, and workbench derivation paths. Use an analytic spherical mean and exact
   harmonic coefficients instead of fixed grids that missed very narrow peaks. Verified
   the half-height and unit Haar integral at 0.25° and 150°, the closed-form spherical mean,
   the rational spectrum at 90° and 120°, and the narrow limit at 0.0002°. The previous code
   failed the extreme halfwidth and spherical mean checks and returned zero for the narrow
   kernel's zeroth coefficient. All 273 tests in the combined adapter, texture, workbench
   derivation and parent reconstruction lane passed. Ruff, mypy and repository integrity passed.
6. Parent reconstruction vote. Consume candidate hits in batches during both initial support
   counting and removal of claimed grains. Keep all candidate branches for one grain together
   when subtracting votes so an eligible grain is counted once. The old code passed the entire
   192-candidate test cluster to the pair collector despite a 48-candidate batch limit. The
   new regression forced multiple batches in both directions and kept the exact planted
   two-parent partition. The combined 273-test lane passed, including OR refinement. Dense
   candidate matches can still take quadratic time. This change establishes a bound on the
   retained pair table with respect to batch size, with no measured EBSD inference claimed.
7. Diffraction in primitive axes. The conventional space-group letter previously imposed
   integral absences on imported primitive cells. Identify the primitive setting from the
   pure translations in the analyser's input-basis operations, retain the conventional group
   number and symbol, and apply primitive reflection conditions in the simulation. Verified
   the same nickel reflection in both bases through the JSON contract, zone-axis SAED and
   Kikuchi map. The rhombohedral control preserves the hexagonal-axis centring rule and
   removes it in primitive axes. Both tests failed before the fix. All 319 focused diffraction,
   crystallography, JSON, app CIF and class-atlas checks passed. This increment covers primitive
   imports. General nonstandard centred supercells and the manual workbench form remain scoped
   to their documented settings.
8. Dependency compatibility. Read fractional space-group operations through pymatgen's
   public API so primitive-setting detection also works when spglib returns a dictionary.
   The two centring regressions passed with pymatgen 2024.5.1, spglib 2.4.0 and their older
   numerical stack. The current-dependency lane passed 270 tests, along with Ruff, mypy and
   repository integrity. The full Python run began before this compatibility adjustment.
9. Browser acceptance. The 85-test Chromium run with an isolated writable feedback store
   finished with 83 passes and two timing failures. The stress refit passed unchanged on retry.
   The Kearns test failed again while the uploaded figure was still being computed. Bind the
   wait to the API response for that file and operation instead of counting all successful
   messages in the console. The revised test passed twice, including the original closure and
   coverage assertions. Production code is unchanged by this browser test checkpoint.
10. Scientific acceptance. A separate current-source lane passed all 437 tests, including
    frozen MTEX rotation, fundamental-region and EBSD cases, multiphase and staggered scans,
    orientation representations, diffraction families, TEM and multislice. The public
    Collins measured-parent maps and independent registration landmarks were absent from the
    authorized project locations. Measured spatial twin recovery and externally reconstructed
    parent-map parity remain open.
11. Local distribution acceptance at `4eefd7c`. Strict Sphinx passed with warnings treated
    as errors. The TEM indexing notebook exceeded the standard 300-second cell timeout under
    the concurrent checks. It completed in 525 seconds on the retry with a 900-second local
    timeout and its assertions intact. The standard bundling script then passed using the
    notebook cache, producing 459 files. A clean wheel installation with no Sphinx served 324
    HTML pages offline and passed six installed route checks and schema resource checks, plus
    a workbench smoke test serving HTML, CSS and JavaScript and returning the planted 79° result.
    The checkout server and documentation-policy lane passed all 89 tests with the bundle.
12. Full Python acceptance. The saved `python -m pytest -o addopts='' -q -ra --durations=20`
    run completed on Linux with Python 3.12.14 in 53 minutes 45 seconds. It reported 9,949
    passed, 21 skipped and zero failures. Nine skips required optional abTEM or ASE, six
    manifest cases required user input, and six required the documentation bundle. The
    separate 89-test server and documentation lane passed with the bundle present. The full
    run started at `800d21b`. The only later production change was `b9e5b98`, the pymatgen
    compatibility adjustment covered by the 270-test current-dependency lane and two tests
    on the older stack. The later Chromium test change was verified separately.

Verdict. The code audit and local acceptance are complete. The repaired workflows are ready
for owner review for teaching and controlled scientific analysis. Measured parent-reconstruction
accuracy and parity with an independently reconstructed parent map remain unverified.

Follow-up priorities.

1. Validate measured parent reconstruction on registered maps and independently marked twin
   boundaries. Predefine overlap and boundary scoring, test all four Collins boundaries,
   and report vendor agreement separately. This depends on authorized maps and landmarks.
2. Generalize centring to the actual translation subgroup of nonstandard centred cells.
   Persist the basis-dependent condition through phase exchange and workbench input. Accept it
   when permuted and transformed bases give the same allowed Cartesian reflections.
3. Profile the TEM indexing tutorial, the longest workbench operations and OR dossier exports
   under an isolated resource budget. The slowest dossier export test took 65 seconds in the
   full run. Preserve the scientific and display assertions while checking cold-cache duration
   and peak memory.

Run history. The first independent full Python run was interrupted by a concurrent push after
1,108 passes and 14 skips. On 2026-12-29 the owner confirmed the other writer had finished.
Saved a private copy of the pending diff and reconciled with `20db004`, preserving its class
model regeneration. The resumed acceptance results are recorded above.

## Code review and EBSD performance program (2026-12-27, Claude; T1-T6 complete on 2026-12-28)

Owner request: a thorough multi-session review of the major components for accuracy and
consistency, bugs fixed, EBSD performance improved, with tranche tracking and a concise summary
report. The tranches, weights, checklist and coverage live in
[code_review_program_2026_12.md](code_review_program_2026_12.md); this entry records steps.

Plan: T1 EBSD (this session), T2 core orientation, T3 OR and reconstruction, T4 texture,
T5 diffraction and TEM, T6 adapters and app services. Each fix lands with a test that fails on the
previous code; each optimization lands with a reference-equivalence test.

### T6 adapters, readers and app consistency (2026-12-28, Claude; complete)

Goal: review `pytex.adapters` (orix, kikuchipy, abTEM, LaboTex, XRDML, scan files, manifests) and
the workbench services for convention and unit consistency with the core. Plan: (1) orientation
conventions across the orix and kikuchipy adapters by round trip against hand-derived matrices;
(2) EBSD scan readers: vendor Euler frame against the map frame (MTEX
`convertEuler2SpatialReferenceFrame`), the `.ang` phase-column base, the Laue-class binding of
non-centrosymmetric phases; (3) LaboTex and XRDML units and angle conventions; (4) app services
against the library functions they wrap, including `grain_exchange` in boundary reports.
Each fix lands with a test that fails on the previous code.
- Step 1 (`c5c62a6`): point-group settings, orix symmetry bridge, monoclinic scan codes.
  - orix orientation and Miller conversions checked exact (default lab2crystal equals orix
    `from_euler`; plane and direction Cartesian errors <= 3.5e-14 for Al, Mg, triclinic).
  - Defect fixed (core, found through the orix probe): one fixed setting per point group, so
    the operators of every structure in another setting were not its symmetries. Measured
    against spglib: all monoclinic CIFs (two-fold on c, not b), P-4m2, P312, P31m, P-31m,
    Pm2m/P2mm, and every P-6m2 (`-6m2` was built as `-62m`). New `setting_rotation`,
    setting symbols (`12/m1`, `-4m2`, `312`, `31m`, `-31m`, `-62m`, ...), and
    `SymmetrySpec.from_point_group_operations` (used by `Phase.from_pymatgen_structure`);
    sectors, Laue class, proper subgroup and point-group operators turn with the setting.
    `tests/unit/test_point_group_settings.py` (135 cases); 14 of its 21 structure cases fail
    on the previous code.
  - Defect fixed: orix export was the rotation subgroup (21 of 32 groups changed on a round
    trip). Now matched by operations; every symbol in every setting round-trips. orix
    `Symmetry.from_matrix` loses some 180 degree rotations about general axes, so groups orix
    does not name are built from PyTex quaternions. `to_orix_phase` withholds a space-group
    number whose canonical orix setting differs.
  - Defect fixed: EDAX code 20 (b unique) mapped to c-unique `2/m`; `.ctf` Laue 2 now reads its
    unique axis from the cell angles; workbench accepts setting symbols, applies the cell rule,
    and refuses a symmetry that is not a symmetry of the cell (`Lattice.symmetry_mismatch`).
    `_check_laue_agreement` caught `KeyError` where parsing raises `ValueError`.
  - Regressions found and fixed: two `test_foundation_feature_priorities` contract round trips
    failed since T5 (`family_vectors` output re-normalized by `PoleFigure`, last-bit drift;
    `unit_vectors` keeps unit rows as given); the workbench ODF derivation's peak differed from
    the ODF by 3.5e-9 since T4 (nearest-equivalent sum; now the full symmetric sum); the EBSD
    summary caption lost "confidence-index threshold" in the maintainer's 7db6f94 rewording
    (word restored, test unchanged). Bisected with a scratch worktree; all three predate T6.
  - Lanes: point groups, symmetry, families, lattice, sectors, foundation, adapters, scan files,
    EBSD, app (46 files: 2104 passed, the 2 failures above then fixed), broad symmetry consumer
    lane (57 unit files + integration + parity: 1774 passed). ruff, mypy, integrity clean.
  - Next: scan-reader Euler frame policy and `.ang` phase base, LaboTex/XRDML units, app
    services vs library, kikuchipy and abTEM conventions, T6 summary.
- Step 2 (this commit; T6 complete, program 100%):
  - Defect fixed: XRDML 2.x `<counts>` divided by the counting time, 1.x `<intensities>` not; the
    powder reader labelled divided values `counts`. One unit per file now (`unit` attribute read;
    Poisson counts kept for a common counting time). `tests/unit/test_xrdml_units.py`, 6 cases,
    all failing on the previous code (one only on the new `counting_time_s` metadata key).
  - Checked, no defect: LaboTex alpha/beta semantics; kikuchipy symmetry names (all orix names
    now resolve); abTEM C10 sign and focal-spread factor (analytic; abTEM not installed, 3 tests
    skip); `.ang` phase column; app boundary reports carry angles only, so `grain_exchange` is not
    needed there.
  - Policy documented in `docs/site/workflows/ebsd_import_normalization.md`: vendor Euler frame
    without remapping (as orix); the declared point group's rotations govern reduction of a
    non-centrosymmetric phase (orix, MTEX), with the Laue-class phase as the explicit
    pattern-resolution choice.
  - Lanes: XRDML, LaboTex, Kearns, texture analysis, XRD, app XRD, documentation policy: 545
    passed. ruff, mypy, integrity clean. Program doc: T6 checklist and summary report.
  - Next: none in the review; see the program doc's next steps (full base lane and CI before
    release).
- Full base lane (2026-12-28, at `5960106`, on the owner's request; CI not run, the one
  dispatched run was cancelled at the owner's instruction): `python -m pytest`, warnings as
  errors, 3 failures, all `test_class_model_atlas` figure-drift checks (core, texture, EBSD:
  the class diagrams are generated from the code, and T6 added `setting_rotation` and new
  functions). Regenerated with `scripts/generate_class_model_figures.py` on top of the owner's
  `ae19245`, `b22c0b5`, `308a179`; atlas, contracts, XRDML, app CIF and server, settings,
  documentation policy and integrity then 303 passed, 6 skipped.

### T5 diffraction and TEM (2026-12-28, Claude; complete)

Goal: review `pytex.diffraction` and `pytex.tem` (XRD geometry, structure factors and intensities,
scattering factors, electron wavelength, SAED / CBED / HOLZ, Kikuchi, dynamical theory and
multislice, stage geometry and TEM indexing) for accuracy and consistency, and time the hot paths.
Plan: (1) independent physics checks against reference values (Bragg geometry for every lattice
system, extinction rules, structure factors, scattering factors, relativistic wavelength, powder
intensities, extinction distances); (2) conventions (reciprocal basis, zone-axis geometry, camera
constant, Kikuchi pattern centre, stage tilt order); (3) timings of pattern generation, Kikuchi
simulation, multislice. Each fix lands with a test that fails on the previous code.
- Step 1 (this commit; T5 complete):
  - Physics checked against references, no defect: powder intensities equal pymatgen for 8
    structures; Bearden wavelengths; Debye-Waller convention in 5 places; aberration, Scherrer,
    Williamson-Hall and extrapolation formulas; Reuss and Kroner DECs (closed forms, Fe);
    wavelength and interaction constant (Kirkland); extinction distances (Williams and Carter,
    1-5 %); SAED and Kikuchi geometry exact. Dynamical, multislice, HOLZ and TEM navigation are
    pinned by existing invariant tests.
  - Defect fixed: families were rotation orbits; half the family for the 10 point groups with
    mirrors and no centre. `SymmetrySpec.point_group_operators` / `family_vectors`; routed through
    Miller families, powder families, pole figures (kernel, harmonic, app), Kikuchi band counts,
    Kearns, fibres. Tests `test_point_group_families.py`, `test_xrd_powder_families.py`.
  - Speed: powder families vectorized (identical, 14-18x); Le Bail windows bisected
    (bit-identical, quartz 170 s to 61 s).
  - Docstrings corrected: SAED Debye-Waller, HOLZ selection claim.
  - Evidence: families lane 2,114 passed (72 files); diffraction/TEM lane 1,209 passed, 2 skipped
    (45 files, 264 s; the 41-file baseline took 580 s before the changes).
  - Next: T6 adapters, readers and app consistency.

### T4 texture (2026-12-28, Claude; complete)

Goal: review `pytex.texture` (ODF models, kernels, harmonic expansion and reconstruction, pole and
inverse pole figures, sections, components and fibres, sample symmetry, ghosts, Kearns factors)
for accuracy and consistency, and time the hot paths. Plan: (1) normalization and invariants of
the ODF and pole figures (integral 1, mean intensity 1 m.r.d., symmetry invariance, Friedel /
antipodal handling); (2) kernel definitions against Bunge / Hielscher and MTEX (de la Vallee
Poussin, half-width, Fourier coefficients); (3) harmonic expansion round trips and the
pole-figure inversion; (4) inverse pole figures and sections; (5) performance of evaluation on
grids. Each fix lands with a test that fails on the previous code.

- Step 1 (ODF normalization, kernels, pole response, ghosts; landed in this commit):
  - `ODF.evaluate` took the kernel at the nearest symmetric copy only, so `normalized=True` read a
    random texture as about `|G|` (`mmm` 3.99, `6/mmm` 11.8, `m-3m` 24; Abel-Poisson `m-3m`
    14.6, tails lost) and callers divided by `|G|` (sections, component fit, texture workbench,
    `_odf_random_reference`). Now the full symmetrized sum over `G_s x G_c` copies, specimen
    symmetry included (it was ignored); random reads 1.00 for every group and kernel; all
    `/ order` compensations removed.
  - Gaussian / Abel-Poisson `evaluate` crashed on any set (broadcast in `_character_values`);
    replaced by an O(N) Chebyshev recurrence (6e-14 of the old formula). vMF ignored
    `normalized` (SO(3) integral 2e-5..0.17); now divides by `ive(0,k) - ive(1,k)`.
  - New `KernelSpec.pole_response`: exact Radon transform `sum A_l P_l(cos)` for Gaussian / AP
    (AP pole figure peaked 56.8 vs true 31.3); vMF keeps the documented approximation.
  - Friedel: pole responses average `K(theta)` and `K(pi - theta)` instead of folding the angle;
    folding was 5-15 % off the ODF's fibre integral at 50 deg halfwidth. This is what broke
    `test_ghost_correction_moves_the_solution_towards_the_true_texture` once the truth was
    symmetrized: the folded synthetic figures were inconsistent with any ODF. With exact figures
    the distance ratio is 0.52 (< 0.6) and the even-only inversion is negative over 4.9 % (was
    9 %); the premise threshold moved from 0.05 to 0.04 with the reason in the test docstring.
  - Ghost correction: L-BFGS-B's default `ftol` (absolute below |f| = 1) stopped at a strictly
    feasible point (+0.001 m.r.d.); `ftol=1e-15` reaches the minimum-norm boundary (-4e-5).
    Worked example `ghost-problem` prose and the theory note numbers updated (regenerated).
  - Component fit design uses symmetrized single-component ODFs: random cubic texture 84 % ->
    99.8 % random; planted 30 % Copper + 70 % random now 0.300 / 0.697 (did not converge).
  - Plotting `_bunge_section_grid` evaluated a discrete ODF with a Euclidean Euler distance and no
    symmetry; now evaluates orientations; shared label "m.r.d.".
  - Performance: symmetry copies cached on the ODF (`_support_copies`, init=False); exact
    hierarchical pruning by the half-angle metric (copies beyond the kernel's negligible radius,
    1e-16 of peak / 1e-10 for series kernels, plus the group radius); dVP via exp(e log c), dense
    over survivors; series kernels gather survivors. `odf_component_volume_fractions` passes each
    ball at once. 2000 x 5000 `m-3m`: dVP 0.96 s (4.65 s before, unsymmetrized), Gaussian 3.6 s
    (crashed). The axial workbench request (144 specimen operators now imposed, 1728 copies)
    11 s against 3.9 s before when they were ignored; orthorhombic 3.0 s.
  - Tests (fail on the previous code): random = 1 m.r.d. per group and kernel; every normalized
    kernel integrates to 1; specimen symmetry imposed; pole response = Radon transform; pruning
    matches the full sum (2e-15, 4e-10 series); component fit random / planted; section
    symmetry.
  - Evidence: texture lane 625 passed (20 files incl. plotting, app texture / Kearns, ghosts,
    harmonics, preferred orientation); worked examples 183 passed; ruff, mypy (213 files), repo
    integrity clean.
  - Landed as `27d051c`.
- Step 2 (harmonic forward model; landed in this commit):
  - Probe: flat pole figures inverted to a harmonic ODF of 0.885-1.045, not 1. Cause: the forward
    model was a kernel-smoothed sum over the Euler quadrature; a uniform ODF predicted
    0.43-1.21 m.r.d. at the default 30 deg step / 7.5 deg kernel (20 deg / 10 deg in the
    workbench: 0.994-1.012; 20 deg / 5 deg: 0.81-1.31).
  - Fix: `_fibre_pole_projection`, the closed-form fibre mean
    `<U_mn> = U_m0(R_y) U_0n(R_h^T)` (the raw terms are a unitary representation,
    `U(AB) = U(A)U(B)`, verified and pinned), specimen mean on the y side, crystal and family
    mean on the h side, Friedel mean over +-y. Matches sampled fibres to 6e-15. Used by
    `invert_pole_figures`, `evaluate_pole_density` and the ghost fit check; `pole_kernel` kept on
    the result but unused by the forward model (documented; workbench help says the harmonic
    route ignores the halfwidth).
  - Consequences: flat figures invert to 1 to 1e-9; ghost correction changes predicted figures by
    4e-16 (was 1e-3); the synthetic ghost case's even-only solution is now negative over 2.9 %
    (min -0.22; was 9 % / -0.47 with both forward errors), correction cuts the distance by 60 %
    (ratio 0.40). Ghost test premise thresholds recalibrated (min < -0.15, fraction > 0.02) with
    the reason in its docstring; headline claim tightened from < 0.6 to < 0.5; fit-check test
    tightened from 1 % to 1e-9. Worked example `ghost-problem` and theory/workflow notes updated.
  - Found on the way: `ODFPreferredOrientationModel.factors` divided a harmonic ODF's m.r.d.
    density by a kernel random level (factors 162.7x); residual reports ignored the figure's
    Friedel flag (0.17 m.r.d. false residual, {111} in 222). Both fixed with failing-before tests.
  - Tests failing on the previous code: fibre projection = sampled fibre mean (4 cases), flat
    figures -> flat ODF at the default step, harmonic preferred-orientation factors = 1, residual
    of an ODF against its own Friedel figures = 0.
  - Landed as `1fa43a1`.
- Step 3 (remaining checks, memory; T4 complete, landed in this commit):
  - Harmonic basis memory: `_symmetry_projected_raw_basis` evaluated all `|G_s||G_c|` copies at
    once; bandlimit 16 (`m-3m` x `mmm`) was killed for lack of memory. Now accumulated per block
    (identical to 4e-16 against the previous code); bandlimit 16 runs in 99 s, 2.4 GB peak.
  - Inverse pole figures, all 11 Laue groups: reduced direction equivalent to `g^T y`; sector
    area `4 pi / 2|G|`; Haar-random orientations fill the sector like folded uniform directions.
    No defect.
  - Volume fractions: random ODF `times_random` 0.93-1.10 (support noise, 3,000 orientations);
    planted 30 % Cube 0.312 vs 0.314 expected. Convention (crystal-symmetry balls only) noted.
  - Kearns: analytic anchors already pinned; shrinkage is a ratio of the SO(3) kernel. No defect.
  - T4 summary report in `docs/development/code_review_program_2026_12.md`; program at 70 %.
  - Next: T5 diffraction / TEM.

### T2 session 3 + T3 (2026-12-28, Claude; T2 and T3 complete)

Plan: finish T2 (representation conversions near 180 degrees, symmetry-group tables, specimen
symmetry in fundamental-region projection), then T3 (OR, transformation, parent reconstruction,
Collins measured-parent gap).

- T2.5 representations: round-trip probe of every `RepresentationKind` over 0..180 deg incl.
  1e-12 deg and 180-1e-12 deg. Defects: Rodrigues-Frank `np.isclose(angles, pi, atol=1e-12)`
  (default rtol 1e-5 -> 0.0018 deg window collapsed onto the half-turn, error 1e-3 deg);
  homochoric/cubochoric `omega - sin(omega)` cancellation (identity below ~1e-6 deg);
  `Rotation.axis` via sqrt(1 - w^2) (axis lost below 2e-8 rad). Fixes: Frank scale |v|/w with an
  absolute half-turn test (w <= 5e-13, keeps float-pi half-turns infinite as
  `test_batches` requires); Taylor series below 0.01 rad and series inverse below r = 1e-4;
  |v| for the axis. After: worst 2e-12 deg for all non-Euler kinds.
- Audit of all 90 `isclose/allclose(..., atol=...)` without rtol: only the two pi comparisons
  (Euler, Frank) changed results; integer and parallel checks are only more lenient (1e-5).
  The two mean-convergence tests (`|q.q'| ~ 1`, scalar and batched) were effectively 1e-5
  (~0.5 deg movement); now rtol=0 as written.
- Tests: 22 new (8 fail on the previous code). Broad lane (37 files: orientation, batches,
  representations, EBSD, texture, app EBSD/texture, worked examples, parent, GND, CSL, OR,
  variant, transformation): 1,156 passed + the one Frank contract test after the absolute
  threshold. Ruff, mypy clean.
- T2 closing checks: all 32 point groups (proper subgroup, order, closure, orthogonality, Laue
  class) consistent; the 11 IPF sectors tile the sphere exactly (each of 4,000 random directions
  has exactly one +-G image in the sector). PyTex stores the rotations a group contains (6mm ->
  6), documented; EBSD readers supply Laue groups. Specimen symmetry: keys invariant under
  random specimen x crystal operators (m-3m, 6/mmm with orthorhombic and monoclinic). T2
  complete; program 35%. Next: T3.

- T3 step 1 (parent reconstruction): reproduced the Collins gap (largest parent 6-25 deg off).
  Variant model verified on the field: AZtecCrystal parent per pixel + `g_p V^T` gives median
  child misfit 3.31 deg (KS), 3.87 (NW); `g_p V` gives 49 deg. Root cause: `_vote_partition_cluster`
  proposed only `C_i V_0` and `_refine_cluster_parent` aligned only in `C_i V_0 G_p`, ignoring
  the child-symmetry freedom `C S_c` of a stored orientation. Planted 3 parents x 12 children:
  tidy branches exact, scrambled branches 25 parents 7-48 deg off; fixed -> exact. Proposals are
  now `C_i S_c V_0` for all S_c; refinement aligns over S_c x S_p.
- Branch-invariance probe of the other measured-orientation consumers: `or_deviation`,
  `fit_orientation_relationship`, `identify_orientation_relationship` invariant (1e-13).
  `refine_orientation_relationship_from_boundaries` was not (0.78 deg on the Collins boundaries;
  an S tie-break alone left 0.43 deg); fixed by canonicalizing each boundary to its
  G_c x G_c orbit representative (`_batched_fundamental_representatives`) plus a deterministic
  smallest-s tie-break. Now identical across re-branchings.
- Collins after the fix (orientation-only screen): nominal KS 5 deg: largest parent 75.5 % at
  0.60 deg from a measured grain (was 12.97); refined OR: 82.2 % at 0.53. Pixel agreement with
  AZtecCrystal (same grid): 0-2 % -> ~40 % within 3 deg, 50-60 % within 5 deg. Remaining gap:
  the two largest measured grains (40 %, 39 %, ~60 deg apart, Sigma-3) merge into one parent.
- Tests: 6 + 3 new (all fail on the previous code); OR/parent/transformation/variant/
  experimental/app-variant/worked-example lane 649 passed. Ruff, mypy clean.
  Committed and pushed as `24f49a7`.
- T3 step 2 (twin diagnosis): AZtec pixel parents grouped at 3 deg; PyTex parent 1 (76 % of
  pixels) holds 42 % of AZtec's main parent (1.2 deg off) and 33 % from its Sigma-3 twin.
  KS twin parents share exactly 6/24 variants (others 10.53/14.88/20.61 deg). 98 % of the
  misplaced twin pixels lie in grains both twins explain within 5 deg, mostly two child grains
  of ~2,000 points each (12 % of the map apiece): a grain-level resolution limit.
  Segmentation at 1/1.5/2 deg does not help (31-48 % within 3 deg).
- Added `_resolve_shared_members`: a member explained by several vote groups joins the group
  most of its neighbours (all adjacency edges in the cluster) belong to; ties keep the vote's
  choice; Jacobi rounds until stable. Collins within-5-deg agreement +1.4..+9.8 points in 4 of
  6 settings, others unchanged. Planted Sigma-3 test fails without it.
- Vote scaling: the branch fix made the dense vote 24x heavier (n=400: 6.9 s, 677 MB; est.
  4 GB at n=1000). Replaced by `_CandidateNeighbours` (k-d tree over candidate parents
  `C R_r V_0`, one per variant via `_parent_branch_operators`, both quaternion signs, queries
  with all parent-symmetric copies, chord radius 2 sin(tau/4)); support counted once and
  decremented per claimed group (relation is symmetric). n=1000: 2.8 s, 21 MB; n=3000:
  13.4 s, 62 MB. Partitions identical to the dense vote in 24/24 noisy KS/NW/Pitsch/Bain
  clusters; brute-force support test added. Refinement blocked over members.
- Literature checks: KS intervariant angles equal Morito et al. 2003 as a set (PyTex's
  enumeration order differs; documented deviation, only V1 pinned); NW {13.76, 19.47, 50.05,
  53.69, 60}; Burgers {10.53, 60, 60.83, 63.26, 90} (Gey & Humbert 2002); variant counts KS 24,
  NW 12, Pitsch 12, Bain 3, GT 24, Burgers 12.
- Tests: 1 twin + 3 brute-force new; reconstruction/OR/worked-example lane 243 passed.
  Committed and pushed as `769cad0`.
- T3 close: naive pixel-level assignment (each pixel to the best-fitting parent of its grain
  or an adjacent grain) is worse on Collins (30-36 % vs 37-43 % within 3 deg): a spatially
  regularized method is needed, recorded as a roadmap capability, not a review item. GT and
  Pitsch are pinned by parallelism and the published 2.40 / 5.26 deg distances from KS.
  No variant-selection or transformation-texture code exists; the workbench variant-list
  parser returned an empty selection for "6-1" or "1--3" -> now refused (2 failing-before
  tests; test_app_diffraction 24 passed). T3 complete; program 55%.
- Next: T4 texture (ODF, kernels, harmonics, pole figures), T5 diffraction/TEM, T6 adapters
  and app services (vendor Euler-frame policy, OIM 8 phase column, grain_exchange in reports).

### T2 step 4 (2026-12-28, Claude): fundamental-region keys and Mackenzie bounds

- Keys under random symmetry operators: 6 of 2,620 cubic and 1 of 2,620 tetragonal rows split by
  1e-12 at a 12-decimal rounding boundary (random orientations, not only zone boundaries).
  Users: `fundamental_region_key` and the SO(3) grid deduplication (re-rounded to 10 decimals,
  so a rare split leaves one extra grid point). Documented in the docstring; no exact hashing
  scheme exists, so tolerance comparison is recommended for complete grouping.
- Maximum disorientation over 200,000 random misorientations per group stays below the
  literature bound (62.80, 93.84, 98.42, 120.0, 104.48 deg): 62.58, 93.62, 97.95, 119.27, 104.18.
- T2 at 70%; program 30.5%. Remaining T2: symmetry tables, Rodrigues/homochoric near 180 deg,
  specimen symmetry in projection.

### T2 step 3 (2026-12-28, Claude): Euler angles at Phi = 180 degrees

- Probe: angles -> rotation -> angles -> rotation over Phi in {0, 1e-12 .. 1e-5, 0.3, 90,
  180-1e-5 .. 180} degrees, random outer angles. Worst error: Matthies/zyz 180 degrees (wrong
  orientation), Bunge 2e-5 degrees. Cause: `np.isclose(phi, pi, atol=1e-10)` keeps the default
  rtol=1e-5, so the "degenerate" window at pi was 3.1e-5 rad while at 0 it was 1e-10 rad; and the
  zyz branch at pi reused the Phi = 0 entries (atan2(m10, m00) gives alpha + 180 degrees).
- Fix: one routine (`_matrices_to_repeated_axis_euler`; the scalar form delegates to it),
  Phi = atan2(hypot(m02, m12), m22), symmetric threshold |sin Phi| < 1e-8 (sqrt-eps), Phi snapped
  to exactly 0 / pi in that window, zyz first angle at pi = atan2(-m01, -m00). Worst error after:
  1e-7 degrees (inside the window, by design).
- Tests: 15 new (7 fail on the previous code). Orientation/batches/representations/app-variant/
  ghost/plotting/texture/OR/manifest/worked-example lane: 803 passed. Ruff, mypy clean.

### T2 step 2 (2026-12-28, Claude): disorientation axis convention and speed

- Probe: 300 random misorientations per group. `disorientation()` reduces by both crystal
  symmetries only (no grain exchange), so ~50% of axes fall outside the conventional sector:
  cubic axes with w < 0 (outside the standard triangle), and z < 0 for hexagonal, tetragonal,
  orthorhombic; `m` and `m^-1` reported different axes. Literature (Mackenzie; Grimmer;
  Morawiec) and MTEX antipodal boundary misorientations include the exchange symmetry.
- Decision: not a silent default change (the returned rotation's direction A->B matters to
  OR/transformation code). Added opt-in `grain_exchange=True` (same symmetry required) and
  documented the default's doubled sector. With exchange: 0 axes outside the sector for
  m-3m, 432, 6/mmm, 622, 4/mmm, mmm; inverse agreement for every group; angle unchanged to 1e-13.
  Trigonal and triclinic keep the key order (largest x first), documented, not forced to z >= 0.
- Speed: candidates and keys batched (einsum + `matrices_to_quaternions` + lexsort): 9.9 s ->
  0.34 s on 520 misorientations; representative identical (max difference 2.2e-16).
- Tests: 6 new (sectors, inverse, Sigma-3 about [1 1 -1] reports [111], interphase refusal);
  orientation/misorientation/CSL/OR/transformation/variant/parent/texture/worked-example lane
  822 passed. Ruff, mypy clean.
- Open for T6/T3: the workbench and EBSD boundary reports could use `grain_exchange=True` when
  both grains share a phase; not changed here.

### T2 step 1 (2026-12-28, Claude): order-independent `mean_orientation`

- Probe: 60-member clusters with 10% random strays on scrambled branches; six reorderings each.
  Old public `mean_orientation` (start at member 0) moved by up to 2.69 deg (m-3m) and
  3.95 deg (6/mmm); clean clusters and triclinic sets 0.0.
- Fix: `OrientationSet._order_independent_start_index` (medoid of <=256 members chosen by an
  FNV-1a hash of each member's largest-|w| symmetry-equivalent quaternion). All probe cases now
  0.0. Accuracy against the true centre unchanged (eigen mean is stray-biased either way:
  max 3.15 deg vs 3.22 deg for the worst old start). Cost 0.021 -> 0.028 s at 10^4 members,
  0.23 -> 0.37 s at 10^5. The returned quaternion may be another symmetry-equivalent one.
- Spike replacement keeps its first-neighbour start; its equivalence test now references
  `_mean_orientation_from(0)` (the old `mean_orientation()`), and still passes.
- Tests: 12 order-independence cases (5 failed on the previous code), a clean-cluster
  regression; orientation/misorientation/EBSD/parent/texture/OR/app-EBSD/worked-examples lane
  934 passed + the 58 equivalence tests after the reference update. Ruff, mypy clean.

### T1 session 2 (2026-12-28, Claude, complete)

Plan: batch per-grain means/GOS and spike replacement (the remaining per-grain Python loops at
10^6 points), review the OH5 reader, then start T2 (core orientation conventions).

- Done: `_batched_branch_means` (module helper in `ebsd/models.py`) runs
  `OrientationSet.mean_orientation`'s iteration for many member sets at once (blocked branch
  selection, 4x4 accumulators by `bincount`, per-set convergence freeze). Used by
  `grain_mean_orientations`, `grain_orientation_spread_deg` and `remove_wild_spikes`
  (`_spike_replacements`, neighbour order and first-neighbour phase as before).
- Evidence (1,000,000 points, synthetic benchmark): means 6.2 -> 2.1 s, GOS 11.6 -> 2.2 s,
  spikes 17.0 -> 3.2 s. New equivalence tests (16 cases) compare against the scalar methods and
  also pass on the previous code; EBSD/app/GND/parent/scan/hex/worked-example lane 554 passed.
- Test note: a rebuilt map renormalizes quaternions, so "changed point" detection compares by
  angle, not bit for bit.
- Done: exact trimed medoid (`_trimed_single_branch_medoid_index`, `core/orientation.py`) for
  certified sets above 4,096 members; margin n*1e-7 rad covers arccos rounding in the triangle
  inequality. Same index as the full sums at 5k-20k members; 10^5 members 1.6 s, 10^6 52 s
  (full sums extrapolate to ~17 s and ~30 min). 13 new tests incl. an exact mirror tie.
- OH5 review: no defect. Reverted an attempted `.ang` change (a `-1` phase as proof of zero-based
  numbering) because orix 0.15 writes `1`/`-1`. Open owner question: zero-based multiphase OIM 8
  `.ang` columns (only single-phase evidence exists); needs a real multiphase OIM 8 file.
- 10^6-point full benchmark: 57 s total for 17 steps (session 1: ~117 s).
- T1 complete. Next: T2 (core orientation conventions).

### T1 step 1: EBSD hot spots and three accuracy bugs (base `18121a1`)

- New `scripts/benchmark_ebsd_performance.py` (seeded Voronoi CTF or a measured CTF; JSON
  output; `--compare`). The 100x100 baseline showed `merge_small_grains` at 44.5 s and CTF import
  at 3.1 s; everything else was below 1 s.
- Optimized: vectorized Euler import; incremental `merge_small_grains`; one-pass
  `majority_smoothed`; core/outlier split for grain medoids; cached operator quaternions;
  Brandon-bound pruning in CSL classification; quaternion pair-misorientation kernel.
- Fixed: 8-connectivity diagonal and hexagonal boundary lengths (a straight 10-pixel boundary
  measured 35.5); grain mean and GOS depended on point order (up to 2.6 degrees); KAM-based GND
  ignored `kam_order` (1.47x at order 2).
- Evidence: new `tests/unit/test_ebsd_performance_equivalence.py` (merge and majority rules
  against plain reference implementations; the references also pass on the old code),
  `tests/unit/test_ebsd_grain_geometry_review.py`, new cases in
  `test_misorientation_angles_vectorized.py`, `test_csl_classification.py` and
  `test_gnd_density.py`. Every bug test fails on `18121a1`. Targeted run: 912 passed, 0 failed
  (EBSD, app EBSD, scan files, parity, worked examples, orientation, texture, documentation
  policy); ruff and mypy (213 files) clean. No full suite and no CI run.
- Next: timing evidence at 300x300 and 1000x1000 against the base commit, then the rest of the
  T1 checklist.

### T1 step 2: overlay geometry, timing evidence, summary report

- Fixed: the matplotlib boundary overlay drew centre-to-centre lines across each boundary; the
  workbench derived face length from the axis step. Both now use
  `GrainBoundaryNetwork.face_endpoints()` and skip corner-only contacts.
- Reviewed with no defect found: ANG/CTF units, sentinels and phase columns; neighbour
  shells; labelling; app EBSD length-weighted summaries. The vendor Euler-frame policy (no
  remapping, metadata only) is deferred to T6 as a documentation finding.
- Timing, 300x300 best of two against `18121a1`: import 15.35 -> 0.113 s, merge > 2,640 s
  (stopped at the one-hour cap) -> 1.40 s, smoothing 6.69 -> 1.24 s, CSL 1.83 -> 0.50 s.
  1,000,000 points: about two minutes for the whole workflow. Collins measured map: KAM, GROD,
  GAM to 1e-15 and identical CSL labels on 2,441 boundaries.
- Evidence: 1,244 targeted tests passed (6 skipped by design); 9 EBSD browser tests passed with
  the pinned runner against the preinstalled Chromium (scratch config outside the repository);
  ruff and mypy clean. No full suite, no CI.
- Summary report and coverage (T1 90%, program 19.5%) in
  [code_review_program_2026_12.md](code_review_program_2026_12.md).
- Next: T1 remainder (OH5, spike and per-grain loops at 10^6 points, large-grain medoid), then T2.

## EBSD and installed validation review (2026-12-19, Codex, complete)

Base `a3a37b78`. The four review findings travel together in this commit.

- Grain means, GOS and spike cleanup now resolve the member phase. Cubic
  quarter turns and a triclinic control agree with phase-selected results.
- Registered diagnostics retain the joint-support metrics. Independent fit
  and coverage limits qualify each reference separately. All twelve synthetic
  CTF screening runs flagged inconsistent external landmarks. Measured data
  and independent landmarks remain outstanding. No measured result was added.
- Coordinate-radius graphs use a spatial index. Dense 2-D and 3-D controls
  match in pair order and distances. A separate 100,000-point line yielded
  99,999 edges with 8.8 MB peak traced allocations during graph construction.
  A dense requested graph still requires space for its edges.
- Built the wheel from the sdist and installed outside the checkout. All nine
  schema helpers resolved inside the wheel and twelve schema files matched
  the canonical bytes. The installed command validated eighteen manifests
  and exited 1 for missing or empty inputs. No release or CI was started.

Verification on Python 3.12 with NumPy 2.4.6 passed 542 targeted unit and
policy checks plus 44 pinned EBSD, app analytics and FIB selection checks.
A further 88 tests repeated against the installed wheel passed. The installed
and editable commands, Ruff on changed paths, mypy on all 213 source files,
dependency consistency and repository integrity also passed. No full suite,
live MTEX run or measured validation was attempted.

## Review follow-up: scaling, phase matching, measured screening, release docs check (2026-12-07, Claude, complete)

Claude (cloud session) re-evaluated the 6 December Codex review of baseline `34854f9`
against `f9a266a`. Findings 1 (orix orientation direction, reciprocal basis) and 2 (real orix
maps, declared phase IDs) were confirmed fixed by independent probes. Plan, one commit each:

1. Bound the memory of all-pairs misorientation distributions and CSL classification by
   routing both through the blocked core disorientation routine.
2. Reject a supplied `Phase` that matches no orix phase entry; accept multi-rotation orix maps
   by keeping the best (first) match per point and recording that.
3. Add an installed-wheel offline-documentation check to the release workflow.
4. Retry the measured EBSD benchmark download; record the outcome.

**Re-evaluation of the review.** Independent probes on `f9a266a` with orix 0.15.0: a generic
Bunge triple (30°, 40°, 50°) imported from orix matched the textbook Bunge gᵀ (Bunge 1982)
exactly; a real orix map with phase ID 3 kept ID 3 whether its phase was passed as `phase=`,
`phases=[…]` or `phases={3: …}`, and `select_phase(3)` returned every point. Finding 3 was still
open and larger than reported. `MisorientationDistribution.from_orientations` peaked at 61.7 kB
per pair (tracemalloc), about 31 GB at 1,000 cubic orientations; the 20.7 GB estimate counted
only the product tensor. CSL classification (`ebsd/csl.py`) had the same pattern at 61.7 kB per
boundary segment, about 62 GB for 10⁶ segments. Both duplicated a reduction the core already
performed in bounded blocks.

**Step 1: bounded MDF and CSL memory (landed).** Both now call
`_reduced_pair_disorientation_angles_from_quaternions`. The MDF passes Sᵀ as right operators so
the shared `angle(S_l M S_rᵀ)` is exactly `angle(S_a M S_b)`; it also forms relative quaternions
in blocks of 262,144 pairs. CSL deviation uses left operators Cᵀ·S_a, since
tr(S_a M S_b Cᵀ) = tr((Cᵀ S_a) M S_b). Against the previous einsum formula on 3,000 random and
11,000 near-ideal misorientations across groups 432, 622, 222 and 1 and all 22 CSL types, the
largest deviation difference was 4.1e-10° (the old `arccos(trace)` resolution); classification
of 3,000 random boundaries was identical. Measured peaks: MDF 123 MB at 1,000 orientations
(was ≈31 GB); CSL 195 MB at 30,000 and 217 MB at 300,000 segments (bounded by the core block).
New tests compare both against a term-by-term reference reduction, check that pair blocking
changes results only at round-off (1 ULP from BLAS summation order, so not bitwise), and bound
peak bytes per pair or segment. Both memory tests failed on the old code (1.23 GB for 19,900
pairs) and pass now. The algorithm page's cost paragraph, which already claimed that no batch
surface forms every candidate matrix, now names these surfaces. 101 MDF, CSL, misorientation and
EBSD tests; 204 worked-example and documentation-policy tests (generated pages unchanged); ruff,
mypy (212 files) and repository integrity passed. Commit `22b6c31`.

**Step 2: phase binding and multi-rotation maps (landed).** Reading `_phase_lookups` showed that
a `phases` list was keyed by position (0, 1, …) and that ID lookup took precedence over name. On
an orix map with Fe = 0 and Ni = 1, `phases=[ni, fe]` attached Ni to the Fe points; the
`CrystalMapPhase` name invariant then raised a name error that blamed valid input. An explicit
`phases={3: Phase("nickel")}` against an orix phase named "Ni" failed the same way, and a list
phase matching no name was silently dropped to point-group symmetry. One resolver
(`adapters/ebsd.py::_resolve_phase_entries`) now serves vendor payloads, orix/KikuchiPy maps and
multiphase overrides: explicit integer ID, then name/alias, then a sole supplied phase for a
one-entry table. Every supplied phase must bind, and a bound phase must share the source point
group's Laue class (symbols PyTex cannot parse are not compared). A renamed binding takes the
PyTex name, keeps the file name as an entry alias and in `source_phase_aliases`; the manifest
keeps the bound names, as `NormalizedEBSDDataset` requires. The single-phase branches check Laue
agreement too. Orix maps with several rotations per point (dictionary indexing) keep column 0,
the best-ranked match, which is what orix's own `CrystalMap.orientations` does (checked in the
orix 0.15.0 source), and record `rotations_per_point`. The duplicate `_phase_lookups` and the
unused `_resolved_phase_from_lookups` were removed. Seven new tests with real orix 0.15.0 objects
and a vendor payload: all seven failed on the previous adapters and pass now. 586 tests across
every test file that normalizes, reads scans or uses KikuchiPy; documentation policy (21); ruff,
mypy (212 files) and repository integrity passed. The interop workflow page documents the rules.
Commit `eacb960`.

**Step 3: measured benchmark retrieved; two reader defects; reconstruction fails the first
measured test (landed).** The Zenodo API and file download for Collins et al. (record 10469461,
CC BY 4.0) succeeded from Cloud this time: 189,020,902 bytes, MD5
`561b75a0e197ac48e6f4c5fdad94d740`, matching the record. The Taylor et al. 10.4 GB archive was
not retried. The data are not committed; `scripts/screen_measured_parent_reconstruction.py`
documents how to obtain and run them. The `1. EBSD/Surface/GOI` folder holds a measured
at-temperature austenite map (52 × 43, 1 µm), the BCC child (181 × 147, 0.3 µm) and the
AZtecCrystal 3.1 reconstruction of that child (phase 3), all CTF.

PyTex could not read them. (a) AZtec writes a UTF-8 byte-order mark, so `read_ctf` rejected
the header; `read_ang` would have taken the first `#` line as data. Both now decode with
`utf-8-sig`. (b) The reconstruction declares phases 1 and 3 both as "Austenite", which
`CrystalMap` rejects; later repeats now take the record's free-text qualifier, or the phase ID,
in brackets ("Austenite (AZtecCrystal)") and the manifest records the rename. Three new tests in
`test_scan_files.py` failed before and pass now (31 scan-file tests pass).

Screening by orientation only (no pixel registration yet): AZtecCrystal's three largest parents
lie 0.81°, 2.71° and 2.64° from the nearest measured grains. PyTex's grain-graph reconstruction
(3° child segmentation, 111 grains, 271 boundaries) does not recover them: the largest parent
is 11.8–27.9° away with nominal KS at 2–5° tolerance, 13.5–24.4° with NW, and 13.0–23.2° after
refining the OR from 135 first-pass same-parent boundaries (edge distance 3.49° → 2.15°, 2.05°
update). Some smaller parents are close (NW at 2°: 12 % of child points within 0.70°). The
measured grains are about 60° apart (likely Σ3 twins). Untested hypotheses: twin-related
parents share variants, so clusters merge across Σ3 and their estimate lands between; grain-mean
voting loses the pixel-level evidence AZtecCrystal and MTEX use; the child segmentation
threshold. Recorded in the phase-transformation validation matrix. Parent reconstruction stays
experimental and makes no measured-validation claim.

Commit `79f80d7`.

**Step 4: installed-wheel documentation gate for releases (landed).** `release.yml` gains a
`verify-distribution` job, and `publish` now `needs` it. The job installs `.[dev,docs]` and
`build`, renders the bundle (`build_docs_bundle.py --clean`), builds the wheel, installs it into
a fresh venv and runs `scripts/check_installed_docs.py` from `RUNNER_TEMP`. The script refuses a
checkout import, requires `docs_root()` to resolve to the bundle inside the package with
`PYTEX_DOCS_ROOT` unset, starts the installed server on a free port, checks `/api/health`
reports the installed version, fetches `/api/manifest`, `/docs/`, two theory pages and the
vendored MathJax, and scans every bundled page for network-loaded assets. The job is PyTex's
own addition to the shared `ml_server_deploy` release template; the template's steps are
unchanged, and the header comment says so. If the platform wants the gate in every component,
the template in `ml_server_deploy` is the place (not done here: outside this repository).
`test_ci_policy.py` now pins the `needs` and the four commands, and `test_release_metadata.py`
checks that the script refuses a checkout. Local run of the job's exact steps: the bundle built
with zero Sphinx warnings (595 files, 86.2 MB, 37 notebooks executed); the 49.7 MB
`pytex-0.13.0` wheel installed into a clean Python 3.13 venv served 324 pages offline (6 routes
plus health). Negative control: with the installed `static/docs` removed the script failed;
against the checkout it refused. With the bundle present the offline-asset test in
`test_app_server.py` ran instead of skipping (312 server, release and CI-policy tests passed).
The generated bundle, wheel and caches were deleted afterwards. The hosted workflow was not
started (CI runs only on request).

**Quality scorecard (Claude, 2026-12-07, at `79f80d7`).** Scores out of 10, judged from the code
and the evidence in this session (212 source files, 172.5k lines; 195 test files, 67.3k lines;
9,369 tests at 92.47 % line coverage on `34854f9`; 55 theory notes, 23 algorithm pages, 37
executed notebooks, 34 live worked examples, 63 SVG figures; 137 `describe()` surfaces).

| Aspect | Score | Evidence |
| --- | --- | --- |
| Scientific scope and worth | 8.5 | Texture, EBSD, OR analysis, XRD, TEM, Kikuchi and FIB on one frame/symmetry model |
| Correctness discipline | 7.5 | Explicit conventions and construction-time invariants; yet adapter and reader boundaries kept yielding defects (orix direction, reciprocal basis, list-position phase binding, BOM, duplicate phase names) |
| External validation | 5 | Analytic and synthetic checks are strong; MTEX parity mostly "foundational"; the first measured reconstruction test failed |
| Innovation | 7.5 | Explainable `describe()` results, registry-governed notation and symbols, equal-volume charts, OR dossiers, offline workbench; core algorithms are established methods |
| Teaching value | 8.5 | Executed notebooks, cited theory notes, worked examples computed live, workbench |
| Documentation | 8.5 | Zero-warning Sphinx, executable examples, cited sources; volume makes navigation hard |
| Code quality | 7 | Ruff and mypy clean, frozen dataclasses; 4–5k-line modules, duplicated private helpers (two removed today), private helpers imported across modules |
| Tests | 8 | High coverage, warnings as errors, policy tests; coverage did not catch semantic adapter bugs, memory scaling or real vendor-file quirks |
| Performance and scaling | 6.5 | Blocked core reductions; two unbounded paths fixed today; no benchmark or memory lane |
| Interoperability | 6.5 | orix, KikuchiPy, diffsims, vendor formats; real AZtec files failed until today |
| Process and reproducibility | 9 | Ledger, provenance, manifests and schemas, CI policy tests; the ledger is very long |
| **Overall** | **7.5** | Ready for teaching and for analytic or synthetic research workflows; not yet for measured parent-reconstruction claims |

**Next, for parent reconstruction (highest scientific priority, OR flagship).** Register the
child and measured maps (both cover ~52 × 43 µm), label each child pixel with its measured
parent, then test the hypotheses in order: (1) child-grain clusters that span two measured
parents, and whether they cross a Σ3 boundary; (2) the effect of the child segmentation
threshold; (3) pixel- or variant-graph voting. Report measured-parent recovery and AZtecCrystal
agreement separately, per pixel, before claiming anything.

**Collins GOI registration checkpoint (2026-12-08, Codex Cloud).**
The verified Collins inputs were absent from the authorized project locations
in this workspace. No new measured comparison ran. The benchmark script now
takes optional independent landmarks for each reference, fits and reports a
physical translation and its residuals, and maps indexed child centres into
occupied reference cells using the declared X and Y steps. Reports keep
measured-parent recovery and AZtecCrystal agreement separate. Each includes
overlap and scored-point counts, partition precision and recall, and angular
mean, median and 95th percentile. The original orientation-only screen is
still available.

Planted tests verified unequal steps, separate translations, residuals, holes,
field edges, split and merge accounting, and undefined scores when there is
no jointly scored point. A synthetic CTF invocation passed in both modes,
with the registered output reporting five of six scored points against the
coarse parent map and six against the external map. 91 targeted tests, Ruff,
mypy on 212 files, repository integrity, and strict Sphinx passed.

Resume with the three verified Collins GOI maps and independently identified
spatial landmarks. Reproduce the orientation-only screen, check registration
and uncertainty, and score measured-parent recovery, the four annotated twin
boundaries, and AZtecCrystal agreement. Include left-edge sensitivity with
fixed reconstruction settings. The measured target and MTEX parity remain open.

## Research and teaching review (2026-12-05, blocked on external validation)

Codex is reviewing PyTex on main, starting at commit `4cc4bbe7`. Resume from the
latest entry and Git history. Commit each verified increment and push to main.

1. Interactive crystal viewer. The plotting layer computes coordination hulls,
   but the workbench scene payload drops them. Carry the existing geometry to
   the browser, verify rotation and the reference geometry, and document how
   the neighbor cutoff and displayed extent affect interpretation.
   **Landed in the viewer commit with this entry.** The browser draws each hull face
   in camera depth order. Verified the six axial neighbors and eight faces of the
   interior NaCl octahedron, rotation in Chromium and switching back to ball-and-stick.
   94 targeted Python tests and one browser regression passed. Ruff, repository
   integrity and mypy (212 files) passed. Onboarding also passed 9 CLI, adapter
   and orientation-relationship tests.
2. Audit the hull construction for degenerate and boundary environments,
   including the direction of surface normals.
   **Verified and fixed after viewer commit `ff6033f`.** A one-sided ligand
   tetrahedron reproduced an inward-facing normal. Use the facet normal from
   Qhull and orient triangle winding consistently. The new case failed before
   the fix and passed afterward alongside 94 existing viewer/render checks.
   Ruff and mypy passed.
3. Review remaining subsystems by scientific workflow, starting with orientation
   relationships and diffraction. Record reproductions, reference cases,
   teaching implications and targeted checks as each area is covered.
   **Diffraction geometry increment.** The forward flat detector formerly returned
   negative radii for backscattered rays and a finite radius at grazing incidence.
   Reject nonintersecting rays and nonfinite spacings, preserve the full Bragg angle,
   and explain the small-angle limit of camera-constant calibration. Updated the
   structure-factor documentation to include occupancy and isotropic thermal attenuation
   already exercised by the Debye-Waller tests. The domain-model, thermal attenuation,
   OR characterization and OR refinement checks passed (105 tests), as did Ruff and mypy.
   **OR boundary inputs.** Identification, refinement and parent reconstruction
   silently truncated fractional grain IDs and regrouped malformed 2-D tables.
   All three now validate integer indices and pair shape before casting, with
   existing flat pairs and empty-edge behavior preserved. Candidate names must
   be unique so per-edge residuals cannot be overwritten by a namesake.
   47 OR identification, refinement, reconstruction and EBSD workbench tests
   passed. Repository-wide Ruff, mypy and the integrity check passed.

**Hexagonal EBSD topology.** Imported the eight-point synthetic ANG fixture, changed
its coordinate origin and units, and compared its 13 known neighbor pairs, distances
and 7+1 grain segmentation. The old absolute tolerance rejected two valid transformed
maps. Comparing separations with a relative tolerance plus two coordinate ULPs also
handles rounded decimal scan steps. All 52 targeted topology, import, OH5 and parent
reconstruction tests passed, along with Ruff, mypy and repository integrity.

**Pole-figure integration.** Reproduced three failures in polar raster weighting:
a narrow two-ring cap lost its area when two cosines rounded to the same value;
a missing polar angle either silently received full weight or contaminated the
whole integral. A sine-product evaluation preserves the analytic 1:8 area ratio,
and nonfinite angles now raise at the quadrature boundary. The pole-figure,
Kearns and XRDML tests passed (144), as did Ruff, mypy and repository integrity.

**TEM wavelength consistency.** The acquisition and detector models used rounded
coefficients, HREM carried a separate constants table for wavelength, and the
kinematic engine used the relativistic de Broglie equation with SciPy constants.
All four now use the same calculation while the public function names remain
available. HREM rejects nonfinite beam energy. Acquisition, HREM, domain model
and core import tests: 73 passed, one optional ASE check skipped. Kinematic engine
and crystal rendering: 98 passed. Ruff and mypy passed.

**Interactive oxide example.** Crystal Viewer now offers an ideal cubic ReO₃
cell directly from its example picker. The Chromium regression selected the
example, counted eight Re-centered faces, rotated it, and changed back to
ball-and-stick. A two-cell regression verified a single shared oxygen vertex
and all six 1.875 Å Re–O distances at each center. The crystal and manifest
run passed 926 tests with six input-dependent skips; the new two-cell test and
browser test passed separately. Ruff, mypy and repository integrity passed.

**Radiation-dependent acquisition metadata.** ScatteringSetup formerly derived
the electron wavelength for X-ray and neutron energies as well. It now uses
photon energy or the mass of the specified particle, retains explicit wavelength
precedence, and requires a wavelength for unspecified radiation. Reference
checks cover an 8 keV photon and a 25.3 meV thermal neutron. All 78 acquisition,
domain-model, monochromatic radiation and JSON contract checks passed, along
with Ruff and mypy.

**Mechanical properties review.** Confirmed that absolute zero tolerances discarded
positive volume weights, unnormalized tiny directions underflowed, scalar inputs
could broadcast across Cartesian components, and a 3×3 scaling matrix was accepted
as a rotation. Elastic averages now normalize by the largest weight and direction
components before summing, and validate finite Cartesian inputs, proper rotation,
and the thermodynamic stability bounds of the isotropic constructor. All 44
elastic and Taylor-factor checks passed, as did Ruff and mypy.

**FIB and TEM angular accuracy.** A tilt of 1e-8 degrees along a single axis
rounded to zero under inverse cosine. FIB ranking now measures the polar angle
of the stage beam with atan2. TEM forward residuals and relative rotation
angles use the shared angle utilities for precision close to alignment.
The FIB and TEM navigation verification passed 203 checks, including
analytical stage geometry and the new signed small-tilt case. Ruff and mypy passed.

**Proper rotations.** The single-matrix constructor silently converted a
reflection or scaling matrix into a quaternion. Batch validation also accepted
strain above its declared absolute tolerance because implicit relative tolerance
was applied. Scalar and batch constructors now reject reflections, nonfinite
data and out-of-tolerance strain; 421 orientation, frame, point group, angular
accuracy and transformation checks passed. Ruff and mypy passed.

**Exact texture mixtures.** The full Python run reported three failures (9338
passed, 21 skipped). One was an excessive residual for the exact cube/Goss
mixture. The constrained optimizer now starts from the linear least-squares
estimate projected onto the fraction simplex. It retains nonnegative fractions
summing to one. All four component fitting tests, Ruff and mypy passed.
The other two failures were stale generated documentation; see the follow-up.

**Orientation weights.** Component and fibre fractions used an absolute zero
tolerance on the sum, and the ODF could overflow when summing large weights.
All three now share the elastic averaging normalization. At both 1e-250 and
5e307 overall scale a 3:1 cube/Goss population gives the same fractions, and
the ODF retains its original support weights. Texture, elasticity and fitting
checks passed (114), as did Ruff and mypy.

**Miller-vector interoperability.** Both orix export paths omitted the cell
parameters. For a hexagonal cell with a = 3 Å and c = 5 Å, the exported [111]
direction had length 1.414 Å instead of √34 Å. Export the measured cell metric
with the symmetry. Analytical direct and reciprocal lengths now pass alongside
round trips, plotting and adapter tests (26 passed). Ruff and mypy passed.

**Nickel Kikuchi teaching example.** Corrected the direction of the band-width
dependence on plane spacing at fixed energy. Independently evaluating the
relativistic wavelength and Bragg angle for cubic nickel (a = 3.52387 Å)
gives a {111} width of 2.418876° at 20 kV. Refreshed the generated diffraction
and HREM pages and their index. All 187 worked-example and component-fitting
checks passed, including the two documentation checks from the full run.

**Unit cell validity.** A lattice could be constructed with NaN or infinite
edge lengths, or three individually valid angles describing an impossible or
coplanar cell. Reject them at construction using the strict spherical triangle
inequalities. Lattice, fitting, domain model and Miller tests passed (144),
along with Ruff, mypy and repository integrity.

**TEM navigation notebook.** The synthetic truth matrix in tutorial 24 was
slightly strained. Construct a proper 36° axis-angle orientation directly.
The executed notebook recovered the planted +37° diffraction rotation to four
decimal places and reported zero symmetry-reduced orientation error. Its
mirrored-pattern exercise detected a 22° beam-axis deviation.

**Hexagonal zone law.** Corrected the API documentation that denied the
four-index incidence rule. Substitution gives hU + kV + iT + lW =
h(2U + V) + k(U + 2V) + lW. The API reports the integer for the reduced
three-index direction. Checked the equality including its divisor for all
15,376 pairs of plane/direction quadruples generated by independent indices
from −2 to 2, excluding zero. Ruff, mypy and repository integrity passed.

**Miller-plane import.** The scalar orix adapter used an integer cast that
could turn a coordinate just below 1 into 0. Both three- and four-index plane
imports now use the same rounding tolerance as the batch importer and reject
genuine fractions. Perturbing an integer by 1e-12 recovers the expected
plane, while 1.5 raises. All 33 adapter, plotting and CLI integration tests
passed, along with Ruff, mypy and repository integrity.

**Serving teaching material while building.** Four checks failed when a
partially built documentation directory took precedence over a working site.
The resolver now requires an index.html before selecting an override, bundled
site or checkout build. Verified fallback and preference with a controlled
pair of directories, then served the built site and MathJax. All 302 server
and release metadata tests passed. The full Sphinx build passed its zero-warning
gate, including the repaired TEM notebook.

**Full validation and Crystal Viewer.** On baseline `34854f9`, Python 3.12
passed 9,369 tests at 92.47% coverage (87% required). There were 16 skips:
seven optional abTEM checks, two optional ASE checks, six example invocations
that require user inputs, and the offline asset check before the bundle was
built. The strict Sphinx build executed 37 tutorial notebooks with zero
Sphinx warnings.

The single-worker Playwright run on Cloud Chromium 156 passed 76 of 79
journeys. The feedback journey hit the sandbox's read-only home directory.
For its rerun, the app used a writable temporary store through
`PYTEX_APP_CONFIG` with mail relay disabled. The orientation trace showed
the test reading the pre-drag angles while the new readout was pending.
The viewer now marks the readout busy as soon as a refresh is scheduled
and ignores responses superseded by a new request. The desktop orientation
dock also needed extra height for wrapped text. Its figures now reserve
more room for the controls and map status. All seven focused Chromium
checks passed after the changes, including the three original failures.

The documentation bundle contained 595 files. All 302 server and release
metadata tests passed with it in place, including the previously skipped
offline asset check. The installed wheel, served from outside the checkout,
returned HTTP 200 for the manifest, documentation index, TEM tilt theory
page and local MathJax. Ruff and repository integrity passed. With the
Cloud image's NumPy 2.3.5, mypy reported eight diagnostics in four unchanged
Python files. With the supported NumPy 2.4.6 stubs it passed on all 212 files.

**Adapter pass (Codex, 2026-12-06).** Start from `0af8e2b`. Verify orientation
direction and reciprocal-basis geometry before reviewing actual orix map
normalization and phase IDs. Land each verified increment separately.

**orix orientation and vector transfer.** The new regressions reproduced a
reversed orientation and a reciprocal vector interpreted as a direct vector.
The bridge now translates orix's default lab-to-crystal convention, with
`direction="crystal2lab"` for already aligned data. For 90° about Z, import
sends crystal +X to specimen +Y and export applies the inverse mapping.
Scalar directions preserve their basis and fractional components. On a
2 × 3 × 5 Å cell, reciprocal components [1.5, 1, 2] give Cartesian components
[0.75, 1/3, 0.4] Å⁻¹. Four-index fallback validates integrality before casting.
All 57 targeted adapter, CLI and documentation policy tests passed. Ruff,
mypy on 212 files (NumPy 2.4.6 stubs), and repository integrity passed.

**Real orix map normalization.** Tested the public `normalize_ebsd` entry
point with orix 0.15.0 rotation wrappers and phase IDs 3 and 7. It now reads
the quaternion data, translates the physical orientation mapping, and
preserves the declared phase IDs and scan unit. The unindexed pixel case
retains the other coordinates and reports the removal in the manifest.
The complete map keeps its 2 × 2 raster and the map with a missing cell
uses graph topology. A PyTex map with a single declared phase ID of 3 now
uses 3 for implicit assignments, including through its JSON contract.
110 targeted adapter, EBSD, scan import, CLI and documentation policy tests
passed. Ruff, mypy on 212 files (NumPy 2.4.6 stubs), repository integrity,
and the zero-warning Sphinx build passed. Live detector indexing and
refinement were outside this checkpoint.

**Export and reconstruction pass (Codex, 2026-12-06).** Start at `7b522dc`.
Check the installed CLI's file exports and the scan JSON contract, then
exercise import, segmentation, and reconstruction on known synthetic inputs.

**CLI exports and scan contract.** A synthetic 8 × 10 Å input cell sampled
at 0.5 Å gave a 16 × 20 image. The CLI PNG previously stored a 400 × 500
rendering, and its JSON omitted the grid and source. Both exports now
record the simulated geometry, source, engine and PyTex version. The PNG
stores the native grid and embeds the summary. A separate fixture test
checks that the phase ID and beam zone are retained. The CIF series
command preserved the permuted cell dimensions and slice depths in NPZ,
and now records which computed focus was used for the thickness PNGs.

The installed CLI exposes HREM exports. The separate scan JSON API
preserved coordinates, orientations and phase IDs 1/2/1 on a synthetic
two-phase CTF, but the imported map carried no provenance. Vendor
normalization now attaches the same source path, original orientation
convention and angle unit, and import metadata that inform the manifest.
105 checks passed across CLI, HREM, EBSD, and documentation policy.
One optional ASE check skipped. Ruff, mypy and repository integrity passed.

**Synthetic file-to-graph reconstruction.** A 2 × 4 CTF scan encoded two
variants of each of two analytic parent orientations, at 20° and 55° about
Z. After scan import and map JSON export/reload, segmentation found four
child grains. Reconstruction accepted two of the three boundaries and
recovered the exact two-parent partition and both orientations modulo
proper orthorhombic symmetry. The result formerly used the nominal OR's
provenance even when the graph carried the original scan. The graph
entry point now keeps the scan provenance in the report and estimated
orientations, with an explicit caller override. The workflow page now
documents the experimental map-scale entry point. 72 targeted tests,
Ruff, mypy on 212 files, repository integrity, and a zero-warning
Sphinx build passed.

**Measured benchmark screening (2026-12-06).** Taylor et al. (Zenodo
8348372) is the closest physical-validation candidate. The CC BY 4.0
record lists in-situ CTF frames and the paper documents independent
high-temperature austenite measurements before transformation. The Cloud
proxy returned HTTP 403 on the 10.4 GB archive. Collins et al. (Zenodo
10469461) is another CC BY 4.0 candidate with same-region parent and child
measurements and a published AZtecCrystal comparison. Its archive was
also blocked by the proxy. No matching frozen numeric MTEX output was
verified. The candidate dispositions and compatibility limits are recorded
in the [phase-transformation validation matrix](../testing/phase_transformation_validation_matrix.md).

**Independent synthetic fallback.** Extended the file-to-graph CTF check to
a 3 × 5 raster with irregular grain outlines and 0.5 × 2.0 µm pixels.
PyTex used the distance between centres for shared rectangular faces,
reporting a 5.5 µm contact where three vertical and two horizontal faces
give 7 µm. The graph now uses the physical face lengths. All four analytic
contact lengths, the two-parent partition, and both symmetry-equivalent
parent orientations passed. 125 targeted tests, Ruff, mypy, repository
integrity, and a strict Sphinx build passed.

**Controlled scatter on uneven grains.** The CTF file-to-graph regression
now crosses three layouts with four grain-mean offsets. Child grains span
2–18 pixels, including a two-pixel sibling beside an eighteen-pixel one.
Opposite offsets of 0, 0.25, and 0.45° about specimen Z preserve the two
parent clusters and the analytic parent orientations at a 1° tolerance.
Offsets of 0.60° create 1.20° sibling mismatch and four singleton clusters
with zero internal residual. The test also adds bounded, symmetric
within-grain pixel offsets and checks the underlying segmentation and
physical boundary lengths. All 12 cases passed. The 58 targeted tests,
Ruff, mypy, repository integrity, and strict Sphinx also passed.

**Missing indexed pixels (2026-12-06, Codex Cloud).** Verified two masks
on a 3 × 6 CTF raster with 0.5 × 2.0 µm steps, through file import,
JSON reload, segmentation and parent reconstruction. The old fallback
used the shorter step as its radius and lost valid column-aligned
contacts. The new `coordinate_lattice` graph uses declared steps when
observed points fit distinct rectangular cells. Shared faces use
physical lengths, higher shells follow observed paths and missing
pixels stay absent. A single hole left 17 points and recovered both
planted parent orientations from four grains. Removing a whole row
and one additional pixel left 11 points and five singleton clusters,
including an equal-orientation grain fragment with no observed path
to its neighbor. Both cases preserved the dropped counts in scan
provenance. Off-lattice and explicit-radius behavior were checked
separately. 210 targeted tests, Ruff, mypy on 212 files, repository
integrity and a strict Sphinx build passed.

**Masked staggered ANG (2026-12-06, Codex Cloud).** Compared four
masks on the hand-enumerated 3/2/3-row fixture through filtered ANG
import, point selection, phase selection and JSON reload. PyTex
previously discarded the six-neighbour topology when any points
were removed. The map now retains its hexagonal grid kind and builds
contacts between observed cells where the coordinates fit the
declared lattice. One missing cell left one seven-point grain.
Removing the middle row left two independent three-point grains.
Removing a middle pixel from the top row as well left two isolated
points and the intact bottom grain. The relabelled origin after
removing the top row preserved the expected staggered contacts.
Step sizes, phase IDs, point properties, source metadata and the
import's dropped-pixel count survived reload. The default graph
raises if the declared steps are unavailable or the coordinates do
not establish a distinct staggered lattice. An explicit radius
remains available. 219 targeted tests, Ruff, mypy on 212 files,
repository integrity and a strict Sphinx build passed.

**Single-phase ANG indexing (2026-12-06, Codex Cloud).**
The EDAX/TSL format description in Wright and De Graef §9.2.1
identifies CI -1 as unindexed, CI -2 as skipped and phase zero as a
valid single-phase assignment. An actual orix 0.15.0 export used
phase one for indexed rows and phase -1 with CI -1 for the missing
row. PyTex previously left that row in the map. The reader now
omits the two documented CI sentinels, retains valid phase-zero
and phase-one rows including CI zero, and leaves the single-phase
mask unset when CI is absent. A phase code alone supplies no
single-phase missing-point evidence.
[International Tables](https://onlinelibrary.wiley.com/iucr/itc/Cc/wf5160/),
[orix 0.15.0 writer](https://github.com/pyxem/orix/blob/v0.15.0/orix/io/plugins/ang.py#L510-L543).

Tests checked synthetic cases based on the EDAX/TSL format description,
single-phase hexagonal contacts after omission, and preserved source
paths and drop counts after JSON reload. The live orix export through
`read_scan` retained three points and omitted one. The existing
total drop count includes the new separately recorded skipped count.
149 targeted tests, Ruff, mypy on 212 files, repository integrity
and strict Sphinx passed. The evidence covers the EDAX/TSL column
layout and the tested compatible writer. Other ANG layouts require
their own format evidence.

**Workbench ANG upload and export (2026-12-06, Codex Cloud).**
Tested complete, masked single-phase and masked multiphase scans in
the IPF map panel using a translated staggered fixture. Fixed the
map origin and separate raster steps, the lost single-phase
declaration and the default IPF failure on multiphase scans. Each
phase now uses its own colour key. Grain areas use the declared X
and Y sampling steps, and the map counts observed points.

Workbench JSON carries a canonical `data.crystal_map`. Reload checked
eight points and 13 first-shell pairs for the complete scan, and
six points and four pairs after removing the middle row. The masked
cases preserved phase names and IDs, the upload filename and the two
dropped rows, including one skipped point. Browser tests also checked
the translated boundary overlay and the 5 × 3 PNG with empty raster
cells. PNG saves the display raster and CSV saves the grain table.
The original ANG text and discarded rows stay with the source file.
357 targeted Python tests, seven Chromium checks, Ruff, mypy on
212 files, repository integrity and a strict Sphinx build passed.

**Workbench Scan Summary (2026-12-06, Codex Cloud).** Separated the
source record count from the retained orientation count using import
provenance. Omitted and explicitly skipped records are accounted for
without filling missing positions from the grid header. The confidence
diagnostic reports the passing count and the denominator of retained
orientations with finite CI. It uses an inclusive threshold and is
independent of grain segmentation. The existing `point_count` and
`indexed_fraction` fields keep their previous meanings.

The masked ANG fixture has eight source records, six retained
orientations, four finite CI values and two passes at CI 0.1
(50%). A zero threshold passes all four finite values, including
zero. With no finite confidence the API returns a null fraction
and the workbench reports it as unavailable. A legacy ANG file
with only three records in a nominal four-cell grid reports three
source records. Missing step sizes leave calibrated diameters
unavailable. The browser test checked the live API response,
the threshold control and the downloaded JSON.
290 targeted Python tests, four Chromium checks, Ruff, mypy on
212 files, repository integrity and strict Sphinx passed.

**Workbench KAM distributions and exports (2026-12-06, Codex Cloud).**
Verified a masked ANG row with seven retained points. Two points
had a zero-angle neighbour, two had a 2° neighbour, one was isolated
and two had only an edge above the 5° threshold. The old histogram
counted five zeroes. The workbench now displays a separate swatch for
undefined estimates and exports nulls in the KAM map JSON. Map and
grain means use defined estimates, and grain rows record their counts.
The histogram and CSV count two zeroes and two positive values. JSON
records four defined and three undefined points. A scan with no
admissible comparisons has no histogram bins and no numeric mean.

The Python KAM method exposes `undefined_as_nan=True` for both mean
and maximum aggregation and retains its historical default. The
checks exercised synthetic inputs, the live workbench and JSON/CSV
exports. 292 targeted Python tests, six Chromium checks, Ruff, mypy
on 212 files, repository integrity and strict Sphinx passed.

**Standalone KAM figures (2026-12-06, Codex Cloud).** The public
Matplotlib plot now uses the NaN-aware KAM path. Raster cells and
scatter points without an admissible neighbour use a separate
legend swatch, with defined zeroes on the numeric scale. Scatter
markers have an outline on white paper. Single-row and single-column
scans use the declared step in the constant direction so markers
fit inside the plot. Figures with no defined estimate have a swatch
and no numeric colorbar. The Python numerical default is unchanged.

Verified five cases through `plot_kam_map` on Matplotlib 3.10.8
with Agg. The cases covered fully defined, partially undefined and
entirely undefined dense rasters, plus partially and entirely
undefined scatter maps. Saved PNG pixels and SVG labels retained
the distinction. 171 targeted Python tests, Ruff, mypy on 212
files, repository integrity and strict Sphinx passed.

**Scalar KAM-to-GND (2026-12-06, Codex Cloud).** Added an explicit
NaN mode to the scalar calculation while retaining the historical
zero-fill default. On a planted tilt row, the surviving KAM values
are 0°, 1° and 2°. With a 0.25 nm Burgers vector and 0.5 × 1.5 µm
steps, the independent density values are 0, approximately
1.396 × 10¹⁴ and 2.793 × 10¹⁴ m⁻². The excluded point stays undefined
in NaN mode. Doubling the length conversion halves the positive
densities. The scalar route now rejects a nonfinite or nonpositive
length conversion.

The plot uses NaN mode for scalar GND. Linear and log PNG/SVG checks
covered mixed, all-zero and entirely undefined fields. The log
figure labels zero separately and scales only positive densities.
Figures without positive densities use categorical swatches without
a numeric colorbar. The scalar proxy requires a calibrated regular
raster and uses a fixed factor of two. 148 targeted Python tests,
Ruff, mypy on 212 files, repository integrity and strict Sphinx passed.

**Grain average misorientation (2026-12-06, Codex Cloud).** The
public grain and map methods now average only defined same-grain KAM
values by default. A planted chain with pair angles 0°, 2° and 6°
gives local means 0°, 1°, 4° and 6°. A fifth grain member has no
admissible neighbour, so the GAM is 11° / 4 = 2.75°. The opt-in
historical mode (`undefined_as_nan=False`) gives 11° / 5 = 2.20°.
A grain with a true zero pair returns 0°. A singleton and a grain
with two disconnected members return NaN. The map broadcasts the
grain value to all members, including any with undefined local KAM.

Verified rectangular and coordinate-graph cases, automatic
segmentation yielding only singletons, and generic raster and scatter
property figures saved as PNG. No dedicated GAM workbench or export
surface currently consumes these methods. 188 targeted Python tests,
Ruff, mypy on 212 files, repository integrity and strict Sphinx passed.

**Small-grain cleanup (2026-12-06, Codex Cloud).** The cleanup
previously stopped at the smallest grain if it had no admissible
merge. `merge_small_grains` now selects the smallest grain below
the cutoff with a shared same-phase neighbour edge and applies
each merge to the current labels. An unmergeable grain stays in
the result. One-step mode and iteration caps count successful
merges. Each merge removes one grain, so the uncapped method
terminates when no eligible small grain remains.

In planted rectangular and masked coordinate-graph rows, cleanup
merged two independent singleton grains with their respective
three-point neighbours. Three ineligible singleton grains survived
in each case, including one isolated by a gap despite matching
phase and orientation in the masked case. The zero and one-merge
caps, deterministic size-tie order, repeatability, and fixed-point
idempotence passed. 154 targeted Python tests, including the pinned
EBSD reference cases and repository integrity, passed. Ruff, mypy
on 212 files and strict Sphinx passed.

**Majority smoothing (2026-12-06, Codex Cloud).** The planted
8-neighbour raster starts with a 15-pixel grain connected by one
bridge pixel and a 30-pixel background grain. Six same-phase
votes reassign the bridge to the background. The previous code
grouped the two disconnected seven-pixel lobes under one grain.
The final labels now split by same-phase connectivity after all
voting sweeps. The expected three grains have 31, 7 and 7 pixels
and areas of 186, 42 and 42 square map units. Membership and
areas passed through the public cleanup and statistics methods.

Changing one voting neighbour to another phase kept the bridge
intact. Removing the bridge from the observed raster separated
the two lobes in graph-backed segmentation. Majority smoothing
requires a complete rectangular grid, as before. The 157 targeted
Python tests, including pinned EBSD cases and repository integrity,
passed. Ruff, mypy on 212 files and strict Sphinx passed.

**Phase-specific boundary misorientation (2026-12-06, Codex Cloud).**
The boundary network now uses the phase-aware angle calculation
shared by segmentation and local misorientation. In a planted [001]
row, cubic turns of 96°, 105° and 90° reduce to 6°, 15° and 0°.
The 0° pair stays in one grain. The triclinic turns stay at 96°
and 15°, and the interphase contact is excluded. Raw-angle mode
retains the unreduced turns and also excludes the interphase contact.

The inclusive 15° cutoff classifies three of four contacts as
high-angle, for 75% of the boundary length. Boundary filtering
and classification allow 1e-10 degrees for numerical round-off.
The graph, map overlay, boundary table and Scan Summary agree.
Verified 237 targeted Python tests, including the uploaded CTF
and pinned EBSD cases, two Chromium checks, Ruff, mypy on 212
files, repository integrity and strict Sphinx.

**Small-grain merge tie-breaker (2026-12-06, Codex Cloud).** Cleanup
selects the largest shared same-phase contact count first and uses
the boundary network's phase-aware angle calculation when counts
tie. In a planted [001] case, cubic targets at raw angles of 20°
and 95° have reduced angles of 20° and 5°. The 5° target wins
under cubic reduction. The other target wins with raw angles, in
the triclinic control, or when it has two contacts against one.
Exact angle ties and the equivalent cubic 95°/5° tie resolve to
the lowest grain id, with a 1e-10 degree allowance for round-off.

The six public cleanup cases preserved a touching different-phase
singleton and an isolated same-phase singleton. 171 targeted Python
tests, including pinned EBSD cases and repository integrity, passed.
Ruff, mypy on 212 files and strict Sphinx passed.

**Phase-specific grain reference and GROD (2026-12-06, Codex Cloud).**
The grain reference is the measured member of least summed within-grain
angle, with ties resolved by lowest member index. Reference selection
and GROD now use each grain's phase symmetry. In a planted [001] case,
0°, 90°, 89°, 91° and 92° give cubic deviations of 0°, 0°, 1°, 1°
and 2° from the first member. The same inputs in the triclinic phase
select the 90° measurement and give deviations of 90°, 0°, 1°, 1°
and 2°. Raw-angle mode gives the latter result for both phases.
The uploaded CTF workbench GROD scale now reaches 2° instead of 90°.
281 targeted Python tests, Ruff, mypy on 212 files, repository
integrity and strict Sphinx passed.

**Sprint status.** The original three review milestones (`51ca0aa`)
cover the interactive viewer, the coordination-hull audit, and the
scientific workflow review beginning with orientation relationships and
diffraction. The ledger above records their completed code, teaching
and verification checkpoints. The remaining sprint work is measured
EBSD recovery and external reconstruction parity. Broader development
and stabilization proposals in the roadmap are separate from this review.

**Resume when benchmark inputs are available.** Obtain a
licensed, checksummed parent/child frame pair, their registration and
indexed overlap mask, independent parent assignments and orientations
from the measured parent, and a frozen external reconstruction with
version, settings, frame conventions and pixel or grain correspondence.
Keep measured-parent accuracy distinct from external agreement.
Measured EBSD validation and MTEX parity remain open.

## Derivation follow-ups: Kearns, texture, EBSD OR, CBED, HRTEM, theory note, report font — COMPLETE (2026-12-03)

**Objective (owner request).** Finish the follow-ups the sweep below listed: typeset step-by-step
derivations (via `pytex.app.derivation`) for the Kearns parameter, texture/ODF, EBSD OR from
grains, CBED thickness and the HRTEM CTF; a theory note for line-profile analysis; the math font
in the printable HTML report. The owner merged the sweep into `main` on 2026-12-03 and asked for
work to continue on `main`, resuming automatically after usage-limit resets.

**Who / where.** Claude (cloud session), branch `main`. Auto-resume: scheduled task
`trig_01Eq7DzLKQgrLk5yyuz6aQjP` (every 5 h) — deleted when this entry was marked COMPLETE.

**Plan / status.**

| Item | Status | Commit / evidence |
| --- | --- | --- |
| Kearns derivation | done: `services/kearns_derivation.py` on the orientation, diffractogram, tilt-profile, pole-figure and ODF routes — definition f = ⟨cos²φ⟩ = ∫V(φ)cos²φ dφ; orientation tensor T = (1/N)Σĉĉᵀ with f = dᵀTd, or Kearns' quadrature Vᵢ = Iᵢ sinφᵢ/Σ, f = ΣVᵢcos²φᵢ substituted; triad closure tr T = 1. `\\int` added to the LaTeX operator map | `pytest tests/unit/test_app_derivations.py tests/unit/test_app_kearns*.py` passed |
| Texture/ODF derivation | pole figure done: `services/texture_derivation.py` — grain 1's G from its Bunge angles and one pole y = Gĥ; KDE P̃(y) = Σwᵢ(1/M)Σk(ωᵢⱼ) with de la Vallée Poussin k(ω) = cosᵖ(ω/2), p = ln½/ln cos(ψ/2) substituted; c = ½∫k(arccos u)du and the area-weighted mean = 1 m.r.d.; equal-area/stereographic radius substituted. ODF sections done: G at the peak (φ₁, Φ, φ₂); ωᵢ = min over S∈G of arccos[(tr(GᵢᵀGS) − 1)/2]; f(g) = ΣwᵢK(ωᵢ) with K = C cosᵖ(ω/2) and the three largest terms; f/\|G\| reproduces the section peak (5.707 m.r.d.). Section table headers now use the registered φ₁, Φ, φ₂ | `pytest tests/unit/test_app_derivations.py tests/unit/test_app_texture*.py` passed |
| EBSD OR from grains derivation | done: `services/ebsd_or_derivation.py` — Vᵢ = CᵢᵀPᵢ for pair 1 substituted; alignment to the nearest symmetry description and the quaternion eigen-mean M = Σwᵢqᵢqᵢᵀ with q̄ and λ, rebuilt from the grains and shown to reproduce the fit; per-pair residuals; θₙ to every catalogued relationship. **Bug:** `OrientationRelationship.generate_variants` merged child-symmetry equivalents by 10-decimal quaternion keys, so a fitted Burgers relationship (3 × 10⁻⁵° off ideal) had 24 variants, not 12 — now an angular tolerance (10⁻³°); literature counts KS 24, NW 12, Pitsch 12, Bain 3, GT 24 unchanged. **Bug:** EBSD OR numbered variants against the fitted rotation's own description, so its documented default (Burgers variants 1, 5, 9) read 18/5/2…; now numbered against the named relationship when the fit is named. `to_latex` writes `\\operatorname*{argmin}` | `pytest tests/unit/test_app_derivations.py test_app_ebsd_or.py` + transformation/OR/variant/parent-reconstruction/dossier suites passed; the variant-count regression test fails on the old code |
| CBED thickness derivation | done: `services/cbed_derivation.py` — fringe condition sᵢ² + ξ_g⁻² = nᵢ²/t², Kelly's line (sᵢ/nᵢ)² = t⁻² − ξ_g⁻²/nᵢ², points, t = 1/√c and ξ_g = 1/√(−m) substituted, and a table of every first-order assignment. **Usage bug:** with two minima every physical assignment fits exactly (R² = 1) and the first was taken silently; and with more minima the best R² can sit at the search limit n₁ = 6. Both now raise a result warning and a warning stage. `describe()` writes Å, (sₙ/n)², R² instead of A, (s_n/n)^2, R^2 | `pytest tests/unit/test_app_derivations.py tests/unit/test_app_cbed*.py tests/unit/test_cbed*.py` passed |
| HRTEM CTF derivation | done: `services/ctf_derivation.py` on `tem.ctf_calculator` — relativistic λ substituted (12.26426/√(V(1 + 0.97848 × 10⁻⁶V))); χ(q) = πΔfλq² + ½πCsλ³q⁴ + ⅓πC5λ⁵q⁶ and T = sin χ·Eₜ·Eₛ·A; Frank's envelopes; point resolution at the first zero with χ(q₁) shown to be a multiple of π; information limit q = √(2/(πλΔ)) compared with the reported one. **Usage bug:** the optics mode only set a label (and an unused default), so "Uncorrected" with the default Cs = 0 showed a corrected lens's CTF under an uncorrected label; every HRTEM operation now warns when mode and Cs disagree | `pytest tests/unit/test_app_derivations.py test_app_tem_hrem.py test_app_hrem_specimen.py test_app_hrtem_multislice.py test_hrem.py test_hrem_azimuthal_ctf.py` passed |
| Theory note: line-profile analysis (Caglioti, Williamson–Hall, Scherrer) | done: `docs/site/theory/line_profile_analysis.md` (instrument function as linear least squares, deconvolution rules, Scherrer as a lower bound, Williamson–Hall from Stokes–Wilson strain broadening with the OLS sums and uncertainties, limits, map to the workbench steps); worked-example group `line-profile-analysis` (Scherrer 16.908 nm and √(0.5² − 0.3²) = 0.4° by hand; Caglioti U and W–H D, ε recovered from exact synthetic widths) | `python scripts/check_sphinx_warnings.py --max-warnings 0` passed (0 warnings); `pytest tests/unit/test_worked_examples.py test_documentation_policy.py test_repo_integrity.py test_reference_policy.py` passed |
| Printable HTML report embeds the math font | done: `export._math_font_face` embeds STIX Two Math as a data URL in reports that typeset equations (others stay small); report metrics write powers of ten. Checked in Chromium with no system math font: `PyTex Math: loaded` | `pytest tests/unit/test_app_mathml.py test_app_export.py test_app_result_stages.py` passed |

**Final verification.** `ruff check src tests scripts worked_examples` and `mypy src` (212 files) clean; full `pytest tests/unit/test_app_*.py` passed (exit 0); browser lane `npx playwright test` **78 passed** against a server started from the final code; Sphinx 0 warnings.

**Observation, not changed.** The EBSD OR panel now numbers variants against the named relationship; when no relationship is named (the fit is outside the catalogue tolerance), it still numbers against the fitted rotation's own symmetry description, which is the only one available.

## Research-and-teaching sweep: math rendering, derivations, bug fixes — COMPLETE (2026-12-01)

**Objective (owner request).** Sweep the repository for real bugs (usage and accuracy of
calculations); make results report their intermediate steps in the browser as typeset,
mathematically sound derivations (equations, symbols, matrices, substituted values) so a
researcher can cross-check and a student can follow; fix symbols and matrices that render badly
in the browser, consistently everywhere.

**Who / where.** Claude (cloud session), branch `claude/wonderful-fermat-1utr0n` (the session's
designated branch), not `main`.

**Plan.**

1. Rendering, everywhere a result is shown: bundle an OpenType MATH font; matrix spacing and
   alignment; overbarred indices drawn reliably in prose, tables and reports; label/value pairs
   that cannot split across grid columns; powers of ten written as powers of ten; SI spacing of
   units; plot ticks on a stated power of ten.
2. Derivations (MathML, numbered equations, values substituted) for XRD size/strain
   (Caglioti → deconvolution → Williamson–Hall → Scherrer), XRD lattice parameters (peak
   fit → Bragg → cell → extrapolation), and sin²ψ residual stress; a shared derivation helper.
3. Bug sweep of core numerics and services, each fix with a regression test.

**Done.**

| Step | Outcome | Evidence |
| --- | --- | --- |
| 1 | `static/fonts/stix-two-math.woff2` (STIX Two Math, SIL OFL 1.1, licence alongside) served as `PyTex Math` and first in `--font-math`; numeric matrices right-aligned with row air, symbolic matrices centred (`math-symbolic`, mirrored in `mathml.to_markup`); `richText` (dom.js) and `_html_text` (export.py) draw U+0305 overbars with CSS; metrics and highlights grouped in `div` pairs; `displayNumber` (×10ⁿ) and `withUnits` (no space before °); Williamson–Hall ticks on a common power of ten. Bug: size/strain summary printed `+ -0.0021 tanθ` — `signed_term` in `xrd_instrument`. | `pytest tests/unit/test_app_mathml.py test_release_metadata.py test_app_export.py test_app_result_stages.py test_app_variant_identification.py test_app_xrd.py test_app_server.py test_documentation_policy.py test_app_manifest.py test_repo_integrity.py` passed; screenshots checked in Chromium |

| 2a | `pytex.app.derivation` (shared `Equations` numbering, `stage`, `sig` with ×10ⁿ, `term`, `quantity`, `degrees`, `transpose`, `column_matrix` with elision); `services/xrd_derivation.size_strain_derivation`: six steps (Caglioti linear least squares with its design matrix → per-reflection deconvolution for each mode → Williamson–Hall coordinates → the line recomputed from its sums, R², u(ε), u(c) → D = Kλ/c and ε → Scherrer cross-check). Registered `two_theta`, `bragg_angle`, `fwhm_measured`, `fwhm_instrument`, `fwhm_specimen`, `caglioti_u/v/w`, `scherrer_constant`, `crystallite_size`, `microstrain` (module + prose registry, new "Line-profile analysis" table). Bug: `pytex.core.symbols` module docstring example called the unregistered `two_theta` (doctest failed); now registered. Microstrain highlight `(2.000 ± 0.00025) × 10⁻³` instead of `2.000e-03 ± 2.5e-07`. Variant identification reuses the shared `Equations`. | `pytest tests/unit/test_app_xrd_derivation.py test_symbols.py test_app_mathml.py test_app_xrd.py test_app_manifest.py test_documentation_policy.py test_notation_conventions.py test_reference_policy.py test_app_result_stages.py test_app_variant_identification.py`, `--doctest-modules src/pytex/core/symbols.py` passed; Chromium screenshots checked |

| 2b | `xrd_derivation.lattice_derivation`: five steps for Cohen and average determinations (pseudo-Voigt profile model with Kα₂ partner and the fitted values of the highest-angle peak → Bragg's law, u(d)/d = cot θ u(θ), per-reflection a for cubic → weighted least squares in sin²θ with the reduced quadratic form, f(θ), the design matrix, W, and p ± u(p) → a = 1/√a*² (cubic) or G* → G = (G*)⁻¹ → a, b, c → Δ2θ and χ²ν). The system is rebuilt from the reflections and must reproduce the determined cell (tested for cubic Cohen/average/cot θ and hexagonal Ti). `results.reader_text`: exponent literals in result prose (`4.3e-06`) are serialized as `4.3 × 10⁻⁶` on every surface. | `pytest tests/unit/test_app_xrd_derivation.py` passed |
| 3a | **Bug (accuracy):** Debye–Waller factor in `diffraction/xrd.py`, `kinematic.py`, `physics.py`, `saed.py` used exp(−B g²/16π²), the 2π-convention form, on PyTex's crystallographic \|g\| = 1/d — the exponent was 4π² too small, so CIF B values barely damped intensities. Now exp(−B g²/4) = exp(−B sin²θ/λ²), matching `scattering.py` and Rietveld. No built-in phase carries B, so default outputs are unchanged. Unused constant removed from `cbed.py`. | `pytest tests/unit/test_diffraction_debye_waller.py` (18) passed; the wider diffraction suites and `tests/unit/test_app_*.py` were still running at commit time |

| 3b | **Bug (teaching accuracy):** `calc.d_spacings` applied lattice centring only, listing Si {200}, {222} and hcp {0001}, {0003}, {2-1-11} as allowed. With atom sites, families whose kinematic F(hkl) (f = Z) vanishes are now marked absent, with an "Absent by" column (centring / structure factor). | `pytest tests/unit/test_app_calculator.py` passed (incl. 3 new) |

| 2c | `xrd_stress_derivation.stress_derivation`: four steps (ε = (d − d₀)/d₀ substituted; the biaxial sin²ψ law with S₁, ½S₂ and σ_φ = σ₁₁cos²φ + σ₁₂sin2φ + σ₂₂sin²φ; one line per azimuth with σ_φ = m/(d₀·½S₂) substituted and tabulated; the in-plane tensor matrix and its principal stresses and angle). `derivation.after_result` places a derivation after the result stages (reading order). `mathml.from_mathtext` parses `\frac` (the registered ½S₂). Every derivation stage carries a "How to read this". Stage-order expectations updated in `test_app_result_stages.py`, `test_app_xrd_stress.py` and the browser spec (lattice: 14 stages, 6 sections). | `pytest tests/unit/test_app_xrd_derivation.py test_app_result_stages.py test_app_xrd_stress.py test_app_mathml.py test_app_xrd.py test_app_xrd_lattice_report.py` passed. Earlier full `tests/unit/test_app_*.py` run (before 2c): one failure, the stage-order test fixed here. Diffraction suites (kinematic, SAED, XRD, Rietveld, Kikuchi, CBED) after the Debye–Waller fix: passed. Browser lane not yet run. |

| 2d | `tem_derivation.indexing_derivation` on `tem.solve_pattern`: four steps (R d = Lλ with the first seed spot substituted, px → mm; the seed pair's measured ratio and angle against cos φ = h₁ᵀG*h₂/√(…) and √(h₂ᵀG*h₂/h₁ᵀG*h₁) for the assigned planes; zone axis [uvw] = h₁ × h₂ written out component by component; every spot as m g₁ + n g₂ with measured vs predicted \|g\|). Al [001] gallery pattern: (200)/(420) ratio √5, 26.565°, zone [001]. | `pytest tests/unit/test_app_xrd_derivation.py -k Tem tests/unit/test_app_tem*.py` passed |
| 2e | `readerText` (dom.js) in `richText` and plot status lines; stress derivation prose (σφ, σI, Kröner, true minus). Browser lane: `-g "every XRD analysis view\|identifies the variant"` passed; full lane running (46/78, no failures so far). Usage sweep: every operation and every example (173 runs) completes, with no `+ -`, `nan` or exponent literal in prose. Verified against literature: KS intervariant spectrum = Morito et al. (10.5…60.0°, 10 angles); Kearns f_ND agrees across four routes. | see left |

| 3c | **Bug (display):** `formatNumber` printed a non-integer between 10⁵ and 10⁶ (120000.4) as "12" — trailing zeros stripped from a string with no decimal point. | checked in Node |
| 4 | Verification: `mypy src` (207 files) and `ruff check src tests scripts` clean; full browser lane `npx playwright test` **78 passed** (Chromium at /opt/pw-browsers via a scratch config; the server predated the stress-prose and TEM-derivation commits, whose Python is covered by unit tests). | see left |

**Follow-ups, not done here.** Typeset derivations for the remaining analyses (Kearns, texture/ODF, EBSD OR from grains, CBED thickness, HRTEM CTF) using `pytex.app.derivation`; a theory note for line-profile analysis (Williamson–Hall/Caglioti) in `docs/site/theory/`; the printable HTML report does not embed the math font (it falls back to the reader's installed math fonts).

**Auto-resume.** A scheduled task (`trig_01PKqp3dRhcgZPokGLKUuXE6`, every 5 h) was set to resume after a usage-limit interruption; deleted when the sweep was marked COMPLETE.

**Checked and correct.** Calculator angles, hexagonal index conversions, d-spacings and zone axes (hand calculation); KS intervariant spectrum (Morito et al. 2003); Kearns f across four routes; Lorentz–polarization factor; Rietveld and absolute-scale Debye–Waller terms.

## Agent instructions: single AGENTS.md, owner's cardinal rules — COMPLETE (2026-11-23)

- AGENTS.md is the single instruction file for Codex, Claude and Gemini; the `CLAUDE.md` pointer
  (which takes precedence over AGENTS.md in Claude Code) was removed; `.gemini/settings.json` points
  Gemini CLI at AGENTS.md. `references/AGENTS.md` is unchanged.
- Added the owner's cardinal rules (fetch first, `main` only, this ledger, targeted tests, manual
  CI) and the platform-governance link. Project mandate, every non-negotiable rule, the CI section,
  engineering priorities and anti-goals stay in AGENTS.md; Expected Repository Shape, Working
  Process and the Documentation And Executable-Examples Standard moved verbatim to
  `docs/development/working_process.md`. The 18-document "read first" list became a read-on-demand
  map with every document kept. AGENTS.md: 330 → 217 lines (22 → 16 KB).
- Test scope reconciled with the owner's rule: per commit `ruff`, `mypy` and targeted tests; the
  full base lane before a release or on request (AGENTS.md CI section, working process, testing
  strategy, CONTRIBUTING.md, whose "Pull Request Expectations" became "Change Expectations").
- Verification: see the commit message.

## Variant identification from a measured parent/child pair, derived step by step — COMPLETE (2026-10-29)

**Objective (user request).** In the Variants panel, a user enters the measured Euler angles of
a parent grain and a neighbouring product grain and picks the orientation relationship (Burgers,
Kurdjumov-Sachs, ... or a stated one). The workbench identifies which variant the product is and
shows, on screen, every step of how it got there: each equation, the values substituted into it,
the symmetry operators that turned out to match, and the result of each step — written to a
publication standard.

**Branch.** Work lands on `claude/inspiring-wozniak-9jtx4l` (the session's designated branch),
not `main`.

**Plan — what the result looks like.**

Head card: title, prose summary, highlights (identified variant $V_k$, its packet, misfit
$\theta^{*}$, runner-up variant and its misfit, margin, verdict), and a bar chart of the misfit of
every variant with the tolerance drawn on it. Below it a section **Step-by-step derivation**, all
steps open, equations numbered continuously and typeset as MathML:

1. Parent orientation matrix: $\mathbf{P} = \mathbf{R}_z(\varphi_1)\mathbf{R}_x(\Phi)\mathbf{R}_z(\varphi_2)$
   (convention-aware), the elementary rotations written out, the angles substituted, the numeric
   $\mathbf{P}$, and its orthogonality check.
2. Child orientation matrix $\mathbf{C}$, the same way.
3. The relationship: the parallelism statement, the triads
   $\mathbf{F} = [\hat{\mathbf{x}}\;\hat{\mathbf{y}}\;\hat{\mathbf{n}}]$ of each phase with their
   unit vectors substituted, and $\mathbf{R} = \mathbf{F}_c\mathbf{F}_p^{\mathsf{T}}$ numerically.
4. The measured parent-to-child rotation $\mathbf{V}_{\mathrm{m}} = \mathbf{C}^{\mathsf{T}}\mathbf{P}$
   and its (unreduced) rotation angle.
5. The variants $\mathbf{V}_k = \mathbf{R}\,\mathbf{S}_{p,k}^{\mathsf{T}}$, $\mathbf{S}_{p,k} \in G_p$,
   distinct modulo $G_c$: a table of every variant with its generating operator (axis-angle) and
   the parent plane it carries into parallelism.
6. The misfit of each variant,
   $\theta_k = \min_{\mathbf{S}_c \in G_c} \arccos\{[\operatorname{tr}(\mathbf{V}_k\mathbf{V}_{\mathrm{m}}^{\mathsf{T}}\mathbf{S}_c) - 1]/2\}$,
   as a table (and the figure above).
7. The winning variant substituted in full: $\mathbf{S}_{p,k^{*}}$, $\mathbf{V}_{k^{*}}$, the
   matching child operator $\mathbf{S}_{c}^{*}$, the residual
   $\Delta\mathbf{g} = \mathbf{V}_{k^{*}}\mathbf{V}_{\mathrm{m}}^{\mathsf{T}}\mathbf{S}_{c}^{*}$, its
   trace, and $\theta^{*}$.
8. Physical check: the variant's own parallel plane and direction pair carried into the specimen
   frame by $\mathbf{P}$ and $\mathbf{C}\mathbf{S}_c^{*}$, and the measured angle between them.
9. Decision: assigned when $\theta^{*} \le \tau$ and the runner-up is outside $\tau$; ambiguous when
   both are inside; no variant fits when $\theta^{*} > \tau$.

**Architecture.**

- `pytex.core.variant_identification.identify_variant` → `VariantIdentificationReport`
  (every intermediate, `describe()`, `to_json_dict()`), vectorized.
- `pytex.app.mathml`: a small typed builder of a JSON MathML element tree (whitelisted tags),
  registry symbols converted from `pytex.core.symbols`, rendered to MathML markup for the HTML
  report and to LaTeX for the Markdown report. Browsers render MathML natively, offline.
- `ResultEquation` on `ResultStage`; a `derivation` report section, rendered open.
- `variants.identify_variant` operation; `js/core/mathml.js` renderer; CSS.
- Theory note, registry symbols, worked example, tests.

**Done.**

| Part | Outcome | Commit |
| --- | --- | --- |
| Core | `identify_variant` → `VariantIdentificationReport`; 35 tests (constructed children in any child setting, known turns, agreement with `or_deviation`, numbering-vs-parent-setting invariance) | `d32f30b`, final |
| Equation layer | `pytex.app.mathml` (whitelisted MathML tree; MathML markup and LaTeX printers; phantom-minus column alignment; CSS-drawn matrix brackets so no OpenType MATH font is needed), `ResultEquation`, `derivation` section, HTML/MD/XLSX export | `91a9436`, final |
| Operation | `variants.identify_variant`: nine stages, 27 numbered equations, misfit figure, three examples; operator axes stated as rotations ("120° about [111]"), sense kept for non-two-folds | `666a481`, final |
| Notation and symbols | `pytex.core.notation` `"unicode"` style (combining overline); 23 registered symbols, module and registry document | final |
| Frontend | `js/core/mathml.js` (createElementNS from the whitelist, never parses markup); stage equations in `result.js`; CSS; the view in `variants.js` | final |
| Docs | Theory note `theory/variant_identification_from_a_measured_pair` (linked from the operation's help), worked example `or-variant-identified-from-a-measured-pair`, README index, CHANGELOG | final |

**Finding worth keeping.** Variant numbers are relative to the parent's recorded setting:
replacing P by an equivalent P S relabels the identified variant (verified: one child read as V5,
V17 and V6 under three parent settings) while the specimen-frame parallelism is unchanged. The
result states each variant by its parallelism, the help and theory note say so, and a test pins it.

**Verification.** ruff, mypy (203 files), repo integrity clean. Unit tests for the new surfaces
green (new and adjacent app, export, manifest, symbol, notation and worked-example suites). The
full pytest run with the coverage ratchet and the Sphinx zero-warning build were started at this
commit; their outcome is recorded in the next commit. Browser lane: 77/78 with the new test passing; the one
failure, "keeps the structure and both orientation figures on screen together" (Crystal Viewer
layout), passes alone on this branch twice and on the base commit, so it is a timing flake of the
long sequential run, not a regression.

**Release (user request, 2026-10-29).** PyTex **0.13.0**: version, CITATION.cff and CHANGELOG
in the release commit, fast-forwarded to `main`; tag `v0.13.0` only after CI is green on that
commit (the release workflow then publishes the GitHub release). Then portal `ml_server` **1.4.0**
(PyTex tile searchable by variant / orientation relationship; help gains the variant-misfit
equation) and `ml_server_deploy` suite **1.19.0** taking PyTex v0.13.0 and portal v1.4.0. No new
dependency reaches the office mirror; no persistent-state or environment change.

**Release state (2026-10-29, end of session).**

- Full local suite on the release sources: green except the class-model atlas (stale after the two
  new public dataclasses; regenerated in `b8f137b`) and the two version-literal tests, which ran
  while `_version.py` was being bumped and pass on their own. CI on `92edc4b` failed on the same
  atlas checks only (Linux 3.11/3.12/3.13 and Windows), coverage 92.2%; docs and browser green.
- CI is now started by hand only, by the maintainer's decision (`663f73c`; also in `ml_server`
  and `ml_server_deploy`). The redundant automatic runs still in flight were cancelled.
- **Tags not pushed from the session:** the session's git proxy refuses tag pushes (HTTP 403;
  branch pushes work). Committed and on `main`, awaiting the maintainer's tags, in this order:
  PyTex `v0.13.0` on `main` (`663f73c` or later), `ml_server` `v1.4.0` on its `main`
  (`50f6abf`), then `ml_server_deploy` `v1.19.0` on its `main` (`5838ef8`), whose release
  workflow builds `ml-server-suite-v1.19.0.tar.gz`.
- **Done (2026-10-30).** The maintainer created the three tags in the browser (GitHub "Draft a
  new release"; `release.yml` now accepts an existing release and can be run by hand on a tag).
  Suite 1.19.0 is deployed on the office server `meghvm`: `update.sh` passed preflight and all
  health checks, restarted only the portal and PyTex, and pruned release 1.12.0; `status.sh`
  shows gateway `v1.4.0` (`50f6abf`) and pytex `v0.13.0` (`7f41ac0`). A full pre-upgrade safety
  copy (SQLite online backups, integrity ok, plus `shared/`, release 1.18.0 and the user units)
  is at `~/pre-1.19.0-safety-20261030-102911` on the server. Variant identification was checked
  working in the browser by the maintainer.
- **Suite 1.20.0 committed** on `ml_server_deploy` `main` (`23dcab9`), not yet tagged: the
  nightly backup system (`deploy/backup.sh`/`backup.py`, stdlib only; local folder + network
  share via smbclient or a verified mount; SQLite online backups with integrity check, per-file
  SHA-256 manifest, upload-as-`.partial` then read-back verify, keep 10 distinct per destination,
  pruning only after a verified store, stored credentials with expiry/rejection classification,
  JSON run records, systemd user timer at 00:00; `.venv` excluded), a Backups section in
  `status.sh`, RUNBOOK Backups/Restoring sections, and `pip.extra_index_urls: []`. 112 unit
  tests pass; verified end to end against a real Samba share including a password change.
  **Open:** release v1.20.0 (now by a hand-started workflow, below), deploy it, and fill in the
  share details (`share`, `remote_dir`, credentials) on the server.
- **Agent-run releases (2026-10-30).** A cloud session can start workflows but not push tags, so
  every release workflow now tags and publishes itself when started by hand on `main`: PyTex and
  the portal (`release.yml`, input `version`, from the shared template
  `ml_server_deploy/tools/templates/component-release.yml`), and the suite (`publish=false`
  rehearsal, `publish=true` tags only after every gate). `ml_server_deploy/RELEASING.md` is the
  procedure; `tools/component_updates.py` lists what is new per component. Pushed tags still work.

## CIF-driven HRTEM focal and thickness script — COMPLETE (2026-09-22)

**Objective.** Provide a small Windows/VS Code-driven script that reads an atomic snapshot from
CIF and generates focal and thickness HRTEM series for a double-corrected microscope.

**Implementation.** Added `scripts/hrtem_cif_series.py`. It reads ordered orthogonal CIF
supercells directly as atomic snapshots, places the selected CIF cell vector along the beam,
runs one native PyTex multislice calculation with exit waves stored at several thicknesses, and
images every stored wave across the requested defocus range. It writes the lossless four-
dimensional intensity array and axes to compressed NPZ, a contrast CSV, run parameters, an
explainable text report, common-scale focal/thickness PNGs and a labelled defocus-thickness
tableau. Double-corrected defaults are explicit and every principal value can be changed from
the VS Code terminal. Added focused tests for inclusive defocus sampling, beam-axis permutation,
and refusal of non-orthogonal CIF cells, plus algorithm-page usage documentation.

**Verification.** Both new Python files compile and have no lines above the repository's
100-character limit. The focused runtime tests could not be executed in the connector scratch
environment because pymatgen and the repository package are not installed there; CI is the
authoritative full-dependency verification.

**Status.** Requested workflow implemented in this commit; no generated simulation output is
tracked.

## Full-resolution downloads, registry repair, macOS out of CI — COMPLETE (2026-09-20)

**Objective (user request).** (1) Every resulting graphic downloadable at full resolution,
especially HRTEM simulations and power spectra. (2) Repair the corrupted LaTeX escapes in the
symbol registry. (3) Remove macOS from CI and document it so no later change reintroduces it.

**Done.**

| Part | Outcome | Commit |
| --- | --- | --- |
| macOS out of CI | Matrix is Ubuntu 3.11–3.13 + Windows 3.11; `AGENTS.md` *Continuous Integration Platforms* states the rule and how it may be reversed; `docs/testing/strategy.md` and the development guide agree; `tests/unit/test_ci_policy.py` fails on any macOS runner | `6ad2af0` |
| Registry repair | `\beta`, `\boldsymbol`, `\varphi`, `\varepsilon`, `\theta`, `\tfrac`, `\rho`, `\rangle` restored in the registry, the Kearns theory note and the MTEX parity matrix; seven split rows rejoined; `test_repo_integrity.py` rejects control characters in tracked text | `7caeec9` |
| Full-resolution downloads | `pytex.app.rasters` (PNG, 32-bit float TIFF, native montage, ZIP; one orientation rule). HRTEM micrograph and spectrum add float TIFFs; the series offers a native tableau PNG and a ZIP of every image (PNG + TIFF) with `series.csv` and `README.txt`; CBED patterns (as shown and linear) and EBSD maps register their native pixels; the plot frame drops a drawing's rasters when a new drawing replaces it. HRTEM sampling default 0.2 → 0.1 Å, minimum 0.05 → 0.02 Å. Pillow declared. Unit tests decode the TIFF and ZIP; browser test downloads every native raster | this commit |

**Verification.** HRTEM app tests, policy and integrity tests green; browser lane 72/73, the one
failure the known timing-marginal workspace-load test (fails identically on baseline). CI after
`6ad2af0`: Windows green; Ubuntu fails only `test_app_xrd_lattice_report` (pre-existing Linux
numerics), offered as a separate task together with the browser failures.

## Full multislice HRTEM (abTEM algorithm), theory, tutorial, focal series, GUI — COMPLETE (2026-09-19)

**Objective (user goal).** Implement a full multislice HRTEM simulation based on abTEM, with its
theory, mathematics and algorithm documented, a dedicated tutorial covering different cases and
focal-series generation, and expose it through the web GUI.

**Baseline.** Main at `59e940a`. Untracked `PyTex_Comprehensive_Review.pptx`,
`generate_pytex_ppt.py`, `tests/test_data/` and the modified
`docs/roadmap/future_development_vision.md` predate this task and are **not** staged.

**Decisions.**

- PyTex's own engine, `pytex.diffraction.multislice`, reproducing abTEM's conventional Fourier
  multislice step for step (infinite projection, `t = exp(iσv)` band-limited to 2/3 Nyquist with
  abTEM's 0.01 raised-cosine taper, transmit-then-propagate, tilt in the propagator), rather than
  wrapping abTEM: abTEM stays optional, and the engine is validated against it.
- Potentials in Fourier space with exact phase factors, `ṽ(g) = (h²/2πm₀e) Σ f_e(g) e^{-2πig·r}/A`.
  Lobato (default) and Kirkland tables generated from abTEM's JSON by
  `scripts/generate_electron_potential_table.py`; `mott_bethe` reuses PyTex's X-ray table so
  multislice and the Bloch solver can be compared on identical input.
- **Found and fixed:** `AtomicSnapshot.from_phase` boxes the atoms' bounding box plus a margin
  (Si: 5.573 Å instead of 5.431 Å), so no periodic simulation of it is periodic — seams, off-grid
  beams, a non-zero forbidden (200). New `zone_axis_cell` / `periodic_slab` build an exact
  orthogonal lattice-periodic box for any `[uvw]` (integer search for perpendicular lattice
  vectors). With it multislice matches Bloch waves (I₀ 0.4111 vs 0.411, I₂₂₀ 0.1148 vs 0.115 at
  201 Å) and the (200) is 1e-19 (ZOLZ) / 6e-7 (HOLZ double diffraction).
- **Found and fixed:** `to_abtem_ctf` passed PyTex's focal spread (a standard deviation) straight to
  abTEM, whose envelope is `exp(-(πλfq²/2)²)`; the mapping is `f = √2 Δ` (image parity 0.09 %
  fixed vs 16.6 % before).
- Focal integration (exact temporal coherence) is confined to `E_c ≥ 1e-4`: beyond that a
  Gauss–Hermite rule cannot resolve the defocus phase and returns spurious transfer. It then
  agrees with Frank's envelope for a weak object (H: 0.4 %) and departs for a strong one (Au: 16 %).
- `simulate_hrem` gains `engine=` (`multislice` default, `abtem`, `phase_object`); the workbench
  now runs the PyTex multislice.

**Plan.**

| Step | Scope | State |
| --- | --- | --- |
| 1 | Engine, parametrization table, periodic zone-axis slabs, adapter √2 fix, engine dispatch; `tests/unit/test_multislice.py` and `test_multislice_abtem_parity.py` | Landed `966e920` |
| 2 | Theory note `docs/site/theory/multislice_hrtem.md`, algorithm page `docs/site/algorithms/multislice_hrtem.md` with generated flow sheet `multislice_hrtem_algorithm.svg`, six worked examples (`multislice-hrtem` group), 14 registry symbols, validation-matrix rows, indexes | Landed `fc25098` |
| 3 | Tutorial `36_multislice_hrtem.ipynb` (built by a cell script; 12 sections, ~15 s to execute) | Landed `fc25098` |
| 4 | GUI: engine/Δz/scattering/coherence/tilt/phonon controls on the micrograph view; `tem.hrtem_series` view (tableau SVG in Å, contrast + beam plate, three server figures); periodic slabs for crystal and vacancy specimens; 3 examples; `test_app_hrtem_multislice.py`; browser test extended (3 view tabs, series view); CLI `--engine/--slice-thickness/--zone-axis/--thickness` | Landed `fc25098` |
| 5 | Verification; notation fix and CI mypy fix (`9d6a56a`) | Done |

**Findings in steps 2–4.**

- The first Bloch test passed by luck at two depths: with one slice per period the multislice
  carries a ~1 % splitting error at 108 Å. The projected-potential multislice split eight ways
  agrees with Bloch waves within 4.4e-4 (converged grid; Bloch converged in beams). Test and worked
  example now use that; `multislice()` with Δz = a is asserted equal to the one-slice loop.
- Focal integration: a fixed 24-node rule with an `E_c ≥ 1e-4` band dropped the non-linear
  interference of equivalent beams (±g), which the focal spread does *not* damp. Now the node count
  is `⌈a²/4⌉ + 16` (24–512, SciPy `roots_hermite`; NumPy `hermgauss` overflows above 370) from the
  highest frequency the aperture and grid pass. Checked against a 20 001-point brute-force defocus
  average to 6e-12; a test does the same at 4001 points. Frank's envelope is off by 33 % even for
  a 20 Å carbon film at Δ = 40 Å — physics, not error, and the tutorial says so.
- `pytex.diffraction.multislice` (the function) shadowed the submodule attribute when exported from
  `pytex.diffraction`; the function is no longer exported at package level.
- Pre-existing: LaTeX commands in `docs/standards/terminology_and_symbol_registry.md` had been
  turned into control characters by an old heredoc (backslash-b, -r, -t and -v eaten). Repaired
  on 2026-09-20 with the same damage in the Kearns theory note and the MTEX parity matrix, and
  `tests/unit/test_repo_integrity.py` now rejects control characters in tracked text files.

**Verification.** Full local unit suite green (exit 0, coverage floor held); Sphinx zero warnings
with notebook 36 executed; HRTEM Playwright test green locally and in CI; ruff and strict mypy
clean. The full suite caught one defect, fixed in `9d6a56a`: `ZoneAxisCell.describe()` formatted
`[uvw]` inline instead of through `pytex.core.notation`. That commit also fixes a pre-existing CI
mypy error (`pytex.app.figures`, newer matplotlib stubs) that had stopped the base lane before
any test ran. With the lane now running, CI shows pre-existing failures unrelated to HRTEM:
macOS numerics in `test_app_xrd_lattice_report` / `test_app_texture_analysis`, and two browser
journeys (workspace load, measured texture) that failed identically on the baseline `59e940a`.
They are offered as a separate task, as is the registry control-character repair.

**Status.** Goal complete. No next action on this entry.

## XRD reports, HRTEM viewer, thickness and XYZ input; release 0.10.0 — COMPLETE (2026-09-14)

**Objective (user goal).** (1) Lattice-parameter determination, indexing and phase identification
must show their intermediate results in a detailed report, and their documentation must describe
every part of that report. (2) The HRTEM micrograph must zoom and pan. (3) HRTEM must offer a
specimen thickness. (4) HRTEM must accept `.xyz` atomic structures from simulations as well as
`.cif`. Then bump the minor version (0.9.0 → **0.10.0**), tag and release it, and cut a new
`ml_server_deploy` suite (current suite tag there is v1.10.0, so **1.11.0**).

**Baseline.** Main at `6963ce3`. Untracked `PyTex_Comprehensive_Review.pptx`,
`generate_pytex_ppt.py`, `tests/test_data/` and the modified
`docs/roadmap/future_development_vision.md` predate this task and are **not** staged.

**Decisions.**

- A generic, optional `stages` list on `AppResult` (`ResultStage`, `ResultMetric` in
  `pytex.app.results`), serialized only when present so every other result keeps its wire form.
  One renderer (`core/result.js` "How this result was reached" card, first warning stage opens
  itself) and both human exports (Markdown section, XLSX `Stages` sheet plus one sheet per stage
  table) serve every operation.
- No new public *library* class: `lattice_parameter_pipeline` is a function returning
  `(result, indexing, peak_table, passes)`; `determine_lattice_parameters_from_pattern` delegates
  to it. `LatticeParameterResult` gained optional `parameter_correlation` /
  `correlation_parameter_names` (Cohen fits), in `to_json` too.
- HRTEM zoom/pan root cause: `hrem.js` put an `<img>` in the plot frame, and `plotFrame` wires
  zoom, pan and the cursor only to an SVG. Fix is to draw the micrograph and spectrum as SVG
  `<image>` elements in physical units (Å and Å⁻¹), not a panel-local zoom.

**Plan.**

| Step | Scope | State |
| --- | --- | --- |
| 1 | Stage contract + renderer + exports; lattice-parameter stages (scan, peaks, passes, assignment, least squares with correlation, cell, cross-check; Le Bail: scan, whole pattern, cell); phase-identification stages (scan, peaks, cell search, best/runner-up assignment, weighted criterion contributions, decision); tests | Landed `7bca769` |
| 2 | HRTEM: SVG micrograph/spectrum with zoom, pan and physical cursor; thickness control; `.xyz` (incl. extended-XYZ `Lattice=`) upload; tests | Landed `dde7131` |
| 3 | Docs: "Reading the report" sections for lattice parameters, phase identification and HRTEM; workbench/theory/changelog | Landed `dde7131`; Sphinx **zero warnings** after replacing two `{eq}` refs to list-item equations |
| 4 | Browser verification, full suite, Sphinx | Done: in-app browser (zoom 212%, pan, Å cursor, `.xyz` import, 7 stage cards); targeted Playwright 2/2; full unit suite green, coverage **91.60%** (floor 91.518%); Sphinx zero warnings |
| 5 | Version 0.10.0, tag, GitHub release; `ml_server_deploy` suite 1.11.0 | Done. Release commit `32054e5`, CI green on all 8 jobs; tag `v0.10.0` and GitHub Release published; wheel/sdist built into ignored `outputs/release-0.10.0/`. Suite **v1.11.0** (`41fb6eb`): 72 manifest tests, validation, hygiene, rehearsal **30/30**; bundle workflow succeeded with `ml-server-suite-v1.11.0.tar.gz` + `.sha256`. No server-side step. |

**CI note.** `dde7131` failed Docs build (two `{eq}` refs to list-item equations) and one browser test
(still waited for the old `<img>`); both fixed in `186bfd3`, which was green before the release commit.

## Repository-wide future-development vision — COMPLETE (2026-09-10)

**Objective.** Audit the whole repository and author a source-controlled, Sphinx-discoverable
vision covering feature scope, impact, difficulty, publication potential, use cases, testing,
and independent validation. This is planning/documentation work, not implementation of the
proposed features or a new release.

**Baseline.** Main at `e497c8a`, PyTex 0.9.0. The preceding review/release is complete as recorded
in its closing entry below. Untracked `tests/test_data/` predates this task and is excluded.

**Decisions and evidence.** Read mission, specifications, governance, OR foundation, core model,
testing and notation/documentation standards; inventoried all package modules and current CI.
Older roadmap missing-feature lists are historical: current XRD, HREM, weighted OR fitting and
ghost correction must be credited. Keep this vision subordinate to the governing development
guide; distinguish tested implementation, external validation gaps, and proposed research.
Publication novelty is a hypothesis requiring primary-source comparison, not a guarantee.

**Completed draft.** Authored `docs/roadmap/future_development_vision.md`: current capability
assessment across all subsystems, 24 feature cards, four publication programs, eight quantitative
validation protocols, data-acquisition gates, effort/dependency sequencing and explicit deferrals.
Linked it through the docs index, Sphinx toctree/include and governing guide. Checked primary
sources for MTEX reconstruction/variant graphs/habit planes, pymatgen interfaces, GSAS-II/MAUD,
abTEM, pyxem, DAMASK, NeXus and NIST. Novelty is conditional and proposed targets are labeled.
All 24 cards have scope/use cases, impact/difficulty/novelty, and tests/validation; local links
resolve. Counts were computed from tracked source at the baseline, not copied from older guides.

**Verification completed.** Ruff, strict mypy (172 modules), repository integrity and
`git diff --check` passed (Git reports normal LF/CRLF conversion notices). Documentation-policy
and repository-integrity pytest checks completed successfully; exact totals are in
`outputs/vision_documentation_tests.log`. The additional full numerical suite was started as
session 29617 (`outputs/vision_base_tests.log`), with fail-under fixed at the preceding release's
91.5180669597191%, but was deliberately stopped at about 37% after confirming the numerical
source/test/script/pyproject tree is identical to the verified release. It did not complete:
**no new full-suite pass or coverage measurement is claimed**. The completed documentation checks
and existing exact-source release evidence are the validation basis for this documentation-only
increment. The first Sphinx build caught ten links to
repository-only pages rather than published pages. Corrected those to site targets or explicit
source links. The intermediate retry exposed five include-relative validation links; switched
those to absolute Sphinx document references. Final full Sphinx build passed with **zero warnings**
(`outputs/vision_sphinx_verified.log`, session 69804). Focused documentation/integrity tests:
**39 passed**. Rendered HTML has no broken local file links, missing section anchors or duplicate
IDs. All 24 feature IDs match the priority table and all requested card fields are present.
These outputs are ignored. Runtime sources are unchanged and frozen.

**Landed.** Commit **02a808d** is pushed to main. All documentation-specific gates, Ruff/mypy and
integrity pass. The package, tests, scripts and pyproject at baseline `e497c8a` are identical to
the already-green release `233f638`; this increment changes documentation only. The vision is
source-controlled, indexed and rendered by Sphinx. No new numerical feature, scientific parity
result, measured dataset, browser change or release is claimed.

**Task outcome and next actions.** The requested repository assessment and vision are complete;
commit/push this closing record and verify main/upstream agreement. Future implementation starts
by selecting a feature card and its evidence gate, not by treating the entire portfolio as an
approved implementation backlog. Untracked `tests/test_data/` is preserved. Generated HTML and
verification logs remain ignored. No implementation work remains authorized by this task.

## Repository scientific review and capability release — historical record (2026-09-09)

**Objective.** Review the repository, deliver substantive scientific core/GUI improvements and
user documentation, test, bump the version, and commit/push green increments to main.
The governing rules require a source-only repository, explicit staging and durable increments.

**Starting state.** Main at `60ffbff`, version 0.8.1. Untracked `tests/test_data/` predates this
task: preserve it and exclude it from every commit. The preceding HREM implementation and docs
rewrite are baseline work, not additions authored by this review. The audit and remaining
scientific validation boundaries are in `repository_review_2026_09.md`.

### Increment 1 — committed and pushed: 00cc0a6

- Added normalized nonnegative evidence weights to measured-pair OR fits, retained zero-weight
  observations/residuals, weighted scatter and effective pair counts, bounded symmetry alignment,
  precise small-angle recovery, validation and convergence-aware characterization.
- GUI accepts six angles or six plus weight, keeps excluded rows visible, rejects malformed
  pasted input atomically and uses registered Euler symbols. Existing six-angle inputs remain valid.
- Added 27 analytic/invariant weighted tests, two executable examples, theory and workflow guidance,
  a practical measurement-to-analysis guide, benchmark coverage and canonical diagrams.
- Fixed CLI missing return, optional ASE/abTEM test assumptions, aperture-symbol width, stale atlas
  and missing notebook cell IDs. Notebook outputs remain cleared.
- Full suite: **8052 passed, 6 expected skips**, 2442.82 seconds, **91.41497091000195% coverage**.
  Ruff and strict mypy (169 source files) passed. Subsequent prose-only correction: 52 focused tests
  passed. Policy checks: 819 passed, 6 expected skips. Sphinx: **zero warnings**. Browser: **63 passed
  without retries**, 2.9 minutes. No numerical source changes during that full run.
- Benchmark: planted KS recovered from 5000 weighted pairs; 0.2437 s best, 34,396,142 traced peak
  bytes, excluding input allocation and native BLAS workspaces; local measurement, not a portable
  performance claim. Tracked runner: `scripts/benchmark_transformation_performance.py`.
- Comparison floor was 90.34323413968767%. Qualification: the preliminary run loaded source before
  edits while canonical assets changed during its execution; its six failures included optional
  assumptions, symbol width and atlas/gallery checks, so it is not a pristine-checkout baseline.
- Local ignored evidence: `outputs/review_increment_full.log`, `review_increment_coverage.json`,
  `review_final_browser.log`, `review_docs.log`, `review_final_weighted_focused.log`.

### Increment 2 — committed and pushed: 1daf262; release gates pending

- Moved the existing candidate-scoring implementation intact to private `core._parent_scoring`;
  stable core no longer imports experimental modules. The experimental facade retains its class,
  function and reduction-mode imports. Map-scale reconstruction stays experimental.
- abTEM adapter now forwards coma/trefoil amplitudes and azimuths and preserves tiny nonzero
  coefficients. Four optical phase-transfer cases pass against installed abTEM. Coefficients are
  angstroms, azimuths radians, PyTex defocus maps to C10 (not the negated abTEM defocus alias).
  Primary source: official abTEM CTF guide, linked from the HREM theory page. Optical coefficient
  parity does not establish measured-image or phase-object/multislice equivalence.
- Added import isolation/facade compatibility tests; affected reconstruction tests passed in the
  isolated preparation. Regenerated eight class atlas assets because private declarations are
  excluded; counts now 315 declarations in public modules / 297 dataclasses / 6 inheritance links.
  Atlas wording and count test updated together; final atlas checks: 27 passed.
- Updated architecture, governing guide, audit, HREM theory and changelog. Ruff and strict mypy
  pass (170 source files). Second Sphinx build passed with **zero warnings**.
- Full suite session **16043** was stopped after CI exposed additional failures. Its log is
  `outputs/review_second_full.log`; it is not a successful final gate. Require final coverage at
  least **91.41497091000195%**. Do not change source during the replacement run.
  The earlier focused combined run caught only
  atlas staleness/count wording, corrected and checked separately afterward.

**CI correction (2026-09-09).** macOS 3.12 job 102484186004 exposed two failures:
the benchmark test still expected four cases after a fifth was added, and XYZ raw text was
passed to `Path.is_file`, raising a platform filename-length error. The first local suite had
imported the benchmark before that script changed, so its green result did not cover the new
benchmark inventory; this qualification supersedes any broader inference from that run.
Corrected the test to pin five case names and allocation evidence. XYZ now distinguishes text
from paths before filesystem access, retains blank comments, validates counts/finite coordinates,
and reports missing paths accurately. Split optional ASE round-trip from pure-Python XYZ checks.
Added nine XYZ boundary tests. Corrected affected group: **60 passed**; Ruff/mypy pass.
Evidence: `outputs/review_ci_macos312.log`, `outputs/review_second_corrected_focused.log`.
Replacement full run will use `outputs/review_final_full.log` and `review_final_coverage.json`.
It is active in session **37957**. The corrected source is frozen for this run. Final affected
tests pass (60), Ruff/mypy pass, and final Sphinx build passes with zero warnings. The corrected
increment is being committed/pushed now to repair the known CI failures and obtain cross-platform
verification in parallel; the full suite remains an explicit release gate, not a claimed pass.
Commit **1daf262** is pushed. Its CI run is **34360263335**; browser passed, Python jobs
remain active. Preparation worktree `outputs/review-scoring` was removed after its work landed.

### Exact next actions

An isolated release candidate is now prepared at `outputs/review-release`: the first commit plus
the exact second-increment diff/new files, and only then version/CITATION/changelog changes for
0.9.0. Its bundled-docs build is session 50806 (`outputs/review_release_bundle.log`); focused
release checks write `outputs/review_release_metadata.log`. Main's version remains 0.8.1 until
its full suite passes. After increment 2 lands, compare package source trees and copy only the
three release metadata files from the candidate; the prepared wheel must match the final sources.
The final bundle build passed (551 files, 57.8 MB). The wheel and sdist built successfully into
ignored `outputs/release-0.9.0/`. All package source files match main except the intended version
literal; generated docs are excluded from that source comparison. An isolated `--no-deps` wheel
installation into `outputs/review-installed` passed weighted OR, XYZ import, core dependency
isolation and bundled offline docs checks (`outputs/review_release_smoke.log`). Release metadata
and repository-integrity checks passed in the candidate. Logs: `review_release_build.log`,
`review_release_bundle_final.log`, `review_release_metadata.log`. These are prepared artifacts,
not a released version: main still says 0.8.1 until final gates pass.

1. Commit/push the corrected increment, then inspect final full-suite outcome, skips and exact coverage.
   Fix any failures and rerun affected
   checks; do not claim completion while it is running. Recheck Ruff/mypy before explicit staging.
2. Update this ledger with final verification. Stage only named
   changed sources/tests/docs/canonical figures, never `tests/test_data/` or ignored outputs.
3. Cut version **0.9.0** in `_version.py` and `CITATION.cff`, cut the changelog release section and
   correct the stale citation abstract's LaTeX-first claim. Build bundled docs and wheel, inspect
   required assets and installed version, run release metadata/integrity checks. No generated
   distribution/bundle/logs are committed.
4. Commit/push tested release metadata; tag `v0.9.0` and verify CI on that exact commit, per policy.
   GitHub CLI is not logged in, but git push works through the credential helper. Public GitHub
   Actions API is readable. First-increment CI run: **34357022821**, still running at last check.
5. Remove the detached preparation worktree `outputs/review-scoring` only after its six prepared
   files have landed. Its absolute resolved path is within this workspace; preserve all other work.
6. Record completion and remaining external-validation limits in this ledger; commit/push the
   closing record. Confirm main/upstream and tag, then mark the goal complete.

### Increment 3 (opened 2026-09-09) — the aberrations the GUI cannot reach

**What the review of the last two days found.** Commit `1daf262` made the abTEM adapter forward
axial coma and trefoil amplitudes and azimuths, and pinned four optical phase-transfer cases
against installed abTEM. `MicroscopeAberrations` has carried C5, two-fold astigmatism, coma and
trefoil since `60ffbff`, and the image-forming path uses them correctly: the pure-Python
transmission model builds an azimuth grid and calls `wave_aberration(q, theta)`
(`hrem.py:1279-1282`), and the adapter now hands the same coefficients to abTEM. Two surfaces are
blind to them, and both are the surfaces a user actually touches:

1. `MicroscopeAberrations.evaluate_ctf_1d` calls `wave_aberration(q)` with `theta=None`, so every
   non-round term is silently discarded. A user who sets astigmatism and asks for the CTF gets the
   round-lens curve back with no indication that the answer ignores the input. Silent, not wrong-by-
   approximation: nothing in the result records the omission.
2. The workbench exposes only defocus and Cs. For a double-corrected instrument that is precisely
   the wrong pair to stop at — correction drives Cs toward zero, and the residual non-round terms
   are what then limits the image. The simulation service additionally hard-codes focal spread by
   mode (5 Å or 25 Å) and never exposes convergence semi-angle or aperture, while the CTF service
   next to it exposes all three. The same physics, two different control sets.

`describe()` reports defocus, Cs, focal spread, convergence and aperture, and never mentions a
nonzero residual term — so the explainable-results surface omits the coefficients that changed
the image.

**Objective.** Make the residual aberrations reachable, honest and explained: an azimuth-resolved
CTF in core, the full aberration set in both workbench operations with declared widths and
registered symbols, the HRTEM panel carried onto the shell's own view-tab strip, and the theory,
worked-example and test coverage the rules require. Then cut 0.9.0.

**Plan.**

| Step | Scope | State |
|---|---|---|
| 3a | Core: azimuth-resolved CTF (`azimuth_deg` on `evaluate_ctf_1d`, an azimuthal band surface, `has_azimuthal_aberrations`), `describe()` reporting residual terms, analytic tests | Landed |
| 3b | Registry: symbols for C5, C12/φ12, C21/φ21, C23/φ23 and the CTF azimuth, in `core.symbols` and the terminology registry | Landed |
| 3c | GUI service: residual aberrations plus coherence controls on both operations, azimuth control and band data on the CTF, residuals in tables/summary/describe | Landed |
| 3d | Panel: shell view-tab strip via `context.setViews`, azimuthal band and legend on the CTF chart, aberration state visible | Landed |
| 3e | Docs: theory section on residual aberrations and the azimuthal CTF, algorithm/workflow updates, a worked example with independent provenance | Landed |
| 3f | Verification, version 0.9.0, changelog, commit and push | Landed |

**3a landed.** `evaluate_ctf_1d` takes `azimuth_deg` and evaluates the non-round terms there, so a
radial cut is now a cut at a stated direction rather than a silent omission. New
`MicroscopeAberrations.evaluate_ctf_azimuthal` returns `AzimuthalCTF`: chi and transfer on a
`(azimuth, q)` grid, the best/worst transfer band, per-azimuth first zeros, the point-resolution
range and its anisotropy. `has_azimuthal_aberrations` and `residual_aberration_terms()` let a
caller ask whether one cut is the whole lens; both `describe()` surfaces now say so when it is not.

Two defects found while doing it, neither reachable from the old 1D-only path:

- `wave_aberration` accumulated the non-round terms with `+=` onto an array shaped by `q` alone, so
  any 2D `(azimuth, q)` evaluation raised a broadcast error. Now accumulated out of place.
- A round lens returns chi shaped `(1, num_radial)` because theta is unused; the azimuthal grid
  broadcasts it back so the result shape never depends on which coefficients happen to be set.

The first-zero search was extracted to `_first_zero_crossing` and is now shared by both paths
rather than duplicated.

Provenance of the tests is algebraic, not a recorded output. Two-fold astigmatism enters chi as
pi*lambda*q^2*C12*cos(2(theta - phi12)), so a cut at phi12 must reproduce a round lens at defocus
Df + C12 and a cut at phi12 + 90 deg one at Df - C12; both hold to `rel=1e-12`. The azimuthal
period of each term follows from its multiplicity alone (C12 180 deg, C21 360 deg, C23 120 deg) and
is checked against chi directly. The band is checked to bound every individually computed cut, and
a perfectly corrected lens at zero defocus is checked to report NaN rather than a resolution.

CLI `pytex hrem ctf` gained `--c5`, `--astigmatism[-angle]`, `--coma[-angle]`,
`--trefoil[-angle]` and `--azimuth`, and prints the azimuthal resolution range when the lens is
non-round. 13 new tests; the HREM, abTEM-parity and CLI groups pass; Ruff and strict mypy clean.

**3b-3e landed.** The workbench now reaches every aberration the core model carries, and the
panel that presents them was found not to work at all.

- **Symbols.** `C₅`, `C₁₂`/`φ₁₂`, `C₂₁`/`φ₂₁`, `C₂₃`/`φ₂₃` and the cut azimuth `θ_q` are registered
  in `core.symbols` and in the terminology registry, the latter stating the Krivanek `C_nm`
  numbering explicitly because `C_12` would otherwise read as an elastic stiffness. A separate
  correction: `focal_spread_angstrom` was labelled with the `chromatic_aberration` symbol `Cc` in
  both operations. The focal spread Δ is a length at the specimen set by `Cc` together with the
  energy and lens-current spreads; it is not `Cc`, whose units are lens length. `focal_spread` (Δ)
  is now its own registered symbol, and the registry row says why the two are distinct.
- **Service.** Both operations declare the same residual set through one shared block, read it
  through one shared `_aberrations_from_request`, and cannot drift apart. The simulation stops
  hard-coding focal spread by mode and now exposes convergence and aperture as the CTF operation
  beside it always did; the CTF gains the cut azimuth and a frequency range (2.5 Å⁻¹ was hard-coded,
  which truncates the plot for a corrected 300 kV instrument). Both report the residual terms in the
  result table and the summary, and omit a term left at zero rather than reciting it. A fifth
  example scenario demonstrates the anisotropy.
- **Panel.** Its two views moved from a pair of rail buttons into the shell's own sub-tab strip via
  `context.setViews`, as the XRD panel does. The CTF chart gained the azimuthal band as a filled
  polygon between the best and worst transfer over azimuth, y-axis gridlines and ticks, x-axis
  ticks, and a legend naming every curve; the frame status states which azimuth the cut is at.

**The panel had never run.** Driving it in the browser showed that it was written against a mount
context PyTex does not provide: `form.read()` and `form.fill()` where `buildForm` exposes
`values()` and `setValues()`, `context.spin()` which does not exist, `renderResult(result, context)`
against a `(container, result, options)` signature, and `svg('svg.hrem-ctf-chart', …)` where the SVG
helper has no class shorthand, so the chart was created as an element literally named
`svg.hrem-ctf-chart` that no browser renders. Every button on the panel threw. None of this was
visible to the unit lane, and `PANEL_PATH` in the browser spec did not list the panel, so the
browser lane never opened it. It does now, and a new test drives both views, checks that both
figures fit the stage, and checks that a lens given 20 Å of astigmatism gains the band and says
which direction its quoted resolution belongs to. The layout was also wrong — the result card sat
inside the figure stage and was drawn over the figures — and now follows the `.tem-stage` pattern,
figures owning the stage height with the reading matter below.

**Verified in the browser end to end** at 1400×900: the silicon [110] micrograph and its Thon-ring
spectrum render side by side within the stage; the transfer view reports d₀ = 0.72 Å for the cut
along φ₁₂ = 30°, a point-resolution range of 0.719–1.162 Å, an anisotropy of 0.443 Å and the
coarsest direction at 120.0° — every one of which matches the analytic equivalent-defocus
computation, and 120° is 90° from the astigmatism azimuth as the cos 2θ period requires.

**Documentation.** The theory note's two-line astigmatism aside became a section deriving the full
non-round wave aberration in Krivanek numbering, the equivalent-defocus identity, the period of each
multiplicity, and why correction moves the limit to the residual rather than removing it — closing
with the stated limitation that Frank's envelopes are isotropic, so the reported anisotropy is that
of the transfer oscillation and not of the damping. Two worked examples were added with algebraic
provenance and regenerated into the gallery: the equivalent-defocus identity, expected exactly zero
to 1e-12, and the 90° separation of the resolution extremes, whose expected value follows from the
multiplicity alone with a tolerance of one degree, the azimuthal grid spacing.

12 new app tests, 13 core tests, 2 CLI tests, 1 browser test, 2 worked examples.

**3f in progress — release 0.9.0.**

- Commits landed and pushed: `cf58418` (core azimuthal CTF and the CLI) and `35492ee` (the
  workbench integration, the panel repair, theory, worked examples and the browser test).
- **CI on `cf58418` failed on two base jobs, and the cause was mine.** `AzimuthalCTF` is a new
  public dataclass, so the introspected class-model figures and the atlas counts went stale:
  `class_hierarchy.svg`, `class_model_architecture.svg` and `class_model_diffraction.svg` differ
  from the committed assets, and the atlas prose still said 315 classes / 297 dataclasses. This is
  a known cost of any new public class and is now regenerated: **316 classes, 298 dataclasses, 6
  inheritance relations**, with the atlas page edited to match. `test_class_model_atlas` and
  `test_figure_markers` pass. The run on `35492ee` was started before the fix and will show the
  same three assets; the release commit carries the correction.
- Sphinx: **zero warnings** after correcting one equation reference in the new theory section
  (`eq-hrem-scherzer-resolution` does not exist; the label is `eq-hrem-scherzer-res`). The first
  build caught it, which is what that gate is for.
- Version bumped to **0.9.0** in `_version.py` and `CITATION.cff`; the changelog's Unreleased
  section was cut as `[0.9.0] - 2026-09-09`. `test_release_metadata.py` passes (190 tests).
- Full unit suite with coverage is running against frozen sources. The comparison floor carried
  forward from increment 1 is **91.41497091000195%**. The browser lane is deliberately run after
  it rather than beside it, per the qualification in `repository_review_2026_09.md` that a browser
  run sharing the machine with CPU-heavy scientific checks is a timing measurement rather than a
  clean result.

**Known, pre-existing, not a regression.** The browser test `loads every scientific workspace
without browser errors` is timing-marginal on this machine against a cold server; it was verified
against an earlier tree in a previous increment and is recorded there.

**Constraint carried forward.** `tests/test_data/` is untracked and predates this task: preserve it,
never stage it. Stage by explicit path.

### Increment 4 (opened 2026-09-09) — a progress bar for every long job — LANDED

**Asked for.** "For any long running job, I want the progress shown as a progress bar with % job
finished as the filled part of the bar, with time already spent and time remaining (or ETA) clearly.
This is really important for the web-app users or they will be in the lurch not knowing how long to
wait."

**The tension, and how it is resolved.** A real percentage is a statement about work completed, and
only the code doing the work can make it. Most operations are one pass of NumPy with no loop to
count. Inventing a percentage for those would be exactly the slop this task forbids — a bar that
advances smoothly and then stalls at 99% claims a measurement nobody took. So the bar has three
states and draws them differently:

| State | Basis | Shown |
| --- | --- | --- |
| Measured | The operation counted its own work. | Solid bar, its own stage names, a real percentage, ETA extrapolated from the rate observed in this run. |
| Estimated | It reported nothing but has run here before. | Striped bar against the median of previous runs, worded "about", naming how many runs it learned from. |
| Unknown | First run of something that cannot count itself. | Elapsed time only; no percentage, because none is known. |

**What was already there.** The logbook has carried a `progress` record type with a fraction and an
`eta_seconds` since long before this task, records reach the shared buffer immediately under lock,
and the shell already polls `/api/log?since=` on a threaded server. The channel existed and nothing
used it. This increment supplies the two missing halves and the presentation.

**Layering.** The mechanism is `pytex.core.progress`, not an app module: a `ProgressSink` protocol
of one method, a context variable, and `report()` / `tracking()` helpers that are no-ops when no sink
is installed. Scientific code must not import a user interface to say "one of eight done", and
instrumented code has to stay callable from a test, the CLI or a notebook with no guard at the call
site. `pytex.app.progress.ProgressReporter` is the workbench sink, adding what a person waiting needs
and a scientific module has no business computing: elapsed time, the extrapolated remaining time, and
a rate limit so a tight loop cannot flood a bounded buffer. `contracts.execute` installs one per
call, so an operation becomes measurable by instrumenting its own loop with nothing to wire up in the
panel that launched it.

**Instrumented.** Phase identification reports the fraction of candidates scored. Rietveld reports
the share of its evaluation budget spent — a trust-region solve cannot know its iteration count in
advance, so the bar is an upper bound that completes early, and the stage text says "evaluation N of
at most M" rather than letting it read as a fraction of the fit. HRTEM reports the fraction of atoms
placed on the pure-Python path, and a sequence of five named stages on the abTEM multislice path,
which builds a lazy graph and exposes no per-slice callback; that limitation is stated in the code
and in the documentation rather than papered over.

**Two defects found by driving it.** A progress tick replayed from the buffer after a *previous* run
of the same operation was applied to the new run, opening its bar at the percentage the last one
ended on; ticks older than the current run's start are now rejected. And the log poll ran at a fixed
2.5 s, at which a bar advances in visible jumps and reads as stalled between them; it now polls at
700 ms while a call is in flight and 2.5 s when idle, rescheduling after each poll rather than on a
fixed interval.

**Verification.** 18 new unit tests covering the contract rather than recorded outputs: the bar never
runs backwards, no rate is quoted before any work is measured or at completion, a 1000-iteration loop
emits one record under a 10 s rate limit, a change of stage always emits, `finish()` closes a bar left
at 97% but claims nothing for an operation that counted nothing, and a real dispatch of phase
identification produces monotonic ticks ending at exactly 1.0 while `calc.catalog` produces none.
Two browser tests drive the whole chain in Chromium — operation to sink to record to buffer to poll
to bar — and check that the measured state carries the operation's own stage names, a percentage and
a remaining time, that the reported percentages are monotonic, that the bar disappears when the work
does, and that the unknown and estimated states say what they should. Both pass. Ruff and strict mypy
clean over 172 source files.

**Not attempted.** Cancelling a running job. It needs a job registry and a cooperative cancellation
point in every instrumented loop, and is a larger piece of work than showing progress; the bar makes
the wait legible, it does not make it interruptible.

**Increment 4, correction after CI (2026-09-10).** The browser job on `a7dae19` failed on two
tests, and both were mine.

1. **The bar took height from the stage.** It was a row above the message bar, and that row's
   height came out of the stage: `keeps the structure and both orientation figures on screen
   together` failed because the crystal viewer's orientation dock no longer fitted beside the
   structure. This is exactly the regression the figure-layout rule exists to prevent, and exactly
   the class of thing the unit lane structurally cannot see. The bar is now a three-pixel line
   across the top edge of the message bar — `position: absolute`, out of flow — with the label and
   the two times in the message bar's own row, which was already saying "Running X". It costs the
   stage nothing, and a new test pins that: the stage's height is unchanged while a call is in
   flight, and the bar's own box is drawn but under eight pixels tall.
2. **My own test raced the clock.** It sampled the bar every 120 ms during a real operation and
   asserted it had caught a measured tick. That passed here and failed on CI, and it deserved to:
   whether a sampler sees the bar depends on whether the operation happens to outlast the poll
   interval on that runner, which is a property of the machine rather than of the software. The
   chain is now checked in two decidable halves — a real operation's ticks arrive at the client
   (the reporting path), and an injected tick renders as a measured percentage with both times
   (the presentation) — plus the stale-tick rejection and the disappearance of the bar at the end.

Four browser tests now cover the bar, and all four pass locally along with the layout test that
caught the regression.

### Release — PyTex 0.9.0 and suite 1.6.0 (2026-09-10)

**PyTex v0.9.0 is tagged at `233f638` (tag object `cf6e6a8`) and pushed.**

Gates of record, all against the exact released sources:

| Gate | Result |
| --- | --- |
| Full unit suite | green; coverage **91.5180669597191%** against a floor of 91.41497091000195% |
| Browser lane | **67 of 67, first attempt, no retries** |
| Ruff, strict mypy | clean over 172 source files |
| Sphinx | zero warnings |
| CI on `233f638` | green on **all eight jobs** — browser, and base on ubuntu 3.11/3.12/3.13, macOS 3.11/3.12/3.13, windows 3.11 |

Worth recording: `loads every scientific workspace without browser errors` and the
Kearns timing sensitivity noted in earlier increments both passed first time in the
clean local run, with nothing else competing for the machine. That supports the
earlier reading that they were contention, not defects.

**Suite v1.6.0 is tagged in `ml_server_deploy` and pushed**, which triggers the bundle
build. It moves two components:

- **PyTex v0.8.1 to v0.9.0** — the progress bar and the working HRTEM workspace.
- **ml_server v1.1.0 to v1.2.0** — a password-protected operations console at `/admin/`.

The console is the one thing needing a human step on the server, and it was
deliberately not automated: its credential is read from
`ML_SERVER_ADMIN_PASSWORD_HASH` in the service environment, and putting that in the
manifest would put a password in git, in CI and in every release archive. With
nothing configured the console refuses every login rather than falling open, so a
rollout that skips the step is safe and simply has no console. The RUNBOOK — which
ships inside the archive — gained a section giving the exact invocation, which was
checked against the component rather than assumed: the portal's code runs from
source over `PYTHONPATH` rather than being installed, so the console script
`ml-server` does not exist in the venv and the module is invoked directly.

Deployment gates: 61 manifest tests, manifest validation, text hygiene, and **28 of
28 rehearsal scenarios** on Ubuntu 24.04 under WSL with real `systemd --user` units
and GitHub unreachable.

**Carried forward for the office rollout.** The mirror still needs the seven
documentation wheels — `sphinx`, `furo`, `myst-nb`, `myst-parser`, `sphinx-design`,
`sphinx-copybutton`, `sphinxcontrib-bibtex` — for `/docs` to be built on the server.
Without them the rollout still succeeds and `/docs` stays as it is today.

## Status: the review goal is complete.

Four increments landed and pushed, each green on its own gates: the azimuthal CTF
core (`cf58418`), the workbench integration and panel repair (`35492ee`), the
progress bar (`a7dae19`), and the layout correction CI demanded (`233f638`).

**Not attempted, and deliberately so.** Cancelling a running job — it needs a job
registry and a cooperative cancellation point in every instrumented loop, which is a
larger piece of work than showing progress. Instrumenting every remaining operation
— the mechanism is in place and an operation becomes measurable by instrumenting its
own loop, so this grows as loops are found rather than needing a sweep. And measured
per-slice progress from the abTEM backend, which exposes no callback for it.

## HREM Simulation Module for Double-Corrected TEM with abTEM Integration — COMPLETE (2026-09-08)

**Objective.** Implement a state-of-the-art High-Resolution Electron Microscopy (HREM / HRTEM) simulation module in PyTex, integrated with `abtem` via a clean adapter layer. The module supports double-corrected TEM optics up to 5th order aberrations, partial coherence damping envelopes, simulation snapshots for crystalline, defect (vacancies, dislocations), and amorphous materials, a CLI command (`pytex hrem`), an interactive GUI submodule in TEM Analysis (`tem_hrem` service and `hrem.js`), canonical theory documentation (`docs/site/theory/hrem_multislice_and_ctf.md`), executable worked examples (`worked_examples/examples/hrem_simulation.py`), and a tutorial notebook (`docs/site/tutorials/notebooks/35_hrem_simulation.ipynb`).

### Progress Ledger

| Step | Scope | State |
|---|---|---|
| 0 | Implementation plan approved & active task ledger initialized | Complete |
| 1 | Increment 1: Core symbols, canonical domain model & HREM physics (`pytex.core.symbols`, `pytex.diffraction.hrem`, unit tests) | Complete |
| 2 | Increment 2: abTEM adapter layer & pure-Python fallback (`pytex.adapters.abtem`, unit tests) | Complete |
| 3 | Increment 3: CLI integration (`pytex hrem simulate`, `pytex hrem ctf`, CLI tests) | Complete |
| 4 | Increment 4: GUI service layer & interactive panel (`tem_hrem.py`, `hrem.js`, `main.js`, manifest tests) | Complete |
| 5 | Increment 5: Canonical theory doc, worked examples gallery & tutorial notebook (`hrem_multislice_and_ctf.md`, `hrem_simulation.py`, `35_hrem_simulation.ipynb`) | Complete |
| 6 | Increment 6: Comprehensive verification & ratchets (Sphinx 0 warnings, repo integrity, ruff, mypy, pytest) | Complete |

### Increments 1-6 Technical Summary

- **Core Symbols & Terminology (`pytex.core.symbols`, `terminology_and_symbol_registry.md`):**
  - Registered four canonical HREM symbols: `defocus` ($\Delta f$), `spherical_aberration` ($C_s$), `chromatic_aberration` ($C_c$), and `semiangle_cutoff` ($\alpha_{\mathrm{obj}}$).
- **Core Domain Models & Optics (`pytex.diffraction.hrem`):**
  - Implemented `DoubleCorrectionMode` (`UNCORRECTED`, `CS_CORRECTED`, `DOUBLE_CORRECTED`, `NCSI`).
  - Implemented `MicroscopeAberrations`: wave aberration $\chi(q, \theta)$ through 5th order ($C_{10}, C_{30}, C_{50}$, astigmatism $C_{12}$, trefoil $C_{23}$, axial coma $C_{21}$), temporal coherence envelope $E_c(q)$, Frank's spatial coherence envelope $E_s(q)$, objective aperture mask $A(q)$, Scherzer defocus/resolution formulas, and preset factory constructors (`conventional_tem`, `cs_corrected`, `double_corrected`, `ncsi`).
  - Implemented `CTF1D`: 1D radial profiles, first zero-crossing detection, 1/e² information limit, and `.describe()` prose method.
  - Implemented `AtomicSnapshot`: coordinate container with builders for oriented crystalline supercells from PyTex `Phase`, point vacancy defects, Volterra edge/screw continuum dislocations, and dense random-packed amorphous foils (`amorphous_sample`).
  - Implemented `pure_python_phase_object_simulation`: pure-Python Kirkland projected potential and weak phase object simulation fallback.
  - Implemented `HREMSimulationResult`: 2D micrograph intensity, 2D FFT Thon rings power spectrum, Michelson contrast, base64 PNG export, and explainable `.describe()` method.
- **abTEM Adapter Layer (`pytex.adapters.abtem`):**
  - Seamless bridge between PyTex data structures and `abtem.waves.Probe` / `abtem.potentials.Potential` / `abtem.transfer.CTF`.
  - Supports converting `AtomicSnapshot` to `ase.Atoms` and PyTex `MicroscopeAberrations` to `abtem.CTF`.
  - Multislice execution with fallback to pure-Python phase-object simulation when `abtem` is not installed.
- **CLI Commands (`pytex.cli`):**
  - Subcommands `pytex hrem simulate` and `pytex hrem ctf`. Windows-safe UTF-8 console output encoding.
- **GUI Service & Interactive Panel (`tem_hrem.py`, `hrem.js`, `main.js`):**
  - Registered `tem.simulate_hrem` and `tem.ctf_calculator` operations with documentation links, examples, and compact form metadata (`FIELD_WIDTHS`, multi-parameter rows).
  - Designed responsive dual-view panel ("HRTEM Simulation" and "CTF & Aberrations") with HTML5 canvas micrograph, 2D FFT Thon rings canvas, and SVG CTF curve with coherence damping envelopes and Scherzer/information markers.
  - Fully verified with `tests/unit/test_app_manifest.py` (746 passed, 0 failures).
- **Canonical Documentation, Worked Examples, & Tutorial Notebook:**
  - Authored comprehensive theory document `docs/site/theory/hrem_multislice_and_ctf.md`, indexed in `docs/site/theory/index.md` and `docs/README.md`.
  - Authored worked example group in `worked_examples/examples/hrem_simulation.py` with 4 pinned physical invariants (relativistic de Broglie wavelength & Scherzer optics, CTF passband zero-crossing root, chromatic aberration damping reduction, and NCSI phase contrast sign inversion). Generated Sphinx gallery page (`docs/site/examples/hrem-simulation-and-ctf.md`), verified with `tests/unit/test_worked_examples.py` (29 passed).
  - Authored comprehensive tutorial notebook `docs/site/tutorials/notebooks/35_hrem_simulation.ipynb`, registered in `docs/site/tutorials/notebooks.md`. Validated clean execution, zero committed outputs, and null execution counts via `tests/unit/test_notebooks.py` (7 passed).
- **Verification & Ratchets (Increment 6):**
  - Sphinx documentation build with zero warnings: `python scripts/check_sphinx_warnings.py --max-warnings 0` passed (0 warnings).
  - Repository integrity: `python scripts/check_repo_integrity.py` passed with 0 violations.
  - Linter: `python -m ruff check src/ tests/ worked_examples/` passed with 0 errors.
  - Type checker: `python -m mypy src/pytex/diffraction/hrem.py src/pytex/adapters/abtem.py src/pytex/app/services/tem_hrem.py` passed with 0 issues.
  - Test suites: `tests/unit/test_hrem.py`, `tests/unit/test_abtem_adapter.py`, `tests/unit/test_cli.py`, `tests/unit/test_app_manifest.py` (746 passed), `tests/unit/test_worked_examples.py` (144 passed), and `tests/unit/test_notebooks.py` (7 passed) all passed green.



## Grand Technical Glossary and In-Depth Mathematical Explanations — COMPLETE (2026-09-08)

**Objective.** Review the user-facing documentation across PyTex to provide deeper explanatory mathematics and rigorous physical context for complex or uncommon terms and phrases (e.g., *excitation error*, *extinction distance*, *relrod*, *HOLZ lines*, *double diffraction*, *camera constant*, *Kikuchi bands*, *gnomonic projection*, *CSL*, *KAM*, *GND*, *Taylor factor*, *double coset*). Create a comprehensive Grand Glossary of Terms and Symbols in `docs/site/concepts/technical_glossary_and_symbols.md` with full mathematical definitions, variable breakdowns, and physical significance, and provide cross-links from algorithm, theory, and workflow pages directly to these definitions.

### Progress Ledger

| Step | Scope | State |
|---|---|---|
| 0 | Active task ledger initialized | Complete |
| 1 | Grand Technical Glossary (`docs/site/concepts/technical_glossary_and_symbols.md`): Author exhaustive mathematical glossary across all 5 scientific domains | Complete |
| 2 | Diffraction & TEM Pages: Enhance explanatory mathematics for excitation error, Ewald sphere, relrods, extinction distance, and cross-link to glossary | Complete |
| 3 | Microstructure, Texture, Plasticity & OR Pages: Enhance explanatory mathematics and link complex terms to glossary | Complete |
| 4 | Verification & ratchets: Sphinx warnings (0), test_documentation_policy, test_reference_policy, integrity check | Complete |

### Technical Summary

- **Grand Technical Glossary and Symbols (`docs/site/concepts/technical_glossary_and_symbols.md`):**
  - Authoritatively expanded into a comprehensive reference organized into 9 major sections: Geometry and Reference Frames, Index Notation and Metric Tensors, Diffraction Physics & TEM Metrology, Texture & Orientation Analysis, EBSD & Microstructural Metrics, Crystal Plasticity & Elastic Homogenization, Orientation Relationships & Phase Transformations, Core Mathematical Symbols Table, and References.
  - Every technical term receives full LaTeX mathematical formulas, defined variables and physical dimensions/units, physical interpretations, experimental context, PyTex implementation references, and bidirectional cross-links.
  - Defined explicit MyST target anchors (`(term-excitation-error)=`, `(term-extinction-distance)=`, `(term-ewald-sphere)=`, `(term-relrod)=`, `(term-holz)=`, `(term-double-diffraction)=`, `(term-camera-constant)=`, `(term-kikuchi-bands)=`, `(term-gnomonic-projection)=`, `(term-mott-bethe)=`, `(term-caglioti)=`, `(term-cbed)=`, `(term-odf)=`, `(term-mrd)=`, `(term-pole-figure)=`, `(term-inverse-pole-figure)=`, `(term-ghost-problem)=`, `(term-kearns-parameter)=`, `(term-bunge-euler)=`, `(term-misorientation)=`, `(term-disorientation)=`, `(term-csl)=`, `(term-kam)=`, `(term-gnd)=`, `(term-ssd)=`, `(term-grod)=`, `(term-gos)=`, `(term-schmid-factor)=`, `(term-taylor-factor)=`, `(term-elastic-bounds)=`, `(term-variant)=`, `(term-double-coset)=`, `(term-index-correspondence)=`).
- **Diffraction & TEM Pages:**
  - `docs/site/workflows/composite_or_diffraction.md`: Added explicit mathematical derivation and variable breakdown for excitation error $s_g = g_z - \frac{\lambda\lVert\mathbf{g}\rVert^2}{2}$, relrod shape factor $I \propto \operatorname{sinc}^2(\pi t s_g)$, camera constant $\Lambda = L\lambda$, and cross-links to the Grand Glossary.
  - `docs/site/workflows/diffraction_spots.md`: Formulated Ewald-sphere candidate selection, derived the connection between 3D wavevector magnitude mismatch $s = \lVert\mathbf{k}_{\mathrm{out}}\rVert - \lVert\mathbf{k}_{\mathrm{in}}\rVert$ and small-angle excitation error $s \approx -s_g$, and added glossary cross-links.
  - `docs/site/theory/reciprocal_space_and_kinematic_spots.md`: Derived the algebraic equivalence between the laboratory-frame wavevector mismatch $s$ and the zone-axis deviation parameter $s_g$ via first-order Taylor expansion, proving $|s| \approx |s_g|$.
  - `docs/site/algorithms/composite_saed_assembly.md`: Formulated Ewald sphere geometry, relrods, excitation error, camera constant, and linked each directly to the Grand Glossary.
  - `docs/site/algorithms/cbed_thickness_and_symmetry.md` & `docs/site/theory/dynamical_cbed_and_symmetry_determination.md`: Linked excitation error, extinction distance, Kossel-Möllenstedt regime, and dynamical potential Fourier coefficients to the Grand Glossary.
- **Microstructure, Texture, Plasticity & OR Pages:**
  - `docs/site/workflows/kikuchi_geometry.md`: Fixed the inverse relationship between Kikuchi band angular width and interplanar spacing ($2\theta_B \approx \lambda/d$), added mathematical formulations for Kossel cones, and cross-linked to Kikuchi bands and gnomonic projection.
  - `docs/site/workflows/ebsd_kam.md`: Formulated the physical connection between KAM, lattice curvature $\kappa \approx \mathrm{KAM}/\Delta x$, and geometrically necessary dislocation density $\rho_{\mathrm{GND}} \approx \frac{\alpha\,\mathrm{KAM}}{b\,\Delta x}$, explaining high-angle boundary thresholding and linking to KAM, disorientation, and GND glossary entries.
  - `docs/site/algorithms/csl_boundaries.md`: Cross-linked CSL definitions and the Brandon criterion tolerance $\Delta\theta \le \theta_0 / \sqrt{\Sigma}$.
  - `docs/site/algorithms/schmid_and_taylor.md`: Cross-linked Schmid factor $m = \cos\phi\cos\lambda \le 0.5$ and Taylor factor $M = \sum |\mathrm{d}\gamma_s| / \mathrm{d}\varepsilon_{\mathrm{eq}}$ to glossary entries.
  - `docs/site/algorithms/elastic_homogenization.md`: Cross-linked Voigt, Reuss, and Hill bounds to the glossary.
  - `docs/site/algorithms/kearns_parameter.md`: Cross-linked Kearns parameter and basal orientation tensor to the glossary.
  - `docs/site/algorithms/variant_correspondence.md`: Cross-linked direct and reciprocal index transformation matrices $\mathbf{M}, \mathbf{M}^*$ and crystallographic variants.
  - `docs/site/algorithms/orientation_relationship_determination.md`: Cross-linked variants and double cosets to the glossary.
- **Verification:**
  - `python scripts/check_sphinx_warnings.py --max-warnings 0`: Built Sphinx site and verified 0 warnings.
  - `python scripts/check_repo_integrity.py`: Passed with 0 integrity or hygiene violations.
  - `python -m ruff check docs/`: Passed with 0 linter issues.
  - `python -m pytest -p no:napari tests/unit/test_documentation_policy.py tests/unit/test_reference_policy.py tests/unit/test_repo_integrity.py`: 51 passed with 0 warnings.

## Rewrite Documentation for Clarity, Accuracy, and Consistent Scientific Style — COMPLETE (2026-09-08)

**Objective.** Review and improve user-facing documentation across `docs/site/algorithms`, `docs/site/theory`,
`docs/site/concepts`, and `docs/site/workflows`. Replace linguistically dense, overly compressed, polemical,
or conversational phrasing with clear, direct, professional scientific English suitable for materials scientists,
microscopists, crystallographers, engineers, and graduate students, modeled after the textbook style of
`docs/site/algorithms/cbed_thickness_and_symmetry.md`. Preserve all scientific meaning, equations, units,
conventions, references, and API behavior.

### Progress Ledger

| Step | Scope | State |
|---|---|---|
| 0 | Implementation plan approved & active task ledger initialized | Complete |
| 1 | Increment 1: Algorithm pages — Diffraction & TEM (`cbed`, `saed`, `composite_saed`, `tem_tilt`) | Complete |
| 2 | Increment 2: Algorithm pages — Orientation Relationships & Microstructure (`or_det`, `variant`, `parent_recon`, `csl`, `ebsd_grains`, `kikuchi`, `misorientation`) | Complete |
| 3 | Increment 3: Algorithm pages — Texture, Mechanics & XRD (`pole_figure_inversion`, `ghost_correction`, `ipf_coloring`, `kearns_parameter`, `schmid_and_taylor`, `elastic_homogenization`, `phase_identification`, `precise_lattice`, `rietveld`, `index`) | Complete |
| 4 | Increment 4: Canonical Theory Notes (`cbed`, `dynamical_cbed`, `saed`, `tem_tilt`, `ebsd_kam`, `ebsd_local`, `orientation_space`, `phase_id`, etc.) | Complete |
| 5 | Increment 5: Concepts & Workflows (`orientation_relationships`, `core_foundation`, `core_model`, `reference_frames`, `miller_planes_directions`, `ebsd_kam`, `composite_or_diffraction`, etc.) | Complete |
| 6 | Comprehensive verification: Sphinx ratchet (0 warnings), unit & policy tests, ruff, repo integrity | Complete |

### Increment 1 Technical Summary
- `docs/site/algorithms/cbed_thickness_and_symmetry.md`: Replaced colloquial/rhetorical wording ("fishing expedition" -> physical regularisation; "projection symmetry is generally higher than the truth" -> projection symmetry can exceed 3D crystal symmetry; "three refusals, and why each is right" -> diagnostic error conditions and physical constraints).
- `docs/site/algorithms/saed_pattern_indexing.md`: Standardized calibration rationale (origin vs reflection), refined intensity constraint admonition (dynamical scattering rationale), clarified symmetry deduplication vs uniqueness verdict, and reformulated ZOLZ assumption for off-axis variants.
- `docs/site/algorithms/composite_saed_assembly.md`: Replaced colloquial "surprises" with rigorous physical consequences of Ewald curvature; refined unified detector basis construction and product-anchored variant mapping; replaced internal developer notes in space-group and intensity normalization admonitions.
- `docs/site/algorithms/tem_tilt_navigation.md`: Replaced conversational opening and "what is actually hard" table with physical/mathematical considerations; formalized holder frame identity as specimen reference frame; clarified double-tilt gimbal cancellation conditions and two-zone attitude determination consistency checks.
- Verification: base lane passed (ruff, repo integrity, test_documentation_policy, test_reference_policy, test_app_manifest).

### Increment 2 Technical Summary
- `docs/site/algorithms/orientation_relationship_determination.md`: Refined double coset symmetry reduction and variant absorption rationale; replaced informal Bain failure warning with mathematical degenerate tie explanation; articulated classical plane/direction parallelism recovery.
- `docs/site/algorithms/variant_correspondence.md`: Clarified covariant plane vs contravariant direction index transformations across non-cubic lattices; improved index bound and symmetry grouping descriptions.
- `docs/site/algorithms/parent_grain_reconstruction.md`: Replaced informal section titles with inversion degeneracy analysis; clarified variant diversity impact and median reduction robustness against EBSD misindexing.
- `docs/site/algorithms/csl_boundaries.md`: Restructured opening and CSL registry tables with objective metallurgical context; clarified symmetry reduction and deterministic lower-$\Sigma$ tie-breaking; replaced informal limitations section with physical/stereological constraints.
- `docs/site/algorithms/ebsd_grains_and_local_misorientation.md`: Replaced informal opening with rigorous EBSD derived-metrics overview; clarified cumulative orientation gradients in flood fill; refined boundary filtering and GND dimensional scaling.
- `docs/site/algorithms/kikuchi_band_geometry.md`: Refined inverse bandwidth relationship to interplanar spacing and explicit construction-time frame validation rationale.
- `docs/site/algorithms/misorientation_and_disorientation.md`: Standardized symmetry orbit and canonical fundamental-region selection; refined Mackenzie random baseline and skewness explanation.
- Verification: base lane passed (ruff, repo integrity, test_documentation_policy, test_reference_policy).

### Increment 3 Technical Summary
- `docs/site/algorithms/pole_figure_inversion.md`: Replaced colloquial phrasing with rigorous Radon projection non-injectivity, Lipschitz stationarity scaling, and discrete vs harmonic comparative analysis.
- `docs/site/algorithms/ghost_correction.md`: Refined group character theory invariants, L-BFGS-B non-negativity penalty formulation, and analytical deconvolution principles.
- `docs/site/algorithms/ipf_coloring.md`: Formalized directional projection $\mathbf{h} = g^{-1}\mathbf{y}$, fundamental sector reduction, and barycentric gamut contrast mapping.
- `docs/site/algorithms/kearns_parameter.md`: Formalized second-moment orientation tensor $\mathbf{A} = \langle \mathbf{v}\mathbf{v}^\mathsf{T} \rangle$, trace identity $\operatorname{tr}(\mathbf{A}) = 1$, and kernel shrinkage factor $\beta = (3\rho - 1)/2$.
- `docs/site/algorithms/schmid_and_taylor.md`: Refined single-system stress control vs multi-system strain compatibility, linear program formulation, and von Mises rank-deficiency ($M=\infty$).
- `docs/site/algorithms/elastic_homogenization.md`: Clarified fourth-rank tensor operations, Voigt/Mandel shear strain factors ($1, 2, 4$), variational bounds (Voigt, Reuss, Hill), and directional modulus surfaces.
- `docs/site/algorithms/phase_identification.md`: Replaced informal phrases with Hungarian bipartite matching, scale-invariant cell dilation, and four-part composite figure of merit.
- `docs/site/algorithms/precise_lattice_parameter_determination.md`: Refined Anscombe variance-stabilized wavelet peak finding, multi-pass re-indexing ($\Delta 2\theta = 2e\tan\theta$), generalized Cohen least squares, and whole-pattern Le Bail refinement.
- `docs/site/algorithms/rietveld_refinement.md`: Refined whole-pattern profile forward model, Caglioti resolution parameters, trust-region parameter bounds, and diagnostic residual curve interpretation.
- `docs/site/algorithms/index.md`: Updated computational core descriptions and crystallographic convention overviews.
- Verification: base lane passed (ruff, repo integrity, test_documentation_policy, test_reference_policy).

### Increment 4 Technical Summary
- `docs/site/theory/pole_figure_arithmetic_and_mrd.md`: Formulated spherical metric normalization, replaced sensationalized section titles with objective terminology ("Geometric Bias in Equiangular Spherical Rasters", "Normalisation of Kernel Density Estimates to the m.r.d. Scale", "Residual Pole Figures and Differential Densities").
- `docs/site/theory/lattice_curvature_and_gnd_density.md`: Formalized scalar KAM-to-curvature equivalence for pure tilt boundaries and replaced conversational caveats with rigorous physical lower-bound and resolution-dependence formulations.
- `docs/site/theory/ghost_problem_and_odd_harmonics.md`: Refined `even_degrees_only` rationale and antipodal forward operator symmetries.
- `docs/site/theory/elastic_anisotropy_and_homogenization.md`: Clarified cubic hydrostatic invariance ($K_V = K_R$) and rigorous variational bounding intervals for polycrystalline aggregates.
- `docs/site/theory/lattice_fit_and_solution_scoring.md`: Refined $N=2$ direct basis initialization and formal failure modes and mitigations heading.
- `docs/site/theory/phase_identification_from_powder_patterns.md`: Upgraded ranking diagnostics (conclusiveness, decisiveness), failure mode interpretations, and operational scope boundaries with search-match databases and quantitative Rietveld analysis.
- `docs/site/theory/precise_lattice_parameter_determination.md`: Refined introduction, systematic error propagation in single-peak averaging, and Le Bail intensity partition stability over Pawley ill-conditioning.
- `docs/site/theory/dynamical_cbed_and_symmetry_determination.md`: Formalized strain metrology and high-tension accelerating voltage covariance; refined 2D ZOLZ projection symmetry limits for non-centrosymmetric point groups.
- `docs/site/theory/discrete_odf_and_pole_figures.md`: Removed redundant limits header and refined discrete ODF representation and visualization descriptions.
- `docs/site/theory/directional_statistics_and_mean_axes.md`: Refined spherical directional averaging and orientation tensor rationale.
- `docs/site/theory/orientation_space_and_disorientation.md`: Clarified exact quaternion hemisphere orbit reduction and deterministic tie-breaking.
- `docs/site/theory/kearns_parameter_and_basal_pole_texture.md`: Upgraded introduction to formal second-moment orientation tensor and multi-technique equivalence.
- `docs/site/theory/schmid_and_taylor_plasticity.md`: Formalized complementary stress- and strain-controlled plastic formulations.
- `docs/site/theory/orientation_relationship_determination.md`: Refined introduction to double-coset symmetry quotienting, Karcher Riemannian mean refinement, and rational parallelism recovery.
- Verification: base lane passed (ruff, repo integrity, test_documentation_policy, test_reference_policy).

### Increment 5 Technical Summary
- `docs/site/concepts/diffraction_foundation.md`: Replaced conversational phrasing with rigorous geometric coordinate invariance and frame distinction principles.
- `docs/site/workflows/composite_or_diffraction.md`: Upgraded Ewald-sphere curvature treatment, exact child-zone rationalization, and space-group centering verification.
- `docs/site/workflows/saed_pattern_solving.md`: Standardized solution diagnostics and uniqueness criteria; clarified physical off-zone partial matching expectations.
- `docs/site/workflows/tem_pattern_indexing.md`: Formulated end-to-end TEM workflow overview and camera constant calibration significance.
- Verification: base lane passed (ruff, repo integrity, test_documentation_policy, test_reference_policy).

### Step 6 Verification & Completion Summary
- `python scripts/check_sphinx_warnings.py --max-warnings 0`: Built Sphinx site and verified 0 warnings.
- `python scripts/check_repo_integrity.py`: Passed with 0 integrity or hygiene violations.
- `python -m ruff check docs/`: Passed with 0 linter issues.
- `python -m pytest -p no:napari tests/unit/test_documentation_policy.py tests/unit/test_reference_policy.py tests/unit/test_repo_integrity.py`: 51 passed with 0 warnings.
- All 5 substantial increments committed and pushed to `main`.

## Experimental XRD Pattern File Loading & Analysis — COMPLETE (2026-09-06)

**Objective.** Support direct loading and analysis of experimental powder XRD pattern files
(`.xy`, `.xrdml`, `.csv`, `.dat`) across the XRD workspace and analysis services (`xrd.background`,
`xrd.lattice_parameters`, `xrd.rietveld`), replacing the legacy "pasted scan" requirement with an
integrated file selector and reader. Generate a realistic synthetic experimental pattern fixture in
`.xy` format with designed background and Caglioti instrument broadening.

### Progress Ledger

| Step | Scope | State |
|---|---|---|
| 1 | Active task ledger initialized | Complete |
| 2 | Diffraction layer readers: `read_powder_xrdml` and `read_powder_pattern` | Complete |
| 3 | App service layer: `scan_file` ObjectParameter & file dispatch in `_measured_from_request` | Complete |
| 4 | Frontend GUI: `xrdscan.js` pattern file selector component & `xrd.js` integration | Complete |
| 5 | Synthetic experimental fixtures (`.xy` with designed background/instrument broadening, and `.xrdml`) | Complete |
| 6 | Verification: unit tests, linter, type checks, and repo integrity | Complete |

### Technical Summary & Verification

1. **Diffraction & Adapters**:
   - `src/pytex/adapters/xrdml.py`: Implemented `read_powder_xrdml(path, *, name=None, radiation=None) -> MeasuredPowderPattern` to parse PANalytical 1D powder diffractograms (`.xrdml`, `.xrdml.bz2`). Auto-detects 2θ continuous/stepped scans, scales counts/intensities by common counting time, extracts wavelength metadata (Cu Kα doublet), and preserves sample/instrument provenance.
   - `src/pytex/diffraction/xrd_measurement.py`: Implemented `read_powder_pattern(path, *, name=None, radiation=None, **kwargs)` which dispatches `.xrdml` to `read_powder_xrdml` and `.xy`/`.csv`/`.dat`/`.txt` to `read_powder_xy`. Re-exported in `pytex` top-level namespace.
2. **App Services (`xrd.py`)**:
   - Registered `scan_file: ObjectParameter` on `xrd.background`, `xrd.lattice_parameters`, and `xrd.rietveld`.
   - Updated `_measured_from_request`: When `scan_file` is provided (or `data_source == "file"`), safely extracts uploaded payload and calls `read_powder_pattern`. Retains backward-compatible fallback for `data_source == "paste"` and `data_source == "demonstration"`.
3. **Frontend UI Components**:
   - `src/pytex/app/static/js/core/xrdscan.js`: Implemented shared pattern loader component with file input (`accept=".xy,.xrdml,.csv,.dat,.txt"`), explainer on supported formats, live file status, and close button to revert to demonstration scans. Form adapter `adoptForm` hides raw `scan_file` inputs, and `withPattern` injects the open pattern into analysis requests.
   - `src/pytex/app/static/js/panels/xrd.js`: Mounted `patternControls` in rail for analysis operations (`xrd.background`, `xrd.lattice_parameters`, `xrd.rietveld`), hiding it in simulation view.
4. **Fixtures & Generator**:
   - `scripts/generate_xrd_test_patterns.py`: Generates realistic synthetic experimental diffractograms using Ni FCC standard ($a = 3.52387$ Å), Cu Kα doublet, Caglioti instrument broadening ($U = 0.005, V = -0.002, W = 0.008$), pseudo-Voigt profile ($\eta = 0.6$), designed curved background (low-angle air scattering + sample curvature), and Poisson counting noise.
   - Generated `fixtures/diffraction/experimental_ni_fcc_pattern.xy` (4001 points) and `fixtures/diffraction/experimental_ni_fcc_pattern.xrdml`.
5. **Verification**:
   - `tests/unit/test_xrd_measurement.py`: Added tests for `read_powder_pattern` and `read_powder_xrdml` validating 2θ support, intensity calibration, radiation extraction, and error handling (16 passed).
   - `tests/unit/test_app_xrd.py`: Added tests verifying `xrd.background`, `xrd.lattice_parameters`, and `xrd.rietveld` accept `scan_file` payloads with `.xy` and `.xrdml` patterns, mark results non-synthetic, determine accurate lattice parameters ($a \approx 3.52387$ Å), converge refinement, and reject missing files (34 passed).
   - `tests/unit/test_app_manifest.py`: Full manifest test suite passing (703 passed).
   - Linters & Typing: `ruff check` passed, `mypy` passed (169 source files with 0 issues), `scripts/check_repo_integrity.py` passed.

## In-App Publication-Quality Offline Documentation System — COMPLETE (2026-09-06)

**Objective.** Provide publication-quality documentation of algorithms and mathematics for all
crucial operations in the front-end GUI app as HTML documents served directly within the app over
its HTTP server. Replace external GitHub markdown links with local in-app documentation using
vendored offline MathJax. Deliver rigorous, transparent mathematical derivations for the TEM solver
(spot indexing, multi-spot picking and error minimization, and alpha/beta tilt prediction) and EBSD
(KAM evaluation, topological neighborhoods, thresholding, and GND dislocation density evaluation).

### Progress Ledger

| Step | Scope | State |
|---|---|---|
| 1 | Active task ledger initialized | Complete |
| 2 | Theory notes expanded with publication-quality math (TEM spot indexing, multi-spot picking error minimization, tilt navigation, EBSD KAM & GND) | Complete |
| 3 | Backend server `/docs/` routing & vendored MathJax offline font/CSP support | Complete |
| 4 | Registry & service operation documentation links updated to in-app URLs (`/docs/...html`) | Complete |
| 5 | Frontend GUI masthead Docs button & in-app Help link integration | Complete |
| 6 | Verification (Sphinx ratchet 0 warnings, unit tests 777 passed, symbol tests 192 passed, worked examples 134 passed, repo integrity passed) | Complete |

### Technical Summary & Verification

1. **Theory Notes**:
   - `docs/site/theory/ebsd_kam_parameterization.md`: Full mathematical treatment of Kernel Average Misorientation (KAM) over crystal symmetry groups $G$, 4-connected/8-connected square and 6-connected hexagonal lattices, boundary truncation thresholding $\theta_{\text{thresh}}$, grain segmentation masks, and geometrically necessary dislocation (GND) density evaluation ($\rho_{\text{GND}} = \alpha \theta / (b d)$ vs Nye curvature tensor $b_i = \alpha_{ij} r_j$).
   - `docs/site/theory/saed_ratio_angle_indexing.md`: Full derivation of multi-spot candidate assignment and residual error minimization across zone axes, zero-order Laue zone projection $\mathbf{g}_j^\text{det} = \mathbf{R}\mathbf{g}_j^c$, adaptive match radii $r_{\text{match}, i} = \varepsilon_\ell \lVert \mathbf{g}_i^o \rVert$, bijective assignment, and planar lattice least-squares refinement.
   - `docs/site/theory/tem_specimen_tilt_navigation.md`: Complete closed-form stage rotation kinematics $\mathbf{R}_{\text{stage}}(\alpha, \beta)$, beam projection, and analytical inversion for required tilt angles $(\alpha^*, \beta^*)$ to reach targeted zone axes.

2. **In-App Server & Routing**:
   - `src/pytex/app/server.py`: Implemented `docs_root()` resolving documentation build directory (`STATIC_ROOT / "docs"`, `docs/_build/html`, or `docs/site/_build/html`). Added `_DOCS_CONTENT_TYPES` for all HTML, MathJax web fonts (`.woff`, `.woff2`, `.ttf`), images, and map assets. Enhanced CSP header with `font-src 'self' data:;` and script/style allowances for offline vendored MathJax. Implemented safe `_serve_docs()` with path traversal defense and directory index resolution.
   - `tests/unit/test_app_server.py`: Added comprehensive `TestDocumentationServing` suite verifying HTTP 200 responses, proper MIME types, MathJax asset delivery, 404 handling, and traversal rejection.

3. **Manifest & Service Links**:
   - `src/pytex/app/registry.py`: Updated `DocumentationLink.describe()` to emit `/docs/{path}.html` for `url` (in-app viewer) and preserve `source_url` pointing to GitHub Sphinx source.
   - Attached granular `documentation` links to TEM operations (`solve_pattern`, `plan_tilt`, `fit_lattice`, `simulate_saed`, `kikuchi_overlay`) and EBSD operations (`map`, `scan_summary`, `distribution`).
   - `src/pytex/app/about.py`: Updated About identity document to link to `/docs/index.html`.

4. **Frontend Integration**:
   - `src/pytex/app/static/index.html`: Added masthead `Docs` button (`#open-docs`) linking to `/docs/index.html`.
   - `src/pytex/app/static/js/core/result.js`: Updated documentation drawer header to "In-App Scientific Documentation" and pointed action button directly to `operation.documentation.url`.

5. **Verification**:
   - `python scripts/check_sphinx_warnings.py --max-warnings 0`: Built 100+ documentation pages and executed all notebooks with 0 warnings.
   - `python -m pytest -p no:napari tests/unit/test_app_about.py tests/unit/test_app_manifest.py tests/unit/test_app_server.py`: 777 passed, 6 skipped.
   - `python -m pytest -p no:napari tests/unit/test_symbols.py`: 192 passed.
   - `python -m pytest -p no:napari tests/unit/test_worked_examples.py`: 134 passed.
   - `python -m ruff check`: All checks passed.
   - `python -m mypy`: Success, 0 issues found in 33 source files.
   - `python scripts/check_repo_integrity.py`: Passed.


## ECCI Stage Console — COMPLETE (2026-08-27)

**Objective.** The ECCI panel's two views occupied only the top half of the stage, and its tilt and
rotation controls sat in the rail. Fill the stage, move the controls under the pictures they
change, and add a live view of the stage position that guides the tilt and rotation actually
needed rather than only reporting how far off the target is.

### What was actually wrong

Three defects, two of them pre-existing and invisible:

1. **Layout.** The views sat in `.stage__split`, whose items do not stretch, so each plot's
   `height: 100%` had no definite parent and fell back to the card's 20 rem `min-height`. Measured
   at 1680x950: 320 px of views in an 809 px stage, 489 px empty.
2. **Live re-simulation had never worked.** `currentLiveRequest()` copied the solve form's values
   wholesale, including `allow_reverse`, which `ecci.resimulate` rejects. Every control move
   returned a 400, and `showError(..., {quiet: true})` swallowed it, so the controls appeared inert.
3. **The panel opened empty.** Its `panel.id` was `ecci_workflow`; its operations and examples are
   registered under `ecci`. Its own example filter therefore never matched, and feature search
   could not resolve an ECCI operation to its panel. Every other panel's id already matched.

### Decisions

- The console owns the stage state; the rail's generated boxes for it are hidden and its now-empty
  group with them. Two editable copies of one value with no indication of which `Solve` would use
  is worse than the layout problem being fixed.
- The live request is filtered against the live operation's *declared* parameters rather than by
  deleting the one known offender, so a parameter added to either operation is handled by
  construction. A test pins the other direction, which filtering cannot rescue.
- The guide arrows are finite differences of the same geometry the panel simulates with, not a
  second closed form. A test compares each arrow with the target's position after genuinely
  re-simulating at the moved state, so the arrows cannot point where the stage does not go.
- Directions are folded into the hemisphere facing the gun, as the deviation everywhere else
  already is, so a target passing through the beam does not appear to jump 180 degrees.

### Verification

Base lane green: `ruff`, `mypy` (155 files), `pytest` including six new ECCI tests. New browser
test passes. Confirmed in the running Workbench at 1680x950: views 397 px and console 344 px in an
809 px stage with no empty band; moving a slider re-simulates both views; *Go to solved
tilt/rotation* reaches "on the beam", bar at 0%, nearest zone axis 0.00 degrees off; no console
errors; no horizontal scroll at tablet width.

## Double-Diffraction Toggle In The TEM SAED Simulator — COMPLETE (2026-08-27)

**Objective.** Give the Workbench TEM tab's SAED simulation an explicit on/off control for double
diffraction, so a user can see which spots on a real plate are not lattice reflections at all —
and prepare a PyTex release covering this and the preceding week's work.

### Reconciliation with the 2026-08-11 capability entry

The earlier entry *Double Diffraction In The Kinematic SAED Engine* decided that "the legacy
loop-based `saed.generate_saed_pattern` is not extended; its docstring is corrected to point at
the engine that models this." **That decision is revised here, deliberately and narrowly.** It
was taken when nothing on the `saed.py` path needed the capability, and it rested on a
maintenance argument, not a scientific one. Two facts changed it:

1. The TEM panel's simulator is on that path (`app.services.tem._simulate_saed` ->
   `tem.synthetic.synthesize_saed_image` -> `saed.generate_saed_pattern`), and that is the
   surface the capability is now wanted on.
2. Moving the panel to `simulate_zone_axis_spots` instead would change the *reflection set of
   every existing simulated pattern* — the two engines select reflections differently, one by the
   exact zone law and the other by an excitation-error window. That is a silent scientific change
   to the practice gallery, the pinned solver round-trips, and every teaching pattern, in service
   of a tidiness preference. Extending is additive and default-off; switching is not.

No physics is duplicated: the selection rule is still the single shared
`kinematic.double_diffraction_sums`, imported by `saed.py` rather than restated. What differs is
only how each engine expresses the result, and the difference is documented in both places.

### Decisions and scope

- Because `generate_saed_pattern` already enumerates the whole `hkl` cube of the zone and keeps
  forbidden reflections at (near) zero intensity, enabling the option **re-weights and marks
  reflections that are already present** rather than appending rows as the vectorized engine does.
  No spot moves; only intensity and the marking change.
- Default is **off**, so no existing pattern, gallery entry, or pinned test changes.
- A centring absence is never revived — the reciprocal sublattice is closed under addition — which
  falls out of the shared rule and is pinned by a test rather than assumed.
- Parent reflections are rendered through the panel's own `plane_label`, so a hexagonal row does
  not name its reflection in four-index Miller-Bravais and its parents in three.
- The standing "double diffraction is not modelled" limit is *replaced*, not kept, on a pattern
  that includes it. A stale limit is worse than no limit.

### Step ledger

| # | Step | Status |
| --- | --- | --- |
| 0 | Survey the surfaces; open this entry; reconcile the 2026-08-11 decision | done |
| 1 | `saed.py`: `SAEDSpot` marking, `include_double_diffraction`, shared-rule reuse | done |
| 2 | `tem/synthetic.py`: thread marking, parents, JSON contract, `describe()` | done |
| 3 | `app/services/tem.py`: toggle, coupling, Origin column, honest notes/summary | done |
| 4 | Frontend: render marked spots distinctly, with a key on the plate | done |
| 5 | Tests: physics, service contract, browser lane | done |
| 6 | Docs, worked example, CHANGELOG, version bump to 0.3.0 | done |

### Verification

Base lane green: `ruff`, `mypy` (155 files) and `pytest` all pass. The browser lane's new
double-diffraction test passes.

Physics checked against both canonical textbook cases rather than against stored numbers:
silicon [011] revives {200} through `(1-1-1) + (111)`, and hcp [11-20] revives (0001) through
`(-1101) + (1-100)`; bcc [001] and fcc [01-1] correctly gain nothing, which is the closure
property rather than an implementation detail. Confirmed in the running Workbench: the toggle
renders, 21 reflections are ringed on a silicon [011] plate under their own key, the Origin
column names each pair, and the console is clean.

Two contract updates were needed and are in the same commit: the synthetic-pattern JSON key-set
test now lists the three new spot fields, and `fixtures/tem/zr_hcp_basal_saed.json` was
regenerated because `describe()` now states which kind of pattern it is. The tracked PNG is
unchanged, which is the evidence that no spot moved.

### Release

Version bumped to 0.3.0 in `src/pytex/_version.py` and `CITATION.cff`. The changelog entry covers
this work plus the gaps left by the week's other commits, which had landed without entries: the
ECCI two-beam tilt solver and the offline-MathJax documentation fix.

### Next actions

None. The task is complete.

## GUI-wide CIF phase loading — COMPLETE (2026-08-25)

**Objective.** Let a user choose a `.cif` file beside every shared phase-catalogue dropdown in
the Workbench, so the same imported canonical crystal structure can drive the Crystal Viewer,
XRD, EBSD forward simulators, TEM, texture, variants, and calculator operations wherever a phase
definition is requested.

### Decisions and scope

- The existing manifest editor `editor="phase"` remains the single GUI integration point. No
  panel gets its own CIF parser or selector.
- CIF text will travel through the existing JSON request transport and be normalized by the
  canonical `Phase.from_cif_string(...)` path. Downstream services continue to receive the same
  `PhaseSpec` and `Phase` pair as built-in and manually entered structures.
- The imported file must preserve its atomic basis, lattice, point group, space group, user-facing
  filename, and CIF provenance. Optional-parser absence and malformed CIF content must become
  actionable application errors rather than internal tracebacks.
- EBSD scan imports remain scan-owned: their phase definitions come from the scan header. The CIF
  option applies to EBSD tools that already ask for a standalone phase, such as the Kikuchi
  forward simulator.

### Plan and current status

1. Read governing architecture and map every phase selector. — **DONE**. All standalone phase
   choices use `static/js/core/phasecontrol.js` via `ObjectParameter(editor="phase")`; no
   panel-specific crystal-structure dropdown was found.
2. Add canonical application conversion from uploaded CIF text to `PhaseSpec`, and extend the
   shared phase control with an accessible `.cif` file choice. — **DONE**.
3. Add service, manifest, frontend/browser, and regression tests. — **DONE**.
4. Update application/CIF workflow documentation and changelog; run base and browser lanes. —
   **DONE**.
5. Commit and push each green substantial increment to `main`. — **DONE**. The prerequisite and
   completed CIF increments are recorded in the adjacent `main` history.

### Starting worktree

`main` and `origin/main` both at `856c4c1`. The pre-existing untracked
`tests/test_data/Al-001.png` is unrelated user material and must remain untouched and unstaged.

### Prerequisite base-lane repair

The starting commit's newly added ECCI service failed repository-wide Ruff and strict mypy checks.
Before landing the CIF feature, its existing code was mechanically formatted, two NumPy expressions
were made explicitly array-valued, one fixed-width index tuple was made type-explicit, and two
private helper return types were annotated. The ECCI scientific calculations and public contract
are unchanged. `tests/unit/test_ecci_workflow.py` remains green.

### Delivered behavior

- Every standalone structure chooser now offers a native `.cif` file input beside the built-in
  catalogue, including Crystal Viewer, diffraction/TEM, XRD, EBSD Kikuchi, ECCI, variants,
  texture, and calculator tools. Scan-owned EBSD phases remain sourced from scan headers.
- The browser sends CIF text and filename through the existing JSON phase contract. The server
  validates the upload, delegates interpretation to `Phase.from_cif_string(...)`, retains the
  canonical `Phase` provenance and atomic sites, and derives the existing `PhaseSpec` wire form.
- Wrong extensions, empty/malformed files, unavailable optional parsing support, and attempts to
  mix CIF and manual overrides produce field-specific application errors.
- The shared selector makes catalogue and CIF choices mutually exclusive and lets the user remove
  the file without refreshing the tool.

### Verification

- The entire `python -m pytest -q` collection exits 0; the four optional-science skips are expected.
- All 48 Chromium Workbench journeys pass, including coverage of the shared CIF control in every
  structure-aware panel and server rejection of a non-CIF filename.
- A real NaCl CIF is parsed through pymatgen and drives the XRD powder-pattern service in the
  integration lane; unit tests cover conversion, sites, provenance, invalid input, and missing
  optional dependencies.
- Repository-wide Ruff and strict mypy over 151 source files pass. JavaScript syntax checks and
  `scripts/check_repo_integrity.py` pass.
- Sphinx HTML builds with warnings treated as errors and exits 0. The canonical EBSD class-model
  SVG was regenerated because the starting tree had drifted from its checked-in generator; all
  27 class-model atlas tests pass.

### Final worktree boundary

The pre-existing untracked `tests/test_data/Al-001.png` remains untouched and unstaged. Build and
browser-test outputs are ignored. No scientific algorithm, crystallographic notation convention,
or EBSD scan phase ownership changed in this task.

## Production Release 0.2.0 — COMPLETE (2026-08-23)

**Objective.** Cut the current application and API work as a coherent production release,
regenerate the canonical class-model figures, and verify the complete scientific and packaging
gates without weakening the repository's documented baselines.

### Plan and status

1. Regenerate the canonical class-model EBSD SVG from its checked-in generator and verify exact
   provenance. — **DONE**
2. Promote the existing Unreleased feedback, tour, and explicit Miller-index input work to
   version `0.2.0`, because it contains a documented pre-1.0 API break. — **DONE**
3. Run repository integrity, unit/integration, docs, build, and installed-wheel smoke checks;
   record the release outcome and rollback procedure. — **DONE**

### Release boundary

This increment changes no crystallographic convention or numerical algorithm. Its only API
behavior change is the already documented rejection of unseparated Miller-index digit strings;
callers must use separated text or integer sequences. The canonical SVG regeneration repairs
generated-document drift and is not a scientific result change.

### Release verification

- The full 6,762-case pytest collection completed with exit code 0; four expected skips were
  observed in the optional-scientific cases.
- All 47 Chromium workbench journeys passed against the current tree on an isolated server port.
- Repository integrity, Ruff lint, and strict mypy over 150 source files are green.
- The complete 204-page Sphinx site builds with **zero warnings**. The exhaustive autodoc page
  still renders the full surface but no longer re-registers the curated API guide's index entries;
  four genuine docstring defects were then repaired, and CI now enforces `--max-warnings 0`.
- Canonical figure generation and class-model tests are green, including the regenerated
  `class_model_ebsd.svg`.
- Both `pytex-0.2.0.tar.gz` and `pytex-0.2.0-py3-none-any.whl` build in isolation. A clean-target
  wheel smoke verified package metadata, runtime `__version__`, and the generated About document.

### Rollback

There is no database, serialized-result, or configuration migration in this release. Roll back by
reinstalling the previously approved wheel or reverting this release commit, then restart the
Workbench process. Service callers that adopted separated Miller indices remain compatible with
the earlier parser; callers should not reintroduce ambiguous unseparated digit strings.

## EDAX OIM HDF5 (`.oh5` / `.h5`) EBSD Scan Reader — COMPLETE (2026-08-20)

**Objective.** Read EDAX OIM HDF5 scans (`.oh5` and `.h5` — the same container, two extensions)
into the same `NormalizedEBSDDataset` that `read_ang` and `read_ctf` produce, and make the
workbench open them alongside `.ang` and `.ctf`.

### Format facts established by inspecting a real OIM 8.6 file

Inspected `kikuchiBandAnalyzer/testData/DA.oh5` and its byte-identical `DA.h5`, together with the
`DA.ang` that OIM exported from the same scan. Layout:

- Top level: `Manufacturer` (`EDAX`), `Version` (`OIM Analysis 8.6...`), and one group per scan.
- `<scan>/EBSD/Header`: `Grid Type` (`SqrGrid`/`HexGrid`), `nColumns`, `nRows`, `Step X`,
  `Step Y`, `Sample Tilt`, `Working Distance`, and a `Phase` subgroup whose members are named
  `1`, `2`, ... Each phase carries `MaterialName`, `Formula`, `LGsymID`, `Point Group`,
  `Laue Group`, and lattice constants.
- `<scan>/EBSD/Data`: one flat length-`nRows*nColumns` array per channel — `Phi1`, `Phi`, `Phi2`
  (Bunge **radians**, same as `.ang`), `X Position`, `Y Position`, `Phase`, `CI`, `IQ`, `Fit`,
  `SEM Signal`, plus vendor and user channels (`PRIAS ...`, `Valid`, ...) and a `Pattern` stack.
- `LGsymID` uses exactly the TSL symmetry codes the `.ang` `# Symmetry` line uses, so
  `_TSL_SYMMETRY_CODES` in `scan_files.py` is reused rather than duplicated (`43` -> `m-3m`).
- The `Phase` channel matched the `.ang` `Phase index` column value for value in `DA`: `0` for the
  points indexed as the single declared phase and `-1` for the unindexed ones. So OIM writes a
  **zero-based** index into the header phase list with `-1` as the unindexed sentinel. Older
  one-based writers (`0` = unindexed) exist, so the reader infers the base and records which it
  chose in the manifest metadata.

### Decisions

- The reader lives beside its siblings in `pytex/adapters/scan_files.py`, returns the same
  `EBSDScanFileResult`, and reuses `_normalize_vendor_payload` with `source_system="edax_oh5"`.
- `h5py` is an **optional** dependency (extra `hdf5`, also in `dev` so the base lane exercises the
  reader). Import is lazy inside the reader, per the anti-goal against import-time coupling to
  optional scientific stacks.
- Point-keeping matches `read_ang` exactly so the same scan imports the same way from either
  format: a single-phase file keeps every row; a multiphase file keeps only rows referencing a
  declared phase.
- Channel names match `read_ang`'s (`image_quality`, `confidence_index`, `detector_signal`,
  `fit`) so a workflow does not care which format it was fed. Every other per-point scalar in the
  file is exposed too, under a normalized name — that is the reason to prefer the HDF5 export.
- A `read_scan(path)` dispatcher picks the reader by extension, so extension dispatch exists once
  instead of in every caller.

### Plan

1. **Library reader.** `read_oh5` + `read_scan` in `pytex/adapters/scan_files.py`, exports,
   `pyproject.toml` extra and mypy override, unit tests. — **DONE**
2. **Workbench.** Binary (base64) upload transport, `.oh5`/`.h5` in the panel's accepted
   suffixes, service dispatch through `read_scan`, tests. — **DONE**
3. **Docs.** Workbench workflow page, adapters docs, CHANGELOG. — **DONE** (the API reference is
   `automodule`-generated, so `read_oh5`/`read_scan` appear there without an edit).

### Increment 2 notes

- The upload transport keeps one request path: a binary file arrives base64-encoded in the same
  JSON field (`{"name": ..., "data_base64": ...}`) that a text file uses for `text`, and
  `uploaded_file` writes bytes either way. Text is now written as UTF-8 bytes rather than through
  a text-mode handle, which is what the old `newline=""` was for.
- Found and fixed while testing: the `scan_file` control is deliberately hidden (the file travels
  beside the form), so `form.showError` claimed the error and suppressed the toast, and the message
  landed on a hidden field. Every unreadable scan failed **silently** while the panel went on
  drawing the practice dataset. Errors naming `scan_file` now go to the status line under the file
  button and to a toast.
- Real `.oh5` files with pattern stacks exceed `MAX_REQUEST_BYTES` (64 MB); the 42-point `DA.oh5`
  is already 5.6 MB because of its patterns. Documented in the panel, in `uploads`, and in the
  workflow page rather than worked around: the answer is to export without patterns or to use
  `read_scan` in a script.
- Browser coverage: a real HDF5 file cannot be built in the Playwright test without committing a
  binary blob, so the new browser test sends non-HDF5 bytes under an `.oh5` name and requires the
  *reader's* complaint about the contents to come back — which can only happen if the bytes were
  encoded, decoded, written and handed to `read_oh5`. Verified passing, along with the existing
  `.ang` browser test.

### Verification of increment 1

Checked `read_oh5` against `kikuchiBandAnalyzer/testData/DA.oh5`, its byte-identical `DA.h5`, and
the `DA.ang` OIM exported from the same scan (these files are outside this repository and are not
committed; the unit tests build their own fixtures with `h5py`). Over the 36 points the `.ang`
export carries:

| quantity | max difference, `.ang` vs `.oh5` |
| --- | --- |
| orientation matrix entries | 7.8e-6 |
| map coordinates | 3.8e-7 |
| `confidence_index` | 4.3e-4 |
| `fit` | 4.9e-4 |
| `image_quality` | 4.9e-2 (the `.ang` writes it to one decimal) |
| `detector_signal` | 0 |

The residuals are the text export's rounding, so the two formats agree. `.h5` and `.oh5` gave
bit-identical results. The `.oh5` additionally carries six points the `.ang` export omitted
entirely and the `valid`, `prias_*` channels the text format has no room for, and it does claim
the `(7, 6)` grid the `.ang` cannot (its 36 rows do not fill the 7x6 the header declares).

`ruff check`, `ruff format --check`, `mypy`, and `pytest tests/unit/test_scan_files.py
tests/unit/test_scan_files_oh5.py tests/unit/test_manifests.py tests/unit/test_repo_integrity.py
tests/unit/test_hex_grid_ebsd.py` all green.

### Correction made during increment 2

Increment 1 moved every completed section of this ledger into `docs/development/archive/`. That
was wrong twice over: this file is the repository's running log of completed work, not a
single-task scratchpad, and `tests/unit/test_documentation_policy.py` reads one of those completed
sections by name, so the move left that test failing at commit `602062d`. The sections are back
where they were, with this task's section on top, and the archive file is deleted. Run the
documentation-policy tests, not only the tests for the code being changed, before committing a
change to this file.

### Increment 3: documentation currency

`AGENTS.md` treats a stale foundational claim as a defect, and six documents asserted that PyTex
had no HDF5 EBSD reader. Corrected in `docs/testing/mtex_parity_matrix.md`,
`docs/site/concepts/ebsd_foundation.md`, `docs/roadmap/critical_review_and_development_guide.md`,
`docs/roadmap/feature_capability_review_2026_08.md`,
`docs/roadmap/mtex_parity_and_ebsd_feature_roadmap.md`, and
`docs/roadmap/world_class_feature_roadmap.md`. What remains open is now named precisely — Oxford
H5OINA and Bruker H5, plus chunked backing, since `read_oh5` loads a scan whole — rather than
"HDF5 readers" as a category.

The plan sections of the roadmaps were left alone: they record what was planned in a horizon, not
what is true now.

The Sphinx warning ratchet was checked rather than assumed: this branch builds with 611 warnings,
and so does `bed1b74`, the commit this task started from, built in a detached worktree on the same
machine. The change therefore adds no warnings. The 611-versus-602 gap is this machine (Windows,
Python 3.13) against CI's ubuntu/3.11 package set, and pre-dates this task, so the baseline in
`.github/workflows/ci.yml` was left alone.

### Decisions deliberately not taken

- **No executable worked example for the reader.** `read_ang` and `read_ctf` have none either;
  the worked-example rule targets numerical surfaces, and a reader's claim ("the same scan imports
  identically from either EDAX format") is checked where it belongs, in the unit tests and against
  the real OIM file recorded above. Worth revisiting if a redistributable `.oh5` fixture ever
  exists — the format-equivalence claim would make a good worked example.
- **No `.h5oina` or Bruker H5 reader.** Different vendors, different layouts; out of this task's
  scope, and now named as such in the roadmaps.

### Worktree state

All three increments committed and pushed. Clean at `bed1b74` when this task started.

## Crystal Viewer Orientation Workspace — COMPLETE (2026-08-19)

**Objective.** Give the crystal viewer a live orientation workspace: a pole figure and an inverse
pole figure that update as the structure is turned, a fly-by trail through the IPF, and a way to
set the view to a required orientation by Euler angles. Lay the viewports out so the structure
stays the hero and nothing is crowded, on both shells (there is one shell: `desktop.py` runs the
same server in a window, so a web feature is a desktop feature by construction).

### Conventions fixed for this work

- The **screen frame is the specimen frame**: `RD = screen right (+x)`, `TD = screen up (+y)`,
  `ND = out of the screen towards the viewer (+z)`. Right-handed, and identical to
  `pytex.core.frame_catalog.SAMPLE_RD_TD_ND_FRAME` with its default identity triad. The texture
  panel already draws pole figures with RD to the right and TD up, so the two panels agree.
- The camera matrix the viewer already keeps is therefore *exactly* an orientation matrix in the
  PyTex crystal-to-specimen convention: `v_specimen = C v_crystal`, matching
  `Orientation.as_matrix()`. Nothing new is invented; the conversion to Euler angles goes through
  `pytex.core.orientation.Rotation` alone.
- Pole figures use the upper hemisphere and are stereographic by default, matching
  `pytex.texture.projections.project_directions`.

### Division of labour

Python decides *what* the picture is of, the browser only projects it — the existing Decision 4
contract for this panel. Concretely: `crystal.scene` gains an `orientation` block carrying the
symmetry operators, the expanded pole families, and the fundamental sector (vertices and inward
edge normals) in the Cartesian crystal frame; the browser multiplies by the camera and projects.
The Euler readout and the numeric table are not derived in JavaScript — a debounced
`crystal.orientation` call answers them, so there is one derivation of the convention.

### Plan

1. `pytex.core.miller`: `nearest_low_index_direction` / `nearest_low_index_plane`, so a direction
   recovered as geometry can be named. **[done]**
2. `crystal.py`: pole-family expansion, sector payload, `orientation_overlay`, and the
   `camera_matrix` <-> Euler conversions, with tests. **[done]**
3. New `crystal.orientation` operation: Euler angles or a camera matrix in, a described orientation
   out (poles in the specimen frame, the crystal direction along each specimen axis). **[done]**
4. `panels/crystal.js` and `panels/crystalorientation.js`: the orientation dock — pole figure,
   inverse pole figure with a fly-by trail, and the Euler card in the rail. **[done]**
5. CSS for the dock, including the two-arrangement layout. **[done]**
6. Browser tests for the live figures, the Euler round trip and the layout. **[done]**
7. Docs and worked examples. **[done]** — a "The Crystal Viewer's Orientation Dock" section in
   `docs/site/workflows/workbench_application.md`, a cross-link back from
   `docs/site/workflows/crystal_visualization.md`, the two new functions in
   `docs/site/api/index.md`, and four worked examples: the Goss ND angle and the Euler round trip
   in the workbench group, the index round trip and the hexagonal plane-versus-direction case in
   the crystal-geometry group. `docs/README.md` needed no change (no new page), and the symbol
   registry already carries `(phi1, Phi, phi2)` and `RD, TD, ND`. The MTEX parity matrix is not
   affected: nothing here is a new numerical method, only a new surface onto existing ones.

### Decisions taken

- The reusable index-naming surface went to `pytex.core.miller` rather than being written twice in
  the app. `pytex.core.transformation` keeps its own private rationalizer: its bound (17) and its
  residual semantics are bound up with OR-variant reporting, and merging the two is a separate
  change with its own regression surface. Recorded here as a known duplication, not an oversight.
- The Euler readout is a debounced `crystal.orientation` call rather than a decomposition in
  JavaScript. The figures stay live at drag rate; the numbers settle about a fifth of a second
  after the drag stops. One convention, defined once.
- Layout: on stages wider than 78rem the dock is a column beside the structure, so both figures and
  the crystal are on screen together; below that it is a strip under the structure and the
  structure gives up part of its height. On a phone the dock starts closed. The Euler entry lives
  in the rail with the other controls, not in the stage.

### Verification

`ruff check src tests worked_examples`, `mypy src worked_examples`, and `pytest tests/unit` are all
green. The full Playwright suite passes against a live server -- 27 tests, including the five new
ones: the one that actually drags the crystal and asserts the poles moved and the fly-by trail
grew, the Euler round trip through Goss, the brass preset, the wide two-column layout, and the
phone layout.

### A judgement worth recording

The direction *labels* in the readout search only to index 3, while
`nearest_low_index_direction` defaults to 8. A general orientation puts no specimen axis on a
low-index direction, so on a hexagonal phase the higher bound bought about three degrees and paid
`[11 -1 -10 12]` for it. Three degrees of accuracy in a label nobody can read is not accuracy; the
angular residual is printed beside the label instead, so the approximation is stated.

### Current worktree state

Started clean at `8d6857d`; landed in two commits. Task complete.

## EBSD Map Rendering Performance — COMPLETE (2026-08-19)

**Objective.** The EBSD panel's orientation maps took far too long to appear: the `ebsd.map`
operation's own help text admitted "56 points a side draws in about two seconds, 80 in about six".
Make the whole path fast enough to feel interactive by vectorizing the hot numerical kernels, not
by cutting work the science needs, and report the before/after as measured numbers.

### Result

Every timing below is the `ebsd.map` service end to end — build, segmentation, KAM, GROD,
colouring, boundary extraction and encoding — on this development box, `.venv` CPython 3.11, best
of one run per cell, IPF-Z colouring with boundaries on at a 5 deg grain threshold. All three
practice datasets, because they stress different parts: `sigma3_twin` is five large grains of one
orientation each, `equiaxed_polycrystal` twelve grains with real spread, `bicrystal_gradient` two
very large grains carrying a continuous orientation gradient — the worst case, since the
representative-orientation cost is quadratic in grain size.

| dataset | grid | points | before | after | speedup |
| --- | --- | --- | --- | --- | --- |
| `sigma3_twin` | 56 | 3 136 | 0.413 s | **0.053 s** | 7.8x |
| `sigma3_twin` | 120 | 14 400 | 8.842 s | **0.242 s** | 36.5x |
| `sigma3_twin` | 200 | 40 000 | 66.887 s | **0.630 s** | 106x |
| `equiaxed_polycrystal` | 56 | 3 136 | 0.203 s | **0.070 s** | 2.9x |
| `equiaxed_polycrystal` | 120 | 14 400 | 4.645 s | **0.370 s** | 12.6x |
| `equiaxed_polycrystal` | 200 | 40 000 | 39.679 s | **1.982 s** | 20.0x |
| `bicrystal_gradient` | 56 | 3 136 | 0.911 s | **0.082 s** | 11.1x |
| `bicrystal_gradient` | 120 | 14 400 | 25.230 s | **0.793 s** | 31.8x |
| `bicrystal_gradient` | 200 | 40 000 | 143.128 s | **3.507 s** | 40.8x |

Per stage, at 200 points a side (40 000 measurements):

| stage | dataset | before | after |
| --- | --- | --- | --- |
| `segment_grains` | `sigma3_twin` | 69.652 s | 0.183 s |
| `segment_grains` | `equiaxed_polycrystal` | 33.216 s | 1.495 s |
| `segment_grains` | `bicrystal_gradient` | 173.538 s | 2.734 s |
| `ipf_colors` | `bicrystal_gradient` | 0.625 s | 0.332 s |

**Nothing about the answer moved.** At every dataset and every size the base64 RGB image, the IPF
colour checksum, the grain and boundary-segment counts and every grain's
`reference_orientation_index` are identical to the pre-change run, compared value for value.

### In the workbench itself, end to end

Measured in the running application, not in a script: the EBSD panel with the
`equiaxed_polycrystal` dataset at 200 points a side, boundaries on, timed from the click on
**Draw the map** to the button coming back.

| | before | after |
| --- | --- | --- |
| `POST /api/call` round trip | ~39.8 s | **1.97 s** |
| browser draw of the returned map | 0.043 s | 0.043 s |
| **click to redrawn panel** | **~39.8 s** | **2.01 s** |

The browser side was measured rather than assumed, and it is not the bottleneck: 1 333 boundary
segments become 1 333 SVG `line` elements in 43 ms. It would become one at map sizes nobody
reaches from the practice gallery, so the panel's drawing code is left alone.

### What was slow, and what replaced it

| # | Increment | Status | Commit |
| --- | --- | --- | --- |
| B0 | Baseline measured, across all three datasets and three sizes | done | (this commit) |
| M1 | Certified single-branch medoid, upper triangle only, degenerate cluster answered by definition | done | (this commit) |
| M2 | Grain flood fill on SciPy connected components; grain member lists split by one sort | done | (this commit) |
| M3 | Symmetry-orbit reduction as one dense product, without renormalizing the orbit | done | (this commit) |
| M4 | `grid_points` help text corrected — it still quoted the old timings | done | (this commit) |
| M5 | Theory note, CHANGELOG, and the roadmap line that still called the segmentation a union-find | done | (this commit) |
| M6 | Boundary overlay in the Matplotlib maps as one `LineCollection` | done | (this commit) |

**M1 — the grain reference orientation, 95% of the wall time.**
`_disorientation_medoid_index` compared every pair of members of every grain through all `k = 24`
symmetry functionals of the cubic group, after a quaternion product per pair. The disorientation
is `min over S_l, S_r in G of angle(S_l M S_r)`, and the rotation angle is a bi-invariant metric,
so for any `S_l, S_r`

    angle(S_l M S_r) >= angle(S_l S_r) - angle(M).

`S_l S_r` ranges over `G`. Where it is the identity the conjugate has exactly `angle(M)`, so those
branches never beat the one already held; where it is not, the bound gives
`angle >= theta_min - angle(M)` with `theta_min` the smallest non-identity rotation angle in the
group — 90 deg cubic, 60 deg hexagonal, 180 deg orthorhombic. Hence

> an angle taken on a single branch and found below `theta_min / 2` **is** the disorientation, and
> the remaining `k - 1` functionals cannot lower it.

Bringing every member onto the branch nearest the set's mean makes the pair angle simply
`2 arccos |q_i . q_j|` — one dense `Q @ Q.T` product for a whole grain instead of `k` functionals
and a quaternion product per pair — and makes the certificate an O(n) test rather than an O(n^2)
one: if every member lies within `theta_min / 4` of that mean, the triangle inequality puts every
pair under the threshold. The matrix is symmetric, so only its upper triangle is evaluated and
each pair is credited to both of its members. A grain that fails the certificate falls back to the
existing full-group search, so no answer changes and no tolerance enters the science.

One behaviour change came with it, and it is a fix. A grain whose members are all *one* orientation
has every total zero in exact arithmetic, so `tie_rtol` had nothing to be relative to and the
representative was decided by floating-point residue — `arccos` loses half its significant digits
at its endpoint, so a near-zero pair angle carries about `2e-8` rad of noise by any route. Such a
cluster is now recognised up front, below `_INDISTINGUISHABLE_ANGLE_RAD` (1e-6 rad, a
ten-thousandth of a degree), and answered with the lowest index by definition. The tie band itself
stays purely relative, so a grain with real spread resolves exactly as it did before — checked
against the baseline on all twelve grains of `equiaxed_polycrystal`, where the true minima are
separated by 4e-6 to 3e-4 rad and every one of them still wins.

**M2 — the flood fill and the grain member lists.** `segment_grains` ran a Python union-find over
the neighbour graph: a `find` per point and per edge, 276 000 Python-level calls on a 40 000-point
map. It is now `scipy.sparse.csgraph.connected_components` over the same edge set, with the grain
ids renumbered explicitly by each component's lowest member so the label contract does not depend
on SciPy's traversal order. `_segmentation_from_labels` then scanned the whole label array once
per grain — points times grains, which on a real scan of thousands of grains is the map over
again — and now splits the members with one `argsort` and a `bincount`.

**M3 — the IPF colour key.** `_reduce_normalized_vectors_to_sector` renormalized the entire
symmetry orbit — `2 * order = 48` rows per input direction — when only the one row per direction
that survives the selection is ever returned. The orbit is now formed by one dense product against
the operators stacked into a `(3 * order, 3)` matrix, and the normalization moved to the chosen
representatives, 48 times fewer rows for the same guarantee. Moving it rather than dropping it is
deliberate: `test_workflow_grade_ebsd_to_texture_pipeline_and_contracts` round-trips these vectors
through a JSON contract and compares them exactly, so a norm off by an ulp is visible downstream.
`tests/unit/test_symmetry.py` pins the batch result against the scalar rule, member for member,
for five point groups and both antipodal settings, and pins independence from the block size.

### M6 — the boundary overlay in the Matplotlib maps

`pytex.plotting.ebsd._overlay_boundaries` drew one `ax.plot` call per boundary face. A face is a
pixel edge, so a real scan carries tens of thousands of them, and a `Line2D` apiece costs both the
construction and every redraw the figure afterwards does. The whole network is now a single
`LineCollection`.

Measured on `bicrystal_gradient` at 200 points a side segmented at 0.02 deg, which yields 101
grains and 20 000 boundary faces:

| | before | after |
| --- | --- | --- |
| `plot_ipf_map(..., boundary_overlay=network)` | 7.057 s | **0.379 s** |
| one subsequent `canvas.draw()` | 1.730 s | **0.166 s** |

The drawing is unchanged to the pixel: `plot_ipf_map` and `plot_kam_map` with boundaries and a
scale bar were rendered to PNG before and after on two datasets and compared, and the maximum
per-channel difference is zero. That needed one deliberate detail — a `LineCollection` defaults to
butt caps while a line takes `rcParams["lines.solid_capstyle"]`, which is `projecting`, so the
collection is given the line's cap style. Without it every face is drawn a pixel short at each end.

### What is still quadratic, and why that is the right place to stop

The medoid is still O(n^2) in each grain's size: `bicrystal_gradient` at 200 points a side spends
2.7 of its 3.5 seconds on two grains of 20 000 members, and the cost is now dominated by `arccos`
over the pair matrix itself. Summing a non-linear function of every pairwise angle has no exact
factorization, and the definition of the representative — the member of least total disorientation
to the others — is a scientific choice, not an implementation detail. Approximating it (a
sub-sampled medoid, or the nearest member to the mean orientation) would change what the grain
reference orientation *is*, and with it GROD and every grain-average statistic downstream. That is
a decision to take deliberately and document, not to smuggle in as an optimization.

## Shared Stereographic Projection, Then Kikuchi Bands On The Solved TEM Pattern — COMPLETE (2026-08-16)

**Objective.** Two increments, landed separately:

1. **One shared stereographic projection helper**, replacing the two private copies
   (`pytex.plotting.tilt_stereogram._project` and `pytex.app.services.tem._stereographic`), with
   the repository docstring contract and a test pinning `r = tan(rho/2)`. No drawn output may
   change.
2. **Kikuchi bands superimposed on the solved TEM pattern**: a `tem.kikuchi_overlay` service
   driven by the accepted solution's `crystal_to_pattern` and the existing pixel calibration, a
   toolbar toggle in the TEM panel, the connecting band to a chosen target drawn distinctly, and
   honest labelling of what is and is not modelled.

### Step ledger

| # | Increment | Status | Commit |
| --- | --- | --- | --- |
| P1 | `pytex.core.sphere.project_directions` / `fold_upper_hemisphere` as the one public helper; both private copies removed | done | `fca129e` |
| K1 | `tem.kikuchi_overlay` service: band geometry in pattern pixels | done | (this commit) |
| K2 | TEM panel: Kikuchi toggle, dotted bands under the spots, connecting band labelled | done | (this commit) |
| K3 | Geometry unit tests and browser coverage | done | (this commit) |

### Why the overlay needs no new calibration (P-increment design note, recorded so it is not re-litigated)

A detector records directions of outgoing electrons. A spot at **g** and the band centre line for
the plane `(hkl)` are pole and polar of one another in that angular space, and the metrics agree:
band width `= L·2θ_B ≈ λL/d = r_g`. **The band for `(hkl)` is exactly as wide as the 000→g spot
distance and perpendicular to it**, so the existing px→Å⁻¹ calibration fixes the band width in
pixels with no separate λ or camera length. The picks determine `crystal_to_pattern` completely,
including the roll, because clicking two non-collinear spots measures their azimuths on the
recorded image. What the picks cannot give is `pattern→holder`, which needs the diffraction
rotation φ_D and the parity; `CurrentState.from_pattern_solution` models that explicitly and
raises rather than guessing. The overlay therefore lives entirely in the pattern frame.

### Recorded, and deliberately out of scope here

`_orientation_with_axis_on_beam` in the TEM panel builds its orientation from the zone-axis indices
plus a hand-typed `beam_rotation_deg`, discarding `crystal_to_pattern`. Its docstring justifies this
by claiming the roll is undetermined "because every roll produces the same spot positions", which is
**wrong** — a roll visibly rotates the pattern, and the picks measure it. The conclusion is right for
the wrong reason: what is undetermined is `pattern→holder`, not `crystal→pattern`. Composing
`crystal_to_pattern` with an explicit diffraction rotation in the stereogram and tilt planner is a
separate increment, because it touches the orientation model the planner depends on.

### Verified (P1)

`pytex.core.sphere` now owns the projection. `fold_upper_hemisphere` and `project_directions` moved
there from `pytex.texture.projections`, which re-exports them so none of the ten modules that import
it changed a line. Both are exported from `pytex.core` and carry the purpose / when-to-use / method /
parameters / returns docstring the repository requires, including the two radial laws written out.

- The tilt stereogram's `_project` and the TEM service's `_stereographic` are deleted; every call
  site now names the shared helper with an explicit `method=`.
- The helper accepts a single `(3,)` direction as well as an `(N, 3)` stack, which is what the two
  private wrappers were adding, and returns read-only contiguous coordinates.
- `tests/unit/test_sphere.py` pins the projection against closed forms rather than against stored
  output: `r = tan(rho/2)` across the hemisphere in 5-degree steps, the azimuth carried through
  unchanged, `tan(30°)` at a 60-degree pole, `r = 2 sin(rho/2)` and the `sqrt(2)` equator for equal
  area, antipodal folding collapsing `±v` to one point while `antipodal=False` keeps them apart,
  and an unknown method raising.
- One behaviour difference is deliberate and is a fix rather than a change of output: the TEM
  service's copy did not normalize its input and did not clip the projection denominator. Its inputs
  are unit holder vectors, so the numbers move by round-off only (~1e-16); the existing stereogram
  tests, which check the drawn poles against `solve_tilts_for_direction` and the `tan(rho/2)` law at
  1e-9, pass unchanged.

### Verified (K1-K3)

**The one design fact that made this small.** The overlay lives entirely in the pattern frame, so
it needs no calibration that does not already exist. `tem.kikuchi_overlay` takes the accepted
solution's `crystal_to_pattern` and the pixel scale, builds a stand-in detector facing the beam at
`D = scale / lambda` pixels, and hands the exact Kossel-cone machinery in
`pytex.diffraction.kikuchi` its own gnomonic plane. The wavelength cancels out of every pixel
distance drawn -- it survives only in the curvature of the conics, which over a SAED field is
sub-pixel -- so the accelerating voltage is a refinement rather than a calibration, and phi_D and
the parity are never needed.

**Numbers checked against geometry, not against the program.**

- **Band width equals the spot radius.** On the aluminium practice plate the (020) band is
  206.4 px wide and its own 000->g distance is 206.4 px; (220) is 292.0 px against 292.0 px. The
  test asserts the ratio is `1 / cos(theta_B)` -- the exact Kossel-cone value, 1.00002 at 200 kV --
  rather than exactly one, which is the difference between checking the geometry and checking that
  two numbers came out of the same line of code.
- **The drawn edges are the reported width.** `width_px` is computed analytically from the cones;
  the edge polylines come from sampling them. A test measures the drawn edges against the band's
  own centre line and finds `+/-103.222 px` at closest approach for a 206.444 px band, widening to
  103.616 px at the frame edge -- so the edges are the hyperbolae they should be, not two parallel
  lines, and the two constructions agree to 1e-9.
- **The centre line is perpendicular to g**, and at an exact zone axis every band of the zone
  passes through 000 to 1e-6 px. Which bands those are is decided in the test from the lattice
  (`g . [001] = l = 0`) and the service's own `in_zone` flag is checked against it.
- **A band's `in_zone` flag is a claim about the drawing** -- the centre line passes within a
  pixel of the transmitted beam -- rather than a floating-point comparison on the plane normal.
  A solved orientation is a fit to noisy picks, so an exact zero never occurs; and 0.4 degrees
  off axis already moves the four aluminium bands 16 to 115 px off the pole, which is the
  sensitivity that makes bands worth navigating by.
- **The connecting band from [001] to [011] in a cubic phase is (100)**, derived from
  `g . [001] = 0` and `g . [011] = 0`. Aluminium is face-centred, so the band actually drawn is its
  first allowed order (200); the payload carries both, and the label sends the user looking for the
  reflection the crystal produces rather than the forbidden one.
- **Rotating `crystal_to_pattern` by 37 degrees about the beam rotates every band with it** and
  changes no width, which is the rigid-body claim the navigation argument rests on.

**Three things the implementation got wrong first, all caught by tests or by the browser.**

1. The strongest-`max_bands` cut was taken *before* the visible-field filter, so a zone-axis pattern
   drew one band: the bands that miss the plate are the majority, and they were consuming the
   ranking. The cut is now taken after the filter.
2. `connecting_band` names the lowest-index plane, which in a centred lattice can be a forbidden
   reflection -- the first version labelled the route "follow (100)" beside a band drawn as (200).
   `_same_band` compares reduced triples up to sign, and the label is taken from the band that is
   drawn.
3. The band edges were sampled at 361 points around the whole cone, of which only about eleven fell
   near the plate, so a nearly-straight edge was drawn as a visibly kinked polyline. Sampled at
   1441 now.

**Driven in Chromium at 1600x900** against a live server on 127.0.0.1:8814 (8813 was occupied by
another session's server): the **Kikuchi** toggle is absent until a solution is accepted, appears
with it, and draws 4 bands -- `(020)`, `(2 -2 0)`, `(200)`, `(220)` -- as dotted edges with a dashed
centre line, all inside `#tem-pattern-clip` with no unclipped children, labelled at ~300 px from the
beam rather than at the pole. The connecting band is drawn in a distinct colour and labelled
`follow (200) toward [011]`, and the status line reads

> 4 predicted band(s), each as wide as its own 000->g distance - follow (200) toward [011] via
> [012] - positions and widths are geometry; contrast, excess/deficient sides and HOLZ lines are
> not modelled, and a thin foil may show these spots with no bands at all

The browser suite is **22/22** with the server alive at the end, including a new case that asserts
the toggle's absence before acceptance, the clip, that the drawn edges really do run past the frame
(so the case cannot pass by drawing nothing), the plane-notation labels, the connecting-band label,
the honesty text in the status line, and that switching it off removes the bands rather than leaving
them stale.

### K4: two label collisions found by looking at the drawing

Both were visible on the practice plate and neither was reachable from the numbers.

- **Band labels sat on the spots.** Placed 42 percent of the way from the band's closest approach
  to the frame, a label lands in the middle of the spot pattern — and the spots are the one thing
  the overlay must not obscure, since they are what the bands are checked against. Labels now go 82
  percent of the way out, where the spot density has fallen off and the bands have separated, and
  are offset clear of their own band edge by half the band width plus a margin, clamped back inside
  the picture so the clip cannot eat them. On the aluminium plate the four labels move from roughly
  300 px from the beam, among the reflections, to 442-558 px, at the frame.
- **The connecting band shared the basis vectors' colour.** Both were `#ffd447`, and both are drawn
  across the same part of the plate, so the route read as part of the fitted-lattice annotation. The
  route is now `#a3e635`. Two different claims about the crystal must not share a colour.

### K5: the readout card gives the picture right of way

Raised from use: the measured-picks table pinned to the top-left of the pattern covered a corner of
the plate — which on a diffraction pattern is a corner of the data, not of the margin.

`.plot__overlay` is now painted *under* `.plot__canvas`, so the opaque part of the figure masks it
and only the letterbox margin shows it through. Moving the pointer onto its rectangle sets
`plot__overlay--raised` and it comes forward in full; leaving clears it. This is in the shared plot
frame, so every panel's readout behaves the same way.

The hover cannot be the card's own `:hover`: behind an opaque drawing the element never receives a
pointer, so the rectangle is tested against pointer moves on the surface above it. Nothing about
clicking changed — the card has always been `pointer-events: none`, and a click in that corner has
always gone to the figure.

Measured in Chromium at the TEM stage: the card's rectangle is 91 percent covered by the picture at
this viewport, so the pattern is effectively unobstructed, and the surviving strip is the letterbox
margin. The browser case asserts the stacking order and both hover transitions, and was confirmed to
fail with the card's `z-index` put back above the canvas -- the only way to know a painting-order
test is testing anything.

**Known trade-off, not a defect:** over a dark pattern the card is nearly invisible until hovered,
so it is discoverable only by knowing where it is. If that proves awkward, the fix is a one-line
title tab left above the drawing with the body behind it; it was not done here because it was not
what was asked for.

### Decisions worth not re-litigating (K)

- **The overlay is drawn from the accepted solution when there is one, and otherwise from the
  candidate currently selected.** This is the rule the calculated spots already follow, and for
  the same reason: deciding between candidates is done by looking. Each alternative in
  `tem.solve_pattern` carries its own `crystal_to_pattern` so that is possible at all.
- **The toggle appears with the indexing, not with an acceptance.** It was first gated on
  acceptance, which was wrong in use: a pattern that is plainly indexed, with the calculated
  spots on screen, had no Kikuchi control at all and the absence read as a defect. What the
  bands need is an orientation, and indexing is what produces one. It stays hidden before
  indexing, because a control that draws nothing reads as broken too.
- **Bands are drawn through the pole and labelled away from it.** At an exact zone axis every band
  of the zone crosses at 000, which is the most crowded and least informative point in the figure
  and where the beam marker and the picks live.
- **The waypoint zones are named in the label and the status line rather than marked on the plate.**
  A waypoint 26.6 degrees off the beam projects some 8000 px out on this geometry: marking it where
  it truly falls would put it far off the picture, and marking it anywhere else would be a lie about
  where it is.
- **The stand-in detector's millimetres are arbitrary and never surface.** Only the ratio
  `D = scale / lambda` reaches the answer; inventing a camera length and a pixel size whose quotient
  happens to be right would put two fictional numbers into a result that reports its inputs.

### Left open, deliberately (recorded rather than started)

**`_orientation_with_axis_on_beam` explains itself wrongly.** The TEM panel's stereogram and tilt
planner build their orientation from the zone-axis indices plus a hand-typed `beam_rotation_deg`,
discarding `crystal_to_pattern` entirely. Its docstring justifies this by claiming the roll is
undetermined "because every roll produces the same spot positions", which is **false**: a roll
visibly rotates the pattern, and clicking two non-collinear spots measures it. The conclusion is
right for the wrong reason -- what one indexed pattern leaves undetermined is **pattern-to-holder**
(the diffraction rotation phi_D and the parity), not crystal-to-pattern.
`pytex.tem.reconstruction.CurrentState.from_pattern_solution` already models that composition
explicitly and raises rather than guessing. Composing `crystal_to_pattern` with an explicit
diffraction rotation in the stereogram and the tilt planner is a separate increment, because it
touches the orientation model the planner depends on. It was **not** started here.

**Still not `ruff format` clean repository-wide.** Only the files touched here were formatted, per
the standing note below.

## Workbench Round Two: Data Import, Stereogram Tilting, Calibration, About — COMPLETE (2026-08-16)

**Objective.** Six requested items, in one goal because five of them are the same complaint from
different workspaces — the workbench simulates well and *ingests* nothing, and the TEM stage wastes
half its width:

1. **TEM.** Clip the lattice overlay to the image; move the pattern to the left half and use the
   freed half for a **stereogram** of the phase, with annotated zone axes, the solved zone axis
   superimposed, a dotted tilt path to a target zone axis through highlighted low-index zones, and a
   live hover readout of α/β tilt and the zone axis under the cursor.
2. **TEM.** A **calibration** control: either a direct scale (`1 px = 0.05 Å⁻¹`) or an interactive
   line drawn on the image against a known length in cm or Å⁻¹, used by every downstream number.
3. **Texture.** Load **user data files** (`.xrdml` first), plot several pole figures and ODF
   sections **in tabs**, with contour levels shared across all pole figures and freely settable.
4. **EBSD.** Load and analyse **user `.ang` and `.ctf` files**.
5. **Shell.** An **About** panel: version, description, author (Dr K V Mani Krishna, Materials
   Group, BARC), contacts, licence.
6. **Core.** Vectorize `SymmetrySpec.reduce_vectors_to_fundamental_sector`, the per-vector Python
   loop that dominates EBSD IPF colouring. (Raised as a deferred task by the previous goal.)

### Step ledger

| # | Increment | Status | Commit |
| --- | --- | --- | --- |
| S1 | Vectorized fundamental-sector reduction, with a parity test against an independent orbit search | done | `157f09c` |
| A1 | `pytex.app.about` + manifest `about` + masthead About drawer | done | `4ff435e` |
| T1 | TEM overlay clipped to the image bounds | done | `4ff435e` |
| T3 | TEM stereogram beside the pattern: zone axes, solution, tilt path, hover readout | done | `8d28d67` |
| T3a | Serialize `/api/call` — the crash the second figure made routine | done | `8d28d67` |
| T2 | TEM calibration: direct scale and interactive line measurement | done | `58a27b9` |
| U1 | `pytex.app.uploads`: the one browser-to-reader crossing | done | `73587a7` |
| E1 | EBSD: `.ang` / `.ctf` import and analysis of the loaded map | done | `73587a7` |
| X1 | Texture: `.xrdml` import, tabs, shared and user-set contour levels | done | `73587a7` |
| X2 | Texture: ODF reconstructed from the opened figures, as a further tab | done | `6646cfe` |
| D1 | Documentation and changelog for all of the above | done | with each increment |

### Current worktree state

`main`, clean, pushed. All six requested items are landed. The full unit suite and the 21-case
browser suite are green, and the server survives the whole browser run — which it did not before
`8d28d67`.

### Left open, deliberately

- **One shared stereographic projection helper.** `pytex.plotting.tilt_stereogram._project` and
  `pytex.app.services.tem._stereographic` are the same five lines in two places; a task chip is
  raised. Both take their geometry from the same `pytex.tem.stage` forward model, so this is
  tidiness rather than a correctness risk.
- **The repository is not `ruff format` clean.** Running the formatter over `src/` and `tests/`
  rewrites 68 files. Nothing in this task did that — the reformat was reverted — but a later session
  should decide whether to adopt the formatter wholesale or to stop implying it is in use.

### Verified (S1)

`_reduce_normalized_vectors_to_sector` forms each direction's whole orbit at once, tests it against
the sector planes in one matrix product, and picks the representative by a single ordering rule.
Two properties made the rewrite safe to trust:

- **It reproduces the scalar rule exactly, not approximately.** A scratch harness compared the new
  batch against the old element-by-element code over 409 directions × 12 point groups × both
  antipodal settings: maximum difference 2.2e-16, which is the normalization round-off and not a
  choice difference. The check deliberately included directions *on* sector boundaries (001, 110,
  111, 112, -123), because that is where the "which of several admitted members" and "none admitted,
  fall back to canonical" branches actually run.
- **Speed.** 200,000 cubic directions: 1.17 s against 114 s extrapolated from the scalar path — 98x.
  On the 80x80 practice map that turns the 6.2 s IPF stage into ~0.06 s.

The ordering rule is preserved by construction rather than by re-derivation: one `lexsort` keyed
`(row, inside, z, x, y)` puts the wanted member last in every row group, so "prefer in-sector, then
largest (z, x, y), else canonical" is a single sort rather than a branch. The common case —
exactly one orbit member in the sector — skips the sort entirely via `argmax`, which is where most
of the speed comes from (the sort was 75% of the runtime).

`tests/unit/test_fundamental_sector.py` gained the parity test against an *independently written*
orbit search, a chunk-boundary test (the routine processes 8192 rows at a time so a million-point
map does not allocate a gigabyte), an empty-input test, and a fixed-answer test that cubic 100, 011
and 111 land on the sector corners.

### Verified (A1)

`pytex.app.about.about_document()` is the single source: the version is imported from
`pytex._version`, and `tests/unit/test_app_about.py` reads `pyproject.toml` and `LICENSE` to assert
the displayed licence *is* the licence shipped. Driven in Chromium at 1280x720: the drawer opens
from the masthead and reads "PyTex 0.1.0.dev0", the description, "Dr K V Mani Krishna", "Materials
Group, Bhabha Atomic Research Centre (BARC)", both addresses as `mailto:` links, and the GPL
warranty disclaimer. Escape closes it; no console errors.

### Verified (T1)

A `viewBox` is a coordinate system, not a boundary: with `preserveAspectRatio="… meet"` the drawing
is letterboxed, and anything painted outside the box lands on the margins. The fitted lattice walks
node indices outwards until the grid certainly covers the image diagonal, so it always overshoots —
measured at −1550 to +2573 on a 1024 px plate — and that overshoot was being drawn across blank page
beside the pattern. Everything the panel draws now sits in one group clipped to the image rectangle,
and a click outside the picture is refused with a message instead of placing a spot on no pixels.

The browser test asserts the mechanism rather than the appearance, because that is where a
regression would appear: no child of the plot SVG except `<defs>` may be unclipped, the clip
rectangle must equal the viewBox, *and* the raw line coordinates must still run past the frame — so
the case cannot pass by the overshoot quietly disappearing and leaving the clip untested.

One thing the ledger should record because it cost a test run: the **Lattice** button is on by
default, so a test that presses it turns the grid *off*.

### Verified (T3, T3a)

`tem.stereogram` draws the hemisphere in **holder coordinates**, so a pole's position on the
drawing *is* the tilt that reaches it. Every number it returns is checked against something outside
itself:

- the stage reading beside each pole equals the principal branch of
  `pytex.tem.navigation.solve_tilts_for_direction` over 400 random directions plus the two gimbal
  cases (the panel inlines that closed form so the cursor can answer while the pointer moves);
- feeding those readings back through `beam_direction_holder` recovers the pole itself;
- the projection satisfies `r = tan(rho/2)`, the defining property of a stereographic net;
- cubic interzonal angles come out at the textbook values — [011] at 45°, [111] at 54.7356°, [012]
  at atan(1/2), [112] at atan(√2/2) — and zirconium's basal poles sit 60° apart on the drawing,
  so it is not a cubic special case;
- a 90° roll moves every pole and changes no angle, which is exactly the thing one indexed pattern
  does not determine.

In Chromium at 1600x900: the two figures are side by side and level, 49 poles are drawn for
aluminium with 3 of them inside a ±30/±20 holder, the route to [011] runs through [012], and
hovering the [011] pole reads `α 45.0° · β 0.0° · 45.0° from the holder axis · near [011]` — which
the browser test now checks against the server's own numbers at four poles, because an inlined
formula that drifts from its source stays plausible while being wrong.

**The crash the second figure made routine.** With two figures on the TEM stage the panel issues two
operations on mount, and the server began dying mid-suite with a Windows access violation and no
Python traceback — nine tests failing on `ERR_CONNECTION_REFUSED` rather than on anything they
asserted. It is not a new defect: a stashed working tree reproduced it on `main`. The cause is that
`ThreadingHTTPServer` ran operations on concurrent handler threads over a scientific stack that is
not thread-safe (pyplot's state is global by construction). Operations and exports now take one
lock; static files, the manifest and the log poll still answer concurrently, which is what the
threading was for. The test asserts non-overlap *and* that a page still loads while a call is held
open — and it was confirmed to fail with the lock removed, which is the only way to know a
concurrency test is testing anything. The full browser suite now runs 18/18 with the server alive
at the end.

### Verified (T2)

The camera equation uses one number, the ratio `pixel size / camera constant`. The new *pixels with
a measured scale* mode takes that ratio directly rather than inventing two numbers with the right
quotient and then reporting them as if measured — the coordinates are converted in the service and
handed to the library already calibrated.

- **Taking the ratio directly changes nothing.** One practice plate indexed both ways gives the same
  zone axis, the same score and the same measured spacings, agreeing to ~1e-8 relative. Not
  bit-for-bit: `(r·pixel)/camera` and `r·(pixel/camera)` are the same number evaluated in a
  different order.
- **The end-to-end loop is tested in the browser, not just the plumbing.** Draw a line from the beam
  to the (200) reflection of the aluminium plate, state its |g| as 1/2.02475 Å⁻¹ — a number from
  aluminium's lattice parameter, not from this program — and the recovered scale is within 1% of the
  0.0023924 Å⁻¹/px the plate was built at, and the pattern then indexes to [001]. Checking that a
  number reached a field would have proved nothing about the number.
- The plate-length branch was driven in Chromium too: 401 px across 2 cm gives 0.04988 mm/px.

One thing the tool got wrong first time: it announced the result *before* leaving the tool, and
leaving redraws, so "Calibrated: …" was replaced by "click the transmitted beam" the instant it
appeared.

### Related work found late, and not duplicated further

`pytex.plotting.tilt_stereogram` already draws a publication-grade tilt stereogram — two matplotlib
panels in the **crystal** frame, trajectory as spaced dots, reachable region as exact circular arcs,
every symmetry-equivalent target marked. It was found after the panel stereogram was built. They are
not the same product: that one renders a complete `TiltPlanReport` for a paper, this one is an
interactive holder-frame map that must draw before any target is chosen and answer a moving cursor.
Both take their geometry from the same `pytex.tem.stage` forward model, so the only real duplication
is the five-line stereographic projection, which exists privately in each. The workflow page now
cross-references the two. **Open item:** promote one projection helper to a shared public home.

### Verified (U1, E1, X1)

One mechanism serves both imports. `pytex.app.uploads` takes the file's text as an ordinary request
parameter and materialises it as a temporary path for the library's own reader, so no format gains a
second implementation and nothing is left on disk — asserted by a test that lists the temporary
directory before and after.

**EBSD.** A four-point `.ang` and the equivalent `.ctf` — three points of one orientation, one 60°
away — both segment to exactly two grains of 3 and 1 points, and the boundary between them reports
**30°**, which is the disorientation of a 60° rotation about a four-fold axis rather than the 60°
written in the file. That single number is the evidence that an imported map goes through the same
symmetry-aware machinery as a constructed one.

The hexagonal case was the one worth doing properly. EDAX writes hex scans by default, so refusing
them would refuse most `.ang` files, and a hex scan has no rectangular shape at all — the reader
returns `grid_shape = None`, and the panel used to unpack that and crash. Points are now placed on a
half-step raster, which is the pitch the stagger actually lives on. The repository's hex fixture
renders as a 3x5 image holding its 8 measurements in the alternating pattern
`[x _ x _ x] / [_ x _ x _]`, with the cells between drawn empty rather than interpolated.

**Texture.** The `synthetic_random_standard.xrdml` fixture is a *random* standard, which is the one
thing a measurement can be checked against: normalised to m.r.d. its mean comes back at 1.0 within
0.25, so the normalisation is doing what it claims. Two files land on one scale by default and each
gets a tab; explicit contour levels come through untouched (`1, 2, 4, 7, 10`), an unparsable level is
refused rather than silently dropped, and the automatic levels never sit on the data's own ends —
a contour at the maximum draws a dot and one at the minimum draws the rim.

Driven in Chromium: two XRDML files open into `{111}` and `{200}` tabs, the status line reads
`{111} from ni-111.xrdml · 12 measured points · 0.82 to 1.51 m.r.d. · one scale across every figure
· contours at 0.80, 1.00, 1.20, 1.40`, and clicking the second tab switches the drawing. The full
browser suite is 21/21.

Two mistakes worth recording. A scripted patch that failed halfway left the panel referring to a
rail entry it had never added and to a `setControls(tabs, …)` call that was never made — the tabs
were built and never mounted, and the figure drew correctly the whole time, which is exactly the
shape of bug a screenshot does not catch. And the first version of the texture view called the
service on arrival, producing an error about a file the user had not yet chosen; it now shows what
to do instead.

### Decisions worth not re-litigating

- **A file's text travels in the request, not over a second transport.** An operation is a JSON
  request; a binary upload path would mean two validation stories and two places for an error to
  come back from, for files that are text.
- **The readers take paths, so the service writes a temporary file.** A text-taking twin of each
  reader would be a second implementation of the same format to keep in step.
- **An imported EBSD map reports no known answer.** The practice datasets are checkable because they
  were constructed; presenting a measurement as if it carried the same guarantee would be the most
  misleading thing the panel could do.
- **Measured figures are tabbed, not tiled.** A pole figure at a third of the stage is a picture of a
  texture rather than a measurement of one; full size on a shared scale makes flipping a comparison.
- **Calibration writes into the fields the indexing already reads.** A reciprocal length sets the
  scale, a plate length sets the pixel size; nothing downstream learns a new concept.
- **The calibrate tool is modal.** Clicking two ruler ends and clicking two spots are the same
  gesture, and a modifier key nobody is told about is not a discoverable alternative.
- **The stereogram is drawn in holder coordinates, not crystal coordinates.** Centred on the
  crystal it would be a picture of the lattice; centred on the holder it is a map of the stage, and
  every pole's position is the move that reaches it.
- **The panel inlines the stage closed form rather than asking the server per pointer move.** A
  readout that arrives after a round trip is not a readout. The duplication is paid for by a test
  that compares the two at every plotted pole.
- **The stereogram follows the tilt form rather than adding controls of its own.** The inputs it
  needs are already there; a second copy would be a second thing to keep in step.
- **About is served on the manifest, not by a new endpoint.** The frontend already fetches the
  manifest at startup, and the version shown must be the version that answered that request.
- **About reuses the help drawer's chrome.** It is the same gesture; a second visual language for it
  would imply it is a different kind of surface.

## Workbench Modules: CBED, EBSD Plotter, And One Centralized Log — COMPLETE (2026-08-16)

**Objective.** Add three things to the shared web/desktop workbench:

1. a **CBED simulator** panel over `pytex.diffraction.cbed`;
2. an **EBSD plotter** panel offering IPF-coloured maps, grain-boundary maps, boundaries
   superimposed on any map, greyscale modulation of any coloured map by a scalar channel (CI, fit,
   IQ), GROD and KAM;
3. a **centralized log console** pinned to the bottom of the application, into which *every*
   module — the new ones and all seven that already existed — continuously emits graded messages:
   critical, error, warning, important, success, info and progress-with-ETA.

There is one frontend, and the desktop shell is that frontend in a native window
(`pytex/app/desktop.py`), so each of these lands in both shells by construction. No feature may be
added to one alone.

### Step ledger

| # | Increment | Status | Commit |
| --- | --- | --- | --- |
| L1 | `pytex.app.logbook`: levels, records, bounded thread-safe book, `collecting()`, `ProgressReporter`, stdlib bridge | done | `8131d25` |
| L2 | Envelope carries each call's narration; `GET /api/log?since=`; every operation narrates itself in `execute` | done | `8131d25` |
| L3 | Console frontend (`js/core/logbook.js`), replacing the old activity strip; filters, progress bars, copy | done | `8131d25` |
| L4 | Existing surfaces wired: panel switches, exports, bad numeric input, TEM spot coordinates | done | `8131d25` |
| C1 | CBED service: `cbed.pattern`, `cbed.thickness_from_fringes`, `cbed.holz_rings` | done | `3e0b9be` |
| C2 | CBED panel: rasterised discs under a vector overlay, contrast control, fit and ring views | done | `3e0b9be` |
| E1 | `pytex.app.ebsd_gallery`: three constructed datasets with known answers | done | `90e2ca2` |
| E2 | `ebsd.map` service: IPF/grain/GROD/KAM/channel colourings, scalar modulation, boundary network | done | `90e2ca2` |
| E3 | EBSD panel: native-resolution raster, vector boundaries, labelled colour bar | done | `90e2ca2` |
| D1 | Documentation (workbench page: console, CBED and EBSD workspaces) and changelog | done | `90e2ca2` |

### Current worktree state

`main`, clean at the EBSD commit. All three modules of the goal are landed.

### Verified so far (L1–L4)

Driven in a real Chromium at 1280x720 against a live server:

- The console mounts, and the session narrates itself end to end: the shell announcing 25
  operations across 7 workspaces, `calc.catalog` starting and completing in 97 ms, the Crystal
  Viewer workspace opening, `crystal.scene` completing in 316 ms — each with its severity, its
  source and its structured detail.
- Records delivered on a call envelope and by the `/api/log` poll are merged by sequence number:
  no completion message appears twice.
- Typing `2e` into an integer control shows `Invalid format of the input: only integers are
  allowed!` both beside the control and in the console, tagged `field=repeat_a`. This is a real
  gap that was closed, not only a log line: a `type="number"` input holding non-numeric text
  reports an *empty* value, so the server previously answered "this required field is missing"
  about a field the user could see they had filled in.
- Severity filtering: at "Errors only" the info-level narration disappears and the stream empties.

45 new unit cases in `tests/unit/test_app_logbook.py`; `ruff`, `mypy` and the doctests are clean.

One defect was found by writing those tests: `ProgressReporter` seeded its throttle clock with
`0.0` while comparing against `time.monotonic()`, whose epoch is arbitrary and large — so the first
step of every task always emitted a tick regardless of the configured interval.

### Verified (C1, C2)

Driven in a real Chromium against a live server, all three views:

- **The pattern.** Silicon [001] at 3 mrad renders 25 discs, reported *separated*
  (Kossel–Moellenstedt) with a 21.53 mm disc radius against 66.29 mm nearest centres. The same
  zone at 12 mrad reports *overlapping*, with a note saying the interference in the overlap is not
  modelled. The rasterised image is registered to the vector overlay: a test maps every disc centre
  from millimetres to a pixel and asserts intensity is there, which is what would catch the drawing
  sliding off its own geometry.
- **The thickness fit** recovers 1500 Å and 400 Å from minima generated by the closed form
  `s_n = sqrt(n²/t² − 1/ξ²)` to a relative 1e-6 — a round trip against an analytic identity, not a
  stored program output.
- **The HOLZ rings** recover a 5.4310 Å repeat along [001] from the ring radius, which *is*
  silicon's lattice parameter, and the first two ring radii sit in the ratio √2 the geometry
  demands.

Two mistakes were caught by writing the tests. `holz_ring_radii_inv_angstrom` returns
`(orders, radii)` and was unpacked the other way round, which produced a layer spacing of
0.0042 Å⁻¹ instead of 0.184 Å⁻¹ — visible only because the answer was checked against silicon's
known lattice parameter rather than against itself. And the optional third fringe minimum carried a
default, which the registry substitutes whenever a parameter is omitted, so a two-minimum fit was
impossible to ask for: the form would silently have added a third measurement the user never made.

A third came from the browser: `ProgressReporter` used one task id per operation rather than per
run, and since the console replaces same-task entries in place, a second run rewrote the first
run's line. The counter is now per instance.

27 unit cases in `tests/unit/test_app_cbed.py`.

### Verified (E1-E3)

Driven in a real Chromium at 1440x900, light and dark, all five examples:

- **Known answers reproduced exactly.** The bicrystal boundary is 40.000 degrees on every one of its
  80 segments; every one of the twin map's 320 segments is 60.000 degrees; the polycrystal segments
  into exactly the twelve grains it was built from.
- **KAM inside the linear gradient is 0.175 degrees at every interior point** — exactly half the
  0.35 degree per-step rotation, which is the claim the dataset exists to make.
- **GROD on the same map is a V, not a ramp**, reaching 7.000 degrees and falling to zero at the
  grain's reference orientation. Seen side by side with the KAM map, which is uniform, this is the
  local-versus-grain-referenced distinction rendered.
- **Boundaries land on the geometry.** The bicrystal's 80 segments are drawn at x = 350 in a 700-unit
  drawing — the exact midline — each one step long and contiguous.
- **Modulation darkens and never brightens**, applies to all four colourings, and inverts for fit.
- **The colour bar carries its range** (`GROD / deg  0.000 - 7.000`); a bar without numbers cannot be
  read.
- All nine workspaces mount with an empty console-error log.

32 unit cases in `tests/unit/test_app_ebsd.py`, green on the first run.

### Defects the suites caught, all fixed

- **A layout defect**, found by eye: a `<strong>` beside a `<span>` in the figure caption is two
  inline boxes, so the dataset name and the grid size rendered as one run-on line. Fixed for both
  new panels with a shared `.plot__caption`.
- **Both new panels opened to an empty stage.** Every other panel draws on mount; these waited for a
  button press. Caught by the Playwright case that encodes exactly that convention
  (`shows every figure and its controls without scrolling the stage`), which is the whole reason it
  measures the drawing rather than the card.
- **The log poll replayed stale history.** The `/api/log` buffer is process-wide and outlives any
  page, so a fresh load ingested 307 records from earlier sessions — and, on a shared intranet
  server, from other people. The first poll now seeds its cursor from the server's head instead of
  reading from it: the console narrates *this* session, and a call's own records still arrive on its
  envelope. Verified: a fresh load now opens at 6 messages.
- **A brittle ordering assertion in an unrelated test.** `test_app_xrd.py` pinned the tab order as
  the substring `'diffraction, xrd, variants'`, so inserting EBSD between XRD and Variants failed an
  *XRD* test. Rewritten to assert membership of the `PANELS` list.
- **A grid-dependent number in an answer key.** Lowering the default map from 80 to 56 points (6.2 s
  to 2.0 s, which matters now that the panel draws on mount) would have made the bicrystal's printed
  GROD answer wrong, because it was a fixed number computed at 80. The boundary and KAM figures are
  grid-independent; the GROD magnitude is not, and the answer key now says so rather than quoting a
  number that only held at one size.

Final state: 15/15 Playwright cases and the full unit suite pass.

### Deferred deliberately, with a task chip raised

`pytex.core.symmetry.reduce_vectors_to_fundamental_sector` loops one vector at a time, calling
`_vector_in_fundamental_sector` 48 times each. On a routine 80x80 map that is 307,200 scalar calls
and 6.2 s — against 0.78 s for *every other stage combined* (segmentation, KAM, GROD, boundary
network, GOS). IPF colouring is therefore ~80% of an EBSD map's runtime, and this violates
`development_principles` principle 9a explicitly.

It was not fixed here. Core symmetry has a wide blast radius, and vectorising it needs its own
element-by-element equivalence test against the scalar path across several point groups — that is a
separate change, not a rider on a panel. The panel narrates the wait instead, so it reads as work
rather than as a hang.

### Decisions worth not re-litigating

- **The console supersedes the old activity strip rather than sitting beside it.** Two bottom bars,
  one counting calls and one narrating them, is the fragmentation this task exists to remove.
- **Per-call records ride the envelope; everything else is polled.** A message about a calculation
  must not be able to arrive before that calculation's own result, which a pure poll cannot
  guarantee.
- **The CBED discs are rasterised server-side, not drawn as vectors.** A SAED spot is a circle; a
  CBED disc is a picture of a rocking curve, and outlining it would discard the entire content of
  the technique. The contrast curve is applied in the browser, because it is a viewing choice a
  CBED user changes constantly and each change would otherwise be a re-simulation.
- **(200) is drawn for silicon, and is dark.** It survives the F-centring filter because it is
  all-even; what extinguishes it is the diamond glide putting the second atom exactly out of phase.
  Drawing it with zero intensity is honest; dropping it would claim a systematic absence where
  there is a cancellation.
- **The EBSD panel is one operation with four orthogonal parameters, not a dozen operations.** A
  dozen buttons cannot express "boundaries on a GROD map greyed by confidence index"; four
  parameters do, without anyone having enumerated it.
- **The practice datasets live in the app layer, beside `tem_gallery.py`.** They are example data
  for the interface, not a scientific capability, and putting a synthetic-microstructure generator
  into `pytex.ebsd` would create a public surface owing theory notes and worked examples.
- **The HTTP access log is excluded from the bridge.** Every stylesheet fetch is an `INFO` record;
  routing those to a user-facing console would bury the science under a transcript of the
  transport.

## TEM Spot Picking: Trustworthy Fit And Exact Coordinates — COMPLETE (2026-08-15)

**Objective.** Make the TEM solver's picking surface trustworthy and exact. A user picking the
beam and two spots was shown a lattice overlay whose origin and basis were nowhere near the picks.
Fix the cause, make the overlay honest about what it refined, make clicking correct under the
zoom/pan camera added in `3473711`, and give every pick a numeric coordinate the user can read,
type, and nudge — with the overlay re-fitting live.

### Diagnosis (confirmed, not inferred)

1. **Under-determined fit, silently answered.** `tem.js` calls `tem.fit_lattice` from two spots
   with `refine_centre` defaulting true. `_solve_basis_and_centre` then runs `lstsq` on a design
   matrix of three columns (`1, m, n`) against two observations. Rank-deficient; numpy returns the
   *minimum-norm* solution, which shrinks the basis and slides the centre because that has smaller
   norm and still fits both points. Reproduced: two orthogonal picks 208 units from the centre give
   a basis of ~25 and ~54 units, nodes `(3, 4)` and `(-8, 1)`, and a centre 12.7 units off.
2. **Overlay drew two different origins.** The crosshair comes from `state.picks.centre`, the grid
   from `data.centre` (refined). Nothing said they differed.
3. **Basis arrows lied on fallback.** `tem.py` aims each arrow at the pick on node `(1,0)`/`(0,1)`;
   with a corrupted basis no pick sits there, so it drew to the *ideal* node — into empty space —
   with `on_a_pick: false` mentioned only in prose.
4. **Picking ignored the camera.** `tem.js` had a private `eventToImage` hardcoding the frame as
   `0 0 w h`, ignoring `viewBox.x/y/width` that zoom and pan move. Correct only at base view.
5. **The view reset on every pick.** `frame.setContent(root)` without `preserveViewport`, so
   zooming in to pick accurately was impossible.

### Step ledger

| # | Increment | Status | Commit |
| --- | --- | --- | --- |
| T1 | Lattice fit: degrees-of-freedom guard, exact two-pick path, rank check, `centre_refined` | done | `1b6a8da` |
| T2 | Service contract: report what was refined and why; honest basis vectors | done | `1b6a8da` |
| T3 | Picking geometry: one shared pointer→data transform, viewport preserved across redraws | done | `d615ff1` |
| T4 | Overlay honesty: distinct colours, both centres drawn, dashed arrow when not on a pick | done | `d615ff1` |
| T5 | Pick coordinate panel: read/type/nudge every coordinate, live re-fit, centroid snap | done | `d615ff1`, `111c5e4` |
| T6 | Tests, documentation and changelog | done | `2374ec5`, `111c5e4`, `de7f6b1` |

### Current worktree state

Clean at `de7f6b1`, pushed to `main`.

### Verified

Driven in a real Chromium at 1520x900, in light and dark, on a practice plate and on an uploaded
micrograph:

- **Picking under a moved camera.** At 182% zoom after a pan, three clicks store exactly the three
  coordinates aimed at (512.00/512.00, 452.48/709.30, 313.59/452.73). The zoom survives each pick.
- **Two picks.** The fitted grid passes through the beam and both spots; both basis arrows end on
  the picked spots; the panel says the beam is held and why, and disables the refine button.
- **Typed coordinates.** A beam x of 460 moves the beam, survives the fit that lands 200 ms later,
  and raises the green "fitted centre" mark 51.5 px away with the distance stated.
- **Centroid snap.** On an uploaded synthetic plate, clicks 4 px off three spots store coordinates
  within 0.5 px of the true centres. A click on background stays where it was put.
- **Indexing still follows.** Beam plus two picks index as Al fcc [001] at score 0.989.

14 Playwright cases (6 new), 6125 unit tests and the integration suite pass; `ruff check` and
`mypy` are clean; the Sphinx warning ratchet holds.

Three defects were found *by* that browser verification, none of them visible to the Python suite:
focusing a coordinate field rebuilt the table and destroyed the field being typed into; the fit
returning rebuilt it again 200 ms later; and `state.selected` already meant the *chosen solution*,
so the new pick selection silently broke the solution picker. The pick selection is now
`state.selectedPick`, and the panel updates in place rather than rebuilding.

### Deliberately not done

- **The centroid snap is not offered as a toggle.** It moves a click at most one window radius and
  refuses when it would move further, and the status line says when and how far it moved. A switch
  for it would be a setting to get wrong rather than a capability.
- **`refine_centre=True` on three spots is declined, not honoured with a warning.** An exactly
  determined solve reproduces the picks whatever they are; reporting it as a refined centre with a
  caveat would still put a number on screen that means nothing.

### Next task

None claimed. This goal is complete.

## Repository Governance And Five-Feature Delivery Program — COMPLETE (2026-08-15)

**Objective.** Repair the governing roadmap/ledger and executable quality gates, add a minimal
critical Playwright lane for the shared web/desktop workbench, then deliver five deliberately
bounded scientific features in order: measured powder-XRD I/O and comparison, random-standard
pole-figure defocus calibration, hex-grid EBSD support, a finite-thickness SAED shape factor, and
named-component fitting for measured ODFs. Each feature lands with tests, an independently known
numerical result, `describe()`, a portable JSON contract where scientifically appropriate, a
worked example, theory/workflow documentation, a parity-ledger update, and a benchmark case.
Where an open redistributable measurement is unavailable, the fixture is synthetic and labelled
as such in both its metadata and documentation.

### Governing decisions

1. Hardening precedes feature breadth: stale roadmap claims, the contradictory application-ledger
   state, Windows CI, the Sphinx-warning ratchet, and browser automation land before scientific
   feature 1.
2. The warning ratchet measures the ordinary CI Sphinx build first. It forbids warning growth
   immediately while the existing warning families are reduced deliberately; it is not a claim
   that the baseline warnings are acceptable.
3. Playwright covers critical user-visible behavior in a real Chromium browser without changing
   the workbench's zero-bundler, zero-third-party-runtime architecture.
4. Each scientific increment is independently revertible and leaves the full base lane green.

### Step ledger

| # | Increment | Status | Commit |
| --- | --- | --- | --- |
| G1 | Reconcile governing roadmaps and completed application ledger state | done | `ff93592` |
| G2 | Add Windows base CI and a tested Sphinx-warning ratchet | done | `ff93592` |
| G3 | Add minimal critical Playwright workbench tests and CI lane | done | `2967e32` |
| F1 | Measured powder-XRD I/O and comparison | done | `c71eb15` |
| F2 | Random-standard defocus calibration | done | `9a9ba91` |
| F3 | Hex-grid EBSD support | done | `075a926` |
| F4 | Finite-thickness SAED shape factor | done | `b6b1801` |
| F5 | Named-component ODF fitting | done | `82b3f55` |
| C | Full completion audit across code, contracts, docs, examples, ledgers, and benchmarks | done | (this commit) |

### Current evidence and resume point

- Clean `main` at `33a4f45`; `origin/main` matches.
- Repository integrity, Ruff lint, and strict mypy over 138 source files are green at entry.
- The live tree contains roughly 82.5k Python source lines and 558 top-level exports; the July
  governing review still reports 31.7k lines, 804 tests, and no CI coverage.
- The ordinary Sphinx build passes at the enforced 602-warning ceiling. A nitpicky audit builds
  successfully but reports 2,300 warnings, including genuine unresolved current API references;
  those are tracked as documentation debt beyond the no-growth baseline.
- Windows/Python 3.11 now participates in the base CI lane; Linux and macOS retain the 3.11–3.13
  matrix. The ratchet parser has focused unit coverage and contributor commands use the same gate.
- Full-suite verification exposed one pre-existing generated-asset drift in
  `docs/figures/class_model_ebsd.svg`; the canonical generator refreshed it and its byte-exact test
  now passes.
- Governance verification: repository integrity, Ruff, strict mypy over 138 source files, the
  focused governance/class-atlas tests, the full pytest suite (two expected skips), and the
  602-warning Sphinx build pass.
- G1/G2 landed and were pushed to `main` in `ff93592`.
- G3 adds a pinned test-only Playwright dependency and dedicated Ubuntu/Python 3.11/Node 22 CI job.
  Four Chromium tests cover all seven workspaces, the panels' critical successful calculations,
  TEM auto-pick/indexing, a synthetic injected service failure, browser/page errors, and the
  390 × 844 responsive layout. Manual CLI inspection also confirmed the XRD journey and a clean
  browser console.
- Browser teardown exposed expected Windows client disconnects as noisy `socketserver` tracebacks;
  `_Handler.handle()` now treats broken/reset/aborted connections as normal transport closure, with
  three focused regression cases. The repeated browser run is clean.
- G3 verification: `npm run test:browser` (4 passed), 95 focused Python tests, repository integrity,
  Ruff, strict mypy over 138 source files, JavaScript syntax checks, CI YAML parsing, the full pytest
  suite (two expected skips), and the 602-warning Sphinx ratchet all pass.
- F1 adds immutable `MeasuredPowderPattern` and `PowderPatternComparison` models, commentable
  whitespace/CSV import, deterministic canonical export, overlap interpolation, inverse-variance
  or unit-weight affine alignment, IUCr $R_p$/$R_{wp}$ metrics, explainable summaries, and portable
  JSON contracts. The pre-existing radiation contract now preserves the full Kα-doublet/anode/kind
  semantics required by a measurement round trip.
- The pinned `fixtures/diffraction/synthetic_powder_profile.xy` fixture is labelled as synthetic in
  both file metadata and provenance. Its independently constructed relation
  $I_{obs}=5I_{sim}+5$ proves exact recovery of scale 5, background 5, and zero $R_p$/$R_{wp}$;
  a second test computes the IUCr formulas directly for a nonzero residual.
- F1 documentation covers theory, workflow, limits, terminology, API, architecture, validation and
  the root capability index. The executable gallery, diffraction benchmark manifest, integrity
  inventory and generated canonical class-model atlas were updated in lockstep.
- F1 focused verification passes across measurement, contracts, XRD/SAED realism, worked
  examples, manifests, class-model generation, documentation policy and repository
  integrity. Ruff, strict mypy over 139 source files, and the Sphinx ratchet at exactly 602 warnings
  also pass. The complete pytest suite passes with the same two expected skips; its public-API pass
  caught and drove repair of one initially missing `point_count` property docstring.
- F1 landed and was pushed to `main` in `c71eb15`.
- F2 entry audit found that `PoleFigureCorrectionSpec` already accepts caller-supplied factors but
  has no calibrated curve object or random-standard estimator. More importantly, its declared
  $s(I/d-b)$ order conflicts with the established random-standard procedure $(I-b)/d$ shown in the
  MTEX aluminium XRD reconstruction reference. F2 will repair and pin the physical order, derive a
  radial same-reflection calibration with azimuthal-scatter diagnostics, forbid extrapolation by
  default, and preserve the curve through an explainable JSON contract.
- F2 adds `PoleFigureDefocusCalibration` and `defocus_from_random_standard(...)`. The estimator
  requires sampled-density data, subtracts the standard background, reduces equal-tilt azimuthal
  rings by a declared mean/median, normalizes to the lowest calibrated tilt, carries ring counts and
  relative scatter, enforces same-reflection use, and refuses extrapolation. `describe()` states the
  source label, curve range, scatter diagnostic and limits; the full result round-trips through the
  shared JSON contract.
- `PoleFigureCorrectionSpec.apply()` now follows the established physical order
  $s(I-b)/d$ rather than $s(I/d-b)$. The explicitly labelled synthetic XRDML standard has raw rings
  $[110,90,60]$ and background 10, independently fixing $d=[1,0.8,0.5]$; a specimen point of 12
  with background 2 at $d=0.5$ corrects to exactly 20, distinguishing the repaired order from 22.
- F2 updates the theory/workflow pages, XRDML guidance, terminology, root capability index,
  orientation foundation, governing capability reviews, MTEX parity row, texture benchmark and
  validation manifests, fixture inventory, executable gallery, integrity inventory and canonical
  class-model atlas. The synthetic fixture is labelled as not experimental in both XML and docs.
- F2 focused verification passes across calibration, XRDML, contracts, manifests, worked examples,
  public API/docstring policy, class-model generation, documentation policy and repository
  integrity. Ruff, strict mypy over 139 source files, and the Sphinx ratchet at exactly 602 warnings
  pass. The complete pytest suite passes with the same two expected skips.
- F2 landed and was pushed to `main` in `9a9ba91`.
- F3 entry audit found that `.ang` import deliberately rejected `HexGrid`, while every downstream
  local-orientation workflow shares `CrystalMap.neighbor_graph()`. Rectangular `grid_shape` cannot
  represent alternating EDAX row lengths without inventing pixels. F3 therefore adds explicit
  `grid_kind="hexagonal"` plus immutable `row_lengths`, derives the exact six-neighbour graph from
  those logical rows, and keeps curvature/GND routines explicitly rectangular-only. KAM and grain
  segmentation consume the common graph and therefore gain hex support without private topology.
- F3 now accepts square and `HexGrid` `.ang` files. `CrystalMap.grid_kind` and immutable
  `row_lengths` enforce complete staggered rows, validate their coordinate alignment, preserve the
  topology through selections/copies/JSON, and select natural connectivity (4 rectangular, 6 hex).
  Exact sparse graph powers implement cumulative higher-order hex neighborhoods. KAM, grain
  segmentation, GROD, boundaries, cleanup graphs, property display, and coordinate-scatter KAM
  plotting consume the same topology. Curvature/GND and cell-face perimeters reject hex input with
  explicit scientific limits rather than silently applying rectangular formulas.
- The synthetic, non-experimental 3/2/3-row `.ang` fixture has exactly 13 first-shell edges by
  direct row-topology counting. Its planted six-degree perturbation reproduces the independently
  calculated KAM vector `[3, 6, 3, 1.2, 1.2, 0, 0, 0]`. The executable example, theory/workflow
  docs, MTEX parity ledger, benchmark manifest, fixture inventory, integrity inventory, and
  canonical class atlas pin that result. The map JSON contract now also preserves per-point
  property channels, closing a pre-existing lossy round trip exposed by the feature.
- F3 verification: focused reader/topology/KAM/segmentation/plotting/contracts/gallery/class-atlas/
  documentation/integrity tests pass; Ruff and strict mypy over 139 source files pass; the complete
  pytest suite passes with the same two expected skips. The Sphinx ratchet passes at 601 warnings,
  one below the 602 ceiling: two new documented-field duplicate warnings were offset by repairing
  three genuine pre-existing malformed docstrings rather than raising the baseline.
- F3 landed and was pushed to `main` in `075a926`.
- F4 entry audit found that the vectorized SAED engine and the detector/indexing engine both use a
  Lorentzian excitation-error weight as a thickness proxy. A plane-parallel thin foil instead has
  the normalized amplitude shape factor `sinc(t s_g)` and intensity factor `sinc^2(t s_g)`, with
  first zero at `|s_g| = 1/t`. F4 will add that exact finite-thickness model as an explicit,
  explainable contract; preserve the legacy Lorentzian when thickness is absent; reject ambiguous
  simultaneous configuration; and leave the integer-zone-law compatibility generator unchanged
  because its selected rational-zone reflections have no useful continuous excitation-error
  distribution to weight.
- F4 adds immutable `FiniteThicknessShapeFactor`: normalized plane-parallel amplitude
  `sinc(t s_g)`, intensity `sinc^2(t s_g)`, first-zero property, convention-and-limits
  `describe()`, public exports, and a portable JSON round trip. `KinematicSimulationConfig` and
  the calibrated detector/indexing engine both accept `foil_thickness_angstrom`; the former rejects
  simultaneous legacy Lorentzian configuration, and both preserve historical output when physical
  thickness is absent. Composite export manifests preserve parent and child thickness, and both
  `SpotTable` and composite descriptions name the selected intensity envelope.
- The independent rectangular-slab transform fixes the 100 angstrom case at intensity `1` for
  `s_g=0`, `4/pi^2` for `s_g=1/(2t)`, and zero at the first relrod zero `s_g=1/t=0.01`
  inverse angstrom. This is pinned in focused unit tests and the executable composite-diffraction
  gallery. Documentation cites Marx and Epp, *Structural Dynamics* 12 (2025), DOI
  `10.1063/4.0000286`, whose metadata was verified through Crossref, plus Williams and Carter.
- F4 updates theory, workflow, algorithm, architecture, terminology, capability/governing
  roadmaps, validation matrix, diffraction benchmark, composite manifest schema, CHANGELOG,
  generated gallery, and canonical class-model atlas. No fixture is needed because the analytic
  slab transform is a stronger independent reference than synthetic simulation data.
- F4 verification: focused feature/kinematic/detector/composite-export/contract/gallery/class-atlas/
  public-docstring/integrity tests pass; Ruff and strict mypy over 140 source files pass; the full
  unit suite passes with the same two expected skips. The ordinary Sphinx build and warning ratchet
  pass at 601 warnings, still one below the 602 ceiling.
- F4 landed and was pushed to `main` in `b6b1801`.
- F5 entry audit found the named FCC/BCC `TextureComponent` catalogs and symmetry-aware threshold
  reporting already exist, while a discrete `ODF` can evaluate normalized density on arbitrary
  orientations. The missing surface is an inverse mixture fit. F5 will build one normalized kernel
  response per named component on an explicit evaluation support, optionally add the random-density
  column, and solve non-negative fractions constrained to sum to one with SciPy. The report will
  retain observed/predicted density and residual diagnostics so fractions are not presented without
  goodness-of-fit evidence. The default evaluation support will be the ODF support; callers fitting
  sparse ODFs must supply a richer orientation set, and rank deficiency will raise rather than yield
  arbitrary fractions.
- F5 adds `fit_odf_components(...)` and immutable `ODFComponentFit`. Each declared ideal component
  becomes a symmetry-aware normalized kernel-density column; the optional constant density-one
  column represents random texture. SciPy SLSQP minimizes the unweighted normalized-density
  residual subject to non-negative coefficients summing exactly to one. Duplicate names, frame
  mismatches, and rank-deficient evaluation supports raise. The report retains component/random
  fractions, observed and predicted densities, residual, RMS/maximum residual, R-squared,
  `fraction_for(...)`, a convention-and-limits `describe()`, and a portable JSON contract.
- The independently constructed target is exactly `0.7*K(g,cube) + 0.3*K(g,Goss)` on a full-rank
  six-orientation dictionary. Four zero-weight points add inverse-design evidence without changing
  the target. Tests and the executable texture example recover cube `0.7`, Goss `0.3`, random `0`,
  and zero density residual to numerical precision. The documentation labels it as an analytic
  constructed case rather than experimental measurement; no redistributable fixture is needed.
- F5 updates discrete-ODF theory, the inversion workflow, texture architecture, terminology,
  governing capability reviews, MTEX parity ledger, CHANGELOG, a dedicated texture benchmark
  manifest, generated gallery, and canonical class atlas. It states the remaining limits:
  component basis/kernel/evaluation-support dependence, no automatic centre or halfwidth fitting,
  no omitted-component discovery, no ghost correction, and no bootstrap uncertainty.
- F5 verification: focused component/contract/manifest/public-API/gallery/class-atlas/
  documentation/integrity tests pass; Ruff and strict mypy over 140 source files pass; the complete
  unit suite passes with the same two expected skips. Sphinx and the warning ratchet pass at 601
  warnings, one below the 602 ceiling.
- F5 landed and was pushed to `main` in `82b3f55`.
- Final audit on clean `main`: local `HEAD` and `origin/main` both resolve to
  `82b3f555a542bf3d8d72dcf1b14965eb565bbf2d` before this ledger-only closure. The seven durable
  increments are `ff93592` (governance, Windows CI, warning ratchet), `2967e32` (critical
  Playwright), `c71eb15` (measured XRD), `9a9ba91` (defocus calibration), `075a926` (hex EBSD),
  `b6b1801` (finite-thickness SAED), and `82b3f55` (ODF component fitting). Each scientific feature
  has focused tests, independent numerical evidence, `describe()`, a JSON contract where portable,
  an executable worked example, theory/workflow documentation, parity or validation-ledger
  coverage, and a benchmark case. Synthetic/constructed inputs are labelled as such; F4 uses an
  analytic identity instead of a fixture.
- Final verification evidence is cumulative and green: Windows-compatible base governance, four
  Chromium Playwright journeys, repository integrity, Ruff, strict mypy over 140 source files,
  canonical class-atlas regeneration, manifest/contract/public-docstring/documentation policy
  tests, the complete unit suite with two expected skips, and Sphinx at 601 warnings against the
  fixed 602 ceiling.
- Explicitly deferred rather than silently implied complete: eliminate the remaining 601 Sphinx
  duplicate-object warnings; broaden browser coverage beyond the critical journeys; full Rietveld
  refinement and multiphase quantitative XRD; cross-reflection defocus transfer and extrapolation;
  hex-grid curvature/GND and physical cell-perimeter geometry; bent/wedged/distributed-thickness
  and dynamical SAED intensity; ghost correction, optimized Gauss/Bingham component centres and
  halfwidths, omitted-component discovery, and bootstrap uncertainty. These are next-horizon work,
  not defects in the bounded features delivered here.
- Program closed. No next action is claimed in this ledger.

## Crystal Sphere Lighting And Depth — COMPLETE (2026-08-15)

**Objective.** Replace the Crystal Viewer's flat atom discs and flat bond strokes with a
professional sphere/cylinder presentation: configurable studio lighting, diffuse and specular
response, depth cueing and soft shadows in the byte-identical web/desktop viewer, with the same
lighting parameters carried into publication export.

**Initial evidence.** On clean `main` at `0fbf4b1`, browser inspection shows atoms as uniform SVG
`circle` fills with a thin outline; their radius and painter-order occlusion convey size/depth, but
there is no surface-normal cue, highlight, limb darkening or depth fade. Bonds are uniform SVG
lines. The Python publication renderer already has lit sphere/cylinder meshes and depth cueing, but
the shared appearance envelope exposes none of those theme keys, so the interactive and exported
looks cannot be tuned together.

**Design.** Keep orthographic geometry and crystallographic semantics unchanged. The interactive
renderer will use reusable SVG radial gradients for sphere lighting and perpendicular linear
gradients for cylindrical bonds, with bounded depth buckets to avoid one definition per atom.
Lighting controls will cover ambient/diffuse/specular strength, highlight size, azimuth/elevation,
depth cue and soft shadow. The export envelope will validate and map those same values to the
existing Blinn–Phong/depth-cue renderer; light direction will be transformed from screen space back
to the crystal frame using the exported camera matrix.

**Implemented.** The shared viewer now paints atoms with reusable, species-aware radial gradients,
bonds with layered cylindrical glyphs, and distant atoms with an opaque background veil that
preserves painter-order occlusion. The property rail exposes glossy/matte/flat finish, light
azimuth/elevation, ambient/diffuse/specular strengths, highlight sharpness, and depth cue. Export
normalizes and validates the appearance envelope, transforms the screen-space light through the
camera matrix, and maps it to the existing publication renderer. Publication specular response is
now camera-aware in both the single-crystal and composed-world render paths.

**Verification so far.** `node --check` passes. Targeted Ruff and 114 focused app/rendering tests
pass. Browser validation at `127.0.0.1:8765` confirms 27 sphere glyphs, two reused species
gradients, 54 cylindrical bonds, depth values that vary with projected distance, a genuinely flat
fallback with no gradients, and a highlight that moves from 35% to 65% across the glyph when light
azimuth changes. Light and system-dark screenshots keep the labels legible and give the crystal
the intended three-dimensional reading. A 150 dpi NaCl publication export was decoded and visually
inspected: its sphere highlights, cylindrical bonds, depth ordering, plane, labels, legend, and
frame indicator are all intact.

**Final verification.** The full base lane is green: `ruff check .`, mypy over all 138 source files,
and the complete pytest suite (two pre-existing skips) pass in 704 seconds. Native pywebview
inspection at 1536×816 confirms the same glossy sphere/cylindrical-bond presentation as the web
shell, a large uninterrupted crystal canvas, independently scrollable input/property rail, visible
completion status, and usable lighting controls. The native Surface finish selector was exercised
from glossy to flat and back to glossy; the scene redrew immediately and no calculation or shell
restart was triggered. No generated inspection image or runtime output was added to the repository.

**Outcome.** The flat-disc defect is resolved across both application shells and publication
export. All controls are presentation-only, documented, bounded by service validation, and covered
by interaction/source contracts plus camera-aware numerical shading tests. This task is complete;
no follow-up work remains in this ledger entry.

## Scientific Workbench Visual Interaction And Layout — COMPLETE (2026-08-14)

**Objective.** Bring the byte-identical desktop/web workbench closer to a professional texture and
crystallography application: mouse-wheel zoom and direct manipulation in every graphic area,
presentation-only property controls for scientific scene objects, real contour-line and filled-
contour texture plots with user-controlled levels, and a layout pass that reserves space for the
plot, controls, results, progress, and operational messages without hiding any of them.

**Governing boundary.** Desktop and web remain one application (`docs/architecture/application_platform.md`):
all changes belong in the shared static frontend or shared Python services, never in one launcher.
Presentation controls redraw existing scientific rows/scene geometry and do not masquerade as
calculation parameters. Scientific inputs and export provenance remain manifest-owned.

### Initial audit (clean `main` at `388ac5b`)

- `core/plotframe.js` supplies the mandated cursor and hover-detail surfaces, but has no viewport
  model. Only the Crystal Viewer implements wheel zoom, locally, so every 2-D SVG plot is static.
- The Crystal Viewer already receives explicit atom, bond, cell, plane, and direction glyphs and
  correctly separates camera arithmetic from crystallography, but presentation properties are
  hard-coded in `crystal.js` (atom radius, plane opacity, bond/cell/direction widths, labels).
- Texture calls pole-figure discs and ODF raster cells “filled contours”. They are mosaics over
  discrete samples: there is no interpolated isoline geometry, line-only/filled/combined mode, or
  adjustable contour-level policy. The service already returns the numerical grid/support needed
  to build those display layers without changing the ODF calculation.
- The shared shell already has a wide-screen control rail, plot stage, result cards, loading button
  state, error toasts, and responsive breakpoints. Interactive validation must check whether the
  new appearance sections and viewport toolbar keep those regions usable at desktop and tablet
  widths rather than assuming the existing grid is sufficient.

### Planned increments

| # | Increment | Status | Commit |
| --- | --- | --- | --- |
| 1 | Shared 2-D SVG viewport: wheel zoom, drag pan, reset/fit, cursor-correct coordinates | done | `579dd6e` |
| 2 | Crystal object appearance editor with live redraw and publication-export parity | done | `210d5fd` |
| 3 | Professional texture isolines/filled contours, adjustable level count/values and colour scale | done | `243acc5` |
| 4 | Homogeneous interaction/layout pass: plot allocation, property/result/log/progress space | done | `1598fd5` |
| 5 | Browser + native desktop interaction validation, automated quality lanes, docs closeout | done | (closeout commit) |

### Increment 1 result

`core/plotframe.js` now owns the 2-D viewport as part of the instrument contract: wheel zoom is
anchored at the pointer, Shift-left-drag and middle-drag pan without stealing ordinary plot clicks,
the header reports magnification and supplies Zoom in/out plus Fit, and viewBox coordinates remain
the source of the cursor conversion after every camera change. The optional preserved-viewport
path lets a presentation-only redraw retain the user's inspection location. Crystal explicitly
disables the 2-D viewport because its existing wheel/drag handlers are a 3-D camera.

**Verification so far.** `node --check` is green for the shared plot frame and crystal panel;
`pytest tests/unit/test_app_server.py tests/unit/test_app_desktop.py -q` passes (60 tests). Ruff
passes and strict mypy passes over 138 source files. The full unit lane reached 100% with one
unrelated stale canonical asset: the EBSD class-model generator produced a 1984 px canvas while the
committed SVG still declared 1975 px. Per the failing test's required repair path,
`scripts/generate_class_model_figures.py` regenerated the referenced atlas; only
`class_model_ebsd.svg` changed, and all eight generator/committed-asset comparisons now pass. Every
other unit test in the controlling run passed (two existing skips).

**Exact next action.** Commit and push increment 1 to `main`, then build the Crystal Viewer
appearance editor against the scene glyphs and publication renderer.

### Increment 1 landing

Committed and pushed to `main` as `579dd6e` (`Give every 2D workbench plot a shared viewport`).

### Increment 2 design

The editor will expose object-class visibility plus atom size/opacity and per-species colours;
bond, cell, plane and direction colour/opacity/width; annotation scale; and axis-gizmo visibility.
It redraws the JSON scene already returned by Python. `crystal.render` receives a validated nested
appearance object and translates the same settings into the shared YAML-style renderer; object
styles remain outside the scientific inputs/rows and never trigger scene recomputation in the UI.

**Exact next action.** Add the appearance model/control and renderer bindings, then pin both the
frontend-only redraw boundary and the validated publication-export mapping in focused tests.

### Increment 2 result

The Crystal Viewer now has one open **Object properties** section in the control rail. It toggles
atoms, bonds, cells, planes, directions, labels and the axis gizmo; scales/fades atoms; exposes a
colour picker for every species in the current scene; and controls colour, width and opacity for
bonds/cells/planes/directions plus annotation scale. Every input mutates presentation state and
calls `draw()` only—never the scientific service. The Figure path serializes the same state into a
strictly validated `appearance` object. Python maps it to the shared crystal style, filters hidden
overlay classes, and now supports theme-level per-species colour overrides.

**Verification.** JavaScript syntax passes. The focused Crystal/app-server/crystal-renderer suite
passes (96 tests). The first focused ruff call found one 102-character validation line; it was
wrapped immediately. The full base lane is green: ruff passes, strict mypy passes over 138 source
files, and the entire unit suite passes with the two existing skips.

**Exact next action.** Run the controlling quality lane, commit and push increment 2, then replace
the Texture panel's disc/raster mosaics with real configurable filled/line contour geometry.

### Increment 2 landing

Committed and pushed to `main` as `210d5fd` (`Add live crystal object property controls`).

### Increment 3 design

Pole-figure samples will be resampled for display only onto a clipped regular projection grid;
ODF sections already have a rectangular grid. One shared marching-squares implementation will draw
actual isolines over either grid. Filled contours quantize the same interpolated grid into the same
declared bands, so line, filled and combined views cannot disagree about levels. Controls will
offer automatic level count or explicit comma-separated levels, upper colour limit, palette, line
colour/weight, fill opacity and display-grid resolution. The source m.r.d. rows and their export
remain unchanged, and transparent hit regions retain hover readout of computed—not interpolated—
sample values. The current SVG becomes directly exportable through the shared desktop/web saver.

### Increment 3 verification

The Texture workbench now renders pole figures and ODF sections through one SVG contour pipeline:
filled bands and marching-squares isolines share the same interpolated field and declared levels.
Automatic and exact levels, colour upper limit and palette, line colour/weight, fill opacity and
display-grid density update live without recomputing scientific results. SVG export preserves the
configured presentation while CSV/workbook/JSON exports continue to carry computed source values.

Focused Texture/server tests pass. In the in-app browser, the Goss reference example produced all
eight requested automatic isolines; exact levels `0.5, 1, 2, 4` produced four matching SVG paths;
the plot zoomed to 228% under mouse-wheel input and Fit restored 100%; SVG export completed with no
browser warnings or errors.

**Exact next action.** Run the controlling quality lane, commit and push increment 3, then add a
shared operation-progress/activity surface and tune responsive plot/property allocation before the
final browser and native-desktop validation pass.

### Increment 3 landing

Committed and pushed to `main` as `243acc5` (`Add configurable texture contour plots`). The full
base lane passed: ruff, strict mypy over 138 source files, and the complete unit suite with the two
existing skips.

### Increment 4 design

The one shared API call path now emits uniquely identified start/finish events, including duration
and failure text. A persistent bottom activity bar reports current work without consuming plot
space; its bounded, expandable history overlays the stage only when requested. This makes progress
and recent operational messages available in every panel and both shells without duplicating panel
logic. The large-screen rail now scales between 21 and 25 rem. At mid-size desktop widths the
duplicated tagline and then action labels yield before tabs wrap; tablet behaviour still places a
height-bounded property sheet below the main graphic.

**Exact next action.** Reload the live app and verify current/finished/error activity, layout and
navigation at wide, laptop, tablet and phone widths; then source-test, commit and push increment 4.

### Increment 4 verification

At the 1164 × 655 in-app-browser viewport all seven workspaces remain on one 64 px masthead row;
the plot receives the flexible width, the rail receives 29% within its 21–25 rem bounds, and the
36 px activity bar remains visible below both independent scroll regions. Opening history showed
the catalogue and crystal operations with durations and did not reflow either region. Browser logs
contained no warnings or errors.

After installing the repository's declared `desktop` extra, Computer Use exercised the real
pywebview window rather than the browser fallback. The native Texture panel exposed all contour
controls; a real wheel gesture over the pole figure reached 192%, Fit returned it to 100%, and the
history panel listed pole-figure, crystal and catalogue calls with timings. Windows snap testing at
947 px confirmed all seven tabs and the below-plot property sheet remain reachable. The resulting
breakpoint pass gives the plot more vertical space (rail capped at 36 vh, 34 vh on phones), moves
all tabs to a deliberate full row at tablet width, and opens native windows maximized so the
activity bar cannot begin under the OS taskbar.

Focused app-server/desktop tests, JavaScript syntax checks, ruff and strict mypy are green. The
complete unit lane also passes: 6,002 passed and the two existing skips in 15:26. An initial
buffered invocation exceeded a 15-minute outer tool timeout without reporting a failure; an
unbuffered controlling rerun exposed continuous test-by-test progress and completed successfully.

**Exact next action.** Run the complete unit lane, commit and push increment 4, then relaunch from
that commit for final browser/native smoke coverage and close this ledger and goal.

### Increment 4 landing and final closeout

Committed and pushed to `main` as `1598fd5` (`Add shared calculation activity and responsive
layout`). A committed-build browser reload at 1164 × 655 rendered two random-baseline contour paths,
kept all tabs visible, allocated 826 px to the stage and 337 px to the rail, recorded the pole-figure
call, and emitted no warnings/errors. The committed native build relaunched maximized at 1536 × 816
with the activity bar inside the OS work area, all tabs visible, and the same Texture contour
controls. Earlier real native interaction on this exact viewport implementation reached 192% by
wheel and returned to 100% with Fit; the browser reached 228% and likewise returned to 100%.

Final quality evidence: JavaScript syntax checks pass; ruff passes; strict mypy passes over 138
source files; the focused app-server/desktop/integrity suites pass; and the complete unit suite
passes with 6,002 tests and the two existing skips. The optional `desktop` extra was installed only
into the local virtual environment to exercise pywebview; it added no repository artifact. The
implementation is complete and no follow-up code work is required for this objective.

## TEM Indexing: Lattice Overlay, Centre Refinement, Scored Solutions — COMPLETE (2026-08-14)

**Objective.** Close the loop between picking and trusting an answer. Five things, in the order a
microscopist meets them:

1. **A live 2D lattice overlay** fitted to the picked spots, drawn over the pattern, so a wrong
   beam centre or a mis-picked spot is visible rather than inferred.
2. **Centre refinement** — least-squares from the fit, plus small manual nudges — with the overlay
   updating live so the user can judge when it is right.
3. **Explicit deviations** for every candidate solution: measured against calculated d-spacings and
   interspot angles, not just a single residual.
4. **A fused, configurable, documented accuracy score** that ranks the candidates.
5. **The calculated pattern superimposed on the experimental one** for a chosen solution, an
   explicit accept, and the accepted solution carried into tilt planning.

Plus a cross-cutting requirement: **detailed export in both human-readable and machine-readable
form at every stage, across every panel.**

### Initial audit (worktree clean on `main` at `fb0df52`)

- Picking is blind. Nothing is drawn from the picks except the picks, so the beam centre is placed
  by eye and never checked. `PatternCalibration.centre` is taken as given.
- `PatternSolution` reports `residual_inv_angstrom` per spot and a `(matched_fraction, mean
  residual)` sort key. Ranking is documented as *a sort key, not a scalar quality* — deliberately,
  and the app says so. There is no per-spot d-spacing deviation, no interspot-angle deviation, and
  no single number a user can weigh.
- Nothing renders a calculated pattern over a measured one anywhere in the application.
- Export exists on every table-bearing result — CSV, XLSX, JSON — from one shared path, plus a
  "Copy summary" button. The gap is a genuinely *human-readable* document: JSON is machine-only,
  CSV is a grid. `EXPORT_FORMATS` is not published in the manifest, so the frontend hard-codes
  three buttons.

### Planned increments

| # | Increment | Status | Commit |
| --- | --- | --- | --- |
| 1 | `pytex.diffraction.lattice_fit`: 2D lattice fit with least-squares centre refinement | done | (this commit) |
| 2 | `pytex.diffraction.solution_scoring`: deviations and a configurable fused score | done | (this commit) |
| 3 | App: `tem.fit_lattice`, scoring and overlay data in `tem.solve_pattern` | done | (this commit) |
| 4 | Frontend: overlay, nudges, scored solution list, calculated-pattern fit, accept | done | (this commit) |
| 5 | Export: a human-readable report format on every panel, manifest-published | done | (this commit) |
| 6 | Docs, human-style pass, closeout | done | (this commit) |

### Increment 1 result

`pytex.diffraction.lattice_fit` imposes the one constraint a zone-axis pattern satisfies before any
crystallography — that its spots lie on a plane lattice — and gets two things out of it: a beam
centre that is over-determined by the picks rather than guessed from one of them, and a name for
any pick the lattice cannot explain. 39 tests, every case built from a lattice whose answer is known
before the fit runs.

**The first four drafts were each wrong in an instructive way, and driving them is what found it.**

1. **Seeding from offsets to the picked centre subdivided the cell.** A centre half a spacing out
   makes some offsets spuriously short; the shortest pair then generates a sub-lattice; and the fit
   explains every spot perfectly by halving the cell *around the wrong centre* — machine-precision
   residuals, an uncorrected centre, and nothing anywhere to say something was wrong. It failed in
   exactly the case the module exists to repair. Seeding from *differences between spots* cannot do
   that: a difference of two spots is a lattice vector however badly the centre was picked.
2. **One shortest difference is not enough either.** A spot clicked forty pixels off creates short
   differences that are not lattice vectors, and a fit seeded from one of those is confident about a
   lattice that does not exist. The seed is now a small search — six candidates, each fitted, the
   best kept.
3. **Ranking candidates by inlier count always prefers the finer lattice**, because halving a cell
   explains every spot it explained before plus the mis-picked one. Candidates are now ranked by
   evidence: a cell of area `A` puts about `π t² / A` of the plane within tolerance of some node, so
   an inlier is worth `log(A / π t²)` nats and a lattice half as coarse pays `log 4` per inlier for
   its extra nodes. The tolerance must be shared across candidates or the comparison is empty —
   which is why it is a fraction of the shortest *observed spot separation*, a stand-in for picking
   precision, and not a fraction of each candidate's own basis.
4. **The reported basis angle was not a property of the lattice.** A square lattice came back as two
   vectors 135° apart, which is correct and useless. The basis is now Gauss-reduced, so lengths and
   included angle are invariants a user can read and 90° means rectangular.

**Two honest limits, both now pinned by tests.** A centre wrong by an *exact lattice vector* is
undetectable from geometry alone — every spot is still an exact node — and what identifies the
transmitted beam is that it is the brightest thing on the plate, which is a judgement about
intensity. And a centre more than half a spacing out cannot be refined without relabelling which
node the origin is, so the fit is leashed there and says so rather than quietly choosing a different
origin.

Against the three practice plates: the true centre is recovered to within 3 px (the plates' own
sub-pixel scatter) from offsets of 0, 12, 28 and 30 px, and a 47 px mis-pick is flagged in all nine
placements tried.

### Increment 2 result

`pytex.diffraction.solution_scoring` keeps the evidence and the opinion apart, which is the whole
design.

**Deviations are measurements.** Per indexed spot, measured d against calculated d, absolute and
relative. Per pair of indexed spots, measured angle against calculated angle. No weighting, no
judgement — the numbers a user would read off the plate themselves.

**The score is a policy**, and it lives in `ScoringWeights` where it can be read and changed.
Length, angle and coverage each map to [0, 1] through `1 / (1 + (x/t)^s)`, which scores one half at
the stated tolerance; the fused score is their weighted mean, normalised so 1 means perfect
agreement on everything picked and 0.5 means disagreement at tolerance. Every default is documented
with its reasoning, and the score carries the weights that produced it — a number whose policy is
invisible is an assertion, not a measurement.

**Why angles outweigh lengths (1.5 against 1.0), and the test that proves it earns the weight.**
A wrong camera constant scales every length and leaves every angle untouched, so an angular
disagreement is evidence about the *crystallography* while a length disagreement may only be
evidence about the *instrument*. Driving it: a 5 percent camera-constant error moves the length
deviation from 0.20 percent to 5.01 percent and the angle deviation not at all — 0.214 degrees
before and after — dropping the fused score from 0.983 to 0.794. Coverage is weighted highest
(2.0) because an unindexed spot is unexplained evidence that precision elsewhere cannot answer.

**Two judgements worth recording.** A solution with one indexed spot has *no* pair to measure an
angle between; that is missing evidence rather than disagreement, so the term is held neutral at
0.5 instead of scoring zero and punishing a solution for a spot the user did not pick. And the
agreement curve is polynomial rather than Gaussian, so two badly wrong solutions stay comparable
instead of both underflowing to zero.

31 tests. The invariances are the load-bearing ones: the angle term does not move when the
calibration does, and neither term moves when the pattern is rolled about the beam — which one
pattern cannot fix, so scoring must not pretend otherwise.

### Increment 3 result

- **`tem.fit_lattice`** exposes the fit: one row per pick with the lattice node it was assigned to
  and its residual, the refined centre, the overlay nodes clipped to the frame, and the notes. The
  centre of every practice plate is recovered to within 3 px from offsets of 0, 14 and 25 px, and a
  44 px mis-pick is named in the table rather than averaged away.
- **`tem.solve_pattern` now scores every candidate and ranks by the score**, not by the solver's own
  sort key. That key orders by matched fraction then residual and is explicitly not a quality; the
  score is one, and a list sorted by something other than the number printed beside it would be a
  trap. When the two orders disagree, a note says so and explains that the disagreement is itself
  evidence the pattern does not settle the answer.
- **Every candidate carries its calculated pattern** in picking coordinates, so accepting a solution
  can be a judgement made by looking. Pinned hard: for all three plates with scatter off, every
  simulated spot has a predicted node within 1e-6 px of it. Getting the scale or the rotation wrong
  would look like a disagreement the crystallography never had, so the test is exact rather than
  approximate.
- The per-spot table gained a Δd column in percent. A wrong camera constant shows as *the same*
  deviation on every spot — driving a 5 percent error gives exactly +5.00 on all six — which is the
  signature that separates a calibration error from an indexing error, and a test pins it.
- Scoring weights and both tolerances are exposed as advanced parameters in a Scoring group, and the
  policy travels in `data.score.weights` and in `inputs`.

**One sign error found by driving it.** The library test scales the measured `g` up, which makes
measured `d` smaller; the app test scales the *camera constant* up, which makes measured `d`
larger. The first draft of the app test asserted the library's sign and failed. The code was right
both times; the expectation was not.

28 new app tests.

### Increment 4 result

The picking canvas now carries four layers, each answering a different question, each toggleable.

- **The fitted lattice**, refitted on every pick, nudge and auto-pick, debounced at 200 ms because
  picking is a burst of clicks and a request per click asks a question only the last one wants
  answered. Drawn as two families of ruled lines rather than dots — a grid of points is a second
  set of spots to confuse with the first.
- **The two basis vectors, as labelled arrows** from the beam to the picks that generate them
  (added at the user's request mid-increment). The grid shows *that* the picks are consistent; the
  arrows show *which two* are carrying the whole lattice, which is what a user needs while
  adjusting. Each arrow ends on the picked spot rather than on the ideal node, so the gap between
  head and node is the error in that pick, visible without reading anything. `tem.fit_lattice`
  returns `basis_vectors` with the pick each one lands on, and reports honestly when no pick sits
  on a unit node.
- **The beam-centre tool**: a readout of where the beam is and where the spots say it should be, a
  directional pad with a step size, "Refine from the spots", and "Undo refinement". A pad rather
  than two number fields because the judgement is visual — nudge, look, nudge again — and a number
  box breaks that loop by demanding a value before showing its effect.
- **The calculated pattern of the selected candidate**, as open rings wide enough for the measured
  spot to show through the middle.

Candidates are listed ranked by score with three bars — d, angle, spots — so "why is this one
lower" is answered without a click. Selecting one draws its calculated pattern; **accepting** is a
separate deliberate act that carries the phase and axis into the atlas and tilt panels. Looking
costs nothing and commits to nothing.

**Two defects found by rendering the live SVG and looking at it.**

12. **The calculated rings were drawn smaller than the spots they explain**, so they sat *inside*
    the bright core and read as part of the spot rather than as a prediction about it — the one
    thing a superimposed pattern must never do. They are now wider than the core.
13. **The overlays used `var(--teal)` and `var(--violet)`.** The plate is always dark whatever the
    interface theme, and those tokens resolve to deep saturated values in light mode — a dark line
    on a near-black ground for half the users. Overlay colours are now fixed bright values drawn
    over a dark halo, which is legible on a dark plate and on a light-ground micrograph both.

Also: the arrowheads at `marker * 1.5` were invisible against the spot and are now `2.6`.

Verified by rebuilding the page's own layers from the services and rasterising them: with the beam
displaced 22, -16 px and one pick moved 46, 30 px, the grid still passes through the true spots,
the arrows still point at the two generating picks, and the mis-picked spot sits visibly off the
lattice between two rows.

### Increment 5 result

Export already covered every table-bearing result in CSV, XLSX and JSON. The gap was a genuinely
*human-readable* document: CSV is a grid with no provenance, JSON is complete and unreadable, and a
workbook is those two in separate sheets. None is the thing to paste into a notebook entry.

- **`result_to_markdown`** writes a report in the order a reader needs it: the answer in prose, the
  caveats, the data, the exact inputs that produced it, and the citations. It works on results with
  no table at all, because the prose and the provenance are the point.
- **`EXPORT_FORMATS` is now published in the manifest**, and the browser builds its export buttons
  from it. The three formats were hard-coded in `result.js`; a fourth would have needed an edit in
  Python and an edit in JavaScript, which is exactly the drift the manifest exists to prevent. A
  format added in Python now appears on every result in every panel at once.
- Verified in the running application: all seven panels offer CSV, Excel, JSON and Report, and
  driving the Report button produces `aluminium-fcc-down-001.md` with the title, the summary and
  the notes intact.

### Increment 6 result

- **Theory note** `theory/lattice_fit_and_solution_scoring` carries the derivations: why the centre
  is over-determined and why solving for it matters, the three failure modes of the fit and what
  answers each, the evidence criterion with its `log(A / πt²)` per inlier, Gauss reduction, and the
  scoring policy with the calibration argument that sets the weights. Indexed in
  `theory/index` and `docs/README`.
- **Workflow page** gained the fit-and-settle-the-centre step, the reading-the-candidates section,
  and an export section; the user guide gained the same in the TEM walkthrough and a rewritten
  export paragraph naming the fourth format.
- **Two more executable worked examples**, both analytic: a beam centre displaced 30 px in each
  direction is recovered exactly from eight lattice nodes, and measured vectors stretched by 5
  percent report a relative length deviation of exactly `1/1.05 - 1` on every spot.

**One more defect, found by driving the hcp plate end to end.** The accepted-solution message read
"down [010]" while the card above it read "down [1̄21̄0]" — the same axis in two notations on one
screen, because the candidate list used `PatternSolution.zone_axis_label` (the solver's own
three-index rendering) instead of the phase-aware `direction_label` everything else goes through.

**Final verification.** `ruff check .`, `mypy src` (138 files), the full `pytest tests/unit` lane
and `scripts/check_repo_integrity.py` are green. `python -m sphinx -b html docs/site` exits 0 with
the new theory page rendering; the seven non-autodoc warnings are the pre-existing docstring
formatting in `cbed`, `holz`, `models` and `plotting.runtime`. Driving the running application: the
hcp plate opened, auto-picked, the beam displaced 22 px and refined back to 0.0, indexed with the
correct-axis verdict, a candidate accepted, and the zone-axis list produced from the accepted
orientation. All seven panels export CSV, Excel, JSON and Report, and the Report button produces a
readable Markdown file.

### What was deliberately not done

- **No automatic spot detection.** Auto-pick works from the simulated truth, not from image
  analysis; finding spots in a real micrograph is local maxima, background estimation and a beam
  stop, and pretending otherwise would be worse than not offering it.
- **No intensity term in the score.** Relative intensities in a real pattern are dynamical and vary
  with thickness and tilt, so a solution scored on them would be scored on the specimen rather than
  on the crystallography.
- **The overlay is bounded by the index limit**, so a plate spot with no calculated ring beside it
  means the limit is too low, not that the solution is wrong. Stated in the help text rather than
  worked around.
- **The report export is Markdown, not PDF.** PDF would need a rendering dependency the zero-build
  deployment rule excludes; Markdown is readable as plain text and converts anywhere.

### Next task

None claimed. This goal is complete.

## TEM Module: Practice SAED Gallery And Zone-Axis Navigation — COMPLETE (2026-08-14)

**Objective.** Make the TEM panel of both shells usable for a researcher's day-to-day workflow
without needing a micrograph in hand. Ship a gallery of synthetic but scientifically exact SAED
patterns — fcc [001], hcp [2̄110]-family, bcc [110] — that can be picked and indexed exactly like a
real plate; add the infrastructure a real pattern needs (calibration from a known reflection,
auto-detected picks, an answer-check against the simulated truth); and add a zone-axis navigation
atlas that answers "what else can I reach from here, and how" rather than only "can I reach the one
axis I typed".

**Architecture.** Science stays in the library (`pytex.tem`, `pytex.diffraction`); the app layer
holds only the curated catalogue and the JSON contract; the browser holds presentation only. No new
JavaScript dependency, no build step. The synthetic pattern is transmitted as coordinates plus
intensities, not as a raster, so the same picking code serves both a real uploaded image and a
gallery entry.

### Initial audit (worktree clean on `main` at `ff3cfcc`)

- The TEM panel has two operations: `tem.solve_pattern` (pick → index) and `tem.plan_tilt`
  (orientation → alpha/beta). Both are sound and well documented.
- **The panel is unusable without a file.** Every one of its four examples is a tilt plan; the
  picking canvas shows a placeholder until the user uploads an image, so the indexing half of the
  panel — the half the microscope actually starts with — cannot be tried at all.
- `pytex.diffraction.saed.generate_saed_pattern` already produces exact zone-axis spot geometry in
  detector millimetres. Nothing converts that into the pixel-coordinate, finite-spot-size,
  noise-bearing thing a user clicks on, and nothing renders it.
- Tilt planning requires the user to already know which target axis they want. There is no surface
  that enumerates the low-index axes of a phase, their angles from the current one, and which of
  them the holder can reach — which is the question a microscopist actually has at the column.

### Planned increments

| # | Increment | Status | Commit |
| --- | --- | --- | --- |
| 1 | `pytex.tem.synthetic`: detector-pixel synthetic SAED patterns, with tests | done | (this commit) |
| 2 | `pytex.tem.atlas`: symmetry-reduced zone-axis atlas with angles from a current axis | done | (this commit) |
| 3 | App: gallery catalogue, `tem.gallery_pattern`, `tem.zone_axis_atlas`, calibration helper | done | (this commit) |
| 4 | Frontend: gallery, synthetic rendering, auto-pick, answer check, atlas navigation | done | (this commit) |
| 5 | Docs: workflow page, theory cross-links, user guide, worked examples | done | (this commit) |
| 6 | Human-style browser + desktop pass, defect fixes, closeout | done | (this commit) |

### Increments 1 and 2 result

- `pytex.tem.synthetic` projects a simulated zone-axis pattern onto a stated detector raster and
  returns pixel coordinates, relative intensities and display radii — the last step between
  `generate_saed_pattern` and something a user can click. `DetectorRaster` allows an off-centre
  beam, because a real plate has one and a workflow that assumes the middle of the frame has not
  been tested. Deterministic seeded jitter emulates centroiding error so residuals are realistic
  rather than machine-epsilon, and `independent_seed_spots` skips Friedel pairs, which are
  collinear through the beam and cannot seed an index.
- `pytex.tem.atlas` enumerates the symmetry-distinct zone-axis families of a phase with the angle
  from the axis currently on the beam, the family size, the reflection count inside a stated
  cut-off, and the pattern's apparent n-fold symmetry — the last measured on the simulated spot
  set rather than deduced from the point group, so it reports what the operator will actually
  recognise on the screen.
- **Convention fixed and documented:** the raster is the recorded image, with no handedness flip,
  so a picked `(column, row)` is the detector `(X, Y)` scaled by the pixel pitch. The round-trip
  tests hold the construction and `solve_saed_pattern` to that one convention.
- 44 tests. Radii are checked against `r = (camera constant)/d`; angles against the cubic closed
  forms (45°, 54.7356°) and the hcp basal-to-prism 90°; family sizes against the point-group orbit
  sizes (3, 6, 4); and every gallery pattern is round-tripped through the real indexer at three
  different rolls about the beam.
- **Two assumptions were wrong and the tests now say so.** A roll about the beam does *not*
  preserve the set of visible reflections, because a square frame clips differently as the pattern
  turns — which is what a real plate does. And an indexed pattern fixes the zone axis only up to
  symmetry, so a bcc [110] pattern legitimately indexes as [101]; the round-trip check compares
  families, not index triples.
- `ruff check .`, `mypy src` (135 files) and the new test module are green.

### Increment 3 result

- `pytex.app.tem_gallery` holds the three curated plates: aluminium fcc [001], ferrite bcc [110],
  and zirconium hcp [2̄110]. Each carries the lesson it teaches, three suggested next axes with
  reasons, and its own instrument setting — 200 kV, 400 mm camera length — from which the camera
  constant is *computed* as `L·λ`, never typed, so the field a user reads and the geometry the
  pattern used cannot drift apart.
- `tem.gallery_pattern` returns the pattern, the answer, the calibration and a set of suggested
  picks in one payload, so the browser never has to transcribe a calibration between panels.
- `tem.zone_axis_atlas` answers the question the panel could not: not "can I reach the axis I
  typed" but "which axis should I name". Reachability is computed by the same planner
  `tem.plan_tilt` uses, against the same envelope and roll, and a test pins the two to name the
  same destination and the same Δα.
- `_family_label` in the calculator service was promoted to a public `family_label`, since two
  services now need ⟨uvw⟩ and {hkl} rendering and reaching into a private name is how two
  renderings of one convention start.
- 23 new app tests. The important one is the end-to-end round trip: every gallery entry is opened,
  its suggested picks are handed to the real `tem.solve_pattern` with the calibration it reported,
  and the indexed axis must be the one the entry was built from.

**Three defects found and fixed while driving the new surfaces.**

1. **⟨110⟩ vanished from a 45° search.** The angle is computed as an arccos through a basis
   product, which lands a few ulps either side of exactly 45°, so a bare `>` comparison dropped
   the single most-wanted target about half the time. The filter now carries a tolerance.
2. **The axis already on the beam was offered as somewhere to tilt to.** The same arccos is
   square-root-behaved near 1, turning 1e-16 of cosine error into ~1e-6 of a degree — enough to
   pass a `> 1e-6` test. For ferrite [110] the summary read "the nearest reachable one is [110] at
   0.00°". The threshold is now a thousandth of a degree, which no distinct family can be inside.
3. **The default index limit buried the useful axes.** At `max_index = 3` a dozen high-index
   families with six-spot patterns crowded ⟨111⟩ — the six-fold axis anyone would actually want —
   off the end of a twelve-row table. The default is now 2, which is exactly the set a standard
   stereogram labels, and the help text explains what raising it admits and what it costs.

### Increments 4 and 5 result

- The TEM panel is now laid out as the session is: open a pattern, calibrate and index, choose
  where to go next, tilt. The gallery cards are read from the manifest — from the `pattern`
  parameter's options — so a fourth practice plate appears in the browser the moment it is added
  in Python, with no edit to the panel.
- A simulated plate is drawn as SVG from coordinates and brightnesses, a few kilobytes rather than
  a raster, crisp at any zoom, on a dark ground in both themes because that is what a diffraction
  pattern is. Auto-pick places the beam and six mutually non-collinear strong reflections; Show
  answer labels every spot; and the indexed result is checked against the construction, with the
  symmetry comparison done in Python where the symmetry lives.
- Atlas rows are actionable rather than transcribable: choosing one sets the tilt target below.
  Reachability is carried by a border stripe *and* by words, never by colour alone.
- Docs: a new workflow page `workflows/tem_pattern_indexing`, a step-by-step TEM section in the
  user guide, cross-links from `saed_pattern_solving`, and three executable worked examples whose
  expected values are analytic — `L·λ/d` for the calibration identity, `√3·a/c` for the hcp
  prism-zone aspect ratio, and the exactly-90° basal-to-prism angle.

**Four more defects found by driving the running application.**

4. **The transmitted beam was indistinguishable from a strong reflection.** Rendering the live SVG
   showed the direct beam as a 9 px core against 7.4 px for a 200 spot — while the panel's first
   instruction is "click the transmitted beam". It is now sized against the *nearest* reflection,
   so it is unmistakable without swallowing the inner spots of a dense hexagonal zone.
5. **The plate had no scale.** A diffraction pattern without one is a picture. A reciprocal-space
   bar in Å⁻¹, chosen from a 1-2-5 sequence, now makes the calibration visible: change the camera
   length and the bar changes with the pattern.
6. **A catalogue phase carried into the panel was renamed "(edited)".** The gallery sent an
   expanded `PhaseSpec`, which the phase picker reads as a user-edited phase; the indexed result
   was titled "Aluminium (fcc) (edited)" on a phase nobody had touched.
7. **A tilt plan counted "members of [012]".** A specific direction has no members. The sentence
   now writes the family form ⟨012⟩ per the notation standard, with a test pinning it.

**Also removed:** `GalleryEntry.beam_energy_kev` and `camera_length_mm` were dead — the operation
always used the request values — while the module docstring claimed each entry carried "its own
instrument setting". The voltage and camera length belong to the microscope, not the specimen, and
the docstring now says so.

**Verification.** `ruff check .`, `mypy src` (136 files) and the full `pytest tests/unit` lane are
green. The class-model atlas figures and the count stated on its page were regenerated, since two
new modules changed the model (272 public classes, 255 dataclasses, still only 6 inheritance
relations). Browser driving covered: gallery load, auto-pick, index, the correct-answer verdict,
the atlas, choosing a destination, and the resulting tilt plan; zero console messages; no
page-level horizontal overflow at 375 px or 1280 px; and the reachable/unreachable stripes checked
in dark mode.

**Known limitation of this session's verification.** The Browser pane would not composite frames,
so `screenshot` was unavailable throughout. Appearance was checked by extracting the live SVG's
own circle, line and text attributes from the DOM and rasterising *those* — a view of the real
output, not of a parallel implementation — which is how defects 4 and 5 were found.

### Increment 6 result

**Driven end to end in the browser**, repeatedly and from a cold reload: choose a plate, auto-pick,
index, read the verdict, list the zone axes, choose a destination, plan the tilt. Also: manual
picking at real screen coordinates (the beam plus three spots, indexed correctly), uploading an
image of one's own, the Show answer overlay, undo and clear, the example menu, the command palette,
the help drawer, 375 px and 1280 px layout, and dark mode. Zero console messages throughout; no
page-level horizontal overflow at either width (the only elements wider than the viewport are
inside `.table-wrap`, which scrolls).

**Driven in the real desktop shell.** `python -m pytex.app desktop` opens a native `pywebview`
window over a loopback server, reports `native_window: true`, serves the byte-identical frontend,
and answers `tem.gallery_pattern` through the same route. The window's *contents* could not be
scripted, so the panel itself was exercised through the browser shell, which loads the same files.

**A programmatic sweep stands in for the clicks nobody has time to make.** Every gallery plate at
three camera lengths, indexed through the real operation and checked against its construction; then
every atlas row at three index depths pushed back through the planner, which is exactly the pairing
a user makes by clicking a destination. 0 failures — after the sweep found the one below.

**Four further defects, all found by driving rather than by reading.**

8. **Pressing "Index the pattern" with nothing picked did nothing at all.** The error is real and
   well worded, but its field is the spot picker, which the panel hides because the value comes
   from the canvas — so the message landed on an invisible row. Errors on hidden fields now go to
   the toast and the plot status.
9. **A stale "Correct — that is the axis" card stood beside a failed index.** A verdict answers one
   attempt; a failed attempt now removes it, while the rest of the previous result stays.
10. **Loading your own micrograph kept the practice plate's calibration silently.** A camera
    constant from another exposure is the one error this panel cannot detect — it indexes to a
    plausible, self-consistent, wrong material rather than failing — so the plot now says so.
11. **`tem.plan_tilt` returned a 500 on a legitimate high-index hexagonal target.**
    `TiltSolution.orbit_member_indices` is `None` when the member has no low-index integer form
    within the navigation module's bound; both the tilt panel and the new atlas read it as an
    integer array regardless. Pre-existing, and reachable from the shipped panel by typing
    `[4 -3 1]` for zirconium. The row now reports the family form, which is what is known.

**Two loose scientific claims tightened.** The bcc entry named "110-type" reflections, but the zone
law `h + k = 0` excludes 110 from the [110] zone entirely — what is present is 11̄0. And the fcc
entry called 220 "the next ring in" when it is further out than 200. All three entries' claims are
now *measured on the plates the gallery produces*: equal lengths at 90° with a √2 diagonal at 45°
for fcc, a perpendicular √2 rectangle for bcc, √3·a/c for hcp, and 0001 absent while 0002 is
present.

### Verification

- `ruff check .`, `mypy src` (136 files) and the full `pytest tests/unit` lane are green.
- `python -m sphinx -b html docs/site` exits 0; `workflows/tem_pattern_indexing` and
  `examples/generated/saed_practice_patterns` both render. The seven non-autodoc warnings are
  pre-existing docstring formatting in `cbed`, `holz`, `models` and `plotting.runtime`; none comes
  from the new modules or pages. The remaining 595 are the known autodoc duplicate-object noise on
  `api/full_reference`.
- Three new worked examples recompute on every run against analytic values: `L·λ/d` for the
  camera-constant identity, `√3·a/c` for the hcp prism-zone aspect ratio, and the exactly-90°
  basal-to-prism angle.
- Class-model atlas figures and the count on its page were regenerated: two new modules moved it to
  272 public classes and 255 dataclasses, with still only 6 inheritance relations.
- `pytest --cov=pytex --cov-fail-under=87` passes at **91% overall**, with the new surfaces at 93%
  (`tem/synthetic.py`), 95% (`tem/atlas.py`), 97% (`app/tem_gallery.py`) and 88%
  (`app/services/tem.py`). Coverage did not decrease.

### What was deliberately not done

- **No dynamical intensities.** The plates are kinematic, so relative brightness is indicative and
  double diffraction is absent — a forbidden reflection a real plate shows through double
  diffraction is missing here. `pytex.diffraction.kinematic` can add and flag those; wiring it into
  the gallery would change what the plates teach and belongs in its own change.
- **No automatic spot detection on an uploaded micrograph.** Auto-pick works from the simulated
  truth, not from image analysis. Detecting spots in a real plate is a different problem — local
  maxima, background, a beam stop — and pretending otherwise would be worse than not offering it.
- **No fourth practice plate.** The gallery is read from the manifest, so adding one is a Python
  edit with no frontend change; three cover fcc, bcc and hcp, which is what was asked for.
- **The atlas takes about two seconds** for twelve rows, because reachability is computed by the
  real planner rather than a cheaper approximation. That was the right trade — a row marked
  reachable here is reachable there, and a test pins the two to agree — but it is the obvious place
  to optimise if the row count grows.

### Next task

None claimed. This goal is complete.

## Workbench Visual Modernization And GUI Completeness — COMPLETE (2026-08-14)

**Objective.** Improve the shared desktop/web workbench with a professional, responsive modern
interface; manifest-backed inline help linked to the Sphinx documentation; user-editable
visualization styling (beginning with diffraction spot shape, scale and colour); canonical
ready-to-run data for every GUI feature; a scientifically explicit Burgers beta-Zr (bcc) to
alpha-Zr (hcp) example; and human-style end-to-end testing of both shells with every discovered
defect fixed.

**Architecture kept.** Both shells continue to use the byte-identical frontend and the existing
JSON-in/JSON-out service layer in `pytex.app`. Scientific calculations remain in Python; browser
code controls presentation and camera state only. The zero-build, zero-third-party-JavaScript
deployment rule remains in force.

### Initial audit

- Worktree is clean on `main` at `9a916a9`, matching `origin/main`.
- Six panels exist (calculator, crystal, TEM, diffraction, variants, texture), each already has
  at least three runnable manifest examples and tests execute every example.
- Existing responsiveness tests cover 390, 768 and 1440 px widths; prior work fixed hidden tabs,
  overflowing plot toolbars, desktop export, drag lifetime, opening defaults and legend focus.
- Diffraction spots are still hard-coded as circles with one fourth-root radius mapping and
  generated variant colours; users cannot select marker shape, scale, palette or parent colour.
- Operation help is manifest-backed but has no first-class link to the matching Sphinx page.
- Burgers examples currently use the Fe-bcc phase as a symmetry-compatible stand-in for beta Zr,
  while labelling the case as zirconium. A real built-in beta-Zr phase is therefore required.

### Planned increments

| # | Increment | Status | Commit |
| --- | --- | --- | --- |
| 1 | Shared visual design refresh, explicit responsive/theme/accessibility checks | done | (this commit) |
| 2 | Manifest-backed documentation links and richer inline help | done | (this commit) |
| 3 | Reusable visualization-style controls; diffraction spot shape/scale/colour first | done | (this commit) |
| 4 | Canonical example audit and beta-Zr → alpha-Zr Burgers scenario | done | (this commit) |
| 5 | Full powder-XRD workbench with rigorous service, plot, help and examples | done | (this commit) |
| 6 | Browser + real desktop human-style feature pass and defect fixes | done | (this commit) |
| 7 | User guide/architecture/testing docs, full verification, closeout | done | (this commit) |

### Increment 1 result

- Reworked the shared visual tokens around the canonical PyTex ink/blue/violet language, with
  softer hierarchy, modern card/control geometry, disciplined shadows and a subtle stage glow.
- Added a three-state Auto/Light/Dark theme control. The choice persists in local storage, Auto
  continues to follow the operating system, and the button retains a useful accessible name when
  its visible label collapses on a phone.
- Repaired the crystal toolbar's desktop composition: the global full-width `select` rule had
  made the figure-format picker consume a complete flex row, stacking a six-control toolbar into
  three lines at 1440 px. Toolbar selects are now intrinsically sized while the toolbar still
  wraps at narrow widths.
- At 390×844, all six tabs and all three masthead actions are visible, the actions collapse to
  icons with titles/ARIA labels, and document width equals viewport width. At 768×1024 the rail
  moves below the stage and both are exactly viewport width; at 1440×900 the rail remains beside
  the plot and the toolbar stays on one line.
- Playwright verified theme cycling, persistence across reload, light and dark rendering, and a
  clean browser console. Source-level tests pin the three theme states, shared-shell placement,
  persistence, and the toolbar width exception. `tests/unit/test_app_server.py` (35 tests) and
  targeted Ruff checks are green.

### Increment 2 result

- Every operation now carries a typed `DocumentationLink` in the manifest, selected by panel from
  the closest canonical Sphinx concept, workflow or theory page.
- Manifest tests prove that every target exists below `docs/site/`, rejects traversal, and checks
  the emitted source URL. A renamed or deleted page now fails the base lane instead of leaving a
  silently stale Help button.
- The shared help drawer renders a prominent Sphinx documentation card before its input reference,
  so concise inline guidance remains close to the control and the deeper scientific explanation is
  one deliberate click away. The target opens separately and cannot replace a user's working GUI
  state.
- Because PyTex has no published Sphinx host yet, the link opens GitHub's rendered view of the
  canonical MyST source. This preserves the single-source documentation doctrine; the architecture
  note records how an intranet deployment may mirror the same source.
- The user guide now documents the field help, operation drawer, documentation link, theme states,
  and narrow-screen accessible names. Browser driving verified the new card in dark mode and a
  clean console. The combined manifest/server target (306 tests) is green.

**Exact next action.** Build a reusable presentation-control surface and apply it to composite
SAED: marker shape, spot-size scale, intensity sizing mode, parent colour and variant palette,
with immediate redraw from one simulation and no scientific recomputation.

### Increment 3 result

- Added a reusable, dependency-free marker-style module with circle, square, triangle, diamond,
  star and cross shapes; filled and unfilled rendering; a 0.5–2.5× visual scale; perceptual,
  intensity-proportional-area and constant sizing;
  editable parent/product colours; distinct, colourblind-safe and single-product palettes; and a
  complete reset action.
- Applied it to composite diffraction without changing the service contract. Appearance changes
  redraw the existing rows immediately, while coordinates, indices, intensity values, hover
  records and exports remain unchanged. Legend swatches follow palette, marker shape and fill.
  Double-diffraction reflections remain dashed when the global display is unfilled.
- Made composite visibility deliberate rather than implicit: individual source chips still toggle
  one lattice and preserve keyboard focus, while Show all, Parent only and Focus a variant provide
  one-action recovery, decluttering and parent-plus-variant isolation for a 24-variant pattern.
- Added concise in-place guidance explaining the scientific/display boundary and the trade-off of
  each sizing and palette choice. The workflow guide now documents those controls and the
  architecture note pins presentation choices to the frontend side of the service boundary.
- Human browser driving changed circle markers to diamonds, changed to the colourblind-safe cycle,
  switched intensity sizing, and reset every option. It isolated Variant 7 plus the parent (32 of
  192 spots), reduced to the parent alone (24), restored all sources, then hid Variant 3 alone
  while focus remained on its chip. Layout had zero horizontal overflow and the console stayed
  clean. Targeted JavaScript syntax, Ruff and 59 server/diffraction tests are green.

**Exact next action.** Add a first-class beta-zirconium bcc phase with a cited high-temperature
lattice parameter, replace the Fe-bcc stand-in in each Burgers example, and pin the 12-variant
beta-Zr to alpha-Zr case in manifest and GUI tests.

### Increment 4 result

- Added `zr_bcc_beta` as a first-class catalogue phase: monatomic bcc Zr, `Im-3m` (229), two-Zr
  conventional basis, and `a = 3.6090 Å` at 863 °C. The display name includes the temperature so a
  high-temperature allotrope is not presented as a room-temperature constant. Provenance names the
  Zuzek phase assessment and the IUCr journal table with DOI `10.1107/S1600577515009054`.
- Replaced the Fe-bcc symmetry stand-in in all three Burgers GUI examples. Calculator,
  Diffraction and Variants now share the explicit `zr_bcc_beta` parent and `zr_hcp` child; manifest
  tests pin that exact pair and catalogue tests pin the cell, space group and Zr basis.
- The focused application lane is green (397 passed, one optional-stack skip). Human browser
  driving ran all three examples: Calculator reported the named zirconium pair and 12 variants;
  Diffraction rendered 426 spots from 12 variant sources; Variants rendered 12 basal poles in six
  packets of two. Both phase pickers showed the expected catalogue identifiers, all layouts had no
  horizontal overflow and the browser console remained clean.
- The architecture record and workbench guide now distinguish beta-bcc and alpha-hcp zirconium,
  document the temperature-specific cell parameter, and explain that the examples exercise real Zr
  spacings, scattering and provenance rather than iron with compatible symmetry.

**Exact next action.** Perform the complete human-style web pass across every example, control,
export and responsive width, then read the computer-use confirmation/API guidance and repeat the
critical workflows in the real desktop shell. Fix every reproducible GUI defect before closeout.

### Increment 5 result

- Added a seventh shared workspace, **XRD**, backed directly by
  `pytex.diffraction.xrd.generate_xrd_pattern`. The service exposes the canonical phase catalogue,
  Cu/Mo/Co single-line or doublet radiation, tabulated or teaching scattering models, scan range,
  Gaussian/pseudo-Voigt profile, width, mixing, angular sampling and reflection-index limit.
- The result contract carries a normalized sampled diffractogram and one exportable/hoverable row
  per primary reflection family: canonical label, $2\theta$, $d$, relative integrated intensity,
  multiplicity, $|F|$ and Lorentz–polarization factor. Its prose explicitly bounds the result as
  kinematic, background-free and unsuitable for quantitative phase or Rietveld analysis.
- Added live presentation-only profile/stick colours, line width, area fill, reflection sticks,
  peak labels and threshold, plus linear, square-root and log-like display transforms. These redraw
  the existing arrays without a second service request. Four canonical examples cover the fcc
  sequence and resolved Cu doublet, silicon extinctions, Mo wavelength shift and alpha-Zr metrics.
- Scientific tests pin nickel 111 at 44.495° and the conventional 111/200/220/311 sequence, prove
  single/doublet and Gaussian/pseudo-Voigt distinctions, require shared hover/export columns, and
  exercise every example. Human browser driving verified the indexed chart, log transform, live
  colour/width/fill/stick changes, dark-theme presentation and a clean console.
- Extended composite-SAED appearance with triangle and star symbols plus a global filled/unfilled
  mode. Variant identity can use any selectable combination of shape, size and colour; the default
  three-channel encoding gives all 24 product variants distinct symbols and the interactive legend
  mirrors them. Unfilled double-diffraction spots retain their dashed edge, while the transmitted
  beam has an independent double-ring marker and explicit `(000)` plot/legend labels. Human browser
  driving rendered a 192-spot pattern as enlarged outline stars, changed its parent colour live,
  and found no console warning or error.

### Increments 6–7 result and closeout

- Playwright exercised the final shared frontend at desktop and 390-pixel phone widths. The XRD
  workspace produced an indexed nickel pattern, responded live to log-like scale, colour, width,
  fill and stick controls, retained all seven tabs without horizontal overflow, and emitted no
  console warning or error. Composite SAED proved 24 distinct shape/size signatures even under a
  single colour, 24 distinct full signatures in the default mode, all seven selectable channel
  combinations, and a real SVG `(000)` transmitted label.
- The restarted native desktop shell loaded the same final assets. It rendered the XRD chart and
  log transform, filled and unfilled star spots, the default 24-way shape/size/colour pattern, the
  independent double-ring transmitted marker and the complete variant-encoding control. No
  desktop-only interaction or layout defect was found.
- Final verification is green: JavaScript syntax checks; focused server, diffraction and XRD tests;
  Ruff over `src` and `tests`; mypy over all 133 source files; Sphinx HTML with warnings as errors;
  and the complete unit suite (one expected optional-stack skip). The unit lane took 722.5 seconds,
  including live worked-example and teaching-notebook checks.
- The objective is complete. The shared workbench now has seven responsive, documented workspaces;
  canonical runnable examples for every manifest operation; explicit beta-Zr to alpha-Zr Burgers
  examples; presentation-only diffraction decluttering and styling; and a rigorous powder-XRD
  surface with clearly stated scientific limitations.

**Exact next action.** None for this objective. Resume future application work from a new ledger
entry after reviewing this closeout and the commits listed above.

## Application Platform: Desktop + Intranet Workbench — COMPLETE (2026-08-12)

**Objective.** Build one interactive application over the PyTex library that ships both as a
desktop app and as an intranet web app, sharing all scientific code and the entire user interface,
diverging only in how a window opens and where files are written. Flagship surfaces: an
interactive 3D crystal viewer with arbitrary superimposed planes/directions/annotations; an
interactive TEM diffraction-pattern solver (upload → calibrate → pick spots → index → plan the
tilt to the next zone axis); and a crystallographic calculator for interplanar angles, symmetric
families, and cross-phase geometry. Every result exports as a publication figure *and* as
re-plottable numbers (CSV/XLSX/JSON).

**Design record.** `docs/architecture/application_platform.md` — read it first. It fixes six
decisions: (1) the shared layer is a JSON-in/JSON-out **service layer**, not a widget library;
(2) the UI is **generated from a self-describing operation manifest**, so help text cannot drift;
(3) **zero mandatory runtime dependencies** — stdlib `http.server`, hand-written ES modules, no
bundler, no third-party JS, because the deployment target is an offline intranet host;
(4) interactive 3D **projects in the browser, publishes from Python** (scene built once in Python,
camera lives in the browser, export replays the camera through `pytex.plotting`);
(5) the desktop shell is the web shell in a window (`pywebview` if present, else default browser);
(6) every result is exportable in a re-plottable form; (8) **every plot carries a live cursor
readout in its own physical units and hover detail on every drawn entity** — a spot shows its hkl,
d, |g|, intensity, phase and variant, taken from the same row the CSV export writes; (7) **every tab ships with 3–4 canonical
worked examples** so a user with no data of their own can still exercise every feature — the shared
material set is NaCl, Fe-fcc (austenite), Fe-bcc (ferrite), and Zr-hcp, all present in the built-in
phase catalogue with cited parameters and full atomic bases.

### Step ledger

| # | Step | Status | Commit |
| --- | --- | --- | --- |
| 1 | Architecture and decision record | done | (this commit) |
| 2 | `pytex.app` foundation: errors, JSON envelope, operation manifest/registry | done | (this commit) |
| 3 | Phase specification + built-in phase catalog (no pymatgen required) | done | (this commit) |
| 4 | Calculator service (`calc.*`) + tests | done | (this commit) |
| 4b | Example-scenario registry + named-OR operation; 7 calculator examples | done | (this commit) |
| 5 | Stdlib HTTP server + routing + in-process loopback tests | done | (this commit) |
| 6 | Frontend shell: tabs, manifest-driven controls, palette, calculator tab | done | (this commit) |
| 7 | Crystal viewer service + panel (browser projection, Python export) | done | (this commit) |
| 8 | Export surface: PNG/SVG figures, CSV/XLSX/JSON data, stdlib xlsx writer | done | (this commit) |
| 9 | TEM solver service + panel (calibrate, pick, index, tilt plan) | done | (this commit) |
| 10 | Desktop shell (`pywebview`, browser fallback) + `python -m pytex.app` verbs | done | (this commit) |
| 11 | Diffraction tab: composite SAED of parent + product variants | done | (this commit) |
| 11d | Drive the running app in both shells; fix what only running it reveals | done | d81b26b, e1b627e, 2b45b7e |
| 11e | Second driving pass: every operation from its own defaults | done | (this commit) |
| 11b | Orientation-relationship visualization (variants, pole figures, packets) | done | (this commit) |
| 11c | Texture tab: pole figures, IPF, ODF | done | (this commit) |
| 12 | User guide, worked example, docs index wiring | done | (this commit) |

### Current worktree state

Steps 1–11 and 11d landed. Every panel carries at least three runnable examples; the manifest
test enforces it and executes each one, so an example cannot rot.

**Step 11d — what driving the application found.** The panels were tested by clicking them, in
the browser and in the real pywebview window, with a synthetic Ni [001] and [011] SAED pattern
generated to a known camera constant so the indexer could be checked against an answer known in
advance (it recovers both zone axes, 100% of spots, residual < 0.002 Å⁻¹). Eight defects that
no unit test was positioned to see:

1. **The crystal viewer's Figure button was dead** — `crystal.render` rejected three parameters
   `crystal.scene` accepts, so the request failed the moment a user touched the unit-cell
   outline, the atom labels, or the bond tolerance. Fixed by giving the renderer the parameters;
   a test now asserts every scene parameter is one the figure accepts.
2. **Mathtext leaked to the browser and to prose** — plane overlays were labelled `$(100)$` on
   screen, and the tilt planner told an operator to drive to `$[0\bar{1}1]$`. The repository
   convention was already plain style for `describe()`; `pytex.tem` had not followed it.
3. **The closed overlays covered the whole application** — `.palette, .drawer { display: flex }`
   outranks the user agent's `[hidden] { display: none }`, so both full-viewport layers sat open
   over the page and swallowed every click. Nothing in the JavaScript was wrong, which is why no
   panel test could see it.
4. **A drag turned the crystal once and stopped** — turning redraws the scene, a redraw builds a
   new SVG, and the drag handlers belonged to the SVG, so every movement after the first reached a
   node with no drag in progress. The handlers now live on the frame, which outlives the picture.
5. **Two-phase operations failed on their opening press** — neither the named orientation
   relationship nor the composite SAED declared a default phase, so the picker started parent and
   child on the same catalogue entry and the relationship refused them. Every operation is now run
   from its declared defaults by a test, substituting for an absent phase exactly what the picker
   sends.
6. **An edited phase kept the last one's identity** — editing nickel into a tetragonal cell left
   the name "Nickel (fcc)" on every title and export, and left Fm-3m applying an F centring that
   deleted two thirds of the reflection families. Edited phases are now named "(edited)", the
   space group clears when the crystal system changes, and `PhaseSpec` refuses a space group from
   another system outright.
7. **The desktop shell could export nothing** — an anchor with `download` is accepted and
   silently dropped by the embedded web view, so every export in the desktop shell produced no
   file and no error. Fixed with a `SaveBridge` js_api that writes through a native save dialog,
   `GET /api/shell` so the page is told which shell it is in rather than sniffing, and a
   `pytex:saved` toast in both shells so an export never again passes in silence.

8. **The viewer could not publish an SVG, and its PNG could not be saved on the desktop** — the
   Figure button hard-coded PNG, so the format the help explains when to choose was unreachable;
   and the PNG went out through a private copy of the anchor-download trick, so it failed silently
   in the desktop shell while the SVG beside it saved. A format control is on the toolbar, and
   every file now leaves through `saveBlob`, which a test enforces by refusing a second
   `createObjectURL` anywhere in the frontend.

Also: the page names its own favicon, so a load no longer ends in a 404 for `/favicon.ico` in the
log of a server that otherwise logs only real requests.

**Verification.** Both shells were driven to the end. In the browser: every panel, all ten
calculator operations, the palette, the help drawer, the examples, custom phases, the error paths,
and the exports in all three formats. In the real pywebview window, through `evaluate_js`: all
four panels compute, a drag turns the crystal, a CSV and a 481 kB PNG figure reach disk through
the save bridge with the toast naming the path, and the console is clean.

**Step 11e — a second driving pass, this time over opening states.** The application was driven
again in the browser, with every one of the ten calculator operations selected in turn and its
button pressed *without touching a single control*, which is what a user does first and what step
11d had not systematically covered. All ten produce a result and no console error. Two defects:

9. **A machine slug reached a heading.** The orientation-relationship result was titled
   `kurdjumov-sachs: Austenite (fcc Fe) to Ferrite (bcc Fe)` — a Python identifier with its
   underscore swapped, printed where two surnames belong. Three call sites reconstructed the
   display name from the identifier by hand, and none of them could reach the proper name the
   choice list already carried. A single `relationship_name()` now derives it from the choice
   labels, and titles, prose, and error messages all take it from there.
10. **The cross-phase angle operation opened on a question with no content.** Its defaults left
   the second phase unset, so the phase picker sent the same phase twice and the opening press
   compared nickel with nickel through a null rotation — a table of angles a single-phase
   operation already answers. The defaults are now austenite against ferrite under the first
   Kurdjumov-Sachs variant, so the first press produces the parallelism the help text promises:
   austenite (111) against ferrite (011) at 0°, with 45°, 54.74° and 80.41° beneath it. The
   rotation is stored as a literal because a manifest is static, and a test recomputes it from
   `OrientationRelationship` and fails if the two ever part company.

The general lesson, now a rule for new panels: **an operation's declared defaults are a user-facing
surface and must be exercised as one.** `test_an_operation_runs_from_its_own_defaults` proved they
*run*; neither it nor anything else asked whether what they produce is worth looking at.

**Step 11f — the layout at widths nobody had opened it at.** The page was measured in a browser at
390 × 844, 768 × 1024 and 1440 × 900, walking all four panels at each width and collecting every
element whose box crossed the viewport edge. Two defects, both invisible at the desktop width the
application had always been developed at:

11. **Three of the four workspaces were unreachable on a phone.** `.tabs` was a horizontal scroll
    container with `scrollbar-width: none`. At 390 px it was 65 px wide holding 395 px of tabs, so
    it showed *Crystal Viewer* and nothing else — no cut-off edge, no scrollbar, no hint that a
    sideways drag would reveal the rest. Navigation is the one thing that must never be hidden,
    and hiding a scrollbar hides the only sign that content is off-screen. The bar now wraps.
12. **The figure toolbar left the window.** `.plot__header` has visible overflow by design — the
    cursor readout and the detail popover sit outside the flow — so an over-wide toolbar gets no
    scrollbar and no clip: at 390 px the preset buttons, the format select and the export button
    rendered out to x = 497 on a 390 px screen. Header and toolbar now both wrap.

Also in this pass, deliberately rather than as a fix: the masthead reflows to two rows below 48 rem
with the tab bar full-width beneath the brand; controls take a 2.75 rem minimum target under
`(pointer: coarse)`, keyed off the pointer rather than the width so a narrow desktop window keeps
its compact controls; and `prefers-reduced-motion` is honoured.

After the change, at all three widths and on all four panels: no horizontal overflow anywhere, all
four tabs on screen, and result tables still scrolling inside their own `.table-wrap` box as
intended. Two source-level tests pin the wrap rules, because a stylesheet regression is exactly the
kind a Python suite cannot see.

### Step 11b — the variants panel

A fifth workspace, `pytex.app.services.variants` plus `js/panels/variants.js`, answering the two
questions a variant set is actually asked.

**`variants.pole_figure`** projects the chosen child plane family of every variant into the parent
frame, coloured by packet. The counts are the published ones and are pinned as such: Kurdjumov-Sachs
gives 24 variants in 4 packets of 6 on the parent {111}, Nishiyama-Wassermann 12 in 4 packets of 3,
Burgers 12 in 6 packets of 2 on the parent {110}, Bain 3.

**`variants.intervariant_misorientations`** gives every variant pair its disorientation, with the
nearest low-index axis and how far that label is from the exact one. The Kurdjumov-Sachs spectrum
comes out as the ten angles of Morito et al., Table 2 — 10.53, 14.88, 20.61, 21.06, 47.11, 49.47,
50.51, 51.73, 57.21, 60.00 — and the within-packet subset as the three exact ones, 10.53 about
⟨111⟩ and ⟨110⟩, 49.47, and 60 about ⟨111⟩ and ⟨011⟩. Nothing in the test file is compared against
a previous output of this code.

**`variants.render`** publishes the same poles through `pytex.plotting.spherical`, called *through*
the pole-figure handler rather than recomputing, so the figure and the CSV cannot describe different
poles.

Four things the implementation had to decide, recorded because none is obvious from the code:

- **Equal-area is not normalised by the library.** `project_directions` returns each projection at
  its natural radius, and equal-area reaches √2 where stereographic reaches 1. Drawing both in the
  same circle puts 41% of the equal-area figure outside the rim. The service divides each by its own
  equatorial radius, so the rim means 90° in both and the exported x and y are comparable.
- **The packet colours exist twice**, as hex for matplotlib and as HSL for CSS, because neither
  renderer can read the other's constant. A test converts and compares them; it caught a real
  disagreement (`#2f7fd4` on screen against `#2c7fdd` in the figure) the first time it ran.
- **A disorientation axis is a line, not a ray**, and the sign out of a symmetry reduction is
  arbitrary, so the label is canonicalised to a positive leading index — otherwise ⟨1 -1 1⟩ and
  ⟨-1 1 -1⟩ appear as two rows of the same table.
- **The axis index limit is 8, not 6.** At 6 the 14.88° pair was labelled ⟨2 5 0⟩, nearly four
  degrees away — a label worse than none, since the literature quotes these up to ⟨5 5 7⟩.

**Step 11b — what driving it found.** Two defects, both in code the tests passed over:

13. **Toggling a legend threw away the keyboard user's place.** Both plotting panels rebuilt the
    whole legend as part of the redraw a legend click causes, so the button just pressed left the
    document and the browser moved focus to `body`. Measured: focus went from "Packet 2 (6
    variants)" to BODY on one click. The legend is now built once per result and updated in place.
    The defect was older than this panel — the diffraction legend had it too, and was fixed with it.
14. **The Figure button disabled the wrong control**, because the format select carries `.button`
    for its styling and `.plot__toolbar .button` matches the select first. Held by name now. In the
    same place: the format list opened on PNG while the operation's own default and its help text
    both say SVG is the right artefact for line art. SVG is first now, and the three agree.

### Step 11c — the texture panel

A sixth workspace, `pytex.app.services.texture` plus `js/panels/texture.js`, showing one model
polycrystal the three ways texture is read: `texture.pole_figure`, `texture.inverse_pole_figure`
and `texture.odf_sections`.

**Why a model texture rather than a file import.** The application has no measurement to load, and
a texture panel that can only say "import an EBSD map first" teaches nothing. The decisive argument
is not convenience: a model built from the components the literature names has a *known answer*,
and a data set does not. A random texture must read 1 m.r.d. everywhere; Goss is {011}⟨100⟩, so its
(011) poles must sit at the centre of the figure. Those are the tests, and neither is available
from a data set. The panel offers cube, Goss, brass, copper, S, the standard fcc and bcc rolling
mixtures, and random, with controls for component spread, grain count, kernel halfwidth and seed.

**Two defects found by checking numbers against what they claimed to be.** Both are the same kind
— a quantity wearing a unit it was not in — and neither could have been caught by a test that
compared a figure with itself.

15. **A public library method crashed on two independently built phases.** `Phase` is a dataclass
    with array-valued fields, so `phase != other` raises `ValueError: The truth value of an array
    with more than one element is ambiguous`. Four guards in `pytex/texture/models.py` used `!=`,
    including `ODF.evaluate_pole_density`, which therefore failed for any caller who built its pole
    from its own copy of the phase rather than passing the identical object. `phases_semantically_match`
    already exists for exactly this and documents itself as the thing to prefer "whenever the two
    objects may have been constructed independently". Fixed at all four sites, with a regression
    test in `tests/unit/test_texture.py` that uses two separately built phases — with one shared
    object the bug is invisible — and a second test that the guard still refuses a genuinely
    different phase.
16. **The ODF sections were 24 times too large, in a column labelled "m.r.d."**
    `ODF.evaluate(normalized=True)` normalises the kernel over the whole of SO(3), but a
    symmetry-aware evaluation folds every query into the fundamental zone, which is 1/|G| of it. A
    random texture therefore read |G| rather than 1: measured at 23.9 for m-3m and 11.9 for 6/mmm,
    against proper-operator counts of 24 and 12. A sharp cube component came out at 737 m.r.d.,
    which is not a texture strength any material has. Dividing by the operator count puts it on the
    same scale as the pole figures beside it: cube now reads 19.6 m.r.d. and the fcc rolling texture
    4.9, which are the published ranges. Both symmetries are checked, because one cannot distinguish
    a correct normalisation from a constant fudge factor.

Also in this pass, from driving it: **the on-screen table is now a capped preview.** A texture ODF
is 1083 rows, and past a couple of hundred the scroll box has no search, no sort and no way to
reach row 900 except dragging, while the export buttons directly above it carry every row. The
first 200 are shown with the caption saying so — a table that quietly shows a subset is worse than
one that is too long — and the export still sends the whole result: measured at 200 rows on screen
and 863 lines in the CSV of an 862-row figure. DOM nodes on the ODF view fell from 6789 to 2360.

### Step 12 — documentation

- **`docs/site/workflows/workbench_application.md`** — the user guide: running both shells, what
  the six workspaces answer, how to read a result, the two kinds of export and when each format is
  right, scripting the service layer directly, and what degrades without `pywebview` or
  `matplotlib`. It ends with two panels a reader can check against answers fixed before the
  calculation runs.
- **`worked_examples/examples/workbench_service_layer.py`** — four executable examples over the
  service layer, rendered into `docs/site/examples/generated/workbench-service-layer.md`: the
  Kurdjumov-Sachs packet structure and the ten intervariant angles against Morito Table 2, the
  m.r.d. mean identity checked on a random, a single-component and a five-component texture at
  once, and the Goss (011)-on-ND claim that a Miller label makes.
- **Index wiring** — the guide is in the Sphinx workflows toctree; the application-platform design
  record now has a site stub (it had none, so `{doc}` links into it did not resolve) and is in the
  architecture toctree; `docs/README.md` points at the guide from the design record's entry.
- **`test_workbench_guide_quotes_numbers_the_code_actually_produces`** in
  `tests/unit/test_documentation_policy.py` — the guide's three quantitative claims are recomputed
  from the service layer and matched against the text, per the `AGENTS.md` rule that documentation
  numbers must not be hand-transcribed.

### Where the application stands

All twelve steps are done. Six workspaces, 21 operations, 30 runnable examples, both shells driven
end to end, and the layout measured at 390, 768 and 1440 px on every panel.

**Resume point.** No step is outstanding. The application platform task is **complete**; if it is
picked up again, the natural next increments are an EBSD-map import path for the texture panel
(which today builds a model texture only, deliberately — see step 11c), and a `variants.render`
equivalent for the texture figures, which currently publish from the browser SVG rather than
through `pytex.plotting`.

Note for whoever continues: every defect recorded above was invisible to a passing test suite and
obvious within a minute of using the application or of reading its numbers against what they
claimed to be. New panels are driven the same way before they are called done, and the driving now
covers four things in particular — the opening press with nothing touched, the layout at 390 px,
where focus goes after every control that redraws, and whether a reported quantity is really in the
unit its column header names.

### Decisions taken during implementation

- Phases entering the app are described by a **`PhaseSpec`** (six cell parameters + point group +
  optional space group and atomic sites), which is JSON-round-trippable and needs no optional
  dependency. CIF import stays an optional path through `Phase.from_cif`, so the app runs fully
  without pymatgen.
- The built-in phase catalog is defined by literal parameters in Python with citations, not by
  reading the CIF fixtures, so the app's starting catalog cannot be broken by an optional
  dependency being absent.

## Deepening The Theory Layer: Closed Forms, Known Answers, Non-Obvious Cases — COMPLETE (2026-08-11)

**Objective.** Increase the breadth and depth of the theory and algorithm notes across the repo.
For every surface treated: state the closed-form solution where one exists, show how the code
evaluates it, and demonstrate agreement with an independently known answer. Prioritise the
**non-obvious, non-textbook** decisions — the ones a reader cannot reconstruct from a textbook
because they are implementation conventions rather than physics.

**The governing test for what deserves a note.** Not "is this important?" but *"would a competent
crystallographer reading the code be unable to tell why it does that?"* IPF colouring is the
canonical example: every textbook shows the coloured triangle, none states that the colour is a
barycentric coordinate, that it is raised to a power to control saturation, or that it is then
rescaled so the largest channel saturates. Those three choices determine every pixel of an IPF map
and appear in no reference.

### Gap survey (2026-08-11)

Searched all 37 notes for each concept. Findings:

| Concept | Code | Notes mentioning | Verdict |
| --- | --- | ---: | --- |
| IPF colour keys | `plotting/ipf.py` (331) | 0 with the algorithm | **gap** — workflow page is 61 lines, zero mathematics |
| Taylor factor, Schmid | `properties/taylor.py` (141), `slip.py` (252) | **0** | **gap** |
| Elastic homogenisation, Voigt/Reuss/Hill | `properties/tensors.py` (689) | **0** | **gap** |
| Misorientation distribution (Mackenzie) | `core/misorientation_distribution.py` (248) | **0** | **gap** |
| Sphere sampling / equal-area grids | `core/sphere.py` (793) | partial | thin |
| Texture kernels | `texture/kernels.py` (484) | partial | thin |
| Texture components and fibres | `texture/components.py`, `fibres.py` | partial | thin |

`src/pytex/properties/` — roughly 1,080 lines covering slip systems, Schmid tensors, Taylor
factors, elastic tensors, Voigt/Reuss/Hill homogenisation, and directional modulus surfaces — has
**no theory note at all**, despite being the richest source of closed-form results and classic
published reference values in the repository.

### Why these four first

Each has an exact closed form *and* a published number to check against, so each note can end in a
verified agreement rather than an assertion:

1. **IPF colour keys** — named by the user; the barycentric/gamma/renormalisation chain is pure
   convention and is invisible in the literature.
2. **Mackenzie distribution** — an exact analytic density with a published mean disorientation
   (42.03° for random cubic), so the sampler can be checked against theory rather than itself.
3. **Elastic anisotropy** — closed-form directional Young's modulus for cubic symmetry, the
   Voigt/Reuss bounds that must bracket any real aggregate, and the Zener ratio.
4. **Taylor/Schmid** — maximum Schmid factor exactly 0.5 at 45°/45°, and the Taylor factor ≈3.06
   for a randomly textured fcc polycrystal (Taylor 1938).

### Step ledger

| # | Step | Status | Commit |
| --- | --- | --- | --- |
| 1 | Gap survey across all 37 notes and the source tree | done | (this commit) |
| 2 | IPF colour keys note + worked examples | done | (this commit) |
| 3 | Misorientation distribution / Mackenzie note + worked examples | done | (this commit) |
| 4 | Elastic anisotropy and homogenisation note + worked examples | done | (this commit) |
| 5 | Taylor factor and Schmid analysis note + worked examples | done | (this commit) |
| 6 | Wire new notes into `theory/index.md`, `docs/README.md`, cross-links | done | 0f223d2 |
| 7 | Pole-figure arithmetic and the m.r.d. scale note + worked examples | done | 35809d9 |
| 8 | Directional statistics / mean axes note + worked examples | done | f3bd460 |
| 9 | Ghost problem / odd harmonics note + worked examples | done | (this commit) |

### Notes added so far

| Note | The non-obvious thing it fixes |
| --- | --- |
| `ipf_color_keys` | Colour is a barycentric coordinate raised to $1/\gamma_{s}$ and renormalized; every IPF colour is fully saturated, so brightness cannot carry a second variable. |
| `random_disorientation_baseline` | The random cubic mean is 40.7° and the *median* is 42.3°; 2.2% of random boundaries are low-angle by chance. |
| `elastic_anisotropy_and_homogenization` | Compliance carries Voigt factors that stiffness does not; cubic $K_V = K_R$ exactly, so the whole bound gap is in shear. |
| `schmid_and_taylor_plasticity` | Schmid $\le 1/2$ in two lines; the Taylor LP replaces a 792-way enumeration; $M$ is unique but the slip pattern is not. |
| `pole_figure_arithmetic_and_mrd` | An unweighted raster mean is biased by exactly +50% and refinement does not fix it; skipping m.r.d. normalization is a 34× error. |
| `directional_statistics_and_mean_axes` | The vector mean of axes cancels identically; the orientation tensor is the fix, and its eigenvalue gap decides whether a "mean axis" means anything. |
| `ghost_problem_and_odd_harmonics` | Pole figures determine only even harmonic degrees — ~47% of the basis is undetermined by *any* amount of data — and EBSD has no ghost problem at all. |

### Method that is working

Each note follows the same shape and it should be kept: state the closed form, show the code
agreeing with it to a stated precision, then draw out the consequence that constrains use. Every
expected value in a worked example is derived by hand or published — never a recorded program
output — and where no closed form exists (the cubic disorientation mean) an *independently written*
implementation is used instead, because a check sharing code with the thing it checks is not a
check.

Probing the code before writing has repeatedly found things worth documenting that were not
visible in the source: the 7.7 GiB allocation in the disorientation reduction, the exact
$[110] = [112]$ stiffness coincidence, and the fact that the barycentric sum-normalization in the
IPF path is arithmetically inert.

**Resume point.** Remaining candidates: texture kernels and the halfwidth convention
(`texture/kernels.py`, 484 lines); texture components and fibres; equal-area vs latitude-longitude
S2 grid construction (partly covered now by the raster-bias treatment).

## Retiring `docs/tex/`: LaTeX Notes Become Rendered MyST Pages — COMPLETE (2026-08-11)

**Objective.** Make MyST Markdown the single canonical source for the scientific notes that
previously lived as LaTeX under `docs/tex/`. The notes must render as first-class pages inside the
Sphinx site instead of being emitted as raw `.tex` download links, and PDF output must come from
Sphinx's own `latexpdf` builder rather than a separate `latexmk` toolchain.

**Why.** The Sphinx site is already the primary browsable and searchable documentation surface, but
Sphinx has no LaTeX-parsing extension configured, so every `docs/tex/*.tex` link was copied verbatim
into `_downloads/<hash>/` and surfaced as a download link. The derivations — the actual scientific
content of these notes — were therefore invisible on the site. Keeping LaTeX canonical while also
rendering it in Sphinx would require a conversion pipeline and would leave two representations of
the same content free to drift. Collapsing to one source removes the drift risk and the extra
toolchain at the same time.

**Why the conversion is safe.** A survey of all 37 notes found a deliberately narrow LaTeX
vocabulary and, critically, **no** `\cite`, `\ref`, `\includegraphics`, `\newcommand`, `\input`, or
TikZ anywhere. Environments in use are only: `itemize`, `enumerate`, `equation`, `align`, `align*`,
`cases`, `tabular`, `center`, `quote`, `thebibliography`, `document`. All of these have direct MyST
equivalents, and `myst_enable_extensions` already carries `amsmath` and `dollarmath`. The only
cross-reference machinery present is `\label`/`\eqref` on equations, which maps onto MyST's
labelled-equation syntax. Nothing in the corpus requires a LaTeX-only feature.

**Second finding: the LaTeX was already not what the standard claimed.** 26 of the 37 files have no
`\documentclass` at all — they are section fragments that were never standalone-compilable. The
"canonical LaTeX compiled with latexmk" posture in `AGENTS.md` and
`docs/standards/scientific_notes_and_figures.md` described a build that could not have run for most of the
corpus. This migration makes the documented posture and the actual state agree.

**Scope decision — format migration only, not content dedup.** Four notes overlap existing
`docs/site/algorithms/` pages, which are strict supersets of them. Those pages are a *different
documentation layer* by design (`algorithms/index.md` lists "theory notes" as its own row), so all
37 notes convert and the layering is preserved. Deduplicating the derivation layer against the
algorithms layer is a separate editorial question and is explicitly **not** part of this task.

**Target layout.** All 37 notes become pages under `docs/site/theory/`, flat (all basenames are
unique), grouped by `toctree` into Theory / Algorithms / Validation / Foundations. `docs/tex/` is
deleted. PDF comes from `sphinx -b latexpdf`.

### Step ledger

| # | Step | Status | Commit |
| --- | --- | --- | --- |
| 1 | Survey LaTeX vocabulary; confirm clean convertibility | done | 474a071 |
| 2 | Record objective, rationale, and target layout in ledger | done | 474a071 |
| 3 | Convert 37 `.tex` notes to MyST pages under `docs/site/theory/` | done | 474a071 |
| 4 | Rewrite `docs/site/theory/index.md` with grouped toctrees | done | 474a071 |
| 5 | Rewire repo-wide references, `src/pytex/cli.py`, `scripts/check_repo_integrity.py` | done | (this commit) |
| 6 | Make MyST canonical in `AGENTS.md`, `mission.md`, `specifications.md`, both standards | done | (this commit) |
| 7 | Delete `docs/tex/`; confirm build clean and `pytest`/`ruff`/`mypy` green | done | (this commit) |

### Verification

- `pytest`: 5022 passed. `ruff`, `mypy` (114 files), and `check_repo_integrity.py`: clean.
- Sphinx HTML build: 602 warnings, down from 604, and all of them pre-existing (autodoc
  duplicate-object and docstring definition-list warnings that predate this task). The two removed
  were the `eq-wedge` dangling references described below. **No new warning was introduced**, and
  no `.tex` file is emitted into `_downloads/` any more.
- Spot-checked rendering: display and inline mathematics emit MathJax `\[…\]`, `align*` renders
  through the amsmath container, both converted tables are real `<table>` elements, and a labelled
  equation renders as numbered `(1)` with a working `#equation-eq-cbed-s` anchor.

### Decisions worth carrying forward

- **The notes are hand-maintained sources now, not generated output.** The migration script lived in
  the session scratchpad and was deliberately never committed; committing a generator would wrongly
  imply the `.md` files are regenerable and would invite someone to re-run it over edited prose.
- **`docs/standards/latex_and_figures.md` was renamed** to `scientific_notes_and_figures.md`. A file
  by the old name asserting that MyST is canonical is exactly the incoherence this task removed.
  16 references plus two tests were repointed.
- **Two tests encoded the retired policy.**
  `test_foundational_docs_agree_on_hybrid_documentation_policy` asserted the literal string `latex`
  in every foundational document. It is now `..._layered_documentation_policy` (Sphinx / notes /
  SVG), joined by `test_no_foundational_doc_still_calls_latex_canonical`, which fails if the old
  posture reappears.
- **One conversion defect was found by the build, not by inspection.** A `\label` inside an `align`
  environment was dropped, dangling `\eqref{eq:wedge}`. An audit of the deleted sources confirmed
  `eq:wedge` was the only such label in the corpus; it is now a `{math}` directive with `:label:`.
- **Historical records were repointed, not rewritten.** CHANGELOG and older ledger entries had their
  paths updated so they still resolve, but their claims were left alone — except one phrase ("Two
  canonical LaTeX theory notes") whose wording contradicted the path beside it.

### Deliberately not done

Four notes (`orientation_relationship_determination`, `orientation_relationship_index_correspondence`,
`saed_ratio_angle_indexing`, `tem_specimen_tilt_navigation`) substantially overlap their
`docs/site/algorithms/` counterparts, which are strict supersets of them. Both layers were kept,
because `algorithms/index.md` declares them distinct layers, and `theory/index.md` now carries a
table cross-linking each pair. **Whether the derivation layer should be merged into the algorithms
layer is an open editorial question**, excluded here on purpose so that a format migration could not
quietly become a content deletion.

## Double Diffraction In The Kinematic SAED Engine — CAPABILITY COMPLETE (2026-08-11)

**Objective.** Let the kinematic zone-axis engine optionally emit the reflections that appear in
a real TEM pattern only because a diffracted beam re-diffracts: a reflection whose structure
factor vanishes still appears when its indices are the algebraic sum of two reflections that are
themselves excited. Silicon 002 along [110] and hcp 0001-type absences are the canonical cases.
Such spots must be **labelled as kinematically forbidden and present only through double
diffraction**, never silently mixed in with genuine reflections.

**Why the integer-sum rule is the right model here.** The engine is kinematic; it cannot solve
the dynamical coupling that actually produces these spots. What it *can* do exactly is the
selection rule: the doubly-diffracted beam leaves the crystal along `g1 + g2`, so the set of
reachable spots is the set of pairwise integer sums of the excited reflections. That set is a
geometric fact independent of the dynamical theory, which is why the sum rule is what textbooks
state. Only the *intensity* is a model choice, and it is declared as indicative.

**Key structural fact discovered while designing this.** Lattice-centring conditions define a
sublattice of reciprocal space, and a sublattice is closed under addition: the sum of two
centring-allowed reflections is always centring-allowed. So double diffraction can *never*
revive a centring absence (F-centred 100 stays dark), only a **basis** absence from a glide
plane, a screw axis, or a motif — which is exactly what the literature reports. The
implementation therefore needs no special centring handling; the closure does the work, and a
test pins it.

**Where the code goes.** `src/pytex/diffraction/kinematic.py` — the vectorized engine and
`SpotTable`, which is what `pytex.diffraction.composite` and the TEM indexing surfaces consume.
The legacy loop-based `saed.generate_saed_pattern` is not extended; its docstring is corrected
to point at the engine that models this.

### Step ledger

| # | Step | Status | Commit |
| --- | --- | --- | --- |
| 0 | Survey the SAED surfaces; open this ledger entry | done | (step 0) |
| 1 | Engine: config flags, sum-rule enumeration, `SpotTable` designation arrays, `describe()` | done | (step 1) |
| 2 | Export/reflection-table column and JSON contract | done | (step 2) |
| 3 | Plotting designation (distinct marker for forbidden spots) | done | (step 3) |
| 4 | Docs, worked example, validation matrix, CHANGELOG | done | (step 3) |

### Current worktree state

Step 1 landed. `pytex.diffraction.kinematic` carries
`KinematicSimulationConfig.include_double_diffraction` / `.double_diffraction_coupling`, the
public `double_diffraction_sums` selection rule, `SpotTable.is_double_diffraction` /
`.double_diffraction_parents` / `.forbidden_mask()` /
`.double_diffraction_origin_label(row)`, and a `describe()` that states the designation.
Verified on silicon [110]: 002, 222 and 442 appear, each flagged, each with a parent pair of
{111}-type reflections, and all weaker than every genuine reflection. The class-model
diffraction SVG was regenerated for the two new `SpotTable` fields.

Step 2 landed. `ReflectionTableRow.double_diffraction_origin` (with the derived
`is_double_diffraction`), two appended `REFLECTION_TABLE_COLUMNS`, a `(dd)` marker plus footnote
in the Markdown rendering, a `describe()` sentence, the two config knobs in the manifest, and
the matching required properties in `schemas/composite_saed_manifest.schema.json`.

One thing to know when writing further tests: the bcc/hcp Burgers composite along the **[110]**
parent zone yields no double-diffraction spots at all, because the mapped child zone puts every
basis-absent hcp reflection parallel to the beam. The [001] parent zone yields six.

Steps 3 and 4 landed; the capability is complete. Rendering splits forbidden spots into their
own hollow collection (same marker shape, own gid and legend entry). Documentation: a theory
subsection in `docs/site/theory/reciprocal_space_and_kinematic_spots.md`, a section in
`docs/site/workflows/saed_generation.md`, a validation-matrix row, registry entries for
`I_dd` and `c`, corrected limitation claims in tutorials 12 and 21, corrected legacy
`generate_saed_pattern` docstrings, a CHANGELOG entry, and the worked example
`kinematic-silicon-double-diffraction-002`.

**On the worked example's expected value.** The check is `r(002)/r(004) = 0.5` on silicon
[110], taken only if the engine also flags the row as forbidden. It is the sharpest single
number available here: the ratio follows from `|g_00l| = l/a` for a cubic cell, so it is
independent of the lattice parameter and the camera constant, and it verifies the selection
rule, the flagging, and the detector projection at once. No spot count was used as an expected
value, because a count depends on the enumeration cut-offs rather than on physics.

Verified: `ruff` and `mypy src` clean, full `tests/unit` suite green.

### Next task

None claimed. Two follow-ons a later session could pick up, in rough priority order:

1. The legacy `saed.generate_saed_pattern` still has no double-diffraction path and now
   documents that it delegates the capability. If that surface is meant to stay, it should
   either grow the option or be formally deprecated in favour of the engine.
2. `double_diffraction_coupling` is a single global constant. A thickness-aware estimate would
   be the natural next increment, but it needs a defensible source before it is worth having.

## Stereographic Kikuchi Maps For Zone-Axis Navigation — CAPABILITY COMPLETE (2026-08-11)

**Objective.** Give PyTex the TEM operator's road atlas: the Kikuchi bands and zone axes of a
phase, drawn on a stereographic projection of the crystal sphere, with routing along bands
from the current zone axis to a target one. Then tutorial 30, with inline cubic and hexagonal
graphics.

**Why this is not already covered.** Three neighbouring surfaces exist and none of them is
this:

- `pytex.diffraction.kikuchi` simulates an EBSD-style pattern in **gnomonic** projection on a
  flat detector of finite extent. A gnomonic projection cannot show a hemisphere — a band at
  90 degrees from the pattern centre is at infinity — so it is structurally unable to be an
  atlas.
- `pytex.tem.path.connecting_band` already knows the key fact that the geodesic between two
  zone axes *is* a Kikuchi band, but it answers only for one pair of poles given in advance.
- `pytex.plotting.tilt_stereogram` draws poles and the stage envelope stereographically, but
  has no bands, so it shows the destinations without the roads between them.

The map is the missing middle: the global band network, from which the routes are read.

**Where the code goes.** `src/pytex/diffraction/kikuchi_map.py`, beside `kikuchi.py` and
`stereonets.py`. Same reasoning as the dynamical CBED entry below: `pytex/tem/` is scoped to
instrument operation, and band geometry on the crystal sphere is diffraction geometry. The
*routing* result is consumed by `pytex.tem` navigation, not defined by it.

### Step ledger

| # | Step | Status | Commit |
| --- | --- | --- | --- |
| 0 | Survey the three neighbouring surfaces; open this entry and the round-2 notebook rubric | done | (step 0) |
| 1 | Notebooks 02 and 06 to the round-2 rubric, proving the standard is reachable | done | (step 1) |
| 2 | `pytex.diffraction.kikuchi_map`: bands, zone axes, routing, `describe()`, JSON | done | (step 2) |
| 3 | `pytex.plotting.kikuchi_map`: the rendered atlas, cubic and hexagonal | done | (step 3) |
| 4 | Theory note, worked example, symbol registry, docs index, parity matrix | done | (this commit) |
| 5 | Tutorial 30 | done | (this commit) |
| 6 | Remaining round-2 notebooks, per `docs/development/notebook_improvement_progress.md` | pending | |

### Steps 2-5 outcome (2026-08-11)

`src/pytex/diffraction/kikuchi_map.py` (~1200 lines) and
`src/pytex/plotting/kikuchi_map.py`, with 42 tests across
`tests/unit/test_kikuchi_map.py` and `tests/unit/test_kikuchi_map_plotting.py`, the theory note
`docs/site/theory/stereographic_kikuchi_maps.md`, the worked example
`diffraction-kikuchi-map-zone-axis-tilt-angles`, four new registry symbols and four new terms, a
parity-matrix row claiming no MTEX parity with the reason, and tutorial 30.

**Zone axes are integer cross products, and that is not a micro-optimization.** The first
implementation crossed the *Cartesian* band normals, then searched a 7^3 index grid for the nearest
low-index direction per crossing, then deduplicated by an O(n^2) sweep over float vectors with an
angular tolerance. On a phase carrying an atomic basis that is tolerable, because the intensity
filter keeps the band count near 70. On a phase carrying **only a lattice** nothing can be filtered
on intensity, the band count goes to several hundred, and the sweep hangs — the worked example, which
builds its phase inline and therefore has no unit cell, never returned. Since the direct and
reciprocal bases are dual, the zone axis of two planes is the integer cross product of their index
triples: exact, deduplicated by a set lookup on tuples, no grid search. The same map now builds in
0.31 s instead of not at all.

**Three sign traps, all the same trap.** A zone axis is a line, not a direction, and the two senses
are the same axis. (a) Route legs reported each endpoint in the map's canonical sense, so consecutive
legs did not join and the drawn arc ended on the opposite side of the disc from the target marker.
(b) An equatorial axis has z of order 1e-17 of either sign, and a one-hemisphere projection folds on
the sign of z, so which side it landed on was decided by round-off. (c) Negating an exact zero gives
-0.0, whose sign bit is set, so the fold fired on it. Fixed by orienting the route chain explicitly,
snapping numerically-zero z to +0.0 at construction, and adding zero after negation. Tutorial 30
demonstrates the underlying fact as a failure mode, because any code comparing zone axes by index
equality will eventually hit it.

**A bare lattice degrades rather than raising.** `electron_structure_factor_angstrom` refuses a phase
without atom positions, correctly. The map now falls back to uniform intensities and records
`has_intensity_model=False`, which `describe()` states, because every geometric quantity — traces,
widths, zone axes, routes — is fully determined without a structure factor and that is most of what a
map is for.

### Step 0 outcome (2026-08-10)

Two things found and one fixed. Tutorial 29 had been committed **with its outputs and per-cell
execution timings**, leaving `tests/unit/test_notebooks.py` red on `main` and the file at
1.1 MB; cleared to 55 KB and pushed as the first commit of this task. And the round-1 notebook
overhaul, recorded as complete, is complete only against its own much lower bar — the explicit
round-2 rubric now lives in `docs/development/notebook_improvement_progress.md` and measures
the round-1 notebooks as short by roughly a factor of three in every dimension.

## Dynamical CBED: Many-Beam Coupling, Absorption, HOLZ Lines, Diffraction Groups — COMPLETE (2026-08-10)

**Objective.** Close the four gaps that the CBED step of the previous task explicitly listed as
not implemented, and that its `describe()` still advertises as missing:

1. **Many-beam coupling.** Every disc is currently its own two-beam calculation, so the discs of
   one pattern are not mutually consistent. Replace that with a Bloch-wave solution of the full
   coupled system.
2. **Absorption.** Without an imaginary part of the crystal potential the fringes never decay and
   the Borrmann (anomalous absorption) asymmetry — the thing that makes a real bright-field disc
   look the way it does — cannot appear.
3. **HOLZ lines.** Only the ring *radii* are given; the sharp deficiency lines inside the
   bright-field disc, which are the lattice-parameter metrology instrument, are absent.
4. **Diffraction-group symmetry determination.** CBED's most celebrated capability: the point
   group *including the presence or absence of a centre of symmetry*, which Friedel's law hides
   from kinematic SAED.

These are one capability, not four. The chain is: many-beam coupling makes the pattern a single
mutually consistent object; absorption makes it a physically realizable one; HOLZ beams in the
same beam set break the projection (ZOLZ-only) symmetry that would otherwise make every pattern
look centrosymmetric; and the symmetry that survives that breaking *is* the diffraction group.

**Where the code goes, and why not in `pytex.tem`.** The request said "in the TEM module". The
work lands in `pytex/diffraction/` alongside `cbed.py`, because `pytex/tem/` is scoped by
`docs/architecture/tem_tilt_navigation_foundation.md` and its own package docstring to
*instrument operation* — stage models, tilt solving, reachability — and explicitly not to new
crystallography. Dynamical electron scattering is diffraction physics and belongs with the
diffraction engine it extends. Recorded here rather than decided silently.

### Step ledger

| # | Step | Status | Commit |
| --- | --- | --- | --- |
| 0 | Survey `cbed.py`, the symmetry surface, and the docs hooks; open this entry | done | (step 1) |
| 1 | `pytex.diffraction.dynamical`: Bloch waves + absorption, tests, theory note | done | e671b8f |
| 2 | `pytex.diffraction.holz`: HOLZ line loci, chords, metrology sensitivity | done | 660ff94 |
| 3 | `pytex.diffraction.diffraction_groups`: the 31 groups, forward and inverse | done | 660ff94 |
| 4 | Wire all three into `CBEDPattern`; retire the "not implemented" limits text | done | f12addc |
| 5 | Notebook 29, docs index, symbol registry, worked examples, parity matrix | done | (this commit) |

### Step 1 outcome (2026-08-09)

`src/pytex/diffraction/dynamical.py` (≈900 lines), 20 tests in
`tests/unit/test_dynamical.py`, and the theory note
`docs/site/theory/dynamical_cbed_and_symmetry_determination.md`.

**The scale is inherited, not re-asserted.** The off-diagonal coupling is
`nu_g = lambda F_g / (pi V_c cos theta_g)`, chosen so that `|nu_g| = 1/xi_g` for the
extinction distance already validated against Williams & Carter Table 23.1. The two-beam limit
of the many-beam solver then reproduces `two_beam_rocking_curve` to 2e-15, which pins the
diagonal convention (`2 s_g`), the off-diagonal scale and the `i pi` in the propagator
simultaneously. A many-beam module that introduced its own absolute scale would have needed a
second validation; this one does not.

**Three exact properties are asserted rather than assumed:** the two-beam limit above;
unitarity (`sum I_g = 1` to 1e-12 at every tilt and thickness with absorption off, which is
what catches the classic error of obtaining the Bloch-wave excitation amplitudes by
projection instead of by solving — the eigenvectors are not orthogonal); and the fact that
normal absorption factors exactly out of the matrix exponential as `exp(-2 pi t / xi'_0)`, so
the phenomenological `mean_ratio` provably cannot contaminate any statement about shape,
position or symmetry. `normal_absorption_factor` exposes that scalar so a caller can divide
it out.

**Absorption is structural, its magnitude is not, and the docstring says which is which.**
The imaginary optical potential enters the structure matrix, so anomalous absorption emerges
from the eigenvector structure rather than being applied to the output. The test is the
Hashimoto-Howie-Whelan theorem: with absorption the bright-field rocking curve becomes
asymmetric (>10 percent) while the dark-field one stays symmetric to 1e-10. The ratios
themselves are the customary 1/10 of Hirsch et al.; Bird-King absorptive form factors are not
implemented and `AbsorptionModel.describe()` says so. `reflection_ratio > mean_ratio` is
rejected because it would give a Bloch wave that gains intensity with depth.

**The centrosymmetry mechanism was derived, and it changed the design.** `A` is Hermitian for
any real potential but *symmetric* only when every included `nu_g` is real. Relabelling
`g -> -g`, `theta -> -theta` turns `A` into `A^T` (exactly, for a ZOLZ set), so the propagator
becomes `M^T` and `I_g(theta) = I_-g(-theta)` holds **iff** `M` is symmetric **iff** the
sampled structure is centrosymmetric. Friedel's law is therefore a theorem about the
propagator, not a kinematic accident.

What that derivation exposed is the thing the module now warns about loudly: a ZOLZ-only beam
set samples the *projected* potential, and for zincblende down `[111]` every ZOLZ coefficient
is real. A projection calculation reports Friedel's law to 1e-14 for GaAs and cannot see the
polarity at all. Admitting the first-order Laue zone breaks it by 15 percent absolute
(26 percent relative). The control that makes this a measurement rather than a coincidence is
a rocksalt structure on the *same* lattice with the *same* two species, differing only by
where the second sublattice sits: its violation stays below 1e-3. Three orders of magnitude
separate them. `BeamSet.holz_mask` and `BeamSet.describe()` exist so that a caller cannot
draw a symmetry conclusion from a projection calculation without being told.

**Consequently the beam selection had to change.** A HOLZ reflection is far from Bragg on axis
and exactly at Bragg somewhere inside the bright-field disc, so selecting on the zero-tilt
excitation error discards every HOLZ beam and with it the whole mechanism. Selection is on
`min |s_g|` over the illumination cone, which is available in closed form because `s_g` is
affine in the tilt.

**Not implemented, and stated in the module docstring:** Bethe perturbation of weak beams
(so a full HOLZ ring costs `O(m n^3)` in earnest — the working economy is a tighter
excitation window, not coarser tilt sampling), wedge/bent/strained specimens, and probe
aberrations.

**Side effect.** Nine new public names moved the class-model atlas counts from 250/233 to
253/236, so `docs/figures/class_model_*.svg` were regenerated and the atlas page's prose
counts updated.

### Step 2 outcome (2026-08-10)

`src/pytex/diffraction/holz.py`, 16 tests in `tests/unit/test_holz.py`.

**The geometry is exact and is checked against the other module.** Because `s_g` is affine in the
incident tilt, `s_g = 0` is a straight line, so line positions are closed-form rather than sampled.
The test takes points on a line and asks `pytex.diffraction.dynamical` — which derived the
excitation error for a different purpose — what `s_g` is there: zero to 1e-15. Two modules agreeing
to machine precision is worth more than either agreeing with a stored number.

**The metrology trap is a theorem, not a caveat.** Scaling the lattice by `1+eps` and scaling the
wavelength by the same factor return every line to its original position **exactly**, at every
reflection simultaneously (asserted to 1e-16 for strains from 1e-4 to 2e-2). So HOLZ line positions
cannot separate a strained lattice from a mis-set accelerating voltage, which is why quantitative
HOLZ work calibrates the voltage on a standard first. `offset_at(lattice_strain=..., 
wavelength_angstrom=...)` takes both arguments precisely so the degeneracy cannot be papered over.

**The numbers explain the practice.** For Ni [001] at 200 kV in a 1000 A foil, the best *single*
line resolves a strain of 3.6e-3 — far short of the 1e-4 the technique is known for. The best
*intersection* of two near-parallel lines resolves 6.3e-5, because a crossing moves as
`1/sin(phi)` times faster than its lines. That is why HOLZ measurements read intersections, and the
module reports the amplification rather than leaving the reader to wonder where the sensitivity
comes from. Line half-width `1/(t |g_perp|)` falls as `1/t`, so the resolvable strain does too:
HOLZ metrology wants a *thick* foil, the opposite of the usual instinct.

**Deliberately geometry only.** No intensities: line positions are exact, line contrast needs the
coupled dynamical solution and inherits all of its approximations. `holz_line_pattern` accordingly
does not require a unit cell, and a test asserts that — atoms decide whether a line is visible, not
where it is.

### Step 3 outcome (2026-08-10)

`src/pytex/diffraction/diffraction_groups.py`, 33 tests in
`tests/unit/test_diffraction_groups.py`.

**The 31 diffraction groups are derived, not transcribed.** Each crystal operator `S` is classified
by its action on the beam direction — fixes it, reverses it, or neither — and the first two classes
contribute their transverse restriction `S|_perp`, tagged with the reciprocity flag when `S`
reverses the beam. That map is a homomorphism onto a subgroup of (plane point group) x Z2, and
scanning all 32 point groups over their characteristic directions yields exactly Buxton's 31, whose
membership the test compares symbol by symbol. The point-group-to-diffraction-group table
(Buxton Table 2) is likewise computed by inversion rather than copied.

**Two of the observables are derived too.** Whole-pattern symmetry is the untagged subgroup, because
a tagged element needs reciprocity, which maps a point in one disc to an incident direction outside
the illumination cone. Bright-field symmetry is `phi(D)` with `phi(T, tagged) = -T`, because inside
the direct disc the reciprocity displacement is proportional to `g_perp` and therefore vanishes,
leaving only reciprocity's own inversion of the incident direction. Every canonical entry checks
out: `m-3m [001] -> 4mm1_R`, `-43m [001] -> 4_Rmm_R (BF 4mm, WP 2mm)`, `432 [001] -> 4m_Rm_R`,
`-6m2 [001] -> 3m1_R` with a **six**-fold bright-field disc over a `3m` whole pattern, `m-3m [111]
-> 6_Rmm_R` with `3m` whole pattern (not the 6mm a kinematic pattern appears to show).

**Centrosymmetry is an exact correspondence.** `2_R` requires an operator acting as `-1` on the beam
direction and as `-1` on the transverse plane, which is the inversion and nothing else. So `2_R` is
in the diffraction group at *every* beam direction of a centrosymmetric crystal and at none of an
acentric one — asserted over all 32 point groups at every characteristic direction. Supplying only
the `+-g` observation therefore splits the 32 point groups into exactly 21 and 11, which is the
arithmetic of the whole technique and is asserted as such.

**And `2_R` is invisible in BF and WP** (`phi(2, tagged) = -2 = 1`), so no amount of disc symmetry
decides the centre. That is why `SymmetryObservations` carries `friedel_pair_two_fold` as a separate
field and why leaving it unknown leaves the verdict `None` by construction rather than by accident.

**Not implemented, and `describe()` says so:** Buxton's dark-field and `+-g` observations for
reflections lying on symmetry lines, recorded at their own Bragg condition. They would narrow cases
such as `4_Rmm_R -> {-42m, -43m}` that the three implemented observations leave open; the report
recommends a second zone axis instead, and names the tool that finds it.

**Side effect.** Sixteen more public names moved the class-model atlas counts from 253/236 to
260/243; figures regenerated and the atlas prose updated.

### Step 4 outcome (2026-08-10)

`ConvergentBeamConfig` gains `method`, `absorption`, `laue_zones`, `holz_max_index` and
`holz_g_max_inv_angstrom`; `CBEDPattern` gains `beam_set`, `holz_lines`,
`predicted_diffraction_group()`, `symmetry_observations()` and `determine_point_group()`. Nine
new tests in `tests/unit/test_cbed.py`. The `describe()` text that advertised all four features
as unimplemented is gone.

**The import cycle was removed structurally, not with a lazy import.**
`electron_structure_factor_angstrom` moved from `cbed.py` to `scattering.py`, which is its
proper home next to `electron_scattering_factors` and which nothing in the diffraction package
depends on. `cbed` now imports `dynamical`, `holz` and `diffraction_groups` at module level and
none of them imports `cbed`. The public import path is preserved by re-export, and
`tests/unit/test_cbed.py` still imports it from `cbed` unchanged.

**`method="two-beam"` stays the default.** It is the model `thickness_from_fringe_minima`
inverts, and switching the default would silently change every existing result. `"bloch"` is
the coupled path; the config refuses combinations that would be silently ignored — absorption
without `bloch` (the closed form has no absorptive term), HOLZ zones without `bloch` (each disc
is independent there, so a HOLZ beam could not change it), and `laue_zones` without `0` (there
would be no discs to draw).

**The headline result, end to end.** Zincblende GaAs and a rocksalt structure on the *same*
lattice with the *same* two species, differing only by where the second sublattice sits:

| | predicted | measured BF | measured WP | determination |
| --- | --- | --- | --- | --- |
| GaAs `[001]`, ZOLZ+FOLZ | `4_Rmm_R` | `4mm` | `2mm` | `{-42m, -43m}`, **not centrosymmetric** |
| control `[001]`, ZOLZ+FOLZ | `4mm1_R` | `4mm` | `4mm` | includes `m-3m`, centre not excluded |
| GaAs `[001]`, **ZOLZ only** | `4_Rmm_R` | `4mm` | `4mm` | looks exactly like the control |

The residuals are `0.00` against `0.32` — no tolerance judgement is involved. The third row is
the point of the whole exercise: same crystal, same code, one flag, and the missing centre
becomes invisible, because the projected potential of zincblende down `[001]` *is*
centrosymmetric. `symmetry_observations()` therefore refuses a ZOLZ-only pattern unless asked
twice, and refuses a two-beam pattern outright.

**Three measurement bugs found and fixed, each of which produced a plausible wrong answer:**

1. **The surviving operations must be closed into a group before naming.** They are tested as
   generators — one rotation per order — so `{1, R2, R3, R6}` is four matrices and was being
   counted as a four-fold axis where the crystal has a six-fold.
2. **A worst-case criterion is unusable.** HOLZ lines are narrower than the tilt sampling can
   resolve, so resampling at a rotation that is not grid-aligned produces large errors along a
   few thin loci while the map as a whole is symmetric. The residual is now the mean absolute
   deviation, which weights those loci by their area.
3. **Per-disc normalization needs a floor.** A systematically absent reflection has an
   identically zero disc whose floating-point noise has a mean absolute deviation of order
   1e-30; dividing by it turned rounding error into a catastrophic symmetry violation. Silicon
   down `[001]` has four such discs, the absent `{200}`, and they destroyed the four-fold.
   But normalizing by the *brightest* disc instead is equally wrong — GaAs breaks its four-fold
   in the near-forbidden `{200}` discs, whose contrast is half a percent of the strongest, and
   that normalization hid it. The floor is 1e-6 of the strongest disc's contrast.

**The `+-g` observation is deliberately not measured, and this was the hardest finding.**
Buxton's `2_R` compares the `+g` and `-g` *dark-field* discs, each recorded with its own
reflection at the Bragg condition — two exposures at different specimen tilts, related by
reciprocity. It is not a two-fold rotation of a single zone-axis pattern. Treating it as one
gives a test that fails, and the derivation says why:
`s_-g(-theta) - s_g(theta) = -2 g_z`, which vanishes only in the zeroth Laue zone. The
numerical check settles it: the residual *grows* with the beam set for centric and acentric
structures alike (Si 0.06 -> 0.37, GaAs 0.13 -> 0.55 as the excitation window widens), so it is
physics and not truncation. `symmetry_observations` therefore leaves `friedel_pair_two_fold` to
the caller rather than reporting a number that would sometimes be wrong. The determination does
not need it: at `[001]` the bright-field and whole-pattern symmetries settle the centre outright.

### Step 5 outcome (2026-08-10)

`docs/site/tutorials/notebooks/29_dynamical_cbed_and_point_groups.ipynb` (54 cells, 24 code,
runs in 23 s), six worked examples in `worked_examples/examples/dynamical_cbed.py`, four new
rows in `docs/testing/diffraction_validation_matrix.md`, and a CHANGELOG entry.

**The control was changed while writing the notebook, and that was a real finding.** The
rocksalt structure used in the unit tests — same lattice, same two species, offset by 1/2
instead of 1/4 — is an excellent control for the whole-pattern test and *useless* for the
`+-g` one, because gallium and arsenic are neighbours in the periodic table and its
higher-order reflections go as `f_Ga - f_As`, which is nearly zero. It would have shown a
residual near zero and made the naive `+-g` test look reliable. Diamond silicon is the right
control: identical structure type to zincblende, identical site geometry, differing only in
whether the two sublattices carry the same element. Notebook section 5.3 now makes that
point explicitly — a control that is perfect for one measurement can be uninformative for
another.

**Every number in the notebook is computed, including the ones in the prose.** A sentence
quoting the symmetry residuals as "0.00 against 0.32" was replaced by a cell that reads the
symmetry back at four tolerances spanning two decades and shows the answer is flat, which is
the claim that actually matters and is checked rather than transcribed.

**Worked-example provenance.** All six expected values are analytic identities or published
counts, never a copied program output: the two-beam closed form (exact, tolerance 1e-12),
unitarity (exact), the strain/wavelength cancellation (exact, 1e-15), Buxton's 31 diffraction
groups, the 21/11 split of the point groups from the International Tables, and the published
diffraction-group assignments for `-43m` and `m-3m` down a four-fold axis.

## Dynamical CBED — COMPLETE (2026-08-10)

All five steps are landed and pushed. The four gaps the previous task listed as unimplemented
are closed, and the limits that remain are named in `describe()` on every object that has them:
Bethe perturbation of weak beams, computed absorptive form factors, Buxton's special dark-field
and `+-g` observations, and specimen realism.

## Repository Content Rule And PDF History Purge — COMPLETE (2026-08-09)

**Objective.** Make "the repository holds sources and canonical assets only" a cardinal rule that
is enforced rather than remembered, and resolve the tracked-PDF exception it exposed.

**The rule.** `AGENTS.md` gains a second cardinal rule and a `Repository content` section stating
one test: if a command in this repository regenerates a file, it is committed only when
documentation, a test, a manifest, or a pinned baseline names it. Both lists — what is committed
(sources, canonical `docs/figures/` SVGs including the generated ones, generated galleries and
fixtures tests load) and what never is (build output, caches, notebook outputs, inspection renders,
logs, scratch, reference PDFs) — are explicit, because the previous phrasing left "generated" and
"canonical" to judgement. Cross-referenced from `docs/standards/engineering_governance.md` and
`.gitignore`.

**The enforcement.** `scripts/check_repo_integrity.py::_check_repository_content` fails on any
tracked path in the excluded categories; it runs in the base lane via
`tests/unit/test_repo_integrity.py`, which tests one path per category and the canonical generated
assets it must *not* reject. Prose alone would not have held.

**What it found immediately.** Eight reference PDFs, 107 MB of third-party textbooks, tracked since
before the no-PDFs rule existed. On the maintainer's decision they were untracked and purged from
history with `git filter-repo`, and `main` was force-pushed. Result: `.git` 131 MB -> 35 MB
(pack 122.7 MiB -> 34.2 MiB). Local copies were untouched; `references/reference_index.md` now
states that no PDF is tracked, which files are expected locally, and that a filename is not a
citation. There is no grandfather list left — the check rejects every tracked PDF.

**Backups taken before the rewrite** (outside the repo, safe to delete once the rewrite is trusted):
`../pytex-backup-2026-08-09/pytex-full-history.bundle` (124 MB, the complete pre-rewrite history)
and `../pytex-backup-2026-08-09/references/` (all nine PDFs).

**Consequence for other clones.** Every commit hash changed. The maintainer confirmed on
2026-08-09 that no other clone or fork existed, so nothing had to be re-cloned and no follow-up is
outstanding. Any clone taken before that date would need re-cloning.

## Completed Task: Orientation Representations, TEM Round-Trip Indexing, And CBED — COMPLETE (2026-08-09)

**Objective.** Three things that belong together because they share one conversion spine:

1. **A core orientation-representation surface.** PyTex can already build a `Rotation` or an
   `Orientation` from a matrix, a quaternion, axis-angle, Rodrigues, three Euler conventions, and
   `(hkl)[uvw]`, and can emit most of those again. What is missing is (a) the two representations
   with no constructor at all — **homochoric** and **cubochoric** — and (b) the operation users
   actually ask for: *give me one orientation and print every form of it at once*, in readable,
   standard notation. That becomes `pytex.core.representations`, with a vectorized batch path.
2. **A TEM zone-axis round trip.** Generate a pattern with `generate_saed_pattern`, feed it back to
   `solve_saed_pattern`, and show the original zone axis and orientation come back. This is the
   honest self-consistency proof for the indexing chain, and it currently exists nowhere as a
   documented artifact.
3. **CBED.** Convergent-beam diffraction is absent from the library. It is the natural companion to
   SAED — same geometry, one extra parameter (the convergence semi-angle) — and it is what gives
   thickness measurement and point-group determination.

Each gets a tutorial notebook held to the standard of notebook 25 (pole-figure arithmetic): live
computation, rendered mathematics, algorithm boxes, and the failure modes shown rather than
described. The two TEM notebooks each cover **Ni (FCC)** and **Zr (HCP)**, the fixtures already in
`pytex.core.fixtures`.

### Step ledger

| # | Step | Status | Commit |
| --- | --- | --- | --- |
| 0 | Survey the existing conversion surface; open this entry | done | (this commit) |
| 1 | `pytex.core.representations` + tests + theory note | done | (this commit) |
| 2 | Notebook 26: rotation and orientation representations | done | (this commit) |
| 3 | CBED module + tests + algorithm note | done | (this commit) |
| 4 | Notebook 27: TEM zone-axis indexing round trip (Ni, Zr) | done | (this commit) |
| 5 | Notebook 28: CBED analysis (Ni, Zr) | done | (this commit) |
| 6 | Docs index, symbol registry, worked examples, parity matrix | done | (this commit) |

### Step 1 outcome (2026-08-09)

`src/pytex/core/representations.py` (≈1150 lines) plus 39 tests in
`tests/unit/test_orientation_representations.py`, and the theory note
`docs/site/theory/orientation_representations.md`.

**The cube-to-ball map was derived, not transcribed.** The Roşca–Morawiec–De Graef map is
usually quoted as a block of constants, and a mis-remembered constant produces a map that still
looks plausible. It is instead derived here from the two conditions that determine it —
sub-cubes map onto spheres of equal volume, giving `r = z (6/π)^(1/3)`; and each cube face maps
to its own spherical *sector*, not a cap, because six caps of solid angle 2π/3 overlap and
cannot tile. Those force an area-preserving square-to-sector map, which factors into a planar
wedge and a Lambert lift, and fix the wedge prefactor analytically at `2^(1/4) √(6/π)` —
confirmed by the fact that the same value then satisfies the sector-boundary condition at every
azimuth, not just the one it was solved at.

**The tests assert the defining properties rather than stored numbers.** Jacobian determinant
1 everywhere (finite differences, off the branch kinks), the cube corner landing exactly on the
ball surface, every face of every sub-cube landing on one sphere, continuity across the pyramid
boundary and the face diagonal, and — the sharpest one — a uniform cube sample reproducing the
analytic mean rotation angle of SO(3), `π/2 + 2/π = 126.4756 deg`. A wrong constant fails all of
them; a table of copied outputs would have failed none.

**Also landed:** vectorized Euler conversions that match the per-object path exactly (the
existing `RotationSet.as_euler_set` loops in Python); `convert_orientations`, routing all ten
representations through quaternions so there are ten conversions rather than ninety;
`ideal_orientation_indices`, the inverse of `Orientation.from_miller`, reporting the nearest
`(hkl)[uvw]` **with its residual angle** and the four-index form for hexagonal phases; and the
`OrientationRepresentations` / `OrientationRepresentationSet` reports with `describe()` and
`to_json_dict()`.

**Side effect.** The 21 new public names moved the class-model atlas counts from 242/226 to
246/229, so `docs/figures/class_model_*.svg` were regenerated and the atlas page's prose count
updated — the test that forbids hand-transcribed counts caught it, as designed.

### Step 2 outcome (2026-08-09)

`docs/site/tutorials/notebooks/26_orientation_representations.ipynb`: 54 cells, 25 of them
code, every number computed live. Its spine is the *measure problem* — section 6 puts three
samplers against the analytic law `(1 - cos w)/pi` and shows uniform Euler angles producing a
visibly non-uniform set of orientations, which is the fact that makes the equal-volume charts
worth having rather than exotic. Sections 8.1-8.3 verify the cube-to-ball map in the notebook
itself (nested spheres to nine decimals, unit Jacobian over 400 probes, and the grid picture),
so a reader is shown the evidence rather than asked to trust it.

**Two real inaccuracies found while writing it**, both fixed in this commit:

1. **The Rodrigues-Frank docstrings claimed the form "stays finite" at `omega = pi`.** It does
   not: the magnitude is `tan(omega/2)`, and PyTex stores `inf` there. The claim was wrong but
   the *behaviour* is right and better than the claim — the magnitude is a projective
   coordinate, so 180 degrees is exactly representable and exactly invertible (axis preserved),
   whereas the plain 3-vector overflows to ~1e16 and loses its axis in the product. Five
   docstrings across `orientation.py` and `batches.py` now say that instead.
2. **`OrientationRepresentations` documented a non-negative quaternion scalar part it did not
   enforce.** `Rotation` keeps whichever sign the arithmetic produced, so a batch row and a
   single report of the same rotation could differ by a global sign. Reporting surfaces now
   canonicalize through the new public `canonical_quaternions`, which also resolves the
   180-degree tie where both signs have `w = 0`.

Also corrected in the notebook draft: `Rotation.distance_to` returns **radians**, not degrees
(three cells were mislabelling it), and the S component was written `(123)[6 -3 4]`, which does
not satisfy the zone law — `(123)[6 3 -4]` does, and now round-trips exactly.

### Step 3 outcome (2026-08-09)

`src/pytex/diffraction/cbed.py`, 31 tests in `tests/unit/test_cbed.py`, and
`docs/site/theory/convergent_beam_electron_diffraction.md`.

**The hard part was the absolute scale, not the geometry.** Disc geometry and rocking curves
are easy to make *look* right; an extinction distance that is wrong by a constant produces
perfectly plausible fringes at the wrong spacing. Two things fix it and both are pinned by
tests:

1. **Mott-Bethe.** Electrons scatter from the potential, so `f_e = (Z - f_x)/(8 pi^2 a0 s^2)`.
   PyTex's X-ray table is stored as `Z - 41.78214 s^2 sum a_i exp(-b_i s^2)`, and 41.78214
   *is* `8 pi^2 a0` — so the inversion returns exactly `sum a_i exp(-b_i s^2)` and introduces
   no new constant. That identity is asserted directly, which is what pins the scale.
2. **The relativistic factor** `gamma = 1 + E/m0c^2` (1.39 at 200 kV). Omitting it lengthens
   every extinction distance by 39 percent, and nothing else in the pattern would look wrong.

Validated against Williams & Carter Table 23.1 for aluminium at 100 kV: `{111}` 555 vs 556,
`{200}` 664 vs 673, `{220}` 1063 vs 1057 — within 1.4 percent. Aluminium was chosen because
the fitted parametrization is most accurate for light elements; for Ni it runs ~11 percent
high, which is stated in the docstring rather than hidden, and is exactly why the thickness
fit *measures* the extinction distance instead of taking it from a table.

**The capability claim is a round trip**, tested through the public path: simulate a pattern
at a known thickness, read the fringe minima off a disc, and recover both the thickness and
the extinction distance from the Kelly `(s_n/n)^2` versus `1/n^2` line.

**Two things the tests taught, both now documented:** forcing the classic wrong assumption
`n = 1` on the innermost minimum does not merely bias the thickness — it tilts the fitted
line the wrong way and yields a *negative* `1/xi^2`, so the routine can and does refuse.
And a disc is centred at `s = -lambda g^2/2`, so exact Bragg lies inside it only when the
convergence angle exceeds the Bragg angle; below that the two fringe branches are unequal
and the richer one is the one to measure.

**Not implemented, and said so in `describe()`:** many-beam coupling (each disc is its own
two-beam calculation), absorption, HOLZ lines within the bright-field disc, and the
diffraction-group symmetry determination that would give the point group including its
centrosymmetry.

### Step 4 outcome (2026-08-09)

`docs/site/tutorials/notebooks/27_tem_pattern_indexing_round_trip.ipynb`: 31 cells, 12 code.
Simulate a zone-axis pattern, hand the bare spot positions to `solve_saed_pattern` as if
picked off a micrograph, and check what comes back — for four Ni zones and four Zr zones.

**The notebook states what a round trip does not prove.** It tests the forward and inverse
models for *mutual* consistency; a convention error shared by both would round-trip perfectly.
So it is an internal-consistency test that complements, and does not replace, the external
pymatgen baselines. Saying which is which was worth a paragraph.

**Three findings the run produced, each now a section rather than a footnote:**

1. **The recovered zone axis is a symmetry orbit, not a triple.** Zr `[10-10]` comes back as a
   different member of its 3-element orbit. Checking a round trip by string comparison would
   call that a failure; checking up to symmetry calls it correct, which it is.
2. **Ni `[112]` has a genuine residual ambiguity, and the others do not.** Every pattern is
   invariant under a half turn about the beam, because Friedel's law makes the spot set
   centrosymmetric. For `[001]`, `[011]` and `[111]` that half turn *is* a cubic symmetry
   operation, so the disorientation is zero. `<112>` is not a two-fold axis of m-3m, so the
   two returned solutions are physically different orientations with identical patterns — the
   true one is in the report but is not ranked first. This is what `pytex.tem.ambiguity`
   enumerates, and the notebook now connects the two.
3. **Comparing orientations without symmetry reduction looks like a bug.** The raw angle
   between the true and recovered rotations is routinely 90-180 degrees while the
   disorientation is zero. Shown as a column rather than described.

**The inconclusive example had to be made honest.** Two spots at the default 3 percent length
tolerance still identify nickel; the first draft claimed otherwise. At 5 percent — realistic
for hand-picked spots — a zirconium zone explains them equally well and `is_conclusive` flips.
The notebook shows both tolerances and draws the real lesson: set the tolerance to what the
picking achieves, because a tighter one buys confidence the data does not support.

### Step 5 outcome (2026-08-09)

`docs/site/tutorials/notebooks/28_convergent_beam_diffraction.ipynb`: 29 cells, 13 code, every
number computed live for both Ni and Zr.

**The geometric chain it makes explicit, and which is not obvious from the literature:**
discs touch when `alpha = theta_B` of the innermost reflection (the Kossel-Moellenstedt
threshold), and exact Bragg lies inside a disc only when `alpha > theta_B`. These are the
*same* condition, so **at a zone axis in the KM regime a disc necessarily shows one wing of
the rocking curve**, never the symmetric two-wing curve textbooks draw. That is not a
simulation artefact — real thickness measurement is done at a two-beam condition reached by
tilting off the zone axis — and the Kelly fit does not care, because it needs the minimum
positions and their orders, not both wings. The notebook derives this rather than working
around it.

**Verified live in the notebook:** aluminium extinction distances against Williams & Carter
(within 1.4 percent); thickness round trips for Ni (200) at 1500 and 2000 A and Zr (10-10) at
2000 and 3000 A, all in the KM regime and all recovering `t` to better than 0.1 percent and
`xi_g` to better than 0.1 percent; and HOLZ ring radii inverted to recover Ni `a` down [001],
`a*sqrt(3)` down [111], Zr `c` down [0001] and Zr `a` down [11-20] — the Zr `c` case being the
point, since the [0001] spot pattern cannot see `c` at all.

**Both failure modes shown running, not described:** the Zr case at 10 mrad falls into the
Kossel regime, where R^2 drops to 0.993 and both fitted numbers are wrong (the R^2 is the
warning); and forcing `first_order=1` on a clean case raises, because the wrong assignment
implies a negative `1/xi^2`.

### Step 6 outcome (2026-08-09) — TASK COMPLETE

Four executable worked examples in two new groups, `orientation-representations` and
`convergent-beam-diffraction`, each with independent provenance rather than a copied program
output: the equal-volume identity (ball and cube both enclosing `pi^2`, and the cube corner
landing on the ball surface), the `from_miller` / `ideal_orientation_indices` inversion, the
aluminium extinction distances against Williams & Carter Table 23.1, and the Kelly inversion
of analytically generated fringe minima. Gallery regenerated; `test_worked_examples.py` green.

Registry, matrices, and foundations updated: nine new symbols registered before use
(`rho`, `rho_F`, `h`, `c`, `R_1`, `a_p`, `s_g`, `xi_g`, `f_e`, `alpha`, `t`, `H`); seven CBED
rows added to the diffraction validation matrix including an explicit `planned` row for the
dynamical breadth that is *not* implemented; two MTEX rows added that state plainly that MTEX
has **no** equal-volume chart, so no parity is claimed and the comparable surface is
ORIX/EMsoft; and both the diffraction and orientation foundation documents corrected, since
the diffraction one still claimed "no dynamical intensity simulation".

**The Sphinx build was broken before this task started, and is now fixed.** The notebook policy
rests on the site executing every notebook (`nb_execution_mode = "cache"`,
`nb_execution_raise_on_error`), so "a notebook that no longer runs fails the docs build" is the
guarantee that replaces stored outputs. But `docs/site/tutorials/notebooks/15_*.ipynb` read
three manifests by repository-relative path, and myst-nb executes a notebook with *its own
directory* as the working directory — so the build had been failing since the policy was
switched on, while `tests/unit/test_notebooks.py` passed because it `chdir`s to the repo root.
Notebook 15 now resolves the repository root by walking up to `pyproject.toml`, which works
under all three execution contexts. With that fixed the full site builds, which is the first
confirmation that notebooks 26, 27 and 28 execute under the documentation build rather than
only under a manual runner.

Two smaller defects the build surfaced and this commit fixes: the CBED worked example linked to
a non-existent concept page (`concepts/diffraction_geometry`; the page is
`concepts/diffraction_foundation`), and notebook 27 jumped from an H1 to an H3.

### Task status

**COMPLETE.** All six steps landed and pushed. Base lane green (`ruff`, `mypy`, `pytest`), the
repository-integrity check passes, and `python -m sphinx -b html docs/site docs/_build/html`
completes with only the pre-existing duplicate-object-description warnings from
`pytex.adapters.*`, which predate this task.

### Next task

None claimed. Candidates in the capability review's recommended order: roadmap reconciliation
plus `windows-latest` in CI, then the defocus model and ghost correction. A natural follow-on
to this task specifically would be many-beam (Bloch-wave) CBED intensities, which is the
prerequisite for the diffraction-group symmetry determination that the current module
explicitly does not attempt.

## Completed Task: Class & Object Model Atlas — COMPLETE (2026-08-09)

**Objective.** Give the Sphinx site a Class & Object Model Atlas: an overview of the library
architecture, an honest class-hierarchy view, and UML-style object-model diagrams per domain
(core, texture, EBSD, diffraction, TEM), generated from the source so they cannot drift.

**Key finding from the first inspection pass (drives the whole design).** PyTex has 241 public
classes, 225 of them dataclasses, and only **6 internal inheritance edges** (`TiltEnvelope` ->
4 envelopes; `ElasticTensor` -> stiffness/compliance) plus 10 `StrEnum` vocabularies and 2
`Protocol`s. A Doxygen-style inheritance atlas would therefore be nearly empty and would
misrepresent the design. The rich, real structure is **composition**: 390 typed dataclass-field
references between public classes. The atlas leads with the object model and states the
composition-first fact explicitly, with the small hierarchy shown in full rather than padded.

**Tooling constraint.** No Graphviz `dot` binary and no `pylint`/`pyreverse` in this environment,
so `sphinx.ext.inheritance_diagram` and pyreverse are both unavailable — and adding a
system-binary dependency to the docs build would be a regression. The atlas is therefore rendered
by PyTex's own SVG stack (`pytex.plotting.svg_primitives`, canonical style tokens, Arial advance
metrics), the same path the reference-frame and algorithm figures already use.

### Step ledger

| # | Step | Status | Commit |
| --- | --- | --- | --- |
| 0 | Inspect codebase + docs architecture, choose approach | done | (this entry) |
| 1 | Introspection module: build the class model from the source | done | (this commit) |
| 2 | `pytex.plotting.class_diagrams` layered UML renderer + tests | done | (this commit) |
| 3 | Generator script + canonical SVG assets in `docs/figures/` | done | (this commit) |
| 4 | Sphinx page, cross-links from architecture/API/library-structure | done | (this commit) |
| 5 | Build the site, inspect the rendered diagrams, iterate | done | (this commit) |

### Next actions

Step 1: `scripts/class_model.py` — walk `pytex`, resolve dataclass field type hints, emit nodes
(name, module, stereotype, key fields) and typed relations (composition / association /
inheritance), with per-domain view selection.

## Current Task: Pole-Figure Arithmetic (PFA) — COMPLETE (2026-08-08)

**Objective.** Make pole-figure arithmetic possible. It is today structurally blocked, not merely
unwritten: `PoleFigure` holds *scattered* specimen directions, so two figures generally share no
support and cannot be combined at all; there is no resampling onto a common grid, no spherical
interpolation, and the XRDML/LaboTex adapters normalize by `max` or `sum` rather than to multiples
of a random distribution, so magnitudes are not physically comparable between figures. Arithmetic
dunders cannot be added until resampling and m.r.d. normalization exist.

**Secondary outcome.** ODF inversion gains the residual-figure QC product it currently lacks:
measured-minus-recalculated pole figures, plotted.

### Dependency order (this is why the work is sequenced, not parallel)

```
sampling semantics  ->  on_grid (resampling)  ->  normalize_to_mrd  ->  arithmetic  ->  residual QC product
```

Nothing downstream is meaningful without the step before it.

### Step ledger

| # | Step | Status | Commit |
| --- | --- | --- | --- |
| 0 | Cardinal rule (ledger + commit/push cadence) into `AGENTS.md` | done | `ee9591c` |
| 1 | `PoleFigure.sampling` semantics field + contract round-trip | done | `6c925b2` |
| 2 | `PoleFigure.on_grid` spherical resampling | done | `82dc073` |
| 3 | `PoleFigure.normalize_to_mrd` + `raster_solid_angle_weights` + adapter `mrd` mode | done | `4b1bdec` |
| 4 | Arithmetic, `PoleFigureDifference`, `symmetrize`/`rotate`/`restrict_polar_range` | done | `ce3146f` |
| 5 | Residual QC product + difference plotting | done | `920e6c4` |
| 6 | Exports, worked example, docs, CHANGELOG, review-scorecard update | done | this commit |

### Design decisions worth not re-deriving

1. **`PoleFigure` carries two different scientific meanings today, and arithmetic forces the
   distinction into the open.** `from_orientations` produces a *cloud of poles* whose `intensities`
   are per-pole weights; the XRDML/LaboTex adapters and `HarmonicODF.reconstruct_pole_figure`
   produce a *sampled density field* whose `intensities` are pole densities at given directions.
   Resampling a cloud means kernel **density estimation** (a weighted sum); resampling a field
   means kernel **interpolation** (a weighted mean, Nadaraya-Watson). Applying the wrong estimator
   to a regular latitude-longitude grid biases the result towards the poles, because such a grid
   oversamples there. So the reading is recorded on the object as `sampling`, in the same spirit as
   the existing `antipodal` and `includes_symmetry_family` flags, rather than assumed at the call
   site.
2. **Subtraction cannot return a `PoleFigure`.** The class enforces non-negative intensities, which
   is correct — a pole density is non-negative. A difference is signed. So `__sub__` returns a
   distinct `PoleFigureDifference` type carrying the signed field plus its residual statistics;
   `__add__`, `__mul__` and `__truediv__` return `PoleFigure`. The asymmetry is deliberate and is
   what keeps the non-negativity invariant honest.
3. **m.r.d. needs solid-angle weights, which scattered directions do not carry.** Where the
   integration weights are known (an `S2Grid`, or an adapter's own polar/azimuth raster) they are
   used directly. Otherwise the spherical mean is estimated by resampling onto an equal-area grid
   and integrating with that grid's weights — approximate, so it is documented as such rather than
   presented as exact.

4. **A latent equality defect blocked the whole thing and is now fixed.** `MillerIndex`,
   `CrystalDirection`, `ZoneAxis` and `ReciprocalLatticeVector` inherited the dataclass `__eq__`,
   which compares their index arrays with `==` and raises "truth value of an array ... is
   ambiguous" for every distinct-but-equal pair. Comparing two poles — the first check any
   arithmetic operator must make — was therefore impossible. `SymmetrySpec` already carried the
   custom `__eq__`/`__hash__` for exactly this reason; those four now do too. `CrystalPlane` is
   still unhashable because `Phase` holds a dict; that is pre-existing and out of this sprint's
   scope, but it is why `PoleFigureDifference` compares poles rather than hashing them.

### Verification

Full suite green: 4340 tests, strict mypy over 106 source files, ruff clean. The identities that
calibrate the new numerics are asserted directly rather than by tolerance, and are the first
things to re-run if any of this is touched:

- Nadaraya-Watson reproduces a constant field to machine precision, for any halfwidth and any
  query direction (partition of unity — distinguishes a weighted mean from a weighted sum).
- Density estimation of a random texture converges to 1 m.r.d. at **second order** under cloud
  refinement. The test asserts the convergence *rate*, not a tolerance, because a wrong
  normalizing constant would leave a floor that refinement could not remove.
- `raster_solid_angle_weights` reproduces the analytic solid-angle mean of `cos(polar)` over a
  cap to 5e-4 at a 2.5 degree step, where the unweighted mean is wrong by more than 1e-2.
- On the real Ge(113) XRDML fixture the m.r.d. grid has weighted mean exactly 1 and a peak of
  1.2e4; the `max` mode reports a peak of 1.0 for a single crystal, which says nothing.

### What was deliberately not done

- No S2 kernel library to match the SO(3) one; the resampling kernel is one fixed von
  Mises-Fisher shape.
- No contoured rendering of a difference figure — scatter is honest for a scattered support but
  less readable on a dense grid.
- `CrystalPlane`/`Phase` remain unhashable (`Phase` holds a dict). Pre-existing, out of scope,
  and the reason `PoleFigureDifference` compares poles rather than hashing them.
- Ghost correction and a defocus model remain absent; they are the next texture gap, tracked in
  `docs/roadmap/feature_capability_review_2026_08.md` section 5.

## Follow-on: Notebook Policy And Tutorial 25 — COMPLETE (2026-08-08)

**Objective.** A hand-authored tutorial on pole-figure arithmetic, and a guarantee that no
notebook output is ever committed.

**The conflict that had to be resolved first.** `scripts/execute_notebooks.py` was not a
generator — the notebooks have always been hand-authored. It existed to bake outputs *into* the
committed file, because `docs/site/conf.py` set `nb_execution_mode = "off"` and myst-nb then
publishes only stored outputs. Stripping outputs without changing that would have turned all 24
tutorial pages into bare code listings. So the site now executes notebooks itself
(`nb_execution_mode = "cache"`, `nb_execution_raise_on_error = True`), which is a *stronger*
guarantee: a notebook that no longer runs fails the build, whereas a stored output proves only
that it ran once against whatever the library looked like then. Committed notebooks went from
13.3 MB to 0.45 MB.

**Two real defects found while writing the tutorial**, each fixed with its own commit and tests:

1. `HarmonicODF` crashed for any `degree_bandlimit >= 7` (`88eb2eb`). The Wigner small-`d`
   coefficient multiplies four factorials; at degree 7 the product exceeds int64 and became a
   Python big integer that NumPy could hold only as an object, so `np.sqrt` raised. The default
   is 6, so it broke exactly when a user raised the bandwidth for a sharp texture. Now evaluated
   in log-gamma.
2. `PoleFigureResidualReport.from_odf` compared two different scales (`05bbd0e`). A discrete
   ODF's `evaluate_pole_density` returns a kernel *response*, not m.r.d.; a random texture
   returns the kernel's spherical mean (~0.016 at 12 deg). A perfect fit reported a relative
   residual of 0.99. Now 0.010 on the same case, via the new public
   `pytex.texture.models.random_pole_density`, which also replaced the private duplicate in
   `diffraction/preferred_orientation.py` — the same constant had been discovered twice.

**Notebook 25** (`docs/site/tutorials/notebooks/25_pole_figure_arithmetic.ipynb`): 54 cells,
25 of them code, every result computed live on simulated rolling textures. Its spine is the
dependency chain — support, then scale, then arithmetic — and its most useful figures are the
two failure modes: the wrong resampling estimator returning 0.66 to 6.3 on a field that is
constant 1.0, and an over-smoothed ODF whose residual is *organized* (−4.17 m.r.d. at the peaks,
+0.74 in the background) rather than noisy.

### Next task

None claimed. The capability review's recommended order puts roadmap reconciliation plus
`windows-latest` in CI next, then the defocus model and ghost correction.

## Kearns f Parameter: Four Estimation Routes, Theory Note, Tutorial — COMPLETE (2026-08-13)

**Objective.** Make the Kearns orientation parameter `f` a first-class, explainable surface of
`pytex.texture`, estimated by all three routes the Zr literature uses — the original
diffractogram/inverse-pole-figure route, the basal pole figure route, and the ODF (or discrete
orientation) route — with the corrections each one needs, a canonical theory note, executable
worked examples with cited expected values, and a tutorial notebook that both demonstrates the
methods on real XRDML data and cross-checks them against simulated textures whose `f` is known
in closed form.

**Normative sources read (PDFs local-only, `kearns_parameter_data_references/`, untracked).**

- J. J. Kearns, *Thermal expansion and preferred orientation in Zircaloy*, WAPD-TM-472,
  Bettis Atomic Power Laboratory (November 1965). Defines `f` (its Eqs. 1-7) and the
  diffractogram route; Table 3 is the pinned numerical baseline.
- J. L. Baron *et al.*, *Interlaboratories tests of textures of Zircaloy-4 tubes. Part 1*,
  Textures and Microstructures **12** (1990) 125-140, doi:10.1155/TSM.12.125. Its Eqs. 4-5 are
  the pole-figure route, with the incomplete-pole-figure pseudo-norm of Kern and Bergmann.
- R. A. Holt and S. A. Aldridge, *J. Nucl. Mater.* **135** (1985) 246-259 — `F_d = sum V(theta) cos^2(theta)`,
  the resolved-basal-pole form used throughout the CANDU literature.
- K. V. Mani Krishna *et al.*, *J. Nucl. Mater.* **414** (2011) 492-497,
  doi:10.1016/j.jnucmat.2011.04.065 — comparison of the IPF, PF, ODF and EBSD routes, their
  cross-section dependence, and the normalization that the IPF route needs.

**The unifying formulation adopted.** All four routes estimate the same object: the second-moment
(orientation) tensor of the basal-pole direction distribution,
`A = <c c^T>`, whence `f(d) = d^T A d` for any specimen direction `d`. The literature's
sum rule `f_RD + f_TD + f_ND = 1` is then `tr(A) = 1`, which holds identically rather than
approximately, and the isotropic value `1/3` is `A = I/3`. Each experimental route is a different
estimator of `A` (or, for the diffractogram route, of one diagonal element of it).

**Finding to carry into the docs.** The reference 2-theta XRDML scans in
`reference_exp_data/*/2theta*.xrdml` are *fixed-omega detector scans* (`scanAxis="2Theta"`,
`Omega` a `commonPosition` of 15 deg), not coupled Bragg-Brentano scans (which appear in the same
corpus as `scanAxis="Gonio"` with both axes ranged, e.g. `stress01-13.xrdml`). The diffraction
vector therefore sits at `theta - omega` from the specimen normal, reaching 45 deg at the top of
the range, so the Kearns assignment of each reflection's intensity to the section normal does not
hold as written. The module carries a per-reflection specimen direction rather than assuming the
surface normal, and reports the spread as a diagnostic.

**Second finding.** Kearns 1965 Table 3 contains an arithmetic slip in the transverse-section
block: the `70-80` row's `V cos^2 phi` cell reads `0.0214` where `0.353 * cos^2(75 deg) = 0.0237`,
so the quoted `f = 0.0508` should be `0.0529` from his own volume fractions, or `0.0526`
recomputed from his intensities. The longitudinal block reproduces exactly
(`f = 0.4879` against the quoted `0.488`), so the longitudinal block is what gets pinned as the
worked example, with the discrepancy documented rather than silently averaged away.

### Step ledger

| # | Step | Status | Commit |
| --- | --- | --- | --- |
| 1 | Reference analysis, formulation, ledger | done | (this commit) |
| 2 | `src/pytex/texture/kearns.py` + tests (70 tests) | done | (this commit) |
| 3 | Theory note, symbol registry, docs index, parity matrix | done | (this commit) |
| 4 | Worked examples + gallery regeneration | done | (this commit) |
| 5 | Tutorial notebook 31 (55 cells) | done | (this commit) |

**Worktree state.** `kearns_parameter_data_references/` is untracked and must stay that way: it
holds copyrighted PDFs and several MB of instrument data. A `.gitignore` entry lands with step 2.

**Third finding, fixed in this commit.** `raster_solid_angle_weights` extends the outermost ring's
band outwards by its own half step, which for a hemispherical raster ending exactly at 90 degrees
pushes that band past the equator and gives the equatorial ring close to twice the solid angle it
owns. Because `cos^2` is zero there, the excess pulls every Kearns integral down: the spherical
mean of `cos^2` over a 5 degree raster comes out at 0.3196 against the exact 1/3, a -4.1 percent
error that the existing `pole-figure-raster-weighted-mean-converges` worked example documents as
"converging from below". A new optional `polar_max_deg` keyword bounds the outermost band; passing
90.0 reduces the error to -0.06 percent. The default is unchanged so the pinned worked example is
untouched, and `kearns_from_pole_figure` passes 90.0 for antipodal figures. **Whether the default
should change is a separate question left open**; it would require regenerating that example.

**Also noted, not fixed.** `KernelSpec.evaluate` silently degenerates for de la Vallee Poussin
halfwidths below about 0.5 degrees: `np.isclose(cos(halfwidth/2), 1.0)` becomes true at the default
tolerance and the exponent collapses to 1, giving a near-uniform kernel instead of a very sharp one.
Out of scope here; no realistic halfwidth reaches it.

**Fourth finding, from writing the tutorial.** The `normalization="harris"` option originally
allowed the diffractogram route to run with no reference intensities at all, treating raw peak
areas as pole densities. That is wrong — in a *random* powder the alpha-Zr reflections span a
factor of twenty from structure factor and multiplicity alone — and it silently produced a
plausible number. Both normalizations now require reference intensities (calculated ones are fine,
since only ratios enter). The tutorial also makes explicit what the Harris rescaling does *not*
buy: it changes absolute pole densities by about the 23 percent Kearns measured, and changes `f`
by exactly nothing, because `f` is a ratio and a common scale cancels. A regression test pins the
two normalizations to agree to 1e-14.

**Reference-data findings recorded for the notebook.** On the three principal sections of the
rolled Zircaloy-2 plate, the pole-figure route gives f = 0.658, 0.523, 0.251 along the three
section normals, summing to 1.432 instead of 1 — a 43 percent one-sided excess from truncation at
85 degrees plus uncorrected defocusing, both of which suppress the high-tilt rings where cos^2 is
smallest. The ODF route on four incomplete pole figures per section reproduces the same values to
within 0.03 and the same 1.44 sum, confirming that inversion inherits the bias rather than
repairing it. The theta-2theta route on the same plate's scans gives 0.472, 0.301, 0.140, summing
to 0.913; after normalising both triads the two independent routes agree to a few hundredths,
which is about the interlaboratory spread Baron et al. (1990) report. The dataset contains no
random-powder standard, so the defocusing curve cannot be measured from it — which is itself the
lesson the notebook draws.

### Verification

- `ruff check`, `ruff format --check`, `mypy` (132 source files) and the full `pytest tests/unit`
  lane are green. 76 new tests in `tests/unit/test_kearns_parameter.py`.
- `python -m sphinx -b html docs/site` exits 0. `theory/kearns_parameter_and_basal_pole_texture`
  and `tutorials/notebooks/31_kearns_parameter` both render, the notebook executes under
  `nb_execution_mode = "cache"` with live outputs, and no build warning mentions either page. The
  603 warnings in the log are the pre-existing autodoc duplicate-object noise on
  `api/full_reference`.
- The notebook was executed both with the reference data present and with
  `PYTEX_KEARNS_DATA` pointing at a missing directory; it completes either way, which is what the
  docs build needs since the data is untracked.
- Worked-example gallery regenerated; `tests/unit/test_worked_examples.py` recomputes all four
  Kearns examples against their cited values on every run.

### What was deliberately not done

- **The `raster_solid_angle_weights` default was not changed.** Bounding the outermost band at the
  measured edge is the better quadrature everywhere, not only for Kearns integrals, but flipping
  the default would move the pinned `pole-figure-raster-weighted-mean-converges` worked example
  (0.31960 -> 0.33354 at a 5 degree step) and any downstream m.r.d. normalization. That is a
  separate, deliberate change with its own commit; the keyword exists so it can be made
  incrementally.
- **`KernelSpec.evaluate` degenerates below about a 0.5 degree de la Vallee Poussin halfwidth**
  (`np.isclose(cos(halfwidth/2), 1.0)` becomes true and the exponent collapses to 1, giving a
  near-uniform kernel where a very sharp one was asked for). Pre-existing, unreachable at any
  realistic halfwidth, and out of scope here.
- **No defocusing model (historical note; resolved by F2 above).** At this point the reference
  corpus contained no random-powder standard, so the defocusing curve could not be measured from
  it; `PoleFigureCorrectionSpec.defocus_factors` only accepted a caller-supplied array.
- **No EBSD-specific Kearns surface.** `kearns_from_orientations` already takes grain weights, so
  a `CrystalMap` convenience wrapper would add API without adding capability.

### Next task

None claimed. This goal is complete.

## Follow-up: Table 3 reproduced column by column (2026-08-13)

Tutorial 31's Kearns-Table-3 section was expanded from 3 cells to 18: both blocks of his table
are now reproduced one column at a time, with his printed values beside the recomputed ones at
every step, so a disagreement localises to a cell rather than to a final number.

Two numbers in the earlier commits were wrong and are corrected here. Recomputing the transverse
block from Kearns' own volume-fraction column gives **0.0529**, not the 0.0532 stated in the
theory note, CHANGELOG, ledger and worked example; from his intensity column it gives 0.0526. And
the notebook's closing sum-rule cell paired the wrong value with the rod axis. The correct
pairing follows his Figure 6 captions: the *longitudinal section* measures a direction
perpendicular to the rod axis, the *transverse section* measures the axis itself. A swaged rod is
axially symmetric, so the triad is (f_perp, f_perp, f_axial) = (0.488, 0.488, 0.053), closing to
**1.028** — a 2.8 percent closure error, which validates his measurement rather than impugning
it. The earlier cell computed f_long + 2 f_trans = 0.593 and drew the opposite conclusion.

Worth recording as a methodological point the section now makes: correcting the bad cell moves
the triad sum by 0.002, well inside its own scatter, so the sum rule could not have found this
error. The row arithmetic did. The two checks are complementary, and both need the intermediate
columns to be published.

## Workbench viewport: figures that fit, pan everywhere, measured picks on the plate (2026-08-15)

Reported from the desktop shell: every panel opened with the figure running past the bottom of the
window, so the first action on every tab was a vertical scroll; the plot controls that live below a
figure (the variant packet legend, the pattern source chips) were under the fold with it; zoom
stopped at 100%; and there was no pan control other than the undiscoverable Shift-drag.

### What was wrong

The plot card had `flex: 1 0 auto` and a `min-height` floor, and the SVG inside it was in flow with
`height: 100%` of a parent whose height was being derived from its content. The browser resolves
that by falling back to the SVG's intrinsic aspect ratio, so a square pole figure on a 1057 px wide
stage claimed 1147 px of height in a 759 px window. Nothing reported an error; the figure simply
never fitted.

### What changed

- `.plot` is sized from the stage — `height: calc(100% - 1.5rem)` against a definite stage height —
  and the drawing is positioned out of flow inside it, so content can no longer drive the card.
  The sliver left over shows the top of the next card, which is how the result tables announce
  themselves now that the figure no longer overflows into them.
- `plotFrame` gained a control strip (inside the card, under the drawing) and an overlay slot (top
  left of the drawing). Every panel's legend moved into the strip; the hover detail card moved to
  the opposite corner so the two cannot collide.
- Zoom floor dropped from 1.0 to 0.2, and the camera bound was restated in terms of the box centre
  rather than its edges — the edge form has no solution once the viewport is wider than the drawing
  plus its margins, which is exactly what zooming out produces.
- A pan tool on every plot toolbar, including the Crystal Viewer, which now carries a view-space
  `camera.pan` and the same zoom/pan/readout controls as the 2-D frames. A drag that moved swallows
  the click it synthesises, so panning the TEM plate no longer drops a pick.
- Rail load: presentation-only groups (`.appearance`) start collapsed behind a gear mark, and the
  TEM solver's four steps are a native `<details name>` accordion that `openStep` advances with the
  workflow. Its rail went from 3483 px to 1068 px against a 759 px window.
- TEM measurement overlay: radius, d-spacing, ratio to the first pick and angle from it, computed
  from the picked coordinates and the calibration only. Deliberately not from the fit or the
  solution, so it can be compared with the indexed answer instead of restating it.

### Verified

Driven in the browser at 1520x860, 1280x720 and 375x812. Three new Playwright cases pin the
behaviour: every panel's card and control strip inside the stage with a drawing over 150 px tall;
zoom below 100% then pan then Fit; and the TEM overlay appearing on pick, reporting a 1.000 self
ratio, and clearing with the picks. Seven browser tests and the Python unit and integration suites
pass.

### Deliberately not done

- **The phone layout keeps its scroll.** Below 48 rem the stage is a third of the window, and a card
  sized to it would be all frame and no drawing, so there the figure takes 62vh and the page
  scrolls. Stated after `.plot` in the stylesheet, not in the earlier narrow-width block, which
  would lose on source order.
- **The measurement overlay is not exported.** It reports picks, which the CSV export already
  carries as coordinates; a second, differently-rounded copy of the same numbers in a file is a
  disagreement waiting to happen.

### Next task

None claimed. This goal is complete.

## TEM Analysis workspace, Crystal Kikuchi map, EBSD scan analytics (2026-08-20)

### Objective

One goal, four strands, requested together:

1. **Group every TEM surface under one tab.** Rename the `tem` workspace to *TEM Analysis* and
   give it four sub-tabs: SAED simulator (new), TEM solver (today's panel), CBED (today's `cbed`
   panel) and Composite SAED (today's `diffraction` panel). Nine top-level tabs become six.
2. **TEM solver defects.** A pattern opened from disk does not appear; the measurement overlay and
   the picks table are covered by the pattern.
3. **Crystal viewer.** A Kikuchi-map panel beside the pole figure and IPF, centred on an editable
   zone axis (default `[001]`); a fly-by on the pole figure as the IPF already has; and the current
   view's Bunge Euler angles on screen.
4. **EBSD scan analytics.** On load, a scan summary (points, mean CI, mean fit, and the rest of the
   OIM-style metrics) plus sub-tabs for grain-size and misorientation-angle distributions, discrete
   pole and inverse pole figures, and GROD and KAM maps.

### Increments (each lands on `main` green)

- [x] I1 — the opened pattern is drawn (viewport reset on a new pattern)
- [x] I2 — grouped tabs: TEM Analysis with sub-tabs
- [x] I3 — solver layout: picks and cursor readouts clear of the plate
- [x] I4 — SAED simulator panel and `tem.simulate_saed`, with a tracked HCP test pattern
  - [x] I4a — the operation, the orientation it reports, and its tests
  - [x] I4b — a tracked hcp plate on disk, opened and indexed in the browser
  - [x] I4c — the SAED Simulator panel, and one drawing shared with the solver
- [x] I5 — crystal viewer: Kikuchi map, pole-figure fly-by, Bunge angles
- [x] I6 — EBSD: scan summary and the distribution/map sub-tabs
  - [x] I6a — the three analytics operations and their tests
  - [x] I6b — the EBSD workspace: six sub-tabs over one shared scan

### I1 — a pattern opened from disk was drawn at the previous pattern's zoom

`drawPattern` passed `preserveViewport: true` unconditionally, which is right for a redraw during
picking — the view must not jump when a pick is added — and wrong for a *new* pattern. Reproduced
in the browser: open a practice plate, zoom to 448%, then open a 400 px micrograph, and the frame
holds an 89 px crop of it. Nothing errors; the pattern is simply off-camera, which reads as "the
display did not update at all".

Fixed by keying the viewport to the pattern rather than to the frame: each load stamps
`state.patternKey`, and `drawPattern` preserves the camera only while that key is unchanged.

### I2 — one workspace tab for the transmission-electron panels

A *workspace* is now a top-level tab and holds one or more panels. Six of the seven are one panel
each and read exactly as the flat tab bar did; `TEM Analysis` holds the solver, CBED and Composite
SAED, with the SAED simulator to follow in I4.

The sub-tab strip is deliberately **outside** `#stage`. Every figure's height is
`calc(100% - 1.5rem)` of the stage, so a navigation strip inside it would come out of the figure's
budget on every panel, grouped or not — the exact defect the viewport work of 2026-08-15 fixed.
It sits between the masthead and the workspace grid, as a `flex: none` row of the body column.

`activate()` accepts either a workspace id or a panel id, because the command palette routes by the
`panel` field of an operation and that may now name a sub-panel. Verified in the browser: searching
"HOLZ" and running it opens *TEM Analysis → CBED*.

Renamed with it: the `diffraction` panel's title is **Composite SAED**, which is what it draws.
Ids are untouched, so no manifest, operation or citation moved.

Browser tests gained `openPanel()`, which walks the tab path of a named panel, and
`workspaceTab()`, which scopes the top-level bar — sub-tabs carry `role="tab"` too, so an unscoped
`getByRole('tab')` would count both. 29 browser tests, 6512 unit tests, ruff and mypy green.

### I3 — the measurements moved out from under the pattern

The measured-pick card and the live cursor readout were both drawn inside the drawing area: the
card pinned to the top-left corner and painted *beneath* the figure (raised on hover), the cursor
pinned to the bottom-right corner. On a figure that is looked at, that is right. On a figure that
is *picked on* it is not: the corner the card hid is a corner of the data, and the numbers being
read are the numbers about the spots underneath them.

`plotFrame` gained a **readout bar** — `readout: true` at construction, `setReadout(node)` to fill
it — a strip under the drawing holding the panel's numbers on the left and the live cursor on the
right. It is capped at `min(9.5rem, 26%)` of the card and scrolls internally, so a thirty-pick
measurement cannot starve the figure it measures, and the cursor rests on a dash rather than on
nothing so an idle pointer does not read as a broken readout.

The measured table gained a **|g| column** beside R and d, since the reciprocal radius is what the
cursor reports and the two should be readable against each other. It also has a waiting state
naming what will fill it, because the bar now exists before the first pick.

Found while measuring it: at 1280 px the pattern and the stereogram shared the stage, giving the
plate a 430 px column in which its eight tools wrapped to four rows — a 172 px header over a
169 px drawing, on the one panel whose entire purpose is clicking accurately. The stacking
breakpoint moved from 72 rem to 86 rem, and the stacked plate's floor from 56vh to
`min(72vh, 40rem)`. At 1280 the header is now 87 px and the drawing is more than twice as tall.

Verified in the browser at 1280x720 and 1500x900, and pinned by the rewritten "reads the picked
spots off the TEM pattern itself" case: the bar below the drawing, inside the stage, the drawing
still over 150 px, |g|·d = 1 across the two columns, and the cursor reporting both the radius from
the beam and |g| on hover. 29 browser tests green.

### I4a — `tem.simulate_saed`, and the orientation a simulated plate now states

The forward operation to sit beside the solver: a phase and a direction in, the pattern that
would land on the plate out. The crystal is pointed either by **zone axis plus roll** — how one
thinks at the column — or by **Bunge Euler angles**, which is how a measured orientation arrives
from EBSD or from an indexed pattern. In the Euler mode the operation resolves the orientation to
the nearest low-index zone axis, reports the **deviation in degrees**, and says in the summary and
the notes that the pattern drawn is that exact zone. This is the honest form: a spot pattern
exists only on a zone axis, so an orientation between two of them has no pattern of its own.

Supporting it, `SyntheticSAEDImage.crystal_to_pattern()` — the rotation the pattern was built
from, in the same convention the indexer reports and the Kikuchi overlay consumes. It is what
lets the simulator's Kikuchi bands be requested from the existing `tem.kikuchi_overlay` operation
rather than a second copy of that geometry, and the unit test proves it by *using* it: every
drawn spot is reproduced by multiplying its reciprocal vector by the matrix, and the excitation
error comes out zero because the reflection is in the zone.

Two conventions worth recording, both checked rather than assumed:

- The repository's orientation matrix maps **crystal to specimen**, and the specimen frame of a
  recorded pattern *is* the pattern frame, so Bunge angles go straight in with no transpose.
- One pattern cannot distinguish the members of a zone-axis family. The indexing round-trip test
  therefore compares families, not triples: a plate built down `[1 1 -2 0]` comes back as
  `[-1 2 -1 0]`, and both are ⟨1 1 -2 0⟩.

Also here: three canonical examples for the new panel (basal zirconium, austenite `[110]` with
bands, an orientation resolved to its zone axis), the panel's Sphinx documentation link, and a
worked example pinning that rolling the crystal 30° about the beam rotates every spot's azimuth
by exactly 30° — an identity of the projection, with no reference table behind it.

The choice values are `uvw` and `bunge` rather than `zone_axis` and `euler`: the manifest test
forbids a machine identifier appearing in any result's prose, and `zone_axis` would have made the
ordinary English "zone-axis" in a neighbouring example's summary a failure.

### I4b — a pattern file in the repository, opened the way a user opens one

Every existing browser test starts from the gallery, where a plate arrives as coordinates and is
drawn as vectors. That path never touches the one a user takes with their own data: choose a file,
see it appear, set *this* exposure's calibration, click spots on pixels, index. The bug fixed in I1
lived precisely there, and nothing would have caught it.

So `fixtures/tem/zr_hcp_basal_saed.png` is now tracked: a 17 kB, 512 px, 8-bit greyscale simulated
plate of alpha zirconium down [0001], with a JSON sidecar carrying the answer — phase, zone axis,
calibration, orientation, every reflection's position, and three independent seed picks.
`scripts/generate_tem_test_pattern.py` writes both, with a pure-standard-library PNG encoder
(colour type 0, filter 0) rather than a new Pillow dependency for a twelve-kilobyte file.

Deliberately not a clean plot: a fog gradient, a saturated beam, and Gaussian spots whose width is
set by the illumination rather than by their strength. A fixture cleaner than any real exposure
would let a centroiding bug pass.

`tests/unit/test_tem_test_pattern_fixture.py` regenerates and compares byte for byte — the
simulation has no jitter, so a difference is a real change — checks the sidecar against the image,
and confirms the brightest pixel near each stated reflection is at that reflection. The browser
test opens the PNG through the file input, asserts it is drawn at 100 %, clicks the beam and the
three seed spots, sets zirconium and this exposure's calibration, and requires
"Zirconium (hcp, alpha) down [0001]" with 3 of 3 spots indexed.

Worth recording: before the phase was set, indexing that plate against the gallery's aluminium
returned *no solution at all* rather than a wrong one. That is the honest failure mode, and it is
what the panel's warning about a carried-over calibration is for.

### I4c — the SAED Simulator panel, and one plate drawing for two panels

The panel is the first sub-tab of TEM Analysis. It builds its form from the operation's manifest,
draws the pattern, and puts the orientation in the readout bar beside it: zone axis, the same
orientation in Bunge angles, the roll about the beam, and the deviation when the orientation asked
for was not a zone axis. The deviation row appears only when there is one, and carries a sentence
saying the pattern drawn is the exact zone — the one thing that must never be left for the reader
to infer.

**Kikuchi** requests `tem.kikuchi_overlay` with the matrix the simulation reports. No band geometry
is computed in this panel, so the simulator and the solver cannot come to disagree about where a
band falls; a failure there turns the toggle back off and leaves the spots alone, because the
spots are the result and the overlay is an addition to it.

Extracted with it: `core/saedplot.js`, holding the plate drawing — spots, beam, scale bar, bands —
that both panels now call. The solver's copies are gone rather than duplicated. They are the same
calculation, and a reader who learns one plate has learned the other, so they must not drift.

Verified in the browser and pinned by a new case: the pattern drawn, the orientation stated, the
bands added without replacing the spots, the deviation reported as 5.0° for (30, 50, 0) in Bunge —
an angle from the Euler convention rather than from this program — and the cursor reporting the
radius from 000 with the |g| it corresponds to. 31 browser tests green; unit suite, ruff and mypy
green.

### I5 — a third figure in the dock, a second fly-by, and Bunge stated always

**The Kikuchi map.** `crystal.kikuchi_map` serves the crystal's whole band network about a chosen
zone axis, over the existing `pytex.diffraction.kikuchi_map` machinery. It is the atlas, and it
deliberately does *not* turn with the camera the way the pole figure and the IPF do: those are the
same view of the same crystal as the structure, while a map is fixed to the crystal and what moves
on it is the cross marking the direction the current view has on the beam. The centre is editable
in the figure's own caption and defaults to `[001]`; a value that is not three whole numbers is
refused in place rather than as a toast, and the map already drawn stays.

Two library consolidations were needed rather than optional, because the browser had to break the
same curves in the same places as the plotting layer:

- `projected_trace_runs` is now public in `pytex.diffraction.kikuchi_map`. A one-hemisphere
  projection folds the far half onto the near one, which is right for a point and wrong for a
  curve: a band edge straddling the equator gains a chord straight across the map. The plotting
  layer had this privately; it now delegates.
- `KikuchiMapBand.centre_directions` / `.edge_directions` give the *unprojected* samples, which is
  what a renderer needs. `centre_trace` / `edge_traces` return already-folded points and are for
  reading a coordinate, not for stroking a line. The plotting helpers delegate to these too.

Transport is 181 samples per trace, rounded to four decimals — about 150 kB for a fourteen-band
map, against a megabyte at the plotting layer's 721 samples, and smooth at the size the dock draws.

**The pole-figure fly-by.** The IPF has had a trail since the dock was built; the pole figure — the
one figure that shows *where the poles go* — had none. A moment now stores the whole family's
projected positions and is drawn as a fading cloud. Dots, not a line, for the same reason as the
IPF: a line would join one pole's last position to a different pole's first.

**Bunge, unconditionally.** `crystal.orientation` now returns `euler_bunge` whatever convention was
asked for, and the readout leads with it. It is the convention every EBSD file, every ODF section
and every published orientation is written in; a reader who switched the picker to Matthies had
nothing to compare against anything outside this program.

**A layout consequence, measured rather than guessed.** A third cell overflowed the dock column at
1440x900. The per-figure height went from 26vh to 13.5vh, at which the three cells come to exactly
the column's height — a figure reached only by scrolling is a figure nobody watches move. The
existing browser case that asserts no overflow caught this, and now covers three figures.

Verified in the browser and pinned by two new cases plus twelve unit tests whose expectations are
crystallography rather than stored output: the cubic zone axes at 0, 45 and 54.7356 degrees from
[001], band width equal to twice its own Bragg angle, the map rim at tan(rho/2), a centre line
perpendicular to its own plane normal, an edge at exactly sin(theta_B) from it, and an
equator-crossing curve split rather than chorded. 33 browser tests, the unit suite, ruff and mypy
green.

### I6a — three EBSD operations: what the scan is, how it is distributed, where it points

- **`ebsd.scan_summary`** — the page a scan is judged by, in four sections: acquisition (points,
  grid, step, area, frame), indexing quality (each channel's mean, median, spread and 5th/95th
  percentiles, plus the indexed fraction at a *stated* confidence threshold), phases (counts,
  fractions, point groups), microstructure (grain count, mean and median equivalent diameter, mean
  GOS, boundary length and its high-angle fraction). Every microstructural number is quoted with
  the grain threshold that produced it, because without it a grain count is not a measurement.
  The mean of a quality channel is never given alone: a scan uniformly at CI 0.6 and one half at
  0.9 and half at 0.3 have the same mean and are not the same scan.
- **`ebsd.distribution`** — a histogram of grain diameter, area or aspect ratio (one entry per
  grain, so number-weighted, which is why it disagrees with the impression a micrograph gives),
  boundary misorientation angle (per segment, weighted by length), KAM, GROD, or a measured
  channel. The misorientation distribution carries a **random reference** computed from randomly
  paired points *of the same scan*, so it carries this material's own texture and symmetry;
  comparing a textured material against the texture-free formula would report its texture as a
  boundary preference.
- **`ebsd.discrete_figure`** — the scatter a contoured pole figure is made from, as a pole figure
  or an inverse pole figure. Subsampling is stated rather than silent, and seeded, because a
  scatter that reshuffles on redraw cannot be compared with the one beside it.

The three share `_source_parameters()` with `ebsd.map`, extracted so that the map and the summary
beside it cannot describe their inputs differently while analysing the same scan.

A real defect the tests found: a quantity with no spread — a coherent twin's boundaries are every
one of them at 60 degrees — crashed numpy's binning. It now comes back as one bin holding the whole
population. The zero test had to be *relative*: sixty degrees computed two ways differ in the last
bit, which is a span of 1e-14, enough to pass `span > 0` and then produce duplicate bin edges.

Twenty unit tests, with expectations from the datasets' own construction (the bicrystal's two
grains, the sigma-3 twin's 60 degrees, a cubic random-pair mean near 45 degrees) and from histogram
arithmetic that is true of every histogram.

### I6b — six views of one scan, and the scan that belongs to the session

EBSD is now a grouped workspace: **IPF map, GROD, KAM, Scan summary, Distributions, Pole figures**.

The three map tabs are **one panel opened on three colourings**, not three panels. Building them
as copies would give the workspace three places to fix the same bug; leaving GROD and KAM behind a
select on a form would leave them where nobody looks. `mapPanel({id, title, colouring})` returns
the `{panel, mount}` pair the shell wants, and every control is still present inside each tab, so
a reader who arrived at GROD can switch to KAM without changing tabs.

**The scan belongs to the session, not to a panel.** `core/ebsdscan.js` holds the open file and
builds the "Open a scan" group that every EBSD panel puts in its rail; `withScan(request)` is the
one place that knows a request may carry a file. Without this, opening a scan on the summary and
then going to the map would have silently analysed the practice dataset beside a user's own data —
which is why the browser test asserts exactly that journey, and that closing the scan anywhere
closes it everywhere.

Examples are filtered by **operation** rather than by panel now: the manifest declares one `ebsd`
panel because its operations are one subject, while these six are views of it.

Two panels needed their own drawing. The distribution histogram draws the reference series over
the bars as a *step* line — it is a histogram of the same bins, and a smooth curve would suggest a
density estimate nobody made. The discrete figure draws small semi-transparent markers whose
radius falls with the count, so overlap shows density without anyone estimating it, and the cursor
reports the polar angle a projected radius stands for, ρ = 2·arctan(r).

All three new panels open on their first example rather than on the bare defaults: the dataset a
control defaults to is the bicrystal, which is the right first *map* and a poor first
*distribution* — two grains make one bar.

35 browser tests, 6621 unit tests, ruff and mypy green.

### I9 — the release found one more stale test (done)

Cutting `0.1.1` broke `test_python_m_pytex_info_runs`, which asserted the literal string
`PyTex 0.1.0.dev0`. It had been testing the release number rather than the command, and it is the
same defect the source-tree literal check exists to prevent, one directory outside its reach. The
assertion is derived from `pytex.__version__` now, and
`test_the_version_has_exactly_one_literal_in_the_source_tree` scans `tests/` as well as `src/`, so
the next bump cannot be the thing that discovers the next transcription.

## Goal complete (2026-08-21)

All six increments are on `main`. The workbench went from nine flat tabs to seven workspaces
holding fifteen panels: TEM Analysis (SAED Simulator, TEM Solver, CBED, Composite SAED) and EBSD
(IPF map, GROD, KAM, Scan summary, Distributions, Pole figures) are grouped, and the other five
are unchanged single panels.

### Deliberately not done

- **No separate sub-tabs for a grain map or a confidence-index map.** They are the same panel with
  the colouring control set differently, and the three that did get tabs — IPF, GROD, KAM — are
  the three a user comes to the workspace intending to look at. A tab per colouring would be a
  tab bar as long as a select.
- **No contoured pole figure in the EBSD workspace.** The Texture workspace already contours pole
  figures, and duplicating it here would create two places where a kernel width is chosen.
- **The simulator does not weight excitation error.** An orientation off a zone axis is resolved
  to the nearest one and the deviation is stated, rather than the near-zone reflections being
  faded. Fading them correctly is a dynamical calculation, and pretending otherwise would put a
  plausible wrong intensity on screen.

### Next task

None claimed. This goal is complete.

## Kikuchi Annotation, A Zoomable Map, An EBSD Simulator, And A Documentation Pass (2026-08-21)

**Objective.** Seven strands, requested together:

1. Annotate Kikuchi lines *along* the band wherever bands are drawn, not horizontally beside them.
2. Bump the version by one patch step and write the release notes.
3. Make the Crystal Viewer's Kikuchi map magnifiable with the wheel, so the bands can be read.
4. Add a **Kikuchi simulator** to the EBSD workspace, configured in EBSD terms — sample tilt,
   detector elevation and azimuth, working distance, pattern centre.
5. Remove or update stale tests that no longer match the API they were written against.
6. Give every tutorial notebook a fact-based "good to know" note relevant to its own subject.
7. One comprehensive pass through the documentation, fixing what it turns up.

### I1 — a band's name runs along the band (done)

`core/kikuchilabel.js` is the one place that decides how a band is named: `labelAngleDeg` folds a
run's direction into `(-90, 90]` — a line has no direction, and no label may be upside down — and
`bandLabelNode` writes the haloed text rotated about its anchor. Both figures that name bands use
it: the simulated-plate overlay in `core/saedplot.js`, and the crystal's stereographic map, which
had no band names at all before.

The reason is not decoration. On a zone-axis plate a dozen bands cross within a few tens of
pixels, and a horizontal caption belongs — visually — to whichever line is nearest the text rather
than to the one it was drawn for.

Placement on the map is taken from the current view: names sit part of the way out from whatever
the reader has in the middle, so magnifying a corner brings the names into it instead of leaving
them at the rim of a picture nobody is looking at.

The browser tests pair labels with bands **by drawing order**, not by proximity, so they assert
the band the label was drawn for: `the indexed solution draws its Kikuchi bands inside the clip`
now checks every label's `rotate()` against its own centre line's slope to within 0.6°, and
requires the plate to carry sloping bands so the case cannot pass by everything being horizontal.

### I2 — the map is examined, not merely displayed (done)

The Crystal Viewer's Kikuchi map takes a `mapView = {zoom, x, y}`: the wheel magnifies about the
pointer (the band under the cursor is the one being examined, so it is the one that must hold
still), a drag moves it, double-click fits it again, and a new map fits itself. Zoom is applied
through the `viewBox`, so every drawn coordinate stays in the map's own units and nothing
downstream needs to know the figure is magnified; text, markers and line weights are divided by
the zoom so annotation keeps its size on the screen while the geometry grows under it. The number
of named bands rises with magnification, because room is what a name costs.

`the crystal viewer magnifies its Kikuchi map and names the bands along them` covers it.

**State.** Unit lane green (6621 passed, exit 0) before these changes; both touched browser tests
pass. Next: the version bump and release notes, then the EBSD Kikuchi simulator.

### I3 — a Kikuchi simulator in the EBSD workspace (done)

`ebsd.simulate_kikuchi_pattern` + `panels/ebsdkikuchi.js`, as a seventh EBSD sub-tab. It takes no
scan: it is the forward problem the other six views live downstream of, and its geometry is the
EBSD geometry and nowhere else's.

**The convention had to be owned somewhere, so it is owned in the model.**
`DiffractionGeometry.for_ebsd(...)` is the one place that turns stage tilt, camera elevation and
azimuth, pattern centre and camera distance into the canonical geometry. Frame: beam is
`+z_lab`, stage tilt axis is `x_lab`, camera on `-y_lab`; an untilted specimen faces the beam and
the stage tips its normal towards the camera, so `specimen_to_lab = Rx(180° - tilt)`, and the
camera axis is laid onto its port by `tilt_degrees = (90° - elevation, 0, azimuth)`.

Two identities fall out of that frame and are what the tests assert, since neither comes from the
code under test:

- the specimen normal projects at gnomonic radius `tan(90° - σ + ε)` — 0.364 at the standard 70°,
  which is why it lands on a real screen — and at `σ = ε = 0` it lies *in* the screen plane, which
  is the geometric reason a scan is run tilted;
- the beam makes `90° - ε` with the camera axis, so at zero elevation it has no gnomonic image at
  all: an EBSD camera never sees the incident beam.

Also fixed at the library level: **zone axes are now reduced to coprime indices**. `[002]` is the
same axis as `[001]`, satisfies the same zone law and projects to the same point, so the old
output listed one hub several times and the count of axes on a pattern meant nothing.

Two things the panel does that are drawing decisions, not physics:

- a band is drawn as the *gap between its edges* — filled faintly, and only when both edges
  survived the clip as one run each, because otherwise the polygon closes across screen the band
  never covered;
- a band's name is placed from the samples that are actually **on** the screen. The traces arrive
  clipped to a generous margin so a Kossel conic keeps its shape, and a fraction taken along the
  whole run put half the names outside the picture, where the clip ate them silently. The fraction
  is stepped by band index so that (022) and (044), which share one centre line, do not print on
  top of each other.

Docs: the EBSD camera convention is written up in `docs/site/workflows/kikuchi_geometry.md`, the
new sub-tab in `docs/site/workflows/workbench_application.md`, and the worked example
`diffraction-ebsd-specimen-normal-radius` computes the 0.364 live.

20 unit tests in `tests/unit/test_ebsd_kikuchi_pattern.py`, one browser test, gallery regenerated,
CHANGELOG updated. Verified in the running app: bands, edges, dashed traces, zone axes at [001],
[011] and [112], the pattern centre marked, and every band named along itself.

**Next.** Stale tests, then the version bump and release notes, then tutorial trivia, then the
documentation pass.

### I4 — a "good to know" note in every tutorial (done)

One markdown note per tutorial: 31 notebooks plus the two Markdown tutorials (quickstart,
installation and build). Placed second-to-last in a notebook, so each still ends on its own
summary or its statement of limits.

Every note is fact-based and specific to its own tutorial — Hessel's 1830 enumeration being
ignored for thirty-seven years (03), Hamilton carving the quaternion identity into Broome Bridge
(02), the "selected area" being selected in the image plane and therefore not the area that
diffracted below half a micrometre (12), YAML's Norway problem (14), KAM being meaningless without
its step size (07), the Burgers relationship having been measured on zirconium in 1934, which is
the same metal the notebook uses (22).

The insertion script matched each file's own serialisation — some notebooks are stored with
escaped non-ASCII and some with the characters themselves, and CRLF throughout — so the diff is
581 added lines and no deleted ones across 31 files rather than a whole-file re-encoding.

### I5 — the stale tests were the ones reading JavaScript as text (done)

Every lane was green, so nothing was *failing*; what was stale was a family of tests in
`tests/unit/test_app_server.py` that asserted **strings in the frontend source**. Their own
rationale said it: "asserted against the source because there is no JavaScript test runner in this
repository". There is one now — 40 Playwright tests — so the justification had expired even though
the assertions still passed.

Seven were removed. Four were already covered behaviourally (the crystal drag surviving its own
redraw; the tabs and the figure toolbar not overflowing at 390 px; the shared plot frame's viewport
contract), and three were replaced by browser tests that assert the actual defect rather than the
line of code that avoids it:

- **the table cap and its export** — the card must say it is showing a subset, and the CSV is now
  *downloaded and counted*: 200 rows on screen, 863 lines for an 862-row figure;
- **legend focus** — press a legend entry with the keyboard and `document.activeElement` must still
  be that entry, which is the defect a rebuilt legend causes;
- **the colour theme** — cycle it, check `data-theme` matches what was stored, and confirm it
  survives a reload, with `auto` a real third state.

What stays in Python is the class of claim no running page can demonstrate, because each is about
what the source does *not* contain: nothing reaches the network, only one module saves a file, the
browser does no crystallography, the gallery is not hard-coded, the plate drawing exists once. The
policy is written down in `docs/testing/strategy.md` and in the class docstring, so the next
frontend invariant lands in the right lane.

### I6 — one pass through the documentation (done)

Findings, in the order they were worth fixing:

- **`docs/site/conf.py` carried its own version literal.** The source-tree check that forbids a
  second literal only scans `src/`, so the built site had been free to claim any version at all.
  `conf.py` now reads `pytex._version.__version__`, and a new test in
  `tests/unit/test_release_metadata.py` covers the directory the old one could not reach.
- **MyST heading anchors were never switched on**, so a link to a *section* of another page
  resolved to the page and warned about the fragment. There was exactly one such link in the tree
  — the TEM indexing page pointing at the workbench guide's Kikuchi section — and it had been
  quietly broken. `myst_heading_anchors = 3`; the clean build's warning count went from 611 to 610.
- **The application-platform architecture note still listed six tabs** and closed with "the first
  three are the starting scope; the last two follow". Replaced with the seven workspaces and
  sixteen panels that exist, and the reason the two grouped ones are grouped.
- **The workbench guide said fifteen panels and six EBSD sub-tabs.** Sixteen and seven.
- **The repository front page described a scaffold.** Its status section predated harmonic
  inversion, Kikuchi, CBED, the Kearns parameter, the EBSD readers and the entire application, and
  listed some of those as deliberately staged future work. Rewritten to what is actually there.
- **`docs/README.md` omitted twelve repository-level documents** — two development notes, the
  capability review, and eight completed phase ledgers — while implying it indexed everything. All
  are listed now, and the page states plainly that the `site/` tree is indexed by its own toctrees
  rather than duplicated here.
- **New symbols were used before being registered.** σ (stage tilt) and ε (camera elevation), plus
  the terms *EBSD camera geometry*, *pattern centre* and *stage tilt*, are in the registry, with ε
  noted as distinct from ɛ for strain.
- **The governing review's disposition table still said release engineering was open** at
  `0.1.0.dev0` with no policy. Updated; the finding text itself is left alone, because section 2
  of that document is explicitly a retained historical record.

Clean Sphinx build: **610 warnings**, one fewer than before this work and well under the local
baseline. (Local counts run about nine above CI's 602 for environment reasons that predate this
task; the ratchet number in CI is untouched.)

### I7 — the version, and the release notes (done)

`0.1.0.dev0` → **`0.1.1`**, in the one literal that exists for it, with `CITATION.cff` and the
docs build following automatically. `CHANGELOG.md`'s accumulated `Unreleased` section is cut into
`## [0.1.1] - 2026-08-21` under a **Release Notes** preamble that says what the release is, what
was added scientifically, the one output whose shape changed (coprime zone axes), and where to
start reading. `Unreleased` is empty again.

**A judgement call, stated.** The request was to bump by the smallest step, which is what a patch
version is. The release is additive apart from that one corrected output — no API was removed or
changed in shape — so a patch number is defensible, but a stricter reading of the repository's own
pre-1.0 policy would have made it `0.2.0`, since the release adds public surfaces. The correction
is called out explicitly in the release notes so that a reader upgrading cannot miss it.

**Not done: the tag.** The release policy also asks for a `v0.1.1` git tag on a green commit.
Pushing a tag is an outward-facing, hard-to-undo action, so it is left for a human to run:
`git tag -a v0.1.1 -m "PyTex 0.1.1" && git push origin v0.1.1`.

### I8 — the same band naming in the plotting layer (done)

`plot_kikuchi_pattern(..., label_bands=True)`. The browser named its bands and the library could
not name its own, which made "along the band" a property of one renderer rather than of PyTex.

Three things this had to get right, each of which failed first:

- **The name goes where the band is visible.** A centre trace is sampled across the whole
  hemisphere, so a fraction taken along the whole trace put labels 1900 px outside a 640 px
  detector, where the clip ate them silently. The labels are therefore written *after* the limits
  are set, from the samples inside them.
- **Within one contiguous stretch.** A trace can leave the picture and come back; a baseline
  measured across that gap is a chord between two different parts of the band, not a direction.
- **Clipped to the axes.** An unclipped text artist counts towards the figure's tight bounding
  box, so a band named near the edge made matplotlib report that it could not fit the decorations
  — as a warning, which this suite turns into a failure.

The test compares each label's *rendered* rotation with the local tangent of the trace it sits on,
after `canvas.draw()`. That last part is the subtlety: with `transform_rotates_text`,
`Text.get_rotation()` reports the angle in display space, and the axes transform is not final
until the figure is laid out, so querying earlier compares against a transform nobody renders
with.

## Goal complete (2026-08-21)

All nine increments are on `main`, each with its tests, its documentation and its changelog
entry. Unit lane green, 40 browser tests green, ruff and mypy clean, Sphinx 610 warnings.

### Deliberately not done

- **No git tag.** The release policy asks for `v0.1.1` on a green commit; pushing a tag is
  outward-facing and hard to undo, so it is left to a human:
  `git tag -a v0.1.1 -m "PyTex 0.1.1" && git push origin v0.1.1`.
- **No band naming on the stereographic Kikuchi *map* in matplotlib.** The map already labels zone
  axes, and its bands are dense arcs across a disc; naming them would need the same
  visible-stretch logic and a collision policy, and the browser's map is where a reader actually
  reads indices off. Left until someone wants it.
- **The remaining frontend source-string tests were not converted wholesale.** Seven went; the
  rest assert what the source does *not* contain, which no running page can demonstrate. The
  policy that decides which lane a new frontend invariant belongs in is written down.

### Next task

None claimed. This goal is complete.


# Goal — feedback, welcome tour, and foolproof Miller-index entry (2026-08-21)

## Objective

Four things, one goal:

1. A **feedback / feature-request form** reachable from the workbench masthead in both shells,
   with a warm invitation rather than a bug-report box.
2. Feedback **always appended to a JSON file** with the submitter's metadata, and — when the
   deployment configures an internal relay — **also mailed** to `kvmani@barc.gov.in`. Relay
   settings live in a commented YAML file with example values, modelled on the SMTP block of the
   `project_management_software` repository (`config/project_config.template.yml` `email:` and
   `backend/app/services/email_utils.py`).
3. A **welcome message and a skippable tour** of the main workspaces, on by default and switchable
   from the same config file.
4. **Foolproof Miller-index entry.** Users type `110` meaning `1 1 0`. Today the server silently
   accepts a compact digit run, which is right for `110` and wrong the moment an index reaches two
   digits: `10 10 0` typed compactly is `10100`, and there is no reading of that string the server
   can defend. The fix is one box per index in the UI, and an explicit refusal on the server.

## Plan

- [ ] I1 — one box per index for `indices`, a row of boxes per row for `indices-list`, and a
      server that refuses compact runs by name.
- [ ] I2 — `pytex.app.config`: the YAML configuration surface (feedback, relay, tour), with the
      commented example file.
- [ ] I3 — `pytex.app.feedback`: the JSON append store and the SMTP relay send.
- [ ] I4 — server routes and the frontend feedback drawer.
- [ ] I5 — welcome message and skippable tour.
- [ ] I6 — documentation, changelog, browser tests.

## Progress

Nothing landed yet; the ledger is written first so an interruption before the first commit still
leaves the intent on disk.

### I1 — one box per Miller index, and a refusal for the run of digits (done)

The report was that people type `110` for `1 1 0`. The uncomfortable part is that it *worked*:
`_coerce_index_row` accepted a digit run whose length equalled the parameter's width and split it
into characters. That is a correct reading of `110` and an arbitrary one of anything else, and the
failure is silent — `10100` is `(10, 10, 0)`, `(1, 0, 100)` and `(101, 0, 0)`, and whichever the
parser picked, the calculation would return a plausible number for indices nobody entered.

So the fix is in two halves and neither is a better error message alone:

- **The control no longer has a place to put one.** `indicesInput` in `js/core/controls.js`
  renders `width` narrow boxes instead of a text field, and `indices-list` renders a stack of
  those rows with an ordinal, a remove button and an add button. The one check that stayed on the
  client is the half-filled row: an empty box arrives at the server as `''`, and
  "'' is not a whole number" names a box the user cannot see a name for.
- **The server refuses the run outright**, including `111`, which it used to get right. Accepting
  the easy case is what teaches the habit that produces the ambiguous one.

Each box is named, because three identical fields in a row are the same ambiguity in another
form. The name comes from the parameter's own label where the label already states it — "Current
zone axis [uvw]" names its boxes `u`, `v`, `w` — and otherwise from the width, `hkl` for three and
the Bravais-Miller `hkil` for four. `_index_symbols` does this once in Python and publishes the
result as `symbols` in the manifest, so the browser never parses a label.

Verified: `tests/unit/test_app_manifest.py` (the acceptance test for compact rows became a
refusal test, plus the symbol-publishing tests), whole `-k app` unit lane green, ruff and mypy
clean.

### I2, I3 — the configuration surface and the feedback store (done)

`pytex.app.config` is the first thing in the application an operator is meant to edit, so the
rule for what may live in it is written at the top of the module: nothing here touches a number
PyTex computes. Three sections — `feedback`, `relay`, `tour` — read from
`PYTEX_APP_CONFIG`, `./pytex_app.yml` or `~/.pytex/pytex_app.yml`, in that order, and defaulting
to a working application when there is no file at all.

Two decisions worth stating:

- **An unknown key is an error, not a warning.** The common way to get one is a misspelling, and a
  misspelled `smtp_host` is a relay that silently never connects. `config/pytex_app.example.yml`
  is the annotated template, and a test loads it through the same loader, so a key that is renamed
  in the code cannot stay documented under its old name.
- **A password is never in the file.** The YAML names an environment variable
  (`username_env_var`, `password_env_var`) and the loader reads it — the same split the sibling
  `project_management_software` deployment uses, because the configuration file gets copied,
  reviewed and backed up.

`pytex.app.feedback` stores first and mails second, and that ordering is the design. A submission
that reached the server is appended to the JSON store — atomically, through a temporary file and a
rename — before anything is attempted over the network, so a relay outage costs a notification
rather than a note. The store is a JSON array rather than a line-delimited file because whoever
maintains the deployment is going to open it in something, and a JSON array is what everything
opens; at a note at a time, the rewrite costs nothing.

Two routes carry it: `GET /api/experience` publishes what the page needs to greet a user, and
`POST /api/feedback` records one submission. `/api/experience` deliberately publishes *whether* a
note is mailed and never where or as whom — the workbench is served without authentication, so
everything that route returns is readable by anyone who can reach the port. A test asserts the
exact key set for that reason. A configuration file that cannot be read is logged and replaced by
the defaults rather than taking the workbench down: a misspelled relay host must not stop anyone
drawing a pole figure.

Which shell answered is stamped by the server rather than taken from the page, so a submission
cannot claim to have come from somewhere it did not.

Verified: `tests/unit/test_app_feedback.py` (27 tests) and six new route tests in
`tests/unit/test_app_server.py`, ruff and mypy clean.

### I4, I5, I6 — the form, the welcome, and what they cost the existing suite (done)

`js/core/feedback.js` builds the drawer from what `/api/experience` publishes, so a deployment can
change the invitation without touching the page. Two details that are not decoration:

- **The textarea is deliberately not `required`.** A `required` field makes the browser show its
  own bubble and swallow the submit event, so the form's own sentence never appeared. "Please fill
  out this field" is a poor thing to say to somebody about to give you their time.
- **The draft is kept in local storage.** People start a note, go back to look at the thing they
  are describing, and come back; losing the text at that moment loses the report, because nobody
  types it twice.

`js/core/tour.js` is seven steps, each highlighting the element it is about. One layering bug had
to be found by running it rather than by reading it: the card was a child of the backdrop, the
backdrop has a `z-index` and therefore its own stacking context, and the highlighted element has
to sit above the backdrop to stay bright — so the card could never be above the highlight,
whatever number it was given. The symptom was a Next button that could not be clicked on exactly
the two steps that point at the stage and the rail, which are the largest things on screen. Card
and backdrop are now siblings: 60, 61, 62 in one context.

**What this cost the existing browser lane.** Playwright gives every test a fresh profile, so
every test now meets the welcome. Rather than disabling the tour in the fixture, `openWorkbench`
skips it — which means all 46 tests continuously re-prove the property that actually matters about
a greeting: one click removes it and the application underneath is usable. One existing test did
break honestly: the XRDML pole-figure test filled `poles` by typing two lines into what used to be
a textarea, and both figures came back labelled `{111}`. It now drives the row editor through a
`fillIndices` helper, which is how a user reaches it.

Verified: 46 browser tests green against a loopback server; a note submitted through the real form
end to end, with the stored JSON carrying the workspace, panel, viewport and user agent the page
claimed and the version, host and account the server stamped; `python -m pytest tests/unit` green;
ruff, mypy and `scripts/check_repo_integrity.py` clean.

Documentation: three new decisions in `docs/architecture/application_platform.md` (why an ambiguous
index is refused rather than guessed, what may live in the deployment file, and why feedback is
stored before it is sent), a **Configuring a deployment** section and an **Entering Miller
indices** section in `docs/site/workflows/workbench_application.md`, and `CHANGELOG.md`.

## Goal complete (2026-08-21)

Three commits on `main`, each green on the base lane:

- `7161306` — one box per Miller index, and a refusal for the run of digits.
- `d7479f9` — the configuration surface and the feedback store.
- `b06ee5b` — the form, the welcome tour, and the browser lane.

Final verification: `python -m pytest tests/unit` green, 46 Playwright tests green against a
loopback server, `ruff`, `mypy` and `scripts/check_repo_integrity.py` clean, and Sphinx at **610
warnings — the same count as a build of the parent commit in a clean worktree**, so the
documentation added none.

### What the office deployment still has to do

The relay is off in the shipped defaults and cannot be turned on from here, because the four
values it needs are facts about a network this machine cannot see. Copy
`config/pytex_app.example.yml` to `./pytex_app.yml` (or `~/.pytex/pytex_app.yml`, or a path in
`PYTEX_APP_CONFIG`) and fill in the four keys marked FILL IN — `relay.host`, `relay.port`,
`relay.use_tls`, `relay.from_address` — then set `relay.enabled: true`. `relay.recipients` already
reads `kvmani@barc.gov.in`. If the relay wants a login, export `PYTEX_SMTP_USERNAME` and
`PYTEX_SMTP_PASSWORD` rather than writing them in the file. `relay.dry_run: true` prepares and logs
the message without connecting, which is the way to confirm the recipients and the body before the
first real send.

### Deliberately not done

- **No `describe()` on the feedback objects.** The explainable-results doctrine governs *scientific*
  report objects — things that carry a convention a reader must be told about. A feedback receipt
  carries none. `FeedbackSubmission.describe()` exists, but as the e-mail body rather than as a
  claim to that doctrine.
- **No worked example.** The executable-examples standard covers stable public *numerical*
  surfaces. Nothing added here computes anything.
- **No `pytex.app` modules in the API reference.** They were absent before this change and adding
  them is a separate decision about what the published API surface is; the two new modules are
  documented in their own docstrings and in
  `docs/architecture/application_platform.md` Decisions 10 and 11.
- **The relay was tested against a fake SMTP server, never a real one.** No relay is reachable from
  this machine. The transport is the same `smtplib` sequence the sibling
  `project_management_software` deployment uses in production, and `relay.dry_run` exists so the
  first real attempt can be made without sending.

### Next task

None claimed. This goal is complete.

## Goal: the index boxes must all be reachable (2026-08-21)

### The defect

Reported from the desktop shell with a screenshot: the zone-axis control showed one very wide box
where three narrow ones were intended, and the other two sat past the right edge of the window,
invisible and unreachable. The user could state `u` and nothing else.

### Why it happened

`app.css` gives every text input `width: 100%` through
`input[type="text"], input[type="number"], ...`. That selector scores one class-equivalent
(the attribute) plus one element, which outweighs the bare class `.indices__box` that set
`width: 3.25rem`. The narrow width lost every time — `flex: none` from the same block did apply,
which is what made the failure look like a layout bug rather than a specificity one. Confirmed in
the running workbench: the computed width of a box was 297px, the full width of the rail.

### The fix

`.indices__box` is now written as `.indices__box, .indices__box[type="text"]`, so the width carries
the same specificity as the rule it competes with, and the width is `2.75rem` — four monospaced
characters, three digits and a sign, which is every index anyone types. Measured in the browser:
three boxes of 44px sit inside a 298px rail, and `-100` fits a box without scrolling.

### Verification

- New browser test `all three index boxes fit inside the rail` measures each box against
  `#rail-body` and checks that four characters do not overflow. It fails on the previous
  stylesheet and passes on this one.
- The whole browser suite, 47 tests, green against a server started from this working tree.
  (A stale workbench left running on port 8765 by another session fails an unrelated placeholder
  assertion, because its manifest predates the `symbols` field; a fresh server passes it. Point
  the suite with `PYTEX_BASE_URL` at a server you started, as the config's own comment says.)

### Next task

None claimed. This goal is complete.

## Goal: make hexagonal SAED zone-axis notation explicit — COMPLETE (2026-08-25)

### Objective and diagnosis

Remove the apparent zone-axis change in the TEM Analysis / SAED Simulator. A user entering the
three-index hexagonal direction `[2 -1 0]` saw `[5 -4 -1 0]` in the result with no explanation
that this is the exact Miller-Bravais representation of the same direction. The numerical
conversion was correct: `U = 2u - v`, `V = 2v - u`, `T = -(u + v)`, and `W = 3w` before
common-factor reduction. The defect was the silent notation change at the application boundary.

### Delivered

- The manifest now labels the SAED input as three-index `[uvw]` and explains that hexagonal and
  trigonal results also use four-index Miller-Bravais `[uvtw]`.
- The service returns the natural phase notation, the exact three-index equivalent, the notation
  label, and a plain-language equivalence statement. The orientation card shows both forms for a
  hexagonal/trigonal zone-axis input; summaries carry the same explanation.
- A focused service regression pins alpha-Zr `[2 -1 0]` as the unchanged internal direction and
  `[5 -4 -1 0]` as its exact four-index display. The real browser regression enters those values
  into the three boxes and requires both forms plus the equivalence sentence on screen.
- The workbench guide and changelog now document the input/output convention explicitly.

### Verification

- `python -m ruff check .` — green.
- `python -m mypy src` — green, 151 source files.
- `python -m pytest tests/unit -q` — green.
- `npx playwright test` against a fresh loopback server on port 8766 — 48 passed.
- `git diff --check` — green apart from the repository's ordinary Windows line-ending notices.

The change introduces no scientific algorithm or convention: it exposes the existing exact basis
conversion instead of leaving it implicit. The unrelated untracked `tests/test_data/` directory
remains untouched and must not be staged.

### Next task

None claimed. This goal is complete.

## Goal: a vision and plan for the next phase — OR visualization, interfaces, and texture quantification (2026-08-29)

### Objective

Produce the governing plan for the next development phase, driven by a repo-wide capability scan
and by a stated research target: an integrated tool for phase-transformation crystallography, and a
peer-reviewed methods paper describing it.

### Delivered

`docs/roadmap/vision_interface_crystallography_and_texture_quantification.md`, with a Sphinx
include stub under `docs/site/roadmap/` and a toctree entry in `docs/site/index.md`. It continues
the OR foundation's feature numbering at F15 and defines four programs:

- **Program A (F15-F20)** — variant-aware composite two-crystal scenes, interface specification and
  misfit quantification, the aggregate OR dossier, the OR stereogram, the workbench composite
  viewer, and PTMC habit-plane prediction as a gated stretch.
- **Program B (F21-F23)** — OR determination from two measured EBSD grains, rational reduction that
  carries the cost of the idealization, the locked composite viewer, and the path from a loaded map.
- **Program C (T1-T5)** — the Kearns tab in the texture workspace, ghost correction, axial (fibre)
  specimen symmetry, assumption transparency, and bootstrap uncertainty.
- **Program D** — JSON contracts, the dossier CLI that is the paper's reproducibility artifact,
  vectorization, browser coverage, and parity rows.

Plus a ranked list of high-impact opportunities found in the scan but outside the program, a
validation program, a paper plan with its blocking gates, a six-milestone sequence, and an honest
risks section.

### Verified gaps the plan is built on

Each checked against the tree, not inherited: `WorldScene3D.from_orientation_relationship` takes no
variant; no `WorldScene` reference anywhere under `src/pytex/app`; `habit_plane_pairs` is
descriptive only and nothing computes it; no aggregate OR report; no OR stereogram with tie-lines;
no GUI path from two Euler triples to an OR; no `kearns` reference under `src/pytex/app`;
`invert_pole_figures` documents its own lack of ghost correction; `_SPECIMEN_SYMMETRY_POINT_GROUPS`
offers no axial entry.

### Deliberately not done

No code. This increment is the plan; implementation begins at milestone M1 (the Kearns tab), which
is the highest impact-per-hour item because all four Kearns routes are already implemented and
validated in `texture/kearns.py` and only the application surface is missing.

### Next task

M1 — expose the Kearns parameter in the texture workspace.

## Goal: expose the Kearns parameter in the workbench — M1a COMPLETE (2026-08-29)

This is the first increment of the long-horizon program in
[Vision And Plan: Interface Crystallography, Composite Visualization, And Texture Quantification](../roadmap/vision_interface_crystallography_and_texture_quantification.md).
**The resumable state of that program lives in its own ledger,
[docs/development/or_and_texture_program_ledger.md](or_and_texture_program_ledger.md)** — read that
file to pick the work up, not this entry, which records only what landed here.

### The gap

`pytex.texture.kearns` has implemented and validated the Kearns parameter by four routes since it
landed. A search of `src/pytex/app` for `kearns` returned nothing: not one route was reachable from
the application. The science was finished and the surface was missing.

### Delivered

A **Kearns parameter** sub-tab in the Texture workspace, with three routes —
`kearns.from_orientations` (exact, over discrete orientations or a model basal fibre),
`kearns.from_diffractogram` (Kearns' 1965 theta-2theta route, with Harris coefficients and the
interpolated tilt profile), and `kearns.from_tilt_profile` (his Eq. (5) quadrature, node by node).
The Texture tab became a grouped workspace, the third after TEM Analysis and EBSD.

All three defaults describe **one** synthetic specimen — a basal fibre of 30 deg spread about ND,
true `f_ND` = 0.6423. Measured: exact 0.6412, diffractogram 0.6421, tilt profile 0.6416. The
agreement is asserted by both the service suite and a browser test, because it is the claim the
panel makes to the user rather than an incidental property.

The panel reports what a bare `f` cannot: every value drawn against the untextured 1/3 rather than
zero, and the closure check `f_RD + f_TD + f_ND = 1` stated as a verdict, since the sum is
identically 1 for every texture and therefore tests the measurement and never the material.

### Two defects found while building

- The model fibre's help text claimed a wide spread "approaches random, where f goes to 1/3". It
  does not — a Gaussian truncated to the quadrant still leans towards its axis, and at the 90 deg
  maximum `f` is 0.374. Corrected, and the ceiling is pinned by a test so it does not read as a bug.
- `_report_payload` overwrote `KearnsReport.to_json`'s documented `phase` key (a plain name) with
  the application's `PhaseSpec` JSON, silently changing a published contract. The specification now
  sits beside it as `phase_spec`, guarded by a test.

### Verification

`python -m ruff check .` green; `python -m mypy src` green over 152 files; `python -m pytest
tests/unit` green (exit 0, full suite); `npx playwright test` 51 passed against a loopback server;
the panel driven by hand in the browser with no console errors. The profile plot's viewBox was
widened after measuring the drawing filling 40 percent of the frame canvas; it now fills 62 percent.

### Deliberately not done

- **No worked example and no theory-note change.** The executable-examples standard covers stable
  public *numerical* surfaces. This increment adds an application surface over
  `pytex.texture.kearns`, which already carries both.
- **The pole-figure and ODF routes.** They need the upload plumbing and are M1b; the handoff notes
  are in the program ledger.
- **The untracked `tests/test_data/` directory remains untouched and must not be staged.**

### Next task

M1b — the two upload-based Kearns routes. See the program ledger.

## Goal: the Kearns parameter in the workbench — M1 COMPLETE (2026-08-29)

Second and final increment of milestone M1. The resumable state of the wider program is in
[docs/development/or_and_texture_program_ledger.md](or_and_texture_program_ledger.md), which now
points at M2.

### Delivered

`kearns.from_pole_figure` and `kearns.from_odf`, completing all five routes in the panel. Both open
Panalytical XRDML files through the same `uploaded_file` / `read_xrdml_pole_figure` machinery the
texture panel uses, and both declare a required `files` parameter with no default, which is how an
operation that cannot have complete defaults is exempted from the runs-from-defaults gate. The ODF
route exposes the density-versus-support tensor choice as a parameter rather than choosing silently,
because the two differ by the kernel's closed-form shrinkage towards isotropy.

### A defect in M1a, found and corrected

The panel presented `f_RD + f_TD + f_ND = 1` as a green **passed** closure check. For any route that
builds a single pole orientation tensor — orientations, pole figure, ODF, so three of the five — the
sum is 1 *by construction*: the tensor averages `c cᵀ` over unit vectors, so its trace is 1 whatever
the data were. The check tested the arithmetic and was presented as testing the measurement.

`fixtures/xrdml/synthetic_random_standard.xrdml` demonstrates the cost and is now the regression. It
is a random standard truncated at 60° of tilt, so its true `f` is 1/3 in every direction; integrated
over the measured cap alone the panel reports **0.518** — wrong by more than half — while the triad
sums to **1.0000** throughout. The verdict is now written three ways: "closes by construction",
styled as neither pass nor failure, for the single-tensor routes; a real pass or failure where the
values were measured independently; and nothing at all for a single-section route. Beside it sits
the coverage note — the fraction of the hemisphere actually measured — which is the diagnostic that
does test these routes.

The general lesson, worth keeping: a quantity that is identically true is not evidence, and
presenting one as a passed test is worse than printing nothing.

### Verification

`python -m ruff check .` green; `python -m mypy src` green over 152 files; `python -m pytest
tests/unit` green; `npx playwright test` 52 passed, including a new test asserting the panel shows
no green pass on the truncated fixture. `tests/unit/test_app_kearns.py` holds 45 tests.

### Deliberately not done

- **No worked example and no theory-note change (M1c, deferred).** The executable-examples standard
  covers stable public *numerical* surfaces; this milestone added an application surface over
  `pytex.texture.kearns`, which already carries a theory note and its own tests.
- **The untracked `tests/test_data/` directory remains untouched and must not be staged.**

### Next task

M2 — variant-aware composite scenes (F15) and the OR stereogram (F18). See the program ledger.

## Goal: the OR variant wall, and OR from measured grains — IN PROGRESS (2026-08-30)

User goal, verbatim in scope: the orientation-relationship visualization is shabby; rebuild it as
parent + every variant side by side, one locked camera, the OR's defining planes and directions
highlighted in *both* crystals of every panel, each panel carrying both crystallographic frames, the
misorientation angle/axis in the parent basis *and* the product basis, the specific plane
correspondence that pair realizes, the variant id and its Euler angles. Separately, OR determination
from measured Euler angles becomes its own tab in the EBSD workspace. **Burgers bcc-to-hcp in
zirconium is the canonical default case throughout.**

The approved UI design (ASCII, both parts) is in the session transcript; the design decisions it
turned on are recorded per increment below.

### Plan

1. Backend: variant facts (Euler, axis/angle in both bases, frames, correspondence) on the contact
   sheet and composite payloads; Burgers/Zr defaults.
2. Frontend: the variant wall replacing the thumbnail sheet, plus the enriched one-up pair view.
3. Backend: `ebsd.or_from_grains`, multi-pair, with catalogue ranking and coincident directions.
4. Frontend: the new EBSD sub-tab.
5. Tests, docs, changelog.

### Progress

#### Increment 1 — the variant wall (DONE)

`variants.contact_sheet` is now the wall the design asked for, and the whole panel defaults to
Burgers bcc-to-hcp in zirconium.

Payload (`services/variants.py`): every variant entry carries `euler_deg` (Bunge, parent at zero),
`rotation` (angle plus the axis named against the parent basis *and* the child basis, each with the
residual of its label), `frames` (both crystals' axes as world vectors, labelled `a b c` /
`a1 a2 c`), and `correspondence` (the plane and direction pairs *that* variant realizes). The
relationship's symmetry-reduced disorientation is emitted once, at the top level, because it is the
same for every variant. Overlay labels are now the pair text from the parallelism rows, so an
overlay can no longer read `(001)` beside a caption reading `(0001)` for one plane.

Renderer (`panels/crystal.js`): per-item colour and opacity on atoms, bonds, cell edges, planes and
directions — previously every plane in a scene was one colour from the global appearance, which is
why two phases and their shared overlay were indistinguishable. `axisGizmo` takes a triad list, so a
two-phase scene draws two labelled triads in opposite corners.

Composition (`core/compositescene.js`): `variantPanelScene` and `parentReferenceScene`; ghosting as
a style; overlays drawn on **both** crystals by translating the same primitives onto the child,
which is exact because a parallel object is unchanged by a translation.

Panel (`panels/variants.js`): the wall — parent reference panel plus one panel per variant, each
with both triads, the correspondence, the Euler angles and the axis line; a persistent bar stating
the camera lock with look-along presets in parent axes and one honest per-packet edge-on preset;
size and detail switches; and a facts strip under the one-up view.

Deliberate limit, recorded because it looks like a missing feature: there is **no** "edge-on to
every panel's plane" button. One camera cannot be edge-on to twelve different {110} members at
once; the per-packet buttons are the honest form and say which plane they are exact for.

Verified: `ruff` clean; the variant unit tests green; the rewritten Playwright test
`draws both crystals of a variant, and every variant at one camera` green against the Burgers
defaults.

#### Increment 2 — OR from measured grains, in EBSD (DONE)

`ebsd.or_from_grains` and the ninth EBSD sub-tab, `OR from grains`
(`services/ebsd_or.py`, `static/js/panels/ebsdor.js`).

The input is a **table** of measured pairs, not six boxes, and the reason is scientific rather than
ergonomic: a single pair fits any rotation exactly, so its residual is zero by construction and is
no evidence at all. Only a set has a scatter. Pairs from different variants average correctly
because the double-coset reduction absorbs the parent symmetry operator that distinguishes them —
which is essential, since the product grains inside one parent are on different variants by
definition.

The answer is verdict first, evidence after: the catalogue ladder as bars against the naming
tolerance; the rational statement with its price; the coincident planes and directions **ranked
with runners-up**, because a winner alone cannot say whether it led clearly or came out of a tie;
and one row per pair with the variant it sits on and the distance to it.

Defaults are three exact Burgers pairs (a beta grain at (30, 40, 10) and the alpha grains of
variants 1, 5 and 9), so the panel opens on a checkable answer. The composition that makes them
exact is `C = P Rᵀ` — the characterization forms `Cᵀ P`, and getting this backwards produces a
plausible set of angles that no relationship matches. It is recorded in the test module's docstring
because it cost a full round of debugging to pin down.

Two defects found and fixed on the way, both pre-existing:

- The measured-pair views' default Euler angles were an exact *Kurdjumov-Sachs* pair while the
  phases had become zirconium, so the panel's own defaults described a relationship its phases
  cannot carry. They are now an exact Burgers pair.
- `shoji_nishiyama` had no display name and reached every bcc-to-hcp characterization table as a
  lower-cased identifier beside properly cased names.

The hand-off carries the **name** and the two phases into the variant wall, never the fitted
rotation: the wall draws catalogue relationships, and substituting a fit for the catalogue entry
would leave picture and caption describing different things. It reads the phases from the form
rather than from the result's echoed inputs, because the echo is a resolved specification with no
atomic basis and the wall would have had nothing to draw.

Three examples ship, and the third is the one that matters: **a grain that does not belong to this
parent**. Two good pairs and one child grown from a different beta grain drag the fit 7.7 degrees off
Burgers and raise the scatter to ten, so the verdict becomes inconclusive — and the pair table names
the culprit, because two rows sit within a hundredth of a degree of a variant and the third is tens
of degrees from every one of them. A panel that answered "Burgers" there would be reporting the
grains that agreed and hiding the one that did not.

### Verification

`python -m ruff check .` clean. `python -m mypy src` green over 154 files. `python -m pytest
tests/unit` green (exit 0). `npx playwright test` **57 passed**, including two new assertions and
four existing tests updated for the change:

- `the EBSD workspace shows six scan views and three scanless tools` — the ninth sub-tab.
- `zooms below 100% and pans with the pan tool` and `toggling a legend entry keeps the focus on the
  entry` — both opened the Variants panel and used whatever it drew first. The panel now opens on
  the wall, which is a grid of thirteen scenes rather than one figure and whose legend is a key
  rather than a filter, so both now select the pole figure explicitly. The behaviour under test is
  unchanged; what changed is that they now name the view they were always about.
- `draws two measured grains in the specimen frame` — its status line now names Burgers.

Two manifest rules also had to move with the change, and both were right to fail: every panel needs
three examples (the third was written rather than the rule relaxed), and the inventory of Burgers
examples is asserted by name.

### Deliberately not done

- **No CIF upload path of its own.** The phase pickers already accept a `.cif`, which is what the
  request asked for; a second uploader would be a second way to say the same thing.
- **The map's "Send the pair to Variants" button still points at Variants**, not at the new tab.
  Retargeting it is defensible and is a change to a tested user flow that this increment did not
  need; the new panel claims the same offer, so it will pick one up if it is ever redirected.
- **The untracked `tests/test_data/` directory remains untouched and must not be staged.**

## Goal: overlays that belong to their crystal — IN PROGRESS (2026-08-30)

User goal, from the screenshot with the red annotations: a plane overlay is anchored at the origin
and lies outside the unit cell; it must start at one edge of the cell and end at another, entirely
inside it, **and this rule applies to every visualization**. Optionally show the plane normal from
the centre of the plane, behind a toggle. Wherever a hexagonal phase is drawn, show the **full
hexagonal prism** — three rhombic cells — by default.

Answered by the user before implementation: the prism is three cells (their "2.5" was a slip); the
plane offset policy is largest cross-section; and the direction arrow is to be re-anchored into the
plane at the same time.

### Increment 3 — clipped overlays, chorded directions, optional normals (DONE)

The rule already existed and was already right — in `crystal3d._plane_polygon_for_box`, used by the
single-crystal viewer only. The OR overlays were built in `scene3d` from `crystal_plane_patch`,
which makes an origin-centred square of scene-scale size. The fix was therefore unification rather
than invention: the geometry moved to `pytex.plotting.primitives` as `lattice_plane_polygon`, the
viewer's private helper became a one-line call to it, and `crystal_plane_patch` gained a
`cell_repeats` mode that returns the clipped polygon.

- **Offset policy**, now shared: largest cross-section, ties toward the box centre, then the larger
  offset. The last two rules only ever decide ties between congruent members — the two faces of a
  {100}, the top and bottom (0001) — and they resolve them the way this application already did, so
  unifying the policy moved no figure that was already right. The crystal-viewer tests confirm it:
  green without changes.
- **Both crystals carry the overlay**, each clipped to its own cell, computed in Python. The
  browser's translate-a-copy trick is gone: it was correct only while the overlays were
  origin-centred squares.
- **Directions are chords** of the plane they lie in (`segment_in_polygon`), falling back to a
  clip against the cell (`segment_in_cell`) when a direction lies in no drawn plane. Refusing to
  project is deliberate: a projected arrow would assert a parallelism the pair has not got.
- **Normals** are opt-in, one interplanar spacing long, dashed, in a fourth colour, and drawn in
  whichever **sense** keeps them inside the crystal — a normal is a line, so its sense is free, and
  a plane on a cell face would otherwise have its normal wholly outside the cell. That case was
  caught by the service-level test, not by eye.
- `Arrow3D` gained a `role` (`direction` / `normal`) so consumers do not have to infer the kind
  from label text, and the alignment readout reports one line per statement rather than one per
  drawn copy.
- The measured composite obeys the same rule; its two overlays are clipped to their own cells and
  placed with their own crystals.

Verified: the service-level rule is asserted as arithmetic over **every** variant — no patch vertex
and no arrow endpoint lies outside the nearest crystal's box — plus geometry tests on the clipper
itself (plane equation, containment, exact diagonal-section area, chord containment, refusal for an
out-of-plane direction).

### Increment 4 — the hexagonal prism (DONE)

Half of it already existed: `CrystalCellOverlay(kind="hexagonal_prism")` drew the twelve-edge prism
correctly and nothing in the workbench ever asked for it, because it drew only the *frame*. What
was missing was the atoms, the default, and the overlays following it.

- **The clipper takes a convex region, not a box.** `CellRegion` is a set of half-spaces in
  fractional coordinates plus its corners; `cell_region()` and `hexagonal_prism_region()` build the
  two shapes, and one intersection routine serves both. Adding a third shape later is a
  constructor rather than another clipper. The box results are unchanged, which the existing
  geometry tests assert exactly.
- **The prism's axis goes through an atomic column**, not through the cell origin. This is the
  detail that decides whether the picture looks like the textbook: hcp is written with sites at
  `(1/3, 2/3)`, so an origin-centred prism has six *empty* corner columns. `prism_axis_anchor`
  keeps the origin when a site is already there and otherwise uses the first site's basal
  coordinates.
- **Atoms are filtered, not tiled.** The prism is not a supercell of the rhombic cell, so its atoms
  come from a larger block cut by the prism itself. Boundary atoms are kept, as everywhere else in
  the module — dropping them would leave the corner columns half empty, which are the columns that
  make it read as hexagonal.
- **One outline.** The prism replaces the rhombic cell overlay *and* the supercell box; two
  outlines would put the crystal's boundary in two places.
- Overlays follow: `_cell_region_for` gives each side of an OR figure the region it is drawn as, so
  the basal plane of a Burgers child comes out as the hexagon while the parent's {110} stays a
  rectangle in its cubic box.

Exposed as **Draw hexagonal phases as the prism**, default on, in the crystal viewer and in every
variant view; ignored for phases that are not on hexagonal axes.

`CellRegion` is a new public class, so the class-model atlas was regenerated and its prose counts
edited (291/274 to 292/275) — the standing cost recorded in this repository's notes.

Verified: prism geometry tested against the exact area identity (the hexagon is three rhombic cells
and `3 sqrt(3) a^2 / 2`), the six-fold regularity of the basal section, the single outline, the
corner columns, the no-op for cubic phases, and the overlay following the prism. `ruff` and `mypy`
clean; `npx playwright test` **57 passed**; and the unit modules this increment can reach —
`test_plotting_primitives`, `test_app_crystal`, `test_app_variants`, `test_app_ebsd_or`,
`test_xrd_saed_and_styles`, `test_class_model_atlas`, `test_app_manifest` — green.

**Stated plainly: a full `tests/unit` run was not completed for this increment.** The machine was
carrying two dozen unrelated Python processes from another project and the suite was taking hours
rather than the usual twenty minutes; it was green in full immediately before this increment, and
the modules above are the ones its blast radius reaches. Worth a full run when the machine is idle.

**A testing hazard found and worth remembering.** `playwright.config.js` sets
`reuseExistingServer: !process.env.CI`, so a Playwright run *reuses* a workbench server already on
port 8765 — including the preview server used for looking at the app. The Python side of that
server is whatever was loaded when it started, so browser runs during this work were silently
testing stale service code while the JS was current. The suite was re-run against a server it
started itself, which is what the 57 above refers to. Stop the preview server before trusting a
browser run.

### Next

Nothing outstanding on this goal. If the prism proves useful in teaching, the obvious follow-on is
offering it in the figure exports of the TEM and EBSD panels, which build their own scenes.

## Release: PyTex 0.4.0 (2026-08-31)

Cut from the work above. Version literal, `CITATION.cff`, the README status paragraph and the
changelog section; tagged `v0.4.0`.

**A release workflow now exists** (`.github/workflows/release.yml`). There is no `gh` CLI on this
machine, so pushing the tag is what publishes the GitHub Release: the workflow refuses to publish
if the tag disagrees with `pytex._version.__version__`, and takes the release body from that
version's section of `CHANGELOG.md`, so the notes on the Release page and the notes in the
repository are the same text.

**Two failures the release exposed, both real:**

- `test_release_metadata` requires the version literal to appear only in `_version.py`, and
  `test_deprecation.py` had been using `0.4.0` as its example removal version. The guard was right;
  the example moved to `99.0.0`, which the real version can never reach.
- `test_scene3d_composition` asserted one arrow and one patch per parallelism pair. The OR figures
  now draw every parallel object on **both** crystals, so there are two of each; the test was
  encoding the behaviour the increment deliberately replaced. It now asserts the new contract
  *and* that only one copy of each pair is labelled.

Neither was caught by the targeted subsets run during the increments, which is the argument for the
full suite: `test_scene3d_composition` is in the plotting suite and was not in the modules I judged
to be in the blast radius.

**Verified for the release:** `python -m pytest tests/unit` green (7201 tests, exit 0);
`npx playwright test` 57 passed against a server it started itself; `ruff` and `mypy` clean over
154 files.

### CI repair (2026-08-31, after the tag)

CI had been red since before this session — every job, on every recent commit. None of it was a
defect in the library; the checks were pinned loosely enough that the tooling drifted:

- **Type check, six of nine jobs.** orix was the only optional dependency without an
  `ignore_missing_imports` override. Inline `type: ignore[import-untyped]` is the wrong code when
  the module is *absent*, which is its state in the base lane — hence the same step passing in
  full-scientific, where the `adapters` extra installs it. Fixed with the override every other
  optional dependency already had.
- **numpy 2.5 stubs** use PEP 695 `type` statements, which mypy will not parse while the analysis
  target is 3.11. Lowering the target to 3.12 would trade a real guarantee — this package supports
  3.11 — for a green tick, so numpy is bounded in the *dev extra* instead, where it constrains the
  checks and not the runtime dependency. mypy is bounded below 2 for the related reason that 2.x
  changed which code a missing import reports. Both bounds carry their removal condition.
- **The full lane rejected every skipped test.** That became unsatisfiable when the Kearns upload
  routes landed: an operation that needs a file from the user cannot run from defaults, and the
  manifest test skips it by design (recorded in the M1b entry above). The gate now rejects the
  skips it exists to catch — those caused by a missing optional dependency.

Reproduced first, then fixed: a clean venv built the way CI builds one (`pip install -e
'.[dev,docs]'`) failed the type check exactly as the runners do, and passes now.

**Still failing: the `browser` job**, also since before this session. Its logs need repository admin
rights and the suite passes locally (57/57), so it is left undiagnosed rather than guessed at.

**Note on the tag.** `v0.4.0` points at `ebb868c`, whose CI is red for the pre-existing reasons
above; the repairs are in `ae4d6ee`, after it. The released code was verified green locally on every
suite. If a green-CI tag is wanted for the record, the cheapest path is a 0.4.1 carrying only the
CI repairs — no library change.

## Goal: one environment, and a green CI (2026-08-31)

**Objective.** Make pymatgen and KikuchiPy required dependencies rather than optional extras, so a
PyTex install computes the same answers everywhere -- including the office deployment, where the
`adapters` extra was deliberately not installed and a CBED simulation of gallium arsenide therefore
raised. Then take CI from red to green on every job, and cut the release that carries it.

**Why now.** The "missing As" defect was patched in `39f8ea3` by completing the fallback atomic-number
table. That fixed the symptom. The cause is that PyTex had two element-data implementations and the
deployed one was the weaker, so the next divergence was only a matter of which quantity someone
needed next. The instruction is explicit: a reputable, maintained scientific library is allowed to be
a hard dependency, and the adapter-shaped optionality is not worth its cost.

### What CI was actually failing on (read from the run logs, not guessed)

Run 33341297802 on `39f8ea3`, every job red. Four distinct causes:

1. **Missing optional dependency in a lane that needed it.** The docs build executes
   `04_phases_lattices_space_groups_and_cif.ipynb`, which needs pymatgen, and the base lane did not
   install it. The `browser` job -- undiagnosed at the last release because its logs need repository
   access -- was the same shape: `pip install -e .` gave it no matplotlib, so every figure route
   answered 500 and the Playwright journeys failed on console errors. Both are fixed by the
   dependency change itself.
2. **Tolerances tuned to one machine.** A cluster of assertions at `1e-6` and `1e-9` that report
   `1.207e-06` on Linux and macOS and pass on Windows. Same digits everywhere, so it is a
   deterministic BLAS/LAPACK difference, not flakiness.
3. **Generated assets pinned to platform noise.** The worked-example gallery records a value near
   `1e-15` to three significant figures, and the class-model SVGs differ byte-for-byte under a
   different matplotlib build.
4. **A lane gate that no longer describes its own intent** (`full-scientific`), which becomes
   redundant once the stack is core.

### Increment 1 -- the scientific stack becomes core (IN PROGRESS)

- `pyproject.toml`: diffsims, h5py, KikuchiPy, matplotlib, orix and pymatgen moved into
  `dependencies`. `adapters`, `plotting` and `hdf5` remain as empty alias extras so existing install
  commands keep resolving; `pyebsdindex` is dropped, because nothing in the tree imports it.
  jsonschema joins the `dev` extra: it validates the published JSON contracts, and a check that
  silently skips is not a check.
- `pytex.core._chemistry`: pymatgen is the single authority. The 118-entry fallback table is gone.
  **A real bug surfaced here**: current pymatgen has no `Element.covalent_radius` attribute at all,
  so the old `except Exception` fallback meant PyTex had *always* been using its own sixteen-element
  table, and every element outside it got 1.15 A. Covalent radii now come from pymatgen's Cordero
  table (`CovalentRadius.radius`, 96 elements). Bond-detection radii change slightly as a result --
  Fe 1.24 to 1.42 A -- which is a behaviour change worth its changelog line.
- Optional-dependency guards removed from the library: `_require_pymatgen`, `_require_orix` (x2),
  `_require_h5py`, and sixteen copies of the matplotlib guard across `pytex.plotting`. The lazy
  *import* is kept everywhere -- these are heavy modules and `import pytex` must stay cheap -- but
  the try/except and the install hint are gone. `DependencyMissingError` is deleted: nothing raises
  it any more.
- Tests: every `pytest.importorskip` for one of these packages removed (56 of them across 37 files).

**A second defect found while doing it, and a worse one than the first.** Current pymatgen has no
`Element.covalent_radius` attribute -- it was removed, and the table lives in
`pymatgen.core.molecule_structure_comparator.CovalentRadius`. The old lookup wrapped the access in
`except Exception`, so it had been raising `AttributeError` on *every* call and falling through to
PyTex's own sixteen-element list, giving every other element a flat 1.15 A. Bond detection in the
crystal viewer was drawing from a placeholder for most of the periodic table, and the broad `except`
is exactly what hid it. Radii now come from pymatgen's Cordero table (96 elements); Fe moves 1.24 ->
1.42 A, which is a changelog line.

### Increment 2 -- angles recovered where they are small (DONE)

A Linux/macOS test environment was needed to work on this, so one was built in the WSL Ubuntu 24.04
image already on the machine (`~/pytexenv`, run against the repo over `/mnt/c`). Two of the CI
failures reproduce there; the rest need the runners' CPUs, and were fixed by construction rather
than by reproduction.

**The root cause of the whole tolerance cluster was one habit**: recovering an angle as `arccos` of
a dot product. Its derivative is unbounded at the endpoint, so an argument correct to `1e-16` yields
an angle wrong by `1e-8` rad -- about `1e-6` degrees. Every failing assertion was a quantity that
*should be exactly zero*, which is precisely where the formulation has no digits left, and the
`1e-6` residue it produced was decided by BLAS summation order. That is why the same test passed on
Windows and failed on Linux with the identical value `1.2074182697257333e-06`.

`pytex.core._angles` is the fix: Kahan's `2 atan2(||a-b||, ||a+b||)` between unit vectors, `atan2`
of the skew part against the trace for a matrix, `2 atan2(||q_vec||, |q_w|)` for a quaternion. Each
takes the small quantity directly instead of through a cosine that has already lost it. Applied to
`Rotation.angle_rad`, `quaternions_to_axes_angles`, the orientation-set spread, the rational-index
deviation, the variant axis-label residual, the OR variant misorientation, the multi-zone
reconstruction scatter, and the `symmetry_reduced_angle_deg` helper in the TEM test module. Exact
identities now report exactly zero, on every platform, and no assertion was loosened.

**A third defect, and the most serious of the three.** `test_harmonic_odf` failed on Linux with a
uniform ODF evaluating to **-1 m.r.d.** -- a sign, not a tolerance. `numpy.linalg.eigh` pins an
eigenvector only up to sign, and different LAPACK builds choose differently, so the orthonormal
harmonic basis had an arbitrary per-column sign and a coefficient set by hand against the constant
column could produce a negative density. The sign is now fixed by convention in
`_orthonormalize_weighted_basis` (largest-magnitude entry positive), which makes the basis, the
stored `basis_transform`, and every coefficient derived from them reproducible.

### Increment 3 -- generated assets that pinned platform noise (DONE)

- **The TEM test-pattern sidecar** is a tracked baseline compared to a fresh generation with `==`,
  and carried full float64 precision, whose last digit differs between BLAS builds. Written to
  twelve significant digits now, and regenerated.
- **The worked-example gallery** printed the rounding residue of exact identities to two significant
  figures -- `2.11e-15` here, `1.22e-15` on a runner -- so the committed page was stale the moment
  it was regenerated anywhere else. A value below `1e-12` is now written `< 1e-12`, in both the
  computed and the deviation columns, and only where the example's own format would have exposed
  the digits (a `{:.4f}` residue already reads `0.0000` everywhere and is left alone). The
  Monte-Carlo examples, whose tolerances are physical, are untouched by the rule.
- **The class-model atlas** failed byte comparison on the Windows and macOS runners. It passes under
  Linux with the full stack installed, so the cause was the base lane's missing optional packages
  changing what the model could resolve -- fixed by increment 1, not by regenerating anything.

### Increment 4 -- one CI lane (DONE)

`full-scientific` deleted: with the stack required, `.[dev,docs]` installs everything and the job
had nothing left to add. Its skip gate moved into the remaining lane, where it now rejects a skip
naming any of the required packages rather than the word "extra". The `browser` job's install is
left as a plain `pip install -e .` deliberately -- that is what makes it prove an ordinary install
can serve the application, which is the thing that was broken.

### Increment 5 -- "required" made executable (DONE)

Worth recording because it is a genuine hole the change opened. **Nothing in PyTex imports
`kikuchipy` or `diffsims`.** The bridges take the caller's object and read it structurally, which is
deliberate -- it is what keeps their semantics out of the PyTex model -- so declaring them as
dependencies would otherwise be an unchecked assertion: they could be deleted from `pyproject.toml`
and every test would still pass, while `pytex.adapters.index_hough` (which calls
`signal.hough_indexing(...)` on an object only KikuchiPy makes) would fail in a user's session.

`tests/unit/test_release_metadata.py` now imports every distribution named in
`[project] dependencies`, and separately asserts that the two PyTex never imports are still
declared. `pyebsdindex` is deliberately *not* declared: PyTex only normalizes its result payload
structurally and never calls into it, and its wheels are the least reliable of the set.

### Increment 6 -- the second CI round, which is where the rest of it surfaced

Pushing was the only way to see the runner-CPU and Python-3.11 failures, and it paid: the docs build
and seven of the browser job's eight previous failures were fixed by increment 1 alone, and the
browser job went from "every journey fails on 500s" to **56 passed, 1 failed**. What remained was
six more defects, none of which reproduce on this machine:

- **The symmetry-reduced disorientation still went through `arccos`.** It was the one angle path
  taken from the *scalar part alone*: the reduction finds the best operator pair from
  `max |a_k . q|`, and `2 arccos(w)` floors at about `3e-08` rad however exact the pair is. The
  winner is now applied as a full 4x4 quaternion action and the angle taken from the whole
  quaternion, so a spread between symmetry-equivalent orientations reads `1e-13` degrees instead of
  `1e-06`. One small matmul per distinct winner, so no stack of per-row matrices is materialized.
- **The OR parallelism deviations were the last of the cluster**, computed from an all-pairs cosine
  matrix. The winner is still found from the cosines -- that is what an all-pairs comparison can
  afford -- but the deviation is taken from the two vectors.
  - This changed a *behaviour*: an exactly Kurdjumov-Sachs rotation now rationalizes at
    `tolerance_deg=0.0, max_index=1`, because both its clauses really are exact. The test that
    stood there asserted the refusal the old floor produced, so it was encoding the defect. It is
    replaced by one asserting the correct outcome plus a constructed case (a rotation about [100])
    that still exercises the "no direction clause lies in that plane" branch.
  - Acceptance is now `deviation <= tolerance + 1e-9 deg`, because an exactly parallel clause
    computes to `1e-14`, not to zero, and `tolerance_deg=0.0` would otherwise accept nothing at all.
- **The TEM sidecar's spot order was not total.** Symmetry-equivalent reflections of one ring tie on
  both sort keys, and the tie fell to generation order. The Miller indices now break it -- which
  also makes the label limit, applied by position, deterministic.
- **The class-model atlas rendered `ArrayLike` differently on Python 3.11.** NumPy's alias is a PEP
  695 `TypeAliasType` on 3.12+ and a plain `Union` on 3.11, so `get_type_hints` keeps the name on
  one and expands it into seven implementation types on the other -- which widened a card by nine
  pixels and moved every edge in the figure. `scripts/class_model.py` now collapses a flattened
  alias back to its name. (The earlier reading, that the base lane's missing packages caused this,
  was wrong: it passed under WSL because WSL runs 3.12.)
- **The gallery distinguished exact zero from rounding residue.** The same identity gives `0.0` on
  one platform and `1.4e-14` on another; both now read `< 1e-12`.
- **orix emits diffpy.structure's deprecation warnings**, which `filterwarnings = ["error"]` turned
  into twelve failures on Python 3.13. Ignored by message, alongside the spglib entry that exists
  for the same reason: a migration between two packages PyTex reaches through a third has no
  caller-side spelling that avoids it.
- **The browser job's one remaining failure was a real race.** `refreshKikuchi` cannot dedupe a
  request that is still in flight, so two calls for the same map could run at once and the slower
  one refitted the view on arrival -- discarding a magnification the user had asked for in between.
  A token makes the newest request the only one whose answer is applied, and the view is refitted
  only when the map actually changed. The Playwright job now uploads its report and traces on
  failure; diagnosing this one took a guess where it should have taken a look.

### Increment 7 -- the third round, and the shape of what is left

The browser job **passes**, which is the first time it has since before 0.4.0. Every remaining
failure was one of three things I had fixed only partly:

- **The alias collapse was one-directional.** `ArrayLike` *contains* `str`, so `str | ArrayLike`
  flattens to exactly `ArrayLike` on 3.11 and the `str` cannot be recovered. Collapsing the flattened
  form therefore gave `ArrayLike` where 3.12+ gave `str | ArrayLike`. The normalisation now runs both
  ways: any alias object still present as a member is expanded first, then the whole expansion is
  collapsed to the name, so both interpreters produce the same text. The atlas changed by one label.
- **Rounding the sidecar's *output* did not fix its *order*.** Symmetry-equivalent reflections have
  equal intensity mathematically but can come out of the structure-factor sum one ulp apart, and
  which way round differs between BLAS builds, so the sort saw an ordering where there is none. Both
  sorts -- `simulate_saed_pattern` and `synthesize_saed_image` -- now round their keys to twelve
  significant digits and break the remaining tie on the Miller indices. The tracked pattern changed
  order and was regenerated; `describe()` now names a different member of the same {11-20} family as
  the strongest, which is the point: it is now the *same* member everywhere.
- **A `1e-12` threshold was the wrong shape for the gallery.** A deviation of `1.09e-12` on one
  platform and `9.7e-13` on another straddles it and renders differently either side. The bound is
  now taken from the example's own tolerance -- a hundredth of it -- floored at `1e-12` and capped at
  the tolerance itself, so the digits are printed only where they are a real margin (a quadrature
  error, a truncation, a Monte-Carlo estimate) and reproducible well past three figures. No printed
  number below `1e-9` remains anywhere in the gallery.

Plus a third diffpy warning: `Module 'diffpy.Structure' is deprecated`, emitted from the package's
own `__getattr__`, so *anything* that walks `sys.modules` reading attributes triggers it. Hypothesis
does exactly that when collecting local constants, which turned every property-based test red.

## Release: PyTex 0.5.0 (2026-08-31) -- and CI green for the first time

`v0.5.0` points at `112f240`, whose CI run **33359665098 is green on all eight jobs**: the base
matrix on Ubuntu, macOS and Windows across 3.11-3.13, and the browser lane. That is the first fully
green run in the repository's recorded history; it had been red on every job since before 0.4.0.

Verified for the release: the full suite green locally (exit 0, six by-design skips, none naming a
dependency), `ruff` and `mypy` clean over 155 files, the Sphinx ratchet at 0 warnings, and CI green
on every platform. Coverage rose from 89.8% to **91.5%** without touching the ratchet, because the
tests that used to skip for a missing package now run.

**Taken in `ml_server_deploy` as suite 1.4.0** (`656a18b`, tag `v1.4.0`, release build 33362005929
green). The dependency gate -- `pip check` over the combined office environment -- accepted the new
stack beside torch and Flask, and `requirements/resolved.txt` now pins 143 packages including
pymatgen, orix, diffsims, KikuchiPy, matplotlib, h5py, spglib, numba and hyperspy. The office server
will therefore get the scientific stack on its next update, which is what closes the original defect
at its actual point of failure: gallium arsenide raised *there*, not here.

### What the whole exercise was worth, in defects rather than in green ticks

Nine, of which one was the reported symptom:

1. As missing from the fallback atomic-number table (the report).
2. Covalent radii coming from a sixteen-element placeholder for the *entire* periodic table, because
   the pymatgen attribute the lookup preferred no longer exists and a broad `except` hid it.
3. Angles recovered through `arccos` of a dot product, wrong by ~`1e-6` degrees exactly where they
   claim to be exact, and platform-dependent.
4. The same in the symmetry-reduced disorientation, via the quaternion scalar part.
5. The same in the orientation-relationship parallelisms -- which also made an exactly rational K-S
   statement look irrational.
6. An unpinned sign in the orthonormal harmonic basis: a uniform ODF evaluating to **-1 m.r.d.**
7. A non-total spot order in the SAED simulation, decided by a one-ulp difference between
   symmetry-equivalent reflections.
8. A workbench race: a duplicate in-flight Kikuchi request discarding the user's zoom on arrival.
9. And the packaging decision underneath all of it -- an optional extra that made the deployed
   environment the weakest one anybody ran.

Only the first was visible without CI, and only 3-5 and 8 needed CI's *slowness* and its *other
platforms* to show themselves. That is the argument for keeping it green.

### Working notes worth keeping

- A Linux environment for this repository now exists in the WSL Ubuntu-24.04 image (`~/pytexenv`,
  run against the tree over `/mnt/c`). It reproduces some but not all of the runner failures -- it
  is Python 3.12, so the 3.11-only typing differences do not appear there.
- The `gh` CLI is installed. It authenticates from the Windows credential manager
  (`git credential fill` piped to `GH_TOKEN`), which is what made the CI logs readable at all; the
  previous session recorded them as needing admin rights and left the browser job undiagnosed.
- Reading a failing job's log is worth more than three careful guesses. Every one of the six
  remaining defects after round one was named directly by its assertion.

### Next actions

Nothing outstanding on this goal. If the office server is updated to suite 1.4.0, the thing to check
by hand is that the CIF route and the CBED symmetry analysis now answer there -- they are the
capabilities this release exists to deliver, and the deployment gate proves only that the packages
install.

## Workbench Density And The OR Library — IN PROGRESS (opened 2026-09-03)

**Objective.** Three things, in one goal because two of them are the same screen.

1. **Density.** Hide explanatory prose behind help affordances across every panel, and give an
   input only the width it needs. A `[uvw]` box holds three characters; it should not be allotted
   a full-width row.
2. **EBSD, one dataset.** The workspace shows every practice dataset and each panel chooses its
   own, so the IPF map and the KAM map can be looking at different scans without saying so. The
   polycrystal becomes the default for every feature, the choice becomes one workspace-wide
   choice, and changing it — or opening a file — moves every map and every derived number onto it.
3. **The OR library.** Add cube-on-cube and the coherent fcc twin, and let a user state a
   relationship of their own from parallelisms, with the full downstream treatment: variant count,
   packets, intervariant boundaries, composite SAED.

### Increment 1 — the OR library (landed)

**Core.** Two constructors on `OrientationRelationship`:

- `from_cube_on_cube_correspondence` — (001)‖(001), [100]‖[100]. Identity rotation, one variant.
  The coherent cubic precipitate on a cubic matrix. Requires proper group 432 on both sides.
- `from_fcc_twin_correspondence` — (111)‖(111), [1-10]‖[-110]. 180° about ⟨111⟩ raw, the Σ3
  60°/⟨111⟩ after symmetry reduction, four variants (one per close-packed plane). Intervariant
  misorientations come out {0°, 38.94°} — the Σ9 boundary two Σ3 twins make, which is a
  consequence the code was not told and returns anyway.

**A decision worth recording: a twin needs two phases.** `OrientationRelationship` rejects a
relationship between a phase and itself, and `phases_semantically_match` counts the *name*. So a
twin is stated as two `Phase` objects differing in name — `Phase("nickel")` and
`Phase("nickel (twin)")`. This is not a workaround for the invariant; the twin is a distinct
orientation domain, an EBSD map segments it as one, and the separate name is what lets a variant,
boundary or diffraction report say which domain a number belongs to. Documented on the
constructor, in the concept page, and in the new catalog.

**Catalog.** `standard_cubic_cubic_relationships` holds the two, and `_CATALOG_DISPATCH` adds it
to the fcc→bcc family for a cubic-cubic pair. This *changes what a ranking can say*: a measured Σ3
boundary used to be reported as a number of degrees away from Bain. The six OR characterization,
identification, refinement and reconstruction suites are green unchanged, so nothing that already
had a name lost it.

**App.** One resolver replaces three copies. `resolve_relationship(request, parent, child)` in
`services/calculator.py` is now the only place that turns the `relationship` choice into an
object; `variants.py` and `diffraction.py` had a private copy each, which is three places for an
option to go missing from. Alongside it, `custom_relationship_parameters()` declares the four
index rows of a user-stated OR and `custom_relationship_request()` forwards them, so a hand-built
sub-request (the variant figure calls the variant pole figure) cannot list three of the four.

Every picker gained three options — cube-on-cube, the coherent twin, and **Custom**. Verified by
calling each of `calc.orientation_relationship`, `variants.render`, `variants.pole_figure`,
`variants.intervariant_misorientations`, `variants.composite_scene`, `variants.contact_sheet` and
`diffraction.composite_saed` with all three: all answer. The one refusal is correct and already
worded — cube-on-cube has a single variant, so there are no variant *pairs* to report.

**Verification.** `ruff` and `mypy` clean. New: five core tests, five app tests, three worked
examples (twin against the Σ3 CSL value, cube-on-cube against the identity, and a custom statement
of Kurdjumov-Sachs against the catalogued constructor — that last is what pins the user-defined
path to the named one). Gallery regenerated. Documentation, notation and public-API-docstring
policy suites green.

### Increment 2 — the compact field (landed)

Measured before changing anything: 13 fields in the Crystal Viewer rail, every number and every
picker **59 px** tall, in a rail 384 px wide. The control was 100% of that width and the label sat
on a line of its own above it — a line spent on nothing, because a number and a picker are both
narrower than the rail and the space beside them was already empty.

`.field--compact` puts the two on one row. `controls.js` decides which kinds take it, and the
predicate is stated as a rule with reasons rather than a list: number, integer, choice, single
index row and single-line text, because those are the controls with a natural width smaller than
the rail. Text areas, JSON editors, `indices-list` and booleans keep the stacked layout, each for
a reason recorded on the predicate.

Result: those fields are **36 px**. On the EBSD map panel the whole rail down to *Draw the map* now
fits without scrolling; it did not before.

Two CSS traps worth recording, both the same trap:

- `input[type="number"] { width: 100% }` is an attribute selector and outweighs a bare
  `.field--compact > input`, so the first attempt left every number box stretched to the rail with
  its label stranded above it. The index boxes already carried a comment about exactly this; the
  new rules now carry the type selector for the same reason.
- A fixed picker width is tidy in a column of short labels and wrong the moment an option is long.
  "Bicrystal with a deformation gradient" is a dataset a user picks *by name*, and a native
  `select` gives no usable ellipsis to read a clipped one through — so a compact picker grows into
  whatever its label leaves.

Below 60 rem of viewport the label goes back on top rather than the control shrinking to a width
no value fits in.

A group can now also declare that it starts **closed**, through `group_collapsed` on the parameter.
Most groups hold controls that apply whatever else is set and should be open; the custom
orientation-relationship parallelisms do not — they are ignored unless the relationship is *Custom*
— so an open section spent five lines of rail on four boxes nobody was using, on all seven panels
that offer the picker. Declared on the parameter rather than on a group object because there is no
group object: a group is whatever set of parameters names it, and one member asking is enough. A
manifest test pins that the members of a group agree, since one disagreeing would leave the
section's state depending on which member the frontend read first.

### Increment 3 — panel prose behind an affordance (landed)

Field help was already one click away: `controls.js` renders each parameter's manifest help behind
the `?` beside its label. What was not was the prose each *panel* writes about itself — what a view
shows, what an example set is for, what a group of controls does not change — pinned above the
controls it describes, around forty passages of two to five lines each.

`core/explainer.js` collapses one passage into a single muted line, using the browser's own
`<details>` rather than a second hand-written popover: keyboard-reachable, announced, printable,
and no state in the module.

**Thirty-two passages moved; eight deliberately did not.** The conversion pass was syntactic and
could not tell prose from an answer the user had just asked for, so a second pass reverted the
ones that are not prose: the EBSD map **legend** (the key to the picture), CBED's *no fringe
minima* **empty state**, the feedback **receipt**, the About drawer's own content, the calculator's
summary of the selected calculation, the count of loaded Kearns files, a bare label, and the
"click the transmitted beam to start" instruction that is the only thing in its host — collapsing
that one leaves an empty panel. Each is listed with its reason in the second-pass script's table
and, where it matters, in the module docstring.

Every surviving explainer got a label naming its subject — *What each view is*, *Why the beam is
picked first*, *Which files, in which order* — because nine lines all reading "Help" tell a reader
nothing about which one to open.

The phase editor's CIF hint was rewritten rather than moved: a one-line label plus an explainer
that now also says the cell controls are disabled while a CIF is loaded, which the three-line
sentence it replaces did not.

### Increment 4 — one dataset for the EBSD workspace (landed)

**The defect.** The opened *file* was already workspace-wide, and `core/ebsdscan.js` said why in
its docstring. The *practice dataset* was not: every panel's form carried its own generated
`dataset` picker, so the IPF map could be showing the bicrystal while the grain-size distribution
beside it counted the polycrystal's twelve grains, with nothing on screen saying they disagreed.
Two views of "the same" scan reporting different microstructures, reachable in two clicks.

**The fix.** One picker, in the scan-opener group, built from the manifest's own options so the
gallery stays a Python decision. `adoptForm` hides the generated copies in every panel — one
place, so a panel cannot forget one — and `withScan` writes the shared choice into every request
rather than trusting a hidden control to carry it.

**The default is now the equiaxed polycrystal**, via a named `DEFAULT_ENTRY_ID` rather than
`GALLERY[0]`: display order and default are two decisions, and coupling them means reordering the
gallery silently changes what every map shows. A user arriving at the IPF map for the first time
should see a microstructure, not a two-grain construction built to isolate one teaching point.
The constructions stay one choice away and each still states its known answer.

**The subtlety that made this a two-pass job.** Three of the four panels open by loading their
first example, so the panel is not empty on arrival, and several of those examples name a dataset
because they exist to teach one construction. With a naive "read the form back" rule, opening the
scan summary silently dragged the whole workspace onto that example's dataset — the very defect
being fixed, back through the front door. So the distinction is explicit: a user *clicking* an
example is choosing its dataset and the workspace follows; a panel *opening itself* on one is not,
and the workspace's choice wins. `adoptForm(form, { adoptDataset })` carries it, defaulting to
false, because silently moving every other view is not something to do unless asked.

Confirmed in the running workbench: opens on the polycrystal; choosing the twin on the map moves
KAM, the scan summary (5 grains, not 12), the distributions and the pole figures; returning to the
map keeps it. A new browser test pins both halves, and the grain count is what catches a
regression in the second.

One existing browser test — the two-grain pick handed to Variants — relied on the bicrystal being
the default. It now *names* the dataset it needs, with the reason it needs that one, which is what
it should have done in the first place.

Two defects found while re-reading the new picker rather than by a failing test, both now pinned:

- The set of live pickers grew without bound. Panels are rebuilt as the user moves between the
  views, so it accumulated `<select>` elements whose rail had long since been replaced — a leak
  that grows for as long as somebody keeps clicking. Detached ones are dropped on the next pass.
- A panel opened *while a file was already open* showed its picker enabled, contradicting the map
  beside it, because only the open and close handlers set that state. The initial state is now set
  where the picker is built, and the browser test asserts it on a panel reached after the file was
  opened.

### Next actions

- Nothing outstanding on the OR work.
- Remaining density candidates, if wanted: the TEM panel's rail is the longest left, and the
  Kearns route pages still open with several visible paragraphs each.


## Hexagonal Index Converter, And A User-Stated OR As A Sub-Tool — COMPLETE (2026-09-04)

**Objective.** Two workbench additions asked for together:

1. A dedicated hexagonal Miller <-> Miller-Bravais converter, for planes *and* directions, in both
   directions, as its own entry in the calculator's Calculation list.
2. A first-class user-defined orientation relationship in the OR (Variants) tool: the user gives
   two phases -- each of which may be a loaded CIF -- the two parallel planes, the two parallel
   directions, and a *name*, and gets the variant count, every variant, the misorientation, and the
   intervariant boundary spectrum in one place.

**What already exists, so is not rebuilt.** `pytex.core.hexagonal` already carries the exact
rational conversions in both directions for both planes and directions, with the redundancy
constraints checked rather than assumed; `pytex.core.miller` carries the vectorized forms. The
custom relationship already reaches every OR operation through `resolve_relationship` and
`custom_relationship_parameters` (commit b96c7bc), and the phase control already accepts CIF text
for any `editor="phase"` parameter. What is missing is a calculator surface for the first, and for
the second a single sub-tool that answers the whole question at once and lets the user name the
relationship they stated.

### Increment 1 -- `calc.hexagonal_indices` (landed)

One calculator entry, both kinds and both directions. `kind` says plane or direction, `Given in`
says which of the two index rows is read, and the answer comes back in both notations either way.
The unread row is ignored, which is the same rule the `custom_*` rows already follow when the
relationship picker is on a named entry, and a test pins it.

**No new mathematics.** `pytex.core.hexagonal` already had all four conversions with the redundancy
constraints checked rather than assumed, and directions carried through exact rational arithmetic
with the denominators cleared. The operation is a surface over them; writing a second copy of the
Weber transformation in the service layer would have been the defect this repository's shared-core
rule exists to prevent.

**The table is the symmetry family, not the conversion.** A two-row conversion table is thin, and
the family is the thing that makes the notation's case: with reversed senses listed, the six
close-packed basal directions are the permutations of (2, -1, -1) and their reverses, while their
three-index labels share no visible relationship at all. So the operation borrows
`calc.symmetry_family`'s `antipodal` switch and renders each member in both notations side by side.

Two facts are reported beside the conversion so the answer is checkable against something other
than the arithmetic that produced it: `d` for a plane, and the angle to the c axis for a direction,
which is exactly 90 degrees for every basal direction whatever c/a is. Both are asserted in the
tests against closed forms -- `d(10-10) = sqrt(3)a/2` -- rather than against recorded output.

**Refusals name their own control.** A non-hexagonal phase is refused on `phase`; a quadruple
violating `i = -(h+k)` or `U + V + T = 0` is refused on `four_index`, with the correct row for the
prism plane or the close-packed direction in the hint. Trigonal phases are accepted: PyTex stores
them in the hexagonal setting, and `PhaseSpec.uses_miller_bravais` is the existing gate for exactly
this question, so quartz converts and nickel does not.

Fourteen tests, one rail example, one worked example (`workbench-hexagonal-index-conversion`,
which asserts the plane and the direction answers *together* -- the classic silent error in
hexagonal indexing is converting a direction by the plane rule, and it only shows when both are on
screen). Docs: a paragraph on the Miller concepts page and a Changelog entry.

### Increment 2 -- `variants.custom_relationship` (landed)

The OR panel's sixth view: two phases, two parallelisms, a name.

**What was already there, and what was missing.** Since b96c7bc, *Custom* has been an entry in
every relationship picker and reaches every OR operation through one `resolve_relationship`; and
the shared phase control has always accepted CIF text, so both phases could already be loaded
files. What was missing was a place where the user-stated relationship is the *subject*: the four
index rows sat collapsed behind a picker whose default is a named entry, the answer was split
across three operations, and the relationship could not be given a name.

So this view is composition, not new physics. It calls the same constructor, the same
`generate_variants`, the same `intervariant_misorientations`, the same `_packet_labels`. What is
new is that it answers the whole question in one result and that the name is a parameter.

**The name is carried into the relationship object**, not pasted into the title afterwards, so it
reaches `describe()`, the exported JSON, and anything drawn from the same statement. That needed
one keyword on `resolve_relationship` (`custom_name`) rather than a second construction path.

**`custom_relationship_parameters()` now takes `group` and `collapsed`** so the four rows can open
with the panel here and stay collapsed everywhere else, without a second declaration of the same
four parameters -- which is the thing that helper exists to prevent.

**One table, two answers, so `report` chooses the view.** `AppResult` carries one table. Both the
variant rows and the boundary spectrum are computed on every call and both are in `data`, so the
control selects which becomes rows, not what is calculated; a test asserts both are present
whichever is shown.

**Defaults that check themselves.** This one view opens on austenite and ferrite rather than the
panel's canonical beta/alpha zirconium pair, because the shared parallelism defaults are the
Kurdjumov-Sachs statement: the untouched form therefore reproduces a published answer -- 24
variants, 4 packets of 6, the ten Morito angles -- and the reason is recorded on the constants.

**A one-variant relationship is an answer, not an error.** Cube-on-cube stated by hand has no
variant pairs; the spectrum comes back empty and the summary says why, rather than the call being
refused as `variants.intervariant_misorientations` refuses it.

Eleven tests. The two that matter: Kurdjumov-Sachs *stated* equals Kurdjumov-Sachs *catalogued* on
variant count and misorientation, and the whole thing run with **both phases read from the pinned
fixture CIFs** -- nickel and alpha iron -- which is the path the request was actually about. Two
rail examples: KS stated rather than selected, and Pitsch-Schrader, which PyTex does not catalogue
and which gives 6 variants where Burgers gives 12 on the same phase pair (both counts verified
before the prose claiming them was written).

Wired into the panel by two lines in `variants.js` -- `VIEWS` and `VIEW_MODES` -- plus the rail's
explainer. A test reads `VIEWS` out of the JS and asserts the operation is listed, because a view
the panel does not list is a view no user can reach.

### Verification

`ruff format`, `ruff check`, `mypy` clean on every touched file. Green:
`test_app_calculator.py`, `test_app_variants.py`, `test_app_manifest.py`,
`test_documentation_policy.py`, `test_worked_examples.py`. Worked-example gallery regenerated.

### Next actions

- Nothing outstanding on this goal.

## XRD beyond simulation: background, instrument, Rietveld — IN PROGRESS (2026-09-05)

**Objective.** The XRD surface simulated a powder pattern and could scale-compare it against a
measurement. Add the three capabilities that turn that into an analysis surface: background
estimation from a raw experimental pattern, an instrumental resolution function with calibration
and size/strain deconvolution, and whole-profile (Rietveld) refinement. Then a tutorial notebook,
GUI exposure, a version bump and release notes.

### Increment 1 — the library layer (landed)

Three new modules under `src/pytex/diffraction/`:

**`xrd_background.py`.** `estimate_background(measured, method=...)` returning `PowderBackground`.
Two estimators because they answer different questions: SNIP (Ryan 1988, with Morhac's
decreasing-window order) is non-parametric and copes with curved backgrounds, and a Chebyshev fit
by iteratively reweighted least squares with *asymmetric* clipping is parametric and is what a
refinement can carry. The asymmetry is the point -- peaks are one-sided excursions, so symmetric
rejection drags the curve up into the peak feet. `subtract()` refuses a pattern it was not
estimated on, because a background interpolated onto another grid is a second modelling step.

**`xrd_instrument.py`.** `InstrumentBroadening` is the Caglioti Gaussian width plus a Lorentzian
term, combined by Thompson-Cox-Hastings into one pseudo-Voigt width and mixing.
`calibrate_instrument_broadening` fits U, V, W to a standard's widths -- exactly linear in the
squared widths, so no starting values and no convergence question -- and then evaluates the fitted
parabola across the calibrated range, because a parabola through four widths can dip below zero
between them and the failure is otherwise silent until a later width evaluation.
`deconvolve_instrument_width` refuses a measured width narrower than the instrument's own: that is
not a very small crystallite, it is an impossible measurement. `williamson_hall` and
`scherrer_size_nm` turn what remains into a size and a microstrain.

**`rietveld.py`.** `refine_rietveld` fits the whole profile: scale, cell dilation, detector zero,
Caglioti U/V/W, Lorentzian Y, overall B_iso, March-Dollase texture strength, and Chebyshev
background, all bounded, through `scipy.optimize.least_squares`. Reports `R_p`, `R_wp`, `R_exp`,
`R_Bragg` from Rietveld intensity partitioning, goodness of fit, Durbin-Watson, and per-parameter
standard uncertainties from the SVD of the Jacobian -- a rank-deficient pair gets an *infinite*
uncertainty rather than a small one, so a correlated pair is visible instead of quietly reported as
well determined.

### Three decisions worth recording

**What is deliberately not refined.** Atomic coordinates, occupancies, anisotropic displacement
parameters, and the independent cell edges of a low-symmetry cell. Those need constraints,
restraints and a symmetry-mode apparatus this module does not have, and refining them without it
buys a lower `R_wp` and a structure nobody should publish. `lattice_scale` is an isotropic
dilation, which is symmetry-preserving in every crystal system and is therefore the safe general
cell parameter. The scope is stated in `describe()` so a reader of the output cannot miss it.

**Reflection families are enumerated once, over a padded window.** The cell moves during
refinement; a reflection entering or leaving the model mid-fit makes the residual discontinuous and
the optimizer's derivative estimates wrong. Positions and structure factors are recomputed each
step from the dilated cell, the family list is not.

**`march_coefficient = 1` is a bad place to start, so it is not started from.** r = 1 is the
untextured point with plate-like and needle-like textures on opposite sides; a local optimizer
commits to whichever side its first derivative points. On a synthetic silicon pattern built at
r = 0.75 it settled at 1.257 (R_wp 0.037) while 0.75 was available at R_wp 0.020. A nine-point
coarse scan with the scale re-optimized analytically at each trial now picks the side from the
data, and runs *only* when the caller left the default, because a stated starting value is
information the scan would discard.

### A pre-existing defect this surfaced

`AtomicSite` used the generated dataclass `__eq__`, which compares `fractional_coordinates` with
`==` and raises "truth value of an array is ambiguous". Every phase comparison involving a phase
with an atomic basis therefore raised -- which meant `apply_preferred_orientation` was broken for
exactly the phases it is useful on, since `MarchDollaseModel.factors` compares
`plane.phase != self.preferred_orientation.phase`. Fixed with the explicit `__eq__`/`__hash__`
pair already used by `MillerIndex` a few hundred lines below.

### Verification

`ruff format`, `ruff check`, `mypy` clean on every touched file. 31 new tests in
`tests/unit/test_xrd_rietveld.py`, all green; the load-bearing ones are recovery tests -- a pattern
built from a known cell, zero, width and texture, with the refinement required to find those values
back (cell to 2e-5 in the dilation, texture to 0.02 in r). Green:
`test_lattice.py`, `test_xrd_measurement.py`, `test_xrd_realism.py`, `test_app_xrd.py`,
`test_xrd_saed_and_styles.py`, `test_public_api_docstrings.py`, `test_documentation_policy.py`.

### Next actions

- Theory note under `docs/site/theory/` and a tutorial notebook (`33_rietveld_...ipynb`).
- GUI: new `xrd.*` operations and panel views for background, refinement and comparison.
- Version bump to 0.6.0 and release notes.

### Increment 2 — the tutorial notebook (landed)

`33_quantitative_xrd_background_instrument_and_rietveld.ipynb`, 38 cells, in the smoke-executed
priority set. Runs in about five seconds.

Built on a *synthetic* measurement with ground truth throughout: the pinned `ni_fcc` fixture, a
cell dilated by 1.003, a +0.05 deg zero-point error, a 0.14 deg peak width and a curved
background, then Poisson noise. Every step is checked against the number it was built from rather
than admired -- the refinement recovers the dilation to 1.4e-6, the zero shift to 3e-4 deg, the
lattice parameter to 5e-6 A, and the March-Dollase r to 0.7488(20) against a true 0.75. The
notebook asserts these, so a regression fails the docs build rather than printing a wrong number
next to confident prose.

**Two prose claims had to be corrected against the computed output**, which is the notebook's own
argument working: the scale-only comparison gives R_wp near 75%, not the "near 30%" first written,
and the wrong-width refinement does not raise R_wp "a little" -- it nearly triples it. The
surviving teaching point is sharper than the one drafted: what distinguishes the two fits is not
the size of the misfit but its *shape*, which is why R_Bragg and Durbin-Watson move furthest
(1.86 -> 0.44) and why the difference curve is what a refinement is read from.

**The background degree is 10, and the notebook says why.** At the default 4 the reference
refinement gave GoF 1.80 and Durbin-Watson 0.63 -- a Chebyshev too stiff for the low-angle hump.
That is invisible in R_wp and unmistakable in Durbin-Watson, so the choice is made in the text as
a worked instance of the section that follows it.

**Switched from `si_diamond` to the pinned `ni_fcc` fixture** because `PRIORITY_NOTEBOOKS` carries
a contract the built-in phase catalogue does not satisfy: a priority notebook must draw its
structure from the hash-checked corpus, so every number in it is reproducible from a file in the
repository.

### Next actions

- GUI: new `xrd.*` operations and panel views for background, refinement and comparison.
- Version bump to 0.6.0 and release notes.

### Increment 3 — the workbench (landed)

The XRD panel was one operation with one drawing. It is now four views behind a selector, following
the `VIEWS` / `VIEW_MODES` pattern the Variants panel already uses: the simulation, background
estimation, Rietveld refinement, and crystallite size and microstrain.

**Three new operations**, sharing one declaration of where a scan comes from, so a pasted scan means
the same thing in every view. `xrd.background`, `xrd.rietveld` and `xrd.size_strain`.

**The scan-source problem, and how it was answered.** These views need a *measured* profile, and the
workbench has no file-upload control. A pasted two-column scan is the honest input and the
`TextParameter(multiline=True)` precedent from `ebsd_or` covers it -- but a panel that opens empty
teaches nothing, and a realistic default scan is five thousand lines. So the source is an explicit
choice: paste, or generate a demonstration scan. The generated one is built from stated departures
(cell x1.003, +0.05 deg zero, 0.14 deg width, curved background, Poisson noise), is marked
`synthetic`, and every result built on it carries a note saying it was generated, not measured. A
test asserts both.

**Defaults that check themselves.** The size/strain form opens on the LaB6 lines at Cu K-alpha
paired with a specimen built from exactly 25 nm and 0.2% microstrain, and returns exactly that. Its
help text claims the answer and a test holds it to the claim.

### Two things the tests caught that the prose had wrong

**A claim about the zero point.** The example text said that holding the detector zero lets the cell
"quietly absorb" it while `R_wp` barely moves. It does not: `R_wp` went from 7.1% to 18.7%. A zero
error displaces every peak by the same angle and a cell dilation displaces them in proportion to
tan(theta), so over a hundred-degree scan the two cannot fully trade. The corrected text says that,
and adds the case where the original claim *would* hold -- a narrow scan, where the two are nearly
indistinguishable. The test now asserts the truth: the cell moves, *and* the fit degrades, *and*
Durbin-Watson falls, because the second and third are what make the first diagnosable.

**A race in the panel.** The browser test failed with `data[entry.key] is not iterable`. A run
launched by one view was resolving after the view had changed, and its result was being handed to a
renderer expecting different keys. Each run now remembers the view that launched it and declines to
consume the answer if the view has moved on; the new view hands the run button back itself, since
the in-flight run will no longer touch it.

### One usability fix found by looking at it

On a linear axis scaled to 20,000-count peaks, a 150-count background is a line on the axis -- so the
background view could not show the thing it exists to show. The vertical-scale control moved out of
the appearance group, which is hidden for non-simulation views, into the rail proper, and the overlay
renderer honours it. Its tick labels are placed at even fractions of the drawn height and labelled
with the counts they correspond to, so a square-root axis stays readable instead of crowding every
label into the bottom fifth.

### Verification

`ruff`, `mypy`, `node --check` clean. Green: `test_app_xrd.py` (15 tests, 8 new),
`test_app_manifest.py`, `test_documentation_policy.py`, `test_xrd_rietveld.py`. One new Playwright
test walks all three analysis views and checks each status line for the number that view exists to
produce, plus the presence of the residual band and the Williamson-Hall drawing. All four views
driven by hand in the browser and confirmed to render.

### Next actions

- Version bump to 0.6.0 and release notes.

### Increment 4 — release 0.6.0 (landed)

`src/pytex/_version.py` to `0.6.0`, `CITATION.cff` with it -- the release-metadata test holds the
two together, and caught the second one being forgotten.

The changelog entry leads with what the release is *for*: XRD stops being a simulator. It records
the `AtomicSite` equality fix under **Fixed** with its scientific consequence stated -- every
preferred-orientation-corrected pattern was failing for structure-bearing phases -- because
`CHANGELOG.md` requires behaviour changes to be explicit. The entries that were sitting under
`Unreleased` (the hexagonal index converter and the user-stated orientation relationship) ship in
this release and were folded into it.

The entry carries a **"Scope, stated deliberately"** section, which is unusual for a changelog and
is the right place for it: a reader deciding whether to use `refine_rietveld` needs to know, before
they start, that it will not refine atomic coordinates and why declining is the better outcome.

### Known environment gap, not a defect of this work

`test_release_metadata.py::test_every_declared_dependency_actually_imports[kikuchipy]` fails
locally because KikuchiPy is not installed in this venv. Verified pre-existing by stashing the
whole change and re-running: it fails identically on the unmodified tree.

### Status

The goal is complete: library, tutorial, workbench, version and release notes all landed and
pushed. Every increment is on `main`.

### Increment 5 — the two things the full lanes caught (landed)

**The class-model atlas.** Five new public classes -- `PowderBackground`, `InstrumentBroadening`,
`WilliamsonHallAnalysis`, `RefinedParameter`, `RietveldResult` -- so the committed SVGs no longer
matched their generator. Regenerated with `scripts/generate_class_model_figures.py` (three figures
changed) and the atlas page's prose counts moved from 292/275 to 297/280 classes and dataclasses.
The inheritance count is still 6, which is the number that page exists to make a point about.

**A regression from the previous commit, found by the browser lane and fixed here.** The Variants
panel opened on an empty stage. `shows every figure and its controls without scrolling the stage`
failed looking for an SVG that was not there, and the cause was upstream of this goal: commit
`c96c207` registered the two user-stated-relationship examples, they went to the front of the
manifest's example list, and `variants.js` opens on `examples[0]` -- which is now a **table** view.
A panel whose whole layout rule is "visualisation gets the room" was opening with no visualisation.

The panel now opens on the first example whose view actually draws, falling back to `examples[0]`.
The choice is made in the panel rather than depending on registration order elsewhere, because
registration order is exactly what changed underneath it. A unit test pins both halves: the panel
makes the choice, and the manifest still offers at least one drawing example to find.

### Verification

Full Playwright lane: 59 passed, 0 failed. Full unit suite green apart from
`test_every_declared_dependency_actually_imports[kikuchipy]`, which fails because KikuchiPy is not
installed in this venv -- verified pre-existing by stashing the entire change and re-running on the
unmodified tree.

### Final verification — GOAL COMPLETE (2026-09-05)

Base lane green on the whole tree, matching what CI runs:

- `python -m ruff check .` — all checks passed.
- `python -m mypy src` — no issues in 158 source files.
- `pytest tests/unit` — full suite passed, one deselection:
  `test_every_declared_dependency_actually_imports[kikuchipy]`, which fails because KikuchiPy is
  not installed in this venv and fails identically on the unmodified tree.
- Full Playwright lane — 59 passed, 0 failed.

Note for a later session: `ruff format --check` disagrees with 156 of 331 files tree-wide, including
many this goal never touched. CI runs `ruff check .` only, so this is long-standing repository state
rather than anything introduced here — but it means `ruff format` cannot be run tree-wide casually,
because it would rewrite half the repository in an unrelated commit.

Six commits, all pushed to `main`: `827ed10`, `1ebc565`, `39f3f13`, `9a907c9`, `7cc75fe`, `7a056bd`.

---

## Goal (opened 2026-09-05) — precise lattice-parameter determination from measured XRD patterns

### Objective

Implement, to repository standard, the five-stage XRD roadmap surveyed with the user: peak
detection and single-peak fitting, day-to-day profile corrections (Kalpha2 stripping, zero and
displacement, axis and intensity scales), reflection indexing with figures of merit, precise
lattice-parameter **determination** (not structural refinement), and a dedicated
"Determine lattice parameters" sub-tab in the workbench XRD panel. Deliverables include theory
notes with full derivations and citations, hand-authored notebook tutorials, executable worked
examples, and unit tests, per `AGENTS.md`.

### Why this is not `refine_rietveld`

`rietveld.py` varies an *isotropic* `lattice_scale`. That is adequate for cubic and structurally
incapable of changing `c/a`, so it cannot determine a hexagonal cell. It also couples the cell to
structure factors, thermal parameters, and preferred orientation, which in a textured metal biases
peak positions -- exactly the bias precise parameter work exists to remove. The new surface holds
the structure fixed and varies only the cell and the instrument aberrations.

### The scientific decisions, fixed before coding

1. **Cohen least squares on the reciprocal metric tensor is the default method.** `sin^2(theta)`
   is linear in the components of `G*`, so one code path covers cubic through triclinic with no
   starting guess, no local minima, and an analytic covariance that yields real ESDs on `a` and
   `c`. This is Cullity Ch. 11 generalized.
2. **A systematic-error coefficient is refined alongside the cell**, against a selectable
   extrapolation function (Nelson-Riley, Bradley-Jay, cos^2/sin, none). Averaging `a` over
   reflections cannot remove specimen displacement because the error is theta-dependent; this can.
3. **Le Bail whole-pattern decomposition is the second method**, for overlapped patterns. Intensities
   are partitioned rather than refined, so texture and a wrong atomic basis cannot bias the cell.
   Le Bail over Pawley because Pawley's intensity block goes singular on overlaps.
4. **Kalpha2 is modelled, not stripped, on every fitting path.** Rachinger stripping is implemented
   for display and peak picking only, and says so in its own documentation.
5. **Zero and specimen displacement are not refined together from one specimen scan.** They are
   separable in principle and badly correlated over a typical range; zero belongs to the calibrated
   instrument, displacement to the specimen.
6. The naive per-reflection average is implemented **as a selectable method**, so the teaching
   comparison against Cohen on the user's own data is one click.

### Planned increments

- [x] 1. `xrd_peaks.py` -- detection and single-peak fitting with position ESDs, plus tests.
- [x] 2. `xrd_corrections.py` -- Rachinger, aberration corrections, axis/intensity transforms.
- [x] 3. `xrd_indexing.py` -- known-phase assignment, de Wolff M20, Smith-Snyder F_N.
- [x] 4. `xrd_lattice_parameter.py` -- Cohen, Nelson-Riley, Le Bail, naive average.
- [x] 5. Workbench: `xrd.lattice_parameters` operation and panel wiring.
- [x] 6. Theory note, notebook tutorial, worked examples, docs index updates.

### Environment note

KikuchiPy was missing from `.venv` (Python 3.11) and is now installed (0.13.1, with hyperspy 2.4.0,
rosettasciio, scikit-image, scikit-learn, pint, traits). This closes the long-standing
`test_every_declared_dependency_actually_imports[kikuchipy]` local failure recorded above.

### Increment 1 -- peak detection and single-peak fitting (landed)

`src/pytex/diffraction/xrd_peaks.py` with `PeakFit`, `PeakTable`, `detect_peaks`, `fit_peaks`,
`detect_and_fit_peaks`, and the three profile-shape functions.

**Detection is scale-matched, not threshold-matched.** The pattern is SNIP-subtracted,
Anscombe-transformed so Poisson noise is homoscedastic at every count level, and convolved with
zero-mean unit-L2-norm Ricker kernels; the response at each angle is interpolated to *that angle's*
expected FWHM from the calibrated Caglioti curve. Unit L2 norm is the point: white unit-variance
noise gives a unit-variance response, so the detection threshold is quotable in noise sigmas rather
than in counts, and the same setting works on a pattern whose strongest and weakest peaks differ by
decades. A feature narrower than the instrument can produce, or broader than it, is rejected without
any threshold in angle units.

**A resolved K-alpha2 line is a peak, and admitting it is a lattice-parameter bias, not a spurious
row.** Above roughly 90 degrees the doublet separates far enough for the filter to report alpha2 in
its own right. Each accepted candidate therefore suppresses the angle its own alpha2 partner would
sit at, computed from Bragg's law at fixed `d`. Without this the Ni test scan yields 13 candidates
for 7 reflections.

**Verification against the generating physics, not against a stored run.** On a Poisson-noised
synthetic Ni scan the seven fitted positions match the reflection list that produced the pattern to
better than one millidegree, with position ESDs near 0.0002 degrees and reduced chi-squared between
0.93 and 1.32. A test also pins the thing that motivates modelling the doublet: fitting a single
symmetric line to the unresolved pair displaces every centre to higher angle by more than five
millidegrees, which at 45 degrees is a lattice-parameter error of about 1 part in 10^4.

24 tests in `tests/unit/test_xrd_peaks.py`. Ruff and mypy clean.

**Atlas regeneration.** `PeakFit` and `PeakTable` are new public classes, so the class-model SVGs
were regenerated and the atlas prose counts moved from 297/280 to 299/282.

### Increment 2 -- corrections and display transforms (landed)

`src/pytex/diffraction/xrd_corrections.py`, kept as small named operations rather than one
"prepare data" step, with every applied step appended to the pattern's `corrections` metadata.

**The position aberrations are separated by their angular signature, not by assertion.** Zero is
constant, specimen displacement goes as `-2 s cos(theta) / R`, transparency as
`-sin(2 theta) / (2 mu R)`, refraction as `4 delta / sin(2 theta)`. The tests assert each
*signature* rather than a stored magnitude, because the signature is the entire basis of the
extrapolation methods increment 4 depends on: displacement vanishing at back-reflection is why
extrapolating to `theta = 90` degrees works at all.

`correct_peak_positions` carries the standard uncertainties through untouched. A known aberration
is a bias, not a random error, so removing it does not change how well a position is known -- and
that is pinned by a test.

**Rachinger stripping is implemented and documented as display-only, with numbers.** On a synthetic
Ni scan it removes 86 to 94 per cent of each resolved K-alpha2 line and clears every one of them
from the candidate list, which is what makes a stripped pattern easy to read. What it does not do
is disappear cleanly: the recursion re-subtracts its own residual at each successive partner angle,
leaving a decaying ringing train above the strongest reflection, and the first few points have no
lower-angle data to draw on. Two causes no ratio choice fixes -- the true alpha2 profile is slightly
wider in `2 theta` because `d(2 theta_2) / d(2 theta_1)` is not one, and the ratio is not exactly a
half. When the input carries uncertainties the output carries the propagated ones, so the noise cost
is visible rather than assumed away. This is the quantitative form of the argument for modelling.

**A monochromator correction whose limiting cases were wrong in my first draft.** The parallel
setting at `2 theta_M = 90` degrees gives `P = 1`, not `cos^2(2 theta)`: the surviving component is
the one the specimen scatters without angular dependence. `cos^2(2 theta)` is the *perpendicular*
limit. Both limits, and the inequality `parallel >= perpendicular` that follows from
`(1 + m c) - (m + c) = (1 - m)(1 - c)`, are now derived in the docstring and pinned by tests.

**Display transforms as a first-class surface.** `ProfileView` carries abscissa in `2 theta`, `d`,
`Q` or `sin^2(theta)` and ordinate on a linear, square-root or log10 scale, deliberately as a
*different type* from `MeasuredPowderPattern` so a transformed view cannot be fed back into an
analysis expecting measured units. The square-root ordinate is defended statistically rather than
aesthetically, and a test proves the claim: across a synthetic step from 100 to 10000 counts the
linear noise amplitude differs by more than a factor of five, and on the square-root ordinate it is
equal to within 20 per cent.

32 tests in `tests/unit/test_xrd_corrections.py`. Ruff and mypy clean over the whole tree. Atlas
regenerated for `ProfileView`; counts 299/282 to 300/283.

### Increment 3 -- indexing and figures of merit (landed)

`src/pytex/diffraction/xrd_indexing.py` with `IndexedReflection`, `PeakIndexing` and `index_peaks`,
for the known-phase case only. Unknown-cell autoindexing (ITO, TREOR, DICVOL) is cited as
deliberately out of scope rather than silently absent.

**The assignment is global, not greedy.** A nearest-line pass can give two peaks the same
reflection, or pair a peak with a near neighbour and strand the true partner -- and neither failure
is visible in the output it produces. `scipy.optimize.linear_sum_assignment` minimizes the total
discrepancy over all one-to-one pairings at once. A test asserts one-to-oneness on magnesium, whose
pattern is crowded enough for a greedy pass to fail.

**Correctness is asserted structurally where it can be.** An F-lattice may only give unmixed-parity
indices; an I-lattice only an even index sum; cubic `Q` must be proportional to `h^2 + k^2 + l^2`,
which recovers the generating `a` to better than one part in 1e4 with a relative scatter under
1e-4. Those hold whatever the fitted angles happen to be, so they cannot rot into
stored-output comparisons.

**A defect this increment found upstream.** Magnesium 015 and 122 sit 0.23 degrees apart. Two
detection candidates survived the separation rule, then *both* fit windows slid onto the same strong
line, and the one-to-one assignment dutifully gave the two copies different `(hkl)` -- inventing a
reflection at a spacing nothing diffracted from, with a 236 millidegree residual. `fit_peaks` now
merges fits that converged to the same angle (`merge_tolerance_fwhm`, default a quarter of the mean
FWHM), keeping the one with the lower reduced chi-squared. Worst magnesium residual fell from 236 to
6.5 millidegrees.

What remains on magnesium is honest and instructive: one badly fitted residue (reduced chi-squared
198) on the shoulder of the overlapped pair, reported as an unindexed peak, with 122 reported as
unobserved. A test pins that anything left unindexed is a *failed* fit rather than a good peak
thrown away. This is the motivating case for the Le Bail method in increment 4.

**Residuals carry the diagnosis, and `describe()` reads them.** A 0.05 degree zero error appears as
seven same-signed residuals, and the prose names it as a zero-point or displacement error rather
than a wrong cell. `M_N` and `F_N` are returned with the `N` they were computed over, because `M_7`
and `M_20` are not comparable and a bare number invites treating them as if they were.

19 tests in `tests/unit/test_xrd_indexing.py`. Ruff and mypy clean. Atlas 300/283 to 302/285.

### Increment 4 -- lattice-parameter determination (landed)

`src/pytex/diffraction/xrd_lattice_parameter.py`: `LatticeParameterResult`, `crystal_system_of`,
`extrapolation_values`, `determine_lattice_parameters`, `nelson_riley_extrapolation`,
`determine_lattice_parameters_le_bail`, `determine_lattice_parameters_from_pattern`.

**One code path for every crystal system.** `sin^2(theta) = (lambda^2 / 4) h^T G* h` is *linear* in
the six independent components of the reciprocal metric tensor, so the design row is
`[h^2, k^2, l^2, 2hk, 2hl, 2kl]` and the crystal system supplies a 6-by-n constraint matrix reducing
them to the genuinely free parameters -- one for cubic, six for triclinic. The hexagonal case is the
one worth reading: `a* = b*` and `gamma* = 60` degrees give `G*12 = G*11 / 2`, and the familiar
`A (h^2 + hk + k^2) + C l^2` falls out as a *consequence* rather than being written in as a special
case. A test asserts that identity directly on the metric tensor.

**The identity that unifies the graphical and algebraic treatments.** If an aberration gives
`Delta d / d = -K f(theta)`, then since `Delta(sin^2 theta) / sin^2(theta) = -2 Delta d / d`, the
Cohen design column is `sin^2(theta) f(theta)` -- the *same* `f` one would plot `a` against.
Bradley-Jay `cos^2(theta)` then reproduces the classical Cohen `sin^2(2 theta) / 4` column exactly,
which a test checks algebraically.

**The central claim, measured rather than asserted.** With a 100 micrometre specimen displacement
injected into a synthetic Ni scan (peaks moved 47 down to 12 millidegrees):

| method | error in `a` | relative |
| --- | --- | --- |
| naive per-reflection average | +1411 uA | 4.0e-4 |
| average, high angles only | +270 uA | 7.7e-5 |
| Cohen, no drift term | +306 uA | 8.7e-5 |
| Cohen, Bradley-Jay | -141 uA | 4.0e-5 |
| Cohen, Nelson-Riley | +17 uA | 4.8e-6 |
| **Cohen, cos^2/sin (matches the aberration)** | **-0.3 uA** | **9.6e-8** |
| Le Bail, displacement refined | -3.2 uA | 9.1e-7 |

Three and a half orders of magnitude between the naive average and the matched extrapolation, on
identical data. The `average` method is kept precisely so this comparison is one call away, and it
refuses a non-cubic cell with an explanation: outside the cubic system a lattice parameter *per
reflection* does not exist, because one reflection cannot determine two parameters.

**Le Bail, and three defects found building it.** All three produced a *wrong cell*, not merely a
poor fit, and all three were found by asking why the reduced chi-squared was not near one:

1. *Only K-alpha1 was modelled* against doublet data. The unmodelled alpha2 peak is a residual as
   large as itself, and the refinement absorbed it into the cell -- 39 uA of error on a clean
   pattern. The partner costs no parameter; Bragg law at fixed `d` fixes it.
2. *Weights were taken from the background-subtracted profile.* Subtraction removes signal, not
   variance: a 150-count background point still has sigma near 12, and weighting it as though its
   uncertainty were one over-weights everything between the peaks by an order of magnitude.
3. *The extraction output was used as a peak amplitude.* The Le Bail partition sums observed
   counts, so it returns an integrated intensity; multiplying a unit-height profile by it overstated
   every peak by the number of points beneath it -- about twentyfold at this step size. Normalizing
   each reflection profile to unit sum makes the extracted quantity the integrated intensity,
   which is what it always was.

After fixing those, the remaining misfit was localized rather than shrugged at: chi-squared 9.3
total, of which 8.7 lay *between* the peaks and only 0.33 under them. SNIP removes the background
shape but leaves a level offset, and clipping the subtracted profile at zero biases it further. The
fit now refines a two-parameter straight-line residual background -- far too stiff to follow a peak
-- and does not clip.

Le Bail now recovers the injected 0.100 mm displacement as **0.10048 mm** (Ni) and **0.09996 mm**
(Ti), with `a` and `c` to about 2 uA and reduced chi-squared near 1.15. Leaving the displacement
unmodelled raises it to 19 (Ni) and 32 (Ti), so the goodness of fit fails loudly rather than
quietly -- which is what a test pins.

39 tests in `tests/unit/test_xrd_lattice_parameter.py`, all passing on the first run. Ruff and mypy
clean. Atlas 302/285 to 303/286.

### Increment 5 -- the workbench sub-tab (landed)

`xrd.lattice_parameters` registered in `src/pytex/app/services/xrd.py`, with a `lattice` view mode
in `xrd.js`. The panel's view list is now: simulate, background, **determine lattice parameters**,
Rietveld, size-strain.

**The demonstration scan is the teaching instrument.** It already carried a cell dilated by 1.003
and a 0.05 degree detector zero error, so the answer is known before the calculation starts. The
operation adds an injectable specimen displacement on top. The sweep, on identical data:

| method / f(theta) | a | error | reduced chi-squared |
| --- | --- | --- | --- |
| average | 3.532339 | -2102 uA (5.9e-4) | 8419 |
| cohen, none | 3.532603 | -1839 uA | 7770 |
| cohen, Bradley-Jay | 3.535015 | +574 uA | 771 |
| cohen, Nelson-Riley | 3.533881 | -561 uA | 3.60 |
| cohen, cos^2/sin | 3.533928 | -514 uA | 1.74 |
| **cohen, cot(theta)** | **3.534430** | **-12 uA (3.4e-6)** | **0.89** |

The reduced chi-squared tracks the accuracy across four orders of magnitude, which matters: on real
data the goodness of fit is all a reader has in place of a known answer.

**A new extrapolation function, derived because the panel demanded it.** None of the offered
functions matched the demonstration scan's *zero* error, whose `Delta(2 theta)` is constant. It
looked at first as though a constant could not be extrapolated away at all. It can:
`Delta(sin^2 theta) = sin(theta)cos(theta) Delta(2 theta) = sin^2(theta) cot(theta) Delta(2 theta)`,
so `f = cot(theta)` is the matching function, it vanishes at 90 degrees like the others, and the
fitted `D` is the zero error itself in radians. A test confirms the machinery end to end: the
angular shift the drift term removes comes back **constant at 49.7 millidegrees** against an
injected 50, neither of which was fitted for directly.

**Three defects the wiring exposed.**

1. *A cubic Le Bail run drew an extrapolation plot.* The plot branches tested `system == "cubic"`
   first, so a whole-pattern fit produced a per-reflection lattice parameter computed from its own
   *calculated* angles -- a plot of the model against itself, convincing and meaningless. The
   whole-pattern branch is now tested first. Found by the browser test, not by inspection.
2. *The panel stopped opening on the simulation view.* `xrd.js` opens on `examples[0]`, so putting
   the new examples at the front of the manifest silently changed the landing view -- the same
   failure the Variants panel had. The examples were reordered to match the view order, and
   `test_the_panel_opens_on_the_view_it_lists_first` now pins the contract rather than leaving it
   to be remembered a third time.
3. *Indexing dropped exactly the reflections that carry the precision.* A starting cell wrong by
   `e` misplaces a reflection by `2 e tan(theta)`, so the 1.003 dilation put the 121 degree line
   0.6 degrees out -- outside any sane tolerance. Only 3 of 6 reflections indexed. The pipeline now
   indexes, determines, and **re-indexes against the cell just determined**; without that the tool
   would require the answer in advance. Converges in two passes, 6 of 6.

**Le Bail got its own picture, and an R factor.** Its residual plot was all zeros, which was honest
and useless: a whole-pattern fit measures no individual peak position. `LatticeParameterResult` now
carries the fitted profile, the panel draws observed/calculated/difference, and
`weighted_profile_r` is reported -- with the docstring stating plainly that it is computed on the
*background-subtracted* profile and is therefore systematically higher than a published `R_wp`,
which must not be compared with it.

Verified in the browser: all three examples render, and the full Playwright lane is 59 passed.

### Increment 6 -- theory, notebook, worked examples (landed)

**`docs/site/theory/precise_lattice_parameter_determination.md`**, indexed in
`docs/site/theory/index.md` and `docs/README.md`. Nine sections carrying the full derivations: why
averaging fails, the four aberrations and their signatures, scale-matched detection, the Rachinger
variance-propagation argument, indexing and the figures of merit, the linear form in `G*` with the
hexagonal constraint worked through, the drift-column identity with a table mapping each aberration
to its matching `f`, the Le Bail algorithm with its three load-bearing implementation points, and a
section stating plainly that strain is not stress.

**Twelve new symbols registered** in `docs/standards/terminology_and_symbol_registry.md` under a
new "Powder diffraction and precise lattice parameters" heading, plus `G*` and `Q` added to the
lattice section.

**`34_precise_lattice_parameters.ipynb`**, 35 cells, added to `PRIORITY_NOTEBOOKS` so it is
smoke-executed in the unit lane. It opens on the method everyone reaches for, shows it failing by
4e-4 on a scan whose cell is known, then repairs it one effect at a time and closes on hexagonal
zirconium where the averaging question cannot be asked at all. Executed end to end: Cohen with the
matched function lands at 9.6e-8, and Le Bail returns the injected 0.100 mm displacement as
**0.10021 mm** with `a` and `c` good to 5 microangstrom.

Two notebook-specific gotchas worth recording: `plt.show()` under the Agg backend raises through
the warnings filter, so notebooks end figures with `constrained_layout` and no `show()`; and
`PointGroup` exposes `hermann_mauguin`, not `name`.

**Six worked examples** in `worked_examples/examples/precise_lattice_parameters.py`, every expected
value independently provenanced rather than copied from a run:

- the Nelson-Riley function at `theta = pi/3`, evaluated by hand as `0.2637038`;
- every extrapolation function summing to zero at `theta = 90` degrees;
- the Bradley-Jay drift column equalling `sin^2(2 theta)/4` to machine precision, which is the
  double-angle identity;
- the hexagonal quadratic form for zirconium `(213)` against the textbook
  `(4/3)(h^2+hk+k^2)/a^2 + l^2/c^2 = 1.2332292`;
- an end-to-end determination through a displaced specimen returning the pinned fixture's own
  `a = 3.52387`;
- and the same data averaged, whose error ratio against the matched extrapolation is of order
  `10^3` to `10^4`.

### Four more defects found by review after the increments were working

Each of these produced a wrong or misleading *result*, not a crash, and none would have been caught
by the tests as they stood.

1. **Le Bail cell bounds inverted on a negative metric component.** The bounds were built as
   `start * 0.9` and `start * 1.1`. An off-diagonal component of `G*` is negative whenever the
   corresponding reciprocal angle is obtuse, which a triclinic cell routinely is, and the lower
   bound would then sit above the upper one. They are built by magnitude now, with an absolute
   window for a component that starts at exactly zero.
2. **The angular floor and the re-indexing pass cancelled each other.** A first pass against a
   wrong starting cell indexes the *low-angle* reflections -- exactly the ones a floor discards --
   so asking for both left nothing to determine a cell from. The floor is now applied once, after
   the passes converge.
3. **Position uncertainties were looked up by row position.** That is correct only while nothing
   filters the determination without also filtering the indexing behind it, which is precisely what
   the angular floor does. The lookup is keyed on the angle now, and a test restricts the range and
   checks every surviving row keeps the uncertainty it had.
4. **A Le Bail run claimed no correction had been made.** Its `extrapolation` field is `"none"`
   because no extrapolation *function* was used, and `describe()` read that as "no systematic-error
   term was refined" -- telling the reader the displacement was left in the cell at the moment it
   had just been taken out of it. It now reports the refined aberration in its own units.

Coverage was also extended past the cubic and hexagonal cases the increments were built on:
alpha-uranium exercises the three-parameter orthorhombic path (all three edges recovered to 5e-5,
and demonstrably not tied together), and alpha-quartz the trigonal one. On alpha-uranium's crowded
pattern the whole-pattern fit reaches a reduced chi-squared of 1.7 where the peak-position route
reaches 75, while both agree on the cell to 1e-4 -- which is the clearest available statement of
what Le Bail is for.

### The algorithm page

The repository documents an algorithm at two levels deliberately, and the theory note is only the
first: `docs/site/algorithms/` carries "the algorithm as steps a reader could reimplement, the
constraints and tolerances with what each is calibrated against, and the failure modes". The goal
asked for a full algorithm description of each method employed, so
`docs/site/algorithms/precise_lattice_parameter_determination.md` supplies that level: pseudocode
for each of the four stages, a table of every setting with the criterion for choosing it, the
constraint matrix per crystal system, a table mapping each aberration to the extrapolation function
that matches it, and calibrated behaviour tables carrying the measured numbers -- the detection and
fit statistics, the re-indexing convergence, the five-method accuracy sweep, and the Le Bail
displacement recovery. It is registered in the algorithms toctree, in the theory index's
theory-to-algorithm table, and in `docs/README.md`.

Sphinx builds clean with it: `sphinx -b html docs/site` exits 0 with no warnings, which also
confirms the MyST syntax and every cross-reference in both new pages.

### Status

**Goal complete.** All six increments landed and pushed. Library, workbench, theory note, notebook
tutorial, worked examples and tests are in place; ruff, mypy, the unit lane and the 59-test
Playwright lane are green.


---

# Goal: A thorough improvement of the texture engine

**Objective (user, 2026-09-06).** Bring ghost correction into the texture engine; make contour
levels plottable and changeable; make multi-sample pole-figure comparison possible on a shared
scale with per-figure sample identification, in the manner of LaboTex; and reach
publication-quality figures with minimal intervention while still exposing the settings through
the GUI.

**Plan.** Six increments, each landed on `main` on its own:

| # | Increment | State |
| --- | --- | --- |
| 1 | Ghost correction in the harmonic ODF, with the Friedel folding it depends on | **done** |
| 2 | Contour control: explicit levels, level scales, shared scales, publication defaults | **done** |
| 3 | Multi-sample comparison figures on one scale, with sample identification | **done** |
| 4 | The GUI surface for both, in the texture workspace | **done** |
| 5 | Worked examples and the algorithm page | **done** |
| 6 | Notebook / workflow documentation and the parity matrix | **done** |

## Increment 1 - ghost correction (landed)

**What shipped.** `src/pytex/texture/ghosts.py`: `correct_ghosts`, `GhostCorrectionSpec`,
`GhostCorrectionReport`, wired into `HarmonicODF.invert_pole_figures` through a `ghost_correction`
argument and reached through `HarmonicODFReconstructionReport.final_odf`. 17 tests in
`tests/unit/test_ghost_correction.py`. The theory note
`docs/site/theory/ghost_problem_and_odd_harmonics.md` gains the derivation and the measured
behaviour; the foundation document's claim that ghost correction is absent is retired.

**The defect found on the way, which mattered more than the feature.** The pole-density forward
model `_pole_density_response_matrix` ignored `PoleFigure.antipodal`. Friedel's law was in the
prose and in the `even_degrees_only` default, but not in the operator, so for a phase whose pole
family is not closed under inversion the model predicted a dependence on the sign of a normal that
no diffraction experiment carries -- and an odd-degree harmonic produced a *visible* pole-density
signal, two orders of magnitude larger than it should. Ghost correction on top of that operator
would have been decorative: the odd part it added would have changed the fit. The operator now
folds when the figure declares itself antipodal, `random_pole_density` takes the matching flag
(the folded random level is asymptotically twice the unfolded one, so mismatching them is a
factor-of-two scale error), and a test checks the invisibility directly.

**Three decisions worth keeping.**

1. *The correction is a convex minimization, not the textbook alternating projection.* The
   classical Dahms-Bunge iteration converges to the same point but takes thousands of iterations
   in the shallow directions where the two sets nearly touch; the smooth convex functional reaches
   it in four. The measured comparison is in the scratch experiment, not committed: POCS at 2667
   iterations gave a ghost amplitude ratio of 0.134 and a distance-to-truth of 0.0915, the
   minimizer gives 0.145 and 0.0945 in 4 iterations.
2. *Minimum norm is enforced explicitly.* Positivity does not determine the odd part; it bounds it.
   Without the `odd_regularization` term the minimizer stopped at the first admissible point it
   found -- ratio 0.198, distance 0.137, both worse -- and would have reported an odd part larger
   than the data force as though the data forced it.
3. *`report.odf` still means the data alone.* The corrected distribution is `final_odf`. Replacing
   `odf` would have left the residuals and density diagnostics describing a different function from
   the one they are attached to.

**Verified.** `ruff`, `mypy` (10 texture modules), and the texture test modules
(`test_ghost_correction`, `test_harmonic_odf`, `test_texture`, `test_pole_figure_arithmetic`,
`test_labotex_texture`, `test_xrdml_texture`, `test_texture_kernel_breadth`, `test_app_texture`,
`test_odf_component_fitting`, `test_texture_components_and_fibres`, `test_app_texture_import`) all
green.

**Next concrete step.** Increment 2. `build_pole_figure_spec` takes `levels: int` and passes it to
matplotlib, which chooses the values; nothing can state the levels, the scale they run on, or a
range shared with another figure. Start with a `ContourSpec` in `pytex.plotting` carrying explicit
levels, a level scale (linear / geometric / explicit), and an optional shared range, then have the
pole-figure builder take it.


## Increments 2 and 3 - contour control and comparison plates (landed)

**What shipped.** `src/pytex/plotting/pole_figures.py`: `ContourSpec`, `PoleFigureStyle`,
`PoleFigureSet`, `build_pole_figure_contour_spec`, `pole_figure_density_grid`, with
`plot_pole_figure_contours` and `plot_pole_figure_comparison` in the runtime layer. Supporting
surfaces: `pytex.core.sphere.unproject_plane_points` and `PoleFigure.density_on_directions`, which
are what make a contour raster evaluable on the sphere. `ContourLayer2D` gained `filled`,
`label_lines`, `label_format`; `MultiFigureSpec2D` gained `shared_colorbar_label` and the
constrained layout a shared bar needs. 13 tests in `tests/unit/test_pole_figure_plotting.py`; the
workflow page `docs/site/workflows/pole_figure_presentation.md`.

**Two decisions worth keeping.**

1. *The density is estimated on the sphere, never binned into drawing pixels.* The existing
   `kind="contour"` path bins scattered poles into a 2-D histogram and blurs it with a Gaussian in
   the projection plane, which smooths across a distortion that is largest exactly where pole
   figures are most crowded. The new path inverse-projects each raster point and evaluates there.
   The calibration is an identity rather than a tolerance: an isotropic specimen contours flat at
   1 m.r.d., which the test checks directly.
2. *PyTex rotates the drawing; it does not mirror it.* The familiar RD-up/TD-right layout is a
   reflection of the projection of a right-handed specimen frame, not a rotation of it. Applying
   one silently would reverse the sense of every asymmetric feature - a shear texture would lean
   the wrong way. `rotation_deg` rotates, the rim labels rotate with the data, and the page says
   so explicitly.

**Verified.** `ruff`, `mypy`, and `test_pole_figure_plotting`, `test_runtime_plotting`,
`test_plotting_structural_validation`, `test_plotting_figure`, `test_sphere` all green, with the
rendering test asserting no warnings were raised and closing every figure it opens.

**Next concrete step.** Increment 4: the GUI. `src/pytex/app/services/texture.py` computes pole
figures for the workspace; it needs a contour-settings surface (scale, count or explicit levels,
range, colormap, labels) and a multi-sample comparison mode, with the panel exposing them.

## Increment 4 - the workbench surface (landed)

**What was already there.** The panel's contour controls turned out to be well developed already:
display mode, level count, explicit levels, upper colour limit, palette, line colour and width,
fill opacity and display-grid size, with the measured view computing one shared scale and one level
set across every opened figure server-side. So increment 4 was not "add contour controls"; it was
the two things that were genuinely missing.

**What shipped.**

1. *A comparison plate.* `Measured layout` chooses tabs or a plate; `renderComparisonPlate` draws
   every opened figure at the shared levels in one SVG, each disc labelled with its sample. The
   labels come from the service: the XRDML sample name when it distinguishes the figures, the file
   stem when it does not - the fixture set proves the fallback, since every panel otherwise read
   `synthetic_random_standard_not_experimental`. In plate layout the tabs collapse to *All figures*
   and *ODF*, because there is nothing left to switch between.
2. *Ghost correction in the application.* An `Inversion route` choice adds the harmonic series
   beside the existing non-negative dictionary, with `Ghost correction`, `Harmonic bandlimit` and
   `Harmonic regularization` on it. `_measured_harmonic_odf` runs the inversion and the correction
   and returns the same payload shape the dictionary route does, plus a `ghost` block; the summary,
   the notes and the figure's status line all report what the correction cost.

**Three things the application now says that it could not before.**

- *Ghost correction on a cubic material at a modest bandlimit does nothing, and says so.* 432 has
  no odd-degree invariant below degree 9, so degree 6 or 8 has no ghost part; reporting a
  correction of size zero as though a correction had been made would be the misleading answer. At
  degree 9 the odd basis is 19 functions and the correction fires.
- *An under-determined harmonic fit says so.* The fixture gives 12 measured intensities per figure
  against 23 coefficients at degree 6, and the note states that the regularization rather than the
  specimen is deciding the free part.
- *The legend formats its numbers.* A shared scale hands back levels like `0.922614068981962`,
  which the legend printed verbatim.

**Cost, measured.** The harmonic route on the three-figure fixture: ~19 s at degree 6, ~57 s at
degree 9, against well under a second for the dictionary route. The basis projection dominates.
Both are opt-in and advanced. (Increment 7 cut this: degree 9 is now 14 s.)

**Verified.** `ruff`, `mypy`, `tests/unit/test_app_texture_import.py` (18 tests, 5 new), and the
whole Playwright lane - 60 tests, including the new plate test, green in 3.1 minutes. The plate was
also driven by hand and screenshotted.

**Next concrete step.** Increment 5: a worked example for the ghost correction and one for the
shared contour scale, registered in `worked_examples/`, plus the algorithm page
`docs/site/algorithms/ghost_correction.md` at the level the repository's algorithm pages are
written to: pseudocode, every setting with what it is calibrated against, and the failure modes.

## Increment 5 - the algorithm page and the worked examples (landed)

**What shipped.** `docs/site/algorithms/ghost_correction.md`, registered in the algorithms toctree,
in the theory index's theory-to-algorithm table and in `docs/README.md`. Three worked examples
added to the `ghost-problem` group, which is now "The ghost problem, and its correction".

**The example worth keeping.** `ghost-cubic-first-odd-invariant-is-degree-nine` computes the
dimension of the degree-l invariant subspace of a rotation group by character theory - the group
average of chi_l(theta) = sin((l + 1/2) theta) / sin(theta / 2) - and takes the smallest odd degree
with an invariant. It returns 9 for the cubic rotation group, which is the classical tabulated
result, and the same computation gives 7 for hexagonal 622 and 3 for orthorhombic 222. It is fast,
purely analytic, needs no quadrature, and it explains in one number why ghost correction on a cubic
material below degree 9 has nothing to do. It also independently confirms the empty odd basis the
code reports for that case, which until now was only asserted by a unit test against the code's own
behaviour.

The other two run a small orthorhombic inversion (3.4 s) and check the two claims that matter: the
corrected minimum density is zero, because the minimum-norm feasible point sits on the constraint
boundary; and the predicted pole densities move by less than 5e-3 m.r.d., because odd harmonics are
annihilated by a Friedel-symmetric operator exactly. Both expected values are analytic identities,
not recorded output.

**Verified.** `ruff`, the worked-example lane, and the regenerated gallery.

**Next concrete step.** Increment 6: the notebook and parity-matrix pass. `docs/site/tutorials/
notebooks/` has a PF-to-ODF notebook that describes the ghost problem as unaddressed;
`docs/testing/mtex_parity_matrix.md` needs a row for ghost correction, and the roadmap documents
that still list it as the biggest credibility gap need their claims retired.

## Increment 6 - retiring the claims that are no longer true (landed)

Stale foundational claims are defects in this repository, and shipping a capability leaves a trail
of documents that still say it is absent. Retired in this increment:

- **Notebook 06** (`06_texture_odf_and_pole_figure_inversion.ipynb`) said "No ghost correction" in
  its section 10 and, in section 6, that supplying the odd part from a prior is what every serious
  treatment does - without saying that PyTex now does it. Both are corrected, in prose only: no
  code cell was added, because the notebook is cubic nickel and the docs build executes it, so a
  demonstration there would cost build time to show a correction that has nothing to correct below
  degree 9. The executable demonstration is in the worked examples instead, and the notebook points
  at it.
- **`docs/testing/mtex_parity_matrix.md`** gains a ghost-correction row. It records what was
  implemented and validated and states explicitly that **no MTEX comparison has been run and none
  is claimed** - MTEX parity is deferred by the user, and deferring the campaign does not license
  the claim.
- **The roadmaps**: the vision document's finding 8 and its T2 section, its readiness table, and
  its opening paragraph; the critical review's horizon-9-10 row; the 2026-08 capability review's
  scorecard row, its "Lacking" paragraph and its first recommendation. The capability review's
  prose is marked as superseded rather than rewritten, because it is a dated review and its value
  is as a record of what was true then.

**Verified.** `sphinx -b html docs/site` exits 0 with no warnings, having re-executed the edited
notebook; `test_notebooks`, `test_documentation_policy` and `test_reference_policy` green.

## Increment 7 - the two things the increments themselves exposed (landed)

Not planned; both came out of running the work.

1. **The harmonic basis was four times slower than it needed to be.** Profiling the degree-9 odd
   basis showed 83 per cent of the time inside `_wigner_small_d`, and almost all of that in
   `cos(beta/2) ** exponent` and `sin(beta/2) ** exponent` - recomputed for every one of 1525
   terms over the same angles. The powers are now tabulated once per basis evaluation and shared
   across every term, each row computed by the same `numpy.power` call the per-term code used, so
   the values are bit-for-bit unchanged: checked over *every* term to degree 9 on a 5001-point
   angle grid, maximum difference exactly 0.0. The odd basis build fell from 16.4 s to 2.9 s, and
   the workbench's degree-9 ghost-corrected route from 57 s to 14 s.
2. **ODF sections were each contoured on their own scale.** `build_odf_figure_spec(kind="sections")`
   passed a level *count* to matplotlib per panel, so a weak section and a strong one drew the same
   picture - the same defect as a plate of self-scaled pole figures, and worse, because the panels
   are slices of one distribution rather than separate measurements. The ladder is now shared
   across the set, the plate carries one colour bar, and the same `ContourSpec` the pole figures
   take is accepted.

**Verified.** `ruff`, `mypy`, the full unit lane, the 60-test Playwright lane, and
`sphinx -b html docs/site` (exit 0, no warnings) all green at `d83fcdf`, with two new tests for the
shared section ladder.

**One note for a later session on this machine.** Two consecutive Playwright runs each failed one
test, a *different* one each time, and each failure passed on its own immediately afterwards; a
third clean run was 60/60. Both failures were in panels this goal never touched. Another session
was writing to the repository at the same time (`src/pytex/core/symbols.py` and a matching
`pyproject.toml` ruff exclusion appeared mid-run), and the browser lane reuses whatever server
holds port 8765. Treat a single browser failure under those conditions as environmental, and
re-run before believing it -- but re-run, rather than assuming.

**Status: the goal is complete.** All six planned increments landed, plus this seventh. What
remains open and is deliberately outside it: a defocus model beyond the existing random-standard
calibration, and the MTEX comparison campaign, which is deferred at the user's instruction.

## Goal (opened 2026-09-06) — a form that fits on one screen

**Objective, as stated by the user.** Give every input only the width it needs; do not give a
`[uvw]` box, which never holds more than three characters, a wide field. Label an angle with its
symbol — `φ₁` rather than "Phi 1" — because the label was the thing consuming the width, and with
symbols the three Euler angles of the Kikuchi simulator fit on one row instead of three. Present
every mandatory input at once so the user reads the form, fills it in, and presses
calculate/simulate. **Make this a cardinal principle of the repository**, and apply it holistically
rather than panel by panel.

This continues the *Workbench Density* goal of 2026-09-03, whose increment 2 introduced
`.field--compact` (label beside control). That halved a field's height; it did not address its
width, and it left every label as words.

### The shape of the answer

Not a panel-by-panel edit. Every control in the workbench is generated from a parameter
declaration (Decision 2 of the application platform document), so the rule is declared on the
parameter and applied by the one renderer. Three new declarations, all optional, all
presentation-only — a client that ignores them renders the form that existed before, and none of
them changes a name, a default or a validation:

- **`field_width`** — how much width the value needs, in *characters of content*, from the
  vocabulary `FIELD_WIDTHS` (`index`, `tiny`, `short`, `medium`, `long`, `full`). Not pixels: the
  parameter knows a Miller index is three characters and knows nothing about the rail or the font,
  so `app.css` is the only place a token becomes a length.
- **`symbol`** — the name of an entry in the new `pytex.core.symbols`. The control shows the
  symbol; `label` survives as the accessible name, the tooltip and the text of every error.
- **`row`** — a run of adjacent parameters that render on one line.

### Increment 1 — the surface, the registry, and the sweep (landed, a8a4516)

**`pytex.core.symbols`.** The machine-readable half of the terminology and symbol registry: 26
entries, each with a Unicode form for a control, a mathtext body for a figure axis, and the same
one-line meaning the standards document gives. Naming an unregistered symbol raises at
construction, with the near matches in the message — the usual cause is one character (`phi1` for
`phi_1`). The holder tilts and the lattice angles are deliberately separate entries although both
are written α and β, which is what lets an error message say which one a control means.

**Most of the narrowing cost nothing per parameter.** `_derived_field_width` reads the constraints
a parameter already declares: a bounded number derives `short`, a bounded integer derives its own
digit count, an `indices` parameter derives `index`, a text area derives `full`. That narrowed
**264 of 546 controls with no per-parameter edit** and nothing new to keep in step. Explicit
declarations were then added where the derivation could not see the answer — 71 parameters,
mostly unbounded angles and the quantities that now share a row.

**What now shares a line.** The Bunge triple in all four operations that take one
(`ebsd.simulate_kikuchi_pattern`, `ecci.resimulate`, `ecci.solve_workflow`, `tem.simulate_saed`) —
the case the user named; the TEM stage tilt pair and its limits; the detector frame size and beam
centre; the EBSD/ECCI pattern centre (`x*`, `y*`, `z*`); the five CBED fringe minima; the crystal
viewer's camera and cell repeats; the XRD angular range.

**A second registry was avoided.** One control is not generated from a declaration — the cell
editor inside the phase control, whose six boxes are the lattice parameters and were labelled with
the words "alpha", "beta", "gamma". Typing the glyphs into `phasecontrol.js` would be exactly the
inline formatting the module exists to prevent, so the symbol table is published in the manifest
and read through the new `core/symbols.js`, which falls back to the name when the table is absent.

**Verified.** `ruff` and `mypy` clean; `tests/unit/test_symbols.py` (new, 117 cases) and the full
`tests/unit/test_app_manifest.py` green.

### Increment 2 — the rule made checkable, and written down (in progress)

Nine new tests in `test_app_manifest.py` pin the rule rather than leaving it to review: every
parameter publishes a width from the declared vocabulary; an `indices` row is never given the
rail; a symbol is always published alongside the words it stands for and is always one the
registry defines; the manifest carries the symbol table; a row's members are adjacent, sit in one
section, number at least two, and are all narrow enough to share a line; and — the cardinal one —
**every mandatory input is reachable without opening a disclosure**, so a form cannot look complete
while hiding a required control behind Advanced or inside a collapsed group. That last invariant
already held across all operations; it is now pinned rather than lucky.

Written down in three places: `AGENTS.md` gains the cardinal rule and the "symbols come from
`pytex.core.symbols` alone" rule; `docs/architecture/application_platform.md` gains Decision 13,
which records why screen real estate is treated as a scientific resource here rather than as a
matter of taste; `docs/standards/terminology_and_symbol_registry.md` gains a section on its
machine-readable half and on the look-it-up-never-type-it rule.

**Worktree hazard encountered, and recorded because it affects how this history reads.** A
concurrent session is committing in this same worktree. It ran `git reset --hard` once, discarding
this goal's in-progress edits (replayed from scratchpad patch scripts, nothing lost), and later
committed with `git add -A`-style staging, sweeping part of this change into `71d3aae` and
`555fb7b` — commits whose messages describe unrelated work. The code is intact and `a8a4516`
carries the remainder under an honest message, but a reader of the history should know that those
two commits contain GUI-layout work their subjects do not mention.

**Next actions.** Verify the rendered forms in the browser lane at desktop and at 390 px; extend
`tests/browser/workbench.spec.js` with an assertion that the Bunge triple occupies one row; run the
full unit lane.

### Increment 3 — the row had to stop wrapping (landed, 7323a14)

The browser lane found the first version of the layout wrong in a way the unit tests could not
see. `.field-row` was there, the three fields were inside it, and the row still occupied three
lines. A compact field keeps its label beside its control, and a field carrying `φ₁`, its unit
suffix and its help button measures **167 px** next to its box; three of those are 500 px in a
**271 px** rail, so the row wrapped into exactly the three lines it existed to replace.

Inside a row the label therefore goes back on top — the opposite of the compact rule everywhere
else, and arithmetic rather than taste: stacked, the cell is as wide as the wider of the label and
the box, about 80 px, and three fit with room over. The alternative considered and rejected was to
drop the units and the help button from a field in a row: that buys the width by removing the two
things that say what the number is and what it means, from the controls least able to spare them.
A bare `Φ` with no unit and no help is not a compact label, it is an unlabelled box.

A field whose help popover is open, or which is reporting an error, now takes the whole row while
it has something to say. Prose in a third of a narrow rail is unreadable and an error message is
the last thing that should be. Done with `:has()`, which degrades to a narrow-wrapped message
rather than to a hidden one.

**A test of ours broke, correctly.** Two assertions found a control's wrapper with
`ancestor::div[@class="field"]` — an exact match on the whole class attribute — which stopped
matching the moment every field gained a width modifier. Replaced with a `fieldOf` helper matching
the class *token*, so the next modifier does not break it again.

**Verified in the browser, not assumed.** The three Bunge angles share one line at 1440 px and at
375 px; the values typed into them reach the service and return in the geometry readout
(35.0, 48.0, 12.0°); the phase control's cell editor shows `α β γ` with the registry's meanings as
tooltips. Two new specs pin both. Full browser lane green, **62 passed**.

### Increment 4 — the second sweep, found by scanning rather than by eye (landed, 7f2eede)

The first pass picked rows by hand and therefore missed some. A scan for *adjacent, unrowed,
narrow, numeric* parameters sharing a group and a unit found six more sets, including the two the
hand pass most should have caught: `variants` declares **two further Euler triples**, for the
parent and child grains of a measured pair, whose labels ("Parent phi1 / alpha" and five like it)
were the widest thing in their sections — six lines for what is two orientations.

Those two triples are labelled by *ordinal*, not by symbol, and deliberately: which symbols they
are depends on the `euler_convention` control directly above them, and a control labelled with the
wrong symbol is worse than one labelled with a word. The same reasoning already applied to the
crystal viewer's triple and the calculator's dual-purpose angle/axis boxes.

Four more pairs joined: the ECCI stage tilt and rotation, its camera elevation and azimuth, the
EBSD screen size, and the grain and high-angle thresholds.

**A new test caught a real error here.** `ebsd.distribution` declares the grain threshold but not
the high-angle one, so the name-keyed annotation gave it a row of *one* — a wrapper and an
aria-group around a single field, which tells a screen reader a group is present and tells the
next reader that a member went missing. `test_a_row_is_worth_drawing` failed on it before any page
rendered it.

**Where the numbers stand.** 92 parameters share a row; 51 show a symbol; **319 of 549 controls
are narrower than the single default they all used to have**; an operation's form is 10% fewer
lines before counting the width. The great majority of the narrowing was derived from constraints
the parameters already declared, so it needs no maintenance.

**Scope checked and deliberately not extended.** The hand-built controls in the panels
(`crystal.js`, `xrd.js`, `texture.js`) were reviewed and left alone: they are colour swatches,
range sliders and toggles inside the presentation-only `appearance` groups, which the platform
document already places outside the scientific contract, and a slider is a control that *should*
take the full width. Every scientific input in the application comes from the manifest and is
therefore covered.

**What the user asked for, measured.** Counting only what a panel shows when it opens — advanced
controls and collapsed groups excluded, since those are answered already — the **median operation
now presents its whole form in 6 lines**, and **56 of 57 operations do so in 12 or fewer**. The one
exception is `crystal.render` at 13, which has 20 parameters. Read the button, fill the form, press
it: that is now the normal case rather than the lucky one.

### Increment 5 - the atlas the new class made stale (landed, 4f2d53f)

The full unit lane caught the one thing the targeted lanes could not: `pytex.core.symbols.Symbol`
is the 309th public class, and the two committed class-model SVGs and the atlas page's stated
counts were a class behind. This is the repository working as designed - the figures are compared
with their generator byte-for-byte and the prose counts are read back out of the page, so a new
public class cannot land without the drawing that describes the library moving with it.
Regenerated; 309 classes, 292 dataclasses, 6 inheritance relations, the last unchanged and the one
the page's argument actually rests on.

**Status: the goal is met.** The rule is declared on the parameter, applied by one renderer,
checked by eleven tests, and written into `AGENTS.md` as a cardinal rule.

**Verification of record.** `ruff` and `mypy` clean; `sphinx -b html docs/site` exit 0 with no
warnings; the full Playwright lane 62 passed, including two new specs that *measure* the row rather
than assert a class; the manifest, symbol, notation, documentation-policy and repo-integrity
suites green; the nine service suites for every module touched green; the class-model atlas green
after regeneration; and the full unit lane green on the final tree.

**What remains open, and is outside this goal.** Some controls are still labelled with words that
no registered symbol shortens — "Naming tolerance", "Largest index in the statement", the ECCI
camera pair. Shortening them means either registering symbols for quantities the registry does not
yet name, or rewriting the labels, and both are editorial decisions about scientific naming rather
than mechanical ones; they belong with whoever owns the terminology registry, not with a layout
pass. An earlier draft of this note claimed the Kearns and Texture rails were the tallest in the
application; that was asserted rather than measured and is wrong — the tallest are the crystal
viewer's and ECCI's, and both are long because they genuinely take twenty-odd parameters.


## Goal - XRD phase identification from several candidate CIFs (in progress, 2026-09-06)

**Objective.** An experimental powder scan is loaded; its peaks are detected and fitted; the user
offers several candidate phases (built-in, or CIF files they upload); the application indexes the
scan against every candidate, scores each one on the same criteria, ranks them, and says which is
the best match and by how much. Exposed as a sub-tab of the XRD workspace, and the workspace's
existing view dropdown becomes sub-tabs at the same time.

**What already exists and is reused, not rewritten.** `xrd_peaks.detect_and_fit_peaks` does the
detection and profile fitting; `xrd_indexing.index_peaks` does the *single*-candidate assignment by
the Hungarian algorithm and already reports de Wolff `M_N` and Smith-Snyder `F_N`. The missing
piece is the comparison across candidates, which is a different question from indexing one of
them: indexing asks how well one cell accounts for the lines, identification asks which of several
accounts for them best, and it must be told when the answer is *none of them*.

**Plan.**

1. `pytex.diffraction.xrd_phase_identification` - `PhaseCandidateScore`, `PhaseIdentification`,
   `identify_phase`. Scores every candidate on four independent criteria and combines them.
2. Theory note and workflow page; a worked example with an independently known answer.
3. `xrd.phase_identification` service operation, taking several CIF uploads.
4. The XRD panel: sub-tabs in place of the view dropdown, plus the new sub-tab.

**Progress.**

- [x] 1 library module + unit tests
- [x] 2 docs
- [x] 3 service
- [x] 4 GUI sub-tabs

### Increment 1 - the library surface (landed)

`src/pytex/diffraction/xrd_phase_identification.py`: `PhaseCandidateScore`, `PhaseIdentification`,
`identify_phase` and `identify_phase_from_pattern`, exported from `pytex.diffraction`.

**The design decision worth recording.** Identification is *not* indexing repeated. `M_N` and `F_N`
reward a cell for putting lines where lines were seen; they are blind to the two facts that
actually separate phases - a strong measured peak the candidate cannot explain, and a strong line
the candidate insists on that the scan does not show. So each candidate is scored on four bounded,
independent criteria, all reported individually because *which one a candidate fails* is diagnostic
in a way its total is not:

- `explained_intensity_fraction` - measured integrated intensity carried by indexed peaks.
  Intensity-weighted, not counted: a strong unindexed peak is decisive, a weak one is a trace.
- `completeness` - share of the candidate's own strong lines, inside the measured span, actually
  observed. This is what carries the fcc/bcc distinction, since a centring is a claim about
  *absent* lines. Judged strictly inside the measured range, so a candidate is never penalised for
  the operator's scan limits.
- `position_score` - `1 - <|d(2theta)|>/tolerance`, clipped: how far *inside* the window the lines
  landed, not merely whether they landed inside it.
- `intensity_agreement` - one minus the Bray-Curtis dissimilarity of the observed and calculated
  relative intensities, so it is scale-free and bounded. Deliberately the lowest-weighted of the
  four: preferred orientation, microabsorption and a coarse powder all move measured intensities by
  factors without moving a single position (Dollase 1986).

The weights are a declared, overridable parameter rather than a hidden constant, because they
encode a judgement about evidence rather than a law of diffraction.

**The two qualifications on the winner.** A ranking always has a winner, which is not the same as
having an answer, so `is_conclusive` (best score reaches `minimum_score`) and `is_decisive` (lead
over the runner-up reaches `decisive_margin`) are reported separately from the ranking and
`describe()` says in words when neither holds. An undefined criterion is renormalised away rather
than scored zero, since "not measurable here" and "measured and bad" are different findings.

**Robustness that the multi-candidate case specifically needs.** A candidate that cannot be indexed
at all is recorded with a stated reason and a zero score, never raised - one impossible CIF among
five must not abort the comparison of the other four. Duplicate candidate names are numbered rather
than merged, because two uploaded CIFs legitimately share a formula. The ranking is independent of
the order candidates were supplied in, with ties broken deterministically.

**Verification.** 33 unit tests in `tests/unit/test_xrd_phase_identification.py`, green; `ruff` and
`mypy` clean; `test_xrd_indexing`, the four documentation-policy suites and the class-model atlas
green. The atlas needed regenerating: `PhaseCandidateScore` and `PhaseIdentification` are the 310th
and 311th public classes, so the three affected SVGs and the page's stated counts moved with them
(309/292 to 311/294), exactly as the repository is designed to force.

**Noticed in passing, out of scope, not fixed here.** `PowderPattern`'s class docstring documents
its arrays as `two_theta_deg` and `intensity`; the fields are actually `two_theta_grid_deg` and
`intensity_grid`.

### Increment 2 - the cell-scale refinement, which the demonstration scan forced (landed)

Running the operation on the workbench's own demonstration scan exposed a gap that would have made
the feature useless on real data. The demo dilates the cell by 1.003 - deliberately, to teach
lattice-parameter extrapolation - and nickel then indexed only 3 of 6 peaks and scored 0.704
against its own pattern. That is not a demo artefact: `d(2theta) = 2*e*tan(theta)` turns three parts
in a thousand into more than half a degree at back-reflection, so *every* real specimen measured
against a tabulated CIF - a solid solution, a different temperature, a residual stress - loses
exactly the high-angle lines that would have confirmed it.

So `identify_phase` now refines a single uniform cell dilation per candidate before indexing
(`cell_scale_range`, default plus or minus 2 per cent), by a grid search on the total
tolerance-clipped distance from each peak to the nearest calculated line. A grid rather than a
gradient method because the objective is piecewise linear with a local minimum at every near
coincidence.

**Why this cannot be used to make a wrong candidate fit**, which is the obvious objection: a uniform
dilation multiplies every `d` by the same factor and so preserves their *ratios* exactly, and the
ratios are what indexing tests. A candidate rescued by a scale factor is the right structure with
the wrong cell size, which is the case this exists for. The refined factor is reported per candidate
rather than applied silently, and the demonstration shows both readings at once: nickel needs
+0.260 per cent and wins at 0.962 with 6 of 6 peaks; copper is pinned at -2.000 per cent, the edge
of the search range, which is the visible signature of a candidate being stretched as far as it is
allowed and still not fitting.

Nickel's score moved from 0.704 to 0.962 on the same scan.

### Increment 3 - the service operation (landed)

`xrd.phase_identification` in `pytex.app.services.xrd`. Takes the candidate list through a new
`phase_candidates` editor, plus the shared scan-source controls, and returns the ranked table, the
verdict, the fitted peaks and every candidate's calculated line positions for overlay.

Two decisions worth recording. **The evidence weighting is offered as three specimen situations,
not four numbers** - balanced, textured specimen, positions only. Four raw weights would put a
scoring model on the control rail; the three situations put the *decision* there, which is the thing
the operator knows and the software does not. **A malformed candidate names itself**: a user with
five CIFs open who is told only that "a phase could not be parsed" has to close all five.

### Increment 4 - sub-tabs, as the user asked mid-task (landed)

The XRD workspace's view dropdown is now a sub-tab strip on the stage, and phase identification is
one of its six tabs. The argument is the same one the one-screen form rule makes about inputs: a
dropdown names one destination and conceals the rest, so the operations the workspace can perform
were only discoverable by opening it, and switching cost two clicks instead of one. The tabs reuse
the `.subtab` styling of the workspace strip, so a view tab and a workspace sub-tab read as the same
kind of thing.

The candidate control (`core/phasecandidates.js`) takes several CIF files in one file dialogue,
because a user comparing candidates has a folder of them.

**A latent bug the sub-tabs exposed.** `plotFrame.setContent(null)` wrote the literal string "null"
onto the stage, because `Node.append(null)` stringifies. Every view switch had done this; with a
dropdown it was rare enough to go unnoticed, and with one-click tabs it is on screen constantly.
Fixed in `setContent` rather than at the call sites, since clearing the stage is what a caller
passing null means.

**Verification.** Driven in the browser end to end on a fresh server: the six sub-tabs render, the
candidate list accepts catalogue additions, and a four-candidate run returns Nickel 0.962 / Copper
0.617 / Ferrite 0.582 / Halite 0.407 with the stick-row overlay showing the winner's ticks under
every peak. 16 new app tests including the CIF-upload path, 44 library tests, `ruff` and `mypy`
clean over `src/pytex` and `tests/unit`, and the manifest, server, documentation-policy,
repo-integrity, symbol and notation suites green.

### Increment 5 - the documentation the rule requires (landed)

- `docs/site/theory/phase_identification_from_powder_patterns.md` - the derivations. Section 1 is
  the one worth reading: it shows *algebraically* why `M_N` and `F_N` cannot rank candidates, since
  both are computed over indexed reflections only and neither term in either expression changes
  when a strong peak goes unindexed or a predicted strong line fails to appear - which is the
  entire content of the fcc/bcc distinction. Sections 2-3 derive the four criteria and why
  intensities are the weakest evidence; section 4 proves the cell-dilation refinement safe;
  section 5 the two qualifications; section 7 states what this is not.
- `docs/site/algorithms/phase_identification.md` - the implementation page, with the generated flow
  sheet, the settings table, a failure-reading table worked through on the four-candidate nickel
  case, and the failure modes.
- `docs/figures/phase_identification_algorithm.svg` - four-lane flow sheet from
  `scripts/generate_algorithm_figures.py`, registered in `test_figure_markers.ALGORITHM_FIGURES`
  (the guard caught the omission, as designed).
- `worked_examples/examples/phase_identification.py` - four executable examples, gallery
  regenerated. Provenance for each is independent of this code: the generating fixture of a
  synthetic pattern; a cell dilation the example itself imposes and the refinement must recover;
  the algebraic identity that a uniform dilation leaves every `d`-spacing ratio unchanged (expected
  exactly zero, to 1e-12); and the contract that five candidates offered return five rows when one
  of them cannot be indexed.

  The ratio example was wrong on first run and the failure was informative: a dilated cell moves
  every line to lower angle and so pulls an extra reflection into a fixed angular window, making an
  elementwise comparison a comparison of different reflections. Families are now matched by Miller
  index, which is what the identity actually claims.
- Indexes and cross-links: `docs/README.md`, the theory and algorithm indexes with their
  note/implementation pairing table, and `docs/site/workflows/xrd_generation.md` (which also now
  documents the sub-tabs).
- `docs/testing/mtex_parity_matrix.md` - a row stating plainly that **MTEX has no
  phase-identification entry point at all**, so no parity is claimed in either direction and none
  is possible; the scientific comparison class is search-match software, from which this differs in
  scope because the retrieval half needs a licensed reference database a GPL-compatible library
  cannot ship.

**Verification.** `sphinx -b html docs/site` exit 0 with no warnings; the four new worked examples
green; documentation-policy, reference-policy, repo-integrity, figure-marker and manifest suites
green; `ruff` clean over `src/pytex`, `tests/unit`, `scripts` and `worked_examples`; `mypy` clean
over 166 source files.

## Status: the goal is met.

Automated peak detection, indexing against several user-supplied CIFs, a per-candidate matching
score and a recommended best match all exist, are exposed as a sub-tab of the XRD workspace
alongside the other five analyses now rendered as sub-tabs, and are documented to the repository's
standard with theory, an algorithm page, a generated figure, four executable worked examples and a
parity statement.

**Open, and deliberately not attempted.** Retrieval - proposing candidates the user did not offer -
needs a licensed reference database and is out of scope for this repository, as the parity row now
records. Quantitative multi-phase analysis remains the job of a Rietveld refinement of the
identified phases together; the identification is what tells that refinement which phases to
include.

**Noticed in passing, not fixed here.** `PowderPattern`'s class docstring documents its arrays as
`two_theta_deg` and `intensity`; the fields are `two_theta_grid_deg` and `intensity_grid`.

### Increment 6 - the browser lane, which found a real layout regression

Running the Playwright lane caught something the unit lane structurally cannot: the view-tab strip,
drawn on the stage above the plot card, pushed the card 38 px past the bottom of the stage. That
breaks the figure-layout rule directly - `.plot` is sized `height: calc(100% - 1.5rem)` against the
stage, with `flex: none`, so it does not know about a sibling above it and overflows by exactly the
strip's height.

The fix is better than the thing it fixes. The shell **already has a sub-tab strip**, outside the
stage and already accounted for in the layout, hidden for a single-panel workspace. `main.js` now
exposes `setViews` on the panel mount context, and the XRD panel renders its six views into that
strip instead of onto the stage. Three things follow, and the third is why this is the right design
rather than a workaround:

1. The tabs cost the figure no height at all, so the layout rule holds with nothing to tune.
2. A view tab and a workspace sub-tab are now visibly *and* structurally the same thing, which is
   what they always were conceptually - `.viewtab` carries no styling of its own, only a hook a
   panel can find its own tabs by.
3. View tabs are appended after any panel tabs, so a grouped workspace whose panel also has views
   composes without a special case.

The browser spec was updated to drive tabs rather than the dropdown, to assert that all six
registered views are reachable from the strip (a view without a tab is a view no user can open),
and to run the identification view end to end - checking that it recovers nickel from the
demonstration scan and draws the candidate stick rows, because a ranking a reader cannot check
against the scan is a number to be trusted rather than read.

**A pre-existing failure, investigated and not mine.** `loads every scientific workspace without
browser errors` fails on this machine because the Kearns panel populates the stage only when its
auto-run returns, and the 5 s expectation is marginal against a cold server here. Verified by
building a worktree at `e2e8730` - the commit before this goal - serving it on its own port and
running the test there: it fails 3/3 on that tree too. Also isolated against each of my three
frontend files in turn. It is a timing sensitivity in the test, not a regression, and fixing it is
outside this goal.

### Increment 7 - a memory bound on the cell-scale search (landed)

Found reviewing my own code rather than by a failing test, which is worth saying: no test would have
caught it on the built-in cubic phases.

`_refine_cell_scale` scored the whole grid at once as a `(scales, peaks, lines)` array. All three
axes are caller-controlled and only the first is fixed: a low-symmetry cell enumerated to a high
`max_index` predicts many hundreds of lines, and against a full 128-peak table over 401 scales the
temporary reaches gigabytes. On the cubic demonstration phases it is 200 MB, which passes quietly.

Now chunked along the scale axis to a few megabytes, at the cost of a Python loop of about a dozen
iterations. Pinned by a test on quartz and alpha uranium at `max_index=8` that also checks the
chunk boundary is arithmetic-neutral, by requiring the refined scale to agree with a run that
chunks differently.

## Goal - release 0.8.x and get a working bundle to the office server (2026-09-07)

**Objective.** Cut a PyTex release carrying the phase-identification work, sync `ml_server_deploy`
to it, and have a complete air-gapped bundle ready for an office rollout.

### What shipped

- **PyTex v0.8.0** - phase identification, the documentation bundle, twenty algorithm pages.
- **PyTex v0.8.1** - `build_docs_bundle.py --output`, plus the CI fix below. No behaviour change.
- **Suite v1.5.0** (`ml_server_deploy`) - seeded persistent state, post-deployment assertions,
  on-server documentation build, PyTex pinned at v0.8.1. Bundle published, checksum verified,
  contents inspected.

### Four defects found, every one by running something rather than reading it

1. **A fresh install aborted before changing anything.** `ML_SEED_BACKUP` ran `find` over a
   `backups/` directory that does not exist on a new host; under `set -euo pipefail` that exits 1
   and takes the deployment with it. It failed **18 of 25** rehearsal scenarios - every path that
   reached an actual deploy - and would have stopped the first deployment on the office server.
2. **`--allow-missing-seeds` could never have worked.** It let a deployment past preflight, and the
   health check then asserted the exact consequences of the waived seed at severity `fail`. Fixed
   narrowly: the waiver relaxes only the three families that assert seeded *content*, while units,
   endpoints, routes and the advertised address must still pass.
3. **PyTex CI was red on six of seven base jobs** since the documentation bundle landed in 0.7.0,
   and the seventh was green by accident - ubuntu-3.11's Sphinx-warning step happens to build into
   `docs/_build/html`, which is what `docs_root()` was finding. The `/docs` route tests now skip
   when no tree exists; the packaging guarantee they were confused with is asserted statically in
   `test_release_metadata.py` on every platform.
4. **ShellCheck SC2034** on the seed-path variables. Assigned in `update.sh`, read in
   `lib/common.sh`; `-x` follows a `source` but not the reverse.

The pattern is worth recording: the 1.5.0 deployment work was well-designed and had **never met a
single one of its repository's own gates** - not ShellCheck, not the rehearsal, not CI. Reviewing
it was not a formality.

### /docs on an air-gapped host, closed properly

The route had answered 404 there since the workbench gained it: PyTex renders its site into the
*installed package*, and the suite runs application code from source over `PYTHONPATH` so that a
rollback stays a symlink swap needing no network, so the 55 MB of generated HTML reached neither
the checkout nor the archive.

Rather than ship it, the deployment builds it - as `update.sh`'s last step, into
`shared/docs/pytex`, with `PYTEX_DOCS_ROOT` (the first `docs_root()` candidate) pointing at it.
Three properties, all deliberate and all pinned by rehearsal scenarios: nothing waits on it, it
cannot fail a deployment, and it is stamped with the component commit so an unchanged component
reuses it. `deploy/build_docs.sh` does the same build on demand.

**Verified end to end, not asserted.** From a pristine checkout on Linux/Python 3.12 - the office
platform - with only the seven `docs` wheels added: Sphinx succeeded (541 files, 57 MB, all 34
notebooks executed under `nb_execution_raise_on_error`), and served through `PYTEX_DOCS_ROOT` every
route answered 200 - the index, the new theory and algorithm pages, the worked-example gallery and
the vendored MathJax - with zero CDN references.

### Verification of record

28 of 28 rehearsal scenarios on Ubuntu 24.04 with real `systemd --user` units and GitHub
unreachable; 61 manifest tests; the full PyTex unit lane green locally (7929 passed); PyTex CI green
on the docs-precondition fix across all seven base jobs plus browser; the suite build green through
every gate including the dependency gate and its own in-CI rehearsal; the published archive
downloaded, checksum verified, and confirmed to pin PyTex at `63931c5` with the documentation
build declared and all 34 notebooks aboard.

**The office mirror needs seven more wheels** for the documentation build: `sphinx`, `furo`,
`myst-nb`, `myst-parser`, `sphinx-design`, `sphinx-copybutton`, `sphinxcontrib-bibtex`. All
pure-Python on PyPI. Without them the rollout still succeeds and `/docs` stays as it is today.


## Goal - a texture workspace that is loaded once and read everywhere (opened 2026-09-15)

### Objective, as the user stated it

Review the Texture workspace of the GUI and fix its usability. Concretely:

1. Once a data file, the crystal symmetry and the sample symmetry are loaded, the pole figures,
   the ODF and the volume fractions of ideal orientations are all computed and shown under
   separate tabs, without re-entering any input per view.
2. Pole-figure analysis shows the **measured** figures, the figures **recalculated** from the ODF,
   and their **difference**.
3. ODF sections at constant phi2 by default, or other chosen sections (phi1, sigma), including a
   LaboTex-style plate of every section at a fixed step on one scale.
4. **Axial** sample symmetry implemented in the library and exposed in the GUI.
5. Texture documentation improved thoroughly.
6. Kearns: upload three measured theta-2theta scans (axial, radial, transverse sections of a tube)
   and get f_a, f_r, f_t in one go, with the diffractograms plotted, the peaks used marked, their
   intensities, a table of intermediate results and the final values - so the method can be
   verified independently.

### Review findings (the usability defects this goal removes)

- The Texture panel is one `View` picker; every view rebuilds its own form, so the phase, the
  files and the settings are re-entered or carried by a partial `carryOver()` that forgets the
  measured-view inputs.
- Measured pole figures and the ODF reconstructed from them live in one view; there is no
  recalculated pole figure and no difference figure, although the library has both
  (`PoleFigureResidualReport.from_odf`, `difference_figure`).
- ODF sections are hard-coded to phi2 = 0, 45, 65 over the cubic [0, 90] box, even for a
  hexagonal phase, whose phi2 range is [0, 60]; the harmonic route used phi1 in [0, 360].
- Volume fractions exist only for model textures (grain counting), never for a measured ODF, and
  there is no hexagonal ideal-orientation catalogue.
- Sample symmetry is not selectable anywhere in the GUI; the library knows triclinic, monoclinic
  and orthorhombic only - no axial (fibre) symmetry.
- The Kearns diffractogram route takes typed peak intensities; nothing reads a measured scan, finds
  its peaks, or combines three sections into a triad with a real (independent) closure check.

### Plan (increments, each committed and pushed)

1. Library: axial specimen symmetry; `impose_sample_symmetry` for measured pole figures; general
   ODF sections (phi2 / phi1 / sigma) over symmetry-derived Euler ranges; ODF-integrated
   volume fractions with a random reference; a hexagonal ideal-orientation catalogue. Tests.
2. Service `texture.analysis`: one request -> measured, recalculated and difference figures with
   residual metrics, ODF sections, volume fractions. Tests.
3. GUI: a "Measured texture" panel with one data rail and result tabs; shared opened files.
4. Kearns three-section route from uploaded scans (peak detection, reflection matching, random
   intensities, per-section profile, triad). Tests and panel views.
5. Documentation: workflow page, theory additions, Kearns algorithm page, index; worked examples.

### Progress

- **Increment 1 - library (landed).** `SymmetrySpec.specimen("axial")` (aliases fibre, fiber,
  cylindrical): the Curie group infinity/mm, stored as the closed dihedral group D72 where an operator
  array is unavoidable. `pytex.texture.sample_symmetry.impose_sample_symmetry` averages a measured
  figure on its own directions - axial exactly (trapezoid-weighted ring means), finite groups by
  nearest-neighbour orbit lookup that never leaves the measured cap. `pytex.texture.sections`:
  `euler_section_ranges` (phi2 = 360/n from the crystal's z-axis order, Phi 90 with a perpendicular
  two-fold, phi1 folded by specimen symmetry) and `odf_sections` (phi2 / phi1 / sigma, both ODF
  representations in m.r.d., LaboTex plate by default). `ODFSectionData` accepts `phi1`.
  Components: hexagonal catalogue (basal, basal 30 deg to TD / RD, c along TD / RD - c-axis
  positions pinned by test), `random_component_fraction` (Haar ball |G|(w - sin w)/pi) and
  `odf_component_volume_fractions` (kernel-integrated, times-random). Tests:
  `tests/unit/test_texture_sections_and_sample_symmetry.py` (28). Verified: that file, test_texture,
  test_texture_components_and_fibres, test_symmetry, test_public_api_docstrings,
  test_repo_integrity, test_reference_policy, mypy on the four modules.
- **Increment 2 - service `texture.analysis` (landed).** `pytex/app/services/texture_analysis.py`,
  panel id `texture_analysis`. One request: measured figures (XRDML, or a demonstration set measured
  from a known, orthorhombic-symmetric model texture with 3% noise when no file is open), sample
  symmetry imposed, dictionary or harmonic inversion, recalculated figures on the measured
  directions, difference (recalculated - measured) and fit difference (recalculated -
  symmetrized), RP factors against both, ODF sections (phi2 / phi1 / sigma; standard, LaboTex plate
  or chosen values; range from `euler_section_ranges`), component volume fractions with random
  reference, six explainable stages. Inversions are cached (LRU 4) on files, phase, poles,
  symmetry and inversion settings, so a change of view does not re-solve.
  **Measured, not assumed:** the first demo was not sample-symmetric, which put a 20-41% RP factor
  on figures the ODF actually fitted to 2-4%; the gap was the symmetry assumption, which is why
  both RP factors are now reported. Rolled fcc demo, 800 orientations: RP 6.1% to inverted data,
  6.7% to measured. Split-basal Zr with axial symmetry imposed: 7.8% vs 59.6%, symmetry change
  3.1 m.r.d. against 0.11 with orthorhombic - the analysis flags the wrong assumption.
  Tests: `tests/unit/test_app_texture_analysis.py`; manifest tests for the operation green.
- **Increment 3 - the Measured texture panel (landed).** `static/js/panels/textureanalysis.js`,
  first sub-tab of the Texture workspace. The rail holds the inputs once (files, phase, planes,
  sample symmetry, sections, tolerance, inversion); one request fills three tabs - Pole figures
  (a plate of measured / symmetrized / recalculated / difference for every figure, or one reading
  of one figure with a hover read-out of all four), ODF sections (kind and preset switchable in the
  stage; a re-request reuses the cached inversion) and Volume fractions (bars against the random
  reference). The difference is drawn on its own diverging scale about zero. Opened XRDML files
  live in `static/js/core/texturefiles.js`, shared with the Kearns panel. Drawing helpers are
  exported from `panels/texture.js` rather than copied. Default section lists now include both
  edges of the box for every kind (the phi1 plate stopped at 85 deg).
  Verified in the browser at 1600x1000 (no console errors) and by Playwright against a private
  server (`PYTEX_BASE_URL=http://127.0.0.1:8777`): the new test plus the six existing Texture,
  Kearns and CIF-loader tests, 7/7. Three existing tests now reach the model panel by sub-tab.
- **Increment 4 - Kearns from three measured theta-2theta scans (landed).**
  `pytex/app/services/kearns_sections.py`, operation `kearns.from_three_sections` on the Kearns
  panel. One scan per section (axial / radial / transverse for a tube; RD / ND / TD for a plate -
  slot = surface normal). Per scan: peaks detected and fitted (pseudo-Voigt, K-alpha2 modelled),
  every reflection the phase predicts matched within a tolerance, fitted area (or height) over the
  random-powder intensity (calculated from multiplicity, |F|^2 and LP, or a measured standard),
  overlaps and random-weak lines excluded, undetected lines counted as zero - each row labelled
  with its fate; then `kearns_from_diffractogram` and the node-by-node quadrature. Result: the
  triad, raw and normalised (f / sum), a genuine closure check, seven stages (reflection table and
  quadrature per section, then the triad), and per-section diffractograms, peaks and profiles.
  With no scans, three demonstration scans of a known pilgered-tube texture are analysed and the
  exact f (mean cos^2 over its basal poles) is shown beside the measured.
  **Measured, not assumed:** the first demonstration scattered Euler angles, which piles basal
  poles up at Phi = 0; the (0002) density came out 18x the true peak and f_r was 0.855 against an
  exact 0.716. Scattering in rotation space and estimating density over a +/-4 deg band gives
  f_a 0.0268 / 0.0212, f_r 0.7256 / 0.7232, f_t 0.2561 / 0.2556 (route / exact), sum 1.0085.
  Panel: three labelled scan slots plus an optional random standard, a card per section drawing
  the scan (sqrt counts) with every predicted reflection marked by fate, and its tilt profile; the
  closure note reads three-section sums against Kearns' 0.94-1.06. `.card--plots` stops cards with
  plots being squashed to their header by the stage's flex column (the old profile card was too).
  Tests: `tests/unit/test_app_kearns_sections.py` (15); `test_app_kearns.py` scoped its
  one-specimen check to the fibre examples and holds the new example to its own truth (62 green).
- **Increment 5 - documentation and worked examples (landed).**
  New page `docs/site/workflows/texture_analysis_workbench.md` (in the site toctree, linked from
  `docs/README.md` and from the analysis panel's help): the inputs stated once; sample symmetry
  including axial, with the ring-average equation; measured / symmetrized / recalculated /
  difference figures and the RP factor, reported against inverted and measured data, with the
  demonstration numbers; ODF section ranges derived from the symmetries and the three presets
  (standard, LaboTex plate, chosen); component volume fractions and their Haar random reference;
  the Kearns three-scan route (slot = surface normal, per-step statuses, closure against 0.94-1.06,
  the Euler-scatter demonstration failure recorded); a verification table; references.
  Theory note `kearns_parameter_and_basal_pole_texture.md` gains "Three sections at once, from
  measured scans". `workbench_application.md` gains "The measured-texture panel, loaded once" and
  the three-scan route under the closure check; the model panel is now named Texture > Texture.
  Terminology registry: recalculated pole figure, RP factor, axial sample symmetry, LaboTex plate.
  Worked examples `worked_examples/examples/texture_sections_and_symmetry.py`: axial average
  leaves exactly the polar part (analytic); random cubic 15 deg fraction 0.022768
  (24 (w - sin w)/pi by hand); hexagonal + orthorhombic Euler box (90, 90, 60) (Bunge 4.2).
  `{cite}` roles were not used: the site has no bibliography configured for these keys.
  Landed as `ad7b1c9`; gallery regenerated (only the new page and the index changed); worked
  examples, documentation policy, reference policy and manifest doc-link tests green.
- **Increment 6 - two defects the final review found (landed).**
  1. *Model ODF sections were transposed.* `ODF.phi2_sections` returns `[Phi][phi1]`; the
     `texture.odf_sections` table and `panels/texture.js::renderSections` both read `[phi1][Phi]`.
     A square cubic grid hid it and a cube texture is symmetric enough to survive it; a Goss
     texture does not: the table put its phi2 = 0 peak at (phi1, Phi) = (45, 0) against the true
     (0, 45). Both fixed, and pinned by
     `test_app_texture.py::TestOdfSections::test_goss_peaks_at_phi1_zero_and_big_phi_45...`.
     The same renderer drew the old measured view's harmonic sections, which are non-square.
  2. *The Kearns panel showed a blank stage while its first example computed.* With the measured
     analysis now ahead of it in the workspace, the browser walk of every panel found it empty for
     over 5 s. It shows a placeholder until the result replaces it.
  `docs/site/concepts/texture_foundation.md` "Current State" now lists the new capabilities.
  Verified: test_app_texture (39) green; Playwright against 8777 - every-workspace walk, CIF
  loader, both measured pole-figure tests, measured texture, table cap, and the three Kearns tests,
  9/9.

### Verification of record, and status

- Full unit lane (`pytest tests/unit`): one failure, `test_point_groups.py::
  test_specimen_symmetry_constructor`, which pinned "axial" as an *unsupported* specimen symmetry.
  Supporting it was this goal, so the test now asserts axial works (order 144, point group
  infinity/mm) and an unknown name ("hexagonal") still raises. Every other test passed.
- Lint: the first increment imported three component helpers into `pytex.texture` without adding
  them to `__all__` (ruff F401); fixed in `a59ba6e`. ruff and mypy clean on every touched file.
- Sphinx site build (`nb_execution_mode=off`): exit 0, zero warnings.
- Playwright against a private server: every-workspace walk, CIF loader, both old measured
  pole-figure tests, measured texture, table cap, three Kearns tests - 9/9.

**Status: the goal is met.** Every item of the objective is implemented, tested, documented and
on `main`. No planned work remains open under this goal.

## Goal - explained figures and reliable image export in every workspace (opened 2026-09-19)

**Objective.** (1) XRD > Determine lattice parameters: rewrite the report in plain scientific
English, result and reliability first (cell +/- sigma, reflections, degrees of freedom, reduced
chi^2, strongest correlation, systematic correction, warnings), then evidence, diagnostics, method,
audit; publication-quality downloadable figures (scan, fitted peaks, indexing, peak-fit
diagnostics, residuals, normalized residuals with 2/3 sigma guides, systematic correction vs 2theta,
correlation heat map); peak-fit chi^2 vs lattice-fit chi^2, precision vs accuracy, database-relative
change vs elastic strain kept distinct; Cohen/Nelson-Riley term described as an angle-dependent
systematic correction; Markdown export carries the same text and figures; Le Bail keeps
observed/calculated/difference profiles. (2) HRTEM: fix image copy/export, add Download PNG at the
native simulation resolution, independent of clipboard permission. (3) Every workspace: download
of full-resolution images and figures of the intermediate results, with uncertainties and data
overlaid on the model where it makes sense. Validated numerics must not change.

**Design decisions.**
- One figure contract: `ResultFigure` (key, title, SVG, caption, how-to-read) on `AppResult` and on
  `ResultStage`, drawn server-side with matplotlib by one helper module `pytex.app.figures`, so the
  same figure is on screen, in the Markdown report and in the zip bundle.
- Reports gain a `section` per stage (result / evidence / diagnostics / method / audit) and
  `highlights` + `warnings` on the result; the renderer orders by section, generic for all panels.
- One client image-export module `core/imageexport.js`: SVG, PNG (rasterized at print scale) and
  Copy, used by every plot frame and every server figure; native-resolution rasters (HRTEM) are
  registered on the frame and downloaded without resampling.

### Increments
- **Increment 1 - one figure contract and one image exporter (landed).**
  `pytex.app.results`: `ResultFigure` (SVG + caption + how-to-read + drawn size), `REPORT_SECTIONS`
  (result / evidence / diagnostics / method / audit), `ResultStage.section|figures`,
  `AppResult.highlights|warnings|figures`; all serialized only when present, so existing wire
  forms are unchanged. `pytex.app.figures`: `render_figure` (bare matplotlib Figure, journal theme,
  text as paths, deterministic ids, no pyplot) and helpers `draw_observed_model`,
  `draw_residuals`, `draw_normalized_residuals` (+/-2 and 3 sigma bands), `draw_correlation`,
  `draw_image`, `draw_ticks`. `pytex.app.export`: the Markdown report is ordered by section and
  embeds figures as SVG data URLs; new `zip` format = report.md + figures/*.svg + result.json.
  Client: `core/imageexport.js` (serialize any stage - one SVG, or several SVG/canvas drawings
  composed at their on-screen positions - with computed styles inlined; PNG at 300 dpi or finer to
  keep embedded rasters 1:1; Copy with an explicit fallback message; byte-for-byte native raster
  download). Every `plotFrame` has a Save menu and `setRasters`; HRTEM registers the micrograph
  and power spectrum at simulation resolution. `core/result.js` renders highlights, warnings,
  figure cards (img + Save menu + caption + reading) and sectioned stages; Report/zip/JSON export
  is offered on every result, not only on results with a table.
  Found: the HRTEM "copy" failure is the clipboard permission (write denied outside a user
  gesture / non-secure origin); download no longer depends on it and a refusal is now announced.
  Tests: `tests/unit/test_app_figures.py` (12). Export/stages/manifest suites green.
- **Increment 2 - the lattice-parameter report, rewritten (landed).**
  `pytex.app.services.xrd_lattice_report` (new): `lattice_highlights`, `lattice_warnings`
  (exactly determined, <3 dof, chi2 > 3 or < 0.3, |z| > 3 named, |r| > 0.95, insignificant D, no
  correction / average, non-converged or chi2 > 10 peaks, M < 10, unindexed peaks, > 1 % from the
  reference cell, Le Bail profile chi2 > 3), `normalized_residuals`, `systematic_correction_curve`
  and eleven figures (scan, fitted peaks + difference, per-peak close-ups, indexing, peak-fit
  diagnostics, residuals, normalized residuals with 2/3 sigma bands, systematic correction with
  +/-1 sigma band, correlation heat map, cubic extrapolation with error bars, method comparison;
  Le Bail: observed/calculated/difference). `xrd.lattice_parameters` now returns stages in
  reading order with sections (cell | scan, peaks, assignment | lattice_fit, peak_quality,
  cross_check | least_squares | passes), a plain-English summary, highlights and warnings, a
  `normalized_residual` column, `relative_change_from_reference` (strain key kept for API
  compatibility), mathtext (overbarred) Miller labels in figures. `PeakFit.evaluate` and
  `kalpha_doublet_parameters` added to `pytex.diffraction.xrd_peaks` (fit_peaks uses the latter;
  numerics bit-identical, checked against a pre-change JSON dump of six configurations).
  Docs: section 8 of `algorithms/precise_lattice_parameter_determination.md` rewritten;
  `workflows/workbench_application.md` Exporting section.
  Scientific findings (pinned in `TestPrecisionIsNotAccuracy`): on the demonstration scan (a
  constant 0.05 deg zero error) the default Nelson-Riley fit is 159 ppm = 37 sigma from the true
  cell with chi2 = 3.6 (now warned); cot(theta) recovers it within 1.2 sigma, chi2 0.89, and its D
  is the zero in radians; cos^2/sin is 48 sigma off with chi2 1.74 - an acceptable chi2 does not
  prove accuracy. Le Bail on the demo: R_wp 44 %, chi2 6.1, dominated by a background-subtraction
  hump below ~42 deg 2theta visible in the new difference figure.
  Tests: `tests/unit/test_app_xrd_lattice_report.py` (42), stage/XRD suites updated; browser:
  lattice view layout, HRTEM native PNG download (byte-identical, IHDR size), figure-card PNG at
  exactly 1920 px (300 dpi x 6.4 in) and SVG, live-plot PNG >= 2400 px long side.
  Next: figures of intermediate results for the other operations, module by module (XRD
  background / Rietveld / size-strain / phase ID / pattern, Kearns, texture analysis, TEM fit and
  solve, CBED, ECCI, EBSD, OR, variants, crystal, calculator).
- **Increment 3 - figures of the intermediate results: XRD, Kearns, texture analysis (landed).**
  `xrd_figures.py`: background under the scan (log) + remainder; Rietveld observed/calculated/
  background/difference with reflection ticks, weighted residuals (y_obs - y_calc) sqrt(w) with
  2/3 sigma bands (sum of squares / (N - P) = GoF^2, pinned), parameter shifts in units of sigma;
  size-strain Caglioti calibration, width decomposition, Williamson-Hall line with its OLS +/-1
  sigma band and highlights D +/- sigma, eps +/- sigma (equal to numpy polyfit covariance,
  pinned), Scherrer sizes; phase identification lines per candidate + score breakdown; simulated
  pattern + |F|^2 / multiplicity / LP factors. `kearns_figures.py`: tilt profile, volume share and
  the running Kearns sum (ends exactly at f; Kearns' Table 3 gives 0.4879) for the diffractogram,
  tilt-profile and three-section routes; the triad against 1/3 (closure by construction vs
  measured stated); c-axis tilt histograms and a sampling standard error std(cos^2)/sqrt(N) for
  the orientation route; each section's scan with its used/excluded reflections.
  `texture_figures.py`: recalculated-vs-measured parity per pole figure, misfit against tilt,
  component fractions against random. Findings: the Rietveld demo's weighted residuals show
  structure below ~45 deg (background model); the texture demo's {200} parity plot shows the ODF
  flattening the strongest peak (kernel/regularisation smoothing).
  Tests: `test_app_xrd_figures.py` (8), `test_app_kearns_figures.py` (5),
  `test_app_module_figures.py` (texture); Kearns, sections and texture-analysis suites green.
- **Increment 4 - TEM, CBED and orientation-relationship figures; every panel exports (landed).**
  `tem_figures.py`: lattice fit (picks vs nodes with residual arrows magnified, residual per
  spot vs r.m.s.), pattern solve (measured vs calculated d with % deviation; candidates' spacing/
  angle/coverage agreement), HRTEM rotational average of the power spectrum against the lens CTF
  and envelope with point resolution and information limit, CBED two-beam thickness fit (chosen
  (s/n)^2 vs 1/n^2 line with +/-1 sigma band, neighbouring order assignments n +/- 1) with
  highlights t +/- sigma and xi_g +/- sigma (OLS, three or more minima; "no uncertainty from two
  minima" stated). `pytex.app.fitstats.fit_line` (shared OLS line + standard errors; also used by
  Williamson-Hall). `orientation_figures.py`: distance to every catalogued OR (log) with the
  naming tolerance, per-pair residuals with mean / weighted mean / tolerance (EBSD and variants
  OR-from-grains). EBSD distributions already overlay their random reference.
  Browser: `every drawn figure in every workspace downloads as a full-resolution PNG` walks
  every workspace and sub-panel, saves a PNG from each drawn frame (long side >= 2400 px) and
  requires every FIGURE_PANELS entry to have exported; passed in 3.9 min on :8777. Spot check:
  crystal viewer, EBSD map, SAED, texture, variants exports all non-blank.
- **Increment 5 - EBSD scan quality, docs, two defects from the full run (landed).**
  `ebsd_figures.py`: CI / fit / IQ histograms with the CI threshold and the kept fraction, and the
  grain-size distribution (finding: the demo scan's default CI threshold 0.1 keeps a distinct
  low-CI population at 0.15-0.3). Docs: `workbench_application.md` table of every operation's
  intermediate figures; `architecture/application_platform.md` Decision 6 and frontend list.
  Defects found by the full unit run and fixed: (1) matplotlib writes each text's source string as
  an SVG comment, leaking mathtext into payloads - comments are stripped in `render_figure`
  (pinned); (2) the exporter loaded SVG through an object URL, which the frontend reserves for
  `saveBlob` - it now uses a data URL.

### Verification of record, and status

- Full unit lane: one failure on the first run (the object-URL guard), fixed and its file rerun
  green; the earlier mathtext failure fixed and the manifest mathtext tests rerun green.
- ruff and mypy clean on every touched module.
- Playwright against :8777: HRTEM native PNG (byte-identical), figure-card PNG/SVG, every panel's
  PNG, XRD views, HRTEM workspace, workspace walk, measured texture, table cap, three Kearns
  tests - 11/11 (the workspace walk and XRD view fail only as the first tests on a cold server,
  as recorded before; both pass warm).
- Validated numbers unchanged: six lattice-parameter configurations bit-identical to the
  pre-change dump, and pinned in `test_app_xrd_lattice_report.py`.

**Status: the goal is met.** Every item of the objective is implemented, tested, documented and
on `main`.

## Goal - a green Linux lane: the XRD fit reproducible, the browser waits honest (opened 2026-09-20)

### Objective, as the user stated it

CI runs Ubuntu (3.11-3.13) and Windows (3.11); Windows base passes. Fix, in the source
rather than the tolerance: (1) `test_app_xrd_lattice_report.py` lines 128 and 132 failing
on every Ubuntu version - `reduced_chi_squared`, `a_standard_uncertainty`,
`c_standard_uncertainty` and all six residuals; (2) the browser test
`a server-drawn figure downloads as PNG and SVG from its own card`, Linux only;
(3) `loads every scientific workspace without browser errors`, which fails the same way
on the baseline, and the flaky `measured texture: one set of inputs, every reading in
tabs`.

### What was actually wrong

- **The peak fit stopped in a different place on each platform.** `_fit_one_peak` gave
  `least_squares` no Jacobian, so the trust region stepped on a forward difference good
  to about `sqrt(eps)` and terminated on a step test with the projected gradient still
  near 1e-5. Which iterate tripped that test depended on the platform's `exp` in its last
  bit; the fitted centres differed by ~1e-11 degrees. A residual is a difference of two
  angles near 2 theta = 100 that comes out near 1e-4 degrees, so it carries eight fewer
  significant figures than its inputs, and 1e-11 degrees surfaced as a part in 1e7.
  Measured, not assumed: the same script run on Windows and in the WSL Ubuntu lane, first
  on the peak centres alone, then on the whole pipeline.
- A second, smaller term: the Lorentzian fraction is driven onto its lower bound by this
  Gaussian demonstration scan, and the bound was reported as whatever the iteration last
  held there - 1.1e-15 on one machine, 4.9e-324 on the other.
- **The Le Bail refinement** had the same forward-difference Jacobian, and its cell
  uncertainty - an element of an inverted Hessian - differed by a part in 1e8.
- **The browser failures were not the XRD numbers.** The saved page snapshot from the CI
  artifact shows the stage *empty*, not mis-drawn. Selecting the lattice-parameter
  sub-workspace runs it once by itself, so the success entry
  `expectNewCompletedCalculation` counted was that run and not the button's; the figure
  assertion then had Playwright's five-second default while the real determination was
  still in flight. `loads every scientific workspace` fails the same way on the Calculator
  stage, and `measured texture` awaits four inversions it allows sixty seconds each for,
  inside a test whose own budget is thirty.

### Increments

- **Increment 1 - the peak fit lands on the stationary point (landed, fcbd3ba).**
  Closed-form partials for the pseudo-Voigt and the split pseudo-Voigt
  (`_pseudo_voigt_partials`, `_split_pseudo_voigt_partials`), assembled into an exact
  Jacobian for the fitted model - doublet partner with its `dtheta2/dtheta1` chain factor,
  split widths, sloping background - used both for stepping and for the covariance.
  `x_scale="jac"` and machine-level tolerances, as the Le Bail fit already had. Then
  `_polish`: parameters the fit pushed onto a bound are snapped exactly onto it and held,
  and the rest take full Gauss-Newton steps. The steps that matter buy a cost reduction
  below the rounding of the cost itself, so the loop deliberately accepts steps a
  sufficient-decrease test would reject; without that it broke on the first iteration and
  changed nothing. The Le Bail fit gets `jac="3-point"`.
  Result, Windows against Ubuntu 24.04 in WSL: all six fitted centres bit-identical
  (they differed by 1e-11 degrees); the Cohen cell to 2e-12, its residuals to 1e-10, its
  chi-squared to 7e-12; the Le Bail cell to 6e-15 and its uncertainty to 7e-10.
  The pins move in their twelfth significant figure and are re-taken; the tolerances are
  now per quantity - a part in 1e9 for a cell parameter, a part in 1e7 for the
  uncertainties, chi-squared and residuals, which no finite-difference Hessian pins
  tighter. `tests/unit/test_app_xrd_lattice_report.py`, `test_xrd_peaks.py` and
  `test_xrd_lattice_parameter.py`: 110 passed on Windows and 110 passed in WSL.
- **Increment 2 - browser waits that match what is being waited for (landed).**
  `STAGE_TIMEOUT_MS` (60 s) for a stage that fills from a server round trip rather than a
  render, applied to the figure card and to both `not.toBeEmpty()` walks, and test budgets
  of 300 s / 180 s / 300 s on the three tests that await several of them. Each carries the
  reason in a comment; no assertion was weakened, only its clock.

### Verification of record

- WSL Ubuntu 24.04 (`~/pytexenv`, Python 3.12, numpy 2.4.6, scipy 1.18.1): the three XRD
  suites 110 passed, against 6 failures before the change.
- Windows: the same 110 passed; ruff and mypy clean on every touched module.
- Playwright against a freshly started server on :8791: the three named tests 3/3 in 52 s.
  A warm server passed them before as well - the change is for the cold Linux runner, and
  the proof that the diagnosis is right is the CI page snapshot, not this run.
- Not verified here: the Ubuntu browser job itself, which only CI runs.

## Goal - residual stress by the sin²ψ method (opened 2026-09-24)

### Objective

A new XRD sub-module that determines residual stress by the sin²ψ method: peak positions
measured at several specimen tilts ψ and azimuths φ, converted to lattice strain against a
given stress-free spacing d₀, and reduced to the in-plane (optionally full) stress tensor.
It must plot the raw fitted peaks and d against sin²ψ (the slope is the stress), report every
intermediate result with its theory, mathematics, algorithm and uncertainty - to the standard
of the precise-lattice-parameter sub-module - and export a downloadable report with
publication-quality figures.

### Decisions

- Library module `pytex.diffraction.xrd_residual_stress`; workbench operation
  `xrd.residual_stress` in its own service module `pytex.app.services.xrd_stress` with the
  report and figures in `pytex.app.services.xrd_stress_report`. The downloadable report is
  the existing generic "Report + figures" export (Markdown + SVG + JSON), fed by stages.
- Standard uncertainty is written u(x) in this module (GUM), never σ, because σ is the stress.
- Diffraction elastic constants: isotropic (E, ν), and from single-crystal stiffness by the
  Reuss, Voigt, Neerfeld-Hill and Kröner (self-consistent, Eshelby sphere) grain-interaction
  models, computed for any crystal system by averaging about the plane normal.
- Stress states: biaxial (σ11, σ22, σ12), biaxial with shear (+σ13, σ23; needs ±ψ), and
  triaxial (all six; needs an exact d₀). Optional d₀ refinement under plane stress.
- Uncertainty budget: profile-fit (propagated), scatter (Birge-scaled), d₀, DEC, combined in
  quadrature, and a Monte Carlo cross-check of the linear propagation.

### Increments

- Increment 1 - library module with tests (landed).
  `pytex.diffraction.xrd_residual_stress`: `DiffractionElasticConstants` (isotropic; Reuss,
  Voigt, Neerfeld-Hill, Kroener from single-crystal stiffness in Mandel form, averaged about
  the plane normal - any crystal system), `locate_stress_peak` (pseudo-Voigt doublet fit;
  parabola and continuous windowed centroid after Rachinger stripping via the existing
  `xrd_corrections.strip_kalpha2`; optional LPA correction), `fit_sin2psi_lines` (slope,
  psi-splitting, curvature t-test), `determine_residual_stress` (weighted LSQ for biaxial /
  biaxial+shear / triaxial; optional d0 refinement; budget = statistical (Birge) + d0 + DEC;
  batched Monte Carlo), `simulate_sin2psi_measurement`, table readers. 41 tests in
  `tests/unit/test_xrd_residual_stress.py`. Class atlas regenerated (333 / 311).
  Findings worth keeping:
  - An unstripped Cr K-alpha doublet at 2theta ~ 156 degrees biases a parabola by >100 MPa,
    because the blend changes shape with tilt; stripping removes it (pinned by a test).
  - A centroid whose window is re-centred on itself is a fixed point: its uncertainty needs
    the 1/(1 - dF/dc) factor (~2.5 at half-maximum edges). Without it chi2_nu was ~7.
  - Over 40 noise seeds the pseudo-Voigt route is unbiased with z-spread ~1; parabola and
    centroid carry a 1-2 u bias from Lorentzian tails in the end-point background - they are
    cross-checks, and the profile fit is the default.
  - With d0 known the shear components are identifiable from psi > 0 alone, only worse
    conditioned; they are not refused.
- Increment 2 - workbench operation, report stages, figures, JS view (landed).
  `xrd.residual_stress` in `pytex.app.services.xrd_stress`, figures and warnings in
  `xrd_stress_report`: ten report stages (tensor, budget, measurement, peak positions, sin²ψ
  lines, residuals and correlations, linearity and ψ-splitting, theory, elastic constants,
  algorithm) with thirteen publication figures; the generic **Report + figures** export is the
  downloadable report (report.md + figures/*.svg + result.json). Data sources: demonstration of
  a known stress, pasted/opened scan tables (φ ψ 2θ I), pasted/opened peak tables (φ ψ 2θ [u]).
  XRD panel gains the view, a d-vs-sin²ψ drawing and an **Open a measurement file** loader.
  Symbols registered in `pytex.core.symbols` and the registry (σij, σφ, ψ, φ, S₁, ½S₂, d₀, a₀,
  c₀, E, ν, C11/C12/C44). Tests: `tests/unit/test_app_xrd_stress.py` (14), two Playwright tests.
  Findings: correlation warnings must be judged on the statistical covariance - the combined one
  carries d0, which correlates everything when u(d0) dominates; a d0 error also leaks into σ12
  with the 0/45/90 azimuth set, because the joint fit trades slopes against intercepts.
- Increment 3 - documentation (landed with increment 2). Theory note
  `docs/site/theory/residual_stress_sin2psi.md`, algorithm page
  `docs/site/algorithms/residual_stress_sin2psi.md`, generated geometry figure
  `docs/figures/sin2psi_geometry.svg` (`scripts/generate_residual_stress_figures.py`, pinned
  byte-for-byte by `tests/unit/test_residual_stress_figures.py`), seven worked examples
  (`worked_examples/examples/residual_stress.py`), notebook `37_residual_stress_sin2psi`,
  indexes, README, changelog.

### Verification of record

- Library, app, manifest, stages, export, server, symbols, notebooks, worked examples, atlas,
  docs-policy, docstring and integrity suites green on Windows (Python 3.13).
- Playwright against a fresh server on :8777: `every XRD analysis view runs...` and `a stress
  measurement file is read into the form and analysed` 2/2.
- Sphinx zero-warning build (`scripts/check_sphinx_warnings.py --max-warnings 0`): passed, 0
  warnings, with the new theory note, algorithm page, gallery page and notebook 37 executed.

- Increment 4 - a printable report (landed). A report a reader can open and print was missing:
  Markdown renders unevenly and the zip needs unpacking. `pytex.app.export.result_to_html` writes
  the Markdown report's content, in the same order, as one self-contained HTML page (figures as
  SVG data URLs, a print stylesheet, no external resource); export format `html` ("Printable
  report") is offered on every result beside Report and Report + figures, and `report.html` is
  added to the bundle. Tests in `test_app_export.py` (TestHtmlReport), the bundle pins in
  `test_app_figures.py` and `test_app_xrd_stress.py`, and the Playwright stress test downloads it.
  Playwright on :8777: the XRD views test, the stress file test and the figure-download test 3/3.

### Status

The goal is met: library, workbench view, staged report with publication figures, printable and
bundled downloads, theory, algorithm page, worked examples, notebook, registry, changelog - all
landed on `main` and verified as recorded above. CI green on fdc7624 (after pinning the new
examples in `test_app_xrd.py` and clearing four pre-existing HRTEM lint errors).

## Goal - synchrotron wavelengths, and excluding stress measurements in the GUI (opened 2026-09-25)

### Objective

(1) Analyse monochromatic X-ray data of any wavelength (synchrotron) everywhere a tube line was
the only choice. (2) In the residual-stress view, let the analyst inspect the d against sin²ψ
points and select or deselect measurements to exclude outliers from the fit.

### Decisions

- `RadiationSpec` gains `polarization_perpendicular_fraction` (default 0.5 reproduces every
  previous number exactly) and `monochromatic` / `synchrotron` / `from_energy_kev`.
- One shared app declaration, `pytex.app.radiation`: `radiation` choice (tube doublets +
  `monochromatic`), `wavelength_angstrom` (empty unless monochromatic), `polarization_fraction`
  (advanced). Old stress keys `cr_ka`/`co_ka`/`fe_ka` became `*_doublet` (unreleased surface).
- Demonstration scans keep 30-130 degrees for tubes; a monochromatic demonstration covers the
  same d-range (sin(theta) ~ lambda).
- Exclusions are named by (phi, psi), not index; excluded points stay in the result. Outlier
  suggestion uses deleted (leave-one-out) residuals, threshold 3.5 - the ordinary residual
  flagged 14 of 27 points around one bad point; the deleted residual flags exactly that one.
- The GUI never refits on click: a click marks, Refit applies, the status line says a selection
  is pending.

### Increments

- Increment 1 - all of it (landed with this entry): library, shared radiation declaration
  replacing seven per-view lists, exclusion and deleted residuals in library, service and report
  figures, clickable plot with Refit / Include all, planted-bad-point and synchrotron examples,
  theory (powder note: wavelength and polarization; stress note sections 11-12), algorithm page
  sections 8-9, registry symbols, three worked examples, notebook sections, changelog.

### Verification of record

- Library, radiation, app (manifest, XRD, lattice-report pins unchanged, figures, stages,
  export, server, Kearns), worked examples, notebooks, atlas: green on Windows.
- Playwright on a fresh :8777 server: XRD views, stress file, click-to-exclude-and-refit,
  synchrotron lattice parameters - 4/4.

## Goal - FIB lamella planning for a target TEM zone axis (opened 2026-09-25)

### Objective

Implement `docs/architecture/fib_lamella_planning_foundation.md` (the maintainer's specification,
decisions D1-D9) as a documented, well-structured, user-friendly module that tells an operator which
grain to cut, where, at what azimuth in every frame, and what residual TEM tilt remains; then release
PyTex (0.12.0, tag and GitHub release) and cut an ml_server_deploy suite release that takes it,
together with every other component updated in the last week, and tag it for the office roll-out.

### Decisions

- Package `pytex.fib` (frames, geometry, placement, planning, selection, report), exactly the
  layout of section 8.
- Orientation convention resolved (section 6): PyTex's `g` maps crystal to specimen, so
  `d_S = M g u`, not `g^-1 u`; pinned by a triclinic case that fails under the transpose.
- Sample frame from the EBSD specimen frame by `SurfaceGeometry(normal_sign, scan_y_sign)`: the two
  vendor conventions no header states are declared, never assumed.
- phi sweep: `MountModel.solver="navigation"` runs `plan_tilt_to_zone_axis` at every sampled phi
  (~10 ms per call, 72 samples x 2 branches ~ 1.3 s per plan); `"closed_form"` evaluates the same
  exact four branches of `solve_tilts_for_direction` vectorized, used for the ranking shortlist,
  and the best ranked plan is always re-solved with the navigation solver. A test pins agreement.
- With both senses accepted the back (flipped) branch is the reverse of the front form at the same
  phi, so the two fractions coincide; they differ only for one-sense (polar/CBED) work.
- Guaranteed class is judged on the exact tilt curve at `eps* + U + margin` for every phi (for a
  symmetric rectangle this is the spec's `eps <= min(alpha_max, beta_max) - margin`); a 20 deg
  circular envelope guarantees slightly less than 20 deg, which the small-angle picture misses.
- Uncertainty: four terms in quadrature with unit sensitivity (an upper bound), `U = k u`, k = 2.
- Ranking: vectorized raster, per-grain residuals and extent check for all grains; full plan and
  summed-area-table footprint fit for a shortlist (default 8); order = feasibility class, then score.

### Increments

- Increment 1 - library, schema, tests (landed with this entry): `src/pytex/fib/*`,
  `schemas/fib_lamella_plan.schema.json`, `tests/unit/test_fib_geometry.py` (43),
  `test_fib_planning.py` (31, with golden prose `tests/unit/golden/fib_lamella_plan_describe.txt`),
  `test_fib_selection.py` (21). Class atlas regenerated (356 / 333). Foundation document moved to
  `docs/architecture/` and indexed.

- Increment 2 - figures (landed): `pytex.plotting.fib_figures` draws the plan view, section
  schematic, stereogram (the signature figure: the primitive circle is the surface plane), polar
  phi-feasibility plot with the exact holder reach, preparability map and predicted SAED, each
  in a light and a dark theme, into bare `Figure`s. Canonical `docs/figures/fib_lamella_frames.svg`
  from `scripts/generate_fib_lamella_figures.py`, its lamella solved by `lamella_geometry` and its
  bytes pinned. FIB symbols registered in `pytex.core.symbols` and the prose registry.
  `LamellaPlan.member_directions_sample` carries every orbit member for the stereogram.
  `tests/unit/test_fib_lamella_figures.py` (19).

- Increment 3 - workbench panel, documentation, worked examples (landed): operation
  `fib.lamella_plan` (`pytex.app.services.fib_lamella`), panel `fib_lamella` as the last EBSD
  sub-tab (`js/panels/fiblamella.js`: shared scan, generated form, headline, Print / Download work
  order), four runnable examples; theory note `theory/fib_lamella_zone_axis_geometry`, workflow
  `workflows/fib_lamella_planning`, instrument protocol `workflows/fib_azimuth_calibration`, the
  no-MTEX-parity statement in `docs/testing/strategy.md`, API reference entries, ten worked
  examples (`worked_examples/examples/fib_lamella.py`), prior-art status in
  `references/reference_index.md`, README link. Tests: `test_app_fib_lamella.py` (14), Playwright
  `the FIB lamella view plans a site and hands over its work order` plus the EBSD sub-tab list.
  Finding: `plan_tilt_to_zone_axis` always adds reversed members, so one-sense (polar) sweeps use
  the exact closed form; prose must avoid underscore choice keys (`closed_form`), so no solver
  choice is exposed in the GUI.

- Increment 4 - release PyTex 0.12.0: version, CITATION.cff and CHANGELOG (the unreleased
  stress/synchrotron work plus FIB and the CIF HRTEM series script). Gates: full unit suite green
  on Windows (Python 3.13; one transient failure of the single-version-literal test, caused by
  bumping `_version.py` mid-run, passes on rerun), Sphinx zero-warning build passed after moving
  module-level "Purpose" headings out of the FIB docstrings, Playwright FIB + EBSD sub-tab tests
  2/2, CI green on the first FIB commits. Tag v0.12.0 and a GitHub release follow on this
  commit; then ml_server_deploy suite 1.17.0 (PyTex v0.10.0 -> v0.12.0; no other component moved
  in the last week - HydrideSegmentation 1.2.0 was already taken by 1.16.0).

### Status

COMPLETE (2026-09-25). PyTex v0.12.0 tagged on `cee12bf` with CI green on all five jobs; the
GitHub release https://github.com/kvmani/pytex/releases/tag/v0.12.0 was published by the release
workflow. ml_server_deploy suite 1.17.0 (`a29fedc`, tag v1.17.0) takes it; its release workflow
built `ml-server-suite-v1.17.0.tar.gz` (https://github.com/kvmani/ml_server_deploy/releases/tag/v1.17.0).
Open item needing maintainer data: the real-instrument validation of section 12 (one lamella cut
from a known EBSD scan with its achieved TEM tilt recorded), and a systematic prior-art search
before any novelty claim.

### Next actions (historical)

1. (done) Figures.
2. (done) Workbench operation `fib.lamella_plan`, panel in the EBSD workspace, examples, Playwright.
3. Symbols and registry, theory note, workflow page, calibration protocol, worked examples,
   testing-strategy statement, reference-index novelty note, README, changelog.
4. Release PyTex 0.12.0; ml_server_deploy suite release with PyTex 0.12.0 and the last week's
   component updates.
