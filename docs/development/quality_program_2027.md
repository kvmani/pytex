# Best-in-Class Quality Program (opened 2026-12-29)

The owner's goal: make PyTex best in class across the board, by refactoring where needed, adding
tests and sanity checks, and running this as a long-horizon task shared by several agents (Claude
and Codex) and human contributors. This document is the roadmap. The rules for sharing it are in
[agent_handoff_protocol.md](agent_handoff_protocol.md). Session-by-session progress goes in
[active_task_progress.md](active_task_progress.md).

It follows the six-tranche correctness review ([code_review_program_2026_12.md](code_review_program_2026_12.md))
and Codex's independent audit (ledger, 2026-12-29). Those programs asked whether the results are
right. This one asks whether the code, tests and process meet the best standard in the field, and
it keeps them there.

## How progress is measured

There is one script for every number: `python scripts/quality_metrics.py` (add
`--coverage-json <file>` for coverage). Quote its output, never a hand count.
`tests/unit/test_quality_ratchets.py` compares the tree with
[quality_baseline.json](quality_baseline.json) and
[public_api_snapshot.json](public_api_snapshot.json). A debt number may fall, never rise. A fixed
entry must leave the baseline in the same commit. Every public import path must survive a
refactor. Coverage is gated in CI as combined line-and-branch coverage (`--cov-fail-under`, raised
as work lands).

To measure coverage locally (about 90 minutes serially):

```bash
COVERAGE_FILE=/tmp/pytex.coverage python -m pytest -q -p no:cacheprovider --cov=pytex --cov-report=
COVERAGE_FILE=/tmp/pytex.coverage python -m coverage json -o /tmp/pytex-coverage.json
python scripts/quality_metrics.py --coverage-json /tmp/pytex-coverage.json
```

## Baseline and targets

The baseline was measured on 2026-12-29. Coverage was measured at `0415246`; the other figures at
the commit that opened this program.

| Metric | Baseline | Milestone M2 | Final target | Best-in-class reference |
| --- | ---: | ---: | ---: | --- |
| Line coverage | 92.8% | 95% | ≥ 96% | orix, kikuchipy: high 90s |
| Branch coverage | 77.9% | 84% | ≥ 88% | rarely published; 85%+ is strong |
| CI floor (combined) | 88% | 91% | 94% | |
| Modules with > 150 statements below 85% combined | 18 (6 below 80%) | 6 | 0 | |
| Functions above McCabe 15 (ruff `C901`) | 37 | 15 | 0 | NumPy and SciPy keep most functions under about 10 |
| Functions above McCabe 10 | 93 | 70 | ≤ 40 | |
| Highest McCabe complexity | 46 | 25 | ≤ 15 | |
| Modules above 2,000 lines | 17 | 9 | 0 | |
| Modules above 3,000 lines | 7 | 0 | 0 | |
| Public definitions with a docstring | 95.5% | 98% | 100%, enforced by ruff `D1` | NumPy and SciPy: 100% |
| `# type: ignore` in `src` | 22 | 15 | ≤ 8, each with a code and a reason | |
| Broad `except Exception` in `src` | 13 | 8 | ≤ 3, each justified | |
| Property-based test files (Hypothesis) | 1 | 8 | ≥ 12 | |
| Mutation score, core rotation and symmetry | not measured | measured | ≥ 80% | rarely published |
| Full suite, serial wall time | about 54 min | 40 min | ≤ 30 min, plus a slow lane | |
| Governance files | LICENSE, CITATION, CONTRIBUTING | + SECURITY, CODE_OF_CONDUCT, pre-commit | + pinned actions, OpenSSF self-assessment | OpenSSF Best Practices "passing" |

## Principles

1. **Behaviour first.** Every refactor preserves behaviour. Before code moves, a test pins what it
   computes now (a characterization test), unless existing tests already do. A refactor commit
   changes no numerical output. Fix a bug in its own commit, with a test that fails before the fix.
2. **Scientific invariants over line counts.** A test asserts a law, an analytic value or a cited
   reference, never a number copied from the program's own output. Coverage is a by-product.
3. **Ratchets, not promises.** Each target is enforced by a test, ruff rule or CI floor once it is
   reached, so it cannot regress when attention moves elsewhere.
4. **Public API stability.** Moving code keeps every import path in the API snapshot. Removing a
   public name is an API change: it needs a CHANGELOG entry and a deprecation, never a quiet
   refactor.
5. **Small, landed increments.** One work package (WP) step is one or a few commits, pushed to
   `main` with the ledger. Nothing waits in a worktree.

## Milestones

| Milestone | Content | Exit criterion |
| --- | --- | --- |
| M1 foundations | Q0; the coverage and complexity work packages in progress | ratchets live; `cli.py`, `core/batches.py`, `tem/stage.py`, `app/server.py`, `adapters/kikuchipy_workflows.py` and `texture/reconstruction.py` (all below 80%) at 85% or more |
| M2 structure | module decomposition, property tests, branch coverage | the M2 column of the table above |
| M3 polish | documentation, typing, performance, governance, frontend | the final column, except mutation testing and suite time |
| M4 acceptance | full suite, CI on Linux and Windows, Sphinx, browser lane, independent audit by the other agent | every final target met or an owner-approved exception recorded |

## Work package register

The status values are `open`, `claimed <agent> <date>`, `in progress <agent>`, `done <commit>` and
`blocked (<reason>)`. Claim a WP by editing its row and pushing that change before starting work
(protocol §3). The suggested lead is a starting split for two agents, not an assignment. Any agent
may take any open WP.

| WP | Title | Files it may change (beyond tests, docs, ledger) | Depends on | Suggested lead | Status |
| --- | --- | --- | --- | --- | --- |
| Q0 | Program infrastructure: roadmap, protocol, metrics, ratchets, coverage config, governance files | `scripts/quality_metrics.py`, `pyproject.toml` (coverage), `ci.yml` (floor), root governance files | — | Claude | done `4765994` |
| Q1.1 | Coverage: `cli.py` and the top-level modules | `src/pytex/cli.py` (testability seams only) | Q0 | Claude | done (commit tagged `[Q1.1][Q1.2]`) |
| Q1.2 | Coverage: `core/batches.py` | none (tests only) | Q0 | Claude | done (commit tagged `[Q1.1][Q1.2]`) |
| Q1.3 | Coverage: `tem/stage.py`, `tem/*` branches | none | Q0 | Codex | open |
| Q1.4 | Coverage: `app/server.py` (HTTP routes, errors, limits) | none | Q0 | Codex | open |
| Q1.5 | Coverage: `adapters/kikuchipy_workflows.py`, adapter branches | none | Q0 | either (released by Claude 2026-12-29) | open |
| Q1.6 | Coverage: `texture/reconstruction.py`, texture branches | none | Q0 | Codex | open |
| Q1.7 | Branch coverage: `core` (73.7%) | none | Q0 | either (released by Claude 2026-12-29) | open |
| Q1.8 | Branch coverage: `ebsd`, `diffraction` | none | Q0 | Codex | open |
| Q1.9 | Coverage: the 12 other modules with more than 150 statements below 85% (`core/acquisition.py`, `diffraction/xrd_instrument.py`, `plotting/builders.py`, `app/services/fib_lamella.py`, `diffraction/models.py`, `adapters/ebsd.py`, `core/lattice.py`, `diffraction/xrd_measurement.py`, `core/miller.py`, `plotting/ebsd.py`, `adapters/labotex.py`, `diffraction/xrd.py`) | none | Q0 | either, split by module | open |
| Q2.1 | Properties: rotations, quaternions, Euler and axis-angle round trips, composition and inverse laws | none | Q0 | Codex | open |
| Q2.2 | Properties: symmetry groups in every setting (closure, order, Laue), disorientation invariance and fundamental-zone idempotence | none | Q0 | Claude | done (commit tagged `[Q2.2]`) |
| Q2.3 | Properties: lattice metric and reciprocal duality, Miller and Miller-Bravais transforms, notation round trips | none | Q0 | Codex | open |
| Q2.4 | Properties: diffraction (Friedel law, origin-shift invariance of intensities, Bragg identities, centring absences) | none | Q0 | Codex | open |
| Q2.5 | Properties: texture (ODF normalization, pole-figure integrals, kernel and harmonic agreement) | none | Q0 | Claude | done (commit tagged `[Q2.5]`; found the von Mises-Fisher pole-figure defect, fixed; a `Phase` lattice-compatibility gap handed to Q2.7) |
| Q2.5a | Correct narrow von Mises–Fisher ODF and pole normalization | `texture/_texture_densities.py` | Q2.5 | Codex | done (fix tagged `[Q2.5a]`) |
| Q2.6 | Properties: EBSD (segmentation invariance under relabelling and translation, grain statistics additivity) | none | Q0 | Claude | done (commit tagged `[Q2.6]`; exploration found the half-turn hemisphere defect, fixed in the same commit) |
| Q2.7 | Sanity-check audit: construction-time validation of every public dataclass (finite values, unit norms, shapes, frames); fuzzing shows that invalid input raises `ValueError` early. `Phase` lattice and `SymmetrySpec` rotation checks done (Q2.7 ledger), remaining dataclasses open | the dataclasses' `__post_init__` | Q0 | Codex | open |
| Q2.8 | Mutation testing of core rotation and symmetry (mutmut or cosmic-ray), run on request and not in CI; close the surviving mutants with tests | none | Q2.1, Q2.2 | either | open |
| Q3.1 | Complexity: `CrystalMap.__post_init__` (46), `result_to_html` (37) | `ebsd/models.py`, `app/export.py` | Q0 | Claude | done (commit tagged `[Q3.1]`) |
| Q3.2 | Complexity: `diffraction` (12 functions above 15) | `src/pytex/diffraction/*` | Q0 | Codex | done (Claude, 2026-12-29, owner reassigned; highest of the 12 now 7) |
| Q3.3 | Complexity: `plotting` (9 functions) | `src/pytex/plotting/*` | Q0 | Claude | done (commit tagged `[Q3.3][Q3.4]`; all 9 below 15, drawn SVG identical; the mesh renderer moved to `plotting/_crystal_mesh.py`) |
| Q3.4 | Complexity: `app/services` (7 functions) | `src/pytex/app/services/*` | Q0 | Claude | done (commit tagged `[Q3.3][Q3.4]`; the 4 service functions plus `app/mathml.to_latex` and `app/export.result_to_markdown`, so nothing in `app/` is above 15; the XRD stage builders moved to `app/services/_xrd_stages.py`, the scan-summary rows to `app/services/_ebsd_summary_rows.py`) |
| Q3.5 | Complexity: `adapters` (`read_oh5`, `read_ctf` and others) | `src/pytex/adapters/*` | Q0 | Codex | done by Claude (owner reassigned; commit tagged `[Q3.5]`; five functions from 18-29 to 1-8, 45 new edge tests, `record_calls` A/B 319 calls identical) |
| Q3.6 | Complexity: the rest (`core`, `texture`), then the McCabe 10–15 band | as listed in the baseline | Q3.1–Q3.5 | either | done (Claude, 2026-12-29; commits tagged `[Q3.6]`: the three above 15, then the 59 in the 10–15 band, 734 to 218 in sum; no function in `src` above 10, and ruff `C901` enforces 10; `record_calls` A/B 346,321 calls identical; 184 new edge tests) |
| Q4.1 | Split `core/transformation.py` (4,938 lines) | `core/transformation*` | Q0 | Claude | done (commit tagged `[Q4.1][Q4.2][Q4.3]`; facade over `core/_or_*`, five parts, largest 1,865 lines) |
| Q4.2 | Split `core/orientation.py` (4,194; 3,867 after Q5.1 moved the quaternion algebra to `core/quaternions.py`) | `core/orientation*`, `core/quaternions.py` | Q0 | Claude | done (commit tagged `[Q4.1][Q4.2][Q4.3]`; facade over `core/_orientation_*`, five parts, largest 1,439) |
| Q4.3 | Split `ebsd/models.py` (4,033; 3,754 after Q3.1 moved the topology helpers to `ebsd/_map_topology.py`) | `ebsd/models*`, `ebsd/_*` | Q3.1 | Claude | done (commit tagged `[Q4.1][Q4.2][Q4.3]`; facade over `ebsd/_map_*` and `ebsd/_crystal_map.py`, largest 1,768) |
| Q4.4 | Split `app/services/xrd.py` (4,614; 3,603 after Q3.4 moved the result-stage builders to `app/services/_xrd_stages.py`) and `xrd_stress.py` | `app/services/xrd*`, `app/services/_xrd*` | Q3.4 | Codex | done by Claude (owner reassigned; commit tagged `[Q4.4]`; facades over `app/services/_xrd_*` and `_xrd_stress_*`, 13 new parts, largest 823) |
| Q4.5 | Split `app/services/tem.py` (4,139) and `tem_hrem.py` | `app/services/tem*` | Q0 | Codex | done by Claude (owner reassigned; commit tagged `[Q4.5]`; facades over `app/services/_tem_*` and `_hrem_*`, 14 parts, largest 832) |
| Q4.6 | Split `app/services/variants.py` (3,570) | `app/services/variants*` | Q0 | either (released by Claude 2026-12-29) | done by Claude (commit tagged `[Q4.6]`; facade over `app/services/_variants_*`, five parts, largest 985) |
| Q4.7 | Split `diffraction/xrd_residual_stress.py` (3,062) and `xrd_lattice_parameter.py` | those modules | Q3.2 | Codex | done by Claude (owner reassigned; commit tagged `[Q4.7]`; facades over `diffraction/_residual_stress_*` and `_lattice_parameter_*`, 11 parts, largest 941) |
| Q4.8 | The remaining modules above 2,000 lines (`texture/models.py`, `diffraction/models.py`, `contracts.py`, `plotting/crystal3d.py` (2,080 after Q3.3), `app/services/{calculator,ebsd,crystal}.py` (`ebsd.py` 2,310 after Q3.4)) | those modules | Q4.1–Q4.7 | either | done by Claude (owner reassigned; two commits tagged `[Q4.8]`: services over `app/services/_calculator_*`, `_crystal_*`, `_ebsd_*`; libraries over `texture/_texture_*`, `diffraction/_diffraction_*`, `_contract_*`, `plotting/_crystal3d_*`; 40 parts, largest 1,084) |
| Q5.1 | Docstrings: the 122 undocumented public definitions (baseline list), then ruff `D1` enforced | docstrings only | Q0 | Claude | done (commit tagged `[Q5.1]`; D100-D104 enforced, D105/D107 left to class docstrings) |
| Q5.2 | Docstring contract: purpose, when to use, inputs, outputs and an example on every stable surface; numpydoc validation | docstrings only | Q5.1 | either | open |
| Q6.1 | Typing: audit the 22 `type: ignore` (code and reason each), shrink `Any` in public signatures | as needed | Q0 | Codex | open |
| Q6.2 | Typing: enable mypy `type-arg` per subpackage, starting with `core` (`NDArray[np.float64]`) | as needed | Q6.1 | Codex | open |
| Q6.3 | Errors: replace broad `except Exception` with specific exceptions; error-message quality pass | as needed | Q0 | either | done by Claude (commit tagged `[Q6.3]`; 12 to 4, each remaining one a documented boundary) |
| Q7.1 | Test-suite speed: profile (`--durations=50`), add a `slow` marker lane, keep science assertions; target ≤ 30 min serial | tests, `pyproject.toml` markers | Q0 | Codex | open |
| Q7.2 | Performance: TEM indexing tutorial, longest workbench operations, OR dossier export (Codex audit priority 3); benchmarks with recorded baselines | the profiled modules | Q7.1 | Codex | open |
| Q8.1 | Supply chain: pin GitHub Actions to commit SHAs, dependency audit (`pip-audit`) in the release workflow, SBOM attached to releases | `.github/workflows/*` (no new triggers) | Q0 | either | open |
| Q8.2 | OpenSSF Best Practices self-assessment recorded in `docs/development/`; owner actions listed | docs | Q8.1 | either | open |
| Q9.1 | Science: generalized centring for nonstandard centred cells (Codex audit priority 2) | `core`, `diffraction` | Q0 | Codex | open |
| Q9.2 | Science: measured parent-reconstruction validation (Codex audit priority 1) | `ebsd`, `core/transformation*` | data from the owner | Codex | blocked (needs authorized registered maps) |
| Q10.1 | Workbench frontend: JS checking with `// @ts-check` and JSDoc types or ESLint, run locally; browser coverage of every module page | `src/pytex/app/static/*` | Q0 | either | open |
| Q11 | Final acceptance (M4): full suite, CI Linux and Windows, Sphinx, browser lane, independent audit by the other agent, closing report | none | all | both | open |

Where two WPs touch the same file (Q3.1 and Q4.3, Q3.4 and Q4.4, Q3.2 and Q4.7), the dependency
column orders them, and the same agent should hold both when possible.

## Definition of done for a work package

- The WP's targeted tests pass, along with `ruff check`, `mypy src`, the repository integrity check
  and `tests/unit/test_quality_ratchets.py`.
- The before and after numbers from `scripts/quality_metrics.py`, plus coverage for Q1 WPs, are
  recorded in the ledger.
- The baseline is lowered (`--write-baseline`) and every resolved entry removed.
- Docs are updated where behaviour, surface or structure changed: the API pages, the class atlas
  (`python scripts/generate_class_model_figures.py`) and `docs/README.md`.
- `CHANGELOG.md` is updated for anything a user can see, including a fixed bug.
- No new warnings. Coverage has not decreased. No test was weakened, skipped or deleted.
- The WP row reads `done <commit>`.

## Scoreboard

Update after each finished WP with the script's output.

| Date | Commit | Above C15 | Above C10 | Modules > 2k | Docstrings | `type: ignore` | Property files | Line / branch coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026-12-29 | baseline | 37 | 93 | 17 | 95.51% | 22 | 1 | 92.8% / 77.9% |
| 2026-12-29 | Q1.1, Q1.2 | 37 | 93 | 17 | 95.62% | 22 | 2 | `cli.py` 61% to 99%, `core/batches.py` 63% to 100% (own tests) |
| 2026-12-29 | Q3.1 | 35 | 93 | 17 | 95.62% | 22 | 2 | (refactor; highest complexity 46 to 29) |
| 2026-12-29 | Q2.2 | 35 | 93 | 17 | 95.62% | 22 | 3 | (property tests; found one sector-membership defect) |
| 2026-12-29 | Q5.1 | 35 | 93 | 17 | 100.0% | 22 | 3 | (documentation; ruff D100-D104 enforced) |
| 2026-12-29 | Q6.3 | 35 | 93 | 17 | 100.0% | 22 | 3 | broad `except` 12 to 4 |
| 2026-12-29 | Q2.6 | 35 | 93 | 17 | 100.0% | 22 | 4 | (property tests; found the half-turn hemisphere defect) |
| 2026-12-29 | Q2.5 | 35 | 93 | 17 | 100.0% | 22 | 5 | (property tests; found the von Mises-Fisher pole-figure defect) |
| 2026-12-29 | Q3.3, Q3.4 | 20 | 79 | 17 | 100.0% | 22 | 5 | (refactor; 15 functions below McCabe 15, outputs identical) |
| 2026-12-29 | Q4.1–Q4.3 | 20 | 79 | 14 | 100.0% | 22 | 5 | 93.28% / 78.69% (full suite, per-file coverage run) |
| 2026-12-29 | Q4.6 | 20 | 79 | 13 | 100.0% | 22 | 5 | (refactor; manifest and example results identical) |
| 2026-12-29 | Q4.5 | 20 | 79 | 11 | 100.0% | 22 | 5 | (refactor; manifest and example results identical) |
| 2026-12-29 | Q4.4 | 20 | 79 | 9 | 100.0% | 22 | 5 | (refactor; manifest and example results identical) |
| 2026-12-29 | Q4.7 | 20 | 79 | 7 | 100.0% | 22 | 5 | (refactor; worked examples identical) |
| 2026-12-29 | Q4.8 (services) | 20 | 79 | 4 | 100.0% | 22 | 5 | (refactor; manifest and example results identical) |
| 2026-12-29 | Q4.8 (libraries) | 20 | 79 | 0 | 100.0% | 22 | 5 | 93.38% / 78.69% (full suite, per-file coverage run; no module above 2,000 lines) |
| 2026-12-29 | Q3.5 | 15 | 74 | 0 | 100.0% | 22 | 5 | (refactor; recorded calls identical; adapter modules +6 points each) |
| 2026-12-29 | Q3.2, Q3.6 | 0 | 59 | 0 | 100.0% | 22 | 5 | (refactor; 2,924 recorded calls identical; highest complexity 29 to 15) |
| 2026-12-29 | Q3.6 (10–15 band) | 0 | 0 | 0 | 100.0% | 22 | 5 | (refactor; 346,321 recorded calls identical; highest complexity 15 to 10) |
| 2026-12-30 | Q2.5a | 0 | 0 | 0 | 100.0% | 22 | 5 | (narrow-kernel normalization, 137 focused tests passed, coverage unmeasured) |
| 2026-12-30 | Q2.7 (Phase) | 0 | 0 | 0 | 100.0% | 22 | 5 | (773 targeted passes, coverage unmeasured) |
| 2026-12-30 | Q2.7 (SymmetrySpec) | 0 | 0 | 0 | 100.0% | 22 | 5 | (261 focused passes, coverage unmeasured) |

## Owner decisions and actions

These cannot be done by an agent:

1. Enable GitHub private vulnerability reporting (Settings, Code security), which `SECURITY.md`
   relies on.
2. Mint a Zenodo DOI for releases and add it to `CITATION.cff`.
3. CI stays started by hand (AGENTS.md). Running it at each milestone (M1–M4) is recommended so the
   raised floors are checked on Windows as well as Linux.
4. Approve dependency-update automation (Dependabot) or keep manual updates. Dependabot opens
   pull requests, which the working rules otherwise avoid.
5. Provide the registered measured parent-reconstruction maps for Q9.2.
