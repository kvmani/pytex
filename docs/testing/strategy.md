# Testing Strategy

PyTex treats automated testing, validation ledgers, stable benchmark and validation manifests, and
documentation integrity as one scientific quality system.

## Layers

- unit tests for invariants, conversions, and algorithmic behavior
- parity tests for MTEX-backed texture and EBSD categories
- integration tests for optional adapters and command-line entry points
- documentation policy tests for references and documentation architecture rules
- benchmark fixtures and manifests for comparison-oriented workflows

## Execution Lanes

PyTex treats the test and quality surface as two explicit lanes:

- `base lane`: `.[dev,docs]` for integrity, linting, typing, docs builds, and the whole test suite.
  Since 0.5.0 the scientific stack is a required dependency, so this lane covers CIF-backed
  structure import, the pinned diffraction external baselines and the interoperability tests too;
  there is no second Python lane, and a test that skips because a package is absent fails CI.
- `browser lane`: Python 3.11 plus Node 22 and pinned Playwright/Chromium for the shared workbench's
  critical user journeys; the dependency is test-only and the delivered frontend stays self-contained

CI is **manual only**: the workflow runs when the maintainer starts it from the Actions tab
(`workflow_dispatch`), never on a push, a pull request or a schedule, and it is run before every
release tag (see *Continuous Integration Platforms* in `AGENTS.md`). Between runs, each commit passes `ruff`, `mypy` and the
targeted tests for what it changed, and the full local base lane is the gate before a release or
whenever the maintainer asks (owner's rule, 2026-11-23).

The base CI matrix covers Ubuntu on Python 3.11–3.13 plus Windows on Python 3.11. **macOS is
not a CI platform**, by project policy (see *Continuous Integration Platforms* in `AGENTS.md`):
no workflow may schedule a macOS runner, and `tests/unit/test_ci_policy.py` fails if one does.
The Ubuntu/Python 3.11 job owns the executable Sphinx build and runs
`python scripts/check_sphinx_warnings.py --max-warnings 0`. The release build admits no warnings;
any warning fails CI.

The browser lane runs `npm ci`, installs Chromium, and executes `npm run test:browser`. Its compact
suite covers all seven workspaces, successful default calculations, TEM indexing, EBSD pattern
simulation, injected service failure surfacing, browser/page errors, and the narrow responsive
layout. Playwright reports, screenshots, traces, and `node_modules/` are ignored regenerable
output.

**Frontend behaviour is asserted in the browser lane, not by reading the source.** Before that lane
existed, several invariants of the shared workbench were pinned in Python by matching strings in
the JavaScript and CSS. Those tests pass while saying nothing about what the page does, and they
break on a rename that changed nothing, so any claim that can be observed at runtime — a table
that caps its rows, a legend that keeps focus, a theme that survives a reload, a layout that does
not overflow — belongs in `tests/browser/workbench.spec.js`.

What stays in Python is the class of claim no running page can demonstrate, because each is about
what the source does **not** contain: that nothing in the frontend reaches the network, that only
one module writes a file, that the browser performs no crystallography, that a gallery is read
from the manifest instead of hard-coded, and that a shared drawing exists once rather than in two
copies. Those live in `tests/unit/test_app_server.py::TestFrontendIsSelfContained`.

The base lane is the default contributor environment. The full scientific lane is the controlling
environment for claims that depend on optional scientific packages such as `pymatgen`, ORIX,
KikuchiPy, PyEBSDIndex, or diffsims.

## Stable Feature Exit Criteria

A stable feature is not complete without:

- theory documentation
- implementation documentation
- validation note
- benchmark fixture or explicit placeholder
- deterministic automated tests
- human-auditable automated test documentation for major formulas, conventions, or workflows
- example workflow

For pinned phase fixtures, deterministic repository hygiene also includes the catalog digests in
`fixtures/phases/catalog.json`. When those hashes must be refreshed, use
`python scripts/regenerate_phase_fixture_catalog_hashes.py`; the script rewrites only the digest
fields in catalog order with stable JSON formatting so `python scripts/check_repo_integrity.py`
remains reproducible across contributors and CI.

## Scientific Validation Policy

- MTEX is the floor for relevant validation.
- Parity is recorded in `mtex_parity_matrix.md`.
- The parity ledger may use `foundational` when PyTex has a correct base implementation but not yet full behavioral parity.
- Non-applicability requires explanation, not omission.
- PyTex must also cover cases MTEX does not, especially provenance, interoperability, and explicit convention handling.
- Numerical tolerances and benchmark governance are centralized in `../standards/benchmark_and_tolerance_governance.md`.

## Human-Auditable Automated Test Documentation

Important tests should be readable by domain experts who do not want to reverse-engineer the
implementation first.

- The Sphinx validation surface must include documented test cases for major formulas, conversions, and conventions.
- Each documented test case should identify the code surface, the authoritative reference, the governing formula, at least one worked example, the expected automated assertion, and the last verified code output.
- For formula-heavy pathways, the documented case should include a domain-audit table with at least: quantity, source-derived expected value, current code output, and interpretation.
- When reference notation and PyTex notation differ, the documented case should state the mismatch explicitly instead of silently rewriting the source into PyTex terminology.
- When current code output differs from the most obvious textbook expression only by mapping direction, transpose, basis choice, or another convention issue, the documentation should explain that distinction directly.
- When a future task changes a cited numerical pathway, the corresponding test documentation should be updated in the same change set.
- The working reference corpus for such documentation is indexed in `references/reference_index.md`, and future tasks should consult `references/formulation_summary.md` before introducing new formulations or examples.

## External-Baseline Policy Beyond MTEX

MTEX is not the only validation authority PyTex needs.

- Texture and EBSD:
  MTEX remains the validation floor where categories overlap.
- Structure import and CIF semantics:
  Validation must be anchored to IUCr and International Tables semantics, with parser behavior checked against documented structure-library expectations.
- Diffraction geometry and kinematic workflows:
  Validation must be tracked in `diffraction_validation_matrix.md` through literature-backed checks, geometry invariants, and future adapter or external-tool comparisons.
- Powder XRD, SAED, and crystal-visualization workflows:
  Validation must cover geometry and unit invariants, deterministic style handling, and clear statement of which intensity and rendering choices are pedagogical approximations rather than full physical models.
- Stable plotting and texture-inspection workflows:
  Validation must be tracked in `plotting_validation_matrix.md` through semantic input checks, deterministic builder coverage, structural figure-property assertions, and future parity-oriented comparisons when scientifically justified.
- XRDML texture import:
  Validation must combine at least one pinned real vendor-style XML fixture with deterministic synthetic inversion cases so import semantics and reconstruction semantics can be audited separately.
- Open legacy pole-figure formats:
  Validation may use public multi-material `PPF` or `EPF` exercise datasets through external acquisition scripts when redistribution terms are unclear, but the provenance, format semantics, and non-bundled status must be documented explicitly.
- Future phase-transformation workflows:
  Validation must be anchored to literature-backed orientation-relationship and variant-generation references, not only to tool parity.
- FIB lamella planning (`pytex.fib`):
  **There is no MTEX equivalent of this workflow, so MTEX parity is not available as the validation floor.** The substitute lanes, in descending order of strength, are analytic cases with closed-form residuals (0, 90 and a constructed 12.5 degrees to 1e-9), an orientation-convention test that fails under the transposed matrix, symmetry invariance, frame round trips, registration round trips, a cross-check against `pytex.tem.navigation.plan_tilt_to_zone_axis`, mounting-rotation arcs against their closed form on an asymmetric envelope, footprint placement against a hand-computed rectangle, golden `describe()` prose, and the workbench panel under Playwright (`tests/unit/test_fib_*.py`, `tests/unit/test_app_fib_lamella.py`, `tests/browser/`). A real-instrument case — a lamella cut from a known EBSD scan with its achieved TEM tilt recorded — needs maintainer data; until it exists the chain is reported as unvalidated against a real instrument in the foundation document and in every `describe()`.

## Current Review Note

The repository now has passing integrity checks, tests, docs builds, and a passing full
scientific lane for the immediate roadmap surface, but validation breadth is still uneven:

- texture and EBSD have explicit MTEX-backed ledgers
- texture now includes both explicit dictionary inversion and a first harmonic PF-to-ODF reconstruction path, but higher-order external parity and correction workflows remain ahead
- structure import now has a hash-pinned fixture corpus, manifest-backed audit workflow, and default test-suite coverage, but broader IUCr-style external baselines are still ahead
- diffraction now has pinned open-source external baselines for one powder XRD workflow family and one SAED workflow family across `ni_fcc` and `fe_bcc`, but broader material and orientation coverage remains ahead
- plotting now has structural validation coverage for the highest-value runtime surfaces, but external visual-parity work remains ahead
- XRDML import now has a pinned open-source regression fixture plus synthetic ODF-inversion coverage, but broader vendor and correction-workflow coverage remains ahead
- phase transformation now has a dedicated manifest schema, benchmark identity, validation ledger, and experimental parent-candidate scoring surface, but literature breadth and full reconstruction workflows remain ahead
- the priority teaching notebooks now smoke-execute in the default suite, but the full notebook atlas still follows a lighter validation path than the primary roadmap sequence

The main quality-gap question is therefore no longer whether the repo can build and test at all, or
whether the pymatgen-backed paths execute end to end -- since 0.5.0 they execute in every lane. The remaining question is how far
the current evidence justifies broader scientific claims for structure import, diffraction,
transformation, and interoperability.

## References

### Normative

- <a href="mtex_parity_matrix.html">MTEX Parity Matrix</a>
- <a href="diffraction_validation_matrix.html">Diffraction Validation Matrix</a>
- <a href="structure_validation_matrix.html">Structure Validation Matrix</a>
- <a href="plotting_validation_matrix.html">Plotting Validation Matrix</a>
- <a href="phase_transformation_validation_matrix.html">Phase Transformation Validation Matrix</a>
- <a href="automated_test_cases.html">Automated Test Cases</a>
- <a href="../standards/reference_canon.html">Reference Canon</a>

### Informative

- <a href="../site/theory/validation_program.md">Validation Program</a>
