# Working process (moved from AGENTS.md)

These sections were moved verbatim from the root `AGENTS.md` on 2026-11-23 so that the file every
agent loads stays short; they remain binding, and `AGENTS.md` says when to read them. The only
edits reconcile them with the owner's cardinal rule on test scope (targeted tests per commit, the
full base lane before a release).

## Expected Repository Shape

- `src/pytex/core/`: canonical data model, conventions, and low-level transformations
- `src/pytex/texture/`: PF, IPF, ODF, fibers, and texture-domain behavior
- `src/pytex/ebsd/`: crystal maps, grain workflows, and EBSD-specific semantics
- `src/pytex/diffraction/`: diffraction geometry, stereonets, and simulation-facing models
- `src/pytex/adapters/`: optional bridges to ORIX, KikuchiPy, PyEBSDIndex, pymatgen, diffsims
- `src/pytex/experimental/`: unstable research methods
- `docs/site/`: Sphinx-facing concepts, tutorials, worked examples, workflows, and curated API docs
- `docs/site/examples/`: generated executable-worked-example gallery (do not hand-edit)
- `docs/site/theory/`: canonical scientific notes (theory, algorithms, validation)
- `docs/figures/`: canonical SVG figures
- `worked_examples/`: source of truth for executable worked examples (framework, registry, examples)

## Working Process

### Durable progress and resumability

- For every substantial multi-step task, keep a repository-local running progress note that records
  the objective, decisions, completed work, verification results, current worktree state, and exact
  next actions.
- Update the note throughout the task, especially before long-running verification, commits,
  pushes, or any likely interruption point, so another agent or a later session can resume without
  reconstructing context from chat history.
- Treat resumability as a primary working principle: leave the repository in an intelligible state,
  distinguish completed work from planned work, and record blockers or unverified assumptions
  explicitly.
- Use `docs/development/active_task_progress.md` for the current task unless a more specific tracked
  handoff document already exists. Archive or reset it only after the task is fully verified and its
  durable outcomes have been incorporated into canonical documentation.

### Repository content: sources and canonical assets only

Apply one test before staging any file:

> Can a command in this repository regenerate it? If yes, it is committed **only** if some
> documentation page, test, manifest, or pinned regression baseline refers to it by name.

Everything else stays out of history. History is permanent: an artifact committed once is carried
by every clone forever, even after deletion, so the moment to exclude it is before the first commit,
not after someone notices the repository is slow.

**Committed** — the sources, plus generated files that are genuinely product surface:

- source, tests, documentation, standards, schemas, and worked-example sources
- canonical documentation figures in `docs/figures/`, including generated ones such as the
  reference-frame, algorithm, and class-model SVGs, because pages reference them by name and tests
  compare them byte-for-byte
- generated galleries and fixtures that tests or manifests name, such as `docs/site/examples/` and
  the tracked parity fixture inputs
- small pinned regression baselines that a test loads

**Never committed** — regenerable output, machine-local state, and working scratch:

- build output: `docs/_build/`, `docs/site/_build/`, `dist/`, `build/`, `*.egg-info/`, doctrees
- caches: `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `.jupyter_cache/`,
  `.hypothesis/`, coverage data
- **notebook outputs and execution counts.** `.ipynb` files are hand-authored and committed with
  every cell cleared; the Sphinx build executes them, which is a stronger guarantee than a stored
  result. Enforced by `tests/unit/test_notebooks.py`. See the notebook rule under
  [Documentation And Executable-Examples Standard](#documentation-and-executable-examples-standard).
- local inspection and demo renders: `output/`, `outputs/`, `inspection_outputs/`,
  `reports/inspection/`, scratch HTML preview pages
- run artifacts: logs, `*.tmp`, `*.bak`, benchmark scratch results, editor and OS files
- reference PDFs. `references/*.pdf` is a local working library; cite by DOI in
  `references/reference_index.md` instead.

Two obligations follow, and they are part of the implementation task, not cleanup afterwards:

1. Add the `.gitignore` entry **before or in** the commit that first produces the artifact.
2. Stage by explicit path, never `git add -A` or `git add <dir>`, so an unignored stray cannot ride
   along unnoticed. See [Commit and push cadence](#commit-and-push-cadence).

`scripts/check_repo_integrity.py` fails on tracked files matching the excluded categories, and
`tests/unit/test_repo_integrity.py` runs it in the base lane, so this rule is checked rather than
remembered.

### Commit and push cadence

- Commit and push to `main` after each substantial increment of a task, not once at the end. A
  substantial increment is any self-consistent unit that leaves its targeted tests green: a new public
  surface with its tests, a completed refactor, a documentation or contract update, a bug fix.
- Before each such commit, update the progress ledger in the same commit, so the ledger and the
  code never disagree about what is done.
- Every commit must leave the repository working: `ruff` and `mypy` clean and the targeted tests
  for what changed green; the full base lane (`ruff`, `mypy`, `pytest`) runs before a release or
  when the maintainer asks (owner's rule, 2026-11-23). A commit that knowingly breaks the suite is a
  defect; if work must be checkpointed mid-flight,
  land it behind a test that documents the current partial state rather than a failing one.
- Stage by explicit path. Never `git add -A` or `git add <dir>`: the working tree routinely holds
  unrelated work in progress, and sweeping it into an unrelated commit destroys the resumability
  this section exists to guarantee.
- Push after committing. An unpushed commit is not durable progress — a lost machine loses the
  work, and no other session can resume from it.
- When a task ends or is abandoned, say so explicitly in the ledger and commit that statement, so
  the next session does not have to infer intent from a silent worktree.

### Before coding

- Read the closest authoritative docs for the affected subsystem.
- Confirm whether the task changes:
  - scientific semantics
  - public APIs
  - documentation standards
  - validation or test obligations
  - figure or notation requirements
- Prefer expanding the shared core model over encoding one-off conversions locally.

### During coding

- Keep public types explicit and strongly named.
- Prefer immutable metadata objects and contiguous NumPy-backed arrays for vectorized data.
- Write numerical routines as highly vectorized array operations (NumPy `einsum`/broadcasting, SciPy batch primitives); avoid Python per-element loops on the hot path. SciPy is a core dependency for linear algebra, optimization, spatial queries, and special functions. See `docs/standards/development_principles.md` principle 9a.
- Add tests with implementation, not afterward.
- For any stable public numerical surface, add or update an executable worked example in
  `worked_examples/`, regenerate the gallery with `python scripts/generate_worked_examples.py`, and
  keep `tests/unit/test_worked_examples.py` green. The example's expected value must have independent
  provenance (analytic identity or cited standard), never a copied prior program output.
- Update docs when behavior, conventions, or surface area changes — including `docs/README.md`
  (the index must stay complete) and any foundation document whose claims the change affects;
  stale foundational claims are treated as defects.
- Give new stable report objects a `describe()` method per the explainable-results doctrine, and
  keep JSON contracts and `describe()` in lockstep.
- Add or update cross-links when a page relies on terms, conventions, or workflows defined elsewhere in the docs.
- Add local module indexes or README files when a subsystem grows enough to need them.
- Treat repository artifact hygiene as part of the implementation task, per the cardinal rule in
  [Repository content](#repository-content-sources-and-canonical-assets-only): exclude generated
  outputs, local inspection assets, caches, build products, screenshots, notebook checkpoints, and
  benchmark scratch files in `.gitignore` before or alongside the change that creates them, and
  commit a generated file only when documentation, tests, manifests, validation workflows, or a
  pinned baseline refers to it by name.
- Runtime plotting validation must prefer structural and semantic assertions over repo-tracked SVG byte baselines. Canonical SVG tracking is reserved for documentation figures in `docs/figures/`, not for routine runtime-regression fixtures.

### When touching algorithms

- Document the theory path in `docs/site/theory/`.
- Record assumptions, normalization rules, and failure modes.
- Record normative and informative citations in the corresponding workflow page and theory note.
- Update `docs/testing/mtex_parity_matrix.md` if the algorithm overlaps MTEX functionality.
- Add benchmark fixtures or explicit placeholders if the benchmark cannot land yet.
- Add a computed worked example that demonstrates the algorithm on a case with a known answer.

## Documentation And Executable-Examples Standard

PyTex documentation is held to a teaching-and-research standard in which every documented surface
answers four questions and, for numerical surfaces, proves the fourth:

1. What does it do (theory, mathematics, and algorithm)?
2. When and where is it used (scenarios, workflows, and the modules/methods involved)?
3. What are the expected inputs and outputs?
4. Does it actually produce the expected output? Demonstrate with an executable worked example whose
   value is computed live from the code and compared with a cited reference value.

The mechanics are fixed centrally:

- Executable worked examples live in `worked_examples/`, are rendered into `docs/site/examples/` by
  `scripts/generate_worked_examples.py`, and are validated by `tests/unit/test_worked_examples.py`.
- Theory and derivations remain in `docs/site/theory/`; interactive narratives remain in the notebook
  tutorials; canonical geometry remains in `docs/figures/` SVGs. Worked examples are the verifiable
  numerical bridge between them, not a replacement.
- **Notebooks are hand-authored and committed without outputs.** There is no generator and no
  execution step: `.ipynb` files under `docs/site/tutorials/notebooks/` are edited directly, like
  any other source file, and every code cell must be committed with its outputs and execution
  count cleared. Outputs are the record of one run on one machine — they make review impossible
  (a one-line change arrives as a wall of changed base64) and add nothing reviewable. The Sphinx
  site executes notebooks itself (`nb_execution_mode = "cache"`, `nb_execution_raise_on_error`),
  so a notebook that no longer runs fails the docs build, which is a stronger guarantee than a
  stored output. `tests/unit/test_notebooks.py` rejects any committed output, execution count, or
  run-specific metadata.
- Nomenclature is governed by `docs/standards/terminology_and_symbol_registry.md`; symbols must be
  registered before use across prose, math, figures, notebooks, worked examples, and docstrings.
- The docstring contract in `docs/standards/documentation_architecture.md` (purpose, when-to-use,
  parameters, returns, cross-references) applies to stable public surfaces; the `angle_*` helpers in
  `pytex.core.miller` are the reference exemplar.
