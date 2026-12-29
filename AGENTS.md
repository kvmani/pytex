# AGENTS.md

This file defines how automation agents (Codex, Claude, Gemini, …) and human contributors must
work in the PyTex repository; it is the only root agent-instruction file (`references/AGENTS.md`
adds rules for work that uses the reference corpus).

PyTex is not a throwaway prototype. It is being built as a long-horizon scientific software library for crystallographic texture and diffraction, with equal support for research and teaching.

## Project Mandate

- Build a pure-Python-first, GPL-compatible texture and diffraction library.
- Treat the canonical crystallographic data model as a first-class product surface.
- Treat orientation-relationship analysis as the flagship capability; when priorities compete
  within a horizon, OR-analysis work per the OR foundation document takes precedence.
- Keep research-grade rigor and teaching-grade clarity in the same repo.
- Use external libraries through adapters where practical, but do not leak their raw domain semantics into PyTex public APIs.

## Cardinal rules (owner-mandated, every repository)

1. **Fetch before you change anything.** Start every task with
   `git fetch origin && git pull --rebase --autostash origin main`. Several people and agents push
   to this repository; never build on a stale checkout.
2. **Work on `main` only.** Commit and push directly to `main` unless the owner names another
   branch for the task. No feature branches or pull requests by default. Fetch again before
   pushing; if the push is rejected, `git pull --rebase origin main`, rerun the affected tests,
   then push. Never force-push or rewrite published history.
3. **Keep the progress ledger current:** [`docs/development/active_task_progress.md`](docs/development/active_task_progress.md). Before coding, add (or claim)
   the task entry: goal, plan, who is working on it, date. After each meaningful step record what
   was done, the commit, test evidence, decisions, blockers and the next step. Commit the ledger
   with the work it describes. A new session must be able to resume from the ledger and git
   history alone, without the chat that started the work.
4. **Targeted tests for ordinary changes.** Run only the tests that cover what you touched (see
   [Tests](#tests)). Run the full suite only when preparing a release or when the owner asks.
5. **CI runs only on request.** GitHub Actions workflows start by `workflow_dispatch` only;
   tag-triggered release workflows are the single exception. Never add push, pull-request or
   schedule triggers, and never start a workflow unless the owner asks.
6. **Be honest.** Never report a check as passed unless you ran it and saw it pass; record skipped
   checks and the reason. Never weaken, skip or delete a test to make it pass.
7. **Keep git clean.** Commit sources and canonical assets only: no secrets, real personal data,
   virtual environments, caches, logs or build output.

The cardinal rules decide *how work is done* (sync, branch, ledger, test scope, CI). The project
rules in this file decide *what this repository must achieve and protect*; nothing generic here
relaxes them. If a project rule and a cardinal rule genuinely conflict, stop and ask the owner.

## Platform membership

This repository is a member of the Office Scientific Tools platform and follows the
[Platform Vision and Engineering Governance](https://github.com/kvmani/ml_server/blob/main/docs/PLATFORM_VISION_AND_GOVERNANCE.md)
(`kvmani/ml_server`, `docs/PLATFORM_VISION_AND_GOVERNANCE.md`). Local rules in this file stay
authoritative for this repository's scientific, testing, safety and documentation requirements;
where a local rule is stricter, it applies. In practice: stay independently deployable (no
dependency on `ml_server`), keep the health endpoint and the reported version truthful, stage
explicit paths when committing so unrelated work is never swept in, and record a goal that spans
several repositories in a coordinating ledger under `ml_server/docs/development/` as well.
Read the governance document when a task touches a shared contract (health, version, catalog,
feedback, URLs), a release, or another repository.

## Non-Negotiable Rules

- **Cardinal rule — the repository holds sources and canonical assets only.**
  Nothing that a command in this repository can regenerate is committed, unless it is a canonical
  asset that documentation, tests, manifests, or pinned baselines actually reference. Build output,
  caches, notebook outputs, local inspection renders, scratch files, and generated reports are
  excluded in `.gitignore` before or alongside the change that creates them. See
  [Repository content](docs/development/working_process.md#repository-content-sources-and-canonical-assets-only) for the full test and
  the enforcement.
- **Cardinal rule — every goal is resumable and every substantial step is landed on `main`.**
  No task may exist only in an agent's head or in an uncommitted worktree. Concretely, for every
  goal or multi-step task: maintain the progress ledger described under
  [Durable progress and resumability](docs/development/working_process.md#durable-progress-and-resumability), and `git commit` and
  `git push` to `main` after each substantial increment — not only at the end. An interruption at
  any moment must leave the repository in a state a later session can resume from by reading the
  ledger and the git history alone. This rule outranks tidiness preferences such as saving up a
  single large commit. See [Commit and push cadence](docs/development/working_process.md#commit-and-push-cadence).
- Sphinx is the primary browsable and searchable documentation surface.
- MyST Markdown under `docs/site/theory/` is the canonical source for major scientific notes, so
  every derivation renders on the Sphinx site and a PDF comes from `sphinx -b latexpdf`. There is
  no second, LaTeX-only representation to keep in step.
- Stable public numerical surfaces must be documented with executable worked examples whose outputs
  are computed live from the code and checked against cited reference values. Documentation numbers
  must not be hand-transcribed. See `docs/standards/executable_examples.md`.
- Every documented method must explain its purpose, when and where to use it, its expected inputs,
  and its expected outputs, with at least one computed example for verifiable numerical behavior.
- Nomenclature and symbols are governed by one registry
  (`docs/standards/terminology_and_symbol_registry.md`); new symbols must be registered before use.
- Crystallographic notation is written the way the international literature writes it, and is
  produced by `pytex.core.notation` alone — never formatted inline. In particular: reciprocal
  **basis vectors and reciprocal-frame axis labels carry the star** ($a^{*}, b^{*}, c^{*}$), while Miller
  indices do not (they are already reciprocal-basis components); a symmetry family takes
  $\{hkl\}$ / $\langle uvw \rangle$ and a specific plane or direction takes $(hkl)$ / $[uvw]$; negative indices
  are overbarred in publication-facing output. See
  `docs/standards/notation_and_conventions.md`.
- **Cardinal rule - a form asks for everything it needs on one screen, and no control is
  wider than its value.** Screen real estate is a scientific resource: a user who must scroll a
  control rail to discover what else an operation wants cannot see the inputs as one statement,
  and cannot check them before pressing the button. Three obligations follow, and all three are
  declared on the parameter so one renderer applies them everywhere:
  - **Width is declared, in characters of content.** A `[uvw]` box holds three characters and is
    given three; a bounded number derives a short box from its own bounds. Nothing is allotted the
    full rail because nobody said otherwise. See `FIELD_WIDTHS` in `pytex.app.registry`.
  - **A label that has a symbol shows the symbol.** `phi1` is written as the registry writes it,
    and the three Bunge angles then fit on one line where the words needed three. The words
    survive as the accessible name, the tooltip and the text of every error - compactness is never
    bought by making a form unreadable to a newcomer or to a screen reader.
  - **Quantities entered together are laid out together**, via the parameter's `row`, and every
    mandatory input is reachable without opening a disclosure.
  Enforced by `tests/unit/test_app_manifest.py`, so this is checked rather than remembered.
- Symbols shown to a user are produced by `pytex.core.symbols` alone, never typed inline - in
  Python, in JavaScript, or in a figure label. The module is the machine-readable half of
  `docs/standards/terminology_and_symbol_registry.md`, and an unregistered name is a
  construction-time error.
- Publication-quality SVG figures are mandatory where reference frames, geometry, or conventions matter.
- Canonical architecture, process-flow, validation, workflow, and teaching diagrams must follow the
  central visualization style guide.
- MTEX parity is the validation floor for relevant functionality, not the ceiling.
- Major scientific docs must cite normative sources explicitly.
- The preferred source hierarchy is: IUCr and International Tables, other formal standards, canonical textbooks, peer-reviewed papers, maintained tool documentation, then vendor notes.
- No stable public API may rely on naked arrays when frame, symmetry, or basis meaning would be ambiguous.
- No subsystem may define its own private frame or symmetry model.
- Stable features are incomplete until docs, figures, tests, and validation notes all exist.
- Stable terminology and symbol meaning must be fixed centrally and reused across docs, theory notes, notebooks, code explanations, and figures.
- Correctness, provenance, and interpretability take priority over premature optimization.
- Stable report and result objects must be explainable: they carry a `describe()` surface
  producing convention-explicit, citation-backed scientific prose, tested like any other output.
  See the explainable-results doctrine in
  `docs/roadmap/critical_review_and_development_guide.md`.
- New test or runtime warnings are defects; matplotlib figures opened by tests must be closed;
  measured coverage must not decrease.
- Where a literature convention exists (variant numbering, axis/angle representatives, section
  conventions), conform and pin it in tests, or document the deviation explicitly.
- Construction-time invariant checks are preferred over downstream error recovery.
- Any stable workflow that crosses a tool boundary must eventually have a machine-readable manifest and schema.

## Continuous Integration Platforms

CI runs on **Linux (Ubuntu) and Windows only**. macOS runners are excluded by the maintainer's
decision (2026-09-19): no job in `.github/workflows/` may use a `macos-*` runner, a `macos` matrix
entry, or any other way of scheduling work on macOS, and a failure that reproduces only on macOS
does not block a change. PyTex remains installable and usable on macOS, and a contributor may run
the suite there locally; the rule concerns the CI matrix only. `tests/unit/test_ci_policy.py`
enforces it, so this is checked rather than remembered. Adding a macOS runner requires the
maintainer to reverse this decision explicitly, and that change must update this section, the test
and `docs/testing/strategy.md` together.

CI is also **started by hand only**, by the maintainer's decision (2026-10-29): `ci.yml` is
triggered by `workflow_dispatch` alone, and no push, pull request or schedule may start it. Run it
from the repository's Actions tab ("Run workflow") when a change needs the hosted gate, and always
before tagging a release. Per commit, run `ruff`, `mypy` and the
targeted tests for what changed (see [Tests](#tests)); the full local base lane (`ruff`, `mypy`,
`pytest`) runs before a release or when the maintainer asks.
The release workflow (`release.yml`) runs when a `v*` tag is pushed, because pushing a
tag is itself the deliberate manual act of releasing, or when it is started by hand on `main` with
the `version` to release; it then checks the version literal and the CHANGELOG section, creates
the tag on that commit and publishes the Release. The second form is how an agent in a cloud
session releases on the maintainer's request, since it can start a workflow but not push a tag
(procedure: `ml_server_deploy/RELEASING.md`). `tests/unit/test_ci_policy.py` enforces both rules.

## Engineering Priorities

1. correctness
2. traceability
3. maintainability
4. interoperability
5. speed

Speed matters, but only after semantics are explicit and scientifically defensible.

## Tests

```bash
python -m pip install -e '.[dev,docs]'
python scripts/check_repo_integrity.py           # any added, moved or generated file
ruff check <paths> && mypy src                   # every commit
python -m pytest tests/unit/test_<area>*.py      # targeted: the tests for what you changed
python scripts/generate_worked_examples.py       # a worked example or its surface changed
python scripts/quality_metrics.py                # quality-program metrics; ratchets: tests/unit/test_quality_ratchets.py
python -m pytest                                 # full base lane: release or on request
npm run test:browser                             # browser lane: workbench UI changes, release
```

Unit tests are named after the subsystem they cover (`tests/unit/test_app_*.py` for the workbench
service layer, `test_xrd_*`, `test_or_*`, `test_kikuchi_*`, `test_tem_*`, `test_fib_*`,
`test_texture_*`, `test_plotting_*`, …); start with those matching the modules you touched, plus
`tests/unit/test_documentation_policy.py`, `test_ci_policy.py` and `test_repo_integrity.py` for
changes to governing docs, workflows or repository layout, and `tests/unit/test_worked_examples.py`
for anything with a worked example in `worked_examples/`. `tests/parity/` and `tests/integration/`
cover MTEX/VESTA parity and cross-module workflows when an algorithm they exercise changes.

## Anti-Goals

- Do not chase feature breadth before the core data model is coherent.
- Do not bury frame conventions in comments or hidden helper code.
- Do not create silent import-time coupling to heavy optional scientific stacks.
- Do not claim scientific equivalence to MTEX, ORIX, KikuchiPy, or other tools without tests or validation notes.

## Map — read on demand

Read the closest authoritative document for the task, not all of them. If implementation choices
conflict with these documents, stop and reconcile the conflict before continuing.

| Need | Read |
| --- | --- |
| Mission and scope | `mission.md`, `specifications.md` |
| Current priorities, quality bars, explainable-results doctrine | `docs/roadmap/critical_review_and_development_guide.md` |
| OR-analysis flagship program | `docs/architecture/orientation_relationship_analysis_foundation.md` |
| Documentation index | `docs/README.md` |
| Architecture and canonical data model | `docs/architecture/overview.md`, `docs/architecture/canonical_data_model.md` |
| Repository shape, progress ledger, repository content, commit cadence, before/during coding, touching algorithms, documentation and executable-examples standard | [docs/development/working_process.md](docs/development/working_process.md) |
| Testing strategy and parity matrices | `docs/testing/strategy.md`, `docs/testing/mtex_parity_matrix.md`, `docs/testing/vesta_parity_matrix.md` |
| Governance and development principles | `docs/standards/engineering_governance.md`, `docs/standards/development_principles.md` |
| Notation, terminology and symbols | `docs/standards/notation_and_conventions.md`, `docs/standards/terminology_and_symbol_registry.md` |
| Documentation architecture, docstring contract | `docs/standards/documentation_architecture.md` |
| Executable worked examples | `docs/standards/executable_examples.md` |
| Scientific notes, figures, visualization style | `docs/standards/scientific_notes_and_figures.md`, `docs/standards/visualization_style_guide.md` |
| Data contracts and manifests | `docs/standards/data_contracts_and_manifests.md` |
| Reference corpus rules | `references/AGENTS.md` |
| Current work and history | `docs/development/active_task_progress.md` |
| Best-in-class quality program: roadmap, work-package register, multi-agent handoff protocol, quality ratchets | `docs/development/quality_program_2027.md`, `docs/development/agent_handoff_protocol.md` |
