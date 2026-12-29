# Agent Handoff Protocol

This protocol governs how several agents (Claude, Codex, others) and human contributors share
long-horizon work in this repository, starting with the
[best-in-class quality program](quality_program_2027.md). It adds to `AGENTS.md` and
[working_process.md](working_process.md) and does not relax them. Where they differ, `AGENTS.md`
wins.

The design goal: any agent can stop at any moment, and any other agent can resume, using only
`git log`, the roadmap's work-package (WP) register and the ledger, with no chat history and no
direct communication between agents.

## 1. Sources of truth

| Question | Where the answer lives |
| --- | --- |
| What is the plan, and who holds which WP? | [quality_program_2027.md](quality_program_2027.md), the work-package register |
| What happened in each session, with evidence? | [active_task_progress.md](active_task_progress.md), the program's entry |
| What are the numbers? | `python scripts/quality_metrics.py`; the ratchet baseline [quality_baseline.json](quality_baseline.json) |
| Which public names must survive? | [public_api_snapshot.json](public_api_snapshot.json) |
| What exactly changed? | `git log` on `main`; commit subjects carry the WP ID |

Chat transcripts, local notes and uncommitted files are not sources of truth. A decision that
matters to the next agent goes into the ledger or the roadmap, in a commit.

## 2. Starting a session

1. `git fetch origin && git pull --rebase --autostash origin main` (cardinal rule 1).
2. Read the register and the last two ledger entries of the program. Check `git log --oneline -20`
   for commits by the other agent since your last session.
3. Run `python scripts/quality_metrics.py` and `python -m pytest -q -p no:cacheprovider
   tests/unit/test_quality_ratchets.py`. If the ratchets fail on a clean `main`, the last writer
   left them red. Record it in the ledger, fix it first if it is in your area, otherwise tell the
   owner in the ledger and do not build on top of it.
4. Resume your own claimed WP, or claim a new one (§3).

## 3. Claiming a work package

- **Claim before you work.** Edit the WP's row to `claimed <agent> <YYYY-MM-DD>` and add a ledger
  line with the goal and plan. Commit with the subject `[<WP>] Claim: <title>` and push at once.
  If the push is rejected, pull and look again: if the other agent claimed the WP first, pick
  another one.
- **One WP in progress per agent, at most two claimed.** Finish or release one before taking a third.
- **Respect dependencies.** Do not claim a WP whose `Depends on` entries are not `done`, unless you
  hold those too.
- **Stale claims.** A claim with no commit naming its WP for 72 hours may be taken over. Write
  `reclaimed from <agent>: no activity since <date>` in the ledger, then claim it as usual. Read
  the previous holder's handoff note first and continue from it. Do not restart.
- **Releasing.** To give a WP up, set the row back to `open`, write a handoff note (§8) and push.

## 4. File scope and shared files

- Each WP lists the files it may change beyond tests, docs and the ledger. Changing a file that
  belongs to another agent's claimed WP needs a ledger note explaining why and a minimal diff. A
  bug found in someone else's area is recorded in the ledger for its holder, not fixed in passing
  (unless the owner said otherwise).
- **Shared files** are edited by everyone. Keep these edits small so rebases merge:
  - `CHANGELOG.md`: add bullets; never rewrite another agent's bullets.
  - `active_task_progress.md`: add your own sub-entry under the program; never edit another
    agent's.
  - The roadmap register: change only the rows you hold, plus the scoreboard (add rows only).
  - `quality_baseline.json`: lower ceilings and remove entries only, always by
    `python scripts/quality_metrics.py --write-baseline`, which never loosens a ceiling. On a
    rebase conflict, take either side and rerun the script.
  - `public_api_snapshot.json`: regenerate with `--write-api-snapshot` after adding public names.
    A conflict is resolved the same way.
  - `pyproject.toml`: one logical change per commit.
- New files are preferred to large edits of shared modules. That is also how the module-size
  ratchet wants code to grow.

## 5. The working loop

For each step of a WP:

1. **Characterize.** Before moving or rewriting code, make sure a test pins its current behaviour
   (inputs to outputs, including error cases). Add one if not, and commit it first if the step is
   large.
2. **Change.** Behaviour-preserving refactors and bug fixes go in separate commits. A bug fix comes
   with a test that fails before it, run and seen to fail.
3. **Verify.** Run `ruff check <paths>`, `mypy src`, `python scripts/check_repo_integrity.py`,
   the ratchet tests and the targeted tests for what you touched (`AGENTS.md`, "Tests"). After
   moving code, also run the tests of every module that imports it (`grep -rn "from pytex.<module>"`).
4. **Measure.** Run `python scripts/quality_metrics.py` and lower the baseline
   (`--write-baseline`) if debt fell.
5. **Record.** Add a ledger sub-entry for the step (§7) and update the register row.
6. **Land.** Fetch, rebase, rerun the affected tests if anything came in, commit with explicit
   paths, push. An unpushed step does not exist.

## 6. Commit messages

```
[Q3.2] Split locate_stress_peak into peak search and refinement

Why the change was needed, what moved where, and what is unchanged.
Evidence: lanes run and their counts; metric before -> after.

<attribution trailers required by the agent's own instructions>
```

The WP ID in brackets starts every commit of a WP, so `git log --grep '\[Q3.2\]'` lists the WP's
history. Commits outside the program carry no tag.

## 7. Evidence standard

A ledger entry or commit message states:

- the exact commands run and their counts (`412 passed, 3 skipped`);
- each skip and why it was skipped;
- the metric before and after (`above C15: 37 -> 35`; for coverage, `module 63% -> 91%`);
- anything not run, with the reason (`full suite not run: targeted step`).

Never report a check you did not run. Never weaken, skip, delete or `xfail` a test to make a step
green. A test that encodes wrong science is fixed with a cited reason in the commit message.

## 8. Handoff note

Write this at the end of every session that leaves a WP unfinished. It goes under the WP's ledger
sub-entry:

```
Handoff (<agent>, <date>, at <commit>):
- State: <what works now; what is half-done and where>
- Done this session: <commits>
- Evidence: <lanes and counts; metrics before -> after>
- Not done / known gaps: <...>
- Next exact step: <file, function, command>
- Traps: <anything surprising: flaky tests, slow lanes, design decisions not to undo>
```

A WP left with uncommitted work is a protocol violation. Commit a characterization test or a
documented partial state that passes its tests instead (working_process.md, "Commit and push
cadence").

## 9. Refactoring rules

- **Import paths.** Split a large module into private sibling parts behind a facade, the way
  Q4.1-Q4.3 split `core/transformation.py` (`core/_or_*`), `core/orientation.py`
  (`core/_orientation_*`) and `ebsd/models.py` (`ebsd/_map_*`, `ebsd/_crystal_map.py`). The
  facade keeps the module docstring, imports every public name and declares a sorted `__all__`,
  so autodoc and the API snapshot keep seeing the same surface; run
  `python scripts/quality_metrics.py --write-api-snapshot` (it only adds) and
  `test_public_import_paths_survive_refactoring` must pass. Pickled or JSON-serialized type names
  (`contracts.py`) must still resolve, so run `test_json_contracts.py`. Parts import earlier parts
  at module level; a later part is imported under `TYPE_CHECKING` for annotations, or locally
  inside the one function that needs it at run time. Never import a facade from its own parts.
- **Modules that act when imported.** A workbench service registers its operations and examples
  when it runs, and examples keep the order they were registered in (the manifest and the command
  palette list them that way). Its facade therefore imports every part, and keeps re-exporting,
  as `name as name`, every private name other modules import from it, so importing one of those
  modules still runs the whole service first (Q4.6 `app/services/variants.py`). Compare the
  manifest and every example's result before and after the split.
- **What a split moves with it.** Code that imported a private name from the old module now
  imports it from its part (`mypy src` finds every one), except from a module that acts when
  imported (above). A `monkeypatch.setattr(module, "_NAME",
  ...)` must patch the part that reads the name, or it silently stops having an effect: the
  import rewrite cannot see these, so grep for `setattr(` in the tests. A baseline complexity
  entry is keyed by file, so rename the key of a function that moved, at the same ceiling;
  `--write-baseline` keeps only keys it already knows. When the module-size ratchet refuses an
  in-place split, move the extracted family, with the leaf helpers it shares, to a private
  sibling so the import runs one way (Q3.1 `ebsd/_map_topology.py`, Q3.4 `app/services/_xrd_stages.py`).
- **Tools.** `scripts/refactoring/` holds what Q3.3-Q4.3 used, each checked by
  `tests/unit/test_refactoring_tools.py`:
  - `split_module` splits a module into private parts behind a facade from a JSON spec of line
    ranges, moving code verbatim (comments travel with the definition below them), and adds the
    `TYPE_CHECKING` and local imports a back reference needs. It refuses a module-level use of a
    later part. For a module that acts when imported, `import_parts` makes the facade import
    every part and `facade_private` re-exports the private names other modules use. The facade
    keeps the source's `__all__` exactly as declared (a public name it leaves out is re-exported
    as `name as name`), and a file-level `# ruff: noqa: CODES` goes only to the parts ruff still
    flags.
  - `extract_family` moves a family of definitions to a new private sibling and imports them back;
    it refuses a family that needs, at run time, a name that stays behind.
  - `record_calls` is a pytest plugin that records a digest of what the named functions and
    methods return, raise and draw (and, for a method, the instance it leaves), on the old tree and
    on the new one; `compare` lists the tests that differ. Its docstring gives the commands. Record
    both trees at the same path, one after the other, with the same `--basetemp`: put the old
    `src` in place (`git archive <ref> src`), record, restore, record. A tree elsewhere finds its
    fixtures elsewhere and records different paths. For code whose dict order or error text
    reaches the user, record with `RECORD_KEY_ORDER=1` and the same `PYTHONHASHSEED`, mask what a
    run makes up (`RECORD_MASK_TIMES=1`, `RECORD_MASK=<regex>` for `tempfile` names), and keep the
    texts (`RECORD_TEXT=1`) so `compare` shows where a call departs. Run the old tree against
    itself first: the comparison counts only once that gives 0 differences (Q3.5).
- **Verifying on a frozen copy.** To keep working while a long check runs, copy the tree
  (`cp -a`) and run the check there with `PYTHONPATH=<copy>/src:<copy>`. pytest's own
  `pythonpath` covers the test process, but a subprocess or a Jupyter kernel (Sphinx executes the
  tutorial notebooks) otherwise imports `pytex` from the live tree through the editable install,
  and reports the state of whatever you are editing there (Q4.7).
- **No behaviour drift.** A refactor commit changes no numerical output. Worked examples
  (`python scripts/generate_worked_examples.py`, then `test_worked_examples.py`) and the generated
  galleries must come out byte-identical. If they do not, the refactor changed behaviour.
- **Generated docs.** Regenerate the class-model atlas (`python scripts/generate_class_model_figures.py`)
  and commit the figures with the move. Update `docs/site/api/` pages that name module paths.
  A constant's `#:` doc comment moves into the part with it; `docs/site/conf.py` lends it back to
  the facade that declares the name in `__all__`. Sphinx does not warn when an object drops out
  of the reference, so compare the documented objects of the built site before and after a split
  (Q4.8 found five missing that way).
- **Complexity.** Split a complex function into named steps that each do one thing. Do not hide
  the branching in lookup tables that make the logic harder to read. The goal is a reader who can
  check each step against the science.

## 10. Writing tests and sanity checks

- **Independent expected values.** Use analytic identities, cited tables (International Tables,
  Kirkland, Williams and Carter), or an independent implementation (orix, pymatgen, spglib, MTEX
  fixtures). Never use the program's own earlier output.
- **Property tests.** Use Hypothesis. The default profile is deterministic (`tests/conftest.py`).
  Explore with `HYPOTHESIS_PROFILE=explore`, then pin any failure as an `@example`. Keep
  `max_examples` modest so the suite stays fast, and give strategies scientific bounds (unit
  quaternions, non-degenerate cells).
- **Sanity checks in the code.** Validate at construction time with a clear `ValueError` (finite
  values, shapes, unit norms, frame agreement), not with downstream asserts. Each check gets a test
  that triggers it.
- **Speed.** A unit test should take under a second. Mark anything longer than about 5 s
  `@pytest.mark.slow` once Q7.1 defines the marker. Close matplotlib figures (the autouse fixture
  does this).

## 11. Disagreements and escalation

- Never revert or rewrite another agent's commit. If it breaks something, record the failure with
  evidence in the ledger and fix forward in its holder's area only with a note, or leave it for the
  holder.
- Design disagreements (an API shape, a convention, a target) go into the roadmap's "Owner
  decisions and actions" list with both positions. Work on something else until the owner decides.
- If a project rule and a cardinal rule genuinely conflict, stop and ask the owner (`AGENTS.md`).

## 12. Ending the program

When every WP is `done`, or has an owner-approved exception, the Q11 holder runs the full
acceptance (full suite, CI on request, Sphinx, browser lane). The other agent audits independently.
The closing report goes in the roadmap: final metrics against the targets, what remains, and what to
watch. The ratchets stay in place after the program ends.
