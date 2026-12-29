# Security Policy

## Supported versions

Security fixes are made on `main` and released in the next version. Only the latest released
minor version receives fixes; older versions are not patched.

## Reporting a vulnerability

Please do **not** open a public issue for a suspected vulnerability. Report it privately through
GitHub: open the repository's **Security** tab and choose **Report a vulnerability** (GitHub
private vulnerability reporting). Include the PyTex version, the platform, the input or request
that triggers the problem, and what an attacker could achieve.

You can expect an acknowledgement within 7 days and an assessment within 30 days. Once a fix is
released, the report is credited in `CHANGELOG.md` unless you ask otherwise.

## Scope

PyTex is a scientific library and a local workbench application. The parts that handle input from
outside the user's own code are:

- **File readers**: CIF, EDAX/TSL `.ang`, Oxford `.ctf`, HDF5 (`.h5`, `.oh5`), XRDML, LaboTex
  `.ppf`/`.epf`, JSON contracts and manifests. A file that crashes the interpreter, exhausts memory
  out of proportion to its size, reads or writes outside the paths it was given, or executes code is
  in scope. XRDML is parsed with the standard-library `xml.etree.ElementTree`, which does not fetch
  external entities; entity-expansion limits come from the bundled expat.
- **The workbench server** (`python -m pytex.app`): it has no authentication and binds
  `127.0.0.1` by default. Binding another interface is an explicit user choice, documented as
  exposing the application to that network. Path traversal, cross-site request forgery against the
  local server, and script injection into rendered reports are in scope.

Wrong scientific results are defects, not vulnerabilities: report them as ordinary issues, with the
input and the expected value and its source.

## Practices

- Every change passes `ruff`, strict `mypy` and its targeted tests; releases pass the full suite on
  Linux and Windows (`AGENTS.md`).
- No secrets, credentials or personal data are committed (`scripts/check_repo_integrity.py`).
- Runtime dependencies are declared with lower bounds in `pyproject.toml`; the release workflow
  builds from a clean checkout of the tagged commit.
