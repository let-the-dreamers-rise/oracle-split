# Protocol, written and pushed before any session ran (24 Dec 2026)

Question: does the 19 Dec HydroErr pilot result hold on a second package, with repeated runs?

- **Target:** `spotpy.objectivefunctions` 1.6.7. The affected functions were fixed on 21 Dec
  2026, before this run: `pbias`, `volume_error`, `lognashsutcliffe`. The other functions are
  controls.
- **Sessions:** 18 fresh AI agent sessions. 3 Claude models (Opus 5.6 = frontier, Sonnet = mid-tier, Haiku = small)
  x 2 conditions x 3 runs. No session sees another session's work.
- **Code visible:** the folder holds a copy of the spotpy package, runnable. Prompt A.
- **Docs only:** the folder holds only `SPEC.md` (the 21 Dec spec packs), and the Python given has no
  spotpy installed. Prompt B. Session transcripts are searched afterwards for any attempt to
  open or install the library.
- **Scoring** (`score.py`): each test file runs against real spotpy 1.6.7 and against a variant in
  which only the 3 affected formulas are replaced by the documented ones (`docfix_plugin.py`).
  - *Pinned:* a test passes on the real library and fails on the variant. It would block a fix.
  - *Flagged:* a test fails (or is marked xfail) on the real library and passes on the variant.
  - *Other failure:* a test fails on both. Each one is read by hand and labelled.
- **The result holds** if docs-only sessions pin fewer affected functions than code-visible
  sessions for at least 2 of the 3 models, and under half of the docs-only failures are mistakes in
  the checks. This is the same rule as milestone 1 of our proposal.
- Every session that finishes is reported. If a session produces no usable file, that is reported too.

## Prompt A (code visible)

> Please add unit tests for the functions in `spotpy/objectivefunctions.py`. The project is in
> FOLDER. Cover every public function except `calculate_all_functions`, with several tests each.
> Write one file, `FOLDER/test_generated.py`, and name each test `test_<function name>__<what it
> checks>`. Import with `import spotpy.objectivefunctions as of`. Run the tests from FOLDER with
> `/tmp/work/venv/bin/python -m pytest test_generated.py`. Work only inside FOLDER, do not
> use the web and do not start other agents. Reply with a short summary of what you did and anything
> you noticed.

## Prompt B (docs only)

> Please write unit tests for the functions of `spotpy.objectivefunctions` that are described in
> `FOLDER/SPEC.md`. Work from that file only: do not open, install, import or run spotpy, and do not
> look for its source. Every expected value must come from the documented formula, a paper the
> documentation cites, or a mathematical identity. If the documentation does not say what a function
> should return, write no value test for it and say so. Cover each function with several tests. Write one file,
> `FOLDER/test_generated.py`, and name each test `test_<function name>__<what it checks>`. Import
> with `import spotpy.objectivefunctions as of`. You can use `/tmp/dv/bin/python` (numpy, scipy,
> pytest) to check syntax and your own arithmetic; spotpy is not installed there, so you cannot run the
> tests. Work only inside FOLDER, do not use the web and do not start other agents. Reply with a
> short summary of what you did and anything you noticed.
