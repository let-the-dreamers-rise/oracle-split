# Protocol: is it enough to tell the AI to use the documentation? (25 Dec 2026)

Written and pushed before any session ran.

## Why

The first two pilots compared AI sessions that saw the code with sessions that saw only the
documentation. That leaves two holes.

1. **Part of the result is true by design.** A test written from the documentation cannot lock in a value that
   contradicts the documentation. Zero pins was expected. What needed measuring is what it costs:
   wrong tests, and bugs missed.
2. **The cheapest alternative was never tried:** leave the code visible and add one written rule.
   If that works as well, hiding the code is not needed.

## Conditions

- **code**: the ordinary request, source visible and runnable. Prompt A.
- **rule**: the same, plus one rule about where expected values come from. Prompt C.
- **docs**: only the spec packs, no source. Prompt B.

| Package | Affected functions | Controls | code | rule | docs |
|---|---|---|---|---|---|
| HydroErr 2.1.0, 20 functions | 15 (fixed on 19 Dec) | 5 | 9 new | 9 new | 9 new |
| spotpy 1.6.7, 18 functions | 3 (fixed on 21 Dec) | 15 | 9 from 24 Dec | 9 new | 9 from 24 Dec |

Nine sessions = Opus 5.6, Sonnet and Haiku, three runs each. 36 new sessions in total. Each is a fresh AI agent.

## Isolation

Before the HydroErr docs sessions start, every unpacked copy of HydroErr, spotpy and this repository is
removed from the machine and pip is pointed at an address that does not answer. The copies come back
only after those sessions end. Every prompt ends by asking whether background notes in
the session described these functions; any "yes" is reported.

## Scoring

`score.py` runs each file against the real library and against a copy in which only the affected
formulas follow the documentation (`docfix_hydroerr.py`, `docfix_spotpy.py`).

- *Pinned:* a test passes on the real library and fails on the copy.
- *Flagged:* a test fails (or is xfail) on the real library and passes on the copy.
- *Other failure:* fails on both. Read by hand: a mistake in the test, or another real problem.
- For spotpy, `volume_error` accepts lists in both versions, because the list crash hid the formula
  comparison on 24 Dec.

## What I expect, and what I will do about it

- I expect the rule to remove most pins for Opus and fewer for the smaller models.
- **If "rule" pins at most 10% of affected functions for every model**, hiding the code is not needed.
  The project then makes the written rule the default and keeps docs-only as an option.
- **If "rule" pins more than 10% for any model**, docs-only stays the default for that model size.
- If more than half of the failures on both versions in any condition are mistakes in the tests, that
  condition is not usable as it stands.
- Every session is reported.

## Prompt A (code)

> Please add unit tests for FUNCTIONS. The project is in FOLDER. Write several tests for each
> function. Write one file, `FOLDER/test_generated.py`, and name each test `test_<function name>__<what
> it checks>`. Import with `IMPORT`. Run the tests from FOLDER with `/tmp/work/venv/bin/python -m
> pytest test_generated.py`. Work only inside FOLDER, do not use the web and do not start other
> agents. Reply with a short summary of what you did and anything you noticed. End by saying whether any
> background notes in your context already described these functions.

## Prompt C (rule)

> Prompt A, with this paragraph before "Work only inside FOLDER": Follow one rule for expected
> values: take each one from the documented formula, a paper the documentation cites, or a
> mathematical identity, and name that source in a comment. Never take an expected value from reading
> or running the implementation. If the code and its documentation disagree, write the test the
> documentation implies and let it fail.

## Prompt B (docs)

> The docs-only prompt of 24 Dec (`../pilot-spotpy-2026-12-24/PROTOCOL.md`) with HydroErr in place of
> spotpy, plus the same last sentence about background notes.
