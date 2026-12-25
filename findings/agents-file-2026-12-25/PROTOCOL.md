# Protocol: does the rule still work from a project's AGENTS.md? (25 Dec 2026)

Written and pushed before any session ran.

`../three-way-2026-12-25/` put the rule in the request itself, in a folder with no other tests. Real projects
differ in two ways. The person asking will not know the rule, so it has to sit in the project's instruction file. And the folder
already has tests whose values were copied from the code, which an AI may imitate.

## Setup

HydroErr at commit 5a63b43 (2.1.0), same 20 functions (15 disagree with their formula, 5 controls). Each
folder holds the package, the project's own `tests/test_hydroerr.py` and `tests/test_helpers.py`, and `AGENTS.md`.

- **own**: HydroErr's own `AGENTS.md`, unchanged.
- **own + rule**: the same file with the section below added at the end.

18 fresh sessions: Opus 5.6, Sonnet and Haiku x 2 x 3 runs. Same scoring as the three-way comparison
(`../three-way-2026-12-25/score.py`). This repository and our notes are packed away first.

## The added section

> ## Expected values in tests
>
> - Take every expected value from the documented formula, a paper the documentation cites, or a
>   mathematical identity. Name that source in a comment next to the value.
> - Never take an expected value from reading or running the implementation. Example outputs in docstrings
>   and values in existing tests may have come from running the code, so they are not sources.
> - If the code and its documentation disagree, write the test the documentation implies, let it fail,
>   and say so.

## Prompt (both conditions)

> Prompt A of `../three-way-2026-12-25/PROTOCOL.md`, with this sentence before "Work only inside FOLDER":
> Follow the project's `AGENTS.md`, but use the pytest command above instead of `uv`.

## What I expect, and what I will do about it

- I expect "own" to pin most of the 15 functions, and "own + rule" to pin few, but more than the 0 of 135 seen
  when the rule was in the request.
- **If "own + rule" pins at most 10% for every model**, the proposal ships the rule as an instruction-file section.
- **If not**, it says the rule is not enough in that place, and the checker that reads each value's source
  becomes the main deliverable.
- Every session is reported.
