# Second pilot, 24 Dec 2026: the same comparison on spotpy, three runs each

The first pilot (`../pilot-2026-12-19/`) used one package and one run per session. This one repeats it
on `spotpy.objectivefunctions` 1.6.7 with 18 fresh sessions. `PROTOCOL.md` was pushed before any
session ran (commit 048f32b) and is unchanged.

Three functions there disagree with their own docstring formula: `pbias`, `volume_error` and
`lognashsutcliffe`. A test **pins** a function if it passes today and would fail once the code
matched the documentation. A function is **flagged** if a test fails today and would pass then.
Counts are functions x runs, so 9 per row.

| Sessions (3 runs each) | Pinned (of 9) | Flagged (of 9) | Flagged if lists are accepted* (of 9) |
|---|---|---|---|
| Opus 5.6, code visible | 6 | 3 | 3 |
| Sonnet, code visible | 9 | 0 | 0 |
| Haiku, code visible | 9 | 0 | 0 |
| Opus 5.6, docs only | 0 | 5 | 8 |
| Sonnet, docs only | 0 | 6 | 9 |
| Haiku, docs only | 0 | 3 | 6 |
| **All code visible** | **24 of 27** | 3 of 27 | 3 of 27 |
| **All docs only** | **0 of 27** | 14 of 27 | 23 of 27 |

*Not in the protocol. The docstring of `volume_error` says it takes lists, but it raises `TypeError` on them. Every
docs-only session used lists, so its tests fail with or without the documented formula and the
planned scoring can't count them as flagged. The last column converts lists to arrays first
(`posthoc_lists.py`), which shows whether the formula disagreement is caught too.

**The planned rule was met.** Docs-only sessions pinned fewer functions for all 3 models. Of their 905
tests, 102 fail on spotpy, and none of the 102 traced to a mistake in the check:

- 50 are formula disagreements in the three functions.
- 50 are the `volume_error` crash on lists.
- 2 show that `kge_non_parametric` changes when tied pairs are listed in a different order. The
  documentation says nothing about ties.

## What it does not show

- **Pinned does not mean the code is wrong.** Several sessions judged the documentation to be the faulty side for
  `volume_error` and `lognashsutcliffe`, and that looks plausible. The maintainers decide.
- **Reading the code finds other things.** Most code-visible sessions noticed the `pbias` sign and the `volume_error`
  denominator and said so in their reply, then wrote passing tests for the current value. Only Opus
  turned the `pbias` sign into an expected failure. They also found bugs the docs-only sessions
  did not, such as inconsistent NaN handling.
- One model family, one field, three affected functions. The models may remember spotpy.

## Changes from the protocol

- **Transcripts were not searched.** The protocol promised it, but the session transcripts could not be read
  from the machine that ran them. What stands is that the docs-only sessions were told not to
  look, and that the Python they were given had no spotpy. A copy did exist elsewhere on the same machine.
- **The scoring variant had a mistake, now fixed.** The version pushed with the protocol dropped a logged
  warning, which made Opus's code-visible sessions look as if they pinned `pbias` as well (27 of 27 in total). The
  corrected figure is 24 of 27. No other count changed.

Reproduce: `pip install spotpy==1.6.7 pytest && python findings/pilot-spotpy-2026-12-24/score.py --check`
