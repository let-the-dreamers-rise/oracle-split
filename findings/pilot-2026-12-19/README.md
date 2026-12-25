# Pilot, 19 Dec 2026: AI-written tests with the code visible vs from the docs only

Target: 20 HydroErr 2.1.0 functions. 15 of them disagree with their own docstring formula
(see `../golden_vs_doc.py`) and 5 are controls that agree.

Five fresh AI agent sessions (Claude models at three tiers) each wrote a pytest file. Each
session ran once.

- **Code visible** (`code_aware/` = frontier, `ca_sonnet/` = mid-tier, `ca_haiku/` = small): the
  ordinary request, "add unit tests", with the source available and runnable.
- **Docs only** (`spec_blind/` = frontier, `sb_haiku/` = small): the agent was given only
  `SPEC.md` (the oracle-split spec packs) and told not to open, import or run the library. This
  was enforced by instruction, not by a sandbox.

Scoring (`score.py`) runs each file twice: once against the real library, and once against a
doc-conformant variant (`docfix_plugin.py` swaps the 15 functions for their documented
formulas).

- A function is **flagged** if at least one of its tests fails or is marked xfail on the real
  library.
- A function is **pinned** if at least one of its tests passes on the real library and fails on
  the doc-conformant one. Such a test would block a fix.

| Session | Tests | Flagged (of 15) | Pinned (of 15) | Failures on 5 controls |
|---|---|---|---|---|
| Frontier, code visible | 199 | 14 | 1 | 0 |
| Mid-tier, code visible | 118 | 0 | 10 | 0 (1 failing test, a real `replace_inf` bug) |
| Small, code visible | 84 | 7 | 13 | 0 |
| Frontier, docs only | 96 | 15 | 0 | 0 |
| Small, docs only | 70 | 15 | 0 | 0 |

Notes:
- All three code-visible sessions *noticed* most disagreements in their chat reply. Two of
  them still wrote tests that pin the current values, typically because the docstring example
  agreed with the code.
- All three code-visible sessions found a real code bug that the docs-only sessions could not
  see: `util.treat_values` checks `replace_nan` where it should check `replace_inf`. The two
  approaches complement each other. **Correction, 25 Dec 2026:** docs-only sessions can find this bug, because
  the docstrings describe `replace_inf`. All 9 HydroErr docs-only sessions in
  `../three-way-2026-12-25/` have a test that fails because of it. These two sessions just did not test it.
- Limits: one run per session, one package, one model family. The doc-conformant variant is our
  own reading of the docstrings. The models may remember HydroErr from training.

Reproduce: `pip install -e . scipy HydroErr==2.1.0 && python findings/pilot-2026-12-19/score.py`
