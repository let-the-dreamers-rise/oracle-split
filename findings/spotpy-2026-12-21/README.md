# Second package, 21 Dec 2026: spotpy.objectivefunctions 1.6.7

One AI agent session (a frontier Claude model, one run) wrote `test_sb.py` from `SPEC.md` only.
It was told not to open, import or run spotpy (by instruction, not a sandbox). It wrote 82 tests
for 18 functions.

Result against spotpy 1.6.7 (the same code is on `master` as of 21 Dec 2026): 73 pass and 9
fail. All 9 failures fall in 3 functions, and reading the source confirmed each one as a real
disagreement between docstring and code:

| Function | Docstring | Code |
|---|---|---|
| `pbias` | `100 * sum(e - s) / sum(e)` | `100 * sum(s - e) / sum(e)` (opposite sign) |
| `volume_error` | `sum(s - e) / sum(s)` | `sum(s - e) / sum(e)` |
| `lognashsutcliffe` | denominator uses `log(mean(e))` (and the formula has unbalanced brackets) | denominator uses `mean(log(e))` |

- 17 of 18 functions could be checked. `log_p` has no formula in its docstring.
- No failing test turned out to be a mistake in the check.
- For `kge`, `kge_non_parametric` and `rsr` the docstring gives no formula, so the expected
  values come from the papers the docstrings cite.
- Not yet reported upstream. A search of the spotpy tracker on 21 Dec 2026 found no existing
  issue or pull request about these three.
- Limits: one run, one model. The model may remember spotpy from training. Which side is wrong
  (code or docstring) is for the maintainers to decide.

Reproduce: `pip install spotpy==1.6.7 pytest && python findings/spotpy-2026-12-21/check.py`
