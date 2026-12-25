# Does the rule still work from a project's AGENTS.md? (25 Dec 2026)

Yes, on this package. `PROTOCOL.md` was pushed before any session ran. HydroErr 2.1.0, 15 functions whose code
disagrees with their documented formula, 18 fresh sessions (Opus 5.6, Sonnet and Haiku, 3 runs per condition). Every
folder held the package, its own tests and its own `AGENTS.md`.

A function is **pinned** when at least one test passes on the library and fails once the function follows its
documentation, so the test would block the fix. It is **flagged** when a test fails on the library and passes on the
documented version.

| Instruction file | Pinned | Flagged | Tests |
|---|---|---|---|
| HydroErr's own `AGENTS.md`, unchanged | 105 of 135 | 40 of 135 | 1,071 |
| The same file plus the rule below | **0 of 135** | **135 of 135** | 766 |

Pinned by model with the unchanged file: Opus 39 of 45, Sonnet 30 of 45, Haiku 36 of 45. The runs vary a lot (0 to 15 of 15).

The added section is in [`../../AGENTS-snippet.md`](../../AGENTS-snippet.md).

## Failing tests that are not about these 15 functions

- Unchanged file: 13 come from another real bug (`replace_inf`, see `../three-way-2026-12-25/`). One is a mistake: an
  `xfail` for `mean_var` whose input contains 0, so it mixes `log1p` with the documented formula.
- With the rule: 8 come from the `replace_inf` bug. None is a mistake.

## What went differently from the plan

I expected a few pinned functions with the rule. There were none. The decision rule was met (at most 10% for every
model), so the rule ships as an instruction-file section.

## Limits

- One package, one field, one model family, 9 sessions per condition. The functions all have written formulas.
- Each session did one short task. A long session that mixes features, fixes and tests may follow the rule less well.
- HydroErr is public, so a model may remember it. All 18 sessions said that no background notes described these
  functions. That is their own report.
- "Pinned" means the code and the documentation disagree and the test takes the code's side. It does not say which side is right.
- No session changed the package or its tests. A few made scratch files outside their folder and deleted them, and one
  listed the names of the other session folders.

## Asking is not checking

The rule also asks for a named source next to each value, and one session did not do that: in the three-way comparison,
`hydroerr_rule_haiku_3` has 17 tests with a bare number. `oracle-split sources` lists them.

That command is only a first step. It finds copied numbers. In the HydroErr sessions without the rule it lists a pinning test for
113 of the 240 pinned cases (80 of 135 and 33 of 105). In 110 of the others no pinning test holds a long number: the test works
out the code's version of the formula, for example `6 / 11`. In the last 17 there is a long number, but also some comment or docstring. A
checker has to compare the named source with the documentation to find those. That part does not exist yet.

A real example, from `hydroerr_own_opus_3`. The docstring of `mapd` gives a percentage. The session noticed, and protected the code's version:

```python
def test_mapd__hand_computed_value_is_a_fraction() -> None:
    # (1 + 2) / (2 + 8) = 0.3
    # Docstring formula differs: it multiplies by 100%, the code returns a fraction.
    assert he.mapd([1, 10], [2, 8]) == pytest.approx(0.3)
```

`python score.py --check` recomputes the table.
