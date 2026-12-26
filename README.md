# oracle-split

**Tests that do not come from the code they check.**

Golden-value tests (run the function, copy the output, assert it) detect change, but if the
formula was wrong to begin with, they certify the error. When an AI assistant writes both the
code and the tests, this circle gets faster.

`oracle-split` separates the two jobs:

1. **Spec pack**: `oracle-split spec pkg.mod:func` gives the signature, docstring, documented
   formulas and ranges. It leaves out the function body and marks doctest outputs UNTRUSTED.
2. **Oracles with provenance**: checks are written from the spec pack only. Every `@oracle`
   must name a source outside the code: a documented formula, a range, a reference library or
   a mathematical identity. A check whose source is "code" is rejected.
3. **Deterministic inputs**: Hypothesis, with a fixed seed.
4. **Triage and compare**: `oracle-split run` reports pass and fail. `oracle-split mutate`
   compares the project's own tests with the oracles on the same mutants.

## Main result (25 Dec 2026): one written rule

When an AI assistant adds tests to code that disagrees with its documentation, the tests usually take the code's side, so they
would block the fix. One paragraph in the project's instruction file stopped that in our tests.

| What the AI got | Functions whose disagreement was locked in |
|---|---|
| HydroErr and spotpy, an ordinary request | 159 of 162 |
| The same request plus the rule | 2 of 162 |
| HydroErr with its own `AGENTS.md` | 105 of 135 |
| The same file plus the rule | 0 of 135 |

The rule is in [`AGENTS-snippet.md`](AGENTS-snippet.md): take each expected value from the documentation, a cited paper or an
identity, name that source, and let the test fail if the code disagrees. Both test plans were pushed before any session ran. It
is one model family and one field. See [`findings/three-way-2026-12-25/`](findings/three-way-2026-12-25/) and
[`findings/agents-file-2026-12-25/`](findings/agents-file-2026-12-25/).

Of the 11 pyOpenSci packages with an AI instruction file, none says where an expected value should come from
([`findings/survey-pyopensci-2026-12-25/`](findings/survey-pyopensci-2026-12-25/)).

`oracle-split sources tests/` lists tests with a hard-coded result and no comment or docstring. It finds copied numbers, not
copied formulas.

## Where the rule has nothing to fix (26 Dec 2026)

We repeated the ordinary request on 13 real bugs in 10 packages outside hydrology, all fixed by their maintainers in November and December
2026. There, sessions without the rule locked in only 10 of 117 cases and caught 107. With the rule it was 2 and 105. When the request no longer named the options
to test, it was 3 and 87 without the rule, 4 and 85 with it. Most of these
functions have a definition that a model knows, so it can see that the code is wrong. The rule made a difference where code and documentation
disagree and it is not obvious which is right: rule sessions left a failing test in 11 of 18 such cases, ordinary sessions in none. We found that
second pattern after seeing the scores, planned it for the repeat, and got 12 of 18 against none. See [`findings/real-fixes-2026-12-26/`](findings/real-fixes-2026-12-26/).

## Earlier results (14 Dec 2026, HydroErr 2.1.0 @ 5a63b43)

- 552 spec-blind oracles: 514 pass, 38 fail. Triage found 7 groups of doc/code disagreements.
  They were reported upstream as
  [BYU-Hydroinformatics/HydroErr#23](https://github.com/BYU-Hydroinformatics/HydroErr/issues/23).
- **15 of the 64 checkable golden-value tests (23%) assert a value that contradicts the
  metric's own documented formula.** For `mle` and `mean_var` the sign flips.
  See `findings/golden_vs_doc.py`.
- Our own oracle mistakes (false positives) are counted and listed in `findings/`.

- **Pilot (19 Dec 2026):** AI agents asked to "add tests" with the code visible pinned the wrong
  value for 1, 10 and 13 of the 15 affected functions (frontier, mid-tier and small model). The
  same task from the docs only pinned 0 and flagged all 15, on both models tried. One run each.
  Details and limits are in `findings/pilot-2026-12-19/`.

- **Second package (21 Dec 2026):** docs-only checks on `spotpy.objectivefunctions` 1.6.7 flagged 3
  of 17 checkable functions (`pbias`, `volume_error`, `lognashsutcliffe`). All 3 were confirmed
  against the source, with no false alarms. See `findings/spotpy-2026-12-21/`.

- **Second pilot (24 Dec 2026):** the same comparison on spotpy, 18 sessions, protocol pushed first. Three
  functions disagree with their docs. Sessions that saw the code pinned them in 24 of 27 cases, and
  docs-only sessions in 0 of 27. Limits and two protocol changes are in
  `findings/pilot-spotpy-2026-12-24/`.

The HydroErr and pingouin oracles were written by an AI model (Claude) from the spec packs.
Triage was AI-assisted. Every reported finding has a runnable reproduction
(`findings/repro_hydroerr.py`) that prints the documented value next to the library's value.

## Related work (checked 25 Dec 2026)

Neither testing code against its documentation nor the advice to use an independent source is our idea.

The closest study is Zhao, Zhou and Cohen, ISSTA 2026 ([arXiv 2607.22883](https://arxiv.org/abs/2607.22883)). On real Java
bugs, buggy code steered AI tests towards the bug. Replacing the code with an AI-written description helped. Asking
the AI to look for bugs first, with the code visible, gave more misguided tests. Our result with a visible code and a rule is
different, but so are the language, the models, and the documentation, which people wrote here. We have not tested which of
these matters.

Agent skills such as [`/tdd`](https://www.aihero.dev/skills-tdd) already advise taking expected values from an independent source. We
did not find a measurement of that advice.

The closest tools:

- [CASCADE](https://github.com/TobiasKiecker/CASCADE) (arXiv 2604.19400) writes tests from
  documentation and cross-checks them with code regenerated from the documentation. The public code
  handles Java. If you work in Java, use it.
- [DocPrism](https://github.com/SnowPhoebe/DocPrism) (arXiv 2511.00215) and MPDetector
  (arXiv 2411.11410) compare Python code with its documentation. DocPrism does not run the code, and
  MPDetector covers parameter constraints.
- [scikit-verify](https://github.com/aadya940/scikit-verify) proves that a NumPy function computes a
  formula you state.
- Hypothesis's [`/hypothesis` agent command](https://hypothesis.works/articles/claude-code-plugin/)
  writes property-based tests after reading the code.
- [Climate Errata](https://climateerrata.org) is a public register of AI-assisted checks of climate
  papers, data and code.

What `oracle-split` adds is a recorded non-code source for every expected value, and a comparison
with the tests a Python research package already has.

## Use

```bash
pip install -e .
oracle-split spec HydroErr.HydroErr:mapd
oracle-split run examples/hydroerr --md report.md
oracle-split sources path/to/tests
oracle-split mutate --target HydroErr.HydroErr:nse --oracles examples/hydroerr --tests path/to/tests
```

### With an AI coding agent

Start with [`AGENTS-snippet.md`](AGENTS-snippet.md). For a stricter setup,
[`skills/docs-only-tests/SKILL.md`](skills/docs-only-tests/SKILL.md) hides the code from the session that writes the tests. In our
comparison it was not clearly better than the rule, and it takes more steps.

Licence: Apache-2.0.
