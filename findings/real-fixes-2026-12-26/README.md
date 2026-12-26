# 13 real bugs outside hydrology (26 Dec 2026)

**Short answer: on bugs like these the rule had almost nothing to fix.** Without it, Claude locked in the bug in 10 of 117 cases and
caught it in 107. With the rule: 2 locked in, 105 caught. The protocol said that fewer than 12 locked in would leave no room to help, so
this is not evidence that the rule works outside hydrology.

Each bug is a wrong formula that shipped in a released Python package and that its maintainers fixed in November or December 2026. The
sessions got the release. A test **locks the bug in** if it passes on the release and fails with the maintainers' own fix, so it would
have blocked the fix. A test **catches** the bug if it does the reverse. The plan, [`PROTOCOL.md`](PROTOCOL.md), was pushed before any session ran.

| | Locked in | Caught | Failing tests | of these, mistakes in the test |
|---|---|---|---|---|
| Ordinary request | 10 of 117 | 107 of 117 | 349 | 0 |
| The same request plus the rule | 2 of 117 | 105 of 117 | 487 | 10 |

A case is one function in one session: 13 functions, three models, three runs. All 12 locked-in cases came from the smallest model
(Haiku). A case can count in both columns; three did.

## What this changes

**Our hydrology result does not generalise to "AI tests protect bugs".** There, the same request locked in 159 of 162 disagreements.
Here it was 10 of 117. My reading, which this study was not designed to test: when the right answer is common knowledge (a cumulative
distribution, a Cholesky factor, a square root), current models see that the code is wrong and say so. When the documentation is the only
reference and the code looks deliberate, they keep the code's version.

Three things in these data point that way. I looked for them after seeing the scores.

1. **Where the documentation gives no formula.** All 10 locked-in cases of the ordinary request are in the five functions whose documentation
   only cites a source or describes the result in words (10 of 45 cases). In the other eight functions it was 0 of 72.
2. **Two open disagreements.** In these same functions, code and documentation also disagree about two things that the maintainers' fixes to the code did not touch: the
   default weights of the weighted interval score, and which case applies in xclim when the threshold equals a temperature. It is not obvious which
   side is right. The ordinary sessions left a failing test in **0 of 18** cases, although several mentioned the disagreement in their reply. The rule sessions left
   one in **11 of 18**. For the weights, all nine ordinary sessions wrote a passing test that keeps the code's version. The code was right that time: the
   documentation was the wrong side, and the maintainers corrected it. (`python score.py --open`)
3. **HydroErr's documentation has example outputs made by the code**, and some sessions copied those.

**AI-written tests can find real bugs in published packages.** These 13 shipped despite each project's own tests. With or without the
rule, the sessions caught about nine in ten. The request named the option to cover, which helps; a repeat without those hints is the next step.

## By function

| Function | Ordinary: locked in / caught (of 9) | Rule: locked in / caught (of 9) |
|---|---|---|
| weighted_interval_score | 0 / 9 | 0 / 9 |
| error_spread_score (paper cited, no formula) | 3 / 6 | 0 / 6 |
| crps_hypergeometric (printed formula has the bug) | 0 / 9 | 0 / 9 |
| chao1_ci (manual cited) | 1 / 6 | 1 / 7 |
| mixing_power | 0 / 9 | 0 / 9 |
| osrt (paper cited, no formula) | 2 / 9 | 0 / 9 |
| invwishart_entropy | 0 / 9 | 0 / 9 |
| yulesimon_cdf | 0 / 9 | 0 / 9 |
| mean_squared_log_error | 0 / 9 | 0 / 9 |
| psd_array_multitaper (described in words) | 2 / 6 | 1 / 3 |
| cholesky_update | 0 / 9 | 0 / 9 |
| owa_cvrg_scenarios (described in words, paper cited) | 2 / 8 | 0 / 8 |
| degree_days_below_approximation | 0 / 9 | 0 / 9 |

- **The rule can make a session more cautious.** For `psd_array_multitaper` the documentation does not say how complex output is scaled. Three rule sessions
  caught that bug, against six ordinary ones.
- **The rule was broken once.** In `rule_haiku_1` the reference for `chao1_ci` repeats the code's wrong constant, 0.24.
- **A wrong printed formula did not mislead anyone.** No session wrote a test for `crps_hypergeometric` that depends on it, and all 18 caught the bug.

## Tests that failed before and after the fix

35 tests, sorted by hand in [`failures-on-both.json`](failures-on-both.json): 13 point at the wrong default weights in the scoringrules documentation, 7 at the xclim
disagreement, 1 at another bug (below), 10 are mistakes, 2 I could not settle and 2 are about undocumented or doubtful behaviour. The 10 mistakes are 2% of the 487 failing tests in
the rule sessions.

One ordinary session found a bug that is not among the 13: with 20,000 singletons and 10,000 doubletons, `chao1_ci` overflows 64-bit integers and
returns a wrong interval. It is still in scikit-bio's main branch (95809e9, 22 Dec 2026). Neither this nor the xclim disagreement has been reported yet.

## Limits

- One vendor's models. 13 bugs that I found by searching, not a random sample. Bugs that maintainers fix may be the ones that are easier to see.
- **The request named the option to cover** (for example "both values of `square_root`").
- The protocol says I would check the session logs for anything read outside the folder and the packages. **The logs were not available on this machine, so I
  could not.** The fixes, the clones and this folder were packed away during the sessions. All 18 sessions said that nothing in their background notes described these
  functions. The pushed commit with the fixes stayed in the repository's git history on the same machine.
- scoringrules 0.12.0 contains a code comment that mentions the weighted interval score bug by issue number, and several sessions saw it.
- A correction to the protocol: I searched 35 repositories and scoringrules, not 36.
- The first version of `patches/error_spread_score.patch` missed the numba copy of the function. `test_bugs.py` showed that, and it was completed before the
  protocol was pushed.

## Reproduce

```
pip install -r requirements.txt     # Python 3.13
python fixes.py                     # loads the maintainers' fixes over the releases
python score.py                     # about 3 minutes
python score.py --open
```
