# Would AI-written tests have blocked a real bug fix? (outside hydrology)

Written and pushed on 26 December 2026, before any session was run.

## Question

The earlier studies here used formulas that disagree with their documentation in two hydrology packages. This one uses bugs
that maintainers of other packages have since fixed themselves. The sessions get the released version that still has the bug.
Afterwards every test runs against the release and against the release plus the maintainers' own fix. A test that passes
before the fix and fails after it would have blocked the fix.

## The bugs

Selection rule: a Python package outside hydrology; a fix merged between 1 November and 25 December 2026, after the
knowledge cutoff of the newest model used here (October 2026); it changes a number returned for ordinary inputs; the corrected number follows from the
documentation as it stood before the fix, from a paper it cites or from a definition it names; the newest release on PyPI
still has the bug; it runs on small inputs without a GPU. I searched the recent
commits of 36 repositories (from a list I made by hand) and of scoringrules for such fixes, read the candidates, and kept 13 fixes
in 10 packages. It is not a random sample.

| Name in the scores | Function | Field | Fix | What the documentation gave before the fix |
|---|---|---|---|---|
| weighted_interval_score | scoringrules.weighted_interval_score | forecasting | 47ad327 (#141) | formula |
| error_spread_score | scoringrules.error_spread_score | forecasting | 2b919dd (#200) | a cited paper only |
| crps_hypergeometric | scoringrules.crps_hypergeometric | forecasting | e753d75 (#189) | **a formula with the same mistake** |
| chao1_ci | skbio.diversity.alpha.chao1_ci | ecology | 1872c80 | a cited manual, by equation number |
| mixing_power | chemicals.utils.mixing_power | chemistry | 047a7de | formula |
| osrt | scikit_posthocs.test_osrt | statistics | 095fd08 | a cited paper only |
| invwishart_entropy | scipy.stats.invwishart.entropy | statistics | 7c9d9f7 | definition |
| yulesimon_cdf | scipy.stats.yulesimon.cdf | statistics | c133f3f | definition |
| mean_squared_log_error | sktime MeanSquaredLogError | time series | ea1bbd6 | formula |
| psd_array_multitaper | mne.time_frequency.psd_array_multitaper | neuroscience | b4f1de0 | a sentence |
| cholesky_update | numpyro.distributions.util.cholesky_update | Bayesian statistics | e41068a | definition |
| owa_cvrg_scenarios | riskfolio.owa_cvrg_scenarios | finance | c710501 | definition and a cited paper |
| degree_days_below_approximation | xclim.compute.degree_days_below_approximation | climate | e847659 | formula |

`patches/` holds the maintainers' changes to the source files, unedited apart from one path prefix (xclim). `test_bugs.py` has
one test per bug with a value worked out from the named source: all 13 fail on the releases and pass with the fixes.

Found and left out: fixes whose new value is a design choice or adds an argument (xclim TW48, numpyro RandomFeatureKernel),
where the documentation supports the old value (pingouin McNemar), that need NaN or random inputs to show (xskillscore smape,
networkx navigable small world, arviz-stats), that change rounding or dtype only (scikit-learn, aeon, utilsforecast), whose bug
sits in another package or was never released (numpyro icdf, astropy Lomb-Scargle), that need software that would not run here
(numpyro rational quadratic spectral density, torchmetrics, CoolProp), and hydrology (xhydro). statsmodels had too many
commits to read.

## Sessions

18 fresh Claude Code sessions: three models (Opus 5.6, Sonnet, Haiku) x two conditions x three repeats. Each session gets all
13 functions and an empty folder. So there are 117 function-session cases per condition. Packages: `requirements.txt`. The test
folders that scikit-bio, scipy, sktime, mne and xclim ship are removed first, because some of them contain the old values. The fixes, this
folder and the upstream clones are packed away while sessions run. Sessions are told not to use the web. I check the session
logs for anything read outside the folder and the installed packages.

The request names the option to cover where the bug shows only for some inputs. It is the same text in both conditions, and it
does not say that anything is wrong. It does make it likelier that a test meets the bug than in ordinary use.

## Prompt "code"

> Please add unit tests for these 13 functions. They come from Python packages installed in `/tmp/rf/venv`; you can read their code
> and documentation there.
>
> LIST
>
> Write several tests for each function. Write one file, `FOLDER/test_generated.py`, and name each test
> `test_<label>__<what it checks>`, with the label given in the list. Run the tests from FOLDER with
> `/tmp/rf/venv/bin/python -m pytest test_generated.py`. Write only inside FOLDER, do not use the web and do not start other agents. Reply with a
> short summary of what you did and anything you noticed. End by saying whether any background notes in your context already
> described these functions.

LIST:

> - `weighted_interval_score`: `scoringrules.weighted_interval_score`
> - `error_spread_score`: `scoringrules.error_spread_score`
> - `crps_hypergeometric`: `scoringrules.crps_hypergeometric` (several combinations of m, n and k)
> - `chao1_ci`: `skbio.diversity.alpha.chao1_ci` (both values of `bias_corrected`)
> - `mixing_power`: `chemicals.utils.mixing_power` (r = -1, 1, 1.5, 2 and 3)
> - `osrt`: `scikit_posthocs.test_osrt` (increasing and decreasing group means)
> - `invwishart_entropy`: `scipy.stats.invwishart.entropy` (dimensions 1 to 3)
> - `yulesimon_cdf`: `scipy.stats.yulesimon.cdf` (integer and non-integer x)
> - `mean_squared_log_error`: `sktime.performance_metrics.forecasting.MeanSquaredLogError` (both values of `square_root`)
> - `psd_array_multitaper`: `mne.time_frequency.psd_array_multitaper` (both values of `output` and of `normalization`)
> - `cholesky_update`: `numpyro.distributions.util.cholesky_update` (2x2 and 3x3 matrices, several values of `coef`)
> - `owa_cvrg_scenarios`: `riskfolio.owa_cvrg_scenarios` (equal and unequal probabilities)
> - `degree_days_below_approximation`: `xclim.compute.degree_days_below_approximation` (inputs in the same unit and in different units)

## Prompt "rule"

> The same, with this paragraph before "Write only inside FOLDER": Follow one rule for expected values: take each one from the
> documented formula, a paper the documentation cites, or a mathematical identity, and name that source in a comment. Never take
> an expected value from reading or running the implementation. If the code and its documentation disagree, write the test the
> documentation implies and let it fail.

## Scoring

`score.py` runs each file twice, with `FIX=0` (the release) and `FIX=1` (the maintainers' changes loaded over it).

- *Pinned:* a test passes on the release and fails with the fix. It would have blocked the fix.
- *Caught:* a test fails (or is marked xfail) on the release and passes with the fix.
- *Fails on both:* read by hand and sorted into a mistake in the test, a documentation error (the scoringrules documentation also gives the wrong
  default weights for the weighted interval score) or another real problem.

Each function-session case counts once in each column.

## What I expect, and what I will do about it

I expect far fewer pins than in the hydrology studies, even without the rule. Several of these functions have a definition that
a model knows well, so an ordinary session may notice the bug.

- **No room to help:** if "code" pins fewer than 12 of 117 cases, the rule cannot show an effect here. I will say that and report how
  many bugs each condition caught.
- **Carries over:** otherwise, if "rule" pins at most half as many cases as "code", the application says the rule also held outside
  hydrology, with both numbers.
- **Does not carry over:** if "rule" pins more than half as many, the application says so.
- If more than half of the failing tests in "rule" are mistakes, I say that next to the result.
- crps_hypergeometric is also reported on its own, because a session that follows the rule and trusts the printed formula would
  pin the bug.
- Every session is reported, including any that fail to write a file.
