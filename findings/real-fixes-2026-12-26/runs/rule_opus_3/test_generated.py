"""Unit tests for 13 functions from installed scientific Python packages.

Every expected value comes from the documented formula, a paper the
documentation cites, or a mathematical identity. The source is named in a
comment beside each value. No expected value was taken from reading or running
the implementation. Where the code and its documentation disagree, the test
follows the documentation and is left to fail.
"""

import math
from fractions import Fraction

import mne
import numpy as np
import pandas as pd
import pytest
import riskfolio as rk
import scikit_posthocs as sp
import scoringrules as sr
import xarray as xr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from scipy.integrate import quad
from scipy.stats import invwishart, studentized_range, yulesimon
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation

mne.set_log_level("ERROR")

EULER_GAMMA = 0.5772156649015329  # Euler-Mascheroni constant


# ---------------------------------------------------------------------------
# weighted_interval_score
#
# Docstring: WIS = 1/(K + 0.5) * (w_0 |y - m| + sum_k w_k IS_{alpha_k}), with
#   IS_alpha = (u - l) + 2/alpha (l - y)+ + 2/alpha (y - u)+
#   (interval_score docstring; Gneiting & Raftery).
#
# NOTE on default weights. The docstring contradicts itself: it says the default
# is w_k = 2/alpha_k, but also that with the default weights WIS ~ CRPS, and it
# cites Bracher et al., where the canonical weight is w_k = alpha_k/2. Only
# alpha_k/2 gives WIS ~ CRPS. Both statements are tested below, so one of
# `default_weights_as_written` and the two `default_weights_*` tests based on
# the paper has to fail whatever the code does.
# ---------------------------------------------------------------------------


def test_weighted_interval_score__single_interval_explicit_weights():
    # Docstring formula by hand: IS = (4 - 1) + (2/0.5)(5 - 4) = 7
    # WIS = (1*|5 - 3| + 0.25*7) / 1.5 = 3.75 / 1.5 = 2.5
    out = sr.weighted_interval_score(
        5.0,
        np.array(3.0),
        np.array([1.0]),
        np.array([4.0]),
        np.array([0.5]),
        w_median=1.0,
        w_alpha=np.array([0.25]),
    )
    assert float(np.squeeze(out)) == pytest.approx(2.5)


def test_weighted_interval_score__two_intervals_explicit_weights_batched():
    alpha = np.array([0.2, 0.5])
    median = np.array([0.0, 0.0])
    lower = np.array([[-2.0, -1.0], [-2.0, -1.0]])
    upper = np.array([[2.0, 1.0], [2.0, 1.0]])
    obs = np.array([-3.0, 0.5])
    # Docstring formula by hand, w_0 = 2, w = (1, 3), K = 2:
    # y=-3 : IS_1 = 4 + 10*1 = 14, IS_2 = 2 + 4*2 = 10 -> (2*3 + 14 + 30)/2.5 = 20
    # y=0.5: IS_1 = 4, IS_2 = 2 (inside both)         -> (2*0.5 + 4 + 6)/2.5 = 4.4
    out = sr.weighted_interval_score(
        obs, median, lower, upper, alpha, w_median=2.0, w_alpha=np.array([1.0, 3.0])
    )
    np.testing.assert_allclose(out, [20.0, 4.4])


def test_weighted_interval_score__default_weights_as_written_in_docstring():
    # Docstring, literally: "Defaults to `2/alpha`" and w_0 = 0.5.
    # y = m = 0 inside [-1, 2]: IS = 3, w_1 = 2/0.5 = 4 -> (0 + 4*3)/1.5 = 8.
    # Contradicts the CRPS statement in the same docstring (see NOTE above).
    out = sr.weighted_interval_score(
        0.0, np.array(0.0), np.array([-1.0]), np.array([2.0]), np.array([0.5])
    )
    assert float(np.squeeze(out)) == pytest.approx(8.0)


def test_weighted_interval_score__default_weights_match_bracher_quantile_identity():
    # Bracher et al. (cited in the docstring): with w_0 = 1/2, w_k = alpha_k/2,
    # WIS is the mean over the 2K+1 quantile levels of
    # 2 (1{y <= q} - tau)(q - y), twice the pinball loss.
    alpha = np.array([0.1, 0.4, 0.8])
    lower = np.array([-3.0, -1.5, -0.25])
    upper = np.array([4.0, 2.0, 0.5])
    median = 0.1
    taus = np.concatenate([alpha / 2, [0.5], 1 - alpha / 2])
    q = np.concatenate([lower, [median], upper])
    for y in (-4.0, 0.0, 1.0, 5.0):
        expected = np.mean(2 * ((y <= q).astype(float) - taus) * (q - y))
        out = sr.weighted_interval_score(y, np.array(median), lower, upper, alpha)
        assert float(np.squeeze(out)) == pytest.approx(expected)


def test_weighted_interval_score__default_weights_approximate_crps():
    # Docstring: with the default weights WIS ~ CRPS(F, y). For F = N(0, 1),
    # CRPS = y(2 Phi(y) - 1) + 2 phi(y) - 1/sqrt(pi)  (Gneiting & Raftery).
    from scipy.stats import norm

    k = 500
    alpha = np.arange(1, k + 1) / (k + 0.5)
    lower, upper = norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2)
    y = 0.7
    crps = y * (2 * norm.cdf(y) - 1) + 2 * norm.pdf(y) - 1 / math.sqrt(math.pi)
    out = sr.weighted_interval_score(y, np.array(0.0), lower, upper, alpha)
    assert float(np.squeeze(out)) == pytest.approx(crps, rel=0.01)


# ---------------------------------------------------------------------------
# error_spread_score
#
# Christensen, Moroz & Palmer (2015), cited in the docstring:
#   ES = (s^2 - e^2 - e s g)^2, e = (ensemble mean) - (observation), with the
#   sample moments s^2 = sum (x-m)^2/(N-1) and
#   g = N/((N-1)(N-2)) sum ((x-m)/s)^3.
# The sign of e is fixed by the score being proper, the paper's title claim: the
# expected score is smallest for matching moments only if the skewness term
# cancels the correlation between e^2 and e.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("obs, expected", [(2.0, 49.0), (0.0, 1.0), (1.0, 16.0)])
def test_error_spread_score__skewed_ensemble_by_hand(obs, expected):
    # Ensemble (0,0,0,4): m = 1, s^2 = 12/3 = 4, s = 2,
    # g = 4/(3*2) * (3*(-1/2)^3 + (3/2)^3) = (2/3)*3 = 2.
    # Christensen et al. formula:
    # obs 2: e = -1 -> (4 - 1 + 4)^2 = 49; obs 0: e = 1 -> (4 - 1 - 4)^2 = 1;
    # obs 1: e = 0 -> 4^2 = 16
    out = sr.error_spread_score(obs, np.array([0.0, 0.0, 0.0, 4.0]))
    assert float(out) == pytest.approx(expected)


def test_error_spread_score__symmetric_ensemble():
    # Symmetric ensemble, so g = 0 and ES = (s^2 - e^2)^2 (same formula).
    # (-2,-1,0,1,2): s^2 = 10/4 = 2.5; obs = +-3 -> (2.5 - 9)^2 = 42.25
    fct = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert float(sr.error_spread_score(3.0, fct)) == pytest.approx(42.25)
    assert float(sr.error_spread_score(-3.0, fct)) == pytest.approx(42.25)


def test_error_spread_score__is_proper_for_skewed_truth():
    # Propriety (Christensen et al.). For truth = forecast, with e^2 and e taken
    # over the truth, E[ES] = s^4 (kurtosis - 1 - g^2); for the mirrored forecast
    # (same m and s, opposite g) it is s^4 (kurtosis - 1 + 3 g^2), so the true
    # forecast must score lower. Independent of the skewness estimator's factor.
    n = 2000
    truth = -np.log(1 - (np.arange(n) + 0.5) / n)  # exponential quantile grid
    m = truth.mean()
    mirrored = 2 * m - truth
    z = (truth - m) / truth.std()
    g, kurt, s4 = np.mean(z**3), np.mean(z**4), truth.std() ** 4
    own = np.mean(sr.error_spread_score(truth, np.tile(truth, (n, 1))))
    other = np.mean(sr.error_spread_score(truth, np.tile(mirrored, (n, 1))))
    assert own < other
    assert own == pytest.approx(s4 * (kurt - 1 - g**2), rel=0.02)
    assert other == pytest.approx(s4 * (kurt - 1 + 3 * g**2), rel=0.02)


def test_error_spread_score__ensemble_axis_and_scaling():
    fct = np.array([[0.0, 0.0, 0.0, 4.0], [-2.0, 0.0, 0.0, 2.0]])
    obs = np.array([2.0, 1.0])
    # Row 1 as above: 49. Row 2: m = 0, s^2 = 8/3, g = 0, e = -1 -> (5/3)^2
    expected = [49.0, 25.0 / 9.0]
    np.testing.assert_allclose(sr.error_spread_score(obs, fct), expected)
    # Docstring: m_axis is the ensemble axis
    np.testing.assert_allclose(sr.error_spread_score(obs, fct.T, m_axis=0), expected)
    # Identity: s^2, e^2 and e*s are quadratic in the data, so ES scales as c^4
    np.testing.assert_allclose(
        sr.error_spread_score(3 * obs, 3 * fct), 81 * np.array(expected)
    )


# ---------------------------------------------------------------------------
# crps_hypergeometric
#
# Expected values use the definition of the CRPS that the docstring names,
#   CRPS(F, y) = sum_x (F(x) - 1{y <= x})^2 over the integers (integer y),
# in exact arithmetic. m = successes, n = failures, k = draws (docstring).
# The docstring sum runs over x = 0..n, which misses part of the support when
# min(k, m) > n. The function is documented to return the CRPS, so the
# definition decides those cases.
# ---------------------------------------------------------------------------


def _hyper_crps(y, m, n, k):
    total = math.comb(m + n, k)
    cdf, acc = Fraction(0), Fraction(0)
    lo, hi = min(0, y), max(k, y)
    for x in range(lo, hi + 1):
        if 0 <= x <= m and 0 <= k - x <= n:
            cdf += Fraction(math.comb(m, x) * math.comb(n, k - x), total)
        acc += (cdf - (1 if y <= x else 0)) ** 2
    return float(acc)


@pytest.mark.parametrize(
    "m, n, k",
    [(7, 13, 12), (5, 5, 4), (3, 10, 6), (10, 3, 6), (20, 2, 15), (4, 1, 3), (6, 6, 12)],
)
def test_crps_hypergeometric__matches_crps_definition(m, n, k):
    # Definition of the CRPS (see above)
    for y in range(0, k + 1):
        out = float(sr.crps_hypergeometric(y, m, n, k))
        assert out == pytest.approx(_hyper_crps(y, m, n, k), rel=1e-6, abs=1e-9), y


def test_crps_hypergeometric__docstring_example():
    # Value printed in the docstring example
    assert float(sr.crps_hypergeometric(5, 7, 13, 12)) == pytest.approx(
        0.44697415547610597, rel=1e-6
    )


@pytest.mark.parametrize("m, n", [(3, 7), (7, 3), (1, 1)])
def test_crps_hypergeometric__single_draw_is_bernoulli(m, n):
    # Identity: k = 1 gives Bernoulli(p), p = m/(m+n), whose CRPS at y in {0, 1}
    # is the Brier score (p - y)^2
    p = m / (m + n)
    assert float(sr.crps_hypergeometric(0, m, n, 1)) == pytest.approx(p**2, rel=1e-6)
    assert float(sr.crps_hypergeometric(1, m, n, 1)) == pytest.approx(
        (1 - p) ** 2, rel=1e-6
    )


@pytest.mark.parametrize("m, n, k, y", [(10, 3, 6, 5), (12, 4, 9, 8), (5, 9, 6, 1)])
def test_crps_hypergeometric__symmetries(m, n, k, y):
    base = float(sr.crps_hypergeometric(y, m, n, k))
    # Identity: failures drawn = k - successes drawn, and the CRPS is unchanged
    # when forecast and observation are both reflected
    swapped = float(sr.crps_hypergeometric(k - y, n, m, k))
    assert swapped == pytest.approx(base, rel=1e-6, abs=1e-9)
    # Identity: Hypergeometric(m, n, k) = Hypergeometric(k, m + n - k, m)
    exchanged = float(sr.crps_hypergeometric(y, k, m + n - k, m))
    assert exchanged == pytest.approx(base, rel=1e-6, abs=1e-9)


# ---------------------------------------------------------------------------
# chao1_ci
#
# Equations of the EstimateS manual, cited in the docstring. S = observed
# species, F1/F2 = singletons/doubletons, r = F1/F2, N = individuals:
#   Eq 5  var = F2 (r^2/2 + r^3 + r^4/4)
#   Eq 6  var = F1(F1-1)/(2(F2+1)) + F1(2F1-1)^2/(4(F2+1)^2)
#               + F1^2 F2 (F1-1)^2/(4(F2+1)^4)
#   Eq 7  var = F1(F1-1)/2 + F1(2F1-1)^2/4 - F1^4/(4 S_chao1)
#   Eq 13 T = S_chao1 - S, K = exp(z sqrt(ln(1 + var/T^2))), CI = S + T/K, S + T K
#   Eq 14 P = exp(-N/S), CI = S/(1-P) -+ z sqrt(S P)/(1-P), lower >= S
# ---------------------------------------------------------------------------


def _log_ci(s_obs, t, var, z=1.96):  # EstimateS Eq 13
    k = math.exp(z * math.sqrt(math.log(1 + var / t**2)))
    return s_obs + t / k, s_obs + t * k


# S = 9, F1 = 4, F2 = 2
COUNTS_BOTH = [1, 1, 1, 1, 2, 2, 3, 5, 10, 0, 0]
# S = 6, F1 = 3, F2 = 0
COUNTS_NO_DOUBLES = [1, 1, 1, 4, 6, 0, 3]


def test_chao1_ci__singletons_and_doubletons_bias_corrected():
    # Docstring case 3 (Eqs 6, 13): T = 4*3/(2*3) = 2,
    # var = 12/6 + 4*49/(4*9) + 16*2*9/(4*81) = 2 + 49/9 + 8/9 = 25/3
    expected = _log_ci(9, 2.0, 25.0 / 3.0)
    assert chao1_ci(COUNTS_BOTH, bias_corrected=True) == pytest.approx(expected)
    # Docstring signature: bias_corrected defaults to True
    assert chao1_ci(COUNTS_BOTH) == pytest.approx(expected)


def test_chao1_ci__singletons_and_doubletons_uncorrected():
    # Docstring case 4 (Eqs 5, 13): T = F1^2/(2 F2) = 4, r = 2,
    # var = 2 (4/2 + 8 + 16/4) = 28
    expected = _log_ci(9, 4.0, 28.0)
    assert chao1_ci(COUNTS_BOTH, bias_corrected=False) == pytest.approx(expected)


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__singletons_without_doubletons(bias_corrected):
    # Docstring case 2 (Eqs 7, 13); without doubletons the bias-corrected
    # estimator is used for both settings: T = 3*2/2 = 3, S_chao1 = 9,
    # var = 3 + 3*25/4 - 81/36 = 3 + 18.75 - 2.25 = 19.5
    expected = _log_ci(6, 3.0, 19.5)
    out = chao1_ci(COUNTS_NO_DOUBLES, bias_corrected=bias_corrected)
    assert out == pytest.approx(expected)


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__no_singletons(bias_corrected):
    # Docstring case 1 (Eq 14). The Eq 14 standard error follows from
    # S_obs ~ Binomial(S, 1-P) and S_hat = S_obs/(1-P): sqrt(S_obs P)/(1-P)
    counts = [2, 2, 2, 3, 2, 2]  # S = 6, N = 13
    p = math.exp(-13 / 6)
    centre, half = 6 / (1 - p), 1.96 * math.sqrt(6 * p) / (1 - p)
    expected = (max(6.0, centre - half), centre + half)
    assert chao1_ci(counts, bias_corrected=bias_corrected) == pytest.approx(expected)


@pytest.mark.parametrize("bias_corrected, t", [(True, 2.0), (False, 4.0)])
def test_chao1_ci__zscore_and_log_symmetry(bias_corrected, t):
    # Identity from Eq 13: (lower - S)(upper - S) = T^2 for every z, where T is
    # the documented chao1 estimate minus S
    for z in (1.0, 1.645, 2.576):
        lo, hi = chao1_ci(COUNTS_BOTH, bias_corrected=bias_corrected, zscore=z)
        assert (lo - 9) * (hi - 9) == pytest.approx(t**2)
    var = 25.0 / 3.0 if bias_corrected else 28.0  # Eqs 6 and 5, as above
    out = chao1_ci(COUNTS_BOTH, bias_corrected=bias_corrected, zscore=2.576)
    assert out == pytest.approx(_log_ci(9, t, var, z=2.576))


# ---------------------------------------------------------------------------
# mixing_power
# Docstring: prop_mix^r = sum_i z_i prop_i^r
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "r, expected",
    [
        # Docstring formula with z = (1/4, 3/4), prop = (1, 4)
        (-1, 16.0 / 7.0),  # 1/(1/4 + 3/16) = 16/7
        (1, 13.0 / 4.0),  # 1/4 + 3
        (1.5, 6.25 ** (2.0 / 3.0)),  # 1/4 + (3/4)*8 = 25/4
        (2, 3.5),  # 1/4 + 12 = 49/4
        (3, 48.25 ** (1.0 / 3.0)),  # 1/4 + 48 = 193/4
    ],
)
def test_mixing_power__two_components(r, expected):
    assert mixing_power([0.25, 0.75], [1.0, 4.0], r) == pytest.approx(expected)


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__satisfies_defining_equation(r):
    # Docstring formula, checked in the form prop_mix^r = sum z_i prop_i^r
    z, props = [0.2, 0.3, 0.5], [0.7, 1.9, 5.3]
    mix = mixing_power(z, props, r)
    assert mix**r == pytest.approx(sum(zi * p**r for zi, p in zip(z, props)))


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__equal_properties_and_scaling(r):
    # Identities of the power mean: equal inputs are returned unchanged, and it
    # is homogeneous of degree 1
    assert mixing_power([0.1, 0.4, 0.5], [2.5, 2.5, 2.5], r) == pytest.approx(2.5)
    z, props = [0.6, 0.4], [1.2, 3.4]
    assert mixing_power(z, [10 * p for p in props], r) == pytest.approx(
        10 * mixing_power(z, props, r)
    )


def test_mixing_power__increases_with_exponent():
    # Power mean inequality: strictly increasing in r for unequal properties
    vals = [mixing_power([0.5, 0.5], [1.0, 9.0], r) for r in (-1, 1, 1.5, 2, 3)]
    assert vals == sorted(vals) and len(set(vals)) == 5
    # Harmonic and arithmetic means of 1 and 9 by definition
    assert vals[0] == pytest.approx(1.8)
    assert vals[1] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# osrt
#
# Hayter (1990), cited in the docstring: for groups in their given order,
#   h = max_{i<j} (xbar_j - xbar_i) / (s / sqrt(n)),
# s^2 = pooled within-group variance, df = N - k. The alternative is ordered
# (mu_1 <= ... <= mu_k), so only increases count. P values: upper tail of the
# Tukey (studentized range) distribution (docstring Notes).
# ---------------------------------------------------------------------------


def _osrt_frame(groups):
    return pd.DataFrame(
        [(name, float(v)) for name, vals in groups for v in vals], columns=["g", "y"]
    )


# Within-group variance is 1 in every group, so s = 1, n = 3, df = 6.
UP = [("a", [1, 2, 3]), ("b", [2, 3, 4]), ("c", [4, 5, 6])]  # means 2, 3, 5
DOWN = [("a", [4, 5, 6]), ("b", [2, 3, 4]), ("c", [1, 2, 3])]  # means 5, 3, 2
MIXED = [("a", [4, 5, 6]), ("b", [1, 2, 3]), ("c", [3, 4, 5])]  # means 5, 2, 4


def test_osrt__increasing_means():
    p, stat, df = sp.test_osrt(_osrt_frame(UP), val_col="y", group_col="g")
    # Hayter's formula: (5 - 2)/(1/sqrt(3)) = 3 sqrt(3); df = 9 - 3
    assert df == 6
    assert stat == pytest.approx(3 * math.sqrt(3))
    # Docstring Notes: Tukey distribution with k = 3 groups
    assert p == pytest.approx(studentized_range.sf(3 * math.sqrt(3), 3, 6), rel=0.02)


def test_osrt__decreasing_means_statistic():
    # Hayter's formula: largest of 3-5, 2-5, 2-3 is -1, times sqrt(3)
    _, stat, df = sp.test_osrt(_osrt_frame(DOWN), val_col="y", group_col="g")
    assert df == 6
    assert stat == pytest.approx(-math.sqrt(3))


def test_osrt__decreasing_means_not_significant():
    # The alternative is one-sided (docstring), so means that fall give no
    # evidence for it: the Tukey upper tail of a value <= 0 is 1
    p, _, _ = sp.test_osrt(_osrt_frame(DOWN), val_col="y", group_col="g")
    assert p > 0.5


def test_osrt__only_ordered_pairs_count():
    # Hayter's formula: ordered differences are -3, -1 and +2, so
    # h = 2 sqrt(3), although the two-sided range is 3 sqrt(3)
    p, stat, _ = sp.test_osrt(_osrt_frame(MIXED), val_col="y", group_col="g")
    assert stat == pytest.approx(2 * math.sqrt(3))
    assert p == pytest.approx(studentized_range.sf(2 * math.sqrt(3), 3, 6), rel=0.02)


def test_osrt__statistic_invariant_to_shift_and_scale():
    # Identity: a studentized statistic does not change under y -> a + b y, b > 0
    df0 = _osrt_frame(UP)
    df1 = df0.assign(y=10 + 5 * df0["y"])
    _, s0, _ = sp.test_osrt(df0, val_col="y", group_col="g")
    _, s1, _ = sp.test_osrt(df1, val_col="y", group_col="g")
    assert s1 == pytest.approx(s0)
    assert s1 == pytest.approx(3 * math.sqrt(3))  # as in the increasing case


# ---------------------------------------------------------------------------
# invwishart_entropy
#
# With the documented pdf f, the entropy h = -E[ln f(S)] uses
# E[tr(Psi S^-1)] = nu p and E[ln|S|] = ln|Psi| - p ln 2 - psi_p(nu/2), where
# psi_p(a) = sum_{i=1..p} digamma(a + (1-i)/2). This gives
#   h = ln Gamma_p(nu/2) + nu p/2 + (p+1)/2 ln|Psi/2| - (nu+p+1)/2 psi_p(nu/2)
# (also Gupta & Srivastava 2010, cited in the docstring). The closed forms below
# use digamma(1) = -g, digamma(3/2) = 2 - g - 2 ln 2, digamma(2) = 1 - g.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("df, scale", [(3, 1.0), (4, 2.5), (7, 0.4)])
def test_invwishart_entropy__dim1_quadrature_of_documented_pdf(df, scale):
    # Documented pdf for p = 1, integrated numerically: h = -int f ln f
    def logf(x):
        a = df / 2
        return (
            a * math.log(scale)
            - a * math.log(2)
            - math.lgamma(a)
            - (a + 1) * math.log(x)
            - scale / (2 * x)
        )

    def integrand(u):  # x = e^u
        lf = logf(math.exp(u))
        return -math.exp(lf + u) * lf

    expected = quad(integrand, -10, 60, limit=500, points=[-2, 0, 2, 5])[0]
    assert float(invwishart.entropy(df, scale)) == pytest.approx(expected, rel=1e-6)


def test_invwishart_entropy__dim1_closed_form():
    # p = 1, nu = 2, Psi = 2 is inverse-gamma(1, 1): h = 1 + 2 g (formula above)
    assert float(invwishart.entropy(2, 2.0)) == pytest.approx(1 + 2 * EULER_GAMMA)


def test_invwishart_entropy__dim2_closed_form():
    # p = 2, nu = 3, Psi = 2 I: Gamma_2(3/2) = pi/2, psi_2 = 2 - 2g - 2 ln 2,
    # h = ln(pi/2) + 3 - 3 psi_2
    expected = math.log(math.pi / 2) - 3 + 6 * EULER_GAMMA + 6 * math.log(2)
    assert float(invwishart.entropy(3, 2 * np.eye(2))) == pytest.approx(expected)


def test_invwishart_entropy__dim3_closed_form():
    # p = 3, nu = 4, Psi = 2 I: Gamma_3(2) = pi^2/2, psi_3 = 3 - 3g - 2 ln 2,
    # h = ln(pi^2/2) + 6 - 4 psi_3
    expected = math.log(math.pi**2 / 2) - 6 + 12 * EULER_GAMMA + 8 * math.log(2)
    assert float(invwishart.entropy(4, 2 * np.eye(3))) == pytest.approx(expected)


@pytest.mark.parametrize("dim, df", [(1, 5), (2, 5), (3, 6)])
def test_invwishart_entropy__general_scale_formula(dim, df):
    # Formula derived above from the documented pdf, general Psi
    from scipy.special import digamma, multigammaln

    rng = np.random.default_rng(0)
    b = rng.normal(size=(dim, dim))
    psi = b @ b.T + np.eye(dim)
    _, logdet_half = np.linalg.slogdet(psi / 2)
    psi_p = sum(digamma(df / 2 + (1 - i) / 2) for i in range(1, dim + 1))
    expected = (
        multigammaln(df / 2, dim)
        + df * dim / 2
        + (dim + 1) / 2 * logdet_half
        - (df + dim + 1) / 2 * psi_p
    )
    assert float(invwishart.entropy(df, psi)) == pytest.approx(expected)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_invwishart_entropy__linear_change_of_variables(dim):
    # Identity: S -> A S A' maps scale Psi to A Psi A' and has Jacobian
    # |det A|^(p+1) on symmetric matrices, so h grows by (p+1) ln|det A|
    a = np.array([[2.0, 0.0, 0.0], [0.5, 1.5, 0.0], [-1.0, 0.3, 0.7]])[:dim, :dim]
    scale = np.array([[2.0, 0.3, 0.1], [0.3, 1.0, -0.2], [0.1, -0.2, 1.5]])[:dim, :dim]
    shift = float(invwishart.entropy(6, a @ scale @ a.T)) - float(
        invwishart.entropy(6, scale)
    )
    expected = (dim + 1) * math.log(abs(np.linalg.det(a)))
    assert shift == pytest.approx(expected)


# ---------------------------------------------------------------------------
# yulesimon_cdf
#
# Documented pmf f(k) = alpha B(k, alpha+1), k = 1, 2, ...; summing gives
# F(k) = 1 - k B(k, alpha+1) at integers. For real x a discrete variable has
# F(x) = P(K <= x) = F(floor(x)), and F(x) = 0 for x < 1.
# ---------------------------------------------------------------------------


def test_yulesimon_cdf__alpha_one_integers():
    # alpha = 1: f(k) = 1/(k(k+1)), which telescopes to F(k) = k/(k+1)
    k = np.array([1, 2, 3, 10, 100])
    np.testing.assert_allclose(yulesimon.cdf(k, 1), k / (k + 1))


@pytest.mark.parametrize("alpha", [0.5, 2.0, 3.7, 11.0])
def test_yulesimon_cdf__integers_equal_sum_of_documented_pmf(alpha):
    # Sum of the documented pmf, B(a, b) = Gamma(a)Gamma(b)/Gamma(a+b)
    def pmf(k):
        return alpha * math.exp(
            math.lgamma(k) + math.lgamma(alpha + 1) - math.lgamma(k + alpha + 1)
        )

    for k in (1, 2, 5, 12):
        expected = math.fsum(pmf(j) for j in range(1, k + 1))
        assert float(yulesimon.cdf(k, alpha)) == pytest.approx(expected)


@pytest.mark.parametrize("x, floor", [(1.5, 1), (2.5, 2), (2.999, 2), (7.25, 7)])
def test_yulesimon_cdf__non_integer_x_is_a_step_function(x, floor):
    # P(K <= x) = P(K <= floor(x)) for integer K; alpha = 1 gives k/(k+1),
    # alpha = 2 gives 1 - 2/((k+1)(k+2))
    assert float(yulesimon.cdf(x, 1)) == pytest.approx(floor / (floor + 1))
    expected2 = 1 - 2 / ((floor + 1) * (floor + 2))
    assert float(yulesimon.cdf(x, 2)) == pytest.approx(expected2)


def test_yulesimon_cdf__below_support_and_loc():
    # Support starts at 1, so F(x) = 0 for x < 1
    np.testing.assert_array_equal(yulesimon.cdf([-3, 0, 0.5, 0.99], 2.0), 0.0)
    # Docstring: loc shifts the variable. alpha = 1, k = 5 - 2 = 3 -> 3/4
    assert float(yulesimon.cdf(5, 1, loc=2)) == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# mean_squared_log_error
# Docstring: MSLE = mean((ln(1+y) - ln(1+yhat))^2), RMSLE = sqrt(MSLE)
# ---------------------------------------------------------------------------

E = math.e


@pytest.mark.parametrize(
    "square_root, expected", [(False, 5.0 / 3.0), (True, math.sqrt(5.0 / 3.0))]
)
def test_mean_squared_log_error__logs_by_hand(square_root, expected):
    # Docstring formula: ln(1+y) = 0, 1, 2 and ln(1+yhat) = 0 -> (0 + 1 + 4)/3
    y_true = np.array([0.0, E - 1, E**2 - 1])
    metric = MeanSquaredLogError(square_root=square_root)
    assert float(metric(y_true, np.zeros(3))) == pytest.approx(expected)


def test_mean_squared_log_error__docstring_example_and_default():
    # Docstring example prints 0.017; by the formula it is ln(5/4)^2 / 3
    y_true, y_pred = np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0])
    expected = math.log(5 / 4) ** 2 / 3
    assert float(MeanSquaredLogError()(y_true, y_pred)) == pytest.approx(expected)
    # Docstring: square_root=True is the root of the same quantity
    root = MeanSquaredLogError(square_root=True)(y_true, y_pred)
    assert float(root) == pytest.approx(math.sqrt(expected))


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__symmetric_and_zero_when_equal(square_root):
    metric = MeanSquaredLogError(square_root=square_root)
    a, b = np.array([0.5, 3.0, 8.0, 20.0]), np.array([1.0, 2.0, 9.5, 14.0])
    # Identities of the docstring formula: (u - v)^2 = (v - u)^2, zero if equal
    assert float(metric(a, b)) == pytest.approx(float(metric(b, a)))
    assert float(metric(a, a)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "square_root, expected", [(False, [2.5, 0.5]), (True, [2.5**0.5, 0.5**0.5])]
)
def test_mean_squared_log_error__raw_values_per_variable(square_root, expected):
    # Docstring formula per column (multioutput="raw_values"):
    # column a: log errors 1, 2 -> 5/2; column b: log errors 0, 1 -> 1/2
    y_true = pd.DataFrame({"a": [E - 1, E**2 - 1], "b": [0.0, E - 1]})
    y_pred = pd.DataFrame({"a": [0.0, 0.0], "b": [0.0, 0.0]})
    metric = MeanSquaredLogError(multioutput="raw_values", square_root=square_root)
    np.testing.assert_allclose(np.ravel(metric(y_true, y_pred)), expected)


@pytest.mark.parametrize(
    "square_root, expected", [(False, 3.0), (True, math.sqrt(3.0))]
)
def test_mean_squared_log_error__sample_weight(square_root, expected):
    # __call__ docstring: "Weighted by sample_weight". Squared log errors
    # (0, 1, 4) with weights (0, 1, 2): (0 + 1 + 8)/3. The docs do not say
    # whether to divide by n or by the sum of the weights; both are 3 here
    y_true = np.array([0.0, E - 1, E**2 - 1])
    metric = MeanSquaredLogError(square_root=square_root)
    out = metric(y_true, np.zeros(3), sample_weight=np.array([0.0, 1.0, 2.0]))
    assert float(out) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# psd_array_multitaper
#
# Docstring: "full" divides by the sampling rate and the signal length (a
# density in unit^2/Hz), "length" only by the length, so
# PSD_length = sfreq * PSD_full. Physical check for "full": the PSD integrates
# to the signal power, A^2/2 for a sinusoid of amplitude A (Parseval with
# unit-energy DPSS tapers). output="complex" returns the Fourier coefficients
# per taper whose squared modulus is that power, so for a single taper
# PSD = 2|c|^2 between DC and Nyquist (one-sided spectrum), for either
# normalization.
# ---------------------------------------------------------------------------

SFREQ, N_TIMES, AMP, F0 = 200.0, 1000, 3.0, 40.0


def _sinusoid():
    t = np.arange(N_TIMES) / SFREQ
    return AMP * np.sin(2 * np.pi * F0 * t + 0.3)


@pytest.mark.parametrize(
    "normalization, expected", [("full", AMP**2 / 2), ("length", AMP**2 / 2 * SFREQ)]
)
def test_psd_array_multitaper__power_integrates_to_sinusoid_power(
    normalization, expected
):
    # Parseval and the documented normalization (see above)
    psd, freqs = psd_array_multitaper(
        _sinusoid(), SFREQ, normalization=normalization, output="power"
    )
    # Discrete Fourier frequencies of N_TIMES samples: k * sfreq / N_TIMES
    np.testing.assert_allclose(freqs, np.arange(N_TIMES // 2 + 1) * SFREQ / N_TIMES)
    assert psd.shape == freqs.shape
    assert psd.sum() * (SFREQ / N_TIMES) == pytest.approx(expected, rel=1e-3)
    # Docstring: power is smoothed over +-bandwidth/2, default 8*(sfreq/n_times)
    assert abs(freqs[np.argmax(psd)] - F0) <= 4 * SFREQ / N_TIMES + 1e-9


@pytest.mark.parametrize("normalization", ["full", "length"])
def test_psd_array_multitaper__complex_single_taper_gives_same_psd(normalization):
    x = np.random.default_rng(1).normal(size=N_TIMES)
    # Time-bandwidth product NW = bandwidth * n / (2 sfreq) = 1. Slepian's
    # concentrations are then 0.98 and 0.75, so low_bias (> 90 %) keeps 1 taper
    kw = dict(bandwidth=2 * SFREQ / N_TIMES, low_bias=True, normalization=normalization)
    psd, _ = psd_array_multitaper(x, SFREQ, output="power", **kw)
    coef, freqs, _ = psd_array_multitaper(x, SFREQ, output="complex", **kw)
    assert coef.shape == (1, len(freqs))  # docstring: (n_tapers, n_freqs)
    # Definition of the one-sided PSD, away from DC and Nyquist (see above)
    np.testing.assert_allclose(psd[1:-1], 2 * np.abs(coef[0, 1:-1]) ** 2, rtol=1e-6)


@pytest.mark.parametrize("output", ["power", "complex"])
def test_psd_array_multitaper__full_is_length_divided_by_sfreq_in_power(output):
    # Docstring: the PSD is additionally normalized by the sampling rate. For
    # complex coefficients this is a statement about |c|^2, not about c
    x = np.random.default_rng(2).normal(size=(2, N_TIMES))
    full = psd_array_multitaper(x, SFREQ, normalization="full", output=output)[0]
    length = psd_array_multitaper(x, SFREQ, normalization="length", output=output)[0]
    if output == "complex":
        assert np.iscomplexobj(full) and np.iscomplexobj(length)
        full, length = np.abs(full) ** 2, np.abs(length) ** 2
    np.testing.assert_allclose(full * SFREQ, length, rtol=1e-6)


@pytest.mark.parametrize(
    "normalization, expected", [("full", AMP**2 / 2), ("length", AMP**2 / 2 * SFREQ)]
)
def test_psd_array_multitaper__complex_power_integrates_to_sinusoid_power(
    normalization, expected
):
    # Parseval holds for each unit-energy taper: 2 sum |c|^2 df = A^2/2 ("full")
    coef, freqs, weights = psd_array_multitaper(
        _sinusoid(), SFREQ, normalization=normalization, output="complex"
    )
    assert coef.shape[-1] == len(freqs)
    assert coef.shape[0] > 1  # several tapers at the default bandwidth
    assert np.shape(weights)[-2] == coef.shape[0]  # docstring: weights per taper
    power = 2 * (np.abs(coef) ** 2).sum(axis=-1) * SFREQ / N_TIMES
    np.testing.assert_allclose(power, expected, rtol=1e-3)


def test_psd_array_multitaper__fmin_fmax_and_quadratic_scaling():
    x = np.random.default_rng(3).normal(size=N_TIMES)
    psd, freqs = psd_array_multitaper(x, SFREQ, fmin=10, fmax=20)
    # Docstring: only frequencies of interest between fmin and fmax are returned
    assert freqs[0] == pytest.approx(10) and freqs[-1] == pytest.approx(20)
    # Identity: power is quadratic in the signal
    psd2, _ = psd_array_multitaper(2 * x, SFREQ, fmin=10, fmax=20)
    np.testing.assert_allclose(psd2, 4 * psd, rtol=1e-6)


# ---------------------------------------------------------------------------
# cholesky_update
#
# Docstring: Cholesky factor of L L' + coef x x'. The Cholesky factor with a
# positive diagonal is unique, so np.linalg.cholesky of that matrix is the
# expected value. Tolerances allow for JAX's default 32-bit floats.
# ---------------------------------------------------------------------------

L2 = np.array([[2.0, 0.0], [1.0, 1.5]])
X2 = np.array([0.5, -1.0])
L3 = np.array([[2.0, 0.0, 0.0], [0.6, 1.5, 0.0], [-0.4, 0.3, 1.2]])
X3 = np.array([0.8, -0.5, 1.1])


def test_cholesky_update__identity_by_hand():
    # Docstring definition: I + (1,1)(1,1)' = [[2,1],[1,2]], whose factor is
    # [[sqrt2, 0], [1/sqrt2, sqrt(3/2)]]
    out = np.asarray(cholesky_update(np.eye(2), np.ones(2), 1.0))
    expected = [[math.sqrt(2), 0], [1 / math.sqrt(2), math.sqrt(1.5)]]
    np.testing.assert_allclose(out, expected, atol=1e-5)
    # I + 3 e1 e1' = diag(4, 1), factor diag(2, 1)
    out = np.asarray(cholesky_update(np.eye(2), np.array([1.0, 0.0]), 3.0))
    np.testing.assert_allclose(out, np.diag([2.0, 1.0]), atol=1e-5)


@pytest.mark.parametrize("coef", [0.0, 0.3, 1.0, 2.5, -0.2])
@pytest.mark.parametrize("L, x", [(L2, X2), (L3, X3)], ids=["2x2", "3x3"])
def test_cholesky_update__matches_factor_of_updated_matrix(L, x, coef):
    # Docstring definition and uniqueness of the factor. coef = -0.2 is a
    # downdate; both updated matrices are still positive definite
    expected = np.linalg.cholesky(L @ L.T + coef * np.outer(x, x))
    out = np.asarray(cholesky_update(L, x, coef))
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)


def test_cholesky_update__default_coef_is_one():
    # Docstring signature: coef=1
    expected = np.linalg.cholesky(L3 @ L3.T + np.outer(X3, X3))
    out = np.asarray(cholesky_update(L3, X3))
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("coef", [0.5, 4.0])
def test_cholesky_update__determinant_lemma(coef):
    # Matrix determinant lemma:
    # det(LL' + c xx') = det(L)^2 (1 + c |L^-1 x|^2)
    out = np.asarray(cholesky_update(L3, X3, coef))
    z = np.linalg.solve(L3, X3)
    expected = np.prod(np.diag(L3)) * math.sqrt(1 + coef * z @ z)
    assert np.prod(np.diag(out)) == pytest.approx(expected, rel=1e-4)
    np.testing.assert_allclose(np.triu(out, 1), 0, atol=1e-6)  # lower triangular


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios
#
# CVaR range = CVaR_alpha of losses + CVaR_beta of gains (docstring; Cajas, cited
# there). An OWA operator applies its weights to the ordered values, here the
# returns from lowest to highest, so w . sort(X) must equal the CVaR range.
# CVaR_a(L) = min_c c + E[(L - c)+]/a (Rockafellar & Uryasev; same form as the
# CVaR_Hist docstring), and the minimum is attained at one of the outcomes.
# ---------------------------------------------------------------------------


def _cvar(losses, probs, a):
    return min(c + probs @ np.maximum(losses - c, 0) / a for c in losses)


def _cvrg(x, p, alpha, beta):
    return _cvar(-x, p, alpha) + _cvar(x, p, beta)


def _col(v):
    return np.asarray(v, dtype=float).reshape(-1, 1)


def _owa(x, p, **kw):
    return np.asarray(rk.owa_cvrg_scenarios(_col(x), _col(p), **kw), dtype=float)


def test_owa_cvrg_scenarios__equal_probabilities_by_hand():
    x = np.arange(10.0) - 4
    p = np.full(10, 0.1)
    # CVaR weights are -p_i/alpha on the lowest alpha of probability and
    # +p_i/beta on the highest beta, with a partial weight at the boundary.
    # alpha = 0.25 covers 2.5 scenarios of 0.1: 0.4, 0.4, 0.2
    w = _owa(x, p, alpha=0.25)
    assert w.shape == (10, 1)  # docstring: Tx1
    expected = [-0.4, -0.4, -0.2, 0, 0, 0, 0, 0.2, 0.4, 0.4]
    np.testing.assert_allclose(w.ravel(), expected, atol=1e-9)


def test_owa_cvrg_scenarios__equal_probabilities_different_beta():
    x = np.arange(10.0) - 4
    p = np.full(10, 0.1)
    # Same rule: alpha = 0.2 covers 2 scenarios (1/2 each), beta = 0.4 covers 4
    w = _owa(x, p, alpha=0.2, beta=0.4)
    expected = [-0.5, -0.5, 0, 0, 0, 0, 0.25, 0.25, 0.25, 0.25]
    np.testing.assert_allclose(w.ravel(), expected, atol=1e-9)


def test_owa_cvrg_scenarios__unequal_probabilities_sorted_returns():
    x = np.array([-5.0, -2.0, 0.0, 1.0, 4.0, 7.0])
    p = np.array([0.05, 0.20, 0.25, 0.25, 0.15, 0.10])
    # Same rule, alpha = 0.1: 0.05 from x1, 0.05 from x2 -> -0.5, -0.5
    # beta = 0.2: 0.10 from x6, 0.10 from x5 -> 0.5, 0.5
    w = _owa(x, p, alpha=0.1, beta=0.2)
    np.testing.assert_allclose(w.ravel(), [-0.5, -0.5, 0, 0, 0.5, 0.5], atol=1e-9)
    # Range = (0.5*5 + 0.5*2) + (0.5*4 + 0.5*7) = 3.5 + 5.5
    assert float(w.ravel() @ x) == pytest.approx(9.0)


@pytest.mark.parametrize("alpha, beta", [(0.05, None), (0.1, 0.3), (0.35, 0.15)])
@pytest.mark.parametrize("equal", [True, False], ids=["equal", "unequal"])
def test_owa_cvrg_scenarios__reproduces_cvar_range_unsorted(alpha, beta, equal):
    rng = np.random.default_rng(5)
    x = rng.normal(size=15)
    p = np.full(15, 1 / 15) if equal else rng.dirichlet(np.full(15, 2.0))
    # Definition of the CVaR range (see above); docstring: beta=None means alpha
    expected = _cvrg(x, p, alpha, alpha if beta is None else beta)
    w = _owa(x, p, alpha=alpha, beta=beta).ravel()
    assert float(w @ np.sort(x)) == pytest.approx(expected)


def test_owa_cvrg_scenarios__weights_sum_to_zero():
    # Identity: CVaR is translation equivariant, so the range does not change when
    # a constant is added to all returns; hence the weights sum to 0
    rng = np.random.default_rng(6)
    x = rng.normal(size=12)
    for p in (np.full(12, 1 / 12), rng.dirichlet(np.ones(12))):
        w = _owa(x, p, alpha=0.2, beta=0.1)
        assert w.sum() == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# degree_days_below_approximation
#
# Docstring Notes (Spinoni et al. 2018), daily contribution:
#   thresh > tasmax           : thresh - tas
#   tasmax >= thresh > tas    : (thresh - tasmin)/2 - (tasmax - thresh)/4
#   tas >= thresh > tasmin    : (thresh - tasmin)/4
#   tasmin > thresh           : 0
# summed over each period of `freq`. A kelvin and a degree Celsius are the same
# size, so degree days do not depend on which of the two units the inputs use.
# ---------------------------------------------------------------------------

# (tasmax, tas, tasmin) in degC and the contribution for thresh = 17 degC
DAYS = [
    ((12.0, 9.0, 4.0), 8.0),  # below: 17 - 9
    ((21.0, 14.0, 9.0), 3.0),  # (17 - 9)/2 - (21 - 17)/4
    ((25.0, 19.0, 11.0), 1.5),  # (17 - 11)/4
    ((30.0, 24.0, 20.0), 0.0),  # above
]


def _to_unit(values, unit):
    values = np.asarray(values, dtype=float)
    if unit == "K":
        return values + 273.15
    if unit == "degF":
        return values * 9 / 5 + 32
    return values


def _series(values, unit, start="2001-01-01"):
    time = pd.date_range(start, periods=len(values), freq="D")
    return xr.DataArray(
        _to_unit(values, unit),
        dims="time",
        coords={"time": time},
        attrs={"units": unit},
    )


def _ddb(days, thresh="17 degC", units=("degC", "degC", "degC"), freq="MS", **kw):
    """Units are given in the order tasmax, tas, tasmin."""
    tmax, tas, tmin = zip(*days)
    return degree_days_below_approximation(
        tasmax=_series(tmax, units[0], **kw),
        tas=_series(tas, units[1], **kw),
        tasmin=_series(tmin, units[2], **kw),
        thresh=thresh,
        freq=freq,
    )


@pytest.mark.parametrize("day, expected", DAYS, ids=["below", "upper", "lower", "above"])
def test_degree_days_below_approximation__each_case_same_unit(day, expected):
    # Docstring Notes, one case at a time; three equal days (xclim needs at least
    # three dates to infer the daily frequency) accumulate three times the value
    out = _ddb([day] * 3)
    np.testing.assert_allclose(out.values, [3 * expected], atol=1e-6)


def test_degree_days_below_approximation__sums_over_each_period():
    # Docstring: contributions are accumulated at frequency `freq`. 30 and 31
    # January hold the first two cases (8 + 3), 1 and 2 February the others
    out = _ddb([d for d, _ in DAYS], start="2001-01-30")
    np.testing.assert_allclose(out.values, [11.0, 1.5], atol=1e-6)


@pytest.mark.parametrize(
    "day, expected",
    [
        ((17.0, 10.0, 5.0), 6.0),  # thresh = tasmax: second case, (17 - 5)/2
        ((25.0, 17.0, 5.0), 3.0),  # thresh = tas: third case, (17 - 5)/4
        ((25.0, 20.0, 17.0), 0.0),  # thresh = tasmin: third case tends to 0
    ],
    ids=["tasmax", "tas", "tasmin"],
)
def test_degree_days_below_approximation__threshold_on_a_boundary(day, expected):
    # Docstring Notes: the inequalities say which case holds at equality
    # (three equal days, as above)
    out = _ddb([day] * 3)
    np.testing.assert_allclose(out.values, [3 * expected], atol=1e-6)


@pytest.mark.parametrize(
    "units, thresh",
    [
        (("K", "K", "K"), "17 degC"),
        (("degC", "degC", "degC"), "290.15 K"),
        (("K", "degC", "degC"), "17 degC"),
        (("degC", "degC", "K"), "17 degC"),
        (("degC", "K", "degC"), "17 degC"),
        (("K", "degC", "K"), "290.15 K"),
    ],
)
def test_degree_days_below_approximation__different_units(units, thresh):
    # Same days in mixed units: 8 + 3 + 1.5 + 0 degree days (see above)
    out = _ddb([d for d, _ in DAYS], thresh=thresh, units=units)
    np.testing.assert_allclose(out.values, [12.5], atol=1e-3)


@pytest.mark.parametrize("units", [("degF", "degC", "degC"), ("degC", "degC", "degF")])
def test_degree_days_below_approximation__fahrenheit_extremes(units):
    # Same days with one extreme in degF; tas and thresh stay in degC, so the
    # result is still in kelvin days: 12.5
    out = _ddb([d for d, _ in DAYS], units=units)
    np.testing.assert_allclose(out.values, [12.5], atol=1e-3)
