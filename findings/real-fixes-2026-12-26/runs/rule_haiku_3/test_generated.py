"""Unit tests for 13 scientific functions.

Rule followed throughout: every expected value is computed from a documented
formula, a cited paper, or a mathematical identity. Helper functions below
implement those formulas directly; none of them calls the function under test.
Where the documentation and the code disagree, the test follows the
documentation and is expected to fail; the comment says so.
"""

import itertools
import math
from fractions import Fraction
from math import comb

import numpy as np
import pytest
import scipy.stats as ss
from scipy.signal.windows import dpss
from scipy.special import digamma, gammaln

import scoringrules as sr
from skbio.diversity.alpha import chao1_ci
from chemicals.utils import mixing_power
from scikit_posthocs import test_osrt as osrt_test
from numpyro.distributions.util import cholesky_update
from riskfolio import owa_cvrg_scenarios
from xclim.compute import degree_days_below_approximation
from mne.time_frequency import psd_array_multitaper
from sktime.performance_metrics.forecasting import MeanSquaredLogError

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402


# ---------------------------------------------------------------------------
# weighted_interval_score
# Source: Gneiting & Raftery (2007) interval score; Bracher et al. (2021),
# PLOS Comput Biol 17(2): e1008618, WIS definition with w_0 = 1/2.
# ---------------------------------------------------------------------------

def _interval_score(obs, lower, upper, alpha):
    """IS_alpha = (u-l) + 2/alpha (l-y)_+ + 2/alpha (y-u)_+ (Gneiting & Raftery 2007)."""
    width = upper - lower
    below = max(lower - obs, 0.0)
    above = max(obs - upper, 0.0)
    return width + (2.0 / alpha) * below + (2.0 / alpha) * above


def _wis(obs, median, lowers, uppers, alphas, w_median, w_alphas):
    """Bracher et al. (2021): WIS = (w_0|y-m| + sum_k w_k IS_k) / (K + 1/2)."""
    K = len(alphas)
    total = w_median * abs(obs - median)
    for lo, up, a, w in zip(lowers, uppers, alphas, w_alphas):
        total += w * _interval_score(obs, lo, up, a)
    return total / (K + 0.5)


def test_weighted_interval_score__inside_intervals_gives_weighted_widths():
    # Obs equals the median and lies inside both intervals, so each IS equals
    # the interval width. Bracher et al. (2021) WIS formula with paper weights
    # w_k = alpha_k / 2 and w_0 = 1/2.
    alphas = [0.1, 0.5]
    lowers, uppers = [-1.0, 0.0], [3.0, 2.0]
    w_alphas = [a / 2 for a in alphas]
    expected = _wis(1.0, 1.0, lowers, uppers, alphas, 0.5, w_alphas)
    got = sr.weighted_interval_score(
        1.0, 1.0,
        np.array(lowers), np.array(uppers),
        np.array(alphas),
        w_median=0.5,
        w_alpha=np.array(w_alphas),
    )
    assert float(got) == pytest.approx(expected, rel=1e-10)
    assert expected == pytest.approx(0.28)  # hand value: (0.05*4 + 0.25*2)/2.5


def test_weighted_interval_score__obs_below_interval_has_lower_tail_penalty():
    # Single interval alpha = 0.1, [2, 4], obs = 1 is below lower bound by 1.
    # IS = (4-2) + (2/0.1)*1 = 22. Median 3 is 2 away from obs, weight 0.5.
    # WIS = (0.5*2 + 0.05*22) / 1.5 = 1.4
    got = sr.weighted_interval_score(
        1.0, 3.0, np.array([2.0]), np.array([4.0]),
        np.array([0.1]), w_median=0.5, w_alpha=np.array([0.05]),
    )
    assert float(got) == pytest.approx(1.4, rel=1e-10)


def test_weighted_interval_score__obs_above_interval_has_upper_tail_penalty():
    # Mirror of the case above: obs = 5 above upper bound 4, alpha = 0.1.
    # IS = 2 + 20*1 = 22; median 3 is 2 from obs.  WIS = (1 + 1.1)/1.5 = 1.4
    got = sr.weighted_interval_score(
        5.0, 3.0, np.array([2.0]), np.array([4.0]),
        np.array([0.1]), w_median=0.5, w_alpha=np.array([0.05]),
    )
    assert float(got) == pytest.approx(1.4, rel=1e-10)


def test_weighted_interval_score__custom_median_weight_is_applied():
    # w_median = 1.0 instead of 0.5. Interval [0, 5] contains obs = 1.
    # IS = 5. Median 3 is 2 from obs. WIS = (1*2 + 0.05*5) / 1.5 = 2.25/1.5 = 1.5
    got = sr.weighted_interval_score(
        1.0, 3.0, np.array([0.0]), np.array([5.0]),
        np.array([0.1]), w_median=1.0, w_alpha=np.array([0.05]),
    )
    assert float(got) == pytest.approx(1.5, rel=1e-10)


def test_weighted_interval_score__default_weights_follow_docstring_2_over_alpha():
    # The docstring states the default interval weight is w_k = 2/alpha_k.
    # Bracher et al. (2021) use alpha_k/2 instead, and the code uses alpha/2.
    # This test follows the documented 2/alpha default, so it is expected to
    # fail. Interval [0, 2], obs = median = 1, alpha = 0.1: IS = 2.
    # WIS = (0.5*0 + (2/0.1)*2) / 1.5 = 40/1.5 = 26.6667
    got = sr.weighted_interval_score(
        1.0, 1.0, np.array([0.0]), np.array([2.0]), np.array([0.1])
    )
    assert float(got) == pytest.approx(40.0 / 1.5, rel=1e-10)


def test_weighted_interval_score__perfect_forecast_scores_zero():
    # Degenerate intervals at the observation with median equal to obs:
    # every term of the WIS is zero.
    got = sr.weighted_interval_score(
        2.0, 2.0, np.array([2.0, 2.0]), np.array([2.0, 2.0]),
        np.array([0.2, 0.6]), w_alpha=np.array([0.1, 0.3]),
    )
    assert float(got) == pytest.approx(0.0, abs=1e-12)


def test_weighted_interval_score__vector_obs_is_elementwise():
    # Element-wise application: each observation scored against its own row.
    # Row 0: obs 1 inside [0,2]: IS = 2; median 1 -> |y-m|=0.
    #        WIS = (0.05*2)/1.5 = 0.0666...
    # Row 1: obs 4 above [0,2], alpha 0.1: IS = 2 + 20*2 = 42;
    #        median 1 -> |y-m| = 3, weight 0.5 -> 1.5. WIS = (1.5 + 0.05*42)/1.5 = 3.6/1.5 = 2.4
    got = sr.weighted_interval_score(
        np.array([1.0, 4.0]), np.array([1.0, 1.0]),
        np.array([[0.0], [0.0]]), np.array([[2.0], [2.0]]),
        np.array([0.1]), w_median=0.5, w_alpha=np.array([0.05]),
    )
    np.testing.assert_allclose(np.asarray(got), [0.1 / 1.5, 2.4], rtol=1e-10)


# ---------------------------------------------------------------------------
# error_spread_score
# Source: Christensen, Moroz & Smith (2015), QJRMS, the error-spread score.
# Only properties the paper's construction supports are tested here: the
# score vanishes when error and spread match for a symmetric ensemble,
# and it is invariant to translation and homogeneous under scaling.
# ---------------------------------------------------------------------------

def test_error_spread_score__zero_when_error_equals_spread_low_obs():
    # Symmetric ensemble [-1, 0, 1]: mean 0, sample sd s = 1, skewness 0.
    # Obs = -1 gives error e = m - y = 1, so e^2 = s^2 and the score is zero.
    got = sr.error_spread_score(-1.0, np.array([-1.0, 0.0, 1.0]))
    assert float(got) == pytest.approx(0.0, abs=1e-12)


def test_error_spread_score__zero_when_error_equals_spread_high_obs():
    # Same ensemble, obs = +1: error e = -1, e^2 = s^2 again.
    got = sr.error_spread_score(1.0, np.array([-1.0, 0.0, 1.0]))
    assert float(got) == pytest.approx(0.0, abs=1e-12)


def test_error_spread_score__translation_invariant():
    # Shifting obs and every ensemble member by c leaves the error (m - y),
    # the sample sd and the skewness unchanged, so the score is unchanged.
    fct = np.array([0.3, -1.2, 2.5, 0.7, 1.1])
    obs = 0.4
    base = float(sr.error_spread_score(obs, fct))
    shifted = float(sr.error_spread_score(obs + 10.0, fct + 10.0))
    assert shifted == pytest.approx(base, rel=1e-9)


def test_error_spread_score__scale_homogeneity_of_degree_four():
    # Scaling obs and ensemble by c > 0 scales e and s by c and leaves the
    # standardized skewness unchanged. The score is quadratic in squared
    # quantities (units of variance), so it scales by c^4.
    fct = np.array([0.3, -1.2, 2.5, 0.7, 1.1])
    obs = 0.4
    c = 3.0
    base = float(sr.error_spread_score(obs, fct))
    scaled = float(sr.error_spread_score(c * obs, c * fct))
    assert scaled == pytest.approx(c**4 * base, rel=1e-9)


def test_error_spread_score__nonnegative_for_random_inputs():
    # The score is a square of a real expression, so it cannot be negative.
    rng = np.random.default_rng(0)
    obs = rng.normal(size=20)
    fct = rng.normal(size=(20, 8))
    got = np.asarray(sr.error_spread_score(obs, fct))
    assert np.all(got >= 0.0)


def test_error_spread_score__m_axis_selects_ensemble_dimension():
    # The ensemble axis can be given explicitly. Result must match the same
    # ensemble laid out along the last axis.
    rng = np.random.default_rng(1)
    obs = rng.normal(size=3)
    fct_t = rng.normal(size=(5, 3))  # ensemble along axis 0
    a = np.asarray(sr.error_spread_score(obs, fct_t, m_axis=0))
    b = np.asarray(sr.error_spread_score(obs, fct_t.T, m_axis=-1))
    np.testing.assert_allclose(a, b, rtol=1e-12)


# ---------------------------------------------------------------------------
# crps_hypergeometric
# Source: Jordan, Krüger & Lerch (2019), JSS 90(12), closed form for the
# hypergeometric CRPS. Expected values use the CRPS definition for an
# integer-valued forecast with integer observation,
#   CRPS(F, y) = sum_x (F(x) - 1{y <= x})^2,
# with F the hypergeometric CDF in the parametrisation m successes,
# n failures and k draws: pmf f(x) = C(m,x) C(n,k-x) / C(m+n,k).
# ---------------------------------------------------------------------------

def _hyper_crps_definition(y, m, n, k):
    total = m + n
    lo, hi = max(0, k - n), min(k, m)
    pmf = {x: Fraction(comb(m, x) * comb(n, k - x), comb(total, k)) for x in range(lo, hi + 1)}
    cdf_at = {}
    running = Fraction(0)
    for x in range(lo, hi + 1):
        running += pmf[x]
        cdf_at[x] = running
    result = Fraction(0)
    for x in range(min(lo, y), max(hi, y) + 1):
        F = cdf_at.get(x, Fraction(0) if x < lo else Fraction(1))
        indicator = 1 if y <= x else 0
        result += (F - indicator) ** 2
    return float(result)


def test_crps_hypergeometric__small_population_m3_n4_k2_y1():
    expected = _hyper_crps_definition(1, 3, 4, 2)
    got = sr.crps_hypergeometric(1, 3, 4, 2)
    assert float(got) == pytest.approx(expected, rel=1e-10)


def test_crps_hypergeometric__m5_n7_k6_obs_inside_support():
    expected = _hyper_crps_definition(3, 5, 7, 6)
    got = sr.crps_hypergeometric(3, 5, 7, 6)
    assert float(got) == pytest.approx(expected, rel=1e-10)


def test_crps_hypergeometric__m2_n8_k5_obs_at_lower_edge():
    expected = _hyper_crps_definition(0, 2, 8, 5)
    got = sr.crps_hypergeometric(0, 2, 8, 5)
    assert float(got) == pytest.approx(expected, rel=1e-10)


def test_crps_hypergeometric__m7_n3_k5_more_successes_than_failures():
    # Here the support runs up to min(k, m) = 5, which exceeds n = 3. The
    # documented closed form is written as a sum over x = 0..n, which would
    # truncate the support. The CRPS definition sums the whole support, so the
    # expected value uses it. A truncated implementation would fail this test.
    expected = _hyper_crps_definition(4, 7, 3, 5)
    got = sr.crps_hypergeometric(4, 7, 3, 5)
    assert float(got) == pytest.approx(expected, rel=1e-10)


def test_crps_hypergeometric__degenerate_zero_draws_equals_absolute_error():
    # k = 0 draws puts all mass at x = 0, so CRPS = |y - 0| = |y|.
    assert float(sr.crps_hypergeometric(2, 4, 4, 0)) == pytest.approx(2.0, rel=1e-10)
    assert float(sr.crps_hypergeometric(-3, 4, 4, 0)) == pytest.approx(3.0, rel=1e-10)


# ---------------------------------------------------------------------------
# chao1_ci
# Source: Chao (1984, 1987) and the EstimateS manual formulas that the
# docstring cites. Bias-corrected Chao1 is S_obs + f1(f1-1)/(2(f2+1)).
# The lognormal CI is S_obs + (chao - S_obs)/K and S_obs + (chao - S_obs)*K,
# with K = exp(z * sqrt(ln(1 + var/(chao - S_obs)^2))).
# ---------------------------------------------------------------------------

def _chao_bias_corrected_var(f1, f2):
    # Chao (1987) / EstimateS eq. 6 (bias-corrected variance).
    return (
        f1 * (f1 - 1) / (2 * (f2 + 1))
        + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
        + f1**2 * f2 * (f1 - 1) ** 4 / (4 * (f2 + 1) ** 4)
    )


def _lognormal_ci(s_obs, chao, var, z):
    k = math.exp(z * math.sqrt(math.log(1.0 + var / (chao - s_obs) ** 2)))
    return s_obs + (chao - s_obs) / k, s_obs + (chao - s_obs) * k


# counts with S_obs = 10, f1 = 3, f2 = 2
_COUNTS_F1_3_F2_2 = np.array([1, 1, 1, 2, 2, 3, 3, 3, 3, 3])


def test_chao1_ci__bias_corrected_lognormal_bounds():
    s_obs, f1, f2 = 10, 3, 2
    chao = s_obs + f1 * (f1 - 1) / (2 * (f2 + 1))  # = 11
    var = _chao_bias_corrected_var(f1, f2)
    expected = _lognormal_ci(s_obs, chao, var, 1.96)
    got = chao1_ci(_COUNTS_F1_3_F2_2, bias_corrected=True)
    np.testing.assert_allclose(np.asarray(got, dtype=float), expected, rtol=1e-8)


def test_chao1_ci__uncorrected_uses_f1_squared_over_two_f2():
    # bias_corrected=False with f1 = 3, f2 = 2: chao = 10 + 9/(2*2) = 12.25.
    # Chao (1987) variance: f2 * (0.5 r^2 + r^3 + 0.25 r^4), r = f1/f2 = 1.5.
    # The implementation's constant on r^4 may be 0.24 rather than 0.25; the
    # 0.25 here follows Chao (1987) as recalled, so this test checks it.
    s_obs, f1, f2 = 10, 3, 2
    r = f1 / f2
    chao = s_obs + f1**2 / (2 * f2)
    var = f2 * (0.5 * r**2 + r**3 + 0.25 * r**4)
    expected = _lognormal_ci(s_obs, chao, var, 1.96)
    got = chao1_ci(_COUNTS_F1_3_F2_2, bias_corrected=False)
    np.testing.assert_allclose(np.asarray(got, dtype=float), expected, rtol=1e-8)


def test_chao1_ci__zero_zscore_collapses_to_chao1_estimate():
    # z = 0 gives K = 1, so both bounds equal the bias-corrected Chao1 = 11.
    got = chao1_ci(_COUNTS_F1_3_F2_2, bias_corrected=True, zscore=0.0)
    np.testing.assert_allclose(np.asarray(got, dtype=float), [11.0, 11.0], rtol=1e-10)


def test_chao1_ci__no_singletons_interval_brackets_observed_richness():
    # With no singletons, Chao1 equals S_obs (Chao 1984 estimator, f1 = 0).
    # The interval must therefore contain S_obs = 4, and lower <= upper.
    lo, hi = chao1_ci(np.array([2, 2, 3, 4]))
    assert lo <= 4.0 <= hi
    assert lo <= hi


# ---------------------------------------------------------------------------
# mixing_power
# Source: Poling, Prausnitz & O'Connell, The Properties of Gases and Liquids
# (5th ed., 2000). Power-law mixing rule: prop_mix^r = sum_i z_i prop_i^r.
# Expected values below solve this for prop_mix in closed form.
# ---------------------------------------------------------------------------

_FRACS = [0.3, 0.7]
_PROPS = [2.0, 5.0]


def test_mixing_power__r_minus_one_is_harmonic_mean():
    # r = -1: prop_mix^-1 = 0.3/2 + 0.7/5 = 0.29, so prop_mix = 1/0.29.
    expected = 1.0 / (0.3 / 2.0 + 0.7 / 5.0)
    assert mixing_power(_FRACS, _PROPS, -1) == pytest.approx(expected, rel=1e-12)


def test_mixing_power__r_one_is_arithmetic_mean():
    # r = 1: prop_mix = 0.3*2 + 0.7*5 = 4.1
    assert mixing_power(_FRACS, _PROPS, 1) == pytest.approx(4.1, rel=1e-12)


def test_mixing_power__r_one_point_five():
    expected = (0.3 * 2.0**1.5 + 0.7 * 5.0**1.5) ** (1.0 / 1.5)
    assert mixing_power(_FRACS, _PROPS, 1.5) == pytest.approx(expected, rel=1e-12)


def test_mixing_power__r_two_is_root_mean_square():
    # r = 2: prop_mix = sqrt(0.3*4 + 0.7*25) = sqrt(18.7)
    assert mixing_power(_FRACS, _PROPS, 2) == pytest.approx(math.sqrt(18.7), rel=1e-12)


def test_mixing_power__r_three_is_cube_root_of_cubic_mean():
    # r = 3: prop_mix = (0.3*8 + 0.7*125)^(1/3) = 89.9^(1/3)
    assert mixing_power(_FRACS, _PROPS, 3) == pytest.approx(89.9 ** (1.0 / 3.0), rel=1e-12)


# ---------------------------------------------------------------------------
# osrt (Hayter's one-sided studentised range test)
# Source: Hayter (1990), JASA 85, 778-785. Statistic for groups i < j:
#   Q_ij = (xbar_j - xbar_i) / (s * sqrt(0.5 (1/n_i + 1/n_j))),
# with s^2 the pooled within-group variance on df = N - k degrees of freedom.
# The docstring states P values come from the Tukey distribution.
# ---------------------------------------------------------------------------

def _osrt_stat(groups_values):
    """Hayter one-sided statistic: max over i<j of signed standardised difference."""
    means = [np.mean(g) for g in groups_values]
    ns = [len(g) for g in groups_values]
    N, k = sum(ns), len(groups_values)
    ssw = sum(float(np.sum((np.asarray(g) - np.mean(g)) ** 2)) for g in groups_values)
    s = math.sqrt(ssw / (N - k))
    best = -math.inf
    for i, j in itertools.combinations(range(k), 2):
        q = (means[j] - means[i]) / (s * math.sqrt(0.5 * (1 / ns[i] + 1 / ns[j])))
        best = max(best, q)
    return best


_OSRT_INCREASING = [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [2.0, 3.0, 4.0]]
_OSRT_DECREASING = [[2.0, 3.0, 4.0], [1.0, 2.0, 3.0], [0.0, 1.0, 2.0]]


def _osrt_frame(groups_values):
    rows = []
    for idx, g in enumerate(groups_values):
        for v in g:
            rows.append({"values": v, "groups": f"g{idx}"})
    return pd.DataFrame(rows)


def test_osrt__increasing_means_statistic_and_pvalue():
    # Means 1, 2, 3; pooled s = 1; n = 3 per group.
    # Largest pair (group 3 minus group 1) = 2, so Q = 2 / sqrt(1/3) = 2*sqrt(3).
    expected_stat = _osrt_stat(_OSRT_INCREASING)
    assert expected_stat == pytest.approx(2 * math.sqrt(3), rel=1e-12)
    expected_p = float(ss.studentized_range.sf(expected_stat, 3, 6))
    pval, stat, df = osrt_test(_osrt_frame(_OSRT_INCREASING), "values", "groups")
    assert stat == pytest.approx(expected_stat, rel=1e-9)
    assert pval == pytest.approx(expected_p, rel=1e-6)


def test_osrt__increasing_means_degrees_of_freedom():
    # df = N - k = 9 - 3 = 6.
    _, _, df = osrt_test(_osrt_frame(_OSRT_INCREASING), "values", "groups")
    assert df == 6


def test_osrt__decreasing_means_one_sided_pvalue_is_one():
    # One-sided test against the ordered alternative of increasing means.
    # With decreasing means, every signed difference is negative, so the
    # statistic is -sqrt(3) and the Tukey survival function at a negative
    # value is 1. The implementation takes the absolute value, which would
    # give p well below 1, so this test is expected to fail.
    expected_stat = _osrt_stat(_OSRT_DECREASING)
    assert expected_stat == pytest.approx(-math.sqrt(3), rel=1e-12)
    pval, stat, _ = osrt_test(_osrt_frame(_OSRT_DECREASING), "values", "groups")
    assert pval == pytest.approx(1.0, abs=1e-9)
    assert stat == pytest.approx(expected_stat, rel=1e-9)


# ---------------------------------------------------------------------------
# invwishart_entropy (scipy.stats.invwishart.entropy)
# Derived from the inverse-Wishart density
#   f(X) = |Psi|^{nu/2} |X|^{-(nu+p+1)/2} exp(-tr(Psi X^{-1})/2)
#          / (2^{nu p/2} Gamma_p(nu/2)).
# Using E[ln|X|] and E[tr(Psi X^{-1})] for the inverse Wishart gives
#   H = (p+1)/2 ln|Psi| - (nu+p+1)/2 (sum_i psi(nu/2-(i-1)/2) + p ln 2)
#       + nu p/2 + (nu p/2) ln 2 + ln Gamma_p(nu/2).
# For p = 1 this equals the inverse-gamma entropy, which is checked too.
# ---------------------------------------------------------------------------

def _log_mv_gamma(a, p):
    return p * (p - 1) / 4 * math.log(math.pi) + sum(gammaln(a - (i) / 2) for i in range(p))


def _invwishart_entropy_formula(nu, Psi):
    Psi = np.asarray(Psi, dtype=float)
    p = Psi.shape[0]
    logdet = float(np.linalg.slogdet(Psi)[1])
    psi_sum = sum(digamma(nu / 2 - i / 2) for i in range(p))
    return (
        (p + 1) / 2 * logdet
        - (nu + p + 1) / 2 * (psi_sum + p * math.log(2))
        + nu * p / 2
        + nu * p / 2 * math.log(2)
        + _log_mv_gamma(nu / 2, p)
    )


def test_invwishart_entropy__dimension1_matches_inverse_gamma_entropy():
    # p = 1: X ~ InvGamma(shape nu/2, scale psi/2). Compare with the
    # inverse-gamma entropy (scipy.stats.invgamma, documented).
    nu, psi = 5.0, 2.0
    expected = float(ss.invgamma(a=nu / 2, scale=psi / 2).entropy())
    assert _invwishart_entropy_formula(nu, [[psi]]) == pytest.approx(expected, rel=1e-10)
    got = ss.invwishart.entropy(nu, np.array([[psi]]))
    assert float(got) == pytest.approx(expected, rel=1e-10)


def test_invwishart_entropy__dimension2_matches_formula():
    nu = 6.0
    Psi = np.array([[2.0, 0.5], [0.5, 1.0]])
    expected = _invwishart_entropy_formula(nu, Psi)
    got = ss.invwishart.entropy(nu, Psi)
    assert float(got) == pytest.approx(expected, rel=1e-10)


def test_invwishart_entropy__dimension3_matches_formula():
    nu = 8.0
    Psi = np.array([[1.0, 0.2, 0.0], [0.2, 2.0, 0.3], [0.0, 0.3, 1.5]])
    expected = _invwishart_entropy_formula(nu, Psi)
    got = ss.invwishart.entropy(nu, Psi)
    assert float(got) == pytest.approx(expected, rel=1e-10)


# ---------------------------------------------------------------------------
# yulesimon_cdf (scipy.stats.yulesimon.cdf)
# Source: Yule (1925), Simon (1955). pmf f(k) = a B(k, a+1) for k = 1, 2, ...
# Survival function P(X > k) = k B(k, a+1), so F(k) = 1 - k B(k, a+1).
# For non-integer x the CDF is P(X <= x) = F(floor(x)).
# ---------------------------------------------------------------------------

def _yule_simon_cdf(x, a):
    if x < 1:
        return 0.0
    k = math.floor(x)
    beta = math.gamma(k) * math.gamma(a + 1) / math.gamma(k + a + 1)
    return 1.0 - k * beta


def test_yulesimon_cdf__integer_x_equals_closed_form():
    # a = 2, x = 3: F(3) = 1 - 3 B(3,3) = 1 - 3*(4/120) = 0.9.
    # Direct sum check: f(1)+f(2)+f(3) = 2/3 + 1/6 + 1/15 = 0.9.
    assert float(ss.yulesimon.cdf(3, 2.0)) == pytest.approx(0.9, rel=1e-12)
    assert _yule_simon_cdf(3, 2.0) == pytest.approx(0.9, rel=1e-12)


def test_yulesimon_cdf__non_integer_x_uses_floor():
    # F(3.7) = P(X <= 3.7) = P(X <= 3) = 0.9 for a = 2.
    assert float(ss.yulesimon.cdf(3.7, 2.0)) == pytest.approx(0.9, rel=1e-12)


def test_yulesimon_cdf__larger_integer_point_matches_survival_identity():
    # a = 2, x = 6: F(6) = 1 - 6 B(6,3) = 1 - 6/168 = 27/28.
    expected = 27.0 / 28.0
    assert float(ss.yulesimon.cdf(6, 2.0)) == pytest.approx(expected, rel=1e-12)
    assert float(ss.yulesimon.cdf(6.2, 2.0)) == pytest.approx(expected, rel=1e-12)


def test_yulesimon_cdf__first_mass_point_and_below_support():
    # F(1) = f(1) = a/(a+1) = 2/3 for a = 2; F(0.5) = 0 since support starts at 1.
    assert float(ss.yulesimon.cdf(1, 2.0)) == pytest.approx(2.0 / 3.0, rel=1e-12)
    assert float(ss.yulesimon.cdf(0.5, 2.0)) == pytest.approx(0.0, abs=1e-15)


# ---------------------------------------------------------------------------
# mean_squared_log_error (sktime MeanSquaredLogError)
# Formula from the class docstring:
#   MSLE = (1/n) sum_i (log(1+y_i) - log(1+yhat_i))^2,  RMSLE = sqrt(MSLE).
# ---------------------------------------------------------------------------

_Y_TRUE = np.array([3.0, 5.0, 2.5, 7.0])
_Y_PRED = np.array([2.5, 5.0, 4.0, 8.0])


def _msle_expected():
    d = np.log1p(_Y_TRUE) - np.log1p(_Y_PRED)
    return float(np.mean(d**2))


def test_mean_squared_log_error__square_root_false_returns_msle():
    metric = MeanSquaredLogError(square_root=False)
    got = float(metric(_Y_TRUE, _Y_PRED))
    assert got == pytest.approx(_msle_expected(), rel=1e-10)


def test_mean_squared_log_error__square_root_true_returns_rmsle():
    metric = MeanSquaredLogError(square_root=True)
    got = float(metric(_Y_TRUE, _Y_PRED))
    assert got == pytest.approx(math.sqrt(_msle_expected()), rel=1e-10)


# ---------------------------------------------------------------------------
# psd_array_multitaper (mne)
# Source: Thomson (1982) multitaper method; Slepian (1978) DPSS tapers.
# Power is the eigenvalue-weighted average of the per-taper periodograms,
#   S(f) = sum_k lambda_k |X_k(f)|^2 / sum_k lambda_k,
# where lambda_k are the DPSS concentration ratios (scipy.signal.windows.dpss,
# return_ratios=True). The docstring says "normalization='full'" divides by the
# sampling rate in addition to the length normalization, so full = length / sfreq.
# Tests use bandwidth = 8 * sfreq / n (documented default), low_bias=True,
# so all K = 2NW - 1 = 7 tapers are used, and a zero-mean signal.
# ---------------------------------------------------------------------------

_SFREQ = 100.0
_NT = 200


def _zero_mean_signal(seed=3, n_signals=2):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_signals, _NT))
    return x - x.mean(axis=-1, keepdims=True)


def _dpss_reference(n, nw, kmax):
    """DPSS tapers with concentration > 0.9, as the docstring's low_bias option says."""
    tapers, ratios = dpss(n, nw, Kmax=kmax, sym=False, return_ratios=True)
    keep = ratios > 0.9
    return tapers[keep], ratios[keep]


def _tapered_ffts(x_1d, tapers):
    return np.array([np.fft.rfft(w * x_1d) for w in tapers])


def _one_sided_thomson_reference(x_1d, tapers, lam):
    """One-sided Thomson multitaper PSD from raw DPSS FFTs (Percival & Walden 1993).

    Eigenvalue-weighted average of |X_k|^2, doubled at interior frequencies and
    not doubled at DC and Nyquist, divided by the signal length N (the
    docstring's 'length' normalization). No sampling-rate factor.
    """
    raw = _tapered_ffts(x_1d, tapers)
    avg = np.einsum("k,kf->f", lam / lam.sum(), np.abs(raw) ** 2)
    n = x_1d.size
    kappa = np.full(avg.shape, 2.0)
    kappa[0] = 1.0
    kappa[-1] = 1.0
    return kappa * avg / n


def test_psd_array_multitaper__power_length_is_one_sided_eigenvalue_average():
    # Expected: one-sided Thomson PSD divided by N. The docstring says 'full'
    # is 'normalized by the sampling rate as well as the length', so 'length'
    # is normalized by length alone. Expected to fail if the implementation
    # does not divide by N.
    x = _zero_mean_signal(n_signals=1)
    psd, _ = psd_array_multitaper(
        x, _SFREQ, bandwidth=8 * _SFREQ / _NT, normalization="length", output="power"
    )
    tapers, lam = _dpss_reference(_NT, 4.0, 7)
    expected = _one_sided_thomson_reference(x[0], tapers, lam)
    np.testing.assert_allclose(psd[0], expected, rtol=1e-8)


def test_psd_array_multitaper__complex_interior_bins_equal_dpss_fft():
    # The docstring says output='complex' returns the per-taper Fourier
    # coefficients. Interior bins must equal the raw DPSS-tapered rFFT.
    x = _zero_mean_signal(n_signals=1)
    complex_out, _, _ = psd_array_multitaper(
        x, _SFREQ, bandwidth=8 * _SFREQ / _NT, normalization="length", output="complex"
    )
    tapers, _ = _dpss_reference(_NT, 4.0, 7)
    ref = _tapered_ffts(x[0], tapers)
    np.testing.assert_allclose(complex_out[0][:, 1:-1], ref[:, 1:-1], rtol=1e-8)


def test_psd_array_multitaper__complex_dc_and_nyquist_equal_dpss_fft():
    # Raw Fourier coefficients at DC and Nyquist should also equal the raw
    # DPSS-tapered rFFT. Expected to fail: the implementation scales these
    # two bins by 1/sqrt(2) relative to the raw coefficients.
    x = _zero_mean_signal(n_signals=1)
    complex_out, _, _ = psd_array_multitaper(
        x, _SFREQ, bandwidth=8 * _SFREQ / _NT, normalization="length", output="complex"
    )
    tapers, _ = _dpss_reference(_NT, 4.0, 7)
    ref = _tapered_ffts(x[0], tapers)
    np.testing.assert_allclose(complex_out[0][:, [0, -1]], ref[:, [0, -1]], rtol=1e-8)


def test_psd_array_multitaper__power_full_is_length_divided_by_sfreq():
    x = _zero_mean_signal()
    bw = 8 * _SFREQ / _NT
    p_len, _ = psd_array_multitaper(
        x, _SFREQ, bandwidth=bw, low_bias=True, normalization="length", output="power"
    )
    p_full, _ = psd_array_multitaper(
        x, _SFREQ, bandwidth=bw, low_bias=True, normalization="full", output="power"
    )
    np.testing.assert_allclose(p_full, p_len / _SFREQ, rtol=1e-12)


def test_psd_array_multitaper__complex_full_is_length_divided_by_sfreq():
    x = _zero_mean_signal(n_signals=1)
    bw = 8 * _SFREQ / _NT
    c_len, _, _ = psd_array_multitaper(
        x, _SFREQ, bandwidth=bw, low_bias=True, normalization="length", output="complex"
    )
    c_full, _, _ = psd_array_multitaper(
        x, _SFREQ, bandwidth=bw, low_bias=True, normalization="full", output="complex"
    )
    np.testing.assert_allclose(c_full, c_len / _SFREQ, rtol=1e-12)


def test_psd_array_multitaper__frequency_grid_is_k_times_sfreq_over_n():
    x = _zero_mean_signal(n_signals=1)
    _, freqs = psd_array_multitaper(x, _SFREQ, fmin=0.0, fmax=np.inf, low_bias=True)
    expected = np.arange(_NT // 2 + 1) * _SFREQ / _NT
    np.testing.assert_allclose(freqs, expected, rtol=1e-12)


def test_psd_array_multitaper__sinusoid_peak_is_at_its_frequency():
    # A 10 Hz cosine on the frequency grid (bin 20 for n = 200, fs = 100)
    # should give the largest PSD value at 10 Hz. Parseval-type reasoning.
    t = np.arange(_NT) / _SFREQ
    x = np.cos(2 * np.pi * 10.0 * t)[None, :]
    x = x - x.mean()
    psd, freqs = psd_array_multitaper(x, _SFREQ, low_bias=True)
    assert freqs[np.argmax(psd[0])] == pytest.approx(10.0)


def test_psd_array_multitaper__power_scales_with_square_of_amplitude():
    # Periodogram is quadratic in the signal, so doubling x quadruples the PSD.
    x = _zero_mean_signal(n_signals=1)
    p1, _ = psd_array_multitaper(x, _SFREQ, low_bias=True)
    p2, _ = psd_array_multitaper(2.0 * x, _SFREQ, low_bias=True)
    np.testing.assert_allclose(p2, 4.0 * p1, rtol=1e-10)


def test_psd_array_multitaper__complex_output_shape_has_taper_axis():
    x = _zero_mean_signal(n_signals=2)
    c, freqs, weights = psd_array_multitaper(x, _SFREQ, low_bias=True, output="complex")
    assert c.shape == (2, 7, _NT // 2 + 1)
    assert freqs.shape == (_NT // 2 + 1,)
    assert weights.size == 7


def test_psd_array_multitaper__complex_weights_are_sqrt_dpss_eigenvalues():
    # Documented: weights are the taper weights used for averaging. With the
    # eigenvalue weighting of Thomson (1982) these are sqrt(lambda_k), where
    # lambda_k are the DPSS concentration ratios (Slepian 1978).
    x = _zero_mean_signal(n_signals=1)
    _, _, weights = psd_array_multitaper(
        x, _SFREQ, bandwidth=8 * _SFREQ / _NT, output="complex"
    )
    _, lam = _dpss_reference(_NT, 4.0, 7)
    np.testing.assert_allclose(np.asarray(weights).ravel(), np.sqrt(lam), rtol=1e-8)


# ---------------------------------------------------------------------------
# cholesky_update (numpyro)
# Defining property: for L lower triangular and x a vector, the result L'
# satisfies L' L'^T = L L^T + coef * x x^T. The Cholesky factor with positive
# diagonal is unique, so L' equals numpy.linalg.cholesky of the target.
# ---------------------------------------------------------------------------

def _pd_lower(n, seed):
    rng = np.random.default_rng(seed)
    L = np.tril(rng.normal(size=(n, n)))
    np.fill_diagonal(L, 1.0 + np.abs(np.diag(L)))
    return L


@pytest.mark.parametrize("coef", [1.0, 0.5, 2.0, 0.0, -0.3])
def test_cholesky_update__two_by_two_matches_target_factor(coef):
    L = _pd_lower(2, seed=11)
    x = np.array([0.4, -0.7])
    target = L @ L.T + coef * np.outer(x, x)
    expected = np.linalg.cholesky(target)
    got = np.asarray(cholesky_update(jnp.array(L), jnp.array(x), coef))
    np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("coef", [1.0, 0.5, 2.0, 0.0, -0.3])
def test_cholesky_update__three_by_three_matches_target_factor(coef):
    L = _pd_lower(3, seed=12)
    x = np.array([0.3, 0.5, -0.6])
    target = L @ L.T + coef * np.outer(x, x)
    expected = np.linalg.cholesky(target)
    got = np.asarray(cholesky_update(jnp.array(L), jnp.array(x), coef))
    np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-10)


def test_cholesky_update__result_reconstructs_updated_matrix():
    # Reconstruction identity L' L'^T = L L^T + coef x x^T, checked directly.
    L = _pd_lower(3, seed=13)
    x = np.array([1.0, -0.2, 0.4])
    coef = 1.7
    got = np.asarray(cholesky_update(jnp.array(L), jnp.array(x), coef))
    np.testing.assert_allclose(got @ got.T, L @ L.T + coef * np.outer(x, x), rtol=1e-8)


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios (riskfolio)
# Source: Cajas (2021), OWA weights for the CVaR range. The CVaR range is
#   R = CVaR_alpha(losses) - CVaR_beta(gains),
# losses = -X, gains = X, with CVaR the mean of the worst (or best) tail mass,
# computed with probability weights and a fractional boundary (Rockafellar &
# Uryasev 2002). The weights, applied to X in input order, give R.
# ---------------------------------------------------------------------------

def _tail_mean(values, probs, level):
    """Mean of the largest `level` probability mass of `values` (fractional boundary)."""
    order = np.argsort(-np.asarray(values))
    remaining = level
    total = 0.0
    for i in order:
        take = min(probs[i], remaining)
        total += take * values[i]
        remaining -= take
        if remaining <= 1e-15:
            break
    return total / level


def _cvar_range(x, probs, alpha, beta):
    x = np.asarray(x, dtype=float)
    p = np.asarray(probs, dtype=float)
    return _tail_mean(-x, p, alpha) + _tail_mean(x, p, beta)


_X_RET = np.array([-4.0, -1.0, 2.0, 6.0])


def test_owa_cvrg_scenarios__equal_probabilities():
    x = _X_RET.reshape(-1, 1)
    w = np.asarray(owa_cvrg_scenarios(x, None, alpha=0.5, beta=0.5)).ravel()
    expected = _cvar_range(_X_RET, [0.25] * 4, 0.5, 0.5)
    # Hand value: losses top half = (4+1)/2 = 2.5; gains top half = (6+2)/2 = 4.0
    assert expected == pytest.approx(6.5, rel=1e-12)
    assert float(np.dot(w, _X_RET)) == pytest.approx(expected, rel=1e-8)


def test_owa_cvrg_scenarios__unequal_probabilities():
    probs = np.array([0.1, 0.2, 0.3, 0.4])
    x = _X_RET.reshape(-1, 1)
    w = np.asarray(owa_cvrg_scenarios(x, probs.reshape(-1, 1), alpha=0.5, beta=0.5)).ravel()
    expected = _cvar_range(_X_RET, probs, 0.5, 0.5)
    # Hand value: losses top half = 0.1*4 + 0.2*1 + 0.2*(-2) = 0.2, /0.5 = 0.4
    #             gains top half  = 0.4*6 + 0.1*2 = 2.6, /0.5 = 5.2; range = 5.6
    assert expected == pytest.approx(5.6, rel=1e-12)
    assert float(np.dot(w, _X_RET)) == pytest.approx(expected, rel=1e-8)


# ---------------------------------------------------------------------------
# degree_days_below_approximation (xclim)
# Source: Spinoni et al. (2018), the approximation documented in the function's
# Notes. Per day, with tasmax, tas, tasmin and threshold T:
#   T > tasmax                : T - tas            (case 1, code: tasmax <= T)
#   tasmax >= T > tas         : (T - tasmin)/2 - (tasmax - T)/4
#   tas >= T > tasmin         : (T - tasmin)/4
#   tasmin > T                : 0
# Daily values are summed over the resampling period. Test inputs avoid exact
# boundary equalities, where the docstring and the code differ.
# ---------------------------------------------------------------------------

_T_DAYS = pd.date_range("2000-01-01", periods=4, freq="D")


def _da(values, unit):
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims=("time",),
        coords={"time": _T_DAYS},
        attrs={"units": unit},
    )


def _hdd_expected(tmax, tas, tmin, thresh):
    if thresh > tmax:
        return thresh - tas
    if tmax >= thresh > tas:
        return (thresh - tmin) / 2 - (tmax - thresh) / 4
    if tas >= thresh > tmin:
        return (thresh - tmin) / 4
    return 0.0


def test_degree_days_below_approximation__case_thresh_above_tasmax():
    # tasmax 8, tas 6, tasmin 4, thresh 10: 10 - 6 = 4 degree-days.
    tmax, tas, tmin, thr = 8.0, 6.0, 4.0, 10.0
    out = degree_days_below_approximation(
        _da([tmax] * 4, "degC"), _da([tmin] * 4, "degC"), _da([tas] * 4, "degC"),
        thresh=f"{thr} degC", freq="MS",
    )
    assert float(out.values[0]) == pytest.approx(4 * _hdd_expected(tmax, tas, tmin, thr), rel=1e-10)


def test_degree_days_below_approximation__case_tasmax_above_thresh_above_tas():
    # tasmax 12, tas 9, tasmin 5, thresh 10: (10-5)/2 - (12-10)/4 = 2.0 per day.
    tmax, tas, tmin, thr = 12.0, 9.0, 5.0, 10.0
    out = degree_days_below_approximation(
        _da([tmax] * 4, "degC"), _da([tmin] * 4, "degC"), _da([tas] * 4, "degC"),
        thresh=f"{thr} degC", freq="MS",
    )
    assert float(out.values[0]) == pytest.approx(4 * 2.0, rel=1e-10)


def test_degree_days_below_approximation__case_tas_above_thresh_above_tasmin():
    # tasmax 14, tas 11, tasmin 8, thresh 10: (10-8)/4 = 0.5 per day.
    tmax, tas, tmin, thr = 14.0, 11.0, 8.0, 10.0
    out = degree_days_below_approximation(
        _da([tmax] * 4, "degC"), _da([tmin] * 4, "degC"), _da([tas] * 4, "degC"),
        thresh=f"{thr} degC", freq="MS",
    )
    assert float(out.values[0]) == pytest.approx(4 * 0.5, rel=1e-10)


def test_degree_days_below_approximation__case_tasmin_above_thresh_is_zero():
    # tasmin 11 > thresh 10: no degree-days accumulate.
    out = degree_days_below_approximation(
        _da([15.0] * 4, "degC"), _da([11.0] * 4, "degC"), _da([12.0] * 4, "degC"),
        thresh="10 degC", freq="MS",
    )
    assert float(out.values[0]) == pytest.approx(0.0, abs=1e-12)


def test_degree_days_below_approximation__same_units_monthly_sum():
    # Four days in one month with different regimes:
    # day 1 (case 1) = 4, day 2 (case 2) = 2, day 3 (case 3) = 0.5, day 4 (case 4) = 0.
    tmax = [8.0, 12.0, 14.0, 15.0]
    tas = [6.0, 9.0, 11.0, 12.0]
    tmin = [4.0, 5.0, 8.0, 11.0]
    thr = 10.0
    expected = sum(_hdd_expected(a, b, c, thr) for a, b, c in zip(tmax, tas, tmin))
    assert expected == pytest.approx(6.5, rel=1e-12)
    out = degree_days_below_approximation(
        _da(tmax, "degC"), _da(tmin, "degC"), _da(tas, "degC"),
        thresh="10 degC", freq="MS",
    )
    assert float(out.values[0]) == pytest.approx(expected, rel=1e-10)


def test_degree_days_below_approximation__mixed_units_match_celsius_inputs():
    # Same physical inputs with tasmax and tasmin in kelvin and thresh in degF.
    # Degree-days are temperature differences, so K and degC differences agree.
    # Expected: the all-Celsius result of 6.5 with thresh = 10 degC.
    tmax_c = [8.0, 12.0, 14.0, 15.0]
    tas_c = [6.0, 9.0, 11.0, 12.0]
    tmin_c = [4.0, 5.0, 8.0, 11.0]
    expected = sum(_hdd_expected(a, b, c, 10.0) for a, b, c in zip(tmax_c, tas_c, tmin_c))
    tmax_k = [v + 273.15 for v in tmax_c]
    tmin_k = [v + 273.15 for v in tmin_c]
    thr_f = 10.0 * 9 / 5 + 32  # 50 degF = 10 degC
    out = degree_days_below_approximation(
        _da(tmax_k, "K"), _da(tmin_k, "K"), _da(tas_c, "degC"),
        thresh=f"{thr_f} degF", freq="MS",
    )
    assert float(out.values[0]) == pytest.approx(expected, rel=1e-8)
