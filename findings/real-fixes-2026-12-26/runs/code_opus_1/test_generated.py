"""Unit tests for 13 numerical functions from installed packages.

Expected values come from the published definition, a hand calculation or an
independent route (scipy, a direct sum, a defining identity), never from the
output of the function under test.

Tests marked "DEFECT" in a comment fail with the installed package versions
because the function departs from its definition. They are deliberately left as
plain failures: the expected value is right and the package is wrong.
"""

import numpy as np
import pandas as pd
import pytest
import riskfolio
import scikit_posthocs
import scoringrules as sr
import xarray as xr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpy.testing import assert_allclose
from numpyro.distributions.util import cholesky_update
from scipy import stats
from scipy.signal.windows import dpss
from scipy.special import psi
from skbio.diversity.alpha import chao1, chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation
from xclim.core.units import convert_units_to

# Not imported by name: pytest would collect `test_osrt` itself as a test.
osrt = scikit_posthocs.test_osrt


# --------------------------------------------------------------------------
# weighted_interval_score
# --------------------------------------------------------------------------

WIS_ALPHA = np.array([0.2, 0.5])
WIS_LOWER = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
WIS_UPPER = np.array([[9.0, 6.0], [9.0, 6.0], [9.0, 6.0]])
WIS_MEDIAN = np.array([4.0, 4.0, 4.0])
WIS_OBS = np.array([5.0, 0.0, 10.0])  # inside, below and above both intervals
# Interval scores: width + 2/alpha * distance outside the interval.
WIS_IS = np.array([[8.0, 4.0], [8.0 + 10.0, 4.0 + 8.0], [8.0 + 10.0, 4.0 + 16.0]])


def test_weighted_interval_score__matches_definition_numba_path():
    # Bracher et al. (2021): w_0 = 1/2, w_k = alpha_k / 2, divided by K + 1/2.
    expected = (0.5 * np.array([1.0, 4.0, 6.0]) + WIS_IS @ (WIS_ALPHA / 2)) / 2.5
    with sr.config_context(numba=True):
        got = sr.weighted_interval_score(
            WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA
        )
    assert_allclose(got, expected)


def test_weighted_interval_score__matches_definition_default_path():
    # DEFECT: the array path adds w_0 * median instead of w_0 * |obs - median|.
    expected = (0.5 * np.array([1.0, 4.0, 6.0]) + WIS_IS @ (WIS_ALPHA / 2)) / 2.5
    got = sr.weighted_interval_score(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA
    )
    assert_allclose(got, expected)


def test_weighted_interval_score__perfect_degenerate_forecast_scores_zero():
    # DEFECT: same median term; every quantile equals the observation.
    point = np.array([[3.0, 3.0]])
    got = sr.weighted_interval_score(
        np.array([3.0]), np.array([3.0]), point, point, WIS_ALPHA
    )
    assert_allclose(got, [0.0], atol=1e-12)


def test_weighted_interval_score__approximates_crps_of_normal():
    # DEFECT: same median term. The docstring states WIS ~ CRPS for the default
    # weights; with many central intervals the two agree closely.
    alpha = np.linspace(0.005, 0.995, 199)
    dist = stats.norm(10.0, 2.0)
    got = sr.weighted_interval_score(
        np.array([11.0]),
        np.array([10.0]),
        dist.ppf(alpha / 2)[None],
        dist.ppf(1 - alpha / 2)[None],
        alpha,
    )
    z = 0.5
    crps = 2.0 * (
        z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi)
    )
    assert_allclose(got, [crps], rtol=0.02)


def test_weighted_interval_score__zero_median_weight_leaves_interval_scores():
    got = sr.weighted_interval_score(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, w_median=0.0
    )
    assert_allclose(got, WIS_IS @ (WIS_ALPHA / 2) / 2.5)


def test_weighted_interval_score__custom_interval_weights():
    w_alpha = np.array([0.7, 0.3])
    got = sr.weighted_interval_score(
        WIS_OBS,
        WIS_MEDIAN,
        WIS_LOWER,
        WIS_UPPER,
        WIS_ALPHA,
        w_median=0.0,
        w_alpha=w_alpha,
    )
    assert_allclose(got, WIS_IS @ w_alpha / 2.5)


# --------------------------------------------------------------------------
# error_spread_score
# --------------------------------------------------------------------------


def _error_spread(obs, ens, skewness):
    s = np.std(ens, ddof=1)
    e = np.mean(ens) - obs
    return (s**2 - e**2 - e * s * skewness) ** 2


@pytest.mark.parametrize("numba", [True, False])
def test_error_spread_score__symmetric_ensemble_by_hand(numba):
    # mean 2, s = 1, skewness 0, error -0.5: (1 - 0.25)^2
    with sr.config_context(numba=numba):
        got = sr.error_spread_score(2.5, np.array([1.0, 2.0, 3.0]))
    assert_allclose(got, 0.5625)


@pytest.mark.parametrize("numba", [True, False])
def test_error_spread_score__skewed_ensemble_uses_sample_skewness(numba):
    # DEFECT: the skewness is sum(z^3) / ((M-1)(M-2)), without the factor M of
    # the adjusted sample skewness M / ((M-1)(M-2)) * sum(z^3).
    ens = np.array([1.0, 2.0, 3.0, 7.0])
    expected = _error_spread(2.0, ens, stats.skew(ens, bias=False))
    with sr.config_context(numba=numba):
        got = sr.error_spread_score(2.0, ens)
    assert_allclose(got, expected)


def test_error_spread_score__large_ensemble_keeps_skewness_term():
    # DEFECT: same factor. For large M every convention for the sample skewness
    # agrees, so this does not depend on the choice of small-sample correction.
    ens = stats.expon.ppf((np.arange(5000) + 0.5) / 5000)
    expected = _error_spread(2.5, ens, stats.skew(ens))
    assert_allclose(sr.error_spread_score(2.5, ens), expected, rtol=5e-3)


def test_error_spread_score__zero_when_error_equals_spread():
    # Symmetric ensemble with |error| == s gives s^2 - e^2 = 0.
    ens = np.array([-3.0, -1.0, 1.0, 3.0])
    obs = np.std(ens, ddof=1)
    assert_allclose(sr.error_spread_score(obs, ens), 0.0, atol=1e-12)


def test_error_spread_score__ensemble_axis_and_batches():
    rng = np.random.default_rng(1)
    obs, ens = rng.normal(size=4), rng.normal(size=(4, 9))
    by_row = [sr.error_spread_score(o, f) for o, f in zip(obs, ens)]
    assert_allclose(sr.error_spread_score(obs, ens), by_row)
    assert_allclose(sr.error_spread_score(obs, ens.T, m_axis=0), by_row)


# --------------------------------------------------------------------------
# crps_hypergeometric
# --------------------------------------------------------------------------


def _crps_hypergeometric(obs, m, n, k):
    """E|X - y| - E|X - X'| / 2 over the whole support (0..k)."""
    x = np.arange(k + 1)
    p = stats.hypergeom(m + n, m, k).pmf(x)
    spread = p @ np.abs(x[:, None] - x) @ p
    return p @ np.abs(x - obs) - spread / 2


@pytest.mark.parametrize("obs", [0, 2, 5])
@pytest.mark.parametrize(
    "m, n, k", [(7, 13, 12), (5, 5, 5), (3, 3, 2), (8, 5, 5), (2, 9, 6)]
)
def test_crps_hypergeometric__at_most_n_successes_possible(obs, m, n, k):
    assert_allclose(
        sr.crps_hypergeometric(obs, m, n, k),
        _crps_hypergeometric(obs, m, n, k),
        rtol=1e-9,
    )


@pytest.mark.parametrize("obs", [0, 3, 5])
@pytest.mark.parametrize("m, n, k", [(10, 4, 6), (10, 2, 6), (6, 3, 5)])
def test_crps_hypergeometric__more_than_n_successes_possible(obs, m, n, k):
    # DEFECT: the sum stops at x = n (number of failure states) although the
    # number of successes reaches min(m, k) > n here.
    assert_allclose(
        sr.crps_hypergeometric(obs, m, n, k),
        _crps_hypergeometric(obs, m, n, k),
        rtol=1e-9,
    )


def test_crps_hypergeometric__no_draws_is_absolute_error():
    assert_allclose(sr.crps_hypergeometric(3, 4, 6, 0), 3.0)


def test_crps_hypergeometric__drawing_everything_is_absolute_error():
    # k = m + n always yields exactly m successes.
    assert_allclose(sr.crps_hypergeometric(1, 3, 5, 8), 2.0)


def test_crps_hypergeometric__array_arguments():
    obs, m = np.array([5, 1, 4]), np.array([7, 3, 5])
    n, k = np.array([13, 3, 6]), np.array([12, 2, 6])
    expected = [_crps_hypergeometric(*a) for a in zip(obs, m, n, k)]
    assert_allclose(sr.crps_hypergeometric(obs, m, n, k), expected)


# --------------------------------------------------------------------------
# chao1_ci
# --------------------------------------------------------------------------

# 8 taxa, 4 singletons, 2 doubletons
CHAO_COUNTS = [1, 1, 1, 1, 2, 2, 5, 7]


def _lognormal_ci(observed, estimate, variance, z=1.96):
    """EstimateS equation 13."""
    t = estimate - observed
    k = np.exp(z * np.sqrt(np.log(1 + variance / t**2)))
    return observed + t / k, observed + t * k


def test_chao1_ci__bias_corrected():
    s, d = 4, 2
    estimate = 8 + s * (s - 1) / (2 * (d + 1))
    variance = (
        s * (s - 1) / (2 * (d + 1))
        + s * (2 * s - 1) ** 2 / (4 * (d + 1) ** 2)
        + s**2 * d * (s - 1) ** 2 / (4 * (d + 1) ** 4)
    )
    assert_allclose(
        chao1_ci(CHAO_COUNTS, bias_corrected=True),
        _lognormal_ci(8, estimate, variance),
    )


def test_chao1_ci__uncorrected():
    # DEFECT: the variance uses 0.24 * r^4; the coefficient is 1/4.
    # Variance here by the delta method for S = S_obs + s^2 / (2 d), with the
    # frequency counts multinomial: sum f_i (dS/df_i)^2 - S. It simplifies to
    # d * (r^2 / 2 + r^3 + r^4 / 4), r = s / d (Chao 1987, EstimateS eq. 5).
    s, d, observed = 4, 2, 8
    r = s / d
    estimate = observed + s**2 / (2 * d)
    variance = (
        s * (1 + r) ** 2 + d * (1 - r**2 / 2) ** 2 + (observed - s - d) - estimate
    )
    assert_allclose(variance, d * (r**2 / 2 + r**3 + r**4 / 4))
    assert_allclose(
        chao1_ci(CHAO_COUNTS, bias_corrected=False),
        _lognormal_ci(observed, estimate, variance),
    )


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__singletons_without_doubletons(bias_corrected):
    # EstimateS equation 7; bias_corrected has no effect without doubletons.
    s, estimate = 3, 4 + 3
    variance = (
        s * (s - 1) / 2 + s * (2 * s - 1) ** 2 / 4 - s**4 / (4 * estimate)
    )
    assert_allclose(
        chao1_ci([1, 1, 1, 4], bias_corrected=bias_corrected),
        _lognormal_ci(4, estimate, variance),
    )


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__zero_zscore_collapses_to_the_estimate(bias_corrected):
    estimate = chao1(CHAO_COUNTS, bias_corrected=bias_corrected)
    assert_allclose(
        chao1_ci(CHAO_COUNTS, bias_corrected=bias_corrected, zscore=0),
        (estimate, estimate),
    )


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__interval_brackets_estimate_and_grows_with_zscore(bias_corrected):
    estimate = chao1(CHAO_COUNTS, bias_corrected=bias_corrected)
    low90, high90 = chao1_ci(CHAO_COUNTS, bias_corrected, zscore=1.645)
    low99, high99 = chao1_ci(CHAO_COUNTS, bias_corrected, zscore=2.576)
    assert 8 < low99 < low90 < estimate < high90 < high99


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__without_singletons(bias_corrected):
    counts = [2, 2, 3, 5]
    centre = 4 / (1 - np.exp(-12 / 4))
    assert_allclose(chao1_ci(counts, bias_corrected, zscore=0), (centre, centre))
    low, high = chao1_ci(counts, bias_corrected)
    assert low == 4  # never below the number of observed taxa
    assert high > centre


def test_chao1_ci__single_singleton_gives_point_interval():
    # One singleton, no doubletons: the estimate equals the observed richness.
    assert_allclose(chao1_ci([1, 3, 4]), (3, 3))


# --------------------------------------------------------------------------
# mixing_power
# --------------------------------------------------------------------------

# DEFECT for r = 1.5 in the tests below: that branch sums z * p^2, not z * p^1.5.
MIXING_EXPONENTS = [-1, 1, 1.5, 2, 3]


@pytest.mark.parametrize("r", MIXING_EXPONENTS)
def test_mixing_power__matches_definition(r):
    fracs, props = [0.2, 0.3, 0.5], [2.0, 5.0, 0.7]
    expected = sum(z * p**r for z, p in zip(fracs, props)) ** (1 / r)
    assert_allclose(mixing_power(fracs, props, r), expected, rtol=1e-12)


@pytest.mark.parametrize("r", MIXING_EXPONENTS)
def test_mixing_power__equal_properties_are_unchanged(r):
    assert_allclose(mixing_power([0.4, 0.6], [3.0, 3.0], r), 3.0)


@pytest.mark.parametrize("r", MIXING_EXPONENTS)
def test_mixing_power__scales_with_the_property(r):
    base = mixing_power([0.4, 0.6], [1.0, 2.0], r)
    assert_allclose(mixing_power([0.4, 0.6], [10.0, 20.0], r), 10 * base)


def test_mixing_power__hand_values():
    assert_allclose(mixing_power([0.5, 0.5], [2.0, 6.0], -1), 3.0)
    assert_allclose(mixing_power([0.5, 0.5], [2.0, 6.0], 1), 4.0)
    assert_allclose(mixing_power([0.5, 0.5], [1.0, 7.0], 2), 5.0)
    assert_allclose(mixing_power([0.25, 0.75], [2.0, 4.0], 3), 50 ** (1 / 3))


def test_mixing_power__fractional_exponent_hand_value():
    # DEFECT: 0.5 * 1 + 0.5 * 4^1.5 = 4.5
    assert_allclose(mixing_power([0.5, 0.5], [1.0, 4.0], 1.5), 4.5 ** (2 / 3))


# --------------------------------------------------------------------------
# osrt
# --------------------------------------------------------------------------


def test_osrt__increasing_means_by_hand():
    # Means 2, 5, 8, pooled variance 1, n = 3 per group: q = 6 / sqrt(1 / 3)
    p, stat, df = osrt([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    assert df == 6
    assert_allclose(stat, 6 * np.sqrt(3))
    assert_allclose(p, stats.studentized_range.sf(6 * np.sqrt(3), 3, 6), rtol=1e-6)
    assert p < 0.01


def test_osrt__unequal_group_sizes():
    groups = [[1.0, 3.0], [2.0, 4.0, 6.0], [5.0, 9.0, 7.0, 7.0]]
    df = 9 - 3
    s2 = sum(np.sum((np.array(g) - np.mean(g)) ** 2) for g in groups) / df
    q = [
        (np.mean(groups[j]) - np.mean(groups[i]))
        / np.sqrt(s2 / 2 * (1 / len(groups[i]) + 1 / len(groups[j])))
        for i, j in [(0, 1), (0, 2), (1, 2)]
    ]
    p, stat, got_df = osrt(groups)
    assert got_df == df
    assert_allclose(stat, max(q))
    assert_allclose(p, stats.studentized_range.sf(max(q), 3, df), rtol=1e-6)


def test_osrt__decreasing_means_are_not_significant():
    # DEFECT: the test takes |difference|, so it is two-sided. The alternative
    # is mu_1 <= mu_2 <= mu_3; strictly falling means are no evidence for it.
    p, _, _ = osrt([[7, 8, 9], [4, 5, 6], [1, 2, 3]])
    assert p > 0.5


def test_osrt__statistic_uses_largest_upward_difference():
    # DEFECT: same cause. Means 8, 2, 5: the largest rise is 3 (group 2 to 3),
    # the drop of 6 from group 1 to 2 does not support the ordered alternative.
    _, stat, _ = osrt([[7, 8, 9], [1, 2, 3], [4, 5, 6]])
    assert_allclose(stat, 3 * np.sqrt(3))


def test_osrt__long_dataframe_matches_list_input():
    # Passes today only because of |difference|: np.unique re-sorts the labels
    # alphabetically (high, low, mid) despite sort=False. A signed statistic
    # also needs the groups kept in order of appearance.
    groups = {"low": [1, 2, 4], "mid": [3, 5, 6], "high": [6, 8, 9]}
    long = pd.DataFrame(
        [(name, v) for name, values in groups.items() for v in values],
        columns=["dose", "y"],
    )
    assert_allclose(
        osrt(long, val_col="y", group_col="dose"), osrt(list(groups.values()))
    )


def test_osrt__sort_orders_groups_by_label():
    # Rows list the high group first; sort=True tests a -> b, an increase.
    long = pd.DataFrame({"g": list("bbbaaa"), "y": [7, 8, 9, 1, 2, 3]})
    p, stat, _ = osrt(long, val_col="y", group_col="g", sort=True)
    assert_allclose(stat, 6 * np.sqrt(3))
    assert p < 0.01


def test_osrt__equal_means_are_not_significant():
    p, stat, _ = osrt([[1, 2, 3], [1, 2, 3], [1, 2, 3]])
    assert_allclose(stat, 0.0, atol=1e-12)
    assert_allclose(p, 1.0)


# --------------------------------------------------------------------------
# invwishart_entropy
# --------------------------------------------------------------------------

IW_CASES = [
    pytest.param(5, np.array([[2.0]]), id="dim1"),
    # DEFECT for dim 2 and 3: |Sigma / 2| = |Sigma| / 2^p, but log(2) is
    # subtracted once instead of p times, so the result is too large by
    # (p + 1)(p - 1) / 2 * log(2).
    pytest.param(6, np.array([[2.0, 0.5], [0.5, 1.0]]), id="dim2"),
    pytest.param(
        8, np.array([[2.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 3.0]]), id="dim3"
    ),
]


def test_invwishart_entropy__dim1_equals_inverse_gamma():
    for df, scale in [(3, 1.0), (5, 2.0), (10.5, 0.3)]:
        assert_allclose(
            stats.invwishart.entropy(df, scale),
            stats.invgamma(df / 2, scale=scale / 2).entropy(),
            rtol=1e-8,
        )


@pytest.mark.parametrize("df, scale", IW_CASES)
def test_invwishart_entropy__matches_change_of_variables_from_wishart(df, scale):
    # S = W^-1 with W ~ Wishart(df, scale^-1) has Jacobian |W|^-(p + 1), so
    # H(S) = H(W) - (p + 1) E[log|W|].
    p = len(scale)
    inverse = np.linalg.inv(scale)
    mean_logdet = (
        psi((df - np.arange(p)) / 2).sum()
        + p * np.log(2)
        + np.linalg.slogdet(inverse)[1]
    )
    expected = stats.wishart.entropy(df, inverse) - (p + 1) * mean_logdet
    assert_allclose(stats.invwishart.entropy(df, scale), expected, atol=1e-9)


@pytest.mark.parametrize("df, scale", IW_CASES)
def test_invwishart_entropy__matches_monte_carlo(df, scale):
    p = len(scale)
    draws = stats.invwishart.rvs(df, scale, size=100_000, random_state=0)
    x = np.moveaxis(draws.reshape(-1, p, p), 0, -1)
    if p == 1:
        x = x.ravel()
    neg_logpdf = -stats.invwishart.logpdf(x, df, scale)
    error = 5 * neg_logpdf.std() / np.sqrt(neg_logpdf.size)
    assert_allclose(stats.invwishart.entropy(df, scale), neg_logpdf.mean(), atol=error)


@pytest.mark.parametrize("df, scale", IW_CASES)
def test_invwishart_entropy__shift_when_scale_is_multiplied(df, scale):
    # c * S has p (p + 1) / 2 free entries, each stretched by c.
    p = len(scale)
    shift = stats.invwishart.entropy(df, 3 * scale) - stats.invwishart.entropy(df, scale)
    assert_allclose(shift, p * (p + 1) / 2 * np.log(3))


@pytest.mark.parametrize("df, scale", IW_CASES)
def test_invwishart_entropy__frozen_matches_unfrozen(df, scale):
    assert_allclose(
        stats.invwishart(df, scale).entropy(), stats.invwishart.entropy(df, scale)
    )


# --------------------------------------------------------------------------
# yulesimon_cdf
# --------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.5, 11.0])
def test_yulesimon_cdf__integers_match_cumulative_pmf(alpha):
    k = np.arange(1, 30)
    assert_allclose(
        stats.yulesimon.cdf(k, alpha), np.cumsum(stats.yulesimon.pmf(k, alpha))
    )


def test_yulesimon_cdf__closed_form_for_alpha_one():
    # pmf = 1 / (k (k + 1)), hence cdf = k / (k + 1)
    k = np.array([1, 2, 3, 10, 1000])
    assert_allclose(stats.yulesimon.cdf(k, 1.0), k / (k + 1))


@pytest.mark.parametrize("alpha", [0.5, 2.5])
@pytest.mark.parametrize("x", [1.5, 2.25, 7.99])
def test_yulesimon_cdf__non_integer_equals_value_at_floor(x, alpha):
    # DEFECT: P(X <= x) of an integer variable is a step function, but the
    # closed form is evaluated at x without flooring.
    expected = stats.yulesimon.pmf(np.arange(1, int(x) + 1), alpha).sum()
    assert_allclose(stats.yulesimon.cdf(x, alpha), expected)


def test_yulesimon_cdf__outside_the_support():
    assert_allclose(stats.yulesimon.cdf([-3, 0, 0.5, 0.999], 2.0), 0.0)
    assert stats.yulesimon.cdf(np.inf, 2.0) == 1.0


def test_yulesimon_cdf__loc_shifts_the_distribution():
    k = np.arange(1, 6)
    assert_allclose(
        stats.yulesimon.cdf(k + 4, 2.0, loc=4), stats.yulesimon.cdf(k, 2.0)
    )


def test_yulesimon_cdf__invalid_alpha_is_nan():
    assert np.isnan(stats.yulesimon.cdf(2, -1.0))


# --------------------------------------------------------------------------
# mean_squared_log_error
# --------------------------------------------------------------------------

# log1p gives 0, 1, 2, 3 and 0, 2, 2, 5: squared errors 0, 1, 0, 4
MSLE_TRUE = np.expm1([0.0, 1.0, 2.0, 3.0])
MSLE_PRED = np.expm1([0.0, 2.0, 2.0, 5.0])


def test_mean_squared_log_error__plain_by_hand():
    metric = MeanSquaredLogError(square_root=False)
    assert_allclose(metric(MSLE_TRUE, MSLE_PRED), 1.25)


def test_mean_squared_log_error__square_root_by_hand():
    # DEFECT: square_root=True is ignored and the MSLE itself is returned.
    metric = MeanSquaredLogError(square_root=True)
    assert_allclose(metric(MSLE_TRUE, MSLE_PRED), np.sqrt(1.25))


def test_mean_squared_log_error__raw_values_per_column():
    y_true = np.column_stack([MSLE_TRUE, MSLE_TRUE])
    y_pred = np.column_stack([MSLE_PRED, MSLE_TRUE])
    raw = MeanSquaredLogError(multioutput="raw_values")
    assert_allclose(raw(y_true, y_pred), [1.25, 0.0])
    assert_allclose(MeanSquaredLogError()(y_true, y_pred), 0.625)


def test_mean_squared_log_error__square_root_raw_values_per_column():
    # DEFECT: as above, for multivariate series.
    y_true = np.column_stack([MSLE_TRUE, MSLE_TRUE])
    y_pred = np.column_stack([MSLE_PRED, MSLE_TRUE])
    raw = MeanSquaredLogError(multioutput="raw_values", square_root=True)
    assert_allclose(raw(y_true, y_pred), [np.sqrt(1.25), 0.0])


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__perfect_forecast_is_zero(square_root):
    metric = MeanSquaredLogError(square_root=square_root)
    assert_allclose(metric(MSLE_TRUE, MSLE_TRUE), 0.0, atol=1e-15)


def test_mean_squared_log_error__by_index_gives_squared_log_errors():
    index = pd.period_range("2020-01", periods=4, freq="M")
    got = MeanSquaredLogError().evaluate_by_index(
        pd.Series(MSLE_TRUE, index=index), pd.Series(MSLE_PRED, index=index)
    )
    assert_allclose(np.ravel(got), [0.0, 1.0, 0.0, 4.0], atol=1e-12)


# --------------------------------------------------------------------------
# psd_array_multitaper
# --------------------------------------------------------------------------

PSD_SFREQ = 200.0
PSD_N = 1000


def _psd_signal():
    t = np.arange(PSD_N) / PSD_SFREQ
    noise = np.random.default_rng(3).normal(size=PSD_N)
    return 2 * np.sin(2 * np.pi * 20 * t) + noise + 5.0


def _tapered_spectra(x):
    """DPSS-tapered one-sided spectra, DC and Nyquist halved in power."""
    tapers, ratios = dpss(PSD_N, 4, 8, sym=False, norm=2, return_ratios=True)
    tapers, ratios = tapers[ratios > 0.9], ratios[ratios > 0.9]
    coefs = np.fft.rfft(tapers * (x - x.mean()))
    coefs[:, [0, -1]] /= np.sqrt(2)
    return coefs, ratios


@pytest.mark.parametrize("normalization, scale", [("length", 1.0), ("full", 1 / PSD_SFREQ)])
def test_psd_array_multitaper__power_matches_direct_estimate(normalization, scale):
    x = _psd_signal()
    coefs, ratios = _tapered_spectra(x)
    expected = 2 * ratios @ np.abs(coefs) ** 2 / ratios.sum() * scale
    psd, freqs = psd_array_multitaper(x, PSD_SFREQ, normalization=normalization)
    assert_allclose(freqs, np.fft.rfftfreq(PSD_N, 1 / PSD_SFREQ))
    assert_allclose(psd, expected, rtol=1e-6, atol=1e-10)


def test_psd_array_multitaper__full_power_integrates_to_variance():
    x = _psd_signal()
    psd, freqs = psd_array_multitaper(x, PSD_SFREQ, normalization="full")
    assert_allclose(psd.sum() * (freqs[1] - freqs[0]), x.var(), rtol=0.05)
    assert abs(freqs[psd.argmax()] - 20) <= 4 * PSD_SFREQ / PSD_N


def test_psd_array_multitaper__complex_length_matches_tapered_fft():
    x = _psd_signal()
    coefs, ratios = _tapered_spectra(x)
    got, _, weights = psd_array_multitaper(
        x, PSD_SFREQ, output="complex", normalization="length"
    )
    assert np.iscomplexobj(got)
    assert_allclose(got, coefs, atol=1e-6)
    assert_allclose(np.ravel(weights) ** 2, ratios)


# DEFECT for "full": the complex coefficients are divided by sfreq, not by
# sqrt(sfreq), so the PSD they imply is too small by a factor sfreq.
@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__complex_recombines_to_power(normalization):
    x = _psd_signal()
    psd, _ = psd_array_multitaper(x, PSD_SFREQ, normalization=normalization)
    coefs, _, weights = psd_array_multitaper(
        x, PSD_SFREQ, output="complex", normalization=normalization
    )
    w2 = np.ravel(weights) ** 2
    assert_allclose(2 * w2 @ np.abs(coefs) ** 2 / w2.sum(), psd, rtol=1e-9)


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__band_limits_and_shapes(normalization):
    x = np.random.default_rng(4).normal(size=(2, 3, PSD_N))
    kwargs = dict(fmin=10, fmax=30, normalization=normalization)
    psd, freqs = psd_array_multitaper(x, PSD_SFREQ, **kwargs)
    assert freqs.min() == 10 and freqs.max() == 30
    assert psd.shape == (2, 3, freqs.size)
    coefs, _, weights = psd_array_multitaper(x, PSD_SFREQ, output="complex", **kwargs)
    assert coefs.shape == (2, 3, weights.size, freqs.size)
    assert_allclose(psd[1, 2], psd_array_multitaper(x[1, 2], PSD_SFREQ, **kwargs)[0])


# --------------------------------------------------------------------------
# cholesky_update
# --------------------------------------------------------------------------

CHOL_CASES = [
    pytest.param([[2.0, 0.0], [1.0, 1.5]], [1.0, 2.0], id="2x2"),
    pytest.param(
        [[2.0, 0.0, 0.0], [0.5, 1.5, 0.0], [-1.0, 0.7, 1.2]], [1.0, -2.0, 1.5], id="3x3"
    ),
]


# DEFECT for coef != 0: the running factor b is updated as gamma / D_new, which
# is b again; the reference (Krause & Igel) has gamma / D_old. Every column
# after the first is wrong.
@pytest.mark.parametrize("coef", [0.0, 0.5, 1.0, 3.0, -0.1])
@pytest.mark.parametrize("L, x", CHOL_CASES)
def test_cholesky_update__matches_direct_factorisation(L, x, coef):
    L, x = np.array(L), np.array(x)
    expected = np.linalg.cholesky(L @ L.T + coef * np.outer(x, x))
    assert_allclose(cholesky_update(L, x, coef), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("L, x", CHOL_CASES)
def test_cholesky_update__default_coef_is_one(L, x):
    L, x = np.array(L), np.array(x)
    assert_allclose(cholesky_update(L, x), cholesky_update(L, x, 1.0))


@pytest.mark.parametrize("coef", [0.5, 2.0])
@pytest.mark.parametrize("L, x", CHOL_CASES)
def test_cholesky_update__result_is_lower_triangular(L, x, coef):
    got = np.asarray(cholesky_update(np.array(L), np.array(x), coef))
    assert_allclose(np.triu(got, 1), 0.0)
    assert np.all(np.diag(got) > 0)


def test_cholesky_update__vector_along_one_axis():
    # Only the matching diagonal entry of a diagonal factor changes.
    got = cholesky_update(np.diag([3.0, 2.0, 1.0]), np.array([4.0, 0.0, 0.0]), 1.0)
    assert_allclose(got, np.diag([5.0, 2.0, 1.0]), atol=1e-6)


def test_cholesky_update__batch_matches_single_calls():
    L = np.stack([np.array(CHOL_CASES[0].values[0]), np.diag([1.0, 3.0])])
    x = np.array([[1.0, 2.0], [0.5, -1.0]])
    got = cholesky_update(L, x, 0.5)
    for i in range(2):
        assert_allclose(got[i], cholesky_update(L[i], x[i], 0.5), rtol=1e-5)


# --------------------------------------------------------------------------
# owa_cvrg_scenarios
# --------------------------------------------------------------------------

OWA_X = np.array([-3.0, 1.0, 2.0, -1.0, 5.0, 0.5, 4.0, -2.0])


def _cvar_loss(x, probs, alpha):
    """Mean loss over the worst `alpha` of the probability mass."""
    left, total = alpha, 0.0
    for i in np.argsort(x):
        mass = min(probs[i], left)
        total += mass * -x[i]
        left -= mass
    return total / alpha


def _cvar_range(x, probs, alpha, beta=None):
    beta = alpha if beta is None else beta
    return _cvar_loss(x, probs, alpha) + _cvar_loss(-x, probs, beta)


def _owa_value(x, probs, **kwargs):
    weights = riskfolio.owa_cvrg_scenarios(x, probs, **kwargs)
    assert weights.shape == (len(x), 1)
    return (weights.T @ np.sort(x)).item()


@pytest.mark.parametrize("alpha, beta", [(0.25, None), (0.3, 0.1), (0.05, 0.4)])
def test_owa_cvrg_scenarios__equal_probabilities(alpha, beta):
    probs = np.full(8, 1 / 8)
    expected = _cvar_range(OWA_X, probs, alpha, beta)
    assert_allclose(_owa_value(OWA_X, probs, alpha=alpha, beta=beta), expected)


def test_owa_cvrg_scenarios__unequal_probabilities_by_hand():
    # DEFECT: the gains side reuses the probabilities of the worst scenarios.
    # Losses: (0.1 * 3 - 0.15 * 1) / 0.25 = 0.6. Gains: the best scenario alone
    # holds 0.4 >= 0.25, so its mean is 6. Range 6.6.
    x, probs = np.array([-3.0, 1.0, 2.0, 6.0]), np.array([0.1, 0.2, 0.3, 0.4])
    assert_allclose(_owa_value(x, probs, alpha=0.25), 6.6)


@pytest.mark.parametrize("alpha, beta", [(0.25, None), (0.1, 0.3), (0.4, 0.2)])
def test_owa_cvrg_scenarios__unequal_probabilities(alpha, beta):
    # DEFECT: as above.
    probs = np.array([0.05, 0.2, 0.1, 0.15, 0.05, 0.2, 0.05, 0.2])
    expected = _cvar_range(OWA_X, probs, alpha, beta)
    assert_allclose(_owa_value(OWA_X, probs, alpha=alpha, beta=beta), expected)


def test_owa_cvrg_scenarios__probability_equals_repetition():
    # DEFECT: as above. A scenario of weight 3/10 is the same as three equally
    # likely copies of it.
    x, copies = np.array([-2.0, 0.0, 3.0, 10.0]), np.array([1, 4, 2, 3])
    repeated = np.repeat(x, copies)
    assert_allclose(
        _owa_value(x, copies / 10, alpha=0.2),
        _owa_value(repeated, np.full(10, 0.1), alpha=0.2),
    )


def test_owa_cvrg_scenarios__no_probabilities_means_equal():
    assert_allclose(
        riskfolio.owa_cvrg_scenarios(OWA_X, None, alpha=0.3),
        riskfolio.owa_cvrg_scenarios(OWA_X, np.full(8, 1 / 8), alpha=0.3),
    )


@pytest.mark.parametrize("probs", [np.full(4, 0.25), np.array([0.1, 0.2, 0.3, 0.4])])
def test_owa_cvrg_scenarios__weights_sum_to_zero(probs):
    # The range does not change when a constant is added to all returns.
    weights = riskfolio.owa_cvrg_scenarios(OWA_X[:4], probs, alpha=0.3)
    assert_allclose(weights.sum(), 0.0, atol=1e-12)


def test_owa_cvrg_scenarios__rejects_bad_input():
    with pytest.raises(ValueError, match="sum one"):
        riskfolio.owa_cvrg_scenarios([1.0, 2.0], [0.5, 0.2])
    with pytest.raises(ValueError, match="NaN"):
        riskfolio.owa_cvrg_scenarios([1.0, np.nan], [0.5, 0.5])


# --------------------------------------------------------------------------
# degree_days_below_approximation
# --------------------------------------------------------------------------

# One day per case of the docstring, with a threshold of 17 degC:
#   all below: 17 - 5 = 12
#   mean below, maximum above: (17 - 5) / 2 - (20 - 17) / 4 = 5.25
#   minimum below, mean above: (17 - 12) / 4 = 1.25
#   all above: 0
DD_TASMAX, DD_TASMIN, DD_TAS = [10, 20, 25, 30], [0, 5, 12, 20], [5, 12, 19, 25]
DD_DAILY = [12.0, 5.25, 1.25, 0.0]


def _temperature(celsius, units, start="2001-01-01"):
    celsius = np.asarray(celsius, dtype=float)
    values = {
        "degC": celsius,
        "K": celsius + 273.15,
        "degF": celsius * 9 / 5 + 32,
    }[units]
    time = pd.date_range(start, periods=len(values))
    return xr.DataArray(values, dims="time", coords={"time": time}, attrs={"units": units})


def _degree_days(tasmax_units, tasmin_units, tas_units, thresh="17 degC"):
    out = degree_days_below_approximation(
        _temperature(DD_TASMAX, tasmax_units),
        _temperature(DD_TASMIN, tasmin_units),
        _temperature(DD_TAS, tas_units),
        thresh=thresh,
        freq="YS",
    )
    return convert_units_to(out, "K days").values


@pytest.mark.parametrize("day", range(4))
def test_degree_days_below_approximation__each_case_by_hand(day):
    # The same day repeated: xclim needs several dates to infer the time step.
    out = degree_days_below_approximation(
        _temperature([DD_TASMAX[day]] * 5, "degC"),
        _temperature([DD_TASMIN[day]] * 5, "degC"),
        _temperature([DD_TAS[day]] * 5, "degC"),
        thresh="17 degC",
        freq="YS",
    )
    assert_allclose(out.values, [5 * DD_DAILY[day]], atol=1e-12)


@pytest.mark.parametrize("units", ["degC", "K", "degF"])
def test_degree_days_below_approximation__same_unit_everywhere(units):
    assert_allclose(_degree_days(units, units, units), [18.5])


@pytest.mark.parametrize("thresh", ["17 degC", "290.15 K", "62.6 degF"])
def test_degree_days_below_approximation__threshold_in_another_unit(thresh):
    assert_allclose(_degree_days("degC", "degC", "degC", thresh), [18.5])


def test_degree_days_below_approximation__tasmin_in_another_unit():
    assert_allclose(_degree_days("degC", "K", "degC"), [18.5])


@pytest.mark.parametrize(
    "tasmax_units, tasmin_units, tas_units",
    [
        ("K", "degC", "degC"),
        ("degC", "degC", "K"),
        ("K", "K", "degC"),
        ("degF", "degC", "degC"),
    ],
)
def test_degree_days_below_approximation__tasmax_and_tas_in_different_units(
    tasmax_units, tasmin_units, tas_units
):
    # DEFECT: the threshold is converted to the unit of tasmax, then tasmax is
    # converted to the unit of tas, so the two are compared in different units.
    assert_allclose(_degree_days(tasmax_units, tasmin_units, tas_units), [18.5])


def test_degree_days_below_approximation__sums_per_period():
    n = 59  # January and February
    out = degree_days_below_approximation(
        _temperature([10.0] * n, "degC"),
        _temperature([0.0] * n, "degC"),
        _temperature([5.0] * n, "degC"),
        thresh="17 degC",
        freq="MS",
    )
    assert_allclose(out.values, [31 * 12.0, 28 * 12.0])
