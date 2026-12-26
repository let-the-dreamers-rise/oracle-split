"""Unit tests for 13 functions from third-party scientific Python packages.

Expected values come from the documented formula, from a brute-force version of
the definition, or from an independent function, never from the output of the
function under test.
"""

import math

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import riskfolio as rp
import scikit_posthocs as sp
import scoringrules as sr
import xarray as xr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpy.testing import assert_allclose, assert_array_equal
from numpyro.distributions.util import cholesky_update
from scipy import stats
from scipy.signal.windows import dpss
from scipy.special import digamma
from skbio.diversity.alpha import chao1, chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation

# --------------------------------------------------------------------------
# weighted_interval_score
# --------------------------------------------------------------------------

WIS_OBS = np.array([5.0, 1.0, 7.5])
WIS_MEDIAN = np.array([4.0, 2.0, 5.0])
WIS_LOWER = np.array([[2.0, 3.0], [0.0, 1.5], [3.0, 4.0]])
WIS_UPPER = np.array([[6.0, 4.5], [3.0, 2.5], [7.0, 6.0]])
WIS_ALPHA = np.array([0.1, 0.5])


def _wis_reference(obs, median, lower, upper, alpha, w_median, w_alpha):
    """Documented WIS formula, one observation at a time."""
    out = []
    for y, m, lows, upps in zip(obs, median, lower, upper):
        total = w_median * abs(y - m)
        for lo, up, a, w in zip(lows, upps, alpha, w_alpha):
            penalty = max(lo - y, 0.0) + max(y - up, 0.0)
            total += w * ((up - lo) + 2.0 / a * penalty)
        out.append(total / (len(alpha) + 0.5))
    return np.array(out)


def test_weighted_interval_score__matches_formula_with_default_weights():
    expected = _wis_reference(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, 0.5, WIS_ALPHA / 2
    )
    actual = sr.weighted_interval_score(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA
    )
    assert_allclose(actual, expected)


def test_weighted_interval_score__matches_formula_with_custom_weights():
    w_alpha = np.array([0.3, 0.7])
    expected = _wis_reference(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, 2.0, w_alpha
    )
    actual = sr.weighted_interval_score(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, 2.0, w_alpha
    )
    assert_allclose(actual, expected)


def test_weighted_interval_score__matches_formula_with_numba():
    expected = _wis_reference(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, 0.5, WIS_ALPHA / 2
    )
    with sr.config_context(numba=True):
        actual = sr.weighted_interval_score(
            WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA
        )
    assert_allclose(actual, expected)


def test_weighted_interval_score__matches_formula_with_jax_input():
    expected = _wis_reference(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, 0.5, WIS_ALPHA / 2
    )
    args = (WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA)
    actual = sr.weighted_interval_score(*(jnp.asarray(a) for a in args))
    assert_allclose(actual, expected, rtol=1e-5)


def test_weighted_interval_score__zero_median_weight_leaves_interval_part():
    expected = _wis_reference(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, 0.0, WIS_ALPHA / 2
    )
    actual = sr.weighted_interval_score(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, w_median=0.0
    )
    assert_allclose(actual, expected)


def test_weighted_interval_score__perfect_point_forecast_scores_zero():
    y = np.array([3.0])
    bounds = np.full((1, 2), 3.0)
    assert_allclose(
        sr.weighted_interval_score(y, y, bounds, bounds, WIS_ALPHA), 0.0, atol=1e-12
    )


def test_weighted_interval_score__is_translation_invariant():
    shift = 10.0
    base = sr.weighted_interval_score(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA
    )
    moved = sr.weighted_interval_score(
        WIS_OBS + shift, WIS_MEDIAN + shift, WIS_LOWER + shift, WIS_UPPER + shift,
        WIS_ALPHA,
    )
    assert_allclose(moved, base)


def test_weighted_interval_score__approximates_crps_for_many_intervals():
    # stated in the docstring for the default weights
    dist = stats.norm(2.0, 1.5)
    alpha = np.arange(1, 200) / 200
    obs = np.array([1.0, 2.0, 5.0])
    lower = np.tile(dist.ppf(alpha / 2), (3, 1))
    upper = np.tile(dist.ppf(1 - alpha / 2), (3, 1))
    actual = sr.weighted_interval_score(obs, np.full(3, 2.0), lower, upper, alpha)
    # WIS averages 2 * pinball loss, which is the CRPS
    assert_allclose(actual, sr.crps_normal(obs, 2.0, 1.5), rtol=0.02)


# --------------------------------------------------------------------------
# error_spread_score
# --------------------------------------------------------------------------


def _ess_reference(obs, ens):
    """Christensen et al. (2015): (s^2 - e^2 - e*s*g)^2, g = sample skewness."""
    e = ens.mean() - obs
    s = ens.std(ddof=1)
    g = stats.skew(ens, bias=False)  # M / ((M-1)(M-2)) * sum(((x-m)/s)^3)
    return (s**2 - e**2 - e * s * g) ** 2


def test_error_spread_score__symmetric_ensemble():
    # skewness 0, s^2 = 2.5, e = 3 - 4 = -1
    ens = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert_allclose(sr.error_spread_score(4.0, ens), (2.5 - 1.0) ** 2)


def test_error_spread_score__zero_error_gives_fourth_power_of_spread():
    ens = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    assert_allclose(sr.error_spread_score(4.0, ens), ens.var(ddof=1) ** 2)


@pytest.mark.parametrize("numba", [True, False])
@pytest.mark.parametrize("obs", [3.0, 6.5])
def test_error_spread_score__skewed_ensemble_matches_formula(obs, numba):
    ens = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    with sr.config_context(numba=numba):
        actual = sr.error_spread_score(obs, ens)
    assert_allclose(actual, _ess_reference(obs, ens))


@pytest.mark.parametrize("obs", [0.0, 1.0])
def test_error_spread_score__two_point_distribution_scores_zero(obs):
    # For a two-point distribution (o - m)^2 = s^2 + g*s*(o - m) holds exactly at
    # both points, so the score is 0 up to the O(1/M) sampling corrections.
    ens = np.repeat([1.0, 0.0], [200, 800])
    assert_allclose(sr.error_spread_score(obs, ens), 0.0, atol=1e-4)


def test_error_spread_score__ensemble_axis_is_configurable():
    ens = np.random.default_rng(0).normal(size=(4, 7))
    obs = np.array([0.1, -0.2, 0.3, 1.0])
    by_row = sr.error_spread_score(obs, ens)
    assert by_row.shape == (4,)
    assert_allclose(sr.error_spread_score(obs, ens.T, m_axis=0), by_row)


# --------------------------------------------------------------------------
# crps_hypergeometric
# --------------------------------------------------------------------------


def _crps_hypergeometric_reference(obs, m, n, k):
    """CRPS = E|X - y| - E|X - X'| / 2 over the full support."""
    x = np.arange(max(0, k - n), min(m, k) + 1)
    p = stats.hypergeom(m + n, m, k).pmf(x)
    spread = (p[:, None] * p[None, :] * np.abs(x[:, None] - x[None, :])).sum()
    return (p * np.abs(x - obs)).sum() - 0.5 * spread


def test_crps_hypergeometric__docstring_example():
    assert_allclose(sr.crps_hypergeometric(5, 7, 13, 12), 0.44697415547610597)


@pytest.mark.parametrize(
    "obs, m, n, k",
    [(5, 7, 13, 12), (0, 7, 13, 12), (1, 3, 20, 4), (3, 5, 5, 5), (2, 4, 6, 9)],
)
def test_crps_hypergeometric__at_least_as_many_failures_as_successes(obs, m, n, k):
    assert_allclose(
        sr.crps_hypergeometric(obs, m, n, k),
        _crps_hypergeometric_reference(obs, m, n, k),
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    "obs, m, n, k", [(3, 10, 4, 6), (2, 10, 1, 5), (4, 6, 2, 5), (12, 20, 5, 15)]
)
def test_crps_hypergeometric__fewer_failures_than_successes(obs, m, n, k):
    # successes above n are possible here, so the sum must run past n
    assert min(m, k) > n
    assert_allclose(
        sr.crps_hypergeometric(obs, m, n, k),
        _crps_hypergeometric_reference(obs, m, n, k),
        rtol=1e-6,
    )


def test_crps_hypergeometric__no_draws_is_a_point_mass_at_zero():
    assert_allclose(sr.crps_hypergeometric(0, 5, 5, 0), 0.0, atol=1e-7)
    assert_allclose(sr.crps_hypergeometric(3, 5, 5, 0), 3.0, rtol=1e-6)


def test_crps_hypergeometric__array_parameters_match_scalar_calls():
    obs, m = np.array([5, 1]), np.array([7, 3])
    n, k = np.array([13, 20]), np.array([12, 4])
    expected = [
        _crps_hypergeometric_reference(*args) for args in zip(obs, m, n, k)
    ]
    assert_allclose(sr.crps_hypergeometric(obs, m, n, k), expected, rtol=1e-6)


# --------------------------------------------------------------------------
# chao1_ci
# --------------------------------------------------------------------------

CHAO_COUNTS = [1] * 6 + [2] * 2 + [5, 9]  # S_obs = 10, F1 = 6, F2 = 2


def _log_normal_interval(observed, estimate, variance, zscore=1.96):
    """EstimateS equation 13."""
    t = estimate - observed
    k = math.exp(zscore * math.sqrt(math.log(1 + variance / t**2)))
    return observed + t / k, observed + t * k


def test_chao1_ci__bias_corrected_with_singletons_and_doubletons():
    s, f1, f2 = 10, 6, 2
    estimate = s + f1 * (f1 - 1) / (2 * (f2 + 1))
    variance = (
        f1 * (f1 - 1) / (2 * (f2 + 1))
        + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
        + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4)
    )
    assert_allclose(
        chao1_ci(CHAO_COUNTS, bias_corrected=True),
        _log_normal_interval(s, estimate, variance),
    )


def test_chao1_ci__uncorrected_with_singletons_and_doubletons():
    s, f1, f2 = 10, 6, 2
    ratio = f1 / f2
    # EstimateS equation 5; the last coefficient is 1/4
    variance = f2 * (ratio**2 / 2 + ratio**3 + ratio**4 / 4)
    assert_allclose(
        chao1_ci(CHAO_COUNTS, bias_corrected=False),
        _log_normal_interval(s, s + f1**2 / (2 * f2), variance),
    )


def test_chao1_ci__both_variants_agree_for_large_f1_and_f2():
    # The bias correction vanishes as F1 and F2 grow with F1/F2 fixed.
    counts = np.repeat([1, 2, 7], [3000, 2000, 100])
    low, high = chao1_ci(counts, bias_corrected=True)
    raw_low, raw_high = chao1_ci(counts, bias_corrected=False)
    assert_allclose(raw_high - raw_low, high - low, rtol=2e-3)


def test_chao1_ci__bias_corrected_with_many_singletons():
    # F1^4 * F2 exceeds the int64 range here
    f1, f2 = 20_000.0, 10_000.0
    counts = np.repeat([1, 2, 7], [20_000, 10_000, 100])
    excess = f1 * (f1 - 1) / (2 * (f2 + 1))
    variance = (
        excess
        + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
        + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4)
    )
    assert_allclose(
        chao1_ci(counts, bias_corrected=True),
        _log_normal_interval(counts.size, counts.size + excess, variance),
    )


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__singletons_without_doubletons(bias_corrected):
    s, f1 = 6, 4
    estimate = s + f1 * (f1 - 1) / 2
    variance = (
        f1 * (f1 - 1) / 2 + f1 * (2 * f1 - 1) ** 2 / 4 - f1**4 / (4 * estimate)
    )
    assert_allclose(
        chao1_ci([1, 1, 1, 1, 4, 6], bias_corrected=bias_corrected),
        _log_normal_interval(s, estimate, variance),
    )


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__no_singletons(bias_corrected):
    # EstimateS equation 14: S_obs = 3, n = 9
    p = math.exp(-9 / 3)
    centre = 3 / (1 - p)
    half = 1.96 * math.sqrt(3 * p / (1 - p))
    assert_allclose(
        chao1_ci([2, 3, 4], bias_corrected=bias_corrected),
        (max(3, centre - half), centre + half),
    )


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__zero_counts_do_not_change_the_interval(bias_corrected):
    padded = CHAO_COUNTS + [0, 0, 0]
    assert_allclose(
        chao1_ci(padded, bias_corrected=bias_corrected),
        chao1_ci(CHAO_COUNTS, bias_corrected=bias_corrected),
    )


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__contains_estimate_and_widens_with_zscore(bias_corrected):
    low, high = chao1_ci(CHAO_COUNTS, bias_corrected=bias_corrected)
    wide_low, wide_high = chao1_ci(
        CHAO_COUNTS, bias_corrected=bias_corrected, zscore=2.58
    )
    estimate = chao1(CHAO_COUNTS, bias_corrected=bias_corrected)
    assert 10 < wide_low < low < estimate < high < wide_high


# --------------------------------------------------------------------------
# mixing_power
# --------------------------------------------------------------------------

MIXING_EXPONENTS = [-1, 1, 1.5, 2, 3]


@pytest.mark.parametrize("r", MIXING_EXPONENTS)
def test_mixing_power__matches_power_law(r):
    fracs, props = [0.2, 0.3, 0.5], [1.0, 2.0, 3.0]
    expected = sum(z * p**r for z, p in zip(fracs, props)) ** (1 / r)
    assert_allclose(mixing_power(fracs, props, r), expected)


@pytest.mark.parametrize("r", MIXING_EXPONENTS)
def test_mixing_power__identical_components_return_the_property(r):
    assert_allclose(mixing_power([0.4, 0.6], [0.15, 0.15], r), 0.15)


@pytest.mark.parametrize("r", MIXING_EXPONENTS)
def test_mixing_power__scales_with_the_properties(r):
    base = mixing_power([0.25, 0.75], [1.0, 4.0], r)
    assert_allclose(mixing_power([0.25, 0.75], [10.0, 40.0], r), 10 * base)


def test_mixing_power__increases_with_the_exponent():
    values = [mixing_power([0.5, 0.5], [2.0, 5.0], r) for r in MIXING_EXPONENTS]
    assert values == sorted(values)
    assert 2.0 < values[0] and values[-1] < 5.0


def test_mixing_power__docstring_example():
    assert_allclose(
        mixing_power([0.258, 0.742], [0.1692, 0.1528], -2), 0.15657104706719646
    )


# --------------------------------------------------------------------------
# osrt
# --------------------------------------------------------------------------


def _osrt_frame(groups):
    return pd.DataFrame(
        [(name, value) for name, values in groups for value in values],
        columns=["group", "value"],
    )


def _pooled_sd_over_root_n(groups):
    """sigma / sqrt(n) for equal group sizes n."""
    arrays = [np.asarray(v, dtype=float) for _, v in groups]
    n, k = arrays[0].size, len(arrays)
    sse = sum(((a - a.mean()) ** 2).sum() for a in arrays)
    return math.sqrt(sse / (k * n - k)) / math.sqrt(n)


OSRT_LOW, OSRT_MID, OSRT_HIGH = [1, 2, 3, 2], [4, 5, 4, 7], [8, 9, 7, 8]


def test_osrt__increasing_means():
    groups = [("a", OSRT_LOW), ("b", OSRT_MID), ("c", OSRT_HIGH)]
    pval, stat, df = sp.test_osrt(_osrt_frame(groups), "value", "group")
    expected = (8.0 - 2.0) / _pooled_sd_over_root_n(groups)
    assert df == 9
    assert_allclose(stat, expected)
    assert_allclose(pval, stats.studentized_range.sf(expected, 3, 9))
    assert pval < 0.001


def test_osrt__decreasing_means_are_not_significant():
    # The alternative is mu_1 <= mu_2 <= mu_3; the data point the other way.
    groups = [("a", OSRT_HIGH), ("b", OSRT_MID), ("c", OSRT_LOW)]
    pval, stat, df = sp.test_osrt(_osrt_frame(groups), "value", "group")
    assert df == 9
    assert stat <= 0
    assert pval > 0.5


def test_osrt__only_increases_count_towards_the_statistic():
    # The largest difference (first to second group) is a decrease. The largest
    # increase is from the second group to the third: 5 - 2.
    groups = [("a", OSRT_HIGH), ("b", OSRT_LOW), ("c", OSRT_MID)]
    _, stat, _ = sp.test_osrt(_osrt_frame(groups), "value", "group")
    assert_allclose(stat, (5.0 - 2.0) / _pooled_sd_over_root_n(groups))


def test_osrt__unsorted_groups_keep_their_order_of_appearance():
    # sort=False: the order is low, mid, high, although "high" sorts first
    groups = [("low", OSRT_LOW), ("mid", OSRT_MID), ("high", OSRT_HIGH)]
    pval, stat, _ = sp.test_osrt(_osrt_frame(groups), "value", "group")
    assert_allclose(stat, (8.0 - 2.0) / _pooled_sd_over_root_n(groups))
    assert pval < 0.001


def test_osrt__unequal_group_sizes():
    groups = [("a", [1.0, 3.0]), ("b", [6.0, 8.0, 7.0])]
    pval, stat, df = sp.test_osrt(_osrt_frame(groups), "value", "group")
    sigma = math.sqrt((2.0 + 2.0) / 3)
    expected = 5.0 / (sigma / math.sqrt(2) * math.sqrt(1 / 2 + 1 / 3))
    assert df == 3
    assert_allclose(stat, expected)
    assert_allclose(pval, stats.studentized_range.sf(expected, 2, 3))


# --------------------------------------------------------------------------
# invwishart_entropy
# --------------------------------------------------------------------------

INVWISHART_CASES = [
    pytest.param(5, np.array([[2.0]]), id="dim1"),
    pytest.param(7, np.array([[2.0, 0.5], [0.5, 1.0]]), id="dim2"),
    pytest.param(
        9, np.array([[2.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.5]]), id="dim3"
    ),
]


@pytest.mark.parametrize("df, scale", INVWISHART_CASES)
def test_invwishart_entropy__equals_wishart_entropy_plus_jacobian(df, scale):
    # X = W^-1 with W ~ Wishart(df, scale^-1) has |dX/dW| = |W|^-(p+1), hence
    # h(X) = h(W) - (p + 1) * E[log|W|].
    p = len(scale)
    precision = np.linalg.inv(scale)
    mean_logdet = (
        sum(digamma((df - i) / 2) for i in range(p))
        + p * math.log(2)
        + np.linalg.slogdet(precision)[1]
    )
    expected = stats.wishart.entropy(df, precision) - (p + 1) * mean_logdet
    assert_allclose(stats.invwishart.entropy(df, scale), expected)


@pytest.mark.parametrize("df, scale", INVWISHART_CASES)
def test_invwishart_entropy__matches_monte_carlo_mean_of_minus_logpdf(df, scale):
    p = len(scale)
    draws = stats.invwishart.rvs(df, scale, size=50_000, random_state=1)
    draws = np.moveaxis(np.reshape(draws, (-1, p, p)), 0, -1)
    logpdf = stats.invwishart.logpdf(draws, df, scale)
    standard_error = logpdf.std() / math.sqrt(logpdf.size)
    assert abs(stats.invwishart.entropy(df, scale) + logpdf.mean()) < (
        5 * standard_error
    )


def test_invwishart_entropy__one_dimension_equals_inverse_gamma():
    expected = stats.invgamma(3.5, scale=1.5).entropy()
    assert_allclose(stats.invwishart.entropy(7, 3.0), expected)


@pytest.mark.parametrize("df, scale", INVWISHART_CASES)
def test_invwishart_entropy__shift_under_scaling(df, scale):
    # multiplying X by c adds p * (p + 1) / 2 * log(c)
    p = len(scale)
    shift = stats.invwishart.entropy(df, 3 * scale) - stats.invwishart.entropy(
        df, scale
    )
    assert_allclose(shift, p * (p + 1) / 2 * math.log(3))


@pytest.mark.parametrize("df, scale", INVWISHART_CASES)
def test_invwishart_entropy__frozen_agrees(df, scale):
    assert_allclose(
        stats.invwishart(df, scale).entropy(), stats.invwishart.entropy(df, scale)
    )


# --------------------------------------------------------------------------
# yulesimon_cdf
# --------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.7, 2.5, 11.0])
def test_yulesimon_cdf__integer_x_is_the_running_sum_of_the_pmf(alpha):
    k = np.arange(1, 30)
    assert_allclose(
        stats.yulesimon.cdf(k, alpha), np.cumsum(stats.yulesimon.pmf(k, alpha))
    )


def test_yulesimon_cdf__known_values_for_alpha_one():
    # alpha = 1: pmf = 1 / (k (k + 1)), cdf = k / (k + 1)
    k = np.array([1, 2, 3, 9])
    assert_allclose(stats.yulesimon.cdf(k, 1.0), k / (k + 1))


@pytest.mark.parametrize("alpha", [1.0, 2.5])
@pytest.mark.parametrize("x", [1.2, 1.5, 2.999, 7.5])
def test_yulesimon_cdf__non_integer_x_equals_value_at_floor(x, alpha):
    assert_allclose(
        stats.yulesimon.cdf(x, alpha), stats.yulesimon.cdf(math.floor(x), alpha)
    )


def test_yulesimon_cdf__is_zero_below_the_support():
    assert_array_equal(stats.yulesimon.cdf([-3, 0, 0.5, 0.999], 2.5), 0.0)


def test_yulesimon_cdf__loc_shifts_the_distribution():
    k = np.arange(1, 6)
    assert_allclose(
        stats.yulesimon.cdf(k + 4, 2.5, loc=4), stats.yulesimon.cdf(k, 2.5)
    )


# --------------------------------------------------------------------------
# mean_squared_log_error
# --------------------------------------------------------------------------

MSLE_TRUE = np.array([1.0, 2.0, 3.0])
MSLE_PRED = np.array([1.0, 3.0, 5.0])
MSLE_VALUE = (math.log(3 / 4) ** 2 + math.log(4 / 6) ** 2) / 3


def test_mean_squared_log_error__without_square_root():
    assert_allclose(
        MeanSquaredLogError(square_root=False)(MSLE_TRUE, MSLE_PRED), MSLE_VALUE
    )


def test_mean_squared_log_error__with_square_root():
    assert_allclose(
        MeanSquaredLogError(square_root=True)(MSLE_TRUE, MSLE_PRED),
        math.sqrt(MSLE_VALUE),
    )


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__raw_values_per_column(square_root):
    y_true = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred = np.array([[2.0, 2.0], [3.0, 8.0]])
    expected = np.array([math.log(2 / 3) ** 2, math.log(5 / 9) ** 2]) / 2
    if square_root:
        expected = np.sqrt(expected)
    metric = MeanSquaredLogError(multioutput="raw_values", square_root=square_root)
    assert_allclose(metric(y_true, y_pred), expected)


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__perfect_forecast_is_zero(square_root):
    metric = MeanSquaredLogError(square_root=square_root)
    assert metric(MSLE_TRUE, MSLE_TRUE) == 0


def test_mean_squared_log_error__series_input_and_docstring_example():
    y_true, y_pred = pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 2.0, 4.0])
    actual = MeanSquaredLogError()(y_true, y_pred)
    assert_allclose(actual, math.log(4 / 5) ** 2 / 3)
    assert round(float(actual), 3) == 0.017


# --------------------------------------------------------------------------
# psd_array_multitaper
# --------------------------------------------------------------------------

SFREQ = 100.0
SIGNAL = np.random.default_rng(0).standard_normal((3, 256))


def _multitaper_reference(x, sfreq, normalization):
    """One-sided eigenvalue-weighted multitaper PSD with NW = 4."""
    n = x.shape[-1]
    tapers, ratios = dpss(n, 4.0, 8, sym=False, return_ratios=True)
    keep = ratios > 0.9
    tapers, ratios = tapers[keep], ratios[keep]
    x = x - x.mean(axis=-1, keepdims=True)
    power = np.abs(np.fft.rfft(x[:, None, :] * tapers, axis=-1)) ** 2
    power[..., 1:-1] *= 2  # n is even: DC and Nyquist appear once
    psd = (ratios[:, None] * power).sum(axis=1) / ratios.sum()
    return psd / sfreq if normalization == "full" else psd


def _power_from_coefficients(coefs, weights):
    """Combine tapers as mne does for output='power' (coefs have DC/sqrt(2))."""
    power = 2 * (np.abs(weights * coefs) ** 2).sum(axis=-2)
    return power / (weights**2).sum(axis=-2)


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__power_matches_reference(normalization):
    psd, freqs = psd_array_multitaper(
        SIGNAL, SFREQ, normalization=normalization, verbose="error"
    )
    assert_allclose(freqs, np.fft.rfftfreq(256, 1 / SFREQ))
    assert_allclose(
        psd, _multitaper_reference(SIGNAL, SFREQ, normalization), rtol=1e-6
    )


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__complex_coefficients_give_the_power(normalization):
    kwargs = dict(normalization=normalization, verbose="error")
    psd, freqs = psd_array_multitaper(SIGNAL, SFREQ, output="power", **kwargs)
    coefs, coef_freqs, weights = psd_array_multitaper(
        SIGNAL, SFREQ, output="complex", **kwargs
    )
    assert np.iscomplexobj(coefs)
    assert coefs.shape == (3, weights.size, freqs.size)
    assert_array_equal(coef_freqs, freqs)
    assert_allclose(_power_from_coefficients(coefs, weights), psd)


def test_psd_array_multitaper__full_normalization_integrates_to_the_variance():
    x = np.random.default_rng(1).standard_normal((20, 2000))
    psd, freqs = psd_array_multitaper(x, SFREQ, normalization="full", verbose="error")
    integral = psd.sum(axis=-1) * (freqs[1] - freqs[0])
    assert_allclose(integral.mean(), x.var(axis=-1).mean(), rtol=0.01)


def test_psd_array_multitaper__sine_peak_and_frequency_range():
    times = np.arange(500) / SFREQ
    psd, freqs = psd_array_multitaper(
        np.sin(2 * np.pi * 20.0 * times), SFREQ, fmin=10, fmax=30, bandwidth=2.0,
        verbose="error",
    )
    assert psd.shape == freqs.shape
    assert freqs[0] == 10 and freqs[-1] == 30
    assert abs(freqs[np.argmax(psd)] - 20.0) <= 1.0


def test_psd_array_multitaper__rejects_unknown_normalization():
    with pytest.raises(ValueError, match="normalization"):
        psd_array_multitaper(SIGNAL, SFREQ, normalization="none", verbose="error")


# --------------------------------------------------------------------------
# cholesky_update
# --------------------------------------------------------------------------

CHOLESKY_CASES = [
    pytest.param(
        np.array([[2.0, 0.0], [0.5, 1.5]]), np.array([1.0, -0.7]), id="2x2"
    ),
    pytest.param(
        np.array([[2.0, 0.0, 0.0], [0.5, 1.5, 0.0], [-0.3, 0.8, 1.2]]),
        np.array([1.0, -0.7, 0.4]),
        id="3x3",
    ),
]


@pytest.mark.parametrize("coef", [-0.5, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("L, x", CHOLESKY_CASES)
def test_cholesky_update__matches_direct_factorisation(L, x, coef):
    expected = np.linalg.cholesky(L @ L.T + coef * np.outer(x, x))
    actual = cholesky_update(jnp.asarray(L), jnp.asarray(x), coef)
    assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("L, x", CHOLESKY_CASES)
def test_cholesky_update__default_coef_is_one(L, x):
    L, x = jnp.asarray(L), jnp.asarray(x)
    assert_allclose(cholesky_update(L, x), cholesky_update(L, x, 1.0))


@pytest.mark.parametrize("L, x", CHOLESKY_CASES)
def test_cholesky_update__zero_coef_returns_the_factor(L, x):
    actual = cholesky_update(jnp.asarray(L), jnp.asarray(x), 0.0)
    assert_allclose(actual, L, rtol=1e-6, atol=1e-6)


def test_cholesky_update__result_is_lower_triangular_with_positive_diagonal():
    L, x = CHOLESKY_CASES[1].values
    actual = np.asarray(cholesky_update(jnp.asarray(L), jnp.asarray(x), 1.0))
    assert_allclose(np.triu(actual, 1), 0.0, atol=1e-6)
    assert (np.diag(actual) > 0).all()


def test_cholesky_update__broadcasts_over_a_batch_of_vectors():
    L, x = CHOLESKY_CASES[1].values
    batch = np.stack([x, 0.5 * x])
    actual = cholesky_update(jnp.asarray(L), jnp.asarray(batch), 1.0)
    assert actual.shape == (2, 3, 3)
    for row, vector in zip(actual, batch):
        assert_allclose(
            row, cholesky_update(jnp.asarray(L), jnp.asarray(vector), 1.0), rtol=1e-6
        )


# --------------------------------------------------------------------------
# owa_cvrg_scenarios
# --------------------------------------------------------------------------

RETURNS = np.array([-0.05, 0.02, 0.01, -0.03, 0.04, 0.06, -0.01, 0.03])
EQUAL_PROBS = np.full(8, 1 / 8)
UNEQUAL_PROBS = np.array([0.05, 0.10, 0.20, 0.10, 0.15, 0.20, 0.10, 0.10])


def _cvar(losses, probs, alpha):
    """Rockafellar-Uryasev: min over t of t + E[(loss - t)+] / alpha."""
    return min(
        t + (probs * np.maximum(losses - t, 0)).sum() / alpha for t in losses
    )


def _cvar_range(returns, probs, alpha, beta):
    return _cvar(-returns, probs, alpha) + _cvar(returns, probs, beta)


@pytest.mark.parametrize("alpha, beta", [(0.25, None), (0.3, 0.2), (0.05, 0.4)])
@pytest.mark.parametrize(
    "probs", [EQUAL_PROBS, UNEQUAL_PROBS], ids=["equal", "unequal"]
)
def test_owa_cvrg_scenarios__weighted_sorted_returns_give_the_cvar_range(
    probs, alpha, beta
):
    weights = rp.owa_cvrg_scenarios(RETURNS, probs, alpha=alpha, beta=beta)
    assert weights.shape == (8, 1)
    actual = np.sort(RETURNS) @ weights[:, 0]
    expected = _cvar_range(RETURNS, probs, alpha, alpha if beta is None else beta)
    assert_allclose(actual, expected)


@pytest.mark.parametrize("alpha, beta", [(0.25, None), (0.3, 0.2)])
def test_owa_cvrg_scenarios__equal_probabilities_match_owa_cvrg(alpha, beta):
    assert_allclose(
        rp.owa_cvrg_scenarios(RETURNS, EQUAL_PROBS, alpha, beta),
        rp.owa_cvrg(8, alpha, beta),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "probs", [EQUAL_PROBS, UNEQUAL_PROBS], ids=["equal", "unequal"]
)
def test_owa_cvrg_scenarios__swapping_gains_and_losses_mirrors_the_weights(probs):
    # range(X; alpha, beta) = range(-X; beta, alpha)
    weights = rp.owa_cvrg_scenarios(RETURNS, probs, 0.3, 0.2)
    mirrored = rp.owa_cvrg_scenarios(-RETURNS, probs, 0.2, 0.3)
    assert_allclose(weights, -mirrored[::-1], atol=1e-12)


@pytest.mark.parametrize(
    "probs", [EQUAL_PROBS, UNEQUAL_PROBS], ids=["equal", "unequal"]
)
def test_owa_cvrg_scenarios__weights_sum_to_zero(probs):
    # so that a constant shift of the returns leaves the range unchanged
    weights = rp.owa_cvrg_scenarios(RETURNS, probs, 0.3, 0.2)
    assert_allclose(weights.sum(), 0.0, atol=1e-12)


def test_owa_cvrg_scenarios__rejects_probabilities_that_do_not_sum_to_one():
    with pytest.raises(ValueError, match="probs must sum one"):
        rp.owa_cvrg_scenarios(RETURNS, EQUAL_PROBS / 2)


# --------------------------------------------------------------------------
# degree_days_below_approximation
# --------------------------------------------------------------------------

# With a threshold of 17 degC each day falls in a different documented case:
#   tasmax < thresh          17 - 5                   = 12
#   tas < thresh < tasmax    (17 - 4)/2 - (20 - 17)/4 = 5.75
#   tasmin < thresh < tas    (17 - 10)/4              = 1.75
#   thresh < tasmin          0
TASMAX = [10.0, 20.0, 24.0, 30.0]
TASMIN = [0.0, 4.0, 10.0, 20.0]
TAS = [5.0, 12.0, 18.0, 25.0]
DAILY_DEGREE_DAYS = [12.0, 5.75, 1.75, 0.0]


def _temperature(values_degc, units, start="2001-01-01"):
    values = np.asarray(values_degc, dtype=float)
    if units == "K":
        values = values + 273.15
    elif units == "degF":
        values = values * 9 / 5 + 32
    time = pd.date_range(start, periods=values.size, freq="D")
    return xr.DataArray(
        values, dims="time", coords={"time": time}, attrs={"units": units}
    )


def _degree_days(units_max, units_min, units_mean, thresh="17 degC", freq="YS"):
    return degree_days_below_approximation(
        _temperature(TASMAX, units_max),
        _temperature(TASMIN, units_min),
        _temperature(TAS, units_mean),
        thresh,
        freq,
    )


@pytest.mark.parametrize("day", range(4))
def test_degree_days_below_approximation__each_documented_case(day):
    # xclim needs at least 3 dates to infer the frequency: repeat the day
    fields = [_temperature([v[day]] * 3, "degC") for v in (TASMAX, TASMIN, TAS)]
    out = degree_days_below_approximation(*fields, "17 degC", "YS")
    assert_allclose(out.values, [3 * DAILY_DEGREE_DAYS[day]], atol=1e-12)


@pytest.mark.parametrize("units", ["degC", "K"])
@pytest.mark.parametrize("thresh", ["17 degC", "290.15 K"])
def test_degree_days_below_approximation__same_unit(units, thresh):
    out = _degree_days(units, units, units, thresh)
    assert_allclose(out.values, [sum(DAILY_DEGREE_DAYS)])


def test_degree_days_below_approximation__fahrenheit_gives_fahrenheit_days():
    out = _degree_days("degF", "degF", "degF")
    assert_allclose(out.values, [sum(DAILY_DEGREE_DAYS) * 9 / 5])


@pytest.mark.parametrize(
    "units_max, units_min, units_mean",
    [
        ("degC", "K", "degC"),
        ("K", "degC", "degC"),
        ("K", "K", "degC"),
        ("degC", "degC", "K"),
        ("degC", "K", "K"),
        ("K", "degC", "K"),
    ],
)
def test_degree_days_below_approximation__different_units(
    units_max, units_min, units_mean
):
    # degC and K share the size of a degree, so the number must not change
    out = _degree_days(units_max, units_min, units_mean)
    assert_allclose(out.values, [sum(DAILY_DEGREE_DAYS)])


def test_degree_days_below_approximation__sums_within_each_period():
    # 2 days in January and 2 in February
    fields = [_temperature(v, "degC", "2001-01-30") for v in (TASMAX, TASMIN, TAS)]
    out = degree_days_below_approximation(*fields, "17 degC", "MS")
    assert_allclose(out.values, [12.0 + 5.75, 1.75])
