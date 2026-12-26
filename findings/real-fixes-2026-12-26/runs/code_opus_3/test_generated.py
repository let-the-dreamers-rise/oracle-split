"""Unit tests for 13 functions from third-party scientific packages.

Expected values come from hand calculation, from the published definition written
out independently below, or from a mathematical identity. None are copied from
the output of the function under test.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import riskfolio as rk
import scikit_posthocs as sp
import scoringrules as sr
import xarray as xr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpy.testing import assert_allclose
from numpyro.distributions.util import cholesky_update
from scipy import stats
from scipy.signal.windows import dpss
from scipy.special import digamma
from skbio.diversity.alpha import chao1, chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation

jax.config.update("jax_enable_x64", True)


# --------------------------------------------------------------------------- #
# weighted_interval_score
# --------------------------------------------------------------------------- #

WIS_OBS = np.array([1.0, 5.0, -2.0])
WIS_MEDIAN = np.array([0.0, 4.0, 1.0])
WIS_LOWER = np.array([[-2.0, -1.0], [1.0, 3.0], [-1.0, 0.0]])
WIS_UPPER = np.array([[2.0, 1.0], [6.0, 4.5], [3.0, 2.0]])
WIS_ALPHA = np.array([0.2, 0.5])


def _wis(obs, median, lower, upper, alpha, w_median=0.5, w_alpha=None):
    """Bracher et al.: (w0 |y - m| + sum_k w_k IS_k) / (K + 1/2), w_k = alpha_k / 2."""
    w_alpha = alpha / 2 if w_alpha is None else w_alpha
    y = obs[:, None]
    interval = (
        (upper - lower)
        + 2 / alpha * np.maximum(lower - y, 0)
        + 2 / alpha * np.maximum(y - upper, 0)
    )
    return (w_median * np.abs(obs - median) + (w_alpha * interval).sum(-1)) / (
        len(alpha) + 0.5
    )


def test_weighted_interval_score__hand_computed_value():
    # IS(0.2) = 5, IS(0.5) = 1.5 + 4 * 0.5 = 3.5, |obs - median| = 1
    # (0.5 * 1 + 0.1 * 5 + 0.25 * 3.5) / 2.5 = 0.75
    res = sr.weighted_interval_score(
        np.array([5.0]),
        np.array([4.0]),
        np.array([[1.0, 3.0]]),
        np.array([[6.0, 4.5]]),
        WIS_ALPHA,
    )
    assert_allclose(res, [0.75])


def test_weighted_interval_score__matches_definition_default_weights():
    res = sr.weighted_interval_score(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA
    )
    assert_allclose(res, _wis(WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA))


def test_weighted_interval_score__matches_definition_custom_weights():
    w_alpha = np.array([0.7, 1.3])
    res = sr.weighted_interval_score(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, 2.0, w_alpha
    )
    expected = _wis(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, 2.0, w_alpha
    )
    assert_allclose(res, expected)


def test_weighted_interval_score__only_intervals_when_median_weight_is_zero():
    res = sr.weighted_interval_score(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, w_median=0.0
    )
    expected = _wis(WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, 0.0)
    assert_allclose(res, expected)


def test_weighted_interval_score__invariant_to_shifting_forecast_and_observation():
    base = sr.weighted_interval_score(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA
    )
    shifted = sr.weighted_interval_score(
        WIS_OBS + 10, WIS_MEDIAN + 10, WIS_LOWER + 10, WIS_UPPER + 10, WIS_ALPHA
    )
    assert_allclose(shifted, base)


def test_weighted_interval_score__approximates_crps_with_many_intervals():
    # Documented property of the default weights.
    mu, sigma = 3.0, 2.0
    obs = np.array([0.5, 3.0, 6.0])
    alpha = np.arange(1, 500) / 500
    lower = np.tile(stats.norm.ppf(alpha / 2, mu, sigma), (3, 1))
    upper = np.tile(stats.norm.ppf(1 - alpha / 2, mu, sigma), (3, 1))
    z = (obs - mu) / sigma
    crps = sigma * (
        z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi)
    )
    res = sr.weighted_interval_score(obs, np.full(3, mu), lower, upper, alpha)
    assert_allclose(res, crps, rtol=0.01)


def test_weighted_interval_score__numba_and_array_paths_agree():
    pytest.importorskip("numba")
    args = (WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA)
    with sr.config_context(numba=True):
        with_numba = sr.weighted_interval_score(*args)
    with sr.config_context(numba=False):
        without_numba = sr.weighted_interval_score(*args)
    assert_allclose(without_numba, with_numba)


# --------------------------------------------------------------------------- #
# error_spread_score
# --------------------------------------------------------------------------- #


def test_error_spread_score__symmetric_ensemble_hand_computed():
    # mean 2, variance 1, skewness 0, e = -0.5: (1 - 0.25)^2
    assert_allclose(sr.error_spread_score(2.5, np.array([1.0, 2.0, 3.0])), 0.5625)


def test_error_spread_score__skewed_ensemble_hand_computed():
    # mean 1, s^2 = 3, skewness g = 3 / (2 * 1) * 6 / 3**1.5 = sqrt(3), e = -1
    # (s^2 - e^2 - e s g)^2 = (3 - 1 + 3)^2
    assert_allclose(sr.error_spread_score(2.0, np.array([0.0, 0.0, 3.0])), 25.0)


def test_error_spread_score__matches_definition_with_sample_skewness():
    fct = np.random.default_rng(0).gamma(2.0, 1.0, size=(4, 20))
    obs = np.array([0.0, 1.0, 3.0, 5.0])
    s = fct.std(axis=-1, ddof=1)
    g = stats.skew(fct, axis=-1, bias=False)
    e = fct.mean(axis=-1) - obs
    assert_allclose(sr.error_spread_score(obs, fct), (s**2 - e**2 - e * s * g) ** 2)


def test_error_spread_score__large_ensemble_uses_distribution_skewness():
    # Gamma(2, 1): mean 2, variance 2, skewness sqrt(2). The skewness term must
    # not vanish as the ensemble grows.
    p = (np.arange(200_000) + 0.5) / 200_000
    fct = stats.gamma.ppf(p, 2.0)
    e = 2.0 - 0.0
    expected = (2.0 - e**2 - e * np.sqrt(2.0) * np.sqrt(2.0)) ** 2  # 36
    assert_allclose(sr.error_spread_score(0.0, fct), expected, rtol=0.01)


def test_error_spread_score__equals_variance_squared_when_mean_is_exact():
    fct = np.array([0.0, 0.0, 3.0, 5.0])
    assert_allclose(
        sr.error_spread_score(fct.mean(), fct), np.var(fct, ddof=1) ** 2
    )


def test_error_spread_score__scales_with_fourth_power_and_ignores_shift():
    fct = np.array([0.0, 1.0, 1.5, 6.0])
    base = sr.error_spread_score(2.0, fct)
    assert_allclose(sr.error_spread_score(6.0, 3 * fct), 81 * base)
    assert_allclose(sr.error_spread_score(7.0, fct + 5), base)


def test_error_spread_score__ensemble_axis_argument():
    fct = np.random.default_rng(1).normal(size=(3, 8))
    obs = np.array([0.1, -0.4, 1.0])
    assert_allclose(
        sr.error_spread_score(obs, fct.T, m_axis=0), sr.error_spread_score(obs, fct)
    )


# --------------------------------------------------------------------------- #
# crps_hypergeometric
# --------------------------------------------------------------------------- #


def _crps_hypergeometric(obs, m, n, k):
    """Integral of (F(x) - 1{x >= obs})^2 for m successes, n failures, k draws."""
    dist = stats.hypergeom(m + n, m, k)
    grid = np.arange(min(0, obs), max(k, obs) + 1)
    return float(np.sum((dist.cdf(grid) - (grid >= obs)) ** 2))


def test_crps_hypergeometric__documented_example():
    assert_allclose(sr.crps_hypergeometric(5, 7, 13, 12), 0.44697415547610597)


@pytest.mark.parametrize(
    "obs, m, n, k",
    [(5, 7, 13, 12), (0, 7, 13, 12), (3, 3, 20, 10), (2, 4, 4, 4), (9, 5, 6, 5)],
)
def test_crps_hypergeometric__matches_integral_when_failures_cover_support(
    obs, m, n, k
):
    assert_allclose(
        float(sr.crps_hypergeometric(obs, m, n, k)),
        _crps_hypergeometric(obs, m, n, k),
    )


@pytest.mark.parametrize(
    "obs, m, n, k",
    [(5, 20, 3, 10), (8, 13, 7, 12), (2, 10, 2, 5), (6, 30, 4, 8)],
)
def test_crps_hypergeometric__matches_integral_when_failures_are_few(obs, m, n, k):
    # Here n < min(m, k), so the number of successes can exceed n.
    assert_allclose(
        float(sr.crps_hypergeometric(obs, m, n, k)),
        _crps_hypergeometric(obs, m, n, k),
    )


def test_crps_hypergeometric__drawing_everything_gives_absolute_error():
    # k = m + n draws the whole population: exactly m successes.
    assert_allclose(float(sr.crps_hypergeometric(4, 6, 2, 8)), 2.0)


def test_crps_hypergeometric__no_draws_gives_absolute_error():
    assert_allclose(float(sr.crps_hypergeometric(3, 5, 7, 0)), 3.0)


def test_crps_hypergeometric__symmetric_in_successes_and_draws():
    # Hypergeometric(m, n, k) and Hypergeometric(k, m + n - k, m) are the same law.
    assert_allclose(
        float(sr.crps_hypergeometric(4, 12, 3, 6)),
        float(sr.crps_hypergeometric(4, 6, 9, 12)),
    )


def test_crps_hypergeometric__array_parameters():
    obs, m, n, k = (
        np.array([5, 3, 8]),
        np.array([7, 3, 13]),
        np.array([13, 20, 7]),
        np.array([12, 10, 12]),
    )
    expected = [_crps_hypergeometric(*args) for args in zip(obs, m, n, k)]
    assert_allclose(sr.crps_hypergeometric(obs, m, n, k), expected)


# --------------------------------------------------------------------------- #
# chao1_ci
# --------------------------------------------------------------------------- #

# 19 taxa: 10 singletons, 4 doubletons, 5 taxa seen four times
CHAO_COUNTS = np.array([4] * 5 + [2] * 4 + [1] * 10)


def _chao_log_interval(observed, estimate, variance, z=1.96):
    """EstimateS equation 13."""
    t = estimate - observed
    k = np.exp(z * np.sqrt(np.log(1 + variance / t**2)))
    return observed + t / k, observed + t * k


def test_chao1_ci__bias_corrected_matches_estimates_equations():
    s, d = 10, 4
    estimate = 19 + s * (s - 1) / (2 * (d + 1))
    variance = (
        s * (s - 1) / (2 * (d + 1))
        + s * (2 * s - 1) ** 2 / (4 * (d + 1) ** 2)
        + s**2 * d * (s - 1) ** 2 / (4 * (d + 1) ** 4)
    )
    assert_allclose(
        chao1_ci(CHAO_COUNTS, bias_corrected=True),
        _chao_log_interval(19, estimate, variance),
    )


def test_chao1_ci__uncorrected_matches_estimates_equations():
    # Variance d (r^2/2 + r^3 + r^4/4), r = s/d. The 1/4 also follows from the
    # delta method, since d(chao1)/d(F2) = -r^2/2.
    s, d = 10, 4
    r = s / d
    variance = d * (r**2 / 2 + r**3 + r**4 / 4)
    assert_allclose(
        chao1_ci(CHAO_COUNTS, bias_corrected=False),
        _chao_log_interval(19, 19 + s**2 / (2 * d), variance),
    )


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__zero_zscore_collapses_to_estimate(bias_corrected):
    estimate = chao1(CHAO_COUNTS, bias_corrected=bias_corrected)
    assert_allclose(
        chao1_ci(CHAO_COUNTS, bias_corrected=bias_corrected, zscore=0),
        (estimate, estimate),
    )


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__wider_for_larger_zscore_and_above_observed(bias_corrected):
    low90, high90 = chao1_ci(CHAO_COUNTS, bias_corrected, zscore=1.645)
    low99, high99 = chao1_ci(CHAO_COUNTS, bias_corrected, zscore=2.576)
    assert 19 < low99 < low90 < chao1(CHAO_COUNTS, bias_corrected) < high90 < high99


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__no_doubletons(bias_corrected):
    # EstimateS equation 7; both settings use the bias-corrected estimate.
    counts = [1, 1, 1, 3, 5]
    s, estimate = 3, 5 + 3 * 2 / 2
    variance = s * (s - 1) / 2 + s * (2 * s - 1) ** 2 / 4 - s**4 / (4 * estimate)
    assert_allclose(
        chao1_ci(counts, bias_corrected), _chao_log_interval(5, estimate, variance)
    )


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__no_singletons(bias_corrected):
    # EstimateS equation 14, with P = exp(-individuals / observed)
    counts = [2, 2, 3, 4]
    p = np.exp(-11 / 4)
    centre, half = 4 / (1 - p), 1.96 * np.sqrt(4 * p / (1 - p))
    assert_allclose(
        chao1_ci(counts, bias_corrected), (max(4, centre - half), centre + half)
    )


# --------------------------------------------------------------------------- #
# mixing_power
# --------------------------------------------------------------------------- #

MIX_EXPONENTS = [-1, 1, 1.5, 2, 3]
MIX_FRACS = [0.2, 0.3, 0.5]
MIX_PROPS = [1.5, 2.5, 4.0]


@pytest.mark.parametrize("r", MIX_EXPONENTS)
def test_mixing_power__matches_definition(r):
    expected = sum(z * p**r for z, p in zip(MIX_FRACS, MIX_PROPS)) ** (1 / r)
    assert_allclose(mixing_power(MIX_FRACS, MIX_PROPS, r), expected)


@pytest.mark.parametrize(
    "r, expected",
    [(-1, 1.6), (1, 2.5), (1.5, 4.5 ** (2 / 3)), (2, 8.5**0.5), (3, 32.5 ** (1 / 3))],
)
def test_mixing_power__hand_computed_equal_parts_of_1_and_4(r, expected):
    assert_allclose(mixing_power([0.5, 0.5], [1.0, 4.0], r), expected)


@pytest.mark.parametrize("r", MIX_EXPONENTS)
def test_mixing_power__equal_properties_are_unchanged(r):
    assert_allclose(mixing_power(MIX_FRACS, [2.7, 2.7, 2.7], r), 2.7)


@pytest.mark.parametrize("r", MIX_EXPONENTS)
def test_mixing_power__scales_linearly_with_properties(r):
    scaled = mixing_power(MIX_FRACS, [10 * p for p in MIX_PROPS], r)
    assert_allclose(scaled, 10 * mixing_power(MIX_FRACS, MIX_PROPS, r))


def test_mixing_power__increases_with_exponent():
    # Power mean inequality
    values = [mixing_power(MIX_FRACS, MIX_PROPS, r) for r in MIX_EXPONENTS]
    assert values == sorted(values)
    assert min(MIX_PROPS) < values[0] and values[-1] < max(MIX_PROPS)


# --------------------------------------------------------------------------- #
# osrt
# --------------------------------------------------------------------------- #


def _osrt(*groups):
    data = pd.DataFrame(
        [
            (label, float(value))
            for label, values in zip("abcdef", groups)
            for value in values
        ],
        columns=["group", "value"],
    )
    return sp.test_osrt(data, val_col="value", group_col="group")


def test_osrt__two_increasing_groups_hand_computed():
    # means 2 and 4, pooled variance 1, n = 3: q = 2 / sqrt(1/3)
    p, stat, df = _osrt([1, 2, 3], [3, 4, 5])
    assert_allclose(stat, 2 * np.sqrt(3))
    assert df == 4
    assert_allclose(p, stats.studentized_range.sf(2 * np.sqrt(3), 2, 4))


def test_osrt__increasing_means_unequal_group_sizes():
    groups = [[1, 2, 3, 2], [2, 3, 4], [5, 6, 4, 5, 7]]
    means = [np.mean(g) for g in groups]
    df = 12 - 3
    s = np.sqrt(sum(((np.array(g) - np.mean(g)) ** 2).sum() for g in groups) / df)
    expected = max(
        (means[j] - means[i])
        / (s * np.sqrt((1 / len(groups[i]) + 1 / len(groups[j])) / 2))
        for i in range(3)
        for j in range(i + 1, 3)
    )
    p, stat, res_df = _osrt(*groups)
    assert_allclose(stat, expected)
    assert res_df == df
    assert_allclose(p, stats.studentized_range.sf(expected, 3, df))


def test_osrt__stronger_increase_gives_smaller_p_value():
    p_weak, stat_weak, _ = _osrt([1, 2, 3], [2, 3, 4], [3, 4, 5])
    p_strong, stat_strong, _ = _osrt([1, 2, 3], [4, 5, 6], [7, 8, 9])
    assert stat_strong > stat_weak
    assert p_strong < p_weak


def test_osrt__decreasing_means_are_not_significant():
    # One-sided test of an increasing trend: a clear decrease is no evidence for it.
    p, stat, df = _osrt([7, 8, 9], [4, 5, 6], [1, 2, 3])
    assert df == 6
    assert stat <= 0
    assert p > 0.5


def test_osrt__direction_of_trend_matters():
    p_up, stat_up, _ = _osrt([1, 2, 3], [4, 5, 6], [7, 8, 9])
    p_down, stat_down, _ = _osrt([7, 8, 9], [4, 5, 6], [1, 2, 3])
    assert stat_up > stat_down
    assert p_up < p_down


def test_osrt__mixed_order_uses_largest_increase_only():
    # means 3, 1, 2: the largest increase is 1 (second to third group), although
    # the largest absolute difference is 2. Pooled variance 1, n = 3.
    _, stat, _ = _osrt([2, 3, 4], [0, 1, 2], [1, 2, 3])
    assert_allclose(stat, np.sqrt(3))


# --------------------------------------------------------------------------- #
# invwishart_entropy
# --------------------------------------------------------------------------- #

IW_CASES = {
    1: (5, np.array([[2.0]])),
    2: (5, np.array([[2.0, 0.3], [0.3, 1.0]])),
    3: (7, np.array([[2.0, 0.3, 0.1], [0.3, 1.0, -0.2], [0.1, -0.2, 1.5]])),
}


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_invwishart_entropy__matches_change_of_variables_from_wishart(dim):
    # If S ~ IW(df, scale), then W = S^-1 ~ Wishart(df, scale^-1) and
    # H(S) = H(W) - (dim + 1) E[log|W|].
    df, scale = IW_CASES[dim]
    inv = np.linalg.inv(scale)
    mean_log_det = (
        digamma((df + 1 - np.arange(1, dim + 1)) / 2).sum()
        + dim * np.log(2)
        + np.log(np.linalg.det(inv))
    )
    expected = stats.wishart.entropy(df, inv) - (dim + 1) * mean_log_det
    assert_allclose(stats.invwishart.entropy(df, scale), expected)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_invwishart_entropy__matches_mean_negative_log_density(dim):
    df, scale = IW_CASES[dim]
    n = 50_000
    draws = stats.invwishart.rvs(df, scale, size=n, random_state=1234)
    draws = np.moveaxis(draws.reshape(n, dim, dim), 0, -1)
    neg_log_pdf = -stats.invwishart.logpdf(draws, df, scale)
    standard_error = neg_log_pdf.std() / np.sqrt(n)
    entropy = stats.invwishart.entropy(df, scale)
    assert abs(entropy - neg_log_pdf.mean()) < 5 * standard_error


@pytest.mark.parametrize("df, scale", [(3, 1.0), (5, 2.0), (12, 0.4)])
def test_invwishart_entropy__one_dimension_is_inverse_gamma(df, scale):
    expected = stats.invgamma(df / 2, scale=scale / 2).entropy()
    assert_allclose(stats.invwishart.entropy(df, scale), expected)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_invwishart_entropy__scaling_adds_log_jacobian(dim):
    # A symmetric matrix has dim (dim + 1) / 2 free elements.
    df, scale = IW_CASES[dim]
    difference = stats.invwishart.entropy(df, 3 * scale) - stats.invwishart.entropy(
        df, scale
    )
    assert_allclose(difference, dim * (dim + 1) / 2 * np.log(3))


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_invwishart_entropy__frozen_distribution_agrees(dim):
    df, scale = IW_CASES[dim]
    assert_allclose(
        stats.invwishart(df, scale).entropy(), stats.invwishart.entropy(df, scale)
    )


# --------------------------------------------------------------------------- #
# yulesimon_cdf
# --------------------------------------------------------------------------- #


def test_yulesimon_cdf__hand_computed_integer_values():
    # alpha = 2: pmf(1) = 2/3, pmf(2) = 1/6, pmf(3) = 1/15
    assert_allclose(stats.yulesimon.cdf([1, 2, 3], 2.0), [2 / 3, 5 / 6, 9 / 10])


@pytest.mark.parametrize("alpha", [0.7, 2.0, 11.0])
def test_yulesimon_cdf__integer_x_is_sum_of_pmf(alpha):
    k = np.arange(1, 30)
    assert_allclose(
        stats.yulesimon.cdf(k, alpha), np.cumsum(stats.yulesimon.pmf(k, alpha))
    )


@pytest.mark.parametrize("alpha", [0.7, 2.0, 11.0])
@pytest.mark.parametrize("x", [1.5, 2.9, 10.25])
def test_yulesimon_cdf__non_integer_x_is_sum_of_pmf_up_to_x(x, alpha):
    k = np.arange(1, int(np.floor(x)) + 1)
    assert_allclose(
        stats.yulesimon.cdf(x, alpha), stats.yulesimon.pmf(k, alpha).sum()
    )


def test_yulesimon_cdf__is_constant_between_integers():
    x = np.array([2.0, 2.25, 2.5, 2.999])
    assert_allclose(stats.yulesimon.cdf(x, 2.0), np.full(4, 5 / 6))


def test_yulesimon_cdf__zero_below_support_and_one_at_infinity():
    assert_allclose(stats.yulesimon.cdf([-3, 0, 0.5, 0.99], 2.0), 0)
    assert stats.yulesimon.cdf(np.inf, 2.0) == 1


def test_yulesimon_cdf__loc_shifts_the_distribution():
    assert_allclose(
        stats.yulesimon.cdf([4, 5, 6], 2.0, loc=3), [2 / 3, 5 / 6, 9 / 10]
    )


# --------------------------------------------------------------------------- #
# mean_squared_log_error
# --------------------------------------------------------------------------- #

MSLE_TRUE = np.array([1.0, 2.0, 3.0, 10.0])
MSLE_PRED = np.array([1.5, 2.0, 4.0, 7.0])


def test_mean_squared_log_error__msle_matches_definition():
    expected = np.mean((np.log1p(MSLE_TRUE) - np.log1p(MSLE_PRED)) ** 2)
    metric = MeanSquaredLogError(square_root=False)
    assert_allclose(metric(MSLE_TRUE, MSLE_PRED), expected)


def test_mean_squared_log_error__rmsle_matches_definition():
    expected = np.sqrt(np.mean((np.log1p(MSLE_TRUE) - np.log1p(MSLE_PRED)) ** 2))
    metric = MeanSquaredLogError(square_root=True)
    assert_allclose(metric(MSLE_TRUE, MSLE_PRED), expected)


@pytest.mark.parametrize("square_root, expected", [(False, 4.0), (True, 2.0)])
def test_mean_squared_log_error__constant_log_error_of_two(square_root, expected):
    # 1 + y_pred = e^2 (1 + y_true), so every log error is exactly 2
    y_pred = np.exp(2) * (1 + MSLE_TRUE) - 1
    metric = MeanSquaredLogError(square_root=square_root)
    assert_allclose(metric(MSLE_TRUE, y_pred), expected)


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__zero_for_perfect_forecast(square_root):
    assert MeanSquaredLogError(square_root=square_root)(MSLE_TRUE, MSLE_TRUE) == 0


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__symmetric_in_arguments(square_root):
    metric = MeanSquaredLogError(square_root=square_root)
    assert_allclose(metric(MSLE_TRUE, MSLE_PRED), metric(MSLE_PRED, MSLE_TRUE))


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__raw_values_per_column(square_root):
    y_true = pd.DataFrame({"a": MSLE_TRUE, "b": MSLE_TRUE * 2})
    y_pred = pd.DataFrame({"a": MSLE_PRED, "b": MSLE_PRED + 1})
    expected = ((np.log1p(y_true) - np.log1p(y_pred)) ** 2).mean().to_numpy()
    if square_root:
        expected = np.sqrt(expected)
    metric = MeanSquaredLogError(multioutput="raw_values", square_root=square_root)
    assert_allclose(metric(y_true, y_pred), expected)


# --------------------------------------------------------------------------- #
# psd_array_multitaper
# --------------------------------------------------------------------------- #

PSD_SFREQ = 100.0


def _psd_signal(n_times):
    return 3 * np.random.default_rng(0).normal(size=(2, n_times)) + 1.0


def _reference_multitaper(x, normalization):
    """One-sided, eigenvalue-weighted multitaper PSD (half bandwidth 4)."""
    n = x.shape[-1]
    tapers, ratios = dpss(n, 4, 8, sym=False, return_ratios=True)
    tapers, ratios = tapers[ratios > 0.9], ratios[ratios > 0.9]
    x = x - x.mean(-1, keepdims=True)
    power = np.abs(np.fft.rfft(x[:, None, :] * tapers)) ** 2
    psd = 2 * np.einsum("t,ctf->cf", ratios, power) / ratios.sum()
    psd[:, 0] /= 2
    if n % 2 == 0:
        psd[:, -1] /= 2
    return psd / PSD_SFREQ if normalization == "full" else psd


@pytest.mark.parametrize("n_times", [256, 255])
@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__power_matches_reference(normalization, n_times):
    x = _psd_signal(n_times)
    psd, freqs = psd_array_multitaper(
        x, PSD_SFREQ, normalization=normalization, output="power", verbose="error"
    )
    assert_allclose(freqs, np.fft.rfftfreq(n_times, 1 / PSD_SFREQ))
    assert_allclose(psd, _reference_multitaper(x, normalization))


@pytest.mark.parametrize("n_times", [256, 255])
@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__complex_output_combines_to_power(
    normalization, n_times
):
    # Combining the tapered spectra with the returned weights is how MNE itself
    # turns them into a PSD, so it has to give the 'power' output.
    x = _psd_signal(n_times)
    kwargs = dict(normalization=normalization, verbose="error")
    psd, freqs = psd_array_multitaper(x, PSD_SFREQ, output="power", **kwargs)
    spectra, freqs_complex, weights = psd_array_multitaper(
        x, PSD_SFREQ, output="complex", **kwargs
    )
    combined = 2 * (np.abs(weights * spectra) ** 2).sum(-2) / (weights**2).sum(-2)
    assert_allclose(freqs_complex, freqs)
    assert_allclose(combined, psd)


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__output_shapes(normalization):
    x = np.random.default_rng(1).normal(size=(3, 2, 200))
    kwargs = dict(normalization=normalization, fmin=5, fmax=20, verbose="error")
    psd, freqs = psd_array_multitaper(x, PSD_SFREQ, output="power", **kwargs)
    spectra, _, weights = psd_array_multitaper(
        x, PSD_SFREQ, output="complex", **kwargs
    )
    assert freqs[0] == 5 and freqs[-1] == 20
    assert psd.shape == (3, 2, len(freqs)) and np.isrealobj(psd)
    assert spectra.shape == (3, 2, weights.shape[1], len(freqs))
    assert np.iscomplexobj(spectra)


def test_psd_array_multitaper__full_power_integrates_to_variance():
    x = np.random.default_rng(2).normal(scale=2.0, size=5000)
    psd, freqs = psd_array_multitaper(
        x, PSD_SFREQ, normalization="full", verbose="error"
    )
    assert_allclose(psd.sum() * (freqs[1] - freqs[0]), x.var(), rtol=0.05)


@pytest.mark.parametrize("output", ["power", "complex"])
def test_psd_array_multitaper__sine_peaks_at_its_frequency(output):
    t = np.arange(1000) / PSD_SFREQ
    result = psd_array_multitaper(
        np.sin(2 * np.pi * 12 * t), PSD_SFREQ, output=output, verbose="error"
    )
    spectrum, freqs = result[0], result[1]
    if output == "complex":
        spectrum = (np.abs(spectrum) ** 2).sum(axis=0)
    # the default full bandwidth is 8 * sfreq / n_times = 0.8 Hz
    assert abs(freqs[np.argmax(spectrum)] - 12) <= 0.4


# --------------------------------------------------------------------------- #
# cholesky_update
# --------------------------------------------------------------------------- #

CHOL_COEFS = [0.5, 1.0, 2.0, -0.2]
CHOL_CASES = {
    2: (np.array([[2.0, 0.0], [0.6, 1.5]]), np.array([0.8, -1.1])),
    3: (
        np.array([[2.0, 0.0, 0.0], [0.6, 1.5, 0.0], [-0.4, 0.9, 1.2]]),
        np.array([0.8, -1.1, 0.5]),
    ),
}


def test_cholesky_update__identity_plus_ones_hand_computed():
    # [[2, 1], [1, 2]] = L L^T
    res = cholesky_update(jnp.eye(2), jnp.ones(2))
    expected = [[np.sqrt(2), 0], [1 / np.sqrt(2), np.sqrt(1.5)]]
    assert_allclose(res, expected, atol=1e-12)


@pytest.mark.parametrize("coef", CHOL_COEFS)
@pytest.mark.parametrize("dim", [2, 3])
def test_cholesky_update__matches_direct_factorisation(dim, coef):
    chol, x = CHOL_CASES[dim]
    expected = np.linalg.cholesky(chol @ chol.T + coef * np.outer(x, x))
    res = cholesky_update(jnp.array(chol), jnp.array(x), coef)
    assert_allclose(res, expected, atol=1e-10)


@pytest.mark.parametrize("dim", [2, 3])
def test_cholesky_update__zero_coef_or_vector_changes_nothing(dim):
    chol, x = CHOL_CASES[dim]
    assert_allclose(
        cholesky_update(jnp.array(chol), jnp.array(x), 0.0), chol, atol=1e-12
    )
    assert_allclose(
        cholesky_update(jnp.array(chol), jnp.zeros(dim), 1.0), chol, atol=1e-12
    )


@pytest.mark.parametrize("coef", CHOL_COEFS)
def test_cholesky_update__vector_along_last_axis_changes_last_pivot_only(coef):
    chol, _ = CHOL_CASES[3]
    expected = chol.copy()
    expected[2, 2] = np.sqrt(1.2**2 + coef * 0.7**2)
    res = cholesky_update(jnp.array(chol), jnp.array([0.0, 0.0, 0.7]), coef)
    assert_allclose(res, expected, atol=1e-12)


@pytest.mark.parametrize("coef", CHOL_COEFS)
@pytest.mark.parametrize("dim", [2, 3])
def test_cholesky_update__result_is_lower_triangular_with_positive_diagonal(
    dim, coef
):
    chol, x = CHOL_CASES[dim]
    res = np.asarray(cholesky_update(jnp.array(chol), jnp.array(x), coef))
    assert_allclose(np.triu(res, 1), 0, atol=1e-12)
    assert (np.diag(res) > 0).all()


def test_cholesky_update__batched_vectors():
    chol, x = CHOL_CASES[3]
    xs = np.stack([x, 0.5 * x[::-1]])
    expected = np.stack([np.linalg.cholesky(chol @ chol.T + np.outer(v, v)) for v in xs])
    res = cholesky_update(jnp.array(chol), jnp.array(xs))
    assert_allclose(res, expected, atol=1e-10)


# --------------------------------------------------------------------------- #
# owa_cvrg_scenarios
# --------------------------------------------------------------------------- #

OWA_RETURNS = np.array([0.03, -0.02, 0.01, -0.05, 0.04, 0.00, 0.02, -0.01])
OWA_EQUAL = np.full(8, 1 / 8)
OWA_UNEQUAL = np.array([0.05, 0.10, 0.20, 0.05, 0.30, 0.10, 0.05, 0.15])
OWA_LEVELS = [(0.05, None), (0.25, None), (0.30, 0.40), (0.20, 0.10)]


def _cvar(x, probs, alpha):
    """Mean loss over the worst alpha probability mass."""
    left, total = alpha, 0.0
    for i in np.argsort(x):
        mass = min(probs[i], left)
        total -= mass * x[i]
        left -= mass
    return total / alpha


def _owa_value(x, probs, alpha, beta=None):
    probs = None if probs is None else probs.reshape(-1, 1)
    w = rk.owa_cvrg_scenarios(x.reshape(-1, 1), probs, alpha=alpha, beta=beta)
    assert w.shape == (len(x), 1)
    return float((np.sort(x) @ w)[0])


@pytest.mark.parametrize("alpha, beta", OWA_LEVELS)
def test_owa_cvrg_scenarios__equal_probabilities_give_cvar_range(alpha, beta):
    expected = _cvar(OWA_RETURNS, OWA_EQUAL, alpha) + _cvar(
        -OWA_RETURNS, OWA_EQUAL, beta or alpha
    )
    assert_allclose(_owa_value(OWA_RETURNS, OWA_EQUAL, alpha, beta), expected)


@pytest.mark.parametrize("alpha, beta", OWA_LEVELS)
def test_owa_cvrg_scenarios__unequal_probabilities_give_cvar_range(alpha, beta):
    expected = _cvar(OWA_RETURNS, OWA_UNEQUAL, alpha) + _cvar(
        -OWA_RETURNS, OWA_UNEQUAL, beta or alpha
    )
    assert_allclose(_owa_value(OWA_RETURNS, OWA_UNEQUAL, alpha, beta), expected)


def test_owa_cvrg_scenarios__unequal_probabilities_hand_computed_weights():
    # Worst 25%: all of the 0.2 scenario and 0.05 of the next. Best 25%: lies
    # inside the 0.5 scenario.
    w = rk.owa_cvrg_scenarios(
        np.array([[1.0], [2.0], [3.0]]), np.array([[0.2], [0.3], [0.5]]), alpha=0.25
    )
    assert_allclose(w.ravel(), [-0.8, -0.2, 1.0], atol=1e-12)


@pytest.mark.parametrize("probs", [OWA_EQUAL, OWA_UNEQUAL], ids=["equal", "unequal"])
def test_owa_cvrg_scenarios__agrees_with_cvrg_risk_function(probs):
    expected = rk.CVRG(
        OWA_RETURNS.reshape(-1, 1), alpha=0.3, beta=0.4, probs=probs.reshape(-1, 1)
    )
    assert_allclose(
        _owa_value(OWA_RETURNS, probs, 0.3, 0.4), float(np.squeeze(expected))
    )


@pytest.mark.parametrize("probs", [OWA_EQUAL, OWA_UNEQUAL], ids=["equal", "unequal"])
def test_owa_cvrg_scenarios__weights_sum_to_zero(probs):
    w = rk.owa_cvrg_scenarios(
        OWA_RETURNS.reshape(-1, 1), probs.reshape(-1, 1), alpha=0.3, beta=0.2
    )
    assert_allclose(w.sum(), 0, atol=1e-12)


def test_owa_cvrg_scenarios__missing_probabilities_mean_equal():
    assert_allclose(
        _owa_value(OWA_RETURNS, None, 0.25), _owa_value(OWA_RETURNS, OWA_EQUAL, 0.25)
    )


# --------------------------------------------------------------------------- #
# degree_days_below_approximation
# --------------------------------------------------------------------------- #

# One day per branch of the approximation, for a threshold of 17 degC
DD_TASMAX = [10.0, 20.0, 20.0, 30.0]
DD_TASMIN = [0.0, 5.0, 14.0, 20.0]
DD_TAS = [5.0, 15.0, 18.0, 25.0]
DD_DAILY = [
    17 - 5,  # threshold above tasmax
    (17 - 5) / 2 - (20 - 17) / 4,  # between tas and tasmax
    (17 - 14) / 4,  # between tasmin and tas
    0,  # below tasmin
]


def _temperature(celsius, units="degC"):
    offset, factor = {"degC": (0, 1), "K": (273.15, 1), "degF": (32, 1.8)}[units]
    return xr.DataArray(
        np.array(celsius) * factor + offset,
        dims="time",
        coords={"time": pd.date_range("2001-01-01", periods=len(celsius))},
        attrs={"units": units},
    )


def _degree_days(tasmax="degC", tasmin="degC", tas="degC", thresh="17 degC", freq="YS"):
    return degree_days_below_approximation(
        _temperature(DD_TASMAX, tasmax),
        _temperature(DD_TASMIN, tasmin),
        _temperature(DD_TAS, tas),
        thresh,
        freq,
    )


def test_degree_days_below_approximation__each_branch():
    # Daily output keeps the four days, one per branch, apart.
    assert_allclose(_degree_days(freq="D").values, DD_DAILY)


@pytest.mark.parametrize("units", ["degC", "K"])
def test_degree_days_below_approximation__same_unit_for_all_inputs(units):
    res = _degree_days(units, units, units)
    assert_allclose(res.values, [sum(DD_DAILY)])


@pytest.mark.parametrize("thresh", ["17 degC", "290.15 K", "62.6 degF"])
def test_degree_days_below_approximation__threshold_in_another_unit(thresh):
    assert_allclose(_degree_days(thresh=thresh).values, [sum(DD_DAILY)])


@pytest.mark.parametrize(
    "tasmax, tasmin, tas",
    [
        ("degC", "K", "degC"),
        ("K", "degC", "degC"),
        ("degC", "degC", "K"),
        ("K", "K", "degC"),
        ("degF", "degC", "degC"),
    ],
)
def test_degree_days_below_approximation__inputs_in_different_units(
    tasmax, tasmin, tas
):
    # The same temperatures, so the same number of kelvin days.
    res = _degree_days(tasmax, tasmin, tas)
    assert_allclose(res.values, [sum(DD_DAILY)])


def test_degree_days_below_approximation__resamples_to_requested_frequency():
    times = pd.date_range("2001-01-30", periods=4)
    tasmax, tasmin, tas = (
        _temperature(v).assign_coords(time=times)
        for v in (DD_TASMAX, DD_TASMIN, DD_TAS)
    )
    res = degree_days_below_approximation(tasmax, tasmin, tas, "17 degC", "MS")
    assert_allclose(res.values, [sum(DD_DAILY[:2]), sum(DD_DAILY[2:])])
