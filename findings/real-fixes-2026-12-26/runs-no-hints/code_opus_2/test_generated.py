"""Unit tests for 13 scientific functions from installed packages.

Expected values are never copied from the function under test. They come from the
published definition, a brute-force calculation, or an independent library routine.
Tests that currently fail do so because the installed function disagrees with its own
documentation or definition; the comment in each such test says how.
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
from scipy import signal, special, stats
from skbio.diversity.alpha import chao1, chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation


# --------------------------------------------------------------------------------------
# weighted_interval_score
# --------------------------------------------------------------------------------------
# WIS = (w0 * |y - m| + sum_k w_k * IS_k) / (K + 1/2), with w0 = 1/2, w_k = alpha_k / 2.


def _pinball(y, q, tau):
    return np.maximum(tau * (y - q), (tau - 1) * (y - q))


def test_weighted_interval_score__hand_computed_single_interval():
    # y=5, m=3, 80% interval [1, 4]: IS = 3 + (2/0.2)*(5-4) = 13
    # WIS = (0.5*|5-3| + 0.1*13) / 1.5
    out = sr.weighted_interval_score(
        np.array([5.0]), np.array([3.0]), np.array([[1.0]]), np.array([[4.0]]), np.array([0.2])
    )
    assert_allclose(out, [2.3 / 1.5])


def test_weighted_interval_score__zero_for_perfect_point_forecast():
    y = np.array([5.0])
    out = sr.weighted_interval_score(
        y, y, np.full((1, 2), 5.0), np.full((1, 2), 5.0), np.array([0.1, 0.5])
    )
    assert_allclose(out, [0.0], atol=1e-12)


def test_weighted_interval_score__equals_mean_of_doubled_pinball_losses():
    # With the canonical weights WIS is the mean, over the 2K+1 quantiles, of twice the
    # pinball loss (Bracher et al.).
    rng = np.random.default_rng(1)
    alpha = np.array([0.1, 0.4, 0.8])
    obs = rng.normal(size=6) * 3
    loc = rng.normal(size=6)
    lower = stats.norm.ppf(alpha / 2, loc[:, None])
    upper = stats.norm.ppf(1 - alpha / 2, loc[:, None])
    losses = np.concatenate(
        [
            _pinball(obs[:, None], lower, alpha / 2),
            _pinball(obs[:, None], upper, 1 - alpha / 2),
            _pinball(obs, loc, 0.5)[:, None],
        ],
        axis=1,
    )
    out = sr.weighted_interval_score(obs, loc, lower, upper, alpha)
    assert out.shape == obs.shape
    assert_allclose(out, 2 * losses.mean(axis=1))


def test_weighted_interval_score__approximates_crps_with_many_intervals():
    # The docstring states WIS ~ CRPS for the default weights.
    alpha = np.arange(1, 200) / 200
    obs, mu = np.array([1.3]), np.array([2.0])
    lower = stats.norm.ppf(alpha / 2, mu[:, None])
    upper = stats.norm.ppf(1 - alpha / 2, mu[:, None])
    out = sr.weighted_interval_score(obs, mu, lower, upper, alpha)
    assert_allclose(out, sr.crps_normal(obs, mu, 1.0), rtol=0.02)


def test_weighted_interval_score__is_translation_invariant():
    args = (np.array([0.5]), np.array([1.0]), np.array([[-1.0, 0.0]]), np.array([[3.0, 2.0]]))
    alpha = np.array([0.1, 0.5])
    shifted = [a + 100.0 for a in args]
    assert_allclose(
        sr.weighted_interval_score(*shifted, alpha), sr.weighted_interval_score(*args, alpha)
    )


def test_weighted_interval_score__custom_weights_on_intervals_only():
    # Median weight zero isolates the interval terms: IS_1 = 4, IS_2 = 2 + (2/0.5)*(4-2.5)
    out = sr.weighted_interval_score(
        np.array([4.0]),
        np.array([1.0]),
        np.array([[0.5, 0.5]]),
        np.array([[4.5, 2.5]]),
        np.array([0.1, 0.5]),
        w_median=0.0,
        w_alpha=np.array([1.0, 3.0]),
    )
    assert_allclose(out, [(1.0 * 4.0 + 3.0 * 8.0) / 2.5])


# --------------------------------------------------------------------------------------
# error_spread_score
# --------------------------------------------------------------------------------------
# ESS = (s^2 - e^2 - e*s*g)^2 with e = mean - obs, s the ddof=1 standard deviation and g
# the ensemble skewness M / ((M-1)(M-2)) * sum(((x - mean)/s)^3) (Christensen et al.).


def _ess(obs, ens):
    s = np.std(ens, ddof=1)
    g = stats.skew(ens, bias=False)
    e = np.mean(ens) - obs
    return (s**2 - e**2 - e * s * g) ** 2


def test_error_spread_score__symmetric_ensemble_by_hand():
    ens = np.array([1.0, 2.0, 3.0])  # mean 2, s = 1, g = 0
    assert_allclose(sr.error_spread_score(2.0, ens), 1.0)
    assert_allclose(sr.error_spread_score(3.0, ens), 0.0, atol=1e-12)
    assert_allclose(sr.error_spread_score(4.0, ens), 9.0)


@pytest.mark.parametrize("obs", [0.0, 5.0, 9.5])
def test_error_spread_score__skewed_ensemble_matches_definition(obs):
    # The installed code leaves the factor M out of the skewness.
    ens = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    assert_allclose(sr.error_spread_score(obs, ens), _ess(obs, ens))


def test_error_spread_score__large_exponential_ensemble_limit():
    # Exp(1): mean 1, s = 1, skewness 2, so ESS -> (1 - e^2 - 2e)^2.
    m = 200_000
    ens = stats.expon.ppf((np.arange(m) + 0.5) / m)
    obs = 0.25
    e = 1.0 - obs
    assert_allclose(sr.error_spread_score(obs, ens), (1 - e**2 - 2 * e) ** 2, rtol=5e-3)


def test_error_spread_score__respects_ensemble_axis():
    rng = np.random.default_rng(2)
    fct = rng.normal(size=(4, 7))
    obs = rng.normal(size=4)
    last = sr.error_spread_score(obs, fct)
    assert last.shape == (4,)
    assert_allclose(sr.error_spread_score(obs, fct.T, m_axis=0), last)


def test_error_spread_score__shift_reflection_and_scale_behaviour():
    ens = np.array([0.0, 1.0, 1.5, 4.0, 9.0])
    obs = 2.0
    base = sr.error_spread_score(obs, ens)
    assert_allclose(sr.error_spread_score(obs + 7, ens + 7), base)
    assert_allclose(sr.error_spread_score(-obs, -ens), base)
    assert_allclose(sr.error_spread_score(3 * obs, 3 * ens), 3**4 * base)


# --------------------------------------------------------------------------------------
# crps_hypergeometric
# --------------------------------------------------------------------------------------


def _crps_hypergeom(y, m, n, k):
    """E|X - y| - E|X - X'| / 2 over the full support max(0, k-n)..min(m, k)."""
    x = np.arange(max(0, k - n), min(m, k) + 1)
    p = stats.hypergeom.pmf(x, m + n, m, k)
    spread = np.abs(x[:, None] - x[None, :])
    return p @ np.abs(x - y) - 0.5 * p @ spread @ p


def test_crps_hypergeometric__documented_example():
    assert_allclose(sr.crps_hypergeometric(5, 7, 13, 12), _crps_hypergeom(5, 7, 13, 12))
    assert_allclose(sr.crps_hypergeometric(5, 7, 13, 12), 0.44697415547610597)


@pytest.mark.parametrize("args", [(5, 13, 7, 12), (3, 10, 2, 6), (0, 9, 4, 8)])
def test_crps_hypergeometric__more_successes_than_failures(args):
    # The number of successes can reach min(m, k). The installed code sums only to n, so
    # it drops part of the support whenever n < min(m, k).
    assert_allclose(sr.crps_hypergeometric(*args), _crps_hypergeom(*args))


def test_crps_hypergeometric__degenerate_distribution_is_absolute_error():
    assert_allclose(sr.crps_hypergeometric(3, 5, 6, 0), 3.0)  # no draws: X = 0
    assert_allclose(sr.crps_hypergeometric(2, 5, 6, 11), 3.0)  # all drawn: X = m = 5


def test_crps_hypergeometric__no_failures_in_population():
    # n = 0 means every draw is a success, X = k.
    assert_allclose(sr.crps_hypergeometric(0, 4, 0, 2), 2.0)


def test_crps_hypergeometric__observation_outside_support():
    for y in (-2, 9):
        assert_allclose(sr.crps_hypergeometric(y, 5, 8, 6), _crps_hypergeom(y, 5, 8, 6))


def test_crps_hypergeometric__broadcasts_over_arrays():
    obs, m, n, k = (np.array(v) for v in ([5, 3, 1], [7, 4, 5], [13, 12, 9], [12, 6, 4]))
    expected = [_crps_hypergeom(*a) for a in zip(obs, m, n, k)]
    assert_allclose(sr.crps_hypergeometric(obs, m, n, k), expected, rtol=1e-6)
    assert_allclose(
        sr.crps_hypergeometric(np.arange(4), 5, 8, 6),
        [_crps_hypergeom(y, 5, 8, 6) for y in range(4)],
    )


# --------------------------------------------------------------------------------------
# chao1_ci
# --------------------------------------------------------------------------------------
CHAO_COUNTS = np.array([1, 1, 1, 1, 2, 2, 3, 5, 8])  # 9 observed, F1 = 4, F2 = 2


def _log_ci(s_obs, extra, var, z=1.96):
    k = math.exp(z * math.sqrt(math.log(1 + var / extra**2)))
    return s_obs + extra / k, s_obs + extra * k


def test_chao1_ci__bias_corrected_equation_6():
    s, d = 4, 2
    extra = s * (s - 1) / (2 * (d + 1))
    var = (
        s * (s - 1) / (2 * (d + 1))
        + s * (2 * s - 1) ** 2 / (4 * (d + 1) ** 2)
        + s**2 * d * (s - 1) ** 2 / (4 * (d + 1) ** 4)
    )
    assert_allclose(chao1_ci(CHAO_COUNTS), _log_ci(9, extra, var))


def test_chao1_ci__uncorrected_equation_5():
    # Delta-method variance of S_obs + F1^2/(2 F2), with r = F1/F2:
    #   sum_i (dS/df_i)^2 f_i - S_hat = F2 * (r^4/4 + r^3 + r^2/2).
    # The installed code uses 0.24 instead of 1/4 for the r^4 term.
    obs, s, d = 9, 4, 2
    r = s / d
    extra = s**2 / (2 * d)
    var = (obs - s - d) + s * (1 + r) ** 2 + d * (1 - r**2 / 2) ** 2 - (obs + extra)
    assert_allclose(var, d * (r**4 / 4 + r**3 + r**2 / 2))
    assert_allclose(chao1_ci(CHAO_COUNTS, bias_corrected=False), _log_ci(obs, extra, var))


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__singletons_without_doubletons_equation_7(bias_corrected):
    counts = [1, 1, 1, 4, 6]
    s, extra = 3, 3.0
    var = s * (s - 1) / 2 + s * (2 * s - 1) ** 2 / 4 - s**4 / (4 * (5 + extra))
    assert_allclose(chao1_ci(counts, bias_corrected=bias_corrected), _log_ci(5, extra, var))


def test_chao1_ci__no_singletons_equation_14():
    counts = np.array([2, 2, 3, 4])
    n, s = 11, 4
    p = math.exp(-n / s)
    mid, half = s / (1 - p), 1.96 * math.sqrt(s * p / (1 - p))
    assert_allclose(chao1_ci(counts), (max(s, mid - half), mid + half))


def test_chao1_ci__lone_singleton_collapses_to_observed():
    # One singleton, bias-corrected: the estimate equals the observed richness.
    assert_allclose(chao1_ci([1, 3, 4]), (3, 3))


def test_chao1_ci__brackets_estimate_and_widens_with_zscore():
    est = chao1(CHAO_COUNTS)
    lo90, hi90 = chao1_ci(CHAO_COUNTS, zscore=1.645)
    lo99, hi99 = chao1_ci(CHAO_COUNTS, zscore=2.576)
    assert 9 < lo99 < lo90 < est < hi90 < hi99


def test_chao1_ci__unobserved_taxa_are_ignored():
    padded = np.concatenate([[0, 0], CHAO_COUNTS, [0]])
    assert_allclose(chao1_ci(padded), chao1_ci(CHAO_COUNTS))


# --------------------------------------------------------------------------------------
# mixing_power
# --------------------------------------------------------------------------------------
_R = [1, 2, 3, 4, 1 / 3, 2 / 3, 4 / 3, 5 / 3, 1 / 6, 5 / 6]
_R += [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.5]
MIX_EXPONENTS = _R + [-r for r in _R] + [0.1, 2.5, -7.0]


def test_mixing_power__documented_example():
    assert_allclose(mixing_power([0.258, 0.742], [0.1692, 0.1528], -2), 0.15657104706719646)


@pytest.mark.parametrize("r", MIX_EXPONENTS, ids=lambda r: f"r={r:.4g}")
def test_mixing_power__matches_definition(r):
    # prop_mix^r = sum z_i prop_i^r. The installed special case for r = 1.5 sums
    # z_i * prop_i^2 instead of z_i * prop_i^1.5.
    fracs, props = [0.2, 0.3, 0.5], [0.17, 2.15, 9.4]
    expected = sum(z * p**r for z, p in zip(fracs, props)) ** (1 / r)
    assert_allclose(mixing_power(fracs, props, r), expected, rtol=1e-12)


@pytest.mark.parametrize("r", [-3, -0.5, 1 / 3, 1, 1.5, 2.2])
def test_mixing_power__pure_component_returns_its_property(r):
    assert_allclose(mixing_power([1.0], [3.7], r), 3.7)
    assert_allclose(mixing_power([0.0, 1.0], [8.0, 3.7], r), 3.7)


def test_mixing_power__power_mean_inequality():
    fracs, props = [0.25, 0.75], [1.0, 6.0]
    vals = [mixing_power(fracs, props, r) for r in (-4, -1, -0.5, 0.5, 1, 2, 3, 4)]
    assert all(a < b for a, b in zip(vals, vals[1:]))
    assert min(props) < vals[0] and vals[-1] < max(props)


# --------------------------------------------------------------------------------------
# osrt  (Hayter's one-sided studentised range test)
# --------------------------------------------------------------------------------------
# Statistic: max over i < j of (mean_j - mean_i) / (s/sqrt(2) * sqrt(1/n_i + 1/n_j)).


def _frame(groups):
    return pd.DataFrame(
        [(name, v) for name, vals in groups for v in vals], columns=["g", "v"]
    )


def test_osrt__increasing_means_by_hand():
    data = _frame([("a", [1, 2, 3]), ("b", [4, 5, 6]), ("c", [8, 9, 10])])
    p, stat, df = sp.test_osrt(data, val_col="v", group_col="g")
    # within-group variance 1, largest ordered difference 9 - 2 = 7
    assert df == 6
    assert_allclose(stat, 7 * math.sqrt(3))
    assert_allclose(p, stats.studentized_range.sf(stat, 3, 6))


def test_osrt__unequal_group_sizes_by_hand():
    data = _frame([("a", [0, 2]), ("b", [3, 4, 5, 4])])
    p, stat, df = sp.test_osrt(data, val_col="v", group_col="g")
    s = math.sqrt((2 + 2) / 4)
    assert df == 4
    assert_allclose(stat, 3 / (s / math.sqrt(2) * math.sqrt(1 / 2 + 1 / 4)))


def test_osrt__decreasing_means_are_not_evidence_for_increasing_order():
    # A one-sided test against an increasing trend must not reject for a decreasing one.
    # The installed code takes |mean_j - mean_i|, which makes it a two-sided test.
    up = [("a", [1, 2, 3]), ("b", [4, 5, 6]), ("c", [8, 9, 10])]
    p_up, stat_up, _ = sp.test_osrt(_frame(up), val_col="v", group_col="g")
    down = [(name, vals) for (name, _), (_, vals) in zip(up, up[::-1])]
    p_down, stat_down, _ = sp.test_osrt(_frame(down), val_col="v", group_col="g")
    assert stat_down < stat_up
    assert p_up < 0.001
    assert p_down > 0.5


def test_osrt__group_order_follows_appearance_unless_sorted():
    # Order of appearance c, a, b gives means 2 < 5 < 9; sorted order a, b, c gives
    # 5, 9, 2, whose largest ordered increase is only 4.
    # Besides the absolute value noted above, the installed code lists the groups with
    # np.unique, which always sorts them, so sort=False has no effect on their order.
    data = _frame([("c", [1, 2, 3]), ("a", [4, 5, 6]), ("b", [8, 9, 10])])
    stat_appearance = sp.test_osrt(data, val_col="v", group_col="g", sort=False)[1]
    stat_sorted = sp.test_osrt(data, val_col="v", group_col="g", sort=True)[1]
    assert_allclose(stat_appearance, 7 * math.sqrt(3))
    assert_allclose(stat_sorted, 4 * math.sqrt(3))


def test_osrt__shift_and_scale_invariance():
    data = _frame([("a", [1, 2, 4]), ("b", [3, 5, 6]), ("c", [5, 9, 10])])
    base = sp.test_osrt(data, val_col="v", group_col="g")
    moved = sp.test_osrt(data.assign(v=data.v * 2.5 - 40), val_col="v", group_col="g")
    assert_allclose(moved, base)


def test_osrt__list_input_and_missing_values():
    data = _frame([("a", [1, 2, 3, np.nan]), ("b", [4, 5, 7])])
    expected = sp.test_osrt([[1, 2, 3], [4, 5, 7]])
    assert_allclose(sp.test_osrt(data, val_col="v", group_col="g"), expected)
    assert expected[2] == 4


# --------------------------------------------------------------------------------------
# invwishart_entropy
# --------------------------------------------------------------------------------------


def _invwishart_entropy(df, scale):
    """Entropy of W^-1 for W ~ Wishart(df, scale^-1), by change of variables.

    H(W^-1) = H(W) - (p + 1) E[log|W|].
    """
    p = scale.shape[0]
    e_logdet = (
        special.psi((df + 1 - np.arange(1, p + 1)) / 2).sum()
        + p * math.log(2)
        - np.linalg.slogdet(scale)[1]
    )
    return stats.wishart.entropy(df, np.linalg.inv(scale)) - (p + 1) * e_logdet


def test_invwishart_entropy__one_dimension_is_inverse_gamma():
    for df, scale in [(5, 2.0), (3.5, 0.4)]:
        assert_allclose(
            stats.invwishart.entropy(df, scale),
            stats.invgamma.entropy(df / 2, scale=scale / 2),
        )


@pytest.mark.parametrize(
    "df, scale",
    [
        (6, np.array([[2.0, 0.5], [0.5, 1.0]])),
        (7.5, np.diag([1.0, 2.0, 3.0])),
        (12, np.eye(4)),
    ],
)
def test_invwishart_entropy__matches_change_of_variables(df, scale):
    # The formula contains (p+1)/2 * log|scale/2| = (p+1)/2 * (log|scale| - p log 2).
    # The installed code subtracts log 2 only once, so it is wrong for p > 1.
    assert_allclose(stats.invwishart.entropy(df, scale), _invwishart_entropy(df, scale))


def test_invwishart_entropy__matches_monte_carlo():
    df, scale = 8, np.array([[1.5, -0.3], [-0.3, 0.8]])
    x = stats.invwishart.rvs(df, scale, size=100_000, random_state=11)
    logpdf = stats.invwishart.logpdf(np.moveaxis(x, 0, -1), df, scale)
    stderr = logpdf.std() / math.sqrt(logpdf.size)
    assert abs(stats.invwishart.entropy(df, scale) + logpdf.mean()) < 5 * stderr


def test_invwishart_entropy__scaling_adds_log_jacobian():
    scale, c, p = np.array([[2.0, 0.3], [0.3, 1.0]]), 3.0, 2
    diff = stats.invwishart.entropy(7, c * scale) - stats.invwishart.entropy(7, scale)
    assert_allclose(diff, p * (p + 1) / 2 * math.log(c))


def test_invwishart_entropy__frozen_agrees():
    scale = np.array([[2.0, 0.3], [0.3, 1.0]])
    assert_allclose(stats.invwishart(7, scale).entropy(), stats.invwishart.entropy(7, scale))


# --------------------------------------------------------------------------------------
# yulesimon_cdf
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0, 3.7, 11.0])
def test_yulesimon_cdf__is_cumulative_sum_of_pmf(alpha):
    k = np.arange(1, 40)
    pmf = alpha * special.beta(k, alpha + 1)
    assert_allclose(stats.yulesimon.cdf(k, alpha), np.cumsum(pmf), rtol=1e-12)


def test_yulesimon_cdf__closed_forms_for_integer_alpha():
    k = np.arange(1, 50)
    assert_allclose(stats.yulesimon.cdf(k, 1), k / (k + 1))
    assert_allclose(stats.yulesimon.cdf(k, 2), 1 - 2 / ((k + 1) * (k + 2)))


def test_yulesimon_cdf__limits_outside_support():
    assert_array_equal(stats.yulesimon.cdf([-np.inf, -3, 0, 0.99], 2), [0, 0, 0, 0])
    assert stats.yulesimon.cdf(np.inf, 2) == 1


def test_yulesimon_cdf__is_constant_between_integers():
    # X is integer valued, so P(X <= 1.5) = P(X = 1) = 2/3. The installed _cdf does not
    # floor its argument, unlike geom, poisson, zipf and the other discrete distributions.
    assert_allclose(stats.yulesimon.cdf([1.0, 1.5, 1.999], 2), [2 / 3] * 3)
    assert_allclose(stats.yulesimon.cdf(4.7, 0.5), stats.yulesimon.cdf(4, 0.5))


def test_yulesimon_cdf__complements_sf_and_inverts_ppf():
    k = np.arange(1, 25)
    for alpha in (0.8, 2.5):
        cdf = stats.yulesimon.cdf(k, alpha)
        assert_allclose(cdf + stats.yulesimon.sf(k, alpha), 1)
        assert_array_equal(stats.yulesimon.ppf(cdf - 1e-9, alpha), k)


def test_yulesimon_cdf__loc_broadcasting_and_invalid_shape():
    assert_allclose(stats.yulesimon.cdf(7, 2, loc=4), stats.yulesimon.cdf(3, 2))
    out = stats.yulesimon.cdf(np.array([[1], [2]]), np.array([1.0, 2.0, -1.0]))
    assert_allclose(out[:, :2], [[1 / 2, 2 / 3], [2 / 3, 5 / 6]])
    assert np.isnan(out[:, 2]).all()


# --------------------------------------------------------------------------------------
# mean_squared_log_error
# --------------------------------------------------------------------------------------
MSLE_TRUE = np.array([1.0, 2.0, 3.0, 7.0])
MSLE_PRED = np.array([1.0, 2.0, 4.0, 5.0])
MSLE_VALUE = (math.log(4 / 5) ** 2 + math.log(8 / 6) ** 2) / 4


def test_mean_squared_log_error__by_hand():
    assert_allclose(MeanSquaredLogError()(MSLE_TRUE, MSLE_PRED), MSLE_VALUE)
    assert MeanSquaredLogError()(MSLE_TRUE, MSLE_TRUE) == 0


def test_mean_squared_log_error__square_root_gives_rmsle():
    # Documented: "If True, returns Root Mean Squared Log Error". The installed class
    # returns the unrooted value.
    metric = MeanSquaredLogError(square_root=True)
    assert_allclose(metric(MSLE_TRUE, MSLE_PRED), math.sqrt(MSLE_VALUE))


def test_mean_squared_log_error__multioutput_options():
    y_true = pd.DataFrame({"a": MSLE_TRUE, "b": [7.0, 3.0, 2.0, 1.0]})
    y_pred = pd.DataFrame({"a": MSLE_PRED, "b": [7.0, 3.0, 1.0, 1.0]})
    raw = np.array([MSLE_VALUE, math.log(3 / 2) ** 2 / 4])
    assert_allclose(MeanSquaredLogError(multioutput="raw_values")(y_true, y_pred), raw)
    assert_allclose(MeanSquaredLogError()(y_true, y_pred), raw.mean())
    weighted = MeanSquaredLogError(multioutput=[0.3, 0.7])
    assert_allclose(weighted(y_true, y_pred), raw @ [0.3, 0.7])


def test_mean_squared_log_error__by_index_returns_pointwise_errors():
    idx = pd.date_range("2020-01-01", periods=4, freq="D")
    y_true, y_pred = pd.Series(MSLE_TRUE, idx), pd.Series(MSLE_PRED, idx)
    out = MeanSquaredLogError(by_index=True)(y_true, y_pred)
    assert out.index.equals(idx)
    assert_allclose(out, [0, 0, math.log(4 / 5) ** 2, math.log(8 / 6) ** 2])


def test_mean_squared_log_error__hierarchical_levels():
    idx = pd.MultiIndex.from_product([["x", "y"], range(4)], names=["inst", "time"])
    y_true = pd.DataFrame({"v": np.r_[MSLE_TRUE, MSLE_TRUE]}, index=idx)
    y_pred = pd.DataFrame({"v": np.r_[MSLE_PRED, MSLE_TRUE]}, index=idx)
    raw = MeanSquaredLogError(multilevel="raw_values")(y_true, y_pred)
    assert_allclose(raw.to_numpy().ravel(), [MSLE_VALUE, 0])
    assert_allclose(MeanSquaredLogError()(y_true, y_pred), MSLE_VALUE / 2)


# --------------------------------------------------------------------------------------
# psd_array_multitaper
# --------------------------------------------------------------------------------------


def _multitaper_reference(x, sfreq, half_nbw=4.0, low_bias=True):
    """Eigenvalue-weighted mean of one-sided DPSS periodograms, in units^2/Hz.

    The periodic tapers are used as returned, without renormalising their energy.
    """
    tapers, eig = signal.windows.dpss(
        x.size, half_nbw, int(2 * half_nbw), sym=False, norm=2, return_ratios=True
    )
    if low_bias:
        tapers, eig = tapers[eig > 0.9], eig[eig > 0.9]
    # boxcar "density" scaling divides by sfreq * N; unit-energy tapers need only sfreq
    psd = x.size * signal.periodogram(x * tapers, sfreq, detrend=False)[1]
    return eig @ psd / eig.sum()


@pytest.mark.parametrize("n_times", [256, 255])
def test_psd_array_multitaper__matches_dpss_periodograms(n_times):
    sfreq = 100.0
    x = np.random.default_rng(3).normal(size=n_times) + 2.0
    ref = _multitaper_reference(x - x.mean(), sfreq)
    full, freqs = psd_array_multitaper(x, sfreq, normalization="full", verbose=False)
    length, _ = psd_array_multitaper(x, sfreq, normalization="length", verbose=False)
    assert_allclose(freqs, np.fft.rfftfreq(n_times, 1 / sfreq))
    assert_allclose(full, ref)
    assert_allclose(length, ref * sfreq)


def test_psd_array_multitaper__bandwidth_and_dc_options():
    sfreq, n = 100.0, 200
    x = np.random.default_rng(4).normal(size=n) + 5.0
    psd, _ = psd_array_multitaper(
        x,
        sfreq,
        bandwidth=3.0,
        low_bias=False,
        remove_dc=False,
        normalization="full",
        verbose=False,
    )
    # half bandwidth in units of the frequency resolution: 3 * 200 / (2 * 100) = 3
    assert_allclose(psd, _multitaper_reference(x, sfreq, half_nbw=3.0, low_bias=False))
    with pytest.raises(ValueError, match="half-bandwidth"):
        psd_array_multitaper(x, sfreq, bandwidth=0.1, verbose=False)


def test_psd_array_multitaper__integrates_to_signal_variance():
    sfreq = 200.0
    x = np.random.default_rng(5).normal(scale=3.0, size=20_000)
    for adaptive in (False, True):
        psd, freqs = psd_array_multitaper(
            x, sfreq, adaptive=adaptive, normalization="full", verbose=False
        )
        assert_allclose(psd.sum() * (freqs[1] - freqs[0]), x.var(), rtol=0.01)


def test_psd_array_multitaper__sinusoid_peak_and_frequency_limits():
    sfreq = 128.0
    t = np.arange(512) / sfreq
    x = np.sin(2 * np.pi * 20 * t)
    psd, freqs = psd_array_multitaper(x, sfreq, fmin=10, fmax=30, verbose=False)
    assert freqs[0] == 10 and freqs[-1] == 30 and psd.shape == freqs.shape
    # default full bandwidth is 8 * sfreq / n_times = 2 Hz
    assert abs(freqs[np.argmax(psd)] - 20) <= 1
    assert psd[np.abs(freqs - 20) > 1.5].max() < 1e-3 * psd.max()


def test_psd_array_multitaper__complex_output_recombines_to_power():
    x = np.random.default_rng(6).normal(size=(2, 128))
    coefs, freqs, weights = psd_array_multitaper(x, 64.0, output="complex", verbose=False)
    power, _ = psd_array_multitaper(x, 64.0, verbose=False)
    assert coefs.shape == (2, weights.size, freqs.size)
    recombined = 2 * (np.abs(weights * coefs) ** 2).sum(-2) / (weights**2).sum(-2)
    assert_allclose(recombined, power)


def test_psd_array_multitaper__leading_dimensions_and_input_preserved():
    x = np.random.default_rng(7).normal(size=(2, 3, 100)) + 1.0
    original = x.copy()
    psd, freqs = psd_array_multitaper(x, 50.0, verbose=False)
    assert psd.shape == (2, 3, freqs.size)
    assert_allclose(psd[1, 2], psd_array_multitaper(x[1, 2], 50.0, verbose=False)[0])
    assert_array_equal(x, original)


# --------------------------------------------------------------------------------------
# cholesky_update
# --------------------------------------------------------------------------------------


def _spd(n, seed):
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def test_cholesky_update__two_by_two_by_hand():
    # I + [1,1][1,1]^T = [[2,1],[1,2]]
    out = cholesky_update(jnp.eye(2), jnp.ones(2))
    expected = [[math.sqrt(2), 0], [1 / math.sqrt(2), math.sqrt(1.5)]]
    assert_allclose(out, expected, atol=1e-6)


@pytest.mark.parametrize("coef", [1.0, 0.3, -0.2])
@pytest.mark.parametrize("n", [1, 3, 5])
def test_cholesky_update__reconstructs_updated_matrix(n, coef):
    # The recursion needs b <- b + coef * w_j^2 / D_j. The installed code computes
    # b = gamma / D_new, which leaves b at 1, so columns after the first are wrong.
    cov = _spd(n, seed=n)
    v = np.random.default_rng(100 + n).normal(size=n)
    out = cholesky_update(jnp.asarray(np.linalg.cholesky(cov)), jnp.asarray(v), coef)
    assert_allclose(out, np.linalg.cholesky(cov + coef * np.outer(v, v)), atol=2e-5)


def test_cholesky_update__zero_coefficient_and_zero_vector_are_identity():
    chol = jnp.asarray(np.linalg.cholesky(_spd(4, seed=8)))
    v = jnp.arange(1.0, 5.0)
    assert_allclose(cholesky_update(chol, v, 0.0), chol, atol=1e-5)
    assert_allclose(cholesky_update(chol, jnp.zeros(4)), chol, atol=1e-5)


def test_cholesky_update__result_is_lower_triangular_with_positive_diagonal():
    chol = jnp.asarray(np.linalg.cholesky(_spd(4, seed=9)))
    out = np.asarray(cholesky_update(chol, jnp.array([1.0, -2.0, 0.5, 3.0])))
    assert_array_equal(np.triu(out, 1), 0)
    assert (np.diag(out) > 0).all()


def test_cholesky_update__batch_dimensions_broadcast():
    chol = jnp.asarray(np.linalg.cholesky(_spd(3, seed=10)))
    vs = jnp.asarray(np.random.default_rng(11).normal(size=(2, 4, 3)))
    out = cholesky_update(chol, vs, 0.5)
    assert out.shape == (2, 4, 3, 3)
    assert_allclose(out[1, 2], cholesky_update(chol, vs[1, 2], 0.5), atol=1e-6)


# --------------------------------------------------------------------------------------
# owa_cvrg_scenarios
# --------------------------------------------------------------------------------------
# The OWA weights, applied to the ascending-sorted returns, give CVaR(losses) + CVaR(gains).


def _cvar(losses, probs, alpha):
    """Mean of the worst `alpha` probability mass of `losses`."""
    order = np.argsort(losses)[::-1]
    left, total = alpha, 0.0
    for loss, p in zip(losses[order], probs[order]):
        take = min(left, p)
        total += take * loss
        left -= take
    return total / alpha


def _owa_value(weights, x):
    return float(np.sort(x) @ np.ravel(weights))


def test_owa_cvrg_scenarios__three_scenarios_by_hand():
    # Worst 40%: all at -1, CVaR = 1. Best 40%: 0.2 at 2 and 0.2 at 0, mean 1. Range = 2.
    x, p = np.array([-1.0, 0.0, 2.0]), np.array([0.5, 0.3, 0.2])
    w = rp.owa_cvrg_scenarios(x, p, alpha=0.4)
    assert w.shape == (3, 1)
    assert_allclose(w.ravel(), [-1.0, 0.5, 0.5], atol=1e-12)
    assert_allclose(_owa_value(w, x), 2.0)


@pytest.mark.parametrize("alpha, beta", [(0.3, None), (0.3, 0.15), (0.1, 0.4)])
def test_owa_cvrg_scenarios__reproduces_cvar_range(alpha, beta):
    # The gain side needs the probabilities of the best scenarios. The installed code
    # reuses those of the worst ones, so unequal probabilities give a wrong range.
    rng = np.random.default_rng(12)
    x, p = rng.normal(size=12), rng.dirichlet(np.ones(12))
    w = rp.owa_cvrg_scenarios(x, p, alpha=alpha, beta=beta)
    expected = _cvar(-x, p, alpha) + _cvar(x, p, alpha if beta is None else beta)
    assert_allclose(_owa_value(w, x), expected)


@pytest.mark.parametrize("beta", [None, 0.25])
def test_owa_cvrg_scenarios__equal_probabilities_match_owa_cvrg(beta):
    x = np.random.default_rng(13).normal(size=20)
    expected = rp.owa_cvrg(20, alpha=0.12, beta=beta)
    assert_allclose(rp.owa_cvrg_scenarios(x, None, 0.12, beta), expected, atol=1e-12)
    p = np.full(20, 1 / 20)
    assert_allclose(rp.owa_cvrg_scenarios(x, p, 0.12, beta), expected, atol=1e-12)
    assert_allclose(_owa_value(expected, x), _cvar(-x, p, 0.12) + _cvar(x, p, beta or 0.12))


def test_owa_cvrg_scenarios__weights_sum_to_zero_and_ignore_scenario_order():
    rng = np.random.default_rng(14)
    x, p = rng.normal(size=9), rng.dirichlet(np.ones(9))
    w = rp.owa_cvrg_scenarios(x, p, alpha=0.2, beta=0.35)
    assert_allclose(w.sum(), 0, atol=1e-12)
    perm = rng.permutation(9)
    assert_allclose(rp.owa_cvrg_scenarios(x[perm], p[perm], 0.2, 0.35), w)
    column = rp.owa_cvrg_scenarios(x[:, None], p[:, None], 0.2, 0.35)
    assert_allclose(column, w)


def test_owa_cvrg_scenarios__rejects_invalid_input():
    x, p = np.array([0.1, -0.2, 0.3]), np.array([0.2, 0.3, 0.5])
    with pytest.raises(ValueError, match="NaN"):
        rp.owa_cvrg_scenarios(np.array([0.1, np.nan, 0.3]), p)
    with pytest.raises(ValueError, match="sum one"):
        rp.owa_cvrg_scenarios(x, p / 2)
    with pytest.raises(ValueError, match="Tx1"):
        rp.owa_cvrg_scenarios(np.ones((3, 2)), p)


# --------------------------------------------------------------------------------------
# degree_days_below_approximation
# --------------------------------------------------------------------------------------


def _tas(values, units="degC", start="2001-01-01"):
    values = np.asarray(values, dtype=float)
    if units == "K":
        values = values + 273.15
    time = pd.date_range(start, periods=values.size, freq="D")
    return xr.DataArray(values, dims="time", coords={"time": time}, attrs={"units": units})


# Days below, around (two ways) and above a 17 degC threshold.
DD_MAX, DD_MIN, DD_MEAN = [10, 20, 24, 30], [0, 8, 12, 20], [5, 12, 18, 25]
# 17-5 ; (17-8)/2 - (20-17)/4 ; (17-12)/4 ; 0
DD_DAILY = [12.0, 3.75, 1.25, 0.0]


@pytest.mark.parametrize("day", range(4))
def test_degree_days_below_approximation__each_threshold_position(day):
    # three identical days, the fewest from which xclim can infer a daily frequency
    tx, tn, tm = (_tas([v[day]] * 3) for v in (DD_MAX, DD_MIN, DD_MEAN))
    out = degree_days_below_approximation(tx, tn, tm, thresh="17 degC", freq="YS")
    assert_allclose(out, [3 * DD_DAILY[day]])


def test_degree_days_below_approximation__sums_over_each_period():
    start = "2001-01-30"  # two days in January, two in February
    tx, tn, tm = (_tas(v, start=start) for v in (DD_MAX, DD_MIN, DD_MEAN))
    monthly = degree_days_below_approximation(tx, tn, tm, "17 degC", "MS")
    assert_allclose(monthly, [sum(DD_DAILY[:2]), sum(DD_DAILY[2:])])
    yearly = degree_days_below_approximation(tx, tn, tm, "17 degC", "YS")
    assert_allclose(yearly, [sum(DD_DAILY)])


@pytest.mark.parametrize("data_units", ["degC", "K"])
@pytest.mark.parametrize("thresh", ["17 degC", "290.15 K"])
def test_degree_days_below_approximation__consistent_units(data_units, thresh):
    tx, tn, tm = (_tas(v, data_units) for v in (DD_MAX, DD_MIN, DD_MEAN))
    out = degree_days_below_approximation(tx, tn, tm, thresh, "YS")
    assert_allclose(out, [sum(DD_DAILY)], rtol=1e-6)


@pytest.mark.parametrize("kelvin", ["tasmax", "tasmin", "tas"])
def test_degree_days_below_approximation__inputs_with_mixed_units(kelvin):
    # All inputs are unit-aware, so one series in K must not change the result. The
    # installed code converts the threshold to the units of tasmax but compares it with
    # data in the units of tas.
    data = {"tasmax": DD_MAX, "tasmin": DD_MIN, "tas": DD_MEAN}
    arrays = {k: _tas(v, "K" if k == kelvin else "degC") for k, v in data.items()}
    out = degree_days_below_approximation(**arrays, thresh="17 degC", freq="YS")
    assert_allclose(out, [sum(DD_DAILY)], rtol=1e-6)


def test_degree_days_below_approximation__continuous_for_symmetric_days():
    # With tas midway between tasmin and tasmax the branches meet at tas and tasmax.
    tx, tn, tm = _tas([20.0] * 3), _tas([10.0] * 3), _tas([15.0] * 3)
    eps = 1e-6
    for thresh in (10.0, 15.0, 20.0):
        lo, hi = (
            float(degree_days_below_approximation(tx, tn, tm, f"{thresh + d} degC", "YS")[0])
            for d in (-eps, eps)
        )
        assert abs(hi - lo) < 1e-4
