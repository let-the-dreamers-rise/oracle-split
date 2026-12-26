"""Unit tests for 13 functions of installed scientific Python packages.

Expected values come from the definition of each quantity (hand-computed numbers,
a brute-force sum, or an independent formula), never from the function under test.
A failing test therefore means that the function departs from its definition.
"""

import math

import numpy as np
import pandas as pd
import pytest
import scipy.stats as st
import xarray as xr

import riskfolio as rp
import scikit_posthocs as sp
import scoringrules as sr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from skbio.diversity.alpha import chao1, chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation

# --------------------------------------------------------------------------- #
# scoringrules.weighted_interval_score
# --------------------------------------------------------------------------- #

WIS_ALPHA = np.array([0.2, 0.5])
WIS_LOWER = np.array([0.5, 1.0])
WIS_UPPER = np.array([3.0, 1.8])


def test_weighted_interval_score__interval_terms_match_hand_computation():
    # obs = 2 lies in [0.5, 3.0] and 0.2 above [1.0, 1.8]
    is_1 = 2.5
    is_2 = 0.8 + (2 / 0.5) * 0.2
    expected = (0.1 * is_1 + 0.25 * is_2) / 2.5
    res = sr.weighted_interval_score(
        2.0, 1.5, WIS_LOWER, WIS_UPPER, WIS_ALPHA, w_median=0.0
    )
    assert float(res) == pytest.approx(expected)


@pytest.mark.parametrize("numba", [False, True])
def test_weighted_interval_score__median_term_is_absolute_error(numba):
    # zero interval weights leave only w0 * |y - m| / (K + 0.5)
    obs = np.array([2.0, 1.0, 1.5])
    median = np.array([1.5, 1.5, 1.5])
    lower = np.tile(WIS_LOWER, (3, 1))
    upper = np.tile(WIS_UPPER, (3, 1))
    with sr.config_context(numba=numba):
        res = sr.weighted_interval_score(
            obs, median, lower, upper, WIS_ALPHA, w_median=0.5, w_alpha=np.zeros(2)
        )
    np.testing.assert_allclose(res, 0.5 * np.abs(obs - median) / 2.5, atol=1e-12)


def test_weighted_interval_score__default_weights_equal_mean_pinball_loss():
    # Bracher et al.: with w_k = alpha_k / 2 and w_0 = 1/2 the WIS is the average
    # over the 2K + 1 quantile levels of twice the pinball loss.
    alpha = np.array([0.02, 0.1, 0.4, 0.8])
    dist = st.norm(1.0, 2.0)
    obs = np.array([-4.0, 0.3, 1.0, 2.5, 9.0])
    levels = np.concatenate([alpha / 2, [0.5], 1 - alpha / 2])
    q = dist.ppf(levels)
    y = obs[:, None]
    expected = np.mean(2 * ((y <= q) - levels) * (q - y), axis=1)
    lower = np.tile(dist.ppf(alpha / 2), (obs.size, 1))
    upper = np.tile(dist.ppf(1 - alpha / 2), (obs.size, 1))
    res = sr.weighted_interval_score(obs, np.full(obs.size, 1.0), lower, upper, alpha)
    np.testing.assert_allclose(res, expected, rtol=1e-10)


def test_weighted_interval_score__custom_interval_weights_are_used():
    res = sr.weighted_interval_score(
        2.0,
        1.5,
        WIS_LOWER,
        WIS_UPPER,
        WIS_ALPHA,
        w_median=0.0,
        w_alpha=np.array([1.0, 0.0]),
    )
    assert float(res) == pytest.approx(2.5 / 2.5)


def test_weighted_interval_score__output_has_shape_of_obs():
    obs = np.zeros((4, 3))
    res = sr.weighted_interval_score(
        obs, obs, np.full((4, 3, 2), -1.0), np.full((4, 3, 2), 1.0), WIS_ALPHA
    )
    assert res.shape == (4, 3)
    np.testing.assert_allclose(res, (0.1 * 2 + 0.25 * 2) / 2.5)


# --------------------------------------------------------------------------- #
# scoringrules.error_spread_score
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("numba", [False, True])
def test_error_spread_score__skewed_ensemble_matches_definition(numba):
    # Christensen et al. (2015): (s^2 - e^2 - e s g)^2 with e = mean - obs and the
    # sample skewness g = M / ((M - 1)(M - 2)) * sum(((x - m) / s)^3)
    fct = np.random.default_rng(0).gamma(2.0, 1.0, size=(4, 9))
    obs = np.array([0.5, 1.0, 2.0, 5.0])
    s = fct.std(axis=-1, ddof=1)
    g = st.skew(fct, axis=-1, bias=False)
    e = fct.mean(axis=-1) - obs
    with sr.config_context(numba=numba):
        res = sr.error_spread_score(obs, fct)
    np.testing.assert_allclose(res, (s**2 - e**2 - e * s * g) ** 2, rtol=1e-10)


def test_error_spread_score__symmetric_ensemble_has_no_skewness_term():
    fct = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])  # mean 0, variance 2.5
    assert float(sr.error_spread_score(1.0, fct)) == pytest.approx((2.5 - 1.0) ** 2)
    assert float(sr.error_spread_score(3.0, fct)) == pytest.approx((2.5 - 9.0) ** 2)


def test_error_spread_score__zero_when_error_equals_spread():
    fct = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert float(sr.error_spread_score(math.sqrt(2.5), fct)) == pytest.approx(
        0.0, abs=1e-20
    )


def test_error_spread_score__invariances():
    fct = np.random.default_rng(1).gamma(2.0, 1.0, size=(3, 7))
    obs = np.array([1.0, 2.0, 4.0])
    base = sr.error_spread_score(obs, fct)
    # shifting and mirroring change nothing; scaling by c multiplies by c^4
    np.testing.assert_allclose(sr.error_spread_score(obs + 10, fct + 10), base)
    np.testing.assert_allclose(sr.error_spread_score(-obs, -fct), base)
    np.testing.assert_allclose(sr.error_spread_score(3 * obs, 3 * fct), 81 * base)


def test_error_spread_score__ensemble_axis():
    fct = np.random.default_rng(2).normal(size=(3, 7))
    obs = np.array([0.0, 0.5, 1.0])
    res = sr.error_spread_score(obs, fct.T, m_axis=0)
    assert res.shape == (3,)
    np.testing.assert_allclose(res, sr.error_spread_score(obs, fct))


# --------------------------------------------------------------------------- #
# scoringrules.crps_hypergeometric
# --------------------------------------------------------------------------- #


def crps_integer_distribution(cdf, obs):
    """Integral of (F(x) - 1{x >= obs})^2 for an integer-valued distribution."""
    x = np.arange(-60, 120)
    return np.sum((cdf(x) - (x >= obs)) ** 2)


def hypergeometric_crps(obs, m, n, k):
    return crps_integer_distribution(st.hypergeom(m + n, m, k).cdf, obs)


def test_crps_hypergeometric__documented_example():
    res = sr.crps_hypergeometric(5, 7, 13, 12)
    assert float(res) == pytest.approx(0.44697415547610597)
    assert float(res) == pytest.approx(hypergeometric_crps(5, 7, 13, 12))


@pytest.mark.parametrize(
    "obs, m, n, k", [(0, 4, 9, 3), (2, 5, 5, 5), (-2, 4, 6, 5), (8, 4, 6, 5), (3, 6, 8, 11)]
)
def test_crps_hypergeometric__matches_integrated_squared_cdf_difference(obs, m, n, k):
    res = sr.crps_hypergeometric(obs, m, n, k)
    assert float(res) == pytest.approx(hypergeometric_crps(obs, m, n, k))


@pytest.mark.parametrize("obs, m, n, k", [(2, 8, 3, 5), (5, 8, 3, 7)])
def test_crps_hypergeometric__more_successes_than_failures(obs, m, n, k):
    # the support reaches min(m, k), which is above n here
    res = sr.crps_hypergeometric(obs, m, n, k)
    assert float(res) == pytest.approx(hypergeometric_crps(obs, m, n, k))


def test_crps_hypergeometric__degenerate_distribution_gives_absolute_error():
    # drawing the whole population always yields m successes, drawing none yields 0
    assert float(sr.crps_hypergeometric(1, 3, 5, 8)) == pytest.approx(2.0)
    assert float(sr.crps_hypergeometric(3, 3, 5, 8)) == pytest.approx(0.0, abs=1e-12)
    assert float(sr.crps_hypergeometric(4, 3, 5, 0)) == pytest.approx(4.0)


def test_crps_hypergeometric__array_arguments():
    obs = np.array([0, 2, 4])
    res = sr.crps_hypergeometric(obs, 4, 9, 6)
    np.testing.assert_allclose(res, [hypergeometric_crps(o, 4, 9, 6) for o in obs])
    n = np.array([5, 7, 9])
    res = sr.crps_hypergeometric(obs, 4, n, 6)
    np.testing.assert_allclose(
        res, [hypergeometric_crps(o, 4, n_, 6) for o, n_ in zip(obs, n)]
    )


# --------------------------------------------------------------------------- #
# skbio.diversity.alpha.chao1_ci
# --------------------------------------------------------------------------- #

CHAO_COUNTS = [1] * 6 + [2] * 3 + [5, 7]  # 11 taxa, 6 singletons, 3 doubletons


def log_normal_ci(observed, chao, var, z=1.96):
    """EstimateS equation 13."""
    t = chao - observed
    k = math.exp(z * math.sqrt(math.log(1 + var / t**2)))
    return observed + t / k, observed + t * k


def test_chao1_ci__bias_corrected():
    f1, f2 = 6, 3
    chao = 11 + f1 * (f1 - 1) / (2 * (f2 + 1))
    var = (
        f1 * (f1 - 1) / (2 * (f2 + 1))
        + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
        + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4)
    )
    np.testing.assert_allclose(chao1_ci(CHAO_COUNTS), log_normal_ci(11, chao, var))


def test_chao1_ci__uncorrected():
    # Chao (1987), EstimateS equation 5: f2 * (r^2 / 2 + r^3 + r^4 / 4), r = f1 / f2
    f1, f2 = 6, 3
    r = f1 / f2
    chao = 11 + f1**2 / (2 * f2)
    var = f2 * (r**2 / 2 + r**3 + r**4 / 4)
    np.testing.assert_allclose(
        chao1_ci(CHAO_COUNTS, bias_corrected=False), log_normal_ci(11, chao, var)
    )


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__singletons_without_doubletons(bias_corrected):
    # EstimateS equation 7, whatever the value of bias_corrected
    s = 3
    chao = 4 + s * (s - 1) / 2
    var = s * (s - 1) / 2 + s * (2 * s - 1) ** 2 / 4 - s**4 / (4 * chao)
    np.testing.assert_allclose(
        chao1_ci([1, 1, 1, 5], bias_corrected=bias_corrected),
        log_normal_ci(4, chao, var),
    )


def test_chao1_ci__no_singletons():
    # EstimateS equation 14: 3 taxa, 12 individuals; the lower bound is cut at 3
    p = math.exp(-12 / 3)
    upper = 3 / (1 - p) + 1.96 * math.sqrt(3 * p / (1 - p))
    np.testing.assert_allclose(chao1_ci([3, 4, 5]), (3, upper))


def test_chao1_ci__single_singleton_collapses_to_observed():
    # chao1 equals the observed richness, so there is no width
    assert tuple(chao1_ci([1, 4, 6])) == (3, 3)


def test_chao1_ci__brackets_estimate_and_widens_with_zscore():
    lo95, hi95 = chao1_ci(CHAO_COUNTS)
    lo99, hi99 = chao1_ci(CHAO_COUNTS, zscore=2.576)
    assert 11 <= lo99 < lo95 < chao1(CHAO_COUNTS) < hi95 < hi99


def test_chao1_ci__zero_counts_are_ignored():
    np.testing.assert_allclose(chao1_ci(CHAO_COUNTS + [0, 0, 0]), chao1_ci(CHAO_COUNTS))


# --------------------------------------------------------------------------- #
# chemicals.utils.mixing_power
# --------------------------------------------------------------------------- #

# every exponent with its own branch, and three that use the general formula
MIXING_EXPONENTS = [
    sign * r
    for r in [
        1.0, 2.0, 3.0, 4.0, 1 / 3, 2 / 3, 4 / 3, 5 / 3, 1 / 6, 5 / 6,
        0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.5, 0.3, 2.5, 7.0,
    ]
    for sign in (1, -1)
]  # fmt: skip


@pytest.mark.parametrize("r", MIXING_EXPONENTS)
def test_mixing_power__matches_power_law_definition(r):
    fracs, props = [0.2, 0.5, 0.3], [0.7, 2.0, 5.0]
    expected = sum(z * p**r for z, p in zip(fracs, props)) ** (1 / r)
    assert mixing_power(fracs, props, r) == pytest.approx(expected, rel=1e-12)


def test_mixing_power__documented_example():
    res = mixing_power([0.258, 0.742], [0.1692, 0.1528], -2)
    assert res == pytest.approx(0.15657104706719646)


def test_mixing_power__hand_computed_means():
    assert mixing_power([0.5, 0.5], [2.0, 6.0], 1) == pytest.approx(4.0)
    assert mixing_power([0.5, 0.5], [2.0, 6.0], -1) == pytest.approx(3.0)
    assert mixing_power([0.5, 0.5], [1.0, 7.0], 2) == pytest.approx(5.0)


@pytest.mark.parametrize("r", [-3, -0.5, 1 / 3, 2, 2.2])
def test_mixing_power__pure_component_and_equal_properties(r):
    assert mixing_power([1.0], [3.7], r) == pytest.approx(3.7)
    assert mixing_power([0.1, 0.9], [3.7, 3.7], r) == pytest.approx(3.7)
    assert mixing_power([0.0, 1.0], [9.0, 3.7], r) == pytest.approx(3.7)


def test_mixing_power__increases_with_exponent():
    values = [mixing_power([0.4, 0.6], [1.0, 3.0], r) for r in (-4, -1, 0.5, 1, 2, 4)]
    assert values == sorted(values)
    assert 1.0 < values[0] and values[-1] < 3.0


# --------------------------------------------------------------------------- #
# scikit_posthocs.test_osrt (called through the module: pytest would collect it)
# --------------------------------------------------------------------------- #

OSRT_GROUPS = [[1.0, 2.0, 3.0], [2.0, 3.0, 4.6], [4.0, 5.0, 7.0, 6.0]]


def osrt_expected(groups):
    """Hayter's statistic: the largest standardised rise from an earlier group."""
    k = len(groups)
    df = sum(len(g) for g in groups) - k
    s2 = sum(np.sum((np.array(g) - np.mean(g)) ** 2) for g in groups) / df
    stat = max(
        (np.mean(groups[j]) - np.mean(groups[i]))
        / math.sqrt(s2 / 2 * (1 / len(groups[i]) + 1 / len(groups[j])))
        for i in range(k)
        for j in range(i + 1, k)
    )
    return st.studentized_range.sf(stat, k, df), stat, df


def test_osrt__increasing_means():
    pval, stat, df = sp.test_osrt(OSRT_GROUPS)
    e_pval, e_stat, e_df = osrt_expected(OSRT_GROUPS)
    assert df == e_df == 7
    assert stat == pytest.approx(e_stat)
    assert pval == pytest.approx(e_pval, rel=1e-6)
    assert pval < 0.05


def test_osrt__decreasing_means_do_not_support_increasing_order():
    # One-sided test: a strong fall is no evidence for mu_1 <= ... <= mu_k.
    # The largest rise here is negative, so the p value has to be large.
    falling = [[21.0, 20.0, 22.0], [11.0, 10.0, 12.0], [1.0, 0.0, 2.0]]
    pval, _, _ = sp.test_osrt(falling)
    assert pval > 0.5


def test_osrt__two_groups_statistic_is_scaled_t():
    a, b = [1.0, 2.0, 4.0, 3.5], [3.0, 5.0, 6.0]
    _, stat, df = sp.test_osrt([a, b])
    assert df == 5
    assert stat == pytest.approx(math.sqrt(2) * st.ttest_ind(b, a).statistic)


def test_osrt__equal_means():
    pval, stat, df = sp.test_osrt([[1.0, 2.0, 3.0], [0.0, 2.0, 4.0], [2.0, 1.0, 3.0]])
    assert stat == pytest.approx(0.0)
    assert pval == pytest.approx(1.0)
    assert df == 6


def test_osrt__dataframe_groups_keep_order_of_appearance():
    # labels whose alphabetical order differs from the order of the doses
    frame = pd.DataFrame(
        [(label, v) for label, g in zip(["low", "mid", "high"], OSRT_GROUPS) for v in g],
        columns=["dose", "y"],
    )
    res = sp.test_osrt(frame, val_col="y", group_col="dose")
    np.testing.assert_allclose(res, osrt_expected(OSRT_GROUPS), rtol=1e-6)


def test_osrt__sort_orders_shuffled_groups():
    frame = pd.DataFrame(
        [(label, v) for label, g in zip("abc", OSRT_GROUPS) for v in g],
        columns=["dose", "y"],
    ).sample(frac=1, random_state=3)
    res = sp.test_osrt(frame, val_col="y", group_col="dose", sort=True)
    np.testing.assert_allclose(res, osrt_expected(OSRT_GROUPS), rtol=1e-6)


def test_osrt__shift_and_scale_invariant():
    moved = [[5 + 3 * v for v in g] for g in OSRT_GROUPS]
    np.testing.assert_allclose(sp.test_osrt(moved), sp.test_osrt(OSRT_GROUPS), rtol=1e-6)


# --------------------------------------------------------------------------- #
# scipy.stats.invwishart.entropy
# --------------------------------------------------------------------------- #

INVWISHART_CASES = [
    (5, np.array([[2.0]])),
    (7, np.array([[2.3, 0.3], [0.3, 1.1]])),
    (9.5, np.array([[2.0, 0.3, 0.1], [0.3, 1.5, -0.4], [0.1, -0.4, 3.0]])),
]


@pytest.mark.parametrize("df, scale", INVWISHART_CASES, ids=["dim1", "dim2", "dim3"])
def test_invwishart_entropy__equals_minus_expected_logpdf(df, scale):
    dim = scale.shape[0]
    x = st.invwishart.rvs(df, scale, size=40000, random_state=12).reshape(-1, dim, dim)
    sample = -st.invwishart.logpdf(np.moveaxis(x, 0, -1), df, scale)
    stderr = sample.std() / math.sqrt(sample.size)
    assert abs(st.invwishart.entropy(df, scale) - sample.mean()) < 5 * stderr


def test_invwishart_entropy__one_dimension_is_inverse_gamma():
    for df, scale in [(3, 0.5), (5, 2.0), (12.5, 7.0)]:
        expected = st.invgamma(df / 2, scale=scale / 2).entropy()
        assert st.invwishart.entropy(df, scale) == pytest.approx(float(expected))


def test_invwishart_entropy__scaling_adds_log_jacobian():
    # X -> c X acts on p (p + 1) / 2 free entries
    df, scale = INVWISHART_CASES[2]
    diff = st.invwishart.entropy(df, 4 * scale) - st.invwishart.entropy(df, scale)
    assert diff == pytest.approx(6 * math.log(4))


def test_invwishart_entropy__depends_on_scale_only_through_determinant():
    a = st.invwishart.entropy(6, np.diag([1.0, 4.0]))
    b = st.invwishart.entropy(6, np.array([[2.5, 1.5], [1.5, 2.5]]))  # det 4 too
    assert a == pytest.approx(b)


def test_invwishart_entropy__frozen_and_invalid_arguments():
    df, scale = INVWISHART_CASES[1]
    assert st.invwishart(df, scale).entropy() == pytest.approx(
        st.invwishart.entropy(df, scale)
    )
    with pytest.raises(ValueError):
        st.invwishart.entropy(1, np.eye(3))  # df must be at least the dimension
    with pytest.raises(np.linalg.LinAlgError):
        st.invwishart.entropy(5, np.array([[1.0, 2.0], [2.0, 1.0]]))


# --------------------------------------------------------------------------- #
# scipy.stats.yulesimon.cdf
# --------------------------------------------------------------------------- #


def test_yulesimon_cdf__closed_forms():
    k = np.array([1, 2, 3, 10, 1000])
    # alpha = 1: pmf 1 / (k (k + 1)); alpha = 2: pmf 4 / (k (k + 1) (k + 2))
    np.testing.assert_allclose(st.yulesimon.cdf(k, 1), k / (k + 1))
    np.testing.assert_allclose(st.yulesimon.cdf(k, 2), 1 - 2 / ((k + 1) * (k + 2)))


@pytest.mark.parametrize("alpha", [0.4, 1.7, 11.0])
def test_yulesimon_cdf__is_cumulative_sum_of_pmf(alpha):
    k = np.arange(1, 60)
    pmf = [
        alpha * math.exp(math.lgamma(i) + math.lgamma(alpha + 1) - math.lgamma(i + alpha + 1))
        for i in k
    ]
    np.testing.assert_allclose(st.yulesimon.cdf(k, alpha), np.cumsum(pmf), rtol=1e-10)


def test_yulesimon_cdf__is_a_step_function():
    # P(X <= x) does not change between integers
    x = np.array([1.0, 1.5, 1.99, 2.0, 2.5, 7.3])
    np.testing.assert_allclose(
        st.yulesimon.cdf(x, 2.0), st.yulesimon.cdf(np.floor(x), 2.0)
    )


def test_yulesimon_cdf__limits_and_support():
    np.testing.assert_array_equal(st.yulesimon.cdf([-3, 0], 2.5), [0, 0])
    assert st.yulesimon.cdf(np.inf, 2.5) == 1
    assert st.yulesimon.cdf(10**7, 2.5) == pytest.approx(1)


def test_yulesimon_cdf__loc_shifts_and_invalid_alpha_is_nan():
    np.testing.assert_allclose(
        st.yulesimon.cdf([4, 5, 9], 2.5, loc=3), st.yulesimon.cdf([1, 2, 6], 2.5)
    )
    assert np.isnan(st.yulesimon.cdf(2, -1.0))
    assert np.isnan(st.yulesimon.cdf(2, 0.0))


def test_yulesimon_cdf__complements_sf_and_inverts_ppf():
    k = np.arange(1, 15)
    np.testing.assert_allclose(st.yulesimon.cdf(k, 1.3) + st.yulesimon.sf(k, 1.3), 1)
    np.testing.assert_array_equal(st.yulesimon.ppf(st.yulesimon.cdf(k, 1.3), 1.3), k)


# --------------------------------------------------------------------------- #
# sktime MeanSquaredLogError
# --------------------------------------------------------------------------- #

MSLE_TRUE = np.array([[1.0, 10.0], [2.0, 0.0], [3.0, 5.0]])
MSLE_PRED = np.array([[1.5, 8.0], [2.0, 1.0], [5.0, 5.5]])
MSLE_TERMS = (np.log(1 + MSLE_TRUE) - np.log(1 + MSLE_PRED)) ** 2


def test_mean_squared_log_error__documented_example():
    res = MeanSquaredLogError()(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0]))
    assert float(res) == pytest.approx(math.log(5 / 4) ** 2 / 3)


def test_mean_squared_log_error__square_root_gives_rmsle():
    y, p = MSLE_TRUE[:, 0], MSLE_PRED[:, 0]
    res = MeanSquaredLogError(square_root=True)(y, p)
    assert float(res) == pytest.approx(math.sqrt(MSLE_TERMS[:, 0].mean()))


def test_mean_squared_log_error__multioutput():
    per_column = MSLE_TERMS.mean(axis=0)
    raw = MeanSquaredLogError(multioutput="raw_values")(MSLE_TRUE, MSLE_PRED)
    np.testing.assert_allclose(np.asarray(raw).ravel(), per_column)
    uniform = MeanSquaredLogError()(MSLE_TRUE, MSLE_PRED)
    assert float(uniform) == pytest.approx(per_column.mean())
    weighted = MeanSquaredLogError(multioutput=[0.3, 0.7])(MSLE_TRUE, MSLE_PRED)
    assert float(weighted) == pytest.approx(0.3 * per_column[0] + 0.7 * per_column[1])


def test_mean_squared_log_error__by_index():
    index = pd.period_range("2020-01", periods=3, freq="M")
    y, p = (pd.Series(a[:, 0], index=index) for a in (MSLE_TRUE, MSLE_PRED))
    for res in (
        MeanSquaredLogError(by_index=True)(y, p),
        MeanSquaredLogError().evaluate_by_index(y, p),
    ):
        assert list(res.index) == list(index)
        np.testing.assert_allclose(np.asarray(res).ravel(), MSLE_TERMS[:, 0])


def test_mean_squared_log_error__hierarchical_levels():
    index = pd.MultiIndex.from_product([["a", "b"], range(3)], names=["id", "t"])
    y = pd.DataFrame({"y": MSLE_TRUE.T.ravel()}, index=index)
    p = pd.DataFrame({"y": MSLE_PRED.T.ravel()}, index=index)
    per_level = MSLE_TERMS.mean(axis=0)
    raw = MeanSquaredLogError(multilevel="raw_values")(y, p)
    np.testing.assert_allclose(np.asarray(raw).ravel(), per_level)
    assert float(MeanSquaredLogError()(y, p)) == pytest.approx(per_level.mean())


def test_mean_squared_log_error__perfect_forecast_and_symmetry():
    y, p = MSLE_TRUE[:, 0], MSLE_PRED[:, 0]
    msle = MeanSquaredLogError()
    assert float(msle(y, y)) == 0
    assert float(msle(y, p)) == pytest.approx(float(msle(p, y)))


# --------------------------------------------------------------------------- #
# mne.time_frequency.psd_array_multitaper
# --------------------------------------------------------------------------- #


def multitaper_reference(x, sfreq, half_nbw=4.0):
    """One-sided eigenvalue-weighted multitaper PSD of a 1-D signal, per Hz."""
    n = x.size
    tapers, ratios = st_dpss(n, half_nbw, int(2 * half_nbw))
    keep = ratios > 0.9
    tapers, ratios = tapers[keep], ratios[keep]
    spectra = np.abs(np.fft.fft(tapers * (x - x.mean()), axis=1)) ** 2 / sfreq
    two_sided = ratios @ spectra / ratios.sum()
    one_sided = two_sided[: n // 2 + 1].copy()
    last = -1 if n % 2 == 0 else None  # DC and Nyquist have no mirror image
    one_sided[1:last] *= 2
    return one_sided


def st_dpss(n, half_nbw, k):
    from scipy.signal.windows import dpss

    return dpss(n, half_nbw, k, sym=False, norm=2, return_ratios=True)


@pytest.mark.parametrize("n_times", [200, 201])
def test_psd_array_multitaper__matches_direct_computation(n_times):
    x = np.random.default_rng(0).normal(2.0, 1.5, size=n_times)
    psd, freqs = psd_array_multitaper(x, 100.0, normalization="full", verbose=False)
    np.testing.assert_allclose(freqs, np.arange(n_times // 2 + 1) * 100.0 / n_times)
    np.testing.assert_allclose(psd, multitaper_reference(x, 100.0), rtol=1e-8)


def test_psd_array_multitaper__sine_peak_and_power():
    sfreq, n = 200.0, 2000
    x = 3.0 * np.sin(2 * np.pi * 25.0 * np.arange(n) / sfreq)
    psd, freqs = psd_array_multitaper(
        x, sfreq, bandwidth=1.0, normalization="full", verbose=False
    )
    assert abs(freqs[np.argmax(psd)] - 25.0) <= 0.5
    assert psd.sum() * (freqs[1] - freqs[0]) == pytest.approx(3.0**2 / 2, rel=0.02)
    assert psd[np.abs(freqs - 25.0) > 1.0].max() < 1e-3 * psd.max()


def test_psd_array_multitaper__full_normalization_divides_by_sfreq():
    x = np.random.default_rng(1).normal(size=(2, 128))
    length, _ = psd_array_multitaper(x, 50.0, verbose=False)
    full, _ = psd_array_multitaper(x, 50.0, normalization="full", verbose=False)
    np.testing.assert_allclose(full, length / 50.0)


def test_psd_array_multitaper__frequency_limits_are_inclusive():
    x = np.random.default_rng(2).normal(size=100)
    psd, freqs = psd_array_multitaper(x, 100.0, verbose=False)
    part, part_freqs = psd_array_multitaper(x, 100.0, fmin=10, fmax=20, verbose=False)
    np.testing.assert_allclose(part_freqs, np.arange(10, 21))
    np.testing.assert_allclose(part, psd[10:21])


def test_psd_array_multitaper__remove_dc():
    x = np.random.default_rng(3).normal(size=128)
    base, _ = psd_array_multitaper(x, 64.0, verbose=False)
    shifted, _ = psd_array_multitaper(x + 50, 64.0, verbose=False)
    kept, _ = psd_array_multitaper(x + 50, 64.0, remove_dc=False, verbose=False)
    np.testing.assert_allclose(shifted, base, rtol=1e-6)
    assert kept[0] > 100 * base.max()


def test_psd_array_multitaper__leading_dimensions_and_quadratic_scaling():
    x = np.random.default_rng(4).normal(size=(2, 3, 96))
    psd, freqs = psd_array_multitaper(x, 32.0, verbose=False)
    assert psd.shape == (2, 3, 49) == (2, 3, freqs.size)
    single, _ = psd_array_multitaper(-3 * x[1, 2], 32.0, verbose=False)
    np.testing.assert_allclose(single, 9 * psd[1, 2])


def test_psd_array_multitaper__complex_output_rebuilds_power():
    x = np.random.default_rng(5).normal(size=(2, 128))
    power, _ = psd_array_multitaper(x, 64.0, verbose=False)
    coefs, freqs, weights = psd_array_multitaper(
        x, 64.0, output="complex", verbose=False
    )
    assert np.iscomplexobj(coefs)
    assert coefs.shape == (2, 7, freqs.size)  # 7 of 8 tapers pass low_bias
    rebuilt = 2 * np.sum(np.abs(weights * coefs) ** 2, 1) / np.sum(weights**2, 1)
    np.testing.assert_allclose(rebuilt, power)


def test_psd_array_multitaper__adaptive_white_noise_level():
    # one-sided density of white noise with unit variance is 2 / sfreq
    x = np.random.default_rng(6).normal(size=(20, 512))
    psd, _ = psd_array_multitaper(
        x, 100.0, adaptive=True, normalization="full", verbose=False
    )
    assert psd[:, 1:-1].mean() == pytest.approx(2 / 100.0, rel=0.05)


def test_psd_array_multitaper__invalid_arguments():
    x = np.zeros(100)
    with pytest.raises(ValueError, match="bandwidth"):
        psd_array_multitaper(x, 100.0, bandwidth=0.5, verbose=False)
    with pytest.raises(ValueError, match="normalization"):
        psd_array_multitaper(x, 100.0, normalization="other", verbose=False)


# --------------------------------------------------------------------------- #
# numpyro.distributions.util.cholesky_update
# --------------------------------------------------------------------------- #


def random_cholesky(rng, dim, batch=()):
    a = rng.normal(size=batch + (dim, dim))
    return np.linalg.cholesky(a @ np.swapaxes(a, -1, -2) + dim * np.eye(dim))


@pytest.mark.parametrize("dim", [1, 2, 4])
@pytest.mark.parametrize("coef", [1.0, 0.3, -0.2])
def test_cholesky_update__is_cholesky_of_rank_one_update(dim, coef):
    rng = np.random.default_rng(dim)
    tril, x = random_cholesky(rng, dim), rng.normal(size=dim)
    expected = np.linalg.cholesky(tril @ tril.T + coef * np.outer(x, x))
    res = np.asarray(cholesky_update(tril, x, coef))
    np.testing.assert_allclose(res, expected, rtol=1e-4, atol=1e-5)


def test_cholesky_update__zero_vector_or_zero_coefficient_changes_nothing():
    rng = np.random.default_rng(7)
    tril = random_cholesky(rng, 3)
    np.testing.assert_allclose(cholesky_update(tril, np.zeros(3)), tril, atol=1e-5)
    np.testing.assert_allclose(cholesky_update(tril, np.ones(3), 0.0), tril, atol=1e-5)


def test_cholesky_update__default_coefficient_is_one():
    # only the last coordinate changes: its diagonal entry becomes sqrt(3^2 + 4^2)
    res = cholesky_update(np.diag([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 4.0]))
    np.testing.assert_allclose(res, np.diag([1.0, 2.0, 5.0]), atol=1e-5)


def test_cholesky_update__result_is_lower_triangular_with_positive_diagonal():
    rng = np.random.default_rng(8)
    res = np.asarray(cholesky_update(random_cholesky(rng, 4), rng.normal(size=4)))
    np.testing.assert_allclose(np.triu(res, 1), 0, atol=1e-6)
    assert np.all(np.diag(res) > 0)


def test_cholesky_update__broadcasts_batches():
    rng = np.random.default_rng(9)
    trils, x = random_cholesky(rng, 3, batch=(5,)), rng.normal(size=3)
    res = np.asarray(cholesky_update(trils, x, 0.5))
    assert res.shape == (5, 3, 3)
    for i in range(5):
        np.testing.assert_allclose(res[i], cholesky_update(trils[i], x, 0.5), rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- #
# riskfolio.owa_cvrg_scenarios
# --------------------------------------------------------------------------- #

OWA_X = np.array([0.03, -0.05, 0.01, -0.02, 0.04])
OWA_P = np.array([0.10, 0.30, 0.20, 0.15, 0.25])


def cvar(x, p, alpha):
    """CVaR of the losses -x (Rockafellar-Uryasev; the minimum is at a scenario)."""
    return min(t + np.sum(p * np.maximum(-x - t, 0)) / alpha for t in -x)


def owa_value(weights, x):
    """An OWA risk measure weighs the returns sorted from worst to best."""
    return float(np.asarray(weights).ravel() @ np.sort(x))


@pytest.mark.parametrize("alpha, beta", [(0.3, None), (0.35, 0.1), (0.05, 0.6)])
def test_owa_cvrg_scenarios__unequal_probabilities_give_cvar_range(alpha, beta):
    weights = rp.owa_cvrg_scenarios(OWA_X, OWA_P, alpha=alpha, beta=beta)
    expected = cvar(OWA_X, OWA_P, alpha) + cvar(-OWA_X, OWA_P, beta or alpha)
    assert owa_value(weights, OWA_X) == pytest.approx(expected)


@pytest.mark.parametrize("alpha, beta", [(0.3, None), (0.2, 0.5), (0.05, 0.07)])
def test_owa_cvrg_scenarios__equal_probabilities(alpha, beta):
    x = np.random.default_rng(0).normal(size=11)
    p = np.full(11, 1 / 11)
    weights = rp.owa_cvrg_scenarios(x, p, alpha=alpha, beta=beta)
    assert weights.shape == (11, 1)
    expected = cvar(x, p, alpha) + cvar(-x, p, beta or alpha)
    assert owa_value(weights, x) == pytest.approx(expected)
    np.testing.assert_allclose(weights, rp.owa_cvrg(11, alpha, beta), atol=1e-12)
    np.testing.assert_allclose(
        weights, rp.owa_cvrg_scenarios(x, None, alpha=alpha, beta=beta), atol=1e-12
    )


def test_owa_cvrg_scenarios__hand_computed_weights():
    # tails of 30% over 5 equally likely scenarios: 1 1/2 scenarios on each side
    weights = rp.owa_cvrg_scenarios(OWA_X, np.full(5, 0.2), alpha=0.3)
    np.testing.assert_allclose(
        weights.ravel(), [-2 / 3, -1 / 3, 0, 1 / 3, 2 / 3], atol=1e-12
    )


def test_owa_cvrg_scenarios__weights_sum_to_zero():
    # a range does not react to a constant added to all returns
    weights = rp.owa_cvrg_scenarios(OWA_X, OWA_P, alpha=0.35, beta=0.1)
    assert weights.sum() == pytest.approx(0, abs=1e-12)


def test_owa_cvrg_scenarios__scenario_order_and_orientation_do_not_matter():
    order = np.array([3, 0, 4, 2, 1])
    base = rp.owa_cvrg_scenarios(OWA_X, OWA_P, alpha=0.35, beta=0.1)
    shuffled = rp.owa_cvrg_scenarios(OWA_X[order], OWA_P[order], alpha=0.35, beta=0.1)
    column = rp.owa_cvrg_scenarios(OWA_X[:, None], OWA_P[:, None], alpha=0.35, beta=0.1)
    np.testing.assert_allclose(shuffled, base, atol=1e-12)
    np.testing.assert_allclose(column, base, atol=1e-12)


def test_owa_cvrg_scenarios__invalid_input():
    with pytest.raises(ValueError, match="returns"):
        rp.owa_cvrg_scenarios(np.ones((3, 2)), OWA_P)
    with pytest.raises(ValueError, match="NaN"):
        rp.owa_cvrg_scenarios([0.1, np.nan, 0.2], None)
    with pytest.raises(ValueError, match="probs"):
        rp.owa_cvrg_scenarios(OWA_X, OWA_P / 2)


# --------------------------------------------------------------------------- #
# xclim.compute.degree_days_below_approximation
# --------------------------------------------------------------------------- #

# (tasmax, tasmin, tas) in degC and the degree days below 17 degC of that day
DD_DAYS = [
    (10.0, 0.0, 5.0, 17.0 - 5.0),  # threshold above the maximum
    (20.0, 5.0, 10.0, (17.0 - 5.0) / 2 - (20.0 - 17.0) / 4),  # mean .. maximum
    (20.0, 5.0, 18.0, (17.0 - 5.0) / 4),  # minimum .. mean
    (30.0, 20.0, 25.0, 0.0),  # threshold below the minimum
]


def daily(values, units="degC", start="2001-01-01"):
    values = np.asarray(values, dtype=float)
    if units == "K":
        values = values + 273.15
    time = pd.date_range(start, periods=values.size, freq="D")
    return xr.DataArray(
        values, dims="time", coords={"time": time}, attrs={"units": units}
    )


def test_degree_days_below_approximation__each_threshold_position():
    tx, tn, tg, dd = zip(*DD_DAYS)
    res = degree_days_below_approximation(
        daily(tx), daily(tn), daily(tg), "17 degC", "D"
    )
    np.testing.assert_allclose(res, dd)


def test_degree_days_below_approximation__sums_each_period():
    tx, tn, tg, dd = (np.array(c) for c in zip(*DD_DAYS))
    # two days in January, two in February
    args = [daily(v, start="2001-01-30") for v in (tx, tn, tg)]
    res = degree_days_below_approximation(*args, "17 degC", "MS")
    np.testing.assert_allclose(res, [dd[0] + dd[1], dd[2] + dd[3]])
    res = degree_days_below_approximation(*args, "17 degC", "YS")
    np.testing.assert_allclose(res, [dd.sum()])


@pytest.mark.parametrize(
    "units",
    [("K", "K", "K"), ("degC", "K", "degC"), ("degC", "degC", "K"), ("K", "degC", "degC")],
    ids="-".join,
)
def test_degree_days_below_approximation__input_units_do_not_matter(units):
    tx, tn, tg, dd = zip(*DD_DAYS)
    args = [daily(v, u) for v, u in zip((tx, tn, tg), units)]
    res = degree_days_below_approximation(*args, "17 degC", "YS")
    np.testing.assert_allclose(res, [sum(dd)], rtol=1e-6)


def test_degree_days_below_approximation__threshold_units():
    tx, tn, tg, dd = zip(*DD_DAYS)
    args = [daily(v) for v in (tx, tn, tg)]
    for thresh in ("290.15 K", "62.6 degF"):  # both are 17 degC
        res = degree_days_below_approximation(*args, thresh, "YS")
        np.testing.assert_allclose(res, [sum(dd)], rtol=1e-6)


def test_degree_days_below_approximation__output_units_are_days_times_temperature():
    tx, tn, tg, _ = zip(*DD_DAYS)
    res = degree_days_below_approximation(
        *[daily(v, "K") for v in (tx, tn, tg)], "17 degC", "YS"
    )
    assert set(res.attrs["units"].split()) == {"K", "d"}
