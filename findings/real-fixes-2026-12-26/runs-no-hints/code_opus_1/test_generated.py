"""Unit tests for 13 functions from installed scientific Python packages.

Expected values are worked out here from each function's documented definition
(or an independent library routine), never copied from the function's output.

Tests marked "KNOWN DEFECT" in a comment fail with the installed versions,
because the library's result differs from its own definition. They are left as
ordinary failures so the defect stays visible.
"""

import math

import numpy as np
import pandas as pd
import pytest
import scipy.stats as ss
import xarray as xr
from scipy.special import beta as beta_fn

import scikit_posthocs as sp
import scoringrules as sr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from riskfolio import owa_cvrg, owa_cvrg_scenarios
from scipy.stats import invgamma, invwishart, yulesimon
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from skbio.diversity.alpha import chao1_ci
from xclim.compute import degree_days_below_approximation
from xclim.core.units import convert_units_to


# --------------------------------------------------------------------------
# scoringrules.weighted_interval_score
# --------------------------------------------------------------------------

# Three forecasts: obs above every interval, inside both, above every interval
# with a negative median. |obs - median| never equals the median itself.
WIS_OBS = np.array([6.0, 1.5, 3.0])
WIS_MEDIAN = np.array([2.5, 2.5, -4.0])
WIS_LOWER = np.array([[1.0, 2.0], [0.0, 1.0], [-6.0, -5.0]])
WIS_UPPER = np.array([[5.0, 4.0], [4.0, 3.0], [0.0, -2.0]])
WIS_ALPHA = np.array([0.2, 0.5])


def wis_reference(obs, median, lower, upper, alpha, w0, w):
    out = []
    for y, m, lo, up in zip(obs, median, lower, upper):
        total = w0 * abs(y - m)
        for l_k, u_k, a_k, w_k in zip(lo, up, alpha, w):
            penalty = max(l_k - y, 0.0) + max(y - u_k, 0.0)
            total += w_k * ((u_k - l_k) + 2.0 / a_k * penalty)
        out.append(total / (len(alpha) + 0.5))
    return np.array(out)


# KNOWN DEFECT: the default (array) path adds w_median * median, not
# w_median * |obs - median|.
def test_weighted_interval_score__matches_definition():
    got = sr.weighted_interval_score(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA
    )
    want = wis_reference(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, 0.5, WIS_ALPHA / 2
    )
    np.testing.assert_allclose(got, want)


# KNOWN DEFECT: same cause as above.
def test_weighted_interval_score__approximates_crps_with_many_intervals():
    alpha = np.arange(1, 1000) / 1000
    mean, sd, obs = 10.0, 2.0, 11.3
    lower = ss.norm.ppf(alpha / 2, mean, sd)
    upper = ss.norm.ppf(1 - alpha / 2, mean, sd)
    got = sr.weighted_interval_score(obs, mean, lower, upper, alpha)
    z = (obs - mean) / sd
    crps = sd * (
        z * (2 * ss.norm.cdf(z) - 1) + 2 * ss.norm.pdf(z) - 1 / math.sqrt(math.pi)
    )
    assert got == pytest.approx(crps, rel=5e-3)


def test_weighted_interval_score__numba_path_matches_definition():
    with sr.config_context(numba=True):
        got = sr.weighted_interval_score(
            WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA
        )
    want = wis_reference(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, 0.5, WIS_ALPHA / 2
    )
    np.testing.assert_allclose(got, want)


def test_weighted_interval_score__custom_interval_weights():
    w = np.array([0.3, 1.7])
    got = sr.weighted_interval_score(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, w_median=0.0, w_alpha=w
    )
    want = wis_reference(
        WIS_OBS, WIS_MEDIAN, WIS_LOWER, WIS_UPPER, WIS_ALPHA, 0.0, w
    )
    np.testing.assert_allclose(got, want)


def test_weighted_interval_score__single_interval_is_scaled_interval_score():
    lower, upper, alpha = np.array([[2.0]]), np.array([[4.0]]), np.array([0.1])
    obs = np.array([1.5])
    got = sr.weighted_interval_score(
        obs, np.array([3.0]), lower, upper, alpha, w_median=0.0
    )
    interval = 2.0 + 2 / 0.1 * 0.5
    np.testing.assert_allclose(got, [0.05 * interval / 1.5])


# --------------------------------------------------------------------------
# scoringrules.error_spread_score
# --------------------------------------------------------------------------


@pytest.mark.parametrize("obs, want", [(2.0, 1.0), (4.0, 9.0), (1.0, 0.0)])
def test_error_spread_score__symmetric_ensemble_by_hand(obs, want):
    # mean 2, variance 1, skewness 0, so the score is (1 - (2 - obs)^2)^2
    got = sr.error_spread_score(obs, np.array([1.0, 2.0, 3.0]))
    assert got == pytest.approx(want, abs=1e-12)


# KNOWN DEFECT: the skewness omits the factor M in
# g = M / ((M-1)(M-2)) * sum(((x - m) / s)^3), so it vanishes as M grows.
@pytest.mark.parametrize("numba", [True, False])
def test_error_spread_score__uses_sample_skewness(numba):
    fct = np.array([1.0, 2.0, 4.0, 9.0])
    obs = 3.0
    s, g = fct.std(ddof=1), ss.skew(fct, bias=False)
    e = fct.mean() - obs
    want = (s**2 - e**2 - e * s * g) ** 2
    with sr.config_context(numba=numba):
        got = sr.error_spread_score(obs, fct)
    assert got == pytest.approx(want, rel=1e-10)


def test_error_spread_score__numba_and_array_paths_agree():
    rng = np.random.default_rng(3)
    obs, fct = rng.normal(size=6), rng.gamma(2.0, size=(6, 11))
    with sr.config_context(numba=True):
        a = sr.error_spread_score(obs, fct)
    with sr.config_context(numba=False):
        b = sr.error_spread_score(obs, fct)
    np.testing.assert_allclose(a, b, rtol=1e-10)


def test_error_spread_score__m_axis_selects_ensemble_dimension():
    rng = np.random.default_rng(4)
    obs, fct = rng.normal(size=5), rng.normal(size=(5, 8))
    np.testing.assert_allclose(
        sr.error_spread_score(obs, fct.T, m_axis=0), sr.error_spread_score(obs, fct)
    )


def test_error_spread_score__shift_invariant_and_scales_with_fourth_power():
    fct, obs = np.array([0.0, 1.0, 1.5, 4.0, 7.0]), 2.0
    base = sr.error_spread_score(obs, fct)
    assert sr.error_spread_score(obs + 10, fct + 10) == pytest.approx(base)
    assert sr.error_spread_score(3 * obs, 3 * fct) == pytest.approx(81 * base)


# --------------------------------------------------------------------------
# scoringrules.crps_hypergeometric
# --------------------------------------------------------------------------


def crps_hyper_reference(y, m, n, k):
    """Integral of (F(x) - 1{y <= x})^2, exact for integer y."""
    x = np.arange(0, max(m + n, y) + 1)
    return float(np.sum((ss.hypergeom.cdf(x, m + n, m, k) - (x >= y)) ** 2))


def test_crps_hypergeometric__docstring_example():
    assert sr.crps_hypergeometric(5, 7, 13, 12) == pytest.approx(0.44697415547610597)


@pytest.mark.parametrize(
    "y, m, n, k", [(5, 7, 13, 12), (0, 7, 13, 12), (2, 3, 3, 3), (4, 5, 5, 6)]
)
def test_crps_hypergeometric__matches_cdf_integral(y, m, n, k):
    want = crps_hyper_reference(y, m, n, k)
    assert sr.crps_hypergeometric(y, m, n, k) == pytest.approx(want, rel=1e-10)


# KNOWN DEFECT: the sum stops at n (number of failure states), but the number
# of successes can reach min(m, k), so mass is dropped when that exceeds n.
@pytest.mark.parametrize(
    "y, m, n, k", [(5, 13, 7, 12), (9, 13, 7, 12), (1, 10, 2, 5)]
)
def test_crps_hypergeometric__more_successes_than_failures(y, m, n, k):
    want = crps_hyper_reference(y, m, n, k)
    assert sr.crps_hypergeometric(y, m, n, k) == pytest.approx(want, rel=1e-10)


def test_crps_hypergeometric__drawing_everything_gives_absolute_error():
    # all 8 items drawn, so the count is always m = 3
    for y in range(6):
        assert sr.crps_hypergeometric(y, 3, 5, 8) == pytest.approx(abs(y - 3))


def test_crps_hypergeometric__array_parameters_match_scalar_calls():
    y, m, n, k = [5, 2], [7, 4], [13, 9], [12, 5]
    got = sr.crps_hypergeometric(*map(np.array, (y, m, n, k)))
    want = [crps_hyper_reference(*args) for args in zip(y, m, n, k)]
    np.testing.assert_allclose(got, want)


# --------------------------------------------------------------------------
# skbio.diversity.alpha.chao1_ci
# --------------------------------------------------------------------------


def chao_interval(estimate, observed, variance, z=1.96):
    """EstimateS equation 13 (log-transformed interval)."""
    t = estimate - observed
    k = math.exp(z * math.sqrt(math.log(1 + variance / t**2)))
    return observed + t / k, observed + t * k


# 9 observed taxa, 3 singletons, 3 doubletons
CHAO_COUNTS = [0, 1, 1, 4, 2, 5, 2, 4, 1, 2]


def test_chao1_ci__bias_corrected():
    s, d, obs = 3, 3, 9
    est = obs + s * (s - 1) / (2 * (d + 1))
    var = (
        s * (s - 1) / (2 * (d + 1))
        + s * (2 * s - 1) ** 2 / (4 * (d + 1) ** 2)
        + s**2 * d * (s - 1) ** 2 / (4 * (d + 1) ** 4)
    )
    np.testing.assert_allclose(chao1_ci(CHAO_COUNTS), chao_interval(est, obs, var))


# KNOWN DEFECT: the variance uses 0.24 * r^4 where the formula has r^4 / 4.
def test_chao1_ci__uncorrected_uses_chao_1987_variance():
    counts = [1] * 12 + [2] * 3 + [5, 8, 9]
    f = {k: counts.count(k) for k in set(counts)}
    obs, s, d = len(counts), f[1], f[2]
    est = obs + s**2 / (2 * d)
    # delta-method variance of S_obs + F1^2 / (2 F2) for multinomial
    # frequency counts; simplifies to F2 (r^2/2 + r^3 + r^4/4), r = F1/F2
    r = s / d
    grad = {k: 1.0 for k in f}
    grad[1], grad[2] = 1 + r, 1 - r**2 / 2
    var = sum(f[k] * grad[k] ** 2 for k in f) - est
    assert var == pytest.approx(d * (r**2 / 2 + r**3 + r**4 / 4))
    np.testing.assert_allclose(
        chao1_ci(counts, bias_corrected=False), chao_interval(est, obs, var)
    )


def test_chao1_ci__singletons_without_doubletons():
    counts = [1, 1, 1, 4, 5]
    s, obs = 3, 5
    est = obs + s * (s - 1) / 2
    var = s * (s - 1) / 2 + s * (2 * s - 1) ** 2 / 4 - s**4 / (4 * est)
    np.testing.assert_allclose(chao1_ci(counts), chao_interval(est, obs, var))


def test_chao1_ci__no_singletons():
    counts = [2, 2, 4, 5]
    p = math.exp(-13 / 4)
    centre, half = 4 / (1 - p), 1.96 * math.sqrt(4 * p / (1 - p))
    np.testing.assert_allclose(
        chao1_ci(counts), (max(4, centre - half), centre + half)
    )


def test_chao1_ci__single_singleton_collapses_to_observed():
    # F1 (F1 - 1) = 0, so nothing is extrapolated
    assert tuple(chao1_ci([1, 2, 3, 7])) == (4, 4)


def test_chao1_ci__ignores_zeros_and_order():
    want = chao1_ci([1, 1, 1, 2, 2, 6])
    np.testing.assert_allclose(chao1_ci([0, 6, 1, 0, 2, 1, 2, 1, 0]), want)


def test_chao1_ci__larger_zscore_widens_interval():
    lo90, hi90 = chao1_ci(CHAO_COUNTS, zscore=1.645)
    lo99, hi99 = chao1_ci(CHAO_COUNTS, zscore=2.576)
    assert 9 <= lo99 < lo90 < hi90 < hi99


# --------------------------------------------------------------------------
# chemicals.utils.mixing_power
# --------------------------------------------------------------------------

SPECIAL_POWERS = [
    sign * p
    for p in (
        1, 2, 3, 4, 1 / 3, 2 / 3, 4 / 3, 5 / 3, 1 / 6, 5 / 6, 0.5, 1.5, 0.25,
        0.75, 0.125, 0.375, 0.625, 0.875,
    )
    for sign in (1, -1)
]  # fmt: skip


def test_mixing_power__docstring_example():
    got = mixing_power([0.258, 0.742], [0.1692, 0.1528], -2)
    assert got == pytest.approx(0.15657104706719646)


# KNOWN DEFECT: r = 1.5 sums z * prop^2 instead of z * prop^1.5.
@pytest.mark.parametrize("r", SPECIAL_POWERS)
def test_mixing_power__optimized_exponents_match_definition(r):
    fracs, props = [0.3, 0.5, 0.2], [1.7, 0.4, 3.1]
    want = sum(z * p**r for z, p in zip(fracs, props)) ** (1 / r)
    assert mixing_power(fracs, props, r) == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("r", [2.7, -1.1])
def test_mixing_power__general_exponent(r):
    want = (0.4 * 2.0**r + 0.6 * 5.0**r) ** (1 / r)
    assert mixing_power([0.4, 0.6], [2.0, 5.0], r) == pytest.approx(want)


@pytest.mark.parametrize("r", [-3, -0.5, 1, 2.7])
def test_mixing_power__pure_component_returns_its_property(r):
    assert mixing_power([1.0], [3.7], r) == pytest.approx(3.7)


def test_mixing_power__increases_with_exponent():
    values = [mixing_power([0.5, 0.5], [1.0, 9.0], r) for r in (-2, -1, 0.5, 1, 2)]
    assert values == sorted(values)
    assert 1.0 < values[0] and values[-1] < 9.0


# --------------------------------------------------------------------------
# scikit_posthocs.test_osrt
# --------------------------------------------------------------------------

RISING = [[1.0, 2, 3, 2], [3.0, 4, 3, 5], [6.0, 5, 7, 6]]


def test_osrt__statistic_df_and_pvalue():
    # group means 2, 3.75, 6; pooled variance 6.75 / 9; largest contrast is
    # the last group minus the first
    p, stat, df = sp.test_osrt(RISING)
    want = (6 - 2) / math.sqrt(6.75 / 9 / 4)
    assert df == 9
    assert stat == pytest.approx(want)
    assert p == pytest.approx(ss.studentized_range.sf(want, 3, 9), rel=1e-6)


def test_osrt__unequal_group_sizes():
    groups = [[1.0, 3.0], [2.0, 4.0, 6.0], [8.0, 9.0, 10.0, 13.0]]
    means = [np.mean(g) for g in groups]
    df = 9 - 3
    s2 = sum(((np.array(g) - m) ** 2).sum() for g, m in zip(groups, means)) / df
    want = max(
        (means[j] - means[i])
        / math.sqrt(s2 / 2 * (1 / len(groups[i]) + 1 / len(groups[j])))
        for i in range(3)
        for j in range(i + 1, 3)
    )
    _, stat, got_df = sp.test_osrt(groups)
    assert got_df == df
    assert stat == pytest.approx(want)


def test_osrt__two_groups_statistic_is_sqrt2_times_t():
    t = ss.ttest_ind(RISING[1], RISING[0]).statistic
    _, stat, df = sp.test_osrt(RISING[:2])
    assert df == 6
    assert stat == pytest.approx(math.sqrt(2) * t)


# KNOWN DEFECT: |mean_j - mean_i| is used, so the direction is lost and the
# "one-sided" test equals the two-sided Tukey range test.
def test_osrt__decreasing_groups_are_not_significant():
    p_up, stat_up, _ = sp.test_osrt(RISING)
    p_down, stat_down, _ = sp.test_osrt(RISING[::-1])
    assert p_up < 0.001
    assert stat_down < stat_up
    assert p_down > 0.5


def test_osrt__dataframe_input_matches_list_input_and_drops_nan():
    frame = pd.DataFrame(
        {
            "dose": ["a"] * 5 + ["b"] * 4 + ["c"] * 4,
            "resp": [*RISING[0], np.nan, *RISING[1], *RISING[2]],
        }
    )
    got = sp.test_osrt(frame, val_col="resp", group_col="dose")
    np.testing.assert_allclose(got, sp.test_osrt(RISING), rtol=1e-6)


# --------------------------------------------------------------------------
# scipy.stats.invwishart.entropy
# --------------------------------------------------------------------------


@pytest.mark.parametrize("df, scale", [(5, 3.0), (2, 0.5), (11, 1.0)])
def test_invwishart_entropy__one_dimension_equals_inverse_gamma(df, scale):
    want = invgamma.entropy(df / 2, scale=scale / 2)
    assert invwishart.entropy(df, scale) == pytest.approx(want)


# KNOWN DEFECT: the formula subtracts log(2) where dim * log(2) is needed, so
# entropies are too large by (dim^2 - 1) / 2 * log(2) for dim > 1.
@pytest.mark.parametrize("dim, df", [(2, 6), (3, 9)])
def test_invwishart_entropy__matches_expected_negative_logpdf(dim, df):
    a = np.random.default_rng(1).normal(size=(dim, dim))
    scale = a @ a.T + np.eye(dim)
    x = invwishart.rvs(df, scale, size=20_000, random_state=2)
    neg_logpdf = -invwishart.logpdf(np.moveaxis(x, 0, -1), df, scale)
    stderr = neg_logpdf.std() / math.sqrt(neg_logpdf.size)
    assert abs(invwishart.entropy(df, scale) - neg_logpdf.mean()) < 5 * stderr


def test_invwishart_entropy__scaling_adds_log_jacobian():
    # X -> c X acts on the dim (dim + 1) / 2 free entries
    scale = np.array([[2.0, 0.3, 0.1], [0.3, 1.0, -0.2], [0.1, -0.2, 1.5]])
    diff = invwishart.entropy(7, 4 * scale) - invwishart.entropy(7, scale)
    assert diff == pytest.approx(6 * math.log(4))


def test_invwishart_entropy__depends_on_scale_only_through_determinant():
    c, s = math.cos(0.7), math.sin(0.7)
    q = np.array([[c, -s], [s, c]])
    scale = np.diag([3.0, 0.5])
    assert invwishart.entropy(5, q @ scale @ q.T) == pytest.approx(
        invwishart.entropy(5, scale)
    )


def test_invwishart_entropy__frozen_distribution_agrees():
    scale = np.array([[2.0, 0.5], [0.5, 1.0]])
    frozen = invwishart(df=6, scale=scale)
    assert frozen.entropy() == pytest.approx(invwishart.entropy(6, scale))


def test_invwishart_entropy__rejects_non_positive_definite_scale():
    with pytest.raises(np.linalg.LinAlgError):
        invwishart.entropy(5, np.array([[1.0, 2.0], [2.0, 1.0]]))


# --------------------------------------------------------------------------
# scipy.stats.yulesimon.cdf
# --------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.5, 2.0, 11.0])
def test_yulesimon_cdf__is_cumulative_sum_of_pmf(alpha):
    k = np.arange(1, 60)
    want = np.cumsum(alpha * beta_fn(k, alpha + 1))
    np.testing.assert_allclose(yulesimon.cdf(k, alpha), want, rtol=1e-12)


def test_yulesimon_cdf__closed_form_for_alpha_one():
    k = np.arange(1, 200)
    np.testing.assert_allclose(yulesimon.cdf(k, 1.0), k / (k + 1), rtol=1e-12)


def test_yulesimon_cdf__support_starts_at_one():
    np.testing.assert_array_equal(yulesimon.cdf([-3, 0, 0.99], 2.0), 0.0)
    assert yulesimon.cdf(1, 2.0) == pytest.approx(2 / 3)
    assert yulesimon.cdf(np.inf, 2.0) == 1.0


# KNOWN DEFECT: a non-integer k is not floored, so the CDF is interpolated
# between integers; other scipy discrete distributions (geom, zipf) floor it.
def test_yulesimon_cdf__is_a_step_function():
    assert yulesimon.cdf(2.9, 1.5) == yulesimon.cdf(2, 1.5)
    assert yulesimon.cdf(3, 1.5) > yulesimon.cdf(2.9, 1.5)


def test_yulesimon_cdf__loc_shifts_and_sf_is_complement():
    k = np.arange(1, 20)
    np.testing.assert_allclose(
        yulesimon.cdf(k + 4, 2.5, loc=4), yulesimon.cdf(k, 2.5)
    )
    np.testing.assert_allclose(yulesimon.cdf(k, 2.5) + yulesimon.sf(k, 2.5), 1.0)


def test_yulesimon_cdf__invalid_alpha_is_nan():
    assert np.isnan(yulesimon.cdf(1, [0.0, -1.0])).all()


# --------------------------------------------------------------------------
# sktime MeanSquaredLogError
# --------------------------------------------------------------------------

Y_TRUE = np.array([1.0, 2.0, 3.0, 0.0])
Y_PRED = np.array([1.0, 2.5, 4.0, 1.0])


def sq_log_err(a, b):
    return (np.log1p(np.asarray(a)) - np.log1p(np.asarray(b))) ** 2


def test_mean_squared_log_error__matches_definition():
    # only the last point is wrong: (log 4 - log 5)^2 / 3
    got = MeanSquaredLogError()(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0]))
    assert got == pytest.approx(math.log(5 / 4) ** 2 / 3)
    assert MeanSquaredLogError()(Y_TRUE, Y_PRED) == pytest.approx(
        sq_log_err(Y_TRUE, Y_PRED).mean()
    )


# KNOWN DEFECT: square_root is stored but never applied, so MSLE is returned.
def test_mean_squared_log_error__square_root_gives_rmsle():
    got = MeanSquaredLogError(square_root=True)(Y_TRUE, Y_PRED)
    assert got == pytest.approx(math.sqrt(sq_log_err(Y_TRUE, Y_PRED).mean()))


def test_mean_squared_log_error__multioutput():
    true = pd.DataFrame({"a": Y_TRUE, "b": 2 * Y_TRUE})
    pred = pd.DataFrame({"a": Y_PRED, "b": 1.5 * Y_PRED})
    per_column = sq_log_err(true, pred).mean(axis=0)
    raw = MeanSquaredLogError(multioutput="raw_values")(true, pred)
    np.testing.assert_allclose(raw, per_column)
    weighted = MeanSquaredLogError(multioutput=[0.3, 0.7])(true, pred)
    assert weighted == pytest.approx(per_column @ [0.3, 0.7])
    assert MeanSquaredLogError()(true, pred) == pytest.approx(per_column.mean())


def test_mean_squared_log_error__by_index_returns_value_per_time_point():
    got = MeanSquaredLogError(by_index=True)(Y_TRUE, Y_PRED)
    np.testing.assert_allclose(np.ravel(got), sq_log_err(Y_TRUE, Y_PRED))


def test_mean_squared_log_error__sample_weight():
    # weights average to one, so normalised and plain weighting coincide
    w = np.array([0.5, 1.5, 0.2, 1.8])
    got = MeanSquaredLogError()(Y_TRUE, Y_PRED, sample_weight=w)
    assert got == pytest.approx(np.average(sq_log_err(Y_TRUE, Y_PRED), weights=w))


def test_mean_squared_log_error__multilevel_raw_values_scores_each_instance():
    index = pd.MultiIndex.from_product([["p", "q"], range(4)], names=["id", "t"])
    true = pd.DataFrame({"y": np.r_[Y_TRUE, 3 * Y_TRUE]}, index=index)
    pred = pd.DataFrame({"y": np.r_[Y_PRED, Y_PRED]}, index=index)
    got = MeanSquaredLogError(multilevel="raw_values")(true, pred)
    want = [
        sq_log_err(Y_TRUE, Y_PRED).mean(),
        sq_log_err(3 * Y_TRUE, Y_PRED).mean(),
    ]
    assert list(got.index) == ["p", "q"]
    np.testing.assert_allclose(got.to_numpy().ravel(), want)


# --------------------------------------------------------------------------
# mne.time_frequency.psd_array_multitaper
# --------------------------------------------------------------------------


def multitaper(x, sfreq, **kwargs):
    return psd_array_multitaper(x, sfreq, verbose="error", **kwargs)


@pytest.mark.parametrize("n_times", [256, 255])
def test_psd_array_multitaper__matches_direct_taper_average(n_times):
    x = np.random.default_rng(0).normal(size=n_times) + 3
    tapers, ratios = ss_dpss(n_times)
    power = np.abs(np.fft.rfft(tapers * (x - x.mean()))) ** 2
    want = 2 * (ratios[:, None] * power).sum(axis=0) / ratios.sum()
    want[0] /= 2  # DC, and Nyquist for even lengths, are not doubled
    if n_times % 2 == 0:
        want[-1] /= 2
    psd, freqs = multitaper(x, 100.0)
    np.testing.assert_allclose(freqs, np.fft.rfftfreq(n_times, 0.01))
    np.testing.assert_allclose(psd, want, rtol=1e-8, atol=1e-12)


def ss_dpss(n_times, half_bandwidth=4.0):
    """Tapers with more than 90 % concentration, and their eigenvalues."""
    from scipy.signal.windows import dpss

    tapers, ratios = dpss(
        n_times,
        half_bandwidth,
        int(2 * half_bandwidth),
        sym=False,
        norm=2,
        return_ratios=True,
    )
    return tapers[ratios > 0.9], ratios[ratios > 0.9]


def test_psd_array_multitaper__sine_peak_and_total_power():
    sfreq, n = 200.0, 1000
    x = 3 * np.sin(2 * np.pi * 20 * np.arange(n) / sfreq)
    psd, freqs = multitaper(x, sfreq, normalization="full")
    assert abs(freqs[psd.argmax()] - 20) <= 4 * sfreq / n  # within half bandwidth
    assert psd.sum() * (freqs[1] - freqs[0]) == pytest.approx(4.5, rel=0.01)


@pytest.mark.parametrize("adaptive", [False, True])
def test_psd_array_multitaper__white_noise_level(adaptive):
    sfreq = 250.0
    x = 2 * np.random.default_rng(5).normal(size=(6, 2000))
    psd, _ = multitaper(x, sfreq, adaptive=adaptive, normalization="full")
    # one-sided density of white noise is 2 * variance / sfreq
    assert psd.mean() == pytest.approx(2 * 4 / sfreq, rel=0.05)


def test_psd_array_multitaper__frequency_limits_are_inclusive():
    x = np.random.default_rng(1).normal(size=(2, 3, 200))
    full, freqs = multitaper(x, 100.0)
    part, part_freqs = multitaper(x, 100.0, fmin=10.0, fmax=20.0)
    keep = (freqs >= 10) & (freqs <= 20)
    assert part_freqs[0] == 10.0 and part_freqs[-1] == 20.0
    assert part.shape == (2, 3, keep.sum())
    np.testing.assert_allclose(part, full[..., keep])


def test_psd_array_multitaper__full_normalization_divides_by_sfreq():
    x = np.random.default_rng(2).normal(size=128)
    length, _ = multitaper(x, 50.0)
    full, _ = multitaper(x, 50.0, normalization="full")
    np.testing.assert_allclose(full, length / 50.0)


def test_psd_array_multitaper__remove_dc_controls_offset():
    x = np.random.default_rng(3).normal(size=200)
    base, _ = multitaper(x, 100.0)
    shifted, _ = multitaper(x + 50, 100.0)
    np.testing.assert_allclose(shifted, base, rtol=1e-6, atol=1e-9)
    kept, _ = multitaper(x + 50, 100.0, remove_dc=False)
    assert kept[0] > 1000 * base[0]


def test_psd_array_multitaper__complex_output_reproduces_power():
    x = np.random.default_rng(4).normal(size=(2, 150))
    coef, _, weights = multitaper(x, 100.0, output="complex")
    power, _ = multitaper(x, 100.0)
    combined = 2 * (np.abs(weights * coef) ** 2).sum(-2) / (weights**2).sum(-2)
    np.testing.assert_allclose(combined, power)


def test_psd_array_multitaper__default_bandwidth_is_eight_bins():
    x = np.random.default_rng(6).normal(size=200)
    default, _ = multitaper(x, 100.0)
    explicit, _ = multitaper(x, 100.0, bandwidth=8 * 100.0 / 200)
    np.testing.assert_allclose(explicit, default)


def test_psd_array_multitaper__rejects_bad_arguments():
    x = np.zeros(200)
    with pytest.raises(ValueError, match="normalization"):
        multitaper(x, 100.0, normalization="bogus")
    with pytest.raises(ValueError, match="half-bandwidth"):
        multitaper(x, 100.0, bandwidth=0.1)


# --------------------------------------------------------------------------
# numpyro.distributions.util.cholesky_update
# --------------------------------------------------------------------------

CHOL = np.array([[2.0, 0.0, 0.0], [0.6, 1.5, 0.0], [-0.4, 0.3, 1.2]], dtype="float32")
VEC = np.array([1.0, -0.8, 0.5], dtype="float32")


# KNOWN DEFECT: the running factor b is updated as gamma / Dj_new, which
# always gives b back, so it stays 1 and every row after the first is wrong.
@pytest.mark.parametrize("coef", [1.0, 0.5, -0.2])
def test_cholesky_update__reconstructs_updated_matrix(coef):
    target = CHOL @ CHOL.T + coef * np.outer(VEC, VEC)
    got = np.asarray(cholesky_update(CHOL, VEC, coef))
    np.testing.assert_allclose(got @ got.T, target, atol=1e-4)
    np.testing.assert_allclose(got, np.linalg.cholesky(target), atol=1e-4)


def test_cholesky_update__one_by_one_matrix():
    got = cholesky_update(np.array([[2.0]]), np.array([1.5]), 0.5)
    np.testing.assert_allclose(got, [[math.sqrt(4 + 0.5 * 1.5**2)]], rtol=1e-6)


def test_cholesky_update__zero_vector_or_coefficient_changes_nothing():
    np.testing.assert_allclose(cholesky_update(CHOL, 0 * VEC), CHOL, rtol=1e-6)
    np.testing.assert_allclose(cholesky_update(CHOL, VEC, 0.0), CHOL, rtol=1e-6)


def test_cholesky_update__result_is_lower_triangular_with_positive_diagonal():
    got = np.asarray(cholesky_update(CHOL, VEC))
    np.testing.assert_allclose(np.triu(got, 1), 0, atol=1e-6)
    assert (np.diag(got) > 0).all()


def test_cholesky_update__broadcasts_over_batches():
    vectors = np.stack([VEC, 2 * VEC, -VEC[::-1]])
    got = cholesky_update(CHOL, vectors)
    assert got.shape == (3, 3, 3)
    for i, v in enumerate(vectors):
        np.testing.assert_allclose(got[i], cholesky_update(CHOL, v), rtol=1e-5)


# --------------------------------------------------------------------------
# riskfolio.owa_cvrg_scenarios
# --------------------------------------------------------------------------


def cvar_of_losses(x, probs, alpha):
    """Mean loss over the worst alpha probability mass."""
    left, total = alpha, 0.0
    for value, p in sorted(zip(x, probs)):
        take = min(p, left)
        total -= take * value
        left -= take
        if left <= 1e-15:
            break
    return total / alpha


def owa_value(weights, x):
    return float(weights.ravel() @ np.sort(x))


RETURNS = np.array([0.02, -0.05, 0.01, 0.07, -0.01, 0.03, -0.03, 0.04])


@pytest.mark.parametrize("alpha, beta", [(0.2, 0.2), (0.3, 0.15), (0.05, 0.4)])
def test_owa_cvrg_scenarios__equal_probabilities_give_cvar_range(alpha, beta):
    p = np.full(8, 1 / 8)
    w = owa_cvrg_scenarios(RETURNS, p, alpha, beta)
    want = cvar_of_losses(RETURNS, p, alpha) + cvar_of_losses(-RETURNS, p, beta)
    assert w.shape == (8, 1)
    assert owa_value(w, RETURNS) == pytest.approx(want)


# KNOWN DEFECT: the gains tail is a reversed copy of weights built from the
# probabilities of the lowest returns, not of the highest returns.
@pytest.mark.parametrize("alpha, beta", [(0.2, 0.2), (0.3, 0.15)])
def test_owa_cvrg_scenarios__unequal_probabilities_give_cvar_range(alpha, beta):
    p = np.array([0.05, 0.10, 0.20, 0.05, 0.25, 0.15, 0.08, 0.12])
    w = owa_cvrg_scenarios(RETURNS, p, alpha, beta)
    want = cvar_of_losses(RETURNS, p, alpha) + cvar_of_losses(-RETURNS, p, beta)
    assert owa_value(w, RETURNS) == pytest.approx(want)


def test_owa_cvrg_scenarios__weights_by_hand():
    # alpha covers 1.5 of 5 scenarios on each side: 2/3 and 1/3
    x = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    w = owa_cvrg_scenarios(x, np.full(5, 0.2), alpha=0.3)
    np.testing.assert_allclose(
        w.ravel(), [-2 / 3, -1 / 3, 0, 1 / 3, 2 / 3], atol=1e-12
    )


def test_owa_cvrg_scenarios__no_probabilities_matches_owa_cvrg():
    np.testing.assert_allclose(
        owa_cvrg_scenarios(RETURNS, None, 0.2, 0.35),
        owa_cvrg(8, alpha=0.2, beta=0.35),
        atol=1e-12,
    )


def test_owa_cvrg_scenarios__beta_defaults_to_alpha_and_weights_sum_to_zero():
    p = np.array([0.05, 0.10, 0.20, 0.05, 0.25, 0.15, 0.08, 0.12])
    w = owa_cvrg_scenarios(RETURNS, p, 0.2)
    np.testing.assert_allclose(w, owa_cvrg_scenarios(RETURNS, p, 0.2, 0.2))
    assert w.sum() == pytest.approx(0, abs=1e-12)


def test_owa_cvrg_scenarios__rejects_invalid_input():
    p = np.full(8, 1 / 8)
    with pytest.raises(ValueError, match="Tx1"):
        owa_cvrg_scenarios(RETURNS.reshape(4, 2), p)
    with pytest.raises(ValueError, match="NaN"):
        owa_cvrg_scenarios(np.r_[RETURNS[:-1], np.nan], p)
    with pytest.raises(ValueError, match="sum one"):
        owa_cvrg_scenarios(RETURNS, p / 2)


# --------------------------------------------------------------------------
# xclim.compute.degree_days_below_approximation
# --------------------------------------------------------------------------


def daily(values, units="degC", start="2001-01-01"):
    values = np.asarray(values, dtype=float)
    if units == "K":
        values = values + 273.15
    time = pd.date_range(start, periods=len(values), freq="D")
    return xr.DataArray(
        values, dims="time", coords={"time": time}, attrs={"units": units}
    )


@pytest.mark.parametrize(
    "tmax, tmin, tmean, want",
    [
        (10, 0, 6, 10.0),  # threshold above tmax: 16 - 6
        (20, 8, 13, 3.0),  # between tmean and tmax: (16-8)/2 - (20-16)/4
        (22, 12, 18, 1.0),  # between tmin and tmean: (16-12)/4
        (30, 20, 25, 0.0),  # threshold below tmin
        (22, 16, 19, 0.0),  # threshold equal to tmin
    ],
)
def test_degree_days_below_approximation__each_threshold_position(
    tmax, tmin, tmean, want
):
    # three identical days, the fewest from which xclim can infer a frequency
    out = degree_days_below_approximation(
        daily([tmax] * 3), daily([tmin] * 3), daily([tmean] * 3), "16 degC", "YS"
    )
    assert out.item() == pytest.approx(3 * want)


TMAX, TMIN, TMEAN = [10, 20, 22, 30], [0, 8, 12, 20], [6, 13, 18, 25]
DD_TOTAL = 10.0 + 3.0 + 1.0 + 0.0


def test_degree_days_below_approximation__all_inputs_in_kelvin():
    out = degree_days_below_approximation(
        daily(TMAX, "K"), daily(TMIN, "K"), daily(TMEAN, "K"), "16 degC", "YS"
    )
    assert out.item() == pytest.approx(DD_TOTAL)


def test_degree_days_below_approximation__tasmin_in_other_units():
    out = degree_days_below_approximation(
        daily(TMAX), daily(TMIN, "K"), daily(TMEAN), "289.15 K", "YS"
    )
    assert out.item() == pytest.approx(DD_TOTAL)


# KNOWN DEFECT: thresh is converted to the units of tasmax before tasmax is
# converted to the units of tas, so the threshold is off by 273.15.
@pytest.mark.parametrize("max_units, mean_units", [("K", "degC"), ("degC", "K")])
def test_degree_days_below_approximation__tasmax_and_tas_in_different_units(
    max_units, mean_units
):
    out = degree_days_below_approximation(
        daily(TMAX, max_units), daily(TMIN), daily(TMEAN, mean_units), "16 degC", "YS"
    )
    assert out.item() == pytest.approx(DD_TOTAL)


def test_degree_days_below_approximation__sums_per_resampling_period():
    n = 31 + 28  # January and February 2001
    tmax = daily(np.full(n, 5.0))
    tmin, tmean = daily(np.full(n, 1.0)), daily(np.full(n, 3.0))
    out = degree_days_below_approximation(tmax, tmin, tmean, "10 degC", "MS")
    np.testing.assert_allclose(out, [31 * 7.0, 28 * 7.0])


def test_degree_days_below_approximation__output_units_are_degree_days():
    out = degree_days_below_approximation(
        daily(TMAX), daily(TMIN), daily(TMEAN), "16 degC", "YS"
    )
    assert out.attrs["units_metadata"] == "temperature: difference"
    assert convert_units_to(out, "K days").item() == pytest.approx(DD_TOTAL)
