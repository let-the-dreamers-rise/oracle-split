"""Unit tests for 13 functions from packages installed in /tmp/rf/venv.

Known bugs found while writing these tests are marked with strict xfail, so the
suite stays green while the bug is open and turns red (XPASS) once it is fixed.
"""

import itertools
import math
import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.special import digamma, gammaln, multigammaln
from scipy.stats import hypergeom, invwishart, studentized_range, yulesimon

import scoringrules as sr
from skbio.diversity.alpha import chao1, chao1_ci
from chemicals.utils import mixing_power
import scikit_posthocs as sp
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from riskfolio import owa_cvrg_scenarios
from sktime.performance_metrics.forecasting import (
    MeanSquaredLogError,
    mean_squared_log_error,
)
import xclim.compute as xc


WIS_BUG = (
    "scoringrules core weighted_interval_score adds w_median * median instead of "
    "w_median * |obs - median|"
)
ESS_NOTE = "error spread score checked against its documented formula"
CHOLESKY_BUG = (
    "numpyro cholesky_update sets b = gamma / Dj_new (which is just b) instead of "
    "b = gamma / Dj, so the rank-one update is not exact"
)
MSLE_BUG = (
    "MeanSquaredLogError class ignores square_root (the functional "
    "mean_squared_log_error honours it)"
)
MIX_BUG = "chemicals mixing_power r == 1.5 branch sums props**2 instead of props**1.5"
YS_BUG = (
    "scipy yulesimon.cdf is not a step function: cdf(2.5) equals the continuous "
    "extension, not cdf(2)"
)
OSRT_BUG = (
    "scikit_posthocs test_osrt takes abs(difference) in its statistic, so it does "
    "not depend on the direction of the group means"
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _interval_score(y, lo, up, a):
    width = up - lo
    below = y < lo
    above = y > up
    return width + below * (2 / a) * (lo - y) + above * (2 / a) * (y - up)


def _crps_hyper_bruteforce(y, m, n, k):
    """CRPS of a discrete distribution on integers: sum_x (F(x) - 1{y <= x})^2."""
    total = m + n
    dist = hypergeom(M=total, n=m, N=k)
    xs = np.arange(0, total + 1)
    F = dist.cdf(xs)
    ind = (y <= xs).astype(float)
    return float(np.sum((F - ind) ** 2))


def _cvar_tail(values, probs, level):
    """Mean of the worst `level` probability mass of `values` (weights in probs)."""
    order = np.argsort(-values)
    v = values[order]
    p = probs[order]
    remaining = level
    acc = 0.0
    for vi, pi in zip(v, p):
        take = min(pi, remaining)
        acc += take * vi
        remaining -= take
        if remaining <= 1e-15:
            break
    return acc / level


def _cvar_range(x, probs, alpha, beta):
    """CVaR of losses (alpha) + CVaR of gains (beta), the CVaR range."""
    x = np.asarray(x, float).ravel()
    p = np.asarray(probs, float).ravel()
    return _cvar_tail(-x, p, alpha) + _cvar_tail(x, p, beta)


def _osrt_reference(groups):
    k = len(groups)
    n = sum(len(g) for g in groups)
    means = [np.mean(g) for g in groups]
    ssw = sum(float(np.sum((np.asarray(g) - np.mean(g)) ** 2)) for g in groups)
    df = n - k
    sigma = math.sqrt(ssw / df)
    best = 0.0
    for i, j in itertools.combinations(range(k), 2):
        dif = abs(means[j] - means[i])
        se = sigma / math.sqrt(2) * math.sqrt(1 / len(groups[i]) + 1 / len(groups[j]))
        best = max(best, dif / se)
    return float(studentized_range.sf(best, k, df)), best, df


def _degree_days_reference(tasmax, tasmin, tas, thresh):
    out = np.where(
        tasmax <= thresh,
        thresh - tas,
        np.where(
            tas <= thresh,
            (thresh - tasmin) / 2 - (tasmax - thresh) / 4,
            np.where(tasmin <= thresh, (thresh - tasmin) / 4, 0.0),
        ),
    )
    return float(np.sum(out))


def _msle_reference(yt, yp):
    return float(np.mean((np.log1p(np.maximum(yt, 0)) - np.log1p(np.maximum(yp, 0))) ** 2))


# ---------------------------------------------------------------------------
# weighted_interval_score
# ---------------------------------------------------------------------------

def test_weighted_interval_score__interval_penalties_match_formula():
    # obs above both intervals: width + (2/alpha) * overshoot, weights alpha/2, K=2
    y = np.array([3.0])
    med = np.array([1.0])
    lo = np.array([[0.5, 0.0]])
    up = np.array([[1.5, 2.0]])
    alpha = np.array([0.5, 0.8])
    got = sr.weighted_interval_score(y, med, lo, up, alpha, w_median=0.0)
    expected = (
        (_interval_score(3.0, 0.5, 1.5, 0.5) * 0.25)
        + (_interval_score(3.0, 0.0, 2.0, 0.8) * 0.4)
    ) / 2.5
    assert np.allclose(got, expected)
    assert np.isclose(float(np.asarray(got).ravel()[0]), 1.42)


def test_weighted_interval_score__obs_inside_intervals_has_no_penalty():
    y = np.array([1.0])
    med = np.array([1.0])
    lo = np.array([[0.5, 0.0]])
    up = np.array([[1.5, 2.0]])
    alpha = np.array([0.5, 0.8])
    got = sr.weighted_interval_score(y, med, lo, up, alpha, w_median=0.0)
    # widths only: 1.0 * 0.25 + 2.0 * 0.4 = 1.05, divided by K + 0.5 = 2.5
    assert np.isclose(float(np.asarray(got).ravel()[0]), 1.05 / 2.5)


def test_weighted_interval_score__default_alpha_weights_are_alpha_over_two():
    y = np.array([3.0])
    med = np.array([1.0])
    lo = np.array([[0.5, 0.0]])
    up = np.array([[1.5, 2.0]])
    alpha = np.array([0.5, 0.8])
    default = sr.weighted_interval_score(y, med, lo, up, alpha, w_median=0.0)
    explicit = sr.weighted_interval_score(
        y, med, lo, up, alpha, w_median=0.0, w_alpha=alpha / 2
    )
    assert np.allclose(default, explicit)


def test_weighted_interval_score__vectorised_over_observations():
    y = np.array([1.0, 3.0, -1.0])
    med = np.array([1.0, 1.0, 0.0])
    lo = np.tile(np.array([0.5, 0.0]), (3, 1))
    up = np.tile(np.array([1.5, 2.0]), (3, 1))
    alpha = np.array([0.5, 0.8])
    got = np.asarray(sr.weighted_interval_score(y, med, lo, up, alpha, w_median=0.0))
    assert got.shape == (3,)
    for i in range(3):
        exp = (
            _interval_score(y[i], 0.5, 1.5, 0.5) * 0.25
            + _interval_score(y[i], 0.0, 2.0, 0.8) * 0.4
        ) / 2.5
        assert np.isclose(got[i], exp)


@pytest.mark.xfail(strict=True, reason=WIS_BUG)
def test_weighted_interval_score__perfect_forecast_scores_zero():
    y = np.array([1.0])
    med = np.array([1.0])
    lo = np.array([[1.0]])
    up = np.array([[1.0]])
    alpha = np.array([0.5])
    got = sr.weighted_interval_score(y, med, lo, up, alpha)
    assert np.isclose(float(np.asarray(got).ravel()[0]), 0.0)


@pytest.mark.xfail(strict=True, reason=WIS_BUG)
def test_weighted_interval_score__median_term_uses_absolute_error():
    # median is 4, obs is 2: median term should be 0.5 * |2 - 4| = 1.0
    y = np.array([2.0])
    med = np.array([4.0])
    lo = np.array([[2.0]])
    up = np.array([[2.0]])
    alpha = np.array([0.5])
    got = float(np.asarray(sr.weighted_interval_score(y, med, lo, up, alpha)).ravel()[0])
    assert np.isclose(got, 1.0 / 1.5)


# ---------------------------------------------------------------------------
# error_spread_score
# ---------------------------------------------------------------------------

def test_error_spread_score__symmetric_ensemble_matches_closed_form():
    # ensemble [0,1,2]: mean 1, sample variance 1, skew term zero
    fct = np.array([[0.0, 1.0, 2.0]])
    obs = np.array([1.0, 0.0, 3.0])
    fct = np.repeat(fct, 3, axis=0)
    got = np.asarray(sr.error_spread_score(obs, fct))
    # e = mean - obs, score = (s^2 - e^2)^2
    expected = np.array([(1.0 - 0.0) ** 2, (1.0 - 1.0) ** 2, (1.0 - 4.0) ** 2])
    assert np.allclose(got, expected)


def test_error_spread_score__skewed_ensemble_matches_formula():
    fct = np.array([[0.0, 1.0, 5.0]])
    obs = np.array([1.0])
    got = float(np.asarray(sr.error_spread_score(obs, fct)).ravel()[0])
    M = 3
    m = fct.mean()
    s = math.sqrt(np.sum((fct - m) ** 2) / (M - 1))
    g = np.sum(((fct - m) / s) ** 3) / ((M - 1) * (M - 2))
    e = m - obs[0]
    expected = (s**2 - e**2 - e * s * g) ** 2
    assert np.isclose(got, expected), ESS_NOTE


def test_error_spread_score__m_axis_option_matches_default_layout():
    rng = np.random.default_rng(0)
    obs = rng.normal(size=4)
    fct = rng.normal(size=(4, 5))
    default = np.asarray(sr.error_spread_score(obs, fct))
    transposed = np.asarray(sr.error_spread_score(obs, fct.T, m_axis=0))
    assert np.allclose(default, transposed)


def test_error_spread_score__scores_are_non_negative():
    rng = np.random.default_rng(1)
    obs = rng.normal(size=20)
    fct = rng.normal(size=(20, 6))
    got = np.asarray(sr.error_spread_score(obs, fct))
    assert np.all(got >= 0)


# ---------------------------------------------------------------------------
# crps_hypergeometric
# ---------------------------------------------------------------------------

HYPER_COMBOS_M_LE_N = [(3, 5, 4), (2, 2, 0), (2, 2, 4), (1, 1, 1), (5, 5, 10), (2, 3, 5), (1, 2, 2), (2, 4, 3), (1, 3, 3), (3, 3, 4)]
HYPER_COMBOS_M_GT_N = [(4, 1, 5), (3, 1, 2), (3, 1, 4), (2, 1, 2), (4, 2, 5), (5, 1, 6), (3, 2, 4)]


@pytest.mark.parametrize("m,n,k", HYPER_COMBOS_M_LE_N)
def test_crps_hypergeometric__matches_bruteforce_sum(m, n, k):
    for y in range(0, m + n + 1):
        got = float(sr.crps_hypergeometric(y, m, n, k))
        assert np.isclose(got, _crps_hyper_bruteforce(y, m, n, k)), (y, m, n, k)


@pytest.mark.xfail(
    strict=True,
    reason="crps_hypergeometric sums the support only up to x = n (failures), so it is wrong when m > n",
)
@pytest.mark.parametrize("m,n,k", HYPER_COMBOS_M_GT_N)
def test_crps_hypergeometric__matches_bruteforce_sum_when_m_exceeds_n(m, n, k):
    for y in range(0, m + n + 1):
        got = float(sr.crps_hypergeometric(y, m, n, k))
        assert np.isclose(got, _crps_hyper_bruteforce(y, m, n, k)), (y, m, n, k)


def test_crps_hypergeometric__degenerate_zero_draws_is_absolute_error():
    # k = 0: the draw is always 0, so CRPS of a point mass at 0 is |y|
    assert np.isclose(float(sr.crps_hypergeometric(3, 2, 2, 0)), 3.0)
    assert np.isclose(float(sr.crps_hypergeometric(0, 2, 2, 0)), 0.0)


def test_crps_hypergeometric__all_draws_is_point_mass_at_m():
    # k = m + n: the number of successes is always m
    assert np.isclose(float(sr.crps_hypergeometric(2, 2, 3, 5)), 0.0)
    assert np.isclose(float(sr.crps_hypergeometric(0, 2, 3, 5)), 2.0)


def test_crps_hypergeometric__vectorised_and_non_negative():
    obs = np.array([0, 1, 2, 3])
    got = np.asarray(sr.crps_hypergeometric(obs, 3, 3, 3))
    assert got.shape == (4,)
    assert np.all(got >= 0)
    for i, y in enumerate(obs):
        assert np.isclose(got[i], _crps_hyper_bruteforce(y, 3, 3, 3))


# ---------------------------------------------------------------------------
# chao1_ci
# ---------------------------------------------------------------------------

COUNTS_SD = [1, 1, 2, 3, 5, 0, 7]  # singletons and doubletons present
COUNTS_NO_DOUBLETONS = [1, 1, 1, 4, 6]
COUNTS_NO_SINGLETONS = [2, 3, 4, 6]


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__interval_brackets_point_estimate_and_observed(bias_corrected):
    lo, hi = chao1_ci(COUNTS_SD, bias_corrected=bias_corrected)
    point = chao1(COUNTS_SD, bias_corrected=bias_corrected)
    observed = np.count_nonzero(COUNTS_SD)
    assert lo <= point <= hi
    assert lo >= observed


def test_chao1_ci__bias_corrected_point_estimate_formula():
    # S_obs = 6, singletons = 2, doubletons = 1: bias-corrected chao1 = 6 + 2*1/(2*2)
    counts = [1, 1, 2, 3, 5, 7]
    assert np.isclose(chao1(counts, bias_corrected=True), 6.5)
    # uncorrected: S_obs + s^2 / (2 d) = 6 + 4 / 2
    assert np.isclose(chao1(counts, bias_corrected=False), 8.0)


def test_chao1_ci__bias_flag_changes_interval_when_singletons_and_doubletons_present():
    corrected = chao1_ci(COUNTS_SD, bias_corrected=True)
    uncorrected = chao1_ci(COUNTS_SD, bias_corrected=False)
    assert not np.allclose(corrected, uncorrected)


def test_chao1_ci__bias_flag_irrelevant_without_doubletons():
    corrected = chao1_ci(COUNTS_NO_DOUBLETONS, bias_corrected=True)
    uncorrected = chao1_ci(COUNTS_NO_DOUBLETONS, bias_corrected=False)
    assert np.allclose(corrected, uncorrected)


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__no_singletons_interval_is_ordered(bias_corrected):
    lo, hi = chao1_ci(COUNTS_NO_SINGLETONS, bias_corrected=bias_corrected)
    assert lo <= hi
    assert lo >= np.count_nonzero(COUNTS_NO_SINGLETONS)


def test_chao1_ci__wider_zscore_gives_wider_interval():
    lo95, hi95 = chao1_ci(COUNTS_SD, zscore=1.96)
    lo99, hi99 = chao1_ci(COUNTS_SD, zscore=2.576)
    assert hi99 - lo99 > hi95 - lo95


# ---------------------------------------------------------------------------
# mixing_power
# ---------------------------------------------------------------------------

MIX_FRACS = [0.3, 0.7]
MIX_PROPS = [2.0, 5.0]


def _power_mean(fracs, props, r):
    return float(np.sum(np.asarray(fracs) * np.asarray(props) ** r) ** (1.0 / r))


@pytest.mark.parametrize("r", [-1, 1, 2, 3])
def test_mixing_power__matches_power_mean_for_special_exponents(r):
    got = mixing_power(MIX_FRACS, MIX_PROPS, r)
    assert np.isclose(got, _power_mean(MIX_FRACS, MIX_PROPS, r))


def test_mixing_power__known_values_for_r_minus_one_and_one():
    assert np.isclose(mixing_power(MIX_FRACS, MIX_PROPS, -1), 1 / (0.3 / 2 + 0.7 / 5))
    assert np.isclose(mixing_power(MIX_FRACS, MIX_PROPS, 1), 0.3 * 2 + 0.7 * 5)


@pytest.mark.xfail(strict=True, reason=MIX_BUG)
def test_mixing_power__r_one_and_a_half_matches_power_mean():
    got = mixing_power(MIX_FRACS, MIX_PROPS, 1.5)
    assert np.isclose(got, _power_mean(MIX_FRACS, MIX_PROPS, 1.5))


def test_mixing_power__pure_component_returns_its_property():
    for r in (-1, 1, 2, 3):
        assert np.isclose(mixing_power([1.0, 0.0], [4.0, 9.0], r), 4.0)


def test_mixing_power__equal_properties_return_that_property():
    for r in (-1, 1, 2, 3):
        assert np.isclose(mixing_power([0.2, 0.8], [3.0, 3.0], r), 3.0)


# ---------------------------------------------------------------------------
# osrt (scikit_posthocs.test_osrt)
# ---------------------------------------------------------------------------

GROUPS_INC = [[1.0, 2.0, 3.0, 5.0, 1.0], [12.0, 31.0, 54.0, 62.0, 12.0], [10.0, 12.0, 6.0, 74.0, 11.0]]
GROUPS_DEC = list(reversed(GROUPS_INC))


def _osrt_df(groups):
    rows = []
    for i, g in enumerate(groups):
        for v in g:
            rows.append({"values": float(v), "groups": f"g{i}"})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("groups", [GROUPS_INC, GROUPS_DEC], ids=["increasing", "decreasing"])
def test_osrt__statistic_and_p_match_reference(groups):
    p, stat, df = sp.test_osrt(_osrt_df(groups), val_col="values", group_col="groups")
    ref_p, ref_stat, ref_df = _osrt_reference(groups)
    assert df == ref_df
    assert np.isclose(stat, ref_stat)
    assert np.isclose(p, ref_p)


def test_osrt__returns_three_values_with_degrees_of_freedom_n_minus_k():
    out = sp.test_osrt(_osrt_df(GROUPS_INC), val_col="values", group_col="groups")
    assert len(out) == 3
    assert out[2] == 15 - 3
    assert 0.0 <= out[0] <= 1.0


def test_osrt__clearly_separated_groups_give_small_p_value():
    groups = [[0.0, 0.1, -0.1, 0.05], [5.0, 5.1, 4.9, 5.05], [10.0, 10.1, 9.9, 10.05]]
    p, _, _ = sp.test_osrt(_osrt_df(groups), val_col="values", group_col="groups")
    assert p < 0.01


@pytest.mark.xfail(strict=True, reason=OSRT_BUG)
def test_osrt__decreasing_means_are_not_significant_against_increasing_alternative():
    p_inc, _, _ = sp.test_osrt(_osrt_df(GROUPS_INC), val_col="values", group_col="groups")
    p_dec, _, _ = sp.test_osrt(_osrt_df(GROUPS_DEC), val_col="values", group_col="groups")
    assert p_dec > p_inc


# ---------------------------------------------------------------------------
# invwishart_entropy (scipy.stats.invwishart.entropy)
# ---------------------------------------------------------------------------

def test_invwishart_entropy__dimension_one_matches_inverse_gamma_closed_form():
    # 1-D inverse Wishart with df nu and scale psi is InvGamma(nu/2, psi/2)
    nu, psi = 4.0, 1.0
    a, b = nu / 2, psi / 2
    from scipy.special import digamma, gammaln

    closed = a + math.log(b) + gammaln(a) - (1 + a) * digamma(a)
    got = invwishart(df=nu, scale=np.eye(1) * psi).entropy()
    assert np.isclose(got, closed)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_invwishart_entropy__scaling_adds_p_log_c(d):
    # cX ~ InvWishart(df, c * scale), and a linear map of a p-dim variable shifts entropy by p*log(c)
    p = d * (d + 1) / 2
    df = d + 3
    h1 = invwishart(df=df, scale=np.eye(d)).entropy()
    c = 2.5
    h2 = invwishart(df=df, scale=c * np.eye(d)).entropy()
    assert np.isclose(h2 - h1, p * math.log(c))


def _invwishart_entropy_closed_form(p, nu):
    """Entropy of InvWishart(nu, I_p), from -E[log density] with E[tr(Y)] and E[log|Y|]
    for Y = X^{-1} ~ Wishart(nu, I_p)."""
    psi_sum = sum(digamma(nu / 2 + (1 - i) / 2) for i in range(1, p + 1))
    neg_log_c = nu * p / 2 * math.log(2) + multigammaln(nu / 2, p)
    return neg_log_c - (nu + p + 1) / 2 * (psi_sum + p * math.log(2)) + nu * p / 2


@pytest.mark.parametrize("d", [1, 2, 3])
def test_invwishart_entropy__closed_form_reference_matches_monte_carlo(d):
    # cross-checks the reference used below, with independent samples and the textbook density
    nu = d + 4
    dist = invwishart(df=nu, scale=np.eye(d))
    samples = dist.rvs(size=100_000, random_state=np.random.default_rng(42))
    samples = np.asarray(samples).reshape(-1, d, d)
    logp = np.array(
        [
            nu / 2 * np.linalg.slogdet(np.eye(d))[1]
            - (nu + d + 1) / 2 * np.linalg.slogdet(X)[1]
            - 0.5 * np.trace(np.linalg.inv(X))
            - nu * d / 2 * math.log(2)
            - multigammaln(nu / 2, d)
            for X in samples
        ]
    )
    assert np.isclose(_invwishart_entropy_closed_form(d, nu), -logp.mean(), atol=0.05)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_invwishart_entropy__finite_for_each_dimension(d):
    assert np.isfinite(invwishart(df=d + 3, scale=np.eye(d)).entropy())


def test_invwishart_entropy__one_dimension_matches_inverse_gamma_entropy_for_other_df():
    # independent of the closed form above: InvGamma(nu/2, 1/2) entropy with nu = 6
    a, b = 3.0, 0.5
    closed = a + math.log(b) + gammaln(a) - (1 + a) * digamma(a)
    assert np.isclose(invwishart(df=6, scale=np.eye(1)).entropy(), closed)


@pytest.mark.xfail(
    strict=True,
    reason="scipy invwishart.entropy disagrees with the closed form and Monte Carlo for p >= 2",
)
@pytest.mark.parametrize("d", [2, 3])
def test_invwishart_entropy__matches_closed_form_for_higher_dimensions(d):
    nu = d + 4
    assert np.isclose(
        float(invwishart(df=nu, scale=np.eye(d)).entropy()),
        _invwishart_entropy_closed_form(d, nu),
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# yulesimon_cdf (scipy.stats.yulesimon.cdf)
# ---------------------------------------------------------------------------

def test_yulesimon_cdf__integer_values_match_summed_pmf():
    alpha = 2.0
    ks = np.arange(1, 6)
    pmf = yulesimon.pmf(ks, alpha)
    assert np.allclose(yulesimon.cdf(ks, alpha), np.cumsum(pmf))


def test_yulesimon_cdf__known_values_for_alpha_two():
    assert np.isclose(yulesimon.cdf(1, 2.0), 2 / 3)
    assert np.isclose(yulesimon.cdf(2, 2.0), 5 / 6)
    assert np.isclose(yulesimon.cdf(3, 2.0), 0.9)


def test_yulesimon_cdf__zero_below_support_and_monotone():
    alpha = 1.5
    assert yulesimon.cdf(0, alpha) == 0.0
    ks = np.arange(1, 30)
    vals = yulesimon.cdf(ks, alpha)
    assert np.all(np.diff(vals) >= 0)
    assert vals[-1] < 1.0 and vals[-1] > 0.99


def test_yulesimon_cdf__non_integer_value_lies_between_neighbouring_integers():
    alpha = 2.0
    v = yulesimon.cdf(2.5, alpha)
    assert yulesimon.cdf(2, alpha) <= v <= yulesimon.cdf(3, alpha)


@pytest.mark.xfail(strict=True, reason=YS_BUG)
def test_yulesimon_cdf__non_integer_value_equals_cdf_of_floor():
    # For an integer-valued variable, P(X <= 2.5) = P(X <= 2)
    alpha = 2.0
    assert np.isclose(yulesimon.cdf(2.5, alpha), yulesimon.cdf(2, alpha))


# ---------------------------------------------------------------------------
# mean_squared_log_error (sktime MeanSquaredLogError)
# ---------------------------------------------------------------------------

MSLE_YT = np.array([1.0, 2.0, 3.0])
MSLE_YP = np.array([1.0, 2.0, 4.0])


def test_mean_squared_log_error__square_root_false_matches_reference():
    got = float(MeanSquaredLogError(square_root=False)(MSLE_YT, MSLE_YP))
    assert np.isclose(got, _msle_reference(MSLE_YT, MSLE_YP))
    assert np.isclose(got, 0.017, atol=1e-3)


def test_mean_squared_log_error__default_matches_square_root_false():
    assert np.isclose(
        float(MeanSquaredLogError()(MSLE_YT, MSLE_YP)),
        float(MeanSquaredLogError(square_root=False)(MSLE_YT, MSLE_YP)),
    )


def test_mean_squared_log_error__functional_form_square_root_true_is_root_of_msle():
    msle = float(mean_squared_log_error(MSLE_YT, MSLE_YP))
    rmsle = float(mean_squared_log_error(MSLE_YT, MSLE_YP, square_root=True))
    assert np.isclose(rmsle, math.sqrt(msle))


@pytest.mark.xfail(strict=True, reason=MSLE_BUG)
def test_mean_squared_log_error__class_square_root_true_returns_rmsle():
    got = float(MeanSquaredLogError(square_root=True)(MSLE_YT, MSLE_YP))
    assert np.isclose(got, math.sqrt(_msle_reference(MSLE_YT, MSLE_YP)))


def test_mean_squared_log_error__negative_values_are_clipped_not_nan():
    got = float(MeanSquaredLogError()(np.array([-1.0, 2.0]), np.array([0.0, 2.0])))
    assert np.isfinite(got)
    assert np.isclose(got, 0.0)


# ---------------------------------------------------------------------------
# psd_array_multitaper (mne)
# ---------------------------------------------------------------------------

SFREQ = 256.0
_T = np.arange(512) / SFREQ
SINE_10HZ = np.sin(2 * np.pi * 10.0 * _T)[None, None, :]


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__power_peak_at_signal_frequency(normalization):
    psd, freqs = psd_array_multitaper(
        SINE_10HZ, SFREQ, output="power", normalization=normalization, verbose=False
    )
    assert psd.shape == (1, 1, freqs.size)
    assert np.isclose(freqs[np.argmax(psd[0, 0])], 10.0)
    assert np.all(psd >= 0)


def test_psd_array_multitaper__power_output_shape_follows_input_and_freqs():
    x = np.random.default_rng(3).standard_normal((2, 3, 512))
    psd, freqs = psd_array_multitaper(x, SFREQ, output="power", verbose=False)
    assert psd.shape == (2, 3, freqs.size)
    assert freqs[0] == 0.0 and np.isclose(freqs[-1], SFREQ / 2)


def test_psd_array_multitaper__complex_output_has_taper_axis_and_weights():
    x = np.random.default_rng(4).standard_normal((2, 512))
    coef, freqs, weights = psd_array_multitaper(x, SFREQ, output="complex", verbose=False)
    assert np.iscomplexobj(coef)
    n_tapers = np.size(weights)
    assert coef.shape == (2, n_tapers, freqs.size)


@pytest.mark.parametrize("output", ["power", "complex"])
def test_psd_array_multitaper__full_normalization_divides_by_sfreq(output):
    x = np.random.default_rng(5).standard_normal((1, 512))
    length = psd_array_multitaper(x, SFREQ, output=output, normalization="length", verbose=False)
    full = psd_array_multitaper(x, SFREQ, output=output, normalization="full", verbose=False)
    assert np.allclose(full[0], length[0] / SFREQ)


def test_psd_array_multitaper__one_dimensional_input_returns_one_dimensional_psd():
    x = np.random.default_rng(6).standard_normal(512)
    psd, freqs = psd_array_multitaper(x, SFREQ, output="power", verbose=False)
    assert psd.ndim == 1 and psd.shape == freqs.shape


def test_psd_array_multitaper__invalid_normalization_raises():
    with pytest.raises(ValueError):
        psd_array_multitaper(SINE_10HZ, SFREQ, normalization="bogus", verbose=False)


# ---------------------------------------------------------------------------
# cholesky_update (numpyro)
# ---------------------------------------------------------------------------

def _spd(rng, d):
    A = rng.standard_normal((d, d))
    return A @ A.T + d * np.eye(d)


def test_cholesky_update__zero_coef_returns_input_factor():
    rng = np.random.default_rng(7)
    S = _spd(rng, 3)
    L = np.linalg.cholesky(S)
    x = rng.standard_normal(3)
    out = np.asarray(cholesky_update(L, x, 0.0))
    assert np.allclose(out, L)


def test_cholesky_update__identity_with_unit_vector_gives_exact_factor():
    L = np.eye(2)
    x = np.array([1.0, 0.0])
    out = np.asarray(cholesky_update(L, x, 1.0))
    assert np.allclose(out, np.diag([np.sqrt(2.0), 1.0]))


def test_cholesky_update__output_is_lower_triangular():
    rng = np.random.default_rng(8)
    L = np.linalg.cholesky(_spd(rng, 3))
    out = np.asarray(cholesky_update(L, rng.standard_normal(3), 1.5))
    assert np.allclose(np.triu(out, 1), 0.0)


@pytest.mark.xfail(strict=True, reason=CHOLESKY_BUG)
@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("coef", [0.5, 1.0, 2.0])
def test_cholesky_update__reconstructs_LLt_plus_coef_xxt(d, coef):
    rng = np.random.default_rng(100 + d)
    S = _spd(rng, d)
    L = np.linalg.cholesky(S)
    x = rng.standard_normal(d)
    out = np.asarray(cholesky_update(L, x, coef))
    assert np.allclose(out @ out.T, S + coef * np.outer(x, x), atol=1e-8)


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios (riskfolio)
# ---------------------------------------------------------------------------

X_OWA = np.array([[0.01], [-0.02], [0.03], [-0.01]])
P_EQ = np.full((4, 1), 0.25)
P_UNEQ = np.array([[0.1], [0.2], [0.3], [0.4]])


def test_owa_cvrg_scenarios__equal_probs_alpha_quarter_known_weights():
    w = owa_cvrg_scenarios(X_OWA, P_EQ, alpha=0.25).ravel()
    assert np.allclose(w, [-1.0, 0.0, 0.0, 1.0])


def test_owa_cvrg_scenarios__weights_sum_to_zero_and_are_antisymmetric_when_beta_equals_alpha():
    for probs in (P_EQ, P_UNEQ):
        w = owa_cvrg_scenarios(X_OWA, probs, alpha=0.5).ravel()
        assert np.isclose(w.sum(), 0.0)
        assert np.allclose(w, -w[::-1])


def test_owa_cvrg_scenarios__equal_probs_dot_sorted_returns_is_cvar_range():
    w = owa_cvrg_scenarios(X_OWA, P_EQ, alpha=0.5).ravel()
    got = float(w @ np.sort(X_OWA.ravel()))
    assert np.isclose(got, _cvar_range(X_OWA, P_EQ, 0.5, 0.5))


def test_owa_cvrg_scenarios__unequal_probs_dot_sorted_returns_is_cvar_range():
    w = owa_cvrg_scenarios(X_OWA, P_UNEQ, alpha=0.5).ravel()
    order = np.argsort(X_OWA.ravel())
    got = float(w @ X_OWA.ravel()[order])
    assert np.isclose(got, _cvar_range(X_OWA, P_UNEQ, 0.5, 0.5))


def test_owa_cvrg_scenarios__unequal_probs_change_weights_relative_to_equal():
    w_eq = owa_cvrg_scenarios(X_OWA, P_EQ, alpha=0.5).ravel()
    w_uneq = owa_cvrg_scenarios(X_OWA, P_UNEQ, alpha=0.5).ravel()
    assert not np.allclose(w_eq, w_uneq)


def test_owa_cvrg_scenarios__separate_beta_with_equal_probs_gives_matching_range():
    w = owa_cvrg_scenarios(X_OWA, P_EQ, alpha=0.5, beta=0.3).ravel()
    got = float(w @ np.sort(X_OWA.ravel()))
    assert np.isclose(got, _cvar_range(X_OWA, P_EQ, 0.5, 0.3))


@pytest.mark.xfail(
    strict=True,
    reason=(
        "owa_cvrg_scenarios gives the gain leg by reversing the loss-tail weights, "
        "so with unequal probabilities and beta != alpha the gain CVaR is wrong "
        "(0.0233 instead of 0.03 at beta=0.3)"
    ),
)
def test_owa_cvrg_scenarios__separate_beta_with_unequal_probs_gives_matching_range():
    w = owa_cvrg_scenarios(X_OWA, P_UNEQ, alpha=0.5, beta=0.3).ravel()
    got = float(w @ np.sort(X_OWA.ravel()))
    assert np.isclose(got, _cvar_range(X_OWA, P_UNEQ, 0.5, 0.3))


def test_owa_cvrg_scenarios__output_shape_is_column_vector():
    w = owa_cvrg_scenarios(X_OWA, P_EQ, alpha=0.5)
    assert w.shape == (4, 1)


def test_owa_cvrg_scenarios__probabilities_not_summing_to_one_raise():
    with pytest.raises(ValueError):
        owa_cvrg_scenarios(X_OWA, np.full((4, 1), 0.1), alpha=0.5)


# ---------------------------------------------------------------------------
# degree_days_below_approximation (xclim)
# ---------------------------------------------------------------------------

def _daily(values, unit, name_units=None):
    t = pd.date_range("2000-01-01", periods=len(values), freq="D")
    return xr.DataArray(
        np.asarray(values, float), dims="time", coords={"time": t}, attrs={"units": unit}
    )


def test_degree_days_below_approximation__each_branch_matches_documented_piecewise_rule():
    tasmax = np.array([3.0, 10.0, 10.0, 10.0])
    tasmin = np.array([0.0, 0.0, 3.0, 6.0])
    tas = np.array([2.0, 2.0, 7.0, 8.0])
    thresh = 5.0
    out = xc.degree_days_below_approximation(
        _daily(tasmax, "degC"),
        _daily(tasmin, "degC"),
        _daily(tas, "degC"),
        thresh="5 degC",
        freq="YS",
    )
    assert np.isclose(float(out.values[0]), _degree_days_reference(tasmax, tasmin, tas, thresh))
    assert np.isclose(float(out.values[0]), 4.75)


def test_degree_days_below_approximation__known_single_branch_values():
    # thresh above tasmax on every day: thresh - tas = 3 per day, 3 days -> 9
    out = xc.degree_days_below_approximation(
        _daily([3.0, 3.0, 3.0], "degC"),
        _daily([0.0, 0.0, 0.0], "degC"),
        _daily([2.0, 2.0, 2.0], "degC"),
        "5 degC",
        "YS",
    )
    assert np.isclose(float(out.values[0]), 9.0)
    # tasmin above thresh on every day: zero
    out = xc.degree_days_below_approximation(
        _daily([10.0, 10.0, 10.0], "degC"),
        _daily([6.0, 6.0, 6.0], "degC"),
        _daily([8.0, 8.0, 8.0], "degC"),
        "5 degC",
        "YS",
    )
    assert np.isclose(float(out.values[0]), 0.0)


def test_degree_days_below_approximation__tasmin_in_kelvin_matches_celsius_inputs():
    tasmax_c = np.array([3.0, 10.0, 10.0, 10.0])
    tasmin_c = np.array([0.0, 0.0, 3.0, 6.0])
    tas_c = np.array([2.0, 2.0, 7.0, 8.0])
    ref = xc.degree_days_below_approximation(
        _daily(tasmax_c, "degC"), _daily(tasmin_c, "degC"), _daily(tas_c, "degC"), "5 degC", "YS"
    )
    mixed = xc.degree_days_below_approximation(
        _daily(tasmax_c, "degC"),
        _daily(tasmin_c + 273.15, "K"),
        _daily(tas_c, "degC"),
        "278.15 K",
        "YS",
    )
    assert np.isclose(float(mixed.values[0]), float(ref.values[0]))


@pytest.mark.xfail(
    strict=True,
    reason=(
        "degree_days_below_approximation converts thresh to the units of tasmax but never "
        "to the units of tas, so unequal tasmax and tas units give wrong sums"
    ),
)
def test_degree_days_below_approximation__tasmax_in_fahrenheit_matches_celsius_inputs():
    tasmax_c = np.array([3.0, 10.0, 10.0, 10.0])
    tasmin_c = np.array([0.0, 0.0, 3.0, 6.0])
    tas_c = np.array([2.0, 2.0, 7.0, 8.0])
    ref = xc.degree_days_below_approximation(
        _daily(tasmax_c, "degC"), _daily(tasmin_c, "degC"), _daily(tas_c, "degC"), "5 degC", "YS"
    )
    mixed = xc.degree_days_below_approximation(
        _daily(tasmax_c * 9 / 5 + 32, "degF"),
        _daily(tasmin_c, "degC"),
        _daily(tas_c, "degC"),
        "5 degC",
        "YS",
    )
    assert np.isclose(float(mixed.values[0]), float(ref.values[0]))


def test_degree_days_below_approximation__threshold_units_are_converted():
    tasmax = _daily([3.0, 10.0, 10.0], "degC")
    tasmin = _daily([0.0, 0.0, 3.0], "degC")
    tas = _daily([2.0, 2.0, 7.0], "degC")
    in_c = xc.degree_days_below_approximation(tasmax, tasmin, tas, "5 degC", "YS")
    in_f = xc.degree_days_below_approximation(tasmax, tasmin, tas, "41 degF", "YS")
    assert np.isclose(float(in_c.values[0]), 4.75)
    assert np.isclose(float(in_f.values[0]), float(in_c.values[0]))


def test_degree_days_below_approximation__monthly_resampling_sums_per_period():
    n = 60  # Jan 1 to Feb 29 2000 inclusive is 60 days
    t = pd.date_range("2000-01-01", periods=n, freq="D")
    ones = np.ones(n)
    tasmax = xr.DataArray(ones * 0.0, dims="time", coords={"time": t}, attrs={"units": "degC"})
    tasmin = xr.DataArray(ones * -2.0, dims="time", coords={"time": t}, attrs={"units": "degC"})
    tas = xr.DataArray(ones * -1.0, dims="time", coords={"time": t}, attrs={"units": "degC"})
    out = xc.degree_days_below_approximation(tasmax, tasmin, tas, "5 degC", "MS")
    # every day: tasmax <= thresh, so contribution is thresh - tas = 6
    assert np.allclose(out.values, [31 * 6.0, 29 * 6.0])
