"""Unit tests for 13 functions from installed scientific Python packages.

Every expected value is derived from the documented formula, from a paper cited by
the documentation, or from a mathematical identity.  The source is named in a comment
in each test.  No expected value was obtained by reading or running the
implementation, so a failing test means that the code and its documentation disagree.
"""

import math
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import scipy.stats as st
import xarray as xr
from scipy.special import digamma, gammaln

import riskfolio as rp
import scikit_posthocs as sp
import scoringrules as sr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation


# --------------------------------------------------------------------------------------
# weighted_interval_score
# --------------------------------------------------------------------------------------
# Documented formula (Bracher et al., cited in the docstring):
#   WIS = 1/(K + 1/2) * (w_0 |y - m| + sum_k w_k IS_{alpha_k})
#   IS_alpha = (u - l) + 2/alpha (l - y) 1{y < l} + 2/alpha (y - u) 1{y > u}


def _wis(y, m, lower, upper, alpha, w0, w):
    total = w0 * abs(y - m)
    for lo, up, a, wk in zip(lower, upper, alpha, w):
        total += wk * (
            (up - lo) + 2 / a * max(lo - y, 0.0) + 2 / a * max(y - up, 0.0)
        )
    return total / (len(alpha) + 0.5)


WIS_LOWER, WIS_UPPER, WIS_ALPHA = [1.0, 2.0], [6.0, 4.0], [0.2, 0.5]


@pytest.mark.parametrize("obs", [0.5, 1.5, 3.5, 5.0, 7.0])
def test_weighted_interval_score__explicit_weights_match_documented_formula(obs):
    # Source: documented WIS formula, with both weights given explicitly.
    w0, w = 0.7, [0.3, 1.1]
    expected = _wis(obs, 3.0, WIS_LOWER, WIS_UPPER, WIS_ALPHA, w0, w)
    out = sr.weighted_interval_score(
        np.array(obs), np.array(3.0), np.array(WIS_LOWER), np.array(WIS_UPPER),
        np.array(WIS_ALPHA), w_median=w0, w_alpha=np.array(w),
    )
    assert float(out) == pytest.approx(expected, rel=1e-6)


def test_weighted_interval_score__default_weights_hand_computed():
    # Source: Bracher et al. (cited), canonical weights w_0 = 1/2, w_k = alpha_k / 2.
    # The docstring prints 2/alpha_k, but that contradicts both the cited paper and the
    # docstring's own statement that the default weights give WIS ~ CRPS (tested below).
    # y = 7, m = 3: |y - m| = 4
    #   IS_0.2 = 5 + 10 * 1 = 15,  IS_0.5 = 2 + 4 * 3 = 14
    #   WIS = (0.5*4 + 0.1*15 + 0.25*14) / 2.5 = 7 / 2.5 = 2.8
    out = sr.weighted_interval_score(
        np.array(7.0), np.array(3.0), np.array(WIS_LOWER), np.array(WIS_UPPER),
        np.array(WIS_ALPHA),
    )
    assert float(out) == pytest.approx(2.8, rel=1e-6)


@pytest.mark.parametrize("obs", [0.1, 0.5, 0.8])
def test_weighted_interval_score__default_weights_approximate_crps(obs):
    # Source: the documented property WIS ~ CRPS for the default weights.
    # Forecast U(0, 1): quantile(q) = q and CRPS = (y^3 + (1 - y)^3) / 3 (identity:
    # integral of (F(x) - 1{x >= y})^2).  Equally spaced quantile levels.
    K = 999
    alpha = np.arange(1, K + 1) / (K + 1)
    out = sr.weighted_interval_score(
        np.array(obs), np.array(0.5), alpha / 2, 1 - alpha / 2, alpha
    )
    assert float(out) == pytest.approx((obs**3 + (1 - obs) ** 3) / 3, rel=5e-3)


def test_weighted_interval_score__median_equal_to_obs_inside_all_intervals():
    # Source: documented formula.  With y = m inside every interval only the interval
    # widths remain: (0.1*5 + 0.25*2) / 2.5 = 0.4 (canonical weights of Bracher et al.).
    out = sr.weighted_interval_score(
        np.array(3.0), np.array(3.0), np.array(WIS_LOWER), np.array(WIS_UPPER),
        np.array(WIS_ALPHA),
    )
    assert float(out) == pytest.approx(0.4, rel=1e-6)


def test_weighted_interval_score__translation_invariance():
    # Identity: the formula depends only on differences between y, m, l and u.
    args = (np.array(1.5), np.array(3.0), np.array(WIS_LOWER), np.array(WIS_UPPER))
    base = sr.weighted_interval_score(*args, np.array(WIS_ALPHA))
    moved = sr.weighted_interval_score(*[a + 100.0 for a in args], np.array(WIS_ALPHA))
    assert float(moved) == pytest.approx(float(base), rel=1e-6)


def test_weighted_interval_score__batch_of_observations():
    # Source: documented formula, applied row by row to shape (n,) and (n, K) inputs.
    obs = np.array([0.0, 3.0, 9.0])
    med = np.array([3.0, 2.5, 4.0])
    lower = np.array([[1.0, 2.0], [0.0, 2.0], [1.0, 3.0]])
    upper = np.array([[6.0, 4.0], [5.0, 3.0], [8.0, 5.0]])
    expected = [
        _wis(obs[i], med[i], lower[i], upper[i], WIS_ALPHA, 0.5, [0.1, 0.25])
        for i in range(3)
    ]
    out = sr.weighted_interval_score(obs, med, lower, upper, np.array(WIS_ALPHA))
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-6)


@pytest.mark.parametrize("numba", [True, False])
def test_weighted_interval_score__numba_setting_does_not_change_value(numba):
    # Source: same hand computation as above (2.8).  The documented `numba` option only
    # selects how the score is computed, so the formula must hold for both settings.
    with sr.config_context(numba=numba):
        out = sr.weighted_interval_score(
            np.array(7.0), np.array(3.0), np.array(WIS_LOWER), np.array(WIS_UPPER),
            np.array(WIS_ALPHA),
        )
    assert float(out) == pytest.approx(2.8, rel=1e-6)


# --------------------------------------------------------------------------------------
# error_spread_score
# --------------------------------------------------------------------------------------
# Christensen et al. 2015 (cited): ES = (s^2 - e^2 - e s g)^2, with ensemble mean m,
# error e = m - y, sample variance s^2 = sum (x - m)^2 / (M - 1) and sample skewness
# g = M / ((M - 1)(M - 2)) * sum ((x - m) / s)^3.


def _ess(y, x):
    x = np.asarray(x, dtype=float)
    M = x.size
    m = x.mean()
    s = math.sqrt(((x - m) ** 2).sum() / (M - 1))
    g = M / ((M - 1) * (M - 2)) * (((x - m) / s) ** 3).sum()
    e = m - y
    return (s**2 - e**2 - e * s * g) ** 2


@pytest.mark.parametrize("obs, expected", [(0.0, 6.25), (1.0, 2.25), (3.0, 42.25)])
def test_error_spread_score__symmetric_ensemble_hand_computed(obs, expected):
    # Source: Christensen et al. formula.  Ensemble {-2, -1, 0, 1, 2}: m = 0, g = 0 by
    # symmetry, s^2 = 10/4 = 2.5, so the score is (2.5 - y^2)^2.
    out = sr.error_spread_score(np.array(obs), np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))
    assert float(out) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("obs", [-1.0, 0.5, 4.0])
def test_error_spread_score__skewed_ensemble_small(obs):
    # Source: Christensen et al. formula with the sample skewness given above.
    fct = np.array([0.0, 0.0, 1.0, 2.0, 7.0])
    out = sr.error_spread_score(np.array(obs), fct)
    assert float(out) == pytest.approx(_ess(obs, fct), rel=1e-6)


@pytest.mark.parametrize("obs", [0.0, 2.5])
def test_error_spread_score__skewed_ensemble_large_limit(obs):
    # Source: Christensen et al. formula with population moments, which every
    # consistent estimator of the skewness g must reproduce for a large ensemble.
    # Two-point ensemble: 0 with probability 0.8 and 1 with probability 0.2, for which
    # m = p, s^2 = p(1 - p), g = (1 - 2p) / sqrt(p(1 - p)) (Bernoulli moments).
    p, M = 0.2, 20000
    fct = np.zeros(M)
    fct[: int(p * M)] = 1.0
    s2 = p * (1 - p)
    g = (1 - 2 * p) / math.sqrt(s2)
    e = p - obs
    expected = (s2 - e**2 - e * math.sqrt(s2) * g) ** 2
    out = sr.error_spread_score(np.array(obs), fct)
    assert float(out) == pytest.approx(expected, rel=1e-3)


def test_error_spread_score__reflection_invariance():
    # Identity: under (y, x) -> (-y, -x) both e and g change sign and s does not, so
    # e*s*g and the score are unchanged.
    fct = np.array([0.0, 0.0, 1.0, 2.0, 7.0])
    a = sr.error_spread_score(np.array(1.5), fct)
    b = sr.error_spread_score(np.array(-1.5), -fct)
    assert float(a) == pytest.approx(float(b), rel=1e-9)


def test_error_spread_score__ensemble_axis():
    # Documentation: `m_axis` is the ensemble axis.  Symmetric members, so g = 0 and
    # the scores are (2.5 - y^2)^2 for members -2..2 (Christensen et al. formula).
    base = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    fct = np.stack([base, base], axis=1)  # shape (5, 2)
    out = sr.error_spread_score(np.array([0.0, 1.0]), fct, m_axis=0)
    np.testing.assert_allclose(np.asarray(out), [6.25, 2.25], rtol=1e-6)


# --------------------------------------------------------------------------------------
# crps_hypergeometric
# --------------------------------------------------------------------------------------
# Definition of the CRPS (Jordan, Krueger & Lerch 2019, cited):
#   CRPS(F, y) = integral (F(x) - 1{x >= y})^2 dx.
# For an integer-valued X and integer y this is a sum over unit steps.


def _hyper_pmf(x, m, n, k):
    if x < max(0, k - n) or x > min(k, m):
        return Fraction(0)
    return Fraction(math.comb(m, x) * math.comb(n, k - x), math.comb(m + n, k))


def _hyper_crps(y, m, n, k):
    total, cdf = Fraction(0), Fraction(0)
    for x in range(min(y, 0), max(k, y) + 1):
        cdf += _hyper_pmf(x, m, n, k)
        total += (cdf - (1 if x >= y else 0)) ** 2
    return float(total)


@pytest.mark.parametrize(
    "m, n, k",
    [
        (7, 13, 12),
        (4, 6, 5),
        (5, 5, 5),
        (3, 9, 4),
        # more than n successes are possible (min(m, k) > n)
        (13, 7, 12),
        (10, 2, 6),
        (6, 1, 3),
    ],
)
def test_crps_hypergeometric__matches_crps_definition(m, n, k):
    # Source: definition of the CRPS (see above), evaluated in exact arithmetic for
    # every observation from 0 to k.
    out = [float(sr.crps_hypergeometric(y, m, n, k)) for y in range(k + 1)]
    expected = [_hyper_crps(y, m, n, k) for y in range(k + 1)]
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("m, n, k", [(7, 13, 12), (4, 6, 5), (13, 7, 12), (10, 2, 6)])
def test_crps_hypergeometric__energy_form(m, n, k):
    # Identity (Gneiting & Raftery): CRPS(F, y) = E|X - y| - E|X - X'| / 2.
    pmf = {x: _hyper_pmf(x, m, n, k) for x in range(k + 1)}
    spread = sum(p * q * abs(a - b) for a, p in pmf.items() for b, q in pmf.items())
    y = k // 2
    expected = float(sum(p * abs(a - y) for a, p in pmf.items()) - spread / 2)
    assert float(sr.crps_hypergeometric(y, m, n, k)) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("m, n, k, value", [(5, 4, 9, 5), (3, 6, 9, 3), (4, 5, 0, 0)])
def test_crps_hypergeometric__degenerate_distribution_is_absolute_error(m, n, k, value):
    # Identity: drawing the whole population (or nothing) gives exactly `value`
    # successes, and the CRPS of a point mass is the absolute error.
    for y in range(6):
        out = float(sr.crps_hypergeometric(y, m, n, k))
        assert out == pytest.approx(abs(y - value), abs=1e-6)


def test_crps_hypergeometric__swapping_successes_and_failures():
    # Identity: if X ~ Hyp(m, n, k) then k - X ~ Hyp(n, m, k), and the CRPS is invariant
    # under reflection, so CRPS(m, n, k; y) = CRPS(n, m, k; k - y).
    for y in range(9):
        a = float(sr.crps_hypergeometric(y, 12, 5, 8))
        b = float(sr.crps_hypergeometric(8 - y, 5, 12, 8))
        assert a == pytest.approx(b, rel=1e-5, abs=1e-7)


def test_crps_hypergeometric__array_parameters():
    # Source: definition of the CRPS, applied element by element.
    m, n, k = np.array([7, 4, 3]), np.array([13, 6, 9]), np.array([12, 5, 4])
    y = np.array([5, 0, 3])
    expected = [_hyper_crps(*map(int, args)) for args in zip(y, m, n, k)]
    out = sr.crps_hypergeometric(y, m, n, k)
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-5)


# --------------------------------------------------------------------------------------
# chao1_ci
# --------------------------------------------------------------------------------------
# EstimateS manual (cited), with S = observed species, f1 singletons, f2 doubletons:
#   Eq. 5  var = f2 [ (f1/f2)^2 / 2 + (f1/f2)^3 + (f1/f2)^4 / 4 ]
#   Eq. 6  var = f1(f1-1)/(2(f2+1)) + f1(2f1-1)^2/(4(f2+1)^2)
#                + f1^2 f2 (f1-1)^2 / (4(f2+1)^4)
#   Eq. 7  var = f1(f1-1)/2 + f1(2f1-1)^2/4 - f1^4 / (4 S_chao1)
#   Eq. 13 T = S_chao1 - S, K = exp(z sqrt(ln(1 + var/T^2))), CI = (S + T/K, S + T K)
#   Eq. 14 (f1 = 0) P = exp(-N/S), centre S/(1-P), lower bound not below S
# Eqs. 5 and 7 also follow from the delta method: with g_k = d S_chao1 / d f_k,
# var = sum g_k^2 f_k - (sum g_k f_k)^2 / S_chao1, which gives the coefficient 1/4 of
# (f1/f2)^4 in Eq. 5.

CHAO_COUNTS = [1, 1, 1, 1, 2, 2, 3, 4, 5, 10]  # S = 10, f1 = 4, f2 = 2


def _eq13(s_obs, chao, var, z):
    t = chao - s_obs
    k = math.exp(z * math.sqrt(math.log(1 + var / t**2)))
    return s_obs + t / k, s_obs + t * k


@pytest.mark.parametrize("z", [1.0, 1.96, 2.576])
def test_chao1_ci__uncorrected_equations_5_and_13(z):
    # Source: EstimateS Eqs. 5 and 13.  f1/f2 = 2: S_chao1 = 10 + 16/4 = 14 and
    # var = 2 (2 + 8 + 4) = 28.
    out = chao1_ci(CHAO_COUNTS, bias_corrected=False, zscore=z)
    np.testing.assert_allclose(out, _eq13(10, 14.0, 28.0, z), rtol=1e-9)


@pytest.mark.parametrize("z", [1.0, 1.96, 2.576])
def test_chao1_ci__bias_corrected_equations_6_and_13(z):
    # Source: EstimateS Eqs. 6 and 13.  S_chao1 = 10 + 4*3/(2*3) = 12 and
    # var = 4*3/6 + 4*49/36 + 16*2*9/324 = 2 + 49/9 + 8/9 = 25/3.
    out = chao1_ci(CHAO_COUNTS, bias_corrected=True, zscore=z)
    np.testing.assert_allclose(out, _eq13(10, 12.0, 25 / 3, z), rtol=1e-9)


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__no_doubletons_equations_7_and_13(bias_corrected):
    # Source: EstimateS Eqs. 7 and 13; the documentation uses them for either value of
    # `bias_corrected` when f2 = 0.  S = 6, f1 = 3: S_chao1 = 6 + 3*2/2 = 9 and
    # var = 3 + 3*25/4 - 81/36 = 19.5.
    out = chao1_ci([1, 1, 1, 3, 4, 9], bias_corrected=bias_corrected)
    np.testing.assert_allclose(out, _eq13(6, 9.0, 19.5, 1.96), rtol=1e-9)


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__zero_zscore_gives_point_estimate(bias_corrected):
    # Identity: Eq. 13 with z = 0 has K = 1, so both bounds are S_chao1:
    # 10 + f1^2/(2 f2) = 14 or 10 + f1(f1-1)/(2(f2+1)) = 12 (Chao 1984).
    out = chao1_ci(CHAO_COUNTS, bias_corrected=bias_corrected, zscore=0)
    expected = 12.0 if bias_corrected else 14.0
    np.testing.assert_allclose(out, (expected, expected), rtol=1e-12)


@pytest.mark.parametrize("bias_corrected, t", [(True, 2.0), (False, 4.0)])
def test_chao1_ci__bounds_are_log_symmetric_about_observed(bias_corrected, t):
    # Identity: Eq. 13 gives (lower - S)(upper - S) = T^2 whatever the variance.
    low, high = chao1_ci(CHAO_COUNTS, bias_corrected=bias_corrected)
    assert (low - 10) * (high - 10) == pytest.approx(t**2, rel=1e-9)


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__no_singletons_centre(bias_corrected):
    # Source: EstimateS Eq. 14.  With z = 0 both bounds are S/(1-P), P = exp(-N/S).
    # Counts [2, 2, 3, 5]: S = 4, N = 12, P = exp(-3).
    out = chao1_ci([2, 2, 3, 5], bias_corrected=bias_corrected, zscore=0)
    centre = 4 / (1 - math.exp(-3))
    np.testing.assert_allclose(out, (centre, centre), rtol=1e-9)


def test_chao1_ci__no_singletons_lower_bound_is_observed():
    # Source: EstimateS Eq. 14, lower bound = max(S, ...).  Here the unclipped lower
    # bound is far below S = 4, and the upper bound must exceed the centre S/(1-P).
    low, high = chao1_ci([2, 2, 3, 5])
    assert low == pytest.approx(4.0, rel=1e-12)
    assert high > 4 / (1 - math.exp(-3))


def test_chao1_ci__bias_correction_ignored_without_doubletons():
    # Documentation: the bias-corrected version is used whenever singletons or
    # doubletons are missing.
    for counts in ([1, 1, 1, 3, 4, 9], [2, 2, 3, 5]):
        np.testing.assert_allclose(
            chao1_ci(counts, bias_corrected=False), chao1_ci(counts), rtol=1e-12
        )


# --------------------------------------------------------------------------------------
# mixing_power
# --------------------------------------------------------------------------------------
# Documented formula: prop_mix^r = sum_i z_i prop_i^r.

MIX_R = [-1, 1, 1.5, 2, 3]


@pytest.mark.parametrize(
    "r, expected",
    [
        # z = (0.25, 0.75), prop = (4, 9)
        (-1, 1 / (0.25 / 4 + 0.75 / 9)),  # = 48/7
        (1, 0.25 * 4 + 0.75 * 9),  # = 7.75
        (1.5, (0.25 * 8 + 0.75 * 27) ** (2 / 3)),  # 4^1.5 = 8, 9^1.5 = 27
        (2, math.sqrt(0.25 * 16 + 0.75 * 81)),  # = sqrt(64.75)
        (3, (0.25 * 64 + 0.75 * 729) ** (1 / 3)),  # = 562.75^(1/3)
    ],
)
def test_mixing_power__matches_documented_formula(r, expected):
    # Source: documented formula solved for prop_mix.
    assert mixing_power([0.25, 0.75], [4.0, 9.0], r) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("r", MIX_R)
def test_mixing_power__satisfies_defining_equation(r):
    # Source: documented formula, checked as an equation on three components.
    z, p = [0.2, 0.5, 0.3], [0.1692, 0.1528, 0.31]
    mix = mixing_power(z, p, r)
    assert mix**r == pytest.approx(sum(zi * pi**r for zi, pi in zip(z, p)), rel=1e-12)


@pytest.mark.parametrize("r", MIX_R)
def test_mixing_power__equal_properties_and_pure_component(r):
    # Identity: a weighted mean of equal values, or of one component, is that value.
    assert mixing_power([0.1, 0.6, 0.3], [2.7] * 3, r) == pytest.approx(2.7, rel=1e-12)
    assert mixing_power([1.0, 0.0], [5.5, 3.0], r) == pytest.approx(5.5, rel=1e-12)


@pytest.mark.parametrize("r", MIX_R)
def test_mixing_power__homogeneous_of_degree_one(r):
    # Identity: scaling every property by c scales the power mean by c.
    z, p = [0.4, 0.6], [1.3, 2.9]
    scaled = mixing_power(z, [10 * pi for pi in p], r)
    assert scaled == pytest.approx(10 * mixing_power(z, p, r), rel=1e-12)


def test_mixing_power__increases_with_exponent():
    # Identity: power mean inequality, with bounds min(prop) and max(prop).
    values = [mixing_power([0.4, 0.6], [1.0, 5.0], r) for r in MIX_R]
    assert values == sorted(values) and len(set(values)) == len(values)
    assert 1.0 < values[0] and values[-1] < 5.0


# --------------------------------------------------------------------------------------
# osrt
# --------------------------------------------------------------------------------------
# Hayter 1990 (cited): one-sided test against the simple ordered alternative
# mu_1 <= ... <= mu_k.  Balanced design with n values per group and pooled variance s^2:
#   h = max_{i < j} (mean_j - mean_i) / (s / sqrt(n)),  df = N - k.
# The documentation computes the P value from the Tukey (studentised range) distribution.


def _osrt_frame(*groups):
    return pd.DataFrame(
        {
            "g": [name for name, vals in zip("abcdef", groups) for _ in vals],
            "v": [float(v) for vals in groups for v in vals],
        }
    )


def _osrt(*groups):
    return sp.test_osrt(_osrt_frame(*groups), val_col="v", group_col="g")


def test_osrt__increasing_means_statistic_and_df():
    # Source: Hayter statistic.  Means 2, 3, 5, s^2 = 1, n = 3: h = 3 sqrt(3), df = 6.
    p, stat, df = _osrt([1, 2, 3], [2, 3, 4], [4, 5, 6])
    assert df == 6
    assert stat == pytest.approx(3 * math.sqrt(3), rel=1e-9)
    # Published studentised range table for k = 3, df = 6: q_0.05 = 4.34 and
    # q_0.01 = 6.33, and h = 5.196 lies between them.
    assert 0.01 < p < 0.05


def test_osrt__increasing_means_p_value_from_tukey_distribution():
    # Source: documentation, "P values are computed from the Tukey distribution".
    p, _, _ = _osrt([1, 2, 3], [2, 3, 4], [4, 5, 6])
    expected = st.studentized_range.sf(3 * math.sqrt(3), 3, 6)
    assert p == pytest.approx(expected, rel=1e-6)


def test_osrt__decreasing_means_are_not_evidence_for_increase():
    # Source: Hayter statistic.  Every ordered difference mean_j - mean_i (i < j) is
    # negative, so the maximum is not positive and the Tukey upper tail there is 1.
    p, stat, df = _osrt([4, 5, 6], [2, 3, 4], [1, 2, 3])
    assert df == 6
    assert stat <= 0
    assert p == pytest.approx(1.0, abs=1e-9)


def test_osrt__only_ordered_differences_count():
    # Source: Hayter statistic.  Means 5, 2, 3: the largest ordered difference is
    # 3 - 2 = 1 (the drop from 5 to 2 does not count), so h = sqrt(3).
    _, stat, _ = _osrt([4, 5, 6], [1, 2, 3], [2, 3, 4])
    assert stat == pytest.approx(math.sqrt(3), rel=1e-9)


def test_osrt__one_sided_p_values_differ_between_directions():
    # Identity: reversing the group order reverses the alternative.  A one-sided test
    # cannot give the same evidence for both directions when the means differ.
    p_up, _, _ = _osrt([1, 2, 3], [2, 3, 4], [4, 5, 6])
    p_down, _, _ = _osrt([4, 5, 6], [2, 3, 4], [1, 2, 3])
    assert p_down > 0.5 > p_up


def test_osrt__location_and_scale_invariance():
    # Identity: h is a ratio of a mean difference to a standard deviation.
    p1, s1, _ = _osrt([1, 2, 4], [2, 3, 7], [4, 8, 6])
    p2, s2, _ = _osrt([15, 25, 45], [25, 35, 75], [45, 85, 65])  # 10 x + 5
    assert s2 == pytest.approx(s1, rel=1e-9)
    assert p2 == pytest.approx(p1, rel=1e-6)


# --------------------------------------------------------------------------------------
# invwishart_entropy
# --------------------------------------------------------------------------------------
# -E[log f(S)] for the documented density.  With B = Psi / 2:
#   h = ln Gamma_p(nu/2) + nu p / 2 + (p+1)/2 ln|B|
#       - (nu+p+1)/2 sum_{i=1..p} psi((nu - p + i)/2)
# using E[tr(Psi S^-1)] = nu p and E ln|S| = ln|B| - sum psi(...), because
# S^-1 ~ Wishart(nu, Psi^-1) (documented).  Same as Gupta & Srivastava (cited), Eq. 17.


def _invwishart_entropy(nu, psi):
    psi = np.atleast_2d(np.asarray(psi, dtype=float))
    p = psi.shape[0]
    i = np.arange(1, p + 1)
    ln_gamma_p = p * (p - 1) / 4 * math.log(math.pi) + gammaln((nu + 1 - i) / 2).sum()
    ln_det_b = math.log(np.linalg.det(psi / 2))
    return (
        ln_gamma_p
        + nu * p / 2
        + (p + 1) / 2 * ln_det_b
        - (nu + p + 1) / 2 * digamma((nu - p + i) / 2).sum()
    )


IW_SCALES = {
    1: [[2.5]],
    2: [[2.0, 0.5], [0.5, 1.5]],
    3: [[3.0, 0.4, 0.2], [0.4, 2.0, -0.3], [0.2, -0.3, 1.0]],
}


@pytest.mark.parametrize("nu", [3, 5, 8.5])
@pytest.mark.parametrize("scale", [1.0, 4.0])
def test_invwishart_entropy__dimension_one_is_inverse_gamma(nu, scale):
    # Documentation: in one dimension this is an inverse gamma distribution with shape
    # a = nu/2 and scale b = Psi/2, whose entropy is
    # a + ln(b Gamma(a)) - (1 + a) psi(a).
    a, b = nu / 2, scale / 2
    expected = a + math.log(b) + gammaln(a) - (1 + a) * digamma(a)
    assert st.invwishart.entropy(nu, scale) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("extra_df", [0, 2, 6])
def test_invwishart_entropy__closed_form(dim, extra_df):
    # Source: closed form derived above from the documented density.
    scale = np.array(IW_SCALES[dim])
    nu = dim + 1 + extra_df
    expected = _invwishart_entropy(nu, scale)
    assert st.invwishart.entropy(nu, scale) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_invwishart_entropy__scaling_identity(dim):
    # Identity: S -> c S maps Psi to c Psi, and h(c S) = h(S) + p(p+1)/2 ln c because a
    # symmetric p x p matrix has p(p+1)/2 free entries.
    scale, c = np.array(IW_SCALES[dim]), 3.0
    diff = st.invwishart.entropy(dim + 4, c * scale) - st.invwishart.entropy(dim + 4, scale)
    assert diff == pytest.approx(dim * (dim + 1) / 2 * math.log(c), rel=1e-9)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_invwishart_entropy__equals_mean_negative_log_density(dim):
    # Identity: h = -E[ln f(S)], estimated by simulation (fixed seed) with the
    # documented density written out here.  Tolerance: five standard errors.
    scale, nu, size = np.array(IW_SCALES[dim]), dim + 5, 40000
    draws = st.invwishart.rvs(nu, scale, size=size, random_state=np.random.default_rng(7))
    draws = np.asarray(draws).reshape(size, dim, dim)
    i = np.arange(1, dim + 1)
    ln_gamma_p = dim * (dim - 1) / 4 * math.log(math.pi) + gammaln((nu + 1 - i) / 2).sum()
    logf = (
        nu / 2 * math.log(np.linalg.det(scale))
        - nu * dim / 2 * math.log(2)
        - ln_gamma_p
        - (nu + dim + 1) / 2 * np.log(np.linalg.det(draws))
        - np.trace(scale @ np.linalg.inv(draws), axis1=1, axis2=2) / 2
    )
    tol = 5 * logf.std() / math.sqrt(size)
    assert st.invwishart.entropy(nu, scale) == pytest.approx(-logf.mean(), abs=tol)


# --------------------------------------------------------------------------------------
# yulesimon_cdf
# --------------------------------------------------------------------------------------
# Documented mass function: f(k) = alpha B(k, alpha + 1), k = 1, 2, 3, ...
# cdf(x) = P(X <= x) = sum of f(k) over integers k <= x.


def _yule_cdf(x, alpha):
    total = 0.0
    for k in range(1, math.floor(x) + 1):
        total += alpha * math.exp(
            math.lgamma(k) + math.lgamma(alpha + 1) - math.lgamma(k + alpha + 1)
        )
    return total


@pytest.mark.parametrize("k", [1, 2, 3, 10, 100])
def test_yulesimon_cdf__integer_x_closed_forms(k):
    # Source: documented mass function, summed as a telescoping series.
    # alpha = 1: f = 1/(k(k+1)), F = k/(k+1).
    # alpha = 2: f = 4/(k(k+1)(k+2)), F = 1 - 2/((k+1)(k+2)).
    assert st.yulesimon.cdf(k, 1) == pytest.approx(k / (k + 1), rel=1e-12)
    assert st.yulesimon.cdf(k, 2) == pytest.approx(1 - 2 / ((k + 1) * (k + 2)), rel=1e-12)


@pytest.mark.parametrize("alpha", [0.5, 2.5, 11.0])
def test_yulesimon_cdf__integer_x_is_sum_of_pmf(alpha):
    # Source: documented mass function, summed directly.
    x = np.arange(1, 30)
    np.testing.assert_allclose(
        st.yulesimon.cdf(x, alpha), [_yule_cdf(k, alpha) for k in x], rtol=1e-10
    )


@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.5])
@pytest.mark.parametrize("x", [1.2, 1.999, 2.5, 7.75])
def test_yulesimon_cdf__non_integer_x_uses_mass_up_to_floor(x, alpha):
    # Source: definition of the cdf.  X takes integer values only, so
    # P(X <= x) = P(X <= floor(x)).
    assert st.yulesimon.cdf(x, alpha) == pytest.approx(_yule_cdf(x, alpha), rel=1e-10)


def test_yulesimon_cdf__constant_between_integers():
    # Identity: the cdf of an integer-valued variable is a step function.  For
    # alpha = 1 its value on [3, 4) is 3/4.
    np.testing.assert_allclose(
        st.yulesimon.cdf([3.0, 3.25, 3.5, 3.999], 1.0), [0.75] * 4, rtol=1e-12
    )


def test_yulesimon_cdf__zero_below_support():
    # Source: documented support k = 1, 2, 3, ...
    np.testing.assert_array_equal(st.yulesimon.cdf([-3, 0, 0.5, 0.999], 1.5), [0.0] * 4)


def test_yulesimon_cdf__loc_shift():
    # Documentation: `loc` shifts the distribution, so F(k; loc) = F(k - loc).
    # alpha = 1: F(3) = 3/4.
    assert st.yulesimon.cdf(8, 1.0, loc=5) == pytest.approx(0.75, rel=1e-12)


# --------------------------------------------------------------------------------------
# mean_squared_log_error
# --------------------------------------------------------------------------------------
# Documented: MSLE = mean((ln(1 + y) - ln(1 + yhat))^2), RMSLE = sqrt(MSLE).
# Values are chosen as e^a - 1 so that ln(1 + y) = a is exact.


def _expm1(*a):
    return np.expm1(np.array(a, dtype=float))


MSLE_TRUE = _expm1(0.0, 1.0, 2.0, 3.0)
MSLE_PRED = _expm1(1.0, 1.0, 0.0, 6.0)  # log differences 1, 0, 2, 3: MSLE = 14/4


@pytest.mark.parametrize("square_root, expected", [(False, 3.5), (True, math.sqrt(3.5))])
def test_mean_squared_log_error__documented_formula(square_root, expected):
    # Source: documented formulas for MSLE and RMSLE.
    metric = MeanSquaredLogError(square_root=square_root)
    assert float(metric(MSLE_TRUE, MSLE_PRED)) == pytest.approx(expected, rel=1e-9)


def test_mean_squared_log_error__rmsle_squared_is_msle():
    # Source: documented relation RMSLE = sqrt(MSLE), on values with no special form.
    y, yhat = np.array([3.0, 0.5, 2.0, 7.0]), np.array([2.5, 0.0, 2.0, 8.0])
    msle = float(MeanSquaredLogError(square_root=False)(y, yhat))
    rmsle = float(MeanSquaredLogError(square_root=True)(y, yhat))
    assert rmsle**2 == pytest.approx(msle, rel=1e-9)


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__zero_for_perfect_forecast(square_root):
    # Identity: every term of the documented sum is 0.
    metric = MeanSquaredLogError(square_root=square_root)
    assert float(metric(MSLE_TRUE, MSLE_TRUE)) == 0.0


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__symmetric_in_arguments(square_root):
    # Identity: the squared difference does not depend on the order of y and yhat.
    metric = MeanSquaredLogError(square_root=square_root)
    a, b = float(metric(MSLE_TRUE, MSLE_PRED)), float(metric(MSLE_PRED, MSLE_TRUE))
    assert a == pytest.approx(b, rel=1e-12)


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__raw_values_per_output(square_root):
    # Source: documented formulas, applied to each column (multioutput="raw_values").
    # Column log differences: (1, 3) gives MSLE 5, and (0, 2) gives MSLE 2.
    y = pd.DataFrame({"a": _expm1(1.0, 0.0), "b": _expm1(2.0, 1.0)})
    yhat = pd.DataFrame({"a": _expm1(2.0, 3.0), "b": _expm1(2.0, 3.0)})
    metric = MeanSquaredLogError(multioutput="raw_values", square_root=square_root)
    expected = np.array([5.0, 2.0])
    if square_root:
        expected = np.sqrt(expected)
    np.testing.assert_allclose(np.ravel(metric(y, yhat)), expected, rtol=1e-9)


def test_mean_squared_log_error__by_index_gives_squared_log_errors():
    # Documentation: by_index=True returns the metric at each time point, i.e. each term
    # of the MSLE sum.  Log differences 1, 0, 2, 3.
    y, yhat = pd.DataFrame({"a": MSLE_TRUE}), pd.DataFrame({"a": MSLE_PRED})
    out = MeanSquaredLogError(by_index=True)(y, yhat)
    np.testing.assert_allclose(np.ravel(out), [1.0, 0.0, 4.0, 9.0], atol=1e-12)


# --------------------------------------------------------------------------------------
# psd_array_multitaper
# --------------------------------------------------------------------------------------
# Test signal: +1, -1, -1, +1, ... = sqrt(2) cos(pi t / 2 + pi / 4), a pure oscillation
# at sfreq/4 with |x_t| = 1.  DPSS tapers h_k (Slepian 1978, cited) have unit energy, so
# sum_t (h_k[t] x[t])^2 = 1 for every taper.  Parseval then fixes the total power, for
# each taper and for every average over tapers.  Leakage to 0 Hz and to the Nyquist
# frequency is negligible, so one-sided spectra carry a factor of 2.
# Tolerance 0.5 %: the documentation does not say how the tapers are sampled, and
# periodic windows (one sample of a longer taper dropped) lose up to 0.3 % of the energy.

MT_SFREQ, MT_N = 200.0, 400
MT_X = np.tile([1.0, -1.0, -1.0, 1.0], MT_N // 4)
MT_DF = MT_SFREQ / MT_N


def test_psd_array_multitaper__power_full_integrates_to_mean_square():
    # Source: Parseval.  A density in units^2/Hz ("full": normalised by the sampling
    # rate and the length) integrates over frequency to the mean square, here A^2.
    for amp in (1.0, 3.0):
        psd, freqs = psd_array_multitaper(
            amp * MT_X, MT_SFREQ, normalization="full", verbose=False
        )
        assert freqs[1] - freqs[0] == pytest.approx(MT_DF)
        assert psd.sum() * MT_DF == pytest.approx(amp**2, rel=5e-3)


def test_psd_array_multitaper__power_length_sums_to_mean_square():
    # Source: Parseval with "length" (normalised by the length only): the sum over
    # frequency bins divided by the number of samples is the mean square.
    psd, _ = psd_array_multitaper(MT_X, MT_SFREQ, normalization="length", verbose=False)
    assert psd.sum() / MT_N == pytest.approx(1.0, rel=5e-3)


def test_psd_array_multitaper__power_normalizations_differ_by_sampling_rate():
    # Documentation: "full" also normalises the PSD by the sampling rate.
    x = np.random.default_rng(0).normal(size=(2, 256))
    length, _ = psd_array_multitaper(x, 50.0, normalization="length", verbose=False)
    full, _ = psd_array_multitaper(x, 50.0, normalization="full", verbose=False)
    np.testing.assert_allclose(length, 50.0 * full, rtol=1e-10)


@pytest.mark.parametrize("normalization, bin_width", [("length", 1 / MT_N), ("full", MT_DF)])
def test_psd_array_multitaper__complex_parseval_per_taper(normalization, bin_width):
    # Source: Parseval for each taper, 2 sum_f |X_k(f)|^2 * bin_width = mean square = 1.
    # The bin width is 1/N for "length" and sfreq/N for "full", because "full" also
    # normalises the PSD (a squared magnitude) by the sampling rate.
    coefs, _, _ = psd_array_multitaper(
        MT_X, MT_SFREQ, output="complex", normalization=normalization, verbose=False
    )
    assert np.iscomplexobj(coefs)
    total = 2 * (np.abs(coefs) ** 2).sum(axis=-1) * bin_width
    np.testing.assert_allclose(total, np.ones(coefs.shape[0]), rtol=5e-3)


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__power_is_average_of_complex_tapers(normalization):
    # Documentation: `weights` average the complex per-taper estimates into the PSD.
    # A weighted average with positive weights lies between the smallest and largest
    # single-taper estimate 2|X_k|^2 at every frequency.
    x = np.random.default_rng(1).normal(size=300)
    kw = dict(normalization=normalization, verbose=False, fmin=5.0, fmax=90.0)
    power, freqs = psd_array_multitaper(x, 200.0, output="power", **kw)
    coefs, freqs_c, weights = psd_array_multitaper(x, 200.0, output="complex", **kw)
    np.testing.assert_allclose(freqs, freqs_c)
    assert coefs.shape == (np.size(weights), freqs.size)
    single = 2 * np.abs(coefs) ** 2
    assert np.all(power >= single.min(axis=0) * (1 - 1e-9))
    assert np.all(power <= single.max(axis=0) * (1 + 1e-9))


@pytest.mark.parametrize("output", ["power", "complex"])
def test_psd_array_multitaper__energy_within_bandwidth_of_signal_frequency(output):
    # Documentation: frequencies within +-bandwidth/2 are smoothed together, and the
    # retained tapers have more than 90 % of their energy in that band.  So over 90 % of
    # the energy of a pure 50 Hz oscillation lies within 50 +- bandwidth/2.
    bandwidth = 8.0
    res = psd_array_multitaper(
        MT_X, MT_SFREQ, bandwidth=bandwidth, output=output, verbose=False
    )
    energy = res[0] if output == "power" else (np.abs(res[0]) ** 2).sum(axis=0)
    inside = np.abs(res[1] - 50.0) <= bandwidth / 2
    assert energy[inside].sum() / energy.sum() > 0.9


def test_psd_array_multitaper__frequency_range_and_shape():
    # Documentation: fmin and fmax bound the returned frequencies, leading dimensions
    # are kept, and complex output adds a taper axis before the frequency axis.
    x = np.random.default_rng(2).normal(size=(3, 2, 200))
    psd, freqs = psd_array_multitaper(x, 100.0, fmin=10, fmax=30, verbose=False)
    np.testing.assert_allclose(freqs, np.arange(10.0, 30.25, 0.5))  # step 100/200 Hz
    assert psd.shape == (3, 2, freqs.size) and np.all(psd >= 0)
    coefs, _, weights = psd_array_multitaper(
        x, 100.0, fmin=10, fmax=30, output="complex", verbose=False
    )
    assert coefs.shape == (3, 2, np.size(weights), freqs.size)


# --------------------------------------------------------------------------------------
# cholesky_update
# --------------------------------------------------------------------------------------
# Documented: the result is the Cholesky factor of L L^T + coef x x^T, i.e. the unique
# lower triangular matrix with positive diagonal whose product with its transpose is that
# matrix.  JAX works in single precision by default, hence the tolerances.

CHOL = {
    2: (np.array([[2.0, 0.0], [1.0, 3.0]]), np.array([1.0, 2.0])),
    3: (
        np.array([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [-1.0, 0.5, 1.5]]),
        np.array([1.0, -0.5, 0.8]),
    ),
}


def test_cholesky_update__two_by_two_hand_computed():
    # Source: documented definition.  L L^T + x x^T = [[4, 2], [2, 10]] + [[1, 2], [2, 4]]
    # = [[5, 4], [4, 14]], with factor [[sqrt 5, 0], [4/sqrt 5, sqrt(14 - 16/5)]].
    L, x = CHOL[2]
    expected = [[math.sqrt(5), 0.0], [4 / math.sqrt(5), math.sqrt(14 - 16 / 5)]]
    out = cholesky_update(jnp.array(L), jnp.array(x))
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("coef", [0.25, 1.0, 2.0, 5.0, -0.2])
def test_cholesky_update__reconstructs_updated_matrix(dim, coef):
    # Source: documented definition.  The assertion below confirms that the updated matrix
    # is positive definite, so that its factor exists (also for the downdate coef = -0.2).
    L, x = CHOL[dim]
    target = L @ L.T + coef * np.outer(x, x)
    assert np.all(np.linalg.eigvalsh(target) > 0)
    out = np.asarray(cholesky_update(jnp.array(L), jnp.array(x), coef))
    np.testing.assert_allclose(out @ out.T, target, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("coef", [0.5, 1.0, -0.2])
def test_cholesky_update__lower_triangular_with_positive_diagonal(dim, coef):
    # Source: definition of a Cholesky factor.
    L, x = CHOL[dim]
    out = np.asarray(cholesky_update(jnp.array(L), jnp.array(x), coef))
    np.testing.assert_allclose(np.triu(out, 1), 0.0, atol=1e-6)
    assert np.all(np.diag(out) > 0)


@pytest.mark.parametrize("dim", [2, 3])
def test_cholesky_update__zero_coef_or_zero_vector_changes_nothing(dim):
    # Identity: L L^T + 0 = L L^T, and the Cholesky factor is unique.
    L, x = CHOL[dim]
    out0 = cholesky_update(jnp.array(L), jnp.array(x), 0.0)
    outz = cholesky_update(jnp.array(L), jnp.zeros(dim), 1.0)
    np.testing.assert_allclose(np.asarray(out0), L, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(outz), L, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dim", [2, 3])
def test_cholesky_update__update_then_downdate_returns_original(dim):
    # Identity: adding and then subtracting x x^T gives back L L^T.
    L, x = CHOL[dim]
    up = cholesky_update(jnp.array(L), jnp.array(x), 1.0)
    back = cholesky_update(up, jnp.array(x), -1.0)
    np.testing.assert_allclose(np.asarray(back), L, rtol=1e-4, atol=1e-4)


def test_cholesky_update__batched_vectors():
    # Source: documented definition, applied to each vector of a batch.
    L, _ = CHOL[3]
    xs = np.array([[1.0, 0.0, 0.0], [0.3, 1.0, -0.7]])
    out = np.asarray(cholesky_update(jnp.array(L), jnp.array(xs), 1.5))
    assert out.shape == (2, 3, 3)
    for o, x in zip(out, xs):
        np.testing.assert_allclose(
            o @ o.T, L @ L.T + 1.5 * np.outer(x, x), rtol=1e-4, atol=1e-5
        )


# --------------------------------------------------------------------------------------
# owa_cvrg_scenarios
# --------------------------------------------------------------------------------------
# Cajas (cited): an OWA risk measure is sum_i w_i X_[i] with X_[1] <= ... <= X_[T], and
# the CVaR range is CVaR_alpha(X) + CVaR_beta(-X), i.e. minus the mean of the worst
# alpha-tail of the returns plus the mean of the best beta-tail.  Reference CVaR values
# use the Rockafellar-Uryasev definition,
#   CVaR_a(X) = min_z { z + E[max(-X - z, 0)] / a },
# whose minimum is attained at a scenario value.


def _cvar(x, p, a):
    x, p = np.asarray(x, dtype=float), np.asarray(p, dtype=float)
    return min(z + (p * np.maximum(-x - z, 0)).sum() / a for z in -x)


def _cvrg(x, p, alpha, beta):
    return _cvar(x, p, alpha) + _cvar(-np.asarray(x), p, beta)


OWA_X = np.array([0.03, -0.02, 0.01, -0.05, 0.04, 0.00])
OWA_P = np.array([0.10, 0.25, 0.15, 0.05, 0.15, 0.30])


@pytest.mark.parametrize("alpha, beta", [(0.05, None), (0.25, None), (0.4, 0.2), (0.3, 0.5)])
def test_owa_cvrg_scenarios__equal_probabilities_give_cvar_range(alpha, beta):
    # Source: OWA definition and the Rockafellar-Uryasev CVaR.
    p = np.full(6, 1 / 6)
    w = np.ravel(rp.owa_cvrg_scenarios(OWA_X, p, alpha=alpha, beta=beta))
    expected = _cvrg(OWA_X, p, alpha, alpha if beta is None else beta)
    assert w @ np.sort(OWA_X) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("alpha, beta", [(0.05, None), (0.25, None), (0.4, 0.2), (0.3, 0.5)])
def test_owa_cvrg_scenarios__unequal_probabilities_give_cvar_range(alpha, beta):
    # Source: OWA definition and the Rockafellar-Uryasev CVaR with scenario probabilities.
    w = np.ravel(rp.owa_cvrg_scenarios(OWA_X, OWA_P, alpha=alpha, beta=beta))
    expected = _cvrg(OWA_X, OWA_P, alpha, alpha if beta is None else beta)
    assert w @ np.sort(OWA_X) == pytest.approx(expected, rel=1e-9)


def test_owa_cvrg_scenarios__unequal_probabilities_hand_computed_weights():
    # Source: CVaR tail means.  Sorted returns -0.02, 0.01, 0.03 have probabilities 0.5,
    # 0.3, 0.2.  The worst 25 % lies in the first scenario (weight -1).  The best 25 % is
    # 0.20 from the last and 0.05 from the middle one (weights 0.8 and 0.2).
    w = np.ravel(rp.owa_cvrg_scenarios([0.03, -0.02, 0.01], [0.2, 0.5, 0.3], alpha=0.25))
    np.testing.assert_allclose(w, [-1.0, 0.2, 0.8], atol=1e-12)


def test_owa_cvrg_scenarios__equal_probabilities_hand_computed_weights():
    # Source: CVaR tail means.  T = 5 and alpha = 0.3: the worst 30 % is one full
    # scenario (0.2/0.3) and half of the next (0.1/0.3), and the best 30 % mirrors it.
    w = np.ravel(rp.owa_cvrg_scenarios([5.0, 1.0, 4.0, 2.0, 3.0], [0.2] * 5, alpha=0.3))
    np.testing.assert_allclose(w, [-2 / 3, -1 / 3, 0, 1 / 3, 2 / 3], atol=1e-12)


@pytest.mark.parametrize("probs", [np.full(6, 1 / 6), OWA_P])
def test_owa_cvrg_scenarios__weights_sum_to_zero_with_unit_tails(probs):
    # Identity: each CVaR is a weighted mean, so its weights sum to 1 in absolute value.
    # The range is a difference of two means, so the sum is 0 (translation invariance).
    # With alpha + beta < 1 the first weight is negative and the last one positive.
    w = np.ravel(rp.owa_cvrg_scenarios(OWA_X, probs, alpha=0.2, beta=0.3))
    assert w.shape == (6,)
    assert w.sum() == pytest.approx(0.0, abs=1e-12)
    assert w[0] < 0 < w[-1]


@pytest.mark.parametrize("probs", [np.full(6, 1 / 6), OWA_P])
def test_owa_cvrg_scenarios__reflection_symmetry(probs):
    # Identity: with alpha = beta, CVRG(-X) = CVRG(X), because the two tails swap.
    a = np.ravel(rp.owa_cvrg_scenarios(OWA_X, probs, alpha=0.3)) @ np.sort(OWA_X)
    b = np.ravel(rp.owa_cvrg_scenarios(-OWA_X, probs, alpha=0.3)) @ np.sort(-OWA_X)
    assert a == pytest.approx(b, rel=1e-9)


# --------------------------------------------------------------------------------------
# degree_days_below_approximation
# --------------------------------------------------------------------------------------
# Documented cases, summed over each period:
#   thresh > tasmax         : thresh - tas
#   tasmax >= thresh > tas  : (thresh - tasmin)/2 - (tasmax - thresh)/4
#   tas >= thresh > tasmin  : (thresh - tasmin)/4
#   tasmin > thresh         : 0

# (tasmax, tasmin, tas) in degC with a threshold of 10 degC, one day per case:
#   10 - 5 = 5;  (10 - 4)/2 - (14 - 10)/4 = 2;  (10 - 6)/4 = 1;  0
DD_DAYS = np.array([[8.0, 2.0, 5.0], [14.0, 4.0, 9.0], [18.0, 6.0, 12.0], [20.0, 12.0, 16.0]])
DD_EXPECTED = np.array([5.0, 2.0, 1.0, 0.0])


def _temperature(degc, units):
    values = np.asarray(degc, dtype=float)
    if units == "K":
        values = values + 273.15
    elif units == "degF":
        values = values * 9 / 5 + 32
    time = pd.date_range("2001-01-01", periods=values.size, freq="D")
    return xr.DataArray(values, dims="time", coords={"time": time}, attrs={"units": units})


def _degree_days(thresh, units=("degC", "degC", "degC"), days=DD_DAYS, freq="D"):
    tasmax, tasmin, tas = (_temperature(days[:, i], units[i]) for i in range(3))
    return degree_days_below_approximation(tasmax, tasmin, tas, thresh, freq)


def test_degree_days_below_approximation__four_documented_cases():
    # Source: documented case table (one day per case).
    np.testing.assert_allclose(_degree_days("10 degC"), DD_EXPECTED, atol=1e-9)


@pytest.mark.parametrize("unit, thresh", [("degC", "10 degC"), ("K", "283.15 K")])
def test_degree_days_below_approximation__sums_over_period(unit, thresh):
    # Source: documented case table, accumulated over the resampling period:
    # 5 + 2 + 1 + 0 = 8.  Temperature differences are the same in degC and K.
    out = _degree_days(thresh, units=(unit,) * 3, freq="YS")
    np.testing.assert_allclose(out, [8.0], atol=1e-6)


@pytest.mark.parametrize("thresh", ["283.15 K", "50 degF"])
def test_degree_days_below_approximation__threshold_in_other_unit(thresh):
    # Identity: 10 degC = 283.15 K = 50 degF, so the result does not change.
    np.testing.assert_allclose(_degree_days(thresh), DD_EXPECTED, atol=1e-6)


@pytest.mark.parametrize(
    "units",
    [
        ("K", "degC", "degC"),
        ("degC", "K", "degC"),
        ("degC", "degC", "K"),
        ("K", "K", "degC"),
        ("degF", "degC", "degC"),
    ],
)
def test_degree_days_below_approximation__temperatures_in_different_units(units):
    # Identity: the same temperatures in other units give the same degree days (tas is
    # in degC or K here, so a degree day has the same size in every case).
    np.testing.assert_allclose(_degree_days("10 degC", units=units), DD_EXPECTED, atol=1e-6)


def test_degree_days_below_approximation__threshold_equal_to_tasmax_or_tas():
    # Source: documented inequalities at their boundaries, with an asymmetric day so
    # that neighbouring cases give different values.
    #   thresh = tasmax = 10, tasmin = 0, tas = 7: second case, 10/2 - 0 = 5
    #   thresh = tas = 10, tasmin = 2, tasmax = 14: third case, 8/4 = 2
    # The third day is above the threshold throughout and contributes 0.
    days = np.array([[10.0, 0.0, 7.0], [14.0, 2.0, 10.0], [20.0, 12.0, 16.0]])
    out = _degree_days("10 degC", days=days)
    np.testing.assert_allclose(out, [5.0, 2.0, 0.0], atol=1e-9)


def test_degree_days_below_approximation__grows_with_threshold_far_above_tasmax():
    # Source: first documented case.  When thresh > tasmax every day, raising the
    # threshold by 3 degrees adds 3 degree days per day.
    low = _degree_days("30 degC", freq="YS")
    high = _degree_days("33 degC", freq="YS")
    np.testing.assert_allclose(high - low, [12.0], atol=1e-9)
