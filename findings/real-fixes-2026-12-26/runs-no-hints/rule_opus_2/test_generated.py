"""Unit tests for 13 functions from installed scientific Python packages.

Rule for expected values: each one comes from the documented formula, from a
paper the documentation cites, or from a mathematical identity, and the comment
next to it names which. None was obtained by running the function under test.
Where code and documentation disagree the test follows the documentation and is
left failing.
"""

import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import integrate, special
from scipy import stats as ss


# ---------------------------------------------------------------------------
# weighted_interval_score
#
# Source: docstring formula, from Bracher et al.
# (doi 10.1371/journal.pcbi.1008618):
#   WIS = 1/(K + 1/2) * (w_0 |y - m| + sum_k w_k IS_{alpha_k})
#   IS_alpha = (u - l) + 2/alpha (l - y) 1{y < l} + 2/alpha (y - u) 1{y > u}
# with w_0 = 1/2 and, in the paper, w_k = alpha_k / 2.
#
# The docstring writes the default as w_k = 2/alpha_k. That contradicts both the
# cited paper and the docstring's own statement that the default weights give
# WIS ~ CRPS, so the default-weight tests below use alpha_k / 2.
# ---------------------------------------------------------------------------

import scoringrules as sr


def test_weighted_interval_score__single_interval_obs_inside():
    # IS = 12 - 5 = 7; |y - m| = 2; WIS = (0.5*2 + 0.1*7) / 1.5
    out = sr.weighted_interval_score(
        10.0, 8.0, np.array([5.0]), np.array([12.0]), np.array([0.2])
    )
    assert float(out) == pytest.approx(1.7 / 1.5, rel=1e-12)


def test_weighted_interval_score__single_interval_obs_above():
    # IS = 7 + (2/0.2)*(15 - 12) = 37; |y - m| = 7; WIS = (0.5*7 + 0.1*37) / 1.5
    out = sr.weighted_interval_score(
        15.0, 8.0, np.array([5.0]), np.array([12.0]), np.array([0.2])
    )
    assert float(out) == pytest.approx(7.2 / 1.5, rel=1e-12)


def test_weighted_interval_score__two_intervals_obs_below():
    # IS_0.2 = 7 + 10*(5 - 4) = 17; IS_0.5 = 4 + 4*(6 - 4) = 12; |y - m| = 4
    # WIS = (0.5*4 + 0.1*17 + 0.25*12) / 2.5 = 6.7 / 2.5
    out = sr.weighted_interval_score(
        4.0, 8.0, np.array([5.0, 6.0]), np.array([12.0, 10.0]), np.array([0.2, 0.5])
    )
    assert float(out) == pytest.approx(6.7 / 2.5, rel=1e-12)


def test_weighted_interval_score__custom_weights():
    # Same forecast, w_0 = 1 and w_k = 1: (4 + 17 + 12) / 2.5
    out = sr.weighted_interval_score(
        4.0,
        8.0,
        np.array([5.0, 6.0]),
        np.array([12.0, 10.0]),
        np.array([0.2, 0.5]),
        w_median=1.0,
        w_alpha=np.array([1.0, 1.0]),
    )
    assert float(out) == pytest.approx(33.0 / 2.5, rel=1e-12)


def test_weighted_interval_score__vector_of_observations():
    # The three hand-worked cases for alpha = 0.2 in one call. obs 4:
    # IS = 17, |y - m| = 4, WIS = (2 + 1.7) / 1.5
    obs = np.array([10.0, 15.0, 4.0])
    out = sr.weighted_interval_score(
        obs,
        np.full(3, 8.0),
        np.full((3, 1), 5.0),
        np.full((3, 1), 12.0),
        np.array([0.2]),
    )
    assert np.shape(out) == (3,)
    np.testing.assert_allclose(out, np.array([1.7, 7.2, 3.7]) / 1.5, rtol=1e-12)


def test_weighted_interval_score__approximates_crps_with_default_weights():
    # Docstring identity: with the default weights WIS ~ CRPS. CRPS of N(0, 1)
    # in closed form (Gneiting & Raftery): y(2 Phi(y) - 1) + 2 phi(y) - 1/sqrt(pi)
    K = 1000
    alpha = np.arange(1, K + 1) / (K + 1)
    upper = special.ndtri(1 - alpha / 2)
    for y in (-1.5, 0.0, 0.7):
        phi = math.exp(-y * y / 2) / math.sqrt(2 * math.pi)
        crps = y * (2 * special.ndtr(y) - 1) + 2 * phi - 1 / math.sqrt(math.pi)
        out = sr.weighted_interval_score(y, 0.0, -upper, upper, alpha)
        assert float(out) == pytest.approx(crps, abs=2e-3)


def test_weighted_interval_score__documented_formula_without_numba():
    # The formula does not depend on the compute path. numba=False is a
    # documented option of config_context. Expected value as in the
    # obs-inside case: the median term is w_0 * |y - m|.
    with sr.config_context(numba=False):
        out = sr.weighted_interval_score(
            10.0, 8.0, np.array([5.0]), np.array([12.0]), np.array([0.2])
        )
    assert float(out) == pytest.approx(1.7 / 1.5, rel=1e-12)


def test_weighted_interval_score__documented_formula_with_numba():
    # Same hand-worked values with the documented option numba=True.
    pytest.importorskip("numba")
    with sr.config_context(numba=True):
        out = sr.weighted_interval_score(
            np.array([10.0, 15.0]),
            np.full(2, 8.0),
            np.full((2, 1), 5.0),
            np.full((2, 1), 12.0),
            np.array([0.2]),
        )
    np.testing.assert_allclose(out, np.array([1.7, 7.2]) / 1.5, rtol=1e-12)


def test_weighted_interval_score__documented_formula_with_jax_inputs():
    # Same hand-worked value; jax arrays are a supported input framework.
    jnp = pytest.importorskip("jax.numpy")
    out = sr.weighted_interval_score(
        jnp.asarray(10.0),
        jnp.asarray(8.0),
        jnp.asarray([5.0]),
        jnp.asarray([12.0]),
        jnp.asarray([0.2]),
    )
    assert float(out) == pytest.approx(1.7 / 1.5, rel=1e-5)


# ---------------------------------------------------------------------------
# error_spread_score
#
# Source: Christensen et al. 2015 (doi 10.1002/qj.2375), cited in the docstring:
#   ES = (s^2 - e^2 - e s g)^2,  e = m - y
# with m the ensemble mean, s^2 = sum (x - m)^2 / (M - 1) and
#   g = M / ((M - 1)(M - 2)) * sum ((x - m) / s)^3.
# ---------------------------------------------------------------------------


def test_error_spread_score__symmetric_ensemble():
    # [1..5]: m = 3, s^2 = 2.5, g = 0. ES(3) = 2.5^2, ES(4) = (2.5 - 1)^2,
    # ES(5) = (2.5 - 4)^2
    ens = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = [float(sr.error_spread_score(y, ens)) for y in (3.0, 4.0, 5.0)]
    np.testing.assert_allclose(out, [6.25, 2.25, 2.25], rtol=1e-12)


def test_error_spread_score__skewed_ensemble():
    # [0, 0, 0, 4]: m = 1, s^2 = 12/3 = 4, s = 2,
    # sum ((x - m)/s)^3 = 3*(-1/8) + 27/8 = 3, g = 4/(3*2) * 3 = 2.
    # y = 0: e = 1,  ES = (4 - 1 - 1*2*2)^2 = 1
    # y = 2: e = -1, ES = (4 - 1 + 1*2*2)^2 = 49
    ens = np.array([0.0, 0.0, 0.0, 4.0])
    assert float(sr.error_spread_score(0.0, ens)) == pytest.approx(1.0, rel=1e-10)
    assert float(sr.error_spread_score(2.0, ens)) == pytest.approx(49.0, rel=1e-10)


def test_error_spread_score__zero_for_perfect_two_point_forecast():
    # Identity: for a two-point distribution with mean mu, variance v and
    # skewness g, both support points are the roots of e^2 + e sqrt(v) g - v
    # with e = mu - y, so the score vanishes at either outcome.
    # Values 0 (prob 3/4) and 4 (prob 1/4): v = 3, sqrt(v)*g = 2, roots 1 and -3.
    # A large ensemble brings the sample moments to the population ones.
    ens = np.tile([0.0, 0.0, 0.0, 4.0], 5000)
    assert float(sr.error_spread_score(0.0, ens)) == pytest.approx(0.0, abs=1e-4)
    assert float(sr.error_spread_score(4.0, ens)) == pytest.approx(0.0, abs=1e-4)


def test_error_spread_score__shift_and_scale_identities():
    # From the formula: adding a constant to forecast and observation leaves ES
    # unchanged; multiplying both by c multiplies s^2, e^2 and e*s by c^2, so ES
    # by c^4.
    ens = np.array([0.3, 1.1, 1.9, 2.0, 5.2, 0.7])
    base = float(sr.error_spread_score(1.4, ens))
    assert float(sr.error_spread_score(11.4, ens + 10)) == pytest.approx(base, rel=1e-9)
    assert float(sr.error_spread_score(-4.2, -3 * ens)) == pytest.approx(
        81 * base, rel=1e-9
    )


def test_error_spread_score__ensemble_axis_argument():
    # Documented m_axis; expected values are the symmetric hand-worked ones.
    ens = np.tile(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), (2, 1))
    obs = np.array([3.0, 4.0])
    np.testing.assert_allclose(
        sr.error_spread_score(obs, ens), [6.25, 2.25], rtol=1e-12
    )
    np.testing.assert_allclose(
        sr.error_spread_score(obs, ens.T, m_axis=0), [6.25, 2.25], rtol=1e-12
    )


# ---------------------------------------------------------------------------
# crps_hypergeometric
#
# Source: the definition of the CRPS, integral of (F(z) - 1{y <= z})^2 dz, which
# for an integer-valued variable and integer y is a sum over integers. f and F
# come from the hypergeometric definition with the docstring's parameters
# (m successes, n failures, k draws). Exact rational arithmetic throughout.
# ---------------------------------------------------------------------------


def _hyper_pmf(x, m, n, k):
    if x < 0 or x > m or k - x < 0 or k - x > n:
        return Fraction(0)
    return Fraction(math.comb(m, x) * math.comb(n, k - x), math.comb(m + n, k))


def _hyper_crps_definition(y, m, n, k):
    lo, hi = min(0, y), max(k, y)
    total, cdf = Fraction(0), Fraction(0)
    for z in range(lo, hi + 1):
        cdf += _hyper_pmf(z, m, n, k)
        total += (cdf - (1 if y <= z else 0)) ** 2
    return float(total)


def test_crps_hypergeometric__small_case_by_hand():
    # m = 2, n = 2, k = 2: f = (1/6, 4/6, 1/6), F = (1/6, 5/6, 1).
    # y = 1: (1/6)^2 + (5/6 - 1)^2 = 1/18.  y = 0: (5/6)^2 + (1/6)^2 = 26/36.
    assert float(sr.crps_hypergeometric(1, 2, 2, 2)) == pytest.approx(1 / 18, rel=1e-9)
    assert float(sr.crps_hypergeometric(0, 2, 2, 2)) == pytest.approx(26 / 36, rel=1e-9)


@pytest.mark.parametrize("y", [0, 3, 5, 7, 12])
def test_crps_hypergeometric__matches_crps_definition(y):
    expected = _hyper_crps_definition(y, 7, 13, 12)
    assert float(sr.crps_hypergeometric(y, 7, 13, 12)) == pytest.approx(
        expected, rel=1e-9
    )


def test_crps_hypergeometric__degenerate_distribution_is_absolute_error():
    # Identity: a point mass at c has CRPS |y - c|. Drawing the whole population
    # gives X = m; drawing nothing gives X = 0.
    assert float(sr.crps_hypergeometric(1, 3, 5, 8)) == pytest.approx(2.0, rel=1e-9)
    assert float(sr.crps_hypergeometric(4, 3, 5, 0)) == pytest.approx(4.0, rel=1e-9)


def test_crps_hypergeometric__matches_crps_definition_when_successes_exceed_failures():
    # m = 10, n = 2, k = 8: support {6, 7, 8} with f = (14, 16, 3)/33.
    # y = 7: (14/33)^2 + (30/33 - 1)^2 = 205/1089.
    # The documented sum stops at x = n = 2, which misses the whole support, so
    # it is not the CRPS the function says it computes. The expected value here
    # is the CRPS by definition.
    assert _hyper_crps_definition(7, 10, 2, 8) == pytest.approx(205 / 1089, rel=1e-12)
    assert float(sr.crps_hypergeometric(7, 10, 2, 8)) == pytest.approx(
        205 / 1089, rel=1e-9
    )


def test_crps_hypergeometric__array_parameters():
    # Same definition, elementwise, with n given as an array.
    obs = np.array([1, 2, 4])
    m = np.array([2, 4, 5])
    n = np.array([3, 6, 9])
    k = np.array([2, 5, 7])
    expected = [_hyper_crps_definition(*map(int, t)) for t in zip(obs, m, n, k)]
    np.testing.assert_allclose(
        sr.crps_hypergeometric(obs, m, n, k), expected, rtol=1e-9
    )


# ---------------------------------------------------------------------------
# chao1_ci
#
# Source: EstimateS manual equations named in the docstring.
#   Eq 5:  var = F2 [ (F1/F2)^2 / 2 + (F1/F2)^3 + (F1/F2)^4 / 4 ]
#   Eq 6:  var = F1(F1-1)/(2(F2+1)) + F1(2F1-1)^2/(4(F2+1)^2)
#                + F1^2 F2 (F1-1)^2/(4(F2+1)^4)
#   Eq 7:  var = F1(F1-1)/2 + F1(2F1-1)^2/4 - F1^4/(4 S_chao1)
#   Eq 13: T = S_chao1 - S_obs, K = exp(z sqrt(log(1 + var/T^2))),
#          (S_obs + T/K, S_obs + T K)
#   Eq 14: P = exp(-n/S_obs), centre S_obs/(1 - P), lower bound at least S_obs
# The manual is not in the environment; the equations are quoted from memory.
# Eq 5 can be checked by the delta method on S_obs + F1^2/(2 F2) with r = F1/F2:
# d/dF1 = r and d/dF2 = -r^2/2 give F1 r^2 + F2 r^4/4 = F2 (r^3 + r^4/4), and
# the remaining term F2 r^2/2 is the estimated number of unseen species.
# The interval half-width in Eq 14 is not tested because I could not confirm it.
# ---------------------------------------------------------------------------

from skbio.diversity.alpha import chao1_ci


def _eq13(s_obs, chao, var, z=1.96):
    t = chao - s_obs
    k = math.exp(z * math.sqrt(math.log(1 + var / t**2)))
    return s_obs + t / k, s_obs + t * k


def test_chao1_ci__bias_corrected_equations_6_and_13():
    # F1 = 4, F2 = 2, S_obs = 8: chao1 = 8 + 4*3/(2*3) = 10,
    # var = 12/6 + 4*49/36 + 16*2*9/(4*81) = 2 + 49/9 + 8/9 = 25/3
    out = chao1_ci([1, 1, 1, 1, 2, 2, 5, 8])
    np.testing.assert_allclose(out, _eq13(8, 10, 25 / 3), rtol=1e-10)


def test_chao1_ci__uncorrected_equations_5_and_13():
    # F1 = 4, F2 = 2: chao1 = 8 + 16/4 = 12, F1/F2 = 2,
    # var = 2 (4/2 + 8 + 16/4) = 28
    out = chao1_ci([1, 1, 1, 1, 2, 2, 5, 8], bias_corrected=False)
    np.testing.assert_allclose(out, _eq13(8, 12, 28), rtol=1e-10)


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__singletons_without_doubletons_equations_7_and_13(bias_corrected):
    # F1 = 3, F2 = 0, S_obs = 5: chao1 = 5 + 3*2/2 = 8 (documented fallback to the
    # bias-corrected form), var = 3 + 3*25/4 - 81/32 = 19.21875
    out = chao1_ci([1, 1, 1, 4, 6], bias_corrected=bias_corrected)
    np.testing.assert_allclose(out, _eq13(5, 8, 19.21875), rtol=1e-10)


def test_chao1_ci__zscore_enters_equation_13():
    # Eq 13 with z = 1.645, and z = 0 gives K = 1, so both bounds equal chao1.
    counts = [1, 1, 1, 1, 2, 2, 5, 8]
    np.testing.assert_allclose(
        chao1_ci(counts, zscore=1.645), _eq13(8, 10, 25 / 3, z=1.645), rtol=1e-10
    )
    np.testing.assert_allclose(chao1_ci(counts, zscore=0), (10, 10), rtol=1e-10)


def test_chao1_ci__no_singletons_equation_14_centre_and_clipping():
    # n = 10, S_obs = 4, P = exp(-2.5). With z = 0 both bounds are the centre
    # S_obs/(1 - P). With a large z the lower bound is clipped at S_obs, and the
    # upper offset from the centre is proportional to z.
    counts = [2, 2, 3, 3]
    centre = 4 / (1 - math.exp(-2.5))
    np.testing.assert_allclose(chao1_ci(counts, zscore=0), (centre, centre), rtol=1e-10)
    low1, up1 = chao1_ci(counts, zscore=10)
    _, up2 = chao1_ci(counts, zscore=20)
    assert low1 == pytest.approx(4.0)
    assert up2 - centre == pytest.approx(2 * (up1 - centre), rel=1e-10)


def test_chao1_ci__single_singleton_collapses_to_observed():
    # F1 = 1: chao1 = S_obs, T = 0. Limit of Eq 13 as T -> 0+:
    # log(T K) = log T + z sqrt(log(1 + var/T^2)) -> -inf, so both bounds -> S_obs.
    np.testing.assert_allclose(chao1_ci([1, 2, 2, 5]), (4, 4), rtol=1e-12)


# ---------------------------------------------------------------------------
# mixing_power
#
# Source: docstring formula  prop_mix^r = sum_i z_i prop_i^r.
# ---------------------------------------------------------------------------

from chemicals.utils import mixing_power

_R_VALUES = [
    -4, -3, -2, -1, 1, 2, 3, 4,
    1 / 3, -1 / 3, 2 / 3, -2 / 3, 4 / 3, -4 / 3, 5 / 3, -5 / 3,
    0.5, -0.5, 1.5, -1.5, 0.25, -0.25, 0.75, -0.75,
    0.125, -0.125, 0.375, -0.375, 0.625, -0.625, 0.875, -0.875,
    1 / 6, -1 / 6, 5 / 6, -5 / 6,
    2.7, -1.3, 7,
]  # fmt: skip


@pytest.mark.parametrize("r", _R_VALUES)
def test_mixing_power__documented_formula(r):
    zs, props = [0.2, 0.3, 0.5], [1.7, 4.0, 9.5]
    expected = sum(z * p**r for z, p in zip(zs, props)) ** (1 / r)
    assert mixing_power(zs, props, r) == pytest.approx(expected, rel=1e-12)


def test_mixing_power__docstring_inputs_by_formula():
    # r = -2: (0.258/0.1692^2 + 0.742/0.1528^2)^(-1/2)
    expected = 1 / math.sqrt(0.258 / 0.1692**2 + 0.742 / 0.1528**2)
    assert mixing_power([0.258, 0.742], [0.1692, 0.1528], -2) == pytest.approx(
        expected, rel=1e-12
    )


@pytest.mark.parametrize("r", _R_VALUES)
def test_mixing_power__equal_properties_give_that_property(r):
    # Identity: sum z_i = 1 and prop_i = c gives prop_mix = c for any r.
    assert mixing_power([0.1, 0.6, 0.3], [2.5, 2.5, 2.5], r) == pytest.approx(
        2.5, rel=1e-12
    )


@pytest.mark.parametrize("r", _R_VALUES)
def test_mixing_power__homogeneous_in_the_properties(r):
    # Identity: replacing prop_i by c*prop_i multiplies prop_mix by c.
    # The docstring says the same: "all dimensions cancel".
    zs, props = [0.4, 0.6], [3.0, 8.0]
    base = mixing_power(zs, props, r)
    scaled = mixing_power(zs, [10 * p for p in props], r)
    assert scaled == pytest.approx(10 * base, rel=1e-12)


def test_mixing_power__increases_with_exponent():
    # Power-mean inequality: for unequal properties the mean strictly increases
    # with r and stays between the smallest and largest property.
    rs = sorted(_R_VALUES)
    vals = [mixing_power([0.4, 0.6], [3.0, 8.0], r) for r in rs]
    assert all(3.0 < v < 8.0 for v in vals)
    assert all(a < b for a, b in zip(vals, vals[1:]))


# ---------------------------------------------------------------------------
# osrt
#
# Source: Hayter (1990), cited in the docstring. One-sided studentised range
# statistic against mu_1 <= ... <= mu_k:
#   h = max_{i<j} (mean_j - mean_i) / (s / sqrt(n)),   s^2 = pooled variance,
# signed differences, later group minus earlier group. The docstring states that
# the p-value comes from the Tukey distribution with k groups and N - k df.
# ---------------------------------------------------------------------------

import scikit_posthocs as sp


def _long(groups):
    return pd.DataFrame(
        [(name, v) for name, vals in groups for v in vals], columns=["g", "v"]
    )


def _tukey_sf(q, k, df):
    # Definition of the studentised range distribution:
    # P(Q <= q) = E_s[ k int phi(z) (Phi(z) - Phi(z - q s))^(k-1) dz ],
    # with df s^2 ~ chi^2_df.
    z = np.linspace(-9.0, 9.0 + 12.0, 4001)
    s = np.linspace(1e-6, 6.0, 2001)
    logf = (
        math.log(2) + (df / 2) * math.log(df / 2) - special.gammaln(df / 2)
        + (df - 1) * np.log(s) - df * s**2 / 2
    )  # fmt: skip
    inner = np.empty_like(s)
    phi = np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    for i, si in enumerate(s):
        inner[i] = k * integrate.simpson(
            phi * (special.ndtr(z) - special.ndtr(z - q * si)) ** (k - 1), x=z
        )
    return 1 - integrate.simpson(np.exp(logf) * inner, x=s)


def test_osrt__increasing_groups_statistic_and_df():
    # Means 2, 3, 5; each group variance 1, so s = 1; n = 3; N - k = 6.
    # h = (5 - 2) * sqrt(3)
    x = _long([("a", [1, 2, 3]), ("b", [2, 3, 4]), ("c", [4, 5, 6])])
    p, stat, df = sp.test_osrt(x, val_col="v", group_col="g")
    assert stat == pytest.approx(3 * math.sqrt(3), rel=1e-10)
    assert df == 6


def test_osrt__p_value_from_tukey_distribution():
    # Same data; p-value by direct integration of the Tukey range distribution.
    x = _long([("a", [1, 2, 3]), ("b", [2, 3, 4]), ("c", [4, 5, 6])])
    p, _, _ = sp.test_osrt(x, val_col="v", group_col="g")
    assert p == pytest.approx(_tukey_sf(3 * math.sqrt(3), 3, 6), abs=1e-5)


def test_osrt__two_groups_reduce_to_t_test():
    # Identity: for two groups the studentised range is sqrt(2) |t|, and its
    # Tukey tail is the two-sided t tail. Unequal sizes on purpose.
    a, b = [1.0, 2.0, 4.0], [3.0, 6.0, 5.0, 7.0, 4.0]
    na, nb = len(a), len(b)
    sse = sum((v - np.mean(a)) ** 2 for v in a) + sum((v - np.mean(b)) ** 2 for v in b)
    t = (np.mean(b) - np.mean(a)) / math.sqrt(sse / (na + nb - 2) * (1 / na + 1 / nb))
    p, stat, df = sp.test_osrt(_long([("a", a), ("b", b)]), val_col="v", group_col="g")
    assert df == 6
    assert stat == pytest.approx(math.sqrt(2) * t, rel=1e-10)
    assert p == pytest.approx(2 * special.stdtr(6, -t), abs=1e-6)


def test_osrt__only_increases_count_towards_the_statistic():
    # Means 5, 2, 3, s = 1, n = 3. Signed later-minus-earlier differences are
    # -3, -2 and +1, so the one-sided statistic is 1 * sqrt(3), not 3 * sqrt(3).
    x = _long([("a", [4, 5, 6]), ("b", [1, 2, 3]), ("c", [2, 3, 4])])
    _, stat, _ = sp.test_osrt(x, val_col="v", group_col="g")
    assert stat == pytest.approx(math.sqrt(3), rel=1e-10)


def test_osrt__decreasing_trend_is_not_evidence_for_increasing_alternative():
    # Means 8, 5, 2 with s = 1: every later-minus-earlier difference is negative,
    # so the one-sided statistic is not positive and the p-value is large.
    x = _long([("a", [7, 8, 9]), ("b", [4, 5, 6]), ("c", [1, 2, 3])])
    p, stat, _ = sp.test_osrt(x, val_col="v", group_col="g")
    assert stat <= 0
    assert p > 0.5


def test_osrt__group_order_is_order_of_appearance():
    # Documented: groups are sorted only when sort=True, so the ordering is the
    # one in the data (low, mid, high), not the alphabetical one. Means 2, 3, 5,
    # s = 1, n = 3: h = 3 * sqrt(3).
    x = _long([("low", [1, 2, 3]), ("mid", [2, 3, 4]), ("high", [4, 5, 6])])
    _, stat, _ = sp.test_osrt(x, val_col="v", group_col="g")
    assert stat == pytest.approx(3 * math.sqrt(3), rel=1e-10)


def test_osrt__equal_means_give_zero_statistic():
    # All differences are zero, so h = 0 and P(Q >= 0) = 1.
    x = _long([("a", [1, 2, 3]), ("b", [0, 2, 4]), ("c", [2, 2, 2])])
    p, stat, _ = sp.test_osrt(x, val_col="v", group_col="g")
    assert stat == pytest.approx(0.0, abs=1e-12)
    assert p == pytest.approx(1.0, abs=1e-9)


def test_osrt__invariant_to_shift_and_positive_scale():
    # h is a ratio of a mean difference to a standard deviation.
    groups = [("a", [1, 2, 4]), ("b", [2, 5, 4]), ("c", [4, 9, 6])]
    moved = [(n, [100 + 7 * v for v in vals]) for n, vals in groups]
    p0, s0, _ = sp.test_osrt(_long(groups), val_col="v", group_col="g")
    p1, s1, _ = sp.test_osrt(_long(moved), val_col="v", group_col="g")
    assert s1 == pytest.approx(s0, rel=1e-10)
    assert p1 == pytest.approx(p0, rel=1e-8)


# ---------------------------------------------------------------------------
# invwishart_entropy
#
# Source: h = -E[log f(S)] with the documented density f. With
# S^-1 ~ W_p(nu, Psi^-1) (documented): E[tr(Psi S^-1)] = nu p and
# E[log|S|] = log|Psi| - p log 2 - sum_{j=0}^{p-1} digamma((nu - j)/2). Hence
#   h = lnGamma_p(nu/2) + nu p/2 + (p+1)/2 log|Psi| - p(p+1)/2 log 2
#       - (nu+p+1)/2 sum_j digamma((nu - j)/2)
# (Gupta & Srivastava 2010, cited). The entropy docstring says "entropy of the
# Wishart", but the class documents the inverse Wishart; that is what is tested.
# ---------------------------------------------------------------------------

from scipy.stats import invwishart

EULER_GAMMA = 0.57721566490153286


def _invwishart_entropy(nu, psi):
    psi = np.atleast_2d(psi)
    p = psi.shape[0]
    j = np.arange(p)
    lngamma_p = p * (p - 1) / 4 * math.log(math.pi) + special.gammaln((nu - j) / 2).sum()
    return (
        lngamma_p
        + nu * p / 2
        + (p + 1) / 2 * math.log(np.linalg.det(psi))
        - p * (p + 1) / 2 * math.log(2)
        - (nu + p + 1) / 2 * special.digamma((nu - j) / 2).sum()
    )


def test_invwishart_entropy__one_dimensional_inverse_gamma_closed_form():
    # Documented: W_1^-1(nu, 1) is inverse gamma(nu/2, scale 1/2), with entropy
    # a + log(b Gamma(a)) - (1 + a) digamma(a). nu = 2: a = 1, digamma(1) = -gamma.
    expected = 1 + math.log(0.5) + 2 * EULER_GAMMA
    assert float(invwishart.entropy(2, 1)) == pytest.approx(expected, rel=1e-12)


def test_invwishart_entropy__one_dimensional_numerical_integral():
    # -int f log f with the documented density, nu = 5, Psi = 3.
    nu, psi = 5.0, 3.0

    def logf(s):
        return (
            nu / 2 * math.log(psi) - nu / 2 * math.log(2) - (nu + 2) / 2 * math.log(s)
            - special.gammaln(nu / 2) - psi / (2 * s)
        )  # fmt: skip

    # substitute s = exp(u)
    val, _ = integrate.quad(
        lambda u: -math.exp(logf(math.exp(u)) + u) * logf(math.exp(u)), -8, 30, limit=400
    )
    assert float(invwishart.entropy(5, 3.0)) == pytest.approx(val, rel=1e-7)


@pytest.mark.parametrize("nu", [3, 4, 7, 20])
def test_invwishart_entropy__matrix_closed_form(nu):
    psi = np.array([[2.0, 0.3, 0.1], [0.3, 1.5, -0.2], [0.1, -0.2, 0.8]])
    assert float(invwishart.entropy(nu, psi)) == pytest.approx(
        _invwishart_entropy(nu, psi), rel=1e-10
    )


def test_invwishart_entropy__monte_carlo_from_documented_density():
    # S = W^-1 with W = Z'Z and rows of Z ~ N(0, Psi^-1), so S has the documented
    # distribution. -mean(log f(S)) estimates the entropy.
    rng = np.random.default_rng(12345)
    nu, psi = 7, np.array([[1.0, 0.4], [0.4, 2.0]])
    p, n = 2, 200_000
    chol = np.linalg.cholesky(np.linalg.inv(psi))
    z = rng.standard_normal((n, nu, p)) @ chol.T
    w = np.einsum("nij,nik->njk", z, z)
    logdet_s = -np.log(np.linalg.det(w))
    tr = np.einsum("ij,nji->n", psi, w)
    lngamma_2 = 0.5 * math.log(math.pi) + math.lgamma(nu / 2) + math.lgamma((nu - 1) / 2)
    logf = (
        nu / 2 * math.log(np.linalg.det(psi)) - nu * p / 2 * math.log(2)
        - (nu + p + 1) / 2 * logdet_s - lngamma_2 - tr / 2
    )  # fmt: skip
    se = logf.std() / math.sqrt(n)
    assert abs(float(invwishart.entropy(nu, psi)) + logf.mean()) < 5 * se


def test_invwishart_entropy__scaling_identity():
    # S -> c S is linear on the p(p+1)/2 free entries, so h grows by
    # p(p+1)/2 log c, and c S ~ W^-1(nu, c Psi).
    psi = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 3.0]])
    diff = invwishart.entropy(8, 10 * psi) - invwishart.entropy(8, psi)
    assert float(diff) == pytest.approx(6 * math.log(10), rel=1e-10)


def test_invwishart_entropy__frozen_distribution():
    psi = np.array([[2.0, 0.3], [0.3, 1.5]])
    assert float(invwishart(df=6, scale=psi).entropy()) == pytest.approx(
        _invwishart_entropy(6, psi), rel=1e-10
    )


def test_invwishart_entropy__df_below_dimension_is_rejected():
    # Documented: df "must be greater than or equal to dimension of the scale matrix".
    with pytest.raises(ValueError):
        invwishart.entropy(2, np.eye(3))


# ---------------------------------------------------------------------------
# yulesimon_cdf
#
# Source: documented pmf f(k) = alpha B(k, alpha + 1), k = 1, 2, ..., summed.
# B(k, a+1) obeys f(1) = a/(a+1), f(k+1) = f(k) k/(k + a + 1), and the tail
# telescopes to P(X > k) = prod_{j=1}^{k} j/(j + a).
# ---------------------------------------------------------------------------

from scipy.stats import yulesimon


@pytest.mark.parametrize("k", [1, 2, 3, 10, 99])
def test_yulesimon_cdf__alpha_one_closed_form(k):
    # alpha = 1: f(k) = 1/(k(k+1)), which telescopes to F(k) = k/(k + 1)
    assert float(yulesimon.cdf(k, 1)) == pytest.approx(k / (k + 1), rel=1e-12)


def test_yulesimon_cdf__alpha_two_closed_form():
    # alpha = 2: f(k) = 4/(k(k+1)(k+2)), so F(k) = 1 - 2/((k+1)(k+2))
    k = np.arange(1, 30)
    np.testing.assert_allclose(
        yulesimon.cdf(k, 2), 1 - 2 / ((k + 1) * (k + 2)), rtol=1e-12
    )


@pytest.mark.parametrize("alpha", [0.5, 3.5, 11.0])
def test_yulesimon_cdf__cumulative_sum_of_documented_pmf(alpha):
    pmf = [alpha / (alpha + 1)]
    for k in range(1, 40):
        pmf.append(pmf[-1] * k / (k + alpha + 1))
    np.testing.assert_allclose(
        yulesimon.cdf(np.arange(1, 41), alpha), np.cumsum(pmf), rtol=1e-11
    )


def test_yulesimon_cdf__zero_below_support():
    # Documented support starts at k = 1.
    np.testing.assert_array_equal(yulesimon.cdf([-3, 0, 0.99], 2.5), [0.0, 0.0, 0.0])


def test_yulesimon_cdf__step_function_between_integers():
    # A cdf of an integer-valued variable is constant on [k, k + 1).
    # alpha = 1: F(3) = 3/4.
    np.testing.assert_allclose(yulesimon.cdf([3, 3.2, 3.999], 1), 0.75, rtol=1e-12)


def test_yulesimon_cdf__loc_shifts_the_support():
    # Documented: loc shifts, so cdf(k, alpha, loc) = F(k - loc). alpha = 2, k - loc = 4.
    assert float(yulesimon.cdf(9, 2, loc=5)) == pytest.approx(1 - 2 / 30, rel=1e-12)
    assert float(yulesimon.cdf(5, 2, loc=5)) == 0.0


def test_yulesimon_cdf__power_law_tail():
    # Stirling on the product form: 1 - F(k) ~ Gamma(alpha + 1) k^-alpha.
    k, alpha = 1.0e5, 1.5
    tail = 1 - float(yulesimon.cdf(k, alpha))
    assert tail == pytest.approx(math.gamma(alpha + 1) * k**-alpha, rel=1e-3)


# ---------------------------------------------------------------------------
# mean_squared_log_error
#
# Source: docstring formula
#   MSLE = 1/n sum (log(1 + y) - log(1 + yhat))^2,  RMSLE = sqrt(MSLE).
# ---------------------------------------------------------------------------

from sktime.performance_metrics.forecasting import MeanSquaredLogError


def test_mean_squared_log_error__hand_computed():
    # y = (0, 1, 3), yhat = (1, 1, 0): log ratios of (1+y)/(1+yhat) are
    # -log 2, 0 and 2 log 2, so MSLE = 5 (log 2)^2 / 3
    out = MeanSquaredLogError()(np.array([0.0, 1.0, 3.0]), np.array([1.0, 1.0, 0.0]))
    assert float(out) == pytest.approx(5 * math.log(2) ** 2 / 3, rel=1e-12)


def test_mean_squared_log_error__constant_ratio_identity():
    # If 1 + y = c (1 + yhat) for all points, MSLE = (log c)^2.
    yhat = np.array([0.0, 1.0, 4.0, 9.0])
    y = 3 * (1 + yhat) - 1
    assert float(MeanSquaredLogError()(y, yhat)) == pytest.approx(
        math.log(3) ** 2, rel=1e-12
    )


def test_mean_squared_log_error__square_root_gives_rmsle():
    # Documented: square_root=True returns sqrt(MSLE), here |log 3|.
    yhat = np.array([0.0, 1.0, 4.0, 9.0])
    y = 3 * (1 + yhat) - 1
    out = MeanSquaredLogError(square_root=True)(y, yhat)
    assert float(out) == pytest.approx(math.log(3), rel=1e-12)


def test_mean_squared_log_error__zero_for_perfect_forecast():
    y = np.array([0.0, 2.0, 7.5])
    assert float(MeanSquaredLogError()(y, y.copy())) == 0.0


def test_mean_squared_log_error__multioutput():
    # Column 1: log ratios (log 2, log 2) -> (log 2)^2.
    # Column 2: log ratios (0, log 4) -> 2 (log 2)^2. Average: 1.5 (log 2)^2.
    y = np.array([[1.0, 5.0], [3.0, 3.0]])
    yhat = np.array([[0.0, 5.0], [1.0, 0.0]])
    l2 = math.log(2) ** 2
    raw = MeanSquaredLogError(multioutput="raw_values")(y, yhat)
    np.testing.assert_allclose(np.asarray(raw, dtype=float), [l2, 2 * l2], rtol=1e-12)
    avg = MeanSquaredLogError(multioutput="uniform_average")(y, yhat)
    assert float(avg) == pytest.approx(1.5 * l2, rel=1e-12)


def test_mean_squared_log_error__by_index_returns_each_time_point():
    # Documented: by_index=True gives the value at each time point, i.e. each
    # squared log difference.
    y = pd.Series([0.0, 1.0, 3.0])
    yhat = pd.Series([1.0, 1.0, 0.0])
    out = MeanSquaredLogError(by_index=True)(y, yhat)
    l2 = math.log(2) ** 2
    np.testing.assert_allclose(np.asarray(out, dtype=float), [l2, 0.0, 4 * l2], atol=1e-12)


def test_mean_squared_log_error__targets_between_minus_one_and_zero():
    # The documented formula is defined for any y > -1. y = -0.5, yhat = 0:
    # (log(0.5) - log(1))^2 = (log 2)^2
    out = MeanSquaredLogError()(np.array([-0.5]), np.array([0.0]))
    assert float(out) == pytest.approx(math.log(2) ** 2, rel=1e-12)


# ---------------------------------------------------------------------------
# psd_array_multitaper
#
# Source: docstring, plus Parseval's identity for unit-energy DPSS tapers and
# Slepian (1978), cited, for the tapers' spectral concentration.
# ---------------------------------------------------------------------------

from mne.time_frequency import psd_array_multitaper


def _psd(x, sfreq, **kw):
    return psd_array_multitaper(np.asarray(x, dtype=float), sfreq, verbose=False, **kw)


def _balanced_signs(n, seed=0):
    x = np.repeat([1.0, -1.0], n // 2)
    np.random.default_rng(seed).shuffle(x)
    return x


def test_psd_array_multitaper__frequency_grid():
    # DFT frequencies of n samples: k * sfreq / n up to sfreq / 2.
    _, freqs = _psd(np.random.default_rng(0).standard_normal(200), 100.0)
    np.testing.assert_allclose(freqs, np.arange(101) * 0.5, atol=1e-12)


def test_psd_array_multitaper__fmin_fmax_restrict_the_output():
    # Documented bounds; the values kept are those of the full spectrum.
    x = np.random.default_rng(1).standard_normal(200)
    full, f_full = _psd(x, 100.0)
    part, f_part = _psd(x, 100.0, fmin=9.9, fmax=20.1)
    np.testing.assert_allclose(f_part, np.arange(20, 41) * 0.5, atol=1e-12)
    np.testing.assert_allclose(part, full[20:41], rtol=1e-12)


@pytest.mark.parametrize("n", [256, 255])
def test_psd_array_multitaper__integral_equals_variance(n):
    # Parseval: with unit-energy tapers and |x_t| = 1 every tapered copy has
    # energy 1, so the one-sided density normalised by sampling rate ("full")
    # integrates to the signal power, 1, for any taper weights. The tolerance is
    # 1% because the documentation does not promise exactly unit energy (periodic
    # tapers of finite length fall short of it by less than 0.1% here).
    sfreq = 128.0
    x = _balanced_signs(n) if n % 2 == 0 else np.append(_balanced_signs(n - 1), 1.0)
    psd, freqs = _psd(x, sfreq, normalization="full", remove_dc=False)
    assert psd.sum() * (freqs[1] - freqs[0]) == pytest.approx(1.0, rel=1e-2)


def test_psd_array_multitaper__length_normalization_differs_by_sampling_rate():
    # Documented: "full" also divides by the sampling rate, "length" does not.
    x = np.random.default_rng(2).standard_normal(300)
    length, _ = _psd(x, 250.0, normalization="length")
    full, _ = _psd(x, 250.0, normalization="full")
    np.testing.assert_allclose(length, 250.0 * full, rtol=1e-12)


def test_psd_array_multitaper__sinusoid_power_within_the_bandwidth():
    # Documented: frequencies within +-bandwidth/2 are smoothed together and only
    # tapers with more than 90% concentration are used. A unit sinusoid at a bin
    # frequency has power 1/2, at least 90% of it within +-bandwidth/2.
    sfreq, n, f0, bw = 200.0, 1000, 40.0, 4.0
    x = np.sin(2 * np.pi * f0 * np.arange(n) / sfreq)
    psd, freqs = _psd(x, sfreq, bandwidth=bw, normalization="full")
    df = freqs[1] - freqs[0]
    band = np.abs(freqs - f0) <= bw / 2 + 1e-9
    assert psd.sum() * df == pytest.approx(0.5, rel=0.02)
    assert psd[band].sum() / psd.sum() > 0.9
    assert abs(freqs[np.argmax(psd)] - f0) <= bw / 2


def test_psd_array_multitaper__default_bandwidth():
    # Documented default: 8 * (sfreq / n_times).
    x = np.random.default_rng(3).standard_normal(400)
    default, _ = _psd(x, 100.0)
    explicit, _ = _psd(x, 100.0, bandwidth=8 * 100.0 / 400)
    np.testing.assert_allclose(default, explicit, rtol=1e-12)


def test_psd_array_multitaper__low_bias_keeps_concentrated_tapers():
    # Slepian (1978): concentrations are the eigenvalues of
    # sin(2 pi W (i - j)) / (pi (i - j)), W = (bandwidth/2)/sfreq. low_bias keeps
    # those above 0.9. output="complex" has one row per taper.
    n, sfreq, bw = 128, 128.0, 6.0
    w = bw / 2 / sfreq
    d = np.subtract.outer(np.arange(n), np.arange(n))
    lam = np.linalg.eigvalsh(2 * w * np.sinc(2 * w * d))
    n_good = int((lam > 0.9).sum())
    x = np.random.default_rng(4).standard_normal((2, n))
    coef, freqs, weights = _psd(x, sfreq, bandwidth=bw, output="complex")
    assert np.iscomplexobj(coef)
    assert coef.shape == (2, n_good, len(freqs))
    coef_all, _, _ = _psd(x, sfreq, bandwidth=bw, low_bias=False, output="complex")
    assert coef_all.shape[1] >= n_good


def test_psd_array_multitaper__remove_dc():
    # Documented: the mean is subtracted when remove_dc=True, so an offset has no
    # effect; when False the offset puts power at 0 Hz.
    x = np.random.default_rng(5).standard_normal(256)
    a, _ = _psd(x, 100.0)
    b, _ = _psd(x + 50.0, 100.0)
    c, _ = _psd(x + 50.0, 100.0, remove_dc=False)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9)
    assert c[0] > 1000 * a[0]


@pytest.mark.parametrize("adaptive", [False, True])
def test_psd_array_multitaper__quadratic_in_amplitude_and_batched(adaptive):
    # A power spectrum scales with the square of the signal; leading dimensions
    # are kept (documented return shape).
    x = np.random.default_rng(6).standard_normal((2, 3, 256))
    p1, freqs = _psd(x, 100.0, adaptive=adaptive)
    p2, _ = _psd(3 * x, 100.0, adaptive=adaptive)
    assert p1.shape == (2, 3, len(freqs))
    np.testing.assert_allclose(p2, 9 * p1, rtol=1e-6)
    single, _ = _psd(x[1, 2], 100.0, adaptive=adaptive)
    np.testing.assert_allclose(p1[1, 2], single, rtol=1e-9)


# ---------------------------------------------------------------------------
# cholesky_update
#
# Source: docstring, "Finds cholesky of L @ L.T + coef * x @ x.T". The Cholesky
# factor is the unique lower-triangular matrix with positive diagonal whose
# product with its transpose is that matrix. jax runs in float32 by default.
# ---------------------------------------------------------------------------

from numpyro.distributions.util import cholesky_update


def _check_cholesky(out, target, tol=2e-5):
    out = np.asarray(out, dtype=float)
    np.testing.assert_allclose(np.triu(out, 1), 0.0, atol=1e-7)
    assert (np.diagonal(out, axis1=-2, axis2=-1) > 0).all()
    np.testing.assert_allclose(
        out @ np.swapaxes(out, -1, -2), target, rtol=tol, atol=tol
    )


def test_cholesky_update__one_dimensional():
    # sqrt(3^2 + 4^2) = 5, and with coef = 0.75: sqrt(9 + 12) = sqrt(21)
    L, x = np.array([[3.0]]), np.array([4.0])
    assert float(cholesky_update(L, x)[0, 0]) == pytest.approx(5.0, rel=1e-6)
    assert float(cholesky_update(L, x, 0.75)[0, 0]) == pytest.approx(
        math.sqrt(21), rel=1e-6
    )


def test_cholesky_update__two_by_two_by_hand():
    # I + (1,1)(1,1)' = [[2, 1], [1, 2]]; factor [[sqrt2, 0], [1/sqrt2, sqrt(3/2)]]
    out = np.asarray(cholesky_update(np.eye(2), np.array([1.0, 1.0])))
    expected = [[math.sqrt(2), 0.0], [1 / math.sqrt(2), math.sqrt(1.5)]]
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


def test_cholesky_update__general_matrix_and_coefficient():
    L = np.array([[2.0, 0.0, 0.0], [0.5, 1.5, 0.0], [-0.3, 0.7, 1.2]])
    x = np.array([0.4, -1.1, 0.8])
    for coef in (1.0, 2.5):
        _check_cholesky(cholesky_update(L, x, coef), L @ L.T + coef * np.outer(x, x))


def test_cholesky_update__negative_coefficient_downdate():
    # L L' - 0.5 x x' is still positive definite here (x'(LL')^-1 x < 2).
    L = np.array([[2.0, 0.0], [0.5, 1.5]])
    x = np.array([0.6, 0.9])
    target = L @ L.T - 0.5 * np.outer(x, x)
    assert np.linalg.eigvalsh(target).min() > 0
    _check_cholesky(cholesky_update(L, x, -0.5), target)


def test_cholesky_update__no_change_for_zero_vector_or_zero_coefficient():
    # Adding a zero matrix leaves the unique factor unchanged.
    L = np.array([[2.0, 0.0, 0.0], [0.5, 1.5, 0.0], [-0.3, 0.7, 1.2]])
    np.testing.assert_allclose(cholesky_update(L, np.zeros(3)), L, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(
        cholesky_update(L, np.array([1.0, 2.0, 3.0]), 0.0), L, rtol=1e-6, atol=1e-7
    )


def test_cholesky_update__batched_inputs():
    # Each batch element satisfies the same definition.
    rng = np.random.default_rng(0)
    L = np.tril(rng.normal(size=(4, 3, 3)))
    idx = np.arange(3)
    L[:, idx, idx] = 1.0 + np.abs(L[:, idx, idx])
    x = rng.normal(size=(4, 3))
    out = cholesky_update(L, x)
    assert out.shape == (4, 3, 3)
    _check_cholesky(out, L @ np.swapaxes(L, -1, -2) + np.einsum("bi,bj->bij", x, x))


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios
#
# Source: docstring, "CVaR range of a returns series with probabilities", i.e.
# CVaR_alpha of losses plus CVaR_beta of gains. OWA weights apply to the returns
# in ascending order (Cajas, cited: rho(y) = sum_i w_i y_[i]). CVaR is computed
# from the Rockafellar-Uryasev formula
#   CVaR_a(L) = min_eta { eta + E[(L - eta)+] / a },
# whose minimum for a discrete variable is attained at an atom.
# ---------------------------------------------------------------------------

import riskfolio as rp


def _cvar_of_losses(x, p, a):
    loss = -np.asarray(x, dtype=float)
    return min(e + np.sum(p * np.maximum(loss - e, 0)) / a for e in loss)


def _owa_risk(w, x):
    return (np.asarray(w).ravel() * np.sort(np.asarray(x, dtype=float).ravel())).sum()


def test_owa_cvrg_scenarios__equal_probabilities_by_hand():
    # 5 scenarios, p = 0.2, alpha = 0.4. Worst two carry 0.2/0.4 = 0.5 each, best
    # two likewise.
    x = np.array([[3.0], [-2.0], [0.0], [7.0], [-5.0]])
    w = rp.owa_cvrg_scenarios(x, np.full((5, 1), 0.2), alpha=0.4)
    assert w.shape == (5, 1)
    np.testing.assert_allclose(w.ravel(), [-0.5, -0.5, 0, 0.5, 0.5], atol=1e-12)


def test_owa_cvrg_scenarios__unequal_probabilities_by_hand():
    # Returns (-3, -1, 2, 5) with p = (0.1, 0.2, 0.3, 0.4), alpha = beta = 0.2.
    # Lower tail: 0.1 at -3 and 0.1 at -1, weights 0.5 each. Upper tail: all 0.2
    # at 5, weight 1.
    x = np.array([[-3.0], [-1.0], [2.0], [5.0]])
    p = np.array([[0.1], [0.2], [0.3], [0.4]])
    w = rp.owa_cvrg_scenarios(x, p, alpha=0.2)
    np.testing.assert_allclose(w.ravel(), [-0.5, -0.5, 0.0, 1.0], atol=1e-12)


def test_owa_cvrg_scenarios__equals_cvar_of_losses_plus_cvar_of_gains():
    rng = np.random.default_rng(7)
    x = rng.normal(size=12)
    p = rng.dirichlet(np.ones(12))
    alpha, beta = 0.15, 0.3
    w = rp.owa_cvrg_scenarios(x.reshape(-1, 1), p.reshape(-1, 1), alpha=alpha, beta=beta)
    expected = _cvar_of_losses(x, p, alpha) + _cvar_of_losses(-x, p, beta)
    assert _owa_risk(w, x) == pytest.approx(expected, rel=1e-9)


def test_owa_cvrg_scenarios__equal_probabilities_match_cvar_formula():
    rng = np.random.default_rng(8)
    x = rng.normal(size=20)
    p = np.full(20, 0.05)
    w = rp.owa_cvrg_scenarios(x.reshape(-1, 1), p.reshape(-1, 1), alpha=0.12, beta=0.27)
    expected = _cvar_of_losses(x, p, 0.12) + _cvar_of_losses(-x, p, 0.27)
    assert _owa_risk(w, x) == pytest.approx(expected, rel=1e-9)


def test_owa_cvrg_scenarios__small_alpha_gives_the_range():
    # When alpha is below every probability, each CVaR is the extreme value, so
    # the measure is max - min.
    x = np.array([[4.0], [-6.0], [1.0]])
    p = np.array([[0.5], [0.2], [0.3]])
    w = rp.owa_cvrg_scenarios(x, p, alpha=0.05)
    np.testing.assert_allclose(w.ravel(), [-1.0, 0.0, 1.0], atol=1e-12)


def test_owa_cvrg_scenarios__weights_sum_to_zero_and_beta_defaults_to_alpha():
    # CVaR range is translation invariant, so weights sum to zero; documented:
    # beta=None duplicates alpha.
    x = np.array([[0.3], [-1.2], [2.2], [0.9], [-0.4]])
    p = np.array([[0.1], [0.3], [0.2], [0.15], [0.25]])
    w = rp.owa_cvrg_scenarios(x, p, alpha=0.35)
    assert w.sum() == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_array_equal(w, rp.owa_cvrg_scenarios(x, p, alpha=0.35, beta=0.35))


# ---------------------------------------------------------------------------
# degree_days_below_approximation
#
# Source: docstring notes (after Spinoni et al. 2018), one value per day, summed
# over each resampling period:
#   thresh > tasmax            : thresh - tas
#   tasmax >= thresh > tas     : (thresh - tasmin)/2 - (tasmax - thresh)/4
#   tas >= thresh > tasmin     : (thresh - tasmin)/4
#   tasmin > thresh            : 0
# ---------------------------------------------------------------------------

from xclim.compute import degree_days_below_approximation
from xclim.core.units import convert_units_to


def _da(values, units="degC", start="2001-01-01"):
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims="time",
        coords={"time": pd.date_range(start, periods=len(values), freq="D")},
        attrs={"units": units},
    )


def _dd(tx, tn, tg, thresh, freq="MS", units="degC", tx_units=None):
    out = degree_days_below_approximation(
        tasmax=_da(tx, tx_units or units),
        tasmin=_da(tn, units),
        tas=_da(tg, units),
        thresh=thresh,
        freq=freq,
    )
    return convert_units_to(out, "K days")


def test_degree_days_below_approximation__each_documented_case():
    # Three equal days per case (xclim needs 3 dates to infer the daily
    # frequency) with tx, tn, tg = 12, 2, 6 degC. Per day:
    # thresh 15: 15 - 6 = 9;  thresh 10: 8/2 - 2/4 = 3.5;
    # thresh 4: 2/4 = 0.5;    thresh 1: 0
    for thresh, expected in ((15, 9.0), (10, 3.5), (4, 0.5), (1, 0.0)):
        out = _dd([12.0] * 3, [2.0] * 3, [6.0] * 3, f"{thresh} degC")
        np.testing.assert_allclose(out.values, [3 * expected], atol=1e-9)


def test_degree_days_below_approximation__sums_over_each_period():
    # January: 31 days at 9 K d. February 2001: 28 days at 3.5 K d.
    tx = [12.0] * 31 + [17.0] * 28
    tn = [2.0] * 31 + [7.0] * 28
    tg = [6.0] * 31 + [11.0] * 28
    out = _dd(tx, tn, tg, "15 degC", freq="MS")
    # January: thresh > tx, 15 - 6 = 9. February: (15 - 7)/2 - (17 - 15)/4 = 3.5.
    np.testing.assert_allclose(out.values, [31 * 9.0, 28 * 3.5], rtol=1e-9)


def test_degree_days_below_approximation__same_result_in_kelvin():
    # A temperature difference is the same in K and degC.
    tx, tn, tg = [12.0, 17.0, 5.0], [2.0, 7.0, 1.0], [6.0, 11.0, 3.0]
    expected = [9.0 + 3.5 + 12.0]
    out = _dd(
        [v + 273.15 for v in tx], [v + 273.15 for v in tn], [v + 273.15 for v in tg],
        "15 degC", units="K",
    )  # fmt: skip
    np.testing.assert_allclose(out.values, expected, rtol=1e-6)


def test_degree_days_below_approximation__inputs_in_different_units():
    # The docstring takes temperatures with units; giving tasmax in K and the
    # others in degC describes the same days. Case 1 of the notes: 15 - 6 = 9 per
    # day, three days.
    out = _dd([12.0 + 273.15] * 3, [2.0] * 3, [6.0] * 3, "15 degC", tx_units="K")
    np.testing.assert_allclose(out.values, [27.0], rtol=1e-6)


def test_degree_days_below_approximation__threshold_equal_to_daily_maximum():
    # Notes: thresh == tasmax falls in "tasmax >= thresh > tas":
    # tx, tn, tg = 10, 0, 3, thresh 10: (10 - 0)/2 - 0 = 5 per day, three days
    out = _dd([10.0] * 3, [0.0] * 3, [3.0] * 3, "10 degC")
    np.testing.assert_allclose(out.values, [15.0], atol=1e-9)


def test_degree_days_below_approximation__threshold_equal_to_daily_mean():
    # Notes: thresh == tas falls in "tas >= thresh > tasmin":
    # tx, tn, tg = 12, 0, 8, thresh 8: (8 - 0)/4 = 2 per day, three days
    out = _dd([12.0] * 3, [0.0] * 3, [8.0] * 3, "8 degC")
    np.testing.assert_allclose(out.values, [6.0], atol=1e-9)
