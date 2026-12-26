"""Tests for 13 functions from installed scientific Python packages.

Rule for expected values: each comes from the documented formula, a paper the
documentation cites, or a mathematical identity, and the source is named in a
comment next to it. No expected value was read from, or produced by, the
implementation under test. Where code and documentation disagree the test
states what the documentation implies, so some tests here fail on purpose.
"""

import math
from fractions import Fraction
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import riskfolio as rk
import scikit_posthocs as sp
import scipy.special as sc
import scoringrules as sr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from scipy.stats import invwishart, ttest_ind, yulesimon
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation
from xclim.core.units import convert_units_to

EULER_GAMMA = 0.57721566490153286061

# The scoringrules docs say numba is controlled through ``config_context``. The
# setting must not change a score, so score tests run with every value of it
# ("auto" is the default).
NUMBA_MODES = ["auto", True, False]


# ---------------------------------------------------------------------------
# weighted_interval_score
#
# Documented formula:
#   WIS = 1/(K+0.5) * (w_0*|y - m| + sum_k w_k * IS_{alpha_k})
#   IS  = (u-l) + 2/alpha*(l-y)*1{y<l} + 2/alpha*(y-u)*1{y>u}
#
# Shared example: m=1, PI_1=[0,2] (alpha .5), PI_2=[-1,4] (alpha .2).
#   y = 3:  IS_1 = 2 + 4*(3-2)  = 6,   IS_2 = 5 (y inside),        |y-m| = 2
#   y = -2: IS_1 = 2 + 4*(0+2)  = 10,  IS_2 = 5 + 10*(-1+2) = 15,  |y-m| = 3
# ---------------------------------------------------------------------------

WIS_LOWER = np.array([0.0, -1.0])
WIS_UPPER = np.array([2.0, 4.0])
WIS_ALPHA = np.array([0.5, 0.2])


@pytest.mark.parametrize("numba", NUMBA_MODES)
def test_weighted_interval_score__explicit_weights_match_documented_formula(numba):
    # Documented formula with w_0 = 1, w = (0.3, 0.7):
    #   y=3:  (1*2 + 0.3*6  + 0.7*5)  / 2.5 = 7.3  / 2.5 = 2.92
    #   y=-2: (1*3 + 0.3*10 + 0.7*15) / 2.5 = 16.5 / 2.5 = 6.6
    w = np.array([0.3, 0.7])
    with sr.config_context(numba=numba):
        above = sr.weighted_interval_score(
            3.0, 1.0, WIS_LOWER, WIS_UPPER, WIS_ALPHA, w_median=1.0, w_alpha=w
        )
        below = sr.weighted_interval_score(
            -2.0, 1.0, WIS_LOWER, WIS_UPPER, WIS_ALPHA, w_median=1.0, w_alpha=w
        )
    assert float(above) == pytest.approx(2.92, rel=1e-12)
    assert float(below) == pytest.approx(6.6, rel=1e-12)


def test_weighted_interval_score__default_w_alpha_is_2_over_alpha_as_documented():
    # The docstring says twice that w_alpha "defaults to 2/alpha" (w_0 = 0.5):
    #   w = (4, 10): (0.5*2 + 4*6 + 10*5) / 2.5 = 75 / 2.5 = 30
    # The cited paper uses alpha/2 instead (next test), so this test and the
    # next one cannot both pass: the documentation contradicts its own source.
    got = sr.weighted_interval_score(3.0, 1.0, WIS_LOWER, WIS_UPPER, WIS_ALPHA)
    assert float(got) == pytest.approx(30.0, rel=1e-12)


@pytest.mark.parametrize("numba", NUMBA_MODES)
def test_weighted_interval_score__default_weights_match_bracher_et_al(numba):
    # Bracher et al. (cited), eq. for the WIS: w_0 = 1/2 and w_k = alpha_k/2.
    #   y=3:  (0.5*2 + 0.25*6  + 0.1*5)  / 2.5 = 3.0 / 2.5 = 1.2
    #   y=-2: (0.5*3 + 0.25*10 + 0.1*15) / 2.5 = 5.5 / 2.5 = 2.2
    with sr.config_context(numba=numba):
        got = sr.weighted_interval_score(
            np.array([3.0, -2.0]),
            np.array([1.0, 1.0]),
            np.stack([WIS_LOWER, WIS_LOWER]),
            np.stack([WIS_UPPER, WIS_UPPER]),
            WIS_ALPHA,
        )
    np.testing.assert_allclose(got, [1.2, 2.2], rtol=1e-12)


@pytest.mark.parametrize("numba", NUMBA_MODES)
def test_weighted_interval_score__default_weights_approximate_crps(numba):
    # Documented property: with the default weights WIS ~ CRPS(F, y).
    # CRPS of N(0,1) at y (Gneiting & Raftery): y(2Phi(y)-1) + 2phi(y) - 1/sqrt(pi).
    nd, y = NormalDist(), 0.3
    alpha = np.arange(1, 500) / 500.0
    lower = np.array([nd.inv_cdf(a / 2) for a in alpha])
    crps = y * (2 * nd.cdf(y) - 1) + 2 * nd.pdf(y) - 1 / math.sqrt(math.pi)
    with sr.config_context(numba=numba):
        got = sr.weighted_interval_score(y, 0.0, lower, -lower, alpha)
    assert float(got) == pytest.approx(crps, rel=0.01)


@pytest.mark.parametrize("numba", NUMBA_MODES)
def test_weighted_interval_score__perfect_point_forecast_scores_zero(numba):
    # Documented formula: with l = u = m = y every term is zero.
    with sr.config_context(numba=numba):
        got = sr.weighted_interval_score(
            5.0, 5.0, np.array([5.0, 5.0]), np.array([5.0, 5.0]), WIS_ALPHA
        )
    assert float(got) == pytest.approx(0.0, abs=1e-12)


def test_weighted_interval_score__jax_input_matches_documented_formula():
    # The docs say the array framework is inferred from the inputs. Same example
    # as the explicit-weights test: 7.3 / 2.5 = 2.92.
    jnp = pytest.importorskip("jax.numpy")
    got = sr.weighted_interval_score(
        jnp.asarray(3.0),
        jnp.asarray(1.0),
        jnp.asarray(WIS_LOWER),
        jnp.asarray(WIS_UPPER),
        jnp.asarray(WIS_ALPHA),
        w_median=1.0,
        w_alpha=jnp.asarray([0.3, 0.7]),
    )
    assert float(got) == pytest.approx(2.92, rel=1e-5)


# ---------------------------------------------------------------------------
# error_spread_score
#
# Christensen et al. (2015), the paper the documentation cites:
#   ES = (s^2 - e^2 - e*s*g)^2,  e = m - y,
#   s^2 = 1/(M-1) sum (x-m)^2,   g = M/((M-1)(M-2)) sum ((x-m)/s)^3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("numba", NUMBA_MODES)
def test_error_spread_score__symmetric_ensemble(numba):
    # Paper formula: x = (1,2,3) gives m=2, s^2=1, g=0 by symmetry.
    #   y=2.5: e=-0.5, (1-0.25)^2 = 0.5625.   y=4: e=-2, (1-4)^2 = 9.
    fct = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    with sr.config_context(numba=numba):
        got = sr.error_spread_score(np.array([2.5, 4.0]), fct)
    np.testing.assert_allclose(got, [0.5625, 9.0], rtol=1e-12)


@pytest.mark.parametrize("numba", NUMBA_MODES)
@pytest.mark.parametrize("obs, expected", [(0.0, 1.0), (2.0, 49.0)])
def test_error_spread_score__skewed_ensemble_uses_paper_skewness(numba, obs, expected):
    # Paper formula: x = (0,0,0,4) gives m=1, s^2 = (1+1+1+9)/3 = 4, s=2,
    #   sum((x-m)/s)^3 = 3*(-1/8) + 27/8 = 3,  g = 4/(3*2)*3 = 2.
    #   y=0: e=1,  (4 - 1 - 1*2*2)^2 = 1.   y=2: e=-1, (4 - 1 + 1*2*2)^2 = 49.
    with sr.config_context(numba=numba):
        got = sr.error_spread_score(obs, np.array([0.0, 0.0, 0.0, 4.0]))
    assert float(got) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("obs", [0.0, 1.0])
def test_error_spread_score__large_bernoulli_ensemble_scores_zero(obs):
    # Identity that does not depend on which small-sample skewness estimator is
    # used. For Bernoulli(p): s^2 = p(1-p), s*g = 1-2p, and e = p - y, so
    #   y=0: p(1-p) - p^2 - p(1-2p) = 0
    #   y=1: p(1-p) - (1-p)^2 + (1-p)(1-2p) = 0
    # The score is therefore 0 at both outcomes once M is large (here p = 0.1).
    fct = np.zeros(10_000)
    fct[:1_000] = 1.0
    assert float(sr.error_spread_score(obs, fct)) == pytest.approx(0.0, abs=1e-3)


def test_error_spread_score__m_axis_selects_the_ensemble_dimension():
    # Documented m_axis: the same ensembles stored along axis 0 give the same
    # scores. Values are those of the symmetric example above.
    fct = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    got = sr.error_spread_score(np.array([2.5, 4.0]), fct.T, m_axis=0)
    np.testing.assert_allclose(got, [0.5625, 9.0], rtol=1e-12)


def test_error_spread_score__shift_reflection_and_scale_identities():
    # From the paper formula: m and y shift together, so e, s, g are unchanged;
    # negating data flips e and g, leaving e*s*g unchanged; scaling by c scales
    # s^2, e^2 and e*s*g by c^2, so the score scales by c^4.
    fct, y = np.array([0.3, 1.1, 1.4, 5.0, 2.2]), 0.7
    base = float(sr.error_spread_score(y, fct))
    assert float(sr.error_spread_score(y + 10, fct + 10)) == pytest.approx(base)
    assert float(sr.error_spread_score(-y, -fct)) == pytest.approx(base)
    assert float(sr.error_spread_score(3 * y, 3 * fct)) == pytest.approx(81 * base)


# ---------------------------------------------------------------------------
# crps_hypergeometric
# ---------------------------------------------------------------------------


def _hypergeom_crps(y, m, n, k):
    """Exact CRPS of Hypergeometric(m successes, n failures, k draws).

    Uses CRPS = E|X-y| - E|X-X'|/2 (Gneiting & Raftery 2007) over the whole
    support max(0,k-n)..min(k,m), with exact binomial coefficients.
    """
    support = range(max(0, k - n), min(k, m) + 1)
    total = math.comb(m + n, k)
    f = {x: Fraction(math.comb(m, x) * math.comb(n, k - x), total) for x in support}
    assert sum(f.values()) == 1
    y = Fraction(y)
    e1 = sum(p * abs(x - y) for x, p in f.items())
    e2 = sum(p * q * abs(x - z) for x, p in f.items() for z, q in f.items())
    return float(e1 - e2 / 2)


def test_crps_hypergeometric__documented_example():
    # Docstring example prints 0.44697415547610597; the exact kernel identity
    # gives the same number independently.
    expected = _hypergeom_crps(5, 7, 13, 12)
    assert expected == pytest.approx(0.44697415547610597, rel=1e-12)
    assert float(sr.crps_hypergeometric(5, 7, 13, 12)) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("y", [0, 1, 3, 4, 9])
def test_crps_hypergeometric__matches_exact_kernel_identity(y):
    # CRPS kernel identity, n >= min(k, m) so the documented sum covers the support.
    got = sr.crps_hypergeometric(y, 4, 6, 5)
    assert float(got) == pytest.approx(_hypergeom_crps(y, 4, 6, 5), rel=1e-10)


@pytest.mark.parametrize("y, m, n, k", [(8, 13, 7, 12), (3, 6, 2, 4), (11, 13, 2, 12)])
def test_crps_hypergeometric__more_successes_than_failures(y, m, n, k):
    # The docs say the function returns "the CRPS between obs and
    # Hypergeometric(m, n, k)". Here n < min(k, m), so the support reaches past n
    # and the CRPS needs terms up to min(k, m). The upper limit "n" printed in the
    # docstring formula cuts them off; the definition of the CRPS decides.
    got = sr.crps_hypergeometric(y, m, n, k)
    assert float(got) == pytest.approx(_hypergeom_crps(y, m, n, k), rel=1e-10)


def test_crps_hypergeometric__drawing_the_whole_population_is_absolute_error():
    # Identity: with k = m+n draws X = m surely, and the CRPS of a point mass is |y-m|.
    assert float(sr.crps_hypergeometric(1, 3, 5, 8)) == pytest.approx(2.0, abs=1e-12)
    assert float(sr.crps_hypergeometric(6, 8, 2, 10)) == pytest.approx(2.0, abs=1e-12)


def test_crps_hypergeometric__swapping_successes_and_failures():
    # Identity: failures drawn are k - X, so CRPS(y; m,n,k) = CRPS(k-y; n,m,k).
    a = float(sr.crps_hypergeometric(4, 5, 11, 7))
    b = float(sr.crps_hypergeometric(7 - 4, 11, 5, 7))
    assert a == pytest.approx(_hypergeom_crps(4, 5, 11, 7), rel=1e-10)
    assert b == pytest.approx(a, rel=1e-10)


def test_crps_hypergeometric__array_parameters_are_elementwise():
    # Exact kernel identity applied to each element; n is an array.
    y, m, n, k = [2, 0, 3], [4, 3, 5], [6, 9, 8], [5, 4, 6]
    got = sr.crps_hypergeometric(*map(np.array, (y, m, n, k)))
    expected = [_hypergeom_crps(*args) for args in zip(y, m, n, k)]
    np.testing.assert_allclose(got, expected, rtol=1e-10)


# ---------------------------------------------------------------------------
# chao1_ci
#
# The docs name the EstimateS equations used. With S observed taxa, F1
# singletons, F2 doubletons and T = Chao1 - S:
#   Eq 5  var = F2*( (F1/F2)^2/2 + (F1/F2)^3 + (F1/F2)^4/4 )
#   Eq 6  var = F1(F1-1)/(2(F2+1)) + F1(2F1-1)^2/(4(F2+1)^2)
#               + F1^2 F2 (F1-1)^2/(4(F2+1)^4)
#   Eq 7  var = F1(F1-1)/2 + F1(2F1-1)^2/4 - F1^4/(4 Chao1)
#   Eq 13 K = exp(z*sqrt(ln(1+var/T^2))),  CI = (S + T/K, S + T*K)
# The 1/4 in Eq 5 also follows from the delta method: with r = F1/F2,
# var = sum_i (dChao1/dF_i)^2 F_i - Chao1 = F2*(r^2/2 + r^3 + r^4/4).
# ---------------------------------------------------------------------------


def _eq13(s_obs, chao, var, z=1.96):
    t = chao - s_obs
    k = math.exp(z * math.sqrt(math.log(1 + var / t**2)))
    return s_obs + t / k, s_obs + t * k


def test_chao1_ci__bias_corrected_uses_equations_6_and_13():
    # S=7, F1=3, F2=2. Chao1 = 7 + 3*2/(2*3) = 8 (documented bias-corrected form).
    # Eq 6: 6/6 + 3*25/36 + 9*2*4/(4*81) = 1 + 75/36 + 2/9.
    counts = [1, 1, 1, 2, 2, 5, 10, 0, 0]
    var = 1 + 75 / 36 + 2 / 9
    np.testing.assert_allclose(chao1_ci(counts), _eq13(7, 8, var), rtol=1e-12)


def test_chao1_ci__uncorrected_uses_equations_5_and_13():
    # S=6, F1=4, F2=1, r=4. Chao1 = 6 + 16/2 = 14 (documented uncorrected form).
    # Eq 5: 1*(16/2 + 64 + 256/4) = 136.
    counts = [1, 1, 1, 1, 2, 9]
    expected = _eq13(6, 14, 136)
    np.testing.assert_allclose(chao1_ci(counts, bias_corrected=False), expected, rtol=1e-9)


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__no_doubletons_uses_equations_7_and_13(bias_corrected):
    # S=6, F1=4, F2=0. Documented: bias-corrected form is used either way,
    # Chao1 = 6 + 4*3/2 = 12. Eq 7: 6 + 4*49/4 - 256/48 = 55 - 16/3.
    counts = [1, 1, 1, 1, 7, 9]
    expected = _eq13(6, 12, 55 - 16 / 3)
    got = chao1_ci(counts, bias_corrected=bias_corrected)
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_chao1_ci__zscore_changes_width_as_in_equation_13():
    # Eq 13: (lower-S)*(upper-S) = T^2 for every z, and z = 0 gives K = 1, so
    # both limits equal Chao1. Same data as the bias-corrected test: S=7, T=1.
    counts = [1, 1, 1, 2, 2, 5, 10]
    var = 1 + 75 / 36 + 2 / 9
    lower, upper = chao1_ci(counts, zscore=2.576)
    np.testing.assert_allclose((lower, upper), _eq13(7, 8, var, z=2.576), rtol=1e-12)
    assert (lower - 7) * (upper - 7) == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(chao1_ci(counts, zscore=0), (8, 8), rtol=1e-12)


def test_chao1_ci__no_singletons_is_centred_on_equation_14():
    # Eq 14: limits are S/(1-P) -/+ z*(half-width), P = exp(-N/S), the lower one
    # floored at S. 60 doubletons: N/S = 2 and the floor is inactive. Only the
    # centre, linearity in z and the floor are checked: the manual was not
    # available offline to confirm the exact half-width expression.
    counts = [2] * 60
    centre = 60 / (1 - math.exp(-2))
    lo1, hi1 = chao1_ci(counts, zscore=1.0)
    lo2, hi2 = chao1_ci(counts, zscore=2.0)
    assert (lo1 + hi1) / 2 == pytest.approx(centre, rel=1e-12)
    assert (lo2 + hi2) / 2 == pytest.approx(centre, rel=1e-12)
    assert hi2 - centre == pytest.approx(2 * (hi1 - centre), rel=1e-9)
    assert chao1_ci([5, 6, 7])[0] == pytest.approx(3.0)  # floor: lower >= S


# ---------------------------------------------------------------------------
# mixing_power: documented formula prop_mix^r = sum_i z_i * prop_i^r
# ---------------------------------------------------------------------------

MIXING_EXPONENTS = [
    s * e
    for e in (1, 2, 3, 4, 1 / 3, 2 / 3, 4 / 3, 0.5, 1.5, 0.125, 0.25, 0.375,
              0.625, 0.75, 0.875, 2.7, 0.6)
    for s in (1, -1)
]


@pytest.mark.parametrize("r", MIXING_EXPONENTS)
def test_mixing_power__matches_documented_formula(r):
    # Documented formula, evaluated in logs. The docs mention special-cased
    # routines for common powers, so many exponents are covered.
    z, p = [0.2, 0.5, 0.3], [1.7, 4.0, 9.5]
    expected = math.exp(math.log(sum(a * math.exp(r * math.log(b)) for a, b in zip(z, p))) / r)
    assert mixing_power(z, p, r) == pytest.approx(expected, rel=1e-12)


def test_mixing_power__hand_computed_values():
    # Documented formula with z = (1/2, 1/2), props = (1, 4):
    #   r=2:   sqrt((1+16)/2);  r=-1: 1/((1+1/4)/2) = 1.6;  r=0.5: ((1+2)/2)^2 = 2.25
    #   r=1.5: ((1+8)/2)^(2/3) = 4.5^(2/3)
    z, p = [0.5, 0.5], [1.0, 4.0]
    assert mixing_power(z, p, 2) == pytest.approx(math.sqrt(8.5), rel=1e-12)
    assert mixing_power(z, p, -1) == pytest.approx(1.6, rel=1e-12)
    assert mixing_power(z, p, 0.5) == pytest.approx(2.25, rel=1e-12)
    assert mixing_power(z, p, 1.5) == pytest.approx(4.5 ** (2 / 3), rel=1e-12)


def test_mixing_power__documented_example():
    # Docstring example: DIPPR9B liquid thermal conductivity, r = -2.
    got = mixing_power([0.258, 0.742], [0.1692, 0.1528], -2)
    assert got == pytest.approx(0.15657104706719646, rel=1e-12)


@pytest.mark.parametrize("r", MIXING_EXPONENTS)
def test_mixing_power__equal_components_return_that_value(r):
    # Formula with prop_i = c and sum z_i = 1: (c^r)^(1/r) = c.
    assert mixing_power([0.25, 0.35, 0.4], [3.2, 3.2, 3.2], r) == pytest.approx(3.2, rel=1e-12)


def test_mixing_power__increases_with_exponent():
    # Power mean inequality: M_r is strictly increasing in r for unequal props,
    # and lies between min(props) and max(props).
    vals = [mixing_power([0.3, 0.7], [1.0, 5.0], r) for r in sorted(MIXING_EXPONENTS)]
    assert all(a < b for a, b in zip(vals, vals[1:]))
    assert 1.0 < vals[0] and vals[-1] < 5.0


# ---------------------------------------------------------------------------
# osrt: Hayter's one-sided studentised range test
#
# Hayter (1990), cited by the docs, for groups in their hypothesised order:
#   h = max_{i<j} (xbar_j - xbar_i) / (s/sqrt(n)),   df = N - k.
# Every group below is mean + (-2,-1,0,1,2), so n=5, the within-group sum of
# squares is 10, s^2 = 10k/(5k-k) = 2.5 and s/sqrt(n) = sqrt(1/2).
# ---------------------------------------------------------------------------


def _osrt_frame(means, names="abcdef"):
    return pd.DataFrame(
        [(g, m + d) for g, m in zip(names, means) for d in (-2, -1, 0, 1, 2)],
        columns=["g", "v"],
    )


def _osrt(frame, **kwargs):
    return sp.test_osrt(frame, val_col="v", group_col="g", **kwargs)


def test_osrt__increasing_means_statistic_and_df():
    # Hayter formula: means 0,1,3 -> h = (3-0)/sqrt(1/2) = 3*sqrt(2), df = 15-3.
    _, stat, df = _osrt(_osrt_frame([0, 1, 3]))
    assert stat == pytest.approx(3 * math.sqrt(2), rel=1e-12)
    assert df == 12


def test_osrt__p_value_is_tukey_tail_probability():
    # Docs: "P values are computed from the Tukey distribution." Published Tukey
    # tables give q(0.05; k=3, df=12) = 3.77, so h = 3.77 must give p = 0.05.
    p, stat, _ = _osrt(_osrt_frame([0, 1.0, 3.77 * math.sqrt(0.5)]))
    assert stat == pytest.approx(3.77, rel=1e-12)
    assert p == pytest.approx(0.05, abs=5e-4)


@pytest.mark.parametrize("sizes", [(5, 5), (4, 7)])
def test_osrt__two_groups_equal_pooled_t_test(sizes):
    # Identity: for k=2 the studentised range is sqrt(2)*|t|, so the Tukey tail
    # probability equals the two-sided pooled-variance t-test p value.
    rng = np.random.default_rng(3)
    a, b = rng.normal(0.0, 1.0, sizes[0]), rng.normal(1.5, 1.0, sizes[1])
    assert b.mean() > a.mean()
    frame = pd.DataFrame({"g": ["a"] * sizes[0] + ["b"] * sizes[1], "v": np.r_[a, b]})
    ref = ttest_ind(b, a, equal_var=True)
    p, stat, df = _osrt(frame)
    assert stat == pytest.approx(math.sqrt(2) * ref.statistic, rel=1e-10)
    assert p == pytest.approx(ref.pvalue, rel=1e-6)
    assert df == sum(sizes) - 2


def test_osrt__only_increases_count_towards_the_statistic():
    # Hayter's h is one-sided: means 3,0,1 have pairwise differences (later minus
    # earlier) -3, -2, +1, so h = 1/sqrt(1/2) = sqrt(2), not 3*sqrt(2).
    _, stat, _ = _osrt(_osrt_frame([3, 0, 1]))
    assert stat == pytest.approx(math.sqrt(2), rel=1e-12)


def test_osrt__decreasing_trend_is_not_evidence_for_the_ordered_alternative():
    # Docs: "Tests a hypothesis against an ordered alternative." With strictly
    # decreasing means every later-minus-earlier difference is negative, so the
    # test must not reject; the Tukey tail at any q <= 0 is 1.
    p, stat, _ = _osrt(_osrt_frame([10, 5, 0]))
    assert stat <= 0
    assert p == pytest.approx(1.0)


def test_osrt__sort_controls_the_group_order():
    # Docs: sort=True sorts by group; the default keeps the given order. Groups
    # c,b,a appear with means 0,1,3: increasing as given, decreasing when sorted.
    frame = _osrt_frame([0, 1, 3], names="cba")
    assert _osrt(frame)[1] == pytest.approx(3 * math.sqrt(2), rel=1e-12)
    assert _osrt(frame, sort=True)[1] <= 0


# ---------------------------------------------------------------------------
# invwishart_entropy
#
# Taking -E[log f] of the documented density, with E[log|S|] = log|Psi| -
# p log 2 - psi_p(nu/2) and E[tr(Psi S^-1)] = nu p, gives (also Gupta &
# Srivastava 2010, cited):
#   H = (p+1)/2 log|Psi| - p(p+1)/2 log 2 + log Gamma_p(nu/2) + nu p/2
#       - (nu+p+1)/2 * sum_{i=1..p} psi((nu+1-i)/2)
# ---------------------------------------------------------------------------


def test_invwishart_entropy__one_dimension_closed_form():
    # p=1, nu=2, Psi=1 in the formula above: -log 2 + log Gamma(1) + 1 - 2 psi(1)
    #   = 1 - log 2 + 2*gamma.
    expected = 1 - math.log(2) + 2 * EULER_GAMMA
    assert float(invwishart.entropy(2, 1)) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("nu, psi", [(1, 1.0), (3, 2.5), (7, 0.4)])
def test_invwishart_entropy__one_dimension_is_inverse_gamma(nu, psi):
    # Docs: W_1^-1(nu, psi) is inverse gamma with shape nu/2 and scale psi/2,
    # whose entropy is a + log(b Gamma(a)) - (1+a) psi(a).
    a, b = nu / 2, psi / 2
    expected = a + math.log(b) + math.lgamma(a) - (1 + a) * float(sc.digamma(a))
    assert float(invwishart.entropy(nu, psi)) == pytest.approx(expected, rel=1e-10)


def test_invwishart_entropy__two_dimensions_hand_derived():
    # p=2, nu=2 in the formula above. Gamma_2(1) = sqrt(pi)*Gamma(1)*Gamma(1/2) = pi,
    # psi(1) + psi(1/2) = -2*gamma - 2 log 2, so
    #   H = 1.5 log|Psi| + 2 log 2 + log(pi) + 2 + 5*gamma.
    psi = np.array([[2.0, 0.5], [0.5, 1.0]])  # |Psi| = 1.75
    expected = (1.5 * math.log(1.75) + 2 * math.log(2) + math.log(math.pi) + 2
                + 5 * EULER_GAMMA)
    assert float(invwishart.entropy(2, psi)) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("nu", [3, 5, 12])
def test_invwishart_entropy__three_dimensions_general_formula(nu):
    # General formula in the section comment, with Gamma_3 written out:
    #   log Gamma_3(a) = 3/2 log(pi) + sum_{j=0..2} log Gamma(a - j/2).
    psi = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    a, p = nu / 2, 3
    log_gamma_p = 1.5 * math.log(math.pi) + sum(math.lgamma(a - j / 2) for j in range(p))
    expected = (
        (p + 1) / 2 * math.log(np.linalg.det(psi))
        - p * (p + 1) / 2 * math.log(2)
        + log_gamma_p
        + nu * p / 2
        - (nu + p + 1) / 2 * sum(float(sc.digamma((nu + 1 - i) / 2)) for i in range(1, p + 1))
    )
    assert float(invwishart.entropy(nu, psi)) == pytest.approx(expected, rel=1e-10)


def test_invwishart_entropy__is_minus_mean_log_of_documented_density():
    # Definition H = -E[log f(S)] with the documented density f, evaluated here on
    # draws S = W^-1, W = G^T G, rows of G ~ N(0, Psi^-1) (docs: S^-1 is Wishart).
    # Standard error is about 0.02, so this checks the closed form independently.
    rng = np.random.default_rng(0)
    nu, p, n = 6, 2, 50_000
    psi = np.array([[2.0, 0.5], [0.5, 1.0]])
    g = rng.normal(size=(n, nu, p)) @ np.linalg.cholesky(np.linalg.inv(psi)).T
    w = np.einsum("nij,nik->njk", g, g)
    log_gamma_p = 0.5 * math.log(math.pi) + math.lgamma(nu / 2) + math.lgamma(nu / 2 - 0.5)
    log_f = (
        nu / 2 * math.log(np.linalg.det(psi))
        - nu * p / 2 * math.log(2)
        + (nu + p + 1) / 2 * np.linalg.slogdet(w)[1]
        - log_gamma_p
        - np.einsum("ij,nji->n", psi, w) / 2
    )
    assert float(invwishart.entropy(nu, psi)) == pytest.approx(-log_f.mean(), abs=0.1)


def test_invwishart_entropy__scaling_identity():
    # Change of variables: S -> cS on symmetric p x p matrices has Jacobian
    # c^(p(p+1)/2), so H(c*Psi) = H(Psi) + p(p+1)/2 * log c. Here p=2, c=7.
    psi = np.array([[2.0, 0.5], [0.5, 1.0]])
    diff = float(invwishart.entropy(6, 7 * psi)) - float(invwishart.entropy(6, psi))
    assert diff == pytest.approx(3 * math.log(7), rel=1e-10)


def test_invwishart_entropy__frozen_distribution_agrees():
    # Docs: the frozen object has the same methods with df and scale held fixed.
    # Value from the hand-derived p=2, nu=2 case with Psi = I (log|Psi| = 0).
    expected = 2 * math.log(2) + math.log(math.pi) + 2 + 5 * EULER_GAMMA
    assert float(invwishart(2, np.eye(2)).entropy()) == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------------------
# yulesimon_cdf: documented pmf f(k) = alpha * B(k, alpha+1), k = 1, 2, ...
# ---------------------------------------------------------------------------


def _yule_pmf(k, a):
    # Documented pmf, with B(x,y) = Gamma(x)Gamma(y)/Gamma(x+y).
    return a * math.exp(math.lgamma(k) + math.lgamma(a + 1) - math.lgamma(k + a + 1))


def test_yulesimon_cdf__alpha_one_telescopes():
    # alpha=1: f(k) = B(k,2) = 1/(k(k+1)), so F(k) = k/(k+1).
    k = np.array([1, 2, 3, 10, 999])
    np.testing.assert_allclose(yulesimon.cdf(k, 1), k / (k + 1), rtol=1e-12)


def test_yulesimon_cdf__alpha_two_telescopes():
    # alpha=2: f(k) = 2 B(k,3) = 4/(k(k+1)(k+2)), so F(k) = 1 - 2/((k+1)(k+2)).
    k = np.array([1, 2, 3, 10, 50])
    np.testing.assert_allclose(yulesimon.cdf(k, 2), 1 - 2 / ((k + 1) * (k + 2)), rtol=1e-12)


@pytest.mark.parametrize("alpha", [0.5, 3.7, 11.0])
def test_yulesimon_cdf__is_running_sum_of_documented_pmf(alpha):
    # Definition of the CDF applied to the documented pmf.
    ks = np.arange(1, 41)
    expected = np.cumsum([_yule_pmf(int(k), alpha) for k in ks])
    np.testing.assert_allclose(yulesimon.cdf(ks, alpha), expected, rtol=1e-10)


def test_yulesimon_cdf__step_function_between_and_below_support():
    # Support is k >= 1, so F = 0 below 1 and F is constant between integers.
    # With alpha=1, F(k) = k/(k+1).
    got = yulesimon.cdf([-3, 0, 0.99, 1.5, 2.999, 3.0], 1)
    np.testing.assert_allclose(got, [0, 0, 0, 1 / 2, 2 / 3, 3 / 4], rtol=1e-12, atol=1e-15)


def test_yulesimon_cdf__loc_shifts_the_distribution():
    # Docs: f(k, alpha, loc) = f(k - loc, alpha), so F(5; loc=2) = F(3) = 3/4 at alpha=1.
    assert yulesimon.cdf(5, 1, loc=2) == pytest.approx(0.75, rel=1e-12)


# ---------------------------------------------------------------------------
# mean_squared_log_error
#   MSLE = 1/n sum (log(1+y) - log(1+yhat))^2,   RMSLE = sqrt(MSLE)
# Data are built as expm1(...) so that every log(1+y) is an exact integer.
# ---------------------------------------------------------------------------


def test_mean_squared_log_error__matches_documented_formula():
    # Log errors are -1, 0, 2: MSLE = (1+0+4)/3.
    y_true, y_pred = np.expm1([1.0, 2.0, 3.0]), np.expm1([2.0, 2.0, 1.0])
    assert MeanSquaredLogError()(y_true, y_pred) == pytest.approx(5 / 3, rel=1e-12)


def test_mean_squared_log_error__square_root_gives_rmsle():
    # Docs: square_root=True returns RMSLE = sqrt(MSLE) = sqrt(5/3) on the same data.
    y_true, y_pred = np.expm1([1.0, 2.0, 3.0]), np.expm1([2.0, 2.0, 1.0])
    rmsle = MeanSquaredLogError(square_root=True)(y_true, y_pred)
    assert rmsle == pytest.approx(math.sqrt(5 / 3), rel=1e-12)


def test_mean_squared_log_error__documented_example():
    # Docstring example rounds to 0.017; the formula gives log(5/4)^2 / 3.
    got = MeanSquaredLogError()(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0]))
    assert got == pytest.approx(math.log(5 / 4) ** 2 / 3, rel=1e-12)
    assert round(float(got), 3) == 0.017


def test_mean_squared_log_error__multioutput_raw_and_average():
    # Per-column formula: column a has log errors 1,1 -> 1; column b has 0,3 -> 4.5.
    # uniform_average is their mean, 2.75.
    y_true = pd.DataFrame({"a": np.expm1([1.0, 2.0]), "b": np.expm1([1.0, 4.0])})
    y_pred = pd.DataFrame({"a": np.expm1([2.0, 3.0]), "b": np.expm1([1.0, 1.0])})
    raw = MeanSquaredLogError(multioutput="raw_values")(y_true, y_pred)
    np.testing.assert_allclose(np.ravel(raw), [1.0, 4.5], rtol=1e-12)
    assert MeanSquaredLogError()(y_true, y_pred) == pytest.approx(2.75, rel=1e-12)


def test_mean_squared_log_error__by_index_returns_each_squared_log_error():
    # Docs: by_index=True returns the metric at each time point, i.e. the single
    # term (log(1+y) - log(1+yhat))^2 of the formula: 1, 0, 4.
    y_true, y_pred = pd.Series(np.expm1([1.0, 2.0, 3.0])), pd.Series(np.expm1([2.0, 2.0, 1.0]))
    got = MeanSquaredLogError(by_index=True)(y_true, y_pred)
    np.testing.assert_allclose(np.ravel(got), [1.0, 0.0, 4.0], rtol=1e-12, atol=1e-12)


def test_mean_squared_log_error__by_index_with_square_root_is_on_the_root_scale():
    # Docs: by_index returns "the metric value at each time point", and with
    # square_root=True the metric is RMSLE. Every log error is 3 here, so RMSLE = 3,
    # and each index must give 3 whether "value at a time point" means the formula
    # on that point alone (sqrt(3^2)) or a jackknife pseudo-value (n*3 - (n-1)*3).
    y_true, y_pred = pd.Series(np.expm1([1.0, 2.0, 3.0])), pd.Series(np.expm1([4.0, 5.0, 6.0]))
    metric = MeanSquaredLogError(square_root=True, by_index=True)
    np.testing.assert_allclose(np.ravel(metric(y_true, y_pred)), [3.0, 3.0, 3.0], rtol=1e-12)


def test_mean_squared_log_error__targets_between_minus_one_and_zero():
    # The documented formula is defined for every y > -1 and states no clipping:
    # y = (-0.5, 0), yhat = (0, 0) -> (log(0.5)^2 + 0)/2.
    got = MeanSquaredLogError()(np.array([-0.5, 0.0]), np.array([0.0, 0.0]))
    assert got == pytest.approx(math.log(2) ** 2 / 2, rel=1e-12)


# ---------------------------------------------------------------------------
# psd_array_multitaper
# ---------------------------------------------------------------------------


def _plus_minus_one_signal(n, seed=0):
    x = np.repeat([1.0, -1.0], n // 2)
    np.random.default_rng(seed).shuffle(x)
    return x


def test_psd_array_multitaper__frequency_grid():
    # Docs: "freqs" are the frequency points in Hz of the PSD; for a real signal of
    # n samples these are k*sfreq/n, k = 0..n/2, cut to [fmin, fmax].
    x = _plus_minus_one_signal(256)
    psd, freqs = psd_array_multitaper(x, 128.0, verbose=False)
    np.testing.assert_allclose(freqs, np.arange(129) * 0.5, atol=1e-12)
    assert psd.shape == (129,)
    psd2, freqs2 = psd_array_multitaper(x, 128.0, fmin=10, fmax=20, verbose=False)
    np.testing.assert_allclose(freqs2, np.arange(20, 41) * 0.5, atol=1e-12)
    np.testing.assert_allclose(psd2, psd[20:41], rtol=1e-12)


def test_psd_array_multitaper__full_psd_integrates_to_signal_power():
    # Parseval with unit-energy tapers: a one-sided PSD in units^2/Hz sums to
    # sum_t w_t^2 x_t^2, which is 1 for every taper when x_t = +/-1.
    fs, n = 200.0, 400
    psd, _ = psd_array_multitaper(
        _plus_minus_one_signal(n), fs, normalization="full", verbose=False
    )
    assert psd.sum() * fs / n == pytest.approx(1.0, rel=0.01)


def test_psd_array_multitaper__full_is_length_divided_by_sampling_rate():
    # Docs: "full" normalises by the sampling rate as well as the length, "length"
    # by the length only, so full = length / sfreq.
    x = np.random.default_rng(1).normal(size=300)
    length, _ = psd_array_multitaper(x, 250.0, verbose=False)
    full, _ = psd_array_multitaper(x, 250.0, normalization="full", verbose=False)
    np.testing.assert_allclose(full, length / 250.0, rtol=1e-12)


@pytest.mark.parametrize("bandwidth", [4.0, 8.0])
def test_psd_array_multitaper__sinusoid_power_stays_within_half_bandwidth(bandwidth):
    # Docs: frequencies within +/- bandwidth/2 are smoothed together, and low_bias
    # keeps tapers with more than 90% of their energy in that band. A sinusoid of
    # amplitude A has power A^2/2, so more than 90% of A^2/2 lies in f0 +/- bw/2,
    # while the narrower band f0 +/- bw/4 holds roughly half of it.
    fs, n, f0, amp = 200.0, 800, 50.0, 3.0
    x = amp * np.sin(2 * np.pi * f0 * np.arange(n) / fs)
    psd, freqs = psd_array_multitaper(
        x, fs, bandwidth=bandwidth, normalization="full", verbose=False
    )
    df = fs / n
    assert psd.sum() * df == pytest.approx(amp**2 / 2, rel=0.02)
    wide = psd[np.abs(freqs - f0) <= bandwidth / 2].sum() * df / (amp**2 / 2)
    narrow = psd[np.abs(freqs - f0) <= bandwidth / 4].sum() * df / (amp**2 / 2)
    assert wide > 0.9
    assert 0.35 < narrow < 0.7


def test_psd_array_multitaper__default_bandwidth_is_eight_bins():
    # Docs: default bandwidth is 8 * (sfreq / n_times).
    x = np.random.default_rng(2).normal(size=500)
    default, _ = psd_array_multitaper(x, 100.0, verbose=False)
    explicit, _ = psd_array_multitaper(x, 100.0, bandwidth=8 * 100.0 / 500, verbose=False)
    np.testing.assert_allclose(default, explicit, rtol=1e-12)


def test_psd_array_multitaper__remove_dc_subtracts_the_mean():
    # Docs: remove_dc subtracts the mean first. So a constant has zero spectrum and
    # an added offset changes nothing; with remove_dc=False a constant c keeps power c^2.
    n, fs = 256, 64.0
    x = np.random.default_rng(4).normal(size=n)
    np.testing.assert_allclose(
        psd_array_multitaper(np.full(n, 5.0), fs, verbose=False)[0], 0, atol=1e-20
    )
    np.testing.assert_allclose(
        psd_array_multitaper(x + 5, fs, verbose=False)[0],
        psd_array_multitaper(x, fs, verbose=False)[0],
        rtol=1e-6,
    )
    kept, _ = psd_array_multitaper(
        np.full(n, 5.0), fs, remove_dc=False, normalization="full", verbose=False
    )
    assert kept.sum() * fs / n == pytest.approx(25.0, rel=0.01)


@pytest.mark.parametrize("adaptive", [False, True])
def test_psd_array_multitaper__white_noise_level(adaptive):
    # White noise of variance s^2 has a flat one-sided PSD of 2 s^2/fs between DC
    # and Nyquist (it must integrate to s^2 over [0, fs/2]). Averaged over 200 rows.
    fs, sigma = 100.0, 1.5
    x = np.random.default_rng(5).normal(scale=sigma, size=(200, 256))
    psd, freqs = psd_array_multitaper(
        x, fs, adaptive=adaptive, normalization="full", verbose=False
    )
    inside = (freqs > 5) & (freqs < 45)
    assert psd[:, inside].mean() == pytest.approx(2 * sigma**2 / fs, rel=0.03)


def test_psd_array_multitaper__complex_output_shapes_and_batching():
    # Docs: shape (..., n_freqs) for power and (..., n_tapers, n_freqs) for complex,
    # with taper weights returned as well. Rows are independent signals.
    x = np.random.default_rng(6).normal(size=(2, 3, 200))
    power, freqs = psd_array_multitaper(x, 100.0, verbose=False)
    assert power.shape == (2, 3, 101)
    np.testing.assert_allclose(
        power[1, 2], psd_array_multitaper(x[1, 2], 100.0, verbose=False)[0], rtol=1e-12
    )
    coefs, freqs_c, weights = psd_array_multitaper(x, 100.0, output="complex", verbose=False)
    n_tapers = coefs.shape[-2]
    assert coefs.shape == (2, 3, n_tapers, 101)
    assert np.iscomplexobj(coefs)
    assert np.size(weights) == n_tapers
    # Slepian (1978): about 2NW tapers are concentrated; NW = 4 by default.
    assert 6 <= n_tapers <= 8
    np.testing.assert_allclose(freqs_c, freqs)


# ---------------------------------------------------------------------------
# cholesky_update: documented as the Cholesky factor of L @ L.T + coef * x @ x.T
# (jax defaults to float32, hence the tolerances)
# ---------------------------------------------------------------------------


def _spd_factor(rng, d):
    a = rng.normal(size=(d, d))
    return np.linalg.cholesky(a @ a.T + d * np.eye(d)).astype(np.float32)


def test_cholesky_update__two_by_two_by_hand():
    # Definition: L=I, x=(1,1) gives [[2,1],[1,2]], whose factor is
    # [[sqrt(2), 0], [1/sqrt(2), sqrt(3/2)]].
    got = np.asarray(cholesky_update(np.eye(2, dtype=np.float32), np.ones(2, np.float32)))
    expected = [[math.sqrt(2), 0], [1 / math.sqrt(2), math.sqrt(1.5)]]
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


def test_cholesky_update__scalar_case():
    # Definition for d=1: sqrt(L^2 + coef*x^2) = sqrt(9 + 2*4) = sqrt(17).
    got = cholesky_update(np.array([[3.0]], np.float32), np.array([2.0], np.float32), 2.0)
    assert float(np.asarray(got)[0, 0]) == pytest.approx(math.sqrt(17), rel=1e-5)


@pytest.mark.parametrize("coef", [1.0, 0.37, 4.0, -0.2])
def test_cholesky_update__reconstructs_the_updated_matrix(coef):
    # Definition: M = L @ L.T + coef*x x^T, M' = R @ R.T with R lower triangular and
    # a positive diagonal; that factor is unique, so R @ R.T must equal M.
    rng = np.random.default_rng(7)
    chol = _spd_factor(rng, 5)
    x = rng.normal(size=5).astype(np.float32)
    target = chol @ chol.T + coef * np.outer(x, x)
    assert np.linalg.eigvalsh(target).min() > 0
    got = np.asarray(cholesky_update(chol, x, coef))
    np.testing.assert_allclose(got @ got.T, target, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got, np.tril(got), atol=1e-6)
    assert (np.diag(got) > 0).all()


def test_cholesky_update__determinant_lemma():
    # Matrix determinant lemma: det(A + c x x^T) = det(A) (1 + c x^T A^-1 x).
    rng = np.random.default_rng(8)
    chol = _spd_factor(rng, 4)
    x = rng.normal(size=4).astype(np.float32)
    a = (chol @ chol.T).astype(float)
    expected = np.linalg.det(a) * (1 + 0.8 * x @ np.linalg.solve(a, x))
    got = np.asarray(cholesky_update(chol, x, 0.8))
    assert float(np.prod(np.diag(got)) ** 2) == pytest.approx(expected, rel=1e-3)


def test_cholesky_update__zero_update_returns_the_input():
    # Definition: coef=0 or x=0 leaves L @ L.T, and so its factor, unchanged.
    rng = np.random.default_rng(9)
    chol = _spd_factor(rng, 3)
    x = rng.normal(size=3).astype(np.float32)
    np.testing.assert_allclose(np.asarray(cholesky_update(chol, x, 0.0)), chol, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(cholesky_update(chol, 0 * x)), chol, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios
#
# OWA weights act on returns sorted in ascending order. The CVaR range is
# CVaR_alpha of losses plus CVaR_beta of gains, so weights @ sort(X) must equal
# CVaR_alpha(X) + CVaR_beta(-X). CVaR is Rockafellar & Uryasev's, as documented
# for riskfolio's CVaR: min_v v + 1/alpha * sum_i p_i max(-X_i - v, 0).
# ---------------------------------------------------------------------------


def _cvar(x, p, a):
    # The minimum is attained at one of the losses, so a scan over them is exact.
    return min(v + (p * np.maximum(-x - v, 0)).sum() / a for v in -x)


def test_owa_cvrg_scenarios__equal_probabilities():
    # Each tail averages alpha*T scenarios. T=10, alpha=0.2: the two worst returns
    # get -1/2 each and the two best +1/2 each.
    x = np.array([0.03, -0.01, 0.05, -0.04, 0.0, 0.02, -0.02, 0.01, 0.04, -0.03])
    w = rk.owa_cvrg_scenarios(x, np.full(10, 0.1), alpha=0.2)
    np.testing.assert_allclose(np.ravel(w), [-0.5, -0.5, 0, 0, 0, 0, 0, 0, 0.5, 0.5], atol=1e-12)
    assert w.shape == (10, 1)


def test_owa_cvrg_scenarios__default_levels_and_beta_none():
    # Docs: alpha defaults to 0.05 and beta=None copies alpha. With T=30 the tail
    # holds 1.5 scenarios: 1/(0.05*30) = 2/3 on the extreme and 1/3 on the next one.
    x = np.random.default_rng(10).normal(size=30)
    w = np.ravel(rk.owa_cvrg_scenarios(x, np.full(30, 1 / 30)))
    expected = np.zeros(30)
    expected[:2], expected[-2:] = [-2 / 3, -1 / 3], [1 / 3, 2 / 3]
    np.testing.assert_allclose(w, expected, atol=1e-10)


def test_owa_cvrg_scenarios__unequal_probabilities_by_hand():
    # Sorted returns -.05,-.03,.01,.02,.04 with probabilities .1,.15,.2,.3,.25.
    # Loss tail 0.2 takes .1 and .1 -> -1/2, -1/2. Gain tail 0.3 takes .25 of the
    # best return and .05 of the next -> 5/6, 1/6.
    x = np.array([-0.05, 0.02, 0.01, -0.03, 0.04])
    p = np.array([0.10, 0.30, 0.20, 0.15, 0.25])
    w = np.ravel(rk.owa_cvrg_scenarios(x, p, alpha=0.2, beta=0.3))
    np.testing.assert_allclose(w, [-0.5, -0.5, 0, 1 / 6, 5 / 6], atol=1e-12)


@pytest.mark.parametrize("alpha, beta", [(0.05, None), (0.1, 0.25), (0.3, 0.07)])
def test_owa_cvrg_scenarios__weighted_sum_is_the_cvar_range(alpha, beta):
    # Rockafellar-Uryasev CVaR of losses and of gains, random unequal probabilities.
    rng = np.random.default_rng(11)
    x = rng.normal(0.001, 0.02, 60)
    p = rng.dirichlet(np.ones(60))
    w = np.ravel(rk.owa_cvrg_scenarios(x, p, alpha=alpha, beta=beta))
    expected = _cvar(x, p, alpha) + _cvar(-x, p, alpha if beta is None else beta)
    assert w @ np.sort(x) == pytest.approx(expected, rel=1e-9)


def test_owa_cvrg_scenarios__weights_sum_to_zero():
    # Each CVaR is a mean over its tail (weights sum to 1), so the range is
    # unchanged by adding a constant to all returns: the weights sum to 0.
    rng = np.random.default_rng(12)
    w = rk.owa_cvrg_scenarios(rng.normal(size=25), rng.dirichlet(np.ones(25)), 0.1, 0.2)
    assert float(np.sum(w)) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# degree_days_below_approximation
#
# Documented daily value, for threshold t:
#   t > tasmax          : t - tas
#   tasmax >= t > tas   : (t - tasmin)/2 - (tasmax - t)/4
#   tas >= t > tasmin   : (t - tasmin)/4
#   tasmin > t          : 0
# ---------------------------------------------------------------------------


def _daily(values, units="degC", start="2001-01-01"):
    # A scalar becomes three identical days (xclim needs three dates to infer the
    # daily frequency), so single-day values below are multiplied by 3.
    values = np.full(3, float(values)) if np.isscalar(values) else np.asarray(values, float)
    time = pd.date_range(start, periods=values.size, freq="D")
    return xr.DataArray(values, dims="time", coords={"time": time}, attrs={"units": units})


def _dd(tasmax, tasmin, tas, thresh, freq="YS"):
    out = degree_days_below_approximation(tasmax, tasmin, tas, thresh, freq)
    return np.ravel(convert_units_to(out, "K d").values)


@pytest.mark.parametrize(
    "thresh, expected",
    [
        (25, 11.0),  # above tasmax: 25 - 14
        (18, 3.5),  # tas < t < tasmax: 8/2 - 2/4
        (12, 0.5),  # tasmin < t < tas: 2/4
        (5, 0.0),  # below tasmin
    ],
)
def test_degree_days_below_approximation__four_documented_cases(thresh, expected):
    # Documented piecewise formula for a day with tasmax=20, tasmin=10, tas=14.
    got = _dd(_daily(20), _daily(10), _daily(14), f"{thresh} degC")
    np.testing.assert_allclose(got, [3 * expected], atol=1e-9)


def test_degree_days_below_approximation__sums_days_within_each_period():
    # Documented: degree days are accumulated over `freq`. Every day contributes 3.5
    # (case tas < t < tasmax): January has 31 days, February 2001 has 28.
    n = 59
    got = _dd(_daily([20] * n), _daily([10] * n), _daily([14] * n), "18 degC", "MS")
    np.testing.assert_allclose(got, [31 * 3.5, 28 * 3.5], rtol=1e-9)


def test_degree_days_below_approximation__threshold_equal_to_tasmax():
    # Documented second case includes t = tasmax: (20-10)/2 - 0 = 5 per day.
    got = _dd(_daily(20), _daily(10), _daily(14), "20 degC")
    np.testing.assert_allclose(got, [3 * 5.0], atol=1e-9)


def test_degree_days_below_approximation__threshold_equal_to_tas():
    # Documented third case includes t = tas: (14-10)/4 = 1 per day.
    got = _dd(_daily(20), _daily(10), _daily(14), "14 degC")
    np.testing.assert_allclose(got, [3 * 1.0], atol=1e-9)


@pytest.mark.parametrize(
    "tasmax_units, tasmin_units, tas_units, thresh",
    [("K", "K", "K", "18 degC"), ("degC", "degC", "degC", "291.15 K"),
     ("degC", "degC", "K", "18 degC"), ("K", "degC", "degC", "18 degC")],
)
def test_degree_days_below_approximation__input_units_do_not_matter(
    tasmax_units, tasmin_units, tas_units, thresh
):
    # The formula uses only temperature differences, so the same physical day
    # (20/10/14 degC, threshold 18 degC -> 3.5 K d) counts the same in any unit mix.
    def series(value, units):
        return _daily(value + (273.15 if units == "K" else 0.0), units)

    got = _dd(series(20, tasmax_units), series(10, tasmin_units), series(14, tas_units), thresh)
    np.testing.assert_allclose(got, [3 * 3.5], atol=1e-6)
