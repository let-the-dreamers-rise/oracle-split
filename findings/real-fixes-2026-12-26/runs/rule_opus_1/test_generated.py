"""Unit tests for 13 functions of installed scientific packages.

Every expected value comes from the documented formula, a paper cited by the
documentation, or a mathematical identity; the source is named in a comment.
Tests that fail mark places where the code departs from that source.
"""

import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import integrate
from scipy.special import digamma, gammaln, multigammaln
from scipy.stats import chi2, invwishart, norm, yulesimon

import riskfolio as rp
import scikit_posthocs as sp
import scoringrules as sr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation


# scoringrules has a numba kernel and a plain array implementation of some
# scores; `set_config`/`config_context` document how to choose. Both must agree
# with the documentation. ("auto" may choose either, depending on the input size.)
@pytest.fixture(params=["auto", False, True], ids=["numba-auto", "numba-off", "numba-on"])
def sr_path(request):
    with sr.config_context(numba=request.param):
        yield request.param


# ---------------------------------------------------------------------------
# weighted_interval_score
#
# Source: documented formula (Bracher et al. 2021, the cited paper)
#   WIS = (w_0 |y - m| + sum_k w_k IS_{alpha_k}) / (K + 1/2)
#   IS_alpha = (u - l) + 2/alpha (l - y) 1{y < l} + 2/alpha (y - u) 1{y > u}
# Default weights: the docstring writes w_k = 2/alpha_k, but it also says that
# the default weights make WIS approximate the CRPS and calls them canonical.
# In the cited paper the canonical weights, the only ones with that property,
# are w_k = alpha_k/2 and w_0 = 1/2. The tests follow the paper.
# ---------------------------------------------------------------------------
WIS_ALPHA = np.array([0.2, 0.5])
WIS_LOWER = np.array([1.0, 2.0])
WIS_UPPER = np.array([7.0, 4.0])


def test_weighted_interval_score__explicit_weights(sr_path):
    # y=5, m=3: |y-m| = 2; IS_0.2 = 6 (inside); IS_0.5 = 2 + 4*(5-4) = 6.
    # (3*2 + 1*6 + 2*6) / 2.5 = 9.6
    out = sr.weighted_interval_score(
        5.0, 3.0, WIS_LOWER, WIS_UPPER, WIS_ALPHA,
        w_median=3.0, w_alpha=np.array([1.0, 2.0]),
    )
    assert float(out) == pytest.approx(9.6, rel=1e-10)


@pytest.mark.parametrize(
    "obs, expected",
    [
        # (0.5*2 + 0.1*6 + 0.25*6) / 2.5
        (5.0, 1.24),
        # below both intervals: IS = 6+10*1 = 16 and 2+4*2 = 10
        # (0.5*3 + 0.1*16 + 0.25*10) / 2.5
        (0.0, 2.24),
        # observation equal to the median: the median term vanishes
        # (0 + 0.1*6 + 0.25*2) / 2.5
        (3.0, 0.44),
    ],
)
def test_weighted_interval_score__default_weights_by_hand(sr_path, obs, expected):
    out = sr.weighted_interval_score(obs, 3.0, WIS_LOWER, WIS_UPPER, WIS_ALPHA)
    assert float(out) == pytest.approx(expected, rel=1e-10)


def test_weighted_interval_score__equals_mean_quantile_score(sr_path):
    # Identity in Bracher et al.: with canonical weights the WIS is the mean of
    # QS_tau(q, y) = 2 (1{y <= q} - tau)(q - y) over the 2K+1 quantile levels.
    alpha = np.array([0.1, 0.4, 0.8])
    lower = np.array([-2.0, -0.7, 0.1])
    upper = np.array([3.0, 1.9, 0.9])
    median = 0.5
    for y in (-4.0, -1.0, 0.45, 2.2, 6.0):
        levels = np.concatenate([alpha / 2, [0.5], 1 - alpha / 2])
        q = np.concatenate([lower, [median], upper])
        expected = np.mean(2 * ((y <= q) - levels) * (q - y))
        out = sr.weighted_interval_score(y, median, lower, upper, alpha)
        assert float(out) == pytest.approx(expected, rel=1e-10)


def test_weighted_interval_score__approximates_crps(sr_path):
    # Documented property: WIS ~ CRPS with the default weights. Closed form for
    # N(0,1) (Gneiting & Raftery 2007): y(2 Phi(y)-1) + 2 phi(y) - 1/sqrt(pi).
    tau = np.arange(1, 100) / 200
    for y in (-1.5, 0.3, 2.0):
        crps = y * (2 * norm.cdf(y) - 1) + 2 * norm.pdf(y) - 1 / math.sqrt(math.pi)
        out = sr.weighted_interval_score(
            y, 0.0, norm.ppf(tau), norm.ppf(1 - tau), 2 * tau
        )
        assert float(out) == pytest.approx(crps, rel=0.02)


def test_weighted_interval_score__translation_invariant(sr_path):
    # Identity: the formula depends only on differences between y, m, l and u.
    base = sr.weighted_interval_score(5.0, 3.0, WIS_LOWER, WIS_UPPER, WIS_ALPHA)
    moved = sr.weighted_interval_score(
        105.0, 103.0, WIS_LOWER + 100, WIS_UPPER + 100, WIS_ALPHA
    )
    assert float(moved) == pytest.approx(float(base), rel=1e-10)


def test_weighted_interval_score__batch_shape(sr_path):
    # Documented shapes: obs (...,), lower and upper (..., K), result (...,).
    # Values are the hand calculations above.
    out = sr.weighted_interval_score(
        np.array([5.0, 0.0]),
        np.array([3.0, 3.0]),
        np.stack([WIS_LOWER, WIS_LOWER]),
        np.stack([WIS_UPPER, WIS_UPPER]),
        WIS_ALPHA,
    )
    assert np.shape(out) == (2,)
    np.testing.assert_allclose(out, [1.24, 2.24], rtol=1e-10)


# ---------------------------------------------------------------------------
# error_spread_score
#
# Source: Christensen et al. 2015, the cited paper: ES = (s^2 - e^2 - e s g)^2,
# e = m - y, with ensemble mean m, sample standard deviation s (divisor M-1) and
# sample skewness g = M/((M-1)(M-2)) sum(((x-m)/s)^3).
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "obs, expected",
    [
        # m = 1, s^2 = 3, sum (x-m)^3 = 6, so s*g = 3/2 * 6/3 = 3
        (1.0, 9.0),  # e = 0:  (3)^2
        (2.0, 25.0),  # e = -1: (3 - 1 + 3)^2
        (3.0, 25.0),  # e = -2: (3 - 4 + 6)^2
        (-1.0, 49.0),  # e = 2:  (3 - 4 - 6)^2
    ],
)
def test_error_spread_score__skewed_ensemble_by_hand(sr_path, obs, expected):
    out = sr.error_spread_score(obs, np.array([0.0, 0.0, 3.0]))
    assert float(out) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("obs, expected", [(2.0, 1.0), (3.0, 0.0), (4.0, 9.0)])
def test_error_spread_score__symmetric_ensemble(sr_path, obs, expected):
    # Cited formula with g = 0 by symmetry: [1, 2, 3] has m = 2 and s^2 = 1, so
    # the score is (1 - (2 - obs)^2)^2.
    out = sr.error_spread_score(obs, np.array([1.0, 2.0, 3.0]))
    assert float(out) == pytest.approx(expected, abs=1e-12)


def test_error_spread_score__large_ensemble_limit(sr_path):
    # Identity: for a large ensemble every convention for the sample moments
    # tends to the moments of the law. Exp(1) has mean 1, variance 1 and
    # skewness 2, so the score tends to (1 - (1-y)^2 - 2(1-y))^2.
    M = 200_000
    fct = -np.log1p(-(np.arange(M) + 0.5) / M)
    for y in (0.0, 0.5, 2.0):
        e = 1.0 - y
        out = sr.error_spread_score(y, fct)
        assert float(out) == pytest.approx((1 - e**2 - 2 * e) ** 2, rel=1e-2)


def test_error_spread_score__reflection_and_scale(sr_path):
    # Identity: reflecting data and ensemble flips e and g together, which leaves
    # the score unchanged; scaling by c multiplies it by c^4.
    fct = np.array([0.2, 1.0, 1.1, 4.0, 7.5])
    base = float(sr.error_spread_score(2.0, fct))
    assert float(sr.error_spread_score(-2.0, -fct)) == pytest.approx(base, rel=1e-9)
    assert float(sr.error_spread_score(6.0, 3 * fct)) == pytest.approx(
        81 * base, rel=1e-9
    )


def test_error_spread_score__m_axis(sr_path):
    # Documented: m_axis is the ensemble axis. Values from the symmetric case.
    fct = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    out = sr.error_spread_score(np.array([2.0, 4.0]), fct, m_axis=0)
    np.testing.assert_allclose(out, [1.0, 9.0], atol=1e-12)


# ---------------------------------------------------------------------------
# crps_hypergeometric
#
# Source: definition of the CRPS, int (F(z) - 1{y <= z})^2 dz, and its
# equivalent E|X-y| - E|X-X'|/2 (Gneiting & Raftery 2007), with the documented
# law: m successes, n failures and k draws without replacement, so
# P(X=x) = C(m,x) C(n,k-x) / C(m+n,k).
# ---------------------------------------------------------------------------
def _hyper_pmf(m, n, k):
    return {
        x: Fraction(math.comb(m, x) * math.comb(n, k - x), math.comb(m + n, k))
        for x in range(max(0, k - n), min(m, k) + 1)
    }


def _crps_expectation(pmf, y):
    y = Fraction(y)
    first = sum(p * abs(x - y) for x, p in pmf.items())
    second = sum(p * q * abs(x - z) for x, p in pmf.items() for z, q in pmf.items())
    return float(first - second / 2)


@pytest.mark.parametrize("y", [0, 3, 5, 9, 4.5])
@pytest.mark.parametrize("m, n, k", [(7, 13, 12), (4, 9, 5), (3, 3, 3), (2, 8, 9)])
def test_crps_hypergeometric__definition_when_n_covers_support(m, n, k, y):
    expected = _crps_expectation(_hyper_pmf(m, n, k), y)
    assert float(sr.crps_hypergeometric(y, m, n, k)) == pytest.approx(
        expected, rel=1e-6, abs=1e-9
    )


@pytest.mark.parametrize("y", [0, 2, 4])
@pytest.mark.parametrize("m, n, k", [(5, 2, 4), (10, 3, 8), (6, 1, 3), (20, 5, 12)])
def test_crps_hypergeometric__definition_when_successes_can_exceed_n(m, n, k, y):
    # min(m, k) > n: X takes values above n, and they count in the CRPS.
    expected = _crps_expectation(_hyper_pmf(m, n, k), y)
    assert float(sr.crps_hypergeometric(y, m, n, k)) == pytest.approx(
        expected, rel=1e-6
    )


@pytest.mark.parametrize("m, n", [(1, 1), (3, 1), (1, 4), (2, 3)])
def test_crps_hypergeometric__single_draw_is_bernoulli(m, n):
    # Identity: with k = 1, X ~ Bernoulli(p = m/(m+n)), whose CRPS integral is
    # p^2 at y = 0 and (1-p)^2 at y = 1.
    p = m / (m + n)
    assert float(sr.crps_hypergeometric(0, m, n, 1)) == pytest.approx(p**2, rel=1e-6)
    assert float(sr.crps_hypergeometric(1, m, n, 1)) == pytest.approx(
        (1 - p) ** 2, rel=1e-6
    )


@pytest.mark.parametrize("m, n", [(4, 6), (6, 4)])
def test_crps_hypergeometric__drawing_everything_is_a_point_mass(m, n):
    # Identity: k = m+n draws give X = m surely, and the CRPS of a point mass is
    # the absolute error.
    assert float(sr.crps_hypergeometric(1, m, n, m + n)) == pytest.approx(
        m - 1, rel=1e-6
    )


def test_crps_hypergeometric__no_draws():
    # Identity: k = 0 gives X = 0 surely, so the CRPS is |y|.
    assert float(sr.crps_hypergeometric(3, 4, 6, 0)) == pytest.approx(3.0, rel=1e-6)


def test_crps_hypergeometric__array_parameters():
    # Definition, with every parameter an array (documented as array_like).
    y, m, n, k = [1, 2, 0], [4, 3, 2], [9, 5, 6], [5, 4, 3]
    expected = [_crps_expectation(_hyper_pmf(*p), v) for v, *p in zip(y, m, n, k)]
    out = sr.crps_hypergeometric(np.array(y), np.array(m), np.array(n), np.array(k))
    np.testing.assert_allclose(out, expected, rtol=1e-6)


# ---------------------------------------------------------------------------
# chao1_ci
#
# Source: the EstimateS equations that the documentation names (F1 singletons,
# F2 doubletons, S observed species, n individuals), and the documented Chao1.
#   Eq 5:  var = F2 [ (F1/F2)^2 / 2 + (F1/F2)^3 + (F1/F2)^4 / 4 ]
#   Eq 6:  var = F1(F1-1)/(2(F2+1)) + F1(2F1-1)^2/(4(F2+1)^2)
#                + F1^2 F2 (F1-1)^2/(4(F2+1)^4)
#   Eq 7:  var = F1(F1-1)/2 + F1(2F1-1)^2/4 - F1^4/(4 Chao1)
#   Eq 8:  var = S P (1-P), P = exp(-n/S)
#   Eq 13: T = Chao1 - S, K = exp(z sqrt(ln(1 + var/T^2))), CI = (S+T/K, S+TK)
#   Eq 14: S/(1-P) -+ z sqrt(var)/(1-P), lower bound not below S, var from Eq 8
# ---------------------------------------------------------------------------
def _eq13(s_obs, chao1, var, z=1.96):
    t = chao1 - s_obs
    k = math.exp(z * math.sqrt(math.log(1 + var / t**2)))
    return s_obs + t / k, s_obs + t * k


# S = 8, F1 = 4, F2 = 2
CHAO_BOTH = [1, 1, 1, 1, 2, 2, 5, 0, 10]


def test_chao1_ci__bias_corrected():
    # Chao1 = 8 + 4*3/(2*3) = 10; Eq 6: var = 2 + 49/9 + 8/9 = 25/3
    np.testing.assert_allclose(
        chao1_ci(CHAO_BOTH, bias_corrected=True), _eq13(8, 10, 25 / 3), rtol=1e-10
    )


def test_chao1_ci__uncorrected():
    # Chao1 = 8 + 16/4 = 12; Eq 5 with F1/F2 = 2: var = 2 (2 + 8 + 4) = 28.
    # The coefficient 1/4 of Eq 5 also follows from the delta method applied to
    # S + F1^2/(2 F2) with Cov(Fi, Fj) = Fi (1{i=j} - Fj/Chao1).
    np.testing.assert_allclose(
        chao1_ci(CHAO_BOTH, bias_corrected=False), _eq13(8, 12, 28), rtol=1e-10
    )


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__no_doubletons(bias_corrected):
    # S = 5, F1 = 3, F2 = 0: documented to use Eq 7 and the bias-corrected Chao1
    # whatever the flag. Chao1 = 5 + 3*2/2 = 8; var = 3 + 75/4 - 81/32
    np.testing.assert_allclose(
        chao1_ci([1, 1, 1, 3, 4], bias_corrected=bias_corrected),
        _eq13(5, 8, 3 + 75 / 4 - 81 / 32),
        rtol=1e-10,
    )


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__no_singletons(bias_corrected):
    # S = 100, n = 200, P = exp(-2): Eq 14 with Eq 8, lower bound above S
    p = math.exp(-2)
    half = 1.96 * math.sqrt(100 * p * (1 - p)) / (1 - p)
    centre = 100 / (1 - p)
    np.testing.assert_allclose(
        chao1_ci([2] * 100, bias_corrected=bias_corrected),
        (centre - half, centre + half),
        rtol=1e-10,
    )


def test_chao1_ci__no_singletons_lower_bound_is_observed():
    # Eq 14: S = 4, n = 12; the symmetric lower limit is under 4, so it is 4
    assert chao1_ci([2, 2, 3, 5])[0] == pytest.approx(4.0)


@pytest.mark.parametrize("bias_corrected, chao1", [(True, 10.0), (False, 12.0)])
def test_chao1_ci__zero_zscore_gives_the_estimate(bias_corrected, chao1):
    # Identity from Eq 13: z = 0 gives K = 1, so both limits are Chao1
    np.testing.assert_allclose(
        chao1_ci(CHAO_BOTH, bias_corrected=bias_corrected, zscore=0),
        (chao1, chao1),
        rtol=1e-12,
    )


@pytest.mark.parametrize("bias_corrected, t", [(True, 2.0), (False, 4.0)])
def test_chao1_ci__log_symmetry(bias_corrected, t):
    # Identity from Eq 13: (lower - S)(upper - S) = T^2
    low, high = chao1_ci(CHAO_BOTH, bias_corrected=bias_corrected, zscore=2.5)
    assert (low - 8) * (high - 8) == pytest.approx(t**2, rel=1e-10)


# ---------------------------------------------------------------------------
# mixing_power
#
# Source: documented formula prop_mix^r = sum_i z_i prop_i^r
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "fracs, props, r, expected",
    [
        ([0.5, 0.5], [2.0, 6.0], -1, 3.0),  # 1/(1/4 + 1/12)
        ([0.25, 0.75], [8.0, 4.0], 1, 5.0),  # 2 + 3
        ([0.5, 0.5], [4.0, 9.0], 1.5, 17.5 ** (2 / 3)),  # (8 + 27)/2 = 17.5
        ([0.5, 0.5], [1.0, 7.0], 2, 5.0),  # sqrt((1 + 49)/2)
        ([0.5, 0.5], [1.0, 3.0], 3, 14 ** (1 / 3)),  # (1 + 27)/2 = 14
    ],
)
def test_mixing_power__by_hand(fracs, props, r, expected):
    assert mixing_power(fracs, props, r) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__result_satisfies_the_formula(r):
    fracs, props = [0.2, 0.3, 0.5], [0.7, 1.9, 4.2]
    out = mixing_power(fracs, props, r)
    assert out**r == pytest.approx(
        sum(z * p**r for z, p in zip(fracs, props)), rel=1e-12
    )


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__equal_components(r):
    # Identity: fractions that sum to 1 leave a common value unchanged
    assert mixing_power([0.2, 0.3, 0.5], [2.7] * 3, r) == pytest.approx(2.7, rel=1e-12)


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__homogeneous(r):
    # Identity: scaling every property scales the mixture property
    fracs, props = [0.4, 0.6], [1.3, 5.1]
    assert mixing_power(fracs, [10 * p for p in props], r) == pytest.approx(
        10 * mixing_power(fracs, props, r), rel=1e-12
    )


def test_mixing_power__increases_with_exponent():
    # Power mean inequality: strictly increasing in r for unequal values
    out = [mixing_power([0.4, 0.6], [1.0, 5.0], r) for r in (-1, 1, 1.5, 2, 3)]
    assert all(a < b for a, b in zip(out, out[1:]))


# ---------------------------------------------------------------------------
# osrt
#
# Source: Hayter 1990, the cited paper. For the alternative mu_1 <= ... <= mu_k
#   h = max_{i<j} (ybar_j - ybar_i) / (s sqrt((1/n_i + 1/n_j)/2)),
# a signed maximum, with s^2 the pooled variance on N-k degrees of freedom. The
# documentation says that p-values come from the Tukey (studentised range) law.
# ---------------------------------------------------------------------------
OSRT_DEV = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])  # sum of squares 10


def _osrt(means, dev=OSRT_DEV):
    # Three groups of five: s^2 = 30/12 = 2.5, so h = difference / sqrt(2.5/5)
    frame = pd.concat(
        pd.DataFrame({"g": name, "y": mean + dev}) for name, mean in zip("abc", means)
    )
    return sp.test_osrt(frame.reset_index(drop=True), val_col="y", group_col="g")


def _tukey_sf(q, k, df):
    # Definition of the studentised range: range of k standard normals over
    # sqrt(chi2_df / df)
    def given_s(s):
        return integrate.quad(
            lambda z: k * norm.pdf(z) * (norm.cdf(z + q * s) - norm.cdf(z)) ** (k - 1),
            -8, 8,
        )[0]

    density = lambda s: 2 * df * s * chi2.pdf(df * s * s, df)  # noqa: E731
    return 1 - integrate.quad(lambda s: given_s(s) * density(s), 0, 5)[0]


def test_osrt__increasing_means_statistic():
    p, stat, df = _osrt([0.0, 1.0, 3.0])
    assert stat == pytest.approx(3 / math.sqrt(0.5), rel=1e-10)
    assert df == 12  # N - k = 15 - 3


def test_osrt__increasing_means_pvalue():
    p, stat, df = _osrt([0.0, 1.0, 3.0])
    assert p == pytest.approx(_tukey_sf(3 / math.sqrt(0.5), 3, 12), abs=1e-5)


def test_osrt__tabulated_critical_value():
    # Published studentised range table: q_0.05(3 groups, 12 df) = 3.77
    p, stat, _ = _osrt([0.0, 1.0, 3.77 * math.sqrt(0.5)])
    assert stat == pytest.approx(3.77, rel=1e-10)
    assert p == pytest.approx(0.05, abs=5e-4)


def test_osrt__statistic_uses_increases_only():
    # Signed maximum: the only increase is b -> c, 2; the drop a -> b, 5, is
    # evidence against the ordered alternative.
    _, stat, _ = _osrt([5.0, 0.0, 2.0])
    assert stat == pytest.approx(2 / math.sqrt(0.5), rel=1e-10)


def test_osrt__decreasing_means_are_not_significant():
    # Every ybar_j - ybar_i with i < j is negative, so h <= 0 and the upper tail
    # probability is at least 1/2: no support for an increasing trend.
    p, stat, _ = _osrt([3.0, 1.0, 0.0])
    assert stat <= 0
    assert p > 0.5


def test_osrt__direction_matters():
    # A test against an ordered alternative cannot give both orders the same p
    assert _osrt([0.0, 1.0, 3.0])[0] < 0.05 < _osrt([3.0, 1.0, 0.0])[0]


def test_osrt__unequal_group_sizes():
    # a = 0,1,2 (mean 1, SS 2); b = 2,3,4,5,6 (mean 4, SS 10); s^2 = 12/6 = 2
    # h = 3 / sqrt(2 (1/3 + 1/5)/2) = 3 / sqrt(8/15)
    frame = pd.DataFrame({"g": list("aaabbbbb"), "y": [0.0, 1, 2, 2, 3, 4, 5, 6]})
    _, stat, df = sp.test_osrt(frame, val_col="y", group_col="g")
    assert stat == pytest.approx(3 / math.sqrt(8 / 15), rel=1e-10)
    assert df == 6


# ---------------------------------------------------------------------------
# invwishart_entropy
#
# Source: definition h = -E[ln f(S)] with the documented density. As
# E[tr(Sigma S^-1)] = nu p and E[ln|S|] = ln|Sigma| - p ln 2 - sum_i psi((nu-p+i)/2),
#   h = ln Gamma_p(nu/2) + nu p/2 + (p+1)/2 (ln|Sigma| - p ln 2)
#       - (nu+p+1)/2 sum_{i=1..p} psi((nu-p+i)/2),
# which is Eq. 17 of Gupta & Srivastava 2010, cited in the documentation, where
# the third term is written (p+1)/2 ln|Sigma/2|.
# ---------------------------------------------------------------------------
IW_SCALES = {
    1: np.array([[2.0]]),
    2: np.array([[2.0, 0.5], [0.5, 1.0]]),
    3: np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 3.0]]),
}


def _iw_logpdf(x, nu, sigma):
    # Documented density
    p = sigma.shape[0]
    return (
        nu / 2 * np.linalg.slogdet(sigma)[1]
        - nu * p / 2 * math.log(2)
        - multigammaln(nu / 2, p)
        - (nu + p + 1) / 2 * np.linalg.slogdet(x)[1]
        - np.trace(sigma @ np.linalg.inv(x), axis1=-2, axis2=-1) / 2
    )


@pytest.mark.parametrize("nu", [4, 7, 12.5])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_invwishart_entropy__closed_form(p, nu):
    sigma = IW_SCALES[p]
    psi_sum = sum(digamma((nu - p + i) / 2) for i in range(1, p + 1))
    expected = (
        multigammaln(nu / 2, p)
        + nu * p / 2
        + (p + 1) / 2 * np.linalg.slogdet(sigma / 2)[1]
        - (nu + p + 1) / 2 * psi_sum
    )
    assert float(invwishart.entropy(nu, sigma)) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("p, nu", [(1, 5), (2, 7), (3, 9)])
def test_invwishart_entropy__definition_by_simulation(p, nu):
    # Definition -E[ln f(S)]. Draws use the documented relation S^-1 ~
    # W_p(nu, Sigma^-1), built here as a sum of nu Gaussian outer products.
    # The standard error is below 0.01.
    sigma, rng = IW_SCALES[p], np.random.default_rng(0)
    z = rng.standard_normal((100_000, nu, p)) @ np.linalg.cholesky(np.linalg.inv(sigma)).T
    s = np.linalg.inv(np.einsum("nij,nik->njk", z, z))
    assert float(invwishart.entropy(nu, sigma)) == pytest.approx(
        -_iw_logpdf(s, nu, sigma).mean(), abs=0.05
    )


@pytest.mark.parametrize("nu, scale", [(3, 1.0), (6, 2.5), (11, 0.4)])
def test_invwishart_entropy__dimension_one_is_inverse_gamma(nu, scale):
    # Documented: in one dimension the law is inverse gamma, shape a = nu/2 and
    # scale b = Sigma/2, whose entropy is a + ln(b Gamma(a)) - (1+a) psi(a).
    a, b = nu / 2, scale / 2
    expected = a + math.log(b) + gammaln(a) - (1 + a) * digamma(a)
    assert float(invwishart.entropy(nu, scale)) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("p", [1, 2, 3])
def test_invwishart_entropy__scale_change(p):
    # Identity: S -> cS has Jacobian c^(p(p+1)/2) on symmetric matrices, so the
    # entropy grows by p(p+1)/2 ln c.
    sigma = IW_SCALES[p]
    diff = invwishart.entropy(8, 5 * sigma) - invwishart.entropy(8, sigma)
    assert float(diff) == pytest.approx(p * (p + 1) / 2 * math.log(5), rel=1e-10)


# ---------------------------------------------------------------------------
# yulesimon_cdf
#
# Source: documented pmf f(k) = alpha B(k, alpha+1), k = 1, 2, ..., and the
# definition of a CDF, P(K <= x) = sum of f(k) over k <= floor(x).
# ---------------------------------------------------------------------------
def _yule_pmf(k, alpha):
    return alpha * math.exp(
        math.lgamma(k) + math.lgamma(alpha + 1) - math.lgamma(k + alpha + 1)
    )


@pytest.mark.parametrize("k", [1, 2, 3, 10])
def test_yulesimon_cdf__alpha_one(k):
    # alpha = 1: f(k) = 1/(k(k+1)) telescopes to F(k) = k/(k+1)
    assert yulesimon.cdf(k, 1) == pytest.approx(k / (k + 1), rel=1e-12)


@pytest.mark.parametrize("k", [1, 2, 5])
def test_yulesimon_cdf__alpha_two(k):
    # alpha = 2: f(k) = 4/(k(k+1)(k+2)) telescopes to 1 - 2/((k+1)(k+2))
    assert yulesimon.cdf(k, 2) == pytest.approx(1 - 2 / ((k + 1) * (k + 2)), rel=1e-12)


@pytest.mark.parametrize("alpha", [0.5, 2.5, 11.0])
def test_yulesimon_cdf__sums_the_pmf(alpha):
    expected = np.cumsum([_yule_pmf(k, alpha) for k in range(1, 13)])
    np.testing.assert_allclose(
        yulesimon.cdf(np.arange(1, 13), alpha), expected, rtol=1e-10
    )


@pytest.mark.parametrize("alpha", [1, 2.5])
@pytest.mark.parametrize("x", [1.2, 2.5, 3.999, 7.01])
def test_yulesimon_cdf__constant_between_integers(x, alpha):
    expected = sum(_yule_pmf(k, alpha) for k in range(1, math.floor(x) + 1))
    assert yulesimon.cdf(x, alpha) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("x", [-3, 0, 0.5, 0.999])
def test_yulesimon_cdf__zero_below_the_support(x):
    assert yulesimon.cdf(x, 2.5) == 0.0


def test_yulesimon_cdf__loc_shift():
    # Location family: cdf(x, loc) = cdf(x - loc). F(3) = 3/4 for alpha = 1
    assert yulesimon.cdf(8, 1, loc=5) == pytest.approx(0.75, rel=1e-12)


# ---------------------------------------------------------------------------
# mean_squared_log_error
#
# Source: documented formulas, MSLE = mean (ln(1+y) - ln(1+yhat))^2 and
# RMSLE = sqrt(MSLE).
# ---------------------------------------------------------------------------
# ln(1+y) = 1, 2, 3 against 2, 2, 1: squared differences 1, 0, 4
MSLE_TRUE = np.expm1([1.0, 2.0, 3.0])
MSLE_PRED = np.expm1([2.0, 2.0, 1.0])


def test_mean_squared_log_error__msle():
    out = MeanSquaredLogError(square_root=False)(MSLE_TRUE, MSLE_PRED)
    assert float(out) == pytest.approx(5 / 3, rel=1e-10)


def test_mean_squared_log_error__rmsle():
    out = MeanSquaredLogError(square_root=True)(MSLE_TRUE, MSLE_PRED)
    assert float(out) == pytest.approx(math.sqrt(5 / 3), rel=1e-10)


def test_mean_squared_log_error__default_has_no_square_root():
    # Documented default square_root=False; (ln(4/5))^2 / 3
    out = MeanSquaredLogError()(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0]))
    assert float(out) == pytest.approx(math.log(4 / 5) ** 2 / 3, rel=1e-10)


@pytest.mark.parametrize(
    "square_root, expected", [(False, [2.5, 4.0]), (True, [math.sqrt(2.5), 2.0])]
)
def test_mean_squared_log_error__raw_values(square_root, expected):
    # The formula column by column: squared log differences (1, 4) and (4, 4)
    y_true = pd.DataFrame({"a": np.expm1([1.0, 3.0]), "b": np.expm1([2.0, 0.0])})
    y_pred = pd.DataFrame({"a": np.expm1([2.0, 1.0]), "b": np.expm1([4.0, 2.0])})
    metric = MeanSquaredLogError(multioutput="raw_values", square_root=square_root)
    np.testing.assert_allclose(np.ravel(metric(y_true, y_pred)), expected, rtol=1e-10)


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__perfect_forecast_and_symmetry(square_root):
    # Identities from the formula: zero at yhat = y, and symmetric in y and yhat
    metric = MeanSquaredLogError(square_root=square_root)
    assert float(metric(MSLE_TRUE, MSLE_TRUE)) == pytest.approx(0.0, abs=1e-15)
    assert float(metric(MSLE_TRUE, MSLE_PRED)) == pytest.approx(
        float(metric(MSLE_PRED, MSLE_TRUE)), rel=1e-12
    )


def test_mean_squared_log_error__values_between_minus_one_and_zero():
    # The documented formula is defined for every value above -1, with no note on
    # clipping: ln(1-0.5) - ln(1+0) = -ln 2, and the second pair is equal.
    out = MeanSquaredLogError()(np.array([-0.5, 1.0]), np.array([0.0, 1.0]))
    assert float(out) == pytest.approx(math.log(2) ** 2 / 2, rel=1e-10)


# ---------------------------------------------------------------------------
# psd_array_multitaper
#
# Source: Parseval's theorem for a one-sided density with unit-energy (DPSS)
# tapers, and the documentation: "full" normalises by the sampling rate as well
# as the length, "length" by the length only, so full = length / sfreq.
# ---------------------------------------------------------------------------
PSD_FS = 50.0


def _signs(n=400):
    # +1 and -1 in equal numbers: mean 0 and x_t^2 = 1 for every t, so that each
    # unit-energy taper h gives sum_t (x_t h_t)^2 = 1 exactly
    x = np.ones(n)
    x[: n // 2] = -1
    return np.random.default_rng(3).permutation(x)


@pytest.mark.parametrize("normalization, total", [("full", 1.0), ("length", PSD_FS)])
def test_psd_array_multitaper__power_integrates_to_variance(normalization, total):
    # Parseval: the density in power per Hz integrates to the variance, 1; the
    # "length" version is sfreq times that. The documentation does not promise
    # tapers of exactly unit energy, hence the 1% tolerance.
    psd, freqs = psd_array_multitaper(
        _signs(), PSD_FS, normalization=normalization, output="power", verbose=False
    )
    assert psd.sum() * (freqs[1] - freqs[0]) == pytest.approx(total, rel=1e-2)


def test_psd_array_multitaper__sinusoid_power():
    # A sinusoid of amplitude A has mean square A^2/2, at its own frequency
    t = np.arange(1000) / 100.0
    x = 3.0 * np.sin(2 * np.pi * 10.0 * t)
    psd, freqs = psd_array_multitaper(x, 100.0, normalization="full", verbose=False)
    df = freqs[1] - freqs[0]
    assert psd.sum() * df == pytest.approx(4.5, rel=0.01)
    # Documented default bandwidth: 8 sfreq/n_times = 0.8 Hz, half on each side
    near = np.abs(freqs - 10.0) <= 0.4 + 1e-9
    assert psd[near].sum() / psd.sum() > 0.9


def test_psd_array_multitaper__power_normalizations_differ_by_sfreq():
    full, _ = psd_array_multitaper(
        _signs(), PSD_FS, normalization="full", verbose=False
    )
    length, _ = psd_array_multitaper(
        _signs(), PSD_FS, normalization="length", verbose=False
    )
    np.testing.assert_allclose(full * PSD_FS, length, rtol=1e-10)


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__complex_output_gives_the_power(normalization):
    # The bandwidth 2 sfreq/n_times keeps one taper (the second is under the
    # documented 90% concentration), so no weighting is involved and the
    # one-sided density is 2|X|^2. Both outputs document the same normalization.
    kwargs = dict(
        bandwidth=2 * PSD_FS / 400, normalization=normalization, verbose=False
    )
    coefs, _, _ = psd_array_multitaper(_signs(), PSD_FS, output="complex", **kwargs)
    power, _ = psd_array_multitaper(_signs(), PSD_FS, output="power", **kwargs)
    assert coefs.shape == (1, 201)
    np.testing.assert_allclose(2 * np.abs(coefs[0]) ** 2, power, rtol=1e-8)


def test_psd_array_multitaper__complex_normalizations_differ_by_sfreq_in_power():
    # Documented: "full" divides the PSD by sfreq, so squared coefficients, which
    # are the PSD of each taper, differ by that factor.
    full = psd_array_multitaper(
        _signs(), PSD_FS, normalization="full", output="complex", verbose=False
    )[0]
    length = psd_array_multitaper(
        _signs(), PSD_FS, normalization="length", output="complex", verbose=False
    )[0]
    np.testing.assert_allclose(
        np.abs(full) ** 2 * PSD_FS, np.abs(length) ** 2, rtol=1e-8
    )


def test_psd_array_multitaper__shapes_and_frequencies():
    # Documented shapes (..., n_freqs) and (..., n_tapers, n_freqs); frequencies
    # of a real DFT are k sfreq/n for k = 0..n/2
    x = np.stack([_signs(), 2 * _signs()])
    power, freqs = psd_array_multitaper(x, PSD_FS, verbose=False)
    coefs, _, weights = psd_array_multitaper(
        x, PSD_FS, output="complex", verbose=False
    )
    np.testing.assert_allclose(freqs, np.arange(201) * PSD_FS / 400, atol=1e-12)
    assert power.shape == (2, 201)
    assert coefs.shape == (2, np.size(weights), 201)
    assert np.iscomplexobj(coefs) and not np.iscomplexobj(power)
    # Power is quadratic in the signal, Fourier coefficients are linear
    np.testing.assert_allclose(power[1], 4 * power[0], rtol=1e-10)
    np.testing.assert_allclose(coefs[1], 2 * coefs[0], rtol=1e-10)


def test_psd_array_multitaper__frequency_limits():
    # Documented: fmin and fmax bound the returned frequencies
    psd, freqs = psd_array_multitaper(_signs(), PSD_FS, verbose=False)
    part, some = psd_array_multitaper(
        _signs(), PSD_FS, fmin=5.0, fmax=10.0, verbose=False
    )
    keep = (freqs >= 5.0) & (freqs <= 10.0)
    np.testing.assert_allclose(some, freqs[keep])
    np.testing.assert_allclose(part, psd[keep], rtol=1e-12)


# ---------------------------------------------------------------------------
# cholesky_update
#
# Source: documented result, the Cholesky factor of L L^T + coef x x^T, which is
# the unique lower triangular matrix with positive diagonal and that product.
# (jax computes in single precision by default, hence the tolerances.)
# ---------------------------------------------------------------------------
CHOL_L = {
    2: np.array([[2.0, 0.0], [1.0, 3.0]]),
    3: np.array([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [-1.0, 0.5, 1.5]]),
}
CHOL_X = {2: np.array([1.0, 2.0]), 3: np.array([1.0, 2.0, -0.5])}


def test_cholesky_update__two_by_two_by_hand():
    # I + (1,1)(1,1)^T = [[2,1],[1,2]] = C C^T, C = [[sqrt2, 0], [1/sqrt2, sqrt(3/2)]]
    out = cholesky_update(np.eye(2), np.array([1.0, 1.0]))
    expected = [[math.sqrt(2), 0.0], [1 / math.sqrt(2), math.sqrt(1.5)]]
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("coef", [1, 0.5, 3.0, -0.4])
@pytest.mark.parametrize("dim", [2, 3])
def test_cholesky_update__reconstructs_the_matrix(dim, coef):
    L, x = CHOL_L[dim], CHOL_X[dim]
    out = np.asarray(cholesky_update(L, x, coef))
    np.testing.assert_allclose(
        out @ out.T, L @ L.T + coef * np.outer(x, x), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("coef", [1, 0.5, 3.0, -0.4])
@pytest.mark.parametrize("dim", [2, 3])
def test_cholesky_update__lower_triangular_positive_diagonal(dim, coef):
    out = np.asarray(cholesky_update(CHOL_L[dim], CHOL_X[dim], coef))
    np.testing.assert_allclose(np.triu(out, 1), 0.0, atol=1e-6)
    assert (np.diag(out) > 0).all()


@pytest.mark.parametrize("coef", [1, -0.4])
@pytest.mark.parametrize("dim", [2, 3])
def test_cholesky_update__determinant(dim, coef):
    # Matrix determinant lemma: |A + c x x^T| = |A| (1 + c x^T A^-1 x)
    L, x = CHOL_L[dim], CHOL_X[dim]
    a = L @ L.T
    expected = np.linalg.det(a) * (1 + coef * x @ np.linalg.solve(a, x))
    out = np.asarray(cholesky_update(L, x, coef))
    assert np.prod(np.diag(out)) ** 2 == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("dim", [2, 3])
def test_cholesky_update__zero_update(dim):
    # Identity: coef = 0 or x = 0 adds nothing, so L is returned
    L, x = CHOL_L[dim], CHOL_X[dim]
    np.testing.assert_allclose(cholesky_update(L, x, 0.0), L, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        cholesky_update(L, np.zeros(dim), 1.0), L, rtol=1e-5, atol=1e-6
    )


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios
#
# Source: the CVaR range is CVaR_alpha of losses plus CVaR_beta of gains
# (documentation of alpha and beta), written as sum_i w_i x_(i) with the returns
# in increasing order. CVaR_a(X) = min_t t + E[max(-X - t, 0)]/a (Rockafellar &
# Uryasev; the form in riskfolio's CVaR_Hist documentation), the mean loss over
# the worst a of the probability.
# ---------------------------------------------------------------------------
OWA_X = np.array([0.03, -0.05, 0.01, -0.02, 0.04])
# Probability of each scenario; for the returns in increasing order
# (-0.05, -0.02, 0.01, 0.03, 0.04) it is (0.10, 0.30, 0.20, 0.15, 0.25)
OWA_P = np.array([0.15, 0.10, 0.20, 0.30, 0.25])


def _cvar(x, p, a):
    return min(t + np.sum(p * np.maximum(-x - t, 0)) / a for t in -x)


def _owa_value(x, w):
    return float(np.sort(x) @ np.ravel(w))


def test_owa_cvrg_scenarios__equal_probabilities_by_hand():
    # Worst 40% is the two smallest returns and best 40% the two largest
    w = rp.owa_cvrg_scenarios(OWA_X, np.full(5, 0.2), alpha=0.4)
    assert w.shape == (5, 1)
    np.testing.assert_allclose(np.ravel(w), [-0.5, -0.5, 0, 0.5, 0.5], atol=1e-12)


def test_owa_cvrg_scenarios__equal_probabilities_different_levels():
    # alpha = 0.3: 0.2/0.3 and 0.1/0.3 on the two worst; beta = 0.2: the best one
    w = rp.owa_cvrg_scenarios(OWA_X, np.full(5, 0.2), alpha=0.3, beta=0.2)
    np.testing.assert_allclose(np.ravel(w), [-2 / 3, -1 / 3, 0, 0, 1], atol=1e-12)


def test_owa_cvrg_scenarios__unequal_probabilities_by_hand():
    # Worst 20%: 0.10 of -0.05 and 0.10 of -0.02, so -1/2 and -1/2.
    # Best 20%: all from 0.04, which has probability 0.25, so +1.
    w = rp.owa_cvrg_scenarios(OWA_X, OWA_P, alpha=0.2)
    np.testing.assert_allclose(np.ravel(w), [-0.5, -0.5, 0, 0, 1], atol=1e-12)


@pytest.mark.parametrize("alpha, beta", [(0.05, None), (0.2, None), (0.35, 0.3), (0.1, 0.6)])
@pytest.mark.parametrize("probs", ["equal", "unequal"])
def test_owa_cvrg_scenarios__value_is_the_cvar_range(probs, alpha, beta):
    p = np.full(5, 0.2) if probs == "equal" else OWA_P
    w = rp.owa_cvrg_scenarios(OWA_X, p, alpha=alpha, beta=beta)
    # Documented: beta=None duplicates alpha
    expected = _cvar(OWA_X, p, alpha) + _cvar(-OWA_X, p, alpha if beta is None else beta)
    assert _owa_value(OWA_X, w) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("probs", ["equal", "unequal"])
def test_owa_cvrg_scenarios__weights_sum_to_zero(probs):
    # Identity: a range does not change when a constant is added to the returns
    p = np.full(5, 0.2) if probs == "equal" else OWA_P
    w = rp.owa_cvrg_scenarios(OWA_X, p, alpha=0.35, beta=0.15)
    assert float(np.sum(w)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("probs", ["equal", "unequal"])
def test_owa_cvrg_scenarios__losses_and_gains_swap(probs):
    # Identity: changing the sign of returns exchanges losses and gains, so
    # range(-X; beta, alpha) = range(X; alpha, beta)
    p = np.full(5, 0.2) if probs == "equal" else OWA_P
    a = _owa_value(OWA_X, rp.owa_cvrg_scenarios(OWA_X, p, alpha=0.2, beta=0.3))
    b = _owa_value(-OWA_X, rp.owa_cvrg_scenarios(-OWA_X, p, alpha=0.3, beta=0.2))
    assert a == pytest.approx(b, rel=1e-10)


# ---------------------------------------------------------------------------
# degree_days_below_approximation
#
# Source: documented cases (Spinoni et al. 2018), for each day
#   thresh > tasmax:          thresh - tas
#   tasmax >= thresh > tas:   (thresh - tasmin)/2 - (tasmax - thresh)/4
#   tas >= thresh > tasmin:   (thresh - tasmin)/4
#   tasmin > thresh:          0
# Units: thresh is a quantity with units and a temperature difference is the
# same in K and in degC, so the units of the inputs must not change the result.
# ---------------------------------------------------------------------------
def _temp(values, units="degC"):
    values = np.asarray(values, dtype=float)
    if units == "K":
        values = values + 273.15
    time = pd.date_range("2001-01-01", periods=values.size, freq="D")
    return xr.DataArray(
        values, dims="time", coords={"time": time}, attrs={"units": units}
    )


# Ten equal days (a daily frequency cannot be inferred from one) with tasmax 20,
# tasmin 10 and tas 16 degC; the expected values are for each day
DD_DAYS = 10
DD_CASES = [
    (25, 9.0),  # 25 - 16
    (18, 3.5),  # 8/2 - 2/4
    (14, 1.0),  # 4/4
    (5, 0.0),
]


def _degree_days(thresh, u_max="degC", u_min="degC", u_mean="degC"):
    tasmax, tasmin, tas = (
        _temp(np.full(DD_DAYS, value), units)
        for value, units in ((20, u_max), (10, u_min), (16, u_mean))
    )
    out = degree_days_below_approximation(tasmax, tasmin, tas, thresh, "YS")
    return float(out.squeeze()) / DD_DAYS


@pytest.mark.parametrize("thresh, expected", DD_CASES)
def test_degree_days_below_approximation__same_unit(thresh, expected):
    assert _degree_days(f"{thresh} degC") == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("thresh, expected", DD_CASES)
def test_degree_days_below_approximation__all_kelvin(thresh, expected):
    assert _degree_days(f"{thresh} degC", "K", "K", "K") == pytest.approx(
        expected, abs=1e-6
    )


@pytest.mark.parametrize("thresh, expected", DD_CASES)
def test_degree_days_below_approximation__threshold_in_kelvin(thresh, expected):
    assert _degree_days(f"{thresh + 273.15} K") == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    "units",
    [("K", "degC", "degC"), ("degC", "K", "degC"), ("degC", "degC", "K"), ("K", "K", "degC")],
    ids="-".join,
)
@pytest.mark.parametrize("thresh, expected", DD_CASES)
def test_degree_days_below_approximation__mixed_units(units, thresh, expected):
    # units of tasmax, tasmin and tas
    assert _degree_days(f"{thresh} degC", *units) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    "thresh, expected",
    [
        (20, 5.0),  # thresh = tasmax: second case, 10/2 - 0
        (16, 1.5),  # thresh = tas: third case, 6/4
        (10, 0.0),  # thresh = tasmin: 0 from either neighbouring case
    ],
)
def test_degree_days_below_approximation__threshold_equal_to_a_statistic(
    thresh, expected
):
    # The documented inequalities say which case holds at equality. (The cases
    # agree there only if tas is the midpoint of tasmin and tasmax, not so here.)
    assert _degree_days(f"{thresh} degC") == pytest.approx(expected, abs=1e-9)


def test_degree_days_below_approximation__sums_over_each_period():
    # Documented resampling: 31 January days of 9 (thresh > tasmax, 25 - 16) and
    # 28 February days of 1.5 (third case, (25 - 19)/4)
    january, february = np.ones(31), np.ones(28)
    out = degree_days_below_approximation(
        _temp(np.concatenate([20 * january, 40 * february])),
        _temp(np.concatenate([10 * january, 19 * february])),
        _temp(np.concatenate([16 * january, 30 * february])),
        "25 degC",
        "MS",
    )
    np.testing.assert_allclose(out.values, [31 * 9.0, 28 * 1.5], rtol=1e-9)
