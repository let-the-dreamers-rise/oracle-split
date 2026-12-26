"""Unit tests for 13 functions from installed scientific Python packages.

Rule for expected values: each one comes from the documented formula, a paper the
documentation cites, or a mathematical identity.  The source is named in a comment
in each test.  No expected value was taken from the implementation, so a failing
test means that the code and the named source disagree.
"""

import math
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special, stats


# ---------------------------------------------------------------------------
# weighted_interval_score
# ---------------------------------------------------------------------------
# The docstring gives the default interval weight as 2/alpha_k.  The paper it cites
# (Bracher et al., doi 10.1371/journal.pcbi.1008618) uses w_k = alpha_k/2, and only
# that choice gives the WIS ~ CRPS property that the same docstring states.  The tests
# of the default weights therefore follow the paper and that property.


def _interval_score(y, lo, up, a):
    # Gneiting & Raftery interval score, as documented in scoringrules.interval_score.
    return (up - lo) + 2 / a * max(lo - y, 0) + 2 / a * max(y - up, 0)


def test_weighted_interval_score__hand_computed_single_interval():
    from scoringrules import weighted_interval_score

    # Documented formula, K=1, alpha=0.5, y=1, m=0, [l,u]=[-1,0.5], w_0=1/2, w_1=alpha/2:
    # IS = 1.5 + (2/0.5)*0.5 = 3.5; WIS = (0.5*1 + 0.25*3.5)/1.5 = 11/12.
    out = weighted_interval_score(1.0, 0.0, np.array([-1.0]), np.array([0.5]), np.array([0.5]))
    assert float(out) == pytest.approx(11 / 12, rel=1e-12)


def test_weighted_interval_score__explicit_weights_follow_documented_formula():
    from scoringrules import weighted_interval_score

    # Documented formula with user weights: (w_0|y-m| + sum_k w_k IS_k) / (K + 0.5).
    y, m = -2.0, 0.5
    lo, up, a = [-1.0, -3.0], [1.0, 4.0], [0.4, 0.1]
    w0, w = 2.0, [3.0, 0.7]
    expected = (w0 * abs(y - m) + sum(wk * _interval_score(y, l, u, ak) for wk, l, u, ak in zip(w, lo, up, a))) / 2.5
    out = weighted_interval_score(
        y, m, np.array(lo), np.array(up), np.array(a), w_median=w0, w_alpha=np.array(w)
    )
    assert float(out) == pytest.approx(expected, rel=1e-12)


def test_weighted_interval_score__default_equals_mean_quantile_score():
    from scoringrules import weighted_interval_score

    # Bracher et al.: with w_0 = 1/2 and w_k = alpha_k/2 the WIS is the mean over the
    # 2K+1 quantile levels of the score 2(1{y<=q}-tau)(q-y).
    rng = np.random.default_rng(0)
    alpha = np.array([0.02, 0.1, 0.3, 0.6, 0.9])
    lo_tau, up_tau = alpha / 2, 1 - alpha / 2
    y = rng.normal(size=20) * 2
    mu, sd = rng.normal(size=20), rng.uniform(0.5, 2, size=20)
    lower = mu[:, None] + sd[:, None] * special.ndtri(lo_tau)
    upper = mu[:, None] + sd[:, None] * special.ndtri(up_tau)

    def qs(q, tau, y):
        return 2 * ((y <= q) - tau) * (q - y)

    total = qs(mu, 0.5, y)
    for k in range(alpha.size):
        total = total + qs(lower[:, k], lo_tau[k], y) + qs(upper[:, k], up_tau[k], y)
    expected = total / (2 * alpha.size + 1)
    out = weighted_interval_score(y, mu, lower, upper, alpha)
    assert np.shape(out) == (20,)
    np.testing.assert_allclose(out, expected, rtol=1e-10)


@pytest.mark.parametrize("y", [-1.7, 0.0, 0.4, 2.5])
def test_weighted_interval_score__default_weights_approximate_crps(y):
    from scoringrules import weighted_interval_score

    # Documented property WIS ~ CRPS for the default weights, with many equally spaced
    # levels.  Closed-form CRPS of N(0,1) (Gneiting & Raftery 2007):
    # y(2Phi(y)-1) + 2phi(y) - 1/sqrt(pi).
    K = 2000
    alpha = (np.arange(1, K + 1)) / (K + 1)
    out = weighted_interval_score(y, 0.0, special.ndtri(alpha / 2), special.ndtri(1 - alpha / 2), alpha)
    phi = math.exp(-y * y / 2) / math.sqrt(2 * math.pi)
    crps = y * (2 * special.ndtr(y) - 1) + 2 * phi - 1 / math.sqrt(math.pi)
    assert float(out) == pytest.approx(crps, rel=2e-3)


def test_weighted_interval_score__perfect_degenerate_forecast_scores_zero():
    from scoringrules import weighted_interval_score

    # Documented formula: every term is zero when y = m = l_k = u_k.
    out = weighted_interval_score(3.0, 3.0, np.full(2, 3.0), np.full(2, 3.0), np.array([0.2, 0.5]))
    assert float(out) == 0.0


# ---------------------------------------------------------------------------
# error_spread_score
# ---------------------------------------------------------------------------
# Source: Christensen, Moroz & Palmer (2015), doi 10.1002/qj.2375, cited in the docs:
#   ES = (s^2 - e^2 - e s g)^2, e = m - y,
#   s^2 = sum (x_j-m)^2/(M-1), g = M/((M-1)(M-2)) sum ((x_j-m)/s)^3.


def _error_spread_reference(y, ens):
    M = len(ens)
    m = sum(ens) / M
    s = math.sqrt(sum((x - m) ** 2 for x in ens) / (M - 1))
    g = M / ((M - 1) * (M - 2)) * sum(((x - m) / s) ** 3 for x in ens)
    e = m - y
    return (s**2 - e**2 - e * s * g) ** 2


def test_error_spread_score__symmetric_ensemble_hand_value():
    from scoringrules import error_spread_score

    # Paper formula: ens 1,2,3 has s^2 = 1 and g = 0; y = 4 gives e = -2, (1-4)^2 = 9.
    assert float(error_spread_score(4.0, np.array([1.0, 2.0, 3.0]))) == pytest.approx(9.0, rel=1e-12)


def test_error_spread_score__skewed_ensemble_paper_formula():
    from scoringrules import error_spread_score

    # Paper formula: ens 0,0,0,4 has m=1, s=2, sum(z^3) = 3*(-1/8)+27/8 = 3,
    # g = 4/(3*2)*3 = 2.  y=0 gives e=1: (4 - 1 - 1*2*2)^2 = 1.
    ens = np.array([0.0, 0.0, 0.0, 4.0])
    assert float(error_spread_score(0.0, ens)) == pytest.approx(1.0, rel=1e-12)
    # y=2 gives e=-1: (4 - 1 + 4)^2 = 49.
    assert float(error_spread_score(2.0, ens)) == pytest.approx(49.0, rel=1e-12)


def test_error_spread_score__batch_and_member_axis():
    from scoringrules import error_spread_score

    # Paper formula applied to each forecast; m_axis selects the ensemble dimension.
    rng = np.random.default_rng(1)
    fct = rng.gamma(2.0, size=(5, 8))
    obs = rng.gamma(2.0, size=5)
    expected = [_error_spread_reference(o, list(f)) for o, f in zip(obs, fct)]
    np.testing.assert_allclose(error_spread_score(obs, fct), expected, rtol=1e-10)
    np.testing.assert_allclose(error_spread_score(obs, fct.T, m_axis=0), expected, rtol=1e-10)


def test_error_spread_score__shift_reflection_and_scale_identities():
    from scoringrules import error_spread_score

    # Identities of the paper formula: s, e scale linearly and g is scale free, so
    # ES(a x + b) = a^4 ES(x), also for a < 0 (e and g both change sign).
    rng = np.random.default_rng(2)
    ens, y = rng.exponential(size=12), 0.3
    base = float(error_spread_score(y, ens))
    for a, b in [(1.0, 5.0), (-1.0, 0.0), (2.0, -1.0), (-3.0, 2.0)]:
        assert float(error_spread_score(a * y + b, a * ens + b)) == pytest.approx(a**4 * base, rel=1e-8)


def test_error_spread_score__is_proper_for_skewness():
    from scoringrules import error_spread_score

    # The paper presents the score as proper: the mean score over outcomes drawn from the
    # true distribution is lower for the true forecast than for its mirror image, which
    # has the same mean and variance but the opposite skewness.
    M = 1000
    truth = -np.log1p(-(np.arange(M) + 0.5) / M)  # quantiles of the exponential law
    mirrored = 2 * truth.mean() - truth
    good = np.mean(error_spread_score(truth, np.tile(truth, (M, 1))))
    bad = np.mean(error_spread_score(truth, np.tile(mirrored, (M, 1))))
    assert good < bad
    # Expanding E[(s^2 - e^2 - e s g)^2] with e = m - y gives a gap of 4 sigma^4 gamma^2,
    # up to O(1/M), whatever small-sample factors the estimators of s and g use.
    sigma = truth.std()
    gamma = np.mean((truth - truth.mean()) ** 3) / sigma**3
    assert bad - good == pytest.approx(4 * sigma**4 * gamma**2, rel=0.01)


# ---------------------------------------------------------------------------
# crps_hypergeometric
# ---------------------------------------------------------------------------


def _hypergeom_crps_exact(y, m, n, k):
    """CRPS = E|X-y| - E|X-X'|/2 (Gneiting & Raftery 2007), in exact arithmetic."""
    total = math.comb(m + n, k)
    pmf = {
        x: Fraction(math.comb(m, x) * math.comb(n, k - x), total)
        for x in range(max(0, k - n), min(m, k) + 1)
    }
    y = Fraction(y)
    first = sum(p * abs(x - y) for x, p in pmf.items())
    second = sum(p * q * abs(x - z) for x, p in pmf.items() for z, q in pmf.items())
    return float(first - second / 2)


def test_crps_hypergeometric__docstring_example():
    from scoringrules import crps_hypergeometric

    # Value printed in the documentation; the exact CRPS definition gives the same.
    documented = 0.44697415547610597
    assert _hypergeom_crps_exact(5, 7, 13, 12) == pytest.approx(documented, rel=1e-12)
    assert float(crps_hypergeometric(5, 7, 13, 12)) == pytest.approx(documented, rel=1e-9)


@pytest.mark.parametrize("y,m,n,k", [(0, 3, 5, 4), (3, 3, 5, 4), (2, 6, 6, 5), (4.5, 5, 9, 7), (-2, 4, 4, 3)])
def test_crps_hypergeometric__matches_crps_definition(y, m, n, k):
    from scoringrules import crps_hypergeometric

    # Identity CRPS(F,y) = E|X-y| - E|X-X'|/2.
    assert float(crps_hypergeometric(y, m, n, k)) == pytest.approx(_hypergeom_crps_exact(y, m, n, k), rel=1e-9)


@pytest.mark.parametrize("y,m,n,k", [(8, 13, 7, 12), (6, 10, 2, 8), (3, 9, 1, 5)])
def test_crps_hypergeometric__more_successes_than_failures(y, m, n, k):
    from scoringrules import crps_hypergeometric

    # Identity CRPS(F,y) = E|X-y| - E|X-X'|/2 with m > n.  Here the support reaches past
    # n, so the upper limit "n" printed in the documented sum would drop probability mass;
    # the definition of the CRPS, which the docstring says is computed, decides.
    assert float(crps_hypergeometric(y, m, n, k)) == pytest.approx(_hypergeom_crps_exact(y, m, n, k), rel=1e-9)


def test_crps_hypergeometric__degenerate_draws_give_absolute_error():
    from scoringrules import crps_hypergeometric

    # Identity: the CRPS of a point mass at c is |y-c|.  k=0 gives X=0, and k=m+n
    # (allowed by the docs) gives X=m.
    assert float(crps_hypergeometric(3, 4, 6, 0)) == pytest.approx(3.0, abs=1e-9)
    assert float(crps_hypergeometric(1, 4, 6, 10)) == pytest.approx(3.0, abs=1e-9)


def test_crps_hypergeometric__array_arguments():
    from scoringrules import crps_hypergeometric

    # Same identity, elementwise over arrays, including an array of n.
    y, m, n, k = [1, 2, 5], [3, 4, 5], [6, 5, 8], [4, 5, 9]
    expected = [_hypergeom_crps_exact(*args) for args in zip(y, m, n, k)]
    out = crps_hypergeometric(np.array(y), np.array(m), np.array(n), np.array(k))
    np.testing.assert_allclose(out, expected, rtol=1e-9)


# ---------------------------------------------------------------------------
# chao1_ci
# ---------------------------------------------------------------------------
# Source: the EstimateS manual equations that the docs name.  With S observed species,
# N individuals, F1 singletons, F2 doubletons and r = F1/F2:
#   Eq 5  var = F2 (r^2/2 + r^3 + r^4/4)
#   Eq 6  var = F1(F1-1)/(2(F2+1)) + F1(2F1-1)^2/(4(F2+1)^2) + F1^2 F2 (F1-1)^2/(4(F2+1)^4)
#   Eq 7  var = F1(F1-1)/2 + F1(2F1-1)^2/4 - F1^4/(4 Chao1)
#   Eq 8  var = S P (1-P), P = exp(-N/S)
#   Eq 13 T = Chao1 - S, K = exp(z sqrt(log(1 + var/T^2))), CI = (S + T/K, S + T K)
#   Eq 14 S/(1-P) -/+ z sqrt(var)/(1-P), lower bound not below S
# Eq 5 was also checked by the delta method: var = sum_i g_i^2 F_i - Chao1 with
# g_1 = 1 + r, g_2 = 1 - r^2/2 and other g_i = 1 gives F2 (r^2/2 + r^3 + r^4/4).


def _chao1_ci_eq13(s_obs, chao, var, z):
    t = chao - s_obs
    k = math.exp(z * math.sqrt(math.log(1 + var / t**2)))
    return s_obs + t / k, s_obs + t * k


def test_chao1_ci__bias_corrected_equations_6_and_13():
    from skbio.diversity.alpha import chao1_ci

    # EstimateS Eqs 6 and 13, bias-corrected Chao1 = S + F1(F1-1)/(2(F2+1)).
    counts = [1, 1, 1, 1, 2, 2, 5, 9, 0]
    s, f1, f2 = 8, 4, 2
    chao = s + f1 * (f1 - 1) / (2 * (f2 + 1))
    var = (
        f1 * (f1 - 1) / (2 * (f2 + 1))
        + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
        + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4)
    )
    np.testing.assert_allclose(chao1_ci(counts), _chao1_ci_eq13(s, chao, var, 1.96), rtol=1e-12)


@pytest.mark.parametrize("f1,f2", [(4, 2), (3, 3), (12, 2)])
def test_chao1_ci__uncorrected_equations_5_and_13(f1, f2):
    from skbio.diversity.alpha import chao1_ci

    # EstimateS Eqs 5 and 13 (r^4 coefficient 1/4, also Chao 1987), Chao1 = S + F1^2/(2 F2).
    counts = [1] * f1 + [2] * f2 + [6, 11]
    s, r = len(counts), f1 / f2
    chao = s + f1**2 / (2 * f2)
    var = f2 * (r**2 / 2 + r**3 + r**4 / 4)
    out = chao1_ci(counts, bias_corrected=False)
    np.testing.assert_allclose(out, _chao1_ci_eq13(s, chao, var, 1.96), rtol=1e-9)


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__no_doubletons_equations_7_and_13(bias_corrected):
    from skbio.diversity.alpha import chao1_ci

    # EstimateS Eqs 7 and 13.  The docs say the bias-corrected estimator is used when
    # there are no doubletons, whatever `bias_corrected` is: Chao1 = S + F1(F1-1)/2.
    counts = [1, 1, 1, 4, 7]
    s, f1 = 5, 3
    chao = s + f1 * (f1 - 1) / 2
    var = f1 * (f1 - 1) / 2 + f1 * (2 * f1 - 1) ** 2 / 4 - f1**4 / (4 * chao)
    out = chao1_ci(counts, bias_corrected=bias_corrected)
    np.testing.assert_allclose(out, _chao1_ci_eq13(s, chao, var, 1.96), rtol=1e-12)


def test_chao1_ci__no_singletons_equation_14():
    from skbio.diversity.alpha import chao1_ci

    # EstimateS Eq 14 with the Eq 8 variance; the lower bound is cut at S.
    counts = [2, 2, 3, 2, 3]
    s, n, z = 5, 12, 1.96
    p = math.exp(-n / s)
    half = z * math.sqrt(s * p * (1 - p)) / (1 - p)
    centre = s / (1 - p)
    np.testing.assert_allclose(chao1_ci(counts), (max(s, centre - half), centre + half), rtol=1e-12)


def test_chao1_ci__zscore_is_symmetric_on_the_log_scale():
    from skbio.diversity.alpha import chao1_ci

    # Eq 13: (lower - S)(upper - S) = T^2 for every z, and log((upper-S)/T) is linear in z.
    counts = [1, 1, 1, 1, 1, 2, 2, 3, 8]
    s, t = 9, 5 * 4 / (2 * 3)
    lo1, up1 = chao1_ci(counts, zscore=1.0)
    lo2, up2 = chao1_ci(counts, zscore=2.0)
    assert (lo1 - s) * (up1 - s) == pytest.approx(t**2, rel=1e-10)
    assert (lo2 - s) * (up2 - s) == pytest.approx(t**2, rel=1e-10)
    assert math.log((up2 - s) / t) == pytest.approx(2 * math.log((up1 - s) / t), rel=1e-10)


# ---------------------------------------------------------------------------
# mixing_power
# ---------------------------------------------------------------------------

_POWERS = [
    -4, -3, -2, -1, 1, 2, 3, 4,
    1 / 3, -1 / 3, 2 / 3, -2 / 3, 4 / 3, -4 / 3,
    0.5, -0.5, 1.5, -1.5, 0.25, -0.25, 0.75, -0.75, 0.125, -0.125,
    2.5, -1.7, 0.9,
]  # fmt: skip


def test_mixing_power__docstring_example():
    from chemicals.utils import mixing_power

    # Documented example (DIPPR9B, r=-2); the documented formula gives the same number.
    expected = (0.258 / 0.1692**2 + 0.742 / 0.1528**2) ** -0.5
    assert expected == pytest.approx(0.15657104706719646, rel=1e-12)
    assert mixing_power([0.258, 0.742], [0.1692, 0.1528], -2) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("r", _POWERS)
def test_mixing_power__documented_formula_for_each_exponent(r):
    from chemicals.utils import mixing_power

    # Documented formula solved for the mixture: (sum z_i p_i^r)^(1/r).
    fracs, props = [0.2, 0.5, 0.3], [0.6, 2.0, 7.5]
    expected = sum(z * p**r for z, p in zip(fracs, props)) ** (1.0 / r)
    assert mixing_power(fracs, props, r) == pytest.approx(expected, rel=1e-11)


@pytest.mark.parametrize("r", _POWERS)
def test_mixing_power__equal_properties_and_scaling(r):
    from chemicals.utils import mixing_power

    # Identities of the power mean: equal inputs give that value, and it is homogeneous
    # of degree 1 in the properties (the docs: "entirely dimensionless").
    assert mixing_power([0.3, 0.7], [5.0, 5.0], r) == pytest.approx(5.0, rel=1e-11)
    base = mixing_power([0.3, 0.7], [1.5, 4.0], r)
    assert mixing_power([0.3, 0.7], [15.0, 40.0], r) == pytest.approx(10 * base, rel=1e-11)


def test_mixing_power__hand_values():
    from chemicals.utils import mixing_power

    # Documented formula with z=(1/2,1/2), p=(1,4): r=1 -> 2.5; r=-1 -> 1/(5/8) = 1.6;
    # r=1/2 -> 1.5^2 = 2.25; r=3/2 -> (1/2 + 8/2)^(2/3) = 4.5^(2/3); r=2 -> sqrt(8.5).
    z, p = [0.5, 0.5], [1.0, 4.0]
    assert mixing_power(z, p, 1) == pytest.approx(2.5, rel=1e-12)
    assert mixing_power(z, p, -1) == pytest.approx(1.6, rel=1e-12)
    assert mixing_power(z, p, 0.5) == pytest.approx(2.25, rel=1e-12)
    assert mixing_power(z, p, 1.5) == pytest.approx(4.5 ** (2 / 3), rel=1e-12)
    assert mixing_power(z, p, 2) == pytest.approx(math.sqrt(8.5), rel=1e-12)


def test_mixing_power__increases_with_exponent():
    from chemicals.utils import mixing_power

    # Power mean inequality: for unequal inputs the mean rises strictly with r.
    values = [mixing_power([0.4, 0.6], [1.0, 3.0], r) for r in sorted(_POWERS)]
    assert np.all(np.diff(values) > 0)


# ---------------------------------------------------------------------------
# osrt
# ---------------------------------------------------------------------------
# Hayter (1990), cited in the docs: for ordered groups the one-sided studentised range
# statistic is h = max_{i<j} (mean_j - mean_i) / (s / sqrt(n)), with the pooled variance
# s^2 on N - k degrees of freedom.  The sign is kept, which makes the test one-sided.
# The docs say the p-value comes from the Tukey (studentised range) distribution.


def _osrt(groups):
    from scikit_posthocs import test_osrt as osrt

    frame = pd.DataFrame(
        [(f"g{i}", v) for i, g in enumerate(groups) for v in g], columns=["group", "value"]
    )
    p, stat, df = osrt(frame, val_col="value", group_col="group")
    return float(p), float(stat), int(df)


def test_osrt__balanced_increasing_groups_hand_value():
    # Hayter's statistic: means 2, 3, 5, s^2 = 1, n = 3 gives h = 3/(1/sqrt 3) = 3 sqrt 3,
    # df = 9 - 3 = 6; p from the studentised range distribution named in the docs.
    p, stat, df = _osrt([[1, 2, 3], [2, 3, 4], [4, 5, 6]])
    assert df == 6
    assert stat == pytest.approx(3 * math.sqrt(3), rel=1e-12)
    assert p == pytest.approx(stats.studentized_range.sf(3 * math.sqrt(3), 3, 6), rel=1e-6)


def test_osrt__tukey_table_critical_value():
    # Published studentised range table: q_0.05(3 groups, 6 df) = 4.339.  With s = 1 and
    # n = 3 a mean difference of 4.339/sqrt(3) gives h = 4.339, so p = 0.05.
    d = 4.339 / math.sqrt(3)
    p, stat, df = _osrt([[-1, 0, 1], [-1 + d / 2, d / 2, 1 + d / 2], [-1 + d, d, 1 + d]])
    assert (stat, df) == (pytest.approx(4.339, rel=1e-12), 6)
    assert p == pytest.approx(0.05, abs=1e-4)


def test_osrt__docstring_data_statistic():
    # Hayter's statistic on the documented example.  The largest ordered difference is
    # between "a" and "b"; every group has 5 values.
    a, b, c = [1, 2, 3, 5, 1], [12, 31, 54, 62, 12], [10, 12, 6, 74, 11]
    ms = [sum(g) / 5 for g in (a, b, c)]
    ss = sum((v - m) ** 2 for g, m in zip((a, b, c), ms) for v in g)
    h = max(ms[1] - ms[0], ms[2] - ms[0], ms[2] - ms[1]) / math.sqrt(ss / 12 / 5)
    p, stat, df = _osrt([a, b, c])
    assert df == 12
    assert stat == pytest.approx(h, rel=1e-12)
    assert p == pytest.approx(stats.studentized_range.sf(h, 3, 12), rel=1e-6)


def test_osrt__two_groups_match_pooled_t_test():
    # Identity: for k = 2 the studentised range is sqrt(2)|t| of the pooled t test, so the
    # Tukey p-value is the two-sided t p-value (Tukey-Kramer form for unequal sizes).
    a, b = [1.0, 2.5, 3.0, 4.2], [3.1, 5.0, 6.2, 4.4, 7.0, 5.5]
    t, p_t = stats.ttest_ind(b, a)
    p, stat, df = _osrt([a, b])
    assert t > 0 and df == 8
    assert stat == pytest.approx(math.sqrt(2) * t, rel=1e-10)
    assert p == pytest.approx(p_t, rel=1e-5)


def test_osrt__statistic_is_one_sided_for_decreasing_means():
    # Hayter's statistic: means 5, 3, 2 have ordered differences -2, -3, -1, so
    # h = -1/(1/sqrt 3) = -sqrt 3.
    _, stat, _ = _osrt([[4, 5, 6], [2, 3, 4], [1, 2, 3]])
    assert stat == pytest.approx(-math.sqrt(3), rel=1e-12)


def test_osrt__decreasing_means_do_not_support_increasing_alternative():
    # One-sided test against an increasing order: strongly decreasing means are no
    # evidence for it, and a statistic below zero has Tukey upper-tail probability 1.
    p, _, _ = _osrt([[10, 11, 12], [5, 6, 7], [0, 1, 2]])
    assert p > 0.5


# ---------------------------------------------------------------------------
# invwishart_entropy
# ---------------------------------------------------------------------------


def _invwishart_entropy_formula(nu, psi):
    # H = -E[log f(S)] for the documented PDF, using E log|S| = log|Psi| - p log 2 -
    # psi_p(nu/2) and E tr(Psi S^-1) = nu p (S^-1 ~ Wishart(nu, Psi^-1), as documented):
    # H = log Gamma_p(nu/2) + nu p/2 + (p+1)/2 log|Psi/2| - (nu+p+1)/2 psi_p(nu/2).
    psi = np.atleast_2d(psi)
    p = psi.shape[0]
    mv_digamma = sum(special.digamma((nu - i) / 2) for i in range(p))
    return (
        special.multigammaln(nu / 2, p)
        + nu * p / 2
        + (p + 1) / 2 * np.linalg.slogdet(psi / 2)[1]
        - (nu + p + 1) / 2 * mv_digamma
    )


@pytest.mark.parametrize("nu,scale", [(3, 1.0), (6, 1.0), (5, 2.5), (1, 0.4)])
def test_invwishart_entropy__one_dimension_is_inverse_gamma(nu, scale):
    # Documented: in 1-D the law is inverse gamma with a = nu/2, scale psi/2.  Its
    # entropy is a + log(b Gamma(a)) - (1+a) digamma(a).
    a, b = nu / 2, scale / 2
    expected = a + math.log(b) + math.lgamma(a) - (1 + a) * special.digamma(a)
    assert float(stats.invwishart.entropy(nu, scale)) == pytest.approx(expected, rel=1e-10)


def test_invwishart_entropy__one_dimension_numerical_integral():
    # Definition H = -int f log f with the documented PDF, integrated over u = log x.
    nu, scale = 7, 3.0

    def integrand(u):
        x = math.exp(u)
        logf = (
            nu / 2 * math.log(scale) - nu / 2 * math.log(2) - (nu + 2) / 2 * u
            - math.lgamma(nu / 2) - scale / (2 * x)
        )
        return -math.exp(logf + u) * logf

    expected = integrate.quad(integrand, -6, 12, epsabs=1e-11, limit=400)[0]
    assert float(stats.invwishart.entropy(nu, scale)) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("nu", [2, 3, 6, 11])
def test_invwishart_entropy__matrix_closed_form(nu):
    # Closed form derived from the documented PDF (see the helper).  nu = p is allowed.
    psi = np.array([[2.0, 0.7], [0.7, 1.5]])
    assert float(stats.invwishart.entropy(nu, psi)) == pytest.approx(_invwishart_entropy_formula(nu, psi), rel=1e-10)


def test_invwishart_entropy__two_dimensions_numerical_integral():
    # Definition H = -int f log f for the documented PDF with p = 2, Psi = I.  In the
    # eigenvalues l1 > l2 the volume element is proportional to (l1 - l2) dl1 dl2; the
    # constant follows from int f = 1.
    nu = 7
    u, w = np.polynomial.legendre.leggauss(400)
    u, w = 7.0 * u, 7.0 * w  # log eigenvalues on [-7, 7]
    l1, l2 = np.exp(u)[:, None], np.exp(u)[None, :]
    logf = -nu * math.log(2) - special.multigammaln(nu / 2, 2) - (nu + 3) / 2 * np.log(l1 * l2) - (1 / l1 + 1 / l2) / 2
    measure = np.abs(l1 - l2) * l1 * l2 * w[:, None] * w[None, :]
    mass = np.sum(np.exp(logf) * measure)
    expected = -np.sum(np.exp(logf) * logf * measure) / mass
    assert float(stats.invwishart.entropy(nu, np.eye(2))) == pytest.approx(expected, rel=1e-3)


def test_invwishart_entropy__change_of_variables():
    # Identity: S -> A S A^T maps W^-1(nu, Psi) to W^-1(nu, A Psi A^T) with Jacobian
    # |A|^(p+1), so the entropy grows by (p+1) log|A|.
    psi = np.array([[1.0, 0.2, 0.1], [0.2, 2.0, -0.3], [0.1, -0.3, 1.5]])
    a = np.array([[2.0, 0.0, 0.0], [0.5, 1.0, 0.0], [-1.0, 0.3, 3.0]])
    base = float(stats.invwishart.entropy(6, psi))
    moved = float(stats.invwishart.entropy(6, a @ psi @ a.T))
    assert moved - base == pytest.approx(4 * math.log(6.0), rel=1e-9)


# ---------------------------------------------------------------------------
# yulesimon_cdf
# ---------------------------------------------------------------------------


def test_yulesimon_cdf__alpha_one_and_two_closed_forms():
    # Documented PMF alpha B(k, alpha+1): alpha=1 gives 1/(k(k+1)), whose sum telescopes
    # to k/(k+1); alpha=2 gives 4/(k(k+1)(k+2)), whose sum is 1 - 2/((k+1)(k+2)).
    k = np.array([1, 2, 3, 10, 1000])
    np.testing.assert_allclose(stats.yulesimon.cdf(k, 1), k / (k + 1), rtol=1e-12)
    np.testing.assert_allclose(stats.yulesimon.cdf(k, 2), 1 - 2 / ((k + 1) * (k + 2)), rtol=1e-12)


@pytest.mark.parametrize("alpha", [0.3, 1.7, 4.0, 11.0])
def test_yulesimon_cdf__is_the_sum_of_the_documented_pmf(alpha):
    # Definition F(k) = sum_{j<=k} alpha B(j, alpha+1), the documented PMF.
    k = np.arange(1, 61)
    expected = np.cumsum(alpha * special.beta(k, alpha + 1))
    np.testing.assert_allclose(stats.yulesimon.cdf(k, alpha), expected, rtol=1e-10)


def test_yulesimon_cdf__outside_and_between_support_points():
    # Definition of a CDF on k = 1, 2, ...: zero below 1, constant between integers.
    # With alpha = 3, F(2) = 3 B(1,4) + 3 B(2,4) = 3/4 + 3/20 = 0.9.
    np.testing.assert_allclose(stats.yulesimon.cdf([-3, 0, 0.99], 3), 0.0, atol=1e-15)
    np.testing.assert_allclose(stats.yulesimon.cdf([2, 2.5, 2.999], 3), 0.9, rtol=1e-12)
    assert stats.yulesimon.cdf(np.inf, 3) == 1.0


def test_yulesimon_cdf__loc_shifts_the_distribution():
    # Documented: loc shifts the distribution, so cdf(k, alpha, loc) = cdf(k-loc, alpha).
    # With alpha = 1 this is (k-loc)/(k-loc+1).
    np.testing.assert_allclose(stats.yulesimon.cdf([5, 6, 9], 1, loc=4), [1 / 2, 2 / 3, 5 / 6], rtol=1e-12)


def test_yulesimon_cdf__heavy_tail():
    # Identity: 1 - F(k) = k B(k, alpha+1) -> Gamma(alpha+1) k^-alpha for large k.
    alpha, k = 0.5, 1e8
    expected = math.gamma(alpha + 1) * k**-alpha
    assert 1 - stats.yulesimon.cdf(k, alpha) == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# mean_squared_log_error
# ---------------------------------------------------------------------------
# Documented formula: MSLE = mean((log(1+y) - log(1+yhat))^2), RMSLE = sqrt(MSLE).

_YT = np.array([1.0, 2.0, 3.0, 7.0])
_YP = np.array([1.0, 5.0, 4.0, 3.0])
# squared log errors: 0, log(2)^2, log(5/4)^2, log(2)^2
_SLE = np.array([0.0, math.log(2) ** 2, math.log(1.25) ** 2, math.log(2) ** 2])


def test_mean_squared_log_error__documented_formula_and_example():
    from sktime.performance_metrics.forecasting import MeanSquaredLogError

    # Documented formula on hand-computed log errors, and the documented example.
    assert float(MeanSquaredLogError()(_YT, _YP)) == pytest.approx(_SLE.mean(), rel=1e-12)
    example = MeanSquaredLogError()(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0]))
    assert float(example) == pytest.approx(math.log(1.25) ** 2 / 3, rel=1e-12)
    assert round(float(example), 3) == 0.017


def test_mean_squared_log_error__square_root():
    from sktime.performance_metrics.forecasting import MeanSquaredLogError

    # Documented: RMSLE = sqrt(MSLE).
    out = MeanSquaredLogError(square_root=True)(_YT, _YP)
    assert float(out) == pytest.approx(math.sqrt(_SLE.mean()), rel=1e-12)


def test_mean_squared_log_error__multioutput():
    from sktime.performance_metrics.forecasting import MeanSquaredLogError

    # Documented formula per column; "uniform_average" is the plain mean over columns and
    # an array gives averaging weights (base class docs).
    yt = np.column_stack([_YT, np.zeros(4)])
    yp = np.column_stack([_YP, np.full(4, math.e - 1)])  # second column has error 1
    cols = np.array([_SLE.mean(), 1.0])
    np.testing.assert_allclose(MeanSquaredLogError(multioutput="raw_values")(yt, yp), cols, rtol=1e-12)
    assert float(MeanSquaredLogError()(yt, yp)) == pytest.approx(cols.mean(), rel=1e-12)
    assert float(MeanSquaredLogError(multioutput=[0.25, 0.75])(yt, yp)) == pytest.approx(cols @ [0.25, 0.75], rel=1e-12)


def test_mean_squared_log_error__hierarchical_levels():
    from sktime.performance_metrics.forecasting import MeanSquaredLogError

    # Documented: "uniform_average" averages the metric over levels.
    index = pd.MultiIndex.from_product([["a", "b"], range(4)], names=["instance", "time"])
    yt = pd.DataFrame({"y": np.concatenate([_YT, np.zeros(4)])}, index=index)
    yp = pd.DataFrame({"y": np.concatenate([_YP, np.full(4, math.e - 1)])}, index=index)
    expected = (_SLE.mean() + 1.0) / 2
    assert float(MeanSquaredLogError()(yt, yp)) == pytest.approx(expected, rel=1e-12)


def test_mean_squared_log_error__by_index():
    from sktime.performance_metrics.forecasting import MeanSquaredLogError

    # Documented: by_index=True gives the metric at each time point, i.e. the summand.
    yt, yp = pd.Series(_YT), pd.Series(_YP)
    out = MeanSquaredLogError(by_index=True)(yt, yp)
    np.testing.assert_allclose(np.asarray(out).ravel(), _SLE, rtol=1e-12, atol=1e-15)


def test_mean_squared_log_error__by_index_with_square_root():
    from sktime.performance_metrics.forecasting import MeanSquaredLogError

    # Every log error equals d = 2, so RMSLE = 2.  Per time point, both the root of the
    # squared error and the jackknife pseudo-value that the base class docs name as the
    # default, n*2 - (n-1)*2, equal 2.
    yt = pd.Series([0.0, 1.0, 2.0, 5.0])
    yp = (1 + yt) * math.exp(2.0) - 1
    out = MeanSquaredLogError(square_root=True, by_index=True)(yt, yp)
    np.testing.assert_allclose(np.asarray(out).ravel(), 2.0, rtol=1e-10)


def test_mean_squared_log_error__sample_weight():
    from sktime.performance_metrics.forecasting import MeanSquaredLogError

    # Base class docs: the loss is "weighted by sample_weight if provided".  The weights
    # have mean 1, so sum(w e)/sum(w) and mean(w e) are the same number.
    w = np.array([0.4, 0.8, 1.2, 1.6])
    out = MeanSquaredLogError()(_YT, _YP, sample_weight=w)
    assert float(out) == pytest.approx(float(np.sum(w * _SLE) / np.sum(w)), rel=1e-12)


def test_mean_squared_log_error__equal_sample_weights_change_nothing():
    from sktime.performance_metrics.forecasting import MeanSquaredLogError

    # Base class docs: with sample_weight=None "the time indices are considered equally
    # weighted", so passing equal weights must give the unweighted loss.
    out = MeanSquaredLogError()(_YT, _YP, sample_weight=np.full(4, 2.0))
    assert float(out) == pytest.approx(_SLE.mean(), rel=1e-12)


def test_mean_squared_log_error__values_between_minus_one_and_zero():
    from sktime.performance_metrics.forecasting import MeanSquaredLogError

    # Documented formula, defined for every y > -1: log(1 - 0.5) = -log 2 and
    # log(1 - 0.75) = -2 log 2, so the squared log errors are log(2)^2 and 4 log(2)^2.
    out = MeanSquaredLogError()(np.array([-0.5, 0.0]), np.array([0.0, -0.75]))
    assert float(out) == pytest.approx(2.5 * math.log(2) ** 2, rel=1e-12)


# ---------------------------------------------------------------------------
# psd_array_multitaper
# ---------------------------------------------------------------------------


def _psd(x, sfreq, **kwargs):
    from mne.time_frequency import psd_array_multitaper

    return psd_array_multitaper(x, sfreq, verbose="ERROR", **kwargs)


@pytest.mark.parametrize("n", [64, 65])
@pytest.mark.parametrize("sfreq", [1.0, 250.0])
def test_psd_array_multitaper__unit_impulses_sum_to_flat_one_sided_density(n, sfreq):
    # Identity: the DPSS tapers have unit energy (Slepian 1978), so any weighted average
    # over tapers of |FFT(h_k * delta_t)|^2, summed over all t, equals 1 at each
    # frequency.  This is the expected PSD of white noise of variance 1.  A one-sided PSD
    # in "full" units (divided by sfreq) is then 2/sfreq, and half of that at DC and, for
    # even n only, at Nyquist, so that it integrates to the variance (Parseval).
    # The tolerance 1/n allows for windows in periodic form (one end sample dropped),
    # whose energy is slightly below 1.
    psd, freqs = _psd(np.eye(n), sfreq, normalization="full", remove_dc=False)
    expected = np.full(n // 2 + 1, 2 / sfreq)
    expected[0] /= 2
    if n % 2 == 0:
        expected[-1] /= 2
    np.testing.assert_allclose(psd.sum(axis=0), expected, rtol=1 / n)
    np.testing.assert_allclose(freqs, np.arange(n // 2 + 1) * sfreq / n, rtol=1e-12)


def test_psd_array_multitaper__full_is_length_divided_by_sfreq():
    # Documented: "full" also normalizes by the sampling rate, "length" does not.
    x = np.random.default_rng(3).normal(size=(2, 128))
    full, _ = _psd(x, 200.0, normalization="full")
    length, _ = _psd(x, 200.0, normalization="length")
    np.testing.assert_allclose(full * 200.0, length, rtol=1e-10)


@pytest.mark.parametrize("adaptive", [False, True])
def test_psd_array_multitaper__sine_power(adaptive):
    # Parseval: a sine of amplitude A has mean power A^2/2, the integral of the one-sided
    # "full" PSD.  Docs: smoothing is within +/- bandwidth/2 and low_bias keeps tapers
    # with more than 90% of their energy inside that band, so > 90% of the power is there.
    # The tolerance of 5% allows for adaptive weights, which reduce the leakage away from
    # the line and so do not preserve the total power exactly.
    sfreq, n, f0, amp, bw = 200.0, 2000, 40.0, 3.0, 2.0
    t = np.arange(n) / sfreq
    psd, freqs = _psd(amp * np.sin(2 * np.pi * f0 * t), sfreq, bandwidth=bw, normalization="full", adaptive=adaptive)
    df = freqs[1] - freqs[0]
    total = psd.sum() * df
    assert total == pytest.approx(amp**2 / 2, rel=0.05)
    assert psd[np.abs(freqs - f0) <= bw / 2 + df / 2].sum() * df > 0.9 * total


def test_psd_array_multitaper__taper_count_follows_slepian_concentration():
    # Slepian (1978): the tapers are eigenvectors of sin(2 pi W (i-j))/(pi (i-j)) and the
    # eigenvalues are their spectral concentrations.  Docs: the default bandwidth
    # 8 sfreq/n means W = 4/n, and low_bias keeps concentrations above 0.9.
    n, W = 100, 4 / 100
    d = np.subtract.outer(np.arange(n), np.arange(n))
    kernel = 2 * W * np.sinc(2 * W * d)
    n_expected = int(np.sum(np.linalg.eigvalsh(kernel) > 0.9))
    x = np.random.default_rng(4).normal(size=(3, n))
    coefs, freqs, weights = _psd(x, 100.0, output="complex")
    assert coefs.shape == (3, n_expected, freqs.size)
    assert np.iscomplexobj(coefs)
    # Docs: the default bandwidth equals bandwidth=8*(sfreq/n_times).
    np.testing.assert_allclose(_psd(x, 100.0)[0], _psd(x, 100.0, bandwidth=8.0)[0], rtol=1e-10)


@pytest.mark.parametrize("bandwidth", [4.0, 12.0])
def test_psd_array_multitaper__bandwidth_is_the_full_width_in_hz(bandwidth):
    # Docs: frequencies within +/- bandwidth/2 are smoothed together, so the half-width W
    # of Slepian's kernel is bandwidth/(2 sfreq); low_bias keeps concentrations above 0.9.
    n, sfreq = 120, 100.0
    W = bandwidth / (2 * sfreq)
    d = np.subtract.outer(np.arange(n), np.arange(n))
    n_expected = int(np.sum(np.linalg.eigvalsh(2 * W * np.sinc(2 * W * d)) > 0.9))
    x = np.random.default_rng(12).normal(size=n)
    coefs, _, _ = _psd(x, sfreq, bandwidth=bandwidth, output="complex")
    assert coefs.shape[0] == n_expected


def test_psd_array_multitaper__matches_slepian_tapers_from_definition():
    # Thomson's estimate from the definition: tapers are eigenvectors of Slepian's kernel
    # and the PSD is an average over tapers of 2|FFT(h_k x)|^2.  The averaging weights are
    # not documented, so only the bounds that hold for every weighted mean are checked.
    n = 101
    W = 4 / n
    d = np.subtract.outer(np.arange(n), np.arange(n))
    vals, vecs = np.linalg.eigh(2 * W * np.sinc(2 * W * d))
    tapers = vecs[:, vals > 0.9].T
    x = np.random.default_rng(5).normal(size=n)
    per_taper = 2 * np.abs(np.fft.rfft(tapers * (x - x.mean()), axis=1)) ** 2
    per_taper[:, 0] /= 2
    psd, _ = _psd(x, 1.0)
    # 2% margin for windows in periodic instead of symmetric form.
    assert np.all(psd <= per_taper.max(axis=0) * 1.02)
    assert np.all(psd >= per_taper.min(axis=0) * 0.98)


def test_psd_array_multitaper__remove_dc_and_frequency_limits():
    # Docs: remove_dc subtracts the mean, so an added constant changes nothing; fmin and
    # fmax are the lower and upper bounds of the frequencies returned.
    x = np.random.default_rng(6).normal(size=200)
    base, freqs = _psd(x, 100.0)
    shifted, _ = _psd(x + 50.0, 100.0)
    np.testing.assert_allclose(shifted, base, rtol=1e-6, atol=1e-10)
    kept, _ = _psd(x + 50.0, 100.0, remove_dc=False)
    assert kept[0] > 100 * base[0]
    part, part_freqs = _psd(x, 100.0, fmin=10.0, fmax=20.0)
    mask = (freqs >= 10.0) & (freqs <= 20.0)
    np.testing.assert_allclose(part_freqs, freqs[mask])
    np.testing.assert_allclose(part, base[mask], rtol=1e-10)


# ---------------------------------------------------------------------------
# cholesky_update
# ---------------------------------------------------------------------------
# Documented: the result is the Cholesky factor of L L^T + coef x x^T.  The factor with
# a positive diagonal is unique, so it is compared with a direct factorization.


def _cholesky_update(L, x, *coef):
    import jax.numpy as jnp
    from numpyro.distributions.util import cholesky_update

    return np.asarray(cholesky_update(jnp.asarray(L), jnp.asarray(x), *coef))


def test_cholesky_update__two_by_two_hand_value():
    # Documented definition: I + (1,1)(1,1)^T = [[2,1],[1,2]] has the Cholesky factor
    # [[sqrt 2, 0], [1/sqrt 2, sqrt(3/2)]].
    out = _cholesky_update(np.eye(2), np.ones(2))
    expected = [[math.sqrt(2), 0], [1 / math.sqrt(2), math.sqrt(1.5)]]
    np.testing.assert_allclose(out, expected, atol=2e-6)


@pytest.mark.parametrize("coef", [1.0, 0.3, 2.5, -0.2])
def test_cholesky_update__reconstructs_updated_matrix(coef):
    # Documented definition, for updates and a downdate that stays positive definite.
    rng = np.random.default_rng(7)
    a = rng.normal(size=(4, 4))
    cov = a @ a.T + 4 * np.eye(4)
    x = rng.normal(size=4)
    target = cov + coef * np.outer(x, x)
    assert np.linalg.eigvalsh(target)[0] > 0
    out = _cholesky_update(np.linalg.cholesky(cov), x, coef)
    np.testing.assert_allclose(out @ out.T, target, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(out, np.linalg.cholesky(target), atol=2e-5)


def test_cholesky_update__one_dimension_and_trivial_updates():
    # Identities: in 1-D the factor is sqrt(L^2 + coef x^2) = sqrt(9 + 16) = 5; coef = 0
    # or x = 0 leaves L unchanged.
    np.testing.assert_allclose(_cholesky_update(np.array([[3.0]]), np.array([4.0])), [[5.0]], rtol=1e-6)
    L = np.array([[2.0, 0.0], [-1.0, 0.5]])
    np.testing.assert_allclose(_cholesky_update(L, np.array([1.0, 2.0]), 0.0), L, atol=1e-6)
    np.testing.assert_allclose(_cholesky_update(L, np.zeros(2), 3.0), L, atol=1e-6)


def test_cholesky_update__axis_aligned_update():
    # Identity: diag(2,3,1) with x = c e_2 changes one diagonal entry only:
    # sqrt(9 + 16) = 5.
    out = _cholesky_update(np.diag([2.0, 3.0, 1.0]), np.array([0.0, 4.0, 0.0]))
    np.testing.assert_allclose(out, np.diag([2.0, 5.0, 1.0]), atol=1e-6)


def test_cholesky_update__batched_inputs():
    # Documented definition for each batch element, L (3x3) broadcast against x (5x3).
    rng = np.random.default_rng(8)
    L = np.tril(rng.normal(size=(3, 3)), -1) + np.diag([1.0, 2.0, 1.5])
    x = rng.normal(size=(5, 3))
    out = _cholesky_update(L, x)
    assert out.shape == (5, 3, 3)
    expected = np.stack([np.linalg.cholesky(L @ L.T + np.outer(v, v)) for v in x])
    np.testing.assert_allclose(out, expected, atol=2e-5)


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios
# ---------------------------------------------------------------------------
# Documented: OWA weights that give the CVaR range, i.e. CVaR_alpha of the losses plus
# CVaR_beta of the gains.  An OWA (ordered weighted average) applies its weights to the
# returns sorted from worst to best, the order in which the package's documented
# weights for the worst realization are (-1, 0, ..., 0).


def _cvar(losses, probs, alpha):
    """CVaR of a discrete loss by its definition: the mean of the worst alpha mass."""
    left, total = alpha, 0.0
    for loss, p in sorted(zip(losses, probs), reverse=True):
        take = min(p, left)
        total += take * loss
        left -= take
    return total / alpha


def _cvar_range(x, probs, alpha, beta):
    return _cvar([-v for v in x], probs, alpha) + _cvar(list(x), probs, beta)


def _owa_value(x, probs, *args, **kwargs):
    import riskfolio as rp

    w = np.asarray(rp.owa_cvrg_scenarios(np.asarray(x, float), np.asarray(probs, float), *args, **kwargs))
    assert w.shape == (len(x), 1)
    return float(np.sort(np.asarray(x, float)) @ w[:, 0]), w


def test_owa_cvrg_scenarios__equal_probabilities_hand_value():
    # CVaR definition: 10 scenarios of 0.1, alpha = 0.2: the worst two returns average
    # -5.5 and the best two 7, so the range is 5.5 + 7 = 12.5.
    x = [1, -6, 2, 0, 8, -5, 3, 6, -1, 4]
    value, w = _owa_value(x, np.full(10, 0.1), alpha=0.2)
    assert value == pytest.approx(12.5, rel=1e-10)
    np.testing.assert_allclose(w[:, 0], [-0.5, -0.5, 0, 0, 0, 0, 0, 0, 0.5, 0.5], atol=1e-10)


def test_owa_cvrg_scenarios__equal_probabilities_different_beta():
    # CVaR definition with a fractional tail: alpha = 0.25 and beta = 0.5 of 10 scenarios.
    x = [1.0, -6.0, 2.0, 0.0, 8.0, -5.0, 3.0, 6.0, -1.0, 4.0]
    p = np.full(10, 0.1)
    value, _ = _owa_value(x, p, alpha=0.25, beta=0.5)
    # Losses: (6 + 5 + 0.5*1)/2.5 = 4.6; gains: (8 + 6 + 4 + 3 + 2)/5 = 4.6.
    assert value == pytest.approx(9.2, rel=1e-10)


def test_owa_cvrg_scenarios__unequal_probabilities_hand_value():
    # CVaR definition: returns -3, -1, 0, 2 with probabilities 0.1, 0.2, 0.3, 0.4.
    # CVaR_0.2 of losses = (0.1*3 + 0.1*1)/0.2 = 2; CVaR_0.4 of gains = 2.  Sum 4.
    value, _ = _owa_value([-3, -1, 0, 2], [0.1, 0.2, 0.3, 0.4], alpha=0.2, beta=0.4)
    assert value == pytest.approx(4.0, rel=1e-10)


@pytest.mark.parametrize("alpha,beta", [(0.05, None), (0.1, 0.3), (0.35, 0.15)])
def test_owa_cvrg_scenarios__unequal_probabilities_match_cvar_definition(alpha, beta):
    # CVaR definition with random unequal probabilities and unsorted returns; the docs
    # say that beta=None duplicates alpha.
    rng = np.random.default_rng(9)
    x = rng.normal(size=40)
    p = rng.dirichlet(np.ones(40))
    value, _ = _owa_value(x, p, alpha=alpha, beta=beta)
    assert value == pytest.approx(_cvar_range(x, p, alpha, alpha if beta is None else beta), rel=1e-9)


def test_owa_cvrg_scenarios__weights_sum_to_zero():
    # Identity: the CVaR range is unchanged by adding a constant to all returns, because
    # CVaR of losses falls by c and CVaR of gains rises by c.  So the weights sum to 0.
    rng = np.random.default_rng(10)
    p = rng.dirichlet(np.ones(25))
    _, w = _owa_value(rng.normal(size=25), p, alpha=0.1, beta=0.2)
    assert float(w.sum()) == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# degree_days_below_approximation
# ---------------------------------------------------------------------------


def _degree_days_doc(tx, tn, tm, th):
    # The four documented cases, with their documented strict and non-strict bounds.
    if th > tx:
        return th - tm
    if tx >= th > tm:
        return (th - tn) / 2 - (tx - th) / 4
    if tm >= th > tn:
        return (th - tn) / 4
    return 0.0


def _daily(values, units="degC", start="2001-01-01"):
    import xarray as xr

    time = pd.date_range(start, periods=len(values), freq="D")
    return xr.DataArray(np.asarray(values, float), dims="time", coords={"time": time}, attrs={"units": units})


def _degree_days(tx, tn, tm, thresh, freq="YS"):
    from xclim.compute import degree_days_below_approximation

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return degree_days_below_approximation(tx, tn, tm, thresh, freq)


def test_degree_days_below_approximation__each_documented_case():
    # Documented formula.  Threshold 17 degC, days in order: all below (17-5 = 12),
    # mean below ((17-10)/2 - (20-17)/4 = 2.75), mean above ((17-15)/4 = 0.5), all above 0.
    days = [((10, 0, 5), 12.0), ((20, 10, 14), 2.75), ((25, 15, 19), 0.5), ((30, 20, 25), 0.0)]
    for (tx, tn, tm), expected in days:
        out = _degree_days(_daily([tx] * 3), _daily([tn] * 3), _daily([tm] * 3), "17 degC")
        assert float(out[0]) == pytest.approx(3 * expected, abs=1e-10)


def test_degree_days_below_approximation__sums_over_resampling_period():
    # Documented: daily values accumulated for each period of `freq`.  January 1-31 with
    # a mean of 7 below the threshold every day gives 31*7; February 1-28 gives 28*7.
    n = 59
    tx, tn, tm = _daily(np.full(n, 12.0)), _daily(np.full(n, 6.0)), _daily(np.full(n, 10.0))
    out = _degree_days(tx, tn, tm, "17 degC", "MS")
    np.testing.assert_allclose(out.values, [31 * 7.0, 28 * 7.0])


def test_degree_days_below_approximation__random_days():
    # Documented formula, summed over a year of random days.
    rng = np.random.default_rng(11)
    tm = rng.normal(15, 8, size=365)
    tx, tn = tm + rng.uniform(0.5, 8, 365), tm - rng.uniform(0.5, 8, 365)
    expected = sum(_degree_days_doc(a, b, c, 15.5) for a, b, c in zip(tx, tn, tm))
    out = _degree_days(_daily(tx), _daily(tn), _daily(tm), "15.5 degC")
    assert out.sizes["time"] == 1
    assert float(out[0]) == pytest.approx(expected, rel=1e-10)


def test_degree_days_below_approximation__kelvin_and_celsius_inputs_agree():
    # Identity: a temperature difference is the same number in K and in degC, so the
    # degree days do not depend on which of the two units the inputs use.
    tx, tn, tm = np.array([20.0, 12.0, 28.0]), np.array([10.0, 4.0, 16.0]), np.array([14.0, 8.0, 21.0])
    expected = sum(_degree_days_doc(a, b, c, 17.0) for a, b, c in zip(tx, tn, tm))
    out = _degree_days(_daily(tx + 273.15, "K"), _daily(tn + 273.15, "K"), _daily(tm + 273.15, "K"), "17 degC")
    assert float(out[0]) == pytest.approx(expected, rel=1e-9)


def test_degree_days_below_approximation__inputs_in_different_units():
    # Same identity when only the mean temperature is in K: each input has its own units
    # attribute, so the documented formula applies to the physical temperatures.
    # Each of the 3 equal days gives (17-10)/2 - (20-17)/4 = 2.75.
    tx, tn, tm = [20.0] * 3, [10.0] * 3, [14.0] * 3
    out = _degree_days(_daily(tx), _daily(tn), _daily(np.add(tm, 273.15), "K"), "17 degC")
    assert float(out[0]) == pytest.approx(3 * 2.75, rel=1e-9)


def test_degree_days_below_approximation__threshold_equal_to_maximum():
    # Documented bounds: thresh == tasmax falls in "tasmax >= thresh > tas", so the value
    # is (10-0)/2 - 0 = 5 on each of 3 equal days.
    out = _degree_days(_daily([10.0] * 3), _daily([0.0] * 3), _daily([4.0] * 3), "10 degC")
    assert float(out[0]) == pytest.approx(3 * 5.0, rel=1e-12)


def test_degree_days_below_approximation__threshold_equal_to_mean():
    # Documented bounds: thresh == tas falls in "tas >= thresh > tasmin", so the value is
    # (14-10)/4 = 1 on each of 3 equal days.
    out = _degree_days(_daily([20.0] * 3), _daily([10.0] * 3), _daily([14.0] * 3), "14 degC")
    assert float(out[0]) == pytest.approx(3 * 1.0, rel=1e-12)
