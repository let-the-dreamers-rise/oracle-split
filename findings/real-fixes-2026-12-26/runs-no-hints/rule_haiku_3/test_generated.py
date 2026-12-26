"""Unit tests for 13 functions from third-party packages.

Expected values are taken only from:
  * the formula in each function's documentation or cited paper,
  * a mathematical identity (stated in each test's comment),
  * a closed form derived in the comment from a stated density or definition.
No expected value is read from, or obtained by running, the function under test.
"""

import math
from fractions import Fraction
from math import comb

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.special import digamma, gammaln
from scipy.signal.windows import dpss
from scipy.stats import studentized_range


# ---------------------------------------------------------------------------
# 1. scoringrules.weighted_interval_score
# ---------------------------------------------------------------------------
import scoringrules as sr


def _interval_score_doc(y, lo, up, a):
    """Interval score, docstring of scoringrules.interval_score (Gneiting & Raftery 2007)."""
    if y < lo:
        return (up - lo) + (2.0 / a) * (lo - y)
    if y > up:
        return (up - lo) + (2.0 / a) * (y - up)
    return up - lo


def test_weighted_interval_score__default_weights_per_docstring():
    # Bracher et al. 2021 WIS as written in the docstring:
    #   WIS = 1/(K+0.5) * (w0*|y-m| + sum_k w_k * IS_alpha_k)
    # with w0 = 0.5 and the docstring's default w_k = 2/alpha_k.
    # Hand values: y=10, m=9, alpha=(0.2, 0.5).
    #   IS_0.2: PI [7, 13] contains y -> 13-7 = 6; w=2/0.2=10 -> 60
    #   IS_0.5: PI [8.5, 9.5], y above -> 1 + (2/0.5)*0.5 = 3; w=2/0.5=4 -> 12
    #   median: 0.5*|10-9| = 0.5
    #   WIS = (0.5 + 60 + 12) / 2.5 = 29.0
    y = np.array([10.0])
    m = np.array([9.0])
    lower = np.array([[7.0, 8.5]])
    upper = np.array([[13.0, 9.5]])
    alpha = np.array([0.2, 0.5])
    out = sr.weighted_interval_score(y, m, lower, upper, alpha)
    assert out.shape == (1,)
    assert out[0] == pytest.approx(29.0, rel=1e-12)


def test_weighted_interval_score__explicit_weights_alpha_over_two():
    # Bracher et al. 2021 (PLoS Comput Biol 17(2):e1008618) uses w_k = alpha_k / 2
    # and w_0 = 1/2, which makes WIS approximate CRPS. Same data as above:
    #   (0.5*1 + 0.1*6 + 0.25*3) / 2.5 = 1.85 / 2.5 = 0.74
    y = np.array([10.0])
    m = np.array([9.0])
    lower = np.array([[7.0, 8.5]])
    upper = np.array([[13.0, 9.5]])
    alpha = np.array([0.2, 0.5])
    w_alpha = alpha / 2
    out = sr.weighted_interval_score(y, m, lower, upper, alpha, w_alpha=w_alpha)
    assert out[0] == pytest.approx(0.74, rel=1e-12)


def test_weighted_interval_score__inside_all_intervals_at_median_is_weighted_width():
    # When y equals the median and lies inside every PI, the median term is 0 and
    # each IS is the interval width, so WIS = sum_k w_k (u_k - l_k) / (K + 0.5).
    # Using the documented weights w_k = 2/alpha_k:
    #   (10*6 + 4*1) / 2.5 = 25.6
    y = np.array([9.0])
    m = np.array([9.0])
    lower = np.array([[7.0, 8.5]])
    upper = np.array([[13.0, 9.5]])
    alpha = np.array([0.2, 0.5])
    out = sr.weighted_interval_score(y, m, lower, upper, alpha)
    assert out[0] == pytest.approx(25.6, rel=1e-12)


def test_weighted_interval_score__nonnegative():
    # WIS is a weighted sum of absolute errors and nonnegative interval scores,
    # so it is >= 0 for any input (Bracher et al. 2021, definition).
    rng = np.random.default_rng(3)
    y = rng.normal(size=20)
    m = rng.normal(size=20)
    alpha = np.array([0.1, 0.4, 0.8])
    center = rng.normal(size=(20, 1))
    half = np.abs(rng.normal(size=(20, 3))) + 0.1
    lower = center - half
    upper = center + half
    out = sr.weighted_interval_score(y, m, lower, upper, alpha)
    assert np.all(out >= 0)


# ---------------------------------------------------------------------------
# 2. scoringrules.error_spread_score
# ---------------------------------------------------------------------------
# Christensen, Moroz & Palmer (2015), error-spread score. For an ensemble with
# mean m, sample standard deviation s (ddof=1) and error e = m - y, the score
# targets s^2 = e^2; with a symmetric ensemble the skewness term vanishes, so
# the score is (s^2 - e^2)^2.

_SYM_FCT = np.array([[-2.0, -1.0, 1.0, 2.0]])  # mean 0, sum of squares 10, s^2 = 10/3


def test_error_spread_score__zero_error_gives_spread_to_fourth_power():
    # With obs equal to the ensemble mean, e = 0 and the score is s^4.
    # Symmetric ensemble: s^2 = (4+1+1+4)/3 = 10/3, so score = (10/3)^2 = 100/9.
    out = sr.error_spread_score(np.array([0.0]), _SYM_FCT)
    assert out[0] == pytest.approx(100.0 / 9.0, rel=1e-12)


def test_error_spread_score__symmetric_ensemble_matches_s2_minus_e2_squared():
    # Symmetric ensemble -> skewness term is zero -> ES = (s^2 - e^2)^2.
    # obs = 2, e = 0 - 2 = -2, e^2 = 4, s^2 = 10/3: (10/3 - 4)^2 = 4/9.
    out = sr.error_spread_score(np.array([2.0]), _SYM_FCT)
    assert out[0] == pytest.approx(4.0 / 9.0, rel=1e-12)


def test_error_spread_score__shift_invariance():
    # Adding c to obs and to every member leaves m-y, s and the skewness unchanged.
    c = 7.25
    a = sr.error_spread_score(np.array([2.0]), _SYM_FCT)
    b = sr.error_spread_score(np.array([2.0 + c]), _SYM_FCT + c)
    assert b[0] == pytest.approx(a[0], rel=1e-10)


def test_error_spread_score__scale_homogeneity_degree_four():
    # Scaling obs and members by k scales s and e by k, so the score scales by k^4
    # (the score is a square of a quantity homogeneous of degree 2).
    k = 3.0
    a = sr.error_spread_score(np.array([2.0]), _SYM_FCT)
    b = sr.error_spread_score(np.array([2.0 * k]), _SYM_FCT * k)
    assert b[0] == pytest.approx(k**4 * a[0], rel=1e-10)


def test_error_spread_score__nonnegative_for_random_ensembles():
    # The score is defined as a square, so it cannot be negative.
    rng = np.random.default_rng(11)
    obs = rng.normal(size=50)
    fct = rng.normal(size=(50, 8))
    out = sr.error_spread_score(obs, fct)
    assert np.all(out >= 0)


def test_error_spread_score__ensemble_axis_argument():
    # m_axis names the ensemble axis; moving the ensemble to axis 0 with m_axis=0
    # must give the same answer as the default last-axis layout.
    obs = np.array([2.0])
    a = sr.error_spread_score(obs, _SYM_FCT)
    b = sr.error_spread_score(obs, _SYM_FCT.T, m_axis=0)
    assert np.allclose(a, b)


# ---------------------------------------------------------------------------
# 3. scoringrules.crps_hypergeometric
# ---------------------------------------------------------------------------
# Population: m successes, n failures, k draws without replacement.
# X = number of successes among the draws, f(x) = C(m,x) C(n,k-x) / C(m+n,k).


def _hyp_pmf(x, m, n, k):
    if x < 0 or x > m or k - x < 0 or k - x > n:
        return Fraction(0)
    return Fraction(comb(m, x) * comb(n, k - x), comb(m + n, k))


def _hyp_cdf(x, m, n, k):
    return sum((_hyp_pmf(t, m, n, k) for t in range(0, x + 1)), Fraction(0))


def _crps_doc_formula(y, m, n, k):
    # Docstring formula (Jordan, Krueger & Lerch 2019):
    #   CRPS = 2 * sum_{x=0}^{n} f(x) (1{y<x} - F(x) + f(x)/2)(x - y)
    total = Fraction(0)
    for x in range(0, n + 1):
        f = _hyp_pmf(x, m, n, k)
        F = _hyp_cdf(x, m, n, k)
        ind = 1 if y < x else 0
        total += 2 * f * (ind - F + f / 2) * (x - y)
    return float(total)


def _crps_energy(y, m, n, k):
    # Energy form of the CRPS (identity): CRPS = E|X - y| - (1/2) E|X - X'|,
    # with X, X' independent copies, summed over the full support of X.
    support = [x for x in range(0, min(k, m) + 1) if 0 <= k - x <= n]
    e1 = sum((_hyp_pmf(x, m, n, k) * abs(x - y) for x in support), Fraction(0))
    e2 = Fraction(0)
    for x in support:
        for xp in support:
            e2 += _hyp_pmf(x, m, n, k) * _hyp_pmf(xp, m, n, k) * abs(x - xp)
    return float(e1 - e2 / 2)


def test_crps_hypergeometric__matches_docstring_formula():
    # m=3, n=4, k=3, y=2: support of X is 0..3, inside 0..n, so the documented
    # sum is over the full support.
    expected = _crps_doc_formula(2, 3, 4, 3)
    out = sr.crps_hypergeometric(2, 3, 4, 3)
    assert float(out) == pytest.approx(expected, rel=1e-10)


def test_crps_hypergeometric__energy_identity():
    # CRPS = E|X-y| - 0.5 E|X-X'| is a standard identity for any distribution.
    expected = _crps_energy(5, 7, 13, 12)
    out = sr.crps_hypergeometric(5, 7, 13, 12)
    assert float(out) == pytest.approx(expected, rel=1e-10)


def test_crps_hypergeometric__degenerate_no_successes_is_absolute_error():
    # m=0: every draw is a failure, X = 0 almost surely, so CRPS(point mass 0, y) = |y|.
    assert float(sr.crps_hypergeometric(3, 0, 5, 2)) == pytest.approx(3.0, rel=1e-12)
    assert float(sr.crps_hypergeometric(-2, 0, 5, 2)) == pytest.approx(2.0, rel=1e-12)


def test_crps_hypergeometric__zero_draws_is_absolute_error():
    # k=0: X = 0 almost surely, so CRPS = |y|.
    assert float(sr.crps_hypergeometric(4, 6, 3, 0)) == pytest.approx(4.0, rel=1e-12)


def test_crps_hypergeometric__nonnegative_and_vectorised():
    # CRPS is nonnegative, and a vector call must match scalar calls elementwise.
    ys = np.array([0, 1, 2, 3, 4])
    vec = np.asarray(sr.crps_hypergeometric(ys, 3, 4, 3))
    scalar = np.array([float(sr.crps_hypergeometric(int(y), 3, 4, 3)) for y in ys])
    assert np.all(vec >= 0)
    assert np.allclose(vec, scalar)


def test_crps_hypergeometric__docstring_sum_limit_when_support_exceeds_n():
    # m=5, n=2, k=4: support of X is 2..4, which goes beyond n=2.
    # The docstring formula sums only x = 0..n, so it is followed literally here.
    expected = _crps_doc_formula(1, 5, 2, 4)
    out = sr.crps_hypergeometric(1, 5, 2, 4)
    assert float(out) == pytest.approx(expected, rel=1e-10)


# ---------------------------------------------------------------------------
# 4. skbio.diversity.alpha.chao1_ci
# ---------------------------------------------------------------------------
from skbio.diversity.alpha import chao1_ci


def _chao1_bc(S, f1, f2):
    # Chao (1987) bias-corrected estimator: S_obs + f1(f1-1)/(2(f2+1))
    return S + f1 * (f1 - 1) / (2.0 * (f2 + 1))


def _chao1_var_bc(f1, f2):
    # Chao (1987) variance, bias-corrected form (EstimateS manual, eq. 6)
    return (
        f1 * (f1 - 1) / (2.0 * (f2 + 1))
        + f1 * (2 * f1 - 1) ** 2 / (4.0 * (f2 + 1) ** 2)
        + f1**2 * f2 * (f1 - 1) ** 2 / (4.0 * (f2 + 1) ** 4)
    )


def _chao_ci_formula(S, chao, var, z):
    # Chao (1987) log-normal interval: T = chao - S, K = exp(z sqrt(ln(1 + var/T^2))),
    # bounds S + T/K and S + T*K (EstimateS manual, eq. 13).
    T = chao - S
    K = math.exp(z * math.sqrt(math.log(1 + var / T**2)))
    return S + T / K, S + T * K


_COUNTS = [1, 1, 1, 1, 2, 2, 3, 5, 5, 10]  # S_obs=10, f1=4, f2=2


def test_chao1_ci__bias_corrected_bounds_match_formula():
    # chao1 = 10 + 4*3/(2*3) = 12; var = 25/3; T = 2.
    chao = _chao1_bc(10, 4, 2)
    var = _chao1_var_bc(4, 2)
    expected = _chao_ci_formula(10, chao, var, 1.96)
    lo, hi = chao1_ci(_COUNTS)
    assert lo == pytest.approx(expected[0], rel=1e-10)
    assert hi == pytest.approx(expected[1], rel=1e-10)


def test_chao1_ci__uncorrected_bounds_match_formula():
    # Uncorrected Chao1 (Chao 1984): S + f1^2/(2 f2) = 10 + 16/4 = 14, T = 4.
    # Uncorrected variance (EstimateS manual, eq. 5): f2 (0.5 r^2 + r^3 + 0.24 r^4), r = f1/f2 = 2.
    S, f1, f2 = 10, 4, 2
    r = f1 / f2
    chao = S + f1**2 / (2.0 * f2)
    var = f2 * (0.5 * r**2 + r**3 + 0.24 * r**4)
    expected = _chao_ci_formula(S, chao, var, 1.96)
    lo, hi = chao1_ci(_COUNTS, bias_corrected=False)
    assert lo == pytest.approx(expected[0], rel=1e-10)
    assert hi == pytest.approx(expected[1], rel=1e-10)


def test_chao1_ci__interval_brackets_chao1_point_estimate():
    # The Chao1 estimate lies inside its own interval: lower <= chao1 <= upper.
    chao = _chao1_bc(10, 4, 2)
    lo, hi = chao1_ci(_COUNTS)
    assert lo <= chao <= hi


def test_chao1_ci__zero_z_collapses_to_point_estimate():
    # With z = 0, K = 1 and both bounds equal the Chao1 point estimate.
    chao = _chao1_bc(10, 4, 2)
    lo, hi = chao1_ci(_COUNTS, zscore=0.0)
    assert lo == pytest.approx(chao, rel=1e-12)
    assert hi == pytest.approx(chao, rel=1e-12)


def test_chao1_ci__wider_for_larger_z():
    # The interval width is monotone in z.
    lo1, hi1 = chao1_ci(_COUNTS, zscore=1.0)
    lo2, hi2 = chao1_ci(_COUNTS, zscore=2.0)
    assert lo2 <= lo1 and hi2 >= hi1


def test_chao1_ci__single_singleton_gives_degenerate_interval():
    # f1 = 1 gives chao1 = S_obs (the term f1(f1-1) is zero), so the interval
    # collapses to the observed count, as the implementation's T == 0 rule states.
    lo, hi = chao1_ci([1, 2, 2, 3, 3, 3])  # S=6, f1=1, f2=2
    assert lo == pytest.approx(6.0, rel=1e-12)
    assert hi == pytest.approx(6.0, rel=1e-12)


# ---------------------------------------------------------------------------
# 5. chemicals.utils.mixing_power
# ---------------------------------------------------------------------------
from chemicals.utils import mixing_power


def _power_mix_formula(fracs, props, r):
    # Power mixing rule from the docstring: prop_mix^r = sum_i z_i prop_i^r.
    return float(sum(z * p**r for z, p in zip(fracs, props)) ** (1.0 / r))


def test_mixing_power__docstring_example_r_minus_two():
    # Docstring example: fracs (0.258, 0.742), props (0.1692, 0.1528), r = -2.
    expected = _power_mix_formula([0.258, 0.742], [0.1692, 0.1528], -2)
    assert mixing_power([0.258, 0.742], [0.1692, 0.1528], -2) == pytest.approx(
        expected, rel=1e-12
    )


def test_mixing_power__hand_value_r_minus_two():
    # fracs (0.5, 0.5), props (1, 4): sum = 0.5*1 + 0.5/16 = 0.53125,
    # mix = 0.53125^(-1/2).
    expected = 0.53125 ** (-0.5)
    assert mixing_power([0.5, 0.5], [1.0, 4.0], -2) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "r",
    [1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0, 0.5, -0.5, 1.5, -1.5, 1 / 3, -1 / 3,
     2 / 3, -2 / 3, 4 / 3, -4 / 3, 0.25],
)
def test_mixing_power__every_branch_matches_power_mean_formula(r):
    # Each branch must equal (sum z p^r)^(1/r) from the docstring.
    fracs = [0.2, 0.3, 0.5]
    props = [1.5, 2.5, 0.8]
    expected = _power_mix_formula(fracs, props, r)
    assert mixing_power(fracs, props, r) == pytest.approx(expected, rel=1e-10)


def test_mixing_power__r_one_is_arithmetic_mean():
    # r = 1: prop_mix = sum z_i p_i (definition of the power mean with r=1).
    fracs = [0.25, 0.75]
    props = [2.0, 6.0]
    assert mixing_power(fracs, props, 1) == pytest.approx(0.25 * 2 + 0.75 * 6, rel=1e-12)


def test_mixing_power__r_minus_one_is_harmonic_mean():
    # r = -1: 1/prop_mix = sum z_i / p_i.
    fracs = [0.25, 0.75]
    props = [2.0, 6.0]
    expected = 1.0 / (0.25 / 2 + 0.75 / 6)
    assert mixing_power(fracs, props, -1) == pytest.approx(expected, rel=1e-12)


def test_mixing_power__equal_properties_return_that_property():
    # If every component has the same property p, the mixture has property p for any r.
    for r in (-2.0, -1.0, 0.5, 1.0, 3.0):
        assert mixing_power([0.1, 0.4, 0.5], [3.7, 3.7, 3.7], r) == pytest.approx(3.7, rel=1e-12)


def test_mixing_power__pure_component_returns_its_property():
    # Fractions (1, 0): the mixture equals the first component for any r.
    assert mixing_power([1.0, 0.0], [5.0, 9.0], -2) == pytest.approx(5.0, rel=1e-12)


# ---------------------------------------------------------------------------
# 6. scikit_posthocs.test_osrt
# ---------------------------------------------------------------------------
import scikit_posthocs as sp


def test_osrt__statistic_equal_group_sizes_matches_studentised_range():
    # Groups a=[1,2,3], b=[4,5,6], c=[7,8,9]: means 2, 5, 8; each group SS = 2.
    # SSE = 6, df = 9 - 3 = 6, pooled s = sqrt(6/6) = 1, n_i = 3.
    # For equal n, the pairwise studentised range statistic is
    #   q_ij = (mean_j - mean_i) / (s / sqrt(n))  (Tukey studentised range form).
    # Largest over i<j: (8 - 2)/(1/sqrt(3)) = 6*sqrt(3).
    df = pd.DataFrame(
        {"values": [1, 2, 3, 4, 5, 6, 7, 8, 9], "groups": list("aaabbbccc")}
    )
    pval, stat, dof = sp.test_osrt(df, val_col="values", group_col="groups")
    assert stat == pytest.approx(6.0 * math.sqrt(3.0), rel=1e-10)
    assert dof == 6


def test_osrt__pvalue_from_studentised_range_distribution():
    # Notes of the docstring: p values come from the Tukey (studentised range) distribution.
    # k = 3 groups, df = 6, statistic 6*sqrt(3).
    df = pd.DataFrame(
        {"values": [1, 2, 3, 4, 5, 6, 7, 8, 9], "groups": list("aaabbbccc")}
    )
    pval, stat, dof = sp.test_osrt(df, val_col="values", group_col="groups")
    expected_p = studentized_range.sf(6.0 * math.sqrt(3.0), 3, 6)
    assert pval == pytest.approx(expected_p, rel=1e-8)


def test_osrt__equal_group_means_give_zero_statistic_and_unit_pvalue():
    # All group means equal -> every pairwise difference is 0 -> stat = 0,
    # and the survival function at 0 is 1.
    df = pd.DataFrame({"values": [1, 2, 3, 1, 2, 3], "groups": list("aaabbb")})
    pval, stat, dof = sp.test_osrt(df, val_col="values", group_col="groups")
    assert stat == pytest.approx(0.0, abs=1e-12)
    assert pval == pytest.approx(1.0, abs=1e-10)


def test_osrt__degrees_of_freedom_is_n_minus_k():
    # Pooled within-group (error) degrees of freedom of a one-way layout: df = n - k.
    # Here n = 6 observations in k = 2 groups, so df = 4.
    df = pd.DataFrame({"values": [1.0, 3.0, 2.0, 5.0, 4.0, 9.0],
                       "groups": list("aaabbb")})
    _, _, dof = sp.test_osrt(df, val_col="values", group_col="groups")
    assert dof == 4



# ---------------------------------------------------------------------------
# 7. scipy.stats.invwishart.entropy
# ---------------------------------------------------------------------------
from scipy.stats import invwishart


def _mgammaln(a, p):
    # log of the multivariate gamma function Gamma_p(a)
    return p * (p - 1) / 4.0 * math.log(math.pi) + sum(
        gammaln(a + (1 - j) / 2.0) for j in range(1, p + 1)
    )


def _invwishart_entropy_derived(df, scale):
    """Derived closed form (differential entropy, nats).

    Density of X ~ IW_p(nu, Psi):
        f(X) = |Psi|^{nu/2} 2^{-nu p/2} / Gamma_p(nu/2) * |X|^{-(nu+p+1)/2} exp(-tr(Psi X^{-1})/2).
    Using E ln|X| = -E ln|W| with W = X^{-1} ~ Wishart(nu, Psi^{-1}),
    E ln|W| = sum_i psi((nu-i+1)/2) + p ln2 - ln|Psi|  (Bartlett decomposition),
    and E tr(Psi X^{-1}) = nu p, the entropy H = -E ln f is
        H = ln Gamma_p(nu/2) + nu p/2 + (p+1)/2 ln|Psi| - p(p+1)/2 ln2
            - (nu+p+1)/2 * sum_{i=1}^p psi((nu-i+1)/2).
    """
    p = scale.shape[0]
    logdet = math.log(np.linalg.det(scale))
    psi_sum = sum(digamma((df - i + 1) / 2.0) for i in range(1, p + 1))
    return (
        _mgammaln(df / 2.0, p)
        + df * p / 2.0
        + (p + 1) / 2.0 * logdet
        - p * (p + 1) / 2.0 * math.log(2.0)
        - (df + p + 1) / 2.0 * psi_sum
    )


def test_invwishart_entropy__dim1_matches_inverse_gamma_entropy():
    # For p = 1, IW(nu, psi) is InvGamma(shape nu/2, scale psi/2).
    # Inverse gamma entropy (Wikipedia): H = a + ln(b Gamma(a)) - (1+a) psi(a).
    df, psi = 7.0, 2.0
    a, b = df / 2.0, psi / 2.0
    expected = a + math.log(b * math.exp(gammaln(a))) - (1 + a) * digamma(a)
    out = invwishart.entropy(df, np.array([[psi]]))
    assert float(out) == pytest.approx(expected, rel=1e-10)


def test_invwishart_entropy__dim2_matches_derived_closed_form():
    df = 8.0
    scale = np.array([[2.0, 0.3], [0.3, 1.0]])
    out = invwishart.entropy(df, scale)
    assert float(out) == pytest.approx(_invwishart_entropy_derived(df, scale), rel=1e-10)


def test_invwishart_entropy__dim3_matches_derived_closed_form():
    df = 9.0
    scale = np.array([[1.5, 0.2, 0.0], [0.2, 1.0, 0.1], [0.0, 0.1, 0.8]])
    out = invwishart.entropy(df, scale)
    assert float(out) == pytest.approx(_invwishart_entropy_derived(df, scale), rel=1e-10)


def test_invwishart_entropy__scaling_scale_matrix_shifts_by_jacobian():
    # If X ~ IW(nu, Psi) then cX ~ IW(nu, c Psi). The Jacobian of X -> cX on symmetric
    # p x p matrices is c^{p(p+1)/2}, so H(cX) = H(X) + (p(p+1)/2) ln c, i.e.
    # H(c Psi) - H(Psi) = (p(p+1)/2) ln c.
    df = 8.0
    scale = np.array([[2.0, 0.3], [0.3, 1.0]])
    c = 2.5
    p = 2
    diff = float(invwishart.entropy(df, c * scale)) - float(invwishart.entropy(df, scale))
    assert diff == pytest.approx(p * (p + 1) / 2.0 * math.log(c), rel=1e-10)


# ---------------------------------------------------------------------------
# 8. scipy.stats.yulesimon.cdf
# ---------------------------------------------------------------------------
from scipy.stats import yulesimon


def _yulesimon_pmf(k, a):
    # Yule-Simon pmf from the docstring: f(k) = alpha * B(k, alpha + 1), k = 1, 2, ...
    # B(k, a+1) = Gamma(k) Gamma(a+1) / Gamma(k+a+1).
    return a * math.exp(math.lgamma(k) + math.lgamma(a + 1) - math.lgamma(k + a + 1))


def test_yulesimon_cdf__alpha_one_closed_form_k_over_k_plus_one():
    # alpha = 1: f(k) = 1/(k(k+1)), so F(k) = 1 - 1/(k+1) = k/(k+1).
    assert float(yulesimon.cdf(1, 1.0)) == pytest.approx(1 / 2, rel=1e-12)
    assert float(yulesimon.cdf(2, 1.0)) == pytest.approx(2 / 3, rel=1e-12)
    assert float(yulesimon.cdf(3, 1.0)) == pytest.approx(3 / 4, rel=1e-12)
    assert float(yulesimon.cdf(10, 1.0)) == pytest.approx(10 / 11, rel=1e-12)


def test_yulesimon_cdf__equals_partial_sum_of_pmf():
    # CDF is P(X <= x) = sum_{j <= x} f(j) (definition), checked with the docstring pmf.
    a = 2.0
    expected = sum(_yulesimon_pmf(j, a) for j in range(1, 6))
    assert float(yulesimon.cdf(5, a)) == pytest.approx(expected, rel=1e-10)


def test_yulesimon_cdf__closed_form_one_minus_x_beta():
    # Closed form CDF: F(x) = 1 - x B(x, alpha + 1) (Wikipedia, Yule-Simon).
    a, x = 0.7, 4
    expected = 1 - x * math.exp(math.lgamma(x) + math.lgamma(a + 1) - math.lgamma(x + a + 1))
    assert float(yulesimon.cdf(x, a)) == pytest.approx(expected, rel=1e-10)


def test_yulesimon_cdf__non_integer_argument_uses_floor():
    # X is integer-valued, so P(X <= 2.7) = P(X <= 2) (definition of CDF).
    # Expected F(2) from the closed form 1 - 2 B(2, a+1) with a = 1.5.
    a = 1.5
    f2 = 1 - 2 * math.exp(math.lgamma(2) + math.lgamma(a + 1) - math.lgamma(2 + a + 1))
    assert float(yulesimon.cdf(2.7, a)) == pytest.approx(f2, rel=1e-10)


def test_yulesimon_cdf__zero_below_support():
    # Support is {1, 2, ...}, so P(X <= 0) = 0.
    assert float(yulesimon.cdf(0, 2.0)) == pytest.approx(0.0, abs=1e-15)


def test_yulesimon_cdf__monotone_and_tends_to_one():
    # A CDF is nondecreasing and tends to 1.
    a = 2.0
    vals = [float(yulesimon.cdf(k, a)) for k in range(1, 30)]
    assert all(v2 >= v1 for v1, v2 in zip(vals, vals[1:]))
    assert float(yulesimon.cdf(1_000_000, a)) > 0.999999


# ---------------------------------------------------------------------------
# 9. sktime.performance_metrics.forecasting.MeanSquaredLogError
# ---------------------------------------------------------------------------
from sktime.performance_metrics.forecasting import MeanSquaredLogError


def test_mean_squared_log_error__docstring_example():
    # Docstring: y = (1,2,3), y_hat = (1,2,4). MSLE = mean((ln(1+y) - ln(1+y_hat))^2)
    #   = ((ln 4 - ln 5)^2) / 3 = 0.0166 (docstring rounds to 0.017).
    y = np.array([1.0, 2.0, 3.0])
    yh = np.array([1.0, 2.0, 4.0])
    expected = np.mean((np.log1p(y) - np.log1p(yh)) ** 2)
    out = float(MeanSquaredLogError()(y, yh))
    assert out == pytest.approx(expected, rel=1e-10)
    assert round(out, 3) == pytest.approx(0.017, abs=1e-12)


def test_mean_squared_log_error__square_root_option_gives_rmsle():
    # square_root=True returns sqrt(MSLE) (docstring: RMSLE = sqrt(MSLE)).
    y = np.array([1.0, 2.0, 3.0])
    yh = np.array([1.0, 2.0, 4.0])
    msle = float(MeanSquaredLogError()(y, yh))
    rmsle = float(MeanSquaredLogError(square_root=True)(y, yh))
    assert rmsle == pytest.approx(math.sqrt(msle), rel=1e-10)


def test_mean_squared_log_error__uses_log_one_plus_argument():
    # Definition uses ln(1 + y). With y = 0 and y_hat = e - 1: ln(1) - ln(e) = -1,
    # so the squared log error is 1 and MSLE = 1.
    out = float(MeanSquaredLogError()(np.array([0.0]), np.array([np.e - 1.0])))
    assert out == pytest.approx(1.0, rel=1e-10)


def test_mean_squared_log_error__perfect_forecast_is_zero():
    y = np.array([0.5, 2.0, 7.0])
    assert float(MeanSquaredLogError()(y, y.copy())) == pytest.approx(0.0, abs=1e-14)


def test_mean_squared_log_error__symmetric_in_arguments():
    # The squared difference is symmetric in (y, y_hat).
    y = np.array([1.0, 4.0, 9.0])
    yh = np.array([2.0, 3.0, 12.0])
    a = float(MeanSquaredLogError()(y, yh))
    b = float(MeanSquaredLogError()(yh, y))
    assert a == pytest.approx(b, rel=1e-12)


# ---------------------------------------------------------------------------
# 10. mne.time_frequency.psd_array_multitaper
# ---------------------------------------------------------------------------
from mne.time_frequency import psd_array_multitaper

_FS = 100.0
_N = 200
_NW = 3.0               # time-bandwidth product
_K = int(2 * _NW) - 1   # number of Slepian tapers, K = 2NW - 1 = 5
_BW = 2 * _NW * _FS / _N  # bandwidth in Hz; half-bandwidth W = bandwidth/2 gives NW = N W / fs


@pytest.fixture(scope="module")
def _mt_signal():
    rng = np.random.default_rng(7)
    return rng.normal(size=_N)


def test_psd_array_multitaper__frequency_grid_matches_dft_bins(_mt_signal):
    # Returned frequencies are k * fs / N for k = 0 .. N/2 (one-sided DFT grid).
    psd, freqs = psd_array_multitaper(_mt_signal, _FS, bandwidth=_BW, low_bias=False,
                                      remove_dc=False)
    expected_freqs = np.arange(_N // 2 + 1) * _FS / _N
    assert np.allclose(freqs, expected_freqs)
    assert psd.shape == (_N // 2 + 1,)


def test_psd_array_multitaper__scales_quadratically_with_signal(_mt_signal):
    # The estimate is a quadratic form in the data: psd(a x) = a^2 psd(x).
    a = 2.5
    psd, _ = psd_array_multitaper(_mt_signal, _FS, bandwidth=_BW, low_bias=False, remove_dc=False)
    psd_a, _ = psd_array_multitaper(a * _mt_signal, _FS, bandwidth=_BW, low_bias=False,
                                    remove_dc=False)
    assert np.allclose(psd_a, a**2 * psd, rtol=1e-10, atol=1e-14)


def test_psd_array_multitaper__full_normalization_divides_by_sfreq(_mt_signal):
    # Docstring: normalization 'full' normalises by the sampling rate as well as length.
    length_psd, _ = psd_array_multitaper(_mt_signal, _FS, bandwidth=_BW, low_bias=False,
                                         remove_dc=False, normalization="length")
    full_psd, _ = psd_array_multitaper(_mt_signal, _FS, bandwidth=_BW, low_bias=False,
                                       remove_dc=False, normalization="full")
    assert np.allclose(full_psd, length_psd / _FS, rtol=1e-10)


def test_psd_array_multitaper__remove_dc_gives_zero_for_constant_signal():
    # With remove_dc=True the mean is removed, so a constant signal has zero PSD.
    x = np.full(_N, 3.0)
    psd, _ = psd_array_multitaper(x, _FS, bandwidth=_BW, low_bias=False, remove_dc=True)
    assert np.allclose(psd, 0.0, atol=1e-10)


def test_psd_array_multitaper__fmin_fmax_keeps_only_band(_mt_signal):
    # Only frequencies with fmin <= f <= fmax are kept (docstring).
    psd, freqs = psd_array_multitaper(_mt_signal, _FS, fmin=10.0, fmax=20.0,
                                      bandwidth=_BW, low_bias=False, remove_dc=False)
    assert freqs.min() >= 10.0 and freqs.max() <= 20.0
    full_freqs = np.arange(_N // 2 + 1) * _FS / _N
    assert len(freqs) == np.sum((full_freqs >= 10.0) & (full_freqs <= 20.0))


def test_psd_array_multitaper__two_dimensional_input_matches_rows(_mt_signal):
    # Docstring: all leading dimensions are preserved; each row is an independent signal.
    x2 = np.vstack([_mt_signal, _mt_signal[::-1]])
    psd2, _ = psd_array_multitaper(x2, _FS, bandwidth=_BW, low_bias=False, remove_dc=False)
    psd_row0, _ = psd_array_multitaper(_mt_signal, _FS, bandwidth=_BW, low_bias=False,
                                       remove_dc=False)
    assert psd2.shape == (2, _N // 2 + 1)
    assert np.allclose(psd2[0], psd_row0)


def test_psd_array_multitaper__sinusoid_peaks_at_its_frequency():
    # A 10 Hz cosine with fs = 100 and N = 200 sits exactly on bin 20 (df = 0.5 Hz),
    # so the PSD maximum must be at 10 Hz.
    t = np.arange(_N) / _FS
    x = np.cos(2 * np.pi * 10.0 * t)
    psd, freqs = psd_array_multitaper(x, _FS, bandwidth=_BW, low_bias=False, remove_dc=False)
    assert freqs[np.argmax(psd)] == pytest.approx(10.0)


def test_psd_array_multitaper__taper_count_is_2NW_minus_1(_mt_signal):
    # Thomson (1982) and Percival & Walden (1993) use K = 2NW - 1 tapers; the last
    # taper has poor concentration. output='complex' returns shape (n_tapers, n_freqs).
    out = psd_array_multitaper(_mt_signal, _FS, bandwidth=_BW, low_bias=False,
                               remove_dc=False, output="complex")
    coefs = out[0]
    assert coefs.shape == (_K, _N // 2 + 1)


# ---------------------------------------------------------------------------
# 11. numpyro.distributions.util.cholesky_update
# ---------------------------------------------------------------------------
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from numpyro.distributions.util import cholesky_update  # noqa: E402

_A = np.array([[4.0, 2.0, 0.6], [2.0, 5.0, 1.5], [0.6, 1.5, 3.0]])
_L = np.linalg.cholesky(_A)
_X = np.array([0.3, -0.2, 0.5])


def test_cholesky_update__positive_update_gives_factor_of_A_plus_xxT():
    # Docstring: finds the Cholesky factor of L L^T + coef x x^T, coef = 1.
    # The Cholesky factor with positive diagonal is unique, so compare with
    # numpy's factor of A + x x^T.
    out = np.asarray(cholesky_update(jnp.asarray(_L), jnp.asarray(_X)))
    expected = np.linalg.cholesky(_A + np.outer(_X, _X))
    assert np.allclose(out, expected, rtol=1e-10, atol=1e-12)


def test_cholesky_update__reconstructs_updated_matrix():
    # Identity: L'L'^T = L L^T + coef x x^T.
    coef = 1.0
    out = np.asarray(cholesky_update(jnp.asarray(_L), jnp.asarray(_X), coef))
    assert np.allclose(out @ out.T, _A + coef * np.outer(_X, _X), rtol=1e-10, atol=1e-12)


def test_cholesky_update__negative_coefficient_is_downdate():
    # coef = -1 gives the factor of A - x x^T (valid here since A - x x^T stays positive definite).
    out = np.asarray(cholesky_update(jnp.asarray(_L), jnp.asarray(_X), -1.0))
    assert np.allclose(out @ out.T, _A - np.outer(_X, _X), rtol=1e-10, atol=1e-12)


def test_cholesky_update__zero_vector_returns_same_factor():
    # x = 0 leaves the matrix unchanged, so the factor is unchanged.
    out = np.asarray(cholesky_update(jnp.asarray(_L), jnp.zeros(3)))
    assert np.allclose(out, _L, rtol=1e-12, atol=1e-14)


def test_cholesky_update__output_is_lower_triangular_with_positive_diagonal():
    # A Cholesky factor is lower triangular with positive diagonal.
    out = np.asarray(cholesky_update(jnp.asarray(_L), jnp.asarray(_X)))
    assert np.allclose(np.triu(out, k=1), 0.0)
    assert np.all(np.diag(out) > 0)


def test_cholesky_update__batched_input_matches_unbatched():
    # Batch over a leading axis: each batch element must match the unbatched result.
    Lb = jnp.stack([jnp.asarray(_L), jnp.asarray(_L)])
    xb = jnp.stack([jnp.asarray(_X), jnp.asarray(-_X)])
    out = np.asarray(cholesky_update(Lb, xb))
    assert out.shape == (2, 3, 3)
    assert np.allclose(out[0], np.linalg.cholesky(_A + np.outer(_X, _X)), rtol=1e-10)
    assert np.allclose(out[1], np.linalg.cholesky(_A + np.outer(-_X, -_X)), rtol=1e-10)


# ---------------------------------------------------------------------------
# 12. riskfolio.owa_cvrg_scenarios
# ---------------------------------------------------------------------------
from riskfolio import owa_cvrg_scenarios


def _cvar_upper(values, probs, alpha):
    # CVaR of the upper tail with mass alpha (Rockafellar & Uryasev 2000):
    # mean of the largest alpha-fraction of the distribution, with fractional mass.
    order = np.argsort(-np.asarray(values, dtype=float))
    remaining = alpha
    total = 0.0
    for i in order:
        take = min(probs[i], remaining)
        total += take * values[i]
        remaining -= take
        if remaining <= 1e-15:
            break
    return total / alpha


def _cvar_range(values, probs, alpha, beta):
    # CVaR range (Cajas): upper-tail mean at level beta minus lower-tail mean at level alpha,
    #   rho = CVaR_beta(X) + CVaR_alpha(-X)  (lower tail enters with a minus sign).
    values = np.asarray(values, dtype=float)
    return _cvar_upper(values, probs, beta) + _cvar_upper(-values, probs, alpha)


_X_SORTED = np.array([-2.0, -1.0, 0.5, 3.0, 4.0])  # already ascending


def test_owa_cvrg_scenarios__uniform_weights_equal_range_by_hand():
    # Uniform probabilities, alpha = beta = 0.4, T = 5: alpha*T = 2 observations per tail.
    # rho = mean(top 2) - mean(bottom 2) = (3+4)/2 - (-2-1)/2 = 3.5 + 1.5 = 5.
    # OWA weights on ascending returns: [-0.5, -0.5, 0, 0.5, 0.5], and w . X = 5.
    w = np.asarray(owa_cvrg_scenarios(_X_SORTED, None, alpha=0.4)).ravel()
    assert np.allclose(w, [-0.5, -0.5, 0.0, 0.5, 0.5], atol=1e-12)
    assert float(w @ _X_SORTED) == pytest.approx(5.0, rel=1e-12)


def test_owa_cvrg_scenarios__weights_sum_to_zero_when_alpha_equals_beta():
    # Each CVaR weight vector sums to 1, so the range weights sum to 0 when alpha = beta;
    # this makes the range shift-invariant.
    w = np.asarray(owa_cvrg_scenarios(_X_SORTED, None, alpha=0.3)).ravel()
    assert float(np.sum(w)) == pytest.approx(0.0, abs=1e-12)


def test_owa_cvrg_scenarios__range_is_shift_invariant():
    # Adding a constant to every return leaves a range (dispersion) unchanged.
    w = np.asarray(owa_cvrg_scenarios(_X_SORTED, None, alpha=0.4)).ravel()
    assert float((w @ (_X_SORTED + 10.0))) == pytest.approx(float(w @ _X_SORTED), rel=1e-12)


def test_owa_cvrg_scenarios__non_uniform_probabilities_match_cvar_definition():
    # Probabilities 0.1, 0.2, 0.3, 0.25, 0.15 on the ascending returns; alpha = beta = 0.3.
    # rho = CVaR_0.3(X) (upper) + CVaR_0.3(-X) (lower), computed by the tail-mass definition.
    probs = np.array([0.1, 0.2, 0.3, 0.25, 0.15])
    expected = _cvar_range(_X_SORTED, probs, 0.3, 0.3)
    w = np.asarray(owa_cvrg_scenarios(_X_SORTED, probs, alpha=0.3)).ravel()
    assert float(w @ _X_SORTED) == pytest.approx(expected, rel=1e-10)


def test_owa_cvrg_scenarios__unequal_alpha_beta_match_definition():
    # alpha = 0.4 (lower tail), beta = 0.2 (upper tail), uniform probabilities:
    #   CVaR_0.2(X) = 4 (top 1 value); CVaR_0.4(-X) = (2+1)/2 = 1.5; rho = 5.5.
    w = np.asarray(owa_cvrg_scenarios(_X_SORTED, None, alpha=0.4, beta=0.2)).ravel()
    assert float(w @ _X_SORTED) == pytest.approx(5.5, rel=1e-12)


def test_owa_cvrg_scenarios__beta_none_duplicates_alpha():
    # Docstring: if beta is None it duplicates alpha.
    a = np.asarray(owa_cvrg_scenarios(_X_SORTED, None, alpha=0.3)).ravel()
    b = np.asarray(owa_cvrg_scenarios(_X_SORTED, None, alpha=0.3, beta=0.3)).ravel()
    assert np.allclose(a, b)


def test_owa_cvrg_scenarios__rejects_nan_returns():
    # Docstring: returns must not contain NaN or infinite values.
    with pytest.raises(ValueError):
        owa_cvrg_scenarios(np.array([1.0, np.nan, 3.0]), None, alpha=0.4)


# ---------------------------------------------------------------------------
# 13. xclim.compute.degree_days_below_approximation
# ---------------------------------------------------------------------------
from xclim.compute import degree_days_below_approximation

_THRESH = 10.0


def _dd_approx_formula(tmax, tmin, tas, thresh):
    # Piecewise formula from the docstring (Spinoni et al. 2018):
    #   thresh > tasmax                : thresh - tas
    #   tasmax >= thresh > tas         : (thresh - tasmin)/2 - (tasmax - thresh)/4
    #   tas >= thresh > tasmin         : (thresh - tasmin)/4
    #   tasmin > thresh                : 0
    if thresh > tmax:
        return thresh - tas
    if thresh > tas:
        return (thresh - tmin) / 2.0 - (tmax - thresh) / 4.0
    if thresh > tmin:
        return (thresh - tmin) / 4.0
    return 0.0


def _one_day(tmax, tas, tmin, thresh=_THRESH):
    # Three identical days (xclim needs >= 3 dates to infer frequency); return the first.
    time = pd.date_range("2001-01-01", periods=3, freq="D")
    mk = lambda v: xr.DataArray(  # noqa: E731
        np.full(3, v, dtype=float), dims="time", coords={"time": time},
        attrs={"units": "degC"},
    )
    out = degree_days_below_approximation(mk(tmax), mk(tmin), mk(tas), f"{thresh} degC", "D")
    return float(out.values[0])


def test_degree_days_below_approximation__all_below_threshold_is_thresh_minus_tas():
    # tasmax below threshold: degree days = thresh - tas = 10 - 5 = 5.
    assert _one_day(tmax=8.0, tas=5.0, tmin=2.0) == pytest.approx(5.0, rel=1e-12)


def test_degree_days_below_approximation__threshold_between_tas_and_tasmax():
    # tasmax = 14 >= 10 > tas = 8, tasmin = 3:
    #   (10-3)/2 - (14-10)/4 = 3.5 - 1 = 2.5.
    assert _one_day(tmax=14.0, tas=8.0, tmin=3.0) == pytest.approx(2.5, rel=1e-12)
    assert _one_day(tmax=14.0, tas=8.0, tmin=3.0) == pytest.approx(
        _dd_approx_formula(14.0, 3.0, 8.0, _THRESH), rel=1e-12
    )


def test_degree_days_below_approximation__threshold_between_tasmin_and_tas():
    # tas = 11 >= 10 > tasmin = 4: (10-4)/4 = 1.5.
    assert _one_day(tmax=12.0, tas=11.0, tmin=4.0) == pytest.approx(1.5, rel=1e-12)


def test_degree_days_below_approximation__tasmin_above_threshold_is_zero():
    # tasmin = 11 > 10: no degree days.
    assert _one_day(tmax=15.0, tas=12.0, tmin=11.0) == pytest.approx(0.0, abs=1e-12)


def test_degree_days_below_approximation__tasmax_equal_to_threshold_uses_second_case():
    # Docstring: second case is tasmax >= thresh > tas, so tasmax == thresh belongs to it.
    # tasmax = 10, tas = 4, tasmin = 0: (10-0)/2 - 0 = 5.
    # (The first case thresh - tas = 6 would apply only if thresh > tasmax strictly.)
    assert _one_day(tmax=10.0, tas=4.0, tmin=0.0) == pytest.approx(5.0, rel=1e-12)


def test_degree_days_below_approximation__tas_equal_to_threshold_uses_third_case():
    # Docstring: third case is tas >= thresh > tasmin, so tas == thresh belongs to it.
    # tasmax = 13, tas = 10, tasmin = 4: (10-4)/4 = 1.5.
    # (The second case would give 6/2 - 3/4 = 2.25.)
    assert _one_day(tmax=13.0, tas=10.0, tmin=4.0) == pytest.approx(1.5, rel=1e-12)


def test_degree_days_below_approximation__period_sum_over_three_days():
    # Daily values 5, 2.5, 1.5 from the three cases above, summed by freq 'YS'.
    time = pd.date_range("2001-01-01", periods=3, freq="D")
    tmax = np.array([8.0, 14.0, 12.0])
    tas = np.array([5.0, 8.0, 11.0])
    tmin = np.array([2.0, 3.0, 4.0])
    mk = lambda v: xr.DataArray(v, dims="time", coords={"time": time},  # noqa: E731
                                attrs={"units": "degC"})
    out = degree_days_below_approximation(mk(tmax), mk(tmin), mk(tas), f"{_THRESH} degC", "YS")
    assert float(out.values[0]) == pytest.approx(5.0 + 2.5 + 1.5, rel=1e-12)
