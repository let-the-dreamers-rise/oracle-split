"""Unit tests for 13 functions. Expected values come from documented formulas,
the papers their docstrings cite, or mathematical identities. No expected value
is taken from running the implementation under test."""

import math

import numpy as np
import pytest
from scipy.special import digamma, gammaln

import jax

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# weighted_interval_score
# Source: Bracher et al. (2021), PLoS Comput Biol, doi 10.1371/journal.pcbi.1008618
#   WIS = (1/(K+0.5)) * (w0*|y-m| + sum_k w_k * IS_{alpha_k}),  w0 = 0.5, w_k = 2/alpha_k
# Interval score (Gneiting & Raftery 2007, JASA, eq. 43), alpha = significance level:
#   IS_alpha = (u-l) + (2/alpha)*(l-y)*1{y<l} + (2/alpha)*(y-u)*1{y>u}
# ---------------------------------------------------------------------------

def _interval_score(lo, up, y, alpha):
    return (up - lo) + (2 / alpha) * max(lo - y, 0.0) + (2 / alpha) * max(y - up, 0.0)


def test_weighted_interval_score__single_interval_inside():
    # K=1, alpha=0.2, IS = 4, median term 0 -> (1/1.5)*(10*4) = 80/3
    wis = float(sr_wis(10.0, 10.0, [8.0], [12.0], [0.2]))
    assert wis == pytest.approx((10 * 4.0) / 1.5, rel=1e-12)


def test_weighted_interval_score__observation_above_interval():
    # y=15, u=12: IS = 4 + 10*3 = 34; median term 0.5*|15-10| = 2.5
    # WIS = (2.5 + 10*34) / 1.5
    wis = float(sr_wis(15.0, 10.0, [8.0], [12.0], [0.2]))
    assert wis == pytest.approx((2.5 + 340.0) / 1.5, rel=1e-12)


def test_weighted_interval_score__observation_below_interval():
    # Symmetric case: y=5, l=8: IS = 4 + 10*3 = 34; median term 2.5
    wis = float(sr_wis(5.0, 10.0, [8.0], [12.0], [0.2]))
    assert wis == pytest.approx((2.5 + 340.0) / 1.5, rel=1e-12)


def test_weighted_interval_score__two_intervals_default_weights():
    # alpha=[0.5, 0.2]: w=[4, 10]. y=m=10.
    # 50% PI (9,11): IS=2; 80% PI (8,12): IS=4. K=2 -> divide by 2.5
    wis = float(sr_wis(10.0, 10.0, [9.0, 8.0], [11.0, 12.0], [0.5, 0.2]))
    assert wis == pytest.approx((4 * 2 + 10 * 4) / 2.5, rel=1e-12)


def test_weighted_interval_score__custom_median_weight():
    # w_median=1.0, y=13, m=10, IS(8,12;0.2)=4+10*1=14, median term 1*3
    wis = float(sr_wis(13.0, 10.0, [8.0], [12.0], [0.2], w_median=1.0))
    assert wis == pytest.approx((3.0 + 140.0) / 1.5, rel=1e-12)


def test_weighted_interval_score__perfect_forecast_is_zero():
    # Degenerate interval at the observation and median equal to it: score 0
    wis = float(sr_wis(7.0, 7.0, [7.0], [7.0], [0.1]))
    assert wis == pytest.approx(0.0, abs=1e-12)


def test_weighted_interval_score__vectorised_over_observations():
    obs = np.array([10.0, 15.0, 5.0])
    lower = np.full((3, 1), 8.0)
    upper = np.full((3, 1), 12.0)
    wis = np.asarray(sr_wis(obs, 10.0, lower, upper, [0.2]))
    expected = np.array([80 / 3, (2.5 + 340) / 1.5, (2.5 + 340) / 1.5])
    assert np.allclose(wis, expected, rtol=1e-12)


def sr_wis(obs, median, lower, upper, alpha, **kw):
    import scoringrules as sr

    alpha = np.asarray(alpha, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return sr.weighted_interval_score(obs, median, lower, upper, alpha, **kw)


# ---------------------------------------------------------------------------
# error_spread_score
# Source: Christensen, Moroz & Smith (2015), QJRMS, doi 10.1002/qj.2375 (cited by docstring).
# The docstring gives no closed form. Tests below use only properties that follow from
# the score's purpose (zero when ensemble spread matches squared error for a symmetric
# ensemble, where the skewness term vanishes) and from dimensional/shift invariance.
# ---------------------------------------------------------------------------

def _es(obs, fct, **kw):
    import scoringrules as sr

    return np.asarray(sr.error_spread_score(obs, fct, **kw))


def test_error_spread_score__zero_when_spread_matches_error_symmetric():
    # Symmetric ensemble [-2,0,2]: mean 0, s^2 = 8/2 = 4, skewness 0.
    # obs = 2 gives e = m - obs = -2, e^2 = 4 = s^2 -> score 0.
    assert float(_es(2.0, [-2.0, 0.0, 2.0])) == pytest.approx(0.0, abs=1e-12)


def test_error_spread_score__non_negative():
    rng = np.random.default_rng(0)
    fct = rng.normal(size=(20, 5))
    obs = rng.normal(size=20)
    assert np.all(_es(obs, fct) >= 0.0)


def test_error_spread_score__positive_when_spread_mismatches_error():
    # Ensemble [-2,0,2] has s^2 = 4; obs = 0 gives e = 0 -> (4 - 0)^2 = 16 (skewness 0)
    assert float(_es(0.0, [-2.0, 0.0, 2.0])) == pytest.approx(16.0, rel=1e-12)


def test_error_spread_score__homogeneous_degree_four():
    # Variances and squared errors scale as lambda^2, so the squared score scales as lambda^4
    obs, fct = 0.0, np.array([-2.0, 0.0, 2.0])
    base = float(_es(obs, fct))
    scaled = float(_es(3 * obs, 3 * fct))
    assert scaled == pytest.approx(81 * base, rel=1e-10)


def test_error_spread_score__shift_invariant():
    # Error and spread are unchanged when obs and ensemble are shifted by the same constant
    obs, fct = 1.0, np.array([-2.0, 0.0, 2.0])
    assert float(_es(obs + 7.5, fct + 7.5)) == pytest.approx(float(_es(obs, fct)), rel=1e-10)


def test_error_spread_score__ensemble_axis_argument():
    rng = np.random.default_rng(1)
    fct = rng.normal(size=(4, 6))  # 4 cases, 6 members on last axis
    obs = rng.normal(size=4)
    a = _es(obs, fct, m_axis=-1)
    b = _es(obs, fct.T, m_axis=0)
    assert np.allclose(a, b, rtol=1e-12)


# ---------------------------------------------------------------------------
# crps_hypergeometric
# Source: docstring formula (Jordan, Krueger & Lerch 2019, JSS, doi 10.18637/jss.v090.i12):
#   CRPS = 2 * sum_x f(x) * (1{y<x} - F(x) + f(x)/2) * (x - y),
#   f(x) = C(m,x) C(n,k-x) / C(m+n,k)  (m successes, n failures, k draws)
# Documented example: crps_hypergeometric(5, 7, 13, 12) = 0.44697415547610597
# Energy identity CRPS = E|X-y| - 0.5 E|X-X'| (Gneiting & Raftery 2007, eq. 21).
# ---------------------------------------------------------------------------

def _hyp_pmf(m, n, k):
    total = math.comb(m + n, k)
    return {x: math.comb(m, x) * math.comb(n, k - x) / total
            for x in range(0, min(m, k) + 1) if 0 <= k - x <= n}


def _crps_doc_formula(y, m, n, k):
    pmf = _hyp_pmf(m, n, k)
    cdf = {}
    acc = 0.0
    for x in range(0, n + 1):
        acc += pmf.get(x, 0.0)
        cdf[x] = acc
    total = 0.0
    for x in range(0, n + 1):
        f = pmf.get(x, 0.0)
        F = cdf[x]
        total += f * ((1.0 if y < x else 0.0) - F + f / 2.0) * (x - y)
    return 2.0 * total


def _crps_energy(y, m, n, k):
    pmf = _hyp_pmf(m, n, k)
    e_abs_xy = sum(p * abs(x - y) for x, p in pmf.items())
    e_abs_xx = sum(p * q * abs(x - z) for x, p in pmf.items() for z, q in pmf.items())
    return e_abs_xy - 0.5 * e_abs_xx


def _crps(y, m, n, k):
    import scoringrules as sr

    return float(sr.crps_hypergeometric(y, m, n, k))


def test_crps_hypergeometric__documented_example():
    assert _crps(5, 7, 13, 12) == pytest.approx(0.44697415547610597, rel=1e-9)


def test_crps_hypergeometric__matches_formula_m7_n13_k12():
    assert _crps(5, 7, 13, 12) == pytest.approx(_crps_doc_formula(5, 7, 13, 12), rel=1e-9)


def test_crps_hypergeometric__matches_energy_identity_m3_n2_k2():
    for y in (0, 1, 2, 3):
        assert _crps(y, 3, 2, 2) == pytest.approx(_crps_energy(y, 3, 2, 2), rel=1e-9)


def test_crps_hypergeometric__degenerate_all_draws_fixed():
    # m=4, n=4, k=8: every draw is a success, so X=4 almost surely. CRPS = |y-4|
    assert _crps(7, 4, 4, 8) == pytest.approx(3.0, rel=1e-12)
    assert _crps(1, 4, 4, 8) == pytest.approx(3.0, rel=1e-12)


def test_crps_hypergeometric__degenerate_no_failures():
    # m=5, n=0, k=3: X=3 almost surely. CRPS(y=1) = |1-3| = 2
    assert _crps(1, 5, 0, 3) == pytest.approx(2.0, rel=1e-12)


def test_crps_hypergeometric__non_negative_and_zero_at_point_mass():
    # With m=0 every draw is a failure: X=0 almost surely, so CRPS(y=0)=0
    assert _crps(0, 0, 6, 4) == pytest.approx(0.0, abs=1e-12)
    assert _crps(2, 3, 4, 5) >= 0.0


# ---------------------------------------------------------------------------
# chao1_ci
# Source: EstimateS manual (cited by skbio docstring), Chao (1984, 1987).
#   Chao1 uncorrected: S_obs + F1^2/(2 F2)
#   Chao1 bias-corrected: S_obs + F1(F1-1)/(2(F2+1))
#   Classic variance: var = F2[0.5(F1/F2)^2 + (F1/F2)^3 + 0.25(F1/F2)^4]
#   Log-normal CI (Chao 1987): T = chao - S_obs, K = exp(z*sqrt(ln(1+var/T^2))),
#     CI = (S_obs + T/K, S_obs + T*K)
# ---------------------------------------------------------------------------

def _chao_ci(counts, **kw):
    from skbio.diversity.alpha import chao1_ci

    return chao1_ci(np.asarray(counts), **kw)


def test_chao1_ci__uncorrected_interval_is_log_symmetric_about_point_estimate():
    # Chao (1987) log-normal interval: (lo - S)*(hi - S) = T^2 with T = chao1 - S,
    # since the bounds are S + T/K and S + T*K. Uncorrected chao1 = 7 + 9/4 = 9.25, T = 2.25.
    counts = [1, 1, 1, 2, 2, 3, 5]  # S_obs=7, F1=3, F2=2
    S, F1, F2 = 7, 3, 2
    T = (S + F1 ** 2 / (2 * F2)) - S
    lo, hi = _chao_ci(counts, bias_corrected=False)
    assert lo > S and hi > lo
    assert (lo - S) * (hi - S) == pytest.approx(T ** 2, rel=1e-9)


def test_chao1_ci__bias_corrected_interval_is_log_symmetric_about_point_estimate():
    # Bias-corrected chao1 = 7 + 3*2/(2*3) = 8, so T = 1 and (lo-S)*(hi-S) = 1
    counts = [1, 1, 1, 2, 2, 3, 5]
    S, F1, F2 = 7, 3, 2
    T = (S + F1 * (F1 - 1) / (2 * (F2 + 1))) - S
    lo, hi = _chao_ci(counts, bias_corrected=True)
    assert (lo - S) * (hi - S) == pytest.approx(T ** 2, rel=1e-9)


def test_chao1_ci__bias_corrected_contains_bias_corrected_estimate():
    counts = [1, 1, 1, 2, 2, 3, 5]
    S, F1, F2 = 7, 3, 2
    chao_bc = S + F1 * (F1 - 1) / (2 * (F2 + 1))  # = 8
    lo, hi = _chao_ci(counts, bias_corrected=True)
    assert lo <= chao_bc <= hi
    assert lo >= S


def test_chao1_ci__no_singletons_interval_is_ordered_and_above_observed():
    # F1=0: the point estimate is S_obs = 4 (both flags). Only ordering and the lower bound
    # at S_obs are asserted; the no-singleton variance (EstimateS eq. 14) is not verified here.
    lo, hi = _chao_ci([2, 2, 3, 5], bias_corrected=True)
    assert lo == pytest.approx(4.0, abs=1e-12)
    assert hi >= lo


def test_chao1_ci__singletons_no_doubletons_point_estimate_inside():
    # F1=3, F2=0: chao1 = S_obs + F1(F1-1)/2 = 4 + 3 = 7 for both flags
    for flag in (True, False):
        lo, hi = _chao_ci([1, 1, 1, 4], bias_corrected=flag)
        assert lo <= 7.0 <= hi
        assert lo >= 4.0


def test_chao1_ci__zscore_zero_collapses_to_point_estimate():
    counts = [1, 1, 1, 2, 2, 3, 5]
    chao = 7 + 9 / 4
    lo, hi = _chao_ci(counts, bias_corrected=False, zscore=0.0)
    assert lo == pytest.approx(chao, rel=1e-12)
    assert hi == pytest.approx(chao, rel=1e-12)


# ---------------------------------------------------------------------------
# mixing_power
# Source: docstring formula (Poling, Prausnitz & O'Connell, The Properties of Gases and
# Liquids, 5th ed.): prop_mix^r = sum_i z_i * prop_i^r, so prop_mix = (sum z_i p_i^r)^(1/r).
# Documented example: mixing_power([0.258, 0.742], [0.1692, 0.1528], -2) = 0.15657104706719646
# ---------------------------------------------------------------------------

def _mix_formula(fracs, props, r):
    return float(sum(z * p ** r for z, p in zip(fracs, props)) ** (1.0 / r))


def _mix(fracs, props, r):
    from chemicals.utils import mixing_power

    return float(mixing_power(fracs, props, r))


FRACS = [0.3, 0.7]
PROPS = [2.0, 5.0]


def test_mixing_power__r_minus_one_is_harmonic_mixing():
    # r=-1: prop = 1 / sum(z_i / p_i) = 1 / (0.15 + 0.14) = 1/0.29
    assert _mix(FRACS, PROPS, -1) == pytest.approx(1 / 0.29, rel=1e-12)
    assert _mix(FRACS, PROPS, -1) == pytest.approx(_mix_formula(FRACS, PROPS, -1), rel=1e-12)


def test_mixing_power__r_one_is_linear_mixing():
    # r=1: prop = sum z_i p_i = 0.6 + 3.5 = 4.1
    assert _mix(FRACS, PROPS, 1) == pytest.approx(4.1, rel=1e-12)


def test_mixing_power__r_one_point_five_matches_formula():
    assert _mix(FRACS, PROPS, 1.5) == pytest.approx(_mix_formula(FRACS, PROPS, 1.5), rel=1e-12)


def test_mixing_power__r_two_matches_formula():
    # r=2: sqrt(0.3*4 + 0.7*25) = sqrt(18.7)
    assert _mix(FRACS, PROPS, 2) == pytest.approx(math.sqrt(18.7), rel=1e-12)


def test_mixing_power__r_three_matches_formula():
    assert _mix(FRACS, PROPS, 3) == pytest.approx((0.3 * 8 + 0.7 * 125) ** (1 / 3), rel=1e-12)


def test_mixing_power__documented_example():
    assert _mix([0.258, 0.742], [0.1692, 0.1528], -2) == pytest.approx(0.15657104706719646, rel=1e-9)


def test_mixing_power__equal_properties_return_that_property():
    for r in (-1, 1, 1.5, 2, 3):
        assert _mix([0.4, 0.6], [3.7, 3.7], r) == pytest.approx(3.7, rel=1e-12)


# ---------------------------------------------------------------------------
# osrt (Hayter 1990, JASA 85, 778-785, cited in docstring)
# Checked by properties: p-value behaviour under ordered and reversed means, dof = N - k
# (pooled within-group dof of the studentised range), location and scale invariance.
# ---------------------------------------------------------------------------

def _osrt(groups):
    import scikit_posthocs as sp

    return sp.test_osrt(groups)


INCREASING = [[1.0, 2.0, 3.0], [10.0, 11.0, 12.0], [20.0, 21.0, 22.0]]
DECREASING = [[20.0, 21.0, 22.0], [10.0, 11.0, 12.0], [1.0, 2.0, 3.0]]


def test_osrt__increasing_means_give_small_p_value():
    p, stat, dof = _osrt(INCREASING)
    assert 0.0 <= p < 0.01


def test_osrt__decreasing_means_give_large_p_value():
    p, stat, dof = _osrt(DECREASING)
    assert p > 0.5


def test_osrt__degrees_of_freedom_are_n_minus_k():
    # N = 9 observations, k = 3 groups -> dof = 6 (Hayter 1990, pooled variance)
    _, _, dof = _osrt(INCREASING)
    assert int(dof) == 6


def test_osrt__location_invariant():
    p1, s1, _ = _osrt(INCREASING)
    shifted = [[x + 100.0 for x in g] for g in INCREASING]
    p2, s2, _ = _osrt(shifted)
    assert s2 == pytest.approx(s1, rel=1e-9)
    assert p2 == pytest.approx(p1, rel=1e-9, abs=1e-12)


def test_osrt__scale_invariant():
    p1, s1, _ = _osrt(INCREASING)
    scaled = [[x * 1000.0 for x in g] for g in INCREASING]
    p2, s2, _ = _osrt(scaled)
    assert s2 == pytest.approx(s1, rel=1e-9)
    assert p2 == pytest.approx(p1, rel=1e-9, abs=1e-12)


def test_osrt__statistic_sign_flips_when_order_reversed():
    # The studentised contrast for an ordered alternative is positive when means rise
    _, s_inc, _ = _osrt(INCREASING)
    _, s_dec, _ = _osrt(DECREASING)
    assert s_inc > 0 > s_dec


# ---------------------------------------------------------------------------
# invwishart_entropy
# Source: closed form of differential entropy of the inverse Wishart W^-1(Psi, nu),
# derived from its density f(X) = |Psi|^{nu/2} |X|^{-(nu+p+1)/2} exp(-tr(Psi X^-1)/2) /
# (2^{nu p/2} Gamma_p(nu/2)) (Wikipedia, Inverse-Wishart) with E log|Y| for Y ~ W(Psi^-1, nu):
#   H = ((p+1)/2) log|Psi| - p(p+1)/2 log 2 - ((nu+p+1)/2) sum_{i=1}^p psi((nu-i+1)/2)
#       + nu p / 2 + log Gamma_p(nu/2)
# with log Gamma_p(a) = p(p-1)/4 log(pi) + sum_{j=1}^p log Gamma(a - (j-1)/2).
# ---------------------------------------------------------------------------

def _log_mgamma(p, a):
    return p * (p - 1) / 4 * math.log(math.pi) + sum(gammaln(a - (j - 1) / 2) for j in range(1, p + 1))


def _invwishart_entropy_formula(nu, psi):
    psi = np.asarray(psi, dtype=float)
    p = psi.shape[0]
    _, logdet = np.linalg.slogdet(psi)
    sum_psi = sum(digamma((nu - i + 1) / 2) for i in range(1, p + 1))
    return ((p + 1) / 2 * logdet - p * (p + 1) / 2 * math.log(2)
            - (nu + p + 1) / 2 * sum_psi + nu * p / 2 + _log_mgamma(p, nu / 2))


def _invwishart_entropy(nu, psi):
    from scipy.stats import invwishart

    return float(invwishart.entropy(nu, psi))


def test_invwishart_entropy__dimension_one_matches_formula():
    # p=1, nu=5, psi=2
    assert _invwishart_entropy(5, np.array([[2.0]])) == pytest.approx(
        _invwishart_entropy_formula(5, [[2.0]]), rel=1e-10)


def test_invwishart_entropy__dimension_one_matches_inverse_gamma_entropy():
    # p=1: inverse Wishart is inverse gamma(alpha=nu/2, beta=psi/2).
    # Inverse gamma entropy: alpha + ln(beta Gamma(alpha)) - (1+alpha) psi(alpha)
    nu, psi = 5.0, 2.0
    a, b = nu / 2, psi / 2
    h_ig = a + math.log(b * math.exp(gammaln(a))) - (1 + a) * digamma(a)
    assert _invwishart_entropy(nu, np.array([[psi]])) == pytest.approx(h_ig, rel=1e-10)


def test_invwishart_entropy__dimension_two_matches_formula():
    psi = np.array([[2.0, 0.3], [0.3, 1.0]])
    assert _invwishart_entropy(6, psi) == pytest.approx(
        _invwishart_entropy_formula(6, psi), rel=1e-10)


def test_invwishart_entropy__dimension_three_matches_formula():
    psi = np.array([[2.0, 0.5, 0.1], [0.5, 1.5, 0.2], [0.1, 0.2, 1.0]])
    assert _invwishart_entropy(8, psi) == pytest.approx(
        _invwishart_entropy_formula(8, psi), rel=1e-10)


def test_invwishart_entropy__scaling_scale_matrix_shifts_by_p_p_plus_one_over_two_log_c():
    # X -> cX maps W^-1(Psi,nu) to W^-1(c Psi, nu) with the same dof, and
    # H changes by (p+1)/2 * log|c Psi| - (p+1)/2 log|Psi| = p(p+1)/2 log c
    psi = np.array([[2.0, 0.3], [0.3, 1.0]])
    c = 3.0
    diff = _invwishart_entropy(6, c * psi) - _invwishart_entropy(6, psi)
    assert diff == pytest.approx(2 * 3 / 2 * math.log(c), rel=1e-10)


# ---------------------------------------------------------------------------
# yulesimon_cdf
# Source: scipy docstring pmf f(k) = alpha * B(k, alpha+1), k = 1,2,3,...  (Devroye 1986).
# Discrete support, so F(x) = P(X <= x) = F(floor(x)) and F(x) = 0 for x < 1.
# Closed forms: F(k) = 1 - k B(k, alpha+1). For alpha=1: F(k)=k/(k+1);
# for alpha=2: F(k) = 1 - 2/((k+1)(k+2)).
# ---------------------------------------------------------------------------

def _ys_cdf_sum(k, alpha):
    # exact finite sum of the documented pmf
    total = 0.0
    for j in range(1, int(math.floor(k)) + 1):
        total += alpha * math.exp(gammaln(j) + gammaln(alpha + 1) - gammaln(j + alpha + 1))
    return total


def _ys_cdf(x, alpha):
    from scipy.stats import yulesimon

    return float(yulesimon.cdf(x, alpha))


def test_yulesimon_cdf__alpha_one_closed_form_integer_points():
    for k in (1, 2, 3, 7):
        assert _ys_cdf(k, 1.0) == pytest.approx(k / (k + 1), rel=1e-10)


def test_yulesimon_cdf__alpha_two_closed_form_integer_points():
    for k in (1, 2, 5):
        assert _ys_cdf(k, 2.0) == pytest.approx(1 - 2 / ((k + 1) * (k + 2)), rel=1e-10)


def test_yulesimon_cdf__matches_summed_pmf_integer_points():
    for alpha in (0.5, 1.7, 3.0):
        for k in (1, 4, 6):
            assert _ys_cdf(k, alpha) == pytest.approx(_ys_cdf_sum(k, alpha), rel=1e-9)


def test_yulesimon_cdf__non_integer_x_uses_floor():
    # Support is integers, so P(X <= 2.7) = P(X <= 2)
    assert _ys_cdf(2.7, 2.0) == pytest.approx(_ys_cdf(2, 2.0), rel=1e-12)
    assert _ys_cdf(2.7, 2.0) == pytest.approx(1 - 2 / (3 * 4), rel=1e-10)


def test_yulesimon_cdf__below_support_is_zero():
    # P(X <= 0.5) = 0 since X >= 1
    assert _ys_cdf(0.5, 2.0) == pytest.approx(0.0, abs=1e-12)


def test_yulesimon_cdf__monotone_and_bounded():
    xs = np.array([1, 2, 3, 4, 10, 100])
    vals = np.array([_ys_cdf(x, 1.5) for x in xs])
    assert np.all(np.diff(vals) > 0)
    assert np.all((vals > 0) & (vals < 1))


# ---------------------------------------------------------------------------
# mean_squared_log_error (sktime)
# Formula from docstring: MSLE = (1/n) sum (log(1+y) - log(1+yhat))^2; RMSLE = sqrt(MSLE).
# Documented example: y=[1,2,3], yhat=[1,2,4] -> 0.017 (to 3 dp).
# ---------------------------------------------------------------------------

def _msle_formula(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean((np.log1p(y) - np.log1p(yhat)) ** 2))


def _msle(y, yhat, square_root):
    from sktime.performance_metrics.forecasting import MeanSquaredLogError

    metric = MeanSquaredLogError(square_root=square_root)
    return float(metric(np.asarray(y, float), np.asarray(yhat, float)))


def test_mean_squared_log_error__documented_example_msle():
    assert round(_msle([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], False), 3) == 0.017


def test_mean_squared_log_error__msle_matches_formula():
    y, yhat = [3.0, 5.0, 2.5, 7.0], [2.5, 5.0, 4.0, 8.0]
    assert _msle(y, yhat, False) == pytest.approx(_msle_formula(y, yhat), rel=1e-10)


def test_mean_squared_log_error__root_is_square_root_of_msle():
    y, yhat = [3.0, 5.0, 2.5, 7.0], [2.5, 5.0, 4.0, 8.0]
    assert _msle(y, yhat, True) == pytest.approx(math.sqrt(_msle_formula(y, yhat)), rel=1e-10)


def test_mean_squared_log_error__perfect_prediction_is_zero_both_modes():
    y = [1.0, 4.0, 9.0]
    assert _msle(y, y, False) == pytest.approx(0.0, abs=1e-12)
    assert _msle(y, y, True) == pytest.approx(0.0, abs=1e-12)


def test_mean_squared_log_error__single_point_closed_form():
    # y=0, yhat=e-1 -> log(1)-log(e) = -1, squared = 1 -> MSLE=1, RMSLE=1
    e_minus_1 = math.e - 1
    assert _msle([0.0], [e_minus_1], False) == pytest.approx(1.0, rel=1e-10)
    assert _msle([0.0], [e_minus_1], True) == pytest.approx(1.0, rel=1e-10)


# ---------------------------------------------------------------------------
# psd_array_multitaper (MNE)
# Documented: DPSS tapers (Slepian 1978); normalization 'full' = 'length' divided by sfreq;
# output='complex' returns (coefficients per taper, freqs, weights).
# Peak at a tone frequency on the FFT grid is a Fourier identity.
# Taper count with time-half-bandwidth NW = bandwidth * n / (2 sfreq): 2NW - 1 (Slepian 1978).
# ---------------------------------------------------------------------------

SFREQ = 200.0
N = 400  # 2 s, frequency resolution 0.5 Hz


def _tone(f0=25.0):
    t = np.arange(N) / SFREQ
    return np.sin(2 * np.pi * f0 * t)


def _psd(x, **kw):
    from mne.time_frequency import psd_array_multitaper

    return psd_array_multitaper(x, SFREQ, **kw)


def test_psd_array_multitaper__power_peak_at_tone_frequency():
    psd, freqs = _psd(_tone(25.0), output="power", low_bias=False)
    assert freqs[np.argmax(psd)] == pytest.approx(25.0, abs=1e-12)


def test_psd_array_multitaper__power_output_is_non_negative():
    psd, _ = _psd(_tone(25.0), output="power")
    assert np.all(psd >= 0)


def test_psd_array_multitaper__full_normalization_is_length_divided_by_sfreq():
    x = _tone(25.0)
    p_len, f1 = _psd(x, output="power", normalization="length")
    p_full, f2 = _psd(x, output="power", normalization="full")
    assert np.allclose(f1, f2)
    assert np.allclose(p_full, p_len / SFREQ, rtol=1e-10)


def test_psd_array_multitaper__frequency_grid_and_band_limits():
    psd, freqs = _psd(_tone(25.0), output="power", fmin=10.0, fmax=50.0)
    assert freqs.min() >= 10.0 and freqs.max() <= 50.0
    assert np.allclose(np.diff(freqs), 0.5)


def test_psd_array_multitaper__complex_output_shape_and_weights():
    # time-half-bandwidth product NW = bandwidth * n / (2 sfreq) = 4 * 400 / 400 = 4.
    # Percival & Walden (1993): at most 2NW - 1 = 7 tapers are well concentrated, and
    # low_bias=True keeps only tapers with >90% concentration (docstring).
    coef, freqs, weights = _psd(_tone(25.0), output="complex", bandwidth=4.0, low_bias=True)
    n_tapers = coef.shape[-2]
    assert 1 <= n_tapers <= 2 * 4 - 1
    assert coef.shape[-1] == freqs.shape[0]
    assert np.iscomplexobj(coef)
    assert np.asarray(weights).size == n_tapers


# ---------------------------------------------------------------------------
# cholesky_update (numpyro)
# Identity: if L is lower-triangular with positive diagonal, the result R satisfies
# R R^T = L L^T + coef * x x^T, and R is the unique such Cholesky factor (lower, positive
# diagonal). Reference factor by np.linalg.cholesky of the matrix from the stated formula.
# ---------------------------------------------------------------------------

def _chol_check(L, x, coef):
    from numpyro.distributions.util import cholesky_update

    L = np.asarray(L, float)
    x = np.asarray(x, float)
    R = np.asarray(cholesky_update(L, x, coef))
    A = L @ L.T + coef * np.outer(x, x)
    assert np.allclose(R @ R.T, A, rtol=1e-10, atol=1e-12)
    assert np.allclose(R, np.tril(R))
    assert np.all(np.diag(R) > 0)
    assert np.allclose(R, np.linalg.cholesky(A), rtol=1e-10, atol=1e-12)


L2 = np.array([[2.0, 0.0], [0.5, 1.5]])
X2 = np.array([1.0, -0.5])
L3 = np.array([[2.0, 0.0, 0.0], [0.4, 1.8, 0.0], [0.3, -0.2, 1.1]])
X3 = np.array([0.7, 0.9, -0.4])


@pytest.mark.parametrize("coef", [0.0, 0.5, 1.0, 2.5])
def test_cholesky_update__2x2_matches_factor_of_updated_matrix(coef):
    _chol_check(L2, X2, coef)


@pytest.mark.parametrize("coef", [0.0, 0.5, 1.0, 2.5])
def test_cholesky_update__3x3_matches_factor_of_updated_matrix(coef):
    _chol_check(L3, X3, coef)


def test_cholesky_update__zero_coef_returns_original_factor():
    from numpyro.distributions.util import cholesky_update

    R = np.asarray(cholesky_update(L3, X3, 0.0))
    assert np.allclose(R, L3, rtol=1e-10, atol=1e-12)


def test_cholesky_update__2x2_hand_computed_coef_one():
    # A = L L^T + x x^T with L2, X2:
    # L L^T = [[4, 1],[1, 0.25+2.25]] = [[4,1],[1,2.5]]; x x^T = [[1,-0.5],[-0.5,0.25]]
    # A = [[5, 0.5],[0.5, 2.75]]; R[0,0]=sqrt(5), R[1,0]=0.5/sqrt(5)
    from numpyro.distributions.util import cholesky_update

    R = np.asarray(cholesky_update(L2, X2, 1.0))
    r00 = math.sqrt(5.0)
    r10 = 0.5 / r00
    r11 = math.sqrt(2.75 - r10 ** 2)
    assert R[0, 0] == pytest.approx(r00, rel=1e-10)
    assert R[1, 0] == pytest.approx(r10, rel=1e-10)
    assert R[1, 1] == pytest.approx(r11, rel=1e-10)


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios (riskfolio)
# Source: CVaR range (Cajas, cited in docstring): CVaR range = CVaR_beta(gains) + CVaR_alpha(losses),
# discrete CVaR as an OWA over ordered scenarios (Acerbi & Tasche 2002):
#   loss-side weight_i  = -(1/alpha) * overlap([c_{i-1}, c_i], [0, alpha])
#   gain-side weight_i  = +(1/beta)  * overlap([c_{i-1}, c_i], [1-beta, 1])
# where c_i is the cumulative probability of the i-th smallest return. Inputs are given in
# ascending order so the weight vector and return vector align without ambiguity.
# ---------------------------------------------------------------------------

def _owa(X, probs, alpha, beta=None):
    import riskfolio as rp

    return np.asarray(rp.owa_cvrg_scenarios(np.asarray(X, float), np.asarray(probs, float),
                                            alpha=alpha, beta=beta)).ravel()


def test_owa_cvrg_scenarios__equal_probs_range_matches_cvar_identity():
    # T=10, X=1..10, alpha=beta=0.2: CVaR_loss = -mean(1,2) = -1.5 ; CVaR_gain = mean(9,10) = 9.5
    # range = 9.5 + (-1.5) = 8
    X = np.arange(1.0, 11.0)
    w = _owa(X, np.full(10, 0.1), 0.2)
    assert np.dot(w, X) == pytest.approx(8.0, rel=1e-9)


def test_owa_cvrg_scenarios__equal_probs_weights_are_top_and_bottom_tail_means():
    X = np.arange(1.0, 11.0)
    w = _owa(X, np.full(10, 0.1), 0.2)
    expected = np.zeros(10)
    expected[:2] = -0.5
    expected[-2:] = 0.5
    assert np.allclose(w, expected, atol=1e-9)


def test_owa_cvrg_scenarios__unequal_alpha_beta():
    # alpha=0.2 (losses: bottom 2 mean 1.5), beta=0.1 (gains: top 1 mean 10): range 10 - 1.5 = 8.5
    X = np.arange(1.0, 11.0)
    w = _owa(X, np.full(10, 0.1), 0.2, beta=0.1)
    assert np.dot(w, X) == pytest.approx(8.5, rel=1e-9)


def test_owa_cvrg_scenarios__unequal_probabilities_hand_computed():
    # X ascending, p=[0.1,0.4,0.2,0.2,0.1], alpha=beta=0.2
    # losses: 0.1*(-3) + 0.1*(-1) = -0.4 over mass 0.2 -> CVaR_loss = -(-2) = 2
    # gains:  0.1*5 + 0.1*2 = 0.7 over mass 0.2 -> CVaR_gain = 3.5
    # range = 3.5 + 2 = 5.5
    X = np.array([-3.0, -1.0, 0.0, 2.0, 5.0])
    p = np.array([0.1, 0.4, 0.2, 0.2, 0.1])
    w = _owa(X, p, 0.2)
    assert np.dot(w, X) == pytest.approx(5.5, rel=1e-9)


def test_owa_cvrg_scenarios__weights_sum_to_zero_when_alpha_equals_beta():
    # Loss and gain weights have opposite sign and equal total mass 1, so they cancel
    X = np.array([-3.0, -1.0, 0.0, 2.0, 5.0])
    p = np.array([0.1, 0.4, 0.2, 0.2, 0.1])
    assert np.sum(_owa(X, p, 0.2)) == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# degree_days_below_approximation (xclim)
# Source: docstring Notes (spinoni_2018, cited). For each day with tasmin, tas, tasmax:
#   thresh > tasmax                : thresh - tas
#   tasmax >= thresh > tas         : (thresh - tasmin)/2 - (tasmax - thresh)/4
#   tas >= thresh > tasmin         : (thresh - tasmin)/4
#   tasmin > thresh                : 0
# Values are summed over the resampling period; three identical days give 3x the daily value.
# Differences of temperatures are unit-independent, so Kelvin and Celsius inputs must agree.
# ---------------------------------------------------------------------------

def _daily_dd(thresh, tmin, tas, tmax):
    if thresh > tmax:
        return thresh - tas
    if tmax >= thresh > tas:
        return (thresh - tmin) / 2 - (tmax - thresh) / 4
    if tas >= thresh > tmin:
        return (thresh - tmin) / 4
    return 0.0


def _dd_series(tasmax, tasmin, tas, thresh, units):
    import pandas as pd
    import xarray as xr

    time = pd.date_range("2000-01-01", periods=3, freq="D")

    def da(v):
        return xr.DataArray(np.full(3, float(v)), dims="time", coords={"time": time},
                            attrs={"units": units})

    from xclim.compute import degree_days_below_approximation

    return degree_days_below_approximation(da(tasmax), da(tasmin), da(tas),
                                           f"{thresh} {units}", "YS")


def _as_delta_k(da):
    from xclim.core.units import convert_units_to

    return float(np.asarray(convert_units_to(da, "K d")).ravel()[0])


def test_degree_days_below_approximation__thresh_above_tasmax_case():
    # thresh 10 > tasmax 8: daily value = thresh - tas = 10 - 5 = 5; three days -> 15
    out = _dd_series(8.0, 2.0, 5.0, 10.0, "degC")
    assert _as_delta_k(out) == pytest.approx(3 * 5.0, rel=1e-9)


def test_degree_days_below_approximation__straddle_tasmax_case():
    # tasmax 12 >= 10 > tas 8: (10-6)/2 - (12-10)/4 = 1.5 per day -> 4.5
    out = _dd_series(12.0, 6.0, 8.0, 10.0, "degC")
    assert _as_delta_k(out) == pytest.approx(3 * (4 / 2 - 2 / 4), rel=1e-9)


def test_degree_days_below_approximation__straddle_tas_case():
    # tas 11 >= 10 > tasmin 7: (10-7)/4 = 0.75 per day -> 2.25
    out = _dd_series(14.0, 7.0, 11.0, 10.0, "degC")
    assert _as_delta_k(out) == pytest.approx(3 * 0.75, rel=1e-9)


def test_degree_days_below_approximation__tasmin_above_thresh_case():
    out = _dd_series(13.0, 11.0, 12.0, 10.0, "degC")
    assert _as_delta_k(out) == pytest.approx(0.0, abs=1e-9)


def test_degree_days_below_approximation__kelvin_inputs_match_celsius():
    # Same physical day expressed in Kelvin with a Kelvin threshold
    c = _dd_series(12.0, 6.0, 8.0, 10.0, "degC")
    k = _dd_series(12.0 + 273.15, 6.0 + 273.15, 8.0 + 273.15, 10.0 + 273.15, "K")
    assert _as_delta_k(k) == pytest.approx(_as_delta_k(c), rel=1e-9)


def test_degree_days_below_approximation__mixed_units_match_celsius_reference():
    # tasmax in degF, tasmin in K, tas in degC, threshold in degC.
    # Convert each to degC by hand, then apply the documented formula.
    import pandas as pd
    import xarray as xr
    from xclim.compute import degree_days_below_approximation

    tmax_c, tmin_c, tas_c, thresh_c = 12.0, 6.0, 8.0, 10.0
    tmax_f = tmax_c * 9 / 5 + 32
    tmin_k = tmin_c + 273.15
    time = pd.date_range("2000-01-01", periods=3, freq="D")

    def da(v, units):
        return xr.DataArray(np.full(3, float(v)), dims="time", coords={"time": time},
                            attrs={"units": units})

    out = degree_days_below_approximation(da(tmax_f, "degF"), da(tmin_k, "K"), da(tas_c, "degC"),
                                          "10 degC", "YS")
    expected = 3 * _daily_dd(thresh_c, tmin_c, tas_c, tmax_c)
    assert _as_delta_k(out) == pytest.approx(expected, rel=1e-9)
