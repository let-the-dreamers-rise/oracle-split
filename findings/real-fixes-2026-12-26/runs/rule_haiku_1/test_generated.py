"""Unit tests for 13 functions from third-party packages (venv at /tmp/rf/venv).

Rule followed throughout: every expected value comes from a documented formula,
a paper cited by the package documentation, or a mathematical identity. Helper
functions below implement those formulas independently; none of the expected
values is read from, or computed by, the implementation under test.
"""

import math

import jax

jax.config.update("jax_enable_x64", True)  # numpyro's cholesky_update defaults to float32

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import scipy.special as sps  # noqa: E402
import scipy.stats as ss  # noqa: E402
import xarray as xr  # noqa: E402

import scoringrules as sr  # noqa: E402
from skbio.diversity.alpha import chao1_ci  # noqa: E402
from chemicals.utils import mixing_power  # noqa: E402
import scikit_posthocs as sp_posthocs  # noqa: E402
from sktime.performance_metrics.forecasting import MeanSquaredLogError  # noqa: E402
from mne.time_frequency import psd_array_multitaper  # noqa: E402
from numpyro.distributions.util import cholesky_update  # noqa: E402
from riskfolio import owa_cvrg_scenarios  # noqa: E402
from xclim.compute import degree_days_below_approximation  # noqa: E402

REL = 1e-9
ABS = 1e-12


# ---------------------------------------------------------------------------
# weighted_interval_score
# ---------------------------------------------------------------------------

def _interval_score(y, lower, upper, alpha):
    """Interval score, Gneiting & Raftery (2007), JASA 102:359-378, eq. (43).

    alpha is the miscoverage level (1 - coverage), as in the 2/alpha factor.
    """
    score = upper - lower
    if y < lower:
        score += (2.0 / alpha) * (lower - y)
    if y > upper:
        score += (2.0 / alpha) * (y - upper)
    return score


def _wis(y, median, lowers, uppers, alphas, w_median, w_alpha):
    """WIS, documented formula in scoringrules (Bracher et al., 2021, PLoS Comput Biol).

    WIS = (w_0 * |y - m| + sum_k w_k * IS_k) / (K + 0.5)
    """
    K = len(alphas)
    total = w_median * abs(y - median)
    for lo, up, a, w in zip(lowers, uppers, alphas, w_alpha):
        total += w * _interval_score(y, lo, up, a)
    return total / (K + 0.5)


def test_weighted_interval_score__explicit_weights_match_bracher_formula():
    # Bracher et al. (2021) WIS definition; interval score from Gneiting & Raftery (2007).
    y, m = 3.0, 2.5
    lowers, uppers, alphas = [1.0, 2.0], [4.0, 3.0], [0.2, 0.5]
    w_median, w_alpha = 0.5, [0.3, 0.7]
    expected = _wis(y, m, lowers, uppers, alphas, w_median, w_alpha)
    got = sr.weighted_interval_score(
        y, m, np.array(lowers), np.array(uppers), np.array(alphas),
        w_median=w_median, w_alpha=np.array(w_alpha),
    )
    assert float(got) == pytest.approx(expected, rel=REL, abs=ABS)


def test_weighted_interval_score__median_penalty_is_absolute_error():
    # Doc formula: median term is w_0 * |y - m|. Here y=3, m=1, so |y-m| = 2.
    # One interval [0, 4] contains y, so IS = 4. WIS = (0.5*2 + 1.0*4) / 1.5.
    got = sr.weighted_interval_score(
        3.0, 1.0, np.array([0.0]), np.array([4.0]), np.array([0.2]),
        w_median=0.5, w_alpha=np.array([1.0]),
    )
    assert float(got) == pytest.approx((0.5 * 2.0 + 1.0 * 4.0) / 1.5, rel=REL)


def test_weighted_interval_score__default_weights_follow_documented_two_over_alpha():
    # Docstring: default w_median = 0.5 and default w_alpha = 2 / alpha.
    # (Bracher et al. 2021 use alpha / 2; the docstring conflicts with its own
    # cited paper. This test follows the docstring as written.)
    y, m = 3.0, 2.5
    lowers, uppers, alphas = [1.0, 2.0], [4.0, 3.0], [0.2, 0.5]
    w_alpha_doc = [2.0 / a for a in alphas]
    expected = _wis(y, m, lowers, uppers, alphas, 0.5, w_alpha_doc)
    got = sr.weighted_interval_score(
        y, m, np.array(lowers), np.array(uppers), np.array(alphas)
    )
    assert float(got) == pytest.approx(expected, rel=REL, abs=ABS)


def test_weighted_interval_score__median_equal_to_observation_has_no_median_penalty():
    # With m = y the median term w_0 * |y - m| is zero, so WIS reduces to the
    # weighted widths of intervals containing y: sum_k w_k * width_k / (K + 0.5).
    y = 3.0
    lowers, uppers, alphas = [2.0, 1.0], [4.0, 5.0], [0.2, 0.5]
    w_alpha = [0.4, 0.6]
    expected = (0.4 * 2.0 + 0.6 * 4.0) / 2.5
    got = sr.weighted_interval_score(
        y, y, np.array(lowers), np.array(uppers), np.array(alphas),
        w_median=0.5, w_alpha=np.array(w_alpha),
    )
    assert float(got) == pytest.approx(expected, rel=REL, abs=ABS)


def test_weighted_interval_score__translation_invariance():
    # Identity: WIS depends only on differences y - m, y - l, y - u, so adding a
    # constant c to every argument leaves it unchanged.
    c = 10.0
    lowers, uppers, alphas = np.array([1.0, 2.0]), np.array([4.0, 3.0]), np.array([0.2, 0.5])
    w_alpha = np.array([0.3, 0.7])
    base = sr.weighted_interval_score(3.0, 2.5, lowers, uppers, alphas,
                                      w_median=0.5, w_alpha=w_alpha)
    shifted = sr.weighted_interval_score(3.0 + c, 2.5 + c, lowers + c, uppers + c, alphas,
                                         w_median=0.5, w_alpha=w_alpha)
    assert float(shifted) == pytest.approx(float(base), rel=REL, abs=ABS)


# ---------------------------------------------------------------------------
# error_spread_score
# ---------------------------------------------------------------------------

_ENS = np.array([0.3, -1.2, 2.0, 0.7, 1.1])


def test_error_spread_score__invariant_to_ensemble_member_order():
    # An ensemble is an unordered set of members: any reordering gives the same score.
    base = sr.error_spread_score(0.4, _ENS)
    permuted = sr.error_spread_score(0.4, _ENS[[4, 2, 0, 3, 1]])
    assert float(permuted) == pytest.approx(float(base), rel=REL, abs=ABS)


def test_error_spread_score__translation_invariance():
    # Ensemble mean m, spread s, skewness g and error e = m - y are all invariant
    # under a common shift of obs and members, so the score is too.
    base = sr.error_spread_score(0.4, _ENS)
    shifted = sr.error_spread_score(0.4 + 7.5, _ENS + 7.5)
    assert float(shifted) == pytest.approx(float(base), rel=REL, abs=ABS)


def test_error_spread_score__scales_as_fourth_power():
    # Score is quadratic in (s^2, e^2, e s g); each of these scales as a^2 under
    # x -> a*x (a > 0), so the score scales as a^4. Skewness g is scale invariant.
    a = 2.5
    base = sr.error_spread_score(0.4, _ENS)
    scaled = sr.error_spread_score(a * 0.4, a * _ENS)
    assert float(scaled) == pytest.approx(a**4 * float(base), rel=1e-8, abs=ABS)


def test_error_spread_score__reflection_invariant():
    # Reflecting obs and members (x -> -x) flips e and g but leaves e*s*g and s unchanged.
    base = sr.error_spread_score(0.4, _ENS)
    reflected = sr.error_spread_score(-0.4, -_ENS)
    assert float(reflected) == pytest.approx(float(base), rel=REL, abs=ABS)


def test_error_spread_score__m_axis_matches_last_axis_layout():
    # m_axis documents which axis holds the ensemble; moving it must not change results.
    obs = np.array([0.1, -0.4, 0.9])
    fct = np.array([
        [0.3, -1.2, 2.0, 0.7, 1.1],
        [0.0, 0.5, -0.5, 1.5, -1.0],
        [2.2, 1.9, 2.4, 2.0, 2.1],
    ])
    last = sr.error_spread_score(obs, fct)
    first = sr.error_spread_score(obs, fct.T, m_axis=0)
    np.testing.assert_allclose(np.asarray(first), np.asarray(last), rtol=REL, atol=ABS)


# ---------------------------------------------------------------------------
# crps_hypergeometric
# ---------------------------------------------------------------------------

def _hyper_frozen(m, n, k):
    """scipy hypergeom in the R scoringRules parametrisation (m successes, n failures, k draws)."""
    return ss.hypergeom(M=m + n, n=m, N=k)


def _crps_hyper_doc(y, m, n, k):
    """Closed form from the crps_hypergeometric docstring, Jordan et al. (2019, JSS 90(12)):

    CRPS = 2 * sum_x f(x) * (1{y < x} - F(x) + f(x)/2) * (x - y), summed over the full support.
    """
    dist = _hyper_frozen(m, n, k)
    lo, hi = max(0, k - n), min(k, m)
    xs = np.arange(lo, hi + 1)
    f = dist.pmf(xs)
    F = dist.cdf(xs)
    ind = (y < xs).astype(float)
    return float(2.0 * np.sum(f * (ind - F + f / 2.0) * (xs - y)))


def test_crps_hypergeometric__small_population_obs_inside_support():
    y, m, n, k = 2, 3, 5, 4
    expected = _crps_hyper_doc(y, m, n, k)
    got = sr.crps_hypergeometric(y, m, n, k)
    assert float(got) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_crps_hypergeometric__larger_population_obs_inside_support():
    y, m, n, k = 5, 7, 13, 12
    expected = _crps_hyper_doc(y, m, n, k)
    got = sr.crps_hypergeometric(y, m, n, k)
    assert float(got) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_crps_hypergeometric__more_successes_than_failures_full_support():
    # Here m=13 > n=7 and k=12, so support is 5..12, which exceeds n=7.
    # The docstring sums over the full support, not only x = 0..n.
    y, m, n, k = 6, 13, 7, 12
    expected = _crps_hyper_doc(y, m, n, k)
    got = sr.crps_hypergeometric(y, m, n, k)
    assert float(got) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_crps_hypergeometric__support_extends_past_n_second_case():
    y, m, n, k = 4, 10, 2, 6
    expected = _crps_hyper_doc(y, m, n, k)
    got = sr.crps_hypergeometric(y, m, n, k)
    assert float(got) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_crps_hypergeometric__zero_draws_is_absolute_error():
    # k = 0: X = 0 almost surely, so CRPS(y) = |y - 0| = |y|.
    for y in (-2, 0, 3):
        got = sr.crps_hypergeometric(y, 4, 6, 0)
        assert float(got) == pytest.approx(abs(y), rel=REL, abs=ABS)


def test_crps_hypergeometric__all_draws_is_absolute_error_from_point_mass():
    # k = m + n: every item is drawn, so X = m almost surely; CRPS(y) = |y - m|.
    m, n = 4, 4
    for y in (1, 4, 9):
        got = sr.crps_hypergeometric(y, m, n, m + n)
        assert float(got) == pytest.approx(abs(y - m), rel=REL, abs=ABS)


# ---------------------------------------------------------------------------
# chao1_ci
# ---------------------------------------------------------------------------

_COUNTS = np.array([1, 1, 1, 2, 2, 3, 5, 8])  # o = 8 species, s = 3 singletons, d = 2 doubletons


def _chao_ci_reference(o, s, d, z, bias_corrected):
    """Chao (1984, 1987) estimator and log-normal CI, as in EstimateS manual (eq. 13).

    Bias-corrected: chao1 = o + s(s-1)/(2(d+1)); variance eq. 6.
    Uncorrected:    chao1 = o + s^2/(2d);         variance eq. 5.
    CI: T = chao1 - o, K = exp(z * sqrt(ln(1 + var / T^2))), CI = (o + T/K, o + T*K).
    """
    if bias_corrected:
        chao = o + s * (s - 1) / (2.0 * (d + 1))
        var = (s * (s - 1) / (2.0 * (d + 1))
               + s * (2 * s - 1) ** 2 / (4.0 * (d + 1) ** 2)
               + s**2 * d * (s - 1) ** 2 / (4.0 * (d + 1) ** 4))
    else:
        chao = o + s**2 / (2.0 * d)
        r = s / d
        var = d * (0.5 * r**2 + r**3 + 0.24 * r**4)
    T = chao - o
    K = math.exp(z * math.sqrt(math.log(1.0 + var / T**2)))
    return (o + T / K, o + T * K)


def test_chao1_ci__bias_corrected_matches_chao_ci_formula():
    expected = _chao_ci_reference(8, 3, 2, 1.96, True)
    got = chao1_ci(_COUNTS, bias_corrected=True)
    np.testing.assert_allclose(np.asarray(got, dtype=float), expected, rtol=REL, atol=ABS)


def test_chao1_ci__uncorrected_matches_chao_ci_formula():
    expected = _chao_ci_reference(8, 3, 2, 1.96, False)
    got = chao1_ci(_COUNTS, bias_corrected=False)
    np.testing.assert_allclose(np.asarray(got, dtype=float), expected, rtol=REL, atol=ABS)


def test_chao1_ci__zero_zscore_collapses_to_point_estimate():
    # With z = 0, K = 1, so both bounds equal the bias-corrected Chao1 point estimate.
    o, s, d = 8, 3, 2
    point = o + s * (s - 1) / (2.0 * (d + 1))
    got = np.asarray(chao1_ci(_COUNTS, bias_corrected=True, zscore=0.0), dtype=float)
    np.testing.assert_allclose(got, [point, point], rtol=REL, atol=ABS)


def test_chao1_ci__interval_contains_observed_richness():
    # Lower bound o + T/K and upper bound o + T*K with T >= 0 and K >= 1 bracket o.
    got = np.asarray(chao1_ci(_COUNTS, bias_corrected=True), dtype=float)
    assert got[0] >= 8 - ABS
    assert got[1] >= got[0]


def test_chao1_ci__wider_interval_for_larger_zscore():
    # K = exp(z * sqrt(...)) grows with z, so the interval widens monotonically.
    narrow = np.asarray(chao1_ci(_COUNTS, bias_corrected=True, zscore=1.0), dtype=float)
    wide = np.asarray(chao1_ci(_COUNTS, bias_corrected=True, zscore=2.58), dtype=float)
    assert wide[0] <= narrow[0] + ABS
    assert wide[1] >= narrow[1] - ABS


# ---------------------------------------------------------------------------
# mixing_power
# ---------------------------------------------------------------------------

_FRACS = [0.2, 0.3, 0.5]
_PROPS = [1.0, 2.0, 4.0]


def _power_mix(fracs, props, r):
    """Documented rule: prop_mix^r = sum_i z_i * prop_i^r, so prop_mix = (sum_i z_i prop_i^r)^(1/r)."""
    return sum(z * p**r for z, p in zip(fracs, props)) ** (1.0 / r)


def test_mixing_power__r_minus_one_is_harmonic_mean():
    # r = -1: prop_mix = 1 / sum_i(z_i / prop_i), the mole-fraction-weighted harmonic mean.
    expected = 1.0 / sum(z / p for z, p in zip(_FRACS, _PROPS))
    assert mixing_power(_FRACS, _PROPS, -1) == pytest.approx(expected, rel=REL, abs=ABS)


def test_mixing_power__r_one_is_arithmetic_mean():
    expected = sum(z * p for z, p in zip(_FRACS, _PROPS))
    assert mixing_power(_FRACS, _PROPS, 1) == pytest.approx(expected, rel=REL, abs=ABS)


def test_mixing_power__r_one_and_half_matches_documented_power_rule():
    expected = _power_mix(_FRACS, _PROPS, 1.5)
    assert mixing_power(_FRACS, _PROPS, 1.5) == pytest.approx(expected, rel=REL, abs=ABS)


def test_mixing_power__r_two_is_root_mean_square():
    expected = math.sqrt(sum(z * p**2 for z, p in zip(_FRACS, _PROPS)))
    assert mixing_power(_FRACS, _PROPS, 2) == pytest.approx(expected, rel=REL, abs=ABS)


def test_mixing_power__r_three_matches_documented_power_rule():
    expected = _power_mix(_FRACS, _PROPS, 3)
    assert mixing_power(_FRACS, _PROPS, 3) == pytest.approx(expected, rel=REL, abs=ABS)


def test_mixing_power__equal_properties_return_that_property_for_any_r():
    # Identity: if all props equal c, the mixture is c for every exponent.
    for r in (-1, 1, 2, 3):
        assert mixing_power([0.4, 0.6], [0.7, 0.7], r) == pytest.approx(0.7, rel=REL, abs=ABS)


# ---------------------------------------------------------------------------
# osrt (Hayter's one-sided studentised range test)
# ---------------------------------------------------------------------------

_GROUPS_UP = {
    "a": [1.0, 2.0, 1.5, 2.5],
    "b": [3.0, 4.0, 3.5, 2.0],
    "c": [6.0, 7.0, 5.5, 6.5],
}
_GROUPS_DOWN = {
    "a": [6.0, 7.0, 5.5, 6.5],
    "b": [3.0, 4.0, 3.5, 2.0],
    "c": [1.0, 2.0, 1.5, 2.5],
}


def _to_long(groups):
    names = list(groups.keys())
    vals = [v for n in names for v in groups[n]]
    labs = [n for n in names for _ in groups[n]]
    return pd.DataFrame({"values": vals, "groups": labs})


def _osrt_signed_reference(groups):
    """Hayter (1990, JASA 85:778-785) one-sided statistic, Tukey-Kramer scaling:

    Q = max_{i<j} (mean_j - mean_i) / (s * sqrt(0.5 * (1/n_i + 1/n_j))),
    s^2 = SSE / (N - k). P-value from the studentised range distribution with (k, N - k).
    Signed, not absolute: only increases in group order count as evidence.
    """
    names = list(groups.keys())
    k = len(names)
    N = sum(len(groups[n]) for n in names)
    df = N - k
    sse = sum(sum((x - np.mean(groups[n])) ** 2 for x in groups[n]) for n in names)
    s = math.sqrt(sse / df)
    means = [np.mean(groups[n]) for n in names]
    ns = [len(groups[n]) for n in names]
    stat = -math.inf
    for i in range(k):
        for j in range(i + 1, k):
            q = (means[j] - means[i]) / (s * math.sqrt(0.5 * (1.0 / ns[i] + 1.0 / ns[j])))
            stat = max(stat, q)
    return stat, df, k


def test_osrt__increasing_means_statistic_matches_hayter_formula():
    stat_ref, df_ref, k = _osrt_signed_reference(_GROUPS_UP)
    p, stat, df = sp_posthocs.test_osrt(_to_long(_GROUPS_UP), val_col="values", group_col="groups")
    assert stat == pytest.approx(stat_ref, rel=REL, abs=ABS)
    assert df == df_ref


def test_osrt__increasing_means_p_value_from_studentised_range():
    stat_ref, df_ref, k = _osrt_signed_reference(_GROUPS_UP)
    expected_p = ss.studentized_range.sf(stat_ref, k, df_ref)
    p, stat, df = sp_posthocs.test_osrt(_to_long(_GROUPS_UP), val_col="values", group_col="groups")
    assert p == pytest.approx(expected_p, rel=1e-7, abs=1e-12)


def test_osrt__decreasing_means_statistic_is_signed_not_absolute():
    # One-sided test against an increasing alternative: when means decrease, the
    # signed maximum over i<j is negative (Hayter 1990 ordered alternative).
    stat_ref, _, _ = _osrt_signed_reference(_GROUPS_DOWN)
    assert stat_ref < 0
    p, stat, df = sp_posthocs.test_osrt(_to_long(_GROUPS_DOWN), val_col="values", group_col="groups")
    assert stat == pytest.approx(stat_ref, rel=REL, abs=ABS)


def test_osrt__decreasing_means_give_no_evidence_for_ordered_alternative():
    # Decreasing means contradict mu_1 <= mu_2 <= mu_3, so p should not be small.
    p, stat, df = sp_posthocs.test_osrt(_to_long(_GROUPS_DOWN), val_col="values", group_col="groups")
    assert p > 0.5


# ---------------------------------------------------------------------------
# invwishart_entropy
# ---------------------------------------------------------------------------

def _mvgamma(a, p):
    """Multivariate gamma: Gamma_p(a) = pi^{p(p-1)/4} prod_{j=1}^p Gamma(a - (j-1)/2) (Muirhead 1982)."""
    return (p * (p - 1) / 4.0) * math.log(math.pi) + sum(
        math.lgamma(a - (j - 1) / 2.0) for j in range(1, p + 1)
    )


def _invwishart_entropy_ref(df, scale):
    """Differential entropy of W^{-1}_p(nu, Psi), derived from the density in the
    scipy invwishart docstring, f(S) = |Psi|^{nu/2} / (2^{nu p/2} |S|^{(nu+p+1)/2} Gamma_p(nu/2))
    * exp(-tr(Psi S^{-1}) / 2), and E[ln|W|] = sum_i psi((nu-i+1)/2) + p ln 2 + ln|V|
    for W ~ Wishart(nu, V) (Muirhead 1982, Thm 3.2.12), with E[S^{-1}] = nu * Psi^{-1}.

    H = ln Gamma_p(nu/2) + ((p+1)/2) ln|Psi| - (p(p+1)/2) ln 2
        - ((nu+p+1)/2) sum_{i=1}^p psi((nu-i+1)/2) + nu * p / 2
    """
    p = scale.shape[0]
    logdet = np.linalg.slogdet(scale)[1]
    psi_sum = sum(sps.digamma((df - i + 1) / 2.0) for i in range(1, p + 1))
    return (_mvgamma(df / 2.0, p) + ((p + 1) / 2.0) * logdet
            - (p * (p + 1) / 2.0) * math.log(2.0)
            - ((df + p + 1) / 2.0) * psi_sum + df * p / 2.0)


_IW_SCALE_2 = np.array([[2.0, 0.5], [0.5, 1.0]])
_IW_SCALE_3 = np.array([[3.0, 0.5, 0.2], [0.5, 2.0, 0.3], [0.2, 0.3, 1.5]])


def test_invwishart_entropy__dimension_1_matches_inverse_gamma_entropy():
    # p = 1: IW(nu, psi) is InvGamma(shape nu/2, scale psi/2) (scipy docstring).
    # InvGamma entropy: a + ln(b * Gamma(a)) - (1 + a) * psi(a).
    nu, psi = 5.0, 2.0
    a, b = nu / 2.0, psi / 2.0
    expected = a + math.log(b * math.gamma(a)) - (1 + a) * sps.digamma(a)
    got = ss.invwishart.entropy(nu, np.array([[psi]]))
    assert float(got) == pytest.approx(expected, rel=REL, abs=ABS)


def test_invwishart_entropy__dimension_2_matches_derived_formula():
    nu = 6.0
    expected = _invwishart_entropy_ref(nu, _IW_SCALE_2)
    got = ss.invwishart.entropy(nu, _IW_SCALE_2)
    assert float(got) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_invwishart_entropy__dimension_3_matches_derived_formula():
    nu = 7.0
    expected = _invwishart_entropy_ref(nu, _IW_SCALE_3)
    got = ss.invwishart.entropy(nu, _IW_SCALE_3)
    assert float(got) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_invwishart_entropy__scaling_scale_matrix_shifts_entropy_by_jacobian():
    # If S ~ IW(nu, Psi) then cS ~ IW(nu, c Psi). The map S -> cS on symmetric p x p
    # matrices has Jacobian c^{p(p+1)/2}, so H(cS) = H(S) + (p(p+1)/2) ln c.
    c = 3.0
    nu, p = 6.0, 2
    base = ss.invwishart.entropy(nu, _IW_SCALE_2)
    scaled = ss.invwishart.entropy(nu, c * _IW_SCALE_2)
    assert float(scaled) == pytest.approx(float(base) + (p * (p + 1) / 2.0) * math.log(c),
                                          rel=1e-9, abs=1e-12)


# ---------------------------------------------------------------------------
# yulesimon_cdf
# ---------------------------------------------------------------------------

def _yulesimon_pmf(k, alpha):
    """Documented pmf: f(k) = alpha * B(k, alpha + 1), k = 1, 2, ..."""
    return alpha * sps.beta(k, alpha + 1)


def _yulesimon_cdf_sum(x, alpha):
    """CDF as the sum of the documented pmf over k <= floor(x)."""
    kmax = math.floor(x)
    return sum(_yulesimon_pmf(k, alpha) for k in range(1, kmax + 1))


def test_yulesimon_cdf__integer_x_alpha_one_is_k_over_k_plus_one():
    # alpha = 1: f(k) = 1/(k(k+1)), so F(k) = k/(k+1) (telescoping sum).
    for k in (1, 2, 5, 10):
        got = ss.yulesimon.cdf(k, 1.0)
        assert float(got) == pytest.approx(k / (k + 1.0), rel=REL, abs=ABS)


def test_yulesimon_cdf__integer_x_matches_summed_documented_pmf():
    for alpha in (0.5, 2.5):
        for k in (1, 3, 7):
            got = ss.yulesimon.cdf(k, alpha)
            assert float(got) == pytest.approx(_yulesimon_cdf_sum(k, alpha), rel=1e-9, abs=1e-12)


def test_yulesimon_cdf__alpha_two_closed_form():
    # alpha = 2: f(k) = 4/(k(k+1)(k+2)); telescoping gives F(k) = 1 - 2/((k+1)(k+2)).
    for k in (1, 2, 6):
        got = ss.yulesimon.cdf(k, 2.0)
        assert float(got) == pytest.approx(1.0 - 2.0 / ((k + 1) * (k + 2)), rel=REL, abs=ABS)


def test_yulesimon_cdf__non_integer_x_equals_cdf_at_floor():
    # Support is the integers, so F(x) = F(floor(x)) for non-integer x.
    alpha = 1.5
    for x in (2.2, 2.7, 2.999):
        got = ss.yulesimon.cdf(x, alpha)
        assert float(got) == pytest.approx(_yulesimon_cdf_sum(2, alpha), rel=1e-9, abs=1e-12)


def test_yulesimon_cdf__below_support_is_zero():
    assert float(ss.yulesimon.cdf(0.5, 1.5)) == pytest.approx(0.0, abs=ABS)


# ---------------------------------------------------------------------------
# mean_squared_log_error (sktime)
# ---------------------------------------------------------------------------

_Y_TRUE = np.array([1.0, 2.0, 3.0, 10.0])
_Y_PRED = np.array([1.5, 2.0, 4.0, 7.0])


def _msle_ref(y, yhat):
    """MSLE: mean of (log(1 + y) - log(1 + yhat))^2 (documented in the sktime class)."""
    return float(np.mean((np.log1p(y) - np.log1p(yhat)) ** 2))


def test_mean_squared_log_error__square_root_false_matches_msle_formula():
    got = MeanSquaredLogError(square_root=False)(pd.Series(_Y_TRUE), pd.Series(_Y_PRED))
    assert float(got) == pytest.approx(_msle_ref(_Y_TRUE, _Y_PRED), rel=REL, abs=ABS)


def test_mean_squared_log_error__square_root_true_matches_rmsle_formula():
    # RMSLE = sqrt(MSLE), documented in the sktime class.
    got = MeanSquaredLogError(square_root=True)(pd.Series(_Y_TRUE), pd.Series(_Y_PRED))
    assert float(got) == pytest.approx(math.sqrt(_msle_ref(_Y_TRUE, _Y_PRED)), rel=REL, abs=ABS)


def test_mean_squared_log_error__perfect_forecast_gives_zero():
    got = MeanSquaredLogError(square_root=False)(pd.Series(_Y_TRUE), pd.Series(_Y_TRUE))
    assert float(got) == pytest.approx(0.0, abs=ABS)


def test_mean_squared_log_error__hand_worked_single_point():
    # One point: y = 3, yhat = 4 gives (ln 4 - ln 5)^2.
    got = MeanSquaredLogError(square_root=False)(pd.Series([3.0]), pd.Series([4.0]))
    assert float(got) == pytest.approx((math.log(4.0) - math.log(5.0)) ** 2, rel=REL, abs=ABS)


# ---------------------------------------------------------------------------
# psd_array_multitaper (mne)
# ---------------------------------------------------------------------------

_SFREQ = 100.0
_RNG = np.random.default_rng(12345)
_X_NOISE = _RNG.standard_normal(400)


def test_psd_array_multitaper__power_output_has_one_value_per_frequency():
    # Power output is returned as (psds, freqs).
    psd, freqs = psd_array_multitaper(_X_NOISE, _SFREQ, output="power")
    # rfft of 400 samples gives 201 bins from 0 to 50 Hz.
    assert np.asarray(psd).shape == (201,)


def test_psd_array_multitaper__complex_output_returns_per_taper_coefficients():
    psd, freqs, weights = psd_array_multitaper(_X_NOISE, _SFREQ, output="complex")
    psd = np.asarray(psd)
    w = np.ravel(np.asarray(weights))
    assert psd.shape == (w.size, freqs.size)


def test_psd_array_multitaper__power_is_eigenvalue_weighted_average_of_tapers():
    # Thomson (1982) multitaper estimate: S(f) = sum_k lambda_k |Y_k(f)|^2 / sum_k lambda_k,
    # where lambda_k = weight_k^2 are the DPSS eigenvalues returned as weights.
    # One-sided convention (Percival & Walden 1993, sec. 6.x): interior frequencies
    # (0 < f < Nyquist) carry twice the two-sided estimate. The docs do not state this
    # factor, so the test assumes the standard convention and checks interior bins only.
    kwargs = dict(remove_dc=True)
    power = np.asarray(psd_array_multitaper(_X_NOISE, _SFREQ, output="power", **kwargs)[0])
    coef, freqs, weights = psd_array_multitaper(_X_NOISE, _SFREQ, output="complex", **kwargs)
    coef = np.asarray(coef)
    lam = np.ravel(np.asarray(weights)) ** 2
    two_sided = np.sum(lam[:, None] * np.abs(coef) ** 2, axis=0) / np.sum(lam)
    interior = slice(1, -1)
    np.testing.assert_allclose(power[interior], 2.0 * two_sided[interior], rtol=1e-9, atol=1e-12)


def test_psd_array_multitaper__full_normalization_divides_power_by_sfreq():
    # Documented: 'full' normalises the PSD by the sampling rate as well as length;
    # 'length' does not divide by the sampling rate. So full = length / sfreq.
    length = np.asarray(psd_array_multitaper(_X_NOISE, _SFREQ, output="power",
                                             normalization="length")[0])
    full = np.asarray(psd_array_multitaper(_X_NOISE, _SFREQ, output="power",
                                           normalization="full")[0])
    np.testing.assert_allclose(full, length / _SFREQ, rtol=1e-9, atol=1e-15)


def test_psd_array_multitaper__complex_output_not_rescaled_by_full_normalization():
    # Ambiguity: the docs describe 'full' as scaling the PSD. Complex Fourier
    # coefficients are not a PSD, so the documented reading is that they are unchanged.
    c_len, _, _ = psd_array_multitaper(_X_NOISE, _SFREQ, output="complex", normalization="length")
    c_full, _, _ = psd_array_multitaper(_X_NOISE, _SFREQ, output="complex", normalization="full")
    np.testing.assert_allclose(np.asarray(c_full), np.asarray(c_len), rtol=1e-9, atol=1e-15)


def test_psd_array_multitaper__pure_tone_peaks_at_tone_frequency():
    # 10 Hz tone sampled at 100 Hz for 10 s: DPSS concentrates power at 10 Hz.
    t = np.arange(1000) / _SFREQ
    x = np.sin(2 * np.pi * 10.0 * t)
    psd, freqs = psd_array_multitaper(x, _SFREQ, output="power")
    psd = np.asarray(psd)
    freqs = np.asarray(freqs)
    assert abs(freqs[np.argmax(psd)] - 10.0) <= 0.1 + 1e-9


# ---------------------------------------------------------------------------
# cholesky_update (numpyro)
# ---------------------------------------------------------------------------

def _chol_update_ref(L, x, coef):
    """Unique lower Cholesky factor (positive diagonal) of L L^T + coef x x^T."""
    A = L @ L.T + coef * np.outer(x, x)
    return np.linalg.cholesky(A)


def test_cholesky_update__2x2_identity_plus_unit_outer_product_hand_worked():
    # I + e1 e1^T = diag(2, 1), whose Cholesky factor is diag(sqrt(2), 1).
    L = np.eye(2)
    x = np.array([1.0, 0.0])
    got = np.asarray(cholesky_update(L, x, 1.0))
    np.testing.assert_allclose(got, np.diag([math.sqrt(2.0), 1.0]), rtol=REL, atol=ABS)


def test_cholesky_update__2x2_several_coefficients():
    L = np.array([[2.0, 0.0], [1.0, 1.5]])
    x = np.array([0.5, -1.0])
    for coef in (0.5, 1.0, 2.0, 3.0):
        got = np.asarray(cholesky_update(L, x, coef))
        np.testing.assert_allclose(got, _chol_update_ref(L, x, coef), rtol=1e-9, atol=1e-12)


def test_cholesky_update__3x3_several_coefficients():
    L = np.array([[2.0, 0.0, 0.0], [0.5, 1.5, 0.0], [-0.3, 0.4, 1.2]])
    x = np.array([1.0, -0.5, 0.7])
    for coef in (0.5, 1.0, 2.0):
        got = np.asarray(cholesky_update(L, x, coef))
        np.testing.assert_allclose(got, _chol_update_ref(L, x, coef), rtol=1e-9, atol=1e-12)


def test_cholesky_update__negative_coefficient_downdate():
    # L = 2I, x = e1, coef = -0.5: target is 4I - 0.5 e1 e1^T, still positive definite.
    L = 2.0 * np.eye(3)
    x = np.array([1.0, 0.0, 0.0])
    got = np.asarray(cholesky_update(L, x, -0.5))
    np.testing.assert_allclose(got, _chol_update_ref(L, x, -0.5), rtol=1e-9, atol=1e-12)


def test_cholesky_update__zero_coefficient_returns_original_factor():
    L = np.array([[2.0, 0.0], [1.0, 1.5]])
    x = np.array([0.5, -1.0])
    got = np.asarray(cholesky_update(L, x, 0.0))
    np.testing.assert_allclose(got, L, rtol=1e-9, atol=1e-12)


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios (riskfolio)
# ---------------------------------------------------------------------------

def _tail_mean(values, probs, mass, from_top):
    """Mean of the lowest (or highest) `mass` of probability: the quantile-integral
    definition of CVaR for discrete distributions (Acerbi & Tasche 2002; Rockafellar &
    Uryasev 2002), with fractional allocation at the cut-off scenario.
    """
    order = np.argsort(values, kind="stable")
    if from_top:
        order = order[::-1]
    remaining = mass
    total = 0.0
    for i in order:
        take = min(probs[i], remaining)
        total += take * values[i]
        remaining -= take
        if remaining <= 1e-15:
            break
    return total / mass


def _cvar_range_ref(values, probs, alpha, beta):
    """CVaR range, Rockafellar, Uryasev & Zabarankin (2006): CVaR_alpha(loss) + CVaR_beta(gain).

    With losses L = -X: CVaR_alpha(L) = -tail_low(X, alpha), and CVaR_beta(gain) = tail_high(X, beta).
    """
    return -_tail_mean(values, probs, alpha, from_top=False) + _tail_mean(values, probs, beta, from_top=True)


def _apply_weights(w, values):
    """OWA weights are applied to returns sorted in ascending order."""
    x_sorted = np.sort(np.asarray(values, dtype=float))
    return float(np.ravel(w) @ x_sorted)


_X_EQ = np.array([0.05, -0.10, 0.02, 0.12, -0.04, 0.08, -0.07, 0.03])


def test_owa_cvrg_scenarios__equal_probabilities_matches_cvar_range():
    alpha, beta = 0.25, 0.5
    probs = np.ones(_X_EQ.size) / _X_EQ.size
    w = owa_cvrg_scenarios(_X_EQ, probs, alpha, beta)
    expected = _cvar_range_ref(_X_EQ, probs, alpha, beta)
    assert _apply_weights(w, _X_EQ) == pytest.approx(expected, rel=REL, abs=ABS)


def test_owa_cvrg_scenarios__equal_probabilities_same_alpha_beta_is_max_minus_min():
    # alpha = beta = 1/T picks out the single worst and best scenario:
    # CVaR range = -min(X) + max(X).
    x = np.array([0.03, -0.02, 0.10, -0.08, 0.01])
    probs = np.ones(x.size) / x.size
    w = owa_cvrg_scenarios(x, probs, 1.0 / x.size, 1.0 / x.size)
    assert _apply_weights(w, x) == pytest.approx(x.max() - x.min(), rel=REL, abs=ABS)


def test_owa_cvrg_scenarios__unequal_probabilities_matches_cvar_range():
    # Probabilities sum to 1; the gains tail must accumulate mass from the top
    # scenarios using their own probabilities.
    x = np.array([0.05, -0.10, 0.02, 0.12, -0.04, 0.08])
    probs = np.array([0.10, 0.30, 0.15, 0.05, 0.25, 0.15])
    alpha, beta = 0.3, 0.2
    w = owa_cvrg_scenarios(x, probs, alpha, beta)
    expected = _cvar_range_ref(x, probs, alpha, beta)
    assert _apply_weights(w, x) == pytest.approx(expected, rel=REL, abs=ABS)


def test_owa_cvrg_scenarios__weights_sum_to_zero_for_equal_and_unequal_probabilities():
    # Identity: shifting all returns by c changes CVaR_alpha(loss) by -c and
    # CVaR_beta(gain) by +c, so the range is shift invariant and its weights sum to 0.
    x = np.array([0.05, -0.10, 0.02, 0.12, -0.04, 0.08])
    p_unequal = np.array([0.10, 0.30, 0.15, 0.05, 0.25, 0.15])
    p_equal = np.ones(6) / 6.0
    for probs in (p_equal, p_unequal):
        w = owa_cvrg_scenarios(x, probs, 0.3, 0.2)
        assert float(np.sum(w)) == pytest.approx(0.0, abs=1e-10)


def test_owa_cvrg_scenarios__symmetric_returns_double_the_tail_mean():
    # Symmetric returns with alpha = beta: range = -tail_low + tail_high = 2 * tail_high.
    x = np.array([-0.2, -0.1, -0.05, 0.05, 0.1, 0.2])
    probs = np.ones(6) / 6.0
    w = owa_cvrg_scenarios(x, probs, 0.5, 0.5)
    expected = 2.0 * _tail_mean(x, probs, 0.5, from_top=True)
    assert _apply_weights(w, x) == pytest.approx(expected, rel=REL, abs=ABS)


# ---------------------------------------------------------------------------
# degree_days_below_approximation (xclim)
# ---------------------------------------------------------------------------

def _dd_branch(tmax, tmin, tmean, th):
    """Piecewise rule from the xclim docstring (Spinoni et al., 2018, Int J Climatol).

    thresh > tasmax                : thresh - tas
    tasmax >= thresh > tas         : (thresh - tasmin)/2 - (tasmax - thresh)/4
    tas >= thresh > tasmin         : (thresh - tasmin)/4
    tasmin > thresh                : 0
    """
    if th > tmax:
        return th - tmean
    if tmax >= th > tmean:
        return (th - tmin) / 2.0 - (tmax - th) / 4.0
    if tmean >= th > tmin:
        return (th - tmin) / 4.0
    return 0.0


# Four daily patterns, one per branch, threshold 10 degC.
#        (tasmax, tas,  tasmin)
_DAY_A = (5.0, 3.0, 0.0)    # thresh > tasmax
_DAY_B = (14.0, 8.0, 2.0)   # tasmax >= thresh > tas
_DAY_C = (18.0, 12.0, 4.0)  # tas >= thresh > tasmin
_DAY_D = (20.0, 14.0, 11.0)  # tasmin > thresh
_TIME = pd.date_range("2000-01-01", "2000-02-29", freq="D")
_CYCLE = [_DAY_A, _DAY_B, _DAY_C, _DAY_D]
_DAYS = [_CYCLE[i % 4] for i in range(len(_TIME))]


def _monthly_expected(th=10.0):
    vals = [_dd_branch(tx, tn, tm, th) for (tx, tm, tn) in _DAYS]
    return pd.Series(vals, index=_TIME).groupby(_TIME.month).sum().to_numpy()


def _da(values, units="degC"):
    values = np.asarray(values, dtype=float)
    time = pd.date_range("2000-01-01", periods=values.size, freq="D")
    return xr.DataArray(values, dims=("time",), coords={"time": time}, attrs={"units": units})


def _single_day_dd(tmax, tas, tmin, th):
    """Run the function on three identical days (xclim needs >= 3 dates to infer a frequency)."""
    got = degree_days_below_approximation(_da([tmax] * 3), _da([tmin] * 3), _da([tas] * 3),
                                          f"{th} degC", "D")
    return np.asarray(got.values, dtype=float)


def test_degree_days_below_approximation__same_units_matches_documented_branches():
    tmax = _da([d[0] for d in _DAYS])
    tas = _da([d[1] for d in _DAYS])
    tmin = _da([d[2] for d in _DAYS])
    got = degree_days_below_approximation(tmax, tmin, tas, "10 degC", "MS")
    np.testing.assert_allclose(np.asarray(got.values, dtype=float), _monthly_expected(),
                               rtol=REL, atol=ABS)


def test_degree_days_below_approximation__mixed_units_match_same_unit_result():
    # tasmax given in kelvin, the rest in degC, threshold in degC: the answer must
    # match the all-degC computation.
    tmax_k = _da([d[0] + 273.15 for d in _DAYS], units="K")
    tas = _da([d[1] for d in _DAYS])
    tmin = _da([d[2] for d in _DAYS])
    got = degree_days_below_approximation(tmax_k, tmin, tas, "10 degC", "MS")
    np.testing.assert_allclose(np.asarray(got.values, dtype=float), _monthly_expected(),
                               rtol=1e-9, atol=1e-7)


def test_degree_days_below_approximation__tasmax_equal_threshold_uses_second_branch():
    # Docstring: tasmax >= thresh > tas is the second branch, so tasmax == thresh
    # belongs to it: (10 - 2)/2 - (10 - 10)/4 = 4.
    tmax, tas, tmin, th = 10.0, 8.0, 2.0, 10.0
    expected = _dd_branch(tmax, tmin, tas, th)
    assert expected == pytest.approx(4.0)
    got = _single_day_dd(tmax, tas, tmin, th)
    np.testing.assert_allclose(got, expected, rtol=REL, atol=ABS)


def test_degree_days_below_approximation__tas_equal_threshold_uses_third_branch():
    # Docstring: tas >= thresh > tasmin is the third branch, so tas == thresh belongs to it:
    # (10 - 4)/4 = 1.5.
    tmax, tas, tmin, th = 14.0, 10.0, 4.0, 10.0
    expected = _dd_branch(tmax, tmin, tas, th)
    assert expected == pytest.approx(1.5)
    got = _single_day_dd(tmax, tas, tmin, th)
    np.testing.assert_allclose(got, expected, rtol=REL, atol=ABS)


def test_degree_days_below_approximation__tasmin_above_threshold_contributes_zero():
    # Branch 4: tasmin > thresh gives 0 on every such day.
    got = _single_day_dd(20.0, 14.0, 11.0, 10.0)
    np.testing.assert_allclose(got, 0.0, atol=ABS)
