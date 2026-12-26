"""Unit tests for 13 functions from scientific Python packages.

Expected values come only from (a) the formula written in the function's
documentation, (b) the paper the documentation cites, or (c) a mathematical
identity. Each test names its source in a comment. Implementations are never
used to produce expected values.
"""

import math

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import special, stats

import jax

jax.config.update("jax_enable_x64", True)

import scikit_posthocs as sp  # noqa: E402  (module import: avoids pytest collecting test_osrt)
import scoringrules as sr  # noqa: E402
from chemicals.utils import mixing_power  # noqa: E402
from mne.time_frequency import psd_array_multitaper  # noqa: E402
from numpyro.distributions.util import cholesky_update  # noqa: E402
from riskfolio import owa_cvrg_scenarios  # noqa: E402
from scipy.stats import invwishart, yulesimon  # noqa: E402
from sktime.performance_metrics.forecasting import MeanSquaredLogError  # noqa: E402
from skbio.diversity.alpha import chao1_ci  # noqa: E402
from xclim.compute import degree_days_below_approximation  # noqa: E402


# ---------------------------------------------------------------------------
# weighted_interval_score
# Source: Bracher et al. (2021), PLoS Comput Biol 17(2):e1008618 (cited in the
# docstring): WIS = (1/(K+0.5)) * (w0*|y-m| + sum_k w_k * IS_{alpha_k}),
# with w0 = 0.5 and w_k = alpha_k/2. The interval score IS_alpha is from
# Gneiting & Raftery (2007), JASA 102:359-378, eq. for the interval score:
# IS = (u-l) + (2/alpha)*(l-y)*1{y<l} + (2/alpha)*(y-u)*1{y>u}.
# ---------------------------------------------------------------------------


def _interval_score(y, lower, upper, alpha):
    return (
        (upper - lower)
        + (2.0 / alpha) * max(lower - y, 0.0)
        + (2.0 / alpha) * max(y - upper, 0.0)
    )


def _wis_one(y, m, lower, upper, alpha, **kw):
    # Single interval, with the documented shapes: alpha (K,), lower/upper (...,K), K=1.
    return sr.weighted_interval_score(
        y, m, np.array([lower]), np.array([upper]), np.array([alpha]), **kw
    )


def test_weighted_interval_score__single_interval_obs_inside():
    # y=5, m=4, [l,u]=[3,6], alpha=0.2. IS = 3. w0=0.5, w1=alpha/2=0.1.
    # WIS = (0.5*1 + 0.1*3) / 1.5 = 0.8/1.5
    got = _wis_one(5.0, 4.0, 3.0, 6.0, 0.2)
    assert float(got) == pytest.approx(0.8 / 1.5, rel=1e-12)


def test_weighted_interval_score__penalty_above_upper_bound():
    # y=8 > u=6: IS = 3 + (2/0.2)*(8-6) = 23. WIS = (0.5*4 + 0.1*23)/1.5
    got = _wis_one(8.0, 4.0, 3.0, 6.0, 0.2)
    assert float(got) == pytest.approx((0.5 * 4.0 + 0.1 * 23.0) / 1.5, rel=1e-12)


def test_weighted_interval_score__penalty_below_lower_bound():
    # y=1 < l=3: IS = 3 + (2/0.2)*(3-1) = 23. WIS = (0.5*3 + 0.1*23)/1.5
    got = _wis_one(1.0, 4.0, 3.0, 6.0, 0.2)
    assert float(got) == pytest.approx((0.5 * 3.0 + 0.1 * 23.0) / 1.5, rel=1e-12)


def test_weighted_interval_score__two_intervals_hand_value():
    # Bracher et al. (2021) formula with K=2. y=5, m=4.
    # Interval 1: alpha=0.2, [3,6] -> IS=3,   w=0.1
    # Interval 2: alpha=0.5, [3.5,5] -> IS=1.5, w=0.25
    # Sum = 0.5*1 + 0.1*3 + 0.25*1.5 = 1.175; divide by K+0.5 = 2.5 -> 0.47
    got = sr.weighted_interval_score(
        5.0, 4.0, np.array([3.0, 3.5]), np.array([6.0, 5.0]), np.array([0.2, 0.5])
    )
    assert float(got) == pytest.approx(0.47, rel=1e-12)


def test_weighted_interval_score__default_weights_are_alpha_over_two():
    # Bracher et al. (2021) canonical weight is w_k = alpha_k/2, which is what
    # makes WIS approximate CRPS (stated in the docstring). The docstring's
    # line "w_k = 2/alpha_k" disagrees with that; this test follows the paper.
    alphas = np.array([0.2, 0.5])
    lowers = np.array([2.0, 4.5])
    uppers = np.array([7.0, 5.5])
    y, m = 6.0, 4.0
    expected = (
        0.5 * abs(y - m)
        + sum(
            (a / 2.0) * _interval_score(y, l_, u_, a)
            for a, l_, u_ in zip(alphas, lowers, uppers)
        )
    ) / (len(alphas) + 0.5)
    got = sr.weighted_interval_score(y, m, lowers, uppers, alphas)
    assert float(got) == pytest.approx(expected, rel=1e-12)


def test_weighted_interval_score__explicit_weights_override_defaults():
    # Explicit w_median=1 and w_alpha=[1,1] in Bracher et al. formula, K=2.
    # IS values as above: 1 and 1.5. Sum = 1*1 + 1*3 + 1*1.5 = 5.5; /2.5 = 2.2
    got = sr.weighted_interval_score(
        5.0,
        4.0,
        np.array([3.0, 3.5]),
        np.array([6.0, 5.0]),
        np.array([0.2, 0.5]),
        w_median=1.0,
        w_alpha=np.array([1.0, 1.0]),
    )
    assert float(got) == pytest.approx(2.2, rel=1e-12)


def test_weighted_interval_score__observation_at_median_inside_narrow_interval():
    # y = m = 4 inside [3,5], alpha=0.2: |y-m| = 0 and IS = width = 2.
    # WIS = (0 + 0.1*2)/1.5 = 0.2/1.5
    got = _wis_one(4.0, 4.0, 3.0, 5.0, 0.2)
    assert float(got) == pytest.approx(0.2 / 1.5, rel=1e-12)


def test_weighted_interval_score__vectorised_over_observations():
    # Each element must equal the scalar Bracher et al. value.
    obs = np.array([5.0, 8.0, 1.0])
    got = sr.weighted_interval_score(
        obs,
        4.0,
        np.full((3, 1), 3.0),
        np.full((3, 1), 6.0),
        np.array([0.2]),
    )
    expected = np.array(
        [
            (0.5 * 1.0 + 0.1 * 3.0) / 1.5,
            (0.5 * 4.0 + 0.1 * 23.0) / 1.5,
            (0.5 * 3.0 + 0.1 * 23.0) / 1.5,
        ]
    )
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# error_spread_score
# Source: Christensen, Moroz & Palmer (2015), QJRMS 141:538-549 (cited in the
# docstring). The docstring gives no explicit formula, so no numeric value is
# hard-coded here. The tests use invariances that follow from the score being
# built from the ensemble mean, spread, skewness and the error (dimensionally
# consistent, depends on the members as a set, and on the ensemble axis only).
# ---------------------------------------------------------------------------


def test_error_spread_score__translation_invariant():
    # Shifting obs and every member by c leaves the error and spread unchanged.
    rng = np.random.default_rng(0)
    fct = rng.normal(size=(5, 9))
    obs = rng.normal(size=5)
    base = np.asarray(sr.error_spread_score(obs, fct))
    shifted = np.asarray(sr.error_spread_score(obs + 7.25, fct + 7.25))
    np.testing.assert_allclose(shifted, base, rtol=1e-9, atol=1e-12)


def test_error_spread_score__scale_homogeneous_of_degree_four():
    # Each quantity (spread s, error e) has units of the data; skewness is
    # dimensionless. Score is squared variance-scale, so ES(c*y, c*F) = c^4 ES.
    rng = np.random.default_rng(1)
    fct = rng.normal(size=(4, 7))
    obs = rng.normal(size=4)
    c = 2.5
    base = np.asarray(sr.error_spread_score(obs, fct))
    scaled = np.asarray(sr.error_spread_score(c * obs, c * fct))
    np.testing.assert_allclose(scaled, c**4 * base, rtol=1e-9)


def test_error_spread_score__member_order_does_not_matter():
    # The ensemble is an unordered set of members (mean, variance, skewness
    # are symmetric functions of the members).
    fct = np.array([[0.3, -1.2, 2.0, 0.7, -0.4]])
    obs = np.array([0.1])
    base = np.asarray(sr.error_spread_score(obs, fct))
    permuted = np.asarray(sr.error_spread_score(obs, fct[:, ::-1]))
    np.testing.assert_allclose(permuted, base, rtol=1e-12)


def test_error_spread_score__ensemble_axis_argument_matches_last_axis():
    # m_axis documents which axis holds the members. Moving the member axis
    # to the front and passing m_axis=0 must give the same scores.
    rng = np.random.default_rng(2)
    fct = rng.normal(size=(6, 8))  # 6 cases x 8 members
    obs = rng.normal(size=6)
    base = np.asarray(sr.error_spread_score(obs, fct))
    fct_first = np.moveaxis(fct, -1, 0)  # members on axis 0
    alt = np.asarray(sr.error_spread_score(obs, fct_first, m_axis=0))
    np.testing.assert_allclose(alt, base, rtol=1e-12)


def test_error_spread_score__zero_for_symmetric_ensemble_with_error_equal_to_spread():
    # Christensen et al. (2015) design: the score is zero when the squared
    # error equals the ensemble variance (here skewness is zero because the
    # ensemble is symmetric). Ensemble [-1,0,1]: mean 0, s = 1, g = 0.
    # obs = 1 gives e = m - obs = -1, so e^2 = s^2 = 1 and the score vanishes.
    fct = np.array([[-1.0, 0.0, 1.0]])
    obs = np.array([1.0])
    got = np.asarray(sr.error_spread_score(obs, fct))
    np.testing.assert_allclose(got, 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# crps_hypergeometric
# Source: Gneiting & Raftery (2007), JASA 102:359-378, eq. (21): for a
# forecast F and observation y, CRPS = E|X - y| - (1/2) E|X - X'| with X, X'
# independent draws from F. Hypergeometric pmf (m successes, n failures, k
# draws): P(X=x) = C(m,x) C(n,k-x) / C(m+n,k). Documented closed form in the
# docstring (Jordan, Krueger & Lerch 2019): CRPS = 2 sum_x f(x)
# (1{y<x} - F(x) + f(x)/2)(x - y).
# ---------------------------------------------------------------------------


def _hypergeom_pmf(m, n, k):
    lo, hi = max(0, k - n), min(m, k)
    xs = np.arange(lo, hi + 1)
    p = np.array(
        [math.comb(m, x) * math.comb(n, k - x) / math.comb(m + n, k) for x in xs],
        dtype=float,
    )
    return xs, p


def _crps_hypergeom_energy(y, m, n, k):
    xs, p = _hypergeom_pmf(m, n, k)
    e_abs_obs = np.sum(p * np.abs(xs - y))
    e_abs_pair = np.sum(np.outer(p, p) * np.abs(xs[:, None] - xs[None, :]))
    return e_abs_obs - 0.5 * e_abs_pair


def _crps_hypergeom_doc_formula(y, m, n, k):
    # Closed form from the docstring. Sum over every x in the support.
    xs, p = _hypergeom_pmf(m, n, k)
    cdf = np.cumsum(p)
    total = 0.0
    for x, fx, Fx in zip(xs, p, cdf):
        indicator = 1.0 if y < x else 0.0
        total += fx * (indicator - Fx + fx / 2.0) * (x - y)
    return 2.0 * total


def test_crps_hypergeometric__two_outcome_hand_value():
    # m=1,n=1,k=1: X in {0,1} with prob 1/2 each. y=0.
    # E|X-0| = 1/2. E|X-X'| = P(X != X') * 1 = 1/2. CRPS = 1/2 - 1/4 = 0.25.
    got = sr.crps_hypergeometric(0, 1, 1, 1)
    assert float(got) == pytest.approx(0.25, rel=1e-12)


def test_crps_hypergeometric__point_mass_gives_absolute_error():
    # m=0: no success states, so X = 0 with probability 1. CRPS(delta_0, y) = |y|.
    got = sr.crps_hypergeometric(3, 0, 5, 2)
    assert float(got) == pytest.approx(3.0, rel=1e-12)


def test_crps_hypergeometric__observation_far_outside_support():
    # m=1,n=1,k=1, y=10: E|X-10| = 10 - 1/2 = 9.5; minus 1/4 -> 9.25.
    got = sr.crps_hypergeometric(10, 1, 1, 1)
    assert float(got) == pytest.approx(9.25, rel=1e-12)


@pytest.mark.parametrize("y", [0, 5, 9])
def test_crps_hypergeometric__matches_documented_closed_form(y):
    # Docstring closed form (summed over the whole support) agrees with the
    # energy form of the CRPS for a non-trivial parameter set.
    m, n, k = 7, 13, 12
    expected = _crps_hypergeom_energy(y, m, n, k)
    assert _crps_hypergeom_doc_formula(y, m, n, k) == pytest.approx(expected, rel=1e-10)
    got = sr.crps_hypergeometric(y, m, n, k)
    assert float(got) == pytest.approx(expected, rel=1e-10)


def test_crps_hypergeometric__draws_exceeding_failures_support_shift():
    # m=5, n=1, k=4: support is {3,4} (since x >= k-n = 3). P(X=3)=2/3,
    # P(X=4)=1/3. y=0: E|X| = 3*(2/3) + 4*(1/3) = 10/3.
    # E|X-X'| = 1 * P(X != X') = 2*(2/3)(1/3) = 4/9.
    # CRPS = 10/3 - (1/2)(4/9) = 28/9. Documented sum limit x=n would miss the support.
    got = sr.crps_hypergeometric(0, 5, 1, 4)
    assert float(got) == pytest.approx(28.0 / 9.0, rel=1e-12)


def test_crps_hypergeometric__nonnegative_on_grid():
    # CRPS is an expected absolute deviation minus half a positive term, so it
    # is nonnegative (Gneiting & Raftery 2007, eq. 21).
    for m, n, k in [(2, 3, 2), (4, 4, 5), (1, 6, 3)]:
        for y in range(-1, m + n + 2):
            assert float(sr.crps_hypergeometric(y, m, n, k)) >= -1e-12


# ---------------------------------------------------------------------------
# chao1_ci
# Source: EstimateS manual (cited by the docstring). Chao (1987) Biometrics
# 43:783-791 gives the bias-corrected estimator S_obs + f1(f1-1)/(2(f2+1)),
# the uncorrected estimator S_obs + f1^2/(2 f2), and the variances:
#   corrected (EstimateS eq. 6): f1(f1-1)/(2(f2+1)) + f1(2f1-1)^2/(4(f2+1)^2)
#                                + f1^2 f2 (f1-1)^2/(4(f2+1)^4)
#   uncorrected (EstimateS eq. 5): f2 (r^2/2 + r^3 + 0.24 r^4), r = f1/f2
# The interval uses T = chao1 - S_obs, K = exp(z*sqrt(ln(1 + var/T^2))),
# CI = (S_obs + T/K, S_obs + T*K) (Chao 1987, log-transformed interval).
# ---------------------------------------------------------------------------


def _chao_ci_from_formulas(s_obs, chao, var, z):
    t = chao - s_obs
    if t == 0:
        return (float(s_obs), float(s_obs))
    kk = math.exp(z * math.sqrt(math.log(1.0 + var / t**2)))
    return (s_obs + t / kk, s_obs + t * kk)


def _chao_var_corrected(f1, f2):
    return (
        f1 * (f1 - 1) / (2.0 * (f2 + 1))
        + f1 * (2 * f1 - 1) ** 2 / (4.0 * (f2 + 1) ** 2)
        + f1**2 * f2 * (f1 - 1) ** 2 / (4.0 * (f2 + 1) ** 4)
    )


def test_chao1_ci__bias_corrected_hand_value():
    # counts: f1=3 singletons, f2=2 doubletons, S_obs=7.
    # chao1 = 7 + 3*2/(2*3) = 8, T = 1.
    # var = 1 + 75/36 + 72/324 = 3.305555...
    counts = [1, 1, 1, 2, 2, 3, 5]
    got = chao1_ci(counts)
    expected = _chao_ci_from_formulas(7, 8.0, _chao_var_corrected(3, 2), 1.96)
    assert got[0] == pytest.approx(expected[0], rel=1e-9)
    assert got[1] == pytest.approx(expected[1], rel=1e-9)


def test_chao1_ci__uncorrected_hand_value():
    # bias_corrected=False with f1=3, f2=2: chao1 = 7 + 9/4 = 9.25, T = 2.25,
    # r = 1.5, var = 2*(0.5*2.25 + 3.375 + 0.24*5.0625).
    counts = [1, 1, 1, 2, 2, 3, 5]
    f1, f2, s_obs = 3, 2, 7
    chao = s_obs + f1**2 / (2.0 * f2)
    r = f1 / f2
    var = f2 * (0.5 * r**2 + r**3 + 0.24 * r**4)
    expected = _chao_ci_from_formulas(s_obs, chao, var, 1.96)
    got = chao1_ci(counts, bias_corrected=False)
    assert got[0] == pytest.approx(expected[0], rel=1e-9)
    assert got[1] == pytest.approx(expected[1], rel=1e-9)


def test_chao1_ci__zero_zscore_collapses_to_point_estimate():
    # z=0 gives K=1, so both bounds equal the Chao1 estimate 8 (hand value above).
    got = chao1_ci([1, 1, 1, 2, 2, 3, 5], zscore=0)
    assert got[0] == pytest.approx(8.0, rel=1e-12)
    assert got[1] == pytest.approx(8.0, rel=1e-12)


def test_chao1_ci__interval_contains_chao1_estimate():
    # K >= 1 for z >= 0, so lower <= chao1 <= upper.
    got = chao1_ci([1, 1, 1, 2, 2, 3, 5])
    assert got[0] <= 8.0 <= got[1]


def test_chao1_ci__no_doubletons_uses_bias_corrected_version():
    # Docstring: the uncorrected version is used only when both singletons and
    # doubletons are present; otherwise the bias-corrected version is used.
    counts = [1, 1, 1, 4, 6]  # f1=3, f2=0
    assert chao1_ci(counts, bias_corrected=False) == pytest.approx(
        chao1_ci(counts, bias_corrected=True), rel=1e-12
    )


def test_chao1_ci__no_singletons_interval_not_below_observed_richness():
    # Chao1 is a lower-bound estimator of richness, so the interval cannot
    # fall below the observed count S_obs (here 4). Chao (1987).
    got = chao1_ci([2, 3, 4, 5])
    assert got[0] >= 4.0 - 1e-12
    assert got[1] >= got[0]


# ---------------------------------------------------------------------------
# mixing_power
# Source: docstring formula: prop_mix^r = sum_i z_i prop_i^r, with the
# returned property prop_mix = (sum_i z_i prop_i^r)^(1/r). Docstring example:
# z=[0.258,0.742], props=[0.1692,0.1528], r=-2 -> 0.15657.
# ---------------------------------------------------------------------------


def _power_mix(z, p, r):
    z = np.asarray(z, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.sum(z * p**r) ** (1.0 / r))


def test_mixing_power__pure_component_returns_its_property():
    # z = [1, 0]: mixture equals component 1, whatever r.
    assert mixing_power([1.0, 0.0], [0.4, 2.0], -2) == pytest.approx(0.4, rel=1e-12)


def test_mixing_power__equal_properties_return_that_property():
    # If every prop_i = p, then sum z_i p^r = p^r (sum z = 1), so result = p.
    assert mixing_power([0.2, 0.3, 0.5], [3.7, 3.7, 3.7], -1) == pytest.approx(
        3.7, rel=1e-12
    )


def test_mixing_power__linear_rule_at_r_equals_one():
    # r = 1: prop_mix = sum z_i prop_i.
    z = [0.25, 0.75]
    p = [2.0, 6.0]
    assert mixing_power(z, p, 1) == pytest.approx(0.25 * 2.0 + 0.75 * 6.0, rel=1e-12)


def test_mixing_power__harmonic_mean_at_r_minus_one():
    # r = -1, z = [1/2, 1/2], p = [1, 3]: sum z/p = 2/3, so result = 3/2 (harmonic mean).
    assert mixing_power([0.5, 0.5], [1.0, 3.0], -1) == pytest.approx(1.5, rel=1e-12)


def test_mixing_power__docstring_worked_example_formula():
    # Docstring formula evaluated directly for the documented example (r=-2).
    z = [0.258, 0.742]
    p = [0.1692, 0.1528]
    expected = _power_mix(z, p, -2)
    assert mixing_power(z, p, -2) == pytest.approx(expected, rel=1e-12)
    assert mixing_power(z, p, -2) == pytest.approx(0.15657, abs=1e-5)


def test_mixing_power__limit_r_to_zero_is_weighted_geometric_mean():
    # lim_{r->0} (sum z_i p_i^r)^(1/r) = prod p_i^{z_i} (limit of the power
    # mean). Checked at small r = 1e-6.
    z = [0.3, 0.7]
    p = [2.0, 5.0]
    geometric = (2.0**0.3) * (5.0**0.7)
    assert mixing_power(z, p, 1e-6) == pytest.approx(geometric, rel=1e-6)


# ---------------------------------------------------------------------------
# osrt (Hayter's one-sided studentised range test)
# Source: Hayter (1990), JASA 85:778-785 (cited by the docstring). Statistic:
# T = max_{i<j} (xbar_j - xbar_i) / (s * sqrt((1/n_i + 1/n_j)/2)), with pooled
# s^2 = SSW/(n-k), df = n-k. The docstring says P values come from the Tukey
# (studentised range) distribution: p = P(Q_{k,df} > T). The test is one-sided:
# it tests against the ordered alternative mu_1 <= ... <= mu_k.
# ---------------------------------------------------------------------------


def _osrt_df(values, groups):
    return pd.DataFrame({"values": values, "groups": groups})


def test_osrt__hand_statistic_and_df_for_increasing_means():
    # Groups A=[1,2,3], B=[3,4,5], C=[5,6,7]: means 2,4,6; SSW=6, df=6, s=1.
    # Pair (A,C): (6-2)/sqrt((1/3+1/3)/2) = 4*sqrt(3). This is the maximum.
    # Pairs (A,B) and (B,C) give 2*sqrt(3). Tukey upper tail for k=3, df=6.
    df_ = _osrt_df(
        [1, 2, 3, 3, 4, 5, 5, 6, 7], ["A"] * 3 + ["B"] * 3 + ["C"] * 3
    )
    pval, stat, dof = sp.test_osrt(df_, val_col="values", group_col="groups")
    assert stat == pytest.approx(4.0 * math.sqrt(3.0), rel=1e-9)
    assert dof == 6
    assert pval == pytest.approx(
        stats.studentized_range.sf(4.0 * math.sqrt(3.0), 3, 6), rel=1e-6
    )


def test_osrt__decreasing_means_do_not_reject_one_sided_alternative():
    # Same spreads, but means decrease with group order: 6,4,2. The ordered
    # alternative (mu_1 <= mu_2 <= mu_3) is not supported by these data, so a
    # one-sided test must not reject: p-value > 0.5. (Signed pairwise
    # differences are all negative here.)
    df_ = _osrt_df(
        [5, 6, 7, 3, 4, 5, 1, 2, 3], ["A"] * 3 + ["B"] * 3 + ["C"] * 3
    )
    pval, _, _ = sp.test_osrt(df_, val_col="values", group_col="groups")
    assert pval > 0.5


def test_osrt__equal_group_means_give_zero_statistic_and_unit_pvalue():
    # All group means equal: every pairwise difference is 0, so stat=0 and
    # the Tukey upper tail at 0 is 1.
    df_ = _osrt_df([1, 2, 3, 1, 2, 3, 1, 2, 3], ["A"] * 3 + ["B"] * 3 + ["C"] * 3)
    pval, stat, _ = sp.test_osrt(df_, val_col="values", group_col="groups")
    assert stat == pytest.approx(0.0, abs=1e-12)
    assert pval == pytest.approx(1.0, abs=1e-9)


def test_osrt__strong_ordered_difference_gives_small_pvalue():
    # Means 2,4,6 with s=1 and n=3 per group give stat=4*sqrt(3)~6.93 with k=3,
    # df=6. Tukey upper tail is well below 0.05 at that value.
    df_ = _osrt_df(
        [1, 2, 3, 3, 4, 5, 5, 6, 7], ["A"] * 3 + ["B"] * 3 + ["C"] * 3
    )
    pval, _, _ = sp.test_osrt(df_, val_col="values", group_col="groups")
    assert pval < 0.05


# ---------------------------------------------------------------------------
# invwishart_entropy
# Sources:
#  - Muirhead (1982), Aspects of Multivariate Statistical Theory: Wishart density
#    f(W) = |W|^((n-p-1)/2) exp(-tr(V^-1 W)/2) / (2^(np/2) |V|^(n/2) Gamma_p(n/2));
#    E tr(V^-1 W) = np; E ln|W| = ln|V| + sum_{i=1}^p psi((n-i+1)/2) + p ln 2
#    (Bartlett decomposition); Jacobian of matrix inversion |Y|^-(p+1).
#  - Entropy of Y = W^-1 (change of variables): H(Y) = H(W) - (p+1) E ln|W|.
#  - Result: H = np/2 + ln Gamma_p(n/2) + ((p+1)/2) ln|Psi|
#              - ((n+p+1)/2) sum_{i=1}^p psi((n-i+1)/2) - p(p+1)/2 ln 2,
#    with Psi = inverse of the Wishart scale V.
#  - p=1 check: inverse-gamma entropy a + ln(b Gamma(a)) - (1+a) psi(a),
#    a = nu/2, b = Psi/2 (Wikipedia, "Inverse-gamma distribution").
# ---------------------------------------------------------------------------


def _log_mv_gamma(a, p):
    return p * (p - 1) / 4.0 * math.log(math.pi) + sum(
        math.lgamma(a + (1.0 - j) / 2.0) for j in range(1, p + 1)
    )


def _invwishart_entropy_formula(nu, psi):
    psi = np.asarray(psi, dtype=float)
    p = psi.shape[0]
    _, logdet = np.linalg.slogdet(psi)
    digamma_sum = sum(special.digamma((nu - i + 1) / 2.0) for i in range(1, p + 1))
    return (
        nu * p / 2.0
        + _log_mv_gamma(nu / 2.0, p)
        + (p + 1) / 2.0 * logdet
        - (nu + p + 1) / 2.0 * digamma_sum
        - p * (p + 1) / 2.0 * math.log(2.0)
    )


def test_invwishart_entropy__univariate_matches_inverse_gamma():
    # p=1, nu=5, Psi=2: a = 2.5, b = 1. H = a + ln(b Gamma(a)) - (1+a) psi(a).
    a, b = 2.5, 1.0
    expected = a + math.log(b * math.gamma(a)) - (1 + a) * special.digamma(a)
    assert float(invwishart.entropy(5, np.array([[2.0]]))) == pytest.approx(
        expected, rel=1e-10
    )


@pytest.mark.parametrize(
    "nu, psi",
    [
        (6, np.array([[2.0, 0.5], [0.5, 1.0]])),
        (7, np.array([[1.0, 0.2, 0.0], [0.2, 2.0, 0.3], [0.0, 0.3, 1.5]])),
    ],
)
def test_invwishart_entropy__matches_change_of_variables_formula(nu, psi):
    expected = _invwishart_entropy_formula(nu, psi)
    assert float(invwishart.entropy(nu, psi)) == pytest.approx(expected, rel=1e-10)


def test_invwishart_entropy__scaling_shifts_by_jacobian_term():
    # Y -> cY has Jacobian c^(p(p+1)/2), so H(c Psi) - H(Psi) = p(p+1)/2 * ln c.
    psi = np.array([[2.0, 0.5], [0.5, 1.0]])
    c = 3.0
    p = 2
    diff = float(invwishart.entropy(6, c * psi)) - float(invwishart.entropy(6, psi))
    assert diff == pytest.approx(p * (p + 1) / 2.0 * math.log(c), rel=1e-10)


def test_invwishart_entropy__invariant_under_rotation_of_scale():
    # Orthogonal Q has |det| = 1 Jacobian, so the entropy of Q Y Q^T equals
    # that of Y. Hence H(Q Psi Q^T) = H(Psi).
    psi = np.array([[2.0, 0.5], [0.5, 1.0]])
    th = math.radians(30.0)
    q = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    base = float(invwishart.entropy(6, psi))
    rotated = float(invwishart.entropy(6, q @ psi @ q.T))
    assert rotated == pytest.approx(base, rel=1e-10)


# ---------------------------------------------------------------------------
# yulesimon_cdf
# Source: scipy docstring gives the pmf f(k) = alpha * B(k, alpha+1), k=1,2,...
# (alpha > 0; B is the Beta function). The CDF is the partial sum of the pmf,
# and for alpha=1, f(k)=1/(k(k+1)) by B(k,2)=1/(k(k+1)), giving F(k)=k/(k+1)
# by telescoping.
# ---------------------------------------------------------------------------


def test_yulesimon_cdf__alpha_one_closed_form():
    # alpha=1: F(k) = sum_{j<=k} 1/(j(j+1)) = 1 - 1/(k+1) = k/(k+1).
    ks = np.arange(1, 6)
    expected = ks / (ks + 1.0)
    np.testing.assert_allclose(yulesimon.cdf(ks, 1.0), expected, rtol=1e-12)


def test_yulesimon_cdf__equals_partial_sum_of_documented_pmf():
    # alpha = 2.5: F(k) must equal sum_{j=1}^k alpha * B(j, alpha+1).
    alpha = 2.5
    for k in range(1, 9):
        pmf_sum = sum(alpha * special.beta(j, alpha + 1.0) for j in range(1, k + 1))
        assert float(yulesimon.cdf(k, alpha)) == pytest.approx(pmf_sum, rel=1e-10)


def test_yulesimon_cdf__first_value_is_alpha_over_alpha_plus_one():
    # F(1) = f(1) = alpha * B(1, alpha+1) = alpha/(alpha+1). For alpha=2.5: 5/7.
    assert float(yulesimon.cdf(1, 2.5)) == pytest.approx(2.5 / 3.5, rel=1e-12)


def test_yulesimon_cdf__tends_to_one_for_large_argument():
    # alpha=1: F(k) = k/(k+1) -> 1. At k=10^6, F = 10^6/(10^6+1).
    got = float(yulesimon.cdf(10**6, 1.0))
    assert got == pytest.approx(10**6 / (10**6 + 1.0), rel=1e-12)


def test_yulesimon_cdf__survival_is_complement_of_cdf():
    # Probability identity: P(X > k) + P(X <= k) = 1.
    for alpha in (0.7, 2.5):
        for k in (1, 2, 5):
            total = float(yulesimon.cdf(k, alpha)) + float(yulesimon.sf(k, alpha))
            assert total == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# mean_squared_log_error
# Source: sktime docstring formula: MSLE = (1/n) sum_i (log(1+y_i) - log(1+yhat_i))^2;
# RMSLE = sqrt(MSLE) if square_root=True.
# ---------------------------------------------------------------------------


def _msle_formula(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))


def test_mean_squared_log_error__docstring_example_by_formula():
    # Docstring example y=[1,2,3], yhat=[1,2,4]: only the 3rd term is nonzero,
    # (ln 4 - ln 5)^2 / 3 = (ln 1.25)^2 / 3 ~ 0.016598 (docstring rounds to 0.017).
    expected = (math.log(1.25)) ** 2 / 3.0
    got = MeanSquaredLogError()(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0]))
    assert float(got) == pytest.approx(expected, rel=1e-10)


def test_mean_squared_log_error__square_root_option_returns_rmsle():
    y = np.array([1.0, 2.0, 3.0])
    yhat = np.array([1.5, 2.5, 4.0])
    msle = _msle_formula(y, yhat)
    got = MeanSquaredLogError(square_root=True)(y, yhat)
    assert float(got) == pytest.approx(math.sqrt(msle), rel=1e-10)


def test_mean_squared_log_error__symmetric_in_arguments():
    # The squared difference is symmetric.
    y = np.array([0.5, 4.0, 9.0])
    yhat = np.array([1.0, 3.0, 10.0])
    a = float(MeanSquaredLogError()(y, yhat))
    b = float(MeanSquaredLogError()(yhat, y))
    assert a == pytest.approx(b, rel=1e-12)


def test_mean_squared_log_error__zero_for_perfect_forecast():
    y = np.array([0.0, 2.0, 7.0])
    assert float(MeanSquaredLogError()(y, y)) == pytest.approx(0.0, abs=1e-15)


def test_mean_squared_log_error__defined_between_minus_one_and_zero():
    # The documented formula log(1+y) is finite for -1 < y < 0, so no clamping
    # is documented. y_true=-0.5, yhat=0: (ln 0.5 - 0)^2 = (ln 2)^2.
    expected = math.log(2.0) ** 2
    got = MeanSquaredLogError()(np.array([-0.5]), np.array([0.0]))
    assert float(got) == pytest.approx(expected, rel=1e-10)


def test_mean_squared_log_error__uniform_average_over_columns():
    # multioutput='uniform_average' (documented): average of per-column MSLE.
    y = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    yhat = np.array([[1.5, 2.0], [3.0, 5.0], [4.0, 6.0]])
    per_col = [_msle_formula(y[:, j], yhat[:, j]) for j in range(2)]
    got = MeanSquaredLogError(multioutput="uniform_average")(y, yhat)
    assert float(got) == pytest.approx(np.mean(per_col), rel=1e-10)


# ---------------------------------------------------------------------------
# psd_array_multitaper
# Sources: docstring (MNE): DPSS tapers (Slepian 1978, cited); returned freqs
# are the DFT frequencies in Hz; normalization='full' divides by the sampling
# rate in addition to the length normalization ("full" -> PSD / sfreq), per
# the normalization docstring. A linear estimator in x gives scaling x -> a x
# multiplying the PSD by a^2.
# ---------------------------------------------------------------------------

SFREQ = 100.0
N_TIMES = 1000


def _time():
    return np.arange(N_TIMES) / SFREQ


def test_psd_array_multitaper__frequency_grid_is_dft_grid():
    # Frequencies k * sfreq / n for k = 0..n/2 (rfft grid).
    x = np.random.default_rng(3).normal(size=N_TIMES)
    _, freqs = psd_array_multitaper(x, SFREQ)
    expected = np.arange(N_TIMES // 2 + 1) * SFREQ / N_TIMES
    np.testing.assert_allclose(freqs, expected, rtol=0, atol=1e-12)


def test_psd_array_multitaper__sinusoid_peak_at_its_frequency():
    # cos(2 pi * 10 t) on an exact bin (df = 0.1 Hz): the PSD peak is at 10 Hz.
    x = np.cos(2 * np.pi * 10.0 * _time())
    psd, freqs = psd_array_multitaper(x, SFREQ)
    assert freqs[np.argmax(psd)] == pytest.approx(10.0, abs=1e-12)


def test_psd_array_multitaper__power_scales_with_square_of_amplitude():
    # The multitaper estimator is quadratic in x: psd(a x) = a^2 psd(x).
    rng = np.random.default_rng(4)
    x = rng.normal(size=N_TIMES)
    psd1, _ = psd_array_multitaper(x, SFREQ)
    psd3, _ = psd_array_multitaper(3.0 * x, SFREQ)
    np.testing.assert_allclose(psd3, 9.0 * psd1, rtol=1e-10, atol=1e-14)


def test_psd_array_multitaper__full_normalization_divides_by_sampling_rate():
    # normalization='full' = 'length' normalization further divided by sfreq.
    x = np.random.default_rng(5).normal(size=N_TIMES)
    p_length, _ = psd_array_multitaper(x, SFREQ, normalization="length")
    p_full, _ = psd_array_multitaper(x, SFREQ, normalization="full")
    np.testing.assert_allclose(p_full, p_length / SFREQ, rtol=1e-12)


def test_psd_array_multitaper__remove_dc_removes_constant_offset():
    # A constant signal has no fluctuation: with remove_dc=True the PSD is zero;
    # with remove_dc=False it has power at 0 Hz.
    x = np.full(N_TIMES, 5.0)
    psd_removed, _ = psd_array_multitaper(x, SFREQ, remove_dc=True)
    psd_kept, freqs_kept = psd_array_multitaper(x, SFREQ, remove_dc=False)
    np.testing.assert_allclose(psd_removed, 0.0, atol=1e-20)
    assert freqs_kept[0] == pytest.approx(0.0, abs=1e-12)
    assert psd_kept[0] > 0.0


def test_psd_array_multitaper__power_is_nonnegative():
    # Power spectral density is nonnegative (it is a power, documented as 'power').
    x = np.random.default_rng(6).normal(size=N_TIMES)
    psd, _ = psd_array_multitaper(x, SFREQ)
    assert np.all(psd >= 0.0)


def test_psd_array_multitaper__leading_dimensions_are_preserved():
    # Docstring: all dimensions up to the last are the same as the input.
    x = np.random.default_rng(7).normal(size=(2, 3, N_TIMES))
    psd, freqs = psd_array_multitaper(x, SFREQ)
    assert psd.shape == (2, 3, N_TIMES // 2 + 1)
    assert freqs.shape == (N_TIMES // 2 + 1,)


def test_psd_array_multitaper__fmin_fmax_crop_grid():
    # Frequencies returned lie in [fmin, fmax] on the same 0.1 Hz grid.
    x = np.random.default_rng(8).normal(size=N_TIMES)
    psd, freqs = psd_array_multitaper(x, SFREQ, fmin=5.0, fmax=15.0)
    assert freqs.min() >= 5.0 - 1e-12
    assert freqs.max() <= 15.0 + 1e-12
    np.testing.assert_allclose(np.diff(freqs), 0.1, rtol=0, atol=1e-10)
    assert psd.shape[-1] == freqs.size


# ---------------------------------------------------------------------------
# cholesky_update
# Source: docstring formula: returns the Cholesky factor of L L^T + coef x x^T.
# Cholesky factor convention (lower triangular, positive diagonal) is unique.
# Hand values are from the rank-one update identity.
# ---------------------------------------------------------------------------


def test_cholesky_update__identity_factor_hand_value():
    # L = I, x = (1,0), coef=1: L L^T + x x^T = diag(2, 1); factor diag(sqrt2, 1).
    got = np.asarray(cholesky_update(np.eye(2), np.array([1.0, 0.0]), 1.0))
    np.testing.assert_allclose(got, np.diag([math.sqrt(2.0), 1.0]), rtol=1e-12, atol=1e-14)


def test_cholesky_update__diagonal_factor_hand_value():
    # L = diag(2,1), x = (0,1), coef=1: LL^T + xx^T = diag(4, 2); factor diag(2, sqrt2).
    got = np.asarray(
        cholesky_update(np.diag([2.0, 1.0]), np.array([0.0, 1.0]), 1.0)
    )
    np.testing.assert_allclose(got, np.diag([2.0, math.sqrt(2.0)]), rtol=1e-12, atol=1e-14)


def test_cholesky_update__reconstructs_updated_matrix():
    # Identity: L' L'^T = L L^T + coef x x^T, with L' lower triangular, diag > 0.
    rng = np.random.default_rng(9)
    a = rng.normal(size=(4, 4))
    L = np.linalg.cholesky(a @ a.T + 4 * np.eye(4))
    x = rng.normal(size=4)
    coef = 0.7
    Lp = np.asarray(cholesky_update(L, x, coef))
    np.testing.assert_allclose(Lp @ Lp.T, L @ L.T + coef * np.outer(x, x), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.triu(Lp, k=1), 0.0, atol=1e-12)
    assert np.all(np.diag(Lp) > 0.0)


def test_cholesky_update__zero_coefficient_returns_same_factor():
    # coef=0: L L^T unchanged, so the unique positive-diagonal factor is L.
    L = np.array([[2.0, 0.0], [0.5, 1.5]])
    got = np.asarray(cholesky_update(L, np.array([0.3, -0.8]), 0.0))
    np.testing.assert_allclose(got, L, rtol=1e-12, atol=1e-14)


def test_cholesky_update__negative_coefficient_downdate_hand_value():
    # L = diag(2,1), x=(1,0), coef=-1/2: LL^T - xx^T/2 = diag(3.5, 1); factor diag(sqrt3.5, 1).
    got = np.asarray(
        cholesky_update(np.diag([2.0, 1.0]), np.array([1.0, 0.0]), -0.5)
    )
    np.testing.assert_allclose(got, np.diag([math.sqrt(3.5), 1.0]), rtol=1e-12, atol=1e-14)


def test_cholesky_update__batched_matches_single_updates():
    # Batch over the leading axis must equal independent updates.
    rng = np.random.default_rng(10)
    L = np.stack([np.eye(3) * 2.0, np.eye(3) * 0.5 + np.tril(np.ones((3, 3)) * 0.1)])
    x = rng.normal(size=(2, 3))
    batch = np.asarray(cholesky_update(L, x, 1.0))
    for i in range(2):
        single = np.asarray(cholesky_update(L[i], x[i], 1.0))
        np.testing.assert_allclose(batch[i], single, rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios
# Source: riskfolio docstring cites d-Cajas (2021) for OWA weights of the CVaR
# range. The docstring does not fix the sign or ordering convention of the
# weights, so tests use constraints that hold under any such convention:
#  - weights are rank based, so they do not depend on the scale of returns;
#  - the CVaR range weights are c(alpha) - reversed(c(beta)) and c(.) each sum
#    to 1 (CVaR OWA weights sum to one), so the range weights sum to 0;
#  - for the hand example, CVaR weights are the standard discrete CVaR weights
#    w_i = min(p_i, max(0, alpha - cum_{j<i} p_j)) / alpha (CVaR = (1/alpha)
#    * integral of the worst alpha-quantile), in worst-first order.
# ---------------------------------------------------------------------------

X_ASC = np.array([-0.05, 0.01, 0.03])
P_ASC = np.array([0.5, 0.3, 0.2])


def test_owa_cvrg_scenarios__weights_sum_to_zero():
    # CVaR weight vectors each sum to 1 (sum of p covers both levels), so the
    # range weights c(alpha) - rev(c(beta)) sum to 0.
    w = np.asarray(owa_cvrg_scenarios(X_ASC, P_ASC, alpha=0.4, beta=0.2)).ravel()
    assert float(np.sum(w)) == pytest.approx(0.0, abs=1e-12)


def test_owa_cvrg_scenarios__hand_example_equal_levels():
    # alpha = beta = 0.4, probs (0.5, 0.3, 0.2). The worst scenario has p=0.5 >= 0.4,
    # so c(0.4) = (1, 0, 0) in worst-first order and w = c - rev(c) = (1, 0, -1).
    # The docstring does not state the sign or orientation, so both are allowed.
    w = np.asarray(owa_cvrg_scenarios(X_ASC, P_ASC, alpha=0.4, beta=0.4)).ravel()
    target = np.array([1.0, 0.0, -1.0])
    assert any(
        np.allclose(w, s * target, atol=1e-12) for s in (1.0, -1.0)
    ) or any(np.allclose(w, s * target[::-1], atol=1e-12) for s in (1.0, -1.0))


def test_owa_cvrg_scenarios__hand_example_unequal_levels_magnitudes():
    # alpha=0.4, beta=0.6. c(0.4) = (1, 0, 0). c(0.6): cum weights 0.5 then 0.1
    # of 0.6, so c(0.6) = (5/6, 1/6, 0). w = c(0.4) - rev(c(0.6)) = (1, -1/6, -5/6).
    # Orientation and sign are not fixed by the docstring, so accept the four
    # equivalent forms.
    w = np.asarray(owa_cvrg_scenarios(X_ASC, P_ASC, alpha=0.4, beta=0.6)).ravel()
    base = np.array([1.0, -1.0 / 6.0, -5.0 / 6.0])
    candidates = [base, -base, base[::-1], -base[::-1]]
    assert any(np.allclose(w, c, atol=1e-10) for c in candidates)


def test_owa_cvrg_scenarios__scale_invariant_in_returns():
    # OWA weights depend on the ranks and probabilities, not on the magnitudes.
    w1 = np.asarray(owa_cvrg_scenarios(X_ASC, P_ASC, alpha=0.4, beta=0.6)).ravel()
    w2 = np.asarray(owa_cvrg_scenarios(3.0 * X_ASC, P_ASC, alpha=0.4, beta=0.6)).ravel()
    np.testing.assert_allclose(w2, w1, rtol=1e-12, atol=1e-14)


def test_owa_cvrg_scenarios__beta_none_duplicates_alpha():
    # Docstring: "If None it duplicates alpha."
    w_none = np.asarray(owa_cvrg_scenarios(X_ASC, P_ASC, alpha=0.4)).ravel()
    w_same = np.asarray(owa_cvrg_scenarios(X_ASC, P_ASC, alpha=0.4, beta=0.4)).ravel()
    np.testing.assert_allclose(w_none, w_same, rtol=1e-12, atol=1e-14)


def test_owa_cvrg_scenarios__rejects_nonfinite_returns():
    # Docstring: "returns must not contain NaN or infinite values".
    with pytest.raises(ValueError):
        owa_cvrg_scenarios(np.array([0.01, np.nan, 0.03]), P_ASC)


def test_owa_cvrg_scenarios__rejects_probabilities_not_summing_to_one():
    # Docstring: "probs must sum one" (checked as sum <= 0.9999).
    with pytest.raises(ValueError):
        owa_cvrg_scenarios(X_ASC, np.array([0.2, 0.2, 0.1]))


# ---------------------------------------------------------------------------
# degree_days_below_approximation
# Source: docstring "Notes" piecewise formula (cites Spinoni et al. 2018), with
# thresh the threshold, tasmin, tasmax, tas daily statistics:
#   thresh > tasmax                  : thresh - tas
#   tasmax >= thresh > tas           : (thresh - tasmin)/2 - (tasmax - thresh)/4
#   tas >= thresh > tasmin           : (thresh - tasmin)/4
#   tasmin > thresh                  : 0
# Output: sum of the daily values over each resampling period.
# ---------------------------------------------------------------------------


def _dd_daily_reference(tmin, tmax, tas, thresh):
    if thresh > tmax:
        return thresh - tas
    if tmax >= thresh > tas:
        return (thresh - tmin) / 2.0 - (tmax - thresh) / 4.0
    if tas >= thresh > tmin:
        return (thresh - tmin) / 4.0
    if tmin > thresh:
        return 0.0
    raise AssertionError("tie not covered by the documented cases")


def _dd_frame(dates, tmin, tmax, tas):
    def da(v):
        return xr.DataArray(
            np.asarray(v, dtype=float),
            dims=("time",),
            coords={"time": dates},
            attrs={"units": "degC"},
        )

    return da(tmax), da(tmin), da(tas)


def _dd_pad(dates, tmin, tmax, tas, thresh):
    # Two zero-contribution days (tmin > thresh) so xclim can infer the daily frequency.
    pad_t = float(thresh) + 1.0
    dates = pd.date_range(dates[0], periods=len(dates) + 2, freq="D")
    tmin = list(tmin) + [pad_t, pad_t]
    tmax = list(tmax) + [pad_t + 1.0, pad_t + 1.0]
    tas = list(tas) + [pad_t + 0.5, pad_t + 0.5]
    return dates, tmin, tmax, tas


def test_degree_days_below_approximation__one_day_per_documented_branch():
    # thresh = 8 degC, four days, one per branch of the Notes formula:
    #   day1: thresh > tasmax (4): 8 - 3 = 5
    #   day2: tasmax 12 >= 8 > tas 6: (8-0)/2 - (12-8)/4 = 3
    #   day3: tas 9 >= 8 > tasmin 4: (8-4)/4 = 1
    #   day4: tasmin 9 > 8: 0
    # Sum = 9.
    dates = pd.date_range("2000-01-01", periods=4, freq="D")
    tmax, tmin, tas = _dd_frame(
        dates, tmin=[2.0, 0.0, 4.0, 9.0], tmax=[4.0, 12.0, 12.0, 12.0], tas=[3.0, 6.0, 9.0, 10.0]
    )
    got = degree_days_below_approximation(
        tasmax=tmax, tasmin=tmin, tas=tas, thresh="8 degC", freq="YS"
    )
    assert float(np.asarray(got.values).ravel()[0]) == pytest.approx(9.0, rel=1e-10)


def test_degree_days_below_approximation__tmax_equal_thresh_uses_branch_two():
    # Notes: branch 2 is "tasmax >= thresh > tas". With tasmax == thresh == 10 and
    # tas=4, the documented value is (10 - 0)/2 - (10 - 10)/4 = 5.
    dates, tmin_l, tmax_l, tas_l = _dd_pad(
        pd.date_range("2000-01-01", periods=1, freq="D"), [0.0], [10.0], [4.0], 10.0
    )
    tmax, tmin, tas = _dd_frame(dates, tmin=tmin_l, tmax=tmax_l, tas=tas_l)
    got = degree_days_below_approximation(
        tasmax=tmax, tasmin=tmin, tas=tas, thresh="10 degC", freq="YS"
    )
    assert float(np.asarray(got.values).ravel()[0]) == pytest.approx(5.0, rel=1e-10)


def test_degree_days_below_approximation__tas_equal_thresh_uses_branch_three():
    # Notes: branch 3 is "tas >= thresh > tasmin". With tas == thresh == 10,
    # tasmin=0, tasmax=12, the documented value is (10 - 0)/4 = 2.5.
    dates, tmin_l, tmax_l, tas_l = _dd_pad(
        pd.date_range("2000-01-01", periods=1, freq="D"), [0.0], [12.0], [10.0], 10.0
    )
    tmax, tmin, tas = _dd_frame(dates, tmin=tmin_l, tmax=tmax_l, tas=tas_l)
    got = degree_days_below_approximation(
        tasmax=tmax, tasmin=tmin, tas=tas, thresh="10 degC", freq="YS"
    )
    assert float(np.asarray(got.values).ravel()[0]) == pytest.approx(2.5, rel=1e-10)


def test_degree_days_below_approximation__matches_documented_piecewise_formula():
    # Random days, no ties, compared with the documented piecewise reference.
    rng = np.random.default_rng(11)
    n = 40
    tmin = rng.uniform(-5, 15, n)
    tmax = tmin + rng.uniform(0.5, 12, n)
    tas = tmin + (tmax - tmin) * rng.uniform(0.05, 0.95, n)
    thresh = 8.0
    dates = pd.date_range("2000-01-01", periods=n, freq="D")
    tmax_da, tmin_da, tas_da = _dd_frame(dates, tmin, tmax, tas)
    got = degree_days_below_approximation(
        tasmax=tmax_da, tasmin=tmin_da, tas=tas_da, thresh=f"{thresh} degC", freq="YS"
    )
    expected = sum(
        _dd_daily_reference(a, b, c, thresh) for a, b, c in zip(tmin, tmax, tas)
    )
    assert float(np.asarray(got.values).ravel()[0]) == pytest.approx(expected, rel=1e-9)


def test_degree_days_below_approximation__resampling_sums_each_period():
    # Two months, with the same daily pattern (9 degC-days per month as above).
    jan = pd.date_range("2000-01-01", periods=4, freq="D")
    feb = pd.date_range("2000-02-01", periods=4, freq="D")
    dates = jan.append(feb)
    pattern_tmin = [2.0, 0.0, 4.0, 9.0]
    pattern_tmax = [4.0, 12.0, 12.0, 12.0]
    pattern_tas = [3.0, 6.0, 9.0, 10.0]
    tmax, tmin, tas = _dd_frame(
        dates,
        tmin=pattern_tmin * 2,
        tmax=pattern_tmax * 2,
        tas=pattern_tas * 2,
    )
    got = degree_days_below_approximation(
        tasmax=tmax, tasmin=tmin, tas=tas, thresh="8 degC", freq="MS"
    )
    np.testing.assert_allclose(np.asarray(got.values).ravel(), [9.0, 9.0], rtol=1e-10)
