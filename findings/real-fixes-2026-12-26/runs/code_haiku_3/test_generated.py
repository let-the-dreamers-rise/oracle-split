"""Unit tests for 13 functions from third-party packages in /tmp/rf/venv.

Each test is named test_<label>__<what it checks>. Expected values come from
closed forms, brute-force references written in this file, or the formulas
given in each function's documentation. Tests that fail do so because the
library output disagrees with that reference; see the report for details.
"""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import xarray as xr  # noqa: E402
from scipy import special, stats  # noqa: E402

import scoringrules as sr  # noqa: E402
from skbio.diversity.alpha import chao1_ci  # noqa: E402
from chemicals.utils import mixing_power  # noqa: E402
import scikit_posthocs as sp  # noqa: E402  (aliased so pytest does not collect test_osrt)
from scipy.stats import invwishart, yulesimon  # noqa: E402
from sktime.performance_metrics.forecasting import MeanSquaredLogError  # noqa: E402
from mne.time_frequency import psd_array_multitaper  # noqa: E402
from numpyro.distributions.util import cholesky_update  # noqa: E402
from riskfolio import owa_cvrg_scenarios  # noqa: E402
from xclim.compute import degree_days_below_approximation  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


# ---------------------------------------------------------------------------
# weighted_interval_score (scoringrules)
# ---------------------------------------------------------------------------

def _is_ref(y, lo, up, a):
    """Interval score for a central PI with non-coverage level a."""
    return (up - lo) + (2.0 / a) * max(lo - y, 0.0) + (2.0 / a) * max(y - up, 0.0)


def _wis_ref(y, med, lo, up, alpha, w0=0.5, wk=None):
    """Bracher et al. (2022) WIS: (w0*|y-m| + sum_k w_k IS_k) / (K + 1/2)."""
    alpha = np.asarray(alpha, dtype=float)
    K = alpha.size
    if wk is None:
        wk = alpha / 2.0
    total = w0 * abs(y - med)
    for k in range(K):
        total += wk[k] * _is_ref(y, lo[k], up[k], alpha[k])
    return total / (K + 0.5)


def test_weighted_interval_score__matches_reference_with_median_weight_zero():
    # With w_median=0 the median term drops out, so the library must equal the
    # interval-only part of the Bracher formula, here for two intervals.
    y, med = 1.0, 2.0
    lo = np.array([0.5, 1.0])
    up = np.array([3.0, 4.0])
    alpha = np.array([0.2, 0.5])
    got = sr.weighted_interval_score(y, med, lo, up, alpha, w_median=0.0)
    want = _wis_ref(y, med, lo, up, alpha, w0=0.0)
    assert np.isclose(got, want, rtol=1e-12)


def test_weighted_interval_score__observation_above_upper_penalised():
    # Single interval, observation above the upper bound, explicit weights.
    # IS = (u - l) + (2/alpha)(y - u) = 2 + 10*(5 - 4) = 12; WIS = 1*IS / 1.5 = 8.
    got = sr.weighted_interval_score(
        5.0, 0.0, np.array([2.0]), np.array([4.0]), np.array([0.2]),
        w_median=0.0, w_alpha=np.array([1.0]),
    )
    assert np.isclose(got, 12.0 / 1.5, rtol=1e-12)


def test_weighted_interval_score__observation_below_lower_penalised():
    # Observation below the lower bound: IS = (u - l) + (2/alpha)(l - y) = 2 + 10 = 12.
    got = sr.weighted_interval_score(
        1.0, 0.0, np.array([2.0]), np.array([4.0]), np.array([0.2]),
        w_median=0.0, w_alpha=np.array([1.0]),
    )
    assert np.isclose(got, 12.0 / 1.5, rtol=1e-12)


def test_weighted_interval_score__observation_inside_interval_has_no_penalty():
    # Inside the interval the score is just the width (no penalty term).
    got = sr.weighted_interval_score(
        3.0, 0.0, np.array([2.0]), np.array([4.0]), np.array([0.2]),
        w_median=0.0, w_alpha=np.array([1.0]),
    )
    assert np.isclose(got, 2.0 / 1.5, rtol=1e-12)


def test_weighted_interval_score__default_alpha_weights_are_alpha_over_two():
    # Default w_alpha is alpha/2 in the implementation; compare with explicit values.
    y, med = 1.0, 0.0
    lo = np.array([0.5, 1.0])
    up = np.array([3.0, 4.0])
    alpha = np.array([0.2, 0.5])
    default = sr.weighted_interval_score(y, med, lo, up, alpha, w_median=0.0)
    explicit = sr.weighted_interval_score(
        y, med, lo, up, alpha, w_median=0.0, w_alpha=alpha / 2.0
    )
    assert np.isclose(default, explicit, rtol=1e-12)


def test_weighted_interval_score__batch_shape_is_preserved():
    obs = np.array([1.0, 5.0])
    med = np.zeros(2)
    lo = np.array([[0.5, 1.0], [1.0, 3.0]])
    up = np.array([[3.0, 4.0], [6.0, 7.0]])
    alpha = np.array([0.2, 0.5])
    got = sr.weighted_interval_score(obs, med, lo, up, alpha, w_median=0.0)
    assert np.shape(got) == (2,)
    for i in range(2):
        want = _wis_ref(obs[i], med[i], lo[i], up[i], alpha, w0=0.0)
        assert np.isclose(got[i], want, rtol=1e-12)


def test_weighted_interval_score__median_term_uses_absolute_error():
    # Bracher: the median term is w0 * |y - m|. Here y=1, m=2 so the term is 0.5.
    # Reference WIS = (0.5*1 + 0.1*2.5 + 0.25*3) / 2.5 = 0.6.
    # The library currently adds w0 * m (the raw median), giving 0.8.
    y, med = 1.0, 2.0
    lo = np.array([0.5, 1.0])
    up = np.array([3.0, 4.0])
    alpha = np.array([0.2, 0.5])
    got = sr.weighted_interval_score(y, med, lo, up, alpha)
    want = _wis_ref(y, med, lo, up, alpha)
    assert np.isclose(want, 0.6)
    assert np.isclose(got, want, rtol=1e-12)


def test_weighted_interval_score__perfect_median_adds_no_penalty():
    # If the observation equals the median, the median term must vanish.
    y = med = 3.0
    lo = np.array([2.0, 2.5])
    up = np.array([4.0, 3.5])
    alpha = np.array([0.2, 0.5])
    got = sr.weighted_interval_score(y, med, lo, up, alpha)
    want = _wis_ref(y, med, lo, up, alpha)
    assert np.isclose(got, want, rtol=1e-12)


# ---------------------------------------------------------------------------
# error_spread_score (scoringrules)
# ---------------------------------------------------------------------------

def _ess_ref(obs, fct):
    """Formula as implemented: (s^2 - e^2 - e*s*g)^2 with e = mean - obs."""
    M = fct.shape[-1]
    m = fct.mean()
    s = np.sqrt(np.sum((fct - m) ** 2) / (M - 1))
    g = np.sum(((fct - m) / s) ** 3) / ((M - 1) * (M - 2))
    e = m - obs
    return (s**2 - e**2 - e * s * g) ** 2


@pytest.mark.parametrize("M", [3, 5, 8])
def test_error_spread_score__matches_formula_reference(M):
    rng = np.random.default_rng(M)
    fct = rng.normal(size=M)
    obs = 0.3
    got = sr.error_spread_score(np.array(obs), fct)
    assert np.isclose(float(got), _ess_ref(obs, fct), rtol=1e-10)


def test_error_spread_score__ensemble_permutation_invariant():
    rng = np.random.default_rng(10)
    fct = rng.normal(size=(4, 6))
    obs = rng.normal(size=4)
    perm = rng.permutation(6)
    a = sr.error_spread_score(obs, fct)
    b = sr.error_spread_score(obs, fct[:, perm])
    assert np.allclose(a, b, rtol=1e-12)


def test_error_spread_score__shift_invariant():
    rng = np.random.default_rng(11)
    fct = rng.normal(size=(3, 5))
    obs = rng.normal(size=3)
    c = 7.5
    a = sr.error_spread_score(obs, fct)
    b = sr.error_spread_score(obs + c, fct + c)
    assert np.allclose(a, b, rtol=1e-9)


def test_error_spread_score__scales_with_fourth_power():
    # Scaling obs and fct by a scales s, e and s*g by a, so the squared
    # expression scales by a^2 and the score by a^4.
    rng = np.random.default_rng(12)
    fct = rng.normal(size=5)
    obs = 0.4
    a = 2.5
    base = float(sr.error_spread_score(np.array(obs), fct))
    scaled = float(sr.error_spread_score(np.array(a * obs), a * fct))
    assert np.isclose(scaled, a**4 * base, rtol=1e-9)


def test_error_spread_score__nonnegative_and_axis_argument():
    rng = np.random.default_rng(13)
    fct = rng.normal(size=(4, 7))
    obs = rng.normal(size=4)
    last = sr.error_spread_score(obs, fct, m_axis=-1)
    assert np.all(np.asarray(last) >= 0)
    first = sr.error_spread_score(obs, fct.T, m_axis=0)
    assert np.allclose(last, first, rtol=1e-12)


# ---------------------------------------------------------------------------
# crps_hypergeometric (scoringrules)
# ---------------------------------------------------------------------------

def _crps_hyper_energy(y, m, n, k):
    """Energy form: E|X - y| - 0.5 E|X - X'| for X ~ Hypergeometric(m, n, k)."""
    dist = stats.hypergeom(m + n, m, k)
    xs = np.arange(max(0, k - n), min(k, m) + 1)
    p = dist.pmf(xs)
    e1 = np.sum(p * np.abs(xs - y))
    e2 = np.sum(p[:, None] * p[None, :] * np.abs(xs[:, None] - xs[None, :]))
    return e1 - 0.5 * e2


@pytest.mark.parametrize(
    "y, m, n, k",
    [
        (5, 7, 13, 12),
        (3, 2, 4, 2),
        (2, 3, 4, 3),
        (4, 5, 5, 6),
        (10, 4, 6, 8),
        (1, 1, 1, 1),
    ],
)
def test_crps_hypergeometric__matches_energy_form_when_support_within_n(y, m, n, k):
    got = sr.crps_hypergeometric(y, m, n, k)
    assert np.isclose(float(got), _crps_hyper_energy(y, m, n, k), rtol=1e-9)


@pytest.mark.parametrize("y, m, n, k", [(0, 3, 2, 4), (0, 5, 1, 3), (2, 4, 1, 4)])
def test_crps_hypergeometric__matches_energy_form_when_support_exceeds_n(y, m, n, k):
    # The docstring formula sums x from 0 to n. When min(k, m) > n the upper
    # part of the support is dropped; e.g. (y=0, m=5, n=1, k=3) returns 0.0
    # where the energy form gives 2.25.
    got = sr.crps_hypergeometric(y, m, n, k)
    assert np.isclose(float(got), _crps_hyper_energy(y, m, n, k), rtol=1e-9)


def test_crps_hypergeometric__degenerate_m_zero_is_absolute_error():
    # m=0 means the distribution is a point mass at 0, so CRPS = |y - 0|.
    assert np.isclose(float(sr.crps_hypergeometric(4, 0, 5, 3)), 4.0)
    assert np.isclose(float(sr.crps_hypergeometric(0, 0, 5, 3)), 0.0)


def test_crps_hypergeometric__observation_above_support_matches_energy_form():
    # y above the whole support: CRPS = (y - E[X]) - 0.5 E|X - X'| with E[X] = k*m/(m+n).
    y, m, n, k = 8, 3, 4, 3
    mean = k * m / (m + n)
    dist = stats.hypergeom(m + n, m, k)
    xs = np.arange(max(0, k - n), min(k, m) + 1)
    p = dist.pmf(xs)
    spread = np.sum(p[:, None] * p[None, :] * np.abs(xs[:, None] - xs[None, :]))
    expected = (y - mean) - 0.5 * spread
    assert np.isclose(float(sr.crps_hypergeometric(y, m, n, k)), expected, rtol=1e-9)


def test_crps_hypergeometric__full_draw_support_is_point_mass():
    # k = m + n draws everything, so X is the fixed value m; CRPS = |y - m|.
    got = sr.crps_hypergeometric(2, 3, 4, 7)
    assert np.isclose(float(got), abs(2 - 3), rtol=1e-9)


# ---------------------------------------------------------------------------
# chao1_ci (skbio)
# ---------------------------------------------------------------------------

def _chao1_ref(counts, bias_corrected, z=1.96):
    """EstimateS equations: point estimate, variance (eq 5/6), CI (eq 13)."""
    counts = np.asarray(counts)
    counts = counts[counts > 0]
    S = counts.size
    F1 = int(np.sum(counts == 1))
    F2 = int(np.sum(counts == 2))
    if bias_corrected or F2 == 0:
        chao = S + F1 * (F1 - 1) / (2.0 * (F2 + 1))
        s, d = F1, F2
        var = (
            s * (s - 1) / (2 * (d + 1))
            + s * (2 * s - 1) ** 2 / (4 * (d + 1) ** 2)
            + s**2 * d * (s - 1) ** 2 / (4 * (d + 1) ** 4)
        )
    else:
        chao = S + F1**2 / (2.0 * F2)
        r = F1 / F2
        var = F2 * (0.5 * r**2 + r**3 + 0.24 * r**4)
    T = chao - S
    K = math.exp(z * math.sqrt(math.log(1 + var / T**2)))
    return S + T / K, S + T * K


COUNTS_MIXED = [1, 1, 2, 3, 5, 4]  # F1=2, F2=1


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__matches_estimates_reference(bias_corrected):
    got = chao1_ci(COUNTS_MIXED, bias_corrected=bias_corrected)
    want = _chao1_ref(COUNTS_MIXED, bias_corrected)
    assert np.allclose(got, want, rtol=1e-6)


def test_chao1_ci__bias_corrected_and_uncorrected_differ_with_singletons_and_doubletons():
    lo_b, hi_b = chao1_ci(COUNTS_MIXED, bias_corrected=True)
    lo_u, hi_u = chao1_ci(COUNTS_MIXED, bias_corrected=False)
    assert not np.isclose(lo_b, lo_u)
    assert not np.isclose(hi_b, hi_u)


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__lower_bound_is_at_least_observed_richness(bias_corrected):
    counts = [1, 1, 2, 3, 5, 4]
    lo, hi = chao1_ci(counts, bias_corrected=bias_corrected)
    assert lo >= len(counts) - 1e-12
    assert hi >= lo


def test_chao1_ci__no_singletons_lower_bound_equals_observed():
    # With no singletons the EstimateS lower bound collapses to S_obs.
    counts = [2, 2, 3, 5]
    lo, hi = chao1_ci(counts)
    assert np.isclose(lo, 4.0)
    assert hi > lo


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__interval_brackets_point_estimate(bias_corrected):
    counts = COUNTS_MIXED
    S = len(counts)
    F1, F2 = 2, 1
    point = S + (F1 * (F1 - 1) / (2 * (F2 + 1)) if bias_corrected else F1**2 / (2 * F2))
    lo, hi = chao1_ci(counts, bias_corrected=bias_corrected)
    assert lo <= point <= hi


def test_chao1_ci__larger_zscore_widens_interval():
    lo95, hi95 = chao1_ci(COUNTS_MIXED, zscore=1.96)
    lo99, hi99 = chao1_ci(COUNTS_MIXED, zscore=2.576)
    assert lo99 <= lo95
    assert hi99 >= hi95


# ---------------------------------------------------------------------------
# mixing_power (chemicals)
# ---------------------------------------------------------------------------

def _mix_ref(fracs, props, r):
    """Power-law mixing: (sum z_i p_i^r)^(1/r)."""
    s = sum(z * p**r for z, p in zip(fracs, props))
    return s ** (1.0 / r)


FRACS = [0.3, 0.7]
PROPS = [2.0, 5.0]


@pytest.mark.parametrize("r", [-1, 1, 2, 3])
def test_mixing_power__matches_power_law_reference(r):
    got = mixing_power(FRACS, PROPS, r)
    assert np.isclose(got, _mix_ref(FRACS, PROPS, r), rtol=1e-12)


def test_mixing_power__r_one_is_linear_average():
    assert np.isclose(mixing_power(FRACS, PROPS, 1), 0.3 * 2.0 + 0.7 * 5.0)


def test_mixing_power__r_minus_one_is_harmonic_average():
    assert np.isclose(mixing_power(FRACS, PROPS, -1), 1.0 / (0.3 / 2.0 + 0.7 / 5.0))


@pytest.mark.parametrize("r", [-1, 1, 2, 3])
def test_mixing_power__identical_components_return_property(r):
    assert np.isclose(mixing_power([0.25, 0.75], [4.0, 4.0], r), 4.0, rtol=1e-12)


def test_mixing_power__r_1p5_matches_power_law_reference():
    # r=1.5 has its own branch in the implementation. Reference:
    # (0.3*2^1.5 + 0.7*5^1.5)^(1/1.5) ~= 4.22. The library returns ~7.05,
    # which corresponds to summing p^2 instead of p^1.5.
    got = mixing_power(FRACS, PROPS, 1.5)
    assert np.isclose(got, _mix_ref(FRACS, PROPS, 1.5), rtol=1e-12)


# ---------------------------------------------------------------------------
# osrt (scikit_posthocs.test_osrt)
# ---------------------------------------------------------------------------

def _osrt_ref(groups):
    """Pairwise studentised range with pooled SD, as in Hayter's statistic."""
    k = len(groups)
    ns = np.array([len(g) for g in groups], dtype=float)
    means = np.array([np.mean(g) for g in groups])
    N = ns.sum()
    df = N - k
    sse = sum(np.sum((np.asarray(g) - np.mean(g)) ** 2) for g in groups)
    sigma = math.sqrt(sse / df)
    stat = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            q = abs(means[j] - means[i]) / (
                sigma * math.sqrt((1.0 / ns[i] + 1.0 / ns[j]) / 2.0)
            )
            stat = max(stat, q)
    pval = stats.studentized_range.sf(stat, k, df)
    return pval, stat, int(df)


INCREASING = [[1.0, 1.2, 0.9, 1.1], [4.9, 5.2, 5.0, 4.8], [9.1, 8.8, 9.0, 9.2]]
DECREASING = [list(reversed(g)) for g in reversed(INCREASING)]


def test_osrt__increasing_means_match_reference():
    p, stat, df = sp.test_osrt(INCREASING)
    p_ref, stat_ref, df_ref = _osrt_ref(INCREASING)
    assert np.isclose(stat, stat_ref, rtol=1e-9)
    assert np.isclose(p, p_ref, rtol=1e-6, atol=1e-12)
    assert df == df_ref


def test_osrt__decreasing_means_match_reference():
    p, stat, df = sp.test_osrt(DECREASING)
    p_ref, stat_ref, df_ref = _osrt_ref(DECREASING)
    assert np.isclose(stat, stat_ref, rtol=1e-9)
    assert np.isclose(p, p_ref, rtol=1e-6, atol=1e-12)
    assert df == df_ref


def test_osrt__clear_trend_gives_small_p_value():
    p, _, _ = sp.test_osrt(INCREASING)
    assert p < 0.001


def test_osrt__returns_pvalue_statistic_and_df_types():
    p, stat, df = sp.test_osrt(INCREASING)
    assert 0.0 <= p <= 1.0
    assert stat > 0
    assert df == sum(len(g) for g in INCREASING) - len(INCREASING)


def test_osrt__decreasing_means_are_not_evidence_for_increasing_alternative():
    # Hayter's test is one-sided against an ordered alternative (means
    # increasing in group order). Decreasing means do not support that
    # alternative, so p should not be small. The implementation uses the
    # absolute difference over all pairs, so the decreasing case currently
    # gives the same small p-value as the increasing one.
    p_dec, _, _ = sp.test_osrt(DECREASING)
    assert p_dec > 0.5


# ---------------------------------------------------------------------------
# invwishart_entropy (scipy.stats.invwishart.entropy)
# ---------------------------------------------------------------------------

def test_invwishart_entropy__dimension_one_matches_inverse_gamma_closed_form():
    # d=1 inverse Wishart is inverse-gamma(shape=df/2, scale=psi/2).
    # Entropy: a + ln(b*Gamma(a)) - (1+a)*digamma(a).
    df, psi = 4.0, 1.0
    a, b = df / 2.0, psi / 2.0
    want = a + math.log(b * special.gamma(a)) - (1 + a) * special.digamma(a)
    got = invwishart.entropy(df=df, scale=np.array([[psi]]))
    assert np.isclose(got, want, rtol=1e-10)


@pytest.mark.parametrize("d, df", [(1, 4.0), (2, 5.0), (3, 6.0)])
def test_invwishart_entropy__matches_monte_carlo_estimate(d, df):
    # Entropy = -E[log p(X)]. Estimate by sampling; tolerance covers MC error.
    scale = np.eye(d) + 0.2 * np.ones((d, d))
    rng = np.random.default_rng(100 + d)
    samples = np.asarray(
        invwishart.rvs(df=df, scale=scale, size=200_000, random_state=rng)
    ).reshape(-1, d, d)
    # scipy expects matrices stacked on the last axis for vectorised logpdf
    logp = invwishart.logpdf(np.transpose(samples, (1, 2, 0)), df=df, scale=scale)
    mc = -np.mean(logp)
    got = invwishart.entropy(df=df, scale=scale)
    assert np.isclose(got, mc, atol=0.03)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_invwishart_entropy__scaling_scale_matrix_shifts_by_log_determinant_of_scaling(d):
    # Y = c X for symmetric d x d X: Jacobian gives H(Y) = H(X) + d(d+1)/2 * ln c.
    c = 3.0
    df = d + 3.0
    scale = np.eye(d)
    h0 = invwishart.entropy(df=df, scale=scale)
    h1 = invwishart.entropy(df=df, scale=c * scale)
    assert np.isclose(h1 - h0, d * (d + 1) / 2 * math.log(c), rtol=1e-10)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_invwishart_entropy__finite_for_valid_df(d):
    got = invwishart.entropy(df=d + 2.0, scale=np.eye(d))
    assert np.isfinite(got)


# ---------------------------------------------------------------------------
# yulesimon_cdf (scipy.stats.yulesimon.cdf)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("x", [0, 1, 2, 3, 5])
def test_yulesimon_cdf__integer_x_equals_sum_of_pmf(x):
    alpha = 1.5
    ks = np.arange(1, x + 1)
    want = float(np.sum(yulesimon.pmf(ks, alpha))) if x > 0 else 0.0
    got = yulesimon.cdf(x, alpha)
    assert np.isclose(got, want, rtol=1e-10, atol=1e-14)


def test_yulesimon_cdf__integer_x_matches_closed_form():
    # The implementation's closed form is 1 - x * B(x, alpha + 1).
    alpha = 1.5
    for x in [1, 2, 4]:
        want = 1.0 - x * special.beta(x, alpha + 1)
        assert np.isclose(yulesimon.cdf(x, alpha), want, rtol=1e-12)


def test_yulesimon_cdf__non_integer_x_equals_cdf_of_floor():
    # For a discrete distribution P(X <= 2.5) = P(X <= 2). scipy 1.18.1 does not
    # floor x in rv_discrete.cdf, so the continuous extension is returned.
    alpha = 1.5
    assert np.isclose(yulesimon.cdf(2.5, alpha), yulesimon.cdf(2.0, alpha), rtol=1e-12)
    assert np.isclose(yulesimon.cdf(2.7, alpha), yulesimon.cdf(2.0, alpha), rtol=1e-12)


def test_yulesimon_cdf__non_integer_x_lies_between_neighbouring_integers():
    alpha = 1.5
    for x in [2.2, 2.5, 2.9]:
        lo = yulesimon.cdf(2, alpha)
        hi = yulesimon.cdf(3, alpha)
        assert lo <= yulesimon.cdf(x, alpha) <= hi


def test_yulesimon_cdf__below_support_is_zero_and_tends_to_one():
    alpha = 1.5
    assert yulesimon.cdf(-0.5, alpha) == 0.0
    assert yulesimon.cdf(1e6, alpha) > 0.999


# ---------------------------------------------------------------------------
# mean_squared_log_error (sktime MeanSquaredLogError)
# ---------------------------------------------------------------------------

Y_TRUE = pd.Series([1.0, 2.0, 3.0])
Y_PRED = pd.Series([1.0, 2.0, 4.0])


def test_mean_squared_log_error__square_root_false_matches_reference():
    got = MeanSquaredLogError(square_root=False)(Y_TRUE, Y_PRED)
    want = np.mean((np.log1p(Y_TRUE) - np.log1p(Y_PRED)) ** 2)
    assert np.isclose(got, want, rtol=1e-10)


def test_mean_squared_log_error__square_root_true_is_sqrt_of_msle():
    msle = MeanSquaredLogError(square_root=False)(Y_TRUE, Y_PRED)
    rmsle = MeanSquaredLogError(square_root=True)(Y_TRUE, Y_PRED)
    assert np.isclose(rmsle, math.sqrt(msle), rtol=1e-10)


def test_mean_squared_log_error__perfect_prediction_is_zero():
    got = MeanSquaredLogError(square_root=False)(Y_TRUE, Y_TRUE)
    assert np.isclose(got, 0.0)


def test_mean_squared_log_error__by_index_gives_per_point_squared_log_errors():
    per_point = MeanSquaredLogError(by_index=True)(Y_TRUE, Y_PRED)
    want = (np.log1p(Y_TRUE) - np.log1p(Y_PRED)) ** 2
    assert np.allclose(np.asarray(per_point).ravel(), np.asarray(want).ravel(), rtol=1e-10)


def test_mean_squared_log_error__negative_values_are_clipped_to_zero():
    y_true = pd.Series([-1.0, 2.0])
    y_pred = pd.Series([0.0, 2.0])
    got = MeanSquaredLogError(square_root=False)(y_true, y_pred)
    assert np.isclose(got, 0.0)


def test_mean_squared_log_error__raw_values_multioutput_per_column():
    y_true = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]})
    y_pred = pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [2.0, 4.0, 8.0]})
    got = MeanSquaredLogError(multioutput="raw_values")(y_true, y_pred)
    want_a = np.mean((np.log1p(y_true["a"]) - np.log1p(y_pred["a"])) ** 2)
    want_b = np.mean((np.log1p(y_true["b"]) - np.log1p(y_pred["b"])) ** 2)
    assert np.allclose(np.asarray(got).ravel(), [want_a, want_b], rtol=1e-10)


# ---------------------------------------------------------------------------
# psd_array_multitaper (mne)
# ---------------------------------------------------------------------------

SF = 128.0
N_TIMES = 512


def _signal(shape=(2, 3), seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape + (N_TIMES,))


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__power_output_shape_and_nonnegative(normalization):
    x = _signal()
    psd, freqs = psd_array_multitaper(x, SF, output="power", normalization=normalization, verbose=False)
    assert psd.shape == (2, 3, N_TIMES // 2 + 1)
    assert freqs.shape == (N_TIMES // 2 + 1,)
    assert np.all(psd >= 0)


def test_psd_array_multitaper__frequency_resolution_is_sfreq_over_n():
    x = _signal()
    _, freqs = psd_array_multitaper(x, SF, output="power", verbose=False)
    assert np.isclose(freqs[1] - freqs[0], SF / N_TIMES)
    assert np.isclose(freqs[0], 0.0)


@pytest.mark.parametrize("output", ["power", "complex"])
def test_psd_array_multitaper__output_kind_returns_expected_dtype(output):
    x = _signal()
    result = psd_array_multitaper(x, SF, output=output, verbose=False)
    if output == "power":
        assert np.isrealobj(result[0])
    else:
        assert np.iscomplexobj(result[0])


def test_psd_array_multitaper__full_normalization_is_length_divided_by_sfreq():
    x = _signal()
    p_len, _ = psd_array_multitaper(x, SF, output="power", normalization="length", verbose=False)
    p_full, _ = psd_array_multitaper(x, SF, output="power", normalization="full", verbose=False)
    assert np.allclose(p_full, p_len / SF, rtol=1e-12)


def test_psd_array_multitaper__full_normalization_integrates_to_variance():
    # Parseval: with 'full' normalization the PSD integrates to the signal variance.
    rng = np.random.default_rng(3)
    n, sf = 4096, 100.0
    x = rng.standard_normal(n)
    psd, freqs = psd_array_multitaper(x, sf, output="power", normalization="full", verbose=False)
    df = freqs[1] - freqs[0]
    assert np.isclose(psd.sum() * df, x.var(), rtol=0.05)


def test_psd_array_multitaper__length_normalization_integrates_to_sfreq_times_variance():
    rng = np.random.default_rng(4)
    n, sf = 4096, 100.0
    x = rng.standard_normal(n)
    psd, freqs = psd_array_multitaper(x, sf, output="power", normalization="length", verbose=False)
    df = freqs[1] - freqs[0]
    assert np.isclose(psd.sum() * df, sf * x.var(), rtol=0.05)


def test_psd_array_multitaper__sinusoid_peaks_at_its_frequency():
    sf, n = 100.0, 4096
    t = np.arange(n) / sf
    x = np.sin(2 * np.pi * 10.0 * t)
    psd, freqs = psd_array_multitaper(x, sf, output="power", normalization="full", verbose=False)
    assert abs(freqs[np.argmax(psd)] - 10.0) < 0.1


def test_psd_array_multitaper__power_is_proportional_to_weighted_complex_spectra():
    # The power output equals a fixed constant times sum_k w_k^2 |c_k|^2 over
    # tapers, with the same constant at every frequency.
    x = _signal(shape=(3,), seed=5)
    p, f_p = psd_array_multitaper(x, SF, output="power", normalization="full", verbose=False)
    c, f_c, w = psd_array_multitaper(x, SF, output="complex", normalization="full", verbose=False)
    assert np.allclose(f_p, f_c)
    recon = np.sum(np.abs(c) ** 2 * w**2, axis=-2)
    ratio = recon / p
    assert np.allclose(ratio, ratio.ravel()[0], rtol=1e-9)


# ---------------------------------------------------------------------------
# cholesky_update (numpyro)
# ---------------------------------------------------------------------------

def _spd_from_chol(L):
    return L @ L.T


def _chol_target(L, x, coef):
    return np.linalg.cholesky(_spd_from_chol(L) + coef * np.outer(x, x))


L2 = np.array([[2.0, 0.0], [1.0, 3.0]])
X2 = np.array([0.5, -1.0])
L3 = np.array([[1.5, 0.0, 0.0], [0.3, 2.0, 0.0], [-0.4, 0.2, 1.2]])
X3 = np.array([0.7, -0.3, 0.5])


def test_cholesky_update__zero_coef_returns_input_factor():
    got = np.asarray(cholesky_update(jnp.array(L3), jnp.array(X3), 0.0))
    assert np.allclose(got, L3, atol=1e-10)


def test_cholesky_update__output_is_lower_triangular():
    got = np.asarray(cholesky_update(jnp.array(L3), jnp.array(X3), 1.0))
    assert np.allclose(np.triu(got, 1), 0.0)


def test_cholesky_update__1x1_matches_scalar_update():
    L = np.array([[2.0]])
    x = np.array([1.0])
    got = np.asarray(cholesky_update(jnp.array(L), jnp.array(x), 3.0))
    assert np.isclose(got[0, 0], math.sqrt(4.0 + 3.0), rtol=1e-10)


@pytest.mark.parametrize("coef", [0.5, 1.0, 2.0])
def test_cholesky_update__2x2_axis_vector_matches_direct_cholesky(coef):
    x = np.array([1.0, 0.0])
    got = np.asarray(cholesky_update(jnp.array(L2), jnp.array(x), coef))
    assert np.allclose(got, _chol_target(L2, x, coef), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("coef", [0.5, 1.0, 2.0])
def test_cholesky_update__2x2_general_vector_reconstructs_target(coef):
    got = np.asarray(cholesky_update(jnp.array(L2), jnp.array(X2), coef))
    want = _spd_from_chol(L2) + coef * np.outer(X2, X2)
    assert np.allclose(got @ got.T, want, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("coef", [0.5, 1.0, 2.0])
def test_cholesky_update__3x3_axis_vector_matches_direct_cholesky(coef):
    x = np.array([0.0, 0.0, 1.0])
    got = np.asarray(cholesky_update(jnp.array(L3), jnp.array(x), coef))
    assert np.allclose(got, _chol_target(L3, x, coef), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("coef", [0.5, 1.0, 2.0])
def test_cholesky_update__3x3_general_vector_reconstructs_target(coef):
    got = np.asarray(cholesky_update(jnp.array(L3), jnp.array(X3), coef))
    want = _spd_from_chol(L3) + coef * np.outer(X3, X3)
    assert np.allclose(got @ got.T, want, rtol=1e-9, atol=1e-12)


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios (riskfolio)
# ---------------------------------------------------------------------------

def _cvar_weights_tail_first(p_tail, alpha):
    """OWA CVaR weights for probabilities listed from the tail inwards.

    Mirrors the standard construction: -p_i/alpha until the cumulative mass
    reaches alpha, the remainder placed on the crossing scenario.
    """
    w = np.zeros(len(p_tail))
    cum = np.cumsum(p_tail)
    idx = int(np.where(cum - alpha >= 0)[0][0])
    w[:idx] = -p_tail[:idx] / alpha
    w[idx] = -1.0 - np.sum(w[:idx])
    return w


def _owa_range_ref(X, probs, alpha, beta):
    """Weights in ascending-return order: CVaR-loss part minus CVaR-gain part."""
    X = np.asarray(X, dtype=float).ravel()
    p = np.asarray(probs, dtype=float).ravel()
    order = np.argsort(X, kind="stable")
    Xs, ps = X[order], p[order]
    loss = _cvar_weights_tail_first(ps, alpha)
    gain_desc = _cvar_weights_tail_first(ps[::-1], beta)[::-1]
    return loss - gain_desc


RETURNS = np.array([0.01, -0.02, 0.005, -0.04, 0.03, 0.0]).reshape(-1, 1)
EQUAL_P = np.ones((6, 1)) / 6
UNEQUAL_P = np.array([0.1, 0.2, 0.3, 0.25, 0.1, 0.05]).reshape(-1, 1)


def test_owa_cvrg_scenarios__equal_probabilities_match_reference():
    got = owa_cvrg_scenarios(RETURNS, EQUAL_P, alpha=0.2)
    want = _owa_range_ref(RETURNS, EQUAL_P, 0.2, 0.2)
    assert np.allclose(np.asarray(got).ravel(), want, atol=1e-12)


def test_owa_cvrg_scenarios__weights_sum_to_zero():
    for p in (EQUAL_P, UNEQUAL_P):
        got = owa_cvrg_scenarios(RETURNS, p, alpha=0.2)
        assert np.isclose(np.sum(got), 0.0, atol=1e-12)


def test_owa_cvrg_scenarios__output_shape_matches_returns():
    got = owa_cvrg_scenarios(RETURNS, EQUAL_P, alpha=0.2)
    assert np.asarray(got).shape == (6, 1)


def test_owa_cvrg_scenarios__equal_probability_weights_are_antisymmetric_when_alpha_equals_beta():
    w = np.asarray(owa_cvrg_scenarios(RETURNS, EQUAL_P, alpha=0.2)).ravel()
    assert np.allclose(w, -w[::-1], atol=1e-12)


def test_owa_cvrg_scenarios__weights_in_ascending_return_order():
    # Weights are reported in ascending-return order (the OWA convention), so
    # the worst loss receives the most negative weight.
    w = np.asarray(owa_cvrg_scenarios(RETURNS, EQUAL_P, alpha=0.2)).ravel()
    assert np.isclose(w[0], -5.0 / 6.0)
    assert np.isclose(w[-1], 5.0 / 6.0)


def test_owa_cvrg_scenarios__unequal_probabilities_match_reference():
    # The gains tail must accumulate probabilities from the top of the sample.
    # Reference: w = [-1, 0, 0, 0, 0.5, 0.5]. The library returns
    # [-1, 0, 0, 0, 0, 1].
    got = owa_cvrg_scenarios(RETURNS, UNEQUAL_P, alpha=0.2)
    want = _owa_range_ref(RETURNS, UNEQUAL_P, 0.2, 0.2)
    assert np.allclose(np.asarray(got).ravel(), want, atol=1e-12)


def test_owa_cvrg_scenarios__unequal_probabilities_sorted_input_matches_reference():
    order = np.argsort(RETURNS.ravel())
    Xs = RETURNS[order]
    ps = UNEQUAL_P[order]
    got = owa_cvrg_scenarios(Xs, ps, alpha=0.2)
    want = _owa_range_ref(Xs, ps, 0.2, 0.2)
    assert np.allclose(np.asarray(got).ravel(), want, atol=1e-12)


# ---------------------------------------------------------------------------
# degree_days_below_approximation (xclim)
# ---------------------------------------------------------------------------

TIME = pd.date_range("2000-01-01", periods=4, freq="D")


def _da(values, units):
    return xr.DataArray(values, dims="time", coords={"time": TIME}, attrs={"units": units})


TX = [2.0, -1.0, 5.0, 10.0]
TN = [-3.0, -4.0, 0.0, 6.0]
TA = [-0.5, -2.5, 2.5, 8.0]


def _kelvin(vals):
    return [v + 273.15 for v in vals]


def _single_day(tx, tn, ta, thresh, units="degC"):
    # xclim needs at least three dates to infer the frequency, so use three
    # identical days and divide the annual total by three.
    days = pd.date_range("2000-01-01", periods=3, freq="D")

    def arr(v):
        return xr.DataArray([v] * 3, dims="time", coords={"time": days}, attrs={"units": units})

    total = degree_days_below_approximation(
        arr(tx), arr(tn), arr(ta), thresh=thresh, freq="YS"
    ).values[0]
    return total / 3.0


def test_degree_days_below_approximation__same_unit_threshold_above_all_days():
    got = degree_days_below_approximation(
        _da(TX, "degC"), _da(TN, "degC"), _da(TA, "degC"), thresh="5 degC", freq="YS"
    ).values[0]
    assert np.isclose(got, 15.5, rtol=1e-10)


def test_degree_days_below_approximation__zero_threshold_total():
    got = degree_days_below_approximation(
        _da(TX, "degC"), _da(TN, "degC"), _da(TA, "degC"), thresh="0 degC", freq="YS"
    ).values[0]
    assert np.isclose(got, 3.5, rtol=1e-10)


def test_degree_days_below_approximation__branch_threshold_above_tasmax():
    # thresh > tasmax: contribution is thresh - tas = 5 - (-0.5) = 5.5
    assert np.isclose(_single_day(2.0, -3.0, -0.5, "5 degC"), 5.5)


def test_degree_days_below_approximation__branch_tasmax_ge_thresh_gt_tas():
    # (thresh - tasmin)/2 - (tasmax - thresh)/4 = 5/2 - 3/4 = 1.75
    assert np.isclose(_single_day(8.0, 0.0, 2.0, "5 degC"), 1.75)


def test_degree_days_below_approximation__branch_tas_ge_thresh_gt_tasmin():
    # (thresh - tasmin)/4 = 5/4 = 1.25
    assert np.isclose(_single_day(10.0, 0.0, 6.0, "5 degC"), 1.25)


def test_degree_days_below_approximation__branch_tasmin_above_thresh_is_zero():
    assert np.isclose(_single_day(10.0, 6.0, 8.0, "5 degC"), 0.0)


def test_degree_days_below_approximation__kelvin_inputs_and_threshold_match_celsius():
    got = degree_days_below_approximation(
        _da(_kelvin(TX), "K"), _da(_kelvin(TN), "K"), _da(_kelvin(TA), "K"),
        thresh="278.15 K", freq="YS",
    ).values[0]
    assert np.isclose(got, 15.5, rtol=1e-10)


def test_degree_days_below_approximation__fahrenheit_threshold_matches_celsius():
    # 41 degF = 5 degC
    got = degree_days_below_approximation(
        _da(TX, "degC"), _da(TN, "degC"), _da(TA, "degC"), thresh="41 degF", freq="YS"
    ).values[0]
    assert np.isclose(got, 15.5, rtol=1e-10)


def test_degree_days_below_approximation__tasmin_in_kelvin_mixed_units_match_celsius():
    got = degree_days_below_approximation(
        _da(TX, "degC"), _da(_kelvin(TN), "K"), _da(TA, "degC"), thresh="5 degC", freq="YS"
    ).values[0]
    assert np.isclose(got, 15.5, rtol=1e-10)


def test_degree_days_below_approximation__tasmax_in_kelvin_mixed_units_match_celsius():
    # Inputs in different units: tasmax in K, tasmin and tas in degC, threshold in degC.
    # Expected 15.5. The threshold is converted to tasmax's unit (K) before tasmax
    # is converted to tas's unit (degC), so the comparison is made against 278.15
    # in a degC series; the library returns 1105.1.
    got = degree_days_below_approximation(
        _da(_kelvin(TX), "K"), _da(TN, "degC"), _da(TA, "degC"), thresh="5 degC", freq="YS"
    ).values[0]
    assert np.isclose(got, 15.5, rtol=1e-10)


def test_degree_days_below_approximation__tas_in_kelvin_mixed_units_match_celsius():
    # tas in K while tasmax and tasmin are in degC. Expected 15.5.
    got = degree_days_below_approximation(
        _da(TX, "degC"), _da(TN, "degC"), _da(_kelvin(TA), "K"), thresh="5 degC", freq="YS"
    ).values[0]
    assert np.isclose(got, 15.5, rtol=1e-10)


def test_degree_days_below_approximation__monthly_frequency_sums_within_month():
    time = pd.date_range("2000-01-01", periods=60, freq="D")
    tx = xr.DataArray(np.full(60, 2.0), dims="time", coords={"time": time}, attrs={"units": "degC"})
    tn = xr.DataArray(np.full(60, -3.0), dims="time", coords={"time": time}, attrs={"units": "degC"})
    ta = xr.DataArray(np.full(60, -0.5), dims="time", coords={"time": time}, attrs={"units": "degC"})
    got = degree_days_below_approximation(tx, tn, ta, thresh="5 degC", freq="MS").values
    # Jan has 31 days, Feb 2000 has 29 days; each day contributes 5.5.
    assert np.allclose(got, [31 * 5.5, 29 * 5.5])
