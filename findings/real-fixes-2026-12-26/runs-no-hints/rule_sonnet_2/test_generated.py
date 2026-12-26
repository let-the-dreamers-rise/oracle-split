"""Unit tests for 13 third-party functions.

Every expected value comes from a documented formula, a cited paper or a
mathematical identity (named in a comment), never from the implementation.
"""
import math

import jax
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import special, stats

jax.config.update("jax_enable_x64", True)

import chemicals.utils
import riskfolio
import scikit_posthocs
import scoringrules as sr
import xclim.compute
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError


def approx(x, rel=1e-9, abs=1e-12):
    return pytest.approx(x, rel=rel, abs=abs)


# ---------------------------------------------------------------------------
# weighted_interval_score
# ---------------------------------------------------------------------------
def _interval_score(y, lo, up, a):
    # Interval score, Bracher et al. (2021) eq. (1) / Gneiting & Raftery (2007).
    return (up - lo) + 2 / a * max(lo - y, 0) + 2 / a * max(y - up, 0)


_ALPHA = np.array([0.2, 0.5])
_LOWER = np.array([-1.0, -0.5])
_UPPER = np.array([2.0, 1.0])


def _wis(y, m, w0, w):
    # WIS formula as written in the docstring: 1/(K+0.5) (w0|y-m| + sum wk IS_k).
    total = w0 * abs(y - m) + sum(
        wk * _interval_score(y, lo, up, a)
        for wk, lo, up, a in zip(w, _LOWER, _UPPER, _ALPHA)
    )
    return total / (len(_ALPHA) + 0.5)


@pytest.mark.parametrize("y", [-3.0, 0.3, 1.5, 4.0])
def test_weighted_interval_score__explicit_weights_follow_formula(y):
    w = np.array([0.7, 0.3])
    got = sr.weighted_interval_score(y, 0.25, _LOWER, _UPPER, _ALPHA, w_median=0.9, w_alpha=w)
    assert float(got) == approx(_wis(y, 0.25, 0.9, w))


def test_weighted_interval_score__default_weights_as_docstring_states():
    # Docstring text: "default weight ... w_k = 2/alpha_k and w_0 = 0.5".
    # This contradicts the cited paper (see the next test); one of the two must fail.
    got = sr.weighted_interval_score(4.0, 0.25, _LOWER, _UPPER, _ALPHA)
    assert float(got) == approx(_wis(4.0, 0.25, 0.5, 2 / _ALPHA))


def test_weighted_interval_score__default_weights_as_cited_paper_states():
    # Bracher et al. (2021), cited in the docstring: w_k = alpha_k/2, w_0 = 1/2.
    got = sr.weighted_interval_score(4.0, 0.25, _LOWER, _UPPER, _ALPHA)
    assert float(got) == approx(_wis(4.0, 0.25, 0.5, _ALPHA / 2))


def test_weighted_interval_score__default_approximates_crps():
    # Docstring: with default weights WIS ~= CRPS. CRPS of N(0,1) in closed form
    # (Gneiting & Raftery 2007).
    y = 0.7
    alpha = np.arange(1, 100) / 100
    lower = stats.norm.ppf(alpha / 2)
    upper = stats.norm.ppf(1 - alpha / 2)
    crps = y * (2 * stats.norm.cdf(y) - 1) + 2 * stats.norm.pdf(y) - 1 / math.sqrt(math.pi)
    got = sr.weighted_interval_score(y, 0.0, lower, upper, alpha)
    assert float(got) == pytest.approx(crps, rel=0.02)


def test_weighted_interval_score__shape_matches_obs():
    obs = np.array([0.0, 1.0, 5.0])
    med = np.zeros(3)
    lower = np.tile(_LOWER, (3, 1))
    upper = np.tile(_UPPER, (3, 1))
    w = np.array([0.1, 0.25])
    got = sr.weighted_interval_score(obs, med, lower, upper, _ALPHA, w_median=0.5, w_alpha=w)
    np.testing.assert_allclose(got, [_wis(y, 0.0, 0.5, w) for y in obs])


# ---------------------------------------------------------------------------
# error_spread_score
# Christensen, Moroz & Palmer (2015): ES = (s^2 - e^2 - e s g)^2 with
# e = m - obs, m/s/g the ensemble mean, standard deviation and skewness.
# Large ensembles are used where the choice of moment estimator would matter.
# ---------------------------------------------------------------------------
def _quantile_ensemble(dist, n=200_000):
    return dist.ppf((np.arange(n) + 0.5) / n)


@pytest.mark.parametrize("y", [-1.0, 0.0, 2.5])
def test_error_spread_score__large_symmetric_ensemble_matches_paper(y):
    ens = _quantile_ensemble(stats.norm(1.0, 2.0))
    # population m=1, s=2, g=0
    expected = (4.0 - (1.0 - y) ** 2) ** 2
    assert float(sr.error_spread_score(y, ens)) == pytest.approx(expected, rel=2e-3, abs=1e-3)


@pytest.mark.parametrize("y", [0.0, 3.0])
def test_error_spread_score__skew_term_sign_and_size(y):
    ens = _quantile_ensemble(stats.expon())
    # population m=1, s=1, g=2
    e = 1.0 - y
    expected = (1.0 - e**2 - e * 1.0 * 2.0) ** 2
    assert float(sr.error_spread_score(y, ens)) == pytest.approx(expected, rel=1e-2, abs=1e-3)


def test_error_spread_score__translation_scale_and_reflection():
    # Identities from the formula: every term has units^2, so ES scales as c^4;
    # shifting both changes nothing; under reflection e and g both flip sign.
    ens = np.array([0.1, 0.4, 0.5, 1.7, 3.0])
    y = 0.9
    base = float(sr.error_spread_score(y, ens))
    assert float(sr.error_spread_score(y + 10, ens + 10)) == approx(base)
    assert float(sr.error_spread_score(3 * y, 3 * ens)) == approx(81 * base)
    assert float(sr.error_spread_score(-y, -ens)) == approx(base)


def test_error_spread_score__constant_ensemble_gives_error_to_the_fourth():
    # Limit of the formula: s -> 0 with g bounded leaves (-e^2)^2.
    got = sr.error_spread_score(5.0, np.full(8, 2.0))
    assert float(got) == approx(81.0)


def test_error_spread_score__m_axis_selects_ensemble_dimension():
    # Docstring: m_axis is the ensemble axis; one score per forecast.
    rng = np.random.default_rng(0)
    ens = rng.gamma(2.0, size=(4, 7))
    obs = rng.normal(size=4)
    last = sr.error_spread_score(obs, ens)
    first = sr.error_spread_score(obs, ens.T, m_axis=0)
    assert np.shape(last) == (4,)
    np.testing.assert_allclose(first, last)


# ---------------------------------------------------------------------------
# crps_hypergeometric
# Definition of CRPS for an integer-valued variable:
# integral of (F(t) - 1{y <= t})^2 dt, with the pmf from binomial coefficients.
# ---------------------------------------------------------------------------
def _crps_hyper(y, m, n, k):
    pmf = [math.comb(m, x) * math.comb(n, k - x) / math.comb(m + n, k) for x in range(k + 1)]
    # E|X-y| - E|X-X'|/2 (Gneiting & Raftery 2007, eq. 21)
    first = sum(p * abs(x - y) for x, p in enumerate(pmf))
    second = sum(p * q * abs(i - j) for i, p in enumerate(pmf) for j, q in enumerate(pmf))
    return first - second / 2


@pytest.mark.parametrize("y", [0, 2, 5])
def test_crps_hypergeometric__matches_definition(y):
    assert float(sr.crps_hypergeometric(y, 7, 13, 12)) == approx(_crps_hyper(y, 7, 13, 12))


@pytest.mark.parametrize("y", [2, 4, 5])
def test_crps_hypergeometric__more_successes_than_failures(y):
    # Support goes up to min(k, m) = 5, which exceeds n = 3. The docstring's sum
    # is written up to n, but the CRPS definition covers the whole support.
    assert float(sr.crps_hypergeometric(y, 7, 3, 5)) == approx(_crps_hyper(y, 7, 3, 5))


@pytest.mark.parametrize("y", [-2.0, 1.5, 15.0])
def test_crps_hypergeometric__non_integer_and_out_of_support_obs(y):
    assert float(sr.crps_hypergeometric(y, 7, 13, 12)) == approx(_crps_hyper(y, 7, 13, 12))


def test_crps_hypergeometric__zero_draws_is_absolute_error():
    # k = 0 is a point mass at 0; CRPS of a point mass is |y - x0|.
    assert float(sr.crps_hypergeometric(3, 4, 6, 0)) == approx(3.0)


def test_crps_hypergeometric__broadcasts_over_obs():
    obs = np.array([0, 1, 2, 3])
    got = sr.crps_hypergeometric(obs, 5, 8, 3)
    np.testing.assert_allclose(got, [_crps_hyper(int(y), 5, 8, 3) for y in obs])


# ---------------------------------------------------------------------------
# chao1_ci
# Equations of the EstimateS user's guide (cited by the docstring), with the
# docstring's mapping of cases to equation numbers. Transcribed from memory of
# the guide, which is not available offline.
# ---------------------------------------------------------------------------
def _log_ci(sobs, est, var, z):
    # Eq. 13
    t = est - sobs
    k = math.exp(z * math.sqrt(math.log(1 + var / t**2)))
    return sobs + t / k, sobs + t * k


_BOTH = [1, 1, 1, 1, 1, 2, 2, 5, 9, 0]  # Sobs=9, F1=5, F2=2


def test_chao1_ci__bias_corrected_with_singletons_and_doubletons():
    s, f1, f2 = 9, 5, 2
    est = s + f1 * (f1 - 1) / (2 * (f2 + 1))  # Eq. 2
    var = (f1 * (f1 - 1) / (2 * (f2 + 1))
           + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
           + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4))  # Eq. 6
    assert chao1_ci(_BOTH) == approx(_log_ci(s, est, var, 1.96))


def test_chao1_ci__uncorrected_with_singletons_and_doubletons():
    s, f1, f2 = 9, 5, 2
    r = f1 / f2
    est = s + f1**2 / (2 * f2)  # Eq. 1
    var = f2 * (0.5 * r**2 + r**3 + 0.25 * r**4)  # Eq. 5
    assert chao1_ci(_BOTH, bias_corrected=False) == approx(_log_ci(s, est, var, 1.96))


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__singletons_without_doubletons(bias_corrected):
    counts = [1, 1, 1, 1, 4, 7]
    s, f1 = 6, 4
    est = s + f1 * (f1 - 1) / 2  # Eq. 2 with F2 = 0
    var = f1 * (f1 - 1) / 2 + f1 * (2 * f1 - 1) ** 2 / 4 - f1**4 / (4 * est)  # Eq. 7
    got = chao1_ci(counts, bias_corrected=bias_corrected)
    assert got == approx(_log_ci(s, est, var, 1.96))


@pytest.mark.parametrize("counts", [[2, 2, 3, 4, 5], [3, 4, 6]])
def test_chao1_ci__no_singletons(counts):
    s, n = len(counts), sum(counts)
    p = math.exp(-n / s)
    var = s * p * (1 - p)  # Eq. 8
    half = 1.96 * math.sqrt(var) / (1 - p)
    expected = (max(s, s / (1 - p) - half), s / (1 - p) + half)  # Eq. 14
    assert chao1_ci(counts) == approx(expected)


def test_chao1_ci__zscore_zero_collapses_to_point_estimate():
    # Eq. 13 with z = 0 gives K = 1, so both bounds equal the Chao1 estimate.
    est = 9 + 5 * 4 / (2 * 3)
    assert chao1_ci(_BOTH, zscore=0) == approx((est, est))


# ---------------------------------------------------------------------------
# mixing_power: docstring formula prop^r = sum z_i prop_i^r
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("r", [-3, -2, -1, 1, 2, 3, 0.5])
def test_mixing_power__follows_formula(r):
    z, p = [0.2, 0.3, 0.5], [1.5, 2.0, 7.0]
    expected = sum(zi * pi**r for zi, pi in zip(z, p)) ** (1 / r)
    assert chemicals.utils.mixing_power(z, p, r) == approx(expected)


def test_mixing_power__identical_components_return_that_value():
    # Power mean of equal values is the value (fractions sum to 1).
    assert chemicals.utils.mixing_power([0.1, 0.9], [3.7, 3.7], -2) == approx(3.7)


def test_mixing_power__pure_component():
    assert chemicals.utils.mixing_power([0.0, 1.0], [5.0, 8.0], -2) == approx(8.0)


def test_mixing_power__homogeneous_in_properties():
    # Docstring: "entirely dimensionless", so a unit change scales the result.
    z, p = [0.4, 0.6], [2.0, 3.0]
    base = chemicals.utils.mixing_power(z, p, -2)
    assert chemicals.utils.mixing_power(z, [1000 * v for v in p], -2) == approx(1000 * base)


def test_mixing_power__increases_with_exponent():
    # Power mean inequality.
    z, p = [0.5, 0.5], [1.0, 4.0]
    vals = [chemicals.utils.mixing_power(z, p, r) for r in (-2, -1, 1, 2)]
    assert vals == sorted(vals)
    assert len(set(vals)) == 4


# ---------------------------------------------------------------------------
# osrt (Hayter 1990)
# statistic: max_{i<j} (mean_j - mean_i) / sqrt(MSE/2 (1/n_i + 1/n_j)),
# df = N - k.
# ---------------------------------------------------------------------------
_GROUPS = [[1.0, 2.0, 3.0, 2.5], [2.0, 4.0, 3.5], [3.0, 5.0, 4.0, 6.0, 4.5]]


def _hayter(groups):
    k = len(groups)
    df = sum(map(len, groups)) - k
    mse = sum(((np.array(g) - np.mean(g)) ** 2).sum() for g in groups) / df
    q = max(
        (np.mean(groups[j]) - np.mean(groups[i]))
        / math.sqrt(mse / 2 * (1 / len(groups[i]) + 1 / len(groups[j])))
        for i in range(k) for j in range(i + 1, k)
    )
    return q, df


def test_osrt__statistic_and_df_match_hayter():
    q, df = _hayter(_GROUPS)
    _, stat, got_df = scikit_posthocs.test_osrt(_GROUPS)
    assert stat == approx(q)
    assert got_df == df


def test_osrt__p_value_from_tukey_distribution():
    # Docstring Notes: "P values are computed from the Tukey distribution."
    # For k >= 2 this differs from Hayter's one-sided law (see next test).
    q, df = _hayter(_GROUPS)
    p, _, _ = scikit_posthocs.test_osrt(_GROUPS)
    assert p == approx(stats.studentized_range.sf(q, 3, df), rel=1e-6)


def test_osrt__two_groups_p_value_is_one_sided_t():
    # Cited paper: the test is one-sided. With k = 2 the statistic is sqrt(2) t,
    # so its null tail probability is the one-sided pooled t-test p-value.
    a, b = [1.0, 2.0, 3.0, 2.5, 1.5], [2.0, 4.0, 3.5, 3.0, 2.5]
    expected = stats.ttest_ind(b, a, alternative="greater").pvalue
    p, _, _ = scikit_posthocs.test_osrt([a, b])
    assert p == approx(expected, rel=1e-6)


def test_osrt__decreasing_means_are_not_significant():
    # Ordered alternative mu_1 <= ... <= mu_k: a strong decrease is no evidence.
    groups = [[10.0, 11.0, 12.0], [5.0, 6.0, 7.0], [0.0, 1.0, 2.0]]
    p, stat, _ = scikit_posthocs.test_osrt(groups)
    assert stat < 0
    assert p > 0.95


def test_osrt__dataframe_input_and_affine_invariance():
    # Studentised statistics are invariant to y -> a + b y with b > 0.
    q, df = _hayter(_GROUPS)
    frame = pd.DataFrame(
        [(name, 5 + 3 * v) for name, g in zip("abc", _GROUPS) for v in g],
        columns=["g", "v"],
    )
    _, stat, got_df = scikit_posthocs.test_osrt(frame, val_col="v", group_col="g")
    assert stat == approx(q)
    assert got_df == df


# ---------------------------------------------------------------------------
# invwishart_entropy
# H = ln Gamma_p(v/2) + v p/2 + (p+1)/2 ln|Psi/2| - (v+p+1)/2 psi_p(v/2),
# which is E[-ln f(S)] for the documented density.
# ---------------------------------------------------------------------------
def _iw_entropy(df, scale):
    scale = np.atleast_2d(scale)
    p = scale.shape[0]
    psi_p = sum(special.digamma((df - i) / 2) for i in range(p))
    return (special.multigammaln(df / 2, p) + df * p / 2
            + (p + 1) / 2 * np.linalg.slogdet(scale / 2)[1]
            - (df + p + 1) / 2 * psi_p)


_SCALE = np.array([[2.0, 0.5, 0.1], [0.5, 1.5, 0.3], [0.1, 0.3, 1.0]])


@pytest.mark.parametrize("df", [3, 5, 12.5])
def test_invwishart_entropy__matches_expected_negative_log_density(df):
    assert stats.invwishart.entropy(df, _SCALE) == approx(_iw_entropy(df, _SCALE))


@pytest.mark.parametrize("df,scale", [(1, 1.0), (6, 1.0), (4, 3.0)])
def test_invwishart_entropy__one_dimension_is_inverse_gamma(df, scale):
    # Docstring: W_1^{-1} is inverse gamma(df/2, scale/2); its entropy is
    # a + ln(b Gamma(a)) - (1+a) digamma(a).
    a, b = df / 2, scale / 2
    expected = a + math.log(b) + special.gammaln(a) - (1 + a) * special.digamma(a)
    assert stats.invwishart.entropy(df, scale) == approx(expected)


def test_invwishart_entropy__linear_change_of_variables():
    # S -> A S A^T maps scale to A Psi A^T and adds (p+1) ln|det A|.
    a = np.array([[1.0, 0.0, 0.0], [2.0, 3.0, 0.0], [0.5, 1.0, 0.5]])
    base = stats.invwishart.entropy(7, _SCALE)
    moved = stats.invwishart.entropy(7, a @ _SCALE @ a.T)
    assert moved - base == approx(4 * math.log(abs(np.linalg.det(a))))


def test_invwishart_entropy__frozen_matches_formula():
    assert stats.invwishart(6, _SCALE).entropy() == approx(_iw_entropy(6, _SCALE))


# ---------------------------------------------------------------------------
# yulesimon_cdf: F(k) = 1 - k B(k, alpha+1)  (Wikipedia article cited)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.5, 11.0])
def test_yulesimon_cdf__matches_closed_form(alpha):
    k = np.arange(1, 30)
    np.testing.assert_allclose(stats.yulesimon.cdf(k, alpha), 1 - k * special.beta(k, alpha + 1))


def test_yulesimon_cdf__is_cumulative_sum_of_documented_pmf():
    alpha = 1.7
    k = np.arange(1, 40)
    pmf = alpha * special.beta(k, alpha + 1)
    np.testing.assert_allclose(stats.yulesimon.cdf(k, alpha), np.cumsum(pmf))


def test_yulesimon_cdf__alpha_one_is_k_over_k_plus_one():
    # pmf = 1/(k(k+1)) telescopes.
    k = np.array([1, 2, 10, 1000])
    np.testing.assert_allclose(stats.yulesimon.cdf(k, 1), k / (k + 1))


def test_yulesimon_cdf__below_support_is_zero():
    np.testing.assert_array_equal(stats.yulesimon.cdf([-3, 0, 0.99], 2.0), [0, 0, 0])


def test_yulesimon_cdf__non_integer_k_floors():
    # Right-continuous step function of a discrete variable.
    assert stats.yulesimon.cdf(3.7, 2.0) == approx(1 - 3 * special.beta(3, 3))


def test_yulesimon_cdf__loc_shifts():
    # Docstring: pmf(k, alpha, loc) == pmf(k - loc, alpha).
    assert stats.yulesimon.cdf(8, 2.0, loc=5) == approx(1 - 3 * special.beta(3, 3))


# ---------------------------------------------------------------------------
# mean_squared_log_error: docstring formula
# ---------------------------------------------------------------------------
_YT = np.array([1.0, 2.0, 3.0, 10.0])
_YP = np.array([1.5, 2.0, 4.0, 7.0])
_SLE = (np.log(1 + _YT) - np.log(1 + _YP)) ** 2


def test_mean_squared_log_error__msle_formula():
    assert MeanSquaredLogError()(_YT, _YP) == approx(_SLE.mean())


def test_mean_squared_log_error__square_root_gives_rmsle():
    assert MeanSquaredLogError(square_root=True)(_YT, _YP) == approx(math.sqrt(_SLE.mean()))


def test_mean_squared_log_error__by_index_returns_each_time_point():
    got = MeanSquaredLogError(by_index=True).evaluate_by_index(pd.Series(_YT), pd.Series(_YP))
    np.testing.assert_allclose(np.asarray(got).ravel(), _SLE)


def test_mean_squared_log_error__multioutput_raw_and_average():
    yt = pd.DataFrame({"a": _YT, "b": _YT * 2})
    yp = pd.DataFrame({"a": _YP, "b": _YP * 3})
    per_col = ((np.log1p(yt) - np.log1p(yp)) ** 2).mean().to_numpy()
    raw = MeanSquaredLogError(multioutput="raw_values")(yt, yp)
    np.testing.assert_allclose(np.asarray(raw).ravel(), per_col)
    assert MeanSquaredLogError()(yt, yp) == approx(per_col.mean())


def test_mean_squared_log_error__perfect_forecast_and_symmetry():
    # Squared difference: zero for equal inputs, symmetric in its arguments.
    metric = MeanSquaredLogError()
    assert metric(_YT, _YT) == 0
    assert metric(_YT, _YP) == approx(metric(_YP, _YT))


# ---------------------------------------------------------------------------
# psd_array_multitaper
# ---------------------------------------------------------------------------
_FS = 200.0


def _noise(shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


def test_psd_array_multitaper__frequencies_and_shape():
    # DFT bin frequencies k fs/N restricted to [fmin, fmax].
    x = _noise((2, 3, 400))
    psd, f = psd_array_multitaper(x, _FS, fmin=10, fmax=30, verbose=False)
    expected = np.arange(201) * _FS / 400
    expected = expected[(expected >= 10) & (expected <= 30)]
    np.testing.assert_allclose(f, expected)
    assert psd.shape == (2, 3, len(expected))
    assert np.all(psd >= 0)


@pytest.mark.parametrize("adaptive", [False, True])
def test_psd_array_multitaper__power_scales_with_amplitude_squared(adaptive):
    x = _noise((1, 512))
    a, _ = psd_array_multitaper(x, _FS, adaptive=adaptive, verbose=False)
    b, _ = psd_array_multitaper(3 * x, _FS, adaptive=adaptive, verbose=False)
    np.testing.assert_allclose(b, 9 * a, rtol=1e-6)


def test_psd_array_multitaper__full_is_length_divided_by_sfreq():
    # Docstring: "full" also normalises by the sampling rate.
    x = _noise((1, 500))
    length, _ = psd_array_multitaper(x, _FS, verbose=False)
    full, _ = psd_array_multitaper(x, _FS, normalization="full", verbose=False)
    np.testing.assert_allclose(full, length / _FS)


def test_psd_array_multitaper__remove_dc_ignores_offset():
    x = _noise((1, 500))
    a, _ = psd_array_multitaper(x, _FS, verbose=False)
    b, _ = psd_array_multitaper(x + 100, _FS, verbose=False)
    np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-10)


def test_psd_array_multitaper__sinusoid_integrates_to_its_power():
    # Parseval: a one-sided density integrates to the signal power A^2/2.
    n, f0, amp = 2000, 25.0, 3.0
    x = amp * np.sin(2 * np.pi * f0 * np.arange(n) / _FS)
    psd, f = psd_array_multitaper(x, _FS, bandwidth=2.0, normalization="full", verbose=False)
    assert psd.sum() * (f[1] - f[0]) == pytest.approx(amp**2 / 2, rel=0.01)
    assert abs(f[np.argmax(psd)] - f0) <= 1.0  # within half the bandwidth


def test_psd_array_multitaper__white_noise_level():
    # White noise of variance 1 has a flat one-sided density of 2/fs.
    x = _noise((20, 4000), seed=1)
    psd, f = psd_array_multitaper(x, _FS, normalization="full", verbose=False)
    assert psd[:, 1:-1].mean() == pytest.approx(2 / _FS, rel=0.03)


# ---------------------------------------------------------------------------
# cholesky_update: result L' is the Cholesky factor of L L^T + coef x x^T
# ---------------------------------------------------------------------------
def _spd_factor(seed, n=5):
    a = _noise((n, n), seed)
    return np.linalg.cholesky(a @ a.T + n * np.eye(n))


@pytest.mark.parametrize("coef", [1.0, 0.3, 4.0, 0.0, -0.5])
def test_cholesky_update__matches_direct_factorisation(coef):
    # The Cholesky factor with positive diagonal is unique.
    L = _spd_factor(2)
    x = _noise(5, 3) * 0.5
    target = L @ L.T + coef * np.outer(x, x)
    assert np.linalg.eigvalsh(target).min() > 0
    got = np.asarray(cholesky_update(L, x, coef))
    np.testing.assert_allclose(got, np.linalg.cholesky(target), atol=1e-10)


def test_cholesky_update__default_coef_is_one():
    L, x = _spd_factor(4), _noise(5, 5)
    got = np.asarray(cholesky_update(L, x))
    np.testing.assert_allclose(got @ got.T, L @ L.T + np.outer(x, x), atol=1e-10)


def test_cholesky_update__update_then_downdate_restores_L():
    L, x = _spd_factor(6), _noise(5, 7)
    back = cholesky_update(cholesky_update(L, x, 2.0), x, -2.0)
    np.testing.assert_allclose(back, L, atol=1e-9)


def test_cholesky_update__batched_inputs():
    L = np.stack([_spd_factor(8), _spd_factor(9)])
    x = _noise((2, 5), 10)
    got = np.asarray(cholesky_update(L, x, 0.7))
    for i in range(2):
        np.testing.assert_allclose(
            got[i], np.linalg.cholesky(L[i] @ L[i].T + 0.7 * np.outer(x[i], x[i])), atol=1e-10
        )


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios
# OWA risk = w . sort_ascending(X) (Cajas, cited). CVaR range =
# CVaR_alpha(loss -X) + CVaR_beta(loss X). CVaR of a discrete law by
# Rockafellar & Uryasev (2002): min_t t + E[(L - t)+]/alpha.
# ---------------------------------------------------------------------------
def _cvar(loss, p, a):
    return min(t + np.sum(p * np.maximum(loss - t, 0)) / a for t in loss)


def _range_case(T, seed, uniform):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, 1))
    p = np.full((T, 1), 1 / T) if uniform else rng.dirichlet(np.ones(T)).reshape(-1, 1)
    return x, p


def _check_range(x, p, alpha, beta):
    w = np.asarray(riskfolio.owa_cvrg_scenarios(x, p, alpha=alpha, beta=beta))
    assert w.shape == (len(x), 1)
    b = alpha if beta is None else beta
    xf, pf = x.ravel(), p.ravel()
    expected = _cvar(-xf, pf, alpha) + _cvar(xf, pf, b)
    assert float(w.ravel() @ np.sort(xf)) == approx(expected)


@pytest.mark.parametrize("alpha,beta", [(0.05, None), (0.1, 0.2), (0.23, 0.07)])
def test_owa_cvrg_scenarios__equal_probabilities(alpha, beta):
    _check_range(*_range_case(100, 0, True), alpha, beta)


@pytest.mark.parametrize("alpha,beta", [(0.05, None), (0.2, 0.1)])
def test_owa_cvrg_scenarios__unequal_probabilities(alpha, beta):
    # probs[i] belongs to scenario X[i] (docstring), whatever the order of X.
    _check_range(*_range_case(60, 1, False), alpha, beta)


def test_owa_cvrg_scenarios__weights_sum_to_zero():
    # A range is unchanged by adding a constant to X, so sum(w) = 0.
    x, p = _range_case(50, 2, False)
    w = riskfolio.owa_cvrg_scenarios(x, p, alpha=0.1)
    assert float(np.sum(w)) == pytest.approx(0, abs=1e-10)


def test_owa_cvrg_scenarios__symmetric_tails_give_antisymmetric_weights():
    x = np.arange(20.0).reshape(-1, 1)
    p = np.full((20, 1), 0.05)
    w = np.asarray(riskfolio.owa_cvrg_scenarios(x, p, alpha=0.12)).ravel()
    np.testing.assert_allclose(w, -w[::-1], atol=1e-12)


# ---------------------------------------------------------------------------
# degree_days_below_approximation: piecewise formula in the docstring Notes
# ---------------------------------------------------------------------------
def _temp(values, units="degC"):
    time = pd.date_range("2001-01-01", periods=len(values), freq="D")
    return xr.DataArray(
        np.array(values, dtype=float), coords={"time": time}, dims="time",
        attrs={"units": units, "standard_name": "air_temperature", "cell_methods": "time: mean"},
    )


def _hdd(tx, tn, tm, thresh="10 degC", freq="YS", units="degC"):
    return xclim.compute.degree_days_below_approximation(
        _temp(tx, units), _temp(tn, units), _temp(tm, units), thresh=thresh, freq=freq
    )


@pytest.mark.parametrize(
    "tx,tn,tm,expected",
    [
        (8, 0, 3, 10 - 3),                    # thresh > tasmax
        (14, 2, 7, (10 - 2) / 2 - 4 / 4),     # tasmax >= thresh > tas
        (18, 6, 12, (10 - 6) / 4),            # tas >= thresh > tasmin
        (20, 11, 15, 0),                      # tasmin > thresh
    ],
    ids=["above_max", "between_mean_and_max", "between_min_and_mean", "below_min"],
)
def test_degree_days_below_approximation__each_branch(tx, tn, tm, expected):
    assert float(_hdd([tx] * 3, [tn] * 3, [tm] * 3, freq="D")[0]) == approx(expected)


@pytest.mark.parametrize(
    "tx,tn,tm,expected",
    [
        (10, 0, 3, (10 - 0) / 2),             # thresh == tasmax: second branch
        (18, 2, 10, (10 - 2) / 4),            # thresh == tas: third branch
        (18, 10, 12, 0),                      # thresh == tasmin
    ],
    ids=["at_max", "at_mean", "at_min"],
)
def test_degree_days_below_approximation__boundaries(tx, tn, tm, expected):
    assert float(_hdd([tx] * 3, [tn] * 3, [tm] * 3, freq="D")[0]) == approx(expected)


def test_degree_days_below_approximation__sums_over_resampling_period():
    # 31 January days and 2 February days, each contributing 10 - 3 = 7.
    n = 33
    got = _hdd([8] * n, [0] * n, [3] * n, freq="MS")
    np.testing.assert_allclose(got.values, [31 * 7, 2 * 7])


def test_degree_days_below_approximation__kelvin_input_celsius_threshold():
    # Temperature differences are the same in K and degC.
    got = _hdd([14 + 273.15] * 3, [2 + 273.15] * 3, [7 + 273.15] * 3, freq="D", units="K")
    assert float(got[0]) == pytest.approx(3.0, abs=1e-6)
