"""Tests for 13 library functions.

Expected values come from the documented formula, a cited paper, or a
mathematical identity (named in the comment above each test), never from
reading or running the implementation.
"""
import math

import jax
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import stats
from scipy.signal.windows import dpss
from scipy.special import beta as beta_fn
from scipy.special import digamma, gammaln, multigammaln

import scikit_posthocs as sp
import scoringrules as sr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from riskfolio import owa_cvrg_scenarios
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------- WIS
def _interval_score(y, lo, up, a):
    # Interval score, Bracher et al. (2021), PLOS Comp Biol 17:e1008618, eq. 1
    return (up - lo) + 2 / a * max(lo - y, 0) + 2 / a * max(y - up, 0)


@pytest.mark.parametrize("y", [-3.0, 0.4, 5.0])
def test_weighted_interval_score__explicit_weights_follow_docstring_formula(y):
    # Docstring formula: (w0|y-m| + sum wk IS_k) / (K + 0.5)
    m, lo, up = 0.5, np.array([-1.0, 0.0]), np.array([2.0, 1.0])
    al, w, w0 = np.array([0.1, 0.5]), np.array([0.3, 0.7]), 0.9
    exp = (w0 * abs(y - m) + sum(
        w[k] * _interval_score(y, lo[k], up[k], al[k]) for k in range(2))) / 2.5
    got = sr.weighted_interval_score(y, m, lo, up, al, w_median=w0, w_alpha=w)
    assert float(got) == pytest.approx(exp)


def test_weighted_interval_score__default_weights_are_those_of_cited_paper():
    # Bracher et al. (cited): w_k = alpha_k/2, w_0 = 1/2. NB the docstring says
    # w_k = 2/alpha_k, which contradicts the paper and its own WIS ~ CRPS claim.
    y, m = 3.0, 0.0
    lo, up = np.array([-2.0, -1.0]), np.array([2.0, 1.0])
    al = np.array([0.1, 0.5])
    exp = (0.5 * abs(y - m) + sum(
        al[k] / 2 * _interval_score(y, lo[k], up[k], al[k]) for k in range(2))) / 2.5
    assert float(sr.weighted_interval_score(y, m, lo, up, al)) == pytest.approx(exp)


def test_weighted_interval_score__default_wis_approximates_crps_of_normal():
    # Docstring: WIS ~ CRPS for the default weights. CRPS of N(0,1) at y is
    # y(2Phi(y)-1) + 2phi(y) - 1/sqrt(pi) (Gneiting & Raftery 2007).
    al = np.arange(1, 100) / 100.0
    lo, up = stats.norm.ppf(al / 2), stats.norm.ppf(1 - al / 2)
    y = 1.3
    crps = y * (2 * stats.norm.cdf(y) - 1) + 2 * stats.norm.pdf(y) - 1 / math.sqrt(math.pi)
    got = sr.weighted_interval_score(y, 0.0, lo, up, al)
    assert float(got) == pytest.approx(crps, rel=0.02)


def test_weighted_interval_score__perfect_point_forecast_scores_zero():
    # Identity: every term of the formula vanishes when y = m = l = u
    al = np.array([0.2, 0.6])
    got = sr.weighted_interval_score(2.0, 2.0, np.full(2, 2.0), np.full(2, 2.0), al)
    assert float(got) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------- error-spread
# Christensen et al. (2015), QJRMS: ES = (s^2 - e^2 - e s g)^2, e = m - z,
# m, s, g = ensemble mean, standard deviation and skewness.
def test_error_spread_score__near_degenerate_ensemble_tends_to_error_fourth_power():
    # s -> 0 (g = 0 by symmetry) so ES -> e^4; exact s = 0 leaves g undefined
    fct = 2.0 + np.array([-1e-6, 0.0, 1e-6])
    assert float(sr.error_spread_score(5.0, fct)) == pytest.approx(81.0)


@pytest.mark.parametrize("z, exp", [(3.0, 9.0), (-1.0, 25.0)])
def test_error_spread_score__skewed_ensemble_matches_paper_formula(z, exp):
    # 75% zeros, 25% fours: m=1, s^2=3, s*g = 6/3 = 2. Huge ensemble makes the
    # choice of ddof irrelevant.
    fct = np.tile([0.0, 0.0, 0.0, 4.0], 50_000)
    assert float(sr.error_spread_score(z, fct)) == pytest.approx(exp, rel=1e-3)


def test_error_spread_score__affine_invariance_and_fourth_power_scaling():
    # Identity: translation leaves ES unchanged, scaling by a gives a^4 ES
    x, y = np.array([0.1, 0.5, 2.0, 3.7, 9.0]), 1.5
    base = float(sr.error_spread_score(y, x))
    assert float(sr.error_spread_score(y + 7, x + 7)) == pytest.approx(base)
    assert float(sr.error_spread_score(3 * y, 3 * x)) == pytest.approx(81 * base)


def test_error_spread_score__m_axis_selects_ensemble_dimension():
    # Identity: moving the ensemble axis must not change the result
    x = np.array([[0.0, 1.0, 5.0], [2.0, 2.5, 3.0]])
    y = np.array([1.0, 4.0])
    np.testing.assert_allclose(sr.error_spread_score(y, x.T, m_axis=0),
                               sr.error_spread_score(y, x))


# ------------------------------------------------------- hypergeometric CRPS
def _hyper_crps(y, m, n, k):
    # Energy form E|X-y| - E|X-X'|/2 (Gneiting & Raftery 2007, eq. 21)
    xs = np.arange(0, k + 1)
    p = np.array([math.comb(m, x) * math.comb(n, k - x) for x in xs], float)
    p /= math.comb(m + n, k)
    return float(p @ np.abs(xs - y) - 0.5 * p @ np.abs(xs[:, None] - xs[None, :]) @ p)


@pytest.mark.parametrize("y", [0, 2, 5, 9, 2.5, -1])
def test_crps_hypergeometric__matches_crps_definition(y):
    got = sr.crps_hypergeometric(y, 7, 13, 12)
    assert float(got) == pytest.approx(_hyper_crps(y, 7, 13, 12))


def test_crps_hypergeometric__more_successes_than_failures():
    # Same definition. The docstring sums x=0..n, but the support reaches
    # min(m, k), which exceeds n here.
    got = sr.crps_hypergeometric(4, 7, 3, 5)
    assert float(got) == pytest.approx(_hyper_crps(4, 7, 3, 5))


def test_crps_hypergeometric__point_mass_reduces_to_absolute_error():
    # Identity: k = m+n forces X = m, and CRPS of a point mass is |y - m|
    assert float(sr.crps_hypergeometric(1, 4, 6, 10)) == pytest.approx(3.0)


# ---------------------------------------------------------------- chao1 CI
# EstimateS user guide (cited by the docstring), equations as recalled here:
# 5/6/7 variances of Chao1, 8 variance without singletons, 13 log-normal CI,
# 14 CI without singletons. Point estimates as in the skbio chao1 docstring.
def _eq13(s_obs, s_est, var, z):
    t = s_est - s_obs
    c = math.exp(z * math.sqrt(math.log(1 + var / t**2)))
    return s_obs + t / c, s_obs + t * c


COUNTS = [1, 1, 1, 1, 1, 2, 2, 5, 9]  # S=9, F1=5, F2=2


@pytest.mark.parametrize("z", [1.96, 1.0])
def test_chao1_ci__bias_corrected_uses_equations_6_and_13(z):
    f1, f2, s = 5, 2, 9
    est = s + f1 * (f1 - 1) / (2 * (f2 + 1))
    var = (f1 * (f1 - 1) / (2 * (f2 + 1))
           + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
           + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4))
    assert chao1_ci(COUNTS, zscore=z) == pytest.approx(_eq13(s, est, var, z))


def test_chao1_ci__uncorrected_uses_equations_5_and_13():
    f1, f2, s = 5, 2, 9
    r = f1 / f2
    est = s + f1**2 / (2 * f2)
    var = f2 * (r**2 / 2 + r**3 + r**4 / 4)
    got = chao1_ci(COUNTS, bias_corrected=False)
    assert got == pytest.approx(_eq13(s, est, var, 1.96))


def test_chao1_ci__singletons_without_doubletons_uses_equations_7_and_13():
    counts = [1, 1, 1, 1, 3, 4, 7]  # S=7, F1=4, F2=0
    f1, s = 4, 7
    est = s + f1 * (f1 - 1) / 2
    var = f1 * (f1 - 1) / 2 + f1 * (2 * f1 - 1) ** 2 / 4 - f1**4 / (4 * est)
    assert chao1_ci(counts) == pytest.approx(_eq13(s, est, var, 1.96))


def test_chao1_ci__no_singletons_uses_equation_14():
    counts = [2, 2, 3, 4]  # S=4, N=11
    s, n, z = 4, 11, 1.96
    p = math.exp(-n / s)
    sd = math.sqrt(s * p * (1 - p))
    exp = (max(s, (s - z * sd) / (1 - p)), (s + z * sd) / (1 - p))
    assert chao1_ci(counts) == pytest.approx(exp)


def test_chao1_ci__unobserved_zero_counts_are_ignored():
    # Identity: OTUs with zero counts were not observed
    assert chao1_ci(COUNTS + [0, 0, 0]) == pytest.approx(chao1_ci(COUNTS))


# ------------------------------------------------------------- mixing power
def test_mixing_power__docstring_inputs_follow_formula():
    # Formula: prop_mix^r = sum z_i prop_i^r
    exp = (0.258 * 0.1692**-2 + 0.742 * 0.1528**-2) ** -0.5
    assert mixing_power([0.258, 0.742], [0.1692, 0.1528], -2) == pytest.approx(exp)


@pytest.mark.parametrize("r", [1, -1, 2, -3, 0.5, 3.7])
def test_mixing_power__general_exponent_matches_formula(r):
    z, p = [0.2, 0.3, 0.5], [1.5, 4.0, 10.0]
    exp = sum(a * b**r for a, b in zip(z, p)) ** (1 / r)
    assert mixing_power(z, p, r) == pytest.approx(exp)


def test_mixing_power__equal_properties_are_preserved():
    # Identity: with sum z = 1 and all prop = c, the mixture is c
    assert mixing_power([0.1, 0.4, 0.5], [7.0] * 3, -2) == pytest.approx(7.0)


# -------------------------------------------------------------------- OSRT
# Hayter (1990): h = max_{i<j} (mean_j - mean_i) / sqrt(s^2/2 (1/n_i + 1/n_j)),
# s^2 pooled variance on N-k df; docstring: p from the Tukey distribution.
def _osrt(groups):
    k = len(groups)
    df = sum(map(len, groups)) - k
    s2 = sum(((g - g.mean()) ** 2).sum() for g in groups) / df
    h = max((groups[j].mean() - groups[i].mean())
            / math.sqrt(s2 / 2 * (1 / len(groups[i]) + 1 / len(groups[j])))
            for i in range(k) for j in range(i + 1, k))
    return stats.studentized_range.sf(h, k, df), h, df


def _frame(groups):
    return pd.DataFrame({
        "g": np.repeat(list("abcd")[: len(groups)], [len(g) for g in groups]),
        "v": np.concatenate(groups),
    })


@pytest.mark.parametrize("groups", [
    [[1, 2, 3, 5, 1], [12, 31, 54, 62, 12], [10, 12, 6, 74, 11]],
    [[3, 4, 6, 5], [5, 7, 6, 8, 9, 7], [8, 9, 12]],
], ids=["balanced", "unbalanced"])
def test_osrt__matches_hayter_statistic_pvalue_and_df(groups):
    groups = [np.array(g, float) for g in groups]
    p, h, df = sp.test_osrt(_frame(groups), val_col="v", group_col="g")
    ep, eh, edf = _osrt(groups)
    assert df == edf
    assert h == pytest.approx(eh)
    assert p == pytest.approx(ep, rel=1e-6)


def test_osrt__two_groups_equals_two_sample_t_test():
    # Identity: for k=2 the studentized range is sqrt(2)|t|
    a, b = np.array([1.0, 2, 4, 3]), np.array([3.0, 6, 5, 7, 4])
    t = stats.ttest_ind(b, a)
    p, h, df = sp.test_osrt(_frame([a, b]), val_col="v", group_col="g")
    assert df == 7
    assert h == pytest.approx(math.sqrt(2) * t.statistic)
    assert p == pytest.approx(t.pvalue, rel=1e-6)


def test_osrt__reversed_ordering_gives_negative_statistic_and_p_near_one():
    # Ordered alternative: strictly decreasing means give h < 0, P(Q > h) = 1
    groups = [np.array([9.0, 10, 11]), np.array([5.0, 6, 7]), np.array([1.0, 2, 3])]
    p, h, _ = sp.test_osrt(_frame(groups), val_col="v", group_col="g")
    assert h < 0
    assert p == pytest.approx(1.0)


# ---------------------------------------------------- inverse Wishart entropy
def _iw_entropy(df, scale):
    # Gupta & Srivastava (2010), cited by the scipy docstring
    scale = np.atleast_2d(scale)
    p = scale.shape[0]
    psi_p = sum(digamma((df - i) / 2) for i in range(p))
    return (multigammaln(df / 2, p) + df * p / 2
            + (p + 1) / 2 * np.linalg.slogdet(scale / 2)[1]
            - (df + p + 1) / 2 * psi_p)


@pytest.mark.parametrize("df, scale", [(1, 1.0), (6, 1.0), (7.5, 3.0)])
def test_invwishart_entropy__one_dimension_equals_inverse_gamma(df, scale):
    # Docstring: W^-1_1 is inverse gamma(df/2, scale/2); its entropy is
    # a + ln(b Gamma(a)) - (1+a) psi(a)
    a, b = df / 2, scale / 2
    exp = a + math.log(b) + gammaln(a) - (1 + a) * digamma(a)
    assert stats.invwishart.entropy(df, scale) == pytest.approx(exp)


@pytest.mark.parametrize("df, scale", [
    (2, np.eye(2)),
    (5, np.array([[2.0, 0.5], [0.5, 1.0]])),
    (11, np.diag([1.0, 4.0, 9.0]) + 0.3),
])
def test_invwishart_entropy__multivariate_matches_cited_formula(df, scale):
    assert stats.invwishart.entropy(df, scale) == pytest.approx(_iw_entropy(df, scale))


def test_invwishart_entropy__scaling_identity():
    # h(cX) = h(X) + dim ln c, dim = p(p+1)/2, and cX ~ W^-1(df, c*scale)
    s = np.array([[2.0, 0.5], [0.5, 1.0]])
    diff = stats.invwishart.entropy(6, 5 * s) - stats.invwishart.entropy(6, s)
    assert diff == pytest.approx(3 * math.log(5))


# ----------------------------------------------------------- Yule-Simon CDF
@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.5, 11.0])
def test_yulesimon_cdf__matches_closed_form(alpha):
    # F(k) = 1 - k B(k, alpha+1) (Wikipedia, cited by the docstring)
    k = np.arange(1, 30)
    np.testing.assert_allclose(stats.yulesimon.cdf(k, alpha),
                               1 - k * beta_fn(k, alpha + 1), rtol=1e-10)


def test_yulesimon_cdf__is_cumulative_sum_of_documented_pmf():
    # pmf = alpha B(k, alpha+1) (docstring)
    k = np.arange(1, 50)
    np.testing.assert_allclose(stats.yulesimon.cdf(k, 1.7),
                               np.cumsum(1.7 * beta_fn(k, 2.7)), rtol=1e-10)


def test_yulesimon_cdf__zero_below_support():
    # Docstring: support k = 1, 2, 3, ...
    assert stats.yulesimon.cdf(0, 2.0) == 0
    assert stats.yulesimon.cdf(-3, 2.0) == 0


def test_yulesimon_cdf__noninteger_argument_steps_at_integers():
    # CDF of an integer-valued variable: F(3.9) = F(3) = 1 - 3 B(3, 3)
    assert stats.yulesimon.cdf(3.9, 2.0) == pytest.approx(1 - 3 * beta_fn(3, 3.0))


def test_yulesimon_cdf__loc_shifts_distribution():
    # Docstring: cdf(k, alpha, loc) == cdf(k - loc, alpha)
    assert stats.yulesimon.cdf(8, 2.0, loc=5) == pytest.approx(1 - 3 * beta_fn(3, 3.0))


# --------------------------------------------------------------------- MSLE
YT = np.array([1.0, 2.0, 3.0, 10.0])
YP = np.array([1.5, 2.0, 5.0, 8.0])


def _sq(a, b):
    return (np.log1p(a) - np.log1p(b)) ** 2


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__matches_docstring_formula(root):
    exp = _sq(YT, YP).mean()
    exp = math.sqrt(exp) if root else exp
    assert float(MeanSquaredLogError(square_root=root)(YT, YP)) == pytest.approx(exp)


def test_mean_squared_log_error__multioutput_raw_and_uniform():
    # Per column formula; uniform_average is their mean
    yt, yp = np.column_stack([YT, YT * 3]), np.column_stack([YP, YP * 2])
    raw = _sq(yt, yp).mean(axis=0)
    got = MeanSquaredLogError(multioutput="raw_values")(yt, yp)
    np.testing.assert_allclose(np.asarray(got, float).ravel(), raw)
    assert float(MeanSquaredLogError()(yt, yp)) == pytest.approx(raw.mean())


def test_mean_squared_log_error__by_index_returns_pointwise_values():
    got = MeanSquaredLogError().evaluate_by_index(YT, YP)
    np.testing.assert_allclose(np.asarray(got, float).ravel(), _sq(YT, YP))


def test_mean_squared_log_error__rmsle_by_index_is_jackknife_pseudovalues():
    # evaluate_by_index docstring: default is jackknife pseudo-values,
    # n*theta - (n-1)*theta_(-i)
    n, e = len(YT), _sq(YT, YP)
    exp = [n * math.sqrt(e.mean()) - (n - 1) * math.sqrt(np.delete(e, i).mean())
           for i in range(n)]
    got = MeanSquaredLogError(square_root=True).evaluate_by_index(YT, YP)
    np.testing.assert_allclose(np.asarray(got, float).ravel(), exp)


# ------------------------------------------------------------ multitaper PSD
def _psd(x, sfreq, **kw):
    return psd_array_multitaper(x, sfreq, verbose=False, **kw)


def test_psd_array_multitaper__full_normalization_integrates_to_sine_power():
    # Parseval: a one-sided density of A sin integrates to A^2/2
    sfreq = 200.0
    x = 3.0 * np.sin(2 * np.pi * 30 * np.arange(1000) / sfreq)
    psd, f = _psd(x, sfreq, normalization="full")
    assert psd.sum() * (f[1] - f[0]) == pytest.approx(4.5, rel=1e-2)
    assert f[np.argmax(psd)] == pytest.approx(30, abs=4 * sfreq / 1000)


def test_psd_array_multitaper__full_equals_length_divided_by_sfreq():
    # Docstring: 'full' normalizes by sampling rate in addition to length
    x = np.random.default_rng(0).standard_normal(512)
    full, _ = _psd(x, 250.0, normalization="full")
    length, _ = _psd(x, 250.0, normalization="length")
    np.testing.assert_allclose(full, length / 250.0)


def test_psd_array_multitaper__quadratic_scaling_dc_removal_and_shape():
    # Power is quadratic in amplitude; remove_dc subtracts the mean
    x = np.random.default_rng(1).standard_normal((2, 3, 256))
    base, f = _psd(x, 100.0)
    assert base.shape == (2, 3, len(f))
    np.testing.assert_allclose(_psd(3 * x, 100.0)[0], 9 * base)
    np.testing.assert_allclose(_psd(x + 50, 100.0)[0], base, rtol=1e-8)


def test_psd_array_multitaper__frequency_limits_and_default_bandwidth():
    # Docstring: fmin/fmax bound the output; default bandwidth = 8*sfreq/n_times
    x = np.random.default_rng(2).standard_normal(400)
    psd, f = _psd(x, 100.0, fmin=10, fmax=20)
    assert f.min() >= 10 and f.max() <= 20 and len(psd) == len(f)
    np.testing.assert_allclose(psd, _psd(x, 100.0, fmin=10, fmax=20, bandwidth=2.0)[0])


def test_psd_array_multitaper__complex_output_uses_low_bias_tapers():
    # Docstring: low_bias keeps DPSS tapers with concentration > 0.9;
    # half-bandwidth NW = bandwidth * n / (2 sfreq) = 4
    n = 400
    x = np.random.default_rng(3).standard_normal((2, n))
    coefs, f, w = _psd(x, 100.0, output="complex")
    _, ratios = dpss(n, 4.0, Kmax=8, return_ratios=True)
    k = int((ratios > 0.9).sum())
    assert np.iscomplexobj(coefs)
    assert coefs.shape == (2, k, len(f))


# ---------------------------------------------------------- cholesky_update
def _spd(rng, d):
    a = rng.standard_normal((d, d))
    return a @ a.T + d * np.eye(d)


@pytest.mark.parametrize("coef", [1.0, 2.5, -0.5, 0.0])
def test_cholesky_update__equals_cholesky_of_updated_matrix(coef):
    # Identity: the Cholesky factor with positive diagonal is unique
    rng = np.random.default_rng(4)
    a = _spd(rng, 4)
    x = 0.4 * rng.standard_normal(4)
    got = cholesky_update(np.linalg.cholesky(a), x, coef)
    np.testing.assert_allclose(got, np.linalg.cholesky(a + coef * np.outer(x, x)),
                               atol=1e-10)


def test_cholesky_update__batched_inputs():
    # Same identity applied per batch element
    rng = np.random.default_rng(5)
    a = np.stack([_spd(rng, 3) for _ in range(2)])
    x = rng.standard_normal((2, 3))
    got = cholesky_update(np.linalg.cholesky(a), x, 1.5)
    exp = np.linalg.cholesky(a + 1.5 * x[:, :, None] * x[:, None, :])
    np.testing.assert_allclose(got, exp, atol=1e-10)


def test_cholesky_update__update_then_downdate_restores_factor():
    # Identity: +x x^T then -x x^T is a no-op
    rng = np.random.default_rng(6)
    L = np.linalg.cholesky(_spd(rng, 5))
    x = rng.standard_normal(5)
    got = cholesky_update(cholesky_update(L, x, 1.0), x, -1.0)
    np.testing.assert_allclose(got, L, atol=1e-10)


# ------------------------------------------------------- OWA CVaR range
def _cvar(x, p, a):
    # Rockafellar & Uryasev (2002): CVaR = min_t t + E[(loss - t)+]/a
    loss = -x
    return min(t + p @ np.maximum(loss - t, 0) / a for t in loss)


def _owa(x, w):
    # OWA risk measure (Cajas, cited): weights act on returns sorted ascending
    return float(np.ravel(w) @ np.sort(np.ravel(x)))


@pytest.mark.parametrize("alpha, beta", [(0.05, None), (0.1, 0.25), (0.33, 0.07)])
def test_owa_cvrg_scenarios__weights_give_cvar_of_losses_plus_cvar_of_gains(alpha, beta):
    rng = np.random.default_rng(7)
    x = rng.standard_normal(40)
    p = rng.dirichlet(np.ones(40))
    w = owa_cvrg_scenarios(x[:, None], p[:, None], alpha=alpha, beta=beta)
    b = alpha if beta is None else beta
    assert w.shape == (40, 1)
    assert _owa(x, w) == pytest.approx(_cvar(x, p, alpha) + _cvar(-x, p, b))


def test_owa_cvrg_scenarios__alpha_one_gives_zero_range():
    # Identity: CVaR_1(X) = -E[X], so the two terms cancel
    rng = np.random.default_rng(8)
    x, p = rng.standard_normal(15), rng.dirichlet(np.ones(15))
    w = owa_cvrg_scenarios(x[:, None], p[:, None], alpha=1.0)
    assert _owa(x, w) == pytest.approx(0.0, abs=1e-10)


def test_owa_cvrg_scenarios__tiny_levels_give_max_minus_min():
    # Identity: for alpha below every probability, CVaR is the worst case
    x = np.array([0.3, -2.0, 1.0, 4.0, -0.5])
    p = np.full(5, 0.2)
    w = owa_cvrg_scenarios(x[:, None], p[:, None], alpha=0.01)
    assert _owa(x, w) == pytest.approx(6.0)


# ----------------------------------------------- degree days below (approx.)
def _temps(values):
    t = pd.date_range("2001-01-30", periods=len(values), freq="D")
    return xr.DataArray(np.array(values, float), coords={"time": t}, dims="time",
                        attrs={"units": "degC", "cell_methods": "time: mean"})


def _dd(tx, tn, tm, thresh="10 degC", freq="YS"):
    return degree_days_below_approximation(
        _temps(tx), _temps(tn), _temps(tm), thresh=thresh, freq=freq)


@pytest.mark.parametrize("tx, tn, tm, exp", [
    (8, 2, 5, 10 - 5),                          # thresh > tasmax
    (14, 2, 6, (10 - 2) / 2 - (14 - 10) / 4),   # tasmax >= thresh > tas
    (18, 6, 12, (10 - 6) / 4),                  # tas >= thresh > tasmin
    (20, 12, 16, 0),                            # tasmin > thresh
], ids=["above_max", "between_mean_max", "between_min_mean", "below_min"])
def test_degree_days_below_approximation__each_documented_case(tx, tn, tm, exp):
    # Docstring piecewise formula (Spinoni et al. 2018)
    # three identical days (xclim needs >= 3 dates to infer the frequency)
    got = _dd([tx] * 3, [tn] * 3, [tm] * 3)
    assert got.values[0] == pytest.approx(3 * exp)


def test_degree_days_below_approximation__sums_over_each_period():
    # Degree days accumulate over freq: two days in January, two in February
    got = _dd([8, 14, 18, 20], [2, 2, 6, 12], [5, 6, 12, 16], freq="MS")
    np.testing.assert_allclose(got.values, [5 + 3, 1 + 0])


def test_degree_days_below_approximation__threshold_unit_is_converted():
    # Identity: 50 degF = 10 degC
    got = _dd([14] * 3, [2] * 3, [6] * 3, thresh="50 degF")
    assert got.values[0] == pytest.approx(9.0)
