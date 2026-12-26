"""Expected values come from documented formulas, cited papers or mathematical identities only."""
import math

import jax

jax.config.update("jax_enable_x64", True)

import chemicals.utils
import numpy as np
import pandas as pd
import pytest
import riskfolio
import scikit_posthocs
import scoringrules as sr
import xarray as xr
import xclim.compute
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from scipy import integrate, special, stats
from scipy.signal.windows import dpss
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError


def approx(x, rel=1e-9, abs=1e-12):
    return pytest.approx(x, rel=rel, abs=abs)


# ---------------------------------------------------------------- WIS
def _is(y, l, u, a):
    # interval score, Bracher et al. (2021) eq. 1 (the paper cited by the docstring)
    return (u - l) + 2 / a * max(l - y, 0) + 2 / a * max(y - u, 0)


LOW, UP, ALPHA = np.array([-1.0, 0.0]), np.array([5.0, 3.0]), np.array([0.1, 0.5])


@pytest.mark.parametrize("y", [-4.0, 1.5, 4.0, 9.0])
def test_weighted_interval_score__explicit_weights_formula(y):
    w, w0, m = np.array([0.3, 0.7]), 0.9, 2.0
    # documented formula: (w0|y-m| + sum w_k IS_k) / (K + 0.5)
    exp = (w0 * abs(y - m) + sum(wk * _is(y, l, u, a) for wk, l, u, a in zip(w, LOW, UP, ALPHA))) / 2.5
    got = sr.weighted_interval_score(y, m, LOW, UP, ALPHA, w_median=w0, w_alpha=w)
    assert float(got) == approx(exp)


def test_weighted_interval_score__documented_default_weights_2_over_alpha():
    y, m = 4.0, 2.0
    # docstring: "default weight is the canonical weight w_k = 2/alpha_k and w_0 = 0.5".
    # NB this contradicts the cited paper (w_k = alpha_k/2), see the next test.
    exp = (0.5 * abs(y - m) + sum(2 / a * _is(y, l, u, a) for l, u, a in zip(LOW, UP, ALPHA))) / 2.5
    assert float(sr.weighted_interval_score(y, m, LOW, UP, ALPHA)) == approx(exp)


def test_weighted_interval_score__default_matches_cited_paper_alpha_over_2():
    y, m = 9.0, 2.0
    # Bracher et al. (2021), section 2.2: w_0 = 1/2, w_k = alpha_k/2
    exp = (0.5 * abs(y - m) + sum(a / 2 * _is(y, l, u, a) for l, u, a in zip(LOW, UP, ALPHA))) / 2.5
    assert float(sr.weighted_interval_score(y, m, LOW, UP, ALPHA)) == approx(exp)


def test_weighted_interval_score__approximates_crps_of_normal():
    # docstring: with default weights WIS ~ CRPS; normal CRPS closed form, Gneiting & Raftery (2007)
    y, K = 0.7, 200
    a = np.arange(1, K + 1) / (K + 1)
    got = sr.weighted_interval_score(y, 0.0, stats.norm.ppf(a / 2), stats.norm.ppf(1 - a / 2), a)
    crps = y * (2 * stats.norm.cdf(y) - 1) + 2 * stats.norm.pdf(y) - 1 / math.sqrt(math.pi)
    assert float(got) == pytest.approx(crps, rel=0.02)


def test_weighted_interval_score__vectorised_shape_and_values():
    y = np.array([-4.0, 1.5, 9.0])
    low, up = np.tile(LOW, (3, 1)), np.tile(UP, (3, 1))
    w = np.array([0.05, 0.25])
    got = np.asarray(sr.weighted_interval_score(y, np.full(3, 2.0), low, up, ALPHA, w_median=0.5, w_alpha=w))
    # documented formula applied elementwise
    exp = [(0.5 * abs(v - 2) + sum(wk * _is(v, l, u, a) for wk, l, u, a in zip(w, LOW, UP, ALPHA))) / 2.5 for v in y]
    assert got.shape == (3,)
    np.testing.assert_allclose(got, exp)


# ---------------------------------------------------------------- error spread
# Christensen et al. (2015): ES = (s^2 - e^2 - e s g)^2, e = ensemble mean - obs,
# s, g = ensemble standard deviation and skewness. Large ensembles make the
# biased/unbiased estimator choice (not documented) negligible.
SYM = np.tile([-1.0, 1.0], 10000)               # mean 0, s^2 1, g 0
SKEW = np.tile([0.0, 0.0, 0.0, 4.0], 5000)      # mean 1, s^2 3, s*g 2


@pytest.mark.parametrize("y,exp", [(0.0, 1.0), (2.0, 9.0), (-2.0, 9.0), (3.0, 64.0)])
def test_error_spread_score__symmetric_ensemble(y, exp):
    assert float(sr.error_spread_score(y, SYM)) == pytest.approx(exp, rel=1e-3)


@pytest.mark.parametrize("y,exp", [(3.0, 9.0), (-1.0, 25.0), (1.0, 9.0)])
def test_error_spread_score__skewed_ensemble_sign(y, exp):
    assert float(sr.error_spread_score(y, SKEW)) == pytest.approx(exp, rel=2e-3)


def test_error_spread_score__shift_and_scale():
    f = np.array([0.2, 1.0, 1.3, 4.0, 7.5])
    base = float(sr.error_spread_score(2.0, f))
    # identity: invariant to translation, homogeneous of degree 4
    assert float(sr.error_spread_score(12.0, f + 10)) == approx(base, rel=1e-8)
    assert float(sr.error_spread_score(6.0, 3 * f)) == approx(81 * base, rel=1e-8)


def test_error_spread_score__m_axis():
    f = np.array([[0.2, 1.0, 1.3, 4.0], [5.0, 2.0, 2.5, 2.0], [1.0, 9.0, 3.0, 3.0]])
    y = np.array([1.0, 3.0, 2.0])
    a = np.asarray(sr.error_spread_score(y, f))
    b = np.asarray(sr.error_spread_score(y, f.T, m_axis=0))
    assert a.shape == (3,)
    np.testing.assert_allclose(a, b)


# ---------------------------------------------------------------- hypergeometric CRPS
def _hyper_crps(y, m, n, k):
    # identity: CRPS = integral (F(t) - 1{y<=t})^2 dt, with the hypergeometric pmf
    pmf = {x: math.comb(m, x) * math.comb(n, k - x) / math.comb(m + n, k)
           for x in range(max(0, k - n), min(k, m) + 1)}
    pts = sorted({float(y), *map(float, range(0, k + 1))})
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        F = sum(p for x, p in pmf.items() if x <= a)
        total += (F - (y <= a)) ** 2 * (b - a)
    return total


@pytest.mark.parametrize("y,m,n,k", [
    (5, 7, 13, 12), (0, 4, 10, 3), (2.5, 6, 9, 5), (-2, 5, 8, 4), (11, 5, 8, 4),
])
def test_crps_hypergeometric__matches_crps_definition(y, m, n, k):
    assert float(sr.crps_hypergeometric(y, m, n, k)) == approx(_hyper_crps(y, m, n, k), rel=1e-8)


@pytest.mark.parametrize("y,m,n,k", [(5, 13, 7, 12), (2, 10, 3, 8), (1, 6, 0, 4)])
def test_crps_hypergeometric__more_successes_than_failures(y, m, n, k):
    # parameters are documented as any m, n >= 0; same CRPS identity.
    # (the docstring sum limit x<=n would be too small here; the support is x<=min(m,k))
    assert float(sr.crps_hypergeometric(y, m, n, k)) == approx(_hyper_crps(y, m, n, k), rel=1e-8, abs=1e-10)


def test_crps_hypergeometric__degenerate_is_absolute_error():
    # k = 0: point mass at 0, so CRPS = |y - 0| (identity)
    assert float(sr.crps_hypergeometric(3, 4, 6, 0)) == approx(3.0)


def test_crps_hypergeometric__broadcasts():
    y = np.array([0, 2, 4])
    got = np.asarray(sr.crps_hypergeometric(y, 5, 9, 6))
    np.testing.assert_allclose(got, [_hyper_crps(v, 5, 9, 6) for v in y], rtol=1e-8)


# ---------------------------------------------------------------- chao1_ci
# Equations of the EstimateS user guide, numbered as in the docstring.
def _loglinear(est, sobs, var, z):
    # eq. 13
    T = est - sobs
    K = math.exp(z * math.sqrt(math.log(1 + var / T ** 2)))
    return sobs + T / K, sobs + T * K


COUNTS = [1] * 5 + [2] * 3 + [4, 7, 20]   # F1=5, F2=3, Sobs=11


@pytest.mark.parametrize("z", [1.96, 1.0])
def test_chao1_ci__bias_corrected(z):
    f1, f2, s = 5, 3, 11
    est = s + f1 * (f1 - 1) / (2 * (f2 + 1))
    var = (f1 * (f1 - 1) / (2 * (f2 + 1)) + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
           + f1 ** 2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4))   # eq. 6
    assert chao1_ci(COUNTS, zscore=z) == approx(_loglinear(est, s, var, z))


def test_chao1_ci__uncorrected():
    f1, f2, s = 5, 3, 11
    r = f1 / f2
    est = s + f1 ** 2 / (2 * f2)
    var = f2 * (0.5 * r ** 2 + r ** 3 + 0.25 * r ** 4)             # eq. 5
    assert chao1_ci(COUNTS, bias_corrected=False) == approx(_loglinear(est, s, var, 1.96))


@pytest.mark.parametrize("bc", [True, False])
def test_chao1_ci__singletons_without_doubletons(bc):
    counts = [1, 1, 1, 1, 5, 9]
    f1, s = 4, 6
    est = s + f1 * (f1 - 1) / 2
    var = f1 * (f1 - 1) / 2 + f1 * (2 * f1 - 1) ** 2 / 4 - f1 ** 4 / (4 * est)   # eq. 7
    assert chao1_ci(counts, bias_corrected=bc) == approx(_loglinear(est, s, var, 1.96))


@pytest.mark.parametrize("counts", [[2, 2, 3, 5], [3, 4, 6], [2] * 20])
def test_chao1_ci__no_singletons(counts):
    s, n, z = len(counts), sum(counts), 1.96
    P = math.exp(-n / s)
    half = z * math.sqrt(s * P / (1 - P))
    exp = (max(s, s / (1 - P) - half), s / (1 - P) + half)        # eq. 14
    assert chao1_ci(counts) == approx(exp)


def test_chao1_ci__zeros_ignored():
    # identity: unobserved taxa do not contribute to Sobs, F1 or F2
    assert chao1_ci(COUNTS + [0, 0, 0]) == approx(chao1_ci(COUNTS))


# ---------------------------------------------------------------- mixing_power
Z, P = [0.2, 0.3, 0.5], [2.0, 5.0, 11.0]


@pytest.mark.parametrize("r", [1, 2, 3, -1, -2, -3, 0.5, -0.37, 4])
def test_mixing_power__documented_formula(r):
    exp = sum(z * p ** r for z, p in zip(Z, P)) ** (1 / r)        # prop^r = sum z prop^r
    assert chemicals.utils.mixing_power(Z, P, r) == approx(exp)


@pytest.mark.parametrize("r", [-2, -1, 0.5, 1, 2])
def test_mixing_power__identical_components(r):
    # identity: power mean of equal values is that value
    assert chemicals.utils.mixing_power([0.1, 0.4, 0.5], [3.3] * 3, r) == approx(3.3)


def test_mixing_power__power_mean_ordering():
    # power mean inequality
    v = [chemicals.utils.mixing_power(Z, P, r) for r in (-2, -1, 1, 2, 3)]
    assert v == sorted(v)


# ---------------------------------------------------------------- OSRT
GROUPS = [[3.1, 4.0, 2.8, 3.9, 3.3], [4.2, 5.1, 3.9, 4.8], [5.0, 6.2, 5.5, 4.9, 5.8, 6.0]]


def _df(groups):
    return pd.DataFrame({"v": [x for g in groups for x in g],
                         "g": [i for i, g in enumerate(groups) for _ in g]})


def _hayter_stat(groups):
    # Hayter (1990), unbalanced form: max_{i<j} (xbar_j - xbar_i) / sqrt(MSE/2 (1/n_i + 1/n_j))
    N, k = sum(map(len, groups)), len(groups)
    mse = sum(((np.array(g) - np.mean(g)) ** 2).sum() for g in groups) / (N - k)
    h = max((np.mean(groups[j]) - np.mean(groups[i])) / math.sqrt(mse / 2 * (1 / len(groups[i]) + 1 / len(groups[j])))
            for i in range(k) for j in range(i + 1, k))
    return h, N - k


def _run(groups):
    return scikit_posthocs.test_osrt(_df(groups), val_col="v", group_col="g")


def test_osrt__statistic_and_df():
    p, stat, df = _run(GROUPS)
    h, d = _hayter_stat(GROUPS)
    assert (stat, df) == (approx(h), d)


def test_osrt__p_value_from_tukey_distribution():
    # docstring Notes: "P values are computed from the Tukey distribution"
    p, _, _ = _run(GROUPS)
    h, d = _hayter_stat(GROUPS)
    assert p == approx(stats.studentized_range.sf(h, 3, d), rel=1e-6, abs=1e-9)


def test_osrt__two_groups_p_is_one_sided_t():
    # Hayter (1990), cited: ONE-SIDED studentised range; for k=2 it is the one-sided t test.
    # NB conflicts with the "Tukey distribution" note, which gives the two-sided value.
    g = GROUPS[:2]
    p, _, _ = _run(g)
    exp = stats.ttest_ind(g[1], g[0], alternative="greater").pvalue
    assert p == approx(exp, rel=1e-5)


def test_osrt__ordered_alternative_is_directional():
    # one-sided ordered alternative: decreasing means give a negative statistic
    g = GROUPS[::-1]
    _, stat, _ = _run(g)
    assert stat == approx(_hayter_stat(g)[0])
    assert stat < 0


def test_osrt__location_scale_invariance():
    a = _run(GROUPS)
    b = _run([[10 * x + 7 for x in g] for g in GROUPS])
    assert b[1] == approx(a[1]) and b[0] == approx(a[0], rel=1e-6)


# ---------------------------------------------------------------- invwishart entropy
def _iw_entropy(df, scale):
    # identity -E[ln f] applied to the documented density, using
    # S^-1 ~ Wishart(df, scale^-1): E tr(scale S^-1) = df p,
    # E ln|S| = ln|scale| - p ln 2 - sum_i digamma((df-i)/2)
    S = np.atleast_2d(scale)
    p = S.shape[0]
    ld = np.linalg.slogdet(S)[1]
    psi = sum(special.digamma((df - i) / 2) for i in range(p))
    return special.multigammaln(df / 2, p) + df * p / 2 + (p + 1) / 2 * (ld - p * math.log(2)) - (df + p + 1) / 2 * psi


@pytest.mark.parametrize("df,scale", [(1, 1.0), (6, 1.0), (4.5, 3.0), (30, 0.2)])
def test_invwishart_entropy__univariate_is_inverse_gamma(df, scale):
    # docstring: W^-1_1(df, scale) is inverse gamma(df/2, scale/2); entropy a + ln(b Gamma(a)) - (1+a) psi(a)
    a, b = df / 2, scale / 2
    exp = a + math.log(b) + math.lgamma(a) - (1 + a) * special.digamma(a)
    assert stats.invwishart.entropy(df, scale) == approx(exp)


@pytest.mark.parametrize("df,scale", [
    (2, np.eye(2)), (7, np.array([[2.0, 0.6], [0.6, 1.5]])), (5.5, np.diag([0.5, 2.0, 4.0])),
    (50, np.eye(4) + 0.3),
])
def test_invwishart_entropy__multivariate(df, scale):
    assert stats.invwishart.entropy(df, scale) == approx(_iw_entropy(df, scale))


def test_invwishart_entropy__scaling():
    # change of variables: S -> cS shifts entropy by p(p+1)/2 ln c
    S = np.array([[2.0, 0.6], [0.6, 1.5]])
    d = stats.invwishart.entropy(6, 5 * S) - stats.invwishart.entropy(6, S)
    assert d == approx(3 * math.log(5))


def test_invwishart_entropy__numerical_integral():
    # definition of differential entropy, documented 1-D density
    nu, psi = 7.0, 2.0
    def f(s):
        lf = nu / 2 * math.log(psi) - nu / 2 * math.log(2) - math.lgamma(nu / 2) - (nu + 2) / 2 * math.log(s) - psi / (2 * s)
        return -math.exp(lf) * lf
    exp = integrate.quad(f, 1e-4, np.inf, limit=200)[0]
    assert stats.invwishart.entropy(nu, psi) == pytest.approx(exp, rel=1e-6)


# ---------------------------------------------------------------- yulesimon cdf
@pytest.mark.parametrize("alpha", [0.3, 1.0, 2.5, 11.0])
def test_yulesimon_cdf__sum_of_documented_pmf(alpha):
    k = np.arange(1, 40)
    exp = np.cumsum(alpha * special.beta(k, alpha + 1))     # documented pmf
    np.testing.assert_allclose(stats.yulesimon.cdf(k, alpha), exp, rtol=1e-10)


def test_yulesimon_cdf__alpha_one_closed_form():
    # identity: alpha=1 gives pmf 1/(k(k+1)), cdf k/(k+1)
    k = np.array([1, 2, 10, 1000])
    np.testing.assert_allclose(stats.yulesimon.cdf(k, 1), k / (k + 1), rtol=1e-12)


def test_yulesimon_cdf__support_and_floor():
    # support k = 1, 2, ...; cdf is a right-continuous step function
    np.testing.assert_allclose(stats.yulesimon.cdf([-3, 0, 0.999, 1, 1.999, 2.5], 1),
                               [0, 0, 0, 0.5, 0.5, 2 / 3])
    assert stats.yulesimon.cdf(np.inf, 2) == 1


def test_yulesimon_cdf__loc_shift():
    # docstring: f(k, alpha, loc) equals f(k - loc, alpha)
    assert stats.yulesimon.cdf(9, 2.5, loc=4) == approx(stats.yulesimon.cdf(5, 2.5))


def test_yulesimon_cdf__far_tail():
    # Wikipedia (cited): cdf = 1 - k B(k, alpha+1)
    k, a = 10 ** 8, 0.5
    exp = 1 - math.exp(math.log(k) + math.lgamma(k) + math.lgamma(a + 1) - math.lgamma(k + a + 1))
    assert stats.yulesimon.cdf(k, a) == pytest.approx(exp, rel=1e-6)


def test_yulesimon_cdf__invalid_alpha_is_nan():
    # alpha > 0 is required (docstring); scipy distributions return nan otherwise
    assert np.isnan(stats.yulesimon.cdf(3, -1.0))


# ---------------------------------------------------------------- MSLE
YT, YP = np.array([1.0, 2.0, 3.0, 10.0]), np.array([1.5, 2.0, 5.0, 7.0])
SQ = (np.log1p(YT) - np.log1p(YP)) ** 2      # documented summand


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__documented_formula(root):
    exp = math.sqrt(SQ.mean()) if root else SQ.mean()
    assert float(MeanSquaredLogError(square_root=root)(YT, YP)) == approx(exp)


def test_mean_squared_log_error__multioutput():
    t = np.column_stack([YT, YT * 3])
    p = np.column_stack([YP, YP])
    raw = ((np.log1p(t) - np.log1p(p)) ** 2).mean(axis=0)
    np.testing.assert_allclose(MeanSquaredLogError(multioutput="raw_values")(t, p), raw)
    assert float(MeanSquaredLogError()(t, p)) == approx(raw.mean())


def test_mean_squared_log_error__sample_weight():
    w = np.array([1.0, 2.0, 3.0, 4.0])
    got = MeanSquaredLogError().evaluate(YT, YP, sample_weight=w)
    assert float(got) == approx((w * SQ).sum() / w.sum())   # weighted mean


def test_mean_squared_log_error__by_index():
    got = MeanSquaredLogError().evaluate_by_index(YT, YP)
    np.testing.assert_allclose(np.ravel(got), SQ)


def test_mean_squared_log_error__by_index_root_jackknife():
    # evaluate_by_index docstring: default is jackknife pseudo-values n*M - (n-1)*M_(-i)
    n = len(SQ)
    exp = [n * math.sqrt(SQ.mean()) - (n - 1) * math.sqrt(np.delete(SQ, i).mean()) for i in range(n)]
    got = MeanSquaredLogError(square_root=True).evaluate_by_index(YT, YP)
    np.testing.assert_allclose(np.ravel(got), exp)


# ---------------------------------------------------------------- multitaper PSD
SF = 200.0


def _noise(n=2000, seed=0):
    return np.random.default_rng(seed).standard_normal(n)


def _psd(x, **kw):
    return psd_array_multitaper(x, SF, verbose=False, **kw)


def test_psd_array_multitaper__frequency_grid():
    _, f = _psd(_noise(), fmin=10, fmax=40)
    full = np.fft.rfftfreq(2000, 1 / SF)                  # DFT frequencies
    np.testing.assert_allclose(f, full[(full >= 10) & (full <= 40)])


def test_psd_array_multitaper__full_normalization_divides_by_sfreq():
    x = _noise()
    a, _ = _psd(x, normalization="length")
    b, _ = _psd(x, normalization="full")
    # docstring: "full" is normalised by the sampling rate as well as the length
    np.testing.assert_allclose(b, a / SF, rtol=1e-10)


def test_psd_array_multitaper__full_psd_integrates_to_variance():
    x = 3 * _noise(8000)
    psd, f = _psd(x, normalization="full")
    # Parseval: the one-sided power spectral density integrates to the variance
    assert psd.sum() * (f[1] - f[0]) == pytest.approx(x.var(), rel=0.05)


def test_psd_array_multitaper__sinusoid_peak():
    t = np.arange(1000) / SF
    psd, f = _psd(np.sin(2 * np.pi * 30 * t), bandwidth=2.0)
    band = np.abs(f - 30) <= 1.0                            # +- bandwidth/2
    assert abs(f[psd.argmax()] - 30) <= 1.0
    assert psd[band].sum() / psd.sum() > 0.9                # DPSS spectral concentration


def test_psd_array_multitaper__scaling_dc_and_shape():
    x = np.stack([_noise(seed=1), _noise(seed=2)])
    a, f = _psd(x)
    b, _ = _psd(5 * x + 100)
    assert a.shape == (2, len(f))
    np.testing.assert_allclose(b, 25 * a, rtol=1e-8)        # quadratic; DC removed
    np.testing.assert_allclose(_psd(x[1])[0], a[1])


def test_psd_array_multitaper__complex_output_taper_count():
    n = 1000
    out, f, w = _psd(_noise(n), output="complex")
    # default bandwidth 8*sfreq/n gives half time-bandwidth 4; low_bias keeps >90% concentration
    _, ratios = dpss(n, 4, Kmax=8, return_ratios=True)
    k = int((ratios > 0.9).sum())
    assert out.shape == (k, len(f))
    assert np.iscomplexobj(out)
    assert np.asarray(w).size == k


# ---------------------------------------------------------------- cholesky_update
def _spd(d, seed):
    A = np.random.default_rng(seed).standard_normal((d, d))
    return A @ A.T + d * np.eye(d)


@pytest.mark.parametrize("coef", [1.0, 2.5, 0.0, -0.3])
def test_cholesky_update__matches_direct_factorisation(coef):
    A = _spd(5, 0)
    L = np.linalg.cholesky(A)
    x = np.random.default_rng(1).standard_normal(5)
    x *= 1 / np.linalg.norm(np.linalg.solve(L, x))          # keeps downdate positive definite
    got = np.asarray(cholesky_update(L, x, coef))
    # uniqueness of the Cholesky factor of L L^T + coef x x^T
    np.testing.assert_allclose(got, np.linalg.cholesky(A + coef * np.outer(x, x)), atol=1e-10)


def test_cholesky_update__default_coef_is_one():
    L = np.linalg.cholesky(_spd(3, 2))
    x = np.array([1.0, -2.0, 0.5])
    R = np.asarray(cholesky_update(L, x))
    np.testing.assert_allclose(R @ R.T, L @ L.T + np.outer(x, x), atol=1e-10)
    np.testing.assert_allclose(R, np.tril(R))


def test_cholesky_update__batched():
    L = np.stack([np.linalg.cholesky(_spd(4, s)) for s in (3, 4)])
    x = np.random.default_rng(5).standard_normal((2, 4))
    R = np.asarray(cholesky_update(L, x, 0.7))
    exp = np.linalg.cholesky(L @ L.transpose(0, 2, 1) + 0.7 * x[:, :, None] * x[:, None, :])
    np.testing.assert_allclose(R, exp, atol=1e-10)


# ---------------------------------------------------------------- owa_cvrg_scenarios
def _cvar(loss, probs, a):
    # Rockafellar & Uryasev (2002): min_t t + E[(L - t)+]/a; minimum is at an atom
    return min(t + (probs * np.maximum(loss - t, 0)).sum() / a for t in loss)


X = np.array([0.03, -0.08, 0.01, 0.12, -0.02, -0.15, 0.07, 0.00, 0.05, -0.04])
UNEVEN = np.array([0.05, 0.15, 0.1, 0.02, 0.2, 0.03, 0.08, 0.17, 0.11, 0.09])


def _value(probs, alpha, beta=None):
    w = riskfolio.owa_cvrg_scenarios(X.reshape(-1, 1), probs.reshape(-1, 1), alpha=alpha, beta=beta)
    w = np.asarray(w)
    assert w.shape == (len(X), 1)                            # documented Tx1
    return float(w.ravel() @ np.sort(X))                     # OWA: weights on ordered returns


@pytest.mark.parametrize("probs", [np.full(10, 0.1), UNEVEN], ids=["equal", "uneven"])
@pytest.mark.parametrize("alpha,beta", [(0.05, None), (0.25, 0.25), (0.13, 0.37)])
def test_owa_cvrg_scenarios__equals_cvar_of_losses_plus_gains(probs, alpha, beta):
    # CVaR range (Cajas, OWA portfolio optimization) = CVaR_alpha(-X) + CVaR_beta(X)
    b = alpha if beta is None else beta
    assert _value(probs, alpha, beta) == approx(_cvar(-X, probs, alpha) + _cvar(X, probs, b), rel=1e-8)


def test_owa_cvrg_scenarios__weights_sum_to_zero():
    # each CVaR leg has total weight of magnitude 1, with opposite signs
    w = riskfolio.owa_cvrg_scenarios(X.reshape(-1, 1), UNEVEN.reshape(-1, 1), alpha=0.2, beta=0.3)
    assert float(np.sum(w)) == pytest.approx(0, abs=1e-10)


# ---------------------------------------------------------------- degree days below
def _da(vals, units="degC"):
    t = pd.date_range("2001-01-30", periods=len(vals), freq="D")
    return xr.DataArray(np.array(vals, float), coords={"time": t}, dims="time", attrs={"units": units})


def _dd(tx, tn, tm, thresh="10 degC", freq="YS"):
    if len(tx) == 1:  # xclim needs >= 3 dates to check the daily frequency
        tx, tn, tm = tx * 3, tn * 3, tm * 3
    out = xclim.compute.degree_days_below_approximation(_da(tx), _da(tn), _da(tm), thresh=thresh, freq=freq)
    return out


@pytest.mark.parametrize("tx,tm,tn,exp", [
    (8, 5, 1, 10 - 5),                      # thresh > tasmax
    (14, 8, 4, (10 - 4) / 2 - (14 - 10) / 4),  # tasmax >= thresh > tas
    (18, 12, 6, (10 - 6) / 4),              # tas >= thresh > tasmin
    (20, 16, 12, 0),                        # tasmin > thresh
    (10, 7, 2, (10 - 2) / 2),               # thresh == tasmax: second case
    (16, 10, 6, (10 - 6) / 4),              # thresh == tas: third case
    (18, 14, 10, 0),                        # thresh == tasmin
])
def test_degree_days_below_approximation__documented_cases(tx, tm, tn, exp):
    assert _dd([tx], [tn], [tm]).values[0] == approx(3 * exp)   # 3 identical days


def test_degree_days_below_approximation__monthly_sum():
    # 30 Jan, 31 Jan, 1 Feb, 2 Feb with the four documented cases
    out = _dd([8, 14, 18, 20], [1, 4, 6, 12], [5, 8, 12, 16], freq="MS")
    np.testing.assert_allclose(out.values, [5 + 2, 1 + 0])


def test_degree_days_below_approximation__threshold_units():
    a = _dd([14], [4], [8], thresh="283.15 K")
    assert a.values[0] == approx(3 * 2.0, rel=1e-8)   # 283.15 K = 10 degC, 3 days


def test_degree_days_below_approximation__output_units():
    # degree days are a temperature-time integral
    from xclim.core.units import units2pint
    u = units2pint(_dd([8], [1], [5]).attrs["units"])
    assert u.dimensionality == units2pint("K d").dimensionality
