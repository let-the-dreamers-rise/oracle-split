"""Tests whose expected values come from documentation, cited papers or identities."""

from math import comb

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import scikit_posthocs as sp
import scoringrules as sr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from riskfolio import owa_cvrg_scenarios
from scipy import stats
from scipy.special import beta as betafn, digamma, multigammaln
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation


# ---------------------------------------------------------------- WIS
def _interval_score(y, lo, up, a):
    # Interval score, Gneiting & Raftery (2007) eq. 43, used by Bracher et al. (cited).
    return (up - lo) + 2 / a * np.maximum(lo - y, 0) + 2 / a * np.maximum(y - up, 0)


def _wis(y, m, lo, up, a, w0, w):
    # Docstring formula: (w0|y-m| + sum w_k IS_k) / (K + 0.5).
    return (w0 * abs(y - m) + np.sum(w * _interval_score(y, lo, up, a))) / (len(a) + 0.5)


LO, UP, AL = np.array([-2.0, -1.0]), np.array([3.0, 2.0]), np.array([0.1, 0.5])


@pytest.mark.parametrize("y", [-5.0, 0.3, 6.0])
def test_weighted_interval_score__explicit_weights_follow_formula(y):
    w = np.array([0.7, 0.2])
    got = sr.weighted_interval_score(y, 0.5, LO, UP, AL, w_median=0.3, w_alpha=w)
    assert float(got) == pytest.approx(_wis(y, 0.5, LO, UP, AL, 0.3, w))


def test_weighted_interval_score__default_weights_as_documented():
    # Docstring: default w_k = 2/alpha_k and w_0 = 0.5.
    # NOTE: the cited paper (Bracher et al.) uses alpha_k/2, so these sources conflict.
    got = sr.weighted_interval_score(4.0, 0.5, LO, UP, AL)
    assert float(got) == pytest.approx(_wis(4.0, 0.5, LO, UP, AL, 0.5, 2 / AL))


@pytest.mark.parametrize("y", [0.0, 1.3])
def test_weighted_interval_score__default_approximates_normal_crps(y):
    # Docstring: WIS ~ CRPS. Normal CRPS closed form: Gneiting & Raftery (2007).
    a = np.arange(1, 100) / 100
    lo, up = stats.norm.ppf(a / 2), stats.norm.ppf(1 - a / 2)
    crps = y * (2 * stats.norm.cdf(y) - 1) + 2 * stats.norm.pdf(y) - 1 / np.sqrt(np.pi)
    got = sr.weighted_interval_score(y, 0.0, lo, up, a)
    assert float(got) == pytest.approx(crps, rel=0.03)


def test_weighted_interval_score__no_intervals_weight_perfect_forecast_is_zero():
    # Identity: every term of the formula vanishes for zero-width intervals at y.
    got = sr.weighted_interval_score(2.0, 2.0, np.full(2, 2.0), np.full(2, 2.0), AL)
    assert float(got) == pytest.approx(0.0)


# ---------------------------------------------------------------- error-spread
def _ess(mean, var, skew, y):
    # Christensen et al. (2015): (s^2 - e^2 - e s g)^2 with e = m - y.
    e, s = mean - y, np.sqrt(var)
    return (var - e**2 - e * s * skew) ** 2


# Large ensembles so that the choice of ddof in s and g does not matter.
SYM = np.tile([-1.0, 1.0], 20000)                 # mean 0, var 1, skew 0
SKEW = np.tile([0.0, 0.0, 0.0, 4.0], 10000)       # mean 1, var 3, skew 6/3**1.5


@pytest.mark.parametrize("y", [-2.0, 0.0, 3.0])
def test_error_spread_score__symmetric_ensemble(y):
    got = sr.error_spread_score(y, SYM)
    assert float(got) == pytest.approx(_ess(0, 1, 0, y), rel=1e-3)


@pytest.mark.parametrize("y", [-1.0, 2.0, 5.0])
def test_error_spread_score__skewed_ensemble_sign_convention(y):
    got = sr.error_spread_score(y, SKEW)
    assert float(got) == pytest.approx(_ess(1, 3, 6 / 3**1.5, y), rel=1e-3)


def test_error_spread_score__affine_scaling_is_fourth_power():
    # Identity: s and e scale by c, g is unchanged, so the score scales by c^4.
    f = np.array([0.1, 0.5, 0.7, 2.0, 3.5])
    base = sr.error_spread_score(1.2, f)
    got = sr.error_spread_score(3 * 1.2 + 7, 3 * f + 7)
    assert float(got) == pytest.approx(81 * float(base))


def test_error_spread_score__ensemble_axis_argument():
    # Docstring: m_axis names the ensemble axis.
    f = np.random.default_rng(0).gamma(2.0, size=(3, 8))
    y = np.array([0.5, 1.0, 4.0])
    np.testing.assert_allclose(sr.error_spread_score(y, f.T, m_axis=0),
                               sr.error_spread_score(y, f))


# ---------------------------------------------------------------- hypergeometric
def _hyper_crps(y, m, n, k):
    # Kernel form E|X-y| - E|X-X'|/2 (Gneiting & Raftery 2007, eq. 21).
    x = np.arange(max(0, k - n), min(m, k) + 1)
    p = np.array([comb(m, int(i)) * comb(n, k - int(i)) / comb(m + n, k) for i in x])
    return np.sum(p * np.abs(x - y)) - 0.5 * np.sum(np.outer(p, p) * np.abs(x[:, None] - x[None, :]))


@pytest.mark.parametrize("m,n,k", [(7, 13, 12), (5, 5, 5), (3, 10, 8), (10, 3, 8),
                                   (20, 2, 15), (1, 1, 1)])
@pytest.mark.parametrize("y", [0, 2, 5, 2.5, -3, 30])
def test_crps_hypergeometric__matches_kernel_identity(m, n, k, y):
    # The docstring sums x = 0..n; that upper limit cannot be right when m > n,
    # so the definition of the CRPS is used.
    got = sr.crps_hypergeometric(y, m, n, k)
    assert float(got) == pytest.approx(_hyper_crps(y, m, n, k), abs=1e-9)


@pytest.mark.parametrize("m,n,k,point", [(6, 4, 0, 0), (6, 4, 10, 6)])
def test_crps_hypergeometric__degenerate_is_absolute_error(m, n, k, point):
    # Identity: the CRPS of a point mass is the absolute error.
    assert float(sr.crps_hypergeometric(3.5, m, n, k)) == pytest.approx(abs(3.5 - point))


# ---------------------------------------------------------------- chao1_ci
def _log_ci(sobs, est, var, z=1.96):
    # EstimateS manual, equation 13 (Chao 1987).
    t = est - sobs
    c = np.exp(z * np.sqrt(np.log(1 + var / t**2)))
    return sobs + t / c, sobs + t * c


def _counts(f1, f2, other=(5, 7, 9)):
    return [1] * f1 + [2] * f2 + list(other)


@pytest.mark.parametrize("f1,f2", [(6, 3), (2, 5), (10, 1)])
def test_chao1_ci__bias_corrected_with_singletons_and_doubletons(f1, f2):
    c = _counts(f1, f2)
    sobs = len(c)
    est = sobs + f1 * (f1 - 1) / (2 * (f2 + 1))                       # eq 2
    var = (f1 * (f1 - 1) / (2 * (f2 + 1))                             # eq 6
           + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
           + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4))
    assert chao1_ci(c, bias_corrected=True) == pytest.approx(_log_ci(sobs, est, var))


@pytest.mark.parametrize("f1,f2", [(6, 3), (2, 5), (10, 1)])
def test_chao1_ci__classic_with_singletons_and_doubletons(f1, f2):
    c = _counts(f1, f2)
    sobs, r = len(c), f1 / f2
    est = sobs + f1**2 / (2 * f2)                                     # eq 1
    var = f2 * (0.5 * r**2 + r**3 + 0.25 * r**4)                      # eq 5
    assert chao1_ci(c, bias_corrected=False) == pytest.approx(_log_ci(sobs, est, var))


@pytest.mark.parametrize("bc", [True, False])
def test_chao1_ci__singletons_without_doubletons(bc):
    f1, c = 5, _counts(5, 0)
    sobs = len(c)
    est = sobs + f1 * (f1 - 1) / 2                                    # eq 2, F2=0
    var = f1 * (f1 - 1) / 2 + f1 * (2 * f1 - 1) ** 2 / 4 - f1**4 / (4 * est)  # eq 7
    assert chao1_ci(c, bias_corrected=bc) == pytest.approx(_log_ci(sobs, est, var))


@pytest.mark.parametrize("bc", [True, False])
@pytest.mark.parametrize("c", [[5, 5, 3, 2], [3, 3, 2, 2, 4], [20, 30, 40]])
def test_chao1_ci__no_singletons(bc, c):
    sobs, n = len(c), sum(c)
    p = np.exp(-n / sobs)
    var = sobs * p * (1 - p)                                          # eq 8
    half = 1.96 * np.sqrt(var) / (1 - p)
    exp = (max(sobs, sobs / (1 - p) - half), sobs / (1 - p) + half)   # eq 14
    assert chao1_ci(c, bias_corrected=bc) == pytest.approx(exp)


def test_chao1_ci__zscore_controls_width():
    c = _counts(6, 3)
    sobs, est = len(c), len(c) + 6 * 5 / 8
    var = 6 * 5 / 8 + 6 * 11**2 / 64 + 36 * 3 * 25 / (4 * 4**4)
    assert chao1_ci(c, zscore=1.0) == pytest.approx(_log_ci(sobs, est, var, z=1.0))


# ---------------------------------------------------------------- mixing_power
Z, P = [0.2, 0.3, 0.5], [10.0, 20.0, 40.0]


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__documented_formula(r):
    # prop_mix**r = sum z_i prop_i**r
    exp = sum(z * p**r for z, p in zip(Z, P)) ** (1 / r)
    assert mixing_power(Z, P, r) == pytest.approx(exp)


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__equal_properties_give_that_property(r):
    # Identity of power means.
    assert mixing_power(Z, [7.5] * 3, r) == pytest.approx(7.5)


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__homogeneous_of_degree_one(r):
    # Identity: docstring states the equation is dimensionless.
    assert mixing_power(Z, [1000 * p for p in P], r) == pytest.approx(1000 * mixing_power(Z, P, r))


def test_mixing_power__monotone_in_exponent():
    # Power mean inequality.
    v = [mixing_power(Z, P, r) for r in (-1, 1, 1.5, 2, 3)]
    assert v == sorted(v)


# ---------------------------------------------------------------- osrt
def _hayter(groups):
    # Hayter (1990), cited: max over i<j of (mean_j - mean_i)/(s*sqrt((1/ni+1/nj)/2)),
    # s^2 the pooled within-group variance with N-k degrees of freedom.
    n = [len(g) for g in groups]
    m = [np.mean(g) for g in groups]
    df = sum(n) - len(groups)
    s = np.sqrt(sum((len(g) - 1) * np.var(g, ddof=1) for g in groups) / df)
    h = max((m[j] - m[i]) / (s * np.sqrt((1 / n[i] + 1 / n[j]) / 2))
            for i in range(len(n)) for j in range(i + 1, len(n)))
    return h, df


INC = [[1, 2, 3, 4, 2], [3, 5, 4, 6, 4], [6, 8, 7, 9, 5, 7]]
DEC = INC[::-1]


@pytest.mark.parametrize("groups", [INC, DEC], ids=["increasing", "decreasing"])
def test_osrt__statistic_and_df(groups):
    h, df = _hayter(groups)
    _, stat, got_df = sp.test_osrt(groups)
    assert (stat, got_df) == (pytest.approx(h), df)


@pytest.mark.parametrize("groups", [INC, DEC], ids=["increasing", "decreasing"])
def test_osrt__p_value_from_tukey_distribution(groups):
    # Docstring note: P values are computed from the Tukey distribution.
    h, df = _hayter(groups)
    exp = stats.studentized_range.sf(h, len(groups), df)
    assert sp.test_osrt(groups)[0] == pytest.approx(exp, abs=1e-8)


def test_osrt__decreasing_means_are_not_significant():
    # Ordered alternative mu_1 <= ... <= mu_k (cited paper): no evidence here.
    p, stat, _ = sp.test_osrt(DEC)
    assert stat < 0 and p > 0.99


def test_osrt__two_groups_reduce_to_one_sided_t_test():
    # Hayter's one-sided range with k=2 is sqrt(2)*t, so its p-value is one-sided.
    # NOTE: conflicts with the docstring note that p comes from the Tukey distribution.
    a, b = INC[0], INC[1]
    exp = stats.ttest_ind(b, a, alternative="greater").pvalue
    assert sp.test_osrt([a, b])[0] == pytest.approx(exp, rel=1e-4)


def test_osrt__dataframe_input_matches_list_input():
    df = pd.DataFrame([(f"g{i}", v) for i, g in enumerate(INC) for v in g], columns=["g", "v"])
    h, dof = _hayter(INC)
    _, stat, got = sp.test_osrt(df, val_col="v", group_col="g")
    assert (stat, got) == (pytest.approx(h), dof)


# ---------------------------------------------------------------- invwishart entropy
def _iw_entropy(df, scale):
    # -E[log f] from the documented density, using E log|S| and E tr(Psi S^-1) = df*p.
    scale = np.atleast_2d(scale)
    p = scale.shape[0]
    return (multigammaln(df / 2, p) + df * p / 2
            + (p + 1) / 2 * np.linalg.slogdet(scale)[1] - p * (p + 1) / 2 * np.log(2)
            - (df + p + 1) / 2 * sum(digamma((df - i) / 2) for i in range(p)))


SCALES = [np.array([[2.5]]), np.array([[2.0, 0.5], [0.5, 1.0]]),
          np.array([[3.0, 1.0, 0.2], [1.0, 2.0, 0.3], [0.2, 0.3, 1.0]])]


@pytest.mark.parametrize("scale", SCALES, ids=["1d", "2d", "3d"])
@pytest.mark.parametrize("extra", [0, 2.5, 20])
def test_invwishart_entropy__closed_form(scale, extra):
    df = scale.shape[0] + extra
    assert stats.invwishart.entropy(df, scale) == pytest.approx(_iw_entropy(df, scale))


@pytest.mark.parametrize("df,s", [(1, 1.0), (4, 2.5), (11, 0.3)])
def test_invwishart_entropy__one_dim_equals_inverse_gamma(df, s):
    # W^-1_1(df, s) is InvGamma(df/2, s/2).
    exp = stats.invgamma(df / 2, scale=s / 2).entropy()
    assert stats.invwishart.entropy(df, s) == pytest.approx(exp)


@pytest.mark.parametrize("p", [1, 2, 3])
def test_invwishart_entropy__scaling_shift(p):
    # Change of variables: S -> cS adds (p(p+1)/2) log c.
    s = SCALES[p - 1]
    diff = stats.invwishart.entropy(p + 3, 5 * s) - stats.invwishart.entropy(p + 3, s)
    assert diff == pytest.approx(p * (p + 1) / 2 * np.log(5))


# ---------------------------------------------------------------- yulesimon cdf
@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0, 11.0])
def test_yulesimon_cdf__integer_closed_form(alpha):
    # Wikipedia (cited): F(k) = 1 - k B(k, alpha+1).
    k = np.arange(1, 30)
    np.testing.assert_allclose(stats.yulesimon.cdf(k, alpha), 1 - k * betafn(k, alpha + 1))


@pytest.mark.parametrize("alpha", [0.5, 2.0])
def test_yulesimon_cdf__equals_cumulative_pmf(alpha):
    # Docstring pmf alpha*B(k, alpha+1), summed.
    k = np.arange(1, 20)
    np.testing.assert_allclose(stats.yulesimon.cdf(k, alpha),
                               np.cumsum(alpha * betafn(k, alpha + 1)))


@pytest.mark.parametrize("x", [1.5, 2.999, 7.25])
def test_yulesimon_cdf__non_integer_is_step_function(x):
    # CDF of an integer-valued variable: F(x) = F(floor(x)).
    k = np.floor(x)
    assert stats.yulesimon.cdf(x, 2.0) == pytest.approx(1 - k * betafn(k, 3.0))


@pytest.mark.parametrize("x", [-3, 0, 0.5, 0.999])
def test_yulesimon_cdf__zero_below_support(x):
    # Support is k = 1, 2, ...
    assert stats.yulesimon.cdf(x, 2.0) == 0


def test_yulesimon_cdf__loc_shifts():
    # Docstring: cdf(k, alpha, loc) == cdf(k - loc, alpha).
    assert stats.yulesimon.cdf(6.5, 1.0, loc=3) == pytest.approx(3 / 4)


# ---------------------------------------------------------------- MSLE
YT, YP = np.array([0.0, 2.0, 5.0, 100.0]), np.array([1.0, 2.0, 3.0, 150.0])


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__documented_formula(root):
    exp = np.mean((np.log1p(YT) - np.log1p(YP)) ** 2)
    exp = np.sqrt(exp) if root else exp
    assert MeanSquaredLogError(square_root=root)(YT, YP) == pytest.approx(exp)


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__perfect_forecast_is_zero(root):
    assert MeanSquaredLogError(square_root=root)(YT, YT) == pytest.approx(0)


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__raw_values_per_column(root):
    a = pd.DataFrame({"a": YT, "b": YP})
    b = pd.DataFrame({"a": YP, "b": YP + 1})
    exp = ((np.log1p(a) - np.log1p(b)) ** 2).mean().to_numpy()
    exp = np.sqrt(exp) if root else exp
    got = MeanSquaredLogError(square_root=root, multioutput="raw_values")(a, b)
    np.testing.assert_allclose(np.ravel(got), exp)


# ---------------------------------------------------------------- multitaper
FS, N = 200.0, 1000


def _noise(shape=(2, N), seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


@pytest.mark.parametrize("norm", ["length", "full"])
def test_psd_array_multitaper__power_shape_and_frequency_limits(norm):
    psd, f = psd_array_multitaper(_noise(), FS, fmin=10, fmax=40, normalization=norm, verbose=False)
    exp = np.fft.rfftfreq(N, 1 / FS)
    exp = exp[(exp >= 10) & (exp <= 40)]
    np.testing.assert_allclose(f, exp)
    assert psd.shape == (2, len(exp)) and np.all(psd >= 0)


def test_psd_array_multitaper__full_is_length_divided_by_sfreq():
    # Docstring: "full" normalizes by the sampling rate as well as the length.
    x = _noise()
    a = psd_array_multitaper(x, FS, normalization="length", verbose=False)[0]
    b = psd_array_multitaper(x, FS, normalization="full", verbose=False)[0]
    np.testing.assert_allclose(b, a / FS)


def test_psd_array_multitaper__full_density_integrates_to_variance():
    # Parseval: a power spectral density integrates to the signal power.
    x = 3 * _noise((20, N))
    psd, f = psd_array_multitaper(x, FS, normalization="full", verbose=False)
    assert np.mean(psd.sum(-1) * (f[1] - f[0])) == pytest.approx(np.mean(x.var(-1)), rel=0.05)


@pytest.mark.parametrize("norm", ["length", "full"])
@pytest.mark.parametrize("output", ["power", "complex"])
def test_psd_array_multitaper__scaling_and_dc_removal(norm, output):
    # Fourier linearity: coefficients scale by c, power by c^2; remove_dc drops offsets.
    x = _noise()
    kw = dict(sfreq=FS, normalization=norm, output=output, verbose=False)
    a = psd_array_multitaper(x, **kw)[0]
    b = psd_array_multitaper(3 * x + 50, **kw)[0]
    factor = 9 if output == "power" else 3
    np.testing.assert_allclose(b, factor * a, rtol=1e-7, atol=1e-9 * np.abs(a).max())


@pytest.mark.parametrize("norm", ["length", "full"])
def test_psd_array_multitaper__complex_shapes(norm):
    coef, f, w = psd_array_multitaper(_noise(), FS, output="complex", normalization=norm,
                                      verbose=False)
    assert np.iscomplexobj(coef)
    assert coef.shape[0] == 2 and coef.shape[-1] == len(f) == N // 2 + 1
    assert w.shape[-2] == coef.shape[-2]


def test_psd_array_multitaper__power_is_weighted_average_of_complex():
    # Docstring: weights are used for averaging across tapers. The overall constant
    # is not documented, so only require it to be the same at all interior bins.
    x = _noise()
    psd = psd_array_multitaper(x, FS, verbose=False)[0]
    coef, _, w = psd_array_multitaper(x, FS, output="complex", verbose=False)
    w = np.broadcast_to(w, coef.shape)
    avg = (np.abs(w * coef) ** 2).sum(-2) / (np.abs(w) ** 2).sum(-2)
    ratio = (psd / avg)[..., 1:-1]
    np.testing.assert_allclose(ratio, ratio.flat[0])


@pytest.mark.parametrize("norm", ["length", "full"])
def test_psd_array_multitaper__sinusoid_peak(norm):
    # A 25 Hz sine concentrates its power within the taper bandwidth of 25 Hz.
    x = np.sin(2 * np.pi * 25 * np.arange(N) / FS)
    psd, f = psd_array_multitaper(x, FS, bandwidth=2.0, normalization=norm, verbose=False)
    assert psd[np.abs(f - 25) <= 1.2].sum() / psd.sum() > 0.9


# ---------------------------------------------------------------- cholesky_update
L2 = np.array([[2.0, 0.0], [0.5, 1.5]])
L3 = np.array([[2.0, 0.0, 0.0], [0.5, 1.5, 0.0], [-0.3, 0.4, 1.0]])
CASES = [(L2, np.array([0.6, -0.4])), (L3, np.array([0.5, -0.3, 0.2]))]


@pytest.mark.parametrize("L,x", CASES, ids=["2x2", "3x3"])
@pytest.mark.parametrize("coef", [1.0, 0.25, 4.0, -0.5, -1.0, 0.0])
def test_cholesky_update__equals_direct_factorization(L, x, coef):
    # Docstring: Cholesky of L L^T + coef x x^T (unique lower factor).
    exp = np.linalg.cholesky(L @ L.T + coef * np.outer(x, x))
    np.testing.assert_allclose(np.asarray(cholesky_update(L, x, coef)), exp, atol=1e-5)


@pytest.mark.parametrize("L,x", CASES, ids=["2x2", "3x3"])
def test_cholesky_update__default_coef_is_one(L, x):
    exp = np.linalg.cholesky(L @ L.T + np.outer(x, x))
    np.testing.assert_allclose(np.asarray(cholesky_update(L, x)), exp, atol=1e-5)


# ---------------------------------------------------------------- owa_cvrg_scenarios
def _cvar(loss, p, a):
    # Rockafellar & Uryasev (2000): min_t t + E[(L-t)+]/a; a minimiser is an atom.
    return min(t + np.dot(p, np.maximum(loss - t, 0)) / a for t in loss)


RET = np.array([-9.0, -6.0, -3.0, -1.0, 0.0, 1.0, 2.0, 4.0, 7.0, 11.0])
EQ = np.full(10, 0.1)
UNEQ = np.array([0.03, 0.07, 0.15, 0.05, 0.2, 0.1, 0.15, 0.05, 0.12, 0.08])


def _weights(x, p, **kw):
    return np.ravel(owa_cvrg_scenarios(x.reshape(-1, 1), p.reshape(-1, 1), **kw))


@pytest.mark.parametrize("p", [EQ, UNEQ], ids=["equal", "unequal"])
@pytest.mark.parametrize("alpha,beta", [(0.05, None), (0.2, None), (0.25, 0.1), (0.13, 0.33)])
def test_owa_cvrg_scenarios__applied_to_sorted_returns_gives_cvar_range(p, alpha, beta):
    # CVaR range = CVaR_alpha(losses) + CVaR_beta(gains); OWA = w . sorted returns.
    w = _weights(RET, p, alpha=alpha, beta=beta)
    exp = _cvar(-RET, p, alpha) + _cvar(RET, p, alpha if beta is None else beta)
    assert w @ RET == pytest.approx(exp)


@pytest.mark.parametrize("p", [EQ, UNEQ], ids=["equal", "unequal"])
def test_owa_cvrg_scenarios__weights_sum_to_zero(p):
    # A range is translation invariant.
    assert _weights(RET, p, alpha=0.2).sum() == pytest.approx(0, abs=1e-12)


def test_owa_cvrg_scenarios__equal_probabilities_explicit_weights():
    # alpha=0.2, T=10: two worst get -1/2 each, two best +1/2 each.
    exp = [-0.5, -0.5, 0, 0, 0, 0, 0, 0, 0.5, 0.5]
    np.testing.assert_allclose(_weights(RET, EQ, alpha=0.2), exp, atol=1e-12)


@pytest.mark.parametrize("p", [EQ, UNEQ], ids=["equal", "unequal"])
def test_owa_cvrg_scenarios__input_order_is_irrelevant(p):
    # OWA weights act on ordered values, so scenario order must not matter.
    i = np.random.default_rng(1).permutation(10)
    np.testing.assert_allclose(_weights(RET[i], p[i], alpha=0.25),
                               _weights(RET, p, alpha=0.25), atol=1e-12)


# ---------------------------------------------------------------- degree days
def _da(vals, units, name, method):
    t = pd.date_range("2001-01-01", periods=len(vals), freq="D")
    return xr.DataArray(np.asarray(vals, float), coords={"time": t}, dims="time",
                        attrs={"units": units, "standard_name": "air_temperature",
                               "cell_methods": f"time: {method}"}, name=name)


# One day per documented branch for thresh = 10 degC.
TX = np.array([8.0, 14.0, 18.0, 25.0])
TN = np.array([0.0, 4.0, 6.0, 12.0])
TM = np.array([4.0, 8.0, 12.0, 18.0])
BRANCH = [10 - 4, (10 - 4) / 2 - (14 - 10) / 4, (10 - 6) / 4, 0]   # docstring notes
CONV = {"degC": lambda c: c, "K": lambda c: c + 273.15, "degF": lambda c: c * 9 / 5 + 32}


def _run(ux="degC", un="degC", ua="degC", thresh="10 degC", freq="YS", sel=slice(None)):
    return degree_days_below_approximation(
        _da(CONV[ux](TX[sel]), ux, "tasmax", "maximum"),
        _da(CONV[un](TN[sel]), un, "tasmin", "minimum"),
        _da(CONV[ua](TM[sel]), ua, "tas", "mean"), thresh=thresh, freq=freq)


@pytest.mark.parametrize("day", range(4))
def test_degree_days_below_approximation__each_branch(day):
    # Three identical days: xclim needs at least 3 dates to infer the sampling frequency.
    got = _run(sel=[day] * 3)
    assert got.values == pytest.approx([3 * BRANCH[day]])


def test_degree_days_below_approximation__sums_over_period():
    assert _run().values == pytest.approx([sum(BRANCH)])


@pytest.mark.parametrize("units", [("K", "K", "K", "10 degC"), ("degC", "degC", "degC", "283.15 K"),
                                   ("K", "degC", "degF", "50 degF"), ("degC", "K", "K", "283.15 K"),
                                   ("degF", "degC", "K", "10 degC")])
def test_degree_days_below_approximation__mixed_units(units):
    # Unit conversion is an identity on the physical quantities.
    ux, un, ua, th = units
    got = _run(ux, un, ua, th)
    unit = got.attrs["units"]
    assert any(u in unit for u in ("degC", "K", "degF", "degR"))
    factor = 5 / 9 if ("degF" in unit or "degR" in unit) else 1.0
    assert got.values * factor == pytest.approx([sum(BRANCH)])
