"""Unit tests. Every expected value comes from a documented formula, a source the
documentation cites, or a mathematical identity (named in the comments)."""
import math

import numpy as np
import pandas as pd
import pytest
import scikit_posthocs as sp  # module import, so pytest does not collect sp.test_osrt
import scoringrules as sr
import xarray as xr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from riskfolio import owa_cvrg_scenarios
from scipy.special import digamma, gammaln, multigammaln
from scipy.stats import invwishart, studentized_range, yulesimon
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation
from xclim.core.units import convert_units_to
import numpyro

numpyro.enable_x64()


# ---------------------------------------------------------------- weighted_interval_score
def _interval_score(y, lo, up, a):
    # Interval score, Bracher et al. (2021) eq. 1 (the paper cited by the docstring)
    return (up - lo) + 2 / a * max(lo - y, 0) + 2 / a * max(y - up, 0)


_ALPHA = np.array([0.1, 0.5])
_LOW = np.array([-2.0, -0.5])
_UP = np.array([3.0, 1.0])


def _wis(y, med, w0, w):
    # WIS formula in the docstring
    total = w0 * abs(y - med) + sum(
        wk * _interval_score(y, lo, up, a) for wk, lo, up, a in zip(w, _LOW, _UP, _ALPHA)
    )
    return total / (len(_ALPHA) + 0.5)


@pytest.mark.parametrize("y", [0.2, -4.0, 5.0])
def test_weighted_interval_score__explicit_weights_follow_formula(y):
    w = np.array([0.3, 0.7])
    got = sr.weighted_interval_score(y, 0.1, _LOW, _UP, _ALPHA, w_median=0.9, w_alpha=w)
    assert float(got) == pytest.approx(_wis(y, 0.1, 0.9, w))


@pytest.mark.parametrize("y", [0.2, 5.0])
def test_weighted_interval_score__default_weights_as_documented(y):
    # docstring: w_k = 2/alpha_k, w_0 = 0.5
    # (Bracher et al. use w_k = alpha_k/2; the docstring disagrees with its own source)
    got = sr.weighted_interval_score(y, 0.1, _LOW, _UP, _ALPHA)
    assert float(got) == pytest.approx(_wis(y, 0.1, 0.5, 2 / _ALPHA))


def test_weighted_interval_score__approximates_crps_with_default_weights():
    # docstring: WIS ~ CRPS for default weights.
    # CRPS of N(0,1): closed form, Gneiting & Raftery (2007)
    from scipy.stats import norm

    alpha = np.arange(1, 100) / 100
    y = 0.7
    crps = y * (2 * norm.cdf(y) - 1) + 2 * norm.pdf(y) - 1 / math.sqrt(math.pi)
    got = sr.weighted_interval_score(y, 0.0, norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2), alpha)
    assert float(got) == pytest.approx(crps, rel=0.03)


# ---------------------------------------------------------------- error_spread_score
# Christensen et al. (2015), cited: ES = (s^2 - e^2 - e*s*g)^2, e = m - obs.
# The docstring does not fix the finite-sample estimators of s and g, so these tests
# use properties that hold for any of them, or a large ensemble where they coincide.
_ENS = np.array([0.1, 0.4, 0.5, 1.3, 2.9])


def test_error_spread_score__large_skewed_ensemble_matches_population_moments():
    # quantile ensemble of Exp(1): mean 1, sd 1, skewness 2
    n = 100_000
    ens = -np.log1p(-(np.arange(n) + 0.5) / n)
    obs = 2.5
    e = 1.0 - obs
    expected = (1.0 - e**2 - e * 1.0 * 2.0) ** 2
    assert float(sr.error_spread_score(obs, ens)) == pytest.approx(expected, rel=1e-2)


def test_error_spread_score__translation_and_reflection_invariant():
    # m shifts with the data, s is unchanged, e*g is unchanged under reflection
    base = float(sr.error_spread_score(0.8, _ENS))
    assert float(sr.error_spread_score(10.8, _ENS + 10)) == pytest.approx(base)
    assert float(sr.error_spread_score(-0.8, -_ENS)) == pytest.approx(base)


def test_error_spread_score__scales_with_fourth_power():
    # s^2, e^2 and e*s*g are all quadratic in the scale, and ES squares their sum
    base = float(sr.error_spread_score(0.8, _ENS))
    assert float(sr.error_spread_score(2.4, 3 * _ENS)) == pytest.approx(81 * base)


def test_error_spread_score__m_axis_selects_ensemble_dimension():
    # docstring: m_axis is the ensemble axis
    fct = np.stack([_ENS, 2 * _ENS])
    obs = np.array([0.8, 1.0])
    a = np.asarray(sr.error_spread_score(obs, fct))
    b = np.asarray(sr.error_spread_score(obs, fct.T, m_axis=0))
    assert a.shape == (2,)
    np.testing.assert_allclose(a, b)


# ---------------------------------------------------------------- crps_hypergeometric
def _crps_hyper(y, m, n, k):
    # identity CRPS = E|X-y| - E|X-X'|/2 (Gneiting & Raftery 2007), exact pmf
    xs = np.arange(max(0, k - n), min(k, m) + 1)
    p = np.array([math.comb(m, x) * math.comb(n, k - x) / math.comb(m + n, k) for x in xs])
    return p @ np.abs(xs - y) - 0.5 * p @ np.abs(xs[:, None] - xs[None, :]) @ p


@pytest.mark.parametrize(
    "y,m,n,k",
    [
        (5, 7, 13, 12),  # m < n
        (3, 10, 10, 6),  # m = n
        (2, 13, 7, 12),  # m > n
        (6, 15, 3, 8),   # support reaches above n
        (0, 4, 9, 2),
        (2.5, 6, 8, 5),  # non-integer observation
        (11, 5, 9, 7),   # observation above the support
    ],
)
def test_crps_hypergeometric__matches_exact_crps(y, m, n, k):
    got = sr.crps_hypergeometric(y, m, n, k)
    assert float(got) == pytest.approx(_crps_hyper(y, m, n, k), abs=1e-10)


@pytest.mark.parametrize("m,n,k,point", [(4, 6, 0, 0), (4, 6, 10, 4)])
def test_crps_hypergeometric__degenerate_distribution_is_absolute_error(m, n, k, point):
    # CRPS of a point mass is |y - point|
    assert float(sr.crps_hypergeometric(7, m, n, k)) == pytest.approx(abs(7 - point))


# ---------------------------------------------------------------- chao1_ci
# Equation numbers are from the EstimateS User's Guide cited in the docstring.
def _log_ci(sobs, est, var, z=1.96):  # eq. 13
    t = est - sobs
    k = math.exp(z * math.sqrt(math.log(1 + var / t**2)))
    return sobs + t / k, sobs + t * k


_BOTH = [1, 1, 1, 1, 1, 2, 2, 3, 7, 0]  # sobs 9, F1 5, F2 2


@pytest.mark.parametrize("z", [1.96, 1.645])
def test_chao1_ci__bias_corrected_with_singletons_and_doubletons(z):
    s, f1, f2 = 9, 5, 2
    est = s + f1 * (f1 - 1) / (2 * (f2 + 1))  # eq. 2
    var = (f1 * (f1 - 1) / (2 * (f2 + 1))  # eq. 6
           + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
           + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4))
    assert chao1_ci(_BOTH, True, z) == pytest.approx(_log_ci(s, est, var, z))


def test_chao1_ci__uncorrected_with_singletons_and_doubletons():
    s, f1, f2 = 9, 5, 2
    r = f1 / f2
    est = s + f1**2 / (2 * f2)  # eq. 1
    var = f2 * (0.5 * r**2 + r**3 + 0.25 * r**4)  # eq. 5
    assert chao1_ci(_BOTH, bias_corrected=False) == pytest.approx(_log_ci(s, est, var))


@pytest.mark.parametrize("bc", [True, False])
def test_chao1_ci__singletons_without_doubletons(bc):
    counts = [1, 1, 1, 1, 3, 5]
    s, f1 = 6, 4
    est = s + f1 * (f1 - 1) / 2  # eq. 2 with F2 = 0
    var = f1 * (f1 - 1) / 2 + f1 * (2 * f1 - 1) ** 2 / 4 - f1**4 / (4 * est)  # eq. 7
    assert chao1_ci(counts, bias_corrected=bc) == pytest.approx(_log_ci(s, est, var))


@pytest.mark.parametrize("bc", [True, False])
def test_chao1_ci__no_singletons(bc):
    counts = [2, 2, 3, 4, 0]
    s, n = 4, 11
    p = math.exp(-n / s)
    mid = s / (1 - p)
    half = 1.96 * math.sqrt(s * p / (1 - p))  # eq. 14
    assert chao1_ci(counts, bias_corrected=bc) == pytest.approx((max(s, mid - half), mid + half))


# ---------------------------------------------------------------- mixing_power
@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__matches_formula(r):
    z, v = [0.2, 0.3, 0.5], [1.5, 4.0, 9.0]
    expected = sum(zi * vi**r for zi, vi in zip(z, v)) ** (1 / r)  # docstring formula
    assert mixing_power(z, v, r) == pytest.approx(expected)


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__equal_properties_give_same_value(r):
    # power mean identity: mean of equal values is that value
    assert mixing_power([0.1, 0.6, 0.3], [7.0, 7.0, 7.0], r) == pytest.approx(7.0)


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__pure_component(r):
    assert mixing_power([0.0, 1.0], [3.0, 8.0], r) == pytest.approx(8.0)


# ---------------------------------------------------------------- osrt
_GROUPS = [[1.0, 2.0, 4.0, 3.0], [3.0, 5.0, 4.0, 7.0, 6.0], [8.0, 6.0, 9.0]]


def _frame(groups):
    return pd.DataFrame([(f"g{i}", v) for i, g in enumerate(groups) for v in g],
                        columns=["g", "v"])


def _hayter(groups):
    # Hayter (1990): max over i<j of (mean_j - mean_i) / (s * sqrt((1/n_i + 1/n_j)/2))
    n = [len(g) for g in groups]
    means = [np.mean(g) for g in groups]
    df = sum(n) - len(groups)
    s = math.sqrt(sum(((np.array(g) - np.mean(g)) ** 2).sum() for g in groups) / df)
    stat = max((means[j] - means[i]) / (s * math.sqrt((1 / n[i] + 1 / n[j]) / 2))
               for i in range(len(n)) for j in range(i + 1, len(n)))
    return stat, df


@pytest.mark.parametrize("groups", [_GROUPS, _GROUPS[::-1]], ids=["increasing", "decreasing"])
def test_osrt__statistic_and_df(groups):
    stat, df = _hayter(groups)
    _, got_stat, got_df = sp.test_osrt(_frame(groups), val_col="v", group_col="g")
    assert got_stat == pytest.approx(stat)
    assert got_df == df


@pytest.mark.parametrize("groups", [_GROUPS, _GROUPS[::-1]], ids=["increasing", "decreasing"])
def test_osrt__p_value_from_tukey_distribution(groups):
    # docstring Notes: p values come from the Tukey distribution
    stat, df = _hayter(groups)
    p, _, _ = sp.test_osrt(_frame(groups), val_col="v", group_col="g")
    assert p == pytest.approx(studentized_range.sf(stat, len(groups), df), abs=1e-8)


def test_osrt__only_increasing_trend_is_significant():
    # ordered alternative mu_1 <= ... <= mu_k (Hayter 1990)
    up = sp.test_osrt(_frame(_GROUPS), val_col="v", group_col="g")
    down = sp.test_osrt(_frame(_GROUPS[::-1]), val_col="v", group_col="g")
    assert up[0] < 0.05
    assert down[1] < 0
    assert down[0] == pytest.approx(1.0)


# ---------------------------------------------------------------- invwishart_entropy
def _iw_entropy(df, scale):
    # -E[log f] with the documented density, using E[S^-1] = df * Psi^-1 and
    # E[log|S^-1|] = sum digamma((df-i)/2) + p log 2 - log|Psi| (Bishop, PRML B.81)
    scale = np.atleast_2d(scale)
    p = len(scale)
    ld = np.linalg.slogdet(scale)[1]
    elog_s = ld - p * math.log(2) - sum(digamma((df - i) / 2) for i in range(p))
    return (-df / 2 * ld + df * p / 2 * math.log(2) + multigammaln(df / 2, p)
            + (df + p + 1) / 2 * elog_s + df * p / 2)


@pytest.mark.parametrize("df,s", [(1, 1.0), (5, 2.5), (20, 0.3)])
def test_invwishart_entropy__dim1_equals_inverse_gamma(df, s):
    # docstring: 1-D case is inverse gamma(df/2, s/2); inverse gamma entropy identity
    a, b = df / 2, s / 2
    expected = a + math.log(b) + gammaln(a) - (1 + a) * digamma(a)
    assert float(invwishart.entropy(df, s)) == pytest.approx(expected)


@pytest.mark.parametrize("df,scale", [
    (2, np.eye(2)),
    (6.5, np.array([[2.0, 0.6], [0.6, 1.0]])),
    (3, np.eye(3)),
    (9, np.array([[3.0, 1.0, 0.5], [1.0, 2.0, 0.2], [0.5, 0.2, 1.5]])),
])
def test_invwishart_entropy__dims_2_and_3_from_density(df, scale):
    assert float(invwishart.entropy(df, scale)) == pytest.approx(_iw_entropy(df, scale))


@pytest.mark.parametrize("p", [1, 2, 3])
def test_invwishart_entropy__scaling_identity(p):
    # h(cS) = h(S) + d log c with d = p(p+1)/2 free entries; S scales with Psi
    scale = np.eye(p) + 0.2
    diff = invwishart.entropy(p + 3, 4 * scale) - invwishart.entropy(p + 3, scale)
    assert float(diff) == pytest.approx(p * (p + 1) / 2 * math.log(4))


# ---------------------------------------------------------------- yulesimon_cdf
def _ys_cdf(x, a):
    # 1 - k B(k, a+1), k = floor(x) (Wikipedia Yule-Simon, cited in the docstring)
    k = math.floor(x)
    if k < 1:
        return 0.0
    return 1 - k * math.exp(gammaln(k) + gammaln(a + 1) - gammaln(k + a + 1))


@pytest.mark.parametrize("a", [0.5, 1.0, 3.7])
@pytest.mark.parametrize("x", [1, 2, 7, 100])
def test_yulesimon_cdf__integer_x(x, a):
    assert yulesimon.cdf(x, a) == pytest.approx(_ys_cdf(x, a))


@pytest.mark.parametrize("a", [0.5, 3.7])
@pytest.mark.parametrize("x", [1.5, 2.999, 7.25])
def test_yulesimon_cdf__non_integer_x_is_step_function(x, a):
    assert yulesimon.cdf(x, a) == pytest.approx(_ys_cdf(x, a))


@pytest.mark.parametrize("x", [-3, 0, 0.5, 0.999])
def test_yulesimon_cdf__zero_below_support(x):
    assert yulesimon.cdf(x, 2.0) == 0


def test_yulesimon_cdf__equals_cumulative_pmf():
    # documented pmf alpha*B(k, alpha+1), summed
    a = 2.0
    pmf = [a * math.exp(gammaln(k) + gammaln(a + 1) - gammaln(k + a + 1)) for k in range(1, 11)]
    np.testing.assert_allclose(yulesimon.cdf(np.arange(1, 11), a), np.cumsum(pmf))


# ---------------------------------------------------------------- mean_squared_log_error
_YT = np.array([[1.0, 10.0], [2.0, 0.0], [3.0, 5.0], [8.0, 2.0]])
_YP = np.array([[1.5, 7.0], [2.0, 1.0], [5.0, 5.0], [6.0, 0.0]])


def _msle_cols(root):
    v = ((np.log(1 + _YT) - np.log(1 + _YP)) ** 2).mean(axis=0)  # docstring formula
    return np.sqrt(v) if root else v


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__univariate(root):
    got = MeanSquaredLogError(square_root=root)(_YT[:, 0], _YP[:, 0])
    assert float(got) == pytest.approx(_msle_cols(root)[0])


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__raw_values(root):
    got = MeanSquaredLogError(square_root=root, multioutput="raw_values")(_YT, _YP)
    np.testing.assert_allclose(np.ravel(got), _msle_cols(root))


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__uniform_average(root):
    got = MeanSquaredLogError(square_root=root)(_YT, _YP)
    assert float(got) == pytest.approx(_msle_cols(root).mean())


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__perfect_forecast_is_zero(root):
    assert float(MeanSquaredLogError(square_root=root)(_YT, _YT)) == 0


# ---------------------------------------------------------------- psd_array_multitaper
_SF, _N = 200.0, 1000


def _sine(amp=3.0, f=20.0):
    return amp * np.sin(2 * np.pi * f * np.arange(_N) / _SF)


def _noise():
    return np.random.default_rng(0).standard_normal((2, _N))


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__power_integrates_to_signal_power(normalization, adaptive):
    # Parseval: a density ("full") integrates to A^2/2; "length" omits the 1/sfreq
    psd, freqs = psd_array_multitaper(_sine(), _SF, normalization=normalization,
                                      adaptive=adaptive, verbose=False)
    expected = 3.0**2 / 2 * (_SF if normalization == "length" else 1)
    assert psd.sum() * (freqs[1] - freqs[0]) == pytest.approx(expected, rel=0.02)
    assert abs(freqs[np.argmax(psd)] - 20.0) <= 8 * _SF / _N / 2  # default bandwidth


def test_psd_array_multitaper__full_is_length_divided_by_sfreq():
    # docstring definition of the two normalizations
    a, _ = psd_array_multitaper(_noise(), _SF, normalization="length", verbose=False)
    b, _ = psd_array_multitaper(_noise(), _SF, normalization="full", verbose=False)
    np.testing.assert_allclose(b, a / _SF)


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__complex_output_shapes(normalization):
    # documented shapes (..., n_tapers, n_freqs); frequencies are the real DFT bins
    out, freqs, weights = psd_array_multitaper(
        _noise(), _SF, output="complex", normalization=normalization, verbose=False)
    np.testing.assert_allclose(freqs, np.fft.rfftfreq(_N, 1 / _SF))
    assert np.iscomplexobj(out)
    assert out.shape[0] == 2 and out.shape[-1] == len(freqs)
    assert weights.shape[-2] == out.shape[-2]


def test_psd_array_multitaper__power_is_weighted_average_of_complex_output():
    # documented: weights average across tapers; multitaper estimate
    # sum|w X|^2 / sum w^2 (Percival & Walden), doubled for a one-sided spectrum
    x = _noise()
    out, _, w = psd_array_multitaper(x, _SF, output="complex", verbose=False)
    psd, _ = psd_array_multitaper(x, _SF, output="power", verbose=False)
    w = np.broadcast_to(w, out.shape)
    manual = 2 * (np.abs(w * out) ** 2).sum(-2) / (np.abs(w) ** 2).sum(-2)
    np.testing.assert_allclose(psd[..., 1:-1], manual[..., 1:-1])


# ---------------------------------------------------------------- cholesky_update
_A = {
    2: np.array([[4.0, 1.2], [1.2, 3.0]]),
    3: np.array([[5.0, 1.0, 0.5], [1.0, 4.0, 1.5], [0.5, 1.5, 3.0]]),
}
_X = {2: np.array([0.7, -0.4]), 3: np.array([0.7, -0.4, 0.9])}


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("coef", [-0.5, 0.0, 0.3, 1.0, 4.0])
def test_cholesky_update__equals_cholesky_of_updated_matrix(d, coef):
    # docstring identity; the Cholesky factor with positive diagonal is unique
    expected = np.linalg.cholesky(_A[d] + coef * np.outer(_X[d], _X[d]))
    got = cholesky_update(np.linalg.cholesky(_A[d]), _X[d], coef)
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("d", [2, 3])
def test_cholesky_update__default_coef_is_one(d):
    got = np.asarray(cholesky_update(np.linalg.cholesky(_A[d]), _X[d]))
    np.testing.assert_allclose(got @ got.T, _A[d] + np.outer(_X[d], _X[d]), rtol=1e-5)
    np.testing.assert_allclose(got, np.tril(got))


# ---------------------------------------------------------------- owa_cvrg_scenarios
def _cvar(loss, p, a):
    # Rockafellar & Uryasev: min_t t + E[(loss-t)+]/a, attained at a sample point
    return min(t + p @ np.maximum(loss - t, 0) / a for t in loss)


_R = np.array([0.02, -0.05, 0.01, 0.07, -0.01, 0.03, -0.08, 0.04])
_P_EQ = np.full(8, 1 / 8)
_P_UN = np.array([0.05, 0.1, 0.2, 0.15, 0.1, 0.25, 0.03, 0.12])


@pytest.mark.parametrize("p", [_P_EQ, _P_UN], ids=["equal", "unequal"])
@pytest.mark.parametrize("alpha,beta", [(0.05, None), (0.2, None), (0.3, 0.15)])
def test_owa_cvrg_scenarios__dot_sorted_returns_is_cvar_range(p, alpha, beta):
    # OWA risk = w' sorted(X) (d'Cajas, cited); range = CVaR_a(loss) + CVaR_b(gain)
    w = owa_cvrg_scenarios(_R.reshape(-1, 1), p.reshape(-1, 1), alpha, beta)
    expected = _cvar(-_R, p, alpha) + _cvar(_R, p, alpha if beta is None else beta)
    assert np.ravel(w) @ np.sort(_R) == pytest.approx(expected)


@pytest.mark.parametrize("p", [_P_EQ, _P_UN], ids=["equal", "unequal"])
def test_owa_cvrg_scenarios__shape_and_zero_sum(p):
    # documented Tx1; a range is unchanged by adding a constant, so weights sum to 0
    w = owa_cvrg_scenarios(_R.reshape(-1, 1), p.reshape(-1, 1), 0.2)
    assert w.shape == (8, 1)
    assert w.sum() == pytest.approx(0, abs=1e-12)


# ---------------------------------------------------------------- degree_days_below_approximation
# one day per branch of the docstring Notes, thresh = 10 degC
_TX = [8.0, 14.0, 20.0, 25.0]
_TG = [5.0, 8.0, 12.0, 18.0]
_TN = [2.0, 4.0, 6.0, 12.0]
_DD = [10 - 5, (10 - 4) / 2 - (14 - 10) / 4, (10 - 6) / 4, 0.0]


def _da(vals, units, start="2001-01-01"):
    conv = {"degC": lambda v: v, "K": lambda v: v + 273.15, "degF": lambda v: v * 9 / 5 + 32}
    return xr.DataArray(
        conv[units](np.asarray(vals, float)),
        coords={"time": pd.date_range(start, periods=len(vals))},
        dims="time",
        attrs={"units": units, "units_metadata": "temperature: on_scale",
               "cell_methods": "time: mean"},
    )


def _run(ux, un, ug, thresh="10 degC", start="2001-01-01", freq="YS"):
    return degree_days_below_approximation(
        tasmax=_da(_TX, ux, start), tasmin=_da(_TN, un, start), tas=_da(_TG, ug, start),
        thresh=thresh, freq=freq)


def _in_celsius_days(out):
    return convert_units_to(out, "K d").values


@pytest.mark.parametrize("unit,thresh", [("degC", "10 degC"), ("K", "283.15 K")])
def test_degree_days_below_approximation__same_units(unit, thresh):
    out = _run(unit, unit, unit, thresh)
    np.testing.assert_allclose(_in_celsius_days(out), [sum(_DD)])


@pytest.mark.parametrize("ux,un,ug,thresh", [
    ("K", "degC", "degC", "10 degC"),
    ("degC", "K", "degC", "10 degC"),
    ("degC", "degC", "K", "10 degC"),
    ("degC", "degC", "degC", "283.15 K"),
    ("degF", "K", "degC", "50 degF"),
])
def test_degree_days_below_approximation__different_units(ux, un, ug, thresh):
    out = _run(ux, un, ug, thresh)
    np.testing.assert_allclose(_in_celsius_days(out), [sum(_DD)], rtol=1e-6)


def test_degree_days_below_approximation__resamples_by_freq():
    out = _run("degC", "degC", "degC", start="2001-01-30", freq="MS")
    np.testing.assert_allclose(_in_celsius_days(out), [sum(_DD[:2]), sum(_DD[2:])])
