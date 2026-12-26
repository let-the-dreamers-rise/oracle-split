"""Unit tests. Expected values come from definitions / published formulas,
computed independently of the implementation under test."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import integrate, special, stats

import scikit_posthocs as sp
import scoringrules as sr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from riskfolio import owa_cvrg_scenarios
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation


def approx(x, rel=1e-6, abs=1e-9):
    return pytest.approx(x, rel=rel, abs=abs)


# ---------------- weighted_interval_score ----------------
# Bracher et al. (2021): (w0*|y-m| + sum_k alpha_k/2 * IS_k) / (K + 1/2), w0 = 1/2
def _wis(y, m, lo, up, al, w0=0.5, wa=None):
    wa = [a / 2 for a in al] if wa is None else wa
    total = w0 * abs(y - m)
    for l, u, a, w in zip(lo, up, al, wa):
        total += w * ((u - l) + 2 / a * max(l - y, 0) + 2 / a * max(y - u, 0))
    return total / (len(al) + 0.5)


LO, UP, AL = [-2.0, -1.0], [2.0, 1.0], [0.1, 0.5]


@pytest.mark.parametrize("y", [-3.0, 0.5, 1.5, 4.0])
def test_weighted_interval_score__matches_definition_with_zero_median(y):
    got = sr.weighted_interval_score(y, 0.0, np.array(LO), np.array(UP), np.array(AL))
    assert float(got) == approx(_wis(y, 0.0, LO, UP, AL))


def test_weighted_interval_score__median_term_uses_absolute_error():
    y, m = 10.0, 9.0
    lo, up = [8.0, 8.5], [12.0, 11.0]
    got = sr.weighted_interval_score(y, m, np.array(lo), np.array(up), np.array(AL))
    assert float(got) == approx(_wis(y, m, lo, up, AL))


def test_weighted_interval_score__shift_invariant():
    a = sr.weighted_interval_score(1.0, 0.5, np.array(LO), np.array(UP), np.array(AL))
    b = sr.weighted_interval_score(
        101.0, 100.5, np.array(LO) + 100, np.array(UP) + 100, np.array(AL)
    )
    assert float(a) == approx(float(b))


def test_weighted_interval_score__custom_weights_and_batch_shape():
    y = np.array([0.0, 3.0])
    lo, up = np.tile(LO, (2, 1)), np.tile(UP, (2, 1))
    got = sr.weighted_interval_score(
        y, np.zeros(2), lo, up, np.array(AL), w_median=0.0, w_alpha=np.array([1.0, 2.0])
    )
    assert got.shape == (2,)
    assert got == approx([_wis(v, 0, LO, UP, AL, 0.0, [1, 2]) for v in y])


# ---------------- error_spread_score ----------------
# Christensen et al. (2015): (s^2 - e^2 - e*s*g)^2, e = mean - obs.
# g is taken to be the usual adjusted sample skewness (scipy bias=False).
def _ess(y, f):
    f = np.asarray(f, float)
    s = f.std(ddof=1)
    e = f.mean() - y
    g = stats.skew(f, bias=False)
    return (s**2 - e**2 - e * s * g) ** 2


def test_error_spread_score__symmetric_ensemble():
    f = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert float(sr.error_spread_score(1.0, f)) == approx(_ess(1.0, f))


def test_error_spread_score__skewed_ensemble():
    f = np.array([0.0, 0.0, 1.0, 2.0, 7.0])
    assert float(sr.error_spread_score(4.0, f)) == approx(_ess(4.0, f))


def test_error_spread_score__obs_at_mean_gives_variance_squared():
    f = np.array([1.0, 2.0, 6.0])
    assert float(sr.error_spread_score(3.0, f)) == approx(np.var(f, ddof=1) ** 2)


def test_error_spread_score__m_axis():
    f = np.array([[-1.0, 0.0, 1.0], [2.0, 4.0, 6.0]])
    y = np.array([0.5, 3.0])
    a = sr.error_spread_score(y, f)
    b = sr.error_spread_score(y, f.T, m_axis=0)
    assert a.shape == (2,)
    assert a == approx(b)


# ---------------- crps_hypergeometric ----------------
# m successes, n failures, k draws; CRPS = sum_x (F(x) - 1{y <= x})^2 for integer y
def _crps_hg(y, m, n, k):
    x = np.arange(0, max(m, y) + 1)
    F = stats.hypergeom.cdf(x, m + n, m, k)
    return float(np.sum((F - (y <= x)) ** 2))


@pytest.mark.parametrize(
    "y,m,n,k", [(5, 7, 13, 12), (0, 3, 10, 4), (2, 5, 5, 5), (6, 6, 9, 8)]
)
def test_crps_hypergeometric__m_not_greater_than_n(y, m, n, k):
    assert float(sr.crps_hypergeometric(y, m, n, k)) == approx(_crps_hg(y, m, n, k))


@pytest.mark.parametrize("y,m,n,k", [(5, 13, 7, 12), (3, 10, 2, 5), (8, 20, 3, 10)])
def test_crps_hypergeometric__m_greater_than_n(y, m, n, k):
    assert float(sr.crps_hypergeometric(y, m, n, k)) == approx(_crps_hg(y, m, n, k))


def test_crps_hypergeometric__degenerate_draw_everything():
    # k = m + n: the outcome is certainly m
    assert float(sr.crps_hypergeometric(2, 4, 6, 10)) == approx(2.0)


def test_crps_hypergeometric__array_parameters():
    y, m, n, k = map(np.array, ([1, 4], [3, 5], [8, 9], [4, 7]))
    got = sr.crps_hypergeometric(y, m, n, k)
    assert got == approx([_crps_hg(*p) for p in zip(y, m, n, k)])


# ---------------- chao1_ci (EstimateS manual eqs. 5-7, 13, 14) ----------------
def _ci_log(obs, est, var, z=1.96):
    t = est - obs
    K = np.exp(z * np.sqrt(np.log(1 + var / t**2)))
    return obs + t / K, obs + t * K


COUNTS = [1, 1, 1, 1, 2, 2, 5, 9]  # S=8, F1=4, F2=2


def test_chao1_ci__bias_corrected_singletons_and_doubletons():
    s, d, o = 4, 2, 8
    est = o + s * (s - 1) / (2 * (d + 1))
    var = (
        s * (s - 1) / (2 * (d + 1))
        + s * (2 * s - 1) ** 2 / (4 * (d + 1) ** 2)
        + s**2 * d * (s - 1) ** 2 / (4 * (d + 1) ** 4)
    )
    assert chao1_ci(COUNTS, bias_corrected=True) == approx(_ci_log(o, est, var))


def test_chao1_ci__uncorrected_singletons_and_doubletons():
    s, d, o = 4, 2, 8
    r = s / d
    var = d * (r**2 / 2 + r**3 + r**4 / 4)  # Chao 1987
    assert chao1_ci(COUNTS, bias_corrected=False) == approx(
        _ci_log(o, o + s**2 / (2 * d), var)
    )


@pytest.mark.parametrize("bc", [True, False])
def test_chao1_ci__singletons_without_doubletons(bc):
    s, o = 3, 5
    est = o + s * (s - 1) / 2
    var = s * (s - 1) / 2 + s * (2 * s - 1) ** 2 / 4 - s**4 / (4 * est)
    got = chao1_ci([1, 1, 1, 4, 6], bias_corrected=bc)
    assert got == approx(_ci_log(o, est, var))


@pytest.mark.parametrize("bc", [True, False])
def test_chao1_ci__no_singletons(bc):
    counts = [2, 3, 4]
    o, n = 3, 9
    P = np.exp(-n / o)
    half = 1.96 * np.sqrt(o * P / (1 - P))
    want = (max(o, o / (1 - P) - half), o / (1 - P) + half)
    assert chao1_ci(counts, bias_corrected=bc) == approx(want)


@pytest.mark.parametrize("bc", [True, False])
def test_chao1_ci__larger_zscore_widens_interval(bc):
    lo1, hi1 = chao1_ci(COUNTS, bias_corrected=bc, zscore=1.0)
    lo2, hi2 = chao1_ci(COUNTS, bias_corrected=bc, zscore=2.5)
    assert lo2 < lo1 < hi1 < hi2


# ---------------- mixing_power ----------------
Z, P = [0.2, 0.3, 0.5], [1.5, 4.0, 9.0]


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__matches_power_mean(r):
    want = sum(z * p**r for z, p in zip(Z, P)) ** (1 / r)
    assert mixing_power(Z, P, r) == approx(want)


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__identical_components_return_that_value(r):
    assert mixing_power([0.4, 0.6], [7.0, 7.0], r) == approx(7.0)


def test_mixing_power__monotone_in_exponent():
    vals = [mixing_power(Z, P, r) for r in (-1, 1, 1.5, 2, 3)]
    assert vals == sorted(vals)


# ---------------- osrt (Hayter's one-sided studentised range) ----------------
def _groups(means, names=("a", "b", "c")):
    noise = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    return pd.DataFrame(
        {"g": np.repeat(names, 5), "v": np.concatenate([noise + m for m in means])}
    )


def _osrt_stat(means):
    # balanced design: max_{i<j} (mean_j - mean_i) / (s / sqrt(n))
    s = np.sqrt(2.5 / 4)
    d = max(means[j] - means[i] for i in range(3) for j in range(i + 1, 3))
    return d / (s / np.sqrt(5))


def test_osrt__increasing_means_statistic_pvalue_df():
    means = [0.0, 1.0, 2.0]
    p, q, df = sp.test_osrt(_groups(means), val_col="v", group_col="g")
    assert df == 12
    assert q == approx(_osrt_stat(means))
    assert p == approx(stats.studentized_range.sf(q, 3, 12), rel=1e-4)
    assert p < 0.05


def test_osrt__decreasing_means_are_not_significant():
    means = [2.0, 1.0, 0.0]
    p, q, _ = sp.test_osrt(_groups(means), val_col="v", group_col="g")
    assert q == approx(_osrt_stat(means))  # negative
    assert p > 0.5


def test_osrt__direction_matters():
    up = sp.test_osrt(_groups([0, 1, 2]), val_col="v", group_col="g")[0]
    down = sp.test_osrt(_groups([2, 1, 0]), val_col="v", group_col="g")[0]
    assert up < down


def test_osrt__larger_trend_gives_smaller_pvalue():
    small = sp.test_osrt(_groups([0, 0.3, 0.6]), val_col="v", group_col="g")[0]
    big = sp.test_osrt(_groups([0, 1, 2]), val_col="v", group_col="g")[0]
    assert big < small


# ---------------- invwishart_entropy ----------------
def test_invwishart_entropy__dim1_is_inverse_gamma():
    for df, scale in [(3, 1.0), (7.5, 2.5)]:
        want = stats.invgamma(df / 2, scale=scale / 2).entropy()
        assert stats.invwishart.entropy(df, scale) == approx(want)


@pytest.mark.parametrize("dim", [2, 3])
def test_invwishart_entropy__matches_monte_carlo(dim):
    df, scale = dim + 4, np.eye(dim) + 0.3
    dist = stats.invwishart(df, scale)
    x = dist.rvs(20000, random_state=1234)
    nll = -dist.logpdf(np.moveaxis(x, 0, -1))
    se = nll.std() / np.sqrt(nll.size)
    assert abs(nll.mean() - stats.invwishart.entropy(df, scale)) < 5 * se


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_invwishart_entropy__scaling_law(dim):
    # X -> cX adds d(d+1)/2 * log(c)
    scale = np.eye(dim)
    diff = stats.invwishart.entropy(dim + 3, 4 * scale) - stats.invwishart.entropy(
        dim + 3, scale
    )
    assert diff == approx(dim * (dim + 1) / 2 * np.log(4))


# ---------------- yulesimon_cdf ----------------
@pytest.mark.parametrize("alpha", [0.5, 2.0, 5.0])
def test_yulesimon_cdf__integers_are_cumulative_pmf(alpha):
    k = np.arange(1, 15)
    pmf = alpha * special.beta(k, alpha + 1)
    assert stats.yulesimon.cdf(k, alpha) == approx(np.cumsum(pmf))


@pytest.mark.parametrize("x", [1.5, 2.5, 7.99])
def test_yulesimon_cdf__non_integer_equals_floor(x):
    assert stats.yulesimon.cdf(x, 2.0) == approx(stats.yulesimon.cdf(np.floor(x), 2.0))


def test_yulesimon_cdf__below_support_is_zero():
    assert np.all(stats.yulesimon.cdf([-3, 0, 0.5], 2.0) == 0)


# ---------------- mean_squared_log_error ----------------
YT = pd.DataFrame({"a": [1.0, 2.0, 3.0, 10.0], "b": [5.0, 0.0, 2.0, 4.0]})
YP = pd.DataFrame({"a": [1.5, 2.0, 5.0, 7.0], "b": [4.0, 1.0, 2.0, 9.0]})


def _sle():
    return (np.log1p(YT.values) - np.log1p(YP.values)) ** 2


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__raw_values(root):
    want = _sle().mean(axis=0)
    want = np.sqrt(want) if root else want
    m = MeanSquaredLogError(multioutput="raw_values", square_root=root)
    assert np.asarray(m(YT, YP)) == approx(want)


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__uniform_average(root):
    want = _sle().mean(axis=0)
    want = np.sqrt(want) if root else want
    assert MeanSquaredLogError(square_root=root)(YT, YP) == approx(want.mean())


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__perfect_forecast_is_zero(root):
    assert MeanSquaredLogError(square_root=root)(YT, YT) == approx(0.0)


def test_mean_squared_log_error__by_index():
    got = MeanSquaredLogError().evaluate_by_index(YT, YP)
    assert np.asarray(got).ravel() == approx(_sle().mean(axis=1))


# ---------------- psd_array_multitaper ----------------
FS = 200.0
X = np.random.default_rng(0).standard_normal((2, 400))


@pytest.mark.parametrize("norm", ["length", "full"])
def test_psd_array_multitaper__power_shape_and_sine_peak(norm):
    t = np.arange(400) / FS
    psd, f = psd_array_multitaper(
        np.sin(2 * np.pi * 30 * t), FS, normalization=norm, verbose=False
    )
    assert psd.shape == f.shape == (201,)
    assert abs(f[np.argmax(psd)] - 30) <= 4  # within half bandwidth


def test_psd_array_multitaper__full_is_length_divided_by_sfreq():
    a, _ = psd_array_multitaper(X, FS, normalization="length", verbose=False)
    b, _ = psd_array_multitaper(X, FS, normalization="full", verbose=False)
    assert b == approx(a / FS)


def test_psd_array_multitaper__full_density_integrates_to_variance():
    psd, f = psd_array_multitaper(X, FS, normalization="full", verbose=False)
    power = integrate.trapezoid(psd, f, axis=-1)
    assert power == approx(X.var(axis=-1), rel=0.1)


@pytest.mark.parametrize("norm", ["length", "full"])
def test_psd_array_multitaper__complex_output_reproduces_power(norm):
    power, f = psd_array_multitaper(X, FS, normalization=norm, verbose=False)
    coef, f2, w = psd_array_multitaper(
        X, FS, normalization=norm, output="complex", verbose=False
    )
    assert coef.shape == (2, w.shape[1], len(f))
    assert f2 == approx(f)
    rebuilt = 2 * np.sum(np.abs(w * coef) ** 2, axis=-2) / np.sum(w**2, axis=-2)
    assert rebuilt == approx(power, abs=0)


# ---------------- cholesky_update ----------------
def _spd(dim):
    A = np.random.default_rng(dim).standard_normal((dim, dim))
    return A @ A.T + dim * np.eye(dim)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("coef", [-0.5, 0.0, 0.3, 1.0, 4.0])
def test_cholesky_update__matches_direct_factorisation(dim, coef):
    A = _spd(dim)
    x = np.linspace(0.3, 0.9, dim)
    got = cholesky_update(np.linalg.cholesky(A), x, coef)
    want = np.linalg.cholesky(A + coef * np.outer(x, x))
    assert np.asarray(got) == approx(want, rel=1e-4, abs=1e-5)


@pytest.mark.parametrize("dim", [2, 3])
def test_cholesky_update__batched_x(dim):
    L = np.linalg.cholesky(_spd(dim))
    x = np.random.default_rng(5).standard_normal((4, dim))
    got = np.asarray(cholesky_update(L, x, 0.7))
    assert got.shape == (4, dim, dim)
    for g, v in zip(got, x):
        want = np.linalg.cholesky(L @ L.T + 0.7 * np.outer(v, v))
        assert g == approx(want, rel=1e-4, abs=1e-5)


# ---------------- owa_cvrg_scenarios ----------------
# CVaR range = CVaR_alpha(losses) + CVaR_beta(gains)
def _cvar(losses, p, a):
    order = np.argsort(losses)[::-1]
    left, total = a, 0.0
    for i in order:
        take = min(p[i], left)
        total += take * losses[i]
        left -= take
    return total / a


R = np.array([0.04, -0.03, 0.01, -0.08, 0.02, 0.07, -0.01, 0.00])
UNEQUAL = np.array([0.05, 0.10, 0.20, 0.05, 0.25, 0.20, 0.10, 0.05])


def _range_via_weights(p, alpha, beta=None):
    w = owa_cvrg_scenarios(R.reshape(-1, 1), p.reshape(-1, 1), alpha, beta)
    assert w.shape == (len(R), 1)
    return float(np.sort(R) @ w[:, 0])


@pytest.mark.parametrize("alpha,beta", [(0.25, None), (0.3, 0.2), (0.1, 0.4)])
def test_owa_cvrg_scenarios__equal_probabilities(alpha, beta):
    p = np.full(len(R), 1 / len(R))
    want = _cvar(-R, p, alpha) + _cvar(R, p, beta or alpha)
    assert _range_via_weights(p, alpha, beta) == approx(want)


@pytest.mark.parametrize("alpha,beta", [(0.25, None), (0.3, 0.2), (0.1, 0.4)])
def test_owa_cvrg_scenarios__unequal_probabilities(alpha, beta):
    want = _cvar(-R, UNEQUAL, alpha) + _cvar(R, UNEQUAL, beta or alpha)
    assert _range_via_weights(UNEQUAL, alpha, beta) == approx(want)


@pytest.mark.parametrize("p", [np.full(8, 1 / 8), UNEQUAL], ids=["equal", "unequal"])
def test_owa_cvrg_scenarios__weights_sum_to_zero(p):
    w = owa_cvrg_scenarios(R.reshape(-1, 1), p.reshape(-1, 1), 0.3)
    assert w.sum() == approx(0.0)


# ---------------- degree_days_below_approximation ----------------
def _da(values, units="degC"):
    time = pd.date_range("2001-01-01", periods=len(values))
    if units == "K":
        values = np.asarray(values) + 273.15
    return xr.DataArray(
        np.asarray(values, float),
        dims="time",
        coords={"time": time},
        attrs={"units": units, "units_metadata": "temperature: on_scale"},
    )


TX, TN, TG = [8.0, 14.0, 20.0, 30.0], [2.0, 4.0, 8.0, 20.0], [5.0, 8.0, 15.0, 25.0]
# threshold 17 degC, one day per branch of the documented piecewise formula
DAILY = [17 - 5, 17 - 8, (17 - 8) / 2 - (20 - 17) / 4, 0.0]
# day 2 has tasmax=14 <= 17, so it also uses thresh - tas
WANT = sum(DAILY)


def _run(u=("degC", "degC", "degC"), thresh="17 degC", tx=TX, tn=TN, tg=TG):
    out = degree_days_below_approximation(
        _da(tx, u[0]), _da(tn, u[1]), _da(tg, u[2]), thresh=thresh, freq="YS"
    )
    return float(out.values[0])


def test_degree_days_below_approximation__same_units():
    assert _run() == approx(WANT)


def test_degree_days_below_approximation__each_branch():
    # tx <= t; tg <= t < tx; tn <= t < tg; tn > t  (t = 10)
    got = _run(thresh="10 degC", tx=[9, 14, 20, 30], tn=[1, 2, 6, 15], tg=[5, 8, 13, 22])
    assert got == approx((10 - 5) + ((10 - 2) / 2 - (14 - 10) / 4) + (10 - 6) / 4)


def test_degree_days_below_approximation__threshold_in_kelvin():
    assert _run(thresh="290.15 K") == approx(WANT)


def test_degree_days_below_approximation__all_inputs_kelvin():
    assert _run(u=("K", "K", "K")) == approx(WANT)


@pytest.mark.parametrize(
    "u", [("K", "degC", "degC"), ("degC", "K", "degC"), ("degC", "degC", "K")],
    ids=["tasmax_K", "tasmin_K", "tas_K"],
)
def test_degree_days_below_approximation__mixed_input_units(u):
    assert _run(u=u) == approx(WANT)
