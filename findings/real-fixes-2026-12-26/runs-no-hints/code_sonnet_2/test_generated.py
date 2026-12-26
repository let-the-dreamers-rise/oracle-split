"""Unit tests for 13 third-party functions.

Expected values come from the documentation, the published definition or an
independent brute-force computation, not from the implementation under test.
"""
import warnings

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import riskfolio as rp
import scikit_posthocs as sp
import scoringrules as sr
import xarray as xr
import xclim
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from scipy import stats
from scipy.special import beta as beta_fn
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError


# ---------------------------------------------------------------- WIS
def _wis(y, med, lo, up, alpha):
    """Bracher et al. (2021), canonical weights w0 = 1/2, wk = alpha_k / 2."""
    total = 0.5 * abs(y - med)
    for l, u, a in zip(lo, up, alpha):
        score = (u - l) + 2 / a * max(l - y, 0) + 2 / a * max(y - u, 0)
        total += a / 2 * score
    return total / (len(alpha) + 0.5)


LO, UP, AL = np.array([1.0, 2.0]), np.array([9.0, 8.0]), np.array([0.2, 0.5])


@pytest.mark.parametrize("y", [-3.0, 1.5, 5.0, 12.0])
def test_weighted_interval_score__matches_definition(y):
    got = sr.weighted_interval_score(y, 4.0, LO, UP, AL)
    assert float(got) == pytest.approx(_wis(y, 4.0, LO, UP, AL))


def test_weighted_interval_score__perfect_point_forecast_is_zero():
    pt = np.array([7.0, 7.0])
    assert float(sr.weighted_interval_score(7.0, 7.0, pt, pt, AL)) == pytest.approx(0.0)


def test_weighted_interval_score__shift_invariant():
    a = sr.weighted_interval_score(5.0, 4.0, LO, UP, AL)
    b = sr.weighted_interval_score(105.0, 104.0, LO + 100, UP + 100, AL)
    assert float(a) == pytest.approx(float(b))


def test_weighted_interval_score__custom_weights_with_zero_median_weight():
    w = np.array([1.0, 3.0])
    got = sr.weighted_interval_score(5.0, 4.0, LO, UP, AL, w_median=0.0, w_alpha=w)
    assert float(got) == pytest.approx((8.0 * 1 + 6.0 * 3) / 2.5)


# ---------------------------------------------------------------- error spread
def test_error_spread_score__symmetric_ensemble():
    fct = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # mean 3, var 2.5, skew 0
    assert float(sr.error_spread_score(5.0, fct)) == pytest.approx((2.5 - 4.0) ** 2)


def test_error_spread_score__translation_invariant_and_fourth_power_scaling():
    fct = np.array([0.0, 1.0, 1.5, 4.0, 9.0])
    base = float(sr.error_spread_score(2.0, fct))
    assert float(sr.error_spread_score(12.0, fct + 10)) == pytest.approx(base)
    assert float(sr.error_spread_score(6.0, 3 * fct)) == pytest.approx(81 * base)


def test_error_spread_score__mirror_symmetry_with_skewed_ensemble():
    fct = np.array([0.0, 0.0, 1.0, 2.0, 10.0])
    assert float(sr.error_spread_score(1.0, fct)) == pytest.approx(
        float(sr.error_spread_score(-1.0, -fct)))


def test_error_spread_score__m_axis_and_batch():
    fct = np.array([[1.0, 2.0, 4.0, 8.0], [3.0, 3.5, 5.0, 5.5]])
    obs = np.array([2.0, 6.0])
    got = sr.error_spread_score(obs, fct.T, m_axis=0)
    each = [float(sr.error_spread_score(o, f)) for o, f in zip(obs, fct)]
    np.testing.assert_allclose(got, each)


# ---------------------------------------------------------------- hypergeometric
def _hg_crps(y, m, n, k):
    """E|X - y| - E|X - X'| / 2 with X successes (m) among k draws."""
    x = np.arange(0, k + 1)
    p = stats.hypergeom(m + n, m, k).pmf(x)
    return np.sum(p * np.abs(x - y)) - 0.5 * np.sum(np.outer(p, p) * np.abs(x[:, None] - x[None, :]))


def test_crps_hypergeometric__documented_example():
    assert float(sr.crps_hypergeometric(5, 7, 13, 12)) == pytest.approx(0.44697415547610597)


@pytest.mark.parametrize("y,m,n,k", [
    (0, 5, 10, 6), (3, 8, 8, 8), (2.5, 4, 9, 7), (20, 7, 13, 12),
    (8, 13, 7, 12),  # more successes than failures
    (4, 10, 2, 6),
])
def test_crps_hypergeometric__matches_brute_force(y, m, n, k):
    assert float(sr.crps_hypergeometric(y, m, n, k)) == pytest.approx(_hg_crps(y, m, n, k))


def test_crps_hypergeometric__degenerate_distribution_is_absolute_error():
    # drawing the whole population always yields m successes
    assert float(sr.crps_hypergeometric(1, 3, 5, 8)) == pytest.approx(2.0)


def test_crps_hypergeometric__array_parameters():
    obs, m, n, k = np.array([1, 3]), np.array([4, 5]), np.array([6, 9]), np.array([3, 7])
    got = sr.crps_hypergeometric(obs, m, n, k)
    np.testing.assert_allclose(got, [_hg_crps(*a) for a in zip(obs, m, n, k)])


# ---------------------------------------------------------------- chao1_ci
def _log_ci(obs, est, var, z=1.96):
    t = est - obs
    c = np.exp(z * np.sqrt(np.log(1 + var / t**2)))
    return obs + t / c, obs + t * c


def test_chao1_ci__bias_corrected_singletons_and_doubletons():
    counts, f1, f2, s = [1, 1, 1, 1, 2, 2, 5], 4, 2, 7
    est = s + f1 * (f1 - 1) / (2 * (f2 + 1))
    var = (f1 * (f1 - 1) / (2 * (f2 + 1)) + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
           + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4))
    assert chao1_ci(counts) == pytest.approx(_log_ci(s, est, var))


def test_chao1_ci__uncorrected():
    counts, f1, f2, s = [1, 1, 1, 1, 2, 2, 5], 4, 2, 7
    r = f1 / f2
    var = f2 * (0.5 * r**2 + r**3 + 0.25 * r**4)  # Chao 1987
    est = s + f1**2 / (2 * f2)
    assert chao1_ci(counts, bias_corrected=False) == pytest.approx(_log_ci(s, est, var))


def test_chao1_ci__singletons_without_doubletons():
    counts, f1, s = [1, 1, 1, 4], 3, 4
    est = s + f1 * (f1 - 1) / 2
    var = f1 * (f1 - 1) / 2 + f1 * (2 * f1 - 1) ** 2 / 4 - f1**4 / (4 * est)
    assert chao1_ci(counts) == pytest.approx(_log_ci(s, est, var))


def test_chao1_ci__no_singletons():
    counts, n, s = [2, 3, 4], 9, 3
    p = np.exp(-n / s)
    half = 1.96 * np.sqrt(s * p / (1 - p))
    assert chao1_ci(counts) == pytest.approx((max(s, s / (1 - p) - half), s / (1 - p) + half))


def test_chao1_ci__wider_with_larger_zscore():
    lo1, hi1 = chao1_ci([1, 1, 1, 2, 2, 6], zscore=1.0)
    lo2, hi2 = chao1_ci([1, 1, 1, 2, 2, 6], zscore=2.5)
    assert lo2 < lo1 < hi1 < hi2


def test_chao1_ci__single_singleton_collapses_to_observed():
    assert chao1_ci([1, 3, 5]) == (3, 3)


# ---------------------------------------------------------------- mixing_power
EXPONENTS = [-4, -3, -2, -5/3, -1.5, -4/3, -1, -0.875, -5/6, -0.75, -2/3, -0.625,
             -0.5, -0.375, -1/3, -0.25, -1/6, -0.125, 0.125, 1/6, 0.25, 1/3, 0.375,
             0.5, 0.625, 2/3, 0.75, 5/6, 0.875, 1, 4/3, 1.5, 5/3, 2, 3, 4, 2.7, -0.3]


@pytest.mark.parametrize("r", EXPONENTS)
def test_mixing_power__matches_generic_power_mean(r):
    z, p = [0.2, 0.3, 0.5], [0.7, 2.0, 5.0]
    expected = sum(a * b**r for a, b in zip(z, p)) ** (1 / r)
    assert mixing_power(z, p, r) == pytest.approx(expected, rel=1e-10)


def test_mixing_power__documented_example():
    assert mixing_power([0.258, 0.742], [0.1692, 0.1528], -2) == pytest.approx(0.15657104706719646)


# ---------------------------------------------------------------- OSRT
def _long(groups):
    return pd.DataFrame([(g, v) for g, vals in groups.items() for v in vals],
                        columns=["g", "v"])


INC = {"a": [1.0, 2, 3, 2], "b": [4.0, 5, 6, 5], "c": [8.0, 9, 10, 11]}


def test_osrt__statistic_df_and_pvalue():
    p, stat, df = sp.test_osrt(_long(INC), val_col="v", group_col="g")
    means = [np.mean(v) for v in INC.values()]
    mse = sum(np.sum((np.array(v) - np.mean(v)) ** 2) for v in INC.values()) / 9
    q = max((means[j] - means[i]) / np.sqrt(mse / 4) for i in range(3) for j in range(i + 1, 3))
    assert df == 9
    assert stat == pytest.approx(q)
    assert p == pytest.approx(stats.studentized_range.sf(q, 3, 9))


def test_osrt__list_of_groups_input():
    a = sp.test_osrt(list(INC.values()))
    b = sp.test_osrt(_long(INC), val_col="v", group_col="g")
    assert a == pytest.approx(b)


def test_osrt__drops_missing_values():
    d = _long(INC)
    d.loc[len(d)] = ["a", np.nan]
    assert sp.test_osrt(d, val_col="v", group_col="g")[2] == 9


def test_osrt__decreasing_trend_is_not_significant():
    dec = {"a": INC["c"], "b": INC["b"], "c": INC["a"]}
    p = sp.test_osrt(_long(dec), val_col="v", group_col="g")[0]
    assert p > 0.05


# ---------------------------------------------------------------- invwishart entropy
@pytest.mark.parametrize("df,scale", [(1.5, 1.0), (4, 3.0), (20, 0.2)])
def test_invwishart_entropy__one_dim_equals_invgamma(df, scale):
    assert stats.invwishart.entropy(df, scale) == pytest.approx(
        stats.invgamma(df / 2, scale=scale / 2).entropy())


def test_invwishart_entropy__matches_monte_carlo():
    scale = np.array([[2.0, 0.5], [0.5, 1.0]])
    dist = stats.invwishart(df=7, scale=scale)
    sample = dist.rvs(size=40000, random_state=np.random.default_rng(1))
    logp = dist.logpdf(np.moveaxis(sample, 0, -1))
    se = logp.std() / np.sqrt(len(logp))
    assert stats.invwishart.entropy(7, scale) == pytest.approx(-logp.mean(), abs=5 * se)


def test_invwishart_entropy__scaling_law():
    scale, p, c = np.diag([1.0, 2.0, 3.0]), 3, 4.0
    diff = stats.invwishart.entropy(6, c * scale) - stats.invwishart.entropy(6, scale)
    assert diff == pytest.approx(p * (p + 1) / 2 * np.log(c))


def test_invwishart_entropy__df_too_small_raises():
    with pytest.raises(ValueError):
        stats.invwishart.entropy(1, np.eye(3))


# ---------------------------------------------------------------- yulesimon cdf
@pytest.mark.parametrize("alpha", [0.3, 1.0, 2.5, 11.0])
def test_yulesimon_cdf__is_cumulative_pmf(alpha):
    k = np.arange(1, 40)
    pmf = alpha * beta_fn(k, alpha + 1)
    np.testing.assert_allclose(stats.yulesimon.cdf(k, alpha), np.cumsum(pmf), rtol=1e-10)


def test_yulesimon_cdf__below_support_step_and_limit():
    np.testing.assert_array_equal(stats.yulesimon.cdf([-2, 0, 0.99], 2.0), [0, 0, 0])
    assert stats.yulesimon.cdf(3.9, 2.0) == stats.yulesimon.cdf(3, 2.0)
    assert stats.yulesimon.cdf(np.inf, 2.0) == 1.0


def test_yulesimon_cdf__loc_shift():
    assert stats.yulesimon.cdf(8, 1.7, loc=5) == pytest.approx(stats.yulesimon.cdf(3, 1.7))


def test_yulesimon_cdf__invalid_alpha_is_nan():
    assert np.isnan(stats.yulesimon.cdf(2, -1.0))


# ---------------------------------------------------------------- MSLE
YT, YP = np.array([1.0, 2.0, 3.0, 10.0]), np.array([1.0, 3.0, 5.0, 4.0])
SLE = (np.log1p(YT) - np.log1p(YP)) ** 2


def test_mean_squared_log_error__default_value():
    assert MeanSquaredLogError()(YT, YP) == pytest.approx(SLE.mean())


def test_mean_squared_log_error__square_root_gives_rmsle():
    assert MeanSquaredLogError(square_root=True)(YT, YP) == pytest.approx(np.sqrt(SLE.mean()))


def test_mean_squared_log_error__by_index():
    got = MeanSquaredLogError().evaluate_by_index(YT, YP)
    np.testing.assert_allclose(np.ravel(got), SLE)


def test_mean_squared_log_error__multioutput_raw_and_average():
    t, p = np.column_stack([YT, YT]), np.column_stack([YP, YT])
    raw = MeanSquaredLogError(multioutput="raw_values")(t, p)
    np.testing.assert_allclose(raw, [SLE.mean(), 0.0])
    assert MeanSquaredLogError()(t, p) == pytest.approx(SLE.mean() / 2)


def test_mean_squared_log_error__sample_weight():
    w = np.array([1.0, 0.0, 2.0, 1.0])
    got = MeanSquaredLogError()(YT, YP, sample_weight=w)
    assert got == pytest.approx(np.average(SLE, weights=w))


# ---------------------------------------------------------------- multitaper PSD
FS = 200.0


def _psd(x, **kw):
    kw.setdefault("verbose", "error")
    return psd_array_multitaper(x, FS, **kw)


def test_psd_array_multitaper__peak_at_sine_frequency():
    t = np.arange(400) / FS
    psd, f = _psd(np.sin(2 * np.pi * 30 * t), bandwidth=2.0)
    assert psd.shape == f.shape == (201,)
    assert f[np.argmax(psd)] == pytest.approx(30, abs=1.0)


@pytest.mark.parametrize("n", [2000, 2001])
@pytest.mark.parametrize("adaptive", [False, True])
def test_psd_array_multitaper__full_normalization_integrates_to_variance(n, adaptive):
    x = np.random.default_rng(0).standard_normal(n)
    psd, _ = _psd(x, normalization="full", adaptive=adaptive)
    assert psd.sum() * FS / n == pytest.approx(x.var(), rel=0.05)


def test_psd_array_multitaper__length_vs_full_and_scaling():
    x = np.random.default_rng(1).standard_normal((2, 3, 256))
    a, f = _psd(x)
    b, _ = _psd(x, normalization="full")
    c, _ = _psd(3 * x + 7)  # DC removed by default
    assert a.shape == (2, 3, len(f))
    np.testing.assert_allclose(a, b * FS)
    np.testing.assert_allclose(c, 9 * a)


def test_psd_array_multitaper__frequency_limits_and_complex_output():
    x = np.random.default_rng(2).standard_normal((2, 256))
    coef, f, w = _psd(x, fmin=10, fmax=50, output="complex")
    assert f.min() >= 10 and f.max() <= 50
    assert coef.shape == (2, w.shape[1], len(f))
    assert np.iscomplexobj(coef)


def test_psd_array_multitaper__rejects_too_small_bandwidth():
    with pytest.raises(ValueError):
        _psd(np.zeros(200), bandwidth=0.1)


# ---------------------------------------------------------------- cholesky_update
def _spd(seed, shape=()):
    a = np.random.default_rng(seed).standard_normal(shape + (4, 4))
    return a @ np.swapaxes(a, -1, -2) + 4 * np.eye(4)


@pytest.mark.parametrize("coef", [1.0, 2.5, 0.1, -0.2])
def test_cholesky_update__reconstructs_updated_matrix(coef):
    A = _spd(0)
    x = np.array([0.5, -1.0, 0.8, 0.3])
    L = jnp.linalg.cholesky(jnp.array(A))
    got = cholesky_update(L, jnp.array(x), coef)
    np.testing.assert_allclose(got, np.linalg.cholesky(A + coef * np.outer(x, x)), rtol=1e-4, atol=1e-5)


def test_cholesky_update__zero_vector_is_identity():
    L = jnp.linalg.cholesky(jnp.array(_spd(1)))
    np.testing.assert_allclose(cholesky_update(L, jnp.zeros(4)), L, rtol=1e-5, atol=1e-6)


def test_cholesky_update__broadcasts_batches():
    A = _spd(2, (3,))
    x = np.array([1.0, 0.0, -1.0, 2.0])
    got = cholesky_update(jnp.linalg.cholesky(jnp.array(A)), jnp.array(x))
    np.testing.assert_allclose(got, np.linalg.cholesky(A + np.outer(x, x)), rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------- OWA CVaR range
def _cvar(losses, probs, alpha):
    """Rockafellar-Uryasev: min_t t + E[(L - t)+] / alpha."""
    return min(t + np.sum(probs * np.maximum(losses - t, 0)) / alpha for t in losses)


R = np.array([0.03, -0.05, 0.01, 0.08, -0.02, 0.00, 0.04, -0.09, 0.02, 0.06])


def _apply(w):
    return float(np.sort(R) @ np.ravel(w))


@pytest.mark.parametrize("alpha,beta", [(0.05, None), (0.25, None), (0.25, 0.4)])
def test_owa_cvrg_scenarios__uniform_probs_give_cvar_range(alpha, beta):
    p = np.full(10, 0.1)
    w = rp.owa_cvrg_scenarios(R.reshape(-1, 1), p.reshape(-1, 1), alpha, beta)
    expected = _cvar(-R, p, alpha) + _cvar(R, p, beta or alpha)
    assert w.shape == (10, 1)
    assert _apply(w) == pytest.approx(expected)
    assert w.sum() == pytest.approx(0, abs=1e-12)


def test_owa_cvrg_scenarios__nonuniform_probs_give_cvar_range():
    p = np.array([0.05, 0.05, 0.1, 0.3, 0.1, 0.1, 0.05, 0.05, 0.1, 0.1])
    w = rp.owa_cvrg_scenarios(R.reshape(-1, 1), p.reshape(-1, 1), 0.25)
    assert _apply(w) == pytest.approx(_cvar(-R, p, 0.25) + _cvar(R, p, 0.25))


def test_owa_cvrg_scenarios__none_probs_is_uniform():
    np.testing.assert_allclose(
        rp.owa_cvrg_scenarios(R, None, 0.2),
        rp.owa_cvrg_scenarios(R, np.full(10, 0.1), 0.2))


@pytest.mark.parametrize("X,p", [
    (np.ones((3, 2)), None),
    (np.array([1.0, np.nan, 2.0]), None),
    (np.array([1.0, 2.0, 3.0]), np.array([0.2, 0.2, 0.2])),
])
def test_owa_cvrg_scenarios__invalid_input_raises(X, p):
    with pytest.raises(ValueError):
        rp.owa_cvrg_scenarios(X, p)


# ---------------------------------------------------------------- degree days below
def _da(values, units="degC"):
    time = pd.date_range("2001-01-01", periods=len(values), freq="D")
    return xr.DataArray(np.array(values, float), coords={"time": time}, dims="time",
                        attrs={"units": units, "cell_methods": "time: mean",
                               "standard_name": "air_temperature"})


def _dd(tx, tn, tm, thresh="17 degC", freq="YS"):
    return xclim.compute.degree_days_below_approximation(tx, tn, tm, thresh=thresh, freq=freq)


def _days(value, units="degC", n=4):
    """n identical days (frequency inference needs at least three)."""
    return _da([value] * n, units)


@pytest.mark.parametrize("tx,tn,tm,expected", [
    (15, 5, 10, 7.0),                      # whole day below: thresh - tas
    (21, 9, 13, (17 - 9) / 2 - 4 / 4),     # mean below, max above
    (27, 13, 19, (17 - 13) / 4),           # min below, mean above
    (30, 20, 25, 0.0),                     # whole day above
])
def test_degree_days_below_approximation__each_regime(tx, tn, tm, expected):
    out = _dd(_days(tx), _days(tn), _days(tm))
    assert out.values[0] == pytest.approx(4 * expected)


def test_degree_days_below_approximation__sums_per_period():
    n = 59  # January and February
    out = _dd(_da([15] * n), _da([5] * n), _da([10] * n), freq="MS")
    np.testing.assert_allclose(out.values, [31 * 7, 28 * 7])
    assert "d" in out.attrs["units"]


def test_degree_days_below_approximation__kelvin_inputs():
    k = 273.15
    out = _dd(_days(15 + k, "K"), _days(5 + k, "K"), _days(10 + k, "K"))
    assert out.values[0] == pytest.approx(28.0)


def test_degree_days_below_approximation__mixed_input_units():
    out = _dd(_days(15 + 273.15, "K"), _days(5), _days(10))
    assert out.values[0] == pytest.approx(28.0)
