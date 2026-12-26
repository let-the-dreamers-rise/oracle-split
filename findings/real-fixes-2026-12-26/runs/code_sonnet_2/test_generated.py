"""Unit tests. Expected values come from definitions or independent reference
computations, not from the current output of the function under test."""
import math

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import riskfolio as rp
import scikit_posthocs as sp
import scoringrules as sr
import xarray as xr
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from scipy import special, stats
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation


# ---------------------------------------------------------- weighted_interval_score
def _wis(y, median, lower, upper, alpha):
    """Bracher et al. (2021), eq. 1, with canonical weights alpha/2 and 1/2."""
    total = 0.5 * abs(y - median)
    for l, u, a in zip(lower, upper, alpha):
        score = (u - l) + 2 / a * max(l - y, 0) + 2 / a * max(y - u, 0)
        total += a / 2 * score
    return total / (len(alpha) + 0.5)


@pytest.mark.parametrize("y", [-3.0, 0.4, 5.0])
def test_weighted_interval_score__matches_definition(y):
    lower, upper, alpha = [-1.0, 0.0], [3.0, 2.0], [0.1, 0.5]
    got = sr.weighted_interval_score(y, 1.0, np.array(lower), np.array(upper), np.array(alpha))
    assert float(got) == pytest.approx(_wis(y, 1.0, lower, upper, alpha))


def test_weighted_interval_score__perfect_point_forecast_is_zero():
    got = sr.weighted_interval_score(7.0, 7.0, np.array([7.0]), np.array([7.0]), np.array([0.2]))
    assert float(got) == pytest.approx(0.0)


def test_weighted_interval_score__custom_weights_with_zero_median():
    # median = obs = 0, so the median term vanishes: width 2 * weight 3 / 1.5
    got = sr.weighted_interval_score(
        0.0, 0.0, np.array([-1.0]), np.array([1.0]), np.array([0.5]),
        w_median=0.5, w_alpha=np.array([3.0]),
    )
    assert float(got) == pytest.approx(4.0)


def test_weighted_interval_score__translation_invariant():
    lower, upper, alpha = np.array([-1.0]), np.array([2.0]), np.array([0.2])
    a = sr.weighted_interval_score(3.0, 0.5, lower, upper, alpha)
    b = sr.weighted_interval_score(13.0, 10.5, lower + 10, upper + 10, alpha)
    assert float(a) == pytest.approx(float(b))


# ------------------------------------------------------------- error_spread_score
def _ess(obs, ens):
    """Christensen et al. (2015): (s^2 - e^2 - e*s*g)^2, g = unbiased sample skewness."""
    ens = np.asarray(ens, float)
    s = ens.std(ddof=1)
    e = ens.mean() - obs
    g = stats.skew(ens, bias=False)
    return (s**2 - e**2 - e * s * g) ** 2


def test_error_spread_score__symmetric_ensemble():
    # mean 2, s^2 = 1, skew 0, error 2
    assert float(sr.error_spread_score(0.0, np.array([1.0, 2.0, 3.0]))) == pytest.approx(9.0)


def test_error_spread_score__skewed_ensemble_uses_sample_skewness():
    ens = np.array([0.0, 0.0, 1.0, 2.0, 7.0])
    assert float(sr.error_spread_score(1.0, ens)) == pytest.approx(_ess(1.0, ens))


def test_error_spread_score__zero_error_gives_variance_squared():
    ens = np.array([0.0, 0.0, 1.0, 7.0])
    got = sr.error_spread_score(ens.mean(), ens)
    assert float(got) == pytest.approx(ens.var(ddof=1) ** 2)


def test_error_spread_score__m_axis():
    fct = np.random.default_rng(0).normal(size=(3, 6))
    obs = np.array([0.1, -0.2, 0.3])
    np.testing.assert_allclose(
        sr.error_spread_score(obs, fct.T, m_axis=0), sr.error_spread_score(obs, fct)
    )


# ------------------------------------------------------------ crps_hypergeometric
def _crps_hg(y, m, n, k):
    """sum over integers of (F(x) - 1{y <= x})^2, for integer y."""
    x = np.arange(min(0, y), max(k, y) + 1)
    cdf = stats.hypergeom(m + n, m, k).cdf(x)
    return float(np.sum((cdf - (y <= x)) ** 2))


@pytest.mark.parametrize(
    "y,m,n,k",
    [(5, 7, 13, 12), (0, 3, 10, 4), (2, 5, 5, 5), (3, 10, 10, 0), (1, 4, 20, 24),
     (12, 6, 8, 7), (8, 15, 4, 10), (3, 9, 2, 5)],
)
def test_crps_hypergeometric__matches_cdf_definition(y, m, n, k):
    got = sr.crps_hypergeometric(y, m, n, k)
    assert float(got) == pytest.approx(_crps_hg(y, m, n, k), abs=1e-8)


def test_crps_hypergeometric__array_parameters():
    y, m, n, k = map(np.array, ([1, 4], [3, 6], [8, 9], [5, 7]))
    expected = [_crps_hg(*p) for p in zip(y, m, n, k)]
    np.testing.assert_allclose(sr.crps_hypergeometric(y, m, n, k), expected)


# ------------------------------------------------------------------------ chao1_ci
def _log_ci(observed, chao, var, z=1.96):
    t = chao - observed
    big_k = math.exp(z * math.sqrt(math.log(1 + var / t**2)))
    return observed + t / big_k, observed + t * big_k


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__singletons_and_doubletons(bias_corrected):
    counts = [1, 1, 1, 1, 2, 2, 5, 9]
    s_obs, f1, f2 = 8, 4, 2
    if bias_corrected:
        chao = s_obs + f1 * (f1 - 1) / (2 * (f2 + 1))
        var = (f1 * (f1 - 1) / (2 * (f2 + 1))
               + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
               + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4))
    else:
        chao = s_obs + f1**2 / (2 * f2)
        r = f1 / f2
        var = f2 * (r**2 / 2 + r**3 + r**4 / 4)
    assert chao1_ci(counts, bias_corrected) == pytest.approx(_log_ci(s_obs, chao, var))


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__singletons_without_doubletons(bias_corrected):
    counts = [1, 1, 1, 4, 6]
    s_obs, f1 = 5, 3
    chao = s_obs + f1 * (f1 - 1) / 2
    var = f1 * (f1 - 1) / 2 + f1 * (2 * f1 - 1) ** 2 / 4 - f1**4 / (4 * chao)
    assert chao1_ci(counts, bias_corrected) == pytest.approx(_log_ci(s_obs, chao, var))


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__no_singletons(bias_corrected):
    counts = [2, 2, 3, 4]
    s_obs, n = 4, 11
    p = math.exp(-n / s_obs)
    half = 1.96 * math.sqrt(s_obs * p / (1 - p))
    expected = (max(s_obs, s_obs / (1 - p) - half), s_obs / (1 - p) + half)
    assert chao1_ci(counts, bias_corrected) == pytest.approx(expected)


def test_chao1_ci__larger_zscore_widens_interval():
    counts = [1, 1, 1, 2, 2, 5]
    lo95, hi95 = chao1_ci(counts)
    lo99, hi99 = chao1_ci(counts, zscore=2.576)
    assert lo99 < lo95 < hi95 < hi99


# ------------------------------------------------------------------- mixing_power
@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__matches_power_mean(r):
    fracs, props = [0.2, 0.3, 0.5], [1.5, 4.0, 9.0]
    expected = sum(f * p**r for f, p in zip(fracs, props)) ** (1 / r)
    assert mixing_power(fracs, props, r) == pytest.approx(expected)


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__pure_component_returns_its_property(r):
    assert mixing_power([1.0], [4.0], r) == pytest.approx(4.0)


# --------------------------------------------------------------------------- osrt
def _groups(means):
    noise = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    return pd.DataFrame({
        "g": np.repeat(list("abc"), noise.size),
        "v": np.concatenate([m + noise for m in means]),
    })


def test_osrt__increasing_means_are_significant():
    p, stat, df = sp.test_osrt(_groups([0, 3, 6]), val_col="v", group_col="g")
    # pooled variance 0.625, largest difference 6, n = 5 per group
    assert stat == pytest.approx(6 / math.sqrt(0.625 / 5))
    assert df == 12
    assert p == pytest.approx(stats.studentized_range.sf(stat, 3, 12))
    assert p < 0.001


def test_osrt__decreasing_means_are_not_significant():
    p, _, _ = sp.test_osrt(_groups([6, 3, 0]), val_col="v", group_col="g")
    assert p > 0.5


def test_osrt__equal_means():
    p, stat, _ = sp.test_osrt(_groups([2, 2, 2]), val_col="v", group_col="g")
    assert stat == pytest.approx(0.0, abs=1e-12)
    assert p == pytest.approx(1.0)


# ------------------------------------------------------------- invwishart_entropy
def _iw_entropy(df, scale):
    scale = np.atleast_2d(scale)
    d = scale.shape[0]
    return (special.multigammaln(df / 2, d) + df * d / 2
            + (d + 1) / 2 * (np.linalg.slogdet(scale)[1] - d * math.log(2))
            - (df + d + 1) / 2 * sum(special.digamma((df - i) / 2) for i in range(d)))


SCALES = {
    1: np.array([[2.5]]),
    2: np.array([[2.0, 0.6], [0.6, 1.0]]),
    3: np.array([[3.0, 0.5, 0.2], [0.5, 2.0, -0.3], [0.2, -0.3, 1.0]]),
}


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_invwishart_entropy__closed_form(dim):
    df = dim + 4
    got = stats.invwishart.entropy(df, SCALES[dim])
    assert got == pytest.approx(_iw_entropy(df, SCALES[dim]))


def test_invwishart_entropy__dim1_equals_inverse_gamma():
    got = stats.invwishart.entropy(6, 2.5)
    assert got == pytest.approx(stats.invgamma(3, scale=1.25).entropy())


@pytest.mark.parametrize("dim", [2, 3])
def test_invwishart_entropy__monte_carlo(dim):
    dist = stats.invwishart(dim + 6, SCALES[dim])
    sample = dist.rvs(20000, random_state=1)
    estimate = -np.mean(dist.logpdf(np.moveaxis(sample, 0, -1)))
    assert dist.entropy() == pytest.approx(estimate, abs=0.08)


# ------------------------------------------------------------------ yulesimon_cdf
@pytest.mark.parametrize("alpha", [0.5, 2.0, 5.0])
def test_yulesimon_cdf__integer_x_is_cumulative_pmf(alpha):
    k = np.arange(1, 15)
    expected = np.cumsum(stats.yulesimon.pmf(k, alpha))
    np.testing.assert_allclose(stats.yulesimon.cdf(k, alpha), expected)


@pytest.mark.parametrize("x", [1.5, 2.25, 7.9])
def test_yulesimon_cdf__non_integer_x_equals_value_at_floor(x):
    assert stats.yulesimon.cdf(x, 2.0) == pytest.approx(stats.yulesimon.cdf(math.floor(x), 2.0))


def test_yulesimon_cdf__below_support_is_zero():
    np.testing.assert_array_equal(stats.yulesimon.cdf([-1, 0, 0.5, 0.999], 2.0), 0)


# --------------------------------------------------------- mean_squared_log_error
def _frame(a):
    return pd.DataFrame(a, columns=["x", "y"])


YT = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
YP = np.array([[1.5, 12.0], [2.0, 15.0], [5.0, 33.0]])
SLE = (np.log1p(YT) - np.log1p(YP)) ** 2


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__univariate(square_root):
    got = MeanSquaredLogError(square_root=square_root)(YT[:, 0], YP[:, 0])
    expected = SLE[:, 0].mean()
    assert got == pytest.approx(math.sqrt(expected) if square_root else expected)


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__multioutput_raw_values(square_root):
    metric = MeanSquaredLogError(multioutput="raw_values", square_root=square_root)
    expected = SLE.mean(axis=0)
    if square_root:
        expected = np.sqrt(expected)
    np.testing.assert_allclose(metric(_frame(YT), _frame(YP)), expected)


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__perfect_forecast_is_zero(square_root):
    assert MeanSquaredLogError(square_root=square_root)(YT[:, 0], YT[:, 0]) == 0


# ----------------------------------------------------------- psd_array_multitaper
SFREQ = 200.0


def _signal():
    t = np.arange(400) / SFREQ
    noise = np.random.default_rng(0).normal(scale=0.1, size=(2, t.size))
    return np.sin(2 * np.pi * 20 * t) + noise


def _psd(x, **kwargs):
    return psd_array_multitaper(x, SFREQ, verbose="error", **kwargs)


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__power_shape_and_peak(normalization):
    psd, freqs = _psd(_signal(), normalization=normalization, output="power")
    assert psd.shape == (2, freqs.size)
    assert np.all(psd >= 0)
    np.testing.assert_allclose(freqs[psd.argmax(axis=-1)], 20, atol=2)


def test_psd_array_multitaper__full_is_length_divided_by_sfreq():
    length, _ = _psd(_signal(), normalization="length")
    full, _ = _psd(_signal(), normalization="full")
    np.testing.assert_allclose(full, length / SFREQ)


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__complex_recombines_to_power(normalization):
    x = _signal()
    power, _ = _psd(x, normalization=normalization, output="power")
    coef, freqs, w = _psd(x, normalization=normalization, output="complex")
    assert coef.shape == (2, w.shape[1], freqs.size)
    combined = 2 * np.sum(np.abs(w * coef) ** 2, axis=-2) / np.sum(w**2, axis=-2)
    np.testing.assert_allclose(combined, power)


def test_psd_array_multitaper__full_integrates_to_variance():
    x = np.random.default_rng(1).normal(size=4000)
    psd, freqs = _psd(x, normalization="full")
    assert psd.sum() * (freqs[1] - freqs[0]) == pytest.approx(x.var(), rel=0.05)


# ---------------------------------------------------------------- cholesky_update
def _chol_case(dim):
    a = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])[:dim, :dim]
    x = np.array([0.5, -0.4, 0.3])[:dim]
    return np.linalg.cholesky(a), x, a


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("coef", [-0.5, 0.0, 0.3, 1.0, 4.0])
def test_cholesky_update__matches_direct_factorisation(dim, coef):
    chol, x, a = _chol_case(dim)
    got = cholesky_update(jnp.array(chol), jnp.array(x), coef)
    expected = np.linalg.cholesky(a + coef * np.outer(x, x))
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5, atol=1e-6)


def test_cholesky_update__batched_x_broadcasts():
    chol, x, a = _chol_case(3)
    xs = np.stack([x, 2 * x])
    got = cholesky_update(jnp.array(chol), jnp.array(xs), 0.7)
    expected = [np.linalg.cholesky(a + 0.7 * np.outer(v, v)) for v in xs]
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------- owa_cvrg_scenarios
def _cvar(values, probs, alpha):
    """Mean loss over the lowest `alpha` probability mass."""
    order = np.argsort(values)
    left, total = alpha, 0.0
    for v, p in zip(values[order], probs[order]):
        take = min(p, left)
        total += take * v
        left -= take
    return -total / alpha


RETURNS = np.array([0.04, -0.07, 0.01, 0.09, -0.02, 0.03])
EQUAL = np.full(6, 1 / 6)
UNEQUAL = np.array([0.05, 0.10, 0.20, 0.30, 0.25, 0.10])


@pytest.mark.parametrize("probs", [EQUAL, UNEQUAL], ids=["equal", "unequal"])
@pytest.mark.parametrize("alpha,beta", [(0.2, None), (0.3, 0.15)])
def test_owa_cvrg_scenarios__gives_cvar_range(probs, alpha, beta):
    w = rp.owa_cvrg_scenarios(RETURNS, probs, alpha=alpha, beta=beta)
    # weights apply to the sorted returns; scenario probabilities travel with them
    got = (w.ravel() * np.sort(RETURNS)).sum()
    expected = _cvar(RETURNS, probs, alpha) + _cvar(-RETURNS, probs, beta or alpha)
    assert got == pytest.approx(expected)


@pytest.mark.parametrize("probs", [EQUAL, UNEQUAL], ids=["equal", "unequal"])
def test_owa_cvrg_scenarios__weights_shape_and_zero_sum(probs):
    w = rp.owa_cvrg_scenarios(RETURNS, probs, alpha=0.2)
    assert w.shape == (6, 1)
    assert w.sum() == pytest.approx(0.0, abs=1e-12)


def test_owa_cvrg_scenarios__rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        rp.owa_cvrg_scenarios(np.array([0.1, np.nan]), np.array([0.5, 0.5]))


# ------------------------------------------------ degree_days_below_approximation
def _temp(values, units):
    offset = 273.15 if units == "K" else 0.0
    return xr.DataArray(
        np.asarray(values, float) + offset,
        dims="time",
        coords={"time": pd.date_range("2001-01-01", periods=len(values))},
        attrs={"units": units, "units_metadata": "temperature: on_scale"},
    )


# one day per branch of the documented piecewise rule, threshold 10 degC
TX, TN, TG = [8, 12, 16, 20], [2, 4, 6, 12], [5, 8, 11, 16]
EXPECTED = (10 - 5) + ((10 - 4) / 2 - (12 - 10) / 4) + (10 - 6) / 4 + 0


@pytest.mark.parametrize(
    "ux,un,ug,thresh",
    [
        ("degC", "degC", "degC", "10 degC"),
        ("K", "K", "K", "283.15 K"),
        ("degC", "degC", "degC", "283.15 K"),
        ("K", "K", "K", "10 degC"),
        ("K", "degC", "K", "10 degC"),
        ("degC", "K", "K", "10 degC"),
        ("K", "K", "degC", "10 degC"),
    ],
)
def test_degree_days_below_approximation__units(ux, un, ug, thresh):
    got = degree_days_below_approximation(
        _temp(TX, ux), _temp(TN, un), _temp(TG, ug), thresh=thresh, freq="YS"
    )
    np.testing.assert_allclose(got.values, [EXPECTED])


def test_degree_days_below_approximation__warm_period_is_zero():
    got = degree_days_below_approximation(
        _temp([30, 31, 32], "degC"), _temp([20, 21, 22], "degC"), _temp([25, 26, 27], "degC"),
        thresh="10 degC", freq="YS",
    )
    np.testing.assert_allclose(got.values, [0.0])
