"""Unit tests for 13 third-party functions.

Expected values come from the documented definition or an independent
computation, not from the function's own output.
"""

import numpy as np
import pandas as pd
import pytest
import riskfolio
import scikit_posthocs as sp
import scoringrules as sr
import xarray as xr
import xclim.compute as xcc
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from scipy import stats
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError


# ---------------------------------------------------------------- WIS
def _wis_ref(y, m, lo, hi, al):
    """Bracher et al. (2021) with w0 = 1/2 and w_k = alpha_k / 2."""
    lo, hi, al = map(np.asarray, (lo, hi, al))
    score = (hi - lo) + 2 / al * np.maximum(lo - y, 0) + 2 / al * np.maximum(y - hi, 0)
    return (0.5 * abs(y - m) + np.sum(al / 2 * score)) / (len(al) + 0.5)


@pytest.mark.parametrize("y", [-3.0, 0.5, 7.0])
def test_weighted_interval_score__matches_definition(y):
    lo, hi, al = np.array([-2.0, -1.0]), np.array([3.0, 2.0]), np.array([0.1, 0.5])
    got = sr.weighted_interval_score(y, 0.4, lo, hi, al)
    assert float(got) == pytest.approx(_wis_ref(y, 0.4, lo, hi, al))


def test_weighted_interval_score__shift_invariant():
    lo, hi, al = np.array([9.0]), np.array([11.0]), np.array([0.5])
    a = sr.weighted_interval_score(12.0, 10.0, lo, hi, al)
    b = sr.weighted_interval_score(112.0, 110.0, lo + 100, hi + 100, al)
    assert float(a) == pytest.approx(float(b))


def test_weighted_interval_score__zero_weights_on_median_leaves_intervals():
    got = sr.weighted_interval_score(
        5.0, 0.0, np.array([1.0]), np.array([3.0]), np.array([0.5]),
        w_median=0.0, w_alpha=np.array([1.0]),
    )
    assert float(got) == pytest.approx((2 + 4 * 2) / 1.5)


# ---------------------------------------------------------------- error-spread
def test_error_spread_score__symmetric_ensemble():
    # mean 2, sample variance 1, no skew, error (mean - obs) = -3
    got = sr.error_spread_score(5.0, np.array([1.0, 2.0, 3.0]))
    assert float(got) == pytest.approx((1 - 9) ** 2)


def test_error_spread_score__scales_with_fourth_power_and_ignores_shift():
    fct, y = np.array([0.0, 1.0, 5.0, 9.0]), 2.0
    base = float(sr.error_spread_score(y, fct))
    assert float(sr.error_spread_score(3 * y + 7, 3 * fct + 7)) == pytest.approx(81 * base)


def test_error_spread_score__mirroring_gives_same_score():
    fct = np.array([0.0, 1.0, 5.0, 9.0])
    assert float(sr.error_spread_score(-2.0, -fct)) == pytest.approx(
        float(sr.error_spread_score(2.0, fct))
    )


def test_error_spread_score__m_axis_and_batch():
    fct = np.array([[0.0, 1.0, 5.0], [2.0, 4.0, 9.0]])
    obs = np.array([1.0, 3.0])
    got = sr.error_spread_score(obs, fct.T, m_axis=0)
    one_by_one = [float(sr.error_spread_score(o, f)) for o, f in zip(obs, fct)]
    np.testing.assert_allclose(got, one_by_one)


# ---------------------------------------------------------------- CRPS hypergeometric
def _crps_hg_ref(y, m, n, k):
    x = np.arange(0, k + 1)
    cdf = np.cumsum(stats.hypergeom(m + n, m, k).pmf(x))
    return np.sum((cdf - (x >= y)) ** 2)


@pytest.mark.parametrize(
    "y,m,n,k",
    [(5, 7, 13, 12), (0, 4, 4, 3), (2, 7, 3, 5), (5, 10, 2, 8)],
    ids=["m<n", "m=n", "m>n", "m>>n"],
)
def test_crps_hypergeometric__matches_cdf_sum(y, m, n, k):
    assert float(sr.crps_hypergeometric(y, m, n, k)) == pytest.approx(_crps_hg_ref(y, m, n, k))


def test_crps_hypergeometric__point_mass_scores_zero_at_its_value():
    # no draws: the count is always 0
    assert float(sr.crps_hypergeometric(0, 3, 5, 0)) == pytest.approx(0.0, abs=1e-12)


def test_crps_hypergeometric__array_obs_matches_scalars():
    obs = np.array([0, 2, 4])
    got = sr.crps_hypergeometric(obs, 4, 6, 5)
    np.testing.assert_allclose(got, [_crps_hg_ref(y, 4, 6, 5) for y in obs])


# ---------------------------------------------------------------- chao1_ci
def _log_ci(obs, est, var, z=1.96):
    t = est - obs
    c = np.exp(z * np.sqrt(np.log1p(var / t**2)))
    return obs + t / c, obs + t * c


def test_chao1_ci__bias_corrected_with_singletons_and_doubletons():
    counts = [1, 1, 1, 2, 2, 5]  # S=6, F1=3, F2=2
    f1, f2 = 3, 2
    est = 6 + f1 * (f1 - 1) / (2 * (f2 + 1))
    var = (f1 * (f1 - 1) / (2 * (f2 + 1))
           + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
           + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4))
    assert chao1_ci(counts) == pytest.approx(_log_ci(6, est, var))


def test_chao1_ci__uncorrected_formula():
    counts = [1, 1, 1, 2, 2, 5]
    r = 3 / 2
    var = 2 * (0.5 * r**2 + r**3 + 0.25 * r**4)  # Chao 1987
    var_estimates = 2 * (0.5 * r**2 + r**3 + 0.24 * r**4)
    got = chao1_ci(counts, bias_corrected=False)
    # accept either published coefficient for the fourth-power term
    assert any(
        got == pytest.approx(_log_ci(6, 6 + 9 / 4, v)) for v in (var, var_estimates)
    )


def test_chao1_ci__no_singletons():
    counts = [3, 4, 5]
    s, n = 3, 12
    p = np.exp(-n / s)
    half = 1.96 * np.sqrt(s * p / (1 - p))
    mid = s / (1 - p)
    assert chao1_ci(counts) == pytest.approx((max(s, mid - half), mid + half))


def test_chao1_ci__wider_for_larger_zscore():
    counts = [1, 1, 1, 2, 2, 5]
    lo95, hi95 = chao1_ci(counts)
    lo99, hi99 = chao1_ci(counts, zscore=2.576)
    assert lo99 < lo95 < hi95 < hi99


# ---------------------------------------------------------------- mixing_power
@pytest.mark.parametrize(
    "r",
    [-4, -3, -2, -5 / 3, -1.5, -4 / 3, -1, -0.875, -5 / 6, -0.75, -2 / 3, -0.625,
     -0.5, -0.375, -1 / 3, -0.25, -1 / 6, -0.125, 0.125, 1 / 6, 0.25, 1 / 3, 0.375,
     0.5, 0.625, 2 / 3, 0.75, 5 / 6, 0.875, 1, 4 / 3, 1.5, 5 / 3, 2, 3, 4, 2.7],
)
def test_mixing_power__matches_power_mean(r):
    z, p = [0.3, 0.7], [2.0, 5.0]
    expected = (z[0] * p[0] ** r + z[1] * p[1] ** r) ** (1 / r)
    assert mixing_power(z, p, r) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("r", [-2, 0.5, 1.5, 3])
def test_mixing_power__pure_component_is_unchanged(r):
    assert mixing_power([1.0], [7.3], r) == pytest.approx(7.3)


def test_mixing_power__documented_example():
    got = mixing_power([0.258, 0.742], [0.1692, 0.1528], -2)
    assert got == pytest.approx(0.15657104706719646)


# ---------------------------------------------------------------- OSRT
RISING = [[1.0, 2.0, 1.5, 1.2], [5.0, 6.0, 5.5, 6.2], [10.0, 11.0, 12.0, 10.5]]


def test_osrt__statistic_and_df():
    groups = [np.array(g) for g in RISING]
    df = 12 - 3
    s = np.sqrt(sum(((g - g.mean()) ** 2).sum() for g in groups) / df)
    q = (groups[2].mean() - groups[0].mean()) / (s / np.sqrt(2) * np.sqrt(1 / 4 + 1 / 4))
    pval, stat, got_df = sp.test_osrt(RISING)
    assert (stat, got_df) == (pytest.approx(q), df)
    assert 0 <= pval < 0.001


def test_osrt__dataframe_matches_list():
    df = pd.DataFrame(
        {"v": np.ravel(RISING), "g": np.repeat(["low", "mid", "high"], 4)}
    )
    # groups keep their order of appearance: low, mid, high
    assert sp.test_osrt(df, val_col="v", group_col="g") == pytest.approx(sp.test_osrt(RISING))


def test_osrt__decreasing_trend_is_not_significant():
    # the alternative is mu_1 <= mu_2 <= mu_3, so a clear fall is no evidence for it
    pval, _, _ = sp.test_osrt(RISING[::-1])
    assert pval > 0.05


# ---------------------------------------------------------------- invwishart entropy
def test_invwishart_entropy__one_dimension_matches_invgamma():
    got = stats.invwishart.entropy(df=5, scale=3.0)
    assert got == pytest.approx(stats.invgamma(a=2.5, scale=1.5).entropy())


@pytest.mark.parametrize("dim", [2, 3])
def test_invwishart_entropy__matches_monte_carlo(dim):
    scale = np.eye(dim) + 0.2
    dist = stats.invwishart(df=dim + 6, scale=scale)
    sample = dist.rvs(100_000, random_state=np.random.default_rng(0))
    mc = -dist.logpdf(np.moveaxis(sample, 0, -1)).mean()
    assert dist.entropy() == pytest.approx(mc, abs=0.05)


@pytest.mark.parametrize("dim", [1, 3])
def test_invwishart_entropy__scale_change_of_variables(dim):
    # X -> cX has dim(dim+1)/2 free entries
    df, scale = dim + 4, np.eye(dim)
    diff = stats.invwishart.entropy(df, 5 * scale) - stats.invwishart.entropy(df, scale)
    assert diff == pytest.approx(dim * (dim + 1) / 2 * np.log(5))


# ---------------------------------------------------------------- yulesimon cdf
@pytest.mark.parametrize("alpha", [0.5, 2.0, 7.0])
def test_yulesimon_cdf__is_cumulative_pmf(alpha):
    k = np.arange(1, 30)
    np.testing.assert_allclose(
        stats.yulesimon.cdf(k, alpha), np.cumsum(stats.yulesimon.pmf(k, alpha))
    )


def test_yulesimon_cdf__zero_below_support():
    np.testing.assert_array_equal(stats.yulesimon.cdf([-1, 0, 0.5], 2.0), 0.0)


def test_yulesimon_cdf__step_function_between_integers():
    np.testing.assert_allclose(
        stats.yulesimon.cdf([1.5, 2.9], 2.0), stats.yulesimon.cdf([1, 2], 2.0)
    )


# ---------------------------------------------------------------- MSLE
Y_TRUE = np.array([1.0, 2.0, 3.0])
Y_PRED = np.array([2.0, 2.0, 8.0])
MSLE = np.mean((np.log1p(Y_TRUE) - np.log1p(Y_PRED)) ** 2)


def test_mean_squared_log_error__value():
    assert MeanSquaredLogError()(Y_TRUE, Y_PRED) == pytest.approx(MSLE)


def test_mean_squared_log_error__perfect_forecast_is_zero():
    assert MeanSquaredLogError()(Y_TRUE, Y_TRUE) == 0


def test_mean_squared_log_error__square_root_gives_rmsle():
    got = MeanSquaredLogError(square_root=True)(Y_TRUE, Y_PRED)
    assert got == pytest.approx(np.sqrt(MSLE))


def test_mean_squared_log_error__by_index():
    got = MeanSquaredLogError().evaluate_by_index(pd.Series(Y_TRUE), pd.Series(Y_PRED))
    np.testing.assert_allclose(
        np.ravel(got), (np.log1p(Y_TRUE) - np.log1p(Y_PRED)) ** 2
    )


def test_mean_squared_log_error__raw_values_per_column():
    t = pd.DataFrame({"a": Y_TRUE, "b": Y_TRUE})
    p = pd.DataFrame({"a": Y_PRED, "b": Y_TRUE})
    got = MeanSquaredLogError(multioutput="raw_values")(t, p)
    np.testing.assert_allclose(np.ravel(got), [MSLE, 0.0])


# ---------------------------------------------------------------- multitaper PSD
SFREQ = 100.0


def _sine(freq=12.0, n=1000):
    return np.sin(2 * np.pi * freq * np.arange(n) / SFREQ)


def test_psd_array_multitaper__peak_and_frequency_grid():
    psd, freqs = psd_array_multitaper(_sine(), SFREQ, verbose=False)
    np.testing.assert_allclose(freqs, np.fft.rfftfreq(1000, 1 / SFREQ))
    # default bandwidth is 8 * sfreq / n_times, i.e. +/- 0.4 Hz here
    assert abs(freqs[psd.argmax()] - 12.0) <= 0.4


def test_psd_array_multitaper__full_normalization_integrates_to_variance():
    x = np.random.default_rng(0).standard_normal(4000)
    psd, freqs = psd_array_multitaper(x, SFREQ, normalization="full", verbose=False)
    assert psd.sum() * (freqs[1] - freqs[0]) == pytest.approx(x.var(), rel=0.03)


def test_psd_array_multitaper__length_is_full_times_sfreq():
    length, _ = psd_array_multitaper(_sine(), SFREQ, verbose=False)
    full, _ = psd_array_multitaper(_sine(), SFREQ, normalization="full", verbose=False)
    np.testing.assert_allclose(length, full * SFREQ)


def test_psd_array_multitaper__band_limits_and_batch_shape():
    x = np.stack([_sine(10), _sine(20)]).reshape(2, 1, -1)
    psd, freqs = psd_array_multitaper(x, SFREQ, fmin=5, fmax=25, verbose=False)
    assert psd.shape == (2, 1, freqs.size)
    assert (freqs[0], freqs[-1]) == (5, 25)
    np.testing.assert_allclose(freqs[psd.argmax(-1)].ravel(), [10, 20], atol=0.4)


def test_psd_array_multitaper__remove_dc_and_input_untouched():
    x = _sine()
    shifted = x + 50
    before = shifted.copy()
    a, _ = psd_array_multitaper(x, SFREQ, verbose=False)
    b, _ = psd_array_multitaper(shifted, SFREQ, verbose=False)
    np.testing.assert_allclose(a, b, atol=1e-10)
    np.testing.assert_array_equal(shifted, before)


def test_psd_array_multitaper__complex_output_shapes():
    coef, freqs, weights = psd_array_multitaper(_sine(), SFREQ, output="complex", verbose=False)
    assert np.iscomplexobj(coef)
    assert coef.shape == (weights.shape[1], freqs.size)


def test_psd_array_multitaper__rejects_unknown_normalization():
    with pytest.raises(ValueError):
        psd_array_multitaper(_sine(), SFREQ, normalization="bogus", verbose=False)


# ---------------------------------------------------------------- cholesky_update
def _spd_chol(seed, n=4):
    a = np.random.default_rng(seed).standard_normal((n, n))
    return np.linalg.cholesky(a @ a.T + n * np.eye(n))


@pytest.mark.parametrize("coef", [1.0, 0.3, -0.2])
def test_cholesky_update__matches_direct_factorisation(coef):
    L = _spd_chol(0)
    x = np.array([0.5, -1.0, 0.25, 0.7])
    expected = np.linalg.cholesky(L @ L.T + coef * np.outer(x, x))
    np.testing.assert_allclose(cholesky_update(L, x, coef), expected, rtol=1e-4, atol=1e-5)


def test_cholesky_update__zero_vector_is_identity():
    L = _spd_chol(1)
    np.testing.assert_allclose(cholesky_update(L, np.zeros(4)), L, rtol=1e-5, atol=1e-6)


def test_cholesky_update__broadcasts_batch():
    L = _spd_chol(2)
    xs = np.random.default_rng(3).standard_normal((3, 4))
    got = cholesky_update(L, xs)
    assert got.shape == (3, 4, 4)
    for g, x in zip(got, xs):
        np.testing.assert_allclose(
            g, np.linalg.cholesky(L @ L.T + np.outer(x, x)), rtol=1e-4, atol=1e-5
        )


# ---------------------------------------------------------------- OWA CVaR range
def _cvar_loss(x, p, alpha):
    """Rockafellar-Uryasev CVaR of the loss -x for a discrete distribution."""
    loss = -x
    return min(t + np.sum(p * np.maximum(loss - t, 0)) / alpha for t in loss)


X = np.array([-5.0, -1.0, 0.0, 2.0, 10.0])
UNIFORM = np.full(5, 0.2)
SKEWED = np.array([0.4, 0.3, 0.1, 0.1, 0.1])


def _cvrg_value(probs, **kw):
    w = riskfolio.owa_cvrg_scenarios(X.reshape(-1, 1), probs.reshape(-1, 1), **kw)
    return float(np.sort(X) @ w.ravel())


@pytest.mark.parametrize("alpha,beta", [(0.2, None), (0.3, 0.5)])
def test_owa_cvrg_scenarios__uniform_probs_give_cvar_range(alpha, beta):
    expected = _cvar_loss(X, UNIFORM, alpha) + _cvar_loss(-X, UNIFORM, beta or alpha)
    assert _cvrg_value(UNIFORM, alpha=alpha, beta=beta) == pytest.approx(expected)


def test_owa_cvrg_scenarios__nonuniform_probs_give_cvar_range():
    expected = _cvar_loss(X, SKEWED, 0.2) + _cvar_loss(-X, SKEWED, 0.2)
    assert _cvrg_value(SKEWED, alpha=0.2) == pytest.approx(expected)


def test_owa_cvrg_scenarios__weights_shape_and_zero_sum():
    w = riskfolio.owa_cvrg_scenarios(X.reshape(-1, 1), SKEWED.reshape(-1, 1), alpha=0.25)
    assert w.shape == (5, 1)
    assert w.sum() == pytest.approx(0.0, abs=1e-12)


def test_owa_cvrg_scenarios__rejects_nan():
    with pytest.raises(ValueError):
        riskfolio.owa_cvrg_scenarios(np.array([[1.0], [np.nan]]), None)


# ---------------------------------------------------------------- degree days below
def _da(values, units="degC"):
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims="time",
        coords={"time": pd.date_range("2001-01-01", periods=len(values))},
        attrs={"units": units, "units_metadata": "temperature: on_scale"},
    )


@pytest.mark.parametrize(
    "thresh,per_day",
    [(12, 12 - 5), (8, (8 - 0) / 2 - (10 - 8) / 4), (4, (4 - 0) / 4), (-1, 0)],
    ids=["above-max", "mean-to-max", "min-to-mean", "below-min"],
)
def test_degree_days_below_approximation__each_branch(thresh, per_day):
    got = xcc.degree_days_below_approximation(
        _da([10] * 3), _da([0] * 3), _da([5] * 3), f"{thresh} degC", "YS"
    )
    np.testing.assert_allclose(got, [3 * per_day])


def test_degree_days_below_approximation__all_kelvin_matches_celsius():
    k = 273.15
    got = xcc.degree_days_below_approximation(
        _da([10 + k] * 3, "K"), _da([k] * 3, "K"), _da([5 + k] * 3, "K"), "8 degC", "YS"
    )
    np.testing.assert_allclose(got, [10.5])


def test_degree_days_below_approximation__mixed_input_units():
    got = xcc.degree_days_below_approximation(
        _da([10] * 3), _da([0] * 3), _da([278.15] * 3, "K"), "8 degC", "YS"
    )
    np.testing.assert_allclose(got, [10.5])
