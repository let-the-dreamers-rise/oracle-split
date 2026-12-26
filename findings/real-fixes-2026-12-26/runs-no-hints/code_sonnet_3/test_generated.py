"""Unit tests for 13 library functions.

Expected values come from the published definitions, brute force, or an
independent routine, not from the output of the function under test. A failing
test therefore marks a disagreement between the library and that reference.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
# Keep caches out of the virtual environment.
sys.dont_write_bytecode = True
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(_HERE, ".numba_cache"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_HERE, ".mpl"))

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import stats
from scipy.special import beta, digamma

import scoringrules as sr
import scikit_posthocs as sp
from chemicals.utils import mixing_power
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from riskfolio import owa_cvrg_scenarios
from xclim.compute import degree_days_below_approximation


# ---------------------------------------------------------------- WIS
def _wis_ref(y, m, lo, up, alpha):
    """Bracher et al. (2021), eq. 1."""
    lo, up, alpha = map(np.asarray, (lo, up, alpha))
    interval = (up - lo) + 2 / alpha * np.maximum(lo - y, 0) + 2 / alpha * np.maximum(y - up, 0)
    return (0.5 * abs(y - m) + np.sum(alpha / 2 * interval)) / (len(alpha) + 0.5)


@pytest.mark.parametrize("y", [-3.0, 0.5, 1.0, 7.0])
def test_weighted_interval_score__matches_bracher_definition(y):
    lo, up, a = np.array([-1.0, 0.0]), np.array([3.0, 2.0]), np.array([0.1, 0.5])
    got = sr.weighted_interval_score(y, 1.0, lo, up, a)
    assert float(got) == pytest.approx(_wis_ref(y, 1.0, lo, up, a))


def test_weighted_interval_score__perfect_point_forecast_scores_zero():
    got = sr.weighted_interval_score(5.0, 5.0, np.array([5.0]), np.array([5.0]), np.array([0.2]))
    assert float(got) == pytest.approx(0.0)


def test_weighted_interval_score__invariant_to_shifting_all_inputs():
    lo, up, a = np.array([-1.0]), np.array([2.0]), np.array([0.2])
    base = sr.weighted_interval_score(0.3, 0.5, lo, up, a)
    moved = sr.weighted_interval_score(100.3, 100.5, lo + 100, up + 100, a)
    assert float(moved) == pytest.approx(float(base))


def test_weighted_interval_score__zero_median_weight_leaves_interval_term():
    got = sr.weighted_interval_score(4.0, 1.0, np.array([0.0]), np.array([2.0]),
                                     np.array([0.5]), w_median=0.0, w_alpha=np.array([1.0]))
    assert float(got) == pytest.approx((2 + 4 * 2) / 1.5)


# ---------------------------------------------------------------- error-spread
def test_error_spread_score__symmetric_ensemble_has_no_skew_term():
    fct = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    got = sr.error_spread_score(1.0, fct)
    assert float(got) == pytest.approx((np.var(fct, ddof=1) - 1.0) ** 2)


def test_error_spread_score__mirroring_obs_and_ensemble_is_invariant():
    fct = np.array([0.0, 0.1, 0.4, 1.0, 5.0])
    assert float(sr.error_spread_score(2.0, fct)) == pytest.approx(
        float(sr.error_spread_score(-2.0, -fct)))


def test_error_spread_score__scales_with_fourth_power_of_units():
    fct = np.array([0.0, 0.1, 0.4, 1.0, 5.0])
    assert float(sr.error_spread_score(6.0, 3 * fct)) == pytest.approx(
        81 * float(sr.error_spread_score(2.0, fct)))


def test_error_spread_score__m_axis_selects_ensemble_dimension():
    fct = np.random.default_rng(0).normal(size=(3, 6))
    obs = np.array([0.1, -0.2, 0.3])
    np.testing.assert_allclose(sr.error_spread_score(obs, fct.T, m_axis=0),
                               sr.error_spread_score(obs, fct))


# ---------------------------------------------------------------- hypergeometric CRPS
def _hyper_crps(y, m, n, k):
    """CRPS = integral of (F(t) - 1{t >= y})^2 over t, for integer y."""
    t = np.arange(min(0, y), max(k, y) + 1)
    F = stats.hypergeom(m + n, m, k).cdf(t)
    return np.sum((F - (t >= y)) ** 2)


@pytest.mark.parametrize("y,m,n,k", [(5, 7, 13, 12), (0, 4, 10, 3), (2, 5, 5, 5)])
def test_crps_hypergeometric__matches_brute_force_when_successes_not_above_failures(y, m, n, k):
    assert float(sr.crps_hypergeometric(y, m, n, k)) == pytest.approx(_hyper_crps(y, m, n, k))


@pytest.mark.parametrize("y,m,n,k", [(5, 13, 7, 12), (3, 10, 2, 6), (4, 8, 0, 4)])
def test_crps_hypergeometric__matches_brute_force_when_successes_exceed_failures(y, m, n, k):
    assert float(sr.crps_hypergeometric(y, m, n, k)) == pytest.approx(
        _hyper_crps(y, m, n, k), abs=1e-8)


def test_crps_hypergeometric__degenerate_distribution_gives_absolute_error():
    # no draws: the outcome is always 0
    assert float(sr.crps_hypergeometric(3, 4, 6, 0)) == pytest.approx(3.0)


def test_crps_hypergeometric__array_parameters_match_scalar_calls():
    y, m, n, k = np.array([1, 2]), np.array([3, 4]), np.array([6, 8]), np.array([4, 5])
    expected = [_hyper_crps(*row) for row in zip(y, m, n, k)]
    np.testing.assert_allclose(sr.crps_hypergeometric(y, m, n, k), expected)


# ---------------------------------------------------------------- Chao1 CI
def _counts(f1, f2, others=(5, 7, 9)):
    return np.array([1] * f1 + [2] * f2 + list(others))


def _log_ci(est, obs, var, z=1.96):
    """EstimateS eq. 13."""
    t = est - obs
    c = np.exp(z * np.sqrt(np.log1p(var / t**2)))
    return obs + t / c, obs + t * c


def test_chao1_ci__bias_corrected_uses_estimates_eq_2_and_6():
    f1, f2 = 6, 3
    x = _counts(f1, f2)
    est = len(x) + f1 * (f1 - 1) / (2 * (f2 + 1))
    var = (f1 * (f1 - 1) / (2 * (f2 + 1)) + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
           + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4))
    assert chao1_ci(x) == pytest.approx(_log_ci(est, len(x), var))


def test_chao1_ci__uncorrected_uses_estimates_eq_5():
    f1, f2 = 6, 3
    x = _counts(f1, f2)
    r = f1 / f2
    est = len(x) + f1**2 / (2 * f2)
    var = f2 * (r**2 / 2 + r**3 + r**4 / 4)
    assert chao1_ci(x, bias_corrected=False) == pytest.approx(_log_ci(est, len(x), var))


def test_chao1_ci__no_singletons_uses_estimates_eq_14():
    x = np.array([2, 2, 3])
    s, n = 3, 7
    p = np.exp(-n / s)
    half = 1.96 * np.sqrt(s * p / (1 - p))
    assert chao1_ci(x) == pytest.approx((max(s, s / (1 - p) - half), s / (1 - p) + half))


def test_chao1_ci__larger_zscore_gives_wider_interval():
    x = _counts(5, 2)
    lo1, hi1 = chao1_ci(x, zscore=1.0)
    lo2, hi2 = chao1_ci(x, zscore=2.5)
    assert len(x) <= lo2 < lo1 < hi1 < hi2


# ---------------------------------------------------------------- mixing_power
_EXPONENTS = [-4, -3, -2, -5/3, -1.5, -4/3, -1, -0.875, -5/6, -0.75, -2/3, -0.625, -0.5,
              -0.375, -1/3, -0.25, -1/6, -0.125, 0.125, 1/6, 0.25, 1/3, 0.375, 0.5,
              0.625, 2/3, 0.75, 5/6, 0.875, 1, 4/3, 1.5, 5/3, 2, 3, 4, 0.37, 2.5]


@pytest.mark.parametrize("r", _EXPONENTS)
def test_mixing_power__matches_general_power_mean(r):
    z, p = [0.2, 0.3, 0.5], [2.0, 5.0, 11.0]
    expected = sum(zi * pi**r for zi, pi in zip(z, p)) ** (1 / r)
    assert mixing_power(z, p, r) == pytest.approx(expected, rel=1e-10)


def test_mixing_power__pure_component_returns_its_property():
    assert mixing_power([1.0], [3.7], 1.5) == pytest.approx(3.7)


def test_mixing_power__documented_example():
    assert mixing_power([0.258, 0.742], [0.1692, 0.1528], -2) == pytest.approx(0.15657104706719646)


# ---------------------------------------------------------------- OSRT
def _groups(*samples, names=None):
    names = names or [f"g{i}" for i in range(len(samples))]
    return pd.DataFrame({"v": np.concatenate(samples),
                         "g": np.repeat(names, [len(s) for s in samples])})


def test_osrt__two_increasing_groups_statistic_and_df():
    a, b = np.array([1.0, 2.0, 4.0, 5.0]), np.array([4.0, 6.0, 7.0, 9.0, 10.0])
    p, q, df = sp.test_osrt(_groups(a, b), val_col="v", group_col="g")
    t = stats.ttest_ind(b, a).statistic
    assert df == 7
    assert q == pytest.approx(np.sqrt(2) * t)
    assert p == pytest.approx(stats.studentized_range.sf(q, 2, df))


def test_osrt__trend_against_ordered_alternative_is_not_significant():
    base = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    p, _, _ = sp.test_osrt(_groups(base + 10, base + 5, base), val_col="v", group_col="g")
    assert p > 0.5


def test_osrt__identical_groups_give_zero_statistic():
    a = np.array([1.0, 2.0, 3.0])
    p, q, df = sp.test_osrt(_groups(a, a, a), val_col="v", group_col="g")
    assert (q, df) == (0.0, 6)
    assert p == pytest.approx(1.0)


def test_osrt__missing_values_are_dropped():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 7.0])
    clean = sp.test_osrt(_groups(a, b), val_col="v", group_col="g")
    dirty = sp.test_osrt(_groups(np.append(a, np.nan), b), val_col="v", group_col="g")
    assert dirty == pytest.approx(clean)


# ---------------------------------------------------------------- invwishart entropy
@pytest.mark.parametrize("df,scale", [(3, 1.0), (7.5, 4.0)])
def test_invwishart_entropy__one_dimension_equals_inverse_gamma(df, scale):
    assert stats.invwishart.entropy(df, scale) == pytest.approx(
        stats.invgamma(df / 2, scale=scale / 2).entropy())


@pytest.mark.parametrize("p", [2, 3])
def test_invwishart_entropy__equals_wishart_entropy_after_inversion(p):
    # X = W^-1 has Jacobian |W|^-(p+1), so H(X) = H(W) - (p+1) E log|W|
    df = p + 4
    A = np.arange(1.0, p * p + 1).reshape(p, p) / p
    scale = A @ A.T + np.eye(p)
    W_scale = np.linalg.inv(scale)
    elogdet = (digamma((df - np.arange(p)) / 2).sum() + p * np.log(2)
               + np.linalg.slogdet(W_scale)[1])
    expected = stats.wishart.entropy(df, W_scale) - (p + 1) * elogdet
    assert stats.invwishart.entropy(df, scale) == pytest.approx(expected)


def test_invwishart_entropy__frozen_matches_unfrozen():
    S = np.array([[2.0, 0.3], [0.3, 1.0]])
    assert stats.invwishart(5, S).entropy() == pytest.approx(stats.invwishart.entropy(5, S))


# ---------------------------------------------------------------- Yule-Simon CDF
@pytest.mark.parametrize("alpha", [0.5, 1.0, 3.5])
def test_yulesimon_cdf__equals_cumulative_pmf(alpha):
    k = np.arange(1, 30)
    pmf = alpha * beta(k, alpha + 1)
    np.testing.assert_allclose(stats.yulesimon.cdf(k, alpha), np.cumsum(pmf))


def test_yulesimon_cdf__is_a_step_function_between_integers():
    np.testing.assert_allclose(stats.yulesimon.cdf([1.5, 2.9], 2.0),
                               stats.yulesimon.cdf([1, 2], 2.0))


def test_yulesimon_cdf__is_zero_below_support_and_one_at_infinity():
    np.testing.assert_array_equal(stats.yulesimon.cdf([-1, 0, 0.99, np.inf], 2.0), [0, 0, 0, 1])


def test_yulesimon_cdf__nonpositive_alpha_is_nan():
    assert np.isnan(stats.yulesimon.cdf(2, 0.0))


# ---------------------------------------------------------------- MSLE
_YT = np.array([1.0, 2.0, 3.0, 10.0])
_YP = np.array([1.5, 2.0, 5.0, 7.0])
_SLE = (np.log1p(_YT) - np.log1p(_YP)) ** 2


def test_mean_squared_log_error__matches_definition():
    assert float(MeanSquaredLogError()(_YT, _YP)) == pytest.approx(_SLE.mean())


def test_mean_squared_log_error__square_root_gives_rmsle():
    got = MeanSquaredLogError(square_root=True)(_YT, _YP)
    assert float(got) == pytest.approx(np.sqrt(_SLE.mean()))


def test_mean_squared_log_error__by_index_returns_each_squared_error():
    got = MeanSquaredLogError().evaluate_by_index(pd.Series(_YT), pd.Series(_YP))
    np.testing.assert_allclose(np.ravel(got), _SLE)


def test_mean_squared_log_error__raw_values_reports_each_column():
    yt = pd.DataFrame({"a": _YT, "b": _YT})
    yp = pd.DataFrame({"a": _YP, "b": _YT})
    got = MeanSquaredLogError(multioutput="raw_values")(yt, yp)
    np.testing.assert_allclose(np.ravel(got), [_SLE.mean(), 0.0])


# ---------------------------------------------------------------- multitaper PSD
_SF = 200.0


def test_psd_array_multitaper__sine_peak_is_at_its_frequency():
    t = np.arange(400) / _SF
    psd, f = psd_array_multitaper(np.sin(2 * np.pi * 30 * t), _SF, bandwidth=2, verbose=False)
    assert f[np.argmax(psd)] == pytest.approx(30, abs=1)


def test_psd_array_multitaper__full_normalization_integrates_to_variance():
    x = np.random.default_rng(1).normal(scale=3, size=4000)
    psd, f = psd_array_multitaper(x, _SF, normalization="full", verbose=False)
    assert np.sum(psd) * (f[1] - f[0]) == pytest.approx(x.var(), rel=0.05)


def test_psd_array_multitaper__frequency_limits_and_shape():
    x = np.random.default_rng(2).normal(size=(2, 3, 200))
    psd, f = psd_array_multitaper(x, _SF, fmin=10, fmax=20, verbose=False)
    np.testing.assert_allclose(f, np.arange(10, 21))
    assert psd.shape == (2, 3, 11)


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__complex_output_reconstructs_power(normalization):
    x = np.random.default_rng(3).normal(size=(2, 256))
    kw = dict(sfreq=_SF, normalization=normalization, verbose=False)
    power, _ = psd_array_multitaper(x, **kw)
    coef, _, w = psd_array_multitaper(x, output="complex", **kw)
    rebuilt = 2 * np.sum(np.abs(w * coef) ** 2, axis=-2) / np.sum(w**2, axis=-2)
    np.testing.assert_allclose(rebuilt, power)


# ---------------------------------------------------------------- cholesky_update
def _spd(p, seed):
    A = np.random.default_rng(seed).normal(size=(p, p))
    return A @ A.T + p * np.eye(p)


@pytest.mark.parametrize("coef", [1.0, 0.3, -0.2])
def test_cholesky_update__matches_direct_factorisation(coef):
    S, x = _spd(4, 0), np.array([0.5, -1.0, 0.2, 0.8])
    got = cholesky_update(np.linalg.cholesky(S), x, coef)
    np.testing.assert_allclose(got, np.linalg.cholesky(S + coef * np.outer(x, x)), rtol=1e-4, atol=1e-5)


def test_cholesky_update__broadcasts_batch_of_vectors():
    S = _spd(3, 1)
    x = np.random.default_rng(2).normal(size=(5, 3))
    got = cholesky_update(np.linalg.cholesky(S), x)
    expected = np.linalg.cholesky(S + x[:, :, None] * x[:, None, :])
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5)


def test_cholesky_update__zero_coef_leaves_factor_unchanged():
    L = np.linalg.cholesky(_spd(3, 3))
    np.testing.assert_allclose(cholesky_update(L, np.ones(3), 0.0), L, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- OWA CVaR range
def _cvar(losses, probs, alpha):
    """Rockafellar-Uryasev: min_t t + E[(L - t)+] / alpha, attained at an atom."""
    return min(t + np.dot(probs, np.maximum(losses - t, 0)) / alpha for t in losses)


def _range_via_owa(x, probs, **kw):
    w = owa_cvrg_scenarios(x, probs, **kw)
    return float(w.ravel() @ np.sort(x))


@pytest.mark.parametrize("alpha,beta_", [(0.05, None), (0.1, 0.3)])
def test_owa_cvrg_scenarios__equal_probabilities_give_cvar_of_losses_plus_gains(alpha, beta_):
    x = np.random.default_rng(4).normal(size=40)
    p = np.full(40, 1 / 40)
    expected = _cvar(-x, p, alpha) + _cvar(x, p, beta_ or alpha)
    assert _range_via_owa(x, None, alpha=alpha, beta=beta_) == pytest.approx(expected)


def test_owa_cvrg_scenarios__unequal_probabilities_give_cvar_of_losses_plus_gains():
    x = np.array([-3.0, -1.0, 0.0, 2.0, 6.0])
    p = np.array([0.05, 0.15, 0.2, 0.2, 0.4])
    expected = _cvar(-x, p, 0.25) + _cvar(x, p, 0.25)
    assert _range_via_owa(x, p, alpha=0.25) == pytest.approx(expected)


def test_owa_cvrg_scenarios__symmetric_levels_give_weights_summing_to_zero():
    w = owa_cvrg_scenarios(np.arange(20.0), None, alpha=0.1)
    assert w.shape == (20, 1)
    assert w.sum() == pytest.approx(0)


def test_owa_cvrg_scenarios__rejects_matrix_of_returns():
    with pytest.raises(ValueError):
        owa_cvrg_scenarios(np.ones((3, 2)), None)


# ---------------------------------------------------------------- degree days below
def _da(values, units="degC"):
    time = pd.date_range("2001-01-01", periods=len(values), freq="D")
    return xr.DataArray(np.asarray(values, float), coords={"time": time}, dims="time",
                        attrs={"units": units, "cell_methods": "time: mean",
                               "standard_name": "air_temperature"})


def _dd(tx, tn, tm, thresh="10 degC"):
    return degree_days_below_approximation(tx, tn, tm, thresh=thresh, freq="YS")


@pytest.mark.parametrize("tx,tn,tm,expected", [
    (8, 2, 5, 5.0),                      # thresh above tasmax
    (12, 4, 8, 6 / 2 - 2 / 4),           # between tas and tasmax
    (18, 6, 12, 4 / 4),                  # between tasmin and tas
    (20, 11, 15, 0.0),                   # thresh below tasmin
])
def test_degree_days_below_approximation__each_branch(tx, tn, tm, expected):
    # xclim needs at least 3 dates to infer the daily frequency
    got = _dd(_da([tx] * 3), _da([tn] * 3), _da([tm] * 3))
    assert got.values.item() == pytest.approx(3 * expected)


def test_degree_days_below_approximation__sums_days_in_period():
    got = _dd(_da([8, 12, 20]), _da([2, 4, 11]), _da([5, 8, 15]))
    assert got.values.item() == pytest.approx(5 + 2.5)


@pytest.mark.parametrize("odd", ["tasmax", "tasmin", "tas"])
def test_degree_days_below_approximation__independent_of_input_units(odd):
    data = {"tasmax": [12.0] * 3, "tasmin": [4.0] * 3, "tas": [8.0] * 3}
    args = {k: _da(np.add(v, 273.15), "K") if k == odd else _da(v) for k, v in data.items()}
    got = _dd(args["tasmax"], args["tasmin"], args["tas"])
    assert got.values.item() == pytest.approx(3 * 2.5)
