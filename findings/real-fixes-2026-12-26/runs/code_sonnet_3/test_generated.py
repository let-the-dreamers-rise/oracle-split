"""Unit tests for 13 third-party functions.

Expected values come from the published definition or the function's own
documentation, computed independently of the implementation under test.
A failing test therefore means the library disagrees with that definition.
"""

import math

import numpy as np
import pandas as pd
import pytest
import scikit_posthocs
import scoringrules
import xarray as xr
from chemicals.utils import mixing_power as chem_mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from riskfolio import owa_cvrg_scenarios
from scipy import stats
from skbio.diversity.alpha import chao1_ci
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from xclim.compute import degree_days_below_approximation
from xclim.core.units import units2pint


# ---------------------------------------------------------------- weighted_interval_score


def _wis(y, median, lower, upper, alpha, w_median=0.5, w_alpha=None):
    """Bracher et al. (2021), with default weights alpha_k / 2."""
    if w_alpha is None:
        w_alpha = [a / 2 for a in alpha]
    total = w_median * abs(y - median)
    for lo, up, a, w in zip(lower, upper, alpha, w_alpha):
        score = (up - lo) + 2 / a * max(lo - y, 0) + 2 / a * max(y - up, 0)
        total += w * score
    return total / (len(alpha) + 0.5)


@pytest.mark.parametrize("y", [-4.0, 1.0, 2.5, 9.0])
def test_weighted_interval_score__matches_definition(y):
    lower, upper, alpha = [0.0, 1.0], [5.0, 3.0], [0.1, 0.5]
    got = scoringrules.weighted_interval_score(
        y, 2.0, np.array(lower), np.array(upper), np.array(alpha)
    )
    assert float(got) == pytest.approx(_wis(y, 2.0, lower, upper, alpha))


def test_weighted_interval_score__perfect_point_forecast_is_zero():
    got = scoringrules.weighted_interval_score(
        3.0, 3.0, np.array([3.0]), np.array([3.0]), np.array([0.2])
    )
    assert float(got) == pytest.approx(0.0)


def test_weighted_interval_score__custom_weights():
    got = scoringrules.weighted_interval_score(
        7.0,
        2.0,
        np.array([0.0]),
        np.array([5.0]),
        np.array([0.2]),
        w_median=1.0,
        w_alpha=np.array([0.3]),
    )
    assert float(got) == pytest.approx(_wis(7.0, 2.0, [0], [5], [0.2], 1.0, [0.3]))


def test_weighted_interval_score__zero_median_weight_leaves_interval_term():
    got = scoringrules.weighted_interval_score(
        7.0, 2.0, np.array([0.0]), np.array([5.0]), np.array([0.2]), w_median=0.0
    )
    assert float(got) == pytest.approx(0.1 * (5 + 10 * 2) / 1.5)


# ---------------------------------------------------------------- error_spread_score


def _ess(y, ens):
    """Christensen et al. (2015): (s^2 - e^2 - e s g)^2, g the sample skewness."""
    s = np.std(ens, ddof=1)
    e = np.mean(ens) - y
    g = stats.skew(ens, bias=False)
    return (s**2 - e**2 - e * s * g) ** 2


def test_error_spread_score__symmetric_ensemble():
    ens = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    got = scoringrules.error_spread_score(1.0, ens)
    assert float(got) == pytest.approx((2.5 - 1.0) ** 2)


def test_error_spread_score__skewed_ensemble():
    ens = np.array([0.0, 0.0, 1.0, 2.0, 9.0])
    got = scoringrules.error_spread_score(1.0, ens)
    assert float(got) == pytest.approx(_ess(1.0, ens))


def test_error_spread_score__zero_error_gives_variance_squared():
    ens = np.array([0.0, 0.0, 1.0, 2.0, 7.0])
    got = scoringrules.error_spread_score(2.0, ens)
    assert float(got) == pytest.approx(np.var(ens, ddof=1) ** 2)


def test_error_spread_score__ensemble_axis_argument():
    ens = np.array([[-1.0, 0.0, 1.0], [2.0, 4.0, 6.0]])
    obs = np.array([0.5, 3.0])
    by_last = scoringrules.error_spread_score(obs, ens)
    by_first = scoringrules.error_spread_score(obs, ens.T, m_axis=0)
    np.testing.assert_allclose(by_first, by_last)
    np.testing.assert_allclose(by_last, [(1 - 0.25) ** 2, (4 - 1) ** 2])


# ---------------------------------------------------------------- crps_hypergeometric


def _crps_hyper(y, m, n, k):
    """Integral of (F(t) - 1{y <= t})^2 for the number of successes drawn."""
    dist = stats.hypergeom(m + n, m, k)
    points = np.unique(np.concatenate([np.arange(0, min(m, k) + 1), [y]]))
    widths = np.diff(points)
    left = points[:-1]
    return float(np.sum((dist.cdf(np.floor(left)) - (y <= left)) ** 2 * widths))


@pytest.mark.parametrize(
    "y, m, n, k",
    [
        (5, 7, 13, 12),  # m < n
        (2, 6, 6, 4),  # m == n
        (0, 3, 10, 13),  # everything drawn
        (2.5, 5, 8, 6),  # non-integer observation
        (-2, 4, 9, 5),  # below the support
        (15, 4, 9, 5),  # above the support
    ],
)
def test_crps_hypergeometric__matches_cdf_integral(y, m, n, k):
    got = scoringrules.crps_hypergeometric(y, m, n, k)
    assert float(got) == pytest.approx(_crps_hyper(y, m, n, k), abs=1e-8)


@pytest.mark.parametrize("y, m, n, k", [(3, 10, 2, 8), (6, 13, 7, 12), (1, 5, 0, 3)])
def test_crps_hypergeometric__more_successes_than_failures(y, m, n, k):
    got = scoringrules.crps_hypergeometric(y, m, n, k)
    assert float(got) == pytest.approx(_crps_hyper(y, m, n, k), abs=1e-8)


def test_crps_hypergeometric__no_draws_is_absolute_error():
    assert float(scoringrules.crps_hypergeometric(3, 4, 6, 0)) == pytest.approx(3.0)


# ---------------------------------------------------------------- chao1_ci


def _log_ci(observed, estimate, var, z=1.96):
    t = estimate - observed
    c = math.exp(z * math.sqrt(math.log(1 + var / t**2)))
    return observed + t / c, observed + t * c


# 4 singletons, 2 doubletons, 8 observed taxa, zeros ignored
COUNTS = [1, 1, 1, 1, 2, 2, 5, 9, 0]


def test_chao1_ci__bias_corrected_singletons_and_doubletons():
    f1, f2, obs = 4, 2, 8
    estimate = obs + f1 * (f1 - 1) / (2 * (f2 + 1))
    var = (
        f1 * (f1 - 1) / (2 * (f2 + 1))
        + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
        + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4)
    )
    got = chao1_ci(COUNTS, bias_corrected=True)
    assert got == pytest.approx(_log_ci(obs, estimate, var))


def test_chao1_ci__uncorrected_singletons_and_doubletons():
    f1, f2, obs = 4, 2, 8
    r = f1 / f2
    estimate = obs + f1**2 / (2 * f2)
    # Chao (1987) / EstimateS equation 5
    var = f2 * (r**2 / 2 + r**3 + r**4 / 4)
    got = chao1_ci(COUNTS, bias_corrected=False)
    assert got == pytest.approx(_log_ci(obs, estimate, var))


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__singletons_without_doubletons(bias_corrected):
    f1, obs = 3, 5
    estimate = obs + f1 * (f1 - 1) / 2
    var = f1 * (f1 - 1) / 2 + f1 * (2 * f1 - 1) ** 2 / 4 - f1**4 / (4 * estimate)
    got = chao1_ci([1, 1, 1, 4, 6], bias_corrected=bias_corrected)
    assert got == pytest.approx(_log_ci(obs, estimate, var))


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__no_singletons(bias_corrected):
    counts = [2, 2, 3, 5]
    n, obs = 12, 4
    p = math.exp(-n / obs)
    half = 1.96 * math.sqrt(obs * p / (1 - p))
    got = chao1_ci(counts, bias_corrected=bias_corrected)
    assert got == pytest.approx((max(obs, obs / (1 - p) - half), obs / (1 - p) + half))


def test_chao1_ci__wider_with_larger_zscore():
    narrow = chao1_ci(COUNTS, zscore=1.0)
    wide = chao1_ci(COUNTS, zscore=2.58)
    assert wide[0] < narrow[0] < narrow[1] < wide[1]


# ---------------------------------------------------------------- mixing_power


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__matches_power_mean(r):
    fracs, props = [0.2, 0.3, 0.5], [2.0, 5.0, 11.0]
    expected = sum(z * p**r for z, p in zip(fracs, props)) ** (1 / r)
    assert chem_mixing_power(fracs, props, r) == pytest.approx(expected)


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__identical_components_return_the_property(r):
    assert chem_mixing_power([0.4, 0.6], [7.0, 7.0], r) == pytest.approx(7.0)


@pytest.mark.parametrize("r", [-1, 1, 1.5, 2, 3])
def test_mixing_power__pure_component(r):
    assert chem_mixing_power([0.0, 1.0], [3.0, 8.0], r) == pytest.approx(8.0)


# ---------------------------------------------------------------- osrt

INCREASING = [[1.0, 2.0, 3.0, 4.0], [6.0, 7.0, 8.0, 9.0], [11.0, 12.0, 13.0, 15.0]]


def _osrt_stat(groups):
    n = sum(map(len, groups))
    sse = sum(np.sum((np.array(g) - np.mean(g)) ** 2) for g in groups)
    s = math.sqrt(sse / (n - len(groups)))
    return max(
        (np.mean(groups[j]) - np.mean(groups[i]))
        / (s / math.sqrt(2) * math.sqrt(1 / len(groups[i]) + 1 / len(groups[j])))
        for i in range(len(groups))
        for j in range(i + 1, len(groups))
    )


def test_osrt__increasing_means_statistic_and_df():
    pval, stat, df = scikit_posthocs.test_osrt(INCREASING)
    assert stat == pytest.approx(_osrt_stat(INCREASING))
    assert df == 9
    # documented: p value from the Tukey (studentised range) distribution
    assert pval == pytest.approx(stats.studentized_range.sf(stat, 3, 9))
    assert pval < 0.001


def test_osrt__decreasing_means_are_not_significant():
    """The alternative is ordered (increasing), so a falling trend is no evidence."""
    pval, stat, _ = scikit_posthocs.test_osrt(INCREASING[::-1])
    assert stat == pytest.approx(_osrt_stat(INCREASING[::-1]))
    assert pval > 0.5


def test_osrt__dataframe_input_matches_list_input():
    df = pd.DataFrame(
        {
            "g": np.repeat(["a", "b", "c"], 4),
            "v": np.concatenate(INCREASING),
        }
    )
    got = scikit_posthocs.test_osrt(df, val_col="v", group_col="g")
    assert got == pytest.approx(scikit_posthocs.test_osrt(INCREASING))


# ---------------------------------------------------------------- invwishart_entropy

SCALES = {
    1: np.array([[2.5]]),
    2: np.array([[2.0, 0.5], [0.5, 1.0]]),
    3: np.array([[3.0, 0.4, 0.2], [0.4, 2.0, 0.3], [0.2, 0.3, 1.0]]),
}


@pytest.mark.parametrize("df", [2, 5, 20])
def test_invwishart_entropy__dim1_equals_inverse_gamma(df):
    got = stats.invwishart.entropy(df, SCALES[1])
    expected = stats.invgamma(df / 2, scale=2.5 / 2).entropy()
    assert got == pytest.approx(float(expected))


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_invwishart_entropy__matches_monte_carlo(dim):
    dist = stats.invwishart(df=dim + 6, scale=SCALES[dim])
    draws = dist.rvs(size=40000, random_state=np.random.default_rng(1))
    draws = np.moveaxis(draws, 0, -1) if dim > 1 else draws
    neg_logpdf = -dist.logpdf(draws)
    stderr = neg_logpdf.std() / math.sqrt(neg_logpdf.size)
    got = stats.invwishart.entropy(dim + 6, SCALES[dim])
    assert got == pytest.approx(neg_logpdf.mean(), abs=5 * stderr)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_invwishart_entropy__scaling_law_and_frozen(dim):
    base = stats.invwishart.entropy(dim + 3, SCALES[dim])
    scaled = stats.invwishart.entropy(dim + 3, 4 * SCALES[dim])
    assert scaled - base == pytest.approx(dim * (dim + 1) / 2 * math.log(4))
    assert stats.invwishart(dim + 3, SCALES[dim]).entropy() == pytest.approx(base)


# ---------------------------------------------------------------- yulesimon_cdf


@pytest.mark.parametrize("alpha", [0.5, 1.0, 3.5])
def test_yulesimon_cdf__integers_equal_summed_pmf(alpha):
    k = np.arange(1, 15)
    expected = np.cumsum(stats.yulesimon.pmf(k, alpha))
    np.testing.assert_allclose(stats.yulesimon.cdf(k, alpha), expected)


@pytest.mark.parametrize("x", [1.5, 2.25, 7.9])
def test_yulesimon_cdf__non_integer_is_step_function(x):
    got = stats.yulesimon.cdf(x, 2.0)
    assert got == pytest.approx(stats.yulesimon.cdf(math.floor(x), 2.0))


def test_yulesimon_cdf__below_support_is_zero():
    np.testing.assert_array_equal(stats.yulesimon.cdf([-3, 0, 0.5], 2.0), 0.0)


def test_yulesimon_cdf__known_values_and_limit():
    # alpha = 1: P(X <= k) = k / (k + 1)
    assert stats.yulesimon.cdf(4, 1.0) == pytest.approx(0.8)
    assert stats.yulesimon.cdf(np.inf, 1.0) == 1.0


# ---------------------------------------------------------------- mean_squared_log_error

Y_TRUE = np.array([1.0, 2.0, 3.0, 10.0])
Y_PRED = np.array([1.0, 4.0, 2.0, 25.0])


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__matches_definition(square_root):
    expected = np.mean((np.log1p(Y_TRUE) - np.log1p(Y_PRED)) ** 2)
    if square_root:
        expected = math.sqrt(expected)
    got = MeanSquaredLogError(square_root=square_root)(Y_TRUE, Y_PRED)
    assert got == pytest.approx(expected)


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__perfect_forecast_is_zero(square_root):
    got = MeanSquaredLogError(square_root=square_root)(Y_TRUE, Y_TRUE)
    assert got == pytest.approx(0.0)


@pytest.mark.parametrize("square_root", [False, True])
def test_mean_squared_log_error__multioutput_raw_values(square_root):
    y_true = pd.DataFrame({"a": Y_TRUE, "b": Y_PRED})
    y_pred = pd.DataFrame({"a": Y_PRED, "b": Y_PRED})
    expected = np.mean((np.log1p(Y_TRUE) - np.log1p(Y_PRED)) ** 2)
    if square_root:
        expected = math.sqrt(expected)
    metric = MeanSquaredLogError(multioutput="raw_values", square_root=square_root)
    got = np.ravel(metric(y_true, y_pred))
    np.testing.assert_allclose(got, [expected, 0.0])


# ---------------------------------------------------------------- psd_array_multitaper

SFREQ = 200.0


def _signal(n=400):
    t = np.arange(n) / SFREQ
    return 3.0 * np.sin(2 * np.pi * 20.0 * t)


def _psd(x, **kwargs):
    return psd_array_multitaper(x, SFREQ, verbose="error", **kwargs)


def test_psd_array_multitaper__full_normalization_integrates_to_variance():
    psd, freqs = _psd(_signal(), normalization="full")
    assert np.sum(psd) * (freqs[1] - freqs[0]) == pytest.approx(4.5, rel=1e-2)
    assert freqs[np.argmax(psd)] == pytest.approx(20.0, abs=2.0)


def test_psd_array_multitaper__full_is_length_divided_by_sfreq():
    x = np.random.default_rng(0).standard_normal((2, 3, 256))
    length, freqs = _psd(x, normalization="length")
    full, _ = _psd(x, normalization="full")
    assert length.shape == (2, 3, freqs.size)
    np.testing.assert_allclose(full, length / SFREQ)


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__complex_coefficients_reproduce_power(normalization):
    x = np.random.default_rng(1).standard_normal((2, 256))
    power, f_power = _psd(x, normalization=normalization)
    coef, f_coef, weights = _psd(x, normalization=normalization, output="complex")
    assert coef.shape == (2, weights.size, f_coef.size)
    w2 = np.abs(weights) ** 2
    rebuilt = 2 * np.sum(w2 * np.abs(coef) ** 2, axis=-2) / np.sum(w2, axis=-2)
    np.testing.assert_allclose(f_coef, f_power)
    np.testing.assert_allclose(rebuilt, power)


@pytest.mark.parametrize("output", ["power", "complex"])
def test_psd_array_multitaper__frequency_limits_and_1d_shape(output):
    out = _psd(_signal(), fmin=10, fmax=30, output=output)
    values, freqs = out[0], out[1]
    assert freqs[0] == 10.0 and freqs[-1] == 30.0
    assert values.ndim == (1 if output == "power" else 2)
    assert values.shape[-1] == freqs.size


# ---------------------------------------------------------------- cholesky_update


def _spd(dim):
    a = np.random.default_rng(dim).standard_normal((dim, dim))
    return a @ a.T + dim * np.eye(dim)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("coef", [-0.2, 0.0, 0.5, 1.0, 3.0])
def test_cholesky_update__matches_direct_factorisation(dim, coef):
    a = _spd(dim)
    x = np.linspace(0.5, 1.0, dim)
    got = cholesky_update(np.linalg.cholesky(a), x, coef)
    expected = np.linalg.cholesky(a + coef * np.outer(x, x))
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dim", [2, 3])
def test_cholesky_update__batched_vectors(dim):
    a = _spd(dim)
    xs = np.random.default_rng(7).standard_normal((4, dim))
    got = cholesky_update(np.linalg.cholesky(a), xs, 0.7)
    assert got.shape == (4, dim, dim)
    for factor, x in zip(got, xs):
        expected = np.linalg.cholesky(a + 0.7 * np.outer(x, x))
        np.testing.assert_allclose(factor, expected, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- owa_cvrg_scenarios


def _cvar_loss(x, p, alpha):
    """CVaR of losses for a discrete distribution: mean of the worst alpha mass."""
    remaining, total = alpha, 0.0
    for i in np.argsort(x):
        take = min(p[i], remaining)
        total -= take * x[i]
        remaining -= take
    return total / alpha


def _range_from_weights(x, probs, **kwargs):
    w = owa_cvrg_scenarios(x.reshape(-1, 1), probs, **kwargs)
    assert w.shape == (x.size, 1)
    return float(np.sort(x) @ w[:, 0])


RETURNS = np.array([0.03, -0.08, 0.01, 0.12, -0.02, 0.05, -0.04, 0.02])
EQUAL = np.full(8, 1 / 8)
UNEQUAL = np.array([0.05, 0.30, 0.10, 0.05, 0.15, 0.10, 0.05, 0.20])


@pytest.mark.parametrize("alpha, beta", [(0.25, None), (0.3, 0.1), (0.05, 0.4)])
@pytest.mark.parametrize("probs", [EQUAL, UNEQUAL], ids=["equal", "unequal"])
def test_owa_cvrg_scenarios__equals_loss_cvar_plus_gain_cvar(probs, alpha, beta):
    got = _range_from_weights(RETURNS, probs.reshape(-1, 1), alpha=alpha, beta=beta)
    expected = _cvar_loss(RETURNS, probs, alpha) + _cvar_loss(
        -RETURNS, probs, alpha if beta is None else beta
    )
    assert got == pytest.approx(expected)


def test_owa_cvrg_scenarios__none_probs_means_equal_probs():
    np.testing.assert_allclose(
        owa_cvrg_scenarios(RETURNS.reshape(-1, 1), None, alpha=0.3),
        owa_cvrg_scenarios(RETURNS.reshape(-1, 1), EQUAL.reshape(-1, 1), alpha=0.3),
    )


def test_owa_cvrg_scenarios__rejects_probs_not_summing_to_one():
    with pytest.raises(ValueError):
        owa_cvrg_scenarios(RETURNS.reshape(-1, 1), (EQUAL / 2).reshape(-1, 1))


# ---------------------------------------------------------------- degree_days_below_approximation


def _temps(values, units):
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims="time",
        coords={"time": pd.date_range("2001-01-01", periods=len(values))},
        attrs={"units": units},
    )


# one day per branch: all below, mean below, only min below, all above
TX = [8.0, 14.0, 20.0, 30.0]
TG = [5.0, 9.0, 13.0, 25.0]
TN = [2.0, 4.0, 6.0, 20.0]
# threshold 10 degC: (10-5) + ((10-4)/2 - (14-10)/4) + (10-6)/4 + 0
EXPECTED = 5.0 + 2.0 + 1.0


def _hdd(tx_units="degC", tn_units="degC", tg_units="degC", thresh="10 degC"):
    def convert(values, units):
        return _temps(np.array(values) + (273.15 if units == "K" else 0), units)

    out = degree_days_below_approximation(
        convert(TX, tx_units),
        convert(TN, tn_units),
        convert(TG, tg_units),
        thresh=thresh,
        freq="YS",
    )
    return out


def test_degree_days_below_approximation__same_units():
    out = _hdd()
    assert out.values == pytest.approx([EXPECTED])
    assert units2pint(out).dimensionality == units2pint("K d").dimensionality


def test_degree_days_below_approximation__threshold_in_other_unit():
    assert _hdd(thresh="283.15 K").values == pytest.approx([EXPECTED])


def test_degree_days_below_approximation__all_kelvin():
    out = _hdd("K", "K", "K")
    assert out.values == pytest.approx([EXPECTED])


def test_degree_days_below_approximation__tasmin_in_other_unit():
    assert _hdd(tn_units="K").values == pytest.approx([EXPECTED])


def test_degree_days_below_approximation__tasmax_in_other_unit():
    assert _hdd(tx_units="K").values == pytest.approx([EXPECTED])
