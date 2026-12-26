"""Generated unit tests for 13 functions from third-party packages.

Run from /tmp/v/a05 with:
    /tmp/rf/venv/bin/python -m pytest test_generated.py
"""

import itertools
import math

import numpy as np
import pytest
import scipy.stats as st
from scipy.special import beta as beta_fn

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import xarray as xr  # noqa: E402

import scoringrules as sr  # noqa: E402
from skbio.diversity.alpha import chao1, chao1_ci as _chao1_ci  # noqa: E402
from chemicals.utils import mixing_power as _mixing_power  # noqa: E402
import scikit_posthocs as sp  # noqa: E402
from scipy.stats import invwishart as _invwishart  # noqa: E402
from scipy.stats import yulesimon as _yulesimon  # noqa: E402
from sktime.performance_metrics.forecasting import MeanSquaredLogError  # noqa: E402
from mne.time_frequency import psd_array_multitaper as _psd_array_multitaper  # noqa: E402
from numpyro.distributions.util import cholesky_update as _cholesky_update  # noqa: E402
from riskfolio import owa_cvrg_scenarios as _owa_cvrg_scenarios  # noqa: E402
from xclim.compute import degree_days_below_approximation as _dd_below  # noqa: E402

# Aliases using the labels given in the task.
weighted_interval_score = sr.weighted_interval_score
error_spread_score = sr.error_spread_score
crps_hypergeometric = sr.crps_hypergeometric
chao1_ci = _chao1_ci
mixing_power = _mixing_power
osrt = sp.test_osrt  # aliased so pytest does not collect it as a test
invwishart_entropy = _invwishart.entropy
yulesimon_cdf = _yulesimon.cdf
mean_squared_log_error = MeanSquaredLogError
psd_array_multitaper = _psd_array_multitaper
cholesky_update = _cholesky_update
owa_cvrg_scenarios = _owa_cvrg_scenarios
degree_days_below_approximation = _dd_below


# ---------------------------------------------------------------------------
# weighted_interval_score
# ---------------------------------------------------------------------------

def _wis_reference(y, med, lo, up, alpha, w_med=0.5, w_alpha=None):
    """WIS as defined by Bracher et al. (2021): weights alpha/2 by default."""
    y = np.asarray(y, dtype=float)
    med = np.asarray(med, dtype=float)
    lo = np.asarray(lo, dtype=float)
    up = np.asarray(up, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    if w_alpha is None:
        w_alpha = alpha / 2
    is_k = (
        (up - lo)
        + (2 / alpha) * np.maximum(lo - y[..., None], 0)
        + (2 / alpha) * np.maximum(y[..., None] - up, 0)
    )
    K = alpha.shape[-1]
    return (w_med * np.abs(y - med) + np.sum(is_k * w_alpha, axis=-1)) / (K + 0.5)


def test_weighted_interval_score__matches_definition():
    # Median term must be w_median * |obs - median|.
    y, m = 5.0, 4.0
    lo, up, a = np.array([3.0]), np.array([6.0]), np.array([0.2])
    got = weighted_interval_score(y, m, lo, up, a)
    assert float(got) == pytest.approx(float(_wis_reference(y, m, lo, up, a)))


def test_weighted_interval_score__perfect_forecast_scores_zero():
    # Point-mass forecast at the observation: every term must vanish.
    lo, up, a = np.array([4.0]), np.array([4.0]), np.array([0.2])
    got = weighted_interval_score(4.0, 4.0, lo, up, a)
    assert float(got) == pytest.approx(0.0, abs=1e-12)


def test_weighted_interval_score__translation_invariant():
    y, m = 5.0, 4.0
    lo, up, a = np.array([3.0, 2.0]), np.array([6.0, 7.5]), np.array([0.2, 0.5])
    base = weighted_interval_score(y, m, lo, up, a)
    c = 10.0
    shifted = weighted_interval_score(y + c, m + c, lo + c, up + c, a)
    assert float(shifted) == pytest.approx(float(base), rel=1e-9)


def test_weighted_interval_score__interval_part_without_median_weight():
    # With w_median=0 the median term drops out; the interval part is checked alone.
    lo, up = np.array([3.0, 2.0]), np.array([6.0, 7.5])
    a = np.array([0.2, 0.5])
    got = weighted_interval_score(5.0, 4.0, lo, up, a, w_median=0.0)
    expected = _wis_reference(5.0, 4.0, lo, up, a, w_med=0.0)
    assert float(got) == pytest.approx(float(expected), rel=1e-12)


def test_weighted_interval_score__penalty_when_observation_outside_interval():
    # Obs below the lower bound: IS = width + (2/alpha)*(lo - y).
    lo, up, a = np.array([3.0]), np.array([6.0]), np.array([0.2])
    got = weighted_interval_score(1.0, 4.0, lo, up, a, w_median=0.0)
    width, alpha = 3.0, 0.2
    is_k = width + (2 / alpha) * (3.0 - 1.0)
    expected = (alpha / 2) * is_k / 1.5
    assert float(got) == pytest.approx(expected, rel=1e-12)


def test_weighted_interval_score__default_weights_are_alpha_over_two():
    lo, up = np.array([3.0]), np.array([6.0])
    a = np.array([0.2])
    default = weighted_interval_score(5.0, 4.0, lo, up, a, w_median=0.0)
    explicit = weighted_interval_score(
        5.0, 4.0, lo, up, a, w_median=0.0, w_alpha=np.array([0.1])
    )
    assert float(default) == pytest.approx(float(explicit), rel=1e-12)


def test_weighted_interval_score__batch_shape_preserved():
    obs = np.linspace(0.0, 1.0, 6).reshape(2, 3)
    med = obs + 0.1
    lo = np.stack([obs - 0.5, obs - 0.2], axis=-1)
    up = np.stack([obs + 0.5, obs + 0.2], axis=-1)
    a = np.array([0.1, 0.4])
    got = np.asarray(weighted_interval_score(obs, med, lo, up, a, w_median=0.0))
    assert got.shape == (2, 3)
    expected = _wis_reference(obs, med, lo, up, a, w_med=0.0)
    np.testing.assert_allclose(got, expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# error_spread_score
# ---------------------------------------------------------------------------

def _ess_reference(obs, fct):
    fct = np.asarray(fct, dtype=float)
    M = fct.shape[-1]
    m = fct.mean(axis=-1)
    s = np.sqrt(((fct - m[..., None]) ** 2).sum(axis=-1) / (M - 1))
    g = (((fct - m[..., None]) / s[..., None]) ** 3).sum(axis=-1) / ((M - 1) * (M - 2))
    e = m - obs
    return (s**2 - e**2 - e * s * g) ** 2


def test_error_spread_score__matches_reference_formula():
    obs = np.array([0.5, 2.0, -1.0])
    fct = np.array([[0.0, 1.0, 2.0, 3.0], [1.0, 1.5, 4.0, 2.0], [-2.0, 0.0, 0.5, 3.0]])
    got = np.asarray(error_spread_score(obs, fct))
    np.testing.assert_allclose(got, _ess_reference(obs, fct), rtol=1e-10)


def test_error_spread_score__hand_computed_value():
    # Ensemble [0,1,2,3]: mean 1.5, s^2 = 5/3, skewness term 0, obs 0.5 -> e = 1.
    got = float(error_spread_score(0.5, np.array([0.0, 1.0, 2.0, 3.0])))
    assert got == pytest.approx((5 / 3 - 1.0) ** 2, rel=1e-12)


def test_error_spread_score__zero_when_error_equals_spread_for_symmetric_ensemble():
    fct = np.array([0.0, 1.0, 2.0, 3.0])
    m, s = 1.5, math.sqrt(5 / 3)
    # Symmetric ensemble has zero skewness term, so e = -s makes the score vanish.
    got = float(error_spread_score(m + s, fct))
    assert got == pytest.approx(0.0, abs=1e-12)


def test_error_spread_score__nonnegative_on_random_input():
    rng = np.random.default_rng(3)
    obs = rng.normal(size=200)
    fct = rng.normal(size=(200, 9))
    got = np.asarray(error_spread_score(obs, fct))
    assert got.shape == (200,)
    assert np.all(got >= 0)


def test_error_spread_score__ensemble_axis_argument():
    obs = np.array([0.5, 1.0])
    fct = np.random.default_rng(7).normal(size=(2, 6))
    default = np.asarray(error_spread_score(obs, fct))
    moved = np.asarray(error_spread_score(obs, fct.T, m_axis=0))
    np.testing.assert_allclose(moved, default, rtol=1e-12)


# ---------------------------------------------------------------------------
# crps_hypergeometric
# ---------------------------------------------------------------------------

def _crps_hyper_bruteforce(y, m, n, k):
    """CRPS = E|X - y| - 0.5 E|X - X'| for X ~ Hypergeom(population m+n, m successes, k draws)."""
    support = np.arange(max(0, k - n), min(k, m) + 1)
    p = st.hypergeom(m + n, m, k).pmf(support)
    term1 = np.sum(p * np.abs(support - y))
    term2 = np.sum(np.outer(p, p) * np.abs(support[:, None] - support[None, :]))
    return term1 - 0.5 * term2


def test_crps_hypergeometric__docstring_example():
    assert float(crps_hypergeometric(5, 7, 13, 12)) == pytest.approx(0.44697415547610597, rel=1e-10)


@pytest.mark.parametrize("obs,m,n,k", [(3, 4, 6, 5), (0, 5, 5, 4), (7, 6, 3, 6), (2, 10, 2, 7)])
def test_crps_hypergeometric__matches_bruteforce_energy_form(obs, m, n, k):
    got = float(crps_hypergeometric(obs, m, n, k))
    assert got == pytest.approx(_crps_hyper_bruteforce(obs, m, n, k), rel=1e-9)


def test_crps_hypergeometric__degenerate_all_failures_is_distance_to_zero():
    # m=0 means X == 0 almost surely, so CRPS(obs) = |obs|.
    assert float(crps_hypergeometric(3, 0, 5, 2)) == pytest.approx(3.0, rel=1e-12)
    assert float(crps_hypergeometric(0, 0, 5, 2)) == pytest.approx(0.0, abs=1e-12)


def test_crps_hypergeometric__degenerate_all_successes_is_distance_to_k():
    # n=0 means every draw is a success, so X == k almost surely.
    assert float(crps_hypergeometric(1, 5, 0, 3)) == pytest.approx(2.0, rel=1e-12)
    assert float(crps_hypergeometric(3, 5, 0, 3)) == pytest.approx(0.0, abs=1e-12)


def test_crps_hypergeometric__symmetry_swapping_success_and_failure_states():
    # Relabelling successes <-> failures and reflecting obs -> k - obs leaves CRPS unchanged.
    m, n, k, obs = 4, 7, 6, 2
    a = float(crps_hypergeometric(obs, m, n, k))
    b = float(crps_hypergeometric(k - obs, n, m, k))
    assert a == pytest.approx(b, rel=1e-9)


def test_crps_hypergeometric__broadcasts_over_observations():
    obs = np.array([0, 1, 2, 3, 4])
    got = np.asarray(crps_hypergeometric(obs, 4, 6, 5))
    expected = np.array([_crps_hyper_bruteforce(o, 4, 6, 5) for o in obs])
    np.testing.assert_allclose(got, expected, rtol=1e-9)


# ---------------------------------------------------------------------------
# chao1_ci
# ---------------------------------------------------------------------------

COUNT_VECTORS = [
    [1, 1, 2, 3, 5, 0, 8],
    [1, 1, 1, 1, 1, 1, 1],
    [2, 2, 3, 0],
    [1, 0, 0, 3],
    [1, 2, 0, 0],
    [4, 1, 1, 2, 2, 9],
]


@pytest.mark.parametrize("counts", COUNT_VECTORS)
def test_chao1_ci__interval_contains_bias_corrected_estimate(counts):
    lo, hi = chao1_ci(counts)
    est = chao1(counts)
    assert lo <= est + 1e-9
    assert est <= hi + 1e-9


@pytest.mark.parametrize("counts", COUNT_VECTORS)
def test_chao1_ci__interval_contains_uncorrected_estimate(counts):
    lo, hi = chao1_ci(counts, bias_corrected=False)
    est = chao1(counts, bias_corrected=False)
    assert lo <= est + 1e-9
    assert est <= hi + 1e-9


def test_chao1_ci__wider_zscore_gives_wider_interval():
    counts = [1, 1, 2, 3, 5, 0, 8]
    lo1, hi1 = chao1_ci(counts, zscore=1.96)
    lo3, hi3 = chao1_ci(counts, zscore=3.0)
    assert lo3 <= lo1
    assert hi3 >= hi1


def test_chao1_ci__order_of_counts_does_not_matter():
    counts = [1, 1, 2, 3, 5, 0, 8]
    shuffled = [8, 0, 5, 3, 2, 1, 1]
    assert chao1_ci(counts) == pytest.approx(chao1_ci(shuffled), rel=1e-12)


def test_chao1_ci__no_singletons_lower_bound_is_observed_richness():
    # Without singletons the lower bound starts at the observed species count.
    lo, hi = chao1_ci([2, 2, 3, 0])
    assert lo == pytest.approx(3.0, rel=1e-12)
    assert hi >= 3.0


def test_chao1_ci__rejects_negative_counts():
    with pytest.raises(ValueError):
        chao1_ci([-1, 2])


# ---------------------------------------------------------------------------
# mixing_power
# ---------------------------------------------------------------------------

def _mix_generic(fracs, props, r):
    return sum(z * p**r for z, p in zip(fracs, props)) ** (1.0 / r)


def test_mixing_power__docstring_example():
    assert _mixing_power([0.258, 0.742], [0.1692, 0.1528], -2) == pytest.approx(
        0.15657104706719646, rel=1e-12
    )


@pytest.mark.parametrize("r", [-4, -3, -2, -1, 0.5, 2, 3, -2.5])
def test_mixing_power__matches_generic_power_mean(r):
    fracs = [0.2, 0.3, 0.5]
    props = [2.0, 3.0, 5.0]
    assert _mixing_power(fracs, props, r) == pytest.approx(_mix_generic(fracs, props, r), rel=1e-10)


def test_mixing_power__r_one_is_mole_fraction_average():
    assert _mixing_power([0.5, 0.5], [2.0, 4.0], 1) == pytest.approx(3.0, rel=1e-12)


def test_mixing_power__r_minus_one_is_harmonic_mean():
    assert _mixing_power([0.5, 0.5], [2.0, 4.0], -1.0) == pytest.approx(
        1 / (0.5 / 2 + 0.5 / 4), rel=1e-12
    )


@pytest.mark.parametrize("r", [-4, -2, -1, 1, 2, 3])
def test_mixing_power__pure_component_returns_its_property(r):
    assert _mixing_power([1.0], [7.0], r) == pytest.approx(7.0, rel=1e-10)


@pytest.mark.parametrize("r", [-3, -1, 1, 3])
def test_mixing_power__equal_properties_return_that_property(r):
    assert _mixing_power([0.1, 0.4, 0.5], [3.0, 3.0, 3.0], r) == pytest.approx(3.0, rel=1e-10)


def test_mixing_power__increases_with_exponent():
    fracs, props = [0.3, 0.7], [1.0, 4.0]
    values = [_mixing_power(fracs, props, r) for r in [-2, -1, 1, 2]]
    assert values == sorted(values)


# ---------------------------------------------------------------------------
# osrt (scikit_posthocs.test_osrt)
# ---------------------------------------------------------------------------

GROUPS = {"a": [1.0, 2.0, 3.0, 5.0, 1.0], "b": [12.0, 31.0, 54.0, 62.0, 12.0], "c": [10.0, 12.0, 6.0, 74.0, 11.0]}


def _osrt_reference(groups):
    vals = [np.asarray(v, dtype=float) for v in groups]
    k = len(vals)
    n = sum(len(v) for v in vals)
    df = n - k
    means = [v.mean() for v in vals]
    ss_within = sum(((v - v.mean()) ** 2).sum() for v in vals)
    sigma = math.sqrt(ss_within / df)
    stat = 0.0
    for i, j in itertools.combinations(range(k), 2):
        a = sigma / math.sqrt(2.0) * math.sqrt(1 / len(vals[i]) + 1 / len(vals[j]))
        stat = max(stat, abs(means[j] - means[i]) / a)
    p = st.studentized_range.sf(stat, k, df)
    return p, stat, df


def _long_frame(groups):
    import pandas as pd

    rows = [(g, x) for g, vs in groups.items() for x in vs]
    return pd.DataFrame(rows, columns=["groups", "values"])


def test_osrt__matches_independent_computation():
    p, stat, df = osrt(_long_frame(GROUPS), val_col="values", group_col="groups")
    p_ref, stat_ref, df_ref = _osrt_reference(GROUPS.values())
    assert stat == pytest.approx(stat_ref, rel=1e-10)
    assert df == df_ref == 12
    assert p == pytest.approx(p_ref, rel=1e-8)


def test_osrt__list_input_matches_dataframe_input():
    p1, s1, d1 = osrt(_long_frame(GROUPS), val_col="values", group_col="groups")
    p2, s2, d2 = osrt([GROUPS["a"], GROUPS["b"], GROUPS["c"]])
    assert (p1, s1, d1) == pytest.approx((p2, s2, d2), rel=1e-10)


def test_osrt__statistic_invariant_to_group_order():
    p1, s1, _ = osrt([GROUPS["a"], GROUPS["b"], GROUPS["c"]])
    p2, s2, _ = osrt([GROUPS["c"], GROUPS["a"], GROUPS["b"]])
    assert s1 == pytest.approx(s2, rel=1e-10)
    assert p1 == pytest.approx(p2, rel=1e-10)


def test_osrt__identical_groups_give_zero_statistic_and_unit_p():
    same = [1.0, 2.0, 4.0, 3.0]
    p, stat, df = osrt([same, same, same])
    assert stat == pytest.approx(0.0, abs=1e-10)
    assert p == pytest.approx(1.0, abs=1e-8)
    assert df == 9


def test_osrt__larger_separation_gives_smaller_p_value():
    close = [[1.0, 2.0, 3.0, 2.5], [1.5, 2.5, 3.5, 2.0], [2.0, 3.0, 2.2, 2.8]]
    far = [[1.0, 2.0, 3.0, 2.5], [11.5, 12.5, 13.5, 12.0], [21.0, 22.0, 22.2, 22.8]]
    p_close, _, _ = osrt(close)
    p_far, _, _ = osrt(far)
    assert p_far < p_close


def test_osrt__p_value_in_unit_interval():
    p, _, _ = osrt([GROUPS["a"], GROUPS["b"], GROUPS["c"]])
    assert 0.0 <= p <= 1.0


def test_osrt__nan_rows_are_dropped():
    import pandas as pd

    frame = _long_frame(GROUPS)
    extra = frame.iloc[[0]].copy()
    extra["values"] = np.nan
    with_nan = pd.concat([frame, extra], ignore_index=True)
    p1, s1, d1 = osrt(frame, val_col="values", group_col="groups")
    p2, s2, d2 = osrt(with_nan, val_col="values", group_col="groups")
    assert (p1, s1, d1) == pytest.approx((p2, s2, d2), rel=1e-10)


# ---------------------------------------------------------------------------
# invwishart_entropy (scipy.stats.invwishart.entropy)
# ---------------------------------------------------------------------------

def test_invwishart_entropy__one_dimension_equals_inverse_gamma_entropy():
    df, psi = 7.0, 2.5
    expected = st.invgamma(a=df / 2, scale=psi / 2).entropy()
    assert float(invwishart_entropy(df=df, scale=np.array([[psi]]))) == pytest.approx(
        float(expected), rel=1e-10
    )


@pytest.mark.parametrize("p", [2, 3])
def test_invwishart_entropy__scaling_adds_dimension_times_log_c(p):
    # If X ~ IW(nu, S) then cX ~ IW(nu, c^(1/...)) with scale c*S, and
    # h(cX) = h(X) + d*log(c), where d = p(p+1)/2 free entries.
    rng = np.random.default_rng(p)
    A = rng.normal(size=(p, p))
    S = A @ A.T + p * np.eye(p)
    df, c = p + 4.0, 3.0
    h = float(invwishart_entropy(df=df, scale=S))
    h_scaled = float(invwishart_entropy(df=df, scale=c * S))
    d = p * (p + 1) / 2
    assert h_scaled - h == pytest.approx(d * math.log(c), rel=1e-9)


def test_invwishart_entropy__matches_monte_carlo_estimate():
    S = np.array([[2.0, 0.3], [0.3, 1.0]])
    df = 6.0
    rv = _invwishart(df=df, scale=S)
    samples = rv.rvs(size=20000, random_state=11)
    h_mc = -np.mean([rv.logpdf(x) for x in samples])
    assert float(rv.entropy()) == pytest.approx(h_mc, abs=0.05)


# ---------------------------------------------------------------------------
# yulesimon_cdf (scipy.stats.yulesimon.cdf)
# ---------------------------------------------------------------------------

def test_yulesimon_cdf__matches_cumulative_pmf():
    a = 2.0
    ks = np.arange(1, 30)
    cum = np.cumsum(st.yulesimon.pmf(ks, a))
    np.testing.assert_allclose(st.yulesimon.cdf(ks, a), cum, rtol=1e-10, atol=1e-14)


def test_yulesimon_cdf__closed_form_tail():
    # P(X > k) = k * B(k, a + 1) for the Yule-Simon distribution.
    a = 1.7
    ks = np.array([1, 2, 5, 20])
    expected = 1 - ks * beta_fn(ks, a + 1)
    np.testing.assert_allclose(yulesimon_cdf(ks, a), expected, rtol=1e-10)


def test_yulesimon_cdf__support_starts_at_one():
    assert float(yulesimon_cdf(0, 2.0)) == pytest.approx(0.0, abs=1e-15)
    assert float(yulesimon_cdf(-3, 2.0)) == pytest.approx(0.0, abs=1e-15)


def test_yulesimon_cdf__known_first_value():
    # pmf(1) = a * B(1, a + 1) = a / (a + 1); for a = 2 this is 2/3.
    assert float(yulesimon_cdf(1, 2.0)) == pytest.approx(2 / 3, rel=1e-12)


def test_yulesimon_cdf__floors_non_integer_arguments():
    assert float(yulesimon_cdf(1.7, 2.0)) == pytest.approx(float(yulesimon_cdf(1, 2.0)), rel=1e-12)
    assert float(yulesimon_cdf(2.99, 2.0)) == pytest.approx(float(yulesimon_cdf(2, 2.0)), rel=1e-12)


def test_yulesimon_cdf__monotone_and_tends_to_one():
    ks = np.arange(1, 500)
    vals = yulesimon_cdf(ks, 0.7)
    assert np.all(np.diff(vals) >= -1e-15)
    assert float(yulesimon_cdf(1e6, 0.7)) == pytest.approx(1.0, abs=1e-4)


def test_yulesimon_cdf__broadcasts_over_shape_parameter():
    a = np.array([0.5, 1.0, 3.0])
    got = yulesimon_cdf(2, a)
    expected = np.array([st.yulesimon.cdf(2, ai) for ai in a])
    np.testing.assert_allclose(got, expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# mean_squared_log_error (sktime MeanSquaredLogError)
# ---------------------------------------------------------------------------

def test_mean_squared_log_error__matches_definition():
    y = np.array([1.0, 2.0, 3.0, 10.0])
    yh = np.array([1.5, 2.0, 4.0, 8.0])
    expected = np.mean((np.log1p(y) - np.log1p(yh)) ** 2)
    assert float(MeanSquaredLogError()(y, yh)) == pytest.approx(expected, rel=1e-10)


def test_mean_squared_log_error__square_root_option_gives_rmsle():
    y = np.array([1.0, 2.0, 3.0])
    yh = np.array([1.0, 2.0, 4.0])
    msle = float(MeanSquaredLogError()(y, yh))
    rmsle = float(MeanSquaredLogError(square_root=True)(y, yh))
    assert rmsle == pytest.approx(math.sqrt(msle), rel=1e-10)


def test_mean_squared_log_error__zero_for_identical_inputs():
    y = np.array([0.0, 2.0, 7.5])
    assert float(MeanSquaredLogError()(y, y)) == pytest.approx(0.0, abs=1e-15)


def test_mean_squared_log_error__symmetric_in_arguments():
    y = np.array([1.0, 4.0, 2.0])
    yh = np.array([2.0, 3.0, 9.0])
    a = float(MeanSquaredLogError()(y, yh))
    b = float(MeanSquaredLogError()(yh, y))
    assert a == pytest.approx(b, rel=1e-12)


def test_mean_squared_log_error__negative_values_clipped_to_zero():
    yh = np.array([1.0, 2.0, 4.0])
    clipped = float(MeanSquaredLogError()(np.array([0.0, 2.0, 3.0]), yh))
    negative = float(MeanSquaredLogError()(np.array([-1.0, 2.0, 3.0]), yh))
    assert negative == pytest.approx(clipped, rel=1e-12)


def test_mean_squared_log_error__by_index_returns_pointwise_squared_log_errors():
    y = np.array([1.0, 2.0, 3.0])
    yh = np.array([1.0, 2.0, 4.0])
    pointwise = np.asarray(MeanSquaredLogError(by_index=True)(y, yh)).ravel()
    expected = (np.log1p(y) - np.log1p(yh)) ** 2
    np.testing.assert_allclose(pointwise, expected, rtol=1e-10, atol=1e-14)


def test_mean_squared_log_error__raw_values_per_output_column():
    y = np.c_[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    yh = np.c_[[1.0, 2.0, 4.0], [4.0, 5.0, 9.0]]
    got = np.asarray(MeanSquaredLogError(multioutput="raw_values")(y, yh)).ravel()
    expected = np.mean((np.log1p(y) - np.log1p(yh)) ** 2, axis=0)
    np.testing.assert_allclose(got, expected, rtol=1e-10)


# ---------------------------------------------------------------------------
# psd_array_multitaper (mne)
# ---------------------------------------------------------------------------

FS = 200.0


def test_psd_array_multitaper__sine_peak_at_signal_frequency():
    t = np.arange(4000) / FS
    x = np.sin(2 * np.pi * 10.0 * t)
    psd, freqs = psd_array_multitaper(x, FS, fmin=1.0, fmax=30.0, verbose=False)
    assert freqs[np.argmax(psd)] == pytest.approx(10.0, abs=0.1)


def test_psd_array_multitaper__output_shapes_for_1d_and_2d_input():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 2000))
    psd2, freqs2 = psd_array_multitaper(x, FS, verbose=False)
    psd1, freqs1 = psd_array_multitaper(x[0], FS, verbose=False)
    assert psd2.shape == (3, freqs2.size)
    assert psd1.shape == (freqs1.size,)
    np.testing.assert_allclose(psd2[0], psd1, rtol=1e-12)


def test_psd_array_multitaper__frequency_band_limits_respected():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(4000)
    _, freqs = psd_array_multitaper(x, FS, fmin=5.0, fmax=15.0, verbose=False)
    assert freqs.min() >= 5.0
    assert freqs.max() <= 15.0


def test_psd_array_multitaper__power_is_nonnegative():
    rng = np.random.default_rng(2)
    psd, _ = psd_array_multitaper(rng.standard_normal((2, 3000)), FS, verbose=False)
    assert np.all(psd >= 0)


def test_psd_array_multitaper__white_noise_level_full_normalization():
    # One-sided PSD of white noise is 2 * sigma^2 / fs with 'full' normalization.
    rng = np.random.default_rng(5)
    x = rng.standard_normal(40000)
    psd, _ = psd_array_multitaper(x, FS, normalization="full", verbose=False)
    expected = 2 * x.var() / FS
    assert float(psd.mean()) == pytest.approx(expected, rel=0.05)


def test_psd_array_multitaper__full_is_length_normalization_divided_by_sfreq():
    rng = np.random.default_rng(6)
    x = rng.standard_normal(4000)
    p_len, _ = psd_array_multitaper(x, FS, normalization="length", verbose=False)
    p_full, _ = psd_array_multitaper(x, FS, normalization="full", verbose=False)
    np.testing.assert_allclose(p_full, p_len / FS, rtol=1e-12)


def test_psd_array_multitaper__constant_signal_has_no_power_after_dc_removal():
    x = np.full(4000, 3.0)
    psd, _ = psd_array_multitaper(x, FS, fmin=0.0, fmax=30.0, remove_dc=True, verbose=False)
    assert float(psd.max()) == pytest.approx(0.0, abs=1e-20)


def test_psd_array_multitaper__adaptive_agrees_on_peak_location():
    t = np.arange(4000) / FS
    x = np.sin(2 * np.pi * 25.0 * t)
    psd, freqs = psd_array_multitaper(x, FS, fmin=1.0, fmax=60.0, adaptive=True, verbose=False)
    assert freqs[np.argmax(psd)] == pytest.approx(25.0, abs=0.1)


def test_psd_array_multitaper__complex_output_returns_taper_coefficients():
    rng = np.random.default_rng(8)
    x = rng.standard_normal((2, 1000))
    coefs, freqs, weights = psd_array_multitaper(x, FS, output="complex", verbose=False)
    assert coefs.shape[0] == 2
    assert coefs.shape[-1] == freqs.size
    assert np.iscomplexobj(coefs)


# ---------------------------------------------------------------------------
# cholesky_update (numpyro)
# ---------------------------------------------------------------------------

def _random_pd(n, seed):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    return A @ A.T + n * np.eye(n)


def test_cholesky_update__one_by_one_case_is_exact():
    L = jnp.array([[2.0]])
    x = jnp.array([1.5])
    out = np.asarray(cholesky_update(L, x))
    assert out[0, 0] == pytest.approx(math.sqrt(4.0 + 1.5**2), rel=1e-12)


def test_cholesky_update__zero_vector_returns_factor_unchanged():
    S = _random_pd(4, 0)
    L = np.linalg.cholesky(S)
    out = np.asarray(cholesky_update(jnp.array(L), jnp.zeros(4)))
    np.testing.assert_allclose(out, L, rtol=1e-12, atol=1e-14)


def test_cholesky_update__zero_coefficient_returns_factor_unchanged():
    S = _random_pd(3, 1)
    L = np.linalg.cholesky(S)
    x = np.array([0.4, -1.2, 0.7])
    out = np.asarray(cholesky_update(jnp.array(L), jnp.array(x), coef=0.0))
    np.testing.assert_allclose(out, L, rtol=1e-12, atol=1e-14)


def test_cholesky_update__output_is_lower_triangular_with_positive_diagonal():
    S = _random_pd(4, 2)
    L = np.linalg.cholesky(S)
    x = np.array([0.3, -0.8, 1.1, 0.2])
    out = np.asarray(cholesky_update(jnp.array(L), jnp.array(x)))
    np.testing.assert_allclose(np.triu(out, k=1), 0.0, atol=1e-12)
    assert np.all(np.diagonal(out) > 0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cholesky_update__rank_one_update_reproduces_cholesky_of_sum(seed):
    # Expected: out @ out.T == L @ L.T + x @ x.T  (equivalently out == chol(S + x x^T)).
    n = 3
    S = _random_pd(n, seed)
    L = np.linalg.cholesky(S)
    x = np.random.default_rng(seed + 100).standard_normal(n)
    out = np.asarray(cholesky_update(jnp.array(L), jnp.array(x)))
    np.testing.assert_allclose(out @ out.T, S + np.outer(x, x), rtol=1e-9, atol=1e-9)


def test_cholesky_update__rank_one_downdate_reproduces_cholesky_of_difference():
    # coef = -0.5 downdates; S - 0.5 x x^T is still positive definite for this seed.
    n = 3
    S = _random_pd(n, 1)
    L = np.linalg.cholesky(S)
    x = np.random.default_rng(101).standard_normal(n)
    out = np.asarray(cholesky_update(jnp.array(L), jnp.array(x), coef=-0.5))
    np.testing.assert_allclose(out @ out.T, S - 0.5 * np.outer(x, x), rtol=1e-9, atol=1e-9)


def test_cholesky_update__batched_shapes():
    n, batch = 3, 4
    Ls = np.stack([np.linalg.cholesky(_random_pd(n, s)) for s in range(batch)])
    xs = np.random.default_rng(9).standard_normal((batch, n))
    out = np.asarray(cholesky_update(jnp.array(Ls), jnp.array(xs)))
    assert out.shape == (batch, n, n)


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios (riskfolio)
# ---------------------------------------------------------------------------

def _cvar_range_reference(x, alpha, beta=None):
    """Discrete CVaR loss + CVaR gain for equally weighted scenarios with alpha*T integer."""
    beta = alpha if beta is None else beta
    x = np.sort(np.asarray(x, dtype=float))
    T = x.size
    kl, kg = round(alpha * T), round(beta * T)
    cvar_loss = -x[:kl].mean()
    cvar_gain = x[-kg:].mean()
    return cvar_loss + cvar_gain


def test_owa_cvrg_scenarios__weights_sum_to_zero_and_have_column_shape():
    X = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    w = np.asarray(owa_cvrg_scenarios(X, np.ones(5) / 5, 0.05))
    assert w.shape == (5, 1)
    assert float(w.sum()) == pytest.approx(0.0, abs=1e-12)


def test_owa_cvrg_scenarios__dot_product_is_cvar_range_alpha_point_two():
    X = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    w = owa_cvrg_scenarios(X, np.ones(5) / 5, 0.2).ravel()
    assert float(np.dot(w, np.sort(X))) == pytest.approx(_cvar_range_reference(X, 0.2), rel=1e-10)


def test_owa_cvrg_scenarios__dot_product_is_cvar_range_alpha_point_four():
    X = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    w = owa_cvrg_scenarios(X, np.ones(5) / 5, 0.4).ravel()
    assert float(np.dot(w, np.sort(X))) == pytest.approx(0.04, rel=1e-10)
    assert float(np.dot(w, np.sort(X))) == pytest.approx(_cvar_range_reference(X, 0.4), rel=1e-10)


def test_owa_cvrg_scenarios__non_uniform_probabilities_use_exact_tail_mass():
    # Loss tail of mass 0.2: 0.1 at -0.02 plus 0.1 of the scenario at 0.01 -> CVaR loss 0.005.
    # Gain tail of mass 0.2 lies entirely in the scenario at 0.03 (prob 0.5) -> CVaR gain 0.03.
    X = np.array([-0.02, 0.01, 0.03])
    probs = np.array([0.1, 0.4, 0.5])
    w = owa_cvrg_scenarios(X, probs, 0.2).ravel()
    expected = 0.005 + 0.03
    assert float(np.dot(w, X)) == pytest.approx(expected, rel=1e-10)


def test_owa_cvrg_scenarios__default_beta_equals_alpha():
    X = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    p = np.ones(5) / 5
    np.testing.assert_allclose(
        owa_cvrg_scenarios(X, p, 0.4), owa_cvrg_scenarios(X, p, 0.4, 0.4), rtol=1e-12
    )


def test_owa_cvrg_scenarios__rejects_matrix_returns():
    with pytest.raises(ValueError):
        owa_cvrg_scenarios(np.array([[1.0, 2.0], [3.0, 4.0]]), np.ones(2) / 2)


def test_owa_cvrg_scenarios__rejects_probabilities_not_summing_to_one():
    with pytest.raises(ValueError):
        owa_cvrg_scenarios(np.array([0.1, -0.1, 0.05]), np.array([0.2, 0.2, 0.1]), 0.2)


def test_owa_cvrg_scenarios__rejects_non_finite_returns():
    with pytest.raises(ValueError):
        owa_cvrg_scenarios(np.array([0.1, np.nan, 0.05]), np.ones(3) / 3, 0.2)


# ---------------------------------------------------------------------------
# degree_days_below_approximation (xclim)
# ---------------------------------------------------------------------------

def _dd_inputs(tmax, tmin, tas, units="degC", n=3, start="2000-01-01"):
    """Constant daily series of length n (xclim needs >= 3 dates to infer frequency)."""
    import pandas as pd

    time = pd.date_range(start, periods=n, freq="D")

    def make(v):
        return xr.DataArray(
            np.full(n, float(v)), coords={"time": time}, dims="time", attrs={"units": units}
        )

    return make(tmax), make(tmin), make(tas)


@pytest.mark.parametrize(
    "tmax,tmin,tas,thresh,expected",
    [
        (2.0, -4.0, -1.0, 5.0, 6.0),       # thresh > tasmax: thresh - tas
        (10.0, -10.0, 0.0, 5.0, 6.25),     # tasmax >= thresh > tas
        (12.0, 2.0, 7.0, 5.0, 0.75),       # tas >= thresh > tasmin: (thresh - tasmin)/4
        (12.0, 6.0, 8.0, 5.0, 0.0),        # tasmin > thresh: nothing accumulates
    ],
)
def test_degree_days_below_approximation__branches(tmax, tmin, tas, thresh, expected):
    # Three identical days; the monthly sum is three times the daily value.
    tx, tn, ta = _dd_inputs(tmax, tmin, tas)
    got = float(degree_days_below_approximation(tx, tn, ta, f"{thresh} degC", "MS").values[0])
    assert got == pytest.approx(3 * expected, rel=1e-10, abs=1e-12)


def test_degree_days_below_approximation__sums_daily_values_per_period():
    # Three identical days in branch 2 (6.25 each) aggregate to 18.75 per monthly period.
    tx, tn, ta = _dd_inputs(10.0, -10.0, 0.0, n=3)
    got = degree_days_below_approximation(tx, tn, ta, "5 degC", "MS")
    assert float(got.values[0]) == pytest.approx(3 * 6.25, rel=1e-10)


def test_degree_days_below_approximation__unit_conversion_from_kelvin():
    tx, tn, ta = _dd_inputs(283.15, 263.15, 273.15, units="K")
    got = float(degree_days_below_approximation(tx, tn, ta, "5 degC", "MS").values[0])
    assert got == pytest.approx(3 * 6.25, rel=1e-9)


def test_degree_days_below_approximation__matches_piecewise_reference():
    rng = np.random.default_rng(12)
    n = 60
    tmin = rng.uniform(-15, 5, n)
    tas = tmin + rng.uniform(0, 5, n)
    tmax = tas + rng.uniform(0, 8, n)
    thresh = 2.0
    tx, tn, ta = _dd_inputs(0, 0, 0, n=n)
    tx = tx.copy(data=tmax)
    tn = tn.copy(data=tmin)
    ta = ta.copy(data=tas)
    got = np.asarray(degree_days_below_approximation(tx, tn, ta, f"{thresh} degC", "YS").values)
    ref = np.where(
        tmax <= thresh,
        thresh - tas,
        np.where(
            tas <= thresh,
            (thresh - tmin) / 2 - (tmax - thresh) / 4,
            np.where(tmin <= thresh, (thresh - tmin) / 4, 0.0),
        ),
    ).sum()
    assert float(got[0]) == pytest.approx(ref, rel=1e-9)


def test_degree_days_below_approximation__monthly_resampling_splits_periods():
    import pandas as pd

    n = 40
    time = pd.date_range("2000-01-01", periods=n, freq="D")
    tx = xr.DataArray(np.full(n, 10.0), coords={"time": time}, dims="time", attrs={"units": "degC"})
    tn = xr.DataArray(np.full(n, -10.0), coords={"time": time}, dims="time", attrs={"units": "degC"})
    ta = xr.DataArray(np.full(n, 0.0), coords={"time": time}, dims="time", attrs={"units": "degC"})
    got = degree_days_below_approximation(tx, tn, ta, "5 degC", "MS")
    counts = pd.Series(time).dt.to_period("M").value_counts().sort_index().values
    np.testing.assert_allclose(got.values, counts * 6.25, rtol=1e-10)
