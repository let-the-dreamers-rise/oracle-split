"""Unit tests for 13 library functions (labels as given in the task).

Expected values come from hand calculation, from the closed forms stated in each
library's documentation, or from an independent numpy/scipy oracle. Tests marked
xfail(strict=True) encode behaviour the library documentation implies but the
installed version does not deliver; they are kept visible rather than deleted.
"""

import math

import numpy as np
import pandas as pd
import pytest
import scipy.stats as st
import xarray as xr
from scipy.special import beta as beta_fn

import scikit_posthocs as sp
import scoringrules as sr
import xclim.compute as xcc
from chemicals.utils import mixing_power
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from riskfolio import owa_cvrg_scenarios
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from skbio.diversity.alpha import chao1, chao1_ci


# ---------------------------------------------------------------------------
# weighted_interval_score  (scoringrules.weighted_interval_score)
# ---------------------------------------------------------------------------
# Several tests pass w_median=0 so that the median term drops out and only the
# interval part is checked. The median term itself is covered by an xfail test.

def test_weighted_interval_score__interval_only_when_covered():
    # Interval [-1, 1] at alpha 0.5, obs inside: IS = width = 2.
    # Default weight alpha/2 = 0.25; K + 0.5 = 1.5.
    got = sr.weighted_interval_score(
        np.array(0.0), np.array(0.0), np.array([-1.0]), np.array([1.0]),
        np.array([0.5]), w_median=0.0,
    )
    assert float(got) == pytest.approx((0.25 * 2.0) / 1.5)


def test_weighted_interval_score__penalty_below_lower_bound():
    # obs = -3 below lower = -1: IS = 2 + (2/0.5)*(-1 - (-3)) = 2 + 8 = 10.
    got = sr.weighted_interval_score(
        np.array(-3.0), np.array(0.0), np.array([-1.0]), np.array([1.0]),
        np.array([0.5]), w_median=0.0,
    )
    assert float(got) == pytest.approx((0.25 * 10.0) / 1.5)


def test_weighted_interval_score__penalty_above_upper_bound():
    # Mirror image of the case above: obs = 3 above upper = 1, same IS = 10.
    got = sr.weighted_interval_score(
        np.array(3.0), np.array(0.0), np.array([-1.0]), np.array([1.0]),
        np.array([0.5]), w_median=0.0,
    )
    assert float(got) == pytest.approx((0.25 * 10.0) / 1.5)


def test_weighted_interval_score__default_weights_are_alpha_over_two():
    # The code uses alpha/2 as the default weight (Bracher et al. 2022).
    # The docstring says 2/alpha; this test follows the code, which is the
    # convention under which WIS approximates CRPS.
    lower = np.array([-1.0, -2.0])
    upper = np.array([1.0, 2.5])
    alpha = np.array([0.5, 0.2])
    obs = np.array(0.0)
    default = sr.weighted_interval_score(obs, np.array(0.0), lower, upper, alpha, w_median=0.0)
    explicit = sr.weighted_interval_score(
        obs, np.array(0.0), lower, upper, alpha, w_median=0.0, w_alpha=alpha / 2
    )
    assert float(default) == pytest.approx(float(explicit))


def test_weighted_interval_score__sums_intervals_and_normalises_by_k_plus_half():
    # Two intervals; obs = 3 is inside [1, 4] and above [2, 2.5] (alpha 0.5).
    # Interval 1: IS = 3, weight 0.1 -> 0.3.
    # Interval 2: IS = 0.5 + (2/0.5)*(3 - 2.5) = 2.5, weight 0.25 -> 0.625.
    # Sum 0.925, divided by K + 0.5 = 2.5.
    lower = np.array([1.0, 2.0])
    upper = np.array([4.0, 2.5])
    alpha = np.array([0.2, 0.5])
    got = sr.weighted_interval_score(
        np.array(3.0), np.array(0.0), lower, upper, alpha, w_median=0.0
    )
    assert float(got) == pytest.approx(0.925 / 2.5)


def test_weighted_interval_score__broadcasts_over_leading_dimensions():
    obs = np.array([0.0, 3.0, -3.0])
    lower = np.tile(np.array([-1.0, -2.0]), (3, 1))
    upper = np.tile(np.array([1.0, 2.0]), (3, 1))
    alpha = np.array([0.5, 0.2])
    got = np.asarray(sr.weighted_interval_score(
        obs, np.zeros(3), lower, upper, alpha, w_median=0.0
    ))
    assert got.shape == (3,)
    # Each row must equal the scalar call on the same inputs.
    for i in range(3):
        scalar = sr.weighted_interval_score(
            np.array(obs[i]), np.array(0.0), lower[i], upper[i], alpha, w_median=0.0
        )
        assert got[i] == pytest.approx(float(scalar))


@pytest.mark.xfail(
    strict=True,
    reason="Median term is w0*median, not w0*|obs - median| as the docstring formula states",
)
def test_weighted_interval_score__median_penalty_is_absolute_error():
    # obs = median = 2.5, intervals contain obs, so only the median term is
    # non-zero in the correct formula: 0.5*|2.5-2.5| = 0. The intervals give
    # 0.675 and the total is 0.675 / 2.5 = 0.27.
    lower = np.array([1.0, 2.0])
    upper = np.array([4.0, 3.5])
    alpha = np.array([0.2, 0.5])
    got = sr.weighted_interval_score(np.array(2.5), np.array(2.5), lower, upper, alpha)
    assert float(got) == pytest.approx(0.675 / 2.5)


# ---------------------------------------------------------------------------
# error_spread_score  (scoringrules.error_spread_score)
# ---------------------------------------------------------------------------

def _ess_oracle(obs, fct):
    """Christensen et al. (2015) error-spread score, computed from the formula."""
    fct = np.asarray(fct, dtype=float)
    M = fct.shape[-1]
    m = fct.mean(axis=-1)
    s = np.sqrt(((fct - m[..., None]) ** 2).sum(axis=-1) / (M - 1))
    g = ((fct - m[..., None]) / s[..., None]) ** 3
    g = g.sum(axis=-1) / ((M - 1) * (M - 2))
    e = m - np.asarray(obs, dtype=float)
    return (s**2 - e**2 - e * s * g) ** 2


def test_error_spread_score__matches_hand_computed_symmetric_ensemble():
    # fct = [0,1,2,3]: mean 1.5, sample variance 5/3, skew term 0.
    # obs = 0.5 gives e = 1, score = (5/3 - 1)^2 = 4/9.
    got = sr.error_spread_score(np.array(0.5), np.array([0.0, 1.0, 2.0, 3.0]))
    assert float(got) == pytest.approx(4.0 / 9.0)


def test_error_spread_score__zero_when_spread_equals_error():
    # Symmetric ensemble, mean 0, sample sd 1 (so g = 0). obs = -1 gives e = 1.
    # s^2 - e^2 = 1 - 1 = 0, so the score is 0.
    fct = np.array([-1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0])
    got = sr.error_spread_score(np.array(-1.0), fct)
    assert float(got) == pytest.approx(0.0, abs=1e-12)


def test_error_spread_score__matches_formula_for_skewed_ensemble():
    fct = np.array([[0.0, 0.5, 0.7, 3.0, 4.2], [1.0, 1.1, 1.3, 1.4, 9.0]])
    obs = np.array([0.4, 2.0])
    got = np.asarray(sr.error_spread_score(obs, fct))
    assert np.allclose(got, _ess_oracle(obs, fct))


def test_error_spread_score__invariant_to_ensemble_member_order():
    fct = np.array([0.3, 1.7, -0.4, 2.2, 0.9])
    perm = np.array([3, 0, 4, 1, 2])
    a = sr.error_spread_score(np.array(0.6), fct)
    b = sr.error_spread_score(np.array(0.6), fct[perm])
    assert float(a) == pytest.approx(float(b))


def test_error_spread_score__m_axis_matches_last_axis():
    fct = np.array([[0.0, 1.0, 2.5, 3.0], [1.0, 1.2, 0.4, 2.0], [0.1, 0.2, 0.3, 4.0]])
    obs = np.array([0.5, 1.0, 2.0])
    last = np.asarray(sr.error_spread_score(obs, fct))
    first = np.asarray(sr.error_spread_score(obs, fct.T, m_axis=0))
    assert np.allclose(last, first)


def test_error_spread_score__nonnegative_and_one_value_per_forecast():
    rng = np.random.default_rng(7)
    obs = rng.standard_normal(20)
    fct = rng.standard_normal((20, 6))
    got = np.asarray(sr.error_spread_score(obs, fct))
    assert got.shape == (20,)
    assert np.all(got >= 0.0)


# ---------------------------------------------------------------------------
# crps_hypergeometric  (scoringrules.crps_hypergeometric)
# ---------------------------------------------------------------------------

def _crps_discrete_oracle(obs, support, probs):
    """CRPS = E|X - y| - 0.5 E|X - X'| for a discrete distribution."""
    x = np.asarray(support, dtype=float)
    p = np.asarray(probs, dtype=float)
    term1 = np.sum(p * np.abs(x - obs))
    term2 = np.sum(np.outer(p, p) * np.abs(x[:, None] - x[None, :]))
    return term1 - 0.5 * term2


def _hyper_oracle(obs, m, n, k):
    # Population of m + n with m successes; k draws without replacement.
    dist = st.hypergeom(M=m + n, n=m, N=k)
    lo, hi = max(0, k - n), min(k, m)
    support = np.arange(lo, hi + 1)
    return _crps_discrete_oracle(obs, support, dist.pmf(support))


def test_crps_hypergeometric__matches_documented_example():
    # Value given in the scoringrules docstring example.
    assert float(sr.crps_hypergeometric(5, 7, 13, 12)) == pytest.approx(0.44697415547610597)


@pytest.mark.parametrize(
    "obs,m,n,k",
    [(5, 7, 13, 12), (0, 2, 3, 2), (4, 2, 3, 2), (-2, 2, 3, 2), (3, 10, 10, 7)],
)
def test_crps_hypergeometric__matches_energy_form_oracle(obs, m, n, k):
    assert float(sr.crps_hypergeometric(obs, m, n, k)) == pytest.approx(
        _hyper_oracle(obs, m, n, k), abs=1e-9
    )


def test_crps_hypergeometric__degenerate_no_successes_is_absolute_error():
    # With m = 0 every draw is a failure, so X = 0 almost surely: CRPS = |y|.
    assert float(sr.crps_hypergeometric(3, 0, 5, 4)) == pytest.approx(3.0)
    assert float(sr.crps_hypergeometric(-2, 0, 5, 4)) == pytest.approx(2.0)


def test_crps_hypergeometric__zero_when_point_mass_hits_observation():
    # n = 0 and k = m + n = 5: X = 5 almost surely.
    assert float(sr.crps_hypergeometric(5, 5, 0, 5)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason="Sum runs over x = 0..n (failure count), so outcomes above n are dropped "
           "whenever min(k, m) > n; the docstring sums over the whole support",
)
@pytest.mark.parametrize("obs,m,n,k", [(2, 5, 0, 5), (9, 6, 4, 5)])
def test_crps_hypergeometric__support_above_failure_count_is_included(obs, m, n, k):
    assert float(sr.crps_hypergeometric(obs, m, n, k)) == pytest.approx(
        _hyper_oracle(obs, m, n, k), abs=1e-9
    )


def test_crps_hypergeometric__vectorised_matches_scalar_calls():
    obs = np.array([0, 2, 5])
    m = np.array([2, 4, 7])
    n = np.array([3, 3, 9])
    k = np.array([2, 3, 6])
    got = np.asarray(sr.crps_hypergeometric(obs, m, n, k))
    assert got.shape == (3,)
    for i in range(3):
        assert got[i] == pytest.approx(float(sr.crps_hypergeometric(obs[i], m[i], n[i], k[i])))


# ---------------------------------------------------------------------------
# chao1_ci  (skbio.diversity.alpha.chao1_ci)
# ---------------------------------------------------------------------------

def test_chao1_ci__interval_contains_chao1_point_estimate():
    counts = [1, 1, 2, 3, 5]  # S_obs=5, F1=2, F2=1 -> bias-corrected chao1 = 5.5
    lo, hi = chao1_ci(counts)
    est = chao1(counts)
    assert est == pytest.approx(5.5)
    assert lo <= est <= hi


def test_chao1_ci__lower_bound_never_below_observed_richness():
    rng = np.random.default_rng(3)
    for _ in range(20):
        counts = rng.integers(0, 6, size=12)
        counts = counts[counts > 0]
        if counts.size == 0:
            continue
        lo, hi = chao1_ci(counts)
        assert lo >= counts.size - 1e-9
        assert hi >= lo


def test_chao1_ci__no_singletons_lower_bound_is_observed_richness():
    # With no singletons the lower bound collapses to S_obs.
    lo, hi = chao1_ci([2, 2, 3, 5])
    assert lo == pytest.approx(4.0)
    assert hi > 4.0


def test_chao1_ci__wider_for_larger_zscore():
    counts = [1, 1, 2, 3, 5, 7, 1]
    lo95, hi95 = chao1_ci(counts, zscore=1.96)
    lo99, hi99 = chao1_ci(counts, zscore=3.0)
    assert lo99 <= lo95 + 1e-12
    assert hi99 >= hi95 - 1e-12


def test_chao1_ci__uncorrected_differs_from_corrected_when_singletons_and_doubletons():
    counts = [1, 1, 2, 3, 5]
    corrected = chao1_ci(counts, bias_corrected=True)
    uncorrected = chao1_ci(counts, bias_corrected=False)
    assert corrected != pytest.approx(uncorrected)


# ---------------------------------------------------------------------------
# mixing_power  (chemicals.utils.mixing_power)
# ---------------------------------------------------------------------------

def test_mixing_power__linear_rule_when_r_is_one():
    fracs = [0.25, 0.75]
    props = [2.0, 6.0]
    assert mixing_power(fracs, props, 1) == pytest.approx(0.25 * 2.0 + 0.75 * 6.0)


def test_mixing_power__harmonic_rule_when_r_is_minus_one():
    fracs = [0.5, 0.5]
    props = [1.0, 4.0]
    expected = 1.0 / (0.5 / 1.0 + 0.5 / 4.0)
    assert mixing_power(fracs, props, -1) == pytest.approx(expected)


def test_mixing_power__general_power_matches_definition():
    fracs = [0.3, 0.7]
    props = [1.5, 4.0, ]
    r = 2
    expected = (sum(z * p**r for z, p in zip(fracs, props))) ** (1.0 / r)
    assert mixing_power(fracs, props, r) == pytest.approx(expected)


def test_mixing_power__equal_properties_return_that_property():
    for r in (-2, -1, 1, 2, 3):
        assert mixing_power([0.2, 0.3, 0.5], [7.0, 7.0, 7.0], r) == pytest.approx(7.0)


def test_mixing_power__single_component_returns_its_property():
    assert mixing_power([1.0], [3.5], 2) == pytest.approx(3.5)


def test_mixing_power__scales_linearly_with_properties():
    fracs = [0.4, 0.6]
    props = [1.2, 3.1]
    base = mixing_power(fracs, props, -1)
    scaled = mixing_power(fracs, [10 * p for p in props], -1)
    assert scaled == pytest.approx(10.0 * base)


# ---------------------------------------------------------------------------
# osrt  (scikit_posthocs.test_osrt)
# ---------------------------------------------------------------------------

def _osrt_oracle(groups):
    groups = [np.asarray(g, dtype=float) for g in groups]
    k = len(groups)
    n = sum(len(g) for g in groups)
    df = n - k
    means = np.array([g.mean() for g in groups])
    sse = sum(((g - g.mean()) ** 2).sum() for g in groups)
    sigma = math.sqrt(sse / df)
    stat = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            A = sigma / math.sqrt(2.0) * math.sqrt(1.0 / len(groups[i]) + 1.0 / len(groups[j]))
            stat = max(stat, abs(means[j] - means[i]) / A)
    return st.studentized_range.sf(stat, k, df), stat, df


def test_osrt__statistic_and_df_match_pairwise_formula():
    groups = [[1.0, 2.0, 3.5], [4.0, 5.0, 6.2], [7.1, 8.0, 9.0]]
    p, stat, df = sp.test_osrt(groups)
    p0, stat0, df0 = _osrt_oracle(groups)
    assert df == df0 == 6
    assert stat == pytest.approx(stat0)
    assert p == pytest.approx(p0)


def test_osrt__returns_p_in_unit_interval_and_positive_statistic():
    p, stat, _ = sp.test_osrt([[1.0, 2.0, 3.0, 2.5], [2.0, 2.2, 1.9, 2.4], [2.8, 3.1, 3.3, 2.9]])
    assert 0.0 <= p <= 1.0
    assert stat > 0.0


def test_osrt__identical_groups_give_zero_statistic_and_p_one():
    p, stat, df = sp.test_osrt([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    assert stat == pytest.approx(0.0)
    assert p == pytest.approx(1.0)
    assert df == 6


def test_osrt__dataframe_input_matches_list_input():
    df_in = pd.DataFrame({
        "v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        "g": list("aaabbbccc"),
    })
    from_df = sp.test_osrt(df_in, val_col="v", group_col="g")
    from_list = sp.test_osrt([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    assert from_df[0] == pytest.approx(from_list[0])
    assert from_df[1] == pytest.approx(from_list[1])
    assert from_df[2] == from_list[2]


def test_osrt__strong_increasing_trend_gives_small_p():
    p, _, _ = sp.test_osrt([[1.0, 1.1, 0.9, 1.0], [5.0, 5.1, 4.9, 5.0], [9.0, 9.1, 8.9, 9.0]])
    assert p < 0.01


@pytest.mark.xfail(
    strict=True,
    reason="Statistic uses absolute differences, so the test ignores group order "
           "and does not test an ordered (one-sided) alternative",
)
def test_osrt__one_sided_test_respects_group_order():
    increasing = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    decreasing = list(reversed(increasing))
    p_inc, _, _ = sp.test_osrt(increasing)
    p_dec, _, _ = sp.test_osrt(decreasing)
    assert p_inc < 0.05
    assert p_dec > 0.5


# ---------------------------------------------------------------------------
# invwishart_entropy  (scipy.stats.invwishart.entropy)
# ---------------------------------------------------------------------------

def test_invwishart_entropy__one_dimensional_matches_inverse_gamma():
    # 1-D inverse Wishart with df=nu, scale=s is InvGamma(nu/2, scale=s/2).
    nu, s = 5, 3.0
    expected = st.invgamma(nu / 2.0, scale=s / 2.0).entropy()
    assert float(st.invwishart.entropy(nu, np.array([[s]]))) == pytest.approx(expected)


def test_invwishart_entropy__scaling_the_scale_matrix_adds_dimension_log_term():
    # If X ~ IW(nu, S) then cX ~ IW(nu, cS). For p x p symmetric matrices the
    # change of variables adds (p(p+1)/2) * log(c) to the entropy.
    S = np.array([[2.0, 0.3], [0.3, 1.0]])
    c = 2.0
    h1 = st.invwishart.entropy(6, S)
    h2 = st.invwishart.entropy(6, c * S)
    assert h2 - h1 == pytest.approx(3.0 * math.log(c))


def test_invwishart_entropy__finite_and_shape_consistent_across_df():
    S = np.eye(3)
    values = [st.invwishart.entropy(df, S) for df in (4, 6, 10, 20)]
    assert all(np.isfinite(v) for v in values)


def test_invwishart_entropy__identity_scale_1d_value():
    # InvGamma(1, scale=0.5) entropy evaluated independently.
    expected = st.invgamma(1.0, scale=0.5).entropy()
    assert float(st.invwishart.entropy(2, np.array([[1.0]]))) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# yulesimon_cdf  (scipy.stats.yulesimon.cdf)
# ---------------------------------------------------------------------------

def test_yulesimon_cdf__closed_form_for_positive_integers():
    # P(X > k) = k * B(k, alpha + 1) for integer k >= 1.
    alpha = 2.0
    ks = np.arange(1, 9)
    expected = np.array([1.0 - k * beta_fn(k, alpha + 1.0) for k in ks])
    assert np.allclose(st.yulesimon.cdf(ks, alpha), expected)


def test_yulesimon_cdf__matches_summed_pmf():
    alpha = 1.7
    ks = np.arange(0, 12)
    summed = np.array([st.yulesimon.pmf(np.arange(1, k + 1), alpha).sum() for k in ks])
    assert np.allclose(st.yulesimon.cdf(ks, alpha), summed)


def test_yulesimon_cdf__zero_below_support_and_tends_to_one():
    assert float(st.yulesimon.cdf(0, 2.0)) == pytest.approx(0.0)
    assert float(st.yulesimon.cdf(10_000, 2.0)) == pytest.approx(1.0, abs=1e-3)


def test_yulesimon_cdf__nondecreasing_and_in_unit_interval():
    vals = st.yulesimon.cdf(np.arange(0, 60), 0.8)
    assert np.all(np.diff(vals) >= -1e-15)
    assert np.all((vals >= 0.0) & (vals <= 1.0))


def test_yulesimon_cdf__is_monotone_between_integers():
    # scipy extends the cdf continuously; between integers it must still be non-decreasing.
    vals = st.yulesimon.cdf(np.array([2.0, 2.3, 2.7, 3.0]), 2.0)
    assert np.all(np.diff(vals) >= 0.0)


# ---------------------------------------------------------------------------
# mean_squared_log_error  (sktime MeanSquaredLogError)
# ---------------------------------------------------------------------------

def test_mean_squared_log_error__matches_formula():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 5.0])
    expected = np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)
    got = MeanSquaredLogError()(y_true, y_pred)
    assert float(got) == pytest.approx(expected)


def test_mean_squared_log_error__zero_for_perfect_forecast():
    y = np.array([0.5, 4.0, 10.0])
    assert float(MeanSquaredLogError()(y, y)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason="MeanSquaredLogError stores square_root but never passes it to the "
           "mean_squared_log_error function, so RMSLE is never returned",
)
def test_mean_squared_log_error__square_root_option_gives_rmsle():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 5.0])
    msle = float(MeanSquaredLogError()(y_true, y_pred))
    rmsle = float(MeanSquaredLogError(square_root=True)(y_true, y_pred))
    assert rmsle == pytest.approx(math.sqrt(msle))


def test_mean_squared_log_error__symmetric_in_arguments():
    y_true = np.array([0.3, 7.0, 2.2])
    y_pred = np.array([1.0, 5.0, 2.5])
    a = float(MeanSquaredLogError()(y_true, y_pred))
    b = float(MeanSquaredLogError()(y_pred, y_true))
    assert a == pytest.approx(b)


def test_mean_squared_log_error__raw_values_multioutput_per_column():
    y_true = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    y_pred = np.array([[2.0, 12.0], [2.0, 18.0], [5.0, 33.0]])
    got = np.asarray(MeanSquaredLogError(multioutput="raw_values")(y_true, y_pred))
    expected = np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2, axis=0)
    assert got.shape == (2,)
    assert np.allclose(got, expected)


# ---------------------------------------------------------------------------
# psd_array_multitaper  (mne.time_frequency.psd_array_multitaper)
# ---------------------------------------------------------------------------

def test_psd_array_multitaper__peak_at_sinusoid_frequency():
    sfreq = 100.0
    t = np.arange(1000) / sfreq
    x = np.sin(2 * np.pi * 10.0 * t)[None, :]
    psd, freqs = psd_array_multitaper(x, sfreq=sfreq, fmin=0, fmax=50, verbose=False)
    assert freqs[np.argmax(psd[0])] == pytest.approx(10.0)


def test_psd_array_multitaper__output_shapes_and_frequency_grid():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 1000))
    psd, freqs = psd_array_multitaper(x, sfreq=100.0, fmin=0, fmax=50, verbose=False)
    assert psd.shape == (2, 501)
    assert freqs[0] == pytest.approx(0.0)
    assert freqs[-1] == pytest.approx(50.0)
    assert np.allclose(np.diff(freqs), 0.1)


def test_psd_array_multitaper__1d_input_returns_1d_psd():
    rng = np.random.default_rng(1)
    psd, freqs = psd_array_multitaper(rng.standard_normal(1000), sfreq=100.0, fmax=20, verbose=False)
    assert psd.ndim == 1
    assert psd.shape == freqs.shape


def test_psd_array_multitaper__scales_quadratically_with_amplitude():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((1, 1000))
    p1, _ = psd_array_multitaper(x, sfreq=100.0, fmax=40, verbose=False)
    p2, _ = psd_array_multitaper(3.0 * x, sfreq=100.0, fmax=40, verbose=False)
    assert np.allclose(p2, 9.0 * p1)


def test_psd_array_multitaper__remove_dc_suppresses_constant_offset():
    x = np.full((1, 1000), 5.0)
    psd, freqs = psd_array_multitaper(x, sfreq=100.0, fmax=50, remove_dc=True, verbose=False)
    assert psd[0, 0] == pytest.approx(0.0, abs=1e-12)


def test_psd_array_multitaper__complex_output_has_one_row_per_taper():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((1, 1000))
    coef, freqs, weights = psd_array_multitaper(
        x, sfreq=100.0, fmax=50, output="complex", verbose=False
    )
    assert coef.shape == (1, weights.shape[1], freqs.size)
    assert weights.shape[1] > 1


# ---------------------------------------------------------------------------
# cholesky_update  (numpyro.distributions.util.cholesky_update)
# ---------------------------------------------------------------------------

def test_cholesky_update__scalar_case_is_sqrt_of_sum_of_squares():
    got = np.asarray(cholesky_update(np.array([[2.0]]), np.array([1.5])))
    assert got[0, 0] == pytest.approx(math.sqrt(4.0 + 2.25))


def test_cholesky_update__unit_vector_on_identity_is_exact():
    got = np.asarray(cholesky_update(np.eye(2), np.array([1.0, 0.0])))
    assert np.allclose(got, np.diag([math.sqrt(2.0), 1.0]))


def test_cholesky_update__result_is_lower_triangular():
    rng = np.random.default_rng(5)
    M = rng.standard_normal((3, 3))
    L = np.linalg.cholesky(M @ M.T + 3 * np.eye(3))
    got = np.asarray(cholesky_update(L, rng.standard_normal(3)))
    assert np.allclose(np.triu(got, k=1), 0.0)


def test_cholesky_update__batched_matches_unbatched():
    L = np.array([[2.0, 0.0], [0.5, 1.0]])
    x = np.array([[1.0, 2.0], [-0.5, 0.3]])
    batched = np.asarray(cholesky_update(np.stack([L, L]), x))
    for i in range(2):
        assert np.allclose(batched[i], np.asarray(cholesky_update(L, x[i])))


@pytest.mark.xfail(
    strict=True,
    reason="For L = I and x = (1, 1) the returned factor reconstructs [[2, 1], [1, 2.5]] "
           "instead of [[2, 1], [1, 2]]: the second column is wrong",
)
def test_cholesky_update__reconstructs_L_LT_plus_xxT():
    # Exact factor of I + [1,1][1,1]^T = [[2,1],[1,2]] is [[sqrt2, 0], [1/sqrt2, sqrt(1.5)]].
    got = np.asarray(cholesky_update(np.eye(2), np.array([1.0, 1.0])))
    assert np.allclose(got @ got.T, np.array([[2.0, 1.0], [1.0, 2.0]]))


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios  (riskfolio.owa_cvrg_scenarios)
# ---------------------------------------------------------------------------

def test_owa_cvrg_scenarios__tail_weights_for_integer_tail_count():
    # alpha * T = 2 scenarios in each tail: weights -1/2 at the two lowest,
    # +1/2 at the two highest, zero in between.
    T = 5
    X = np.linspace(-0.2, 0.2, T).reshape(-1, 1)
    probs = np.ones((T, 1)) / T
    w = owa_cvrg_scenarios(X, probs, alpha=0.4)
    assert w.shape == (T, 1)
    assert np.allclose(w.ravel(), [-0.5, -0.5, 0.0, 0.5, 0.5])


def test_owa_cvrg_scenarios__weights_sum_to_zero_when_alpha_equals_beta():
    T = 10
    X = np.linspace(-1.0, 1.0, T).reshape(-1, 1)
    probs = np.ones((T, 1)) / T
    w = owa_cvrg_scenarios(X, probs, alpha=0.2)
    assert w.sum() == pytest.approx(0.0, abs=1e-12)


def test_owa_cvrg_scenarios__beta_none_defaults_to_alpha():
    T = 10
    X = np.linspace(-1.0, 1.0, T).reshape(-1, 1)
    probs = np.ones((T, 1)) / T
    a = owa_cvrg_scenarios(X, probs, alpha=0.2)
    b = owa_cvrg_scenarios(X, probs, alpha=0.2, beta=0.2)
    assert np.allclose(a, b)


def test_owa_cvrg_scenarios__antisymmetric_for_symmetric_returns():
    X = np.array([-0.2, -0.1, 0.0, 0.1, 0.2]).reshape(-1, 1)
    probs = np.ones((5, 1)) / 5
    w = owa_cvrg_scenarios(X, probs, alpha=0.4).ravel()
    assert np.allclose(w, -w[::-1])


def test_owa_cvrg_scenarios__weights_are_zero_in_middle_for_small_alpha():
    T = 20
    X = np.arange(T, dtype=float).reshape(-1, 1)
    probs = np.ones((T, 1)) / T
    w = owa_cvrg_scenarios(X, probs, alpha=0.1).ravel()
    assert np.count_nonzero(w) == 4
    assert np.allclose(w[2:-2], 0.0)


# ---------------------------------------------------------------------------
# degree_days_below_approximation  (xclim.compute.degree_days_below_approximation)
# ---------------------------------------------------------------------------

def _daily(values, units="degC"):
    time = pd.date_range("2000-01-01", periods=len(values), freq="D")
    return xr.DataArray(np.asarray(values, dtype=float), dims="time",
                        coords={"time": time}, attrs={"units": units})


def _three_days(v):
    return _daily([v, v, v])


def _dd_oracle(tmax, tmin, tas, thresh):
    """Per-day degree days from the documented piecewise rule."""
    if tmax <= thresh:
        return thresh - tas
    if tas <= thresh:
        return (thresh - tmin) / 2.0 - (tmax - thresh) / 4.0
    if tmin <= thresh:
        return (thresh - tmin) / 4.0
    return 0.0


@pytest.mark.parametrize(
    "tmax,tmin,tas",
    [
        (-1.0, -5.0, -3.0),  # threshold above tasmax
        (2.0, -4.0, -1.0),   # tasmax >= thresh > tas
        (4.0, -2.0, 1.0),    # tas >= thresh > tasmin
        (5.0, 1.0, 3.0),     # tasmin above threshold
    ],
)
def test_degree_days_below_approximation__each_regime_matches_rule(tmax, tmin, tas):
    got = xcc.degree_days_below_approximation(
        tasmax=_three_days(tmax), tasmin=_three_days(tmin), tas=_three_days(tas),
        thresh="0 degC", freq="YS",
    )
    assert float(got.values[0]) == pytest.approx(3 * _dd_oracle(tmax, tmin, tas, 0.0))


def test_degree_days_below_approximation__known_values_per_regime():
    # Hand values: 3.0 (threshold above tasmax), 1.5 (middle), 0.5 (tasmin below), 0 (above).
    got = xcc.degree_days_below_approximation(
        tasmax=_three_days(-1.0), tasmin=_three_days(-5.0), tas=_three_days(-3.0),
        thresh="0 degC", freq="YS",
    )
    assert float(got.values[0]) == pytest.approx(3 * 3.0)
    got = xcc.degree_days_below_approximation(
        tasmax=_three_days(2.0), tasmin=_three_days(-4.0), tas=_three_days(-1.0),
        thresh="0 degC", freq="YS",
    )
    assert float(got.values[0]) == pytest.approx(3 * 1.5)


def test_degree_days_below_approximation__sums_daily_values_over_period():
    tmax = [10.0, 0.0, -5.0, -1.0]
    tmin = [2.0, -4.0, -10.0, -3.0]
    tas = [6.0, -2.0, -7.5, -2.0]
    got = xcc.degree_days_below_approximation(
        tasmax=_daily(tmax), tasmin=_daily(tmin), tas=_daily(tas),
        thresh="0 degC", freq="YS",
    )
    expected = sum(_dd_oracle(a, b, c, 0.0) for a, b, c in zip(tmax, tmin, tas))
    assert float(got.values[0]) == pytest.approx(expected)
    assert expected == pytest.approx(11.5)


def test_degree_days_below_approximation__monthly_resampling_splits_periods():
    time = pd.date_range("2000-01-01", "2000-02-29", freq="D")
    n = time.size
    def da(v):
        return xr.DataArray(np.full(n, v), dims="time", coords={"time": time}, attrs={"units": "degC"})
    got = xcc.degree_days_below_approximation(
        tasmax=da(-1.0), tasmin=da(-5.0), tas=da(-3.0), thresh="0 degC", freq="MS"
    )
    assert got.sizes["time"] == 2
    assert float(got.values[0]) == pytest.approx(3.0 * 31)
    assert float(got.values[1]) == pytest.approx(3.0 * 29)


def test_degree_days_below_approximation__threshold_units_are_converted():
    # 32 degF is 0 degC, so the two calls must agree.
    kwargs = dict(tasmax=_daily([2.0, -1.0, 0.5]), tasmin=_daily([-4.0, -5.0, -1.0]),
                  tas=_daily([-1.0, -3.0, 0.0]), freq="YS")
    a = xcc.degree_days_below_approximation(thresh="0 degC", **kwargs)
    b = xcc.degree_days_below_approximation(thresh="32 degF", **kwargs)
    assert float(a.values[0]) == pytest.approx(float(b.values[0]))


def test_degree_days_below_approximation__agrees_with_mean_only_when_all_below_threshold():
    # When tasmax <= thresh on every day, the result is sum(thresh - tas).
    tas = [-2.0, -3.0, -1.0]
    got = xcc.degree_days_below_approximation(
        tasmax=_daily([-1.0, -2.0, -0.5]), tasmin=_daily([-4.0, -5.0, -2.0]),
        tas=_daily(tas), thresh="0 degC", freq="YS",
    )
    assert float(got.values[0]) == pytest.approx(sum(0.0 - t for t in tas))
