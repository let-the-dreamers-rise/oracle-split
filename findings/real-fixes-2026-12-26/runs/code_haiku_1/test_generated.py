"""Unit tests for 13 functions from third-party packages in /tmp/rf/venv.

Known library defects are recorded as ``xfail(strict=True)`` tests: the suite
stays green, the reason string says what is wrong, and a fix will show up as
XPASS (a failure) so the marker can be removed. Run with ``-rx`` to list them.
"""

import numpy as np
import pandas as pd
import pytest
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import xarray as xr  # noqa: E402
from scipy import special  # noqa: E402
from scipy.stats import hypergeom, invwishart, yulesimon  # noqa: E402
from scipy.special import digamma, multigammaln  # noqa: E402

import scoringrules as sr  # noqa: E402
from skbio.diversity.alpha import chao1, chao1_ci  # noqa: E402
from chemicals.utils import mixing_power  # noqa: E402
import scikit_posthocs as sp  # noqa: E402
from sktime.performance_metrics.forecasting import MeanSquaredLogError  # noqa: E402
from mne.time_frequency import psd_array_multitaper  # noqa: E402
from numpyro.distributions.util import cholesky_update  # noqa: E402
from riskfolio import owa_cvrg_scenarios  # noqa: E402
from xclim.compute import degree_days_below_approximation  # noqa: E402

RNG = np.random.default_rng(12345)

KNOWN_WIS_MEDIAN = (
    "weighted_interval_score uses w_median * median instead of "
    "w_median * |obs - median| (scoringrules 0.12.0)"
)


# ---------------------------------------------------------------------------
# weighted_interval_score
# ---------------------------------------------------------------------------

def test_weighted_interval_score__single_interval_hand_computed():
    # IS = width (obs inside) = 2; median term zeroed with w_median=0.
    # WIS = (0 + 0.25 * 2) / (1 + 0.5) = 1/3
    score = sr.weighted_interval_score(
        1.0, 0.5, np.array([0.0]), np.array([2.0]), np.array([0.5]), w_median=0.0
    )
    assert np.isclose(score, 1 / 3)


def test_weighted_interval_score__two_intervals_hand_computed():
    # obs=3 inside both PIs: IS1 = 3 (alpha .5), IS2 = 6 (alpha .2)
    # WIS = (0.25*3 + 0.1*6) / 2.5 = 0.54, median term zeroed.
    score = sr.weighted_interval_score(
        3.0,
        2.5,
        np.array([1.0, 0.0]),
        np.array([4.0, 6.0]),
        np.array([0.5, 0.2]),
        w_median=0.0,
    )
    assert np.isclose(score, 0.54)


def test_weighted_interval_score__penalty_above_upper_bound():
    # obs=3 above upper=2: IS = width 2 + (2/0.5) * (3 - 2) = 6; WIS = 0.25*6/1.5
    score = sr.weighted_interval_score(
        3.0, 1.0, np.array([0.0]), np.array([2.0]), np.array([0.5]), w_median=0.0
    )
    assert np.isclose(score, 0.25 * 6 / 1.5)


def test_weighted_interval_score__penalty_below_lower_bound():
    # obs=-1 below lower=0: IS = width 2 + (2/0.5) * (0 - (-1)) = 6
    score = sr.weighted_interval_score(
        -1.0, 1.0, np.array([0.0]), np.array([2.0]), np.array([0.5]), w_median=0.0
    )
    assert np.isclose(score, 0.25 * 6 / 1.5)


def test_weighted_interval_score__default_interval_weight_is_alpha_over_two():
    # The source defaults w_alpha to alpha / 2 (the docstring says 2 / alpha).
    args = (
        3.0,
        2.5,
        np.array([1.0, 0.0]),
        np.array([4.0, 6.0]),
        np.array([0.5, 0.2]),
    )
    default = sr.weighted_interval_score(*args, w_median=0.0)
    explicit = sr.weighted_interval_score(
        *args, w_median=0.0, w_alpha=np.array([0.25, 0.1])
    )
    assert np.isclose(default, explicit)


def test_weighted_interval_score__vectorised_matches_scalar_calls():
    obs = np.array([0.5, 3.0, 7.0])
    lower = np.array([[0.0, -1.0]] * 3)
    upper = np.array([[1.0, 4.0]] * 3)
    alpha = np.array([0.5, 0.2])
    vec = sr.weighted_interval_score(obs, np.zeros(3), lower, upper, alpha, w_median=0.0)
    scalar = [
        sr.weighted_interval_score(
            o, 0.0, lower[i], upper[i], alpha, w_median=0.0
        )
        for i, o in enumerate(obs)
    ]
    assert np.allclose(vec, scalar)


def test_weighted_interval_score__nonnegative_for_random_inputs():
    obs = RNG.normal(size=50)
    lower = RNG.normal(-1, 0.5, size=(50, 2))
    upper = lower + RNG.uniform(0.1, 2.0, size=(50, 2))
    score = sr.weighted_interval_score(
        obs, np.mean(lower, axis=1), lower, upper, np.array([0.5, 0.2]), w_median=0.0
    )
    assert np.all(score >= 0)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=KNOWN_WIS_MEDIAN)
def test_weighted_interval_score__median_term_uses_absolute_error():
    # Same case as the two-interval test, now with the default median weight.
    # Correct: (0.5*|3-2.5| + 0.25*3 + 0.1*6) / 2.5 = 0.64
    score = sr.weighted_interval_score(
        3.0,
        2.5,
        np.array([1.0, 0.0]),
        np.array([4.0, 6.0]),
        np.array([0.5, 0.2]),
    )
    assert np.isclose(score, 0.64)


# ---------------------------------------------------------------------------
# error_spread_score
# ---------------------------------------------------------------------------

def test_error_spread_score__symmetric_ensemble_hand_computed():
    # fct=[0,1,2]: mean 1, s=1, skewness term g=0.
    # score = (s^2 - e^2 - e*s*g)^2 with e = mean - obs
    obs = np.array([1.0, 3.0, 0.0])
    fct = np.array([[0.0, 1.0, 2.0]] * 3)
    scores = sr.error_spread_score(obs, fct)
    assert np.allclose(scores, [0.0 + 1.0, 9.0, 0.0])


def test_error_spread_score__skewed_ensemble_hand_computed():
    # fct=[0,0,3]: mean 1, s^2=3, g=1/sqrt(3), s*g=1
    obs = np.array([1.0, 2.0, 0.0])
    fct = np.array([[0.0, 0.0, 3.0]] * 3)
    scores = sr.error_spread_score(obs, fct)
    assert np.allclose(scores, [9.0, 9.0, 1.0])


def test_error_spread_score__ensemble_axis_argument():
    obs = RNG.normal(size=4)
    fct = RNG.normal(size=(4, 6))
    a = sr.error_spread_score(obs, fct, m_axis=-1)
    b = sr.error_spread_score(obs, fct.T, m_axis=0)
    assert np.allclose(a, b)


def test_error_spread_score__output_shape_and_nonnegative():
    obs = RNG.normal(size=(3, 5))
    fct = RNG.normal(size=(3, 5, 10))
    scores = sr.error_spread_score(obs, fct)
    assert scores.shape == (3, 5)
    assert np.all(scores >= 0)


# ---------------------------------------------------------------------------
# crps_hypergeometric
# ---------------------------------------------------------------------------

def _crps_hypergeometric_energy_form(y, m, n, k):
    """CRPS = E|X - y| - 0.5 E|X - X'| for X ~ Hypergeometric(M=m+n, n=m, N=k)."""
    total = m + n
    xs = np.arange(0, total + 1)
    pmf = hypergeom.pmf(xs, total, m, k)
    term_obs = np.sum(pmf * np.abs(xs - y))
    term_pairs = 0.5 * np.sum(np.outer(pmf, pmf) * np.abs(xs[:, None] - xs[None, :]))
    return term_obs - term_pairs


# Combinations where min(m, k) <= n, so the library's sum over x = 0..n covers the support.
CRPS_COMBOS_FULL_SUPPORT = [(7, 13, 12), (2, 4, 2), (1, 1, 1), (2, 4, 0), (4, 6, 10), (3, 5, 4)]
# Combinations where min(m, k) > n: the library sum stops at x = n and drops mass.
CRPS_COMBOS_TRUNCATED = [(3, 2, 4), (10, 5, 8)]
KNOWN_CRPS_TRUNCATION = (
    "crps_hypergeometric sums only x = 0..n (n = failures), so it drops support "
    "values above n when min(m, k) > n (scoringrules 0.12.0)"
)


@pytest.mark.parametrize("m,n,k", CRPS_COMBOS_FULL_SUPPORT)
@pytest.mark.parametrize("y", [-2, 0, 2, 5, 9])
def test_crps_hypergeometric__matches_energy_form(m, n, k, y):
    expected = _crps_hypergeometric_energy_form(y, m, n, k)
    assert np.isclose(sr.crps_hypergeometric(y, m, n, k), expected)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=KNOWN_CRPS_TRUNCATION)
@pytest.mark.parametrize("m,n,k", CRPS_COMBOS_TRUNCATED)
@pytest.mark.parametrize("y", [0, 2, 5])
def test_crps_hypergeometric__matches_energy_form_when_support_exceeds_n(m, n, k, y):
    expected = _crps_hypergeometric_energy_form(y, m, n, k)
    assert np.isclose(sr.crps_hypergeometric(y, m, n, k), expected)


def test_crps_hypergeometric__docstring_example_value():
    assert np.isclose(sr.crps_hypergeometric(5, 7, 13, 12), 0.44697415547610597)


def test_crps_hypergeometric__point_mass_when_no_successes():
    # m=0: distribution is a point mass at 0, so CRPS = |y|
    assert np.isclose(sr.crps_hypergeometric(2.0, 0, 5, 3), 2.0)
    assert np.isclose(sr.crps_hypergeometric(0.0, 0, 5, 3), 0.0)


def test_crps_hypergeometric__point_mass_when_all_drawn():
    # k=m+n: every item is drawn, so the variable is always m; CRPS = |y-m|
    assert np.isclose(sr.crps_hypergeometric(2.0, 3, 4, 7), 1.0)


def test_crps_hypergeometric__vectorised_matches_scalar():
    ys = np.array([0, 1, 2])
    vec = sr.crps_hypergeometric(ys, 3, 2, 2)
    scalar = [sr.crps_hypergeometric(y, 3, 2, 2) for y in ys]
    assert np.allclose(vec, scalar)


# ---------------------------------------------------------------------------
# chao1_ci
# ---------------------------------------------------------------------------

COUNTS_WITH_SINGLETONS = np.array([1, 1, 2, 0, 3, 0, 5, 7, 1])  # S_obs=7, F1=3, F2=1


def test_chao1_ci__point_estimate_bias_corrected_hand_computed():
    # S + F1(F1-1)/(2(F2+1)) = 7 + 3*2/4 = 8.5
    assert np.isclose(chao1(COUNTS_WITH_SINGLETONS), 8.5)


def test_chao1_ci__point_estimate_uncorrected_hand_computed():
    # S + F1^2/(2 F2) = 7 + 9/2 = 11.5
    assert np.isclose(chao1(COUNTS_WITH_SINGLETONS, bias_corrected=False), 11.5)


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__interval_contains_point_estimate(bias_corrected):
    lower, upper = chao1_ci(COUNTS_WITH_SINGLETONS, bias_corrected=bias_corrected)
    point = chao1(COUNTS_WITH_SINGLETONS, bias_corrected=bias_corrected)
    assert lower <= point <= upper


@pytest.mark.parametrize("bias_corrected", [True, False])
def test_chao1_ci__lower_bound_not_below_observed_richness(bias_corrected):
    lower, _ = chao1_ci(COUNTS_WITH_SINGLETONS, bias_corrected=bias_corrected)
    assert lower >= 7


def test_chao1_ci__bias_correction_changes_interval():
    corrected = chao1_ci(COUNTS_WITH_SINGLETONS, bias_corrected=True)
    uncorrected = chao1_ci(COUNTS_WITH_SINGLETONS, bias_corrected=False)
    assert not np.allclose(corrected, uncorrected)


def test_chao1_ci__larger_zscore_gives_wider_interval():
    narrow = chao1_ci(COUNTS_WITH_SINGLETONS, zscore=1.0)
    wide = chao1_ci(COUNTS_WITH_SINGLETONS, zscore=3.0)
    assert wide[0] <= narrow[0] and wide[1] >= narrow[1]


def test_chao1_ci__no_singletons_returns_observed_lower_bound():
    counts = np.array([2, 3, 0, 4])  # S_obs=3, no singletons
    lower, upper = chao1_ci(counts)
    assert np.isclose(lower, 3)
    assert upper > 3


# ---------------------------------------------------------------------------
# mixing_power
# ---------------------------------------------------------------------------

FRACS = [0.5, 0.5]
PROPS = [1.0, 2.0]


def test_mixing_power__r_minus_one_is_harmonic_mean():
    # 1 / (0.5/1 + 0.5/2) = 4/3
    assert np.isclose(mixing_power(FRACS, PROPS, -1), 4 / 3)


def test_mixing_power__r_one_is_arithmetic_mean():
    assert np.isclose(mixing_power(FRACS, PROPS, 1), 1.5)


def test_mixing_power__r_two_hand_computed():
    assert np.isclose(mixing_power(FRACS, PROPS, 2), np.sqrt(2.5))


def test_mixing_power__r_three_hand_computed():
    assert np.isclose(mixing_power(FRACS, PROPS, 3), 4.5 ** (1 / 3))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="mixing_power r == 1.5 branch sums props**2 instead of props**1.5 "
    "(chemicals 1.5.2)",
)
def test_mixing_power__r_one_and_half_matches_generic_formula():
    expected = (0.5 * 1.0**1.5 + 0.5 * 2.0**1.5) ** (1 / 1.5)
    assert np.isclose(mixing_power(FRACS, PROPS, 1.5), expected)


def test_mixing_power__equal_properties_return_that_property():
    for r in [-1, 1, 2, 3]:
        assert np.isclose(mixing_power([0.2, 0.3, 0.5], [4.0, 4.0, 4.0], r), 4.0)


def test_mixing_power__single_component_returns_its_property():
    for r in [-1, 1, 2, 3]:
        assert np.isclose(mixing_power([1.0], [2.5], r), 2.5)


# ---------------------------------------------------------------------------
# osrt (Hayter one-sided studentised range test)
# ---------------------------------------------------------------------------

INCREASING = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]
DECREASING = [[11, 12, 13, 14, 15], [6, 7, 8, 9, 10], [1, 2, 3, 4, 5]]


def test_osrt__increasing_means_hand_computed_statistic():
    # group means 3, 8, 13; pooled sigma^2 = 30/12; A = sigma/sqrt(2)*sqrt(2/5)
    # max standardised difference = 10 / sqrt(0.5) = 14.142...
    p, stat, df = sp.test_osrt(INCREASING)
    assert np.isclose(stat, 10 / np.sqrt(0.5))
    assert df == 12


def test_osrt__increasing_means_give_small_p_value():
    p, _, _ = sp.test_osrt(INCREASING)
    assert p < 0.01


def test_osrt__equal_means_give_p_value_one():
    groups = [[1.0, 2.0, 3.0], [0.0, 2.0, 4.0], [1.0, 2.0, 3.0]]
    p, stat, _ = sp.test_osrt(groups)
    assert np.isclose(stat, 0.0)
    assert np.isclose(p, 1.0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="test_osrt takes np.abs of the pairwise differences, so it is "
    "two-sided and ignores the ordered alternative (scikit-posthocs 0.18.0)",
)
def test_osrt__decreasing_means_do_not_support_increasing_alternative():
    p, _, _ = sp.test_osrt(DECREASING)
    assert p > 0.5


def test_osrt__dataframe_input_matches_list_input():
    df = pd.DataFrame(
        {
            "values": [v for g in INCREASING for v in g],
            "groups": [i for i, g in enumerate(INCREASING) for _ in g],
        }
    )
    p_list, stat_list, df_list = sp.test_osrt(INCREASING)
    p_df, stat_df, df_df = sp.test_osrt(df, val_col="values", group_col="groups")
    assert np.isclose(stat_list, stat_df)
    assert np.isclose(p_list, p_df)
    assert df_list == df_df


# ---------------------------------------------------------------------------
# invwishart_entropy (scipy.stats.invwishart.entropy)
# ---------------------------------------------------------------------------

def _inverse_gamma_entropy(df, scale):
    """Entropy of IG(a, b) with a=df/2, b=scale/2 (the 1-D inverse Wishart)."""
    a = df / 2
    b = scale / 2
    return a + np.log(b * special.gamma(a)) - (1 + a) * digamma(a)


def _invwishart_entropy_closed_form(df, scale):
    """Entropy from E[log|W|] for W = X^-1 ~ Wishart(df, scale^-1)."""
    p = scale.shape[0]
    _, logdet = np.linalg.slogdet(scale)
    psi_p = sum(digamma((df - i + 1) / 2) for i in range(1, p + 1))
    return (
        (p + 1) / 2 * logdet
        - p * (p + 1) / 2 * np.log(2)
        + multigammaln(df / 2, p)
        - (df + p + 1) / 2 * psi_p
        + df * p / 2
    )


@pytest.mark.parametrize("df,scale", [(7.0, 2.0), (4.5, 0.5)])
def test_invwishart_entropy__dimension_one_matches_inverse_gamma(df, scale):
    got = invwishart.entropy(df, np.array([[scale]]))
    assert np.isclose(got, _inverse_gamma_entropy(df, scale))


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_invwishart_entropy__scaling_adds_jacobian_term(dim):
    # If X ~ IW(df, S) then cX ~ IW(df, cS), and the entropy shifts by
    # dim(dim+1)/2 * log(c).
    scale = np.eye(dim) * 1.5 + 0.2 * (np.ones((dim, dim)) - np.eye(dim))
    c = 3.0
    shift = invwishart.entropy(6, c * scale) - invwishart.entropy(6, scale)
    assert np.isclose(shift, dim * (dim + 1) / 2 * np.log(c))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="scipy.stats.invwishart.entropy disagrees with its own logpdf for "
    "dim >= 2 (scipy 1.18.1); the dim-1 case is correct",
)
@pytest.mark.parametrize("dim,df", [(2, 5), (3, 6), (3, 9)])
def test_invwishart_entropy__matches_closed_form_for_dims_two_and_three(dim, df):
    scale = np.eye(dim) * 1.3 + 0.3 * (np.ones((dim, dim)) - np.eye(dim))
    expected = _invwishart_entropy_closed_form(df, scale)
    assert np.isclose(invwishart.entropy(df, scale), expected, atol=1e-8)


# ---------------------------------------------------------------------------
# yulesimon_cdf (scipy.stats.yulesimon.cdf)
# ---------------------------------------------------------------------------

def _yulesimon_pmf(k, alpha):
    return alpha * special.beta(k, alpha + 1)


@pytest.mark.parametrize("alpha", [0.8, 1.5, 3.0])
def test_yulesimon_cdf__integer_x_matches_summed_pmf(alpha):
    for k in range(0, 6):
        expected = sum(_yulesimon_pmf(j, alpha) for j in range(1, k + 1))
        assert np.isclose(yulesimon.cdf(k, alpha), expected)


def test_yulesimon_cdf__hand_computed_values_alpha_one_and_half():
    assert np.isclose(yulesimon.cdf(0, 1.5), 0.0)
    assert np.isclose(yulesimon.cdf(1, 1.5), 0.6)  # pmf(1) = alpha/(alpha+1)
    # pmf(2) = alpha * B(2, alpha+1), so F(2) = 0.6 + pmf(2) = 0.7714...
    assert np.isclose(yulesimon.cdf(2, 1.5), 0.6 + 1.5 * special.beta(2, 2.5))
    assert np.isclose(yulesimon.cdf(2, 1.5), 27 / 35)


def test_yulesimon_cdf__nondecreasing_and_bounded_on_integer_grid():
    values = yulesimon.cdf(np.arange(0, 50), 2.0)
    assert np.all(np.diff(values) >= 0)
    assert values[0] == 0.0
    assert 0.0 <= values.min() and values.max() <= 1.0


def test_yulesimon_cdf__non_integer_x_values_are_between_neighbours():
    # Whatever the convention, a CDF at 1.5 must lie between F(1) and F(2).
    f1, f2 = yulesimon.cdf(1, 1.5), yulesimon.cdf(2, 1.5)
    f15 = yulesimon.cdf(1.5, 1.5)
    assert f1 <= f15 <= f2


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="yulesimon._cdf is overridden without flooring x, so the CDF is not a "
    "step function: cdf(1.5) is about 0.705, not cdf(1) = 0.6 (scipy 1.18.1)",
)
@pytest.mark.parametrize("x", [1.5, 2.7])
def test_yulesimon_cdf__non_integer_x_equals_floor(x):
    alpha = 1.5
    assert np.isclose(yulesimon.cdf(x, alpha), yulesimon.cdf(np.floor(x), alpha))


# ---------------------------------------------------------------------------
# mean_squared_log_error (sktime MeanSquaredLogError)
# ---------------------------------------------------------------------------

Y_TRUE = np.array([1.0, 2.0, 3.0])
Y_PRED = np.array([1.5, 2.0, 2.5])


def _msle_reference(y, p):
    return np.mean((np.log1p(y) - np.log1p(p)) ** 2)


def test_mean_squared_log_error__square_root_false_matches_reference():
    got = MeanSquaredLogError(square_root=False).evaluate(Y_TRUE, Y_PRED)
    assert np.isclose(got, _msle_reference(Y_TRUE, Y_PRED))


def test_mean_squared_log_error__perfect_prediction_is_zero():
    assert np.isclose(MeanSquaredLogError().evaluate(Y_TRUE, Y_TRUE), 0.0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="MeanSquaredLogError ignores square_root: _evaluate_by_index never "
    "takes a square root (sktime 1.3.0), so RMSLE equals MSLE",
)
def test_mean_squared_log_error__square_root_true_returns_rmsle():
    got = MeanSquaredLogError(square_root=True).evaluate(Y_TRUE, Y_PRED)
    assert np.isclose(got, np.sqrt(_msle_reference(Y_TRUE, Y_PRED)))


# ---------------------------------------------------------------------------
# psd_array_multitaper (mne)
# ---------------------------------------------------------------------------

SFREQ = 200.0
_T = np.arange(1000) / SFREQ
SINE_10HZ = (np.sin(2 * np.pi * 10 * _T) + 0.01 * RNG.standard_normal(1000))[None, :]
NOISE = RNG.standard_normal((2, 4000))


def test_psd_array_multitaper__power_output_shape_and_nonnegative():
    psd, freqs = psd_array_multitaper(NOISE, SFREQ, verbose=False)
    assert psd.shape == (2, freqs.size)
    assert np.all(psd >= 0)


def test_psd_array_multitaper__power_peak_at_sinusoid_frequency():
    psd, freqs = psd_array_multitaper(SINE_10HZ, SFREQ, verbose=False)
    assert np.isclose(freqs[psd[0].argmax()], 10.0, atol=0.5)


def test_psd_array_multitaper__complex_output_shape_and_dtype():
    coef, freqs, weights = psd_array_multitaper(
        NOISE, SFREQ, output="complex", verbose=False
    )
    assert np.iscomplexobj(coef)
    assert coef.shape[0] == 2 and coef.shape[2] == freqs.size
    assert coef.shape[1] == weights.shape[1]


def test_psd_array_multitaper__complex_output_peak_matches_power_peak():
    power, freqs = psd_array_multitaper(SINE_10HZ, SFREQ, verbose=False)
    coef, f2, weights = psd_array_multitaper(
        SINE_10HZ, SFREQ, output="complex", verbose=False
    )
    weighted = (np.abs(coef[0]) ** 2 * weights[0] ** 2).sum(axis=0)
    assert np.allclose(f2, freqs)
    assert freqs[weighted.argmax()] == freqs[power[0].argmax()]


def test_psd_array_multitaper__power_is_constant_multiple_of_weighted_complex():
    coef, freqs, weights = psd_array_multitaper(
        SINE_10HZ, SFREQ, output="complex", normalization="length", verbose=False
    )
    power, _ = psd_array_multitaper(
        SINE_10HZ, SFREQ, normalization="length", verbose=False
    )
    weighted = (np.abs(coef[0]) ** 2 * weights[0] ** 2).sum(axis=0) / (weights[0] ** 2).sum()
    ratio = power[0] / weighted
    # One-sided spectrum: the ratio is the same constant at every frequency.
    assert np.allclose(ratio, ratio[0], rtol=1e-9)


@pytest.mark.parametrize("output", ["power", "complex"])
def test_psd_array_multitaper__full_normalization_divides_by_sfreq(output):
    kwargs = dict(verbose=False, output=output)
    # power returns (psd, freqs); complex returns (coef, freqs, weights)
    length = psd_array_multitaper(NOISE, SFREQ, normalization="length", **kwargs)[0]
    full = psd_array_multitaper(NOISE, SFREQ, normalization="full", **kwargs)[0]
    assert np.allclose(full, length / SFREQ)


def test_psd_array_multitaper__full_normalization_integrates_to_variance():
    x = RNG.standard_normal((1, 20000))
    psd, freqs = psd_array_multitaper(x, 1000.0, normalization="full", verbose=False)
    total_power = np.sum(psd[0]) * (freqs[1] - freqs[0])
    assert np.isclose(total_power, np.var(x), rtol=0.05)


# ---------------------------------------------------------------------------
# cholesky_update (numpyro)
# ---------------------------------------------------------------------------

L2 = np.linalg.cholesky(np.array([[2.0, 0.5], [0.5, 1.0]]))
X2 = np.array([0.3, -0.7])
_A3 = RNG.standard_normal((3, 3))
L3 = np.linalg.cholesky(_A3 @ _A3.T + 3 * np.eye(3))
X3 = RNG.standard_normal(3)


def _cu(L, x, coef):
    return np.array(cholesky_update(jnp.array(L), jnp.array(x), coef))


def test_cholesky_update__zero_vector_returns_original_factor():
    assert np.allclose(_cu(L2, np.zeros(2), 1.0), L2)
    assert np.allclose(_cu(L3, np.zeros(3), 2.0), L3)


def test_cholesky_update__zero_coefficient_returns_original_factor():
    assert np.allclose(_cu(L2, X2, 0.0), L2)
    assert np.allclose(_cu(L3, X3, 0.0), L3)


def test_cholesky_update__one_by_one_matches_scalar_formula():
    # 1x1: sqrt(l^2 + coef * x^2)
    L = np.array([[1.5]])
    x = np.array([0.7])
    got = _cu(L, x, 2.0)
    assert np.isclose(got[0, 0], np.sqrt(1.5**2 + 2.0 * 0.7**2))


def test_cholesky_update__output_is_lower_triangular():
    out = _cu(L3, X3, 1.0)
    assert np.allclose(np.triu(out, k=1), 0.0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="numpyro cholesky_update never updates its scalar b (b = gamma / Dj_new "
    "is always b), so the factor is wrong for non-zero x in dim >= 2 (numpyro 0.22.0)",
)
@pytest.mark.parametrize("coef", [0.5, 1.0, 2.0])
def test_cholesky_update__two_by_two_reconstructs_updated_matrix(coef):
    out = _cu(L2, X2, coef)
    target = L2 @ L2.T + coef * np.outer(X2, X2)
    assert np.allclose(out @ out.T, target, atol=1e-9)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="same defect as the 2x2 case: updated factor is wrong for dim 3",
)
@pytest.mark.parametrize("coef", [0.25, 1.0, 3.0])
def test_cholesky_update__three_by_three_reconstructs_updated_matrix(coef):
    out = _cu(L3, X3, coef)
    target = L3 @ L3.T + coef * np.outer(X3, X3)
    assert np.allclose(out @ out.T, target, atol=1e-9)


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios (riskfolio)
# ---------------------------------------------------------------------------

# Returns are given in ascending order so the weight vector lines up with them.
RET_SORTED = np.array([-0.05, -0.02, 0.01, 0.02, 0.03])


def test_owa_cvrg_scenarios__equal_probabilities_hand_computed():
    probs = np.ones(5) / 5
    w = owa_cvrg_scenarios(RET_SORTED, probs, alpha=0.2)
    assert np.allclose(w.ravel(), [-1.0, 0.0, 0.0, 0.0, 1.0])


def test_owa_cvrg_scenarios__unequal_probabilities_hand_computed():
    # cumulative probs 0.2, 0.4, 0.5, 0.7, 1.0
    # alpha=0.2 -> losses weights [-1, 0, 0, 0, 0]
    # beta=0.4  -> gains weights reversed [0, 0, 0, -0.5, -0.5]
    probs = np.array([0.2, 0.2, 0.1, 0.2, 0.3])
    w = owa_cvrg_scenarios(RET_SORTED, probs, alpha=0.2, beta=0.4)
    assert np.allclose(w.ravel(), [-1.0, 0.0, 0.0, 0.5, 0.5])


def test_owa_cvrg_scenarios__equal_alpha_and_beta_is_antisymmetric():
    probs = np.array([0.1, 0.2, 0.3, 0.2, 0.2])
    w = owa_cvrg_scenarios(RET_SORTED, probs, alpha=0.3).ravel()
    assert np.allclose(w + w[::-1], 0.0)
    assert np.isclose(w.sum(), 0.0)


def test_owa_cvrg_scenarios__default_beta_equals_alpha():
    probs = np.ones(5) / 5
    a = owa_cvrg_scenarios(RET_SORTED, probs, alpha=0.2)
    b = owa_cvrg_scenarios(RET_SORTED, probs, alpha=0.2, beta=0.2)
    assert np.allclose(a, b)


def test_owa_cvrg_scenarios__probabilities_not_summing_to_one_raise():
    with pytest.raises(ValueError):
        owa_cvrg_scenarios(RET_SORTED, np.ones(5) / 10, alpha=0.2)


# ---------------------------------------------------------------------------
# degree_days_below_approximation (xclim)
# ---------------------------------------------------------------------------

_TIME = pd.date_range("2000-01-01", periods=1, freq="D")


def _da(values, units):
    values = np.asarray(values, dtype=float)
    return xr.DataArray(
        values,
        coords={"time": pd.date_range("2000-01-01", periods=values.size)},
        dims="time",
        attrs={"units": units},
    )


def _dd(tasmax, tasmin, tas, thresh, units):
    """Degree days for one day, repeated over 3 identical days (xclim needs >= 3 dates).

    Each day contributes the same amount, so the seasonal total is divided by 3.
    """
    repeat = lambda v: [v, v, v]  # noqa: E731
    out = degree_days_below_approximation(
        _da(repeat(tasmax), units),
        _da(repeat(tasmin), units),
        _da(repeat(tas), units),
        thresh,
        "YS",
    )
    return out.values[0] / 3


def test_degree_days_below_approximation__branch_threshold_above_tasmax():
    # thresh > tasmax: contribution is thresh - tas = 0 - (-3.5)
    assert np.isclose(_dd(-1.0, -6.0, -3.5, "0 degC", "degC"), 3.5)


def test_degree_days_below_approximation__branch_tasmax_above_thresh_above_tas():
    # tasmax >= thresh > tas: (thresh - tasmin)/2 - (tasmax - thresh)/4
    assert np.isclose(_dd(2.0, -3.0, -0.5, "0 degC", "degC"), 1.5 - 0.5)


def test_degree_days_below_approximation__branch_tas_above_thresh_above_tasmin():
    # tas >= thresh > tasmin: (thresh - tasmin)/4 = (0 + 2)/4
    assert np.isclose(_dd(3.0, -2.0, 1.0, "0 degC", "degC"), 0.5)


def test_degree_days_below_approximation__branch_tasmin_above_thresh_is_zero():
    assert np.isclose(_dd(5.0, 1.0, 3.0, "0 degC", "degC"), 0.0)


def test_degree_days_below_approximation__same_units_celsius_sum_over_days():
    tasmax = _da([2.0, -1.0, 5.0], "degC")
    tasmin = _da([-3.0, -6.0, 1.0], "degC")
    tas = _da([-0.5, -3.5, 3.0], "degC")
    out = degree_days_below_approximation(tasmax, tasmin, tas, "0 degC", "YS")
    # day contributions 1.0 + 3.5 + 0.0
    assert np.isclose(out.values[0], 4.5)


def test_degree_days_below_approximation__same_units_kelvin_with_kelvin_threshold():
    # Same three days as the Celsius sum test, converted to kelvin
    tasmax = _da([275.15, 272.15, 278.15], "K")
    tasmin = _da([270.15, 267.15, 274.15], "K")
    tas = _da([272.65, 269.65, 276.15], "K")
    out = degree_days_below_approximation(tasmax, tasmin, tas, "273.15 K", "YS")
    assert np.isclose(out.values[0], 1.0 + 3.5)


def test_degree_days_below_approximation__threshold_in_fahrenheit_matches_celsius():
    assert np.isclose(
        _dd(2.0, -3.0, -0.5, "32 degF", "degC"),
        _dd(2.0, -3.0, -0.5, "0 degC", "degC"),
    )


def test_degree_days_below_approximation__fahrenheit_data_gives_fahrenheit_degree_days():
    # 1 degC-day = 1.8 degF-day for the same physical quantity
    f = lambda c: c * 9 / 5 + 32  # noqa: E731
    out = _dd(f(2.0), f(-3.0), f(-0.5), "32 degF", "degF")
    assert np.isclose(out, 1.0 * 1.8)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="xclim does not convert mixed-unit inputs: tasmax in K with tasmin and "
    "tas in degC gives 820.45 instead of 1.0 for this day (xclim 1.0.0)",
)
def test_degree_days_below_approximation__mixed_units_match_single_unit():
    # Same three days as the Celsius sum test, with tasmax given in kelvin.
    tasmax_k = _da([2.0 + 273.15, -1.0 + 273.15, 5.0 + 273.15], "K")
    tasmin_c = _da([-3.0, -6.0, 1.0], "degC")
    tas_c = _da([-0.5, -3.5, 3.0], "degC")
    out = degree_days_below_approximation(tasmax_k, tasmin_c, tas_c, "0 degC", "YS")
    assert np.isclose(out.values[0], 4.5)
