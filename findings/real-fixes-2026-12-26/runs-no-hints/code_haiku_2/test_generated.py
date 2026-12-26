"""Generated unit tests for thirteen functions from scientific Python packages.

Run with:
    cd /tmp/v/a12 && /tmp/rf/venv/bin/python -m pytest test_generated.py

Known defects found while writing these tests are encoded as strict xfails
(reason given on each), so the suite stays green but flags them if they get fixed.
"""

import itertools
import math

import numpy as np
import pandas as pd
import pytest
import scikit_posthocs as sp
import scoringrules as sr
import xarray as xr
from scipy.stats import hypergeom, invgamma, invwishart, studentized_range, yulesimon
from skbio.diversity.alpha import chao1, chao1_ci
from chemicals.utils import mixing_power
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
from riskfolio import owa_cvrg_scenarios
from xclim.compute import degree_days_below_approximation


# ---------------------------------------------------------------------------
# weighted_interval_score  (scoringrules.weighted_interval_score)
# ---------------------------------------------------------------------------

def _is_reference(obs, lower, upper, alpha):
    """Interval score of Gneiting & Raftery as documented in scoringrules."""
    width = upper - lower
    below = max(lower - obs, 0.0)
    above = max(obs - upper, 0.0)
    return width + (2 / alpha) * below + (2 / alpha) * above


def test_weighted_interval_score__single_interval_inside_matches_formula():
    # median 0 so the median term vanishes; one 80% interval [0, 2] containing obs=1
    alpha = np.array([0.2])
    got = sr.weighted_interval_score(1.0, 0.0, np.array([0.0]), np.array([2.0]), alpha)
    expected = (0.5 * 0.0 + (alpha[0] / 2) * _is_reference(1.0, 0.0, 2.0, 0.2)) / 1.5
    assert got == pytest.approx(expected)


def test_weighted_interval_score__penalises_observation_above_interval():
    alpha = np.array([0.2])
    got = sr.weighted_interval_score(3.0, 0.0, np.array([0.0]), np.array([2.0]), alpha)
    # IS = 2 + (2/0.2) * (3 - 2) = 12, weight alpha/2 = 0.1, divisor K + 1/2 = 1.5
    assert got == pytest.approx(0.1 * 12.0 / 1.5)


def test_weighted_interval_score__penalises_observation_below_interval():
    alpha = np.array([0.2])
    got = sr.weighted_interval_score(-1.0, 0.0, np.array([0.0]), np.array([2.0]), alpha)
    # IS = 2 + (2/0.2) * (0 - (-1)) = 12
    assert got == pytest.approx(0.1 * 12.0 / 1.5)


def test_weighted_interval_score__larger_interval_never_scores_better_when_both_cover():
    alpha = np.array([0.2])
    narrow = sr.weighted_interval_score(1.0, 0.0, np.array([0.5]), np.array([1.5]), alpha)
    wide = sr.weighted_interval_score(1.0, 0.0, np.array([0.0]), np.array([3.0]), alpha)
    assert narrow < wide


def test_weighted_interval_score__two_intervals_average_over_k_plus_half():
    alpha = np.array([0.2, 0.5])
    lower = np.array([0.0, 0.5])
    upper = np.array([2.0, 1.5])
    got = sr.weighted_interval_score(1.0, 0.0, lower, upper, alpha)
    w_alpha = alpha / 2
    total = sum(w * _is_reference(1.0, l, u, a) for w, l, u, a in zip(w_alpha, lower, upper, alpha))
    assert got == pytest.approx(total / (2 + 0.5))


def test_weighted_interval_score__explicit_weights_are_used():
    alpha = np.array([0.2])
    got = sr.weighted_interval_score(
        1.0, 0.0, np.array([0.0]), np.array([2.0]), alpha,
        w_median=0.0, w_alpha=np.array([1.0]),
    )
    assert got == pytest.approx(_is_reference(1.0, 0.0, 2.0, 0.2) / 1.5)


@pytest.mark.xfail(
    strict=True,
    reason="Defect: the median term is w_median * median, not w_median * |obs - median| "
           "as documented. A perfect forecast (obs=median=1, zero-width interval) scores 1/3.",
)
def test_weighted_interval_score__perfect_forecast_scores_zero():
    alpha = np.array([0.2])
    got = sr.weighted_interval_score(1.0, 1.0, np.array([1.0]), np.array([1.0]), alpha)
    assert got == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# error_spread_score  (scoringrules.error_spread_score)
# ---------------------------------------------------------------------------

def _ess_reference(obs, fct):
    fct = np.asarray(fct, dtype=float)
    M = fct.shape[-1]
    m = fct.mean(axis=-1)
    s = np.sqrt(((fct - m[..., None]) ** 2).sum(axis=-1) / (M - 1))
    g = (((fct - m[..., None]) / s[..., None]) ** 3).sum(axis=-1) / ((M - 1) * (M - 2))
    e = m - obs
    return (s**2 - e**2 - e * s * g) ** 2


def test_error_spread_score__matches_closed_form_for_three_members():
    fct = np.array([[0.0, 1.0, 2.0]])
    obs = np.array([1.0])
    # mean 1, zero error, sample variance 1 -> (1 - 0 - 0)^2 = 1
    assert sr.error_spread_score(obs, fct)[0] == pytest.approx(1.0)


def test_error_spread_score__matches_reference_for_four_members():
    fct = np.array([[1.0, 3.0, 5.0, 7.0]])
    obs = np.array([1.0])
    got = sr.error_spread_score(obs, fct)
    assert got[0] == pytest.approx(_ess_reference(obs, fct)[0])
    assert got[0] == pytest.approx((20 / 3 - 9.0) ** 2)


def test_error_spread_score__vectorised_over_observations():
    fct = np.array([[1.0, 3.0, 5.0, 7.0], [0.0, 1.0, 2.0, 3.0]])
    obs = np.array([1.0, 2.0])
    got = sr.error_spread_score(obs, fct)
    np.testing.assert_allclose(got, _ess_reference(obs, fct))


def test_error_spread_score__ensemble_axis_argument():
    fct = np.array([[1.0, 2.0], [3.0, 5.0], [0.0, 4.0]])  # ensemble along axis 0 here
    obs = np.array([1.0, 2.0])
    by_last = sr.error_spread_score(obs, fct.T)
    by_first = sr.error_spread_score(obs, fct, m_axis=0)
    np.testing.assert_allclose(by_last, by_first)


def test_error_spread_score__is_non_negative():
    rng = np.random.default_rng(3)
    fct = rng.normal(size=(20, 10))
    obs = rng.normal(size=20)
    assert np.all(sr.error_spread_score(obs, fct) >= 0)


# ---------------------------------------------------------------------------
# crps_hypergeometric  (scoringrules.crps_hypergeometric)
# ---------------------------------------------------------------------------

def _crps_hypergeom_bruteforce(obs, m, n, k):
    """CRPS = E|X - y| - 0.5 E|X - X'| for X ~ Hypergeom(successes=m, failures=n, draws=k)."""
    support = np.arange(0, min(m, k) + 1)
    pmf = hypergeom.pmf(support, m + n, m, k)
    e_abs = np.sum(pmf * np.abs(support - obs))
    e_pair = np.sum(np.outer(pmf, pmf) * np.abs(support[:, None] - support[None, :]))
    return e_abs - 0.5 * e_pair


def test_crps_hypergeometric__docstring_example_value():
    assert sr.crps_hypergeometric(5, 7, 13, 12) == pytest.approx(0.44697415547610597, rel=1e-9)


@pytest.mark.parametrize("args", [(5, 7, 13, 12), (3, 7, 13, 12), (0, 7, 13, 12), (2, 5, 5, 4), (4, 3, 9, 6)])
def test_crps_hypergeometric__matches_bruteforce_when_failures_cover_support(args):
    # Cases where the failure count n is at least min(m, k), so the support is fully covered.
    obs, m, n, k = args
    assert sr.crps_hypergeometric(*args) == pytest.approx(_crps_hypergeom_bruteforce(*args), rel=1e-9)


@pytest.mark.xfail(
    strict=True,
    reason="Defect: the support loop runs over 0..n (failure count) instead of 0..min(m, k); "
           "when n < min(m, k) the upper tail is dropped and the CRPS is wrong.",
)
def test_crps_hypergeometric__matches_bruteforce_when_failures_are_few():
    args = (9, 13, 7, 12)
    assert sr.crps_hypergeometric(*args) == pytest.approx(_crps_hypergeom_bruteforce(*args), rel=1e-9)


def test_crps_hypergeometric__is_non_negative():
    for obs, m, n, k in [(0, 3, 4, 3), (6, 3, 4, 3), (2, 10, 10, 5)]:
        assert sr.crps_hypergeometric(obs, m, n, k) >= 0


def test_crps_hypergeometric__degenerate_population_is_point_mass():
    # m = 0: every draw is a failure, X = 0 with certainty, so CRPS(y) = |y|.
    assert sr.crps_hypergeometric(0, 0, 10, 5) == pytest.approx(0.0)
    assert sr.crps_hypergeometric(3, 0, 10, 5) == pytest.approx(3.0)


def test_crps_hypergeometric__zero_draws_is_point_mass_at_zero():
    assert sr.crps_hypergeometric(2, 5, 5, 0) == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# chao1_ci  (skbio.diversity.alpha.chao1_ci)
# ---------------------------------------------------------------------------

def test_chao1_ci__point_estimate_matches_bias_corrected_formula():
    counts = [1, 1, 2, 3, 4]  # S_obs=5, f1=2, f2=1 -> chao1 = 5 + 2*1/(2*2) = 5.5
    assert chao1(counts) == pytest.approx(5.5)


def test_chao1_ci__zero_zscore_collapses_to_point_estimate():
    counts = [1, 1, 2, 3, 4]
    lo, hi = chao1_ci(counts, zscore=0)
    assert lo == pytest.approx(5.5)
    assert hi == pytest.approx(5.5)


def test_chao1_ci__interval_contains_point_estimate_and_observed_richness():
    counts = [1, 1, 2, 3, 4]
    lo, hi = chao1_ci(counts)
    assert lo <= chao1(counts) <= hi
    assert lo >= 5  # never below the observed number of species


def test_chao1_ci__wider_zscore_gives_wider_interval():
    counts = [1, 1, 1, 2, 5, 7]
    lo1, hi1 = chao1_ci(counts, zscore=1.0)
    lo2, hi2 = chao1_ci(counts, zscore=2.5)
    assert lo2 <= lo1 and hi2 >= hi1


def test_chao1_ci__no_singletons_uses_observed_richness_as_lower_bound():
    counts = [2, 3, 4, 5]  # no singletons: estimate equals S_obs
    lo, hi = chao1_ci(counts)
    assert lo == pytest.approx(4)
    assert hi >= 4


def test_chao1_ci__bias_correction_flag_changes_upper_bound_with_doubletons():
    counts = [1, 1, 2, 3, 4]
    _, hi_corr = chao1_ci(counts, bias_corrected=True)
    _, hi_uncorr = chao1_ci(counts, bias_corrected=False)
    assert hi_corr != pytest.approx(hi_uncorr)


# ---------------------------------------------------------------------------
# mixing_power  (chemicals.utils.mixing_power)
# ---------------------------------------------------------------------------

def _mixing_reference(fracs, props, r):
    fracs = np.asarray(fracs, dtype=float)
    props = np.asarray(props, dtype=float)
    return float(np.sum(fracs * props**r) ** (1.0 / r))


SPECIAL_EXPONENTS = [
    -4, -3, -2, -1, 1, 2, 3, 4,
    1 / 3, -1 / 3, 2 / 3, -2 / 3, 4 / 3, -4 / 3,
    0.5, -0.5, 1.5, -1.5, 0.25, -0.25, 0.75, -0.75,
    0.125, -0.125, 0.375, -0.375, 0.625, -0.625, 0.875, -0.875,
    5 / 3, -5 / 3, 1 / 6, 5 / 6, -1 / 6, -5 / 6,
]


@pytest.mark.parametrize("r", [x for x in SPECIAL_EXPONENTS if x != 1.5])
def test_mixing_power__special_branches_match_general_power_mean(r):
    fracs = [0.2, 0.5, 0.3]
    props = [1.5, 0.7, 3.1]
    assert mixing_power(fracs, props, r) == pytest.approx(_mixing_reference(fracs, props, r), rel=1e-10)


@pytest.mark.xfail(
    strict=True,
    reason="Defect: the r = 1.5 branch sums fracs * props**2 instead of fracs * props**1.5.",
)
def test_mixing_power__r_1_5_branch_matches_general_power_mean():
    fracs = [0.2, 0.5, 0.3]
    props = [1.5, 0.7, 3.1]
    assert mixing_power(fracs, props, 1.5) == pytest.approx(_mixing_reference(fracs, props, 1.5), rel=1e-10)


def test_mixing_power__linear_rule_is_mole_weighted_average():
    assert mixing_power([0.25, 0.75], [2.0, 6.0], 1) == pytest.approx(5.0)


def test_mixing_power__harmonic_rule_for_two_components():
    # r = -1 gives 1 / sum(z_i / p_i)
    assert mixing_power([0.5, 0.5], [2.0, 8.0], -1) == pytest.approx(3.2)


def test_mixing_power__equal_properties_return_that_property_for_any_exponent():
    for r in [-2, -1, 1, 2, 0.5, -0.5, 1 / 3]:
        assert mixing_power([0.3, 0.7], [2.0, 2.0], r) == pytest.approx(2.0)


def test_mixing_power__pure_component_returns_its_property():
    assert mixing_power([1.0, 0.0], [4.0, 9.0], 2) == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# osrt  (scikit_posthocs.test_osrt)
# ---------------------------------------------------------------------------

def _osrt_reference(groups):
    groups = [np.asarray(g, dtype=float) for g in groups]
    k = len(groups)
    n_total = sum(len(g) for g in groups)
    df = n_total - k
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    sigma = math.sqrt(ssw / df)
    stats = []
    for i, j in itertools.combinations(range(k), 2):
        ni, nj = len(groups[i]), len(groups[j])
        a = sigma / math.sqrt(2.0) * math.sqrt(1.0 / ni + 1.0 / nj)
        stats.append(abs(groups[j].mean() - groups[i].mean()) / a)
    stat = max(stats)
    return studentized_range.sf(stat, k, df), stat, df


def test_osrt__matches_manual_reference_for_list_input():
    groups = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 20.0]]
    pval, stat, df = sp.test_osrt(groups)
    ref_p, ref_stat, ref_df = _osrt_reference(groups)
    assert stat == pytest.approx(ref_stat)
    assert pval == pytest.approx(ref_p)
    assert df == ref_df


def test_osrt__dataframe_input_matches_list_input():
    groups = [[1.0, 2.0, 3.0, 5.0, 1.0], [12.0, 31.0, 54.0, 62.0, 12.0], [10.0, 12.0, 6.0, 74.0, 11.0]]
    df = pd.DataFrame({"a": groups[0], "b": groups[1], "c": groups[2]}).melt(var_name="g", value_name="v")
    p_df, s_df, d_df = sp.test_osrt(df, val_col="v", group_col="g")
    p_list, s_list, d_list = sp.test_osrt(groups)
    assert s_df == pytest.approx(s_list)
    assert p_df == pytest.approx(p_list)
    assert d_df == d_list == 12


def test_osrt__degrees_of_freedom_is_n_minus_k():
    groups = [[1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0]]
    _, _, df = sp.test_osrt(groups)
    assert df == 9 - 3


def test_osrt__p_value_is_probability_and_shrinks_with_separation():
    base = [[1.0, 2.0, 3.0], [1.5, 2.5, 3.5], [2.0, 3.0, 4.0]]
    p_close, _, _ = sp.test_osrt(base)
    shifted = [base[0], base[1], [v + 50.0 for v in base[2]]]
    p_far, _, _ = sp.test_osrt(shifted)
    assert 0.0 <= p_far <= p_close <= 1.0
    assert p_far < 0.01


# ---------------------------------------------------------------------------
# invwishart_entropy  (scipy.stats.invwishart.entropy)
# ---------------------------------------------------------------------------

def test_invwishart_entropy__one_dimension_matches_inverse_gamma():
    # IW(nu, [[psi]]) is InvGamma(shape nu/2, scale psi/2) in one dimension.
    nu, psi = 4.0, 2.0
    got = invwishart.entropy(nu, np.array([[psi]]))
    assert got == pytest.approx(invgamma.entropy(a=nu / 2, scale=psi / 2), rel=1e-10)


def test_invwishart_entropy__scaling_scale_matrix_shifts_by_log_determinant_jacobian():
    # cX ~ IW(nu, c*Psi) for X ~ IW(nu, Psi), so H(c*Psi) = H(Psi) + p(p+1)/2 * log(c).
    nu = 6.0
    psi = np.array([[2.0, 0.3], [0.3, 1.0]])
    c = 2.0
    p = 2
    diff = invwishart.entropy(nu, c * psi) - invwishart.entropy(nu, psi)
    assert diff == pytest.approx(p * (p + 1) / 2 * math.log(c), rel=1e-9)


def _invwishart_entropy_mc(nu, psi, n=200_000, seed=5):
    """Monte Carlo estimate of -E[log p(X)] using the textbook inverse Wishart density."""
    from scipy.special import multigammaln

    p = psi.shape[0]
    X = invwishart.rvs(nu, psi, size=n, random_state=np.random.default_rng(seed))
    _, ld_psi = np.linalg.slogdet(psi)
    _, ld_x = np.linalg.slogdet(X)
    trace_term = np.einsum("ij,nji->n", psi, np.linalg.inv(X))
    logp = (
        (nu / 2) * ld_psi
        - ((nu + p + 1) / 2) * ld_x
        - 0.5 * trace_term
        - (nu * p / 2) * np.log(2)
        - multigammaln(nu / 2, p)
    )
    return float(-logp.mean())


@pytest.mark.xfail(
    strict=True,
    reason="Defect: invwishart.entropy for dimension 2 differs from the Monte Carlo entropy of the "
           "density by about 1.04 nats (1-D agrees with inverse gamma). Density checked against scipy's logpdf.",
)
def test_invwishart_entropy__agrees_with_monte_carlo_estimate_in_two_dimensions():
    nu = 6.0
    psi = np.array([[2.0, 0.3], [0.3, 1.0]])
    assert invwishart.entropy(nu, psi) == pytest.approx(_invwishart_entropy_mc(nu, psi), abs=0.02)


def test_invwishart_entropy__density_reference_matches_scipy_logpdf():
    # guards the Monte Carlo reference used above against drifting from scipy's density
    from scipy.special import multigammaln

    nu, psi = 6.0, np.array([[2.0, 0.3], [0.3, 1.0]])
    x = np.array([[1.0, 0.2], [0.2, 0.5]])
    p = 2
    manual = (
        (nu / 2) * np.linalg.slogdet(psi)[1]
        - ((nu + p + 1) / 2) * np.linalg.slogdet(x)[1]
        - 0.5 * np.trace(psi @ np.linalg.inv(x))
        - (nu * p / 2) * np.log(2)
        - multigammaln(nu / 2, p)
    )
    assert invwishart.logpdf(x, nu, psi) == pytest.approx(manual, rel=1e-12)


def test_invwishart_entropy__is_finite_scalar():
    value = invwishart.entropy(5.0, np.eye(3))
    assert np.isfinite(value)


# ---------------------------------------------------------------------------
# yulesimon_cdf  (scipy.stats.yulesimon.cdf)
# ---------------------------------------------------------------------------

def test_yulesimon_cdf__first_value_is_alpha_over_alpha_plus_one():
    # pmf(1) = alpha * B(1, alpha + 1) = alpha / (alpha + 1)
    assert yulesimon.cdf(1, 1.5) == pytest.approx(1.5 / 2.5)


def test_yulesimon_cdf__zero_below_support():
    assert yulesimon.cdf(0, 1.5) == pytest.approx(0.0)


def test_yulesimon_cdf__equals_cumulative_pmf_on_integers():
    alpha = 2.2
    ks = np.arange(1, 31)
    cum = np.cumsum(yulesimon.pmf(ks, alpha))
    np.testing.assert_allclose(yulesimon.cdf(ks, alpha), cum, rtol=1e-10)


def test_yulesimon_cdf__is_non_decreasing_and_bounded():
    ks = np.arange(0, 200)
    values = yulesimon.cdf(ks, 1.2)
    assert np.all(np.diff(values) >= -1e-12)
    assert np.all((values >= 0) & (values <= 1))
    assert values[-1] > 0.99


def test_yulesimon_cdf__vector_and_scalar_agree():
    ks = np.array([1, 3, 7])
    np.testing.assert_allclose(yulesimon.cdf(ks, 0.8), [yulesimon.cdf(k, 0.8) for k in ks])


# ---------------------------------------------------------------------------
# mean_squared_log_error  (sktime MeanSquaredLogError)
# ---------------------------------------------------------------------------

def test_mean_squared_log_error__matches_formula():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 4.0])
    expected = np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)
    assert float(MeanSquaredLogError()(y_true, y_pred)) == pytest.approx(expected)


def test_mean_squared_log_error__perfect_prediction_is_zero():
    y = np.array([0.5, 2.0, 10.0])
    assert float(MeanSquaredLogError()(y, y)) == pytest.approx(0.0)


@pytest.mark.xfail(
    strict=True,
    reason="Defect: square_root=True is stored on the instance but never applied; "
           "both __call__ and evaluate return the MSLE rather than the RMSLE.",
)
def test_mean_squared_log_error__square_root_option_gives_rmsle():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 4.0])
    msle = float(MeanSquaredLogError()(y_true, y_pred))
    rmsle = float(MeanSquaredLogError(square_root=True)(y_true, y_pred))
    assert rmsle == pytest.approx(math.sqrt(msle))


def test_mean_squared_log_error__negative_values_are_clipped_to_zero():
    # sktime clips negatives to 0 before taking log1p
    got = float(MeanSquaredLogError()(np.array([-1.0, 2.0]), np.array([0.0, 2.0])))
    assert got == pytest.approx(0.0)


def test_mean_squared_log_error__raw_values_is_per_column():
    y_true = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred = np.array([[1.0, 2.0], [3.0, 5.0]])
    raw = np.asarray(MeanSquaredLogError(multioutput="raw_values")(y_true, y_pred))
    assert raw.shape == (2,)
    assert raw[0] == pytest.approx(0.0)
    assert raw[1] == pytest.approx((math.log(5) - math.log(6)) ** 2 / 2)


# ---------------------------------------------------------------------------
# psd_array_multitaper  (mne.time_frequency.psd_array_multitaper)
# ---------------------------------------------------------------------------

SF = 200.0
_T = np.arange(0, 10, 1 / SF)
SINE_10HZ = np.sin(2 * np.pi * 10 * _T)[None, :]


def test_psd_array_multitaper__output_shape_and_frequency_range():
    psd, freqs = psd_array_multitaper(SINE_10HZ, SF, fmin=1, fmax=30)
    assert psd.shape == (1, freqs.size)
    assert freqs[0] >= 1 and freqs[-1] <= 30
    assert np.all(np.diff(freqs) > 0)


def test_psd_array_multitaper__peak_is_at_sine_frequency():
    psd, freqs = psd_array_multitaper(SINE_10HZ, SF, fmin=1, fmax=30)
    assert freqs[np.argmax(psd[0])] == pytest.approx(10.0, abs=0.2)


def test_psd_array_multitaper__one_dimensional_input_gives_one_dimensional_output():
    psd_2d, _ = psd_array_multitaper(SINE_10HZ, SF, fmin=1, fmax=30)
    psd_1d, _ = psd_array_multitaper(SINE_10HZ[0], SF, fmin=1, fmax=30)
    assert psd_1d.ndim == 1
    np.testing.assert_allclose(psd_1d, psd_2d[0])


def test_psd_array_multitaper__power_scales_with_square_of_amplitude():
    psd, _ = psd_array_multitaper(SINE_10HZ, SF, fmin=1, fmax=30)
    psd_double, _ = psd_array_multitaper(2 * SINE_10HZ, SF, fmin=1, fmax=30)
    np.testing.assert_allclose(psd_double, 4 * psd)


def test_psd_array_multitaper__full_normalization_divides_by_sampling_rate():
    length_norm, _ = psd_array_multitaper(SINE_10HZ, SF, fmin=1, fmax=30)
    full_norm, _ = psd_array_multitaper(SINE_10HZ, SF, fmin=1, fmax=30, normalization="full")
    np.testing.assert_allclose(full_norm, length_norm / SF)


def test_psd_array_multitaper__remove_dc_ignores_constant_offset():
    offset = SINE_10HZ + 5.0
    removed, _ = psd_array_multitaper(offset, SF, fmin=0, fmax=30, remove_dc=True)
    plain, _ = psd_array_multitaper(SINE_10HZ, SF, fmin=0, fmax=30, remove_dc=True)
    np.testing.assert_allclose(removed, plain, rtol=1e-6, atol=1e-12)


def test_psd_array_multitaper__keeps_dc_when_remove_dc_is_false():
    offset = SINE_10HZ + 5.0
    kept, _ = psd_array_multitaper(offset, SF, fmin=0, fmax=30, remove_dc=False)
    assert kept[0, 0] > 1.0


def test_psd_array_multitaper__complex_output_has_taper_axis():
    coeffs, freqs, weights = psd_array_multitaper(SINE_10HZ, SF, fmin=1, fmax=30, output="complex")
    assert np.iscomplexobj(coeffs)
    assert coeffs.shape[0] == 1 and coeffs.shape[-1] == freqs.size
    assert coeffs.shape[1] == weights.shape[1]


# ---------------------------------------------------------------------------
# cholesky_update  (numpyro.distributions.util.cholesky_update)
# ---------------------------------------------------------------------------

def test_cholesky_update__identity_factor_matches_direct_factorisation_for_unit_axis():
    x = np.array([1.0, 0.0, 0.0])
    got = np.asarray(cholesky_update(np.eye(3), x))
    np.testing.assert_allclose(got @ got.T, np.eye(3) + np.outer(x, x), atol=1e-10)


def test_cholesky_update__returns_lower_triangular_factor():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 3))
    S = A @ A.T + 3 * np.eye(3)
    L = np.linalg.cholesky(S)
    got = np.asarray(cholesky_update(L, rng.normal(size=3)))
    np.testing.assert_allclose(np.triu(got, 1), 0.0, atol=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason="Defect: for a diagonal factor L = diag(2, 3) and x = (1, 1) the (2,2) entry is "
           "sqrt(10) instead of sqrt(9 + 1 - 1/5); general non-diagonal factors also fail.",
)
def test_cholesky_update__reproduces_factor_of_sum_for_diagonal_input():
    L = np.diag([2.0, 3.0])
    x = np.array([1.0, 1.0])
    got = np.asarray(cholesky_update(L, x))
    np.testing.assert_allclose(got @ got.T, np.diag([4.0, 9.0]) + np.outer(x, x), atol=1e-10)


@pytest.mark.xfail(
    strict=True,
    reason="Defect: L @ L.T of the result does not equal L @ L.T + coef * x @ x.T for a general "
           "dense positive-definite factor (errors up to order 1 in 3x3 tests).",
)
def test_cholesky_update__reproduces_factor_of_sum_for_dense_input():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 3))
    S = A @ A.T + 3 * np.eye(3)
    x = rng.normal(size=3)
    got = np.asarray(cholesky_update(np.linalg.cholesky(S), x, coef=1.0))
    np.testing.assert_allclose(got @ got.T, S + np.outer(x, x), atol=1e-8)


def test_cholesky_update__batched_shape_is_preserved():
    L = np.stack([np.diag([2.0, 3.0]), np.eye(2)])
    x = np.stack([np.array([1.0, 1.0]), np.array([0.0, 1.0])])
    assert np.asarray(cholesky_update(L, x)).shape == (2, 2, 2)


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios  (riskfolio.owa_cvrg_scenarios)
# ---------------------------------------------------------------------------

RETURNS = np.array([[0.1], [-0.2], [0.05], [0.3]])


def test_owa_cvrg_scenarios__weights_have_one_entry_per_scenario():
    w = owa_cvrg_scenarios(RETURNS, np.ones((4, 1)) / 4, 0.25)
    assert w.shape == (4, 1)


def test_owa_cvrg_scenarios__weights_sum_to_zero():
    w = owa_cvrg_scenarios(RETURNS, np.ones((4, 1)) / 4, 0.25)
    assert float(np.sum(w)) == pytest.approx(0.0, abs=1e-12)


def test_owa_cvrg_scenarios__equal_alpha_and_beta_gives_antisymmetric_weights():
    w = owa_cvrg_scenarios(RETURNS, None, 0.25).ravel()
    np.testing.assert_allclose(w[::-1], -w, atol=1e-12)


def test_owa_cvrg_scenarios__beta_defaults_to_alpha():
    w_default = owa_cvrg_scenarios(RETURNS, None, 0.25)
    w_explicit = owa_cvrg_scenarios(RETURNS, None, 0.25, beta=0.25)
    np.testing.assert_allclose(w_default, w_explicit)


def test_owa_cvrg_scenarios__none_probs_equals_uniform_probs():
    w_none = owa_cvrg_scenarios(RETURNS, None, 0.25)
    w_uniform = owa_cvrg_scenarios(RETURNS, np.ones((4, 1)) / 4, 0.25)
    np.testing.assert_allclose(w_none, w_uniform)


def test_owa_cvrg_scenarios__row_and_column_returns_agree():
    w_col = owa_cvrg_scenarios(RETURNS, None, 0.25)
    w_row = owa_cvrg_scenarios(RETURNS.ravel(), None, 0.25)
    np.testing.assert_allclose(w_col, w_row)


def test_owa_cvrg_scenarios__rejects_nan_returns():
    with pytest.raises(ValueError, match="NaN"):
        owa_cvrg_scenarios(np.array([[0.1], [np.nan]]), None, 0.25)


def test_owa_cvrg_scenarios__rejects_probabilities_not_summing_to_one():
    with pytest.raises(ValueError, match="sum one"):
        owa_cvrg_scenarios(np.array([[0.1], [0.2]]), np.array([[0.1], [0.2]]), 0.25)


def test_owa_cvrg_scenarios__rejects_matrix_returns():
    with pytest.raises(ValueError, match="Tx1"):
        owa_cvrg_scenarios(np.ones((3, 2)), None, 0.25)


# ---------------------------------------------------------------------------
# degree_days_below_approximation  (xclim.compute.degree_days_below_approximation)
# ---------------------------------------------------------------------------

def _daily(values, start="2000-01-01", units="degC"):
    time = pd.date_range(start, periods=len(values), freq="D")
    return xr.DataArray(
        np.asarray(values, dtype=float), dims="time", coords={"time": time}, attrs={"units": units}
    )


def _dd(tmax, tmin, tmean, thresh=15.0, freq="YS"):
    # xclim needs at least 3 timestamps to infer the frequency. Pad with three days whose
    # tmin is above the threshold (20/16/18 C), which contribute exactly 0 degree days.
    pad_max, pad_min, pad_mean = [20.0, 20.0, 20.0], [16.0, 16.0, 16.0], [18.0, 18.0, 18.0]
    out = degree_days_below_approximation(
        _daily(list(tmax) + pad_max),
        _daily(list(tmin) + pad_min),
        _daily(list(tmean) + pad_mean),
        thresh=f"{thresh} degC",
        freq=freq,
    )
    return float(out.values.sum())


def test_degree_days_below_approximation__all_three_regimes_sum_correctly():
    # day 1: tmax <= thresh          -> thresh - tas = 15 - 5    = 10
    # day 2: tmax > thresh >= tas    -> (thresh-tmin)/2 - (tmax-thresh)/4 = 5 - 1.25 = 3.75
    # day 3: tmax <= thresh          -> thresh - tas = 15 + 7.5  = 22.5
    total = _dd(tmax=[10.0, 20.0, -5.0], tmin=[0.0, 5.0, -10.0], tmean=[5.0, 12.5, -7.5])
    assert total == pytest.approx(36.25)


def test_degree_days_below_approximation__tmin_above_threshold_contributes_nothing():
    assert _dd(tmax=[20.0], tmin=[16.0], tmean=[18.0]) == pytest.approx(0.0)


def test_degree_days_below_approximation__tmin_below_mean_above_threshold_branch():
    # thresh=15 with tmax 20, tas 18 (above thresh), tmin 10 (below) -> (15-10)/4 = 1.25
    assert _dd(tmax=[20.0], tmin=[10.0], tmean=[18.0]) == pytest.approx(1.25)


def test_degree_days_below_approximation__fully_below_threshold_uses_mean_deficit():
    assert _dd(tmax=[10.0], tmin=[0.0], tmean=[5.0]) == pytest.approx(10.0)


def test_degree_days_below_approximation__resamples_per_period():
    time = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    n = time.size
    tmax = xr.DataArray(np.full(n, 10.0), dims="time", coords={"time": time}, attrs={"units": "degC"})
    tmin = xr.DataArray(np.full(n, 0.0), dims="time", coords={"time": time}, attrs={"units": "degC"})
    tmean = xr.DataArray(np.full(n, 5.0), dims="time", coords={"time": time}, attrs={"units": "degC"})
    out = degree_days_below_approximation(tmax, tmin, tmean, thresh="15 degC", freq="YS")
    assert out.sizes["time"] == 2
    np.testing.assert_allclose(out.values, [10.0 * 366, 10.0 * 365])


def test_degree_days_below_approximation__threshold_in_fahrenheit_is_converted():
    # 59 degF == 15 degC, so the result must match the Celsius computation
    c = _dd(tmax=[10.0], tmin=[0.0], tmean=[5.0], thresh=15.0)
    # Data in degC (padding 20/16/18 contributes 0); threshold given in degF: 59 degF = 15 degC.
    out = degree_days_below_approximation(
        _daily([10.0, 20.0, 20.0, 20.0]),
        _daily([0.0, 16.0, 16.0, 16.0]),
        _daily([5.0, 18.0, 18.0, 18.0]),
        thresh="59 degF", freq="YS",
    )
    assert float(out.values.sum()) == pytest.approx(c)
