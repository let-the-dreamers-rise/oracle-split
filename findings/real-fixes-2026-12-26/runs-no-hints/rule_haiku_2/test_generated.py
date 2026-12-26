"""Unit tests for 13 library functions.

Expected values come only from (a) a documented formula, (b) a cited paper, or
(c) a mathematical identity. None are taken from running the implementation.
Where a docstring and the code disagree, the test follows the docstring.
"""

import math

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.special import digamma

import scoringrules as sr
import skbio.diversity.alpha as skalpha
import chemicals.utils as chem_utils
import scikit_posthocs as sp
import scipy.stats as st
from sktime.performance_metrics.forecasting import MeanSquaredLogError
from mne.time_frequency import psd_array_multitaper
from numpyro.distributions.util import cholesky_update
import riskfolio as rp
import xclim.compute as xc


# ---------------------------------------------------------------------------
# weighted_interval_score  (scoringrules)
# Source: Bracher et al. (2021, PLoS Comput Biol 17(2), e1008618), as quoted in
# the function docstring:
#   WIS = (w0*|y-m| + sum_k w_k*IS_k) / (K + 0.5)
# Interval score (Gneiting & Raftery 2007, eq. 43), with alpha the significance
#   level: IS = (u-l) + (2/alpha)*(l-y)*1{y<l} + (2/alpha)*(y-u)*1{y>u}
# ---------------------------------------------------------------------------

def _is(y, l, u, a):
    s = u - l
    if y < l:
        s += (2.0 / a) * (l - y)
    if y > u:
        s += (2.0 / a) * (y - u)
    return s


def test_weighted_interval_score__matches_documented_formula():
    # Source: Bracher et al. (2021) WIS formula quoted in the docstring.
    y, m = 7.0, 5.0
    lower = np.array([5.0, 4.0])
    upper = np.array([9.0, 6.0])
    alpha = np.array([0.2, 0.5])
    w0 = 0.5
    wk = np.array([0.1, 0.25])
    K = 2
    is_vals = [_is(y, lower[i], upper[i], alpha[i]) for i in range(K)]
    expected = (w0 * abs(y - m) + sum(wk[i] * is_vals[i] for i in range(K))) / (K + 0.5)
    got = sr.weighted_interval_score(y, m, lower, upper, alpha, w0, wk)
    assert float(got) == pytest.approx(expected, rel=1e-9)


def test_weighted_interval_score__default_weights_are_two_over_alpha():
    # Source: docstring states default w_k = 2/alpha_k and w_0 = 0.5.
    y, m = 7.0, 5.0
    lower = np.array([5.0, 4.0])
    upper = np.array([9.0, 6.0])
    alpha = np.array([0.2, 0.5])
    wk_default = 2.0 / alpha
    K = 2
    is_vals = [_is(y, lower[i], upper[i], alpha[i]) for i in range(K)]
    expected = (0.5 * abs(y - m) + sum(wk_default[i] * is_vals[i] for i in range(K))) / (K + 0.5)
    got = sr.weighted_interval_score(y, m, lower, upper, alpha)
    assert float(got) == pytest.approx(expected, rel=1e-9)


def test_weighted_interval_score__perfect_forecast_is_zero():
    # Identity: obs = median and a zero-width interval at obs gives score 0.
    alpha = np.array([0.2, 0.5])
    got = sr.weighted_interval_score(
        5.0, 5.0, np.array([5.0, 5.0]), np.array([5.0, 5.0]), alpha
    )
    assert float(got) == pytest.approx(0.0, abs=1e-12)


def test_weighted_interval_score__observation_below_interval_penalised():
    # Source: interval score penalty term (Gneiting & Raftery 2007, eq. 43).
    # One level only (K=1), obs below lower bound, median equal to obs.
    alpha = np.array([0.2])
    got = sr.weighted_interval_score(
        1.0, 1.0, np.array([3.0]), np.array([9.0]), alpha, 0.5, np.array([0.1])
    )
    is_val = _is(1.0, 3.0, 9.0, 0.2)  # 6 + 10*2 = 26
    expected = (0.5 * 0.0 + 0.1 * is_val) / 1.5
    assert float(got) == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------------------
# error_spread_score  (scoringrules)
# Source: Christensen, Moroz & Smith (2015, QJRMS 141), cited in the docstring.
# The docstring gives no formula, so only dimensional identities are tested
# here: the score is built from squared spreads and error terms, so it is
# homogeneous of degree 4 in the units of the data.
# ---------------------------------------------------------------------------

def test_error_spread_score__nonnegative():
    # Identity: the error-spread score is a square of a real quantity.
    obs = np.array([0.3, -1.2, 2.5])
    fct = np.array(
        [[0.0, 1.0, 2.0, 4.0, 5.5], [-1.0, -0.5, 0.2, 0.9, 1.1], [2.0, 2.4, 2.9, 3.1, 4.0]]
    )
    got = np.asarray(sr.error_spread_score(obs, fct))
    assert np.all(got >= 0.0)


def test_error_spread_score__scales_with_fourth_power_of_units():
    # Dimensional identity: rescaling obs and fct by c rescales every spread
    # and error term by c, so the squared score scales by c**4.
    obs = np.array([0.3, -1.2, 2.5])
    fct = np.array(
        [[0.0, 1.0, 2.0, 4.0, 5.5], [-1.0, -0.5, 0.2, 0.9, 1.1], [2.0, 2.4, 2.9, 3.1, 4.0]]
    )
    c = 3.0
    base = np.asarray(sr.error_spread_score(obs, fct))
    scaled = np.asarray(sr.error_spread_score(c * obs, c * fct))
    np.testing.assert_allclose(scaled, c**4 * base, rtol=1e-9)


def test_error_spread_score__ensemble_axis_argument():
    # Identity: m_axis=0 on the transposed array equals default on the original.
    obs = np.array([0.3, -1.2, 2.5])
    fct = np.array(
        [[0.0, 1.0, 2.0, 4.0, 5.5], [-1.0, -0.5, 0.2, 0.9, 1.1], [2.0, 2.4, 2.9, 3.1, 4.0]]
    )
    a = np.asarray(sr.error_spread_score(obs, fct))
    b = np.asarray(sr.error_spread_score(obs, fct.T, m_axis=0))
    np.testing.assert_allclose(a, b, rtol=1e-12)


# ---------------------------------------------------------------------------
# crps_hypergeometric  (scoringrules)
# Source: Jordan, Krüger & Lerch (2019, JSS 90(12)), cited in the docstring.
# CRPS identity, Gneiting & Raftery (2007, JASA, eq. 21):
#   CRPS(F, y) = E|X - y| - 0.5 * E|X - X'|, X and X' iid from F.
# Hypergeometric pmf: m successes, n failures, k draws, population m+n.
# ---------------------------------------------------------------------------

def _hyp_support_pmf(m, n, k):
    lo, hi = max(0, k - n), min(k, m)
    xs = list(range(lo, hi + 1))
    ps = [math.comb(m, x) * math.comb(n, k - x) / math.comb(m + n, k) for x in xs]
    return xs, ps


def _crps_hyp_identity(y, m, n, k):
    xs, ps = _hyp_support_pmf(m, n, k)
    e_abs_xy = sum(p * abs(x - y) for x, p in zip(xs, ps))
    e_abs_xx = sum(pi * pj * abs(xi - xj) for xi, pi in zip(xs, ps) for xj, pj in zip(xs, ps))
    return e_abs_xy - 0.5 * e_abs_xx


@pytest.mark.parametrize("y", [0, 5, 9])
def test_crps_hypergeometric__matches_crps_kernel_identity_7_13_12(y):
    # Source: Gneiting & Raftery (2007) kernel identity for CRPS.
    expected = _crps_hyp_identity(y, 7, 13, 12)
    got = sr.crps_hypergeometric(y, 7, 13, 12)
    assert float(got) == pytest.approx(expected, rel=1e-9)


def test_crps_hypergeometric__support_beyond_n_is_counted():
    # Identity: all mass of the hypergeometric law must enter the CRPS.
    # With m=5, n=2, k=5 the support is {3,4,5}, which lies above n=2.
    # The docstring sums x = 0..n, so it would drop that mass; the identity
    # below does not.
    expected = _crps_hyp_identity(4, 5, 2, 5)
    got = sr.crps_hypergeometric(4, 5, 2, 5)
    assert float(got) == pytest.approx(expected, rel=1e-9)


def test_crps_hypergeometric__degenerate_forecast_is_absolute_error():
    # Identity: with m=0 every draw is a failure, so X = 0 surely and
    # CRPS(delta_0, y) = |y - 0| (Gneiting & Raftery 2007).
    got = sr.crps_hypergeometric(2, 0, 4, 3)
    assert float(got) == pytest.approx(2.0, rel=1e-12)


def test_crps_hypergeometric__nonnegative():
    # Identity: CRPS is a non-negative score.
    for y in range(0, 13):
        assert float(sr.crps_hypergeometric(y, 7, 13, 12)) >= 0.0


# ---------------------------------------------------------------------------
# chao1_ci  (skbio)
# Source: Chao (1984, Scand J Stat 11) for uncorrected chao1 = S + F1^2/(2 F2);
# Chao (1987, Biometrics 43) for bias-corrected chao1 = S + F1(F1-1)/(2(F2+1)).
# The CI form, with K = exp(z * sqrt(ln(1 + var/T^2))) and T = chao1 - S,
# bounds S + T/K and S + T*K, is Chao (1987), as used by EstimateS.
# Here S = observed species, F1 = singletons, F2 = doubletons.
# ---------------------------------------------------------------------------

def test_chao1_ci__zero_zscore_collapses_to_bias_corrected_chao1():
    # Source: Chao (1987) bias-corrected estimator. Counts [1,1,2,3,5]:
    # S=5, F1=2, F2=1 -> 5 + 2*1/(2*2) = 5.5. With z=0, K=1 and both bounds
    # equal the point estimate.
    counts = np.array([1, 1, 2, 3, 5])
    lo, hi = skalpha.chao1_ci(counts, bias_corrected=True, zscore=0.0)
    assert float(lo) == pytest.approx(5.5, rel=1e-9)
    assert float(hi) == pytest.approx(5.5, rel=1e-9)


def test_chao1_ci__uncorrected_uses_f1_squared_over_two_f2():
    # Source: Chao (1984) uncorrected estimator, selected by bias_corrected=False
    # when singletons and doubletons are both present (docstring).
    # Counts [1,1,2,3,5]: S=5, F1=2, F2=1 -> 5 + 4/2 = 7.
    counts = np.array([1, 1, 2, 3, 5])
    lo, hi = skalpha.chao1_ci(counts, bias_corrected=False, zscore=0.0)
    assert float(lo) == pytest.approx(7.0, rel=1e-9)
    assert float(hi) == pytest.approx(7.0, rel=1e-9)


def test_chao1_ci__lower_bound_not_below_observed_richness():
    # Identity: chao1 >= S_obs (estimator adds a non-negative term), and the
    # lower bound S + T/K is at or above S for K >= 1.
    counts = np.array([1, 1, 2, 3, 5])
    lo, hi = skalpha.chao1_ci(counts)
    assert float(lo) >= 5.0 - 1e-12
    assert float(hi) >= float(lo)


def test_chao1_ci__wider_zscore_gives_wider_interval():
    # Identity: K = exp(z * sqrt(...)) increases with z, so lower bound falls
    # and upper bound rises as z grows (Chao 1987 CI form).
    counts = np.array([1, 1, 2, 3, 5, 8])
    lo1, hi1 = skalpha.chao1_ci(counts, zscore=1.0)
    lo2, hi2 = skalpha.chao1_ci(counts, zscore=2.0)
    assert float(lo2) <= float(lo1) + 1e-12
    assert float(hi2) >= float(hi1) - 1e-12


# ---------------------------------------------------------------------------
# mixing_power  (chemicals.utils)
# Source: Poling, Prausnitz & O'Connell (2000, The Properties of Gases and
# Liquids), eq. quoted in the docstring:
#   prop_mix^r = sum_i z_i * prop_i^r  =>  prop_mix = (sum_i z_i prop_i^r)^(1/r)
# ---------------------------------------------------------------------------

def test_mixing_power__matches_documented_power_mean_r_minus_2():
    # Source: documented formula (Poling et al. 2000), r = -2.
    fracs = [0.258, 0.742]
    props = [0.1692, 0.1528]
    r = -2
    s = sum(z * p**r for z, p in zip(fracs, props))
    expected = s ** (1.0 / r)
    got = chem_utils.mixing_power(fracs, props, r)
    assert got == pytest.approx(expected, rel=1e-12)


def test_mixing_power__linear_rule_for_r_one():
    # Identity: with r = 1 the rule reduces to the mole-fraction weighted mean.
    fracs = [0.2, 0.3, 0.5]
    props = [1.0, 4.0, 10.0]
    expected = 0.2 * 1.0 + 0.3 * 4.0 + 0.5 * 10.0
    assert chem_utils.mixing_power(fracs, props, 1) == pytest.approx(expected, rel=1e-12)


def test_mixing_power__harmonic_mean_for_r_minus_one():
    # Source: documented formula with r = -1 and equal fractions:
    # (0.5*1 + 0.5*(1/3))^(-1) = 1.5.
    got = chem_utils.mixing_power([0.5, 0.5], [1.0, 3.0], -1)
    assert got == pytest.approx(1.5, rel=1e-12)


def test_mixing_power__single_component_returns_its_property():
    # Identity: with one component (z=1) the mixture property is that property.
    got = chem_utils.mixing_power([1.0], [2.7], 3)
    assert got == pytest.approx(2.7, rel=1e-12)


# ---------------------------------------------------------------------------
# osrt  (scikit_posthocs.test_osrt)
# Source: Hayter (1990, JASA 85, 778-785), cited in the docstring. Hayter's
# studentised range test uses error degrees of freedom N - k for k groups and
# p-values from the Tukey (studentised range) distribution.
# ---------------------------------------------------------------------------

def _long_frame(groups):
    rows = []
    for name, vals in groups.items():
        for v in vals:
            rows.append({"values": v, "groups": name})
    return pd.DataFrame(rows)


def test_osrt__degrees_of_freedom_are_n_minus_k():
    # Source: Hayter (1990). N = 9 observations, k = 3 groups -> df = 6.
    df = _long_frame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0], "c": [7.0, 8.0, 9.0]})
    p, stat, dof = sp.test_osrt(df, val_col="values", group_col="groups")
    assert int(dof) == 6


def test_osrt__equal_group_means_give_p_value_one():
    # Identity: with all group means equal the ordered contrasts are zero and
    # the upper tail of the studentised range at 0 is 1.
    df = _long_frame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0], "c": [1.0, 2.0, 3.0]})
    p, stat, dof = sp.test_osrt(df, val_col="values", group_col="groups")
    assert float(p) == pytest.approx(1.0, abs=1e-6)


def test_osrt__increasing_order_is_more_significant_than_decreasing():
    # Source: the test is one-sided against an ordered alternative (docstring).
    # Means increase in the hypothesised order, so p is smaller than when the
    # same means are reversed.
    inc = _long_frame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0], "c": [7.0, 8.0, 9.0]})
    dec = _long_frame({"a": [7.0, 8.0, 9.0], "b": [4.0, 5.0, 6.0], "c": [1.0, 2.0, 3.0]})
    p_inc, _, _ = sp.test_osrt(inc, val_col="values", group_col="groups")
    p_dec, _, _ = sp.test_osrt(dec, val_col="values", group_col="groups")
    assert float(p_inc) < float(p_dec)


def test_osrt__location_and_scale_invariant():
    # Identity: a studentised range statistic is invariant to adding a
    # constant and to multiplying all values by a positive constant.
    base = _long_frame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0], "c": [7.0, 8.5, 9.0]})
    moved = base.copy()
    moved["values"] = 10.0 * base["values"] + 5.0
    p1, s1, _ = sp.test_osrt(base, val_col="values", group_col="groups")
    p2, s2, _ = sp.test_osrt(moved, val_col="values", group_col="groups")
    assert float(s1) == pytest.approx(float(s2), rel=1e-9)
    assert float(p1) == pytest.approx(float(p2), rel=1e-9)


# ---------------------------------------------------------------------------
# invwishart_entropy  (scipy.stats.invwishart.entropy)
# Source for p = 1: inverse-gamma entropy with shape a = nu/2 and scale
# b = psi/2 (inverse Wishart reduces to inverse gamma for p = 1):
#   H = a + ln(b * Gamma(a)) - (1 + a) * digamma(a)   (Wikipedia, inverse-gamma).
# Source for scaling: if X ~ IW(nu, psi) then cX ~ IW(nu, c*psi). The linear
# map on symmetric p x p matrices has Jacobian c^(p(p+1)/2), so
# H(cX) = H(X) + (p(p+1)/2) * ln c.
# ---------------------------------------------------------------------------

def test_invwishart_entropy__one_dimensional_matches_inverse_gamma_entropy():
    nu, psi = 5.0, 2.0
    a, b = nu / 2.0, psi / 2.0
    expected = a + math.log(b * math.gamma(a)) - (1.0 + a) * float(digamma(a))
    got = st.invwishart.entropy(df=nu, scale=np.array([[psi]]))
    assert float(got) == pytest.approx(expected, rel=1e-9)


def test_invwishart_entropy__scaling_identity_two_dimensions():
    # Identity (Jacobian of linear rescaling of symmetric matrices): for p = 2
    # the shift is (p(p+1)/2) * ln c = 3 * ln 2.
    df = 6.0
    scale = np.array([[2.0, 0.5], [0.5, 1.0]])
    c = 2.0
    h1 = float(st.invwishart.entropy(df=df, scale=scale))
    h2 = float(st.invwishart.entropy(df=df, scale=c * scale))
    assert h2 - h1 == pytest.approx(3.0 * math.log(c), rel=1e-9)


def test_invwishart_entropy__grows_with_scale_in_one_dimension():
    # Identity: scale in the 1-D case shifts the entropy by ln c (see above).
    h1 = float(st.invwishart.entropy(df=5.0, scale=np.array([[1.0]])))
    h2 = float(st.invwishart.entropy(df=5.0, scale=np.array([[4.0]])))
    assert h2 - h1 == pytest.approx(math.log(4.0), rel=1e-9)


# ---------------------------------------------------------------------------
# yulesimon_cdf  (scipy.stats.yulesimon.cdf)
# Source: pmf f(k) = alpha * B(k, alpha + 1), k = 1, 2, ... (scipy docstring,
# after Devroye 1986). Closed-form CDF at integers:
#   F(k) = 1 - k * B(k, alpha + 1)   (Wikipedia, Yule-Simon distribution).
# B is the Beta function, computed here via lgamma.
# ---------------------------------------------------------------------------

def _beta(x, y):
    return math.exp(math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y))


@pytest.mark.parametrize("k", [1, 2, 5, 10])
def test_yulesimon_cdf__matches_closed_form_at_integers(k):
    alpha = 1.5
    expected = 1.0 - k * _beta(k, alpha + 1.0)
    got = st.yulesimon.cdf(k, alpha)
    assert float(got) == pytest.approx(expected, rel=1e-9)


def test_yulesimon_cdf__zero_below_support():
    # Identity: support starts at k = 1, so F(x) = 0 for x < 1.
    assert float(st.yulesimon.cdf(0.5, 1.5)) == pytest.approx(0.0, abs=1e-12)


def test_yulesimon_cdf__floor_rule_for_non_integer_x():
    # Identity: for a discrete variable on the integers, F(x) = F(floor(x)).
    assert float(st.yulesimon.cdf(2.7, 1.5)) == pytest.approx(
        float(st.yulesimon.cdf(2.0, 1.5)), rel=1e-12
    )


def test_yulesimon_cdf__increments_match_pmf_formula():
    # Source: pmf f(k) = alpha * B(k, alpha + 1) (scipy docstring).
    alpha = 1.5
    diff = float(st.yulesimon.cdf(3, alpha)) - float(st.yulesimon.cdf(2, alpha))
    expected = alpha * _beta(3, alpha + 1.0)
    assert diff == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------------------
# mean_squared_log_error  (sktime MeanSquaredLogError)
# Source: documented formula in the class docstring:
#   MSLE = (1/n) * sum_i (log(1 + y_i) - log(1 + yhat_i))^2
#   RMSLE = sqrt(MSLE)
# ---------------------------------------------------------------------------

def test_mean_squared_log_error__matches_documented_formula():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 4.0])
    expected = np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)
    got = MeanSquaredLogError()(y_true, y_pred)
    assert float(got) == pytest.approx(expected, rel=1e-9)


def test_mean_squared_log_error__closed_value_from_docstring_example():
    # Closed form for the docstring example: only the last term differs,
    # log(4) - log(5) = -log(1.25), so MSLE = (log 1.25)^2 / 3 ~ 0.0166.
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 4.0])
    expected = math.log(1.25) ** 2 / 3.0
    got = MeanSquaredLogError()(y_true, y_pred)
    assert float(got) == pytest.approx(expected, rel=1e-9)


def test_mean_squared_log_error__root_option_takes_square_root():
    # Source: docstring, RMSLE = sqrt(MSLE).
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 4.0])
    msle = float(MeanSquaredLogError()(y_true, y_pred))
    rmsle = float(MeanSquaredLogError(square_root=True)(y_true, y_pred))
    assert rmsle == pytest.approx(math.sqrt(msle), rel=1e-9)


def test_mean_squared_log_error__symmetric_and_zero_on_perfect_forecast():
    # Identity: the squared difference is symmetric in its arguments and zero
    # when predictions equal the truth.
    y_true = np.array([1.0, 5.0, 9.0])
    y_pred = np.array([2.0, 4.0, 10.0])
    a = float(MeanSquaredLogError()(y_true, y_pred))
    b = float(MeanSquaredLogError()(y_pred, y_true))
    assert a == pytest.approx(b, rel=1e-12)
    assert float(MeanSquaredLogError()(y_true, y_true)) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# psd_array_multitaper  (mne.time_frequency)
# Source: mne documentation (DPSS multitaper PSD, Thomson 1982). Identities
# used: the PSD of a pure sinusoid peaks at its frequency; the PSD is a
# quadratic form in the data, so scaling x by c scales the PSD by c**2; a
# constant signal has zero PSD once DC is removed.
# ---------------------------------------------------------------------------

def _sine(freq, sfreq, n):
    t = np.arange(n) / sfreq
    return np.sin(2.0 * np.pi * freq * t)


def test_psd_array_multitaper__sine_peaks_at_its_frequency():
    sfreq = 100.0
    x = _sine(10.0, sfreq, 1000)
    psd, freqs = psd_array_multitaper(x, sfreq=sfreq)
    peak = freqs[int(np.argmax(psd))]
    assert peak == pytest.approx(10.0, abs=0.2)


def test_psd_array_multitaper__quadratic_scaling_with_amplitude():
    # Identity: PSD is quadratic in x, so psd(c*x) = c**2 * psd(x).
    sfreq = 100.0
    x = _sine(10.0, sfreq, 1000) + 0.3 * _sine(23.0, sfreq, 1000)
    p1, _ = psd_array_multitaper(x, sfreq=sfreq)
    p3, _ = psd_array_multitaper(3.0 * x, sfreq=sfreq)
    np.testing.assert_allclose(p3, 9.0 * p1, rtol=1e-9, atol=1e-12)


def test_psd_array_multitaper__constant_signal_has_no_power_after_dc_removal():
    # Identity: with remove_dc=True a constant signal has zero deviation from
    # its mean, so the PSD is zero at all frequencies.
    x = np.full(512, 4.2)
    psd, _ = psd_array_multitaper(x, sfreq=100.0, remove_dc=True)
    assert np.max(np.abs(psd)) == pytest.approx(0.0, abs=1e-10)


def test_psd_array_multitaper__frequency_band_limits_are_respected():
    # Documented: fmin and fmax bound the returned frequencies.
    x = _sine(10.0, 100.0, 1000)
    _, freqs = psd_array_multitaper(x, sfreq=100.0, fmin=5.0, fmax=15.0)
    assert freqs.min() >= 5.0 - 1e-9
    assert freqs.max() <= 15.0 + 1e-9


# ---------------------------------------------------------------------------
# cholesky_update  (numpyro.distributions.util)
# Source: docstring: finds the Cholesky factor of L @ L.T + coef * x @ x.T.
# Identity: a positive-definite matrix has a unique lower-triangular Cholesky
# factor with positive diagonal, so the result must equal numpy's factor of
# that matrix.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("coef", [1.0, 2.5])
def test_cholesky_update__matches_direct_cholesky(coef):
    L = np.array([[2.0, 0.0, 0.0], [0.5, 1.5, 0.0], [-0.3, 0.8, 1.2]])
    x = np.array([0.4, -1.1, 0.7])
    target = L @ L.T + coef * np.outer(x, x)
    expected = np.linalg.cholesky(target)
    got = np.asarray(cholesky_update(L, x, coef))
    np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-10)


def test_cholesky_update__zero_coef_returns_original_factor():
    # Identity: with coef = 0 the target is L @ L.T, whose factor is L.
    L = np.array([[2.0, 0.0], [0.5, 1.5]])
    x = np.array([1.0, 2.0])
    got = np.asarray(cholesky_update(L, x, 0.0))
    np.testing.assert_allclose(got, L, rtol=1e-10, atol=1e-12)


def test_cholesky_update__result_is_lower_triangular_with_positive_diagonal():
    # Identity: a Cholesky factor is lower triangular with positive diagonal.
    L = np.array([[2.0, 0.0, 0.0], [0.5, 1.5, 0.0], [-0.3, 0.8, 1.2]])
    x = np.array([0.4, -1.1, 0.7])
    got = np.asarray(cholesky_update(L, x, 1.0))
    assert np.allclose(np.triu(got, 1), 0.0)
    assert np.all(np.diag(got) > 0.0)


# ---------------------------------------------------------------------------
# owa_cvrg_scenarios  (riskfolio)
# Source: docstring: OWA weights for the CVaR range of a Tx1 series with
# probabilities; beta defaults to alpha. The docstring gives no closed form,
# so the tests check the documented contract: shape, default behaviour, and
# the stated input requirements (ValueError for bad inputs).
# ---------------------------------------------------------------------------

def _returns(T=10):
    rng = np.arange(T, dtype=float)
    return (0.01 * (rng - 4.5)).reshape(-1, 1)


def test_owa_cvrg_scenarios__output_is_t_by_one():
    # Docstring: returns weights vector of size Tx1.
    T = 10
    X = _returns(T)
    probs = np.ones((T, 1)) / T
    w = rp.owa_cvrg_scenarios(X, probs, alpha=0.05)
    assert np.asarray(w).shape == (T, 1)


def test_owa_cvrg_scenarios__beta_defaults_to_alpha():
    # Docstring: "If None it duplicates alpha."
    T = 10
    X = _returns(T)
    probs = np.ones((T, 1)) / T
    w_default = rp.owa_cvrg_scenarios(X, probs, alpha=0.2)
    w_explicit = rp.owa_cvrg_scenarios(X, probs, alpha=0.2, beta=0.2)
    np.testing.assert_allclose(np.asarray(w_default), np.asarray(w_explicit), rtol=1e-12)


def test_owa_cvrg_scenarios__rejects_multicolumn_returns():
    # Docstring: returns must have Tx1 size.
    T = 6
    X = np.ones((T, 2))
    probs = np.ones((T, 1)) / T
    with pytest.raises(ValueError):
        rp.owa_cvrg_scenarios(X, probs)


def test_owa_cvrg_scenarios__rejects_probabilities_not_summing_to_one():
    # Docstring: probs must sum to one.
    T = 5
    X = _returns(T)
    probs = np.ones((T, 1)) / (2 * T)
    with pytest.raises(ValueError):
        rp.owa_cvrg_scenarios(X, probs)


# ---------------------------------------------------------------------------
# degree_days_below_approximation  (xclim.compute)
# Source: piecewise rule in the docstring Notes (after Spinoni et al. 2018),
# with thresh T, daily max Tx, min Tn, mean Tm:
#   T > Tx                : T - Tm
#   Tx >= T > Tm          : (T - Tn)/2 - (Tx - T)/4
#   Tm >= T > Tn          : (T - Tn)/4
#   Tn > T                : 0
# ---------------------------------------------------------------------------

def _day_series(tx, tn, tm, dates=None):
    if dates is None:
        dates = pd.date_range("2000-01-01", periods=len(tx), freq="D")
    coords = {"time": dates}
    mk = lambda v: xr.DataArray(
        np.asarray(v, dtype=float), dims=("time",), coords=coords, attrs={"units": "degC"}
    )
    return mk(tx), mk(tn), mk(tm)


def _dd(tx, tn, tm, thresh, freq="YS"):
    # xclim needs at least 3 dates to infer the sampling frequency, so each
    # single-day case is repeated over three identical days. The YS sum is then
    # three times the daily value.
    rep = 3
    tx, tn, tm = list(tx) * rep, list(tn) * rep, list(tm) * rep
    tasmax, tasmin, tas = _day_series(tx, tn, tm)
    out = xc.degree_days_below_approximation(tasmax, tasmin, tas, f"{thresh} degC", freq)
    return float(np.asarray(out.values).ravel()[0])


def test_degree_days_below_approximation__regime_threshold_above_max():
    # Docstring rule: thresh > tasmax -> thresh - tas. Here 10 - 5 = 5 per day, x3 days.
    assert _dd([8.0], [2.0], [5.0], 10.0) == pytest.approx(3 * 5.0, rel=1e-9)


def test_degree_days_below_approximation__regime_threshold_between_mean_and_max():
    # Docstring rule: tasmax >= thresh > tas -> (thresh - tasmin)/2 - (tasmax - thresh)/4.
    # Per day: (10 - 2)/2 - (14 - 10)/4 = 4 - 1 = 3, x3 days.
    assert _dd([14.0], [2.0], [8.0], 10.0) == pytest.approx(3 * 3.0, rel=1e-9)


def test_degree_days_below_approximation__regime_threshold_between_min_and_mean():
    # Docstring rule: tas >= thresh > tasmin -> (thresh - tasmin)/4 = (10 - 6)/4 = 1 per day, x3.
    assert _dd([12.0], [6.0], [11.0], 10.0) == pytest.approx(3 * 1.0, rel=1e-9)


def test_degree_days_below_approximation__no_contribution_above_threshold():
    # Docstring rule: tasmin > thresh -> 0.
    assert _dd([15.0], [11.0], [13.0], 10.0) == pytest.approx(0.0, abs=1e-12)


def test_degree_days_below_approximation__daily_values_sum_over_period():
    # Identity: the YS sum equals the sum of the daily contributions. Day 1 is
    # in the threshold-above-max regime (10 - 5 = 5); days 2 and 3 are in the
    # tas >= thresh > tasmin regime ((10 - 6)/4 = 1 each). Total 7.
    tx, tn, tm = [8.0, 12.0, 12.0], [2.0, 6.0, 6.0], [5.0, 11.0, 11.0]
    tasmax, tasmin, tas = _day_series(tx, tn, tm)
    out = xc.degree_days_below_approximation(tasmax, tasmin, tas, "10 degC", "YS")
    got = float(np.asarray(out.values).ravel()[0])
    assert got == pytest.approx(7.0, rel=1e-9)
