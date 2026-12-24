"""Tests for spotpy.objectivefunctions, written from SPEC.md only.

Symbols follow the docstrings: e = evaluation (observed), s = simulation.
Behaviour the documentation is silent on (zero denominators, NaN, unequal
lengths, empty input) is deliberately not tested.

Shared worked example:
    e = [1, 2, 3, 4], s = [2, 2, 4, 6]
    mean(e) = 2.5, mean(s) = 3.5, e - s = [-1, 0, -1, -2]
    sum((e-s)^2) = 6, sum((e-mean e)^2) = 5, sum((s-mean s)^2) = 11
    sum((e-mean e)(s-mean s)) = 7
"""
from math import log, sqrt

import pytest

import spotpy.objectivefunctions as of

E = [1.0, 2.0, 3.0, 4.0]
S = [2.0, 2.0, 4.0, 6.0]
R = 7.0 / sqrt(55.0)  # Pearson r of (E, S)


def approx(value):
    return pytest.approx(value, rel=1e-9, abs=1e-9)


def shifted(values, c):
    return [v + c for v in values]


def scaled(values, k):
    return [v * k for v in values]


# --- agreementindex ---------------------------------------------------------

def test_agreementindex__worked_example():
    # |s - 2.5| + |e - 2.5| = [2, 1, 2, 5], squares sum to 34
    assert of.agreementindex(E, S) == approx(1 - 6 / 34)


def test_agreementindex__perfect_fit_is_one():
    assert of.agreementindex(E, list(E)) == approx(1.0)


def test_agreementindex__constant_simulation_at_observed_mean_is_zero():
    # numerator and denominator are both sum((e - mean e)^2)
    assert of.agreementindex(E, [2.5] * 4) == approx(0.0)


def test_agreementindex__invariant_to_common_shift_and_scale():
    e = shifted(scaled(E, 3.0), 10.0)
    s = shifted(scaled(S, 3.0), 10.0)
    assert of.agreementindex(e, s) == approx(1 - 6 / 34)


# --- bias -------------------------------------------------------------------

def test_bias__worked_example():
    assert of.bias(E, S) == approx(-1.0)


def test_bias__sign_is_evaluation_minus_simulation():
    assert of.bias(shifted(E, 2.0), E) == approx(2.0)
    assert of.bias(E, shifted(E, 2.0)) == approx(-2.0)


def test_bias__errors_cancel():
    assert of.bias([1.0, 5.0], [3.0, 3.0]) == approx(0.0)


def test_bias__perfect_fit_is_zero():
    assert of.bias(E, list(E)) == approx(0.0)


# --- correlationcoefficient -------------------------------------------------

def test_correlationcoefficient__worked_example():
    assert of.correlationcoefficient(E, S) == approx(R)


def test_correlationcoefficient__increasing_linear_map_is_one():
    assert of.correlationcoefficient(E, shifted(scaled(E, 3.0), 7.0)) == approx(1.0)


def test_correlationcoefficient__decreasing_linear_map_is_minus_one():
    assert of.correlationcoefficient(E, shifted(scaled(E, -2.0), 9.0)) == approx(-1.0)


def test_correlationcoefficient__symmetric_in_arguments():
    assert of.correlationcoefficient(S, E) == approx(R)


def test_correlationcoefficient__orthogonal_deviations_give_zero():
    assert of.correlationcoefficient(E, [1.0, -1.0, -1.0, 1.0]) == approx(0.0)


# --- covariance -------------------------------------------------------------

def test_covariance__worked_example_divides_by_n():
    assert of.covariance(E, S) == approx(7 / 4)


def test_covariance__with_itself_is_population_variance():
    assert of.covariance(E, list(E)) == approx(5 / 4)


def test_covariance__unchanged_by_shifting_either_series():
    assert of.covariance(shifted(E, 100.0), shifted(S, -50.0)) == approx(7 / 4)


def test_covariance__scales_with_each_argument():
    assert of.covariance(scaled(E, 2.0), scaled(S, -3.0)) == approx(-6 * 7 / 4)


# --- decomposed_mse ---------------------------------------------------------
# sigma is taken as the population standard deviation, as in Kobayashi and
# Salam (2000); only then do the three terms add up to the MSE.

def test_decomposed_mse__worked_example_equals_mse():
    assert of.decomposed_mse(E, S) == approx(1.5)


def test_decomposed_mse__perfect_fit_is_zero():
    assert of.decomposed_mse(E, list(E)) == approx(0.0)


def test_decomposed_mse__pure_offset_gives_squared_bias():
    # SDSD = 0 and LCS = 0
    assert of.decomposed_mse(E, shifted(E, 3.0)) == approx(9.0)


def test_decomposed_mse__pure_spread_difference_gives_sdsd():
    # same mean, r = 1, sigma(s) = 2 sigma(e), so SDSD = var(e) = 1.25
    s = [2.5 + 2 * (v - 2.5) for v in E]
    assert of.decomposed_mse(E, s) == approx(1.25)


def test_decomposed_mse__reordered_values_give_lack_of_correlation():
    # same mean and sigma, r = 0.8: LCS = 2 * 1.25 * 0.2
    assert of.decomposed_mse(E, [2.0, 1.0, 3.0, 4.0]) == approx(0.5)


# --- kge (Gupta et al., 2009) -----------------------------------------------
# alpha = sigma(s)/sigma(e), beta = mean(s)/mean(e);
# return_all order follows the docstring: kge, cc, alpha, beta.

def _kge(r, alpha, beta):
    return 1 - sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def test_kge__worked_example():
    assert of.kge(E, S) == approx(_kge(R, sqrt(11 / 5), 1.4))


def test_kge__perfect_fit_is_one():
    assert of.kge(E, list(E)) == approx(1.0)


def test_kge__return_all_components():
    kge, cc, alpha, beta = of.kge(E, S, return_all=True)
    assert cc == approx(R)
    assert alpha == approx(sqrt(11 / 5))
    assert beta == approx(1.4)
    assert kge == approx(_kge(R, sqrt(11 / 5), 1.4))


def test_kge__doubled_simulation():
    # r = 1, alpha = 2, beta = 2
    assert of.kge(E, scaled(E, 2.0)) == approx(1 - sqrt(2.0))


def test_kge__offset_simulation_only_affects_beta():
    kge, cc, alpha, beta = of.kge(E, shifted(E, 2.5), return_all=True)
    assert (cc, alpha, beta) == (approx(1.0), approx(1.0), approx(2.0))
    assert kge == approx(0.0)


# --- kge_non_parametric (Pool et al., 2018) ---------------------------------
# r = Spearman rank correlation, beta = mean(s)/mean(e),
# alpha = 1 - 0.5 * sum |sorted(s)/(n mean s) - sorted(e)/(n mean e)|.
# The docstring calls alpha a "ratio of the standard deviation", which is not
# the paper's definition, so alpha is asserted only where both give 1.

def test_kge_non_parametric__perfect_fit_is_one():
    assert of.kge_non_parametric(E, list(E)) == approx(1.0)


def test_kge_non_parametric__reordered_values():
    # same distribution (alpha = beta = 1), rank correlation 0.8
    kge, cc, alpha, beta = of.kge_non_parametric(
        E, [2.0, 1.0, 3.0, 4.0], return_all=True
    )
    assert cc == approx(0.8)
    assert alpha == approx(1.0)
    assert beta == approx(1.0)
    assert kge == approx(0.8)


def test_kge_non_parametric__uses_rank_correlation():
    # monotone but nonlinear: Spearman is 1, Pearson is below 1
    _, cc, _, beta = of.kge_non_parametric(
        E, [1.0, 4.0, 9.0, 16.0], return_all=True
    )
    assert cc == approx(1.0)
    assert beta == approx(3.0)


def test_kge_non_parametric__flow_duration_curve_variability():
    # normalised curves differ by [2, 2, 0, 4]/30, so alpha = 13/15; beta = 3
    expected = 1 - sqrt((13 / 15 - 1) ** 2 + (3 - 1) ** 2)
    assert of.kge_non_parametric(E, [1.0, 4.0, 9.0, 16.0]) == approx(expected)


def test_kge_non_parametric__scaled_simulation_only_affects_beta():
    # normalised flow duration curves are identical under scaling
    assert of.kge_non_parametric(E, scaled(E, 1.5)) == approx(0.5)


# --- log_p ------------------------------------------------------------------
# The documentation gives no formula, distribution or paper: no value tests.
# Only the documented return type is checked.

def test_log_p__returns_float_for_worked_example():
    assert isinstance(of.log_p(E, S), float)


def test_log_p__returns_float_for_perfect_fit():
    assert isinstance(of.log_p(E, list(E)), float)


def test_log_p__returns_float_for_longer_series():
    e = [float(i) for i in range(1, 51)]
    assert isinstance(of.log_p(e, shifted(e, 0.5)), float)


# --- lognashsutcliffe -------------------------------------------------------
# The documented formula ends in an unbalanced "-1)*-1". These tests follow
# its leading part, NSE = 1 - num/den, with log(mean(e)) as written (not the
# mean of log(e)).

LE = [1.0, 2.0, 4.0, 9.0]  # mean = 4
LS = [2.0, 2.0, 4.0, 9.0]


def _log_den():
    return log(1 / 4) ** 2 + log(2 / 4) ** 2 + log(9 / 4) ** 2


def test_lognashsutcliffe__worked_example():
    assert of.lognashsutcliffe(LE, LS) == approx(1 - log(0.5) ** 2 / _log_den())


def test_lognashsutcliffe__perfect_fit_is_one():
    assert of.lognashsutcliffe(LE, list(LE)) == approx(1.0)


def test_lognashsutcliffe__constant_simulation_at_observed_mean_is_zero():
    assert of.lognashsutcliffe(LE, [4.0] * 4) == approx(0.0)


def test_lognashsutcliffe__invariant_to_common_scale():
    expected = 1 - log(0.5) ** 2 / _log_den()
    assert of.lognashsutcliffe(scaled(LE, 10.0), scaled(LS, 10.0)) == approx(expected)


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    expected = of.lognashsutcliffe(shifted(LE, 1.0), shifted(LS, 1.0))
    assert of.lognashsutcliffe(LE, LS, epsilon=1.0) == approx(expected)


def test_lognashsutcliffe__epsilon_allows_zero_values():
    # after adding 1: e = [1, 2, 4, 9], s = [2, 2, 4, 9]
    result = of.lognashsutcliffe(
        [0.0, 1.0, 3.0, 8.0], [1.0, 1.0, 3.0, 8.0], epsilon=1.0
    )
    assert result == approx(1 - log(0.5) ** 2 / _log_den())


# --- mae --------------------------------------------------------------------

def test_mae__worked_example():
    assert of.mae(E, S) == approx(1.0)


def test_mae__errors_of_opposite_sign_do_not_cancel():
    assert of.mae([1.0, 5.0], [3.0, 3.0]) == approx(2.0)


def test_mae__symmetric_in_arguments():
    assert of.mae(S, E) == approx(1.0)


def test_mae__perfect_fit_is_zero():
    assert of.mae(E, list(E)) == approx(0.0)


# --- mse --------------------------------------------------------------------

def test_mse__worked_example():
    assert of.mse(E, S) == approx(1.5)


def test_mse__constant_offset_is_offset_squared():
    assert of.mse(E, shifted(E, -3.0)) == approx(9.0)


def test_mse__symmetric_in_arguments():
    assert of.mse(S, E) == approx(1.5)


def test_mse__perfect_fit_is_zero():
    assert of.mse(E, list(E)) == approx(0.0)


# --- nashsutcliffe ----------------------------------------------------------

def test_nashsutcliffe__worked_example_can_be_negative():
    assert of.nashsutcliffe(E, S) == approx(1 - 6 / 5)


def test_nashsutcliffe__perfect_fit_is_one():
    assert of.nashsutcliffe(E, list(E)) == approx(1.0)


def test_nashsutcliffe__observed_mean_as_simulation_is_zero():
    assert of.nashsutcliffe(E, [2.5] * 4) == approx(0.0)


def test_nashsutcliffe__invariant_to_common_shift_and_scale():
    e = shifted(scaled(E, 4.0), 3.0)
    s = shifted(scaled(S, 4.0), 3.0)
    assert of.nashsutcliffe(e, s) == approx(-0.2)


# --- pbias ------------------------------------------------------------------

def test_pbias__worked_example():
    assert of.pbias(E, S) == approx(-40.0)


def test_pbias__underestimation_is_positive():
    assert of.pbias(E, scaled(E, 0.5)) == approx(50.0)


def test_pbias__invariant_to_common_scale():
    assert of.pbias(scaled(E, 7.0), scaled(S, 7.0)) == approx(-40.0)


def test_pbias__perfect_fit_is_zero():
    assert of.pbias(E, list(E)) == approx(0.0)


# --- rmse -------------------------------------------------------------------

def test_rmse__worked_example():
    assert of.rmse(E, S) == approx(sqrt(1.5))


def test_rmse__constant_offset_is_its_magnitude():
    assert of.rmse(E, shifted(E, -3.0)) == approx(3.0)


def test_rmse__scales_with_common_factor():
    assert of.rmse(scaled(E, 5.0), scaled(S, 5.0)) == approx(5 * sqrt(1.5))


def test_rmse__perfect_fit_is_zero():
    assert of.rmse(E, list(E)) == approx(0.0)


# --- rrmse ------------------------------------------------------------------

def test_rrmse__worked_example_divides_by_observed_mean():
    assert of.rrmse(E, S) == approx(sqrt(1.5) / 2.5)


def test_rrmse__invariant_to_common_scale():
    assert of.rrmse(scaled(E, 5.0), scaled(S, 5.0)) == approx(sqrt(1.5) / 2.5)


def test_rrmse__negative_observed_mean_gives_negative_value():
    # the formula divides by mean(e), not by its absolute value
    assert of.rrmse(scaled(E, -1.0), scaled(S, -1.0)) == approx(-sqrt(1.5) / 2.5)


def test_rrmse__perfect_fit_is_zero():
    assert of.rrmse(E, list(E)) == approx(0.0)


# --- rsquared ---------------------------------------------------------------

def test_rsquared__worked_example():
    assert of.rsquared(E, S) == approx(49 / 55)


def test_rsquared__any_nonconstant_linear_map_is_one():
    assert of.rsquared(E, shifted(scaled(E, 3.0), 7.0)) == approx(1.0)
    assert of.rsquared(E, shifted(scaled(E, -2.0), 9.0)) == approx(1.0)


def test_rsquared__symmetric_in_arguments():
    assert of.rsquared(S, E) == approx(49 / 55)


def test_rsquared__orthogonal_deviations_give_zero():
    assert of.rsquared(E, [1.0, -1.0, -1.0, 1.0]) == approx(0.0)


# --- rsr (Moriasi et al., 2007) ---------------------------------------------
# RSR = sqrt(sum((e-s)^2)) / sqrt(sum((e - mean e)^2))

def test_rsr__worked_example():
    assert of.rsr(E, S) == approx(sqrt(6 / 5))


def test_rsr__perfect_fit_is_zero():
    assert of.rsr(E, list(E)) == approx(0.0)


def test_rsr__observed_mean_as_simulation_is_one():
    assert of.rsr(E, [2.5] * 4) == approx(1.0)


def test_rsr__invariant_to_common_shift_and_scale():
    e = shifted(scaled(E, 4.0), 3.0)
    s = shifted(scaled(S, 4.0), 3.0)
    assert of.rsr(e, s) == approx(sqrt(6 / 5))


# --- volume_error -----------------------------------------------------------
# Documented formula: sum(s - e) / sum(s).

def test_volume_error__worked_example_divides_by_simulated_sum():
    assert of.volume_error(E, S) == approx(4 / 14)


def test_volume_error__underestimation_is_negative():
    assert of.volume_error(E, scaled(E, 0.5)) == approx(-1.0)


def test_volume_error__equal_totals_give_zero():
    assert of.volume_error(E, [4.0, 3.0, 2.0, 1.0]) == approx(0.0)


def test_volume_error__invariant_to_common_scale():
    assert of.volume_error(scaled(E, 7.0), scaled(S, 7.0)) == approx(4 / 14)
