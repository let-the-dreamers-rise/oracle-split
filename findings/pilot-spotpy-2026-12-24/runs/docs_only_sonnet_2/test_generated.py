"""Unit tests for spotpy.objectivefunctions, written from SPEC.md only.

e = evaluation (observed), s = simulation.

Shared data set, worked by hand:
    E = [1, 2, 3, 4, 5]      mean 3,   sum 15, sum (e - 3)^2   = 10
    S = [2, 2, 4, 3, 7]      mean 3.6, sum 18, sum (s - 3.6)^2 = 17.2
    e - s = [-1, 0, -1, 1, -2]: sum -3, sum of |.| 5, sum of squares 7
    sum (e - 3)(s - 3.6) = 11

Behaviour the spec does not describe (unequal lengths, NaN, zero
denominators, empty input) is not tested.
"""
import math

import numpy as np
import pytest

import spotpy.objectivefunctions as of

E = [1.0, 2.0, 3.0, 4.0, 5.0]
S = [2.0, 2.0, 4.0, 3.0, 7.0]
R = 11 / math.sqrt(10 * 17.2)


def approx(value):
    return pytest.approx(value, rel=1e-9, abs=1e-12)


def scaled(values, factor):
    return [factor * v for v in values]


def shifted(values, offset):
    return [v + offset for v in values]


# --------------------------------------------------------------------------
# agreementindex (Willmott 1981)
# --------------------------------------------------------------------------
def test_agreementindex__hand_computed_value():
    # denominator: (|s-3| + |e-3|)^2 = 9 + 4 + 1 + 1 + 36 = 51
    assert of.agreementindex(E, S) == approx(1 - 7 / 51)


def test_agreementindex__perfect_fit_is_one():
    assert of.agreementindex(E, list(E)) == approx(1.0)


def test_agreementindex__constant_mean_simulation_is_zero():
    # s = mean(e): numerator and denominator are both sum (e - mean)^2
    assert of.agreementindex(E, [3.0] * 5) == approx(0.0)


def test_agreementindex__mirrored_simulation_is_zero():
    # s = 6 - e: every term is (2(e-3))^2 in numerator and denominator
    assert of.agreementindex(E, [5.0, 4.0, 3.0, 2.0, 1.0]) == approx(0.0)


def test_agreementindex__unchanged_by_common_shift_and_scale():
    e = shifted(scaled(E, 4.0), 10.0)
    s = shifted(scaled(S, 4.0), 10.0)
    assert of.agreementindex(e, s) == approx(1 - 7 / 51)


# --------------------------------------------------------------------------
# bias
# --------------------------------------------------------------------------
def test_bias__hand_computed_value():
    assert of.bias(E, S) == approx(-0.6)


def test_bias__perfect_fit_is_zero():
    assert of.bias(E, list(E)) == approx(0.0)


def test_bias__positive_when_simulation_underestimates():
    assert of.bias(E, shifted(E, -2.0)) == approx(2.0)


def test_bias__sign_flips_when_arguments_swap():
    assert of.bias(S, E) == approx(0.6)


def test_bias__opposite_errors_cancel():
    assert of.bias([1.0, 3.0], [3.0, 1.0]) == approx(0.0)


# --------------------------------------------------------------------------
# correlationcoefficient
# --------------------------------------------------------------------------
def test_correlationcoefficient__hand_computed_value():
    assert of.correlationcoefficient(E, S) == approx(R)


def test_correlationcoefficient__increasing_linear_relation_is_one():
    s = shifted(scaled(E, 2.5), -7.0)
    assert of.correlationcoefficient(E, s) == approx(1.0)


def test_correlationcoefficient__decreasing_linear_relation_is_minus_one():
    s = shifted(scaled(E, -3.0), 20.0)
    assert of.correlationcoefficient(E, s) == approx(-1.0)


def test_correlationcoefficient__orthogonal_deviations_give_zero():
    assert of.correlationcoefficient(
        [1.0, 2.0, 3.0], [1.0, 2.0, 1.0]) == approx(0.0)


def test_correlationcoefficient__symmetric_in_its_arguments():
    assert of.correlationcoefficient(S, E) == approx(R)


# --------------------------------------------------------------------------
# covariance (documented with 1/N, not 1/(N-1))
# --------------------------------------------------------------------------
def test_covariance__hand_computed_value_divides_by_n():
    assert of.covariance(E, S) == approx(11 / 5)


def test_covariance__with_itself_is_population_variance():
    assert of.covariance(E, list(E)) == approx(2.0)


def test_covariance__constant_simulation_is_zero():
    assert of.covariance(E, [4.0] * 5) == approx(0.0)


def test_covariance__unchanged_by_separate_shifts():
    assert of.covariance(shifted(E, 100.0), shifted(S, -50.0)) == approx(2.2)


def test_covariance__bilinear_in_scale_factors():
    assert of.covariance(scaled(E, 2.0), scaled(S, -3.0)) == approx(-13.2)


# --------------------------------------------------------------------------
# decomposed_mse (Kobayashi and Salam 2000)
# The paper uses the 1/n standard deviation, so the three terms add to MSE.
# --------------------------------------------------------------------------
def test_decomposed_mse__equals_mse_on_shared_data():
    assert of.decomposed_mse(E, S) == approx(1.4)


def test_decomposed_mse__perfect_fit_is_zero():
    assert of.decomposed_mse(E, list(E)) == approx(0.0)


def test_decomposed_mse__constant_offset_leaves_only_squared_bias():
    assert of.decomposed_mse(E, shifted(E, 3.0)) == approx(9.0)


def test_decomposed_mse__pure_scaling_about_the_mean():
    # s - 3 = 2 (e - 3): bias 0, r = 1, so only SDSD = sd(e)^2 = 2 remains
    assert of.decomposed_mse(E, [-1.0, 1.0, 3.0, 5.0, 7.0]) == approx(2.0)


def test_decomposed_mse__pure_lack_of_correlation():
    # reversed series: bias 0, equal sd, r = -1, so LCS = 4 var = 8
    assert of.decomposed_mse(E, E[::-1]) == approx(8.0)


# --------------------------------------------------------------------------
# kge (Gupta et al. 2009):
# 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2), alpha = sd_s/sd_e,
# beta = mean_s/mean_e.
# The order (kge, cc, alpha, beta) for return_all is read from the order in
# which the docstring lists the outputs.
# --------------------------------------------------------------------------
def test_kge__hand_computed_value():
    alpha = math.sqrt(17.2 / 10)
    beta = 1.2
    expected = 1 - math.sqrt((R - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    assert of.kge(E, S) == approx(expected)


def test_kge__perfect_fit_is_one():
    assert of.kge(E, list(E)) == approx(1.0)


def test_kge__doubled_simulation():
    # r = 1, alpha = 2, beta = 2
    assert of.kge(E, scaled(E, 2.0)) == approx(1 - math.sqrt(2))


def test_kge__constant_offset_changes_only_beta():
    # r = 1, alpha = 1, beta = 2
    assert of.kge(E, shifted(E, 3.0)) == approx(0.0)


def test_kge__return_all_gives_components():
    kge, cc, alpha, beta = of.kge(E, S, return_all=True)
    assert cc == approx(R)
    assert alpha == approx(math.sqrt(1.72))
    assert beta == approx(1.2)
    assert kge == approx(of.kge(E, S))


# --------------------------------------------------------------------------
# kge_non_parametric (Pool, Vis and Seibert 2018):
# 1 - sqrt((r_spearman-1)^2 + (alpha_np-1)^2 + (beta-1)^2),
# alpha_np = 1 - 0.5 sum |sorted(s)/sum(s) - sorted(e)/sum(e)|
# The docstring calls alpha a "ratio of the standard deviation", which is not
# the paper's definition. alpha is asserted on its own only where both
# definitions give the same number.
# --------------------------------------------------------------------------
NP_E = [1.0, 2.0, 3.0, 4.0, 10.0]
NP_S = [4.0, 2.0, 6.0, 8.0, 30.0]
# Spearman: one adjacent rank swap, 1 - 6*2/(5*24) = 0.9
# alpha_np: 1 - 0.5*(.01 + .02 + .03 + .04 + .10) = 0.9
# beta: 50/20 = 2.5
NP_EXPECTED = 1 - math.sqrt(0.1 ** 2 + 0.1 ** 2 + 1.5 ** 2)


def test_kge_non_parametric__hand_computed_value_from_paper():
    assert of.kge_non_parametric(NP_E, NP_S) == approx(NP_EXPECTED)


def test_kge_non_parametric__perfect_fit_is_one():
    assert of.kge_non_parametric(E, list(E)) == approx(1.0)


def test_kge_non_parametric__doubled_simulation_differs_only_in_beta():
    # r_s = 1, alpha_np = 1 (same normalised flow duration curve), beta = 2
    assert of.kge_non_parametric(E, scaled(E, 2.0)) == approx(0.0)


def test_kge_non_parametric__reversed_series():
    # r_s = -1, identical sorted values so alpha_np = 1, beta = 1
    assert of.kge_non_parametric(E, E[::-1]) == approx(-1.0)


def test_kge_non_parametric__return_all_rank_correlation_and_beta():
    kge, cc, _alpha, beta = of.kge_non_parametric(NP_E, NP_S, return_all=True)
    assert kge == approx(NP_EXPECTED)
    assert cc == approx(0.9)
    assert beta == approx(2.5)


def test_kge_non_parametric__return_all_alpha_for_permuted_series():
    # a permutation has the same sd and the same sorted values: alpha = 1
    result = of.kge_non_parametric(E, E[::-1], return_all=True)
    assert result[2] == approx(1.0)


# --------------------------------------------------------------------------
# log_p
# The spec gives no formula, distribution or paper, so there are NO value
# tests. Only the documented float return and general purity are checked.
# --------------------------------------------------------------------------
def test_log_p__returns_a_scalar_float():
    result = of.log_p(E, S)
    assert np.ndim(result) == 0
    assert isinstance(result, (float, np.floating))


def test_log_p__same_input_gives_same_result():
    np.testing.assert_equal(of.log_p(E, S), of.log_p(E, S))


def test_log_p__does_not_modify_inputs():
    e, s = list(E), list(S)
    of.log_p(e, s)
    assert e == E
    assert s == S


# --------------------------------------------------------------------------
# lognashsutcliffe
# The documented formula is malformed: unbalanced brackets and a trailing
# "-1)*-1". It is read here as 1 - ratio, which is also (ratio - 1)*-1, with
# log(mean(e)) in the denominator as written (not mean(log(e))).
# The ratio does not depend on the base of the logarithm.
# --------------------------------------------------------------------------
LOG_E = [1.0, 10.0, 100.0]        # mean 37
LOG_S = [2.0, 10.0, 50.0]
LOG_EXPECTED = 1 - (2 * math.log10(2) ** 2) / sum(
    (math.log10(v) - math.log10(37.0)) ** 2 for v in LOG_E)


def test_lognashsutcliffe__hand_computed_value_uses_log_of_mean():
    assert of.lognashsutcliffe(LOG_E, LOG_S) == approx(LOG_EXPECTED)


def test_lognashsutcliffe__perfect_fit_is_one():
    assert of.lognashsutcliffe(LOG_E, list(LOG_E)) == approx(1.0)


def test_lognashsutcliffe__unchanged_by_common_positive_scale():
    result = of.lognashsutcliffe(scaled(LOG_E, 7.0), scaled(LOG_S, 7.0))
    assert result == approx(LOG_EXPECTED)


def test_lognashsutcliffe__scalar_epsilon_is_added_to_both_series():
    # zeros in the data, epsilon = 1 recovers LOG_E and LOG_S
    result = of.lognashsutcliffe(
        [0.0, 9.0, 99.0], [1.0, 9.0, 49.0], epsilon=1.0)
    assert result == approx(LOG_EXPECTED)


def test_lognashsutcliffe__list_epsilon_is_added_elementwise():
    result = of.lognashsutcliffe(
        [0.0, 8.0, 97.0], [1.0, 8.0, 47.0], epsilon=[1.0, 2.0, 3.0])
    assert result == approx(LOG_EXPECTED)


# --------------------------------------------------------------------------
# mae
# --------------------------------------------------------------------------
def test_mae__hand_computed_value():
    assert of.mae(E, S) == approx(1.0)


def test_mae__perfect_fit_is_zero():
    assert of.mae(E, list(E)) == approx(0.0)


def test_mae__opposite_errors_do_not_cancel():
    assert of.mae([1.0, 3.0], [3.0, 1.0]) == approx(2.0)


def test_mae__symmetric_in_its_arguments():
    assert of.mae(S, E) == approx(1.0)


def test_mae__scales_with_absolute_value_of_factor():
    assert of.mae(scaled(E, -4.0), scaled(S, -4.0)) == approx(4.0)


# --------------------------------------------------------------------------
# mse
# --------------------------------------------------------------------------
def test_mse__hand_computed_value():
    assert of.mse(E, S) == approx(1.4)


def test_mse__perfect_fit_is_zero():
    assert of.mse(E, list(E)) == approx(0.0)


def test_mse__constant_offset_gives_offset_squared():
    assert of.mse(E, shifted(E, -3.0)) == approx(9.0)


def test_mse__symmetric_in_its_arguments():
    assert of.mse(S, E) == approx(1.4)


def test_mse__scales_with_square_of_factor():
    assert of.mse(scaled(E, 3.0), scaled(S, 3.0)) == approx(12.6)


# --------------------------------------------------------------------------
# nashsutcliffe
# --------------------------------------------------------------------------
def test_nashsutcliffe__hand_computed_value():
    assert of.nashsutcliffe(E, S) == approx(0.3)


def test_nashsutcliffe__perfect_fit_is_one():
    assert of.nashsutcliffe(E, list(E)) == approx(1.0)


def test_nashsutcliffe__mean_of_observations_is_zero():
    assert of.nashsutcliffe(E, [3.0] * 5) == approx(0.0)


def test_nashsutcliffe__can_be_negative():
    # reversed series: 1 - 40/10
    assert of.nashsutcliffe(E, E[::-1]) == approx(-3.0)


def test_nashsutcliffe__denominator_uses_observations():
    # swapping arguments changes the denominator to 17.2
    assert of.nashsutcliffe(S, E) == approx(1 - 7 / 17.2)


# --------------------------------------------------------------------------
# pbias
# --------------------------------------------------------------------------
def test_pbias__hand_computed_value():
    assert of.pbias(E, S) == approx(-20.0)


def test_pbias__perfect_fit_is_zero():
    assert of.pbias(E, list(E)) == approx(0.0)


def test_pbias__all_zero_simulation_is_one_hundred():
    assert of.pbias(E, [0.0] * 5) == approx(100.0)


def test_pbias__denominator_uses_observations():
    assert of.pbias(S, E) == approx(100 * 3 / 18)


def test_pbias__unchanged_by_common_scale():
    assert of.pbias(scaled(E, 8.0), scaled(S, 8.0)) == approx(-20.0)


# --------------------------------------------------------------------------
# rmse
# --------------------------------------------------------------------------
def test_rmse__hand_computed_value():
    assert of.rmse(E, S) == approx(math.sqrt(1.4))


def test_rmse__perfect_fit_is_zero():
    assert of.rmse(E, list(E)) == approx(0.0)


def test_rmse__negative_offset_gives_positive_error():
    assert of.rmse(E, shifted(E, -3.0)) == approx(3.0)


def test_rmse__symmetric_in_its_arguments():
    assert of.rmse(S, E) == approx(math.sqrt(1.4))


def test_rmse__scales_with_absolute_value_of_factor():
    result = of.rmse(scaled(E, -2.0), scaled(S, -2.0))
    assert result == approx(2 * math.sqrt(1.4))


# --------------------------------------------------------------------------
# rrmse
# --------------------------------------------------------------------------
def test_rrmse__hand_computed_value():
    assert of.rrmse(E, S) == approx(math.sqrt(1.4) / 3)


def test_rrmse__perfect_fit_is_zero():
    assert of.rrmse(E, list(E)) == approx(0.0)


def test_rrmse__divides_by_mean_of_observations():
    assert of.rrmse(S, E) == approx(math.sqrt(1.4) / 3.6)


def test_rrmse__unchanged_by_common_positive_scale():
    result = of.rrmse(scaled(E, 5.0), scaled(S, 5.0))
    assert result == approx(math.sqrt(1.4) / 3)


def test_rrmse__negative_observed_mean_gives_negative_value():
    # formula divides by the signed mean
    result = of.rrmse(scaled(E, -1.0), scaled(S, -1.0))
    assert result == approx(-math.sqrt(1.4) / 3)


# --------------------------------------------------------------------------
# rsquared (square of Pearson r, not 1 - SSres/SStot)
# --------------------------------------------------------------------------
def test_rsquared__hand_computed_value():
    assert of.rsquared(E, S) == approx(121 / 172)


def test_rsquared__perfect_fit_is_one():
    assert of.rsquared(E, list(E)) == approx(1.0)


def test_rsquared__negative_linear_relation_is_one():
    assert of.rsquared(E, E[::-1]) == approx(1.0)


def test_rsquared__ignores_offset_and_scale_of_simulation():
    s = shifted(scaled(S, 10.0), 500.0)
    assert of.rsquared(E, s) == approx(121 / 172)


def test_rsquared__uncorrelated_series_is_zero():
    assert of.rsquared([1.0, 2.0, 3.0], [1.0, 2.0, 1.0]) == approx(0.0)


# --------------------------------------------------------------------------
# rsr (Moriasi et al. 2007): RMSE / standard deviation of observations,
# i.e. sqrt(sum (e-s)^2) / sqrt(sum (e - mean e)^2)
# --------------------------------------------------------------------------
def test_rsr__hand_computed_value():
    assert of.rsr(E, S) == approx(math.sqrt(0.7))


def test_rsr__perfect_fit_is_zero():
    assert of.rsr(E, list(E)) == approx(0.0)


def test_rsr__mean_of_observations_is_one():
    assert of.rsr(E, [3.0] * 5) == approx(1.0)


def test_rsr__denominator_uses_observations():
    assert of.rsr(S, E) == approx(math.sqrt(7 / 17.2))


def test_rsr__unchanged_by_common_shift_and_scale():
    e = shifted(scaled(E, 3.0), 11.0)
    s = shifted(scaled(S, 3.0), 11.0)
    assert of.rsr(e, s) == approx(math.sqrt(0.7))


# --------------------------------------------------------------------------
# volume_error
# Documented formula: sum(s - e) / sum(s). The denominator is the simulation.
# --------------------------------------------------------------------------
def test_volume_error__hand_computed_value():
    assert of.volume_error(E, S) == approx(3 / 18)


def test_volume_error__perfect_fit_is_zero():
    assert of.volume_error(E, list(E)) == approx(0.0)


def test_volume_error__doubled_simulation_is_one_half():
    # divided by sum(e) this would be 1.0
    assert of.volume_error(E, scaled(E, 2.0)) == approx(0.5)


def test_volume_error__underestimate_is_negative():
    assert of.volume_error(E, scaled(E, 0.5)) == approx(-1.0)


def test_volume_error__depends_only_on_totals():
    assert of.volume_error(E, E[::-1]) == approx(0.0)
