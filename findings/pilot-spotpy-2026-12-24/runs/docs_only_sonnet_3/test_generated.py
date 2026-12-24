"""Unit tests for spotpy.objectivefunctions, derived from SPEC.md only.

Expected values come from the documented formulas, the papers the docstrings
cite, or mathematical identities. Behaviour the documentation does not define
(empty input, unequal lengths, NaN, zero denominators) is not tested.
"""
import math

import pytest

import spotpy.objectivefunctions as of

# Shared hand-computed data set.
#   mean(E) = 3, mean(S) = 4, E - S = [-1, 0, -1, 0, -3]
#   E deviations = [-2, -1, 0, 1, 2]    -> sum of squares 10
#   S deviations = [-2, -2, 0, 0, 4]    -> sum of squares 24
#   sum of cross products = 14
E = [1.0, 2.0, 3.0, 4.0, 5.0]
S = [2.0, 2.0, 4.0, 4.0, 8.0]
R = 14.0 / math.sqrt(10.0 * 24.0)


def approx(value):
    return pytest.approx(value, rel=1e-9, abs=1e-12)


def shifted(values, c):
    return [v + c for v in values]


def scaled(values, c):
    return [v * c for v in values]


# --------------------------------------------------------------------------
# agreementindex: d = 1 - sum((e-s)^2) / sum((|s-mean_e| + |e-mean_e|)^2)
# --------------------------------------------------------------------------
def test_agreementindex__hand_computed_value():
    # |s-3| + |e-3| = [3, 2, 1, 2, 7] -> sum of squares 67
    assert of.agreementindex(E, S) == approx(1.0 - 11.0 / 67.0)


def test_agreementindex__perfect_simulation_is_one():
    assert of.agreementindex(E, list(E)) == approx(1.0)


def test_agreementindex__constant_mean_simulation_is_zero():
    # s = mean_e makes numerator and denominator identical
    assert of.agreementindex(E, [3.0] * 5) == approx(0.0)


def test_agreementindex__mirrored_simulation_is_zero():
    # s = 2*mean_e - e: |e-s| = 2|e-mean_e| = |s-mean_e| + |e-mean_e|
    assert of.agreementindex(E, [6.0 - v for v in E]) == approx(0.0)


def test_agreementindex__invariant_to_common_shift_and_scale():
    moved_e = shifted(scaled(E, 2.5), 7.0)
    moved_s = shifted(scaled(S, 2.5), 7.0)
    assert of.agreementindex(moved_e, moved_s) == approx(1.0 - 11.0 / 67.0)


# --------------------------------------------------------------------------
# bias: mean(e - s)
# --------------------------------------------------------------------------
def test_bias__hand_computed_value():
    assert of.bias(E, S) == approx(-1.0)


def test_bias__sign_is_positive_when_simulation_underestimates():
    assert of.bias(E, shifted(E, -2.0)) == approx(2.0)


def test_bias__antisymmetric_in_arguments():
    assert of.bias(S, E) == approx(1.0)


def test_bias__errors_of_opposite_sign_cancel():
    assert of.bias([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == approx(0.0)


# --------------------------------------------------------------------------
# correlationcoefficient: Pearson r
# --------------------------------------------------------------------------
def test_correlationcoefficient__hand_computed_value():
    assert of.correlationcoefficient(E, S) == approx(R)


def test_correlationcoefficient__increasing_linear_relation_is_one():
    assert of.correlationcoefficient(E, shifted(scaled(E, 3.0), 2.0)) == approx(1.0)


def test_correlationcoefficient__decreasing_linear_relation_is_minus_one():
    assert of.correlationcoefficient(E, shifted(scaled(E, -0.5), 9.0)) == approx(-1.0)


def test_correlationcoefficient__uncorrelated_data_is_zero():
    assert of.correlationcoefficient([1.0, 2.0, 3.0], [1.0, 3.0, 1.0]) == approx(0.0)


def test_correlationcoefficient__symmetric_in_arguments():
    assert of.correlationcoefficient(S, E) == approx(R)


# --------------------------------------------------------------------------
# covariance: (1/N) sum((e-mean_e)(s-mean_s)), i.e. divisor N, not N-1
# --------------------------------------------------------------------------
def test_covariance__hand_computed_value_uses_divisor_n():
    assert of.covariance(E, S) == approx(14.0 / 5.0)


def test_covariance__with_itself_is_population_variance():
    assert of.covariance(E, list(E)) == approx(2.0)


def test_covariance__invariant_to_independent_shifts():
    assert of.covariance(shifted(E, 100.0), shifted(S, -50.0)) == approx(2.8)


def test_covariance__scales_with_product_of_factors():
    assert of.covariance(scaled(E, 2.0), scaled(S, -3.0)) == approx(-6.0 * 2.8)


def test_covariance__constant_simulation_is_zero():
    assert of.covariance(E, [7.0] * 5) == approx(0.0)


# --------------------------------------------------------------------------
# decomposed_mse (Kobayashi and Salam 2000): SB + SDSD + LCS
# With the paper's divisor-N standard deviations the sum equals the MSE.
# --------------------------------------------------------------------------
def test_decomposed_mse__equals_mse_identity():
    assert of.decomposed_mse(E, S) == approx(11.0 / 5.0)


def test_decomposed_mse__perfect_simulation_is_zero():
    assert of.decomposed_mse(E, list(E)) == pytest.approx(0.0, abs=1e-9)


def test_decomposed_mse__pure_offset_is_squared_bias():
    assert of.decomposed_mse(E, shifted(E, 2.0)) == approx(4.0)


def test_decomposed_mse__pure_spread_difference():
    # s = 2e - 3: same mean, r = 1, so only SDSD = var(e) = 2 remains
    assert of.decomposed_mse(E, [-1.0, 1.0, 3.0, 5.0, 7.0]) == approx(2.0)


def test_decomposed_mse__pure_lack_of_correlation():
    # reversed series: same mean and std, r = -1 -> LCS = 4 * var = 8
    assert of.decomposed_mse(E, E[::-1]) == approx(8.0)


# --------------------------------------------------------------------------
# kge (Gupta et al. 2009):
#   1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)
#   alpha = std_s/std_e, beta = mean_s/mean_e
# return_all is assumed to give (kge, cc, alpha, beta), the documented order.
# --------------------------------------------------------------------------
KGE_ALPHA = math.sqrt(24.0 / 10.0)
KGE_BETA = 4.0 / 3.0
KGE_VALUE = 1.0 - math.sqrt(
    (R - 1.0) ** 2 + (KGE_ALPHA - 1.0) ** 2 + (KGE_BETA - 1.0) ** 2
)


def test_kge__hand_computed_value():
    assert of.kge(E, S) == approx(KGE_VALUE)


def test_kge__perfect_simulation_is_one():
    assert of.kge(E, list(E)) == pytest.approx(1.0, abs=1e-7)


def test_kge__return_all_gives_components():
    kge, cc, alpha, beta = of.kge(E, S, return_all=True)
    assert kge == approx(KGE_VALUE)
    assert cc == approx(R)
    assert alpha == approx(KGE_ALPHA)
    assert beta == approx(KGE_BETA)


def test_kge__scaled_simulation():
    # r = 1, alpha = beta = 2 -> 1 - sqrt(2)
    assert of.kge(E, scaled(E, 2.0)) == approx(1.0 - math.sqrt(2.0))


def test_kge__offset_simulation():
    # r = 1, alpha = 1, beta = 4/3 -> 1 - 1/3
    assert of.kge(E, shifted(E, 1.0)) == approx(2.0 / 3.0)


# --------------------------------------------------------------------------
# kge_non_parametric (Pool et al. 2018):
#   r     = Spearman rank correlation
#   alpha = 1 - 0.5 * sum |sorted_s/sum_s - sorted_e/sum_e|
#   beta  = mean_s/mean_e
#   value = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)
# No ties in the data, so ranking conventions do not matter.
# --------------------------------------------------------------------------
NP_E = [1.0, 2.0, 3.0, 4.0, 10.0]
NP_S = [2.0, 4.0, 3.0, 8.0, 13.0]
NP_R = 0.9               # rank differences [0, 1, -1, 0, 0]
NP_ALPHA = 11.0 / 12.0
NP_BETA = 1.5
NP_VALUE = 1.0 - math.sqrt(
    (NP_R - 1.0) ** 2 + (NP_ALPHA - 1.0) ** 2 + (NP_BETA - 1.0) ** 2
)


def test_kge_non_parametric__hand_computed_value():
    assert of.kge_non_parametric(NP_E, NP_S) == approx(NP_VALUE)


def test_kge_non_parametric__perfect_simulation_is_one():
    assert of.kge_non_parametric(NP_E, list(NP_E)) == pytest.approx(1.0, abs=1e-7)


def test_kge_non_parametric__return_all_gives_components():
    kge, cc, alpha, beta = of.kge_non_parametric(NP_E, NP_S, return_all=True)
    assert kge == approx(NP_VALUE)
    assert cc == approx(NP_R)
    assert alpha == approx(NP_ALPHA)
    assert beta == approx(NP_BETA)


def test_kge_non_parametric__scaled_simulation_changes_only_beta():
    # normalised flow duration curve and ranks are scale free
    assert of.kge_non_parametric(NP_E, scaled(NP_E, 2.0)) == approx(0.0)


def test_kge_non_parametric__reordered_simulation_changes_only_correlation():
    # same values reversed: alpha = beta = 1, Spearman r = -1 -> 1 - 2
    assert of.kge_non_parametric(NP_E, NP_E[::-1]) == approx(-1.0)


# --------------------------------------------------------------------------
# log_p: the documentation gives no formula, so there are no value tests.
# Only the documented return type and repeatability are checked.
# --------------------------------------------------------------------------
def test_log_p__returns_float():
    assert isinstance(of.log_p(E, S), float)


def test_log_p__returns_float_for_perfect_simulation():
    assert isinstance(of.log_p(E, list(E)), float)


def test_log_p__repeated_call_gives_same_result():
    first = of.log_p(E, S)
    second = of.log_p(E, S)
    assert second == pytest.approx(first, nan_ok=True)


# --------------------------------------------------------------------------
# lognashsutcliffe:
#   1 - sum((log e - log s)^2) / sum((log e - log(mean_e))^2)
# log(mean_e) is the log of the arithmetic mean, as the formula is written.
# The base of the logarithm cancels in the ratio.
# --------------------------------------------------------------------------
LOG_E = [1.0, 2.0, 4.0, 9.0]     # mean 4
LOG_S = [2.0, 2.0, 5.0, 7.0]


def log_nse(evaluation, simulation):
    mean_e = sum(evaluation) / len(evaluation)
    num = sum((math.log(e) - math.log(s)) ** 2
              for e, s in zip(evaluation, simulation))
    den = sum((math.log(e) - math.log(mean_e)) ** 2 for e in evaluation)
    return 1.0 - num / den


def test_lognashsutcliffe__documented_formula_value():
    assert of.lognashsutcliffe(LOG_E, LOG_S) == approx(log_nse(LOG_E, LOG_S))


def test_lognashsutcliffe__perfect_simulation_is_one():
    assert of.lognashsutcliffe(LOG_E, list(LOG_E)) == approx(1.0)


def test_lognashsutcliffe__constant_mean_simulation_is_zero():
    assert of.lognashsutcliffe(LOG_E, [4.0] * 4) == approx(0.0)


def test_lognashsutcliffe__invariant_to_common_scale():
    assert of.lognashsutcliffe(scaled(LOG_E, 10.0), scaled(LOG_S, 10.0)) == approx(
        log_nse(LOG_E, LOG_S))


def test_lognashsutcliffe__scalar_epsilon_is_added_to_both_series():
    evaluation = [0.0, 1.0, 3.0, 8.0]
    simulation = [1.0, 0.0, 4.0, 6.0]
    expected = log_nse(shifted(evaluation, 1.0), shifted(simulation, 1.0))
    result = of.lognashsutcliffe(evaluation, simulation, epsilon=1.0)
    assert result == approx(expected)


def test_lognashsutcliffe__list_epsilon_is_added_elementwise():
    evaluation = [0.0, 1.0, 3.0, 8.0]
    simulation = [1.0, 0.0, 4.0, 6.0]
    epsilon = [1.0, 2.0, 0.5, 0.25]
    expected = log_nse([v + x for v, x in zip(evaluation, epsilon)],
                       [v + x for v, x in zip(simulation, epsilon)])
    result = of.lognashsutcliffe(evaluation, simulation, epsilon=epsilon)
    assert result == approx(expected)


# --------------------------------------------------------------------------
# mae: mean(|e - s|)
# --------------------------------------------------------------------------
def test_mae__hand_computed_value():
    assert of.mae(E, S) == approx(1.0)


def test_mae__perfect_simulation_is_zero():
    assert of.mae(E, list(E)) == approx(0.0)


def test_mae__opposite_errors_do_not_cancel():
    assert of.mae([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == approx(4.0 / 3.0)


def test_mae__symmetric_in_arguments():
    assert of.mae(S, E) == approx(1.0)


# --------------------------------------------------------------------------
# mse: mean((e - s)^2)
# --------------------------------------------------------------------------
def test_mse__hand_computed_value():
    assert of.mse(E, S) == approx(2.2)


def test_mse__perfect_simulation_is_zero():
    assert of.mse(E, list(E)) == approx(0.0)


def test_mse__symmetric_in_arguments():
    assert of.mse(S, E) == approx(2.2)


def test_mse__scales_quadratically():
    assert of.mse(scaled(E, 3.0), scaled(S, 3.0)) == approx(9.0 * 2.2)


# --------------------------------------------------------------------------
# nashsutcliffe: 1 - sum((e-s)^2) / sum((e-mean_e)^2)
# --------------------------------------------------------------------------
def test_nashsutcliffe__hand_computed_negative_value():
    assert of.nashsutcliffe(E, S) == approx(-0.1)


def test_nashsutcliffe__perfect_simulation_is_one():
    assert of.nashsutcliffe(E, list(E)) == approx(1.0)


def test_nashsutcliffe__mean_of_observations_is_zero():
    assert of.nashsutcliffe(E, [3.0] * 5) == approx(0.0)


def test_nashsutcliffe__denominator_uses_observations():
    # swapping the arguments changes the denominator from 10 to 24
    assert of.nashsutcliffe(S, E) == approx(1.0 - 11.0 / 24.0)


# --------------------------------------------------------------------------
# pbias: 100 * sum(e - s) / sum(e)
# --------------------------------------------------------------------------
def test_pbias__hand_computed_value():
    assert of.pbias(E, S) == approx(-100.0 / 3.0)


def test_pbias__perfect_simulation_is_zero():
    assert of.pbias(E, list(E)) == approx(0.0)


def test_pbias__underestimation_is_positive():
    assert of.pbias(E, scaled(E, 0.5)) == approx(50.0)


def test_pbias__invariant_to_common_scale():
    assert of.pbias(scaled(E, 7.0), scaled(S, 7.0)) == approx(-100.0 / 3.0)


# --------------------------------------------------------------------------
# rmse: sqrt(mean((e - s)^2))
# --------------------------------------------------------------------------
def test_rmse__hand_computed_value():
    assert of.rmse(E, S) == approx(math.sqrt(2.2))


def test_rmse__perfect_simulation_is_zero():
    assert of.rmse(E, list(E)) == approx(0.0)


def test_rmse__constant_offset_gives_its_magnitude():
    assert of.rmse(E, shifted(E, -2.5)) == approx(2.5)


def test_rmse__symmetric_in_arguments():
    assert of.rmse(S, E) == approx(math.sqrt(2.2))


# --------------------------------------------------------------------------
# rrmse: rmse / mean_e
# --------------------------------------------------------------------------
def test_rrmse__hand_computed_value():
    assert of.rrmse(E, S) == approx(math.sqrt(2.2) / 3.0)


def test_rrmse__perfect_simulation_is_zero():
    assert of.rrmse(E, list(E)) == approx(0.0)


def test_rrmse__normalises_by_observed_mean():
    assert of.rrmse(S, E) == approx(math.sqrt(2.2) / 4.0)


def test_rrmse__invariant_to_common_scale():
    assert of.rrmse(scaled(E, 4.0), scaled(S, 4.0)) == approx(math.sqrt(2.2) / 3.0)


# --------------------------------------------------------------------------
# rsquared: square of Pearson r
# --------------------------------------------------------------------------
def test_rsquared__hand_computed_value():
    assert of.rsquared(E, S) == approx(49.0 / 60.0)


def test_rsquared__perfect_negative_correlation_is_one():
    assert of.rsquared(E, E[::-1]) == approx(1.0)


def test_rsquared__uncorrelated_data_is_zero():
    assert of.rsquared([1.0, 2.0, 3.0], [1.0, 3.0, 1.0]) == approx(0.0)


def test_rsquared__invariant_to_linear_transform_of_simulation():
    assert of.rsquared(E, shifted(scaled(S, -5.0), 3.0)) == approx(49.0 / 60.0)


# --------------------------------------------------------------------------
# rsr (Moriasi et al. 2007): RMSE / standard deviation of observations
#   = sqrt(sum((e-s)^2)) / sqrt(sum((e-mean_e)^2))
# --------------------------------------------------------------------------
def test_rsr__hand_computed_value():
    assert of.rsr(E, S) == approx(math.sqrt(11.0 / 10.0))


def test_rsr__perfect_simulation_is_zero():
    assert of.rsr(E, list(E)) == approx(0.0)


def test_rsr__mean_of_observations_is_one():
    assert of.rsr(E, [3.0] * 5) == approx(1.0)


def test_rsr__normalises_by_observed_spread():
    assert of.rsr(S, E) == approx(math.sqrt(11.0 / 24.0))


# --------------------------------------------------------------------------
# volume_error, as documented: sum(s - e) / sum(s)
# --------------------------------------------------------------------------
def test_volume_error__hand_computed_value_divides_by_simulation_sum():
    assert of.volume_error(E, S) == approx(0.25)


def test_volume_error__perfect_simulation_is_zero():
    assert of.volume_error(E, list(E)) == approx(0.0)


def test_volume_error__overestimation_is_positive():
    assert of.volume_error(E, scaled(E, 2.0)) == approx(0.5)


def test_volume_error__underestimation_is_negative():
    assert of.volume_error(E, scaled(E, 0.5)) == approx(-1.0)


def test_volume_error__equal_totals_give_zero():
    assert of.volume_error(E, E[::-1]) == approx(0.0)
