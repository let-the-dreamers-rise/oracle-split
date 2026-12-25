"""Unit tests for spotpy.objectivefunctions.

Expected values come from the docstring formulas, the papers the docstrings cite
(recalled from memory, not re-checked against the publications) or mathematical
identities. None was obtained by running the code. e = evaluation, s = simulation.
"""

import math

import numpy as np
import pytest

import spotpy.objectivefunctions as of

# Shared data. e - s = [-1, 1, -1, 1, 0]; both means are 3; the deviations from
# the mean are [-2,-1,0,1,2] and [-1,-2,1,0,2], so sum(de*ds) = 8 and
# sum(de^2) = sum(ds^2) = 10.
E = [1.0, 2.0, 3.0, 4.0, 5.0]
S = [2.0, 1.0, 4.0, 3.0, 5.0]


# ---------------------------------------------------------------- bias


def test_bias__constant_underprediction_is_positive():
    # Docstring: (1/N) sum(e - s); every difference is +2.
    assert of.bias([3, 4, 5], [1, 2, 3]) == pytest.approx(2.0)


def test_bias__opposite_errors_cancel():
    # Docstring formula: differences [-1, 1, -1, 1, 0] sum to 0.
    assert of.bias(E, S) == pytest.approx(0.0)


def test_bias__swapping_arguments_flips_sign():
    # Identity: sum(e - s) = -sum(s - e).
    e, s = [10, 20, 30], [7, 21, 25]
    assert of.bias(e, s) == pytest.approx(7 / 3)
    assert of.bias(s, e) == pytest.approx(-7 / 3)


# ---------------------------------------------------------------- pbias


def test_pbias__perfect_simulation_is_zero():
    # Docstring formula with e_i = s_i.
    assert of.pbias(E, E) == pytest.approx(0.0)


def test_pbias__underprediction_is_positive():
    # Docstring: 100 * sum(e - s) / sum(e) = 100 * (30 - 15) / 30.
    assert of.pbias([10, 20], [5, 10]) == pytest.approx(50.0)


def test_pbias__overprediction_is_negative():
    # Docstring: 100 * (6 - 12) / 6.
    assert of.pbias([1, 2, 3], [2, 4, 6]) == pytest.approx(-100.0)


# ---------------------------------------------------------------- nashsutcliffe


def test_nashsutcliffe__perfect_simulation_is_one():
    # Docstring formula: numerator is 0.
    assert of.nashsutcliffe(E, E) == pytest.approx(1.0)


def test_nashsutcliffe__mean_of_observations_is_zero():
    # Identity: s_i = mean(e) makes numerator equal denominator.
    assert of.nashsutcliffe(E, [3.0] * 5) == pytest.approx(0.0)


def test_nashsutcliffe__hand_computed_value():
    # Docstring: 1 - sum((e-s)^2) / sum((e-mean(e))^2) = 1 - 4/10.
    assert of.nashsutcliffe(E, S) == pytest.approx(0.6)


def test_nashsutcliffe__worse_than_mean_is_negative():
    # Docstring: e reversed gives 1 - (4+0+4)/2 = -3.
    assert of.nashsutcliffe([1, 2, 3], [3, 2, 1]) == pytest.approx(-3.0)


# ---------------------------------------------------------------- lognashsutcliffe


def test_lognashsutcliffe__perfect_simulation_is_one():
    # Docstring formula: numerator is 0.
    assert of.lognashsutcliffe([1, 10, 100], [1, 10, 100]) == pytest.approx(1.0)


def test_lognashsutcliffe__denominator_uses_log_of_mean():
    # Docstring: denominator is sum((log(e_i) - log(mean(e)))^2).
    # The formula's trailing "-1)*-1" has unbalanced parentheses; it is read
    # here as the usual NSE form, 1 - numerator/denominator.
    e, s = [1.0, 10.0, 100.0], [2.0, 10.0, 100.0]
    den = sum((math.log(v) - math.log(37.0)) ** 2 for v in e)
    expected = 1 - math.log(2.0) ** 2 / den
    assert of.lognashsutcliffe(e, s) == pytest.approx(expected, rel=1e-9)


def test_lognashsutcliffe__mean_of_observations_is_zero():
    # Identity on the docstring formula: s_i = mean(e) = 37 makes numerator
    # equal denominator.
    assert of.lognashsutcliffe([1, 10, 100], [37, 37, 37]) == pytest.approx(0.0)


@pytest.mark.parametrize("epsilon", [0.5, [0.5, 0.5, 0.5]])
def test_lognashsutcliffe__epsilon_is_added_to_both_series(epsilon):
    # Docstring: epsilon (float or list) is added to simulation and evaluation.
    e, s = [0.0, 4.0, 9.0], [1.0, 3.0, 9.0]
    shifted = of.lognashsutcliffe([0.5, 4.5, 9.5], [1.5, 3.5, 9.5])
    assert of.lognashsutcliffe(e, s, epsilon=epsilon) == pytest.approx(shifted)


# ---------------------------------------------------------------- log_p
# The docstring gives no formula, distribution, scale or paper, so no exact value
# can be derived. These tests check only general properties of a log probability
# of independent observations; each assumption is stated.


def test_log_p__returns_finite_float():
    # Docstring: rtype float.
    result = of.log_p(E, S)
    assert isinstance(result, float)
    assert math.isfinite(result)


def test_log_p__perfect_simulation_is_most_probable():
    # Assumption: probability is highest at zero error.
    assert of.log_p(E, E) > of.log_p(E, S) > of.log_p(E, [v + 5 for v in E])


def test_log_p__independent_of_pair_order():
    # Identity: a joint probability of independent pairs ignores their order.
    assert of.log_p(E[::-1], S[::-1]) == pytest.approx(of.log_p(E, S))


# ---------------------------------------------------------------- correlationcoefficient


def test_correlationcoefficient__hand_computed_value():
    # Docstring (Pearson): 8 / (sqrt(10) * sqrt(10)).
    assert of.correlationcoefficient(E, S) == pytest.approx(0.8)


def test_correlationcoefficient__positive_linear_relation_is_one():
    # Identity: r = 1 for s = a*e + b with a > 0.
    assert of.correlationcoefficient(E, [3 * v + 7 for v in E]) == pytest.approx(1.0)


def test_correlationcoefficient__negative_linear_relation_is_minus_one():
    # Identity: r = -1 for s = a*e + b with a < 0.
    assert of.correlationcoefficient(E, [-2 * v + 1 for v in E]) == pytest.approx(-1.0)


# ---------------------------------------------------------------- rsquared


def test_rsquared__hand_computed_value():
    # Docstring: r^2 = 0.8^2.
    assert of.rsquared(E, S) == pytest.approx(0.64)


def test_rsquared__negative_linear_relation_is_one():
    # Identity: (-1)^2 = 1.
    assert of.rsquared(E, [-v for v in E]) == pytest.approx(1.0)


def test_rsquared__uncorrelated_series_is_zero():
    # Docstring: sum(de*ds) = (-1)(1) + 0 + (1)(1) = 0.
    assert of.rsquared([1, 2, 3], [2, 1, 2]) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- mse


def test_mse__perfect_simulation_is_zero():
    # Docstring formula with e_i = s_i.
    assert of.mse(E, E) == pytest.approx(0.0)


def test_mse__hand_computed_value():
    # Docstring: (1 + 0 + 4 + 9) / 4.
    assert of.mse([1, 2, 3, 4], [2, 2, 5, 1]) == pytest.approx(3.5)


def test_mse__symmetric_in_arguments():
    # Identity: (e - s)^2 = (s - e)^2; (1/5) * 4 = 0.8.
    assert of.mse(E, S) == pytest.approx(0.8)
    assert of.mse(S, E) == pytest.approx(0.8)


# ---------------------------------------------------------------- rmse


def test_rmse__perfect_simulation_is_zero():
    # Docstring formula with e_i = s_i.
    assert of.rmse(E, E) == pytest.approx(0.0)


def test_rmse__hand_computed_value():
    # Docstring: sqrt((9 + 16) / 2).
    assert of.rmse([0, 0], [3, 4]) == pytest.approx(math.sqrt(12.5))


def test_rmse__constant_offset_equals_offset_magnitude():
    # Identity: sqrt(mean(c^2)) = |c|.
    assert of.rmse(E, [v - 2.5 for v in E]) == pytest.approx(2.5)


# ---------------------------------------------------------------- mae


def test_mae__perfect_simulation_is_zero():
    # Docstring formula with e_i = s_i.
    assert of.mae(E, E) == pytest.approx(0.0)


def test_mae__opposite_errors_do_not_cancel():
    # Docstring: (1 + 0 + 2 + 3) / 4.
    assert of.mae([1, 2, 3, 4], [2, 2, 5, 1]) == pytest.approx(1.5)


def test_mae__scales_with_data():
    # Identity: MAE(k*e, k*s) = |k| * MAE(e, s); MAE(E, S) = 4/5.
    assert of.mae([10 * v for v in E], [10 * v for v in S]) == pytest.approx(8.0)


# ---------------------------------------------------------------- rrmse


def test_rrmse__perfect_simulation_is_zero():
    # Docstring formula: numerator is 0.
    assert of.rrmse(E, E) == pytest.approx(0.0)


def test_rrmse__normalises_by_mean_of_observations():
    # Docstring: RMSE / mean(e) = 2 / 4 (mean(s) is 6).
    assert of.rrmse([2, 4, 6], [4, 6, 8]) == pytest.approx(0.5)


def test_rrmse__invariant_to_common_scaling():
    # Identity: k cancels; value is sqrt(0.8) / 3.
    result = of.rrmse([7 * v for v in E], [7 * v for v in S])
    assert result == pytest.approx(math.sqrt(0.8) / 3)


# ---------------------------------------------------------------- agreementindex


def test_agreementindex__perfect_simulation_is_one():
    # Docstring formula (Willmott 1981): numerator is 0.
    assert of.agreementindex(E, E) == pytest.approx(1.0)


def test_agreementindex__hand_computed_value():
    # Docstring: mean(e) = 2; numerator 1+0+1 = 2; denominator 1+0+9 = 10.
    assert of.agreementindex([1, 2, 3], [2, 2, 4]) == pytest.approx(0.8)


def test_agreementindex__mean_of_observations_is_zero():
    # Identity: s_i = mean(e) makes numerator equal denominator.
    assert of.agreementindex(E, [3.0] * 5) == pytest.approx(0.0)


# ---------------------------------------------------------------- covariance


def test_covariance__hand_computed_value():
    # Docstring: (1/N) sum(de*ds) = 8/5 (population form, not N-1).
    assert of.covariance(E, S) == pytest.approx(1.6)


def test_covariance__with_itself_is_population_variance():
    # Identity: cov(x, x) = var(x) = 10/5.
    assert of.covariance(E, E) == pytest.approx(2.0)


def test_covariance__constant_series_is_zero():
    # Identity: all deviations of a constant are 0.
    assert of.covariance(E, [4.0] * 5) == pytest.approx(0.0)


# ---------------------------------------------------------------- decomposed_mse


def test_decomposed_mse__perfect_simulation_is_zero():
    # Docstring formula: bias, SDSD and LCS are all 0.
    assert of.decomposed_mse(E, E) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("s", [S, [2.0, 5.0, 4.0, 9.0, 8.0]])
def test_decomposed_mse__equals_mse(s):
    # Identity (Kobayashi and Salam 2000): bias^2 + SDSD + LCS = MSE.
    expected = sum((a - b) ** 2 for a, b in zip(E, s)) / len(E)
    assert of.decomposed_mse(E, s) == pytest.approx(expected)


def test_decomposed_mse__constant_offset_is_squared_offset():
    # Docstring: SDSD = 0 and LCS = 0 (r = 1), leaving bias^2 = 9.
    assert of.decomposed_mse(E, [v + 3 for v in E]) == pytest.approx(9.0)


# ---------------------------------------------------------------- kge
# Gupta et al. (2009): 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2),
# alpha = std(s)/std(e), beta = mean(s)/mean(e).


def test_kge__perfect_simulation_is_one():
    # Gupta et al. (2009): r = alpha = beta = 1.
    assert of.kge(E, E) == pytest.approx(1.0)


def test_kge__doubled_simulation():
    # Gupta et al. (2009): r = 1, alpha = beta = 2.
    assert of.kge(E, [2 * v for v in E]) == pytest.approx(1 - math.sqrt(2))


def test_kge__constant_offset_affects_only_beta():
    # Gupta et al. (2009): r = alpha = 1, beta = 4.5/3.
    assert of.kge(E, [v + 1.5 for v in E]) == pytest.approx(0.5)


def test_kge__return_all_gives_components_in_documented_order():
    # Docstring order kge, cc, alpha, beta; here r = 0.8, alpha = beta = 1.
    result = of.kge(E, S, return_all=True)
    assert result == pytest.approx((0.8, 0.8, 1.0, 1.0))


# ---------------------------------------------------------------- kge_non_parametric
# Pool et al. (2018): r = Spearman rank correlation,
# alpha = 1 - 0.5 * sum|sorted(s)/(n*mean(s)) - sorted(e)/(n*mean(e))|,
# beta = mean(s)/mean(e); combined as in KGE.
# The docstring also calls alpha a "ratio of the standard deviation", which looks
# copied from kge and contradicts the cited non-parametric definition. The paper
# is followed here.


def test_kge_non_parametric__perfect_simulation_is_one():
    # Pool et al. (2018): r = alpha = beta = 1.
    assert of.kge_non_parametric(E, E) == pytest.approx(1.0)


def test_kge_non_parametric__scaled_simulation_affects_only_beta():
    # Pool et al. (2018): ranks and normalised flow duration curve are unchanged.
    result = of.kge_non_parametric(E, [2 * v for v in E], return_all=True)
    assert result == pytest.approx((0.0, 1.0, 1.0, 2.0))


def test_kge_non_parametric__return_all_components():
    # Pool et al. (2018): sorted e = [1,2,3], sorted s = [1,1.5,3.5], both sum to
    # 6, so alpha = 1 - 0.5*(0 + 0.5 + 0.5)/6 = 11/12; r = 1, beta = 1.
    result = of.kge_non_parametric([1, 2, 3], [1, 1.5, 3.5], return_all=True)
    assert result == pytest.approx((11 / 12, 1.0, 11 / 12, 1.0))


def test_kge_non_parametric__tied_values_get_average_ranks():
    # Spearman's definition (used by Pool et al. 2018): ties share the mean rank.
    # Ranks of s = [2,1,1,3] are [3,1.5,1.5,4]; Pearson of ranks = 1.5/sqrt(22.5).
    result = of.kge_non_parametric([1, 2, 3, 4], [2, 1, 1, 3], return_all=True)
    assert result[1] == pytest.approx(1 / math.sqrt(10))


# ---------------------------------------------------------------- rsr
# Moriasi et al. (2007): RSR = RMSE / STDEV_obs, with both using the same N.


def test_rsr__perfect_simulation_is_zero():
    # Moriasi et al. (2007): RMSE = 0.
    assert of.rsr(E, E) == pytest.approx(0.0)


def test_rsr__mean_of_observations_is_one():
    # Identity: RMSE of the mean predictor is the standard deviation.
    assert of.rsr(E, [3.0] * 5) == pytest.approx(1.0)


def test_rsr__hand_computed_value():
    # Moriasi et al. (2007): sqrt(sum((e-s)^2)) / sqrt(sum((e-mean)^2)).
    assert of.rsr(E, S) == pytest.approx(math.sqrt(4 / 10))


# ---------------------------------------------------------------- volume_error
# Docstring: Sum(simulation - evaluation) / sum(simulation).
# numpy arrays are used except in the list test, so that list handling does not
# hide the result of the formula checks.


def test_volume_error__perfect_simulation_is_zero():
    # Docstring formula with s_i = e_i.
    assert of.volume_error(np.array(E), np.array(E)) == pytest.approx(0.0)


def test_volume_error__overprediction_divides_by_simulation_sum():
    # Docstring: (9 - 6) / 9.
    result = of.volume_error(np.array([1, 2, 3]), np.array([2, 3, 4]))
    assert result == pytest.approx(1 / 3)


def test_volume_error__underprediction_divides_by_simulation_sum():
    # Docstring: (6 - 12) / 6.
    result = of.volume_error(np.array([2, 4, 6]), np.array([1, 2, 3]))
    assert result == pytest.approx(-1.0)


def test_volume_error__accepts_lists():
    # Docstring: both arguments have type list. Perfect fit gives 0.
    assert of.volume_error([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)
