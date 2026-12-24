"""Unit tests for spotpy.objectivefunctions (calculate_all_functions excluded).

Expected values are worked out by hand. Tests marked xfail(strict=True) assert
the documented or mathematically expected behaviour where the code differs.
"""

import numpy as np
import pytest

import spotpy.objectivefunctions as of

approx = pytest.approx

# Shared data.  e - s = [-1, 0, -1, -2]; mean(e) = 2.5; mean(s) = 3.5
# var(e) = 1.25; var(s) = 2.75; cov(e, s) = 1.75
E = [1.0, 2.0, 3.0, 4.0]
S = [2.0, 2.0, 4.0, 6.0]
R = 7 / np.sqrt(55)
SHORT = [1.0, 2.0, 3.0]


# bias
def test_bias__is_mean_of_evaluation_minus_simulation():
    assert of.bias(E, S) == approx(-1.0)


def test_bias__changes_sign_when_arguments_are_swapped():
    assert of.bias(S, E) == approx(1.0)


def test_bias__nan_pair_is_skipped_in_sum_but_counted_in_n():
    # Current behaviour: nansum over the pairs, divided by the full length
    assert of.bias([1.0, np.nan, 3.0], [2.0, 2.0, 5.0]) == approx(-1.0)


def test_bias__length_mismatch_returns_nan_and_warns(caplog):
    assert np.isnan(of.bias(E, SHORT))
    assert "same length" in caplog.text


# pbias
def test_pbias__is_positive_when_simulation_overestimates():
    # Note: the code uses s - e, the docstring formula says e - s
    assert of.pbias(E, S) == approx(40.0)


def test_pbias__is_zero_for_perfect_simulation():
    assert of.pbias(E, E) == 0.0


def test_pbias__is_negative_when_simulation_underestimates():
    assert of.pbias([2.0, 2.0], [1.0, 1.0]) == approx(-50.0)


def test_pbias__length_mismatch_returns_nan():
    assert np.isnan(of.pbias(E, SHORT))


# nashsutcliffe
def test_nashsutcliffe__known_value():
    assert of.nashsutcliffe(E, S) == approx(-0.2)


def test_nashsutcliffe__is_one_for_perfect_simulation():
    assert of.nashsutcliffe(E, E) == 1.0


def test_nashsutcliffe__is_zero_when_simulating_the_observed_mean():
    assert of.nashsutcliffe(E, [2.5] * 4) == approx(0.0)


def test_nashsutcliffe__length_mismatch_returns_nan():
    assert np.isnan(of.nashsutcliffe(E, SHORT))


@pytest.mark.xfail(
    strict=True,
    reason="a pair with NaN simulation is dropped from the numerator only",
)
def test_nashsutcliffe__nan_simulation_is_dropped_from_both_sums():
    # valid pairs: e = [1, 2, 3], s = [1, 2, 4] -> 1 - 1/2
    result = of.nashsutcliffe([1.0, 2.0, 3.0, 100.0], [1.0, 2.0, 4.0, np.nan])
    assert result == approx(0.5)


# lognashsutcliffe
def test_lognashsutcliffe__known_value():
    # log(e) = [0, 1, 2], log(s) = [0, 1, 1]
    e = np.exp([0.0, 1.0, 2.0])
    s = np.exp([0.0, 1.0, 1.0])
    assert of.lognashsutcliffe(e, s) == approx(0.5)


def test_lognashsutcliffe__is_one_for_perfect_simulation():
    assert of.lognashsutcliffe(E, E) == 1.0


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    e = [0.0, 1.0, 3.0]
    s = [0.0, 2.0, 3.0]
    shifted = of.lognashsutcliffe([1.0, 2.0, 4.0], [1.0, 3.0, 4.0])
    assert of.lognashsutcliffe(e, s, epsilon=1) == approx(shifted)


def test_lognashsutcliffe__accepts_per_element_epsilon():
    result = of.lognashsutcliffe([0.0, 1.0, 3.0], [0.0, 1.0, 3.0], epsilon=[1, 1, 1])
    assert result == 1.0


def test_lognashsutcliffe__length_mismatch_returns_nan():
    assert np.isnan(of.lognashsutcliffe(E, SHORT))


# log_p  (scale = mean(e) / 10, at least 0.01)
LOG_P_ONE_SIGMA = -0.5 - np.log(np.sqrt(2 * np.pi))


def test_log_p__perfect_simulation_gives_normal_log_peak():
    assert of.log_p(E, E) == approx(-np.log(np.sqrt(2 * np.pi)))


def test_log_p__residuals_of_one_scale_unit():
    assert of.log_p([10.0, 10.0], [9.0, 11.0]) == approx(LOG_P_ONE_SIGMA)


def test_log_p__scale_has_a_floor_of_0_01():
    assert of.log_p([0.0, 0.0], [0.01, -0.01]) == approx(LOG_P_ONE_SIGMA)


def test_log_p__length_mismatch_returns_nan():
    assert np.isnan(of.log_p(E, SHORT))


# correlationcoefficient
def test_correlationcoefficient__known_value():
    assert of.correlationcoefficient(E, S) == approx(R)


def test_correlationcoefficient__is_one_for_positive_linear_relation():
    assert of.correlationcoefficient(E, [2 * x + 5 for x in E]) == approx(1.0)


def test_correlationcoefficient__is_minus_one_for_reversed_series():
    assert of.correlationcoefficient(E, E[::-1]) == approx(-1.0)


def test_correlationcoefficient__length_mismatch_returns_nan():
    assert np.isnan(of.correlationcoefficient(E, SHORT))


# rsquared
def test_rsquared__known_value():
    assert of.rsquared(E, S) == approx(49 / 55)


def test_rsquared__is_one_for_negative_linear_relation():
    assert of.rsquared(E, E[::-1]) == approx(1.0)


def test_rsquared__length_mismatch_returns_nan():
    assert np.isnan(of.rsquared(E, SHORT))


# mse
def test_mse__known_value():
    assert of.mse(E, S) == approx(1.5)


def test_mse__is_zero_for_perfect_simulation():
    assert of.mse(E, E) == 0.0


def test_mse__ignores_nan_pairs():
    assert of.mse([1.0, np.nan, 3.0], [2.0, 2.0, 6.0]) == approx(5.0)


def test_mse__length_mismatch_returns_nan():
    assert np.isnan(of.mse(E, SHORT))


# rmse
def test_rmse__known_value():
    assert of.rmse(E, S) == approx(np.sqrt(1.5))


def test_rmse__is_symmetric():
    assert of.rmse(E, S) == approx(of.rmse(S, E))


def test_rmse__empty_input_returns_nan():
    assert np.isnan(of.rmse([], []))


def test_rmse__length_mismatch_returns_nan():
    assert np.isnan(of.rmse(E, SHORT))


# mae
def test_mae__known_value():
    assert of.mae(E, S) == approx(1.0)


def test_mae__opposite_errors_do_not_cancel():
    assert of.mae([1.0, 1.0], [0.0, 2.0]) == approx(1.0)


def test_mae__empty_input_returns_nan():
    assert np.isnan(of.mae([], []))


def test_mae__length_mismatch_returns_nan():
    assert np.isnan(of.mae(E, SHORT))


# rrmse
def test_rrmse__known_value():
    assert of.rrmse(E, S) == approx(np.sqrt(1.5) / 2.5)


def test_rrmse__is_unchanged_by_rescaling_both_series():
    assert of.rrmse([10 * x for x in E], [10 * x for x in S]) == approx(of.rrmse(E, S))


def test_rrmse__length_mismatch_returns_nan():
    assert np.isnan(of.rrmse(E, SHORT))


# agreementindex
def test_agreementindex__known_value():
    # 1 - 6 / 34
    assert of.agreementindex(E, S) == approx(14 / 17)


def test_agreementindex__is_one_for_perfect_simulation():
    assert of.agreementindex(E, E) == 1.0


def test_agreementindex__is_zero_when_simulating_the_observed_mean():
    assert of.agreementindex(E, [2.5] * 4) == approx(0.0)


def test_agreementindex__length_mismatch_returns_nan():
    assert np.isnan(of.agreementindex(E, SHORT))


# covariance
def test_covariance__is_population_covariance():
    assert of.covariance(E, S) == approx(1.75)


def test_covariance__of_series_with_itself_is_population_variance():
    assert of.covariance(E, E) == approx(1.25)


def test_covariance__with_constant_series_is_zero():
    assert of.covariance(E, [7.0] * 4) == 0.0


def test_covariance__length_mismatch_returns_nan():
    assert np.isnan(of.covariance(E, SHORT))


# decomposed_mse
def test_decomposed_mse__equals_mse():
    assert of.decomposed_mse(E, S) == approx(1.5)


def test_decomposed_mse__constant_offset_leaves_only_squared_bias():
    assert of.decomposed_mse(E, [x + 3 for x in E]) == approx(9.0)


def test_decomposed_mse__is_zero_for_perfect_simulation():
    assert of.decomposed_mse(E, E) == approx(0.0, abs=1e-12)


def test_decomposed_mse__length_mismatch_returns_nan():
    assert np.isnan(of.decomposed_mse(E, SHORT))


# kge
def test_kge__return_all_gives_components():
    kge, cc, alpha, beta = of.kge(E, S, return_all=True)
    assert (cc, alpha, beta) == approx((R, np.sqrt(2.2), 1.4))
    expected = 1 - np.sqrt((R - 1) ** 2 + (np.sqrt(2.2) - 1) ** 2 + 0.4**2)
    assert kge == approx(expected)


def test_kge__is_one_for_perfect_simulation():
    assert of.kge(E, E) == approx(1.0)


def test_kge__doubled_simulation():
    # cc = 1, alpha = 2, beta = 2
    assert of.kge(E, [2 * x for x in E]) == approx(1 - np.sqrt(2))


def test_kge__length_mismatch_returns_nan():
    assert np.isnan(of.kge(E, SHORT))


# kge_non_parametric
def test_kge_non_parametric__is_one_for_perfect_simulation():
    assert of.kge_non_parametric(np.array(E), np.array(E)) == approx(1.0)


def test_kge_non_parametric__return_all_gives_components():
    result = of.kge_non_parametric(
        np.array(E), np.array([1.0, 2.0, 3.0, 6.0]), return_all=True
    )
    assert result == approx((1 - np.sqrt(0.05), 1.0, 0.9, 1.2))


def test_kge_non_parametric__reordered_values_only_lower_the_rank_correlation():
    result = of.kge_non_parametric(
        np.array(E), np.array([2.0, 1.0, 3.0, 4.0]), return_all=True
    )
    assert result == approx((0.8, 0.8, 1.0, 1.0))


def test_kge_non_parametric__length_mismatch_returns_nan():
    assert np.isnan(of.kge_non_parametric(E, SHORT))


def test_kge_non_parametric__accepts_lists():
    assert of.kge_non_parametric(E, E) == approx(1.0)


@pytest.mark.xfail(strict=True, reason="tied values get ordinal, not average, ranks")
def test_kge_non_parametric__ties_use_average_ranks():
    # average ranks of s = [1.5, 1.5, 3, 4] -> Spearman rho = 4.5 / sqrt(5 * 4.5)
    _, cc, _, _ = of.kge_non_parametric(np.array(E), np.array(S), return_all=True)
    assert cc == approx(np.sqrt(0.9))


# rsr
def test_rsr__known_value():
    assert of.rsr(E, S) == approx(np.sqrt(1.2))


def test_rsr__is_zero_for_perfect_simulation():
    assert of.rsr(E, E) == 0.0


def test_rsr__is_one_when_simulating_the_observed_mean():
    assert of.rsr(E, [2.5] * 4) == approx(1.0)


def test_rsr__length_mismatch_returns_nan():
    assert np.isnan(of.rsr(E, SHORT))


# volume_error  (arrays: plain lists raise TypeError, see below)
def test_volume_error__known_value():
    # sum(s - e) / sum(e); the docstring says the divisor is sum(simulation)
    assert of.volume_error(np.array(E), np.array(S)) == approx(0.4)


def test_volume_error__is_negative_when_simulation_underestimates():
    assert of.volume_error(np.array([2.0, 2.0]), np.array([1.0, 1.0])) == approx(-0.5)


def test_volume_error__opposite_errors_cancel():
    assert of.volume_error(np.array([2.0, 2.0]), np.array([1.0, 3.0])) == 0.0


def test_volume_error__length_mismatch_returns_nan():
    assert np.isnan(of.volume_error(E, SHORT))


@pytest.mark.xfail(strict=True, raises=TypeError, reason="list input is not converted")
def test_volume_error__accepts_lists():
    assert of.volume_error(E, S) == approx(0.4)
