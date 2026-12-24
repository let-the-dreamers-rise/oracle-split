"""Unit tests for spotpy.objectivefunctions.

Expected values are worked out by hand from the formulas, mostly for OBS and SIM:

    e - s        = [-1, 1, -3, -1]   sum -4, absolute sum 6, sum of squares 12
    e - mean(e)  = [-3, -2, -1, 6]   sum of squares 50  (sum 16, mean 4)
    s - mean(s)  = [-3, -4, 1, 6]    sum of squares 62  (sum 20, mean 5)
    sum of products of the two deviations = 52

Tests marked xfail(strict=True) describe documented behaviour that the module
does not have today. They start failing the run once the module is fixed, so
that the marker gets removed.
"""
import math

import numpy as np
import pytest
from pytest import approx

import spotpy.objectivefunctions as of

OBS = [1.0, 2.0, 3.0, 10.0]
SIM = [2.0, 1.0, 6.0, 11.0]
OBS_WITH_GAP = [1.0, float("nan"), 2.0, 3.0, 10.0]
SIM_FOR_GAP = [2.0, 99.0, 1.0, 6.0, 11.0]
NAN = float("nan")
E = math.e
LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def assert_nan_and_warning_on_length_mismatch(func, caplog):
    # A length of 1 would broadcast silently if the length check were missing.
    long, short = np.array([1.0, 2.0, 4.0]), np.array([3.0])
    for evaluation, simulation in [(long, short), (short, long)]:
        caplog.clear()
        assert math.isnan(func(evaluation, simulation))
        assert "same length" in caplog.text


# --- bias -------------------------------------------------------------------


def test_bias__is_mean_of_evaluation_minus_simulation():
    assert of.bias(OBS, SIM) == approx(-1.0)


def test_bias__is_positive_when_simulation_is_too_low():
    assert of.bias([5, 6, 7], [3, 4, 5]) == approx(2.0)


def test_bias__is_zero_when_errors_cancel_out():
    assert of.bias([1, 2, 3], [2, 2, 2]) == approx(0.0)


def test_bias__returns_python_float():
    assert type(of.bias([1, 2], [1, 3])) is float


def test_bias__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.bias, caplog)


# --- pbias ------------------------------------------------------------------


def test_pbias__magnitude_is_percentage_of_observed_sum():
    # Magnitude only: code and docstring disagree on the sign, see below.
    assert abs(of.pbias(OBS, SIM)) == approx(25.0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="docstring formula is sum(e - s) / sum(e), code computes sum(s - e) / sum(e)",
)
def test_pbias__sign_follows_documented_formula():
    assert of.pbias(OBS, SIM) == approx(-25.0)


def test_pbias__over_and_underestimation_have_opposite_signs():
    too_high = of.pbias([10, 10], [12, 12])
    too_low = of.pbias([10, 10], [8, 8])
    assert too_high == approx(-too_low)
    assert abs(too_high) == approx(20.0)


def test_pbias__is_zero_for_perfect_simulation():
    assert of.pbias(OBS, OBS) == approx(0.0)


def test_pbias__does_not_depend_on_units():
    scaled = of.pbias(np.array(OBS) * 1000, np.array(SIM) * 1000)
    assert scaled == approx(of.pbias(OBS, SIM))


def test_pbias__skips_missing_observations():
    assert abs(of.pbias(OBS_WITH_GAP, SIM_FOR_GAP)) == approx(25.0)


def test_pbias__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.pbias, caplog)


# --- nashsutcliffe ----------------------------------------------------------


def test_nashsutcliffe__matches_hand_calculation():
    assert of.nashsutcliffe(OBS, SIM) == approx(1 - 12 / 50)


def test_nashsutcliffe__is_normalised_by_evaluation_not_simulation():
    assert of.nashsutcliffe(SIM, OBS) == approx(1 - 12 / 62)


def test_nashsutcliffe__is_one_for_perfect_simulation():
    assert of.nashsutcliffe(OBS, OBS) == approx(1.0)


def test_nashsutcliffe__is_zero_when_simulating_the_observed_mean():
    assert of.nashsutcliffe(OBS, [4.0] * 4) == approx(0.0)


def test_nashsutcliffe__is_negative_when_worse_than_the_mean():
    assert of.nashsutcliffe([1, 2, 3], [3, 2, 1]) == approx(-3.0)


def test_nashsutcliffe__skips_missing_observations():
    assert of.nashsutcliffe(OBS_WITH_GAP, SIM_FOR_GAP) == approx(1 - 12 / 50)


def test_nashsutcliffe__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.nashsutcliffe, caplog)


# --- lognashsutcliffe -------------------------------------------------------


def test_lognashsutcliffe__matches_hand_calculation():
    # logs: e = 0, 1, 5 (mean 2, squared deviations 4, 1, 9) and s = 0, 1, 6
    assert of.lognashsutcliffe([1, E, E**5], [1, E, E**6]) == approx(1 - 1 / 14)


def test_lognashsutcliffe__is_one_for_perfect_simulation():
    assert of.lognashsutcliffe(OBS, OBS) == approx(1.0)


def test_lognashsutcliffe__is_zero_when_simulating_the_geometric_mean():
    assert of.lognashsutcliffe([1, 10, 10**5], [100, 100, 100]) == approx(0.0)


def test_lognashsutcliffe__does_not_depend_on_units():
    scaled = of.lognashsutcliffe(np.array(OBS) * 1000, np.array(SIM) * 1000)
    assert scaled == approx(of.lognashsutcliffe(OBS, SIM))


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    # After adding 1 the logs are again e = 0, 1, 5 and s = 0, 1, 6.
    evaluation = [0, E - 1, E**5 - 1]
    simulation = [0, E - 1, E**6 - 1]
    result = of.lognashsutcliffe(evaluation, simulation, epsilon=1)
    assert result == approx(1 - 1 / 14)


def test_lognashsutcliffe__epsilon_can_be_a_list():
    evaluation = [1, E - 1, E**5 - 2]
    simulation = [1, E - 1, E**6 - 2]
    result = of.lognashsutcliffe(evaluation, simulation, epsilon=[0, 1, 2])
    assert result == approx(1 - 1 / 14)


def test_lognashsutcliffe__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.lognashsutcliffe, caplog)


# --- log_p ------------------------------------------------------------------


def test_log_p__matches_hand_calculation():
    # scale = 4 / 10, so the mean squared scaled error is 3 / 0.4**2
    assert of.log_p(OBS, SIM) == approx(-3 / 0.4**2 / 2 - LOG_SQRT_2PI)


def test_log_p__perfect_simulation_gives_maximum_of_normal_log_density():
    assert of.log_p(OBS, OBS) == approx(-LOG_SQRT_2PI)


def test_log_p__scale_is_taken_from_evaluation():
    # scale = 5 / 10 when the two series are swapped
    assert of.log_p(SIM, OBS) == approx(-3 / 0.5**2 / 2 - LOG_SQRT_2PI)


def test_log_p__scale_has_a_lower_limit_of_one_hundredth():
    # mean / 10 would be 0.001; with scale 0.01 the scaled errors are -1 and 0
    assert of.log_p([0.0, 0.02], [0.01, 0.02]) == approx(-0.25 - LOG_SQRT_2PI)


def test_log_p__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.log_p, caplog)


# --- correlationcoefficient -------------------------------------------------


def test_correlationcoefficient__matches_hand_calculation():
    assert of.correlationcoefficient(OBS, SIM) == approx(52 / math.sqrt(50 * 62))


def test_correlationcoefficient__is_one_for_increasing_linear_relation():
    assert of.correlationcoefficient(OBS, [3 * x + 7 for x in OBS]) == approx(1.0)


def test_correlationcoefficient__is_minus_one_for_decreasing_linear_relation():
    assert of.correlationcoefficient(OBS, [-2 * x for x in OBS]) == approx(-1.0)


def test_correlationcoefficient__is_zero_for_uncorrelated_series():
    assert of.correlationcoefficient([1, 2, 3], [1, 3, 1]) == approx(0.0)


def test_correlationcoefficient__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.correlationcoefficient, caplog)


# --- rsquared ---------------------------------------------------------------


def test_rsquared__matches_hand_calculation():
    assert of.rsquared(OBS, SIM) == approx(52**2 / (50 * 62))


def test_rsquared__is_one_for_decreasing_linear_relation():
    assert of.rsquared(OBS, [-2 * x for x in OBS]) == approx(1.0)


def test_rsquared__is_zero_for_uncorrelated_series():
    assert of.rsquared([1, 2, 3], [1, 3, 1]) == approx(0.0)


def test_rsquared__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.rsquared, caplog)


# --- mse --------------------------------------------------------------------


def test_mse__matches_hand_calculation():
    assert of.mse(OBS, SIM) == approx(3.0)


def test_mse__is_zero_for_perfect_simulation():
    assert of.mse(OBS, OBS) == approx(0.0)


def test_mse__errors_of_opposite_sign_do_not_cancel():
    assert of.mse([0, 0], [3, -3]) == approx(9.0)


def test_mse__averages_over_valid_pairs_only():
    assert of.mse([1.0, NAN, 3.0], [0.0, 0.0, 0.0]) == approx(5.0)


def test_mse__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.mse, caplog)


# --- rmse -------------------------------------------------------------------


def test_rmse__matches_hand_calculation():
    assert of.rmse(OBS, SIM) == approx(math.sqrt(3))


def test_rmse__equals_size_of_a_constant_offset():
    assert of.rmse([1, 2, 3], [5, 6, 7]) == approx(4.0)


def test_rmse__is_zero_for_perfect_simulation():
    assert of.rmse(OBS, OBS) == approx(0.0)


def test_rmse__averages_over_valid_pairs_only():
    assert of.rmse([1.0, NAN, 7.0], [0.0, 0.0, 0.0]) == approx(5.0)


def test_rmse__of_a_single_pair_is_the_absolute_error():
    assert of.rmse([3], [5]) == approx(2.0)


def test_rmse__is_nan_for_empty_input():
    assert math.isnan(of.rmse([], []))


def test_rmse__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.rmse, caplog)


# --- mae --------------------------------------------------------------------


def test_mae__matches_hand_calculation():
    assert of.mae(OBS, SIM) == approx(1.5)


def test_mae__errors_of_opposite_sign_do_not_cancel():
    assert of.mae([0, 0], [3, -5]) == approx(4.0)


def test_mae__is_zero_for_perfect_simulation():
    assert of.mae(OBS, OBS) == approx(0.0)


def test_mae__of_a_single_pair_is_the_absolute_error():
    assert of.mae([3], [5]) == approx(2.0)


def test_mae__is_nan_for_empty_input():
    assert math.isnan(of.mae([], []))


def test_mae__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.mae, caplog)


# --- rrmse ------------------------------------------------------------------


def test_rrmse__is_rmse_divided_by_observed_mean():
    assert of.rrmse(OBS, SIM) == approx(math.sqrt(3) / 4)


def test_rrmse__is_normalised_by_evaluation_not_simulation():
    assert of.rrmse(SIM, OBS) == approx(math.sqrt(3) / 5)


def test_rrmse__is_zero_for_perfect_simulation():
    assert of.rrmse(OBS, OBS) == approx(0.0)


def test_rrmse__does_not_depend_on_units():
    scaled = of.rrmse(np.array(OBS) * 1000, np.array(SIM) * 1000)
    assert scaled == approx(math.sqrt(3) / 4)


def test_rrmse__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.rrmse, caplog)


# --- agreementindex ---------------------------------------------------------


def test_agreementindex__matches_hand_calculation():
    # |s - 4| + |e - 4| = 5, 5, 3, 13
    assert of.agreementindex(OBS, SIM) == approx(1 - 12 / (25 + 25 + 9 + 169))


def test_agreementindex__deviations_are_taken_from_the_observed_mean():
    # |s - 3| + |e - 3| = 3, 4, 10; the simulated mean of 6 would give 9, 4, 4
    assert of.agreementindex([1, 2, 6], [2, 6, 10]) == approx(1 - 33 / (9 + 16 + 100))


def test_agreementindex__is_one_for_perfect_simulation():
    assert of.agreementindex(OBS, OBS) == approx(1.0)


def test_agreementindex__is_zero_when_simulating_the_observed_mean():
    assert of.agreementindex(OBS, [4.0] * 4) == approx(0.0)


def test_agreementindex__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.agreementindex, caplog)


# --- covariance -------------------------------------------------------------


def test_covariance__is_normalised_by_n():
    assert of.covariance(OBS, SIM) == approx(52 / 4)


def test_covariance__with_itself_is_population_variance():
    assert of.covariance(OBS, OBS) == approx(50 / 4)


def test_covariance__is_negative_for_opposite_trends():
    assert of.covariance([1, 2, 3], [3, 2, 1]) == approx(-2 / 3)


def test_covariance__is_zero_for_constant_simulation():
    assert of.covariance(OBS, [3.0] * 4) == approx(0.0)


def test_covariance__ignores_constant_offsets():
    assert of.covariance([x + 100 for x in OBS], [x - 50 for x in SIM]) == approx(13.0)


def test_covariance__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.covariance, caplog)


# --- decomposed_mse ---------------------------------------------------------


def test_decomposed_mse__components_add_up_to_the_mse():
    assert of.decomposed_mse(OBS, SIM) == approx(3.0)


def test_decomposed_mse__constant_offset_leaves_squared_bias():
    assert of.decomposed_mse([1, 2, 3], [4, 5, 6]) == approx(9.0)


def test_decomposed_mse__different_spread_leaves_sdsd():
    # Same mean and perfect correlation, standard deviations 1 and 3.
    assert of.decomposed_mse([-1, 1], [-3, 3]) == approx(4.0)


def test_decomposed_mse__reordered_values_leave_lack_of_correlation():
    # Same mean and standard deviation (variance 1.25), correlation 0.8.
    assert of.decomposed_mse([1, 2, 3, 4], [2, 1, 3, 4]) == approx(2 * 1.25 * 0.2)


def test_decomposed_mse__is_zero_for_perfect_simulation():
    assert of.decomposed_mse(OBS, OBS) == approx(0.0)


def test_decomposed_mse__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.decomposed_mse, caplog)


# --- kge --------------------------------------------------------------------


def test_kge__return_all_gives_kge_correlation_alpha_beta():
    cc, alpha, beta = 52 / math.sqrt(50 * 62), math.sqrt(62 / 50), 20 / 16
    expected = 1 - math.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    result = of.kge(OBS, SIM, return_all=True)
    assert result == approx((expected, cc, alpha, beta))


def test_kge__returns_only_the_efficiency_by_default():
    # Doubled simulation: correlation 1, alpha 2, beta 2.
    result = of.kge(OBS, [2 * x for x in OBS])
    assert np.ndim(result) == 0
    assert result == approx(1 - math.sqrt(2))


def test_kge__is_one_for_perfect_simulation():
    assert of.kge(OBS, OBS) == approx(1.0)


def test_kge__reversed_series_is_penalised_for_correlation_only():
    assert of.kge([1, 2, 3], [3, 2, 1], return_all=True) == approx((-1, -1, 1, 1))


def test_kge__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.kge, caplog)


# --- kge_non_parametric -----------------------------------------------------


def test_kge_non_parametric__reordered_values_change_only_rank_correlation():
    # Ranks 3, 1, 2, 4 and 3, 2, 1, 4: 1 - 6 * (1 + 1) / (4 * (4**2 - 1)) = 0.8
    result = of.kge_non_parametric([4, 1, 2, 13], [4, 2, 1, 13], return_all=True)
    assert result == approx((0.8, 0.8, 1.0, 1.0))


def test_kge_non_parametric__alpha_compares_normalised_flow_duration_curves():
    # Curves 0.05, 0.1, 0.15, 0.7 and 0.1, 0.2, 0.3, 0.4 differ by 0.6 in total.
    result = of.kge_non_parametric([3, 1, 2, 14], [3, 1, 2, 4], return_all=True)
    assert result == approx((1 - math.sqrt(0.3**2 + 0.5**2), 1.0, 0.7, 0.5))


def test_kge_non_parametric__combines_all_three_components():
    # As above, but ranks 3, 1, 2, 4 and 1, 3, 2, 4 give a correlation of 0.2.
    result = of.kge_non_parametric([3, 1, 2, 14], [1, 3, 2, 4])
    assert result == approx(1 - math.sqrt(0.8**2 + 0.3**2 + 0.5**2))


def test_kge_non_parametric__doubled_simulation_changes_only_beta():
    result = of.kge_non_parametric(OBS, [2 * x for x in OBS], return_all=True)
    assert result == approx((0.0, 1.0, 1.0, 2.0))


def test_kge_non_parametric__returns_only_the_efficiency_by_default():
    result = of.kge_non_parametric([1, 2, 3, 4], [2, 1, 3, 4])
    assert np.ndim(result) == 0
    assert result == approx(0.8)


def test_kge_non_parametric__is_one_for_perfect_simulation():
    assert of.kge_non_parametric(OBS, OBS) == approx(1.0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="_spearmann_corr gives tied values different ranks, in order of appearance",
)
def test_kge_non_parametric__tied_values_share_their_average_rank():
    # Ranks 1.5, 1.5, 3 and 2, 1, 3 have the correlation 1.5 / sqrt(1.5 * 2).
    cc = of.kge_non_parametric([1, 1, 2], [2, 1, 3], return_all=True)[1]
    assert cc == approx(1.5 / math.sqrt(1.5 * 2))


def test_kge_non_parametric__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.kge_non_parametric, caplog)


# --- rsr --------------------------------------------------------------------


def test_rsr__is_rmse_divided_by_observed_standard_deviation():
    assert of.rsr(OBS, SIM) == approx(math.sqrt(12 / 50))


def test_rsr__is_normalised_by_evaluation_not_simulation():
    assert of.rsr(SIM, OBS) == approx(math.sqrt(12 / 62))


def test_rsr__is_zero_for_perfect_simulation():
    assert of.rsr(OBS, OBS) == approx(0.0)


def test_rsr__is_one_when_simulating_the_observed_mean():
    assert of.rsr(OBS, [4.0] * 4) == approx(1.0)


def test_rsr__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.rsr, caplog)


# --- volume_error -----------------------------------------------------------


def test_volume_error__is_relative_to_observed_volume():
    # The docstring divides by sum(simulation), which would give 4 / 20.
    assert of.volume_error(np.array(OBS), np.array(SIM)) == approx(4 / 16)


def test_volume_error__is_negative_when_simulated_volume_is_too_low():
    assert of.volume_error(np.array([4.0, 6.0]), np.array([1.0, 4.0])) == approx(-0.5)


def test_volume_error__is_zero_when_only_the_timing_is_wrong():
    assert of.volume_error(np.array([1, 2, 3]), np.array([3, 1, 2])) == approx(0.0)


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="documented to take lists, but subtracts them without converting to arrays",
)
def test_volume_error__accepts_lists():
    assert of.volume_error(OBS, SIM) == approx(4 / 16)


def test_volume_error__returns_nan_and_warns_on_length_mismatch(caplog):
    assert_nan_and_warning_on_length_mismatch(of.volume_error, caplog)
