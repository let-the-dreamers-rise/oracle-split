# -*- coding: utf-8 -*-
"""
Unit tests for spotpy.objectivefunctions.

Expected values are worked out by hand from the documented formulas, not copied
from the output of the code.

Tests marked ``xfail(strict=True)`` describe documented behaviour that the code
does not deliver at the moment. They turn into failures once the code is fixed,
as a reminder to remove the marker.
"""

import logging
import math

import numpy as np
import pytest

import spotpy.objectivefunctions as of

NAN = float("nan")
HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)

# Irregular data for tests of identities between functions
OBS = [2.0, 4.5, 3.0, 8.0, 6.5, 1.0]
SIM = [2.5, 3.0, 3.5, 9.0, 5.0, 2.0]


def approx(value):
    return pytest.approx(value, rel=1e-9, abs=1e-12)


def assert_length_mismatch_gives_nan_and_warning(func, caplog):
    """Different lengths must give NaN and a warning, also if numpy could broadcast."""
    cases = [
        ([1.0, 2.0, 3.0], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, 2.0, 3.0]),
        ([1.0, 2.0, 3.0], [1.0]),
    ]
    for evaluation, simulation in cases:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            result = func(np.array(evaluation), np.array(simulation))
        assert np.isnan(result)
        assert [r.levelno for r in caplog.records] == [logging.WARNING]
        assert "same length" in caplog.text


# --------------------------------------------------------------------- bias


def test_bias__is_zero_for_perfect_simulation():
    assert of.bias(OBS, OBS) == 0.0


def test_bias__is_mean_of_evaluation_minus_simulation():
    # differences 1, 0, 2, 1
    assert of.bias([1, 2, 3, 4], [0, 2, 1, 3]) == approx(1.0)


def test_bias__is_negative_when_simulation_is_too_high():
    assert of.bias([1, 2, 3], [3, 4, 5]) == approx(-2.0)


def test_bias__opposite_errors_cancel_out():
    assert of.bias([1, 2, 3], [2, 2, 2]) == approx(0.0)


def test_bias__returns_python_float():
    assert type(of.bias([1, 2], [2, 4])) is float


def test_bias__missing_value_does_not_make_result_nan():
    # Only the sign is checked: the sum skips the gap but is still divided by the
    # full length, which the docstring does not specify.
    result = of.bias([1.0, NAN, 3.0], [2.0, 2.0, 4.0])
    assert math.isfinite(result)
    assert result < 0


def test_bias__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.bias, caplog)


# -------------------------------------------------------------------- pbias
# The docstring defines the sign by (evaluation - simulation), the code uses
# (simulation - evaluation). Except for the xfail test, the tests below hold for
# either sign.


def test_pbias__is_zero_for_perfect_simulation():
    assert of.pbias(OBS, OBS) == 0.0


def test_pbias__magnitude_is_percentage_of_evaluation_sum():
    # total error 2, evaluation sum 10, simulation sum 12
    assert abs(of.pbias([1, 2, 3, 4], [2, 2, 4, 4])) == approx(20.0)


def test_pbias__over_and_underestimation_have_opposite_signs():
    over = of.pbias([10, 10], [15, 15])
    under = of.pbias([10, 10], [5, 5])
    assert abs(over) == approx(50.0)
    assert over == approx(-under)


def test_pbias__does_not_depend_on_units():
    scaled = of.pbias(1000 * np.array(OBS), 1000 * np.array(SIM))
    assert scaled == approx(of.pbias(OBS, SIM))


def test_pbias__skips_time_steps_with_missing_evaluation():
    # valid pairs: (1, 2), (3, 4) -> total error 2, evaluation sum 4
    assert abs(of.pbias([1.0, NAN, 3.0], [2.0, 9.0, 4.0])) == approx(50.0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="docstring: 100*sum(e-s)/sum(e), code: 100*sum(s-e)/sum(e)",
)
def test_pbias__sign_follows_documented_formula():
    # 100 * ((10 - 15) + (10 - 15)) / 20
    assert of.pbias([10, 10], [15, 15]) == approx(-50.0)


def test_pbias__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.pbias, caplog)


# ------------------------------------------------------------ nashsutcliffe


def test_nashsutcliffe__is_one_for_perfect_simulation():
    assert of.nashsutcliffe(OBS, OBS) == approx(1.0)


def test_nashsutcliffe__hand_computed_value():
    # squared error 4, squared deviation from the mean 5
    assert of.nashsutcliffe([1, 2, 3, 4], [1, 2, 3, 6]) == approx(0.2)


def test_nashsutcliffe__is_zero_when_simulating_the_observed_mean():
    assert of.nashsutcliffe([1, 2, 3, 4], [2.5] * 4) == approx(0.0)


def test_nashsutcliffe__is_negative_when_worse_than_the_mean():
    # squared errors 9 + 1 + 1 + 9 = 20
    assert of.nashsutcliffe([1, 2, 3, 4], [4, 3, 2, 1]) == approx(-3.0)


def test_nashsutcliffe__is_normalised_by_evaluation_not_simulation():
    # squared error 14 in both cases, deviations 2 and 8
    assert of.nashsutcliffe([1, 2, 3], [2, 4, 6]) == approx(1 - 14 / 2)
    assert of.nashsutcliffe([2, 4, 6], [1, 2, 3]) == approx(1 - 14 / 8)


def test_nashsutcliffe__skips_time_steps_with_missing_evaluation():
    result = of.nashsutcliffe([1.0, 2.0, NAN, 3.0, 4.0], [1.0, 2.0, 50.0, 3.0, 6.0])
    assert result == approx(0.2)


def test_nashsutcliffe__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.nashsutcliffe, caplog)


# --------------------------------------------------------- lognashsutcliffe


def test_lognashsutcliffe__is_one_for_perfect_simulation():
    assert of.lognashsutcliffe(OBS, OBS) == approx(1.0)


def test_lognashsutcliffe__hand_computed_value():
    # logs of evaluation 0, 1, 2 and simulation 1, 1, 2: 1 - 1/2
    evaluation = [1.0, math.e, math.e**2]
    simulation = [math.e, math.e, math.e**2]
    assert of.lognashsutcliffe(evaluation, simulation) == approx(0.5)


def test_lognashsutcliffe__is_zero_for_the_geometric_mean():
    # The benchmark is the mean of the logs, not the log of the mean
    evaluation = [1.0, math.e, math.e**2]
    assert of.lognashsutcliffe(evaluation, [math.e] * 3) == approx(0.0)


def test_lognashsutcliffe__equals_nashsutcliffe_of_the_logs():
    expected = of.nashsutcliffe(np.log(OBS), np.log(SIM))
    assert of.lognashsutcliffe(OBS, SIM) == approx(expected)


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    # after adding 1 the logs are 0, 1, 2 and 1, 1, 2
    evaluation = [0.0, math.e - 1, math.e**2 - 1]
    simulation = [math.e - 1, math.e - 1, math.e**2 - 1]
    assert of.lognashsutcliffe(evaluation, simulation, epsilon=1) == approx(0.5)


def test_lognashsutcliffe__epsilon_can_be_a_list():
    evaluation = [0.0, math.e, math.e**2]
    simulation = [math.e - 1, math.e, math.e**2]
    result = of.lognashsutcliffe(evaluation, simulation, epsilon=[1, 0, 0])
    assert result == approx(0.5)


def test_lognashsutcliffe__zero_values_need_epsilon():
    evaluation, simulation = [0.0, 1.0, 2.0], [0.5, 1.0, 2.0]
    with np.errstate(all="ignore"):
        assert not math.isfinite(of.lognashsutcliffe(evaluation, simulation))
    assert math.isfinite(of.lognashsutcliffe(evaluation, simulation, epsilon=0.1))


def test_lognashsutcliffe__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.lognashsutcliffe, caplog)


# -------------------------------------------------------------------- log_p


def test_log_p__perfect_simulation_gives_standard_normal_maximum():
    assert of.log_p(OBS, OBS) == approx(-HALF_LOG_2PI)


def test_log_p__hand_computed_value():
    # scale 1, standardised errors 1 and -2: mean of -1/2 and -2
    assert of.log_p([10, 10], [9, 12]) == approx(-1.25 - HALF_LOG_2PI)


def test_log_p__error_is_scaled_by_a_tenth_of_the_evaluation_mean():
    # scale 2, standardised error 1
    assert of.log_p([20, 20], [18, 18]) == approx(-0.5 - HALF_LOG_2PI)


def test_log_p__scale_has_a_lower_limit_of_one_hundredth():
    # a tenth of the mean would be 0 and 0.005, 0.01 is used instead
    assert of.log_p([0, 0], [0.01, 0.01]) == approx(-0.5 - HALF_LOG_2PI)
    assert of.log_p([0.05, 0.05], [0.06, 0.06]) == approx(-0.5 - HALF_LOG_2PI)


def test_log_p__scale_just_above_the_lower_limit_is_kept():
    # scale 0.02, standardised error 1
    assert of.log_p([0.2, 0.2], [0.22, 0.22]) == approx(-0.5 - HALF_LOG_2PI)


def test_log_p__decreases_with_growing_error():
    values = [of.log_p([10, 10], [10 + d, 10 + d]) for d in (0, 1, 2, 5)]
    assert values == sorted(values, reverse=True)
    assert len(set(values)) == len(values)


def test_log_p__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.log_p, caplog)


# --------------------------------------------------- correlationcoefficient


def test_correlationcoefficient__is_one_for_positive_linear_relation():
    assert of.correlationcoefficient([1, 2, 3, 4], [5, 7, 9, 11]) == approx(1.0)


def test_correlationcoefficient__is_minus_one_for_negative_linear_relation():
    assert of.correlationcoefficient([1, 2, 3, 4], [8, 6, 4, 2]) == approx(-1.0)


def test_correlationcoefficient__hand_computed_value():
    # sum of products 1, both sums of squares 2
    assert of.correlationcoefficient([1, 2, 3], [1, 3, 2]) == approx(0.5)


def test_correlationcoefficient__is_zero_for_uncorrelated_data():
    assert of.correlationcoefficient([1, 2, 3], [1, 0, 1]) == approx(0.0)


def test_correlationcoefficient__is_symmetric():
    forward = of.correlationcoefficient(OBS, SIM)
    assert of.correlationcoefficient(SIM, OBS) == approx(forward)


def test_correlationcoefficient__is_nan_for_constant_simulation():
    with np.errstate(all="ignore"):
        assert np.isnan(of.correlationcoefficient([1, 2, 3], [2, 2, 2]))


def test_correlationcoefficient__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.correlationcoefficient, caplog)


# ----------------------------------------------------------------- rsquared


def test_rsquared__is_one_for_perfect_simulation():
    assert of.rsquared(OBS, OBS) == approx(1.0)


def test_rsquared__hand_computed_value():
    # correlation 0.5
    assert of.rsquared([1, 2, 3], [1, 3, 2]) == approx(0.25)


def test_rsquared__is_one_for_negative_linear_relation():
    assert of.rsquared([1, 2, 3, 4], [8, 6, 4, 2]) == approx(1.0)


def test_rsquared__ignores_offset_and_scale():
    simulation = 3 * np.array(SIM) + 100
    assert of.rsquared(OBS, simulation) == approx(of.rsquared(OBS, SIM))


def test_rsquared__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.rsquared, caplog)


# ---------------------------------------------------------------------- mse


def test_mse__is_zero_for_perfect_simulation():
    assert of.mse(OBS, OBS) == 0.0


def test_mse__hand_computed_value():
    # squared errors 1, 4, 0, 9
    assert of.mse([1, 2, 3, 4], [2, 0, 3, 7]) == approx(3.5)


def test_mse__opposite_errors_do_not_cancel_out():
    assert of.mse([1, 2, 3], [2, 2, 2]) == approx(2 / 3)


def test_mse__is_symmetric():
    assert of.mse(OBS, SIM) == approx(of.mse(SIM, OBS))


@pytest.mark.parametrize(
    "evaluation, simulation",
    [([1.0, NAN, 3.0], [2.0, 9.0, 6.0]), ([1.0, 9.0, 3.0], [2.0, NAN, 6.0])],
)
def test_mse__averages_over_valid_pairs_only(evaluation, simulation):
    # squared errors 1 and 9 over two valid pairs
    assert of.mse(evaluation, simulation) == approx(5.0)


def test_mse__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.mse, caplog)


# --------------------------------------------------------------------- rmse


def test_rmse__is_zero_for_perfect_simulation():
    assert of.rmse(OBS, OBS) == 0.0


def test_rmse__hand_computed_value():
    # squared errors 9 and 16
    assert of.rmse([0, 0], [3, 4]) == approx(math.sqrt(12.5))


def test_rmse__equals_the_error_when_it_is_constant():
    assert of.rmse([1, 2, 3], [4, 5, 6]) == approx(3.0)


def test_rmse__scales_linearly_with_the_data():
    scaled = of.rmse(10 * np.array(OBS), 10 * np.array(SIM))
    assert scaled == approx(10 * of.rmse(OBS, SIM))


def test_rmse__works_for_a_single_value():
    assert of.rmse([2], [5]) == approx(3.0)


def test_rmse__empty_input_returns_nan():
    assert np.isnan(of.rmse([], []))


def test_rmse__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.rmse, caplog)


# ---------------------------------------------------------------------- mae


def test_mae__is_zero_for_perfect_simulation():
    assert of.mae(OBS, OBS) == 0.0


def test_mae__hand_computed_value():
    # absolute errors 1, 2, 0, 3
    assert of.mae([1, 2, 3, 4], [2, 0, 3, 7]) == approx(1.5)


def test_mae__opposite_errors_do_not_cancel_out():
    assert of.mae([1, 2, 3], [2, 2, 2]) == approx(2 / 3)


def test_mae__is_symmetric():
    assert of.mae(OBS, SIM) == approx(of.mae(SIM, OBS))


def test_mae__works_for_a_single_value():
    assert of.mae([2], [5]) == approx(3.0)


def test_mae__empty_input_returns_nan():
    assert np.isnan(of.mae([], []))


def test_mae__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.mae, caplog)


# -------------------------------------------------------------------- rrmse


def test_rrmse__is_zero_for_perfect_simulation():
    assert of.rrmse(OBS, OBS) == 0.0


def test_rrmse__hand_computed_value():
    # RMSE sqrt(12.5), evaluation mean 5
    assert of.rrmse([4, 6], [7, 10]) == approx(math.sqrt(12.5) / 5)


def test_rrmse__is_relative_to_evaluation_mean_not_simulation_mean():
    # RMSE 2 in both cases, means 2 and 4
    assert of.rrmse([1, 2, 3], [3, 4, 5]) == approx(1.0)
    assert of.rrmse([3, 4, 5], [1, 2, 3]) == approx(0.5)


def test_rrmse__does_not_depend_on_units():
    scaled = of.rrmse(1000 * np.array(OBS), 1000 * np.array(SIM))
    assert scaled == approx(of.rrmse(OBS, SIM))


def test_rrmse__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.rrmse, caplog)


# ----------------------------------------------------------- agreementindex


def test_agreementindex__is_one_for_perfect_simulation():
    assert of.agreementindex(OBS, OBS) == approx(1.0)


def test_agreementindex__hand_computed_value():
    # squared error 2, potential error (0+1)^2 + (0+0)^2 + (2+1)^2 = 10
    assert of.agreementindex([1, 2, 3], [2, 2, 4]) == approx(0.8)


def test_agreementindex__is_zero_when_simulating_the_observed_mean():
    assert of.agreementindex([1, 2, 3], [2, 2, 2]) == approx(0.0)


def test_agreementindex__is_zero_for_mirrored_simulation():
    # squared error 20, potential error 3^2 + 1^2 + 1^2 + 3^2 = 20
    assert of.agreementindex([1, 2, 3, 4], [4, 3, 2, 1]) == approx(0.0)


def test_agreementindex__stays_between_zero_and_one():
    for simulation in (SIM, SIM[::-1], [100.0] * 6, [-5.0, 80.0, 0.0, 3.0, -9.0, 1.0]):
        assert 0.0 <= of.agreementindex(OBS, simulation) <= 1.0


def test_agreementindex__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.agreementindex, caplog)


# --------------------------------------------------------------- covariance


def test_covariance__divides_by_n():
    # sum of products 10, N = 4 (dividing by N - 1 would give 3.33)
    assert of.covariance([1, 2, 3, 4], [2, 4, 6, 8]) == approx(2.5)


def test_covariance__of_a_series_with_itself_is_its_variance():
    # squared deviations 2.25 + 0.25 + 0.25 + 2.25 = 5
    assert of.covariance([1, 2, 3, 4], [1, 2, 3, 4]) == approx(1.25)


def test_covariance__is_negative_for_opposite_trends():
    assert of.covariance([1, 2, 3, 4], [8, 6, 4, 2]) == approx(-2.5)


def test_covariance__ignores_constant_offsets():
    shifted = of.covariance(np.array(OBS) + 100, np.array(SIM) - 50)
    assert shifted == approx(of.covariance(OBS, SIM))


def test_covariance__is_zero_for_constant_simulation():
    assert of.covariance([1, 2, 3], [5, 5, 5]) == approx(0.0)


def test_covariance__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.covariance, caplog)


# ----------------------------------------------------------- decomposed_mse


def test_decomposed_mse__is_zero_for_perfect_simulation():
    assert of.decomposed_mse(OBS, OBS) == approx(0.0)


def test_decomposed_mse__offset_only_gives_squared_bias():
    assert of.decomposed_mse([1, 2, 3], [3, 4, 5]) == approx(4.0)


def test_decomposed_mse__spread_only_gives_squared_difference_of_deviations():
    # equal means, correlation 1, standard deviations 1 and 3
    assert of.decomposed_mse([4, 6], [2, 8]) == approx(4.0)


def test_decomposed_mse__pattern_only_gives_lack_of_correlation():
    # equal means and variances (2/3), correlation 0.5: 2 * 2/3 * 0.5
    assert of.decomposed_mse([1, 2, 3], [1, 3, 2]) == approx(2 / 3)


def test_decomposed_mse__components_add_up_to_the_mse():
    # squared errors 0.25, 2.25, 0.25, 1, 2.25, 1
    assert of.decomposed_mse(OBS, SIM) == approx(7 / 6)


def test_decomposed_mse__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.decomposed_mse, caplog)


# ---------------------------------------------------------------------- kge


def test_kge__is_one_for_perfect_simulation():
    assert of.kge(OBS, OBS) == approx(1.0)


def test_kge__offset_only_affects_the_mean_ratio():
    # correlation 1, alpha 1, beta 5 / 2.5
    assert of.kge([1, 2, 3, 4], [3.5, 4.5, 5.5, 6.5]) == approx(0.0)


def test_kge__scaling_affects_deviation_and_mean_ratio():
    # correlation 1, alpha 2, beta 2
    assert of.kge([1, 2, 3, 4], [2, 4, 6, 8]) == approx(1 - math.sqrt(2))


def test_kge__reversed_simulation_only_affects_the_correlation():
    assert of.kge([1, 2, 3, 4], [4, 3, 2, 1]) == approx(-1.0)


def test_kge__return_all_gives_kge_correlation_alpha_beta():
    # simulation = 14 - 3 * evaluation, sums 26 and 10
    result = of.kge([1, 2, 3, 4], [11, 8, 5, 2], return_all=True)
    expected = (1 - math.sqrt(2**2 + 2**2 + 1.6**2), -1.0, 3.0, 2.6)
    assert result == approx(expected)


def test_kge__default_returns_only_the_efficiency():
    result = of.kge(OBS, SIM)
    assert np.ndim(result) == 0
    assert result == of.kge(OBS, SIM, return_all=True)[0]


def test_kge__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.kge, caplog)


# ------------------------------------------------------- kge_non_parametric


def test_kge_non_parametric__is_one_for_perfect_simulation():
    assert of.kge_non_parametric(OBS, OBS) == approx(1.0)


def test_kge_non_parametric__scaling_only_affects_the_mean_ratio():
    # Unlike kge, alpha compares normalised flow duration curves and stays 1
    result = of.kge_non_parametric([1, 2, 3, 4], [2, 4, 6, 8], return_all=True)
    assert result == approx((0.0, 1.0, 1.0, 2.0))


def test_kge_non_parametric__reversed_simulation_only_affects_the_correlation():
    result = of.kge_non_parametric([1, 2, 3, 4], [4, 3, 2, 1], return_all=True)
    assert result == approx((-1.0, -1.0, 1.0, 1.0))


def test_kge_non_parametric__correlation_is_one_for_any_increasing_relation():
    evaluation = [3.0, 1.0, 4.0, 2.0]
    simulation = [27.0, 1.0, 64.0, 8.0]
    _, cc, _, _ = of.kge_non_parametric(evaluation, simulation, return_all=True)
    assert cc == approx(1.0)
    assert of.correlationcoefficient(evaluation, simulation) < 0.99


def test_kge_non_parametric__return_all_gives_kge_correlation_alpha_beta():
    # rank differences 1, 1, 0, 0: 1 - 6 * 2 / (4 * 15) = 0.8
    # sorted shares .04 .12 .16 .68 and .1 .2 .3 .4: 1 - 0.56 / 2 = 0.72
    # sums 25 and 10
    result = of.kge_non_parametric([1, 2, 3, 4], [3, 1, 4, 17], return_all=True)
    expected = (1 - math.sqrt(0.2**2 + 0.28**2 + 1.5**2), 0.8, 0.72, 2.5)
    assert result == approx(expected)


def test_kge_non_parametric__default_returns_only_the_efficiency():
    result = of.kge_non_parametric(OBS, SIM)
    assert np.ndim(result) == 0
    assert result == of.kge_non_parametric(OBS, SIM, return_all=True)[0]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="_spearmann_corr ranks equal values by position instead of averaging",
)
def test_kge_non_parametric__order_of_tied_time_steps_does_not_matter():
    # The same four (evaluation, simulation) pairs, the first two swapped
    first = of.kge_non_parametric([1, 1, 2, 3], [2, 1, 3, 4])
    second = of.kge_non_parametric([1, 1, 2, 3], [1, 2, 3, 4])
    assert first == approx(second)


def test_kge_non_parametric__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.kge_non_parametric, caplog)


# ---------------------------------------------------------------------- rsr


def test_rsr__is_zero_for_perfect_simulation():
    assert of.rsr(OBS, OBS) == 0.0


def test_rsr__hand_computed_value():
    # RMSE 1, standard deviation of the evaluation 2
    assert of.rsr([2, 6], [3, 5]) == approx(0.5)


def test_rsr__is_one_when_simulating_the_observed_mean():
    assert of.rsr([1, 2, 3, 4], [2.5] * 4) == approx(1.0)


def test_rsr__is_normalised_by_evaluation_not_simulation():
    # RMSE 1 in both cases, standard deviations 2 and 1
    assert of.rsr([3, 5], [2, 6]) == approx(1.0)
    assert of.rsr([2, 6], [3, 5]) == approx(0.5)


def test_rsr__is_consistent_with_nashsutcliffe():
    assert of.rsr(OBS, SIM) ** 2 == approx(1 - of.nashsutcliffe(OBS, SIM))


def test_rsr__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.rsr, caplog)


# ------------------------------------------------------------- volume_error


def test_volume_error__is_zero_for_perfect_simulation():
    assert of.volume_error(np.array(OBS), np.array(OBS)) == 0.0


def test_volume_error__is_relative_to_the_evaluation_sum():
    # Sums 10 and 12. The formula in the docstring divides by sum(simulation),
    # which would give 1/6. The code divides by the observed volume.
    evaluation, simulation = np.array([1, 2, 3, 4]), np.array([2, 2, 4, 4])
    assert of.volume_error(evaluation, simulation) == approx(0.2)


def test_volume_error__is_negative_when_simulated_volume_is_too_low():
    assert of.volume_error(np.array([10, 10]), np.array([5, 10])) == approx(-0.25)


def test_volume_error__only_depends_on_the_totals():
    evaluation, simulation = np.array([1, 2, 3, 4]), np.array([10, 0, 0, 0])
    assert of.volume_error(evaluation, simulation) == approx(0.0)


def test_volume_error__returns_python_float():
    assert type(of.volume_error(np.array([1, 2]), np.array([2, 4]))) is float


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="inputs are documented as lists, but are subtracted without np.array()",
)
def test_volume_error__accepts_lists():
    assert of.volume_error([1, 2, 3, 4], [2, 2, 4, 4]) == approx(0.2)


def test_volume_error__length_mismatch_returns_nan_and_warns(caplog):
    assert_length_mismatch_gives_nan_and_warning(of.volume_error, caplog)
