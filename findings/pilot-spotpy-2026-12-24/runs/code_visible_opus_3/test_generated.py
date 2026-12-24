# -*- coding: utf-8 -*-
"""
Unit tests for spotpy.objectivefunctions.

Expected values are worked out by hand from the formulas, not copied from the
output of the code. Most tests share this small data set:

    OBS = 1 2 3 4     mean 2.5, sum of squared deviations 5
    SIM = 2 2 5 3     mean 3.0, sum of squared deviations 6
    OBS - SIM = -1 0 -2 1     sum -2, sum of squares 6, sum of absolutes 4
    sum of cross deviations = 3

The two series have different means and spreads, so using the wrong one as the
reference changes the result. The exception is agreementindex, which has its own
test for that.

Tests marked xfail describe behaviour that is documented (or that the metric
needs) but that the code does not have at the moment. They are strict: once the
code is fixed they are reported as failures until the marker is removed.
"""

import logging

import numpy as np
import pytest

import spotpy.objectivefunctions as of

OBS = [1.0, 2.0, 3.0, 4.0]
SIM = [2.0, 2.0, 5.0, 3.0]


def assert_length_mismatch_is_reported(function, caplog):
    """Different lengths must give nan plus a warning, whichever is longer."""
    for evaluation, simulation in ((OBS, SIM[:3]), (OBS[:3], SIM)):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            result = function(evaluation, simulation)
        assert np.isnan(result)
        assert "same length" in caplog.text


# --- bias --------------------------------------------------------------------


def test_bias__known_value():
    assert of.bias(OBS, SIM) == pytest.approx(-0.5)


def test_bias__is_zero_for_perfect_simulation():
    assert of.bias(OBS, OBS) == 0


def test_bias__is_positive_when_simulation_is_too_low():
    assert of.bias([5, 6, 7], [3, 4, 5]) == pytest.approx(2)


def test_bias__opposite_errors_cancel():
    assert of.bias([1, 2, 3], [2, 2, 2]) == pytest.approx(0)


def test_bias__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.bias, caplog)


# --- pbias -------------------------------------------------------------------


def test_pbias__magnitude_is_percentage_of_observed_sum():
    # The sign is covered by test_pbias__sign_follows_documented_formula.
    assert abs(of.pbias(OBS, SIM)) == pytest.approx(20)


def test_pbias__is_zero_for_perfect_simulation():
    assert of.pbias(OBS, OBS) == 0


def test_pbias__over_and_underestimation_have_opposite_signs():
    too_high = of.pbias([10, 10], [15, 15])
    too_low = of.pbias([10, 10], [5, 5])
    assert abs(too_high) == pytest.approx(50)
    assert too_low == pytest.approx(-too_high)


def test_pbias__does_not_depend_on_units():
    scaled = of.pbias([1000 * x for x in OBS], [1000 * x for x in SIM])
    assert scaled == pytest.approx(of.pbias(OBS, SIM))


def test_pbias__skips_missing_observations():
    # Without the second pair: differences sum to 2, observations to 8.
    assert abs(of.pbias([1, np.nan, 3, 4], SIM)) == pytest.approx(25)


def test_pbias__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.pbias, caplog)


@pytest.mark.xfail(
    strict=True,
    reason="docstring says 100*sum(e-s)/sum(e), the code computes 100*sum(s-e)/sum(e)",
)
def test_pbias__sign_follows_documented_formula():
    assert of.pbias(OBS, SIM) == pytest.approx(-20)


# --- nashsutcliffe -----------------------------------------------------------


def test_nashsutcliffe__known_value():
    assert of.nashsutcliffe(OBS, SIM) == pytest.approx(1 - 6 / 5)


def test_nashsutcliffe__is_one_for_perfect_simulation():
    assert of.nashsutcliffe(OBS, OBS) == 1


def test_nashsutcliffe__is_zero_when_simulation_is_observed_mean():
    assert of.nashsutcliffe(OBS, [2.5] * 4) == pytest.approx(0)


def test_nashsutcliffe__is_normalised_by_first_argument():
    # Swapped arguments divide by the spread of SIM (6) instead of OBS (5).
    assert of.nashsutcliffe(SIM, OBS) == pytest.approx(1 - 6 / 6)


def test_nashsutcliffe__skips_missing_observations():
    # Without the second pair: errors 1, 4, 1; observations 1, 3, 4 (mean 8/3).
    expected = 1 - 6 / (14 / 3)
    assert of.nashsutcliffe([1, np.nan, 3, 4], SIM) == pytest.approx(expected)


def test_nashsutcliffe__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.nashsutcliffe, caplog)


# --- lognashsutcliffe --------------------------------------------------------


def test_lognashsutcliffe__known_value():
    # In log10 units: observations 0 1 2 (squared deviations 2), one error of 1.
    assert of.lognashsutcliffe([1, 10, 100], [10, 10, 100]) == pytest.approx(0.5)


def test_lognashsutcliffe__is_one_for_perfect_simulation():
    assert of.lognashsutcliffe(OBS, OBS) == 1


def test_lognashsutcliffe__is_zero_when_simulation_is_geometric_mean():
    result = of.lognashsutcliffe([1, 10, 100], [10, 10, 10])
    assert result == pytest.approx(0)


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    # Adding 1 turns this into the data of the known value test.
    result = of.lognashsutcliffe([0, 9, 99], [9, 9, 99], epsilon=1)
    assert result == pytest.approx(0.5)


def test_lognashsutcliffe__epsilon_can_be_a_list():
    result = of.lognashsutcliffe([0, 8, 97], [9, 8, 97], epsilon=[1, 2, 3])
    assert result == pytest.approx(0.5)


def test_lognashsutcliffe__zero_without_epsilon_is_not_finite():
    with np.errstate(all="ignore"):
        result = of.lognashsutcliffe([1, 10, 100], [0, 10, 100])
    assert not np.isfinite(result)


def test_lognashsutcliffe__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.lognashsutcliffe, caplog)


# --- log_p -------------------------------------------------------------------

LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)


def test_log_p__known_value():
    # scale = 2.5 / 10, scaled errors -4 0 -8 4, mean of squares / 2 = 12
    assert of.log_p(OBS, SIM) == pytest.approx(-12 - LOG_SQRT_2PI)


def test_log_p__perfect_simulation_gives_maximum_of_normal_density():
    assert of.log_p(OBS, OBS) == pytest.approx(-LOG_SQRT_2PI)


def test_log_p__scale_has_lower_limit():
    # The mean is 0, so the scale is 0.01 and the scaled errors are 1 and 2.
    result = of.log_p([0, 0], [0.01, 0.02])
    assert result == pytest.approx(-1.25 - LOG_SQRT_2PI)


def test_log_p__decreases_with_larger_errors():
    close = of.log_p(OBS, [1.1, 2.1, 3.1, 4.1])
    far = of.log_p(OBS, [1.5, 2.5, 3.5, 4.5])
    assert far < close < of.log_p(OBS, OBS)


def test_log_p__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.log_p, caplog)


# --- correlationcoefficient --------------------------------------------------


def test_correlationcoefficient__known_value():
    expected = 3 / np.sqrt(5 * 6)
    assert of.correlationcoefficient(OBS, SIM) == pytest.approx(expected)


def test_correlationcoefficient__is_one_for_increasing_linear_relation():
    result = of.correlationcoefficient(OBS, [2 * x + 7 for x in OBS])
    assert result == pytest.approx(1)


def test_correlationcoefficient__is_minus_one_for_decreasing_linear_relation():
    assert of.correlationcoefficient(OBS, OBS[::-1]) == pytest.approx(-1)


def test_correlationcoefficient__is_zero_for_uncorrelated_series():
    assert of.correlationcoefficient([-1, 0, 1], [1, 0, 1]) == pytest.approx(0)


def test_correlationcoefficient__is_nan_for_constant_simulation():
    with np.errstate(all="ignore"):
        assert np.isnan(of.correlationcoefficient(OBS, [2, 2, 2, 2]))


def test_correlationcoefficient__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.correlationcoefficient, caplog)


# --- rsquared ----------------------------------------------------------------


def test_rsquared__known_value():
    assert of.rsquared(OBS, SIM) == pytest.approx(9 / 30)


def test_rsquared__is_one_for_biased_linear_relation():
    assert of.rsquared(OBS, [2 * x + 7 for x in OBS]) == pytest.approx(1)


def test_rsquared__is_one_for_negative_correlation():
    assert of.rsquared(OBS, OBS[::-1]) == pytest.approx(1)


def test_rsquared__is_zero_for_uncorrelated_series():
    assert of.rsquared([-1, 0, 1], [1, 0, 1]) == pytest.approx(0)


def test_rsquared__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.rsquared, caplog)


# --- mse ---------------------------------------------------------------------


def test_mse__known_value():
    assert of.mse(OBS, SIM) == pytest.approx(6 / 4)


def test_mse__is_zero_for_perfect_simulation():
    assert of.mse(OBS, OBS) == 0


def test_mse__opposite_errors_do_not_cancel():
    assert of.mse([0, 0], [-3, 3]) == pytest.approx(9)


def test_mse__skips_pairs_with_missing_values():
    # The remaining squared errors are 1, 4 and 1.
    assert of.mse([1, np.nan, 3, 4], SIM) == pytest.approx(2)
    assert of.mse(OBS, [2, np.nan, 5, 3]) == pytest.approx(2)


def test_mse__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.mse, caplog)


# --- rmse --------------------------------------------------------------------


def test_rmse__known_value():
    assert of.rmse(OBS, SIM) == pytest.approx(np.sqrt(1.5))


def test_rmse__is_zero_for_perfect_simulation():
    assert of.rmse(OBS, OBS) == 0


def test_rmse__equals_size_of_constant_error():
    assert of.rmse(OBS, [x - 3 for x in OBS]) == pytest.approx(3)


def test_rmse__skips_pairs_with_missing_values():
    assert of.rmse([1, np.nan, 3, 4], SIM) == pytest.approx(np.sqrt(2))


def test_rmse__is_nan_for_empty_input():
    assert np.isnan(of.rmse([], []))


def test_rmse__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.rmse, caplog)


# --- mae ---------------------------------------------------------------------


def test_mae__known_value():
    assert of.mae(OBS, SIM) == pytest.approx(4 / 4)


def test_mae__is_zero_for_perfect_simulation():
    assert of.mae(OBS, OBS) == 0


def test_mae__opposite_errors_do_not_cancel():
    assert of.mae([0, 0], [-3, 3]) == pytest.approx(3)


def test_mae__weights_errors_linearly():
    # Mean of 0, 0 and 6. The root mean square would be 3.46.
    assert of.mae([1, 1, 1], [1, 1, 7]) == pytest.approx(2)


def test_mae__is_nan_for_empty_input():
    assert np.isnan(of.mae([], []))


def test_mae__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.mae, caplog)


# --- rrmse -------------------------------------------------------------------


def test_rrmse__known_value():
    assert of.rrmse(OBS, SIM) == pytest.approx(np.sqrt(1.5) / 2.5)


def test_rrmse__is_zero_for_perfect_simulation():
    assert of.rrmse(OBS, OBS) == 0


def test_rrmse__does_not_depend_on_units():
    scaled = of.rrmse([1000 * x for x in OBS], [1000 * x for x in SIM])
    assert scaled == pytest.approx(np.sqrt(1.5) / 2.5)


def test_rrmse__is_relative_to_mean_of_first_argument():
    assert of.rrmse([10, 10], [15, 15]) == pytest.approx(5 / 10)
    assert of.rrmse([15, 15], [10, 10]) == pytest.approx(5 / 15)


def test_rrmse__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.rrmse, caplog)


# --- agreementindex ----------------------------------------------------------


def test_agreementindex__known_value():
    # Denominator terms |s - 2.5| + |e - 2.5| = 2 1 3 2, sum of squares 18.
    assert of.agreementindex(OBS, SIM) == pytest.approx(1 - 6 / 18)


def test_agreementindex__is_one_for_perfect_simulation():
    assert of.agreementindex(OBS, OBS) == 1


def test_agreementindex__is_zero_for_mirrored_simulation():
    assert of.agreementindex([1, 2, 3], [3, 2, 1]) == pytest.approx(0)


def test_agreementindex__uses_mean_of_first_argument():
    # Swapped arguments give |e - 3| + |s - 3| = 3 2 2 1, sum of squares 18,
    # so a data set is used here where the two directions differ.
    assert of.agreementindex([0, 2], [2, 2]) == pytest.approx(1 - 4 / 8)
    assert of.agreementindex([2, 2], [0, 2]) == pytest.approx(1 - 4 / 4)


def test_agreementindex__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.agreementindex, caplog)


# --- covariance --------------------------------------------------------------


def test_covariance__known_value_divides_by_n():
    assert of.covariance(OBS, SIM) == pytest.approx(3 / 4)


def test_covariance__with_itself_is_population_variance():
    assert of.covariance(OBS, OBS) == pytest.approx(5 / 4)


def test_covariance__is_negative_for_opposite_trends():
    assert of.covariance(OBS, OBS[::-1]) == pytest.approx(-5 / 4)


def test_covariance__does_not_change_with_constant_offset():
    result = of.covariance([x + 100 for x in OBS], [x - 50 for x in SIM])
    assert result == pytest.approx(3 / 4)


def test_covariance__is_zero_for_constant_simulation():
    assert of.covariance(OBS, [7, 7, 7, 7]) == pytest.approx(0)


def test_covariance__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.covariance, caplog)


# --- decomposed_mse ----------------------------------------------------------


def test_decomposed_mse__components_add_up_to_mean_squared_error():
    assert of.decomposed_mse(OBS, SIM) == pytest.approx(6 / 4)


def test_decomposed_mse__is_zero_for_perfect_simulation():
    assert of.decomposed_mse(OBS, OBS) == pytest.approx(0)


def test_decomposed_mse__constant_offset_leaves_only_squared_bias():
    assert of.decomposed_mse(OBS, [x + 3 for x in OBS]) == pytest.approx(9)


def test_decomposed_mse__wrong_spread_leaves_only_sdsd():
    # Same mean and correlation 1, standard deviations sqrt(2/3) and 2*sqrt(2/3).
    assert of.decomposed_mse([1, 2, 3], [0, 2, 4]) == pytest.approx(2 / 3)


def test_decomposed_mse__wrong_timing_leaves_only_lcs():
    # Same mean and spread, correlation -1: 2 * 2/3 * (1 + 1).
    assert of.decomposed_mse([1, 2, 3], [3, 2, 1]) == pytest.approx(8 / 3)


def test_decomposed_mse__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.decomposed_mse, caplog)


# --- kge ---------------------------------------------------------------------


def test_kge__known_value():
    cc, alpha, beta = 3 / np.sqrt(30), np.sqrt(6 / 5), 12 / 10
    expected = 1 - np.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    assert of.kge(OBS, SIM) == pytest.approx(expected)


def test_kge__return_all_gives_kge_and_components():
    kge, cc, alpha, beta = of.kge(OBS, SIM, return_all=True)
    assert kge == pytest.approx(of.kge(OBS, SIM))
    assert cc == pytest.approx(3 / np.sqrt(30))
    assert alpha == pytest.approx(np.sqrt(6 / 5))
    assert beta == pytest.approx(12 / 10)


def test_kge__is_one_for_perfect_simulation():
    assert of.kge(OBS, OBS) == pytest.approx(1)


def test_kge__doubled_simulation_changes_alpha_and_beta():
    # cc = 1, alpha = 2, beta = 2
    assert of.kge(OBS, [2 * x for x in OBS]) == pytest.approx(1 - np.sqrt(2))


def test_kge__reversed_simulation_changes_only_correlation():
    # cc = -1, alpha = 1, beta = 1
    assert of.kge(OBS, OBS[::-1]) == pytest.approx(-1)


def test_kge__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.kge, caplog)


# --- kge_non_parametric ------------------------------------------------------


def test_kge_non_parametric__rank_correlation_known_value():
    # Same values in another order: alpha = beta = 1.
    # Rank differences 1 1 1 1, so cc = 1 - 6 * 4 / (4 * 15) = 0.6.
    kge, cc, alpha, beta = of.kge_non_parametric(
        [1, 2, 3, 4], [2, 1, 4, 3], return_all=True
    )
    assert cc == pytest.approx(0.6)
    assert alpha == pytest.approx(1)
    assert beta == pytest.approx(1)
    assert kge == pytest.approx(0.6)


def test_kge_non_parametric__flow_duration_and_volume_known_values():
    # Normalised curves .1 .2 .3 .4 and .0625 .125 .1875 .625 differ by .45.
    kge, cc, alpha, beta = of.kge_non_parametric(
        [1, 2, 3, 4], [1, 2, 3, 10], return_all=True
    )
    assert cc == pytest.approx(1)
    assert alpha == pytest.approx(1 - 0.5 * 0.45)
    assert beta == pytest.approx(16 / 10)
    assert kge == pytest.approx(1 - np.sqrt(0.225**2 + 0.6**2))


def test_kge_non_parametric__default_returns_only_kge():
    result = of.kge_non_parametric([1, 2, 3, 4], [1, 2, 3, 10])
    assert result == pytest.approx(1 - np.sqrt(0.225**2 + 0.6**2))


def test_kge_non_parametric__is_one_for_perfect_simulation():
    assert of.kge_non_parametric(OBS, OBS) == pytest.approx(1)


def test_kge_non_parametric__is_minus_one_for_reversed_simulation():
    assert of.kge_non_parametric(OBS, OBS[::-1]) == pytest.approx(-1)


def test_kge_non_parametric__scaling_changes_only_beta():
    kge, cc, alpha, beta = of.kge_non_parametric(
        OBS, [3 * x for x in OBS], return_all=True
    )
    assert (cc, alpha, beta) == pytest.approx((1, 1, 3))
    assert kge == pytest.approx(-1)


def test_kge_non_parametric__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.kge_non_parametric, caplog)


@pytest.mark.xfail(
    strict=True,
    reason="tied values get consecutive ranks instead of their average rank",
)
def test_kge_non_parametric__tied_values_share_their_average_rank():
    # Ranks 1 2 3 4 and 1.5 1.5 3.5 3.5: cc = 4 / sqrt(5 * 4).
    cc = of.kge_non_parametric([1, 2, 3, 4], [1, 1, 2, 2], return_all=True)[1]
    assert cc == pytest.approx(2 / np.sqrt(5))


@pytest.mark.xfail(
    strict=True,
    reason="a constant simulation is given a perfect rank correlation of 1",
)
def test_kge_non_parametric__constant_simulation_is_not_perfectly_correlated():
    with np.errstate(all="ignore"):
        cc = of.kge_non_parametric(OBS, [5, 5, 5, 5], return_all=True)[1]
    assert cc != pytest.approx(1)


# --- rsr ---------------------------------------------------------------------


def test_rsr__known_value():
    assert of.rsr(OBS, SIM) == pytest.approx(np.sqrt(6 / 5))


def test_rsr__is_zero_for_perfect_simulation():
    assert of.rsr(OBS, OBS) == 0


def test_rsr__is_one_when_simulation_is_observed_mean():
    assert of.rsr(OBS, [2.5] * 4) == pytest.approx(1)


def test_rsr__is_normalised_by_first_argument():
    assert of.rsr(SIM, OBS) == pytest.approx(np.sqrt(6 / 6))


def test_rsr__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.rsr, caplog)


# --- volume_error ------------------------------------------------------------


def test_volume_error__known_value_is_relative_to_observed_volume():
    # The docstring divides by sum(simulation), which would give 2 / 12. The
    # code divides by the observed volume, the usual reference for this error.
    assert of.volume_error(np.array(OBS), np.array(SIM)) == pytest.approx(2 / 10)


def test_volume_error__is_zero_for_perfect_simulation():
    assert of.volume_error(np.array(OBS), np.array(OBS)) == 0


def test_volume_error__is_negative_when_simulated_volume_is_too_low():
    result = of.volume_error(np.array([10.0, 10.0]), np.array([5.0, 5.0]))
    assert result == pytest.approx(-0.5)


def test_volume_error__ignores_timing():
    result = of.volume_error(np.array(OBS), np.array(OBS[::-1]))
    assert result == pytest.approx(0)


def test_volume_error__length_mismatch_gives_nan_and_warning(caplog):
    assert_length_mismatch_is_reported(of.volume_error, caplog)


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="lists are the documented input type, but the code subtracts them directly",
)
def test_volume_error__accepts_lists():
    assert of.volume_error(OBS, SIM) == pytest.approx(2 / 10)
