"""Unit tests for spotpy.objectivefunctions.

Expected values are worked out by hand from EVAL and SIM. Tests marked xfail
(strict) show places where the current code appears to be wrong.
"""

import numpy as np
import pytest

import spotpy.objectivefunctions as of

EVAL = [1.0, 2.0, 3.0, 4.0]
SIM = [2.0, 2.0, 4.0, 6.0]
# e - s = [-1, 0, -1, -2]; mean(e) = 2.5; mean(s) = 3.5
# sum (e-mean_e)^2 = 5; sum (s-mean_s)^2 = 11; sum of cross products = 7
R = 7 / np.sqrt(55)
SHORT = [1.0, 2.0, 3.0]


def approx(value):
    return pytest.approx(value, rel=1e-12, abs=1e-12)


def arrays():
    return np.array(EVAL), np.array(SIM)


# bias
def test_bias__known_value_is_obs_minus_sim():
    assert of.bias(EVAL, SIM) == approx(-1.0)


def test_bias__perfect_fit_is_zero():
    assert of.bias(EVAL, EVAL) == 0.0


def test_bias__nan_is_skipped_in_sum_but_counted_in_length():
    assert of.bias([1.0, np.nan, 3.0], [0.0, 0.0, 0.0]) == approx(4 / 3)


def test_bias__length_mismatch_returns_nan_and_warns(caplog):
    assert np.isnan(of.bias(EVAL, SHORT))
    assert "same length" in caplog.text


# pbias
def test_pbias__known_value_is_positive_for_overestimate():
    assert of.pbias(EVAL, SIM) == approx(40.0)


def test_pbias__underestimate_is_negative():
    assert of.pbias([2.0, 2.0], [1.0, 1.0]) == approx(-50.0)


def test_pbias__perfect_fit_is_zero():
    assert of.pbias(EVAL, EVAL) == 0.0


def test_pbias__length_mismatch_returns_nan():
    assert np.isnan(of.pbias(EVAL, SHORT))


# nashsutcliffe
def test_nashsutcliffe__known_value():
    assert of.nashsutcliffe(EVAL, SIM) == approx(-0.2)


def test_nashsutcliffe__perfect_fit_is_one():
    assert of.nashsutcliffe(EVAL, EVAL) == 1.0


def test_nashsutcliffe__mean_prediction_is_zero():
    assert of.nashsutcliffe(EVAL, [2.5] * 4) == approx(0.0)


def test_nashsutcliffe__nan_pairs_are_ignored_in_numerator():
    # mean of [1, 3] is 2, denominator 2, numerator 1
    assert of.nashsutcliffe([1.0, np.nan, 3.0], [2.0, 9.0, 3.0]) == approx(0.5)


def test_nashsutcliffe__length_mismatch_returns_nan():
    assert np.isnan(of.nashsutcliffe(EVAL, SHORT))


# lognashsutcliffe
def test_lognashsutcliffe__perfect_fit_is_one():
    assert of.lognashsutcliffe(EVAL, EVAL) == 1.0


def test_lognashsutcliffe__known_value():
    # logs: e = [0, 1, 2], s = [1, 1, 2]
    e = list(np.exp([0.0, 1.0, 2.0]))
    s = list(np.exp([1.0, 1.0, 2.0]))
    assert of.lognashsutcliffe(e, s) == approx(0.5)


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    shifted = of.lognashsutcliffe([0.0, 1.0, 3.0], [1.0, 1.0, 3.0], epsilon=1)
    assert shifted == approx(of.lognashsutcliffe([1.0, 2.0, 4.0], [2.0, 2.0, 4.0]))
    assert np.isfinite(shifted)


def test_lognashsutcliffe__length_mismatch_returns_nan():
    assert np.isnan(of.lognashsutcliffe(EVAL, SHORT))


# log_p
def test_log_p__known_value():
    # scale = 0.25; z = [-4, 0, -4, -8]; mean(z^2 / 2) = 12
    assert of.log_p(EVAL, SIM) == approx(-12 - 0.5 * np.log(2 * np.pi))


def test_log_p__perfect_fit_is_standard_normal_peak():
    assert of.log_p(EVAL, EVAL) == approx(-0.5 * np.log(2 * np.pi))


def test_log_p__scale_has_floor_of_one_hundredth():
    result = of.log_p([0.0, 0.0], [0.01, 0.01])
    assert result == approx(-0.5 - 0.5 * np.log(2 * np.pi))


def test_log_p__length_mismatch_returns_nan():
    assert np.isnan(of.log_p(EVAL, SHORT))


# correlationcoefficient
def test_correlationcoefficient__known_value():
    assert of.correlationcoefficient(EVAL, SIM) == approx(R)


def test_correlationcoefficient__positive_linear_relation_is_one():
    assert of.correlationcoefficient(EVAL, [3 * x + 7 for x in EVAL]) == approx(1.0)


def test_correlationcoefficient__inverse_relation_is_minus_one():
    assert of.correlationcoefficient(EVAL, EVAL[::-1]) == approx(-1.0)


def test_correlationcoefficient__length_mismatch_returns_nan():
    assert np.isnan(of.correlationcoefficient(EVAL, SHORT))


# rsquared
def test_rsquared__known_value():
    assert of.rsquared(EVAL, SIM) == approx(49 / 55)


def test_rsquared__inverse_relation_is_one():
    assert of.rsquared(EVAL, EVAL[::-1]) == approx(1.0)


def test_rsquared__length_mismatch_returns_nan():
    assert np.isnan(of.rsquared(EVAL, SHORT))


# mse
def test_mse__known_value():
    assert of.mse(EVAL, SIM) == approx(1.5)


def test_mse__is_symmetric():
    assert of.mse(EVAL, SIM) == of.mse(SIM, EVAL)


def test_mse__nan_pairs_are_ignored():
    assert of.mse([1.0, np.nan, 3.0], [2.0, 5.0, 5.0]) == approx(2.5)


def test_mse__length_mismatch_returns_nan():
    assert np.isnan(of.mse(EVAL, SHORT))


# rmse
def test_rmse__known_value():
    assert of.rmse(EVAL, SIM) == approx(np.sqrt(1.5))


def test_rmse__perfect_fit_is_zero():
    assert of.rmse(EVAL, EVAL) == 0.0


def test_rmse__empty_input_returns_nan():
    assert np.isnan(of.rmse([], []))


def test_rmse__length_mismatch_returns_nan():
    assert np.isnan(of.rmse(EVAL, SHORT))


# mae
def test_mae__known_value():
    assert of.mae(EVAL, SIM) == approx(1.0)


def test_mae__opposite_errors_do_not_cancel():
    assert of.mae([0.0, 0.0], [-2.0, 2.0]) == approx(2.0)


def test_mae__empty_input_returns_nan():
    assert np.isnan(of.mae([], []))


def test_mae__length_mismatch_returns_nan():
    assert np.isnan(of.mae(EVAL, SHORT))


# rrmse
def test_rrmse__known_value_is_relative_to_evaluation_mean():
    assert of.rrmse(EVAL, SIM) == approx(np.sqrt(1.5) / 2.5)


def test_rrmse__is_scale_invariant():
    e, s = arrays()
    assert of.rrmse(10 * e, 10 * s) == approx(of.rrmse(e, s))


def test_rrmse__length_mismatch_returns_nan():
    assert np.isnan(of.rrmse(EVAL, SHORT))


# agreementindex
def test_agreementindex__known_value():
    assert of.agreementindex(EVAL, SIM) == approx(1 - 6 / 34)


def test_agreementindex__perfect_fit_is_one():
    assert of.agreementindex(EVAL, EVAL) == 1.0


def test_agreementindex__mean_prediction_is_zero():
    assert of.agreementindex(EVAL, [2.5] * 4) == approx(0.0)


def test_agreementindex__length_mismatch_returns_nan():
    assert np.isnan(of.agreementindex(EVAL, SHORT))


# covariance
def test_covariance__known_value_is_population_covariance():
    assert of.covariance(EVAL, SIM) == approx(1.75)


def test_covariance__with_itself_is_population_variance():
    assert of.covariance(EVAL, EVAL) == approx(1.25)


def test_covariance__constant_series_is_zero():
    assert of.covariance(EVAL, [5.0] * 4) == 0.0


def test_covariance__length_mismatch_returns_nan():
    assert np.isnan(of.covariance(EVAL, SHORT))


# decomposed_mse
def test_decomposed_mse__equals_mse():
    assert of.decomposed_mse(EVAL, SIM) == approx(1.5)


def test_decomposed_mse__constant_offset_is_offset_squared():
    assert of.decomposed_mse(EVAL, [x + 3 for x in EVAL]) == approx(9.0)


def test_decomposed_mse__perfect_fit_is_zero():
    assert of.decomposed_mse(EVAL, EVAL) == approx(0.0)


def test_decomposed_mse__length_mismatch_returns_nan():
    assert np.isnan(of.decomposed_mse(EVAL, SHORT))


# kge
def test_kge__known_value_and_components():
    value, cc, alpha, beta = of.kge(EVAL, SIM, return_all=True)
    assert cc == approx(R)
    assert alpha == approx(np.sqrt(11 / 5))
    assert beta == approx(1.4)
    expected = 1 - np.sqrt((R - 1) ** 2 + (np.sqrt(2.2) - 1) ** 2 + 0.4**2)
    assert value == approx(expected)


def test_kge__default_returns_only_the_score():
    assert of.kge(EVAL, SIM) == of.kge(EVAL, SIM, return_all=True)[0]


def test_kge__perfect_fit_is_one():
    assert of.kge(EVAL, EVAL) == approx(1.0)


def test_kge__length_mismatch_returns_nan():
    assert np.isnan(of.kge(EVAL, SHORT))


# kge_non_parametric
def test_kge_non_parametric__perfect_fit_is_one():
    assert of.kge_non_parametric(EVAL, EVAL) == approx(1.0)


def test_kge_non_parametric__swapped_ranks_lower_only_correlation():
    result = of.kge_non_parametric(EVAL, [1.0, 2.0, 4.0, 3.0], return_all=True)
    assert result == approx((0.8, 0.8, 1.0, 1.0))


def test_kge_non_parametric__scaled_simulation_changes_only_beta():
    e = np.array(EVAL)
    result = of.kge_non_parametric(e, 2 * e, return_all=True)
    assert result == approx((0.0, 1.0, 1.0, 2.0))


def test_kge_non_parametric__length_mismatch_returns_nan():
    assert np.isnan(of.kge_non_parametric(EVAL, SHORT))


@pytest.mark.xfail(strict=True, reason="tied values get ordinal, not average, ranks")
def test_kge_non_parametric__ties_get_average_ranks():
    # average ranks: x = [1.5, 1.5, 3, 4], y = [1, 2, 3, 4]
    cc = of.kge_non_parametric([1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0], True)[1]
    assert cc == approx(np.sqrt(0.9))


# rsr
def test_rsr__known_value():
    assert of.rsr(EVAL, SIM) == approx(np.sqrt(1.2))


def test_rsr__perfect_fit_is_zero():
    assert of.rsr(EVAL, EVAL) == 0.0


def test_rsr__mean_prediction_is_one():
    assert of.rsr(EVAL, [2.5] * 4) == approx(1.0)


def test_rsr__length_mismatch_returns_nan():
    assert np.isnan(of.rsr(EVAL, SHORT))


# volume_error
def test_volume_error__known_value_for_arrays():
    assert of.volume_error(*arrays()) == approx(0.4)


def test_volume_error__underestimate_is_negative():
    assert of.volume_error(np.array([2.0, 2.0]), np.array([1.0, 1.0])) == approx(-0.5)


def test_volume_error__perfect_fit_is_zero():
    e = np.array(EVAL)
    assert of.volume_error(e, e) == 0.0


def test_volume_error__length_mismatch_returns_nan():
    assert np.isnan(of.volume_error(EVAL, SHORT))


@pytest.mark.xfail(strict=True, raises=TypeError, reason="lists are not converted to arrays")
def test_volume_error__accepts_lists_as_documented():
    assert of.volume_error(EVAL, SIM) == approx(0.4)
