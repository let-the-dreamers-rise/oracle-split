"""Unit tests for the public functions in spotpy/objectivefunctions.py.

Expected values are worked out by hand from the formulas, not copied from output.
"""

import logging

import numpy as np
import pytest
from pytest import approx

import spotpy.objectivefunctions as of

# errors (obs - sim) are [-1, 0, -1, -2]; mean(OBS) = 2.5, mean(SIM) = 3.5
OBS = [1.0, 2.0, 3.0, 4.0]
SIM = [2.0, 2.0, 4.0, 6.0]
R = 7 / np.sqrt(55)


def assert_mismatch_is_nan(func, caplog):
    with caplog.at_level(logging.WARNING):
        result = func(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]))
    assert np.isnan(result)
    assert "same length" in caplog.text


# bias
def test_bias__hand_computed_value():
    assert of.bias(OBS, SIM) == approx(-1.0)


def test_bias__positive_when_simulation_underestimates():
    assert of.bias(SIM, OBS) == approx(1.0)


def test_bias__nan_skipped_in_sum_but_counted_in_n():
    assert of.bias([1.0, np.nan, 5.0], [0.0, 1.0, 3.0]) == approx(1.0)


def test_bias__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.bias, caplog)


# pbias
def test_pbias__positive_when_simulation_overestimates():
    # The code uses sim - obs; the docstring formula says obs - sim.
    assert of.pbias(OBS, SIM) == approx(40.0)


def test_pbias__perfect_fit_is_zero():
    assert of.pbias(OBS, OBS) == 0.0


def test_pbias__doubled_simulation_is_100_percent():
    assert of.pbias(OBS, [2 * v for v in OBS]) == approx(100.0)


def test_pbias__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.pbias, caplog)


# nashsutcliffe
def test_nashsutcliffe__hand_computed_value():
    assert of.nashsutcliffe(OBS, SIM) == approx(-0.2)


def test_nashsutcliffe__perfect_fit_is_one():
    assert of.nashsutcliffe(OBS, OBS) == approx(1.0)


def test_nashsutcliffe__mean_prediction_is_zero():
    assert of.nashsutcliffe(OBS, [2.5] * 4) == approx(0.0)


def test_nashsutcliffe__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.nashsutcliffe, caplog)


# lognashsutcliffe
def test_lognashsutcliffe__hand_computed_value():
    obs = [1.0, np.e, np.e**2]
    sim = [1.0, np.e, np.e]
    assert of.lognashsutcliffe(obs, sim) == approx(0.5)


def test_lognashsutcliffe__perfect_fit_is_one():
    assert of.lognashsutcliffe(OBS, OBS) == approx(1.0)


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    obs = np.array([0.0, 1.0, 3.0])
    sim = np.array([0.0, 2.0, 3.0])
    assert of.lognashsutcliffe(obs, sim, epsilon=1) == approx(
        of.lognashsutcliffe(obs + 1, sim + 1)
    )
    assert np.isfinite(of.lognashsutcliffe(obs, sim, epsilon=1))


def test_lognashsutcliffe__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.lognashsutcliffe, caplog)


# log_p
def test_log_p__hand_computed_value():
    # scale = 0.25, mean(y**2 / 2) = 12
    assert of.log_p(OBS, SIM) == approx(-12 - 0.5 * np.log(2 * np.pi))


def test_log_p__perfect_fit_is_standard_normal_peak():
    assert of.log_p(OBS, OBS) == approx(-0.5 * np.log(2 * np.pi))


def test_log_p__scale_has_floor_of_0_01():
    # mean(obs) = 0, so scale = 0.01 and y = -1
    result = of.log_p([0.0, 0.0], [0.01, 0.01])
    assert result == approx(-0.5 - 0.5 * np.log(2 * np.pi))


def test_log_p__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.log_p, caplog)


# correlationcoefficient
def test_correlationcoefficient__hand_computed_value():
    assert of.correlationcoefficient(OBS, SIM) == approx(R)


@pytest.mark.parametrize("slope, expected", [(3.0, 1.0), (-3.0, -1.0)])
def test_correlationcoefficient__linear_relation(slope, expected):
    sim = [slope * v + 7 for v in OBS]
    assert of.correlationcoefficient(OBS, sim) == approx(expected)


def test_correlationcoefficient__constant_series_is_nan():
    with np.errstate(invalid="ignore", divide="ignore"):
        assert np.isnan(of.correlationcoefficient(OBS, [1.0] * 4))


def test_correlationcoefficient__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.correlationcoefficient, caplog)


# rsquared
def test_rsquared__hand_computed_value():
    assert of.rsquared(OBS, SIM) == approx(49 / 55)


def test_rsquared__negative_correlation_gives_one():
    assert of.rsquared(OBS, OBS[::-1]) == approx(1.0)


def test_rsquared__symmetric_in_arguments():
    assert of.rsquared(OBS, SIM) == approx(of.rsquared(SIM, OBS))


def test_rsquared__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.rsquared, caplog)


# mse
def test_mse__hand_computed_value():
    assert of.mse(OBS, SIM) == approx(1.5)


def test_mse__perfect_fit_is_zero():
    assert of.mse(OBS, OBS) == 0.0


def test_mse__nan_pairs_are_ignored():
    assert of.mse([1.0, np.nan, 5.0], [0.0, 1.0, 2.0]) == approx(5.0)


def test_mse__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.mse, caplog)


# rmse
def test_rmse__hand_computed_value():
    assert of.rmse(OBS, SIM) == approx(np.sqrt(1.5))


def test_rmse__constant_offset_equals_offset():
    assert of.rmse(OBS, [v - 3 for v in OBS]) == approx(3.0)


def test_rmse__empty_input_returns_nan():
    assert np.isnan(of.rmse([], []))


def test_rmse__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.rmse, caplog)


# mae
def test_mae__hand_computed_value():
    assert of.mae(OBS, SIM) == approx(1.0)


def test_mae__opposite_errors_do_not_cancel():
    assert of.mae([0.0, 0.0], [-2.0, 2.0]) == approx(2.0)


def test_mae__empty_input_returns_nan():
    assert np.isnan(of.mae([], []))


def test_mae__nan_propagates():
    assert np.isnan(of.mae([1.0, np.nan], [1.0, 2.0]))


def test_mae__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.mae, caplog)


# rrmse
def test_rrmse__hand_computed_value():
    assert of.rrmse(OBS, SIM) == approx(np.sqrt(1.5) / 2.5)


def test_rrmse__perfect_fit_is_zero():
    assert of.rrmse(OBS, OBS) == 0.0


def test_rrmse__independent_of_units():
    scaled = of.rrmse([10 * v for v in OBS], [10 * v for v in SIM])
    assert scaled == approx(of.rrmse(OBS, SIM))


def test_rrmse__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.rrmse, caplog)


# agreementindex
def test_agreementindex__hand_computed_value():
    assert of.agreementindex(OBS, SIM) == approx(1 - 6 / 34)


def test_agreementindex__perfect_fit_is_one():
    assert of.agreementindex(OBS, OBS) == approx(1.0)


def test_agreementindex__mean_prediction_is_zero():
    assert of.agreementindex(OBS, [2.5] * 4) == approx(0.0)


def test_agreementindex__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.agreementindex, caplog)


# covariance
def test_covariance__population_covariance():
    assert of.covariance(OBS, SIM) == approx(1.75)


def test_covariance__with_itself_is_population_variance():
    assert of.covariance(OBS, OBS) == approx(1.25)


def test_covariance__reversed_series_is_negative():
    assert of.covariance(OBS, OBS[::-1]) == approx(-1.25)


def test_covariance__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.covariance, caplog)


# decomposed_mse
def test_decomposed_mse__equals_mse():
    assert of.decomposed_mse(OBS, SIM) == approx(1.5)


def test_decomposed_mse__perfect_fit_is_zero():
    assert of.decomposed_mse(OBS, OBS) == approx(0.0, abs=1e-12)


def test_decomposed_mse__pure_offset_is_offset_squared():
    assert of.decomposed_mse(OBS, [v + 2 for v in OBS]) == approx(4.0)


def test_decomposed_mse__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.decomposed_mse, caplog)


# kge
def test_kge__hand_computed_components():
    value, cc, alpha, beta = of.kge(OBS, SIM, return_all=True)
    assert (cc, alpha, beta) == approx((R, np.sqrt(11 / 5), 1.4))
    expected = 1 - np.sqrt((R - 1) ** 2 + (np.sqrt(11 / 5) - 1) ** 2 + 0.4**2)
    assert value == approx(expected)


def test_kge__default_returns_only_the_score():
    assert of.kge(OBS, SIM) == approx(of.kge(OBS, SIM, return_all=True)[0])


def test_kge__perfect_fit_is_one():
    assert of.kge(OBS, OBS) == approx(1.0)


def test_kge__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.kge, caplog)


# kge_non_parametric
def test_kge_non_parametric__hand_computed_components():
    value, cc, alpha, beta = of.kge_non_parametric(
        OBS, [2.0, 1.0, 4.0, 8.0], return_all=True
    )
    assert (cc, alpha, beta) == approx((0.8, 13 / 15, 1.5))
    assert value == approx(1 - np.sqrt(0.2**2 + (2 / 15) ** 2 + 0.5**2))


def test_kge_non_parametric__perfect_fit_is_one():
    assert of.kge_non_parametric(OBS, OBS) == approx(1.0)


def test_kge_non_parametric__monotonic_transform_keeps_rank_correlation():
    sim = [v**3 for v in OBS]
    assert of.kge_non_parametric(OBS, sim, return_all=True)[1] == approx(1.0)


@pytest.mark.xfail(
    strict=True, reason="bug: tied values get ordinal ranks, not average ranks"
)
def test_kge_non_parametric__ties_use_average_ranks():
    # ranks [1, 2, 3] against [1.5, 1.5, 3] give rho = sqrt(3) / 2
    cc = of.kge_non_parametric([1.0, 2.0, 3.0], [5.0, 5.0, 6.0], return_all=True)[1]
    assert cc == approx(np.sqrt(3) / 2)


def test_kge_non_parametric__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.kge_non_parametric, caplog)


# rsr
def test_rsr__hand_computed_value():
    assert of.rsr(OBS, SIM) == approx(np.sqrt(1.2))


def test_rsr__perfect_fit_is_zero():
    assert of.rsr(OBS, OBS) == 0.0


def test_rsr__mean_prediction_is_one():
    assert of.rsr(OBS, [2.5] * 4) == approx(1.0)


def test_rsr__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.rsr, caplog)


# volume_error
def test_volume_error__hand_computed_value():
    # The code divides by sum(obs); the docstring formula says sum(sim).
    assert of.volume_error(np.array(OBS), np.array(SIM)) == approx(0.4)


def test_volume_error__negative_when_simulation_underestimates():
    obs = np.array(OBS)
    assert of.volume_error(obs, obs / 2) == approx(-0.5)


def test_volume_error__opposite_errors_cancel():
    assert of.volume_error(np.array([2.0, 2.0]), np.array([1.0, 3.0])) == 0.0


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="bug: lists are documented input but are subtracted without conversion",
)
def test_volume_error__accepts_lists():
    assert of.volume_error(OBS, SIM) == approx(0.4)


def test_volume_error__length_mismatch_returns_nan(caplog):
    assert_mismatch_is_nan(of.volume_error, caplog)
