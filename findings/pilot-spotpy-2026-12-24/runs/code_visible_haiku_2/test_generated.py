"""Unit tests for the public functions in spotpy/objectivefunctions.py.

Expected values are derived by hand from the formulas on small fixed arrays:

    E       = [1, 2, 3, 4]        (evaluation / observed)
    S_SHIFT = [2, 3, 4, 5]        (E + 1)
    S_DOUBLE = [2, 4, 6, 8]       (2 * E)
    S_ALT   = [1, 3, 2, 4]        (same mean as E, correlation 0.8)

Useful intermediate values: sum(E) = 10, mean(E) = 2.5, sum((E - mean)^2) = 5,
population variance(E) = 1.25, population std(E) = sqrt(1.25).
"""

import math

import numpy as np
import pytest

import spotpy.objectivefunctions as of

E = [1.0, 2.0, 3.0, 4.0]
S_SHIFT = [2.0, 3.0, 4.0, 5.0]
S_DOUBLE = [2.0, 4.0, 6.0, 8.0]
S_ALT = [1.0, 3.0, 2.0, 4.0]
S_SHORT = [1.0, 2.0, 3.0]

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def _assert_nan(value):
    assert value is not None
    assert np.isnan(value)


# ---------------------------------------------------------------- bias
def test_bias__perfect_simulation_is_zero():
    assert of.bias(E, E) == pytest.approx(0.0)


def test_bias__constant_offset_gives_negative_offset():
    # sum(E - S_SHIFT) / 4 = -4 / 4
    assert of.bias(E, S_SHIFT) == pytest.approx(-1.0)


def test_bias__overestimation_gives_positive_value():
    assert of.bias(S_SHIFT, E) == pytest.approx(1.0)


def test_bias__returns_python_float():
    assert isinstance(of.bias(E, S_SHIFT), float)


def test_bias__length_mismatch_returns_nan():
    _assert_nan(of.bias(E, S_SHORT))


# ---------------------------------------------------------------- pbias
def test_pbias__perfect_simulation_is_zero():
    assert of.pbias(E, E) == pytest.approx(0.0)


def test_pbias__shift_is_percentage_of_observed_total():
    # 100 * sum(S_SHIFT - E) / sum(E) = 100 * 4 / 10
    assert of.pbias(E, S_SHIFT) == pytest.approx(40.0)


def test_pbias__double_simulation_is_100_percent():
    assert of.pbias(E, S_DOUBLE) == pytest.approx(100.0)


def test_pbias__length_mismatch_returns_nan():
    _assert_nan(of.pbias(E, S_SHORT))


# ---------------------------------------------------------------- nashsutcliffe
def test_nashsutcliffe__perfect_simulation_is_one():
    assert of.nashsutcliffe(E, E) == pytest.approx(1.0)


def test_nashsutcliffe__shift_matches_hand_value():
    # numerator = 4, denominator = sum((E - 2.5)^2) = 5 -> 1 - 4/5
    assert of.nashsutcliffe(E, S_SHIFT) == pytest.approx(0.2)


def test_nashsutcliffe__double_simulation_is_negative():
    # numerator = sum(E^2) = 30, denominator = 5 -> 1 - 6
    assert of.nashsutcliffe(E, S_DOUBLE) == pytest.approx(-5.0)


def test_nashsutcliffe__equal_to_mean_predictor_is_zero():
    mean_pred = [2.5] * 4
    assert of.nashsutcliffe(E, mean_pred) == pytest.approx(0.0)


def test_nashsutcliffe__length_mismatch_returns_nan():
    _assert_nan(of.nashsutcliffe(E, S_SHORT))


# ---------------------------------------------------------------- lognashsutcliffe
def test_lognashsutcliffe__perfect_simulation_is_one():
    assert of.lognashsutcliffe(E, E) == pytest.approx(1.0)


def test_lognashsutcliffe__double_simulation_matches_log_formula():
    # log(2E) - log(E) = log(2) for every point
    e = np.array(E)
    num = 4 * math.log(2) ** 2
    den = np.sum((np.log(e) - np.mean(np.log(e))) ** 2)
    assert of.lognashsutcliffe(E, S_DOUBLE) == pytest.approx(1 - num / den)


def test_lognashsutcliffe__epsilon_makes_zero_values_finite():
    data = [0.0, 1.0, 2.0]
    assert np.isfinite(of.lognashsutcliffe(data, data, epsilon=0.1))
    assert of.lognashsutcliffe(data, data, epsilon=0.1) == pytest.approx(1.0)


def test_lognashsutcliffe__length_mismatch_returns_nan():
    _assert_nan(of.lognashsutcliffe(E, S_SHORT))


# ---------------------------------------------------------------- log_p
def test_log_p__perfect_simulation_is_log_normalisation_constant():
    # y = 0 everywhere, so the value is -log(sqrt(2*pi))
    assert of.log_p(E, E) == pytest.approx(-LOG_SQRT_2PI)


def test_log_p__scale_is_mean_over_ten():
    # mean(E) / 10 = 0.25, so a shift of 1 gives y = -4 at every point:
    # mean(-y^2 / 2) - log(sqrt(2 pi)) = -8 - log(sqrt(2 pi))
    assert of.log_p(E, S_SHIFT) == pytest.approx(-8.0 - LOG_SQRT_2PI)


def test_log_p__scale_has_floor_of_0_01():
    small = [0.001, 0.002, 0.003, 0.004]
    shifted = [v + 0.01 for v in small]
    # mean/10 is tiny, so scale is clamped to 0.01 and y = -1 everywhere
    assert of.log_p(small, shifted) == pytest.approx(-0.5 - LOG_SQRT_2PI)


def test_log_p__length_mismatch_returns_nan():
    _assert_nan(of.log_p(E, S_SHORT))


# ---------------------------------------------------------------- correlationcoefficient
def test_correlationcoefficient__perfect_is_one():
    assert of.correlationcoefficient(E, E) == pytest.approx(1.0)


def test_correlationcoefficient__negated_is_minus_one():
    neg = [-v for v in E]
    assert of.correlationcoefficient(E, neg) == pytest.approx(-1.0)


def test_correlationcoefficient__invariant_to_affine_transform():
    affine = [2 * v + 5 for v in E]
    assert of.correlationcoefficient(E, affine) == pytest.approx(1.0)


def test_correlationcoefficient__alt_arrangement_matches_hand_value():
    # cross-products sum to 4, each sum of squares is 5 -> r = 4 / 5
    assert of.correlationcoefficient(E, S_ALT) == pytest.approx(0.8)


def test_correlationcoefficient__length_mismatch_returns_nan():
    _assert_nan(of.correlationcoefficient(E, S_SHORT))


# ---------------------------------------------------------------- rsquared
def test_rsquared__perfect_is_one():
    assert of.rsquared(E, E) == pytest.approx(1.0)


def test_rsquared__is_square_of_correlation():
    assert of.rsquared(E, S_ALT) == pytest.approx(0.64)


def test_rsquared__negative_correlation_still_gives_one():
    neg = [-v for v in E]
    assert of.rsquared(E, neg) == pytest.approx(1.0)


def test_rsquared__length_mismatch_returns_nan():
    _assert_nan(of.rsquared(E, S_SHORT))


# ---------------------------------------------------------------- mse
def test_mse__perfect_is_zero():
    assert of.mse(E, E) == pytest.approx(0.0)


def test_mse__shift_is_one():
    assert of.mse(E, S_SHIFT) == pytest.approx(1.0)


def test_mse__double_simulation_is_mean_of_squares():
    # mean(E^2) = 30 / 4
    assert of.mse(E, S_DOUBLE) == pytest.approx(7.5)


def test_mse__length_mismatch_returns_nan():
    _assert_nan(of.mse(E, S_SHORT))


# ---------------------------------------------------------------- rmse
def test_rmse__perfect_is_zero():
    assert of.rmse(E, E) == pytest.approx(0.0)


def test_rmse__shift_is_one():
    assert of.rmse(E, S_SHIFT) == pytest.approx(1.0)


def test_rmse__double_simulation_is_sqrt_of_mse():
    assert of.rmse(E, S_DOUBLE) == pytest.approx(math.sqrt(7.5))


def test_rmse__empty_input_returns_nan():
    _assert_nan(of.rmse([], []))


def test_rmse__length_mismatch_returns_nan():
    _assert_nan(of.rmse(E, S_SHORT))


# ---------------------------------------------------------------- mae
def test_mae__perfect_is_zero():
    assert of.mae(E, E) == pytest.approx(0.0)


def test_mae__shift_is_one():
    assert of.mae(E, S_SHIFT) == pytest.approx(1.0)


def test_mae__mixed_signs_uses_absolute_values():
    # |1-0| + |2-4| + |3-3| + |4-8| = 7 over 4 points
    assert of.mae(E, [0.0, 4.0, 3.0, 8.0]) == pytest.approx(1.75)


def test_mae__empty_input_returns_nan():
    _assert_nan(of.mae([], []))


def test_mae__length_mismatch_returns_nan():
    _assert_nan(of.mae(E, S_SHORT))


# ---------------------------------------------------------------- rrmse
def test_rrmse__perfect_is_zero():
    assert of.rrmse(E, E) == pytest.approx(0.0)


def test_rrmse__shift_is_rmse_over_observed_mean():
    # rmse = 1, mean(E) = 2.5
    assert of.rrmse(E, S_SHIFT) == pytest.approx(0.4)


def test_rrmse__double_simulation_matches_formula():
    assert of.rrmse(E, S_DOUBLE) == pytest.approx(math.sqrt(7.5) / 2.5)


def test_rrmse__length_mismatch_returns_nan():
    _assert_nan(of.rrmse(E, S_SHORT))


# ---------------------------------------------------------------- agreementindex
def test_agreementindex__perfect_is_one():
    assert of.agreementindex(E, E) == pytest.approx(1.0)


def test_agreementindex__shift_matches_hand_value():
    # numerator = 4; denominator = sum((|S - 2.5| + |E - 2.5|)^2) = 25
    assert of.agreementindex(E, S_SHIFT) == pytest.approx(0.84)


def test_agreementindex__double_simulation_matches_hand_value():
    # numerator = 30; denominator = 73 -> 1 - 30/73 = 43/73
    assert of.agreementindex(E, S_DOUBLE) == pytest.approx(43 / 73)


def test_agreementindex__length_mismatch_returns_nan():
    _assert_nan(of.agreementindex(E, S_SHORT))


# ---------------------------------------------------------------- covariance
def test_covariance__identical_series_is_population_variance():
    assert of.covariance(E, E) == pytest.approx(1.25)


def test_covariance__double_simulation_is_twice_variance():
    assert of.covariance(E, S_DOUBLE) == pytest.approx(2.5)


def test_covariance__shift_does_not_change_value():
    assert of.covariance(E, S_SHIFT) == pytest.approx(1.25)


def test_covariance__constant_simulation_is_zero():
    assert of.covariance(E, [7.0] * 4) == pytest.approx(0.0)


def test_covariance__length_mismatch_returns_nan():
    _assert_nan(of.covariance(E, S_SHORT))


# ---------------------------------------------------------------- decomposed_mse
def test_decomposed_mse__perfect_is_zero():
    assert of.decomposed_mse(E, E) == pytest.approx(0.0)


def test_decomposed_mse__shift_is_bias_squared():
    # bias^2 = 1, equal std -> SDSD = 0, perfect correlation -> LCS = 0
    assert of.decomposed_mse(E, S_SHIFT) == pytest.approx(1.0)


def test_decomposed_mse__equals_mse_identity_on_double_simulation():
    # bias^2 = 6.25, SDSD = 1.25, LCS = 0 -> 7.5 = mse
    assert of.decomposed_mse(E, S_DOUBLE) == pytest.approx(7.5)


def test_decomposed_mse__equals_mse_on_irregular_data():
    obs = [3.1, 0.4, 7.9, 2.2, 5.5, 1.0]
    sim = [2.7, 1.9, 6.0, 2.5, 4.1, 0.2]
    assert of.decomposed_mse(obs, sim) == pytest.approx(of.mse(obs, sim))


def test_decomposed_mse__length_mismatch_returns_nan():
    _assert_nan(of.decomposed_mse(E, S_SHORT))


# ---------------------------------------------------------------- kge
def test_kge__perfect_is_one():
    assert of.kge(E, E) == pytest.approx(1.0)


def test_kge__shift_matches_hand_value():
    # cc = 1, alpha = 1, beta = 14 / 10 -> 1 - sqrt(0.4^2) = 0.6
    assert of.kge(E, S_SHIFT) == pytest.approx(0.6)


def test_kge__return_all_gives_components():
    value, cc, alpha, beta = of.kge(E, S_SHIFT, return_all=True)
    assert value == pytest.approx(0.6)
    assert cc == pytest.approx(1.0)
    assert alpha == pytest.approx(1.0)
    assert beta == pytest.approx(1.4)


def test_kge__double_simulation_matches_hand_value():
    # cc = 1, alpha = 2, beta = 2 -> 1 - sqrt(1 + 1)
    assert of.kge(E, S_DOUBLE) == pytest.approx(1 - math.sqrt(2))


def test_kge__length_mismatch_returns_nan():
    _assert_nan(of.kge(E, S_SHORT))


# ---------------------------------------------------------------- kge_non_parametric
def test_kge_non_parametric__perfect_is_one():
    assert of.kge_non_parametric(E, E) == pytest.approx(1.0)


def test_kge_non_parametric__shift_matches_hand_value():
    # spearman = 1; FDC term alpha = 1 - 0.5 * 16/140 = 33/35; beta = 1.4
    expected = 1 - np.sqrt((2 / 35) ** 2 + 0.4**2)
    assert of.kge_non_parametric(E, S_SHIFT) == pytest.approx(expected)


def test_kge_non_parametric__return_all_gives_components():
    value, cc, alpha, beta = of.kge_non_parametric(E, S_SHIFT, return_all=True)
    assert cc == pytest.approx(1.0)
    assert alpha == pytest.approx(33 / 35)
    assert beta == pytest.approx(1.4)
    assert value == pytest.approx(1 - np.sqrt((2 / 35) ** 2 + 0.4**2))


def test_kge_non_parametric__monotone_relation_gives_spearman_one():
    # strictly monotone but non-linear relation: spearman is 1
    squares = [v**2 for v in E]
    _, cc, _, _ = of.kge_non_parametric(E, squares, return_all=True)
    assert cc == pytest.approx(1.0)


def test_kge_non_parametric__length_mismatch_returns_nan():
    _assert_nan(of.kge_non_parametric(E, S_SHORT))


# ---------------------------------------------------------------- rsr
def test_rsr__perfect_is_zero():
    assert of.rsr(E, E) == pytest.approx(0.0)


def test_rsr__shift_is_rmse_over_std():
    # rmse = 1, std(E) = sqrt(1.25)
    assert of.rsr(E, S_SHIFT) == pytest.approx(1 / math.sqrt(1.25))


def test_rsr__double_simulation_is_sqrt_six():
    # sqrt(7.5) / sqrt(1.25) = sqrt(6)
    assert of.rsr(E, S_DOUBLE) == pytest.approx(math.sqrt(6))


def test_rsr__length_mismatch_returns_nan():
    _assert_nan(of.rsr(E, S_SHORT))


# ---------------------------------------------------------------- volume_error
def test_volume_error__perfect_is_zero():
    assert of.volume_error(E, E) == pytest.approx(0.0)


def test_volume_error__overestimation_is_positive_fraction():
    # sum(S_SHIFT - E) / sum(E) = 4 / 10
    assert of.volume_error(E, S_SHIFT) == pytest.approx(0.4)


def test_volume_error__underestimation_is_negative():
    half = [v / 2 for v in E]
    assert of.volume_error(E, half) == pytest.approx(-0.5)


def test_volume_error__double_simulation_is_one():
    assert of.volume_error(E, S_DOUBLE) == pytest.approx(1.0)


def test_volume_error__returns_python_float():
    assert isinstance(of.volume_error(E, S_SHIFT), float)


def test_volume_error__length_mismatch_returns_nan():
    _assert_nan(of.volume_error(E, S_SHORT))


def test_volume_error__numpy_array_input_matches_formula():
    # Works when inputs are arrays; plain lists currently raise TypeError.
    obs, sim = np.array(E), np.array(S_SHIFT)
    assert of.volume_error(obs, sim) == pytest.approx(0.4)
