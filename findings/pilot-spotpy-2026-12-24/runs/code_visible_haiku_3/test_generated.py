"""Unit tests for spotpy.objectivefunctions (every public function except calculate_all_functions)."""

import math

import numpy as np
import pytest

import spotpy.objectivefunctions as of

# Shared fixtures. OBS and SIM = OBS + 1 give hand-checkable values:
#   sum(OBS)=10, mean(OBS)=2.5, sum(SIM)=14, var(OBS)=1.25, std(OBS)=sqrt(1.25)
OBS = [1.0, 2.0, 3.0, 4.0]
SIM = [2.0, 3.0, 4.0, 5.0]
SIM_REVERSED = [4.0, 3.0, 2.0, 1.0]
MISMATCH_SIM = [1.0, 2.0, 3.0]


def _is_nan(value):
    return value is not None and np.isnan(value)


# ---------------------------------------------------------------- bias
def test_bias__shifted_simulation_gives_negative_one():
    assert of.bias(OBS, SIM) == pytest.approx(-1.0)


def test_bias__sign_follows_obs_minus_sim():
    assert of.bias(SIM, OBS) == pytest.approx(1.0)


def test_bias__perfect_fit_is_zero():
    assert of.bias(OBS, OBS) == pytest.approx(0.0)


def test_bias__returns_python_float():
    assert isinstance(of.bias(OBS, SIM), float)


def test_bias__length_mismatch_returns_nan():
    assert _is_nan(of.bias(OBS, MISMATCH_SIM))


def test_bias__nan_in_data_is_ignored():
    assert of.bias([1.0, np.nan, 3.0], [2.0, 2.0, 2.0]) == pytest.approx(0.0)


# ---------------------------------------------------------------- pbias
def test_pbias__shifted_simulation_is_40_percent():
    # 100 * sum(sim - obs) / sum(obs) = 100 * 4 / 10
    assert of.pbias(OBS, SIM) == pytest.approx(40.0)


def test_pbias__perfect_fit_is_zero():
    assert of.pbias(OBS, OBS) == pytest.approx(0.0)


def test_pbias__underestimation_is_negative():
    assert of.pbias(OBS, [0.0, 1.0, 2.0, 3.0]) == pytest.approx(-40.0)


def test_pbias__length_mismatch_returns_nan():
    assert _is_nan(of.pbias(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- nashsutcliffe
def test_nashsutcliffe__shifted_simulation_value():
    # numerator = 4 * 1, denominator = sum((obs - mean)^2) = 5 -> 1 - 4/5
    assert of.nashsutcliffe(OBS, SIM) == pytest.approx(0.2)


def test_nashsutcliffe__perfect_fit_is_one():
    assert of.nashsutcliffe(OBS, OBS) == pytest.approx(1.0)


def test_nashsutcliffe__mean_predictor_is_zero():
    mean_sim = [np.mean(OBS)] * len(OBS)
    assert of.nashsutcliffe(OBS, mean_sim) == pytest.approx(0.0)


def test_nashsutcliffe__length_mismatch_returns_nan():
    assert _is_nan(of.nashsutcliffe(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- lognashsutcliffe
def test_lognashsutcliffe__matches_manual_formula():
    log_s = [math.log(v) for v in SIM]
    log_e = [math.log(v) for v in OBS]
    mean_log_e = sum(log_e) / len(log_e)
    num = sum((a - b) ** 2 for a, b in zip(log_s, log_e))
    den = sum((b - mean_log_e) ** 2 for b in log_e)
    expected = 1 - num / den
    assert of.lognashsutcliffe(OBS, SIM) == pytest.approx(expected)


def test_lognashsutcliffe__perfect_fit_is_one():
    assert of.lognashsutcliffe(OBS, OBS) == pytest.approx(1.0)


def test_lognashsutcliffe__epsilon_shifts_both_series():
    shifted = of.lognashsutcliffe(OBS, SIM, epsilon=1)
    direct = of.lognashsutcliffe([v + 1 for v in OBS], [v + 1 for v in SIM])
    assert shifted == pytest.approx(direct)


def test_lognashsutcliffe__length_mismatch_returns_nan():
    assert _is_nan(of.lognashsutcliffe(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- log_p
def test_log_p__perfect_fit_equals_normalising_constant():
    # y = 0 everywhere, so the value is -log(sqrt(2*pi))
    assert of.log_p(OBS, OBS) == pytest.approx(-math.log(math.sqrt(2 * math.pi)))


def test_log_p__shifted_simulation_matches_manual_value():
    # scale = mean(obs)/10 = 0.25, y = -1/0.25 = -4 for every point
    expected = -(4.0**2) / 2 - math.log(math.sqrt(2 * math.pi))
    assert of.log_p(OBS, SIM) == pytest.approx(expected)


def test_log_p__scale_floor_applies_for_tiny_observations():
    # mean/10 = 0.001 is below the 0.01 floor, so y = 0 for identical zeros
    assert of.log_p([0.0, 0.0], [0.0, 0.0]) == pytest.approx(-math.log(math.sqrt(2 * math.pi)))


def test_log_p__length_mismatch_returns_nan():
    assert _is_nan(of.log_p(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- correlationcoefficient
def test_correlationcoefficient__linear_relation_is_one():
    assert of.correlationcoefficient(OBS, SIM) == pytest.approx(1.0)


def test_correlationcoefficient__reversed_order_is_minus_one():
    assert of.correlationcoefficient(OBS, SIM_REVERSED) == pytest.approx(-1.0)


def test_correlationcoefficient__scale_invariant():
    scaled = [10 * v + 3 for v in SIM_REVERSED]
    assert of.correlationcoefficient(OBS, scaled) == pytest.approx(-1.0)


def test_correlationcoefficient__length_mismatch_returns_nan():
    assert _is_nan(of.correlationcoefficient(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- rsquared
def test_rsquared__linear_relation_is_one():
    assert of.rsquared(OBS, SIM) == pytest.approx(1.0)


def test_rsquared__is_square_of_correlation():
    r = of.correlationcoefficient(OBS, [1.0, 5.0, 2.0, 3.0])
    assert of.rsquared(OBS, [1.0, 5.0, 2.0, 3.0]) == pytest.approx(r**2)


def test_rsquared__negative_correlation_still_gives_one():
    # The squared correlation discards the sign.
    assert of.rsquared(OBS, SIM_REVERSED) == pytest.approx(1.0)


def test_rsquared__length_mismatch_returns_nan():
    assert _is_nan(of.rsquared(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- mse
def test_mse__shifted_simulation_is_one():
    assert of.mse(OBS, SIM) == pytest.approx(1.0)


def test_mse__perfect_fit_is_zero():
    assert of.mse(OBS, OBS) == pytest.approx(0.0)


def test_mse__scales_quadratically():
    doubled_error = [v + 2 for v in OBS]
    assert of.mse(OBS, doubled_error) == pytest.approx(4.0)


def test_mse__accepts_numpy_arrays():
    assert of.mse(np.array(OBS), np.array(SIM)) == pytest.approx(1.0)


def test_mse__length_mismatch_returns_nan():
    assert _is_nan(of.mse(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- rmse
def test_rmse__shifted_simulation_is_one():
    assert of.rmse(OBS, SIM) == pytest.approx(1.0)


def test_rmse__equals_sqrt_of_mse():
    sim = [1.5, 2.0, 2.0, 6.0]
    assert of.rmse(OBS, sim) == pytest.approx(math.sqrt(of.mse(OBS, sim)))


def test_rmse__empty_input_returns_nan():
    assert _is_nan(of.rmse([], []))


def test_rmse__length_mismatch_returns_nan():
    assert _is_nan(of.rmse(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- mae
def test_mae__shifted_simulation_is_one():
    assert of.mae(OBS, SIM) == pytest.approx(1.0)


def test_mae__mixed_sign_errors_use_absolute_value():
    # errors: +1, -1, +1, -1 -> mean absolute error 1
    assert of.mae([0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 1.0, -1.0]) == pytest.approx(1.0)


def test_mae__perfect_fit_is_zero():
    assert of.mae(OBS, OBS) == pytest.approx(0.0)


def test_mae__empty_input_returns_nan():
    assert _is_nan(of.mae([], []))


def test_mae__length_mismatch_returns_nan():
    assert _is_nan(of.mae(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- rrmse
def test_rrmse__shifted_simulation_value():
    # rmse = 1, mean(obs) = 2.5
    assert of.rrmse(OBS, SIM) == pytest.approx(0.4)


def test_rrmse__perfect_fit_is_zero():
    assert of.rrmse(OBS, OBS) == pytest.approx(0.0)


def test_rrmse__length_mismatch_returns_nan():
    assert _is_nan(of.rrmse(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- agreementindex
def test_agreementindex__shifted_simulation_value():
    # numerator 4, denominator sum((|s - mean| + |o - mean|)^2) = 25 -> 1 - 4/25
    assert of.agreementindex(OBS, SIM) == pytest.approx(0.84)


def test_agreementindex__perfect_fit_is_one():
    assert of.agreementindex(OBS, OBS) == pytest.approx(1.0)


def test_agreementindex__within_zero_and_one_for_shifted_series():
    value = of.agreementindex(OBS, [1.5, 2.5, 2.0, 7.0])
    assert 0.0 <= value <= 1.0


def test_agreementindex__length_mismatch_returns_nan():
    assert _is_nan(of.agreementindex(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- covariance
def test_covariance__shifted_series_equals_variance():
    # cov(obs, obs + 1) = var(obs) = 1.25
    assert of.covariance(OBS, SIM) == pytest.approx(1.25)


def test_covariance__reversed_series_is_negative():
    assert of.covariance(OBS, SIM_REVERSED) == pytest.approx(-1.25)


def test_covariance__constant_series_is_zero():
    assert of.covariance(OBS, [7.0, 7.0, 7.0, 7.0]) == pytest.approx(0.0)


def test_covariance__length_mismatch_returns_nan():
    assert _is_nan(of.covariance(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- decomposed_mse
def test_decomposed_mse__shifted_simulation_equals_mse():
    # bias^2 = 1, sdsd = 0, lcs = 0 for a pure shift
    assert of.decomposed_mse(OBS, SIM) == pytest.approx(1.0)


def test_decomposed_mse__perfect_fit_is_zero():
    assert of.decomposed_mse(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_decomposed_mse__matches_mse_for_general_series():
    sim = [1.5, 2.0, 2.0, 6.0]
    assert of.decomposed_mse(OBS, sim) == pytest.approx(of.mse(OBS, sim))


def test_decomposed_mse__length_mismatch_returns_nan():
    assert _is_nan(of.decomposed_mse(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- kge
def test_kge__shifted_simulation_value():
    # cc = 1, alpha = 1, beta = 14/10 -> 1 - 0.4
    assert of.kge(OBS, SIM) == pytest.approx(0.6)


def test_kge__perfect_fit_is_one():
    assert of.kge(OBS, OBS) == pytest.approx(1.0)


def test_kge__return_all_gives_components():
    value, cc, alpha, beta = of.kge(OBS, SIM, return_all=True)
    assert value == pytest.approx(0.6)
    assert cc == pytest.approx(1.0)
    assert alpha == pytest.approx(1.0)
    assert beta == pytest.approx(1.4)


def test_kge__length_mismatch_returns_nan():
    assert _is_nan(of.kge(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- kge_non_parametric
def test_kge_non_parametric__shifted_simulation_matches_manual_value():
    sim = np.array(SIM)
    obs = np.array(OBS)
    fdc_sim = np.sort(sim / (sim.mean() * len(sim)))
    fdc_obs = np.sort(obs / (obs.mean() * len(obs)))
    alpha = 1 - 0.5 * np.sum(np.abs(fdc_sim - fdc_obs))
    beta = sim.mean() / obs.mean()
    expected = 1 - math.sqrt((1 - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    assert of.kge_non_parametric(OBS, SIM) == pytest.approx(expected)


def test_kge_non_parametric__perfect_fit_is_one():
    assert of.kge_non_parametric(OBS, OBS) == pytest.approx(1.0)


def test_kge_non_parametric__reversed_ranks_give_negative_correlation_component():
    _, cc, _, _ = of.kge_non_parametric(OBS, SIM_REVERSED, return_all=True)
    assert cc == pytest.approx(-1.0)


def test_kge_non_parametric__length_mismatch_returns_nan():
    assert _is_nan(of.kge_non_parametric(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- rsr
def test_rsr__shifted_simulation_value():
    # rmse = 1, std(obs) = sqrt(1.25)
    assert of.rsr(OBS, SIM) == pytest.approx(1.0 / math.sqrt(1.25))


def test_rsr__perfect_fit_is_zero():
    assert of.rsr(OBS, OBS) == pytest.approx(0.0)


def test_rsr__length_mismatch_returns_nan():
    assert _is_nan(of.rsr(OBS, MISMATCH_SIM))


# ---------------------------------------------------------------- volume_error
# volume_error does not convert list inputs to arrays (list - list raises TypeError),
# so these tests pass numpy arrays; the list-input bug is tracked by the xfail test below.
def test_volume_error__shifted_simulation_value():
    # sum(sim - obs) / sum(obs) = 4 / 10
    assert of.volume_error(np.array(OBS), np.array(SIM)) == pytest.approx(0.4)


def test_volume_error__perfect_fit_is_zero():
    assert of.volume_error(np.array(OBS), np.array(OBS)) == pytest.approx(0.0)


def test_volume_error__underestimation_is_negative():
    under = np.array([0.0, 1.0, 2.0, 3.0])
    assert of.volume_error(np.array(OBS), under) == pytest.approx(-0.4)


def test_volume_error__returns_python_float():
    assert isinstance(of.volume_error(np.array(OBS), np.array(SIM)), float)


@pytest.mark.xfail(
    strict=True,
    reason="volume_error fails on plain Python lists (list - list TypeError), unlike other functions",
)
def test_volume_error__accepts_plain_lists():
    assert of.volume_error(OBS, SIM) == pytest.approx(0.4)


def test_volume_error__length_mismatch_returns_nan():
    assert _is_nan(of.volume_error(np.array(OBS), np.array(MISMATCH_SIM)))
