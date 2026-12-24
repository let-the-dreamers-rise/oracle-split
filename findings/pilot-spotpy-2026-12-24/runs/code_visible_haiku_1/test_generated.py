"""Unit tests for the public functions in spotpy/objectivefunctions.py.

calculate_all_functions is intentionally not covered here.
"""

import logging

import numpy as np
import pytest
import scipy.stats

import spotpy.objectivefunctions as of

# Shared fixtures: a small observed/simulated pair with known statistics.
OBS = [1.0, 2.0, 3.0, 4.0]
SIM = [1.5, 2.0, 2.5, 5.0]
OBS_ARR = np.array(OBS)
SIM_ARR = np.array(SIM)


def _pearson(x, y):
    return np.corrcoef(x, y)[0, 1]


def _kge_reference(obs, sim):
    cc = _pearson(obs, sim)
    alpha = np.std(sim) / np.std(obs)
    beta = np.sum(sim) / np.sum(obs)
    return 1 - np.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2), cc, alpha, beta


def _agreement_reference(obs, sim):
    obs, sim = np.asarray(obs), np.asarray(sim)
    m = np.mean(obs)
    num = np.sum((obs - sim) ** 2)
    den = np.sum((np.abs(sim - m) + np.abs(obs - m)) ** 2)
    return 1 - num / den


def _log_p_reference(obs, sim):
    obs, sim = np.asarray(obs, dtype=float), np.asarray(sim, dtype=float)
    scale = max(np.mean(obs) / 10, 0.01)
    y = (obs - sim) / scale
    return np.mean(-(y**2) / 2 - np.log(np.sqrt(2 * np.pi)))


def _lognse_reference(obs, sim, eps):
    s = np.asarray(sim, dtype=float) + eps
    e = np.asarray(obs, dtype=float) + eps
    return 1 - np.sum((np.log(s) - np.log(e)) ** 2) / np.sum(
        (np.log(e) - np.mean(np.log(e))) ** 2
    )


# ---------------------------------------------------------------- bias


def test_bias__known_value():
    assert of.bias(OBS, SIM) == pytest.approx(-0.25)


def test_bias__sign_is_obs_minus_sim():
    # Simulation above observation everywhere -> negative bias.
    assert of.bias([1, 1], [2, 2]) == pytest.approx(-1.0)
    assert of.bias([2, 2], [1, 1]) == pytest.approx(1.0)


def test_bias__perfect_fit_is_zero():
    assert of.bias(OBS, OBS) == pytest.approx(0.0)


def test_bias__returns_python_float():
    assert isinstance(of.bias(OBS, SIM), float)


def test_bias__length_mismatch_returns_nan(caplog):
    with caplog.at_level(logging.WARNING):
        assert np.isnan(of.bias(OBS, SIM[:2]))
    assert "does not have the same length" in caplog.text


@pytest.mark.xfail(
    strict=True,
    reason="bias divides the nan-skipping sum by the full length, so NaN pairs "
    "still count in the denominator (expected 2.0, actual 4/3)",
)
def test_bias__nan_pairs_are_excluded_from_mean():
    # Only the pairs (1,0) and (3,0) are valid -> diffs 1 and 3 -> mean 2.
    assert of.bias([1.0, np.nan, 3.0], [0.0, 0.0, 0.0]) == pytest.approx(2.0)


# ---------------------------------------------------------------- pbias


def test_pbias__known_value():
    # 100 * sum(sim - obs) / sum(obs) = 100 * 1.0 / 10
    assert of.pbias(OBS, SIM) == pytest.approx(10.0)


def test_pbias__scale_invariant():
    scaled = of.pbias([v * 7 for v in OBS], [v * 7 for v in SIM])
    assert scaled == pytest.approx(of.pbias(OBS, SIM))


def test_pbias__perfect_fit_is_zero():
    assert of.pbias(OBS, OBS) == pytest.approx(0.0)


def test_pbias__length_mismatch_returns_nan():
    assert np.isnan(of.pbias(OBS, SIM[:3]))


@pytest.mark.xfail(
    strict=True,
    raises=ZeroDivisionError,
    reason="pbias divides by sum(obs) without a guard; a zero observed sum "
    "raises instead of returning a nan or inf value",
)
def test_pbias__zero_observed_sum_does_not_raise():
    of.pbias([0.0, 0.0], [1.0, 1.0])


# ---------------------------------------------------------------- nashsutcliffe


def test_nashsutcliffe__known_value():
    assert of.nashsutcliffe(OBS, SIM) == pytest.approx(0.7)


def test_nashsutcliffe__perfect_fit_is_one():
    assert of.nashsutcliffe(OBS, OBS) == pytest.approx(1.0)


def test_nashsutcliffe__mean_predictor_is_zero():
    # Predicting the observed mean everywhere gives NSE = 0.
    mean_pred = [np.mean(OBS)] * len(OBS)
    assert of.nashsutcliffe(OBS, mean_pred) == pytest.approx(0.0)


def test_nashsutcliffe__matches_one_minus_mse_ratio():
    expected = 1 - np.sum((OBS_ARR - SIM_ARR) ** 2) / np.sum((OBS_ARR - OBS_ARR.mean()) ** 2)
    assert of.nashsutcliffe(OBS, SIM) == pytest.approx(expected)


def test_nashsutcliffe__length_mismatch_returns_nan():
    assert np.isnan(of.nashsutcliffe(OBS, SIM[:1]))


# ---------------------------------------------------------------- lognashsutcliffe


def test_lognashsutcliffe__known_value_epsilon_zero():
    expected = _lognse_reference(OBS, SIM, 0)
    assert of.lognashsutcliffe(OBS, SIM) == pytest.approx(expected)


def test_lognashsutcliffe__epsilon_allows_zero_values():
    obs = [0.0, 1.0, 2.0, 3.0]
    sim = [0.0, 1.5, 2.0, 3.0]
    got = of.lognashsutcliffe(obs, sim, epsilon=0.1)
    assert np.isfinite(got)
    assert got == pytest.approx(_lognse_reference(obs, sim, 0.1))


@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning", "ignore:invalid value:RuntimeWarning")
def test_lognashsutcliffe__zero_without_epsilon_is_nan():
    # log(0) = -inf, so the result is not a finite number.
    assert np.isnan(of.lognashsutcliffe([0.0, 1.0, 2.0], [0.0, 1.0, 2.0]))


def test_lognashsutcliffe__perfect_fit_is_one():
    assert of.lognashsutcliffe(OBS, OBS, epsilon=0.5) == pytest.approx(1.0)


def test_lognashsutcliffe__length_mismatch_returns_nan():
    assert np.isnan(of.lognashsutcliffe(OBS, SIM[:2]))


# ---------------------------------------------------------------- log_p


def test_log_p__known_value():
    assert of.log_p(OBS, SIM) == pytest.approx(_log_p_reference(OBS, SIM))


def test_log_p__perfect_fit_is_constant_normalisation():
    # With zero error the value is just -log(sqrt(2*pi)).
    assert of.log_p(OBS, OBS) == pytest.approx(-np.log(np.sqrt(2 * np.pi)))


def test_log_p__scale_floor_for_tiny_observations():
    # mean(obs)/10 is below 0.01, so the scale is clamped to 0.01.
    obs = [0.0, 0.0]
    sim = [0.5, 0.5]
    y = (np.array(obs) - np.array(sim)) / 0.01
    expected = np.mean(-(y**2) / 2 - np.log(np.sqrt(2 * np.pi)))
    assert of.log_p(obs, sim) == pytest.approx(expected)


def test_log_p__decreases_with_larger_error():
    assert of.log_p(OBS, SIM) < of.log_p(OBS, OBS)


def test_log_p__length_mismatch_returns_nan():
    assert np.isnan(of.log_p(OBS, SIM[:3]))


# ---------------------------------------------------------------- correlationcoefficient


def test_correlationcoefficient__known_value():
    assert of.correlationcoefficient(OBS, SIM) == pytest.approx(0.9135002783911397)


def test_correlationcoefficient__matches_numpy():
    assert of.correlationcoefficient(OBS, SIM) == pytest.approx(_pearson(OBS, SIM))


def test_correlationcoefficient__perfect_positive_and_negative():
    assert of.correlationcoefficient(OBS, [10, 20, 30, 40]) == pytest.approx(1.0)
    assert of.correlationcoefficient(OBS, [40, 30, 20, 10]) == pytest.approx(-1.0)


def test_correlationcoefficient__invariant_to_affine_transform():
    sim_affine = [3 * v - 5 for v in SIM]
    assert of.correlationcoefficient(OBS, sim_affine) == pytest.approx(
        of.correlationcoefficient(OBS, SIM)
    )


def test_correlationcoefficient__length_mismatch_returns_nan():
    assert np.isnan(of.correlationcoefficient(OBS, SIM[:2]))


# ---------------------------------------------------------------- rsquared


def test_rsquared__known_value():
    assert of.rsquared(OBS, SIM) == pytest.approx(0.8344827586206897)


def test_rsquared__is_square_of_correlation():
    r = of.correlationcoefficient(OBS, SIM)
    assert of.rsquared(OBS, SIM) == pytest.approx(r**2)


def test_rsquared__negative_correlation_is_positive():
    assert of.rsquared(OBS, [40, 30, 20, 10]) == pytest.approx(1.0)


def test_rsquared__length_mismatch_returns_nan():
    assert np.isnan(of.rsquared(OBS, SIM[:2]))


# ---------------------------------------------------------------- mse


def test_mse__known_value():
    assert of.mse(OBS, SIM) == pytest.approx(0.375)


def test_mse__perfect_fit_is_zero():
    assert of.mse(OBS, OBS) == pytest.approx(0.0)


def test_mse__ignores_nan_pairs():
    assert of.mse([1.0, np.nan, 3.0], [2.0, 5.0, 3.0]) == pytest.approx(0.5)


def test_mse__scales_quadratically():
    assert of.mse(OBS, [v + 2 for v in OBS]) == pytest.approx(4.0)


def test_mse__length_mismatch_returns_nan():
    assert np.isnan(of.mse(OBS, SIM[:3]))


# ---------------------------------------------------------------- rmse


def test_rmse__known_value():
    assert of.rmse(OBS, SIM) == pytest.approx(np.sqrt(0.375))


def test_rmse__is_sqrt_of_mse():
    assert of.rmse(OBS, SIM) == pytest.approx(np.sqrt(of.mse(OBS, SIM)))


def test_rmse__perfect_fit_is_zero():
    assert of.rmse(OBS, OBS) == pytest.approx(0.0)


def test_rmse__empty_input_returns_nan():
    assert np.isnan(of.rmse([], []))


def test_rmse__length_mismatch_returns_nan():
    assert np.isnan(of.rmse(OBS, SIM[:2]))


# ---------------------------------------------------------------- mae


def test_mae__known_value():
    assert of.mae(OBS, SIM) == pytest.approx(0.5)


def test_mae__symmetric_in_arguments():
    assert of.mae(OBS, SIM) == pytest.approx(of.mae(SIM, OBS))


def test_mae__perfect_fit_is_zero():
    assert of.mae(OBS, OBS) == pytest.approx(0.0)


def test_mae__empty_input_returns_nan():
    assert np.isnan(of.mae([], []))


def test_mae__length_mismatch_returns_nan():
    assert np.isnan(of.mae(OBS, SIM[:1]))


# ---------------------------------------------------------------- rrmse


def test_rrmse__known_value():
    # rmse / mean(obs) = sqrt(0.375) / 2.5
    assert of.rrmse(OBS, SIM) == pytest.approx(np.sqrt(0.375) / 2.5)


def test_rrmse__equals_rmse_over_mean():
    assert of.rrmse(OBS, SIM) == pytest.approx(of.rmse(OBS, SIM) / np.mean(OBS))


def test_rrmse__perfect_fit_is_zero():
    assert of.rrmse(OBS, OBS) == pytest.approx(0.0)


def test_rrmse__length_mismatch_returns_nan():
    assert np.isnan(of.rrmse(OBS, SIM[:2]))


# ---------------------------------------------------------------- agreementindex


def test_agreementindex__known_value():
    assert of.agreementindex(OBS, SIM) == pytest.approx(_agreement_reference(OBS, SIM))


def test_agreementindex__perfect_fit_is_one():
    assert of.agreementindex(OBS, OBS) == pytest.approx(1.0)


def test_agreementindex__bounded_between_minus_one_and_one():
    value = of.agreementindex(OBS, [10.0, -5.0, 7.0, 0.0])
    assert -1.0 <= value <= 1.0


def test_agreementindex__length_mismatch_returns_nan():
    assert np.isnan(of.agreementindex(OBS, SIM[:3]))


# ---------------------------------------------------------------- covariance


def test_covariance__known_value():
    assert of.covariance(OBS, SIM) == pytest.approx(1.375)


def test_covariance__matches_population_covariance():
    assert of.covariance(OBS, SIM) == pytest.approx(np.cov(OBS, SIM, bias=True)[0, 1])


def test_covariance__self_is_population_variance():
    assert of.covariance(OBS, OBS) == pytest.approx(np.var(OBS))


def test_covariance__symmetric():
    assert of.covariance(OBS, SIM) == pytest.approx(of.covariance(SIM, OBS))


def test_covariance__length_mismatch_returns_nan():
    assert np.isnan(of.covariance(OBS, SIM[:2]))


# ---------------------------------------------------------------- decomposed_mse


def test_decomposed_mse__known_value():
    assert of.decomposed_mse(OBS, SIM) == pytest.approx(0.375)


def test_decomposed_mse__equals_mse_with_population_std():
    # The Kobayashi and Salam decomposition is exact for population statistics.
    assert of.decomposed_mse(OBS, SIM) == pytest.approx(of.mse(OBS, SIM))


def test_decomposed_mse__perfect_fit_is_zero():
    assert of.decomposed_mse(OBS, OBS) == pytest.approx(0.0)


def test_decomposed_mse__pure_bias_equals_bias_squared():
    shifted = [v + 1.5 for v in OBS]
    assert of.decomposed_mse(OBS, shifted) == pytest.approx(1.5**2)


def test_decomposed_mse__length_mismatch_returns_nan():
    assert np.isnan(of.decomposed_mse(OBS, SIM[:2]))


# ---------------------------------------------------------------- kge


def test_kge__known_value():
    expected, _, _, _ = _kge_reference(OBS, SIM)
    assert of.kge(OBS, SIM) == pytest.approx(expected)


def test_kge__return_all_gives_components():
    value, cc, alpha, beta = of.kge(OBS, SIM, return_all=True)
    ref_value, ref_cc, ref_alpha, ref_beta = _kge_reference(OBS, SIM)
    assert value == pytest.approx(ref_value)
    assert cc == pytest.approx(ref_cc)
    assert alpha == pytest.approx(ref_alpha)
    assert beta == pytest.approx(1.1)
    assert beta == pytest.approx(ref_beta)


def test_kge__perfect_fit_is_one():
    assert of.kge(OBS, OBS) == pytest.approx(1.0)


def test_kge__default_returns_single_value():
    assert np.ndim(of.kge(OBS, SIM)) == 0


def test_kge__length_mismatch_returns_nan():
    assert np.isnan(of.kge(OBS, SIM[:2]))


# ---------------------------------------------------------------- kge_non_parametric


def test_kge_non_parametric__known_value_and_components():
    value, cc, alpha, beta = of.kge_non_parametric(OBS, SIM, return_all=True)
    assert cc == pytest.approx(1.0)  # Spearman correlation of a monotone pair
    assert beta == pytest.approx(1.1)
    assert alpha == pytest.approx(1 - 0.5 * np.sum(np.abs(
        np.sort(SIM_ARR / (np.mean(SIM_ARR) * 4))
        - np.sort(OBS_ARR / (np.mean(OBS_ARR) * 4))
    )))
    assert value == pytest.approx(1 - np.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def test_kge_non_parametric__accepts_lists_and_arrays_equally():
    assert of.kge_non_parametric(OBS, SIM) == pytest.approx(
        of.kge_non_parametric(OBS_ARR, SIM_ARR)
    )


def test_kge_non_parametric__perfect_fit_is_one():
    assert of.kge_non_parametric(OBS, OBS) == pytest.approx(1.0)


def test_kge_non_parametric__invariant_to_monotone_rescaling_of_sim_rank():
    # Spearman part only depends on ranks, so a monotone transform of sim
    # leaves cc unchanged (the magnitude terms are not tested here).
    _, cc_a, _, _ = of.kge_non_parametric(OBS, SIM, return_all=True)
    _, cc_b, _, _ = of.kge_non_parametric(OBS, [v**3 for v in SIM], return_all=True)
    assert cc_a == pytest.approx(cc_b)


def test_kge_non_parametric__length_mismatch_returns_nan():
    assert np.isnan(of.kge_non_parametric(OBS, SIM[:3]))


@pytest.mark.xfail(
    strict=True,
    reason="_spearmann_corr assigns positional ranks instead of average ranks "
    "for tied values, so tied data gives cc = 1.0 instead of Spearman's rho",
)
def test_kge_non_parametric__ties_use_average_ranks():
    obs = [1.0, 1.0, 2.0, 3.0]
    sim = [1.0, 2.0, 2.0, 3.0]
    _, cc, _, _ = of.kge_non_parametric(obs, sim, return_all=True)
    assert cc == pytest.approx(scipy.stats.spearmanr(obs, sim).statistic)


# ---------------------------------------------------------------- rsr


def test_rsr__known_value():
    assert of.rsr(OBS, SIM) == pytest.approx(np.sqrt(0.375) / np.std(OBS))


def test_rsr__equals_rmse_over_obs_std():
    assert of.rsr(OBS, SIM) == pytest.approx(of.rmse(OBS, SIM) / np.std(OBS))


def test_rsr__perfect_fit_is_zero():
    assert of.rsr(OBS, OBS) == pytest.approx(0.0)


def test_rsr__length_mismatch_returns_nan():
    assert np.isnan(of.rsr(OBS, SIM[:2]))


# ---------------------------------------------------------------- volume_error


def test_volume_error__known_value_with_arrays():
    # (sum(sim) - sum(obs)) / sum(obs) = (11 - 10) / 10
    assert of.volume_error(OBS_ARR, SIM_ARR) == pytest.approx(0.1)


def test_volume_error__sign_negative_when_underestimating():
    assert of.volume_error(np.array([2.0, 2.0]), np.array([1.0, 1.0])) == pytest.approx(-0.5)


def test_volume_error__perfect_fit_is_zero():
    assert of.volume_error(OBS_ARR, OBS_ARR) == pytest.approx(0.0)


def test_volume_error__returns_python_float():
    assert isinstance(of.volume_error(OBS_ARR, SIM_ARR), float)


def test_volume_error__length_mismatch_returns_nan():
    assert np.isnan(of.volume_error(OBS_ARR, SIM_ARR[:2]))


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="volume_error subtracts the inputs directly, so plain Python lists "
    "raise TypeError although the docstring documents list input",
)
def test_volume_error__accepts_plain_lists():
    assert of.volume_error(OBS, SIM) == pytest.approx(0.1)
