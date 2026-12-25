"""Unit tests for selected HydroErr metric functions.

Reference values are computed by hand (in comments) or with independent numpy
formulas written inside each test, not by calling the function under test.
Docstring examples are used as regression values.
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

# Small hand-checkable arrays.
# sim - obs = [1, 0, 3]; obs mean = 8/3; sim mean = 4; sim/obs = [2, 1, 2]
SIM = np.array([2.0, 4.0, 6.0])
OBS = np.array([1.0, 4.0, 3.0])

# Arrays from the HydroErr docstring examples.
DOC_SIM = np.array([5, 7, 9, 2, 4.5, 6.7])
DOC_OBS = np.array([4.7, 6, 10, 2.5, 4, 7])
DOC_OBS_68 = np.array([4.7, 6, 10, 2.5, 4, 6.8])


def _log_diff(sim, obs):
    return np.log1p(sim) - np.log1p(obs)


# ---------------------------------------------------------------- acc


def test_acc__matches_independent_formula():
    # ACC with ddof=1 sigmas: sum(a*b) / (n * s_sim * s_obs); here sum(a*b) = 4, n = 3.
    n = SIM.size
    a = SIM - SIM.mean()
    b = OBS - OBS.mean()
    expected = np.sum(a * b) / (n * np.std(SIM, ddof=1) * np.std(OBS, ddof=1))
    assert he.acc(SIM, OBS) == pytest.approx(expected)


def test_acc__equals_pearson_scaled_by_n_minus_one_over_n():
    n = SIM.size
    assert he.acc(SIM, OBS) == pytest.approx(he.pearson_r(SIM, OBS) * (n - 1) / n)


def test_acc__negative_for_anticorrelated_series():
    assert he.acc(-SIM, OBS) < 0
    assert he.acc(-SIM, OBS) == pytest.approx(-he.acc(SIM, OBS))


def test_acc__invariant_to_positive_affine_change_of_simulated():
    assert he.acc(3.0 * SIM + 7.0, OBS) == pytest.approx(he.acc(SIM, OBS))


def test_acc__docstring_example_regression():
    assert he.acc(DOC_SIM, DOC_OBS) == pytest.approx(0.8008994694029383)


@pytest.mark.xfail(
    strict=True,
    reason="Known discrepancy: with ddof=1 sigmas the value for perfect correlation is "
    "(n-1)/n, not 1, which contradicts the documented range -1 <= ACC <= 1.",
)
def test_acc__perfect_correlation_is_one():
    assert he.acc(2.0 * OBS + 1.0, OBS) == pytest.approx(1.0)


def test_acc__rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        he.acc(np.ones(3), np.ones(4))


# ---------------------------------------------------------------- pearson_r


def test_pearson_r__matches_numpy_corrcoef():
    assert he.pearson_r(SIM, OBS) == pytest.approx(np.corrcoef(SIM, OBS)[0, 1])


def test_pearson_r__perfect_positive_is_one():
    assert he.pearson_r(2.0 * OBS + 1.0, OBS) == pytest.approx(1.0)


def test_pearson_r__perfect_negative_is_minus_one():
    assert he.pearson_r(-OBS, OBS) == pytest.approx(-1.0)


def test_pearson_r__docstring_example_regression():
    assert he.pearson_r(DOC_SIM, DOC_OBS) == pytest.approx(0.9610793632835262)


def test_pearson_r__constant_input_gives_nan():
    with np.errstate(divide="ignore", invalid="ignore"):
        assert np.isnan(he.pearson_r(np.array([1.0, 1.0, 1.0]), OBS))


def test_pearson_r__nan_row_is_removed_with_warning():
    sim = np.array([2.0, np.nan, 6.0, 5.0])
    obs = np.array([1.0, 4.0, 3.0, 2.5])
    with pytest.warns(UserWarning):
        value = he.pearson_r(sim, obs)
    # Remaining rows: sim [2, 6, 5], obs [1, 3, 2.5]
    assert value == pytest.approx(np.corrcoef([2.0, 6.0, 5.0], [1.0, 3.0, 2.5])[0, 1])


# ---------------------------------------------------------------- nse


def test_nse__matches_hand_value():
    # sum (sim-obs)^2 = 10; sum (obs-mean)^2 = 14/3; NSE = 1 - 10/(14/3) = -8/7
    assert he.nse(SIM, OBS) == pytest.approx(-8.0 / 7.0)


def test_nse__perfect_simulation_is_one():
    assert he.nse(OBS, OBS) == pytest.approx(1.0)


def test_nse__mean_of_observations_gives_zero():
    constant = np.full_like(OBS, OBS.mean())
    assert he.nse(constant, OBS) == pytest.approx(0.0)


def test_nse__docstring_example_regression():
    assert he.nse(DOC_SIM, DOC_OBS) == pytest.approx(0.922093023255814)


def test_nse__rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        he.nse(np.ones(3), np.ones(4))


# ---------------------------------------------------------------- rmse


def test_rmse__matches_hand_value():
    # squared errors 1, 0, 9 -> mean 10/3
    assert he.rmse(SIM, OBS) == pytest.approx(np.sqrt(10.0 / 3.0))


def test_rmse__identical_series_is_zero():
    assert he.rmse(OBS, OBS) == pytest.approx(0.0)


def test_rmse__is_symmetric():
    assert he.rmse(SIM, OBS) == pytest.approx(he.rmse(OBS, SIM))


def test_rmse__docstring_example_regression():
    assert he.rmse(DOC_SIM, DOC_OBS) == pytest.approx(0.668331255192114)


def test_rmse__accepts_plain_lists():
    assert he.rmse(list(SIM), list(OBS)) == pytest.approx(he.rmse(SIM, OBS))


def test_rmse__nan_row_removed_with_warning():
    sim = np.array([1.0, np.nan, 3.0])
    obs = np.array([1.0, 2.0, 4.0])
    with pytest.warns(UserWarning):
        value = he.rmse(sim, obs)
    assert value == pytest.approx(np.sqrt(0.5))


def test_rmse__replace_nan_substitutes_both_arrays():
    # NaN at index 1 is replaced by 0 in both arrays: squared errors 0, 4, 1 -> sqrt(5/3)
    sim = np.array([1.0, np.nan, 3.0])
    obs = np.array([1.0, 2.0, 4.0])
    with pytest.warns(UserWarning):
        value = he.rmse(sim, obs, replace_nan=0.0)
    assert value == pytest.approx(np.sqrt(5.0 / 3.0))


@pytest.mark.xfail(
    strict=True,
    reason="Known bug in util.treat_values: the infinite-value branch checks replace_nan "
    "instead of replace_inf, so replace_inf is ignored and the row is removed.",
)
def test_rmse__replace_inf_substitutes_infinite_simulated_value():
    sim = np.array([1.0, np.inf, 3.0])
    obs = np.array([1.0, 2.0, 4.0])
    with pytest.warns(UserWarning):
        value = he.rmse(sim, obs, replace_inf=0.0)
    assert value == pytest.approx(np.sqrt(5.0 / 3.0))


# ---------------------------------------------------------------- mape


def test_mape__matches_hand_value():
    # |sim-obs|/|obs| = [1, 0, 1]; 100/3 * 2
    assert he.mape(SIM, OBS) == pytest.approx(200.0 / 3.0)


def test_mape__perfect_simulation_is_zero():
    assert he.mape(OBS, OBS) == pytest.approx(0.0)


def test_mape__scales_with_percentage():
    assert he.mape(2.0 * OBS, OBS) == pytest.approx(100.0)


def test_mape__docstring_example_regression():
    assert he.mape(DOC_SIM, DOC_OBS) == pytest.approx(11.639226612630866)


def test_mape__zero_observed_gives_inf():
    with np.errstate(divide="ignore", invalid="ignore"):
        assert np.isinf(he.mape(np.array([1.0, 2.0]), np.array([0.0, 2.0])))


# ---------------------------------------------------------------- mapd


def test_mapd__matches_hand_value():
    # sum|sim-obs| = 4; sum|obs| = 8
    assert he.mapd(SIM, OBS) == pytest.approx(0.5)


def test_mapd__perfect_simulation_is_zero():
    assert he.mapd(OBS, OBS) == pytest.approx(0.0)


def test_mapd__is_scale_invariant():
    assert he.mapd(10.0 * SIM, 10.0 * OBS) == pytest.approx(he.mapd(SIM, OBS))


def test_mapd__docstring_example_regression():
    assert he.mapd(DOC_SIM, DOC_OBS) == pytest.approx(0.10526315789473682)


def test_mapd__remove_zero_drops_rows_with_zero_observed():
    sim = np.array([0.0, 2.0, 3.0])
    obs = np.array([1.0, 2.0, 4.0])
    with pytest.warns(UserWarning):
        value = he.mapd(sim, obs, remove_zero=True)
    # Only the second and third rows remain: |2-2|+|3-4| = 1, |2|+|4| = 6
    assert value == pytest.approx(1.0 / 6.0)


# ---------------------------------------------------------------- mle


def test_mle__matches_log1p_difference_mean():
    assert he.mle(SIM, OBS) == pytest.approx(np.mean(_log_diff(SIM, OBS)))


def test_mle__perfect_simulation_is_zero():
    assert he.mle(OBS, OBS) == pytest.approx(0.0)


def test_mle__swapping_arguments_negates_result():
    assert he.mle(OBS, SIM) == pytest.approx(-he.mle(SIM, OBS))


def test_mle__equals_h10_mhe():
    assert he.mle(SIM, OBS) == pytest.approx(he.h10_mhe(SIM, OBS))


def test_mle__docstring_example_regression():
    assert he.mle(DOC_SIM, DOC_OBS_68) == pytest.approx(0.002961767058151136)


@pytest.mark.xfail(
    strict=True,
    reason="Known discrepancy: the docstring defines MLE as mean(ln(S/O)), but the code "
    "computes mean(log1p(S) - log1p(O)).",
)
def test_mle__matches_documented_log_ratio_formula():
    assert he.mle(SIM, OBS) == pytest.approx(np.mean(np.log(SIM / OBS)))


# ---------------------------------------------------------------- male


def test_male__matches_hand_value():
    assert he.male(SIM, OBS) == pytest.approx(np.mean(np.abs(_log_diff(SIM, OBS))))


def test_male__perfect_simulation_is_zero():
    assert he.male(OBS, OBS) == pytest.approx(0.0)


def test_male__is_non_negative_and_symmetric():
    value = he.male(SIM, OBS)
    assert value >= 0
    assert value == pytest.approx(he.male(OBS, SIM))


def test_male__equals_h10_mahe():
    assert he.male(SIM, OBS) == pytest.approx(he.h10_mahe(SIM, OBS))


def test_male__docstring_example_regression():
    assert round(he.male(DOC_SIM, DOC_OBS_68), 6) == pytest.approx(0.090417)


# ---------------------------------------------------------------- msle


def test_msle__matches_hand_value():
    assert he.msle(SIM, OBS) == pytest.approx(np.mean(_log_diff(SIM, OBS) ** 2))


def test_msle__perfect_simulation_is_zero():
    assert he.msle(OBS, OBS) == pytest.approx(0.0)


def test_msle__equals_squared_h10_rmshe():
    assert he.msle(SIM, OBS) == pytest.approx(he.h10_rmshe(SIM, OBS) ** 2)


def test_msle__is_symmetric():
    assert he.msle(SIM, OBS) == pytest.approx(he.msle(OBS, SIM))


def test_msle__docstring_example_regression():
    assert round(he.msle(DOC_SIM, DOC_OBS_68), 6) == pytest.approx(0.010426)


# ---------------------------------------------------------------- h1_mhe


def test_h1_mhe__matches_hand_value():
    # (sim-obs)/obs = [1, 0, 1]
    assert he.h1_mhe(SIM, OBS) == pytest.approx(2.0 / 3.0)


def test_h1_mhe__perfect_simulation_is_zero():
    assert he.h1_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h1_mhe__overprediction_by_factor_two_gives_one():
    assert he.h1_mhe(2.0 * OBS, OBS) == pytest.approx(1.0)


def test_h1_mhe__zero_observed_gives_inf():
    with np.errstate(divide="ignore", invalid="ignore"):
        assert np.isinf(he.h1_mhe(np.array([1.0, 2.0]), np.array([0.0, 2.0])))


def test_h1_mhe__docstring_example_regression():
    assert he.h1_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.002106551840594386)


# ---------------------------------------------------------------- h7 family
# h = (sim/obs - 1) / min(sim/obs); with SIM/OBS ratio [2, 1, 2] the min is 1, h = [1, 0, 1]


def test_h7_mhe__matches_hand_value():
    assert he.h7_mhe(SIM, OBS) == pytest.approx(2.0 / 3.0)


def test_h7_mhe__perfect_simulation_is_zero():
    assert he.h7_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h7_mhe__uses_min_ratio_denominator():
    # ratio [2, 1, 2]; with min ratio 1 the h values are [1, 0, 1]. Doubling every ratio
    # (sim = 2*SIM) gives h = [3, 1, 3] / 2 = [1.5, 0.5, 1.5]
    assert he.h7_mhe(2.0 * SIM, OBS) == pytest.approx(np.mean([1.5, 0.5, 1.5]))


def test_h7_mhe__docstring_example_regression():
    assert he.h7_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.0026331898007430263)


def test_h7_mahe__matches_hand_value():
    assert he.h7_mahe(SIM, OBS) == pytest.approx(2.0 / 3.0)


def test_h7_mahe__is_at_least_absolute_h7_mhe():
    assert he.h7_mahe(DOC_SIM, DOC_OBS) >= abs(he.h7_mhe(DOC_SIM, DOC_OBS))


def test_h7_mahe__docstring_example_regression():
    assert he.h7_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.14549033265788583)


def test_h7_rmshe__matches_hand_value():
    assert he.h7_rmshe(SIM, OBS) == pytest.approx(np.sqrt(2.0 / 3.0))


def test_h7_rmshe__perfect_simulation_is_zero():
    assert he.h7_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h7_rmshe__at_least_h7_mahe():
    assert he.h7_rmshe(DOC_SIM, DOC_OBS) >= he.h7_mahe(DOC_SIM, DOC_OBS)


def test_h7_rmshe__docstring_example_regression():
    assert he.h7_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.16081964067090945)


# ---------------------------------------------------------------- h8 family
# h = (sim/obs - 1) / max(sim/obs); with ratio [2, 1, 2] the max is 2, h = [0.5, 0, 0.5]


def test_h8_mhe__matches_hand_value():
    assert he.h8_mhe(SIM, OBS) == pytest.approx(1.0 / 3.0)


def test_h8_mhe__perfect_simulation_is_zero():
    assert he.h8_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h8_mhe__equals_h8_mahe_when_all_errors_non_negative():
    assert he.h8_mhe(SIM, OBS) == pytest.approx(he.h8_mahe(SIM, OBS))


def test_h8_mhe__docstring_example_regression():
    assert he.h8_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.0018056158633666466)


def test_h8_mahe__matches_hand_value():
    assert he.h8_mahe(SIM, OBS) == pytest.approx(1.0 / 3.0)


def test_h8_mahe__docstring_example_regression():
    assert he.h8_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.099764799536836)


def test_h8_rmshe__matches_hand_value():
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(np.sqrt(1.0 / 6.0))


def test_h8_rmshe__perfect_simulation_is_zero():
    assert he.h8_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h8_rmshe__docstring_example_regression():
    assert he.h8_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.11027632503148076)


# ---------------------------------------------------------------- h10 family


def test_h10_mhe__matches_hand_value():
    assert he.h10_mhe(SIM, OBS) == pytest.approx(np.mean(_log_diff(SIM, OBS)))


def test_h10_mhe__perfect_simulation_is_zero():
    assert he.h10_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h10_mhe__swapping_arguments_negates_result():
    assert he.h10_mhe(OBS, SIM) == pytest.approx(-he.h10_mhe(SIM, OBS))


def test_h10_mhe__docstring_example_regression():
    assert he.h10_mhe(DOC_SIM, DOC_OBS) == pytest.approx(-0.0012578676058971154)


def test_h10_mahe__matches_hand_value():
    assert he.h10_mahe(SIM, OBS) == pytest.approx(np.mean(np.abs(_log_diff(SIM, OBS))))


def test_h10_mahe__is_at_least_absolute_h10_mhe():
    assert he.h10_mahe(DOC_SIM, DOC_OBS) >= abs(he.h10_mhe(DOC_SIM, DOC_OBS))


def test_h10_mahe__docstring_example_regression():
    assert round(he.h10_mahe(DOC_SIM, DOC_OBS), 6) == pytest.approx(0.094636)


def test_h10_rmshe__matches_hand_value():
    assert he.h10_rmshe(SIM, OBS) == pytest.approx(np.sqrt(np.mean(_log_diff(SIM, OBS) ** 2)))


def test_h10_rmshe__perfect_simulation_is_zero():
    assert he.h10_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h10_rmshe__at_least_h10_mahe():
    assert he.h10_rmshe(DOC_SIM, DOC_OBS) >= he.h10_mahe(DOC_SIM, DOC_OBS)


def test_h10_rmshe__docstring_example_regression():
    assert round(he.h10_rmshe(DOC_SIM, DOC_OBS), 6) == pytest.approx(0.103161)


# ---------------------------------------------------------------- mean_var


def test_mean_var__matches_hand_value():
    assert he.mean_var(SIM, OBS) == pytest.approx(np.var(_log_diff(OBS, SIM)))


def test_mean_var__perfect_simulation_is_zero():
    assert he.mean_var(OBS, OBS) == pytest.approx(0.0)


def test_mean_var__constant_log1p_offset_gives_zero_variance():
    # log1p(sim) = log1p(obs) + c for every element, so the differences are constant
    shifted = np.expm1(np.log1p(OBS) + 0.5)
    assert he.mean_var(shifted, OBS) == pytest.approx(0.0, abs=1e-12)


def test_mean_var__is_symmetric_in_argument_order():
    assert he.mean_var(SIM, OBS) == pytest.approx(he.mean_var(OBS, SIM))


def test_mean_var__docstring_example_regression():
    assert he.mean_var(DOC_SIM, DOC_OBS) == pytest.approx(0.010640582571534449)
