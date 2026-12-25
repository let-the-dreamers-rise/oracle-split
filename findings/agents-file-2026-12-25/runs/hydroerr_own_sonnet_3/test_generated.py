"""Unit tests for a selection of HydroErr metrics, using hand-computed expected values."""

import numpy as np
import pytest

import HydroErr.HydroErr as he

# S - O = [-2, 1, 3], S / O = [0.5, 1.25, 1.5], mean(O) = 14 / 3, mean(S) = 16 / 3
SIM = np.array([2.0, 5.0, 9.0])
OBS = np.array([4.0, 4.0, 6.0])

# ln(1 + S) - ln(1 + O) = [1, 1, -1] * ln(2)
LOG_SIM = np.array([1.0, 3.0, 1.0])
LOG_OBS = np.array([0.0, 1.0, 3.0])
LN2 = np.log(2.0)

PEARSON = 66 / np.sqrt(222 * 24)


def approx(value):
    return pytest.approx(value, rel=1e-12, abs=1e-12)


def with_nan_row(sim, obs):
    """Append a row that has to be dropped because the simulated value is NaN."""
    return np.append(sim, np.nan), np.append(obs, 7.0)


# acc: the implementation divides by n but uses sample (ddof=1) standard deviations,
# so it equals Pearson's r scaled by (n - 1) / n.


def test_acc__hand_computed_value():
    assert he.acc(SIM, OBS) == approx(PEARSON * 2 / 3)


def test_acc__identical_series_gives_n_minus_1_over_n():
    assert he.acc(OBS, OBS) == approx(2 / 3)


def test_acc__mirrored_series_is_negative():
    assert he.acc(-OBS, OBS) == approx(-2 / 3)


def test_acc__unchanged_by_offset_and_positive_scale():
    assert he.acc(3 * SIM + 10, OBS) == approx(he.acc(SIM, OBS))


def test_acc__drops_nan_rows_before_counting_n():
    with pytest.warns(UserWarning, match="NaN"):
        result = he.acc(*with_nan_row(SIM, OBS))
    assert result == approx(PEARSON * 2 / 3)


# pearson_r


def test_pearson_r__hand_computed_value():
    assert he.pearson_r(SIM, OBS) == approx(PEARSON)


def test_pearson_r__linear_relation_gives_one():
    assert he.pearson_r(2 * OBS + 1, OBS) == approx(1.0)


def test_pearson_r__inverse_relation_gives_minus_one():
    assert he.pearson_r(20 - OBS, OBS) == approx(-1.0)


def test_pearson_r__symmetric_in_its_arguments():
    assert he.pearson_r(SIM, OBS) == approx(he.pearson_r(OBS, SIM))


def test_pearson_r__constant_series_is_nan():
    with np.errstate(invalid="ignore"):
        assert np.isnan(he.pearson_r([3.0, 3.0, 3.0], OBS))


# rmse


def test_rmse__hand_computed_value():
    assert he.rmse(SIM, OBS) == approx(np.sqrt(14 / 3))


def test_rmse__perfect_simulation_is_zero():
    assert he.rmse(OBS, OBS) == 0


def test_rmse__accepts_lists():
    assert he.rmse([2, 5, 9], [4, 4, 6]) == approx(np.sqrt(14 / 3))


def test_rmse__replaces_nan_when_asked():
    with pytest.warns(UserWarning, match="replaced"):
        result = he.rmse([np.nan, 3.0], [1.0, 3.0], replace_nan=1.0)
    assert result == 0


def test_rmse__unequal_lengths_raise():
    with pytest.raises(ValueError, match="not the same size"):
        he.rmse([1.0, 2.0], [1.0])


def test_rmse__two_dimensional_input_raises():
    with pytest.raises(ValueError, match="not one dimensional"):
        he.rmse([[1.0, 2.0]], [1.0, 2.0])


@pytest.mark.xfail(
    strict=True,
    reason="Bug: util.treat_values checks replace_nan, not replace_inf, so inf rows are dropped",
)
def test_rmse__replaces_inf_when_only_replace_inf_given():
    with pytest.warns(UserWarning):
        result = he.rmse([np.inf, 3.0], [1.0, 3.0], replace_inf=5.0)
    assert result == approx(np.sqrt(8.0))


# mape


def test_mape__hand_computed_percentage():
    assert he.mape(SIM, OBS) == approx(125 / 3)


def test_mape__perfect_simulation_is_zero():
    assert he.mape(OBS, OBS) == 0


def test_mape__negative_observations_give_positive_error():
    assert he.mape(-SIM, -OBS) == approx(125 / 3)


def test_mape__zero_observation_gives_inf():
    with np.errstate(divide="ignore"):
        assert he.mape([1.0, 2.0], [0.0, 2.0]) == np.inf


def test_mape__remove_zero_drops_zero_observation():
    with pytest.warns(UserWarning, match="zero"):
        result = he.mape([1.0, 3.0], [0.0, 2.0], remove_zero=True)
    assert result == approx(50.0)


@pytest.mark.xfail(
    strict=True,
    reason="Bug: with replace_nan set and replace_inf unset, inf is overwritten with None (NaN)",
)
def test_mape__drops_inf_rows_when_only_replace_nan_given():
    with pytest.warns(UserWarning):
        result = he.mape([np.inf, 3.0], [1.0, 2.0], replace_nan=0.0)
    assert result == approx(50.0)


# mapd: returned as a fraction, not multiplied by 100


def test_mapd__hand_computed_fraction():
    assert he.mapd(SIM, OBS) == approx(3 / 7)


def test_mapd__perfect_simulation_is_zero():
    assert he.mapd(OBS, OBS) == 0


def test_mapd__negative_observations_use_absolute_sum():
    assert he.mapd(-SIM, -OBS) == approx(3 / 7)


def test_mapd__single_zero_observation_stays_finite():
    assert he.mapd([1.0, 2.0], [0.0, 2.0]) == approx(0.5)


# nse


def test_nse__hand_computed_value():
    assert he.nse(SIM, OBS) == approx(-4.25)


def test_nse__perfect_simulation_is_one():
    assert he.nse(OBS, OBS) == 1


def test_nse__predicting_observed_mean_is_zero():
    assert he.nse(np.full(3, OBS.mean()), OBS) == approx(0.0)


def test_nse__not_symmetric_in_its_arguments():
    assert he.nse(OBS, SIM) == approx(1 - 14 / (222 / 9))


def test_nse__drops_nan_rows():
    with pytest.warns(UserWarning, match="NaN"):
        result = he.nse(*with_nan_row(SIM, OBS))
    assert result == approx(-4.25)


# h1: (S - O) / O


def test_h1_mhe__hand_computed_value():
    assert he.h1_mhe(SIM, OBS) == approx(1 / 12)


def test_h1_mhe__underprediction_is_negative():
    assert he.h1_mhe(OBS / 2, OBS) == approx(-0.5)


def test_h1_mhe__opposite_errors_cancel():
    assert he.h1_mhe([5.0, 15.0], [10.0, 10.0]) == approx(0.0)


def test_h1_mhe__remove_neg_drops_negative_rows():
    with pytest.warns(UserWarning, match="negative"):
        result = he.h1_mhe(np.append(SIM, -1.0), np.append(OBS, 2.0), remove_neg=True)
    assert result == approx(1 / 12)


# h7: (S / O - 1) / min(S / O), where the minimum is taken over the whole series


def test_h7_mhe__hand_computed_value():
    assert he.h7_mhe(SIM, OBS) == approx(1 / 6)


def test_h7_mhe__perfect_simulation_is_zero():
    assert he.h7_mhe(OBS, OBS) == 0


def test_h7_mhe__constant_ratio():
    assert he.h7_mhe(2 * OBS, OBS) == approx(0.5)


def test_h7_mahe__hand_computed_value():
    assert he.h7_mahe(SIM, OBS) == approx(5 / 6)


def test_h7_mahe__perfect_simulation_is_zero():
    assert he.h7_mahe(OBS, OBS) == 0


def test_h7_mahe__opposite_errors_do_not_cancel():
    assert he.h7_mahe([5.0, 15.0], [10.0, 10.0]) == approx(1.0)


def test_h7_rmshe__hand_computed_value():
    assert he.h7_rmshe(SIM, OBS) == approx(np.sqrt(0.75))


def test_h7_rmshe__perfect_simulation_is_zero():
    assert he.h7_rmshe(OBS, OBS) == 0


def test_h7_rmshe__unchanged_by_common_scale():
    assert he.h7_rmshe(10 * SIM, 10 * OBS) == approx(np.sqrt(0.75))


# h8: (S / O - 1) / max(S / O), where the maximum is taken over the whole series


def test_h8_mhe__hand_computed_value():
    assert he.h8_mhe(SIM, OBS) == approx(1 / 18)


def test_h8_mhe__perfect_simulation_is_zero():
    assert he.h8_mhe(OBS, OBS) == 0


def test_h8_mhe__constant_ratio():
    assert he.h8_mhe(2 * OBS, OBS) == approx(0.5)


def test_h8_mahe__hand_computed_value():
    assert he.h8_mahe(SIM, OBS) == approx(5 / 18)


def test_h8_mahe__perfect_simulation_is_zero():
    assert he.h8_mahe(OBS, OBS) == 0


def test_h8_mahe__opposite_errors_do_not_cancel():
    assert he.h8_mahe([5.0, 15.0], [10.0, 10.0]) == approx(1 / 3)


def test_h8_rmshe__hand_computed_value():
    assert he.h8_rmshe(SIM, OBS) == approx(np.sqrt(1 / 12))


def test_h8_rmshe__perfect_simulation_is_zero():
    assert he.h8_rmshe(OBS, OBS) == 0


def test_h8_rmshe__unchanged_by_common_scale():
    assert he.h8_rmshe(10 * SIM, 10 * OBS) == approx(np.sqrt(1 / 12))


# Log-ratio metrics: the implementation uses ln(1 + x), while the docstrings write ln(x).


def test_mle__hand_computed_value():
    assert he.mle(LOG_SIM, LOG_OBS) == approx(LN2 / 3)


def test_mle__swapping_arguments_flips_sign():
    assert he.mle(LOG_OBS, LOG_SIM) == approx(-LN2 / 3)


def test_mle__zeros_are_finite():
    assert he.mle([0.0, 0.0], [0.0, 0.0]) == 0


def test_male__hand_computed_value():
    assert he.male(LOG_SIM, LOG_OBS) == approx(LN2)


def test_male__symmetric_in_its_arguments():
    assert he.male(LOG_OBS, LOG_SIM) == approx(LN2)


def test_male__perfect_simulation_is_zero():
    assert he.male(OBS, OBS) == 0


def test_msle__hand_computed_value():
    assert he.msle(LOG_SIM, LOG_OBS) == approx(LN2**2)


def test_msle__symmetric_in_its_arguments():
    assert he.msle(LOG_OBS, LOG_SIM) == approx(LN2**2)


def test_msle__perfect_simulation_is_zero():
    assert he.msle(OBS, OBS) == 0


def test_h10_mhe__hand_computed_value():
    assert he.h10_mhe(LOG_SIM, LOG_OBS) == approx(LN2 / 3)


def test_h10_mhe__underprediction_is_negative():
    assert he.h10_mhe(OBS / 2, OBS) < 0


def test_h10_mhe__perfect_simulation_is_zero():
    assert he.h10_mhe(OBS, OBS) == 0


def test_h10_mahe__hand_computed_value():
    assert he.h10_mahe(LOG_SIM, LOG_OBS) == approx(LN2)


def test_h10_mahe__symmetric_in_its_arguments():
    assert he.h10_mahe(LOG_OBS, LOG_SIM) == approx(LN2)


def test_h10_mahe__drops_nan_rows():
    with pytest.warns(UserWarning, match="NaN"):
        result = he.h10_mahe(*with_nan_row(LOG_SIM, LOG_OBS))
    assert result == approx(LN2)


def test_h10_rmshe__hand_computed_value():
    assert he.h10_rmshe(LOG_SIM, LOG_OBS) == approx(LN2)


def test_h10_rmshe__unequal_errors_exceed_mean_absolute_error():
    assert he.h10_rmshe(SIM, OBS) > he.h10_mahe(SIM, OBS)


def test_h10_rmshe__perfect_simulation_is_zero():
    assert he.h10_rmshe(OBS, OBS) == 0


# mean_var: variance of the log-ratios


def test_mean_var__hand_computed_value():
    assert he.mean_var(LOG_SIM, LOG_OBS) == approx(LN2**2 * 8 / 9)


def test_mean_var__constant_log_ratio_is_zero():
    assert he.mean_var(2 * (OBS + 1) - 1, OBS) == approx(0.0)


def test_mean_var__symmetric_in_its_arguments():
    assert he.mean_var(LOG_OBS, LOG_SIM) == approx(LN2**2 * 8 / 9)
