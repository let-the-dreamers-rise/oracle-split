"""Unit tests for a selection of HydroErr metrics.

Expected values are worked out by hand from SIM and OBS. Where the code and the docstring
disagree, the tests pin what the code currently does and say so in a comment.
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

# S/O = 2, 1.5, 0.5 and S-O = 1, 2, -3
SIM = np.array([2.0, 6.0, 3.0])
OBS = np.array([1.0, 4.0, 6.0])

# log1p(S) - log1p(O), element by element
LOG_DIFF = np.log([3 / 2, 7 / 5, 4 / 7])

# Pearson r of SIM and OBS: 33 / sqrt(78 * 114)
R = 33 / np.sqrt(78 * 114)


def with_row(sim_value, obs_value):
    """Return SIM and OBS with one extra row inserted in the middle."""
    return np.insert(SIM, 1, sim_value), np.insert(OBS, 1, obs_value)


# acc


def test_acc__known_value():
    assert he.acc(SIM, OBS) == pytest.approx(R * 2 / 3)


def test_acc__identical_series():
    assert he.acc(OBS, OBS) == pytest.approx(2 / 3)


def test_acc__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.acc(sim, obs)
    assert value == pytest.approx(R * 2 / 3)


def test_acc__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.acc(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(R * 2 / 3)


def test_acc__unchanged_by_constant_offset():
    assert he.acc(SIM + 10, OBS) == pytest.approx(he.acc(SIM, OBS))


def test_acc__sign_flips_for_mirrored_simulation():
    assert he.acc(-SIM, OBS) == pytest.approx(-he.acc(SIM, OBS))


# h1_mhe


def test_h1_mhe__known_value():
    assert he.h1_mhe(SIM, OBS) == pytest.approx(1 / 3)


def test_h1_mhe__identical_series():
    assert he.h1_mhe(OBS, OBS) == pytest.approx(0)


def test_h1_mhe__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.h1_mhe(sim, obs)
    assert value == pytest.approx(1 / 3)


def test_h1_mhe__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.h1_mhe(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(1 / 3)


def test_h1_mhe__negative_when_underpredicting():
    assert he.h1_mhe(OBS / 2, OBS) == pytest.approx(-0.5)


def test_h1_mhe__relative_to_observed_not_simulated():
    assert he.h1_mhe([2.0], [1.0]) == pytest.approx(1)
    assert he.h1_mhe([1.0], [2.0]) == pytest.approx(-0.5)


# h7_mhe


def test_h7_mhe__known_value():
    assert he.h7_mhe(SIM, OBS) == pytest.approx(2 / 3)


def test_h7_mhe__identical_series():
    assert he.h7_mhe(OBS, OBS) == pytest.approx(0)


def test_h7_mhe__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.h7_mhe(sim, obs)
    assert value == pytest.approx(2 / 3)


def test_h7_mhe__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.h7_mhe(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(2 / 3)


def test_h7_mhe__unchanged_by_common_scaling():
    assert he.h7_mhe(SIM * 7, OBS * 7) == pytest.approx(he.h7_mhe(SIM, OBS))


def test_h7_mhe__uniform_underprediction():
    # Every S/O is 0.5, so each h is (0.5 - 1) / 0.5
    assert he.h7_mhe(OBS / 2, OBS) == pytest.approx(-1)


# h7_mahe


def test_h7_mahe__known_value():
    assert he.h7_mahe(SIM, OBS) == pytest.approx(4 / 3)


def test_h7_mahe__identical_series():
    assert he.h7_mahe(OBS, OBS) == pytest.approx(0)


def test_h7_mahe__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.h7_mahe(sim, obs)
    assert value == pytest.approx(4 / 3)


def test_h7_mahe__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.h7_mahe(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(4 / 3)


def test_h7_mahe__unchanged_by_common_scaling():
    assert he.h7_mahe(SIM * 7, OBS * 7) == pytest.approx(he.h7_mahe(SIM, OBS))


def test_h7_mahe__uniform_underprediction():
    # Every S/O is 0.5, so each h is (0.5 - 1) / 0.5
    assert he.h7_mahe(OBS / 2, OBS) == pytest.approx(1)


# h7_rmshe


def test_h7_rmshe__known_value():
    assert he.h7_rmshe(SIM, OBS) == pytest.approx(np.sqrt(2))


def test_h7_rmshe__identical_series():
    assert he.h7_rmshe(OBS, OBS) == pytest.approx(0)


def test_h7_rmshe__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.h7_rmshe(sim, obs)
    assert value == pytest.approx(np.sqrt(2))


def test_h7_rmshe__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.h7_rmshe(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(np.sqrt(2))


def test_h7_rmshe__unchanged_by_common_scaling():
    assert he.h7_rmshe(SIM * 7, OBS * 7) == pytest.approx(he.h7_rmshe(SIM, OBS))


def test_h7_rmshe__uniform_underprediction():
    # Every S/O is 0.5, so each h is (0.5 - 1) / 0.5
    assert he.h7_rmshe(OBS / 2, OBS) == pytest.approx(1)


# h8_mhe


def test_h8_mhe__known_value():
    assert he.h8_mhe(SIM, OBS) == pytest.approx(1 / 6)


def test_h8_mhe__identical_series():
    assert he.h8_mhe(OBS, OBS) == pytest.approx(0)


def test_h8_mhe__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.h8_mhe(sim, obs)
    assert value == pytest.approx(1 / 6)


def test_h8_mhe__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.h8_mhe(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(1 / 6)


def test_h8_mhe__unchanged_by_common_scaling():
    assert he.h8_mhe(SIM * 7, OBS * 7) == pytest.approx(he.h8_mhe(SIM, OBS))


def test_h8_mhe__uniform_underprediction():
    # Every S/O is 0.5, so each h is (0.5 - 1) / 0.5
    assert he.h8_mhe(OBS / 2, OBS) == pytest.approx(-1)


# h8_mahe


def test_h8_mahe__known_value():
    assert he.h8_mahe(SIM, OBS) == pytest.approx(1 / 3)


def test_h8_mahe__identical_series():
    assert he.h8_mahe(OBS, OBS) == pytest.approx(0)


def test_h8_mahe__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.h8_mahe(sim, obs)
    assert value == pytest.approx(1 / 3)


def test_h8_mahe__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.h8_mahe(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(1 / 3)


def test_h8_mahe__unchanged_by_common_scaling():
    assert he.h8_mahe(SIM * 7, OBS * 7) == pytest.approx(he.h8_mahe(SIM, OBS))


def test_h8_mahe__uniform_underprediction():
    # Every S/O is 0.5, so each h is (0.5 - 1) / 0.5
    assert he.h8_mahe(OBS / 2, OBS) == pytest.approx(1)


# h8_rmshe


def test_h8_rmshe__known_value():
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(np.sqrt(0.125))


def test_h8_rmshe__identical_series():
    assert he.h8_rmshe(OBS, OBS) == pytest.approx(0)


def test_h8_rmshe__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.h8_rmshe(sim, obs)
    assert value == pytest.approx(np.sqrt(0.125))


def test_h8_rmshe__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.h8_rmshe(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(np.sqrt(0.125))


def test_h8_rmshe__unchanged_by_common_scaling():
    assert he.h8_rmshe(SIM * 7, OBS * 7) == pytest.approx(he.h8_rmshe(SIM, OBS))


def test_h8_rmshe__uniform_underprediction():
    # Every S/O is 0.5, so each h is (0.5 - 1) / 0.5
    assert he.h8_rmshe(OBS / 2, OBS) == pytest.approx(1)


# h10_mhe


def test_h10_mhe__known_value():
    assert he.h10_mhe(SIM, OBS) == pytest.approx(np.mean(LOG_DIFF))


def test_h10_mhe__identical_series():
    assert he.h10_mhe(OBS, OBS) == pytest.approx(0)


def test_h10_mhe__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.h10_mhe(sim, obs)
    assert value == pytest.approx(np.mean(LOG_DIFF))


def test_h10_mhe__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.h10_mhe(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(np.mean(LOG_DIFF))


def test_h10_mhe__antisymmetric_in_arguments():
    assert he.h10_mhe(OBS, SIM) == pytest.approx(-he.h10_mhe(SIM, OBS))


def test_h10_mhe__uses_log1p_so_zeros_are_finite():
    # The docstring says ln(S/O), which would not be finite here
    assert he.h10_mhe([0.0], [1.0]) == pytest.approx(-np.log(2))


# h10_mahe


def test_h10_mahe__known_value():
    assert he.h10_mahe(SIM, OBS) == pytest.approx(np.mean(np.abs(LOG_DIFF)))


def test_h10_mahe__identical_series():
    assert he.h10_mahe(OBS, OBS) == pytest.approx(0)


def test_h10_mahe__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.h10_mahe(sim, obs)
    assert value == pytest.approx(np.mean(np.abs(LOG_DIFF)))


def test_h10_mahe__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.h10_mahe(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(np.mean(np.abs(LOG_DIFF)))


def test_h10_mahe__symmetric_in_arguments():
    assert he.h10_mahe(OBS, SIM) == pytest.approx(he.h10_mahe(SIM, OBS))


def test_h10_mahe__errors_do_not_cancel():
    assert he.h10_mahe([1.0, 3.0], [3.0, 1.0]) == pytest.approx(np.log(2))


# h10_rmshe


def test_h10_rmshe__known_value():
    assert he.h10_rmshe(SIM, OBS) == pytest.approx(np.sqrt(np.mean(LOG_DIFF**2)))


def test_h10_rmshe__identical_series():
    assert he.h10_rmshe(OBS, OBS) == pytest.approx(0)


def test_h10_rmshe__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.h10_rmshe(sim, obs)
    assert value == pytest.approx(np.sqrt(np.mean(LOG_DIFF**2)))


def test_h10_rmshe__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.h10_rmshe(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(np.sqrt(np.mean(LOG_DIFF**2)))


def test_h10_rmshe__symmetric_in_arguments():
    assert he.h10_rmshe(OBS, SIM) == pytest.approx(he.h10_rmshe(SIM, OBS))


def test_h10_rmshe__not_below_absolute_error():
    assert he.h10_rmshe(SIM, OBS) >= he.h10_mahe(SIM, OBS)


# male


def test_male__known_value():
    assert he.male(SIM, OBS) == pytest.approx(np.mean(np.abs(LOG_DIFF)))


def test_male__identical_series():
    assert he.male(OBS, OBS) == pytest.approx(0)


def test_male__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.male(sim, obs)
    assert value == pytest.approx(np.mean(np.abs(LOG_DIFF)))


def test_male__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.male(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(np.mean(np.abs(LOG_DIFF)))


def test_male__symmetric_in_arguments():
    assert he.male(OBS, SIM) == pytest.approx(he.male(SIM, OBS))


def test_male__uses_log1p_so_zeros_are_finite():
    assert he.male([0.0], [1.0]) == pytest.approx(np.log(2))


# mapd


def test_mapd__known_value():
    assert he.mapd(SIM, OBS) == pytest.approx(6 / 11)


def test_mapd__identical_series():
    assert he.mapd(OBS, OBS) == pytest.approx(0)


def test_mapd__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.mapd(sim, obs)
    assert value == pytest.approx(6 / 11)


def test_mapd__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.mapd(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(6 / 11)


def test_mapd__returns_fraction_not_percent():
    # The docstring formula has a factor of 100%, the code does not apply it
    assert he.mapd(2 * OBS, OBS) == pytest.approx(1)


def test_mapd__uses_absolute_observed_values():
    assert he.mapd(-SIM, -OBS) == pytest.approx(6 / 11)


# mape


def test_mape__known_value():
    assert he.mape(SIM, OBS) == pytest.approx(200 / 3)


def test_mape__identical_series():
    assert he.mape(OBS, OBS) == pytest.approx(0)


def test_mape__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.mape(sim, obs)
    assert value == pytest.approx(200 / 3)


def test_mape__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.mape(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(200 / 3)


def test_mape__returns_percent():
    assert he.mape(2 * OBS, OBS) == pytest.approx(100)


def test_mape__zero_observation_gives_inf():
    with np.errstate(divide="ignore"):
        assert he.mape([1.0], [0.0]) == np.inf


# mean_var


def test_mean_var__known_value():
    assert he.mean_var(SIM, OBS) == pytest.approx(np.var(LOG_DIFF))


def test_mean_var__identical_series():
    assert he.mean_var(OBS, OBS) == pytest.approx(0)


def test_mean_var__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.mean_var(sim, obs)
    assert value == pytest.approx(np.var(LOG_DIFF))


def test_mean_var__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.mean_var(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(np.var(LOG_DIFF))


def test_mean_var__constant_log_offset_has_no_variance():
    assert he.mean_var(2 * (OBS + 1) - 1, OBS) == pytest.approx(0)


def test_mean_var__is_variance_of_differences():
    # The docstring describes a difference of variances, which would be negative here
    sim, obs = np.array([1.0, 7.0]), np.array([7.0, 1.0])
    assert he.mean_var(sim, obs) == pytest.approx(np.log(4) ** 2)


# mle


def test_mle__known_value():
    assert he.mle(SIM, OBS) == pytest.approx(np.mean(LOG_DIFF))


def test_mle__identical_series():
    assert he.mle(OBS, OBS) == pytest.approx(0)


def test_mle__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.mle(sim, obs)
    assert value == pytest.approx(np.mean(LOG_DIFF))


def test_mle__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.mle(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(np.mean(LOG_DIFF))


def test_mle__antisymmetric_in_arguments():
    assert he.mle(OBS, SIM) == pytest.approx(-he.mle(SIM, OBS))


def test_mle__opposite_errors_cancel():
    assert he.mle([1.0, 3.0], [3.0, 1.0]) == pytest.approx(0)


# msle


def test_msle__known_value():
    assert he.msle(SIM, OBS) == pytest.approx(np.mean(LOG_DIFF**2))


def test_msle__identical_series():
    assert he.msle(OBS, OBS) == pytest.approx(0)


def test_msle__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.msle(sim, obs)
    assert value == pytest.approx(np.mean(LOG_DIFF**2))


def test_msle__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.msle(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(np.mean(LOG_DIFF**2))


def test_msle__symmetric_in_arguments():
    assert he.msle(OBS, SIM) == pytest.approx(he.msle(SIM, OBS))


def test_msle__errors_are_squared():
    assert he.msle([1.0, 3.0], [3.0, 1.0]) == pytest.approx(np.log(2) ** 2)


# nse


def test_nse__known_value():
    assert he.nse(SIM, OBS) == pytest.approx(-2 / 19)


def test_nse__identical_series():
    assert he.nse(OBS, OBS) == pytest.approx(1)


def test_nse__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.nse(sim, obs)
    assert value == pytest.approx(-2 / 19)


def test_nse__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.nse(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(-2 / 19)


def test_nse__zero_for_observed_mean_benchmark():
    assert he.nse(np.full(3, OBS.mean()), OBS) == pytest.approx(0)


def test_nse__constant_observed_gives_minus_inf():
    with np.errstate(divide="ignore"):
        assert he.nse([1.0, 2.0], [3.0, 3.0]) == -np.inf


# pearson_r


def test_pearson_r__known_value():
    assert he.pearson_r(SIM, OBS) == pytest.approx(R)


def test_pearson_r__identical_series():
    assert he.pearson_r(OBS, OBS) == pytest.approx(1)


def test_pearson_r__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.pearson_r(sim, obs)
    assert value == pytest.approx(R)


def test_pearson_r__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.pearson_r(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(R)


def test_pearson_r__unchanged_by_linear_transform():
    assert he.pearson_r(3 * SIM + 5, OBS) == pytest.approx(R)


def test_pearson_r__minus_one_for_inverse_relation():
    assert he.pearson_r(-OBS, OBS) == pytest.approx(-1)


# rmse


def test_rmse__known_value():
    assert he.rmse(SIM, OBS) == pytest.approx(np.sqrt(14 / 3))


def test_rmse__identical_series():
    assert he.rmse(OBS, OBS) == pytest.approx(0)


def test_rmse__drops_nan_row():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.rmse(sim, obs)
    assert value == pytest.approx(np.sqrt(14 / 3))


def test_rmse__drops_negative_and_zero_rows_when_asked():
    sim, obs = with_row(-0.5, 5.0)
    sim, obs = np.append(sim, 4.0), np.append(obs, 0.0)
    with pytest.warns(UserWarning):
        value = he.rmse(sim, obs, remove_neg=True, remove_zero=True)
    assert value == pytest.approx(np.sqrt(14 / 3))


def test_rmse__symmetric_in_arguments():
    assert he.rmse(OBS, SIM) == pytest.approx(he.rmse(SIM, OBS))


def test_rmse__scales_with_data_units():
    assert he.rmse(10 * SIM, 10 * OBS) == pytest.approx(10 * np.sqrt(14 / 3))


def test_rmse__rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.rmse([1.0, 2.0], [1.0])


def test_rmse__replaces_nan_when_asked():
    sim, obs = with_row(np.nan, 5.0)
    with pytest.warns(UserWarning, match="NaN"):
        value = he.rmse(sim, obs, replace_nan=5.0)
    assert value == pytest.approx(np.sqrt(14 / 4))


@pytest.mark.xfail(
    strict=True,
    reason="treat_values only replaces inf when replace_nan is also given",
)
def test_rmse__replaces_inf_without_replace_nan():
    sim, obs = with_row(np.inf, 5.0)
    with pytest.warns(UserWarning, match="Inf"):
        value = he.rmse(sim, obs, replace_inf=5.0)
    assert value == pytest.approx(np.sqrt(14 / 4))
