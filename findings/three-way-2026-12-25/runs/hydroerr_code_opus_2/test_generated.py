"""Unit tests for a selection of the metrics in HydroErr/HydroErr.py.

Expected values are worked out by hand from small inputs, or come from the docstring examples.
The ``_check_*`` helpers cover the input handling that every metric shares: each one compares the
metric on "dirty" input with the same metric on the input that should be left after cleaning.
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

NAN = np.nan
INF = np.inf

# Data used by the docstring examples.
DOC_SIM = np.array([5, 7, 9, 2, 4.5, 6.7])
DOC_OBS = np.array([4.7, 6, 10, 2.5, 4, 7])
DOC_OBS_LOG = np.array([4.7, 6, 10, 2.5, 4, 6.8])  # used by mle, male and msle

# Ratios sim / obs are 0.5, 1 and 2.
RATIO_SIM = [2, 3, 8]
RATIO_OBS = [4, 3, 4]

# log1p(sim) is 1, 2, 3 and log1p(obs) is 2, 2, 1, so the log errors are -1, 0 and 2.
LOG_SIM = np.expm1([1.0, 2.0, 3.0])
LOG_OBS = np.expm1([2.0, 2.0, 1.0])

# What is left of the "dirty" inputs below once the bad rows are gone.
CLEAN_SIM = [4.0, 9.0, 2.0, 3.0]
CLEAN_OBS = [2.0, 6.0, 4.0, 5.0]


def zero():
    return pytest.approx(0.0, abs=1e-12)


def _check_nan_and_inf_rows_dropped(metric):
    """A NaN or Inf in either array removes that row from both arrays, with a warning."""
    sim = np.array([4.0, NAN, 9.0, 7.0, INF, 2.0, 8.0, 3.0])
    obs = np.array([2.0, 3.0, 6.0, NAN, 5.0, 4.0, INF, 5.0])
    with pytest.warns(UserWarning, match="contained Inf or -Inf values and the row"):
        with pytest.warns(UserWarning, match="contained NaN values and the row"):
            result = metric(sim, obs)
    assert result == pytest.approx(metric(CLEAN_SIM, CLEAN_OBS))


def _check_nan_and_inf_replaced(metric):
    """replace_nan and replace_inf fill in their own value and keep every row."""
    sim = np.array([4.0, NAN, 9.0, INF, 2.0])
    obs = np.array([2.0, 3.0, NAN, 6.0, INF])
    sim_before, obs_before = sim.copy(), obs.copy()
    with pytest.warns(UserWarning, match="Inf values .* have been replaced"):
        with pytest.warns(UserWarning, match="NaN values .* have been replaced"):
            result = metric(sim, obs, replace_nan=1.0, replace_inf=7.0)
    assert result == pytest.approx(metric([4.0, 1.0, 9.0, 7.0, 2.0], [2.0, 3.0, 1.0, 6.0, 7.0]))
    # The caller's arrays are left alone.
    np.testing.assert_array_equal(sim, sim_before)
    np.testing.assert_array_equal(obs, obs_before)


def _check_flag_drops_rows(metric, flag, sim, obs, message):
    expected = metric(CLEAN_SIM, CLEAN_OBS)
    with pytest.warns(UserWarning, match=message):
        assert metric(sim, obs, **{flag: True}) == pytest.approx(expected)
    # The rows count when the flag is not given.
    with np.errstate(all="ignore"):
        assert metric(sim, obs) != pytest.approx(expected)


def _check_remove_neg(metric):
    _check_flag_drops_rows(
        metric,
        "remove_neg",
        [4.0, -0.5, 9.0, 5.0, 2.0, 3.0],
        [2.0, 3.0, 6.0, -0.25, 4.0, 5.0],
        r"Row\(s\) \[1 3\] contained negative values",
    )


def _check_remove_zero(metric):
    _check_flag_drops_rows(
        metric,
        "remove_zero",
        [4.0, 0.0, 9.0, 5.0, 2.0, 3.0],
        [2.0, 3.0, 6.0, 0.0, 4.0, 5.0],
        r"Row\(s\) \[1 3\] contained zero values",
    )


def _check_bad_shapes_rejected(metric):
    with pytest.raises(ValueError, match="not the same size"):
        metric([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="simulated array is not one dimensional"):
        metric([[1.0, 2.0]], [1.0, 2.0])
    with pytest.raises(ValueError, match="observed array is not one dimensional"):
        metric([1.0, 2.0], [[1.0, 2.0]])


# ---------------------------------------------------------------------------------------------
# acc
#
# The code uses sample standard deviations (ddof=1) but divides by n, so the result is Pearson's
# r times (n - 1) / n. The docstring example agrees with that, the documented range does not: it
# says that a perfect correlation gives 1. These tests record what the code does today.
# ---------------------------------------------------------------------------------------------


def test_acc__docstring_example():
    assert he.acc(DOC_SIM, DOC_OBS) == pytest.approx(0.8008994694029383)


def test_acc__hand_computed_value():
    # Pearson's r is 5 / sqrt(2 * 14), and (n - 1) / n is 2 / 3.
    assert he.acc([1, 2, 6], [1, 2, 3]) == pytest.approx(5 / np.sqrt(28) * 2 / 3)


@pytest.mark.parametrize("n", [2, 3, 10])
def test_acc__perfect_correlation_gives_n_minus_1_over_n(n):
    obs = np.arange(n, dtype=float)
    assert he.acc(obs, obs) == pytest.approx((n - 1) / n)
    assert he.acc(-obs, obs) == pytest.approx(-(n - 1) / n)


def test_acc__uncorrelated_is_zero():
    assert he.acc([1, 2, 1], [1, 2, 3]) == zero()


def test_acc__ignores_offset_and_positive_scale():
    assert he.acc(3 * DOC_SIM + 10, DOC_OBS) == pytest.approx(he.acc(DOC_SIM, DOC_OBS))


def test_acc__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.acc)


def test_acc__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.acc)


def test_acc__remove_neg():
    _check_remove_neg(he.acc)


def test_acc__remove_zero():
    _check_remove_zero(he.acc)


def test_acc__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.acc)


# ---------------------------------------------------------------------------------------------
# h1_mhe
# ---------------------------------------------------------------------------------------------


def test_h1_mhe__docstring_example():
    assert he.h1_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.002106551840594386)


def test_h1_mhe__hand_computed_value():
    # Relative errors are -1/2, 0 and 1.
    assert he.h1_mhe(RATIO_SIM, RATIO_OBS) == pytest.approx(1 / 6)


def test_h1_mhe__perfect_match_is_zero():
    assert he.h1_mhe(DOC_OBS, DOC_OBS) == zero()


def test_h1_mhe__opposite_errors_cancel():
    assert he.h1_mhe([5, 15], [10, 10]) == zero()


def test_h1_mhe__error_is_relative_to_observed():
    assert he.h1_mhe([6], [4]) == pytest.approx(0.5)
    assert he.h1_mhe([4], [6]) == pytest.approx(-1 / 3)


def test_h1_mhe__keeps_sign_of_negative_observed():
    # (-2 - -4) / -4
    assert he.h1_mhe([-2], [-4]) == pytest.approx(-0.5)


def test_h1_mhe__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.h1_mhe)


def test_h1_mhe__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.h1_mhe)


def test_h1_mhe__remove_neg():
    _check_remove_neg(he.h1_mhe)


def test_h1_mhe__remove_zero():
    _check_remove_zero(he.h1_mhe)


def test_h1_mhe__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.h1_mhe)


# ---------------------------------------------------------------------------------------------
# h7_mhe, h7_mahe, h7_rmshe
#
# The docstring formula divides each row by min(O_i, S_i). The code divides every row by the
# smallest ratio S / O of the whole series, and the docstring examples agree with the code.
# With RATIO_SIM and RATIO_OBS that smallest ratio is 0.5, so H is -1, 0 and 2.
# ---------------------------------------------------------------------------------------------


def test_h7_mhe__docstring_example():
    assert he.h7_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.0026331898007430263)


def test_h7_mhe__hand_computed_value():
    assert he.h7_mhe(RATIO_SIM, RATIO_OBS) == pytest.approx(1 / 3)


def test_h7_mhe__perfect_match_is_zero():
    assert he.h7_mhe(DOC_OBS, DOC_OBS) == zero()


def test_h7_mhe__underestimate_is_negative():
    # The only ratio is 0.5: (0.5 - 1) / 0.5
    assert he.h7_mhe([2, 3], [4, 6]) == pytest.approx(-1.0)


def test_h7_mhe__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.h7_mhe)


def test_h7_mhe__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.h7_mhe)


def test_h7_mhe__remove_neg():
    _check_remove_neg(he.h7_mhe)


def test_h7_mhe__remove_zero():
    _check_remove_zero(he.h7_mhe)


def test_h7_mhe__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.h7_mhe)


def test_h7_mahe__docstring_example():
    assert he.h7_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.14549033265788583)


def test_h7_mahe__hand_computed_value():
    assert he.h7_mahe(RATIO_SIM, RATIO_OBS) == pytest.approx(1.0)


def test_h7_mahe__perfect_match_is_zero():
    assert he.h7_mahe(DOC_OBS, DOC_OBS) == zero()


def test_h7_mahe__opposite_errors_do_not_cancel():
    # Ratios 0.5 and 1.5, so H is -1 and 1.
    assert he.h7_mahe([5, 15], [10, 10]) == pytest.approx(1.0)


def test_h7_mahe__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.h7_mahe)


def test_h7_mahe__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.h7_mahe)


def test_h7_mahe__remove_neg():
    _check_remove_neg(he.h7_mahe)


def test_h7_mahe__remove_zero():
    _check_remove_zero(he.h7_mahe)


def test_h7_mahe__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.h7_mahe)


def test_h7_rmshe__docstring_example():
    assert he.h7_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.16081964067090945)


def test_h7_rmshe__hand_computed_value():
    assert he.h7_rmshe(RATIO_SIM, RATIO_OBS) == pytest.approx(np.sqrt(5 / 3))


def test_h7_rmshe__perfect_match_is_zero():
    assert he.h7_rmshe(DOC_OBS, DOC_OBS) == zero()


def test_h7_rmshe__equal_sized_errors_give_that_size():
    assert he.h7_rmshe([2, 3], [4, 6]) == pytest.approx(1.0)


def test_h7_rmshe__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.h7_rmshe)


def test_h7_rmshe__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.h7_rmshe)


def test_h7_rmshe__remove_neg():
    _check_remove_neg(he.h7_rmshe)


def test_h7_rmshe__remove_zero():
    _check_remove_zero(he.h7_rmshe)


def test_h7_rmshe__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.h7_rmshe)


# ---------------------------------------------------------------------------------------------
# h8_mhe, h8_mahe, h8_rmshe
#
# As for H7, the code divides by the largest ratio S / O of the series and not by max(O_i, S_i).
# With RATIO_SIM and RATIO_OBS that largest ratio is 2, so H is -1/4, 0 and 1/2.
# ---------------------------------------------------------------------------------------------


def test_h8_mhe__docstring_example():
    assert he.h8_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.0018056158633666466)


def test_h8_mhe__hand_computed_value():
    assert he.h8_mhe(RATIO_SIM, RATIO_OBS) == pytest.approx(1 / 12)


def test_h8_mhe__perfect_match_is_zero():
    assert he.h8_mhe(DOC_OBS, DOC_OBS) == zero()


def test_h8_mhe__uniform_overestimate():
    # The only ratio is 2: (2 - 1) / 2
    assert he.h8_mhe([4, 6], [2, 3]) == pytest.approx(0.5)


def test_h8_mhe__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.h8_mhe)


def test_h8_mhe__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.h8_mhe)


def test_h8_mhe__remove_neg():
    _check_remove_neg(he.h8_mhe)


def test_h8_mhe__remove_zero():
    _check_remove_zero(he.h8_mhe)


def test_h8_mhe__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.h8_mhe)


def test_h8_mahe__docstring_example():
    assert he.h8_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.099764799536836)


def test_h8_mahe__hand_computed_value():
    assert he.h8_mahe(RATIO_SIM, RATIO_OBS) == pytest.approx(1 / 4)


def test_h8_mahe__perfect_match_is_zero():
    assert he.h8_mahe(DOC_OBS, DOC_OBS) == zero()


def test_h8_mahe__opposite_errors_do_not_cancel():
    # Ratios 0.5 and 1.5, so H is -1/3 and 1/3.
    assert he.h8_mahe([5, 15], [10, 10]) == pytest.approx(1 / 3)


def test_h8_mahe__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.h8_mahe)


def test_h8_mahe__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.h8_mahe)


def test_h8_mahe__remove_neg():
    _check_remove_neg(he.h8_mahe)


def test_h8_mahe__remove_zero():
    _check_remove_zero(he.h8_mahe)


def test_h8_mahe__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.h8_mahe)


def test_h8_rmshe__docstring_example():
    assert he.h8_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.11027632503148076)


def test_h8_rmshe__hand_computed_value():
    assert he.h8_rmshe(RATIO_SIM, RATIO_OBS) == pytest.approx(np.sqrt((1 / 16 + 1 / 4) / 3))


def test_h8_rmshe__perfect_match_is_zero():
    assert he.h8_rmshe(DOC_OBS, DOC_OBS) == zero()


def test_h8_rmshe__equal_sized_errors_give_that_size():
    assert he.h8_rmshe([4, 6], [2, 3]) == pytest.approx(0.5)


def test_h8_rmshe__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.h8_rmshe)


def test_h8_rmshe__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.h8_rmshe)


def test_h8_rmshe__remove_neg():
    _check_remove_neg(he.h8_rmshe)


def test_h8_rmshe__remove_zero():
    _check_remove_zero(he.h8_rmshe)


def test_h8_rmshe__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.h8_rmshe)


# ---------------------------------------------------------------------------------------------
# h10_mhe, h10_mahe, h10_rmshe
#
# The docstring formula is ln(S / O). The code uses ln((1 + S) / (1 + O)), which stays finite
# at zero, and the docstring examples agree with the code. The same holds for mle, male, msle.
# ---------------------------------------------------------------------------------------------


def test_h10_mhe__docstring_example():
    assert he.h10_mhe(DOC_SIM, DOC_OBS) == pytest.approx(-0.0012578676058971154)


def test_h10_mhe__hand_computed_value():
    assert he.h10_mhe(LOG_SIM, LOG_OBS) == pytest.approx(1 / 3)


def test_h10_mhe__perfect_match_is_zero():
    assert he.h10_mhe(DOC_OBS, DOC_OBS) == zero()


def test_h10_mhe__swapping_arrays_flips_sign():
    assert he.h10_mhe(LOG_OBS, LOG_SIM) == pytest.approx(-1 / 3)


def test_h10_mhe__finite_at_zero():
    # ln(1) - ln(4)
    assert he.h10_mhe([0], [3]) == pytest.approx(-np.log(4))


def test_h10_mhe__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.h10_mhe)


def test_h10_mhe__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.h10_mhe)


def test_h10_mhe__remove_neg():
    _check_remove_neg(he.h10_mhe)


def test_h10_mhe__remove_zero():
    _check_remove_zero(he.h10_mhe)


def test_h10_mhe__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.h10_mhe)


def test_h10_mahe__docstring_example():
    assert he.h10_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.094636, abs=1e-6)


def test_h10_mahe__hand_computed_value():
    assert he.h10_mahe(LOG_SIM, LOG_OBS) == pytest.approx(1.0)


def test_h10_mahe__perfect_match_is_zero():
    assert he.h10_mahe(DOC_OBS, DOC_OBS) == zero()


def test_h10_mahe__swapping_arrays_changes_nothing():
    assert he.h10_mahe(LOG_OBS, LOG_SIM) == pytest.approx(1.0)


def test_h10_mahe__finite_at_zero():
    assert he.h10_mahe([0], [3]) == pytest.approx(np.log(4))


def test_h10_mahe__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.h10_mahe)


def test_h10_mahe__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.h10_mahe)


def test_h10_mahe__remove_neg():
    _check_remove_neg(he.h10_mahe)


def test_h10_mahe__remove_zero():
    _check_remove_zero(he.h10_mahe)


def test_h10_mahe__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.h10_mahe)


def test_h10_rmshe__docstring_example():
    assert he.h10_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.103161, abs=1e-6)


def test_h10_rmshe__hand_computed_value():
    assert he.h10_rmshe(LOG_SIM, LOG_OBS) == pytest.approx(np.sqrt(5 / 3))


def test_h10_rmshe__perfect_match_is_zero():
    assert he.h10_rmshe(DOC_OBS, DOC_OBS) == zero()


def test_h10_rmshe__finite_at_zero():
    assert he.h10_rmshe([0], [3]) == pytest.approx(np.log(4))


def test_h10_rmshe__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.h10_rmshe)


def test_h10_rmshe__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.h10_rmshe)


def test_h10_rmshe__remove_neg():
    _check_remove_neg(he.h10_rmshe)


def test_h10_rmshe__remove_zero():
    _check_remove_zero(he.h10_rmshe)


def test_h10_rmshe__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.h10_rmshe)


# ---------------------------------------------------------------------------------------------
# mle
# ---------------------------------------------------------------------------------------------


def test_mle__docstring_example():
    assert he.mle(DOC_SIM, DOC_OBS_LOG) == pytest.approx(0.002961767058151136)


def test_mle__hand_computed_value():
    assert he.mle(LOG_SIM, LOG_OBS) == pytest.approx(1 / 3)


def test_mle__perfect_match_is_zero():
    assert he.mle(DOC_OBS, DOC_OBS) == zero()


def test_mle__sign_shows_direction_of_bias():
    # (1 + 7) / (1 + 3) = 2
    assert he.mle([7], [3]) == pytest.approx(np.log(2))
    assert he.mle([3], [7]) == pytest.approx(-np.log(2))


def test_mle__finite_at_zero():
    assert he.mle([0], [3]) == pytest.approx(-np.log(4))


def test_mle__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.mle)


def test_mle__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.mle)


def test_mle__remove_neg():
    _check_remove_neg(he.mle)


def test_mle__remove_zero():
    _check_remove_zero(he.mle)


def test_mle__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.mle)


# ---------------------------------------------------------------------------------------------
# male
# ---------------------------------------------------------------------------------------------


def test_male__docstring_example():
    assert he.male(DOC_SIM, DOC_OBS_LOG) == pytest.approx(0.090417, abs=1e-6)


def test_male__hand_computed_value():
    assert he.male(LOG_SIM, LOG_OBS) == pytest.approx(1.0)


def test_male__perfect_match_is_zero():
    assert he.male(DOC_OBS, DOC_OBS) == zero()


def test_male__opposite_errors_do_not_cancel():
    assert he.male([7, 3], [3, 7]) == pytest.approx(np.log(2))


def test_male__finite_at_zero():
    assert he.male([0], [3]) == pytest.approx(np.log(4))


def test_male__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.male)


def test_male__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.male)


def test_male__remove_neg():
    _check_remove_neg(he.male)


def test_male__remove_zero():
    _check_remove_zero(he.male)


def test_male__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.male)


# ---------------------------------------------------------------------------------------------
# msle
# ---------------------------------------------------------------------------------------------


def test_msle__docstring_example():
    assert he.msle(DOC_SIM, DOC_OBS_LOG) == pytest.approx(0.010426, abs=1e-6)


def test_msle__hand_computed_value():
    assert he.msle(LOG_SIM, LOG_OBS) == pytest.approx(5 / 3)


def test_msle__perfect_match_is_zero():
    assert he.msle(DOC_OBS, DOC_OBS) == zero()


def test_msle__swapping_arrays_changes_nothing():
    assert he.msle(LOG_OBS, LOG_SIM) == pytest.approx(5 / 3)


def test_msle__finite_at_zero():
    assert he.msle([0], [3]) == pytest.approx(np.log(4) ** 2)


def test_msle__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.msle)


def test_msle__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.msle)


def test_msle__remove_neg():
    _check_remove_neg(he.msle)


def test_msle__remove_zero():
    _check_remove_zero(he.msle)


def test_msle__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.msle)


# ---------------------------------------------------------------------------------------------
# mapd
#
# The docstring formula has a factor of 100%, the code and the docstring example return a
# fraction. mape, by contrast, does return a percentage.
# ---------------------------------------------------------------------------------------------


def test_mapd__docstring_example():
    assert he.mapd(DOC_SIM, DOC_OBS) == pytest.approx(0.10526315789473682)


def test_mapd__hand_computed_value_is_a_fraction():
    # (2 + 0 + 4) / (4 + 3 + 4)
    assert he.mapd(RATIO_SIM, RATIO_OBS) == pytest.approx(6 / 11)


def test_mapd__perfect_match_is_zero():
    assert he.mapd(DOC_OBS, DOC_OBS) == zero()


def test_mapd__uses_absolute_observed_values():
    # (1 + 2) / (2 + 4)
    assert he.mapd([1, -2], [2, -4]) == pytest.approx(0.5)


def test_mapd__single_zero_observation_is_fine():
    # Unlike mape, only the sum of the observations has to be non-zero.
    assert he.mapd([1, 4], [0, 4]) == pytest.approx(0.25)


def test_mapd__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.mapd)


def test_mapd__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.mapd)


def test_mapd__remove_neg():
    _check_remove_neg(he.mapd)


def test_mapd__remove_zero():
    _check_remove_zero(he.mapd)


def test_mapd__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.mapd)


# ---------------------------------------------------------------------------------------------
# mape
# ---------------------------------------------------------------------------------------------


def test_mape__docstring_example():
    assert he.mape(DOC_SIM, DOC_OBS) == pytest.approx(11.639226612630866)


def test_mape__hand_computed_value_is_a_percentage():
    # 100 / 3 * (1/2 + 0 + 1)
    assert he.mape(RATIO_SIM, RATIO_OBS) == pytest.approx(50.0)


def test_mape__perfect_match_is_zero():
    assert he.mape(DOC_OBS, DOC_OBS) == zero()


def test_mape__error_is_relative_to_observed():
    assert he.mape([6], [4]) == pytest.approx(50.0)
    assert he.mape([4], [6]) == pytest.approx(100 / 3)


def test_mape__negative_observed_gives_positive_error():
    assert he.mape([-2], [-4]) == pytest.approx(50.0)


def test_mape__zero_observed_is_infinite():
    with np.errstate(divide="ignore"):
        assert he.mape([1, 2], [0, 2]) == INF


def test_mape__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.mape)


def test_mape__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.mape)


def test_mape__remove_neg():
    _check_remove_neg(he.mape)


def test_mape__remove_zero():
    _check_remove_zero(he.mape)


def test_mape__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.mape)


# ---------------------------------------------------------------------------------------------
# mean_var
#
# The docstring formula is a difference of two variances, var(ln O) - var(ln S). The code (and
# the docstring example) is the variance of the differences, var(ln(1 + O) - ln(1 + S)).
# ---------------------------------------------------------------------------------------------


def test_mean_var__docstring_example():
    assert he.mean_var(DOC_SIM, DOC_OBS) == pytest.approx(0.010641, abs=1e-6)


def test_mean_var__hand_computed_value():
    # Population variance of 1, 0 and -2: 5/3 - (1/3)^2
    assert he.mean_var(LOG_SIM, LOG_OBS) == pytest.approx(14 / 9)


def test_mean_var__perfect_match_is_zero():
    assert he.mean_var(DOC_OBS, DOC_OBS) == zero()


def test_mean_var__constant_log_offset_is_zero():
    sim = np.expm1(np.log1p(DOC_OBS) + 0.7)
    assert he.mean_var(sim, DOC_OBS) == zero()


def test_mean_var__is_variance_of_differences():
    # Both log series have the same variance, so a difference of variances would be 0.
    sim, obs = np.expm1([3.0, 2.0, 1.0]), np.expm1([1.0, 2.0, 3.0])
    assert he.mean_var(sim, obs) == pytest.approx(8 / 3)


def test_mean_var__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.mean_var)


def test_mean_var__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.mean_var)


def test_mean_var__remove_neg():
    _check_remove_neg(he.mean_var)


def test_mean_var__remove_zero():
    _check_remove_zero(he.mean_var)


def test_mean_var__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.mean_var)


# ---------------------------------------------------------------------------------------------
# nse
# ---------------------------------------------------------------------------------------------


def test_nse__docstring_example():
    assert he.nse(DOC_SIM, DOC_OBS) == pytest.approx(0.922093023255814)


def test_nse__perfect_match_is_one():
    assert he.nse(DOC_OBS, DOC_OBS) == pytest.approx(1.0)


def test_nse__predicting_the_observed_mean_is_zero():
    assert he.nse([2, 2, 2], [1, 2, 3]) == zero()


def test_nse__worse_than_the_mean_is_negative():
    # 1 - 8 / 2
    assert he.nse([3, 2, 1], [1, 2, 3]) == pytest.approx(-3.0)


def test_nse__denominator_uses_observed_not_simulated():
    assert he.nse([1, 2, 6], [1, 2, 3]) == pytest.approx(1 - 9 / 2)
    assert he.nse([1, 2, 3], [1, 2, 6]) == pytest.approx(1 - 9 / 14)


def test_nse__constant_observed_is_minus_infinity():
    with np.errstate(divide="ignore"):
        assert he.nse([1, 2, 3], [2, 2, 2]) == -INF


def test_nse__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.nse)


def test_nse__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.nse)


def test_nse__remove_neg():
    _check_remove_neg(he.nse)


def test_nse__remove_zero():
    _check_remove_zero(he.nse)


def test_nse__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.nse)


# ---------------------------------------------------------------------------------------------
# pearson_r
# ---------------------------------------------------------------------------------------------


def test_pearson_r__docstring_example():
    assert he.pearson_r(DOC_SIM, DOC_OBS) == pytest.approx(0.9610793632835262)


def test_pearson_r__hand_computed_value():
    # Sum of products 5, sums of squares 2 and 14.
    assert he.pearson_r([1, 2, 6], [1, 2, 3]) == pytest.approx(5 / np.sqrt(28))


def test_pearson_r__linear_relation_is_plus_or_minus_one():
    assert he.pearson_r(3 * DOC_OBS + 10, DOC_OBS) == pytest.approx(1.0)
    assert he.pearson_r(-3 * DOC_OBS + 10, DOC_OBS) == pytest.approx(-1.0)


def test_pearson_r__uncorrelated_is_zero():
    assert he.pearson_r([1, 2, 1], [1, 2, 3]) == zero()


def test_pearson_r__matches_numpy_corrcoef():
    rng = np.random.default_rng(0)
    obs = rng.normal(size=50)
    sim = 0.5 * obs + rng.normal(size=50)
    assert he.pearson_r(sim, obs) == pytest.approx(np.corrcoef(sim, obs)[0, 1])


def test_pearson_r__constant_series_is_nan():
    with np.errstate(invalid="ignore"):
        assert np.isnan(he.pearson_r([2, 2, 2], [1, 2, 3]))


def test_pearson_r__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.pearson_r)


def test_pearson_r__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.pearson_r)


def test_pearson_r__remove_neg():
    _check_remove_neg(he.pearson_r)


def test_pearson_r__remove_zero():
    _check_remove_zero(he.pearson_r)


def test_pearson_r__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.pearson_r)


# ---------------------------------------------------------------------------------------------
# rmse
# ---------------------------------------------------------------------------------------------


def test_rmse__docstring_example():
    assert he.rmse(DOC_SIM, DOC_OBS) == pytest.approx(0.668331255192114)


def test_rmse__hand_computed_value():
    # Errors are -1, 0 and -2.
    assert he.rmse([1, 2, 3], [2, 2, 5]) == pytest.approx(np.sqrt(5 / 3))


def test_rmse__perfect_match_is_zero():
    assert he.rmse(DOC_OBS, DOC_OBS) == zero()


def test_rmse__constant_offset_gives_its_size():
    assert he.rmse(DOC_OBS - 2.5, DOC_OBS) == pytest.approx(2.5)


def test_rmse__opposite_errors_do_not_cancel():
    assert he.rmse([7, 13], [10, 10]) == pytest.approx(3.0)


def test_rmse__nan_and_inf_rows_dropped():
    _check_nan_and_inf_rows_dropped(he.rmse)


def test_rmse__replace_nan_and_inf():
    _check_nan_and_inf_replaced(he.rmse)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.xfail(
    strict=True,
    reason="treat_values tests replace_nan where it should test replace_inf, so replace_inf "
    "given on its own is ignored and the row is dropped (shared by every metric)",
)
def test_rmse__replace_inf_works_without_replace_nan():
    # Replaced: errors are -1, -4 and -1. Dropped instead: the result is 1.
    assert he.rmse([1.0, INF, 3.0], [2.0, 4.0, 4.0], replace_inf=0.0) == pytest.approx(np.sqrt(6))


def test_rmse__remove_neg():
    _check_remove_neg(he.rmse)


def test_rmse__remove_zero():
    _check_remove_zero(he.rmse)


def test_rmse__bad_shapes_rejected():
    _check_bad_shapes_rejected(he.rmse)
