"""Unit tests for a selection of metrics in ``HydroErr/HydroErr.py``.

Every expected value comes from the formula or range in the function's docstring, or from a
mathematical identity, and is worked out in the comment next to it. The example outputs in the
docstrings and the values in ``tests/`` are not used, because they may come from the code itself.
"""

import math

import numpy as np
import pytest

import HydroErr.HydroErr as he

# Two pairs that make the relative errors easy to work out by hand:
#   first pair:  S > O, S - O = 1,  O = 2, min = 2, max = 3
#   second pair: S < O, S - O = -3, O = 4, min = 1, max = 4
SIM = np.array([3.0, 1.0])
OBS = np.array([2.0, 4.0])

# ln(S/O) = ln(e/1) = 1 and ln(S/O) = ln(1/e^3) = -3
SIM_LOG = np.array([math.e, 1.0])
OBS_LOG = np.array([1.0, math.e**3])

# Positive series without special structure, for tests of identities.
SIM_ANY = np.array([1.5, 4.0, 2.5, 8.0])
OBS_ANY = np.array([2.0, 3.0, 5.0, 7.0])


# --------------------------------------------------------------------------------------------
# acc
# --------------------------------------------------------------------------------------------


def test_acc__perfect_correlation_is_one() -> None:
    # Documented range: "1 indicates perfect correlation". S = 2 * O + 1 is perfectly correlated.
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    assert he.acc(2 * obs + 1, obs) == pytest.approx(1.0)


def test_acc__perfect_negative_correlation_is_minus_one() -> None:
    # Documented range: "-1 indicates perfect negative correlation".
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    assert he.acc(-obs, obs) == pytest.approx(-1.0)


def test_acc__uncorrelated_anomalies_give_zero() -> None:
    # Formula: anomalies (1, -2, 1) and (-1, 0, 1) have the sum of products -1 + 0 + 1 = 0.
    assert he.acc(np.array([1.0, -2.0, 1.0]), np.array([-1.0, 0.0, 1.0])) == pytest.approx(0.0)


def test_acc__scales_with_covariance_of_anomalies() -> None:
    # Formula: [1, 3, 2] and [1, 2, 3] have equal sigmas and n, so the ratio of the two ACC values
    # is the ratio of the sums of products: ((-1)(-1) + (1)(0) + (0)(1)) / (1 + 0 + 1) = 1/2.
    # The ratio does not depend on whether sigma is the sample or the population deviation.
    obs = np.array([1.0, 2.0, 3.0])
    ratio = he.acc(np.array([1.0, 3.0, 2.0]), obs) / he.acc(obs, obs)
    assert ratio == pytest.approx(0.5)


def test_acc__unchanged_by_offset_and_positive_scale() -> None:
    # Identity: S -> a * S + b with a > 0 multiplies the numerator and sigma_s by a.
    expected = he.acc(SIM_ANY, OBS_ANY)
    assert he.acc(10 * SIM_ANY - 7, OBS_ANY) == pytest.approx(expected)


def test_acc__nan_row_is_removed_from_both_arrays() -> None:
    # Documented for replace_nan=None: the i-th value of both arrays is removed first.
    expected = he.acc(SIM_ANY, OBS_ANY)
    with pytest.warns(UserWarning, match="NaN"):
        result = he.acc(np.append(SIM_ANY, np.nan), np.append(OBS_ANY, 100.0))
    assert result == pytest.approx(expected)


# --------------------------------------------------------------------------------------------
# h1_mhe
# --------------------------------------------------------------------------------------------


def test_h1_mhe__hand_computed_value() -> None:
    # Formula: ((3 - 2) / 2 + (1 - 4) / 4) / 2 = (1/2 - 3/4) / 2 = -1/8
    assert he.h1_mhe(SIM, OBS) == pytest.approx(-0.125)


def test_h1_mhe__perfect_match_is_zero() -> None:
    # Formula: every S_i - O_i is 0.
    assert he.h1_mhe(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_h1_mhe__constant_ratio_gives_ratio_minus_one() -> None:
    # Identity: S = k * O gives (k * O - O) / O = k - 1 in every row; k = 3 gives 2.
    assert he.h1_mhe(3 * OBS_ANY, OBS_ANY) == pytest.approx(2.0)


def test_h1_mhe__normalised_by_observed_not_simulated() -> None:
    # Formula: (4 - 2) / 2 = 1, and with the arguments swapped (2 - 4) / 4 = -1/2.
    assert he.h1_mhe(np.array([4.0]), np.array([2.0])) == pytest.approx(1.0)
    assert he.h1_mhe(np.array([2.0]), np.array([4.0])) == pytest.approx(-0.5)


def test_h1_mhe__remove_zero_drops_row_with_zero_observation() -> None:
    # Documented for remove_zero: the row (5, 0) is removed, which leaves the -1/8 worked out in
    # test_h1_mhe__hand_computed_value.
    with pytest.warns(UserWarning, match="zero"):
        result = he.h1_mhe(np.append(SIM, 5.0), np.append(OBS, 0.0), remove_zero=True)
    assert result == pytest.approx(-0.125)


# --------------------------------------------------------------------------------------------
# h7_mhe, h7_mahe, h7_rmshe: H7 = (S - O) / min(O, S)
# For SIM and OBS: H7 = 1/2 and -3/1 = -3
# --------------------------------------------------------------------------------------------


def test_h7_mhe__hand_computed_value() -> None:
    # Formula: (1/2 - 3) / 2 = -5/4
    assert he.h7_mhe(SIM, OBS) == pytest.approx(-1.25)


def test_h7_mhe__overestimate_divides_by_observed() -> None:
    # Formula: S = 6 > O = 2, so min(O, S) = O and H7 = (6 - 2) / 2 = 2
    assert he.h7_mhe(np.array([6.0]), np.array([2.0])) == pytest.approx(2.0)


def test_h7_mhe__underestimate_divides_by_simulated() -> None:
    # Formula: S = 2 < O = 6, so min(O, S) = S and H7 = (2 - 6) / 2 = -2
    assert he.h7_mhe(np.array([2.0]), np.array([6.0])) == pytest.approx(-2.0)


def test_h7_mhe__swapping_arguments_flips_sign() -> None:
    # Identity: min(O, S) is symmetric and S - O is antisymmetric, so H7(O, S) = -H7(S, O).
    assert he.h7_mhe(OBS_ANY, SIM_ANY) == pytest.approx(-he.h7_mhe(SIM_ANY, OBS_ANY))


def test_h7_mhe__perfect_match_is_zero() -> None:
    # Formula: every S_i - O_i is 0.
    assert he.h7_mhe(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_h7_mhe__remove_neg_drops_negative_row() -> None:
    # Documented for remove_neg: the row (-1, 3) is removed before the computation.
    expected = he.h7_mhe(SIM_ANY, OBS_ANY)
    with pytest.warns(UserWarning, match="negative"):
        result = he.h7_mhe(np.append(SIM_ANY, -1.0), np.append(OBS_ANY, 3.0), remove_neg=True)
    assert result == pytest.approx(expected)


def test_h7_mahe__hand_computed_value() -> None:
    # Formula: (|1/2| + |-3|) / 2 = 7/4
    assert he.h7_mahe(SIM, OBS) == pytest.approx(1.75)


def test_h7_mahe__constant_overestimate() -> None:
    # Identity: S = 3 * O gives |3 * O - O| / O = 2 in every row.
    assert he.h7_mahe(3 * OBS_ANY, OBS_ANY) == pytest.approx(2.0)


def test_h7_mahe__symmetric_in_arguments() -> None:
    # Identity: |S - O| and min(O, S) are both symmetric.
    assert he.h7_mahe(OBS_ANY, SIM_ANY) == pytest.approx(he.h7_mahe(SIM_ANY, OBS_ANY))


def test_h7_mahe__perfect_match_is_zero() -> None:
    # Formula: every S_i - O_i is 0.
    assert he.h7_mahe(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_h7_mahe__nan_row_is_removed_from_both_arrays() -> None:
    # Documented for replace_nan=None: the i-th value of both arrays is removed first.
    expected = he.h7_mahe(SIM_ANY, OBS_ANY)
    with pytest.warns(UserWarning, match="NaN"):
        result = he.h7_mahe(np.append(SIM_ANY, 100.0), np.append(OBS_ANY, np.nan))
    assert result == pytest.approx(expected)


def test_h7_rmshe__hand_computed_value() -> None:
    # Formula: sqrt(((1/2)^2 + (-3)^2) / 2) = sqrt(9.25 / 2) = sqrt(4.625)
    assert he.h7_rmshe(SIM, OBS) == pytest.approx(math.sqrt(4.625))


def test_h7_rmshe__constant_underestimate() -> None:
    # Identity: S = O / 3 gives |O / 3 - O| / (O / 3) = 2 in every row, so the RMS is 2.
    assert he.h7_rmshe(OBS_ANY / 3, OBS_ANY) == pytest.approx(2.0)


def test_h7_rmshe__symmetric_in_arguments() -> None:
    # Identity: (S - O)^2 and min(O, S) are both symmetric.
    assert he.h7_rmshe(OBS_ANY, SIM_ANY) == pytest.approx(he.h7_rmshe(SIM_ANY, OBS_ANY))


def test_h7_rmshe__perfect_match_is_zero() -> None:
    # Formula: every S_i - O_i is 0.
    assert he.h7_rmshe(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_h7_rmshe__at_least_mean_absolute_error() -> None:
    # Identity: root mean square >= mean of absolute values (Jensen's inequality), and it is
    # strict here because the relative errors differ in size.
    assert he.h7_rmshe(SIM_ANY, OBS_ANY) > he.h7_mahe(SIM_ANY, OBS_ANY)


# --------------------------------------------------------------------------------------------
# h8_mhe, h8_mahe, h8_rmshe: H8 = (S - O) / max(O, S)
# For SIM and OBS: H8 = 1/3 and -3/4
# --------------------------------------------------------------------------------------------


def test_h8_mhe__hand_computed_value() -> None:
    # Formula: (1/3 - 3/4) / 2 = -5/24
    assert he.h8_mhe(SIM, OBS) == pytest.approx(-5 / 24)


def test_h8_mhe__overestimate_divides_by_simulated() -> None:
    # Formula: S = 8 > O = 2, so max(O, S) = S and H8 = (8 - 2) / 8 = 3/4
    assert he.h8_mhe(np.array([8.0]), np.array([2.0])) == pytest.approx(0.75)


def test_h8_mhe__underestimate_divides_by_observed() -> None:
    # Formula: S = 2 < O = 8, so max(O, S) = O and H8 = (2 - 8) / 8 = -3/4
    assert he.h8_mhe(np.array([2.0]), np.array([8.0])) == pytest.approx(-0.75)


def test_h8_mhe__swapping_arguments_flips_sign() -> None:
    # Identity: max(O, S) is symmetric and S - O is antisymmetric, so H8(O, S) = -H8(S, O).
    assert he.h8_mhe(OBS_ANY, SIM_ANY) == pytest.approx(-he.h8_mhe(SIM_ANY, OBS_ANY))


def test_h8_mhe__perfect_match_is_zero() -> None:
    # Formula: every S_i - O_i is 0.
    assert he.h8_mhe(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_h8_mhe__nan_row_is_removed_from_both_arrays() -> None:
    # Documented for replace_nan=None: the i-th value of both arrays is removed first.
    expected = he.h8_mhe(SIM_ANY, OBS_ANY)
    with pytest.warns(UserWarning, match="NaN"):
        result = he.h8_mhe(np.append(SIM_ANY, np.nan), np.append(OBS_ANY, 100.0))
    assert result == pytest.approx(expected)


def test_h8_mahe__hand_computed_value() -> None:
    # Formula: (|1/3| + |-3/4|) / 2 = 13/24
    assert he.h8_mahe(SIM, OBS) == pytest.approx(13 / 24)


def test_h8_mahe__constant_overestimate() -> None:
    # Identity: S = 4 * O gives |4 * O - O| / (4 * O) = 3/4 in every row.
    assert he.h8_mahe(4 * OBS_ANY, OBS_ANY) == pytest.approx(0.75)


def test_h8_mahe__below_one_for_positive_data() -> None:
    # Identity: for S, O > 0, |S - O| < max(O, S), so every |H8| is below 1.
    sim = np.array([1000.0, 0.001, 50.0])
    obs = np.array([0.001, 1000.0, 1.0])
    assert 0 < he.h8_mahe(sim, obs) < 1


def test_h8_mahe__symmetric_in_arguments() -> None:
    # Identity: |S - O| and max(O, S) are both symmetric.
    assert he.h8_mahe(OBS_ANY, SIM_ANY) == pytest.approx(he.h8_mahe(SIM_ANY, OBS_ANY))


def test_h8_mahe__perfect_match_is_zero() -> None:
    # Formula: every S_i - O_i is 0.
    assert he.h8_mahe(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_h8_rmshe__hand_computed_value() -> None:
    # Formula: sqrt(((1/3)^2 + (-3/4)^2) / 2) = sqrt((16/144 + 81/144) / 2) = sqrt(97/288)
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(math.sqrt(97 / 288))


def test_h8_rmshe__constant_underestimate() -> None:
    # Identity: S = O / 4 gives |O / 4 - O| / O = 3/4 in every row, so the RMS is 3/4.
    assert he.h8_rmshe(OBS_ANY / 4, OBS_ANY) == pytest.approx(0.75)


def test_h8_rmshe__symmetric_in_arguments() -> None:
    # Identity: (S - O)^2 and max(O, S) are both symmetric.
    assert he.h8_rmshe(OBS_ANY, SIM_ANY) == pytest.approx(he.h8_rmshe(SIM_ANY, OBS_ANY))


def test_h8_rmshe__perfect_match_is_zero() -> None:
    # Formula: every S_i - O_i is 0.
    assert he.h8_rmshe(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_h8_rmshe__remove_zero_drops_row_with_zero() -> None:
    # Documented for remove_zero: the row (0, 3) is removed before the computation.
    expected = he.h8_rmshe(SIM_ANY, OBS_ANY)
    with pytest.warns(UserWarning, match="zero"):
        result = he.h8_rmshe(np.append(SIM_ANY, 0.0), np.append(OBS_ANY, 3.0), remove_zero=True)
    assert result == pytest.approx(expected)


# --------------------------------------------------------------------------------------------
# h10_mhe, h10_mahe, h10_rmshe: H10 = ln(S / O)
# For SIM_LOG and OBS_LOG: H10 = 1 and -3
# --------------------------------------------------------------------------------------------


def test_h10_mhe__hand_computed_value() -> None:
    # Formula: (1 - 3) / 2 = -1
    assert he.h10_mhe(SIM_LOG, OBS_LOG) == pytest.approx(-1.0)


def test_h10_mhe__constant_ratio_gives_log_of_ratio() -> None:
    # Identity: S = 2 * O gives ln(2) in every row.
    assert he.h10_mhe(2 * OBS_ANY, OBS_ANY) == pytest.approx(math.log(2))


def test_h10_mhe__swapping_arguments_flips_sign() -> None:
    # Identity: ln(O / S) = -ln(S / O)
    assert he.h10_mhe(OBS_ANY, SIM_ANY) == pytest.approx(-he.h10_mhe(SIM_ANY, OBS_ANY))


def test_h10_mhe__perfect_match_is_zero() -> None:
    # Formula: ln(1) = 0 in every row.
    assert he.h10_mhe(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_h10_mhe__remove_zero_drops_row_with_zero() -> None:
    # Documented for remove_zero: the row (0, 3) is removed before the computation.
    expected = he.h10_mhe(SIM_ANY, OBS_ANY)
    with pytest.warns(UserWarning, match="zero"):
        result = he.h10_mhe(np.append(SIM_ANY, 0.0), np.append(OBS_ANY, 3.0), remove_zero=True)
    assert result == pytest.approx(expected)


def test_h10_mahe__hand_computed_value() -> None:
    # Formula: (|1| + |-3|) / 2 = 2
    assert he.h10_mahe(SIM_LOG, OBS_LOG) == pytest.approx(2.0)


def test_h10_mahe__unchanged_by_common_scale() -> None:
    # Identity: ln(k * S / (k * O)) = ln(S / O), so a change of units has no effect.
    expected = he.h10_mahe(SIM_ANY, OBS_ANY)
    assert he.h10_mahe(1000 * SIM_ANY, 1000 * OBS_ANY) == pytest.approx(expected)


def test_h10_mahe__symmetric_in_arguments() -> None:
    # Identity: |ln(O / S)| = |ln(S / O)|
    assert he.h10_mahe(OBS_ANY, SIM_ANY) == pytest.approx(he.h10_mahe(SIM_ANY, OBS_ANY))


def test_h10_mahe__perfect_match_is_zero() -> None:
    # Formula: ln(1) = 0 in every row.
    assert he.h10_mahe(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_h10_mahe__remove_neg_drops_negative_row() -> None:
    # Documented for remove_neg: the row (-0.5, 3) is removed before the computation.
    expected = he.h10_mahe(SIM_ANY, OBS_ANY)
    with pytest.warns(UserWarning, match="negative"):
        result = he.h10_mahe(np.append(SIM_ANY, -0.5), np.append(OBS_ANY, 3.0), remove_neg=True)
    assert result == pytest.approx(expected)


def test_h10_rmshe__hand_computed_value() -> None:
    # Formula: sqrt((1^2 + (-3)^2) / 2) = sqrt(5)
    assert he.h10_rmshe(SIM_LOG, OBS_LOG) == pytest.approx(math.sqrt(5))


def test_h10_rmshe__constant_ratio_gives_log_of_ratio() -> None:
    # Identity: S = O / 2 gives (-ln(2))^2 in every row, and the root is ln(2).
    assert he.h10_rmshe(OBS_ANY / 2, OBS_ANY) == pytest.approx(math.log(2))


def test_h10_rmshe__symmetric_in_arguments() -> None:
    # Identity: ln(O / S)^2 = ln(S / O)^2
    assert he.h10_rmshe(OBS_ANY, SIM_ANY) == pytest.approx(he.h10_rmshe(SIM_ANY, OBS_ANY))


def test_h10_rmshe__perfect_match_is_zero() -> None:
    # Formula: ln(1) = 0 in every row.
    assert he.h10_rmshe(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_h10_rmshe__at_least_mean_absolute_error() -> None:
    # Identity: root mean square >= mean of absolute values (Jensen's inequality), and it is
    # strict here because the log ratios differ in size.
    assert he.h10_rmshe(SIM_ANY, OBS_ANY) > he.h10_mahe(SIM_ANY, OBS_ANY)


# --------------------------------------------------------------------------------------------
# mle, male, msle: error term ln(S / O)
# For SIM_LOG and OBS_LOG: 1 and -3
# --------------------------------------------------------------------------------------------


def test_mle__hand_computed_value() -> None:
    # Formula: (1 - 3) / 2 = -1
    assert he.mle(SIM_LOG, OBS_LOG) == pytest.approx(-1.0)


def test_mle__constant_ratio_gives_log_of_ratio() -> None:
    # Identity: S = 2 * O gives ln(2) in every row.
    assert he.mle(2 * OBS_ANY, OBS_ANY) == pytest.approx(math.log(2))


def test_mle__opposite_log_errors_cancel() -> None:
    # Formula: ln(3/1) + ln(1/3) = 0
    assert he.mle(np.array([3.0, 1.0]), np.array([1.0, 3.0])) == pytest.approx(0.0)


def test_mle__sign_shows_direction_of_bias() -> None:
    # Formula: ln(S / O) > 0 when every S > O, and < 0 when every S < O.
    assert he.mle(OBS_ANY + 1, OBS_ANY) > 0
    assert he.mle(OBS_ANY - 1, OBS_ANY) < 0


def test_mle__perfect_match_is_zero() -> None:
    # Formula: ln(1) = 0 in every row.
    assert he.mle(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_mle__nan_row_is_removed_from_both_arrays() -> None:
    # Documented for replace_nan=None: the i-th value of both arrays is removed first.
    expected = he.mle(SIM_ANY, OBS_ANY)
    with pytest.warns(UserWarning, match="NaN"):
        result = he.mle(np.append(SIM_ANY, 100.0), np.append(OBS_ANY, np.nan))
    assert result == pytest.approx(expected)


def test_male__hand_computed_value() -> None:
    # Formula: (|1| + |-3|) / 2 = 2
    assert he.male(SIM_LOG, OBS_LOG) == pytest.approx(2.0)


def test_male__opposite_log_errors_do_not_cancel() -> None:
    # Formula: (|ln(3/1)| + |ln(1/3)|) / 2 = ln(3)
    result = he.male(np.array([3.0, 1.0]), np.array([1.0, 3.0]))
    assert result == pytest.approx(math.log(3))


def test_male__symmetric_in_arguments() -> None:
    # Identity: |ln(O / S)| = |ln(S / O)|
    assert he.male(OBS_ANY, SIM_ANY) == pytest.approx(he.male(SIM_ANY, OBS_ANY))


def test_male__perfect_match_is_zero() -> None:
    # Documented range: 0 <= MALE, smaller is better; ln(1) = 0 in every row.
    assert he.male(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_male__remove_zero_drops_row_with_zero() -> None:
    # Documented for remove_zero: the row (3, 0) is removed before the computation.
    expected = he.male(SIM_ANY, OBS_ANY)
    with pytest.warns(UserWarning, match="zero"):
        result = he.male(np.append(SIM_ANY, 3.0), np.append(OBS_ANY, 0.0), remove_zero=True)
    assert result == pytest.approx(expected)


def test_msle__hand_computed_value() -> None:
    # Formula: (1^2 + (-3)^2) / 2 = 5
    assert he.msle(SIM_LOG, OBS_LOG) == pytest.approx(5.0)


def test_msle__constant_ratio_gives_squared_log_of_ratio() -> None:
    # Identity: S = 2 * O gives ln(2)^2 in every row.
    assert he.msle(2 * OBS_ANY, OBS_ANY) == pytest.approx(math.log(2) ** 2)


def test_msle__symmetric_in_arguments() -> None:
    # Identity: ln(O / S)^2 = ln(S / O)^2
    assert he.msle(OBS_ANY, SIM_ANY) == pytest.approx(he.msle(SIM_ANY, OBS_ANY))


def test_msle__perfect_match_is_zero() -> None:
    # Documented range: 0 <= MSLE, smaller is better; ln(1) = 0 in every row.
    assert he.msle(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_msle__remove_neg_drops_negative_row() -> None:
    # Documented for remove_neg: the row (3, -0.5) is removed before the computation.
    expected = he.msle(SIM_ANY, OBS_ANY)
    with pytest.warns(UserWarning, match="negative"):
        result = he.msle(np.append(SIM_ANY, 3.0), np.append(OBS_ANY, -0.5), remove_neg=True)
    assert result == pytest.approx(expected)


# --------------------------------------------------------------------------------------------
# mapd
# --------------------------------------------------------------------------------------------


def test_mapd__hand_computed_value_in_percent() -> None:
    # Formula: 100% * (|3 - 2| + |1 - 4|) / (2 + 4) = 100% * 4/6 = 66.67%. The value is expected
    # in percent, as for MAPE, whose docstring uses the same "100%" factor and a range in percent.
    assert he.mapd(SIM, OBS) == pytest.approx(100 * 4 / 6)


def test_mapd__perfect_match_is_zero() -> None:
    # Formula: every |S_i - O_i| is 0.
    assert he.mapd(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_mapd__proportional_to_total_absolute_error() -> None:
    # Formula: with the same O, the ratio of two MAPD values is the ratio of their total absolute
    # errors. Errors (1, -2) and (3, 6) give 9 / 3 = 3.
    obs = np.array([10.0, 20.0])
    ratio = he.mapd(obs + np.array([3.0, 6.0]), obs) / he.mapd(obs + np.array([1.0, -2.0]), obs)
    assert ratio == pytest.approx(3.0)


def test_mapd__uses_absolute_observed_values() -> None:
    # Formula: O = (-2, 4), S = (-1, 1) has |S - O| = (1, 3) and |O| = (2, 4), the same terms as
    # SIM and OBS, so both have the same MAPD.
    result = he.mapd(np.array([-1.0, 1.0]), np.array([-2.0, 4.0]))
    assert result == pytest.approx(he.mapd(SIM, OBS))


def test_mapd__unchanged_by_common_scale() -> None:
    # Identity: a factor k on S and O cancels between the numerator and the denominator.
    expected = he.mapd(SIM_ANY, OBS_ANY)
    assert he.mapd(1000 * SIM_ANY, 1000 * OBS_ANY) == pytest.approx(expected)


def test_mapd__nan_row_is_removed_from_both_arrays() -> None:
    # Documented for replace_nan=None: the i-th value of both arrays is removed first.
    expected = he.mapd(SIM_ANY, OBS_ANY)
    with pytest.warns(UserWarning, match="NaN"):
        result = he.mapd(np.append(SIM_ANY, np.nan), np.append(OBS_ANY, 100.0))
    assert result == pytest.approx(expected)


# --------------------------------------------------------------------------------------------
# mape
# --------------------------------------------------------------------------------------------


def test_mape__hand_computed_value_in_percent() -> None:
    # Formula: 100% / 2 * (|1/2| + |-3/4|) = 62.5%
    assert he.mape(SIM, OBS) == pytest.approx(62.5)


def test_mape__perfect_match_is_zero() -> None:
    # Documented range: 0% <= MAPE; every S_i - O_i is 0.
    assert he.mape(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_mape__uniform_ten_percent_error() -> None:
    # Identity: S = 1.1 * O gives |0.1 * O / O| = 10% in every row.
    assert he.mape(1.1 * OBS_ANY, OBS_ANY) == pytest.approx(10.0)


def test_mape__negative_observation_counts_as_positive_error() -> None:
    # Formula: 100% * |(-1 - (-2)) / -2| = 50%
    assert he.mape(np.array([-1.0]), np.array([-2.0])) == pytest.approx(50.0)


def test_mape__remove_zero_drops_row_with_zero_observation() -> None:
    # Documented for remove_zero: the row (5, 0) is removed, which leaves the 62.5% worked out in
    # test_mape__hand_computed_value_in_percent.
    with pytest.warns(UserWarning, match="zero"):
        result = he.mape(np.append(SIM, 5.0), np.append(OBS, 0.0), remove_zero=True)
    assert result == pytest.approx(62.5)


# --------------------------------------------------------------------------------------------
# mean_var: var(ln(O)) - var(ln(S))
# --------------------------------------------------------------------------------------------


def test_mean_var__hand_computed_value() -> None:
    # Formula: ln(O) = (0, 2) and ln(S) = (0, 0), so var(ln(S)) = 0 and MV = var(0, 2). That is 1
    # as a population variance and 2 as a sample variance; the docstring does not say which.
    result = he.mean_var(np.array([1.0, 1.0]), np.array([1.0, math.e**2]))
    assert result == pytest.approx(1.0) or result == pytest.approx(2.0)


def test_mean_var__positive_when_observed_varies_more() -> None:
    # Formula: S is constant, so var(ln(S)) = 0 and MV = var(ln(O)) > 0.
    assert he.mean_var(np.array([3.0, 3.0, 3.0]), np.array([1.0, 3.0, 9.0])) > 0


def test_mean_var__negative_when_simulated_varies_more() -> None:
    # Formula: O is constant, so var(ln(O)) = 0 and MV = -var(ln(S)) < 0.
    assert he.mean_var(np.array([1.0, 3.0, 9.0]), np.array([3.0, 3.0, 3.0])) < 0


def test_mean_var__same_values_in_other_order_give_zero() -> None:
    # Identity: a variance does not depend on the order of the values.
    assert he.mean_var(OBS_ANY[::-1], OBS_ANY) == pytest.approx(0.0)


def test_mean_var__constant_ratio_gives_zero() -> None:
    # Identity: ln(5 * O) = ln(5) + ln(O), and an offset does not change a variance.
    assert he.mean_var(5 * OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_mean_var__swapping_arguments_flips_sign() -> None:
    # Identity: a - b = -(b - a)
    assert he.mean_var(OBS_ANY, SIM_ANY) == pytest.approx(-he.mean_var(SIM_ANY, OBS_ANY))


# --------------------------------------------------------------------------------------------
# nse
# --------------------------------------------------------------------------------------------


def test_nse__perfect_match_is_one() -> None:
    # Formula: the numerator is 0, so NSE = 1.
    assert he.nse(OBS_ANY, OBS_ANY) == pytest.approx(1.0)


def test_nse__predicting_observed_mean_gives_zero() -> None:
    # Identity: with S_i = mean(O), the numerator equals the denominator, so NSE = 1 - 1.
    sim = np.full(OBS_ANY.size, OBS_ANY.mean())
    assert he.nse(sim, OBS_ANY) == pytest.approx(0.0)


def test_nse__hand_computed_positive_value() -> None:
    # Formula: 1 - (1 + 0 + 0) / (1 + 0 + 1) = 1/2
    assert he.nse(np.array([2.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(0.5)


def test_nse__worse_than_mean_is_negative() -> None:
    # Formula: 1 - (0 + 0 + 16) / (1 + 0 + 1) = -7
    assert he.nse(np.array([1.0, 2.0, 7.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(-7.0)


def test_nse__denominator_uses_observed_spread() -> None:
    # Formula: O = (0, 4), S = (1, 3) gives 1 - (1 + 1) / (4 + 4) = 3/4, and with the arguments
    # swapped 1 - (1 + 1) / (1 + 1) = 0.
    wide = np.array([0.0, 4.0])
    narrow = np.array([1.0, 3.0])
    assert he.nse(narrow, wide) == pytest.approx(0.75)
    assert he.nse(wide, narrow) == pytest.approx(0.0)


def test_nse__nan_row_is_removed_before_the_mean_is_taken() -> None:
    # Documented for replace_nan=None: the row (nan, 100) is removed first, which leaves the 1/2
    # worked out in test_nse__hand_computed_positive_value.
    with pytest.warns(UserWarning, match="NaN"):
        result = he.nse(np.array([2.0, np.nan, 2.0, 3.0]), np.array([1.0, 100.0, 2.0, 3.0]))
    assert result == pytest.approx(0.5)


# --------------------------------------------------------------------------------------------
# pearson_r
# --------------------------------------------------------------------------------------------


def test_pearson_r__perfect_positive_correlation_is_one() -> None:
    # Documented range: 1 indicates perfect positive correlation. S = 3 * O + 2 is linear in O.
    assert he.pearson_r(3 * OBS_ANY + 2, OBS_ANY) == pytest.approx(1.0)


def test_pearson_r__perfect_negative_correlation_is_minus_one() -> None:
    # Documented range: -1 indicates perfect negative correlation.
    assert he.pearson_r(10 - OBS_ANY, OBS_ANY) == pytest.approx(-1.0)


def test_pearson_r__uncorrelated_data_gives_zero() -> None:
    # Formula: anomalies (1, -2, 1) and (-1, 0, 1) have the sum of products -1 + 0 + 1 = 0.
    result = he.pearson_r(np.array([1.0, -2.0, 1.0]), np.array([-1.0, 0.0, 1.0]))
    assert result == pytest.approx(0.0)


def test_pearson_r__hand_computed_value() -> None:
    # Formula: anomalies (-1, 1, 0) and (-1, 0, 1) give 1 / (sqrt(2) * sqrt(2)) = 1/2
    result = he.pearson_r(np.array([1.0, 3.0, 2.0]), np.array([1.0, 2.0, 3.0]))
    assert result == pytest.approx(0.5)


def test_pearson_r__symmetric_in_arguments() -> None:
    # Identity: the formula is unchanged when S and O are swapped.
    assert he.pearson_r(OBS_ANY, SIM_ANY) == pytest.approx(he.pearson_r(SIM_ANY, OBS_ANY))


def test_pearson_r__inf_row_is_removed_from_both_arrays() -> None:
    # Documented for replace_inf=None: the row (inf, 0) is removed first, which leaves the 1/2
    # worked out in test_pearson_r__hand_computed_value.
    with pytest.warns(UserWarning, match="Inf"):
        result = he.pearson_r(np.array([1.0, 3.0, 2.0, np.inf]), np.array([1.0, 2.0, 3.0, 0.0]))
    assert result == pytest.approx(0.5)


# --------------------------------------------------------------------------------------------
# rmse
# The missing-value options are documented in the same words for every metric. They are tested in
# full here, because the errors of RMSE are the easiest to follow.
# --------------------------------------------------------------------------------------------


def test_rmse__hand_computed_value() -> None:
    # Formula: errors 3 and -4 give sqrt((9 + 16) / 2) = sqrt(12.5)
    assert he.rmse(np.array([5.0, 1.0]), np.array([2.0, 5.0])) == pytest.approx(math.sqrt(12.5))


def test_rmse__constant_bias_gives_its_size() -> None:
    # Identity: S = O - 2.5 gives sqrt(2.5^2) = 2.5
    assert he.rmse(OBS_ANY - 2.5, OBS_ANY) == pytest.approx(2.5)


def test_rmse__perfect_match_is_zero() -> None:
    # Documented range: 0 <= RMSE; every S_i - O_i is 0.
    assert he.rmse(OBS_ANY, OBS_ANY) == pytest.approx(0.0)


def test_rmse__symmetric_in_arguments() -> None:
    # Identity: (S - O)^2 = (O - S)^2
    assert he.rmse(OBS_ANY, SIM_ANY) == pytest.approx(he.rmse(SIM_ANY, OBS_ANY))


def test_rmse__replace_nan_substitutes_value() -> None:
    # Documented for replace_nan: NaN becomes 2, so the errors are 0 and 2 - 6 = -4, which gives
    # sqrt(16 / 2) = sqrt(8). Removing the row instead would give 0.
    with pytest.warns(UserWarning, match="NaN"):
        result = he.rmse(np.array([1.0, np.nan]), np.array([1.0, 6.0]), replace_nan=2.0)
    assert result == pytest.approx(math.sqrt(8))


def test_rmse__replace_inf_substitutes_value() -> None:
    # Documented for replace_inf: Inf becomes 2, so the errors are 0 and 2 - 6 = -4, which gives
    # sqrt(16 / 2) = sqrt(8). Removing the row instead would give 0.
    with pytest.warns(UserWarning, match="Inf"):
        result = he.rmse(np.array([1.0, np.inf]), np.array([1.0, 6.0]), replace_inf=2.0)
    assert result == pytest.approx(math.sqrt(8))


def test_rmse__inf_row_removed_when_only_replace_nan_is_given() -> None:
    # Documented for replace_inf=None: the row (inf, 6) is removed, whatever replace_nan is. The
    # errors that remain are 3 and -4, which give sqrt(12.5).
    with pytest.warns(UserWarning, match="Inf"):
        result = he.rmse(np.array([5.0, 1.0, np.inf]), np.array([2.0, 5.0, 6.0]), replace_nan=0.0)
    assert result == pytest.approx(math.sqrt(12.5))


def test_rmse__zero_and_negative_values_are_kept_by_default() -> None:
    # Documented defaults remove_neg=False and remove_zero=False: errors 0 - 3 = -3 and
    # -2 - 2 = -4 are both kept, which gives sqrt(12.5).
    assert he.rmse(np.array([0.0, -2.0]), np.array([3.0, 2.0])) == pytest.approx(math.sqrt(12.5))
