"""Unit tests for a selection of metrics in ``HydroErr.HydroErr``.

Every expected value is worked out by hand from the formula in the metric's docstring ("documented
formula"), from another statement in that docstring, or from a mathematical identity. The source is
named next to each value. The example outputs in the docstrings are not used as sources.
"""

import math

import numpy as np
import pytest

import HydroErr.HydroErr as he

LN2 = math.log(2)

# Rows dropped or replaced by the missing-value options are announced with a UserWarning.
pytestmark = pytest.mark.filterwarnings("ignore:.*have been:UserWarning")


# acc


def test_acc__is_one_for_perfect_positive_correlation() -> None:
    obs = np.array([1.0, 2.0, 4.0, 7.0])
    # Documented range: "1 indicates perfect correlation". S = 3 * O + 2 is an exact linear map.
    assert he.acc(3 * obs + 2, obs) == pytest.approx(1.0)


def test_acc__is_minus_one_for_perfect_negative_correlation() -> None:
    obs = np.array([1.0, 2.0, 4.0, 7.0])
    # Documented range: "-1 indicates perfect negative correlation". S = 10 - O.
    assert he.acc(10 - obs, obs) == pytest.approx(-1.0)


def test_acc__matches_hand_calculation() -> None:
    sim = np.array([1.0, 3.0, 2.0])
    obs = np.array([1.0, 2.0, 3.0])
    # Documented formula: anomalies (-1, 1, 0) and (-1, 0, 1), sum of products 1. The documented
    # range needs sigma to be the population value, sqrt(2/3), so ACC = (1/3) * 1 / (2/3) = 0.5.
    assert he.acc(sim, obs) == pytest.approx(0.5)


def test_acc__is_zero_for_uncorrelated_anomalies() -> None:
    sim = np.array([2.0, 5.0, 2.0])
    obs = np.array([1.0, 2.0, 3.0])
    # Documented formula: anomalies (-1, 2, -1) and (-1, 0, 1), sum of products 1 + 0 - 1 = 0.
    assert he.acc(sim, obs) == pytest.approx(0.0, abs=1e-12)


def test_acc__is_unchanged_by_shifting_and_scaling() -> None:
    sim = np.array([1.0, 3.0, 2.0, 5.0])
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    # Identity: a shift cancels in S - mean(S), and a positive factor cancels against sigma_s.
    assert he.acc(4 * sim + 7, obs) == pytest.approx(he.acc(sim, obs))


# h1_mhe


def test_h1_mhe__matches_hand_calculation() -> None:
    sim = np.array([3.0, 3.0, 5.0])
    obs = np.array([2.0, 4.0, 4.0])
    # Documented formula: H1 = (1/2, -1/4, 1/4), mean = (1/2) / 3 = 1/6.
    assert he.h1_mhe(sim, obs) == pytest.approx(1 / 6)


def test_h1_mhe__is_relative_to_the_observed_value() -> None:
    low = np.array([1.0, 3.0])
    high = np.array([2.0, 6.0])
    # Documented formula with S = 2 * O: H1 = (2O - O) / O = 1 in every row.
    assert he.h1_mhe(high, low) == pytest.approx(1.0)
    # Documented formula with S = O / 2: H1 = (O/2 - O) / O = -1/2 in every row.
    assert he.h1_mhe(low, high) == pytest.approx(-0.5)


def test_h1_mhe__opposite_errors_cancel() -> None:
    sim = np.array([3.0, 1.0])
    obs = np.array([2.0, 2.0])
    # Documented formula: H1 = (1/2, -1/2), mean = 0.
    assert he.h1_mhe(sim, obs) == pytest.approx(0.0, abs=1e-12)


def test_h1_mhe__keeps_the_sign_of_a_negative_observation() -> None:
    # Documented formula: H1 = (-1 - (-2)) / (-2) = -1/2.
    assert he.h1_mhe(np.array([-1.0]), np.array([-2.0])) == pytest.approx(-0.5)


def test_h1_mhe__remove_zero_drops_zero_observations() -> None:
    sim = np.array([3.0, 7.0, 5.0])
    obs = np.array([2.0, 0.0, 4.0])
    # Documented remove_zero: row 1 is removed. Documented formula: (1/2 + 1/4) / 2 = 3/8.
    assert he.h1_mhe(sim, obs, remove_zero=True) == pytest.approx(0.375)


# h7_mhe, h7_mahe, h7_rmshe


def test_h7_mhe__matches_hand_calculation() -> None:
    sim = np.array([2.0, 1.0])
    obs = np.array([1.0, 8.0])
    # Documented formula: H7 = (1/min(1, 2), -7/min(8, 1)) = (1, -7), mean = -3.
    assert he.h7_mhe(sim, obs) == pytest.approx(-3.0)


def test_h7_mhe__changes_sign_when_arrays_are_swapped() -> None:
    sim = np.array([2.0, 1.0, 5.0])
    obs = np.array([1.0, 8.0, 4.0])
    # Identity: min(O, S) is symmetric and S - O is antisymmetric, so H7(S, O) = -H7(O, S).
    assert he.h7_mhe(sim, obs) == pytest.approx(-he.h7_mhe(obs, sim))


def test_h7_mhe__equal_over_and_under_factors_cancel() -> None:
    sim = np.array([6.0, 2.0])
    obs = np.array([2.0, 6.0])
    # Documented formula: H7 = (4/2, -4/2) = (2, -2), mean = 0.
    assert he.h7_mhe(sim, obs) == pytest.approx(0.0, abs=1e-12)


def test_h7_mhe__is_zero_for_identical_arrays() -> None:
    data = np.array([1.0, 3.0, 8.0])
    # Documented formula: S - O = 0 in every row.
    assert he.h7_mhe(data, data) == pytest.approx(0.0, abs=1e-12)


def test_h7_mahe__matches_hand_calculation() -> None:
    sim = np.array([2.0, 1.0])
    obs = np.array([1.0, 8.0])
    # Documented formula: |H7| = (1/min(1, 2), 7/min(8, 1)) = (1, 7), mean = 4.
    assert he.h7_mahe(sim, obs) == pytest.approx(4.0)


def test_h7_mahe__single_overestimate_divides_by_the_observed_value() -> None:
    # Documented formula: |6 - 4| / min(4, 6) = 2/4 = 0.5.
    assert he.h7_mahe(np.array([6.0]), np.array([4.0])) == pytest.approx(0.5)


def test_h7_mahe__is_symmetric_in_its_arguments() -> None:
    sim = np.array([2.0, 1.0, 5.0])
    obs = np.array([1.0, 8.0, 4.0])
    # Identity: |S - O| and min(O, S) are both symmetric in S and O.
    assert he.h7_mahe(sim, obs) == pytest.approx(he.h7_mahe(obs, sim))


def test_h7_mahe__nan_rows_are_dropped() -> None:
    sim = np.array([3.0, np.nan, 5.0])
    obs = np.array([3.0, 9.0, 5.0])
    # Documented replace_nan=None: row 1 is removed. The rows left agree, so every |H7| is 0.
    assert he.h7_mahe(sim, obs) == pytest.approx(0.0, abs=1e-12)


def test_h7_rmshe__matches_hand_calculation() -> None:
    sim = np.array([2.0, 1.0])
    obs = np.array([1.0, 8.0])
    # Documented formula: H7 = (1, -7), sqrt((1 + 49) / 2) = 5.
    assert he.h7_rmshe(sim, obs) == pytest.approx(5.0)


def test_h7_rmshe__constant_underestimate_factor() -> None:
    obs = np.array([4.0, 8.0, 20.0])
    # Documented formula with S = O / 4: H7 = (O/4 - O) / (O/4) = -3 in every row, so RMS = 3.
    assert he.h7_rmshe(obs / 4, obs) == pytest.approx(3.0)


def test_h7_rmshe__is_unchanged_by_a_common_scale_factor() -> None:
    sim = np.array([2.0, 1.0, 5.0])
    obs = np.array([1.0, 8.0, 4.0])
    # Identity: a common positive factor cancels between S - O and min(O, S).
    assert he.h7_rmshe(10 * sim, 10 * obs) == pytest.approx(he.h7_rmshe(sim, obs))


def test_h7_rmshe__is_zero_for_identical_arrays() -> None:
    data = np.array([1.0, 3.0, 8.0])
    # Documented formula: S - O = 0 in every row.
    assert he.h7_rmshe(data, data) == pytest.approx(0.0, abs=1e-12)


# h8_mhe, h8_mahe, h8_rmshe


def test_h8_mhe__matches_hand_calculation() -> None:
    sim = np.array([10.0, 3.0])
    obs = np.array([9.0, 10.0])
    # Documented formula: H8 = (1/max(9, 10), -7/max(10, 3)) = (0.1, -0.7), mean = -0.3.
    assert he.h8_mhe(sim, obs) == pytest.approx(-0.3)


def test_h8_mhe__changes_sign_when_arrays_are_swapped() -> None:
    sim = np.array([10.0, 3.0, 5.0])
    obs = np.array([9.0, 10.0, 4.0])
    # Identity: max(O, S) is symmetric and S - O is antisymmetric, so H8(S, O) = -H8(O, S).
    assert he.h8_mhe(sim, obs) == pytest.approx(-he.h8_mhe(obs, sim))


def test_h8_mhe__equal_over_and_under_factors_cancel() -> None:
    sim = np.array([8.0, 2.0])
    obs = np.array([2.0, 8.0])
    # Documented formula: H8 = (6/8, -6/8), mean = 0.
    assert he.h8_mhe(sim, obs) == pytest.approx(0.0, abs=1e-12)


def test_h8_mhe__is_zero_for_identical_arrays() -> None:
    data = np.array([1.0, 3.0, 8.0])
    # Documented formula: S - O = 0 in every row.
    assert he.h8_mhe(data, data) == pytest.approx(0.0, abs=1e-12)


def test_h8_mahe__matches_hand_calculation() -> None:
    sim = np.array([10.0, 3.0])
    obs = np.array([9.0, 10.0])
    # Documented formula: |H8| = (1/max(9, 10), 7/max(10, 3)) = (0.1, 0.7), mean = 0.4.
    assert he.h8_mahe(sim, obs) == pytest.approx(0.4)


def test_h8_mahe__single_underestimate_divides_by_the_observed_value() -> None:
    # Documented formula: |3 - 4| / max(4, 3) = 1/4.
    assert he.h8_mahe(np.array([3.0]), np.array([4.0])) == pytest.approx(0.25)


def test_h8_mahe__stays_below_one_for_positive_data() -> None:
    sim = np.array([1000.0, 1.0])
    obs = np.array([1.0, 1000.0])
    # Documented formula: |H8| = 999/1000 in both rows. For positive data |S - O| < max(O, S).
    assert he.h8_mahe(sim, obs) == pytest.approx(0.999)


def test_h8_mahe__remove_neg_drops_negative_rows() -> None:
    sim = np.array([3.0, -2.0, 5.0])
    obs = np.array([3.0, 9.0, 5.0])
    # Documented remove_neg: row 1 is removed. The rows left agree, so every |H8| is 0.
    assert he.h8_mahe(sim, obs, remove_neg=True) == pytest.approx(0.0, abs=1e-12)


def test_h8_rmshe__matches_hand_calculation() -> None:
    sim = np.array([10.0, 3.0])
    obs = np.array([9.0, 10.0])
    # Documented formula: H8 = (0.1, -0.7), sqrt((0.01 + 0.49) / 2) = 0.5.
    assert he.h8_rmshe(sim, obs) == pytest.approx(0.5)


def test_h8_rmshe__constant_overestimate_factor() -> None:
    obs = np.array([1.0, 2.0, 5.0])
    # Documented formula with S = 4 * O: H8 = (4O - O) / (4O) = 3/4 in every row, so RMS = 3/4.
    assert he.h8_rmshe(4 * obs, obs) == pytest.approx(0.75)


def test_h8_rmshe__is_unchanged_by_a_common_scale_factor() -> None:
    sim = np.array([10.0, 3.0, 5.0])
    obs = np.array([9.0, 10.0, 4.0])
    # Identity: a common positive factor cancels between S - O and max(O, S).
    assert he.h8_rmshe(10 * sim, 10 * obs) == pytest.approx(he.h8_rmshe(sim, obs))


def test_h8_rmshe__is_zero_for_identical_arrays() -> None:
    data = np.array([1.0, 3.0, 8.0])
    # Documented formula: S - O = 0 in every row.
    assert he.h8_rmshe(data, data) == pytest.approx(0.0, abs=1e-12)


# h10_mhe, h10_mahe, h10_rmshe


def test_h10_mhe__matches_hand_calculation() -> None:
    sim = np.array([2.0, 1.0])
    obs = np.array([1.0, 128.0])
    # Documented formula: H10 = (ln 2, ln 2**-7) = (ln 2, -7 ln 2), mean = -3 ln 2.
    assert he.h10_mhe(sim, obs) == pytest.approx(-3 * LN2)


def test_h10_mhe__changes_sign_when_arrays_are_swapped() -> None:
    sim = np.array([2.0, 1.0, 5.0])
    obs = np.array([1.0, 8.0, 4.0])
    # Identity: ln(S / O) = -ln(O / S).
    assert he.h10_mhe(sim, obs) == pytest.approx(-he.h10_mhe(obs, sim))


def test_h10_mhe__is_unchanged_by_a_common_scale_factor() -> None:
    sim = np.array([2.0, 1.0, 5.0])
    obs = np.array([1.0, 8.0, 4.0])
    # Identity: the common factor cancels in the ratio S / O.
    assert he.h10_mhe(100 * sim, 100 * obs) == pytest.approx(he.h10_mhe(sim, obs))


def test_h10_mhe__is_zero_for_identical_arrays() -> None:
    data = np.array([1.0, 3.0, 8.0])
    # Documented formula: ln(1) = 0 in every row.
    assert he.h10_mhe(data, data) == pytest.approx(0.0, abs=1e-12)


def test_h10_mahe__matches_hand_calculation() -> None:
    sim = np.array([2.0, 1.0])
    obs = np.array([1.0, 128.0])
    # Documented formula: |H10| = (ln 2, 7 ln 2), mean = 4 ln 2.
    assert he.h10_mahe(sim, obs) == pytest.approx(4 * LN2)


def test_h10_mahe__is_symmetric_in_its_arguments() -> None:
    sim = np.array([2.0, 1.0, 5.0])
    obs = np.array([1.0, 8.0, 4.0])
    # Identity: |ln(S / O)| = |ln(O / S)|.
    assert he.h10_mahe(sim, obs) == pytest.approx(he.h10_mahe(obs, sim))


def test_h10_mahe__equals_h10_mhe_when_all_rows_are_overestimates() -> None:
    sim = np.array([2.0, 9.0, 5.0])
    obs = np.array([1.0, 8.0, 4.0])
    # Identity: ln(S / O) > 0 whenever S > O > 0, so |H| = H.
    assert he.h10_mahe(sim, obs) == pytest.approx(he.h10_mhe(sim, obs))


def test_h10_mahe__remove_zero_drops_zero_rows() -> None:
    sim = np.array([3.0, 0.0, 5.0])
    obs = np.array([3.0, 9.0, 5.0])
    # Documented remove_zero: row 1 is removed. The rows left agree, so every |H10| is ln(1) = 0.
    assert he.h10_mahe(sim, obs, remove_zero=True) == pytest.approx(0.0, abs=1e-12)


def test_h10_rmshe__matches_hand_calculation() -> None:
    sim = np.array([2.0, 1.0])
    obs = np.array([1.0, 128.0])
    # Documented formula: H10 = (ln 2, -7 ln 2), sqrt((1 + 49) / 2) * ln 2 = 5 ln 2.
    assert he.h10_rmshe(sim, obs) == pytest.approx(5 * LN2)


def test_h10_rmshe__squared_equals_msle() -> None:
    sim = np.array([2.0, 1.0, 5.0])
    obs = np.array([1.0, 8.0, 4.0])
    # Identity between the two documented formulas: both average ln(S / O)**2.
    assert he.h10_rmshe(sim, obs) ** 2 == pytest.approx(he.msle(sim, obs))


def test_h10_rmshe__is_at_least_h10_mahe() -> None:
    sim = np.array([2.0, 1.0, 5.0])
    obs = np.array([1.0, 8.0, 4.0])
    # Identity: the root mean square is never below the mean absolute value, and is strictly
    # above it when the absolute values differ.
    assert he.h10_rmshe(sim, obs) > he.h10_mahe(sim, obs)


def test_h10_rmshe__is_zero_for_identical_arrays() -> None:
    data = np.array([1.0, 3.0, 8.0])
    # Documented formula: ln(1) = 0 in every row.
    assert he.h10_rmshe(data, data) == pytest.approx(0.0, abs=1e-12)


# male


def test_male__matches_hand_calculation() -> None:
    sim = np.array([2.0, 1.0])
    obs = np.array([1.0, 128.0])
    # Documented formula: |ln(S / O)| = (ln 2, 7 ln 2), mean = 4 ln 2.
    assert he.male(sim, obs) == pytest.approx(4 * LN2)


def test_male__constant_factor_gives_log_of_the_factor() -> None:
    obs = np.array([1.0, 10.0, 100.0])
    # Documented formula with S = 8 * O: |ln 8| = 3 ln 2 in every row.
    assert he.male(8 * obs, obs) == pytest.approx(3 * LN2)


def test_male__is_symmetric_in_its_arguments() -> None:
    sim = np.array([2.0, 1.0, 5.0])
    obs = np.array([1.0, 8.0, 4.0])
    # Identity: |ln(S / O)| = |ln(O / S)|.
    assert he.male(sim, obs) == pytest.approx(he.male(obs, sim))


def test_male__is_zero_for_identical_arrays() -> None:
    data = np.array([1.0, 3.0, 8.0])
    # Documented range: 0 is the lower limit. Documented formula: ln(1) = 0 in every row.
    assert he.male(data, data) == pytest.approx(0.0, abs=1e-12)


def test_male__remove_neg_drops_negative_rows() -> None:
    sim = np.array([3.0, 4.0, 5.0])
    obs = np.array([3.0, -0.5, 5.0])
    # Documented remove_neg: row 1 is removed. The rows left agree, so every term is ln(1) = 0.
    assert he.male(sim, obs, remove_neg=True) == pytest.approx(0.0, abs=1e-12)


# mapd


def test_mapd__is_expressed_as_a_percentage() -> None:
    sim = np.array([3.0, 4.0, 11.0])
    obs = np.array([2.0, 5.0, 13.0])
    # Documented formula: 100% * (1 + 1 + 2) / (2 + 5 + 13) = 100% * 4/20 = 20%. The 100% factor is
    # read as in the MAPE docstring, whose range is given in percent.
    assert he.mapd(sim, obs) == pytest.approx(20.0)


def test_mapd__is_proportional_to_the_total_absolute_error() -> None:
    obs = np.array([2.0, 5.0, 13.0])
    small = he.mapd(obs + np.array([1.0, -1.0, 2.0]), obs)
    large = he.mapd(obs + np.array([-4.0, 5.0, 3.0]), obs)
    # Documented formula: the denominators are equal and the numerators are 4 and 12, ratio 3.
    assert small > 0
    assert large / small == pytest.approx(3.0)


def test_mapd__uses_absolute_observations_in_the_denominator() -> None:
    positive = he.mapd(np.array([3.0, 4.0]), np.array([2.0, 5.0]))
    mixed = he.mapd(np.array([-3.0, 4.0]), np.array([-2.0, 5.0]))
    # Documented formula: |S - O| = (1, 1) and |O| = (2, 5) in both cases.
    assert positive > 0
    assert mixed == pytest.approx(positive)


def test_mapd__is_unchanged_by_a_common_scale_factor() -> None:
    sim = np.array([3.0, 4.0, 11.0])
    obs = np.array([2.0, 5.0, 13.0])
    # Identity: the common factor cancels between numerator and denominator.
    assert he.mapd(7 * sim, 7 * obs) == pytest.approx(he.mapd(sim, obs))


def test_mapd__is_zero_for_identical_arrays() -> None:
    data = np.array([1.0, 3.0, 8.0])
    # Documented formula: the numerator is 0.
    assert he.mapd(data, data) == pytest.approx(0.0, abs=1e-12)


# mape


def test_mape__matches_hand_calculation() -> None:
    sim = np.array([3.0, 4.0, 15.0])
    obs = np.array([2.0, 5.0, 10.0])
    # Documented formula: 100% / 3 * (1/2 + 1/5 + 1/2) = 100% * 1.2 / 3 = 40%.
    assert he.mape(sim, obs) == pytest.approx(40.0)


def test_mape__handles_negative_observations() -> None:
    sim = np.array([-3.0, 3.0])
    obs = np.array([-2.0, 4.0])
    # Documented formula: |(-1) / (-2)| = 1/2 and |(-1) / 4| = 1/4, 100% * (3/4) / 2 = 37.5%.
    assert he.mape(sim, obs) == pytest.approx(37.5)


def test_mape__is_relative_to_the_observed_value() -> None:
    low = np.array([1.0, 3.0])
    high = np.array([2.0, 6.0])
    # Documented formula with S = 2 * O: |O / O| = 1 in every row, 100%.
    assert he.mape(high, low) == pytest.approx(100.0)
    # Documented formula with S = O / 2: |-(O/2) / O| = 1/2 in every row, 50%.
    assert he.mape(low, high) == pytest.approx(50.0)


def test_mape__is_zero_for_identical_arrays() -> None:
    data = np.array([1.0, 3.0, 8.0])
    # Documented range: "0% indicates perfect correlation". The formula gives 0 when S = O.
    assert he.mape(data, data) == pytest.approx(0.0, abs=1e-12)


def test_mape__inf_rows_are_dropped_when_only_replace_nan_is_given() -> None:
    sim = np.array([3.0, np.inf, 15.0])
    obs = np.array([2.0, 5.0, 10.0])
    # Documented replace_inf=None: row 1 is removed, whatever replace_nan is. Documented formula on
    # the rows left: 100% * (1/2 + 1/2) / 2 = 50%.
    assert he.mape(sim, obs, replace_nan=1.0) == pytest.approx(50.0)


# mean_var


def test_mean_var__is_the_log_variance_of_the_observations_when_sim_is_constant() -> None:
    sim = np.array([5.0, 5.0])
    obs = np.array([1.0, math.exp(2)])
    # Documented formula: var(ln O) = var(0, 2) and var(ln S) = 0. The docstring does not say which
    # divisor var uses: dividing by n gives 1, dividing by n - 1 gives 2. Either is accepted.
    result = he.mean_var(sim, obs)
    assert result == pytest.approx(1.0) or result == pytest.approx(2.0)


def test_mean_var__compares_log_variances_of_powers() -> None:
    obs = np.array([1.0, 2.0, 8.0])
    squared = he.mean_var(obs**2, obs)
    cubed = he.mean_var(obs**3, obs)
    # Identity: var(ln O**k) = k**2 var(ln O), so MV = (1 - k**2) var(ln O). For k = 2 and k = 3 the
    # factors are -3 and -8, whichever divisor var uses.
    assert squared < 0
    assert cubed / squared == pytest.approx(8 / 3)


def test_mean_var__is_zero_when_sim_is_a_multiple_of_obs() -> None:
    obs = np.array([1.0, 2.0, 8.0])
    # Identity: ln(5 * O) = ln 5 + ln O, and a constant shift leaves the variance unchanged.
    assert he.mean_var(5 * obs, obs) == pytest.approx(0.0, abs=1e-12)


def test_mean_var__changes_sign_when_arrays_are_swapped() -> None:
    sim = np.array([2.0, 3.0, 5.0])
    obs = np.array([1.0, 8.0, 4.0])
    forward = he.mean_var(sim, obs)
    # Documented formula: ln O spreads more than ln S here, so var(ln O) - var(ln S) > 0.
    assert forward > 0
    # Identity: exchanging the arrays exchanges the two variances.
    assert he.mean_var(obs, sim) == pytest.approx(-forward)


def test_mean_var__is_zero_for_identical_arrays() -> None:
    data = np.array([1.0, 3.0, 8.0])
    # Documented formula: the two variances are equal.
    assert he.mean_var(data, data) == pytest.approx(0.0, abs=1e-12)


# mle


def test_mle__matches_hand_calculation() -> None:
    sim = np.array([2.0, 1.0])
    obs = np.array([1.0, 128.0])
    # Documented formula: ln(S / O) = (ln 2, -7 ln 2), mean = -3 ln 2.
    assert he.mle(sim, obs) == pytest.approx(-3 * LN2)


def test_mle__constant_factor_gives_log_of_the_factor() -> None:
    obs = np.array([1.0, 10.0, 100.0])
    # Documented formula with S = 8 * O: ln 8 = 3 ln 2 in every row.
    assert he.mle(8 * obs, obs) == pytest.approx(3 * LN2)


def test_mle__reciprocal_ratios_cancel() -> None:
    sim = np.array([4.0, 10.0])
    obs = np.array([1.0, 40.0])
    # Documented formula: ln 4 + ln(1/4) = 0.
    assert he.mle(sim, obs) == pytest.approx(0.0, abs=1e-12)


def test_mle__changes_sign_when_arrays_are_swapped() -> None:
    sim = np.array([2.0, 9.0, 5.0])
    obs = np.array([1.0, 8.0, 4.0])
    forward = he.mle(sim, obs)
    # Documented formula: S > O in every row, so every ln(S / O) is positive.
    assert forward > 0
    # Identity: ln(S / O) = -ln(O / S).
    assert he.mle(obs, sim) == pytest.approx(-forward)


def test_mle__nan_rows_are_dropped() -> None:
    sim = np.array([3.0, np.nan, 5.0, 6.0])
    obs = np.array([3.0, 9.0, 5.0, np.nan])
    # Documented replace_nan=None: rows 1 and 3 are removed. The rows left agree, so ln(1) = 0.
    assert he.mle(sim, obs) == pytest.approx(0.0, abs=1e-12)


# msle


def test_msle__matches_hand_calculation() -> None:
    sim = np.array([2.0, 1.0])
    obs = np.array([1.0, 128.0])
    # Documented formula: ln(S / O)**2 = (1, 49) * (ln 2)**2, mean = 25 (ln 2)**2.
    assert he.msle(sim, obs) == pytest.approx(25 * LN2**2)


def test_msle__constant_factor_gives_squared_log_of_the_factor() -> None:
    obs = np.array([1.0, 10.0, 100.0])
    # Documented formula with S = 8 * O: (ln 8)**2 = 9 (ln 2)**2 in every row.
    assert he.msle(8 * obs, obs) == pytest.approx(9 * LN2**2)


def test_msle__is_symmetric_in_its_arguments() -> None:
    sim = np.array([2.0, 1.0, 5.0])
    obs = np.array([1.0, 8.0, 4.0])
    # Identity: ln(S / O)**2 = ln(O / S)**2.
    assert he.msle(sim, obs) == pytest.approx(he.msle(obs, sim))


def test_msle__is_zero_for_identical_arrays() -> None:
    data = np.array([1.0, 3.0, 8.0])
    # Documented range: 0 is the lower limit. Documented formula: ln(1)**2 = 0 in every row.
    assert he.msle(data, data) == pytest.approx(0.0, abs=1e-12)


def test_msle__remove_zero_drops_zero_rows() -> None:
    sim = np.array([3.0, 4.0, 5.0])
    obs = np.array([3.0, 0.0, 5.0])
    # Documented remove_zero: row 1 is removed. The rows left agree, so every term is ln(1)**2 = 0.
    assert he.msle(sim, obs, remove_zero=True) == pytest.approx(0.0, abs=1e-12)


# nse


def test_nse__matches_hand_calculation() -> None:
    sim = np.array([2.0, 2.0, 3.0, 4.0, 4.0])
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # Documented formula: numerator 1 + 1 = 2, denominator 4 + 1 + 0 + 1 + 4 = 10, 1 - 0.2 = 0.8.
    assert he.nse(sim, obs) == pytest.approx(0.8)


def test_nse__uses_the_observed_variance() -> None:
    sim = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    obs = np.array([2.0, 2.0, 3.0, 4.0, 4.0])
    # Documented formula: numerator 2, denominator 1 + 1 + 0 + 1 + 1 = 4, 1 - 2/4 = 0.5. Using the
    # spread of the simulated values would give 0.8 instead.
    assert he.nse(sim, obs) == pytest.approx(0.5)


def test_nse__is_one_for_identical_arrays() -> None:
    data = np.array([1.0, 3.0, 8.0])
    # Documented formula: the numerator is 0, so NSE = 1.
    assert he.nse(data, data) == pytest.approx(1.0)


def test_nse__is_zero_when_sim_is_the_observed_mean() -> None:
    obs = np.array([1.0, 3.0, 8.0])
    # Identity: with S = mean(O) = 12/3 = 4 the numerator equals the denominator.
    assert he.nse(np.full(3, 4.0), obs) == pytest.approx(0.0, abs=1e-12)


def test_nse__is_negative_when_worse_than_the_mean() -> None:
    sim = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # Documented formula: numerator 16 + 4 + 0 + 4 + 16 = 40, denominator 10, 1 - 4 = -3.
    assert he.nse(sim, obs) == pytest.approx(-3.0)


# pearson_r


def test_pearson_r__matches_hand_calculation() -> None:
    sim = np.array([1.0, 3.0, 2.0])
    obs = np.array([1.0, 2.0, 3.0])
    # Documented formula: deviations (-1, 1, 0) and (-1, 0, 1), 1 / (sqrt(2) * sqrt(2)) = 0.5.
    assert he.pearson_r(sim, obs) == pytest.approx(0.5)


def test_pearson_r__is_one_for_an_increasing_linear_relation() -> None:
    obs = np.array([1.0, 2.0, 4.0, 7.0])
    # Documented range: "1 indicates perfect postive correlation". S = 3 * O + 2.
    assert he.pearson_r(3 * obs + 2, obs) == pytest.approx(1.0)


def test_pearson_r__is_minus_one_for_a_decreasing_linear_relation() -> None:
    obs = np.array([1.0, 2.0, 4.0, 7.0])
    # Documented range: "-1 indicate perfect negative correlation". S = 10 - O.
    assert he.pearson_r(10 - obs, obs) == pytest.approx(-1.0)


def test_pearson_r__is_zero_for_uncorrelated_data() -> None:
    sim = np.array([2.0, 5.0, 2.0])
    obs = np.array([1.0, 2.0, 3.0])
    # Documented formula: deviations (-1, 2, -1) and (-1, 0, 1), numerator 1 + 0 - 1 = 0.
    assert he.pearson_r(sim, obs) == pytest.approx(0.0, abs=1e-12)


def test_pearson_r__remove_neg_and_remove_zero_drop_rows() -> None:
    sim = np.array([1.0, -9.0, 3.0, 2.0, 50.0])
    obs = np.array([1.0, 20.0, 2.0, 3.0, 0.0])
    # Documented remove_neg and remove_zero: rows 1 and 4 are removed. The rows left are those of
    # the hand calculation above: 1 / (sqrt(2) * sqrt(2)) = 0.5.
    assert he.pearson_r(sim, obs, remove_neg=True, remove_zero=True) == pytest.approx(0.5)


# rmse


def test_rmse__matches_hand_calculation() -> None:
    sim = np.array([3.0, 4.0, 11.0, 7.0])
    obs = np.array([2.0, 5.0, 6.0, 4.0])
    # Documented formula: errors (1, -1, 5, 3), sqrt((1 + 1 + 25 + 9) / 4) = sqrt(9) = 3.
    assert he.rmse(sim, obs) == pytest.approx(3.0)


def test_rmse__opposite_errors_do_not_cancel() -> None:
    sim = np.array([1.0, 5.0])
    obs = np.array([3.0, 3.0])
    # Documented note: "Random errors do not cancel". Formula: errors (-2, 2), sqrt(8 / 2) = 2.
    assert he.rmse(sim, obs) == pytest.approx(2.0)


def test_rmse__is_zero_for_identical_arrays() -> None:
    data = np.array([-1.0, 3.0, 8.0])
    # Documented range: 0 is the lower limit. Documented formula: every error is 0.
    assert he.rmse(data, data) == pytest.approx(0.0, abs=1e-12)


def test_rmse__replace_nan_substitutes_the_given_value() -> None:
    sim = np.array([3.0, np.nan])
    obs = np.array([2.0, 7.0])
    # Documented replace_nan: the NaN becomes 0. Formula: errors (1, -7), sqrt(50 / 2) = 5.
    assert he.rmse(sim, obs, replace_nan=0.0) == pytest.approx(5.0)


def test_rmse__replace_inf_substitutes_the_given_value() -> None:
    sim = np.array([3.0, np.inf])
    obs = np.array([2.0, 7.0])
    # Documented replace_inf: the inf becomes 0. Formula: errors (1, -7), sqrt(50 / 2) = 5.
    assert he.rmse(sim, obs, replace_inf=0.0) == pytest.approx(5.0)


def test_rmse__inf_rows_are_dropped_by_default() -> None:
    sim = np.array([3.0, np.inf, 11.0])
    obs = np.array([2.0, 7.0, 4.0])
    # Documented replace_inf=None: row 1 is removed. Formula: errors (1, 7), sqrt(50 / 2) = 5.
    assert he.rmse(sim, obs) == pytest.approx(5.0)
