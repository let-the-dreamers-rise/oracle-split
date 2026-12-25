"""Tests for HydroErr.HydroErr, written from the documentation alone.

Every expected value is worked out from the formula in the docstring, or follows from it
as a mathematical identity.  The example outputs quoted in the documentation are not used.

Conventions
-----------
* S is the simulated array (first argument) and O the observed array (second argument).
* Three points where the documentation needs reading with care:
  - acc: the formula has 1/n in front and does not say how sigma is normalised.  The
    documented range says that 1 means perfect correlation, which holds only for the
    population standard deviation (divide by n).
  - mapd and mape: both formulas carry a "100%" factor, so results are read as percent
    (20 means 20 %).  For mapd only one test depends on that reading.
  - mean_var: the documentation does not say whether "var" divides by n or by n - 1, so
    no single absolute value is asserted; the tests hold for both.
"""
import numpy as np
import pytest

import HydroErr.HydroErr as he

LN2 = np.log(2.0)
E = np.e

# Irregular positive data for the identity tests.
SIM = np.array([5.0, 7.0, 9.5, 2.0, 4.5, 0.3, 12.0])
OBS = np.array([4.0, 7.5, 6.0, 2.5, 1.5, 0.4, 20.0])
THIRD = np.array([3.0, 1.0, 8.0, 0.7, 2.0, 5.0, 11.0])


def close(value, rel=1e-11, abs_=1e-11):
    return pytest.approx(value, rel=rel, abs=abs_)


# ----------------------------------------------------------------------------------------
# Shared checks of the four documented data-cleaning options.  Each compares a call on
# "dirty" data with a call on data cleaned by hand, so they do not depend on the metric's
# own formula.
# ----------------------------------------------------------------------------------------
CLEAN_S = np.array([2.0, 3.0, 8.0, 5.0, 6.0])
CLEAN_O = np.array([1.0, 4.0, 5.0, 7.0, 3.0])


def _with_bad(bad):
    """CLEAN_S / CLEAN_O plus one pair with `bad` in S and one pair with `bad` in O."""
    s = np.array([2.0, bad, 3.0, 8.0, 4.0, 5.0, 6.0])
    o = np.array([1.0, 9.0, 4.0, 5.0, bad, 7.0, 3.0])
    return s, o


def _check_nan_and_inf_removed(func):
    expected = func(CLEAN_S, CLEAN_O)
    assert np.isfinite(expected)
    assert func(*_with_bad(np.nan)) == close(expected)
    assert func(*_with_bad(np.inf)) == close(expected)


def _check_replacement(func):
    expected = func(*_with_bad(2.5))
    assert np.isfinite(expected)
    assert func(*_with_bad(np.nan), replace_nan=2.5) == close(expected)
    assert func(*_with_bad(np.inf), replace_inf=2.5) == close(expected)


def _check_remove_flags(func):
    expected = func(CLEAN_S, CLEAN_O)
    assert np.isfinite(expected)
    assert func(*_with_bad(-1.5), remove_neg=True) == close(expected)
    assert func(*_with_bad(0.0), remove_zero=True) == close(expected)
    s = np.array([2.0, -3.0, 3.0, 8.0, 0.0, 5.0, 6.0])
    o = np.array([1.0, 9.0, 4.0, 5.0, 2.0, 7.0, 3.0])
    assert func(s, o, remove_neg=True, remove_zero=True) == close(expected)


# ----------------------------------------------------------------------------------------
# mle = mean(ln(S / O))
# ----------------------------------------------------------------------------------------
def test_mle__hand_computed_value():
    # ln(1/2) + ln(4/2) + ln(8/2) = (-1 + 1 + 2) ln 2, divided by 3
    assert he.mle([1, 4, 8], [2, 2, 2]) == close(2 * LN2 / 3)


def test_mle__powers_of_e_against_ones():
    # ln(e) and ln(e^2): mean 1.5
    assert he.mle(simulated_array=[E, E**2], observed_array=[1.0, 1.0]) == close(1.5)


def test_mle__perfect_simulation_is_zero():
    assert he.mle(OBS, OBS) == close(0.0)


def test_mle__exp_is_ratio_of_geometric_means():
    gm_ratio = np.prod(SIM) ** (1 / SIM.size) / np.prod(OBS) ** (1 / OBS.size)
    assert np.exp(he.mle(SIM, OBS)) == close(gm_ratio)


def test_mle__swapping_arguments_changes_sign():
    assert he.mle(OBS, SIM) == close(-he.mle(SIM, OBS))


def test_mle__multiplying_simulation_adds_log_of_factor():
    assert he.mle(5 * SIM, OBS) - he.mle(SIM, OBS) == close(np.log(5.0))


def test_mle__common_unit_change_has_no_effect():
    assert he.mle(1000 * SIM, 1000 * OBS) == close(he.mle(SIM, OBS))


def test_mle__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.mle)


def test_mle__replace_nan_and_replace_inf():
    _check_replacement(he.mle)


def test_mle__remove_neg_and_remove_zero():
    _check_remove_flags(he.mle)


# ----------------------------------------------------------------------------------------
# male = mean(|ln(S / O)|)
# ----------------------------------------------------------------------------------------
def test_male__hand_computed_value():
    # (1 + 1 + 2) ln 2 / 3
    assert he.male([1, 4, 8], [2, 2, 2]) == close(4 * LN2 / 3)


def test_male__opposite_errors_do_not_cancel():
    # |ln 2| and |ln 1/2|
    assert he.male(simulated_array=[2, 1], observed_array=[1, 2]) == close(LN2)


def test_male__perfect_simulation_is_zero():
    assert he.male(OBS, OBS) == close(0.0)


def test_male__constant_factor_gives_its_absolute_log():
    assert he.male(3 * OBS, OBS) == close(np.log(3.0))
    assert he.male(OBS / 3, OBS) == close(np.log(3.0))


def test_male__symmetric_in_arguments():
    assert he.male(SIM, OBS) == close(he.male(OBS, SIM))


def test_male__common_unit_change_has_no_effect():
    assert he.male(0.001 * SIM, 0.001 * OBS) == close(he.male(SIM, OBS))


def test_male__not_smaller_than_absolute_mle():
    assert he.male(SIM, OBS) > abs(he.mle(SIM, OBS))
    # Equal when all errors have the same sign.
    over = OBS * np.array([1.1, 2.0, 1.5, 3.0, 1.0, 4.0, 1.2])
    assert he.male(over, OBS) == close(he.mle(over, OBS))


def test_male__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.male)


def test_male__replace_nan_and_replace_inf():
    _check_replacement(he.male)


def test_male__remove_neg_and_remove_zero():
    _check_remove_flags(he.male)


# ----------------------------------------------------------------------------------------
# msle = mean(ln(S / O)^2)
# ----------------------------------------------------------------------------------------
def test_msle__hand_computed_value():
    # (1 + 1 + 4) (ln 2)^2 / 3
    assert he.msle([1, 4, 8], [2, 2, 2]) == close(2 * LN2**2)


def test_msle__powers_of_e_against_ones():
    # (1^2 + 3^2) / 2
    assert he.msle(simulated_array=[E, E**3], observed_array=[1.0, 1.0]) == close(5.0)


def test_msle__perfect_simulation_is_zero():
    assert he.msle(OBS, OBS) == close(0.0)


def test_msle__constant_factor_gives_its_squared_log():
    assert he.msle(4 * OBS, OBS) == close(np.log(4.0) ** 2)


def test_msle__symmetric_in_arguments():
    assert he.msle(SIM, OBS) == close(he.msle(OBS, SIM))


def test_msle__common_unit_change_has_no_effect():
    assert he.msle(1000 * SIM, 1000 * OBS) == close(he.msle(SIM, OBS))


def test_msle__equals_squared_bias_plus_variance_of_log_ratios():
    log_ratio = np.log(SIM) - np.log(OBS)
    assert he.msle(SIM, OBS) == close(np.mean(log_ratio) ** 2 + np.var(log_ratio))


def test_msle__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.msle)


def test_msle__replace_nan_and_replace_inf():
    _check_replacement(he.msle)


def test_msle__remove_neg_and_remove_zero():
    _check_remove_flags(he.msle)


# ----------------------------------------------------------------------------------------
# acc = (1/n) sum((S - mean S)(O - mean O)) / (sigma_o sigma_s)
# The first three tests fix the normalisation (documented range: 1 is perfect
# correlation); the others hold for any normalisation that depends on n alone.
# ----------------------------------------------------------------------------------------
def test_acc__perfect_positive_correlation_is_one():
    obs = np.array([1.0, 2.0, 4.0, 7.0])
    assert he.acc(2 * obs + 3, obs) == close(1.0)


def test_acc__perfect_negative_correlation_is_minus_one():
    obs = np.array([1.0, 2.0, 4.0, 7.0])
    assert he.acc(10 - obs, obs) == close(-1.0)


def test_acc__hand_computed_value():
    # Deviations of O: -1.5 -.5 .5 1.5; of S: -1.5 .5 -.5 1.5
    # mean product = 4/4, both population variances = 5/4  ->  1 / 1.25
    assert he.acc(simulated_array=[1, 3, 2, 4], observed_array=[1, 2, 3, 4]) == close(0.8)


def test_acc__ratio_to_perfect_correlation():
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    assert he.acc([1.0, 3.0, 2.0, 4.0], obs) / he.acc(obs, obs) == close(0.8)


def test_acc__uncorrelated_anomalies_give_zero():
    # S is symmetric about the middle and O is linear: the sum of products is 0
    assert he.acc([1.0, -1.0, -1.0, 1.0], [1.0, 2.0, 3.0, 4.0]) == close(0.0)


def test_acc__unchanged_by_shift_and_positive_scale():
    assert he.acc(3 * SIM + 20, 0.5 * OBS - 4) == close(he.acc(SIM, OBS))


def test_acc__negated_simulation_changes_sign():
    assert he.acc(-SIM, OBS) == close(-he.acc(SIM, OBS))


def test_acc__symmetric_in_arguments():
    assert he.acc(SIM, OBS) == close(he.acc(OBS, SIM))


def test_acc__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.acc)


def test_acc__replace_nan_and_replace_inf():
    _check_replacement(he.acc)


def test_acc__remove_neg_and_remove_zero():
    _check_remove_flags(he.acc)


# ----------------------------------------------------------------------------------------
# mapd = 100 % * sum|S - O| / sum|O|
# Only the first test depends on the result being given in percent.
# ----------------------------------------------------------------------------------------
def test_mapd__value_in_percent():
    # sum|S - O| = 1 + 1 + 0 = 2, sum|O| = 10  ->  20 %
    assert he.mapd([3, 3, 4], [2, 4, 4]) == close(20.0)


def test_mapd__perfect_simulation_is_zero():
    assert he.mapd(OBS, OBS) == close(0.0)


def test_mapd__is_ratio_of_sums_not_mean_of_ratios():
    # 1/10 in the first case, 2/20 in the second
    assert he.mapd([2, 9], [1, 9]) == close(he.mapd([11, 11], [10, 10]))


def test_mapd__proportional_to_error_size():
    err = np.array([0.5, -1.0, 0.25, 2.0, -0.5, 0.1, 3.0])
    base = he.mapd(OBS + err, OBS)
    assert base > 0
    assert he.mapd(OBS + 3 * err, OBS) == close(3 * base)
    assert he.mapd(OBS - err, OBS) == close(base)


def test_mapd__normalised_by_observed_not_simulated():
    # Swapping changes only the denominator: sum|O| = 4 against sum|S| = 8
    assert he.mapd([4, 4], [2, 2]) == close(2 * he.mapd([2, 2], [4, 4]))


def test_mapd__negative_observations_count_by_absolute_value():
    # 2/4 in both cases; without |O| the first denominator would be 0
    assert he.mapd([-1, 3], [-2, 2]) == close(he.mapd([3, 3], [2, 2]))


def test_mapd__single_zero_observation_is_allowed():
    # (1 + 0)/(0 + 4) = 2/8
    assert he.mapd([1, 4], [0, 4]) == close(he.mapd([5, 5], [4, 4]))


def test_mapd__common_unit_change_has_no_effect():
    assert he.mapd(1000 * SIM, 1000 * OBS) == close(he.mapd(SIM, OBS))


def test_mapd__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.mapd)


def test_mapd__replace_nan_and_replace_inf():
    _check_replacement(he.mapd)


def test_mapd__remove_neg_and_remove_zero():
    _check_remove_flags(he.mapd)


# ----------------------------------------------------------------------------------------
# H7 = (S - O) / min(O, S), taken pair by pair.
# For S = [2, 3, 4], O = [1, 4, 4]: H7 = [1, -1/3, 0]
# ----------------------------------------------------------------------------------------
def test_h7_mhe__hand_computed_value():
    assert he.h7_mhe([2, 3, 4], [1, 4, 4]) == close(2 / 9)


def test_h7_mhe__divides_by_observed_when_simulated_is_larger():
    # 1/1 and 2/4
    assert he.h7_mhe(simulated_array=[2, 6], observed_array=[1, 4]) == close(0.75)


def test_h7_mhe__divides_by_simulated_when_simulated_is_smaller():
    # -1/1 and -2/4
    assert he.h7_mhe([1, 4], [2, 6]) == close(-0.75)


def test_h7_mhe__constant_factor():
    assert he.h7_mhe(3 * OBS, OBS) == close(2.0)
    assert he.h7_mhe(OBS / 3, OBS) == close(-2.0)


def test_h7_mhe__perfect_simulation_is_zero():
    assert he.h7_mhe(OBS, OBS) == close(0.0)


def test_h7_mhe__swapping_arguments_changes_sign():
    assert he.h7_mhe(OBS, SIM) == close(-he.h7_mhe(SIM, OBS))


def test_h7_mhe__each_pair_uses_its_own_minimum():
    # The mean over joined data is the average of the means over two equal halves.
    s1, o1, s2, o2 = SIM[:3], OBS[:3], SIM[3:6], OBS[3:6]
    joined = he.h7_mhe(np.concatenate([s1, s2]), np.concatenate([o1, o2]))
    assert joined == close((he.h7_mhe(s1, o1) + he.h7_mhe(s2, o2)) / 2)


def test_h7_mhe__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.h7_mhe)


def test_h7_mhe__replace_nan_and_replace_inf():
    _check_replacement(he.h7_mhe)


def test_h7_mhe__remove_neg_and_remove_zero():
    _check_remove_flags(he.h7_mhe)


def test_h7_mahe__hand_computed_value():
    assert he.h7_mahe([2, 3, 4], [1, 4, 4]) == close(4 / 9)


def test_h7_mahe__over_and_under_estimates_do_not_cancel():
    # 1/1 and |-1|/1
    assert he.h7_mahe(simulated_array=[2, 1], observed_array=[1, 2]) == close(1.0)


def test_h7_mahe__constant_factor_both_directions():
    assert he.h7_mahe(3 * OBS, OBS) == close(2.0)
    assert he.h7_mahe(OBS / 3, OBS) == close(2.0)


def test_h7_mahe__perfect_simulation_is_zero():
    assert he.h7_mahe(OBS, OBS) == close(0.0)


def test_h7_mahe__symmetric_in_arguments():
    assert he.h7_mahe(SIM, OBS) == close(he.h7_mahe(OBS, SIM))


def test_h7_mahe__common_unit_change_has_no_effect():
    assert he.h7_mahe(1000 * SIM, 1000 * OBS) == close(he.h7_mahe(SIM, OBS))


def test_h7_mahe__at_least_mean_absolute_log_ratio():
    # |q - 1| / min(q, 1) >= |ln q| for every q > 0
    assert he.h7_mahe(SIM, OBS) > np.mean(np.abs(np.log(SIM / OBS)))


def test_h7_mahe__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.h7_mahe)


def test_h7_mahe__replace_nan_and_replace_inf():
    _check_replacement(he.h7_mahe)


def test_h7_mahe__remove_neg_and_remove_zero():
    _check_remove_flags(he.h7_mahe)


def test_h7_rmshe__hand_computed_value():
    # sqrt((1 + 1/9 + 0) / 3)
    assert he.h7_rmshe([2, 3, 4], [1, 4, 4]) == close(np.sqrt(10 / 27))


def test_h7_rmshe__second_hand_computed_value():
    # H7 = 3/1 and -4/1  ->  sqrt((9 + 16) / 2)
    assert he.h7_rmshe(simulated_array=[4, 1], observed_array=[1, 5]) == close(np.sqrt(12.5))


def test_h7_rmshe__constant_factor_both_directions():
    assert he.h7_rmshe(3 * OBS, OBS) == close(2.0)
    assert he.h7_rmshe(OBS / 3, OBS) == close(2.0)


def test_h7_rmshe__perfect_simulation_is_zero():
    assert he.h7_rmshe(OBS, OBS) == close(0.0)


def test_h7_rmshe__symmetric_in_arguments():
    assert he.h7_rmshe(SIM, OBS) == close(he.h7_rmshe(OBS, SIM))


def test_h7_rmshe__between_mahe_and_root_n_times_mahe():
    mahe = he.h7_mahe(SIM, OBS)
    assert mahe < he.h7_rmshe(SIM, OBS) < np.sqrt(SIM.size) * mahe


def test_h7_rmshe__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.h7_rmshe)


def test_h7_rmshe__replace_nan_and_replace_inf():
    _check_replacement(he.h7_rmshe)


def test_h7_rmshe__remove_neg_and_remove_zero():
    _check_remove_flags(he.h7_rmshe)


# ----------------------------------------------------------------------------------------
# H8 = (S - O) / max(O, S), taken pair by pair.
# For S = [2, 3, 4], O = [1, 4, 4]: H8 = [1/2, -1/4, 0]
# ----------------------------------------------------------------------------------------
def test_h8_mhe__hand_computed_value():
    assert he.h8_mhe([2, 3, 4], [1, 4, 4]) == close(1 / 12)


def test_h8_mhe__divides_by_simulated_when_simulated_is_larger():
    # 1/2 and 2/8
    assert he.h8_mhe(simulated_array=[2, 8], observed_array=[1, 6]) == close(0.375)


def test_h8_mhe__divides_by_observed_when_simulated_is_smaller():
    # -1/2 and -2/8
    assert he.h8_mhe([1, 6], [2, 8]) == close(-0.375)


def test_h8_mhe__constant_factor():
    assert he.h8_mhe(4 * OBS, OBS) == close(0.75)
    assert he.h8_mhe(OBS / 4, OBS) == close(-0.75)


def test_h8_mhe__perfect_simulation_is_zero():
    assert he.h8_mhe(OBS, OBS) == close(0.0)


def test_h8_mhe__swapping_arguments_changes_sign():
    assert he.h8_mhe(OBS, SIM) == close(-he.h8_mhe(SIM, OBS))


def test_h8_mhe__each_pair_uses_its_own_maximum():
    s1, o1, s2, o2 = SIM[:3], OBS[:3], SIM[3:6], OBS[3:6]
    joined = he.h8_mhe(np.concatenate([s1, s2]), np.concatenate([o1, o2]))
    assert joined == close((he.h8_mhe(s1, o1) + he.h8_mhe(s2, o2)) / 2)


def test_h8_mhe__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.h8_mhe)


def test_h8_mhe__replace_nan_and_replace_inf():
    _check_replacement(he.h8_mhe)


def test_h8_mhe__remove_neg_and_remove_zero():
    _check_remove_flags(he.h8_mhe)


def test_h8_mahe__hand_computed_value():
    assert he.h8_mahe([2, 3, 4], [1, 4, 4]) == close(0.25)


def test_h8_mahe__over_and_under_estimates_do_not_cancel():
    # 1/2 and |-1|/2
    assert he.h8_mahe(simulated_array=[2, 1], observed_array=[1, 2]) == close(0.5)


def test_h8_mahe__constant_factor_both_directions():
    assert he.h8_mahe(4 * OBS, OBS) == close(0.75)
    assert he.h8_mahe(OBS / 4, OBS) == close(0.75)


def test_h8_mahe__perfect_simulation_is_zero():
    assert he.h8_mahe(OBS, OBS) == close(0.0)


def test_h8_mahe__symmetric_in_arguments():
    assert he.h8_mahe(SIM, OBS) == close(he.h8_mahe(OBS, SIM))


def test_h8_mahe__below_one_for_positive_data():
    # |S - O| < max(S, O) when both are positive; here H8 = 0.999 and -0.999
    assert he.h8_mahe([1000.0, 1.0], [1.0, 1000.0]) == close(0.999)


def test_h8_mahe__at_most_mean_absolute_log_ratio():
    # |q - 1| / max(q, 1) <= |ln q| for every q > 0
    assert he.h8_mahe(SIM, OBS) < np.mean(np.abs(np.log(SIM / OBS)))


def test_h8_mahe__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.h8_mahe)


def test_h8_mahe__replace_nan_and_replace_inf():
    _check_replacement(he.h8_mahe)


def test_h8_mahe__remove_neg_and_remove_zero():
    _check_remove_flags(he.h8_mahe)


def test_h8_rmshe__hand_computed_value():
    # sqrt((1/4 + 1/16 + 0) / 3)
    assert he.h8_rmshe([2, 3, 4], [1, 4, 4]) == close(np.sqrt(5 / 48))


def test_h8_rmshe__second_hand_computed_value():
    # H8 = 3/5 and -4/5  ->  sqrt((0.36 + 0.64) / 2)
    assert he.h8_rmshe(simulated_array=[5, 1], observed_array=[2, 5]) == close(np.sqrt(0.5))


def test_h8_rmshe__constant_factor_both_directions():
    assert he.h8_rmshe(4 * OBS, OBS) == close(0.75)
    assert he.h8_rmshe(OBS / 4, OBS) == close(0.75)


def test_h8_rmshe__perfect_simulation_is_zero():
    assert he.h8_rmshe(OBS, OBS) == close(0.0)


def test_h8_rmshe__symmetric_in_arguments():
    assert he.h8_rmshe(SIM, OBS) == close(he.h8_rmshe(OBS, SIM))


def test_h8_rmshe__between_mahe_and_root_n_times_mahe():
    mahe = he.h8_mahe(SIM, OBS)
    assert mahe < he.h8_rmshe(SIM, OBS) < np.sqrt(SIM.size) * mahe


def test_h8_rmshe__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.h8_rmshe)


def test_h8_rmshe__replace_nan_and_replace_inf():
    _check_replacement(he.h8_rmshe)


def test_h8_rmshe__remove_neg_and_remove_zero():
    _check_remove_flags(he.h8_rmshe)


# ----------------------------------------------------------------------------------------
# H10 = ln(S / O)
# For S = [1, 4, 8], O = [2, 2, 2]: H10 = [-1, 1, 2] ln 2
# ----------------------------------------------------------------------------------------
def test_h10_mhe__hand_computed_value():
    assert he.h10_mhe([1, 4, 8], [2, 2, 2]) == close(2 * LN2 / 3)


def test_h10_mhe__powers_of_e_against_ones():
    assert he.h10_mhe(simulated_array=[E, E**4], observed_array=[1.0, 1.0]) == close(2.5)


def test_h10_mhe__perfect_simulation_is_zero():
    assert he.h10_mhe(OBS, OBS) == close(0.0)


def test_h10_mhe__constant_factor_gives_its_log():
    assert he.h10_mhe(7 * OBS, OBS) == close(np.log(7.0))


def test_h10_mhe__swapping_arguments_changes_sign():
    assert he.h10_mhe(OBS, SIM) == close(-he.h10_mhe(SIM, OBS))


def test_h10_mhe__successive_changes_add_up():
    # ln(c/a) = ln(c/b) + ln(b/a)
    total = he.h10_mhe(THIRD, OBS)
    assert total == close(he.h10_mhe(THIRD, SIM) + he.h10_mhe(SIM, OBS))


def test_h10_mhe__same_formula_as_mle():
    assert he.h10_mhe(SIM, OBS) == close(he.mle(SIM, OBS))


def test_h10_mhe__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.h10_mhe)


def test_h10_mhe__replace_nan_and_replace_inf():
    _check_replacement(he.h10_mhe)


def test_h10_mhe__remove_neg_and_remove_zero():
    _check_remove_flags(he.h10_mhe)


def test_h10_mahe__hand_computed_value():
    assert he.h10_mahe([1, 4, 8], [2, 2, 2]) == close(4 * LN2 / 3)


def test_h10_mahe__powers_of_e_do_not_cancel():
    # |1| and |-3|
    assert he.h10_mahe(simulated_array=[E, E**-3], observed_array=[1.0, 1.0]) == close(2.0)


def test_h10_mahe__perfect_simulation_is_zero():
    assert he.h10_mahe(OBS, OBS) == close(0.0)


def test_h10_mahe__constant_factor_both_directions():
    assert he.h10_mahe(7 * OBS, OBS) == close(np.log(7.0))
    assert he.h10_mahe(OBS / 7, OBS) == close(np.log(7.0))


def test_h10_mahe__symmetric_in_arguments():
    assert he.h10_mahe(SIM, OBS) == close(he.h10_mahe(OBS, SIM))


def test_h10_mahe__common_unit_change_has_no_effect():
    assert he.h10_mahe(1000 * SIM, 1000 * OBS) == close(he.h10_mahe(SIM, OBS))


def test_h10_mahe__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.h10_mahe)


def test_h10_mahe__replace_nan_and_replace_inf():
    _check_replacement(he.h10_mahe)


def test_h10_mahe__remove_neg_and_remove_zero():
    _check_remove_flags(he.h10_mahe)


def test_h10_rmshe__hand_computed_value():
    # sqrt((1 + 1 + 4) / 3) ln 2
    assert he.h10_rmshe([1, 4, 8], [2, 2, 2]) == close(np.sqrt(2.0) * LN2)


def test_h10_rmshe__powers_of_e_against_ones():
    # sqrt((3^2 + 4^2) / 2)
    result = he.h10_rmshe(simulated_array=[E**3, E**-4], observed_array=[1.0, 1.0])
    assert result == close(np.sqrt(12.5))


def test_h10_rmshe__perfect_simulation_is_zero():
    assert he.h10_rmshe(OBS, OBS) == close(0.0)


def test_h10_rmshe__constant_factor_both_directions():
    assert he.h10_rmshe(7 * OBS, OBS) == close(np.log(7.0))
    assert he.h10_rmshe(OBS / 7, OBS) == close(np.log(7.0))


def test_h10_rmshe__symmetric_in_arguments():
    assert he.h10_rmshe(SIM, OBS) == close(he.h10_rmshe(OBS, SIM))


def test_h10_rmshe__square_equals_msle():
    assert he.h10_rmshe(SIM, OBS) ** 2 == close(he.msle(SIM, OBS))


def test_h10_rmshe__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.h10_rmshe)


def test_h10_rmshe__replace_nan_and_replace_inf():
    _check_replacement(he.h10_rmshe)


def test_h10_rmshe__remove_neg_and_remove_zero():
    _check_remove_flags(he.h10_rmshe)


# ----------------------------------------------------------------------------------------
# mean_var = var(ln O) - var(ln S)
# The documentation does not say whether var divides by n or n - 1.
# ----------------------------------------------------------------------------------------
def test_mean_var__constant_simulation_leaves_variance_of_log_observed():
    # ln O = [0, 1, 2]: sum of squared deviations 2, so 2/3 (n) or 1 (n - 1)
    result = he.mean_var([5.0, 5.0, 5.0], [1.0, E, E**2])
    assert result == close(2 / 3) or result == close(1.0)


def test_mean_var__constant_observed_leaves_minus_variance_of_log_simulated():
    result = he.mean_var(simulated_array=[1.0, E, E**2], observed_array=[5.0, 5.0, 5.0])
    assert result == close(-2 / 3) or result == close(-1.0)


def test_mean_var__squared_observations():
    # var(ln O^2) = 4 var(ln O), so the difference is -3 var(ln O)
    var_log_obs = he.mean_var(np.full(OBS.size, 2.0), OBS)
    assert var_log_obs > 0
    assert he.mean_var(OBS**2, OBS) == close(-3 * var_log_obs)


def test_mean_var__identical_series_give_zero():
    assert he.mean_var(OBS, OBS) == close(0.0)


def test_mean_var__reciprocal_simulation_gives_zero():
    # ln(1/O) = -ln O has the same variance as ln O
    assert he.mean_var(1 / OBS, OBS) == close(0.0)


def test_mean_var__scale_of_either_series_does_not_matter():
    assert he.mean_var(10 * SIM, 0.2 * OBS) == close(he.mean_var(SIM, OBS))


def test_mean_var__swapping_arguments_changes_sign():
    result = he.mean_var(SIM, OBS)
    assert abs(result) > 1e-3
    assert he.mean_var(OBS, SIM) == close(-result)


def test_mean_var__pairing_does_not_matter():
    # Each variance depends on its own series only.
    assert he.mean_var(SIM[::-1], OBS) == close(he.mean_var(SIM, OBS))


def test_mean_var__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.mean_var)


def test_mean_var__replace_nan_and_replace_inf():
    _check_replacement(he.mean_var)


def test_mean_var__remove_neg_and_remove_zero():
    _check_remove_flags(he.mean_var)


# ----------------------------------------------------------------------------------------
# rmse = sqrt(mean((S - O)^2))
# ----------------------------------------------------------------------------------------
def test_rmse__hand_computed_value():
    # errors 3 and 4: sqrt(25 / 2)
    assert he.rmse([4, 6], [1, 2]) == close(np.sqrt(12.5))


def test_rmse__constant_offset_gives_its_absolute_value():
    assert he.rmse(OBS + 2.5, OBS) == close(2.5)
    assert he.rmse(OBS - 2.5, OBS) == close(2.5)


def test_rmse__perfect_simulation_is_zero():
    assert he.rmse(OBS, OBS) == close(0.0)


def test_rmse__symmetric_in_arguments():
    assert he.rmse(SIM, OBS) == close(he.rmse(OBS, SIM))


def test_rmse__scales_with_the_units():
    assert he.rmse(-3 * SIM, -3 * OBS) == close(3 * he.rmse(SIM, OBS))


def test_rmse__single_error_reaches_root_n_times_mae():
    # errors 0, 0, 0, 8: MAE = 2, RMSE = sqrt(4) * 2
    result = he.rmse(simulated_array=[1, 2, 3, 12], observed_array=[1, 2, 3, 4])
    assert result == close(4.0)


def test_rmse__squared_is_squared_bias_plus_error_variance():
    err = SIM - OBS
    assert he.rmse(SIM, OBS) ** 2 == close(np.mean(err) ** 2 + np.var(err))


def test_rmse__negatives_and_zeros_kept_by_default():
    # errors 1, -7, 0: sqrt(50 / 3)
    assert he.rmse([-1, 0, 5], [-2, 7, 5]) == close(np.sqrt(50 / 3))


def test_rmse__remove_neg_keeps_zeros():
    # The pair (-1, -2) goes; errors -7 and 0 stay: sqrt(49 / 2)
    assert he.rmse([-1, 0, 5], [-2, 7, 5], remove_neg=True) == close(np.sqrt(24.5))


def test_rmse__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.rmse)


def test_rmse__replace_nan_and_replace_inf():
    _check_replacement(he.rmse)


def test_rmse__remove_neg_and_remove_zero():
    _check_remove_flags(he.rmse)


# ----------------------------------------------------------------------------------------
# nse = 1 - sum((S - O)^2) / sum((O - mean O)^2)
# ----------------------------------------------------------------------------------------
def test_nse__hand_computed_value():
    # SSE = 1 + 1 = 2, sum of squares about the mean = 10
    assert he.nse([2, 2, 3, 4, 4], [1, 2, 3, 4, 5]) == close(0.8)


def test_nse__perfect_simulation_is_one():
    assert he.nse(OBS, OBS) == close(1.0)


def test_nse__mean_of_observations_as_simulation_is_zero():
    assert he.nse(np.full(OBS.size, OBS.mean()), OBS) == close(0.0)


def test_nse__worse_than_the_mean_is_negative():
    # SSE = 16 + 4 + 0 + 4 + 16 = 40: 1 - 40/10
    result = he.nse(simulated_array=[5, 4, 3, 2, 1], observed_array=[1, 2, 3, 4, 5])
    assert result == close(-3.0)


def test_nse__normalised_by_observed_variation():
    # SSE = 14; sum of squares 2 for [1, 2, 3] and 8 for [2, 4, 6]
    assert he.nse([2, 4, 6], [1, 2, 3]) == close(-6.0)
    assert he.nse([1, 2, 3], [2, 4, 6]) == close(-0.75)


def test_nse__unchanged_by_common_shift_and_scale():
    assert he.nse(1.8 * SIM + 32, 1.8 * OBS + 32) == close(he.nse(SIM, OBS))


def test_nse__least_squares_fit_gives_squared_correlation():
    slope, intercept = np.polyfit(THIRD, OBS, 1)
    r = np.corrcoef(THIRD, OBS)[0, 1]
    assert he.nse(slope * THIRD + intercept, OBS) == close(r**2, rel=1e-9)


def test_nse__correlation_spread_bias_decomposition():
    # NSE = 2 a r - a^2 - b^2 with a = sd(S)/sd(O), b = (mean S - mean O)/sd(O)
    r = np.corrcoef(SIM, OBS)[0, 1]
    a = SIM.std() / OBS.std()
    b = (SIM.mean() - OBS.mean()) / OBS.std()
    assert he.nse(SIM, OBS) == close(2 * a * r - a**2 - b**2)


def test_nse__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.nse)


def test_nse__replace_nan_and_replace_inf():
    _check_replacement(he.nse)


def test_nse__remove_neg_and_remove_zero():
    _check_remove_flags(he.nse)


# ----------------------------------------------------------------------------------------
# mape = (100 % / n) * sum|(S - O) / O|
# ----------------------------------------------------------------------------------------
def test_mape__hand_computed_value():
    # (1/2 + 1/4 + 0) / 3 = 25 %
    assert he.mape([3, 3, 5], [2, 4, 5]) == close(25.0)


def test_mape__constant_relative_error():
    assert he.mape(1.1 * OBS, OBS) == close(10.0)
    assert he.mape(0.9 * OBS, OBS) == close(10.0)


def test_mape__perfect_simulation_is_zero():
    assert he.mape(OBS, OBS) == close(0.0)


def test_mape__zero_simulation_is_one_hundred_percent():
    assert he.mape(simulated_array=[0, 0, 0], observed_array=[2, 5, 9]) == close(100.0)


def test_mape__negative_observations_count_by_absolute_value():
    # |1/-2| and |-1/4|: 37.5 %
    assert he.mape([-1, 3], [-2, 4]) == close(37.5)


def test_mape__normalised_by_observed_not_simulated():
    assert he.mape([4, 4], [2, 2]) == close(100.0)
    assert he.mape([2, 2], [4, 4]) == close(50.0)


def test_mape__is_mean_of_ratios_not_ratio_of_sums():
    # |1/1| and 0: 50 %, although the total error is only 1/10 of the total
    assert he.mape([2, 9], [1, 9]) == close(50.0)


def test_mape__common_unit_change_has_no_effect():
    assert he.mape(1000 * SIM, 1000 * OBS) == close(he.mape(SIM, OBS))


def test_mape__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.mape)


def test_mape__replace_nan_and_replace_inf():
    _check_replacement(he.mape)


def test_mape__remove_neg_and_remove_zero():
    _check_remove_flags(he.mape)


# ----------------------------------------------------------------------------------------
# pearson_r
# ----------------------------------------------------------------------------------------
def test_pearson_r__hand_computed_value():
    # sum of products 4, both sums of squares 5
    assert he.pearson_r([1, 3, 2, 4], [1, 2, 3, 4]) == close(0.8)


def test_pearson_r__perfect_linear_relations():
    obs = np.array([1.0, 2.0, 4.0, 7.0])
    assert he.pearson_r(2 * obs + 3, obs) == close(1.0)
    assert he.pearson_r(10 - 0.5 * obs, obs) == close(-1.0)


def test_pearson_r__orthogonal_deviations_give_zero():
    result = he.pearson_r(simulated_array=[1, -1, -1, 1], observed_array=[1, 2, 3, 4])
    assert result == close(0.0)


def test_pearson_r__unchanged_by_shift_and_positive_scale():
    assert he.pearson_r(3 * SIM + 20, 0.5 * OBS - 4) == close(he.pearson_r(SIM, OBS))


def test_pearson_r__negated_simulation_changes_sign():
    assert he.pearson_r(-SIM, OBS) == close(-he.pearson_r(SIM, OBS))


def test_pearson_r__symmetric_in_arguments():
    assert he.pearson_r(SIM, OBS) == close(he.pearson_r(OBS, SIM))


def test_pearson_r__agrees_with_numpy_corrcoef():
    assert he.pearson_r(SIM, OBS) == close(np.corrcoef(SIM, OBS)[0, 1])


def test_pearson_r__square_is_product_of_regression_slopes():
    product = np.polyfit(SIM, OBS, 1)[0] * np.polyfit(OBS, SIM, 1)[0]
    assert he.pearson_r(SIM, OBS) ** 2 == close(product, rel=1e-9)


def test_pearson_r__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.pearson_r)


def test_pearson_r__replace_nan_and_replace_inf():
    _check_replacement(he.pearson_r)


def test_pearson_r__remove_neg_and_remove_zero():
    _check_remove_flags(he.pearson_r)


# ----------------------------------------------------------------------------------------
# h1_mhe = mean((S - O) / O)
# ----------------------------------------------------------------------------------------
def test_h1_mhe__hand_computed_value():
    # (1/2 - 1/4 + 0) / 3
    assert he.h1_mhe([3, 3, 5], [2, 4, 5]) == close(1 / 12)


def test_h1_mhe__constant_factor():
    assert he.h1_mhe(3 * OBS, OBS) == close(2.0)
    assert he.h1_mhe(OBS / 4, OBS) == close(-0.75)


def test_h1_mhe__perfect_simulation_is_zero():
    assert he.h1_mhe(OBS, OBS) == close(0.0)


def test_h1_mhe__zero_simulation_is_minus_one():
    assert he.h1_mhe(simulated_array=[0, 0, 0], observed_array=[2, 5, 9]) == close(-1.0)


def test_h1_mhe__equals_mean_ratio_minus_one():
    assert he.h1_mhe(SIM, OBS) == close(np.mean(SIM / OBS) - 1)


def test_h1_mhe__signed_denominator():
    # (-1 + 2)/(-2) = -1/2 and (3 - 4)/4 = -1/4
    assert he.h1_mhe([-1, 3], [-2, 4]) == close(-0.375)


def test_h1_mhe__not_antisymmetric():
    # Doubling is +1, the way back is -1/2
    assert he.h1_mhe([2, 4], [1, 2]) == close(1.0)
    assert he.h1_mhe([1, 2], [2, 4]) == close(-0.5)


def test_h1_mhe__nan_and_inf_pairs_removed_by_default():
    _check_nan_and_inf_removed(he.h1_mhe)


def test_h1_mhe__replace_nan_and_replace_inf():
    _check_replacement(he.h1_mhe)


def test_h1_mhe__remove_neg_and_remove_zero():
    _check_remove_flags(he.h1_mhe)
