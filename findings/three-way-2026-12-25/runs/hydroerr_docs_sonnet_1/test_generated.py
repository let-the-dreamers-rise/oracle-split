"""Tests for HydroErr.HydroErr, written from SPEC.md only.

Expected values come from the documented formulas or from mathematical identities
that follow from them. The example outputs in the spec are not used.

Deliberately not tested, because the documentation does not say what happens:
empty input (or every pair removed), unequal lengths, zero denominators
(constant series, O_i = 0), negative or zero values with remove_neg/remove_zero
left False, -inf, and the order in which replacement and removal interact.
"""
import numpy as np
import pytest

import HydroErr.HydroErr as he

LN2 = np.log(2.0)

# Small series for hand calculation.
#   S/O     = 2,  1/2,  1,  1/4
#   S-O     = 1,  -4,   0,  -3
SIM = np.array([2.0, 4.0, 8.0, 1.0])
OBS = np.array([1.0, 8.0, 8.0, 4.0])

# A longer positive series for identity and data-cleaning tests.
S6 = np.array([5.0, 7.0, 9.0, 2.0, 4.5, 6.7])
O6 = np.array([4.7, 6.0, 10.0, 2.5, 4.0, 6.8])


def close(actual, expected):
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)


def with_bad_pairs(bad):
    """S6/O6 with two extra pairs: `bad` once in sim only and once in obs only."""
    sim = np.insert(S6, [1, 4], [bad, 30.0])
    obs = np.insert(O6, [1, 4], [8.0, bad])
    return sim, obs


def check_removed(func, bad, **kwargs):
    sim, obs = with_bad_pairs(bad)
    close(func(sim, obs, **kwargs), func(S6, O6))


def check_replaced(func, bad, keyword, value):
    sim, obs = with_bad_pairs(bad)
    exp_sim, exp_obs = with_bad_pairs(value)
    close(func(sim, obs, **{keyword: value}), func(exp_sim, exp_obs))


def check_all_options(func):
    """All cleaning options at once, with one offending pair of each kind."""
    sim = np.concatenate([S6, [np.nan, 3.0, -2.0, 0.0]])
    obs = np.concatenate([O6, [3.0, np.inf, 5.0, 5.0]])
    close(func(sim, obs, remove_neg=True, remove_zero=True), func(S6, O6))


def check_list_input(func):
    close(func(S6.tolist(), O6.tolist()), func(S6, O6))


def check_integer_input(func):
    sim = np.array([2, 4, 8, 1])
    obs = np.array([1, 8, 8, 4])
    close(func(sim, obs), func(SIM, OBS))


def check_pair_order(func):
    order = [3, 0, 5, 1, 4, 2]
    close(func(S6[order], O6[order]), func(S6, O6))


def check_return_type(func):
    assert isinstance(func(S6, O6), np.floating)


# -------------------- mle --------------------


def test_mle__documented_formula_on_hand_computed_data():
    close(he.mle(SIM, OBS), -0.5 * LN2)


def test_mle__identical_series_give_zero():
    close(he.mle(O6, O6), 0.0)


def test_mle__swapping_arguments_flips_sign():
    close(he.mle(O6, S6), -he.mle(S6, O6))


def test_mle__common_positive_scale_changes_nothing():
    close(he.mle(1000 * S6, 1000 * O6), he.mle(S6, O6))


def test_mle__constant_ratio_gives_log_of_ratio():
    close(he.mle(3.0 * O6, O6), np.log(3.0))


def test_mle__nan_pairs_are_removed():
    check_removed(he.mle, np.nan)


def test_mle__inf_pairs_are_removed():
    check_removed(he.mle, np.inf)


def test_mle__replace_nan_substitutes_the_value():
    check_replaced(he.mle, np.nan, "replace_nan", 3.5)


def test_mle__replace_inf_substitutes_the_value():
    check_replaced(he.mle, np.inf, "replace_inf", 3.5)


def test_mle__remove_neg_drops_pairs():
    check_removed(he.mle, -3.0, remove_neg=True)


def test_mle__remove_zero_drops_pairs():
    check_removed(he.mle, 0.0, remove_zero=True)


def test_mle__all_cleaning_options_together():
    check_all_options(he.mle)


def test_mle__accepts_lists():
    check_list_input(he.mle)


def test_mle__accepts_integer_arrays():
    check_integer_input(he.mle)


def test_mle__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.mle)


def test_mle__returns_numpy_floating():
    check_return_type(he.mle)


# -------------------- male --------------------


def test_male__documented_formula_on_hand_computed_data():
    close(he.male(SIM, OBS), LN2)


def test_male__identical_series_give_zero():
    close(he.male(O6, O6), 0.0)


def test_male__swapping_arguments_changes_nothing():
    close(he.male(O6, S6), he.male(S6, O6))


def test_male__common_positive_scale_changes_nothing():
    close(he.male(1000 * S6, 1000 * O6), he.male(S6, O6))


def test_male__constant_ratio_below_one_gives_positive_log():
    close(he.male(0.25 * O6, O6), np.log(4.0))


def test_male__nan_pairs_are_removed():
    check_removed(he.male, np.nan)


def test_male__inf_pairs_are_removed():
    check_removed(he.male, np.inf)


def test_male__replace_nan_substitutes_the_value():
    check_replaced(he.male, np.nan, "replace_nan", 3.5)


def test_male__replace_inf_substitutes_the_value():
    check_replaced(he.male, np.inf, "replace_inf", 3.5)


def test_male__remove_neg_drops_pairs():
    check_removed(he.male, -3.0, remove_neg=True)


def test_male__remove_zero_drops_pairs():
    check_removed(he.male, 0.0, remove_zero=True)


def test_male__all_cleaning_options_together():
    check_all_options(he.male)


def test_male__accepts_lists():
    check_list_input(he.male)


def test_male__accepts_integer_arrays():
    check_integer_input(he.male)


def test_male__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.male)


def test_male__returns_numpy_floating():
    check_return_type(he.male)


# -------------------- msle --------------------


def test_msle__documented_formula_on_hand_computed_data():
    close(he.msle(SIM, OBS), 1.5 * LN2 ** 2)


def test_msle__identical_series_give_zero():
    close(he.msle(O6, O6), 0.0)


def test_msle__swapping_arguments_changes_nothing():
    close(he.msle(O6, S6), he.msle(S6, O6))


def test_msle__common_positive_scale_changes_nothing():
    close(he.msle(1000 * S6, 1000 * O6), he.msle(S6, O6))


def test_msle__constant_ratio_gives_squared_log():
    close(he.msle(0.25 * O6, O6), np.log(4.0) ** 2)


def test_msle__nan_pairs_are_removed():
    check_removed(he.msle, np.nan)


def test_msle__inf_pairs_are_removed():
    check_removed(he.msle, np.inf)


def test_msle__replace_nan_substitutes_the_value():
    check_replaced(he.msle, np.nan, "replace_nan", 3.5)


def test_msle__replace_inf_substitutes_the_value():
    check_replaced(he.msle, np.inf, "replace_inf", 3.5)


def test_msle__remove_neg_drops_pairs():
    check_removed(he.msle, -3.0, remove_neg=True)


def test_msle__remove_zero_drops_pairs():
    check_removed(he.msle, 0.0, remove_zero=True)


def test_msle__all_cleaning_options_together():
    check_all_options(he.msle)


def test_msle__accepts_lists():
    check_list_input(he.msle)


def test_msle__accepts_integer_arrays():
    check_integer_input(he.msle)


def test_msle__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.msle)


def test_msle__returns_numpy_floating():
    check_return_type(he.msle)


# -------------------- acc --------------------


def test_acc__identical_series_give_one():
    close(he.acc(O6, O6), 1.0)


def test_acc__perfect_negative_correlation_gives_minus_one():
    close(he.acc(20.0 - O6, O6), -1.0)


def test_acc__uncorrelated_series_give_zero():
    close(he.acc([2, 1, 1, 2], [1, 2, 3, 4]), 0.0)


def test_acc__relative_to_perfect_match_equals_correlation():
    # Holds whichever standard deviation estimator sigma denotes.
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    sim = np.array([1.0, 3.0, 2.0, 4.0])
    close(he.acc(sim, obs) / he.acc(obs, obs), 0.8)


def test_acc__shift_and_positive_scale_of_simulated_change_nothing():
    close(he.acc(3.0 * S6 + 11.0, O6), he.acc(S6, O6))


def test_acc__negating_simulated_flips_sign():
    close(he.acc(-S6, O6), -he.acc(S6, O6))


def test_acc__swapping_arguments_changes_nothing():
    close(he.acc(O6, S6), he.acc(S6, O6))


def test_acc__stays_within_documented_range():
    assert -1.0 <= he.acc(S6, O6) <= 1.0


def test_acc__nan_pairs_are_removed():
    check_removed(he.acc, np.nan)


def test_acc__inf_pairs_are_removed():
    check_removed(he.acc, np.inf)


def test_acc__replace_nan_substitutes_the_value():
    check_replaced(he.acc, np.nan, "replace_nan", 3.5)


def test_acc__replace_inf_substitutes_the_value():
    check_replaced(he.acc, np.inf, "replace_inf", 3.5)


def test_acc__remove_neg_drops_pairs():
    check_removed(he.acc, -3.0, remove_neg=True)


def test_acc__remove_zero_drops_pairs():
    check_removed(he.acc, 0.0, remove_zero=True)


def test_acc__all_cleaning_options_together():
    check_all_options(he.acc)


def test_acc__accepts_lists():
    check_list_input(he.acc)


def test_acc__accepts_integer_arrays():
    check_integer_input(he.acc)


def test_acc__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.acc)


def test_acc__returns_numpy_floating():
    check_return_type(he.acc)


# -------------------- mapd --------------------


def test_mapd__documented_formula_on_hand_computed_data():
    close(he.mapd(SIM, OBS), 100.0 * 8.0 / 21.0)


def test_mapd__identical_series_give_zero():
    close(he.mapd(O6, O6), 0.0)


def test_mapd__common_positive_scale_changes_nothing():
    close(he.mapd(1000 * S6, 1000 * O6), he.mapd(S6, O6))


def test_mapd__fifty_percent_overprediction_gives_fifty():
    close(he.mapd(1.5 * O6, O6), 50.0)


def test_mapd__uses_absolute_observed_values_in_denominator():
    close(he.mapd([-1.0, -2.0], [-2.0, -4.0]), 50.0)


def test_mapd__is_a_ratio_of_sums_not_a_mean_of_ratios():
    # Independent of the 100% factor: errors 1 and 0 over observed 1 and 9, then swapped.
    close(he.mapd([2.0, 9.0], [1.0, 9.0]), he.mapd([1.0, 10.0], [1.0, 9.0]))


def test_mapd__nan_pairs_are_removed():
    check_removed(he.mapd, np.nan)


def test_mapd__inf_pairs_are_removed():
    check_removed(he.mapd, np.inf)


def test_mapd__replace_nan_substitutes_the_value():
    check_replaced(he.mapd, np.nan, "replace_nan", 3.5)


def test_mapd__replace_inf_substitutes_the_value():
    check_replaced(he.mapd, np.inf, "replace_inf", 3.5)


def test_mapd__remove_neg_drops_pairs():
    check_removed(he.mapd, -3.0, remove_neg=True)


def test_mapd__remove_zero_drops_pairs():
    check_removed(he.mapd, 0.0, remove_zero=True)


def test_mapd__all_cleaning_options_together():
    check_all_options(he.mapd)


def test_mapd__accepts_lists():
    check_list_input(he.mapd)


def test_mapd__accepts_integer_arrays():
    check_integer_input(he.mapd)


def test_mapd__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.mapd)


def test_mapd__returns_numpy_floating():
    check_return_type(he.mapd)


# -------------------- h7_mhe --------------------


def test_h7_mhe__documented_formula_on_hand_computed_data():
    close(he.h7_mhe(SIM, OBS), -0.75)


def test_h7_mhe__identical_series_give_zero():
    close(he.h7_mhe(O6, O6), 0.0)


def test_h7_mhe__common_positive_scale_changes_nothing():
    close(he.h7_mhe(1000 * S6, 1000 * O6), he.h7_mhe(S6, O6))


def test_h7_mhe__swapping_arguments_flips_sign():
    close(he.h7_mhe(O6, S6), -he.h7_mhe(S6, O6))


def test_h7_mhe__overprediction_divides_by_observed():
    close(he.h7_mhe(4.0 * O6, O6), 3.0)


def test_h7_mhe__underprediction_divides_by_simulated():
    close(he.h7_mhe(0.25 * O6, O6), -3.0)


def test_h7_mhe__nan_pairs_are_removed():
    check_removed(he.h7_mhe, np.nan)


def test_h7_mhe__inf_pairs_are_removed():
    check_removed(he.h7_mhe, np.inf)


def test_h7_mhe__replace_nan_substitutes_the_value():
    check_replaced(he.h7_mhe, np.nan, "replace_nan", 3.5)


def test_h7_mhe__replace_inf_substitutes_the_value():
    check_replaced(he.h7_mhe, np.inf, "replace_inf", 3.5)


def test_h7_mhe__remove_neg_drops_pairs():
    check_removed(he.h7_mhe, -3.0, remove_neg=True)


def test_h7_mhe__remove_zero_drops_pairs():
    check_removed(he.h7_mhe, 0.0, remove_zero=True)


def test_h7_mhe__all_cleaning_options_together():
    check_all_options(he.h7_mhe)


def test_h7_mhe__accepts_lists():
    check_list_input(he.h7_mhe)


def test_h7_mhe__accepts_integer_arrays():
    check_integer_input(he.h7_mhe)


def test_h7_mhe__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.h7_mhe)


def test_h7_mhe__returns_numpy_floating():
    check_return_type(he.h7_mhe)


# -------------------- h7_mahe --------------------


def test_h7_mahe__documented_formula_on_hand_computed_data():
    close(he.h7_mahe(SIM, OBS), 1.25)


def test_h7_mahe__identical_series_give_zero():
    close(he.h7_mahe(O6, O6), 0.0)


def test_h7_mahe__common_positive_scale_changes_nothing():
    close(he.h7_mahe(1000 * S6, 1000 * O6), he.h7_mahe(S6, O6))


def test_h7_mahe__swapping_arguments_changes_nothing():
    close(he.h7_mahe(O6, S6), he.h7_mahe(S6, O6))


def test_h7_mahe__underprediction_divides_by_simulated():
    close(he.h7_mahe(0.25 * O6, O6), 3.0)


def test_h7_mahe__is_at_least_the_absolute_mean_error():
    assert he.h7_mahe(S6, O6) >= abs(he.h7_mhe(S6, O6))


def test_h7_mahe__nan_pairs_are_removed():
    check_removed(he.h7_mahe, np.nan)


def test_h7_mahe__inf_pairs_are_removed():
    check_removed(he.h7_mahe, np.inf)


def test_h7_mahe__replace_nan_substitutes_the_value():
    check_replaced(he.h7_mahe, np.nan, "replace_nan", 3.5)


def test_h7_mahe__replace_inf_substitutes_the_value():
    check_replaced(he.h7_mahe, np.inf, "replace_inf", 3.5)


def test_h7_mahe__remove_neg_drops_pairs():
    check_removed(he.h7_mahe, -3.0, remove_neg=True)


def test_h7_mahe__remove_zero_drops_pairs():
    check_removed(he.h7_mahe, 0.0, remove_zero=True)


def test_h7_mahe__all_cleaning_options_together():
    check_all_options(he.h7_mahe)


def test_h7_mahe__accepts_lists():
    check_list_input(he.h7_mahe)


def test_h7_mahe__accepts_integer_arrays():
    check_integer_input(he.h7_mahe)


def test_h7_mahe__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.h7_mahe)


def test_h7_mahe__returns_numpy_floating():
    check_return_type(he.h7_mahe)


# -------------------- h7_rmshe --------------------


def test_h7_rmshe__documented_formula_on_hand_computed_data():
    close(he.h7_rmshe(SIM, OBS), np.sqrt(11.0 / 4.0))


def test_h7_rmshe__identical_series_give_zero():
    close(he.h7_rmshe(O6, O6), 0.0)


def test_h7_rmshe__common_positive_scale_changes_nothing():
    close(he.h7_rmshe(1000 * S6, 1000 * O6), he.h7_rmshe(S6, O6))


def test_h7_rmshe__swapping_arguments_changes_nothing():
    close(he.h7_rmshe(O6, S6), he.h7_rmshe(S6, O6))


def test_h7_rmshe__underprediction_divides_by_simulated():
    close(he.h7_rmshe(0.25 * O6, O6), 3.0)


def test_h7_rmshe__is_at_least_the_mean_absolute_error():
    assert he.h7_rmshe(S6, O6) >= he.h7_mahe(S6, O6)


def test_h7_rmshe__nan_pairs_are_removed():
    check_removed(he.h7_rmshe, np.nan)


def test_h7_rmshe__inf_pairs_are_removed():
    check_removed(he.h7_rmshe, np.inf)


def test_h7_rmshe__replace_nan_substitutes_the_value():
    check_replaced(he.h7_rmshe, np.nan, "replace_nan", 3.5)


def test_h7_rmshe__replace_inf_substitutes_the_value():
    check_replaced(he.h7_rmshe, np.inf, "replace_inf", 3.5)


def test_h7_rmshe__remove_neg_drops_pairs():
    check_removed(he.h7_rmshe, -3.0, remove_neg=True)


def test_h7_rmshe__remove_zero_drops_pairs():
    check_removed(he.h7_rmshe, 0.0, remove_zero=True)


def test_h7_rmshe__all_cleaning_options_together():
    check_all_options(he.h7_rmshe)


def test_h7_rmshe__accepts_lists():
    check_list_input(he.h7_rmshe)


def test_h7_rmshe__accepts_integer_arrays():
    check_integer_input(he.h7_rmshe)


def test_h7_rmshe__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.h7_rmshe)


def test_h7_rmshe__returns_numpy_floating():
    check_return_type(he.h7_rmshe)


# -------------------- h8_mhe --------------------


def test_h8_mhe__documented_formula_on_hand_computed_data():
    close(he.h8_mhe(SIM, OBS), -0.1875)


def test_h8_mhe__identical_series_give_zero():
    close(he.h8_mhe(O6, O6), 0.0)


def test_h8_mhe__common_positive_scale_changes_nothing():
    close(he.h8_mhe(1000 * S6, 1000 * O6), he.h8_mhe(S6, O6))


def test_h8_mhe__swapping_arguments_flips_sign():
    close(he.h8_mhe(O6, S6), -he.h8_mhe(S6, O6))


def test_h8_mhe__overprediction_divides_by_simulated():
    close(he.h8_mhe(4.0 * O6, O6), 0.75)


def test_h8_mhe__underprediction_divides_by_observed():
    close(he.h8_mhe(0.25 * O6, O6), -0.75)


def test_h8_mhe__nan_pairs_are_removed():
    check_removed(he.h8_mhe, np.nan)


def test_h8_mhe__inf_pairs_are_removed():
    check_removed(he.h8_mhe, np.inf)


def test_h8_mhe__replace_nan_substitutes_the_value():
    check_replaced(he.h8_mhe, np.nan, "replace_nan", 3.5)


def test_h8_mhe__replace_inf_substitutes_the_value():
    check_replaced(he.h8_mhe, np.inf, "replace_inf", 3.5)


def test_h8_mhe__remove_neg_drops_pairs():
    check_removed(he.h8_mhe, -3.0, remove_neg=True)


def test_h8_mhe__remove_zero_drops_pairs():
    check_removed(he.h8_mhe, 0.0, remove_zero=True)


def test_h8_mhe__all_cleaning_options_together():
    check_all_options(he.h8_mhe)


def test_h8_mhe__accepts_lists():
    check_list_input(he.h8_mhe)


def test_h8_mhe__accepts_integer_arrays():
    check_integer_input(he.h8_mhe)


def test_h8_mhe__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.h8_mhe)


def test_h8_mhe__returns_numpy_floating():
    check_return_type(he.h8_mhe)


# -------------------- h8_mahe --------------------


def test_h8_mahe__documented_formula_on_hand_computed_data():
    close(he.h8_mahe(SIM, OBS), 0.4375)


def test_h8_mahe__identical_series_give_zero():
    close(he.h8_mahe(O6, O6), 0.0)


def test_h8_mahe__common_positive_scale_changes_nothing():
    close(he.h8_mahe(1000 * S6, 1000 * O6), he.h8_mahe(S6, O6))


def test_h8_mahe__swapping_arguments_changes_nothing():
    close(he.h8_mahe(O6, S6), he.h8_mahe(S6, O6))


def test_h8_mahe__overprediction_divides_by_simulated():
    close(he.h8_mahe(4.0 * O6, O6), 0.75)


def test_h8_mahe__stays_below_one_for_positive_data():
    assert 0.0 <= he.h8_mahe(1e6 * O6, O6) < 1.0


def test_h8_mahe__is_at_least_the_absolute_mean_error():
    assert he.h8_mahe(S6, O6) >= abs(he.h8_mhe(S6, O6))


def test_h8_mahe__nan_pairs_are_removed():
    check_removed(he.h8_mahe, np.nan)


def test_h8_mahe__inf_pairs_are_removed():
    check_removed(he.h8_mahe, np.inf)


def test_h8_mahe__replace_nan_substitutes_the_value():
    check_replaced(he.h8_mahe, np.nan, "replace_nan", 3.5)


def test_h8_mahe__replace_inf_substitutes_the_value():
    check_replaced(he.h8_mahe, np.inf, "replace_inf", 3.5)


def test_h8_mahe__remove_neg_drops_pairs():
    check_removed(he.h8_mahe, -3.0, remove_neg=True)


def test_h8_mahe__remove_zero_drops_pairs():
    check_removed(he.h8_mahe, 0.0, remove_zero=True)


def test_h8_mahe__all_cleaning_options_together():
    check_all_options(he.h8_mahe)


def test_h8_mahe__accepts_lists():
    check_list_input(he.h8_mahe)


def test_h8_mahe__accepts_integer_arrays():
    check_integer_input(he.h8_mahe)


def test_h8_mahe__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.h8_mahe)


def test_h8_mahe__returns_numpy_floating():
    check_return_type(he.h8_mahe)


# -------------------- h8_rmshe --------------------


def test_h8_rmshe__documented_formula_on_hand_computed_data():
    close(he.h8_rmshe(SIM, OBS), np.sqrt(1.0625 / 4.0))


def test_h8_rmshe__identical_series_give_zero():
    close(he.h8_rmshe(O6, O6), 0.0)


def test_h8_rmshe__common_positive_scale_changes_nothing():
    close(he.h8_rmshe(1000 * S6, 1000 * O6), he.h8_rmshe(S6, O6))


def test_h8_rmshe__swapping_arguments_changes_nothing():
    close(he.h8_rmshe(O6, S6), he.h8_rmshe(S6, O6))


def test_h8_rmshe__overprediction_divides_by_simulated():
    close(he.h8_rmshe(4.0 * O6, O6), 0.75)


def test_h8_rmshe__is_at_least_the_mean_absolute_error():
    assert he.h8_rmshe(S6, O6) >= he.h8_mahe(S6, O6)


def test_h8_rmshe__nan_pairs_are_removed():
    check_removed(he.h8_rmshe, np.nan)


def test_h8_rmshe__inf_pairs_are_removed():
    check_removed(he.h8_rmshe, np.inf)


def test_h8_rmshe__replace_nan_substitutes_the_value():
    check_replaced(he.h8_rmshe, np.nan, "replace_nan", 3.5)


def test_h8_rmshe__replace_inf_substitutes_the_value():
    check_replaced(he.h8_rmshe, np.inf, "replace_inf", 3.5)


def test_h8_rmshe__remove_neg_drops_pairs():
    check_removed(he.h8_rmshe, -3.0, remove_neg=True)


def test_h8_rmshe__remove_zero_drops_pairs():
    check_removed(he.h8_rmshe, 0.0, remove_zero=True)


def test_h8_rmshe__all_cleaning_options_together():
    check_all_options(he.h8_rmshe)


def test_h8_rmshe__accepts_lists():
    check_list_input(he.h8_rmshe)


def test_h8_rmshe__accepts_integer_arrays():
    check_integer_input(he.h8_rmshe)


def test_h8_rmshe__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.h8_rmshe)


def test_h8_rmshe__returns_numpy_floating():
    check_return_type(he.h8_rmshe)


# -------------------- h10_mhe --------------------


def test_h10_mhe__documented_formula_on_hand_computed_data():
    close(he.h10_mhe(SIM, OBS), -0.5 * LN2)


def test_h10_mhe__identical_series_give_zero():
    close(he.h10_mhe(O6, O6), 0.0)


def test_h10_mhe__swapping_arguments_flips_sign():
    close(he.h10_mhe(O6, S6), -he.h10_mhe(S6, O6))


def test_h10_mhe__common_positive_scale_changes_nothing():
    close(he.h10_mhe(1000 * S6, 1000 * O6), he.h10_mhe(S6, O6))


def test_h10_mhe__equals_mle_which_has_the_same_formula():
    close(he.h10_mhe(S6, O6), he.mle(S6, O6))


def test_h10_mhe__nan_pairs_are_removed():
    check_removed(he.h10_mhe, np.nan)


def test_h10_mhe__inf_pairs_are_removed():
    check_removed(he.h10_mhe, np.inf)


def test_h10_mhe__replace_nan_substitutes_the_value():
    check_replaced(he.h10_mhe, np.nan, "replace_nan", 3.5)


def test_h10_mhe__replace_inf_substitutes_the_value():
    check_replaced(he.h10_mhe, np.inf, "replace_inf", 3.5)


def test_h10_mhe__remove_neg_drops_pairs():
    check_removed(he.h10_mhe, -3.0, remove_neg=True)


def test_h10_mhe__remove_zero_drops_pairs():
    check_removed(he.h10_mhe, 0.0, remove_zero=True)


def test_h10_mhe__all_cleaning_options_together():
    check_all_options(he.h10_mhe)


def test_h10_mhe__accepts_lists():
    check_list_input(he.h10_mhe)


def test_h10_mhe__accepts_integer_arrays():
    check_integer_input(he.h10_mhe)


def test_h10_mhe__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.h10_mhe)


def test_h10_mhe__returns_numpy_floating():
    check_return_type(he.h10_mhe)


# -------------------- h10_mahe --------------------


def test_h10_mahe__documented_formula_on_hand_computed_data():
    close(he.h10_mahe(SIM, OBS), LN2)


def test_h10_mahe__identical_series_give_zero():
    close(he.h10_mahe(O6, O6), 0.0)


def test_h10_mahe__swapping_arguments_changes_nothing():
    close(he.h10_mahe(O6, S6), he.h10_mahe(S6, O6))


def test_h10_mahe__common_positive_scale_changes_nothing():
    close(he.h10_mahe(1000 * S6, 1000 * O6), he.h10_mahe(S6, O6))


def test_h10_mahe__equals_male_which_has_the_same_formula():
    close(he.h10_mahe(S6, O6), he.male(S6, O6))


def test_h10_mahe__is_at_least_the_absolute_mean_error():
    assert he.h10_mahe(S6, O6) >= abs(he.h10_mhe(S6, O6))


def test_h10_mahe__nan_pairs_are_removed():
    check_removed(he.h10_mahe, np.nan)


def test_h10_mahe__inf_pairs_are_removed():
    check_removed(he.h10_mahe, np.inf)


def test_h10_mahe__replace_nan_substitutes_the_value():
    check_replaced(he.h10_mahe, np.nan, "replace_nan", 3.5)


def test_h10_mahe__replace_inf_substitutes_the_value():
    check_replaced(he.h10_mahe, np.inf, "replace_inf", 3.5)


def test_h10_mahe__remove_neg_drops_pairs():
    check_removed(he.h10_mahe, -3.0, remove_neg=True)


def test_h10_mahe__remove_zero_drops_pairs():
    check_removed(he.h10_mahe, 0.0, remove_zero=True)


def test_h10_mahe__all_cleaning_options_together():
    check_all_options(he.h10_mahe)


def test_h10_mahe__accepts_lists():
    check_list_input(he.h10_mahe)


def test_h10_mahe__accepts_integer_arrays():
    check_integer_input(he.h10_mahe)


def test_h10_mahe__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.h10_mahe)


def test_h10_mahe__returns_numpy_floating():
    check_return_type(he.h10_mahe)


# -------------------- h10_rmshe --------------------


def test_h10_rmshe__documented_formula_on_hand_computed_data():
    close(he.h10_rmshe(SIM, OBS), np.sqrt(1.5) * LN2)


def test_h10_rmshe__identical_series_give_zero():
    close(he.h10_rmshe(O6, O6), 0.0)


def test_h10_rmshe__swapping_arguments_changes_nothing():
    close(he.h10_rmshe(O6, S6), he.h10_rmshe(S6, O6))


def test_h10_rmshe__common_positive_scale_changes_nothing():
    close(he.h10_rmshe(1000 * S6, 1000 * O6), he.h10_rmshe(S6, O6))


def test_h10_rmshe__is_square_root_of_msle():
    close(he.h10_rmshe(S6, O6), np.sqrt(he.msle(S6, O6)))


def test_h10_rmshe__is_at_least_the_mean_absolute_error():
    assert he.h10_rmshe(S6, O6) >= he.h10_mahe(S6, O6)


def test_h10_rmshe__nan_pairs_are_removed():
    check_removed(he.h10_rmshe, np.nan)


def test_h10_rmshe__inf_pairs_are_removed():
    check_removed(he.h10_rmshe, np.inf)


def test_h10_rmshe__replace_nan_substitutes_the_value():
    check_replaced(he.h10_rmshe, np.nan, "replace_nan", 3.5)


def test_h10_rmshe__replace_inf_substitutes_the_value():
    check_replaced(he.h10_rmshe, np.inf, "replace_inf", 3.5)


def test_h10_rmshe__remove_neg_drops_pairs():
    check_removed(he.h10_rmshe, -3.0, remove_neg=True)


def test_h10_rmshe__remove_zero_drops_pairs():
    check_removed(he.h10_rmshe, 0.0, remove_zero=True)


def test_h10_rmshe__all_cleaning_options_together():
    check_all_options(he.h10_rmshe)


def test_h10_rmshe__accepts_lists():
    check_list_input(he.h10_rmshe)


def test_h10_rmshe__accepts_integer_arrays():
    check_integer_input(he.h10_rmshe)


def test_h10_rmshe__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.h10_rmshe)


def test_h10_rmshe__returns_numpy_floating():
    check_return_type(he.h10_rmshe)


# -------------------- mean_var --------------------


def test_mean_var__identical_series_give_zero():
    close(he.mean_var(O6, O6), 0.0)


def test_mean_var__constant_ratio_gives_zero():
    close(he.mean_var(3.0 * O6, O6), 0.0)


def test_mean_var__swapping_arguments_flips_sign():
    close(he.mean_var(O6, S6), -he.mean_var(S6, O6))


def test_mean_var__positive_when_observed_logs_vary_more():
    assert he.mean_var(np.sqrt(O6), O6) > 0


def test_mean_var__negative_when_simulated_logs_vary_more():
    assert he.mean_var(O6 ** 2, O6) < 0


def test_mean_var__scales_as_difference_of_log_variances():
    # var(ln O**k) = k**2 var(ln O), so (9 - 4) / (4 - 1) under either estimator.
    close(he.mean_var(O6 ** 2, O6 ** 3) / he.mean_var(O6, O6 ** 2), 5.0 / 3.0)


def test_mean_var__independent_rescaling_of_each_series_changes_nothing():
    close(he.mean_var(7.0 * S6, 0.2 * O6), he.mean_var(S6, O6))


def test_mean_var__nan_pairs_are_removed():
    check_removed(he.mean_var, np.nan)


def test_mean_var__inf_pairs_are_removed():
    check_removed(he.mean_var, np.inf)


def test_mean_var__replace_nan_substitutes_the_value():
    check_replaced(he.mean_var, np.nan, "replace_nan", 3.5)


def test_mean_var__replace_inf_substitutes_the_value():
    check_replaced(he.mean_var, np.inf, "replace_inf", 3.5)


def test_mean_var__remove_neg_drops_pairs():
    check_removed(he.mean_var, -3.0, remove_neg=True)


def test_mean_var__remove_zero_drops_pairs():
    check_removed(he.mean_var, 0.0, remove_zero=True)


def test_mean_var__all_cleaning_options_together():
    check_all_options(he.mean_var)


def test_mean_var__accepts_lists():
    check_list_input(he.mean_var)


def test_mean_var__accepts_integer_arrays():
    check_integer_input(he.mean_var)


def test_mean_var__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.mean_var)


def test_mean_var__returns_numpy_floating():
    check_return_type(he.mean_var)


# -------------------- rmse --------------------


def test_rmse__documented_formula_on_hand_computed_data():
    close(he.rmse(SIM, OBS), np.sqrt(6.5))


def test_rmse__identical_series_give_zero():
    close(he.rmse(O6, O6), 0.0)


def test_rmse__swapping_arguments_changes_nothing():
    close(he.rmse(O6, S6), he.rmse(S6, O6))


def test_rmse__constant_offset_gives_its_magnitude():
    close(he.rmse(O6 - 2.5, O6), 2.5)


def test_rmse__errors_of_opposite_sign_do_not_cancel():
    close(he.rmse([4.0, 6.0], [5.0, 5.0]), 1.0)


def test_rmse__scales_with_the_data():
    close(he.rmse(10 * S6, 10 * O6), 10 * he.rmse(S6, O6))


def test_rmse__replace_nan_with_zero_is_honoured():
    close(he.rmse([np.nan, 1.0], [2.0, 1.0], replace_nan=0.0), np.sqrt(2.0))


def test_rmse__replace_inf_with_zero_is_honoured():
    close(he.rmse([np.inf, 1.0], [2.0, 1.0], replace_inf=0.0), np.sqrt(2.0))


def test_rmse__nan_pairs_are_removed():
    check_removed(he.rmse, np.nan)


def test_rmse__inf_pairs_are_removed():
    check_removed(he.rmse, np.inf)


def test_rmse__replace_nan_substitutes_the_value():
    check_replaced(he.rmse, np.nan, "replace_nan", 3.5)


def test_rmse__replace_inf_substitutes_the_value():
    check_replaced(he.rmse, np.inf, "replace_inf", 3.5)


def test_rmse__remove_neg_drops_pairs():
    check_removed(he.rmse, -3.0, remove_neg=True)


def test_rmse__remove_zero_drops_pairs():
    check_removed(he.rmse, 0.0, remove_zero=True)


def test_rmse__all_cleaning_options_together():
    check_all_options(he.rmse)


def test_rmse__accepts_lists():
    check_list_input(he.rmse)


def test_rmse__accepts_integer_arrays():
    check_integer_input(he.rmse)


def test_rmse__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.rmse)


def test_rmse__returns_numpy_floating():
    check_return_type(he.rmse)


# -------------------- nse --------------------


def test_nse__documented_formula_on_hand_computed_data():
    close(he.nse(SIM, OBS), 1.0 - 26.0 / 34.75)


def test_nse__identical_series_give_one():
    close(he.nse(O6, O6), 1.0)


def test_nse__predicting_the_observed_mean_gives_zero():
    close(he.nse(np.full(O6.size, O6.mean()), O6), 0.0)


def test_nse__worse_than_the_mean_is_negative():
    close(he.nse([3.0, 2.0, 1.0], [1.0, 2.0, 3.0]), -3.0)


def test_nse__common_shift_and_scale_change_nothing():
    close(he.nse(3 * S6 + 7, 3 * O6 + 7), he.nse(S6, O6))


def test_nse__nan_pairs_are_removed():
    check_removed(he.nse, np.nan)


def test_nse__inf_pairs_are_removed():
    check_removed(he.nse, np.inf)


def test_nse__replace_nan_substitutes_the_value():
    check_replaced(he.nse, np.nan, "replace_nan", 3.5)


def test_nse__replace_inf_substitutes_the_value():
    check_replaced(he.nse, np.inf, "replace_inf", 3.5)


def test_nse__remove_neg_drops_pairs():
    check_removed(he.nse, -3.0, remove_neg=True)


def test_nse__remove_zero_drops_pairs():
    check_removed(he.nse, 0.0, remove_zero=True)


def test_nse__all_cleaning_options_together():
    check_all_options(he.nse)


def test_nse__accepts_lists():
    check_list_input(he.nse)


def test_nse__accepts_integer_arrays():
    check_integer_input(he.nse)


def test_nse__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.nse)


def test_nse__returns_numpy_floating():
    check_return_type(he.nse)


# -------------------- mape --------------------


def test_mape__documented_formula_on_hand_computed_data():
    close(he.mape(SIM, OBS), 56.25)


def test_mape__identical_series_give_zero():
    close(he.mape(O6, O6), 0.0)


def test_mape__common_positive_scale_changes_nothing():
    close(he.mape(1000 * S6, 1000 * O6), he.mape(S6, O6))


def test_mape__fifty_percent_overprediction_gives_fifty():
    close(he.mape(1.5 * O6, O6), 50.0)


def test_mape__negative_observed_values_give_positive_error():
    close(he.mape([-1.0, -6.0], [-2.0, -4.0]), 50.0)


def test_mape__is_hundred_times_mean_absolute_h1_term():
    close(he.mape(S6, O6), 100.0 * np.mean(np.abs((S6 - O6) / O6)))


def test_mape__nan_pairs_are_removed():
    check_removed(he.mape, np.nan)


def test_mape__inf_pairs_are_removed():
    check_removed(he.mape, np.inf)


def test_mape__replace_nan_substitutes_the_value():
    check_replaced(he.mape, np.nan, "replace_nan", 3.5)


def test_mape__replace_inf_substitutes_the_value():
    check_replaced(he.mape, np.inf, "replace_inf", 3.5)


def test_mape__remove_neg_drops_pairs():
    check_removed(he.mape, -3.0, remove_neg=True)


def test_mape__remove_zero_drops_pairs():
    check_removed(he.mape, 0.0, remove_zero=True)


def test_mape__all_cleaning_options_together():
    check_all_options(he.mape)


def test_mape__accepts_lists():
    check_list_input(he.mape)


def test_mape__accepts_integer_arrays():
    check_integer_input(he.mape)


def test_mape__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.mape)


def test_mape__returns_numpy_floating():
    check_return_type(he.mape)


# -------------------- pearson_r --------------------


def test_pearson_r__identical_series_give_one():
    close(he.pearson_r(O6, O6), 1.0)


def test_pearson_r__swapping_arguments_changes_nothing():
    close(he.pearson_r(O6, S6), he.pearson_r(S6, O6))


def test_pearson_r__documented_formula_on_hand_computed_data():
    close(he.pearson_r([1, 3, 2, 4], [1, 2, 3, 4]), 0.8)


def test_pearson_r__increasing_linear_relation_gives_one():
    close(he.pearson_r(3.0 * O6 + 2.0, O6), 1.0)


def test_pearson_r__decreasing_linear_relation_gives_minus_one():
    close(he.pearson_r(20.0 - O6, O6), -1.0)


def test_pearson_r__uncorrelated_series_give_zero():
    close(he.pearson_r([2, 1, 1, 2], [1, 2, 3, 4]), 0.0)


def test_pearson_r__shift_and_positive_scale_change_nothing():
    close(he.pearson_r(5 * S6 - 3, 0.1 * O6 + 8), he.pearson_r(S6, O6))


def test_pearson_r__nan_pairs_are_removed():
    check_removed(he.pearson_r, np.nan)


def test_pearson_r__inf_pairs_are_removed():
    check_removed(he.pearson_r, np.inf)


def test_pearson_r__replace_nan_substitutes_the_value():
    check_replaced(he.pearson_r, np.nan, "replace_nan", 3.5)


def test_pearson_r__replace_inf_substitutes_the_value():
    check_replaced(he.pearson_r, np.inf, "replace_inf", 3.5)


def test_pearson_r__remove_neg_drops_pairs():
    check_removed(he.pearson_r, -3.0, remove_neg=True)


def test_pearson_r__remove_zero_drops_pairs():
    check_removed(he.pearson_r, 0.0, remove_zero=True)


def test_pearson_r__all_cleaning_options_together():
    check_all_options(he.pearson_r)


def test_pearson_r__accepts_lists():
    check_list_input(he.pearson_r)


def test_pearson_r__accepts_integer_arrays():
    check_integer_input(he.pearson_r)


def test_pearson_r__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.pearson_r)


def test_pearson_r__returns_numpy_floating():
    check_return_type(he.pearson_r)


# -------------------- h1_mhe --------------------


def test_h1_mhe__documented_formula_on_hand_computed_data():
    close(he.h1_mhe(SIM, OBS), -0.0625)


def test_h1_mhe__identical_series_give_zero():
    close(he.h1_mhe(O6, O6), 0.0)


def test_h1_mhe__common_positive_scale_changes_nothing():
    close(he.h1_mhe(1000 * S6, 1000 * O6), he.h1_mhe(S6, O6))


def test_h1_mhe__overprediction_is_relative_to_observed():
    close(he.h1_mhe(4.0 * O6, O6), 3.0)


def test_h1_mhe__underprediction_is_relative_to_observed():
    close(he.h1_mhe(0.25 * O6, O6), -0.75)


def test_h1_mhe__nan_pairs_are_removed():
    check_removed(he.h1_mhe, np.nan)


def test_h1_mhe__inf_pairs_are_removed():
    check_removed(he.h1_mhe, np.inf)


def test_h1_mhe__replace_nan_substitutes_the_value():
    check_replaced(he.h1_mhe, np.nan, "replace_nan", 3.5)


def test_h1_mhe__replace_inf_substitutes_the_value():
    check_replaced(he.h1_mhe, np.inf, "replace_inf", 3.5)


def test_h1_mhe__remove_neg_drops_pairs():
    check_removed(he.h1_mhe, -3.0, remove_neg=True)


def test_h1_mhe__remove_zero_drops_pairs():
    check_removed(he.h1_mhe, 0.0, remove_zero=True)


def test_h1_mhe__all_cleaning_options_together():
    check_all_options(he.h1_mhe)


def test_h1_mhe__accepts_lists():
    check_list_input(he.h1_mhe)


def test_h1_mhe__accepts_integer_arrays():
    check_integer_input(he.h1_mhe)


def test_h1_mhe__joint_reordering_of_pairs_changes_nothing():
    check_pair_order(he.h1_mhe)


def test_h1_mhe__returns_numpy_floating():
    check_return_type(he.h1_mhe)
