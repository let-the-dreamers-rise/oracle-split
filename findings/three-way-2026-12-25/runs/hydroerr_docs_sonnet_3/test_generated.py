"""Tests for HydroErr.HydroErr, written from SPEC.md only.

Expected values come from the documented formulas (worked by hand or recomputed
here with plain numpy) or from mathematical identities of those formulas.
The "Examples" outputs in the spec are deliberately not used.

Readings and gaps:
* The sums written "i=0..n" with a 1/n factor are read as i=1..n.
* acc: sigma is not defined. The documented "1 indicates perfect correlation"
  holds only for the population (1/n) standard deviation, so that is assumed.
  Tests that depend on this say "population_sigma" in their name.
* mapd: the "100%" factor is read as "report in percent" (times 100), as in the
  identically written mape. Those tests say "percent" in their name.
* mean_var: the variance estimator (1/n or 1/(n-1)) is not documented, so there
  is no test of an absolute nonzero value, only of estimator-free identities.
* Not documented, hence not tested: empty input, unequal lengths, everything
  removed, -inf, zeros or negatives reaching a log or division with the default
  flags, constant series for correlation/nse, order of replacement and removal.
"""
import numpy as np
import pytest

import HydroErr.HydroErr as he

# Small case with exact hand-worked answers.
#   S - O = 1, 0, -3      S / O = 2, 1, 1/4
SIM = np.array([2.0, 2.0, 1.0])
OBS = np.array([1.0, 2.0, 4.0])

# Longer positive case, compared against the formula recomputed below.
SIM2 = np.array([3.1, 8.4, 0.7, 12.0, 5.5, 2.2, 9.9])
OBS2 = np.array([2.9, 9.1, 1.3, 10.5, 5.5, 3.0, 7.4])

LN2 = np.log(2.0)


def close(value):
    return pytest.approx(value, rel=1e-10, abs=1e-12)


# ---------------------------------------------------------------------------
# Documented input handling, common to every function. Each check compares the
# function on dirty data with the same function on the data the docstring says
# it should reduce to, so it does not depend on the metric's formula.
# ---------------------------------------------------------------------------

def _same(func, dirty_sim, dirty_obs, clean_sim, clean_obs, **kwargs):
    expected = func(np.array(clean_sim, float), np.array(clean_obs, float))
    assert np.isfinite(expected)
    actual = func(np.array(dirty_sim, float), np.array(dirty_obs, float), **kwargs)
    assert actual == close(expected)


def check_drops_nan_pairs(func):
    n = np.nan
    _same(func, [5, n, 9, 2, 4, n], [4, 6, n, 3, 8, n], [5, 2, 4], [4, 3, 8])


def check_drops_inf_pairs(func):
    i = np.inf
    _same(func, [5, i, 9, 2, 4, i], [4, 6, i, 3, 8, i], [5, 2, 4], [4, 3, 8])


def check_replaces_nan(func):
    n = np.nan
    _same(func, [5, n, 9, 2, 4], [4, 6, n, 3, 8],
          [5, 1.5, 9, 2, 4], [4, 6, 1.5, 3, 8], replace_nan=1.5)


def check_replaces_inf(func):
    i = np.inf
    _same(func, [5, i, 9, 2, 4], [4, 6, i, 3, 8],
          [5, 1.5, 9, 2, 4], [4, 6, 1.5, 3, 8], replace_inf=1.5)


def check_removes_negative_pairs(func):
    _same(func, [5, -1, 9, 2, 4], [4, 6, -7, 3, 8], [5, 2, 4], [4, 3, 8],
          remove_neg=True)


def check_removes_zero_pairs(func):
    _same(func, [5, 0, 9, 2, 4], [4, 6, 0, 3, 8], [5, 2, 4], [4, 3, 8],
          remove_zero=True)


def check_list_and_int_input(func):
    result = func([5, 7, 9, 2], [4, 6, 10, 3])
    assert isinstance(result, np.floating)
    assert result == close(func(np.array([5.0, 7, 9, 2]), np.array([4.0, 6, 10, 3])))


def check_pair_order_is_irrelevant(func):
    order = [4, 0, 6, 2, 5, 1, 3]
    assert func(SIM2[order], OBS2[order]) == close(func(SIM2, OBS2))


# ---------------------------------------------------------------------------
# The documented formulas, recomputed independently.
# ---------------------------------------------------------------------------

def _log_ratio(s, o):
    return np.log(s / o)


def _h1(s, o):
    return (s - o) / o


def _h7(s, o):
    return (s - o) / np.minimum(s, o)


def _h8(s, o):
    return (s - o) / np.maximum(s, o)


def _r(s, o):
    ds, do = s - s.mean(), o - o.mean()
    return np.sum(ds * do) / np.sqrt(np.sum(ds ** 2) * np.sum(do ** 2))


# ---------------------------------------------------------------------------
# mle
# ---------------------------------------------------------------------------

def test_mle__hand_worked_value():
    assert he.mle(SIM, OBS) == close(-LN2 / 3)


def test_mle__matches_formula_on_longer_series():
    assert he.mle(SIM2, OBS2) == close(np.mean(_log_ratio(SIM2, OBS2)))


def test_mle__perfect_simulation_is_zero():
    assert he.mle(OBS2, OBS2.copy()) == close(0.0)


def test_mle__swapping_arguments_flips_sign():
    assert he.mle(SIM2, OBS2) == close(-he.mle(OBS2, SIM2))


def test_mle__invariant_to_change_of_units():
    assert he.mle(SIM2 * 35.3, OBS2 * 35.3) == close(he.mle(SIM2, OBS2))


def test_mle__constant_factor_gives_its_log():
    assert he.mle(3 * OBS2, OBS2) == close(np.log(3.0))


def test_mle__drops_nan_pairs():
    check_drops_nan_pairs(he.mle)


def test_mle__drops_inf_pairs():
    check_drops_inf_pairs(he.mle)


def test_mle__replaces_nan():
    check_replaces_nan(he.mle)


def test_mle__replaces_inf():
    check_replaces_inf(he.mle)


def test_mle__removes_negative_pairs():
    check_removes_negative_pairs(he.mle)


def test_mle__removes_zero_pairs():
    check_removes_zero_pairs(he.mle)


def test_mle__list_and_int_input():
    check_list_and_int_input(he.mle)


def test_mle__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.mle)


# ---------------------------------------------------------------------------
# male
# ---------------------------------------------------------------------------

def test_male__hand_worked_value():
    assert he.male(SIM, OBS) == close(LN2)


def test_male__matches_formula_on_longer_series():
    assert he.male(SIM2, OBS2) == close(np.mean(np.abs(_log_ratio(SIM2, OBS2))))


def test_male__perfect_simulation_is_zero():
    assert he.male(OBS2, OBS2.copy()) == close(0.0)


def test_male__symmetric_in_its_arguments():
    assert he.male(SIM2, OBS2) == close(he.male(OBS2, SIM2))


def test_male__invariant_to_change_of_units():
    assert he.male(SIM2 * 35.3, OBS2 * 35.3) == close(he.male(SIM2, OBS2))


def test_male__over_and_underestimate_do_not_cancel():
    assert he.male([2.0, 1.0], [1.0, 2.0]) == close(LN2)


def test_male__drops_nan_pairs():
    check_drops_nan_pairs(he.male)


def test_male__drops_inf_pairs():
    check_drops_inf_pairs(he.male)


def test_male__replaces_nan():
    check_replaces_nan(he.male)


def test_male__replaces_inf():
    check_replaces_inf(he.male)


def test_male__removes_negative_pairs():
    check_removes_negative_pairs(he.male)


def test_male__removes_zero_pairs():
    check_removes_zero_pairs(he.male)


def test_male__list_and_int_input():
    check_list_and_int_input(he.male)


def test_male__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.male)


# ---------------------------------------------------------------------------
# msle
# ---------------------------------------------------------------------------

def test_msle__hand_worked_value():
    assert he.msle(SIM, OBS) == close(5 * LN2 ** 2 / 3)


def test_msle__matches_formula_on_longer_series():
    assert he.msle(SIM2, OBS2) == close(np.mean(_log_ratio(SIM2, OBS2) ** 2))


def test_msle__perfect_simulation_is_zero():
    assert he.msle(OBS2, OBS2.copy()) == close(0.0)


def test_msle__symmetric_in_its_arguments():
    assert he.msle(SIM2, OBS2) == close(he.msle(OBS2, SIM2))


def test_msle__invariant_to_change_of_units():
    assert he.msle(SIM2 * 35.3, OBS2 * 35.3) == close(he.msle(SIM2, OBS2))


def test_msle__constant_factor_gives_squared_log():
    assert he.msle(OBS2 / 4, OBS2) == close(np.log(4.0) ** 2)


def test_msle__drops_nan_pairs():
    check_drops_nan_pairs(he.msle)


def test_msle__drops_inf_pairs():
    check_drops_inf_pairs(he.msle)


def test_msle__replaces_nan():
    check_replaces_nan(he.msle)


def test_msle__replaces_inf():
    check_replaces_inf(he.msle)


def test_msle__removes_negative_pairs():
    check_removes_negative_pairs(he.msle)


def test_msle__removes_zero_pairs():
    check_removes_zero_pairs(he.msle)


def test_msle__list_and_int_input():
    check_list_and_int_input(he.msle)


def test_msle__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.msle)


# ---------------------------------------------------------------------------
# acc
# ---------------------------------------------------------------------------

def test_acc__population_sigma_hand_worked_value():
    assert he.acc(SIM, OBS) == close(-5 / np.sqrt(28))


def test_acc__population_sigma_matches_formula_on_longer_series():
    assert he.acc(SIM2, OBS2) == close(_r(SIM2, OBS2))


def test_acc__population_sigma_increasing_linear_relation_is_one():
    assert he.acc(2 * OBS2 + 3, OBS2) == close(1.0)


def test_acc__population_sigma_decreasing_linear_relation_is_minus_one():
    assert he.acc(40 - 2 * OBS2, OBS2) == close(-1.0)


def test_acc__uncorrelated_anomalies_give_zero():
    assert he.acc([1.0, -1.0, -1.0, 1.0], [1.0, 2.0, 3.0, 4.0]) == close(0.0)


def test_acc__invariant_to_shift_and_positive_scale():
    assert he.acc(3 * SIM2 + 7, 0.5 * OBS2 - 2) == close(he.acc(SIM2, OBS2))


def test_acc__negating_simulation_flips_sign():
    assert he.acc(-SIM2, OBS2) == close(-he.acc(SIM2, OBS2))


def test_acc__stays_within_documented_range():
    assert -1 - 1e-12 <= he.acc(SIM2, OBS2) <= 1 + 1e-12


def test_acc__symmetric_in_its_arguments():
    assert he.acc(SIM2, OBS2) == close(he.acc(OBS2, SIM2))


def test_acc__drops_nan_pairs():
    check_drops_nan_pairs(he.acc)


def test_acc__drops_inf_pairs():
    check_drops_inf_pairs(he.acc)


def test_acc__replaces_nan():
    check_replaces_nan(he.acc)


def test_acc__replaces_inf():
    check_replaces_inf(he.acc)


def test_acc__removes_negative_pairs():
    check_removes_negative_pairs(he.acc)


def test_acc__removes_zero_pairs():
    check_removes_zero_pairs(he.acc)


def test_acc__list_and_int_input():
    check_list_and_int_input(he.acc)


def test_acc__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.acc)


# ---------------------------------------------------------------------------
# mapd
# ---------------------------------------------------------------------------

def test_mapd__hand_worked_percent_value():
    assert he.mapd(SIM, OBS) == close(100 * 4 / 7)


def test_mapd__percent_matches_formula_on_longer_series():
    assert he.mapd(SIM2, OBS2) == close(100 * np.sum(np.abs(SIM2 - OBS2)) / np.sum(np.abs(OBS2)))


def test_mapd__perfect_simulation_is_zero():
    assert he.mapd(OBS2, OBS2.copy()) == close(0.0)


def test_mapd__invariant_to_change_of_units():
    assert he.mapd(SIM2 * 35.3, OBS2 * 35.3) == close(he.mapd(SIM2, OBS2))


def test_mapd__percent_value_with_negative_observations_uses_absolute_denominator():
    assert he.mapd([-1.0, -5.0], [-2.0, -4.0]) == close(100 * 2 / 6)


def test_mapd__doubling_the_errors_doubles_the_result():
    assert he.mapd(OBS2 + 2 * (SIM2 - OBS2), OBS2) == close(2 * he.mapd(SIM2, OBS2))


def test_mapd__drops_nan_pairs():
    check_drops_nan_pairs(he.mapd)


def test_mapd__drops_inf_pairs():
    check_drops_inf_pairs(he.mapd)


def test_mapd__replaces_nan():
    check_replaces_nan(he.mapd)


def test_mapd__replaces_inf():
    check_replaces_inf(he.mapd)


def test_mapd__removes_negative_pairs():
    check_removes_negative_pairs(he.mapd)


def test_mapd__removes_zero_pairs():
    check_removes_zero_pairs(he.mapd)


def test_mapd__list_and_int_input():
    check_list_and_int_input(he.mapd)


def test_mapd__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.mapd)


# ---------------------------------------------------------------------------
# h7_mhe
# ---------------------------------------------------------------------------

def test_h7_mhe__hand_worked_value():
    assert he.h7_mhe(SIM, OBS) == close(-2 / 3)


def test_h7_mhe__matches_formula_on_longer_series():
    assert he.h7_mhe(SIM2, OBS2) == close(np.mean(_h7(SIM2, OBS2)))


def test_h7_mhe__perfect_simulation_is_zero():
    assert he.h7_mhe(OBS2, OBS2.copy()) == close(0.0)


def test_h7_mhe__invariant_to_change_of_units():
    assert he.h7_mhe(SIM2 * 35.3, OBS2 * 35.3) == close(he.h7_mhe(SIM2, OBS2))


def test_h7_mhe__swapping_arguments_flips_sign():
    assert he.h7_mhe(SIM2, OBS2) == close(-he.h7_mhe(OBS2, SIM2))


def test_h7_mhe__denominator_is_the_smaller_value():
    assert he.h7_mhe([8.0], [2.0]) == close(3.0)
    assert he.h7_mhe([2.0], [8.0]) == close(-3.0)


def test_h7_mhe__drops_nan_pairs():
    check_drops_nan_pairs(he.h7_mhe)


def test_h7_mhe__drops_inf_pairs():
    check_drops_inf_pairs(he.h7_mhe)


def test_h7_mhe__replaces_nan():
    check_replaces_nan(he.h7_mhe)


def test_h7_mhe__replaces_inf():
    check_replaces_inf(he.h7_mhe)


def test_h7_mhe__removes_negative_pairs():
    check_removes_negative_pairs(he.h7_mhe)


def test_h7_mhe__removes_zero_pairs():
    check_removes_zero_pairs(he.h7_mhe)


def test_h7_mhe__list_and_int_input():
    check_list_and_int_input(he.h7_mhe)


def test_h7_mhe__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.h7_mhe)


# ---------------------------------------------------------------------------
# h7_mahe
# ---------------------------------------------------------------------------

def test_h7_mahe__hand_worked_value():
    assert he.h7_mahe(SIM, OBS) == close(4 / 3)


def test_h7_mahe__matches_formula_on_longer_series():
    assert he.h7_mahe(SIM2, OBS2) == close(np.mean(np.abs(_h7(SIM2, OBS2))))


def test_h7_mahe__perfect_simulation_is_zero():
    assert he.h7_mahe(OBS2, OBS2.copy()) == close(0.0)


def test_h7_mahe__symmetric_in_its_arguments():
    assert he.h7_mahe(SIM2, OBS2) == close(he.h7_mahe(OBS2, SIM2))


def test_h7_mahe__invariant_to_change_of_units():
    assert he.h7_mahe(SIM2 * 35.3, OBS2 * 35.3) == close(he.h7_mahe(SIM2, OBS2))


def test_h7_mahe__not_below_magnitude_of_mean_error():
    assert he.h7_mahe(SIM2, OBS2) >= abs(he.h7_mhe(SIM2, OBS2))


def test_h7_mahe__not_below_h10_mahe():
    assert he.h7_mahe(SIM2, OBS2) >= he.h10_mahe(SIM2, OBS2)


def test_h7_mahe__drops_nan_pairs():
    check_drops_nan_pairs(he.h7_mahe)


def test_h7_mahe__drops_inf_pairs():
    check_drops_inf_pairs(he.h7_mahe)


def test_h7_mahe__replaces_nan():
    check_replaces_nan(he.h7_mahe)


def test_h7_mahe__replaces_inf():
    check_replaces_inf(he.h7_mahe)


def test_h7_mahe__removes_negative_pairs():
    check_removes_negative_pairs(he.h7_mahe)


def test_h7_mahe__removes_zero_pairs():
    check_removes_zero_pairs(he.h7_mahe)


def test_h7_mahe__list_and_int_input():
    check_list_and_int_input(he.h7_mahe)


def test_h7_mahe__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.h7_mahe)


# ---------------------------------------------------------------------------
# h7_rmshe
# ---------------------------------------------------------------------------

def test_h7_rmshe__hand_worked_value():
    assert he.h7_rmshe(SIM, OBS) == close(np.sqrt(10 / 3))


def test_h7_rmshe__matches_formula_on_longer_series():
    assert he.h7_rmshe(SIM2, OBS2) == close(np.sqrt(np.mean(_h7(SIM2, OBS2) ** 2)))


def test_h7_rmshe__perfect_simulation_is_zero():
    assert he.h7_rmshe(OBS2, OBS2.copy()) == close(0.0)


def test_h7_rmshe__symmetric_in_its_arguments():
    assert he.h7_rmshe(SIM2, OBS2) == close(he.h7_rmshe(OBS2, SIM2))


def test_h7_rmshe__invariant_to_change_of_units():
    assert he.h7_rmshe(SIM2 * 35.3, OBS2 * 35.3) == close(he.h7_rmshe(SIM2, OBS2))


def test_h7_rmshe__not_below_mean_absolute_error():
    assert he.h7_rmshe(SIM2, OBS2) >= he.h7_mahe(SIM2, OBS2)


def test_h7_rmshe__not_below_h10_rmshe():
    assert he.h7_rmshe(SIM2, OBS2) >= he.h10_rmshe(SIM2, OBS2)


def test_h7_rmshe__drops_nan_pairs():
    check_drops_nan_pairs(he.h7_rmshe)


def test_h7_rmshe__drops_inf_pairs():
    check_drops_inf_pairs(he.h7_rmshe)


def test_h7_rmshe__replaces_nan():
    check_replaces_nan(he.h7_rmshe)


def test_h7_rmshe__replaces_inf():
    check_replaces_inf(he.h7_rmshe)


def test_h7_rmshe__removes_negative_pairs():
    check_removes_negative_pairs(he.h7_rmshe)


def test_h7_rmshe__removes_zero_pairs():
    check_removes_zero_pairs(he.h7_rmshe)


def test_h7_rmshe__list_and_int_input():
    check_list_and_int_input(he.h7_rmshe)


def test_h7_rmshe__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.h7_rmshe)


# ---------------------------------------------------------------------------
# h8_mhe
# ---------------------------------------------------------------------------

def test_h8_mhe__hand_worked_value():
    assert he.h8_mhe(SIM, OBS) == close(-1 / 12)


def test_h8_mhe__matches_formula_on_longer_series():
    assert he.h8_mhe(SIM2, OBS2) == close(np.mean(_h8(SIM2, OBS2)))


def test_h8_mhe__perfect_simulation_is_zero():
    assert he.h8_mhe(OBS2, OBS2.copy()) == close(0.0)


def test_h8_mhe__invariant_to_change_of_units():
    assert he.h8_mhe(SIM2 * 35.3, OBS2 * 35.3) == close(he.h8_mhe(SIM2, OBS2))


def test_h8_mhe__swapping_arguments_flips_sign():
    assert he.h8_mhe(SIM2, OBS2) == close(-he.h8_mhe(OBS2, SIM2))


def test_h8_mhe__denominator_is_the_larger_value():
    assert he.h8_mhe([8.0], [2.0]) == close(0.75)
    assert he.h8_mhe([2.0], [8.0]) == close(-0.75)


def test_h8_mhe__drops_nan_pairs():
    check_drops_nan_pairs(he.h8_mhe)


def test_h8_mhe__drops_inf_pairs():
    check_drops_inf_pairs(he.h8_mhe)


def test_h8_mhe__replaces_nan():
    check_replaces_nan(he.h8_mhe)


def test_h8_mhe__replaces_inf():
    check_replaces_inf(he.h8_mhe)


def test_h8_mhe__removes_negative_pairs():
    check_removes_negative_pairs(he.h8_mhe)


def test_h8_mhe__removes_zero_pairs():
    check_removes_zero_pairs(he.h8_mhe)


def test_h8_mhe__list_and_int_input():
    check_list_and_int_input(he.h8_mhe)


def test_h8_mhe__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.h8_mhe)


# ---------------------------------------------------------------------------
# h8_mahe
# ---------------------------------------------------------------------------

def test_h8_mahe__hand_worked_value():
    assert he.h8_mahe(SIM, OBS) == close(5 / 12)


def test_h8_mahe__matches_formula_on_longer_series():
    assert he.h8_mahe(SIM2, OBS2) == close(np.mean(np.abs(_h8(SIM2, OBS2))))


def test_h8_mahe__perfect_simulation_is_zero():
    assert he.h8_mahe(OBS2, OBS2.copy()) == close(0.0)


def test_h8_mahe__symmetric_in_its_arguments():
    assert he.h8_mahe(SIM2, OBS2) == close(he.h8_mahe(OBS2, SIM2))


def test_h8_mahe__invariant_to_change_of_units():
    assert he.h8_mahe(SIM2 * 35.3, OBS2 * 35.3) == close(he.h8_mahe(SIM2, OBS2))


def test_h8_mahe__not_below_magnitude_of_mean_error():
    assert he.h8_mahe(SIM2, OBS2) >= abs(he.h8_mhe(SIM2, OBS2))


def test_h8_mahe__below_one_for_positive_data():
    assert 0 <= he.h8_mahe(1000 * OBS2, OBS2) < 1


def test_h8_mahe__drops_nan_pairs():
    check_drops_nan_pairs(he.h8_mahe)


def test_h8_mahe__drops_inf_pairs():
    check_drops_inf_pairs(he.h8_mahe)


def test_h8_mahe__replaces_nan():
    check_replaces_nan(he.h8_mahe)


def test_h8_mahe__replaces_inf():
    check_replaces_inf(he.h8_mahe)


def test_h8_mahe__removes_negative_pairs():
    check_removes_negative_pairs(he.h8_mahe)


def test_h8_mahe__removes_zero_pairs():
    check_removes_zero_pairs(he.h8_mahe)


def test_h8_mahe__list_and_int_input():
    check_list_and_int_input(he.h8_mahe)


def test_h8_mahe__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.h8_mahe)


# ---------------------------------------------------------------------------
# h8_rmshe
# ---------------------------------------------------------------------------

def test_h8_rmshe__hand_worked_value():
    assert he.h8_rmshe(SIM, OBS) == close(np.sqrt(13 / 48))


def test_h8_rmshe__matches_formula_on_longer_series():
    assert he.h8_rmshe(SIM2, OBS2) == close(np.sqrt(np.mean(_h8(SIM2, OBS2) ** 2)))


def test_h8_rmshe__perfect_simulation_is_zero():
    assert he.h8_rmshe(OBS2, OBS2.copy()) == close(0.0)


def test_h8_rmshe__symmetric_in_its_arguments():
    assert he.h8_rmshe(SIM2, OBS2) == close(he.h8_rmshe(OBS2, SIM2))


def test_h8_rmshe__invariant_to_change_of_units():
    assert he.h8_rmshe(SIM2 * 35.3, OBS2 * 35.3) == close(he.h8_rmshe(SIM2, OBS2))


def test_h8_rmshe__not_below_mean_absolute_error():
    assert he.h8_rmshe(SIM2, OBS2) >= he.h8_mahe(SIM2, OBS2)


def test_h8_rmshe__not_above_h10_rmshe():
    assert he.h8_rmshe(SIM2, OBS2) <= he.h10_rmshe(SIM2, OBS2)


def test_h8_rmshe__drops_nan_pairs():
    check_drops_nan_pairs(he.h8_rmshe)


def test_h8_rmshe__drops_inf_pairs():
    check_drops_inf_pairs(he.h8_rmshe)


def test_h8_rmshe__replaces_nan():
    check_replaces_nan(he.h8_rmshe)


def test_h8_rmshe__replaces_inf():
    check_replaces_inf(he.h8_rmshe)


def test_h8_rmshe__removes_negative_pairs():
    check_removes_negative_pairs(he.h8_rmshe)


def test_h8_rmshe__removes_zero_pairs():
    check_removes_zero_pairs(he.h8_rmshe)


def test_h8_rmshe__list_and_int_input():
    check_list_and_int_input(he.h8_rmshe)


def test_h8_rmshe__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.h8_rmshe)


# ---------------------------------------------------------------------------
# h10_mhe
# ---------------------------------------------------------------------------

def test_h10_mhe__hand_worked_value():
    assert he.h10_mhe(SIM, OBS) == close(-LN2 / 3)


def test_h10_mhe__matches_formula_on_longer_series():
    assert he.h10_mhe(SIM2, OBS2) == close(np.mean(_log_ratio(SIM2, OBS2)))


def test_h10_mhe__perfect_simulation_is_zero():
    assert he.h10_mhe(OBS2, OBS2.copy()) == close(0.0)


def test_h10_mhe__invariant_to_change_of_units():
    assert he.h10_mhe(SIM2 * 35.3, OBS2 * 35.3) == close(he.h10_mhe(SIM2, OBS2))


def test_h10_mhe__swapping_arguments_flips_sign():
    assert he.h10_mhe(SIM2, OBS2) == close(-he.h10_mhe(OBS2, SIM2))


def test_h10_mhe__equals_mle():
    assert he.h10_mhe(SIM2, OBS2) == close(he.mle(SIM2, OBS2))


def test_h10_mhe__drops_nan_pairs():
    check_drops_nan_pairs(he.h10_mhe)


def test_h10_mhe__drops_inf_pairs():
    check_drops_inf_pairs(he.h10_mhe)


def test_h10_mhe__replaces_nan():
    check_replaces_nan(he.h10_mhe)


def test_h10_mhe__replaces_inf():
    check_replaces_inf(he.h10_mhe)


def test_h10_mhe__removes_negative_pairs():
    check_removes_negative_pairs(he.h10_mhe)


def test_h10_mhe__removes_zero_pairs():
    check_removes_zero_pairs(he.h10_mhe)


def test_h10_mhe__list_and_int_input():
    check_list_and_int_input(he.h10_mhe)


def test_h10_mhe__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.h10_mhe)


# ---------------------------------------------------------------------------
# h10_mahe
# ---------------------------------------------------------------------------

def test_h10_mahe__hand_worked_value():
    assert he.h10_mahe(SIM, OBS) == close(LN2)


def test_h10_mahe__matches_formula_on_longer_series():
    assert he.h10_mahe(SIM2, OBS2) == close(np.mean(np.abs(_log_ratio(SIM2, OBS2))))


def test_h10_mahe__perfect_simulation_is_zero():
    assert he.h10_mahe(OBS2, OBS2.copy()) == close(0.0)


def test_h10_mahe__symmetric_in_its_arguments():
    assert he.h10_mahe(SIM2, OBS2) == close(he.h10_mahe(OBS2, SIM2))


def test_h10_mahe__invariant_to_change_of_units():
    assert he.h10_mahe(SIM2 * 35.3, OBS2 * 35.3) == close(he.h10_mahe(SIM2, OBS2))


def test_h10_mahe__not_below_magnitude_of_mean_error():
    assert he.h10_mahe(SIM2, OBS2) >= abs(he.h10_mhe(SIM2, OBS2))


def test_h10_mahe__equals_male():
    assert he.h10_mahe(SIM2, OBS2) == close(he.male(SIM2, OBS2))


def test_h10_mahe__drops_nan_pairs():
    check_drops_nan_pairs(he.h10_mahe)


def test_h10_mahe__drops_inf_pairs():
    check_drops_inf_pairs(he.h10_mahe)


def test_h10_mahe__replaces_nan():
    check_replaces_nan(he.h10_mahe)


def test_h10_mahe__replaces_inf():
    check_replaces_inf(he.h10_mahe)


def test_h10_mahe__removes_negative_pairs():
    check_removes_negative_pairs(he.h10_mahe)


def test_h10_mahe__removes_zero_pairs():
    check_removes_zero_pairs(he.h10_mahe)


def test_h10_mahe__list_and_int_input():
    check_list_and_int_input(he.h10_mahe)


def test_h10_mahe__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.h10_mahe)


# ---------------------------------------------------------------------------
# h10_rmshe
# ---------------------------------------------------------------------------

def test_h10_rmshe__hand_worked_value():
    assert he.h10_rmshe(SIM, OBS) == close(np.sqrt(5 / 3) * LN2)


def test_h10_rmshe__matches_formula_on_longer_series():
    assert he.h10_rmshe(SIM2, OBS2) == close(np.sqrt(np.mean(_log_ratio(SIM2, OBS2) ** 2)))


def test_h10_rmshe__perfect_simulation_is_zero():
    assert he.h10_rmshe(OBS2, OBS2.copy()) == close(0.0)


def test_h10_rmshe__symmetric_in_its_arguments():
    assert he.h10_rmshe(SIM2, OBS2) == close(he.h10_rmshe(OBS2, SIM2))


def test_h10_rmshe__invariant_to_change_of_units():
    assert he.h10_rmshe(SIM2 * 35.3, OBS2 * 35.3) == close(he.h10_rmshe(SIM2, OBS2))


def test_h10_rmshe__not_below_mean_absolute_error():
    assert he.h10_rmshe(SIM2, OBS2) >= he.h10_mahe(SIM2, OBS2)


def test_h10_rmshe__equals_root_of_msle():
    assert he.h10_rmshe(SIM2, OBS2) == close(np.sqrt(he.msle(SIM2, OBS2)))


def test_h10_rmshe__drops_nan_pairs():
    check_drops_nan_pairs(he.h10_rmshe)


def test_h10_rmshe__drops_inf_pairs():
    check_drops_inf_pairs(he.h10_rmshe)


def test_h10_rmshe__replaces_nan():
    check_replaces_nan(he.h10_rmshe)


def test_h10_rmshe__replaces_inf():
    check_replaces_inf(he.h10_rmshe)


def test_h10_rmshe__removes_negative_pairs():
    check_removes_negative_pairs(he.h10_rmshe)


def test_h10_rmshe__removes_zero_pairs():
    check_removes_zero_pairs(he.h10_rmshe)


def test_h10_rmshe__list_and_int_input():
    check_list_and_int_input(he.h10_rmshe)


def test_h10_rmshe__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.h10_rmshe)


# ---------------------------------------------------------------------------
# mean_var
# ---------------------------------------------------------------------------

def test_mean_var__perfect_simulation_is_zero():
    assert he.mean_var(OBS2, OBS2.copy()) == close(0.0)


def test_mean_var__proportional_simulation_is_zero():
    assert he.mean_var(7 * OBS2, OBS2) == close(0.0)


def test_mean_var__reciprocal_simulation_is_zero():
    assert he.mean_var(1 / OBS2, OBS2) == close(0.0)


def test_mean_var__positive_when_observed_logs_vary_more():
    assert he.mean_var(np.sqrt(OBS2), OBS2) > 0


def test_mean_var__negative_when_simulated_logs_vary_more():
    assert he.mean_var(OBS2 ** 2, OBS2) < 0


def test_mean_var__swapping_arguments_flips_sign():
    assert he.mean_var(SIM2, OBS2) == close(-he.mean_var(OBS2, SIM2))


def test_mean_var__ratio_of_power_transforms():
    # var(ln O**k) = k**2 var(ln O), so the ratio is (1 - 9) / (1 - 4).
    ratio = he.mean_var(OBS2 ** 3, OBS2) / he.mean_var(OBS2 ** 2, OBS2)
    assert ratio == close(8 / 3)


def test_mean_var__invariant_to_separate_rescaling():
    assert he.mean_var(3 * SIM2, 0.2 * OBS2) == close(he.mean_var(SIM2, OBS2))


def test_mean_var__pairing_of_the_two_series_is_irrelevant():
    assert he.mean_var(SIM2[::-1], OBS2) == close(he.mean_var(SIM2, OBS2))


def test_mean_var__drops_nan_pairs():
    check_drops_nan_pairs(he.mean_var)


def test_mean_var__drops_inf_pairs():
    check_drops_inf_pairs(he.mean_var)


def test_mean_var__replaces_nan():
    check_replaces_nan(he.mean_var)


def test_mean_var__replaces_inf():
    check_replaces_inf(he.mean_var)


def test_mean_var__removes_negative_pairs():
    check_removes_negative_pairs(he.mean_var)


def test_mean_var__removes_zero_pairs():
    check_removes_zero_pairs(he.mean_var)


def test_mean_var__list_and_int_input():
    check_list_and_int_input(he.mean_var)


def test_mean_var__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.mean_var)


# ---------------------------------------------------------------------------
# rmse
# ---------------------------------------------------------------------------

def test_rmse__hand_worked_value():
    assert he.rmse(SIM, OBS) == close(np.sqrt(10 / 3))


def test_rmse__matches_formula_on_longer_series():
    assert he.rmse(SIM2, OBS2) == close(np.sqrt(np.mean((SIM2 - OBS2) ** 2)))


def test_rmse__perfect_simulation_is_zero():
    assert he.rmse(OBS2, OBS2.copy()) == close(0.0)


def test_rmse__symmetric_in_its_arguments():
    assert he.rmse(SIM2, OBS2) == close(he.rmse(OBS2, SIM2))


def test_rmse__constant_offset_gives_its_magnitude():
    assert he.rmse(OBS2 - 2.5, OBS2) == close(2.5)


def test_rmse__scales_with_the_data_units():
    assert he.rmse(10 * SIM2, 10 * OBS2) == close(10 * he.rmse(SIM2, OBS2))


def test_rmse__keeps_zeros_and_negatives_by_default():
    assert he.rmse([0.0, -1.0], [3.0, 3.0]) == close(np.sqrt((9 + 16) / 2))


def test_rmse__zero_is_a_valid_nan_replacement():
    assert he.rmse([np.nan, 1.0], [3.0, 1.0], replace_nan=0.0) == close(np.sqrt(4.5))


def test_rmse__zero_is_a_valid_inf_replacement():
    assert he.rmse([np.inf, 1.0], [3.0, 1.0], replace_inf=0.0) == close(np.sqrt(4.5))


def test_rmse__drops_nan_pairs():
    check_drops_nan_pairs(he.rmse)


def test_rmse__drops_inf_pairs():
    check_drops_inf_pairs(he.rmse)


def test_rmse__replaces_nan():
    check_replaces_nan(he.rmse)


def test_rmse__replaces_inf():
    check_replaces_inf(he.rmse)


def test_rmse__removes_negative_pairs():
    check_removes_negative_pairs(he.rmse)


def test_rmse__removes_zero_pairs():
    check_removes_zero_pairs(he.rmse)


def test_rmse__list_and_int_input():
    check_list_and_int_input(he.rmse)


def test_rmse__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.rmse)


# ---------------------------------------------------------------------------
# nse
# ---------------------------------------------------------------------------

def test_nse__hand_worked_value():
    assert he.nse(SIM, OBS) == close(-8 / 7)


def test_nse__matches_formula_on_longer_series():
    assert he.nse(SIM2, OBS2) == close(1 - np.sum((SIM2 - OBS2) ** 2) / np.sum((OBS2 - OBS2.mean()) ** 2))


def test_nse__perfect_simulation_is_one():
    assert he.nse(OBS2, OBS2.copy()) == close(1.0)


def test_nse__observed_mean_as_prediction_is_zero():
    assert he.nse(np.full(OBS2.shape, OBS2.mean()), OBS2) == close(0.0)


def test_nse__invariant_to_common_shift_and_scale():
    assert he.nse(4 * SIM2 - 9, 4 * OBS2 - 9) == close(he.nse(SIM2, OBS2))


def test_nse__constant_bias_lowers_score_by_known_amount():
    expected = 1 - len(OBS2) * 4.0 / np.sum((OBS2 - OBS2.mean()) ** 2)
    assert he.nse(OBS2 + 2, OBS2) == close(expected)


def test_nse__drops_nan_pairs():
    check_drops_nan_pairs(he.nse)


def test_nse__drops_inf_pairs():
    check_drops_inf_pairs(he.nse)


def test_nse__replaces_nan():
    check_replaces_nan(he.nse)


def test_nse__replaces_inf():
    check_replaces_inf(he.nse)


def test_nse__removes_negative_pairs():
    check_removes_negative_pairs(he.nse)


def test_nse__removes_zero_pairs():
    check_removes_zero_pairs(he.nse)


def test_nse__list_and_int_input():
    check_list_and_int_input(he.nse)


def test_nse__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.nse)


# ---------------------------------------------------------------------------
# mape
# ---------------------------------------------------------------------------

def test_mape__hand_worked_value():
    assert he.mape(SIM, OBS) == close(175 / 3)


def test_mape__matches_formula_on_longer_series():
    assert he.mape(SIM2, OBS2) == close(100 * np.mean(np.abs((SIM2 - OBS2) / OBS2)))


def test_mape__perfect_simulation_is_zero():
    assert he.mape(OBS2, OBS2.copy()) == close(0.0)


def test_mape__invariant_to_change_of_units():
    assert he.mape(SIM2 * 35.3, OBS2 * 35.3) == close(he.mape(SIM2, OBS2))


def test_mape__ten_percent_error_returns_ten():
    assert he.mape(1.1 * OBS2, OBS2) == close(10.0)


def test_mape__negative_observations_give_nonnegative_result():
    assert he.mape([-1.0, -5.0], [-2.0, -4.0]) == close(37.5)


def test_mape__drops_nan_pairs():
    check_drops_nan_pairs(he.mape)


def test_mape__drops_inf_pairs():
    check_drops_inf_pairs(he.mape)


def test_mape__replaces_nan():
    check_replaces_nan(he.mape)


def test_mape__replaces_inf():
    check_replaces_inf(he.mape)


def test_mape__removes_negative_pairs():
    check_removes_negative_pairs(he.mape)


def test_mape__removes_zero_pairs():
    check_removes_zero_pairs(he.mape)


def test_mape__list_and_int_input():
    check_list_and_int_input(he.mape)


def test_mape__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.mape)


# ---------------------------------------------------------------------------
# pearson_r
# ---------------------------------------------------------------------------

def test_pearson_r__hand_worked_value():
    assert he.pearson_r(SIM, OBS) == close(-5 / np.sqrt(28))


def test_pearson_r__matches_formula_on_longer_series():
    assert he.pearson_r(SIM2, OBS2) == close(_r(SIM2, OBS2))


def test_pearson_r__symmetric_in_its_arguments():
    assert he.pearson_r(SIM2, OBS2) == close(he.pearson_r(OBS2, SIM2))


def test_pearson_r__increasing_linear_relation_is_one():
    assert he.pearson_r(2 * OBS2 + 3, OBS2) == close(1.0)


def test_pearson_r__decreasing_linear_relation_is_minus_one():
    assert he.pearson_r(40 - 2 * OBS2, OBS2) == close(-1.0)


def test_pearson_r__uncorrelated_data_give_zero():
    assert he.pearson_r([1.0, -1.0, -1.0, 1.0], [1.0, 2.0, 3.0, 4.0]) == close(0.0)


def test_pearson_r__invariant_to_shift_and_positive_scale():
    assert he.pearson_r(3 * SIM2 + 7, 0.5 * OBS2 - 2) == close(he.pearson_r(SIM2, OBS2))


def test_pearson_r__drops_nan_pairs():
    check_drops_nan_pairs(he.pearson_r)


def test_pearson_r__drops_inf_pairs():
    check_drops_inf_pairs(he.pearson_r)


def test_pearson_r__replaces_nan():
    check_replaces_nan(he.pearson_r)


def test_pearson_r__replaces_inf():
    check_replaces_inf(he.pearson_r)


def test_pearson_r__removes_negative_pairs():
    check_removes_negative_pairs(he.pearson_r)


def test_pearson_r__removes_zero_pairs():
    check_removes_zero_pairs(he.pearson_r)


def test_pearson_r__list_and_int_input():
    check_list_and_int_input(he.pearson_r)


def test_pearson_r__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.pearson_r)


# ---------------------------------------------------------------------------
# h1_mhe
# ---------------------------------------------------------------------------

def test_h1_mhe__hand_worked_value():
    assert he.h1_mhe(SIM, OBS) == close(1 / 12)


def test_h1_mhe__matches_formula_on_longer_series():
    assert he.h1_mhe(SIM2, OBS2) == close(np.mean(_h1(SIM2, OBS2)))


def test_h1_mhe__perfect_simulation_is_zero():
    assert he.h1_mhe(OBS2, OBS2.copy()) == close(0.0)


def test_h1_mhe__invariant_to_change_of_units():
    assert he.h1_mhe(SIM2 * 35.3, OBS2 * 35.3) == close(he.h1_mhe(SIM2, OBS2))


def test_h1_mhe__constant_factor_gives_factor_minus_one():
    assert he.h1_mhe(1.25 * OBS2, OBS2) == close(0.25)


def test_h1_mhe__denominator_is_the_observation():
    assert he.h1_mhe([4.0], [2.0]) == close(1.0)
    assert he.h1_mhe([2.0], [4.0]) == close(-0.5)


def test_h1_mhe__drops_nan_pairs():
    check_drops_nan_pairs(he.h1_mhe)


def test_h1_mhe__drops_inf_pairs():
    check_drops_inf_pairs(he.h1_mhe)


def test_h1_mhe__replaces_nan():
    check_replaces_nan(he.h1_mhe)


def test_h1_mhe__replaces_inf():
    check_replaces_inf(he.h1_mhe)


def test_h1_mhe__removes_negative_pairs():
    check_removes_negative_pairs(he.h1_mhe)


def test_h1_mhe__removes_zero_pairs():
    check_removes_zero_pairs(he.h1_mhe)


def test_h1_mhe__list_and_int_input():
    check_list_and_int_input(he.h1_mhe)


def test_h1_mhe__pair_order_is_irrelevant():
    check_pair_order_is_irrelevant(he.h1_mhe)
