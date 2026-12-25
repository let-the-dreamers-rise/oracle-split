"""Unit tests for HydroErr.HydroErr, written from SPEC.md only.

Expected values come from the documented formulas, worked by hand or with the
reference helpers below, or from mathematical identities. The spec's example
outputs are not used.

Choices where the documentation is incomplete or inconsistent:

* acc: sigma is not defined. The documented range says 1 means perfect
  correlation; with the documented 1/n factor that only holds for the population
  standard deviation, so that is what the value tests assume.
* mean_var: "var" does not say population or sample, so no test depends on it.
* mapd, mape: the formulas carry "100%", read here as percent (factor 100).

No tests for undefined cases (zero observed values without remove_zero in
ratios, logs of non-positive values, constant series in nse/pearson_r/acc, empty
input after filtering, unequal lengths): the documentation does not say what
happens.
"""
import numpy as np
import pytest

import HydroErr.HydroErr as he


def approx(x):
    return pytest.approx(x, rel=1e-9, abs=1e-12)


# Small data set with exact hand arithmetic: S - O = 1, -1, 3.
SIM = np.array([2.0, 4.0, 9.0])
OBS = np.array([1.0, 5.0, 6.0])

# Longer positive data set for identities.
SIM_L = np.array([2.5, 4.0, 9.0, 5.5, 8.0, 1.5, 7.0])
OBS_L = np.array([1.0, 5.0, 6.0, 5.0, 10.0, 2.0, 7.5])
PERM = np.array([4, 0, 6, 2, 5, 1, 3])


# Reference formulas, transcribed from the docstrings.
def _h1(s, o):
    return (s - o) / o


def _h7(s, o):
    return (s - o) / np.minimum(s, o)


def _h8(s, o):
    return (s - o) / np.maximum(s, o)


def _h10(s, o):
    return np.log(s / o)


def _rms(x):
    return np.sqrt(np.mean(x ** 2))


def _pearson(s, o):
    ds, do = s - s.mean(), o - o.mean()
    return np.sum(ds * do) / (np.sqrt(np.sum(ds ** 2)) * np.sqrt(np.sum(do ** 2)))


# ----------------------------------------------------------------------
# mle
# ----------------------------------------------------------------------

def test_mle__hand_computed_value():
    assert he.mle(SIM, OBS) == approx(np.log(2.4) / 3)


def test_mle__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.mle(s, o) == approx(np.mean(_h10(s, o)))


def test_mle__perfect_simulation():
    assert he.mle(OBS_L.copy(), OBS_L) == approx(0.0)


def test_mle__invariant_to_common_rescaling():
    assert he.mle(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.mle(SIM_L, OBS_L))


def test_mle__constant_ratio():
    assert he.mle(3 * OBS_L, OBS_L) == approx(np.log(3))


def test_mle__swapping_arrays_flips_sign():
    assert he.mle(OBS_L, SIM_L) == approx(-he.mle(SIM_L, OBS_L))


def test_mle__reciprocal_errors_cancel():
    assert he.mle([2.0, 3.0], [1.0, 6.0]) == approx(0.0)


def test_mle__order_of_pairs_is_irrelevant():
    assert he.mle(SIM_L[PERM], OBS_L[PERM]) == approx(he.mle(SIM_L, OBS_L))


def test_mle__accepts_integer_lists():
    got = he.mle([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.mle(SIM, OBS))


def test_mle__drops_nan_pairs_by_default():
    got = he.mle(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h10(s, o)))


def test_mle__drops_inf_pairs_by_default():
    got = he.mle(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h10(s, o)))


def test_mle__remove_neg_drops_pairs():
    got = he.mle(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h10(s, o)))


def test_mle__remove_zero_drops_pairs():
    got = he.mle(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h10(s, o)))


def test_mle__replace_nan_substitutes_value():
    got = he.mle(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(_h10(s, o)))


def test_mle__replace_inf_substitutes_value():
    got = he.mle(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(_h10(s, o)))


# ----------------------------------------------------------------------
# male
# ----------------------------------------------------------------------

def test_male__hand_computed_value():
    assert he.male(SIM, OBS) == approx(np.log(3.75) / 3)


def test_male__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.male(s, o) == approx(np.mean(np.abs(_h10(s, o))))


def test_male__perfect_simulation():
    assert he.male(OBS_L.copy(), OBS_L) == approx(0.0)


def test_male__invariant_to_common_rescaling():
    assert he.male(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.male(SIM_L, OBS_L))


def test_male__constant_ratio():
    assert he.male(3 * OBS_L, OBS_L) == approx(np.log(3))


def test_male__symmetric_in_arguments():
    assert he.male(OBS_L, SIM_L) == approx(he.male(SIM_L, OBS_L))


def test_male__reciprocal_errors_do_not_cancel():
    assert he.male([2.0, 3.0], [1.0, 6.0]) == approx(np.log(2))


def test_male__at_least_abs_mle():
    assert he.male(SIM_L, OBS_L) >= abs(he.mle(SIM_L, OBS_L))


def test_male__order_of_pairs_is_irrelevant():
    assert he.male(SIM_L[PERM], OBS_L[PERM]) == approx(he.male(SIM_L, OBS_L))


def test_male__accepts_integer_lists():
    got = he.male([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.male(SIM, OBS))


def test_male__drops_nan_pairs_by_default():
    got = he.male(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h10(s, o))))


def test_male__drops_inf_pairs_by_default():
    got = he.male(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h10(s, o))))


def test_male__remove_neg_drops_pairs():
    got = he.male(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h10(s, o))))


def test_male__remove_zero_drops_pairs():
    got = he.male(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h10(s, o))))


def test_male__replace_nan_substitutes_value():
    got = he.male(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(np.abs(_h10(s, o))))


def test_male__replace_inf_substitutes_value():
    got = he.male(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(np.abs(_h10(s, o))))


# ----------------------------------------------------------------------
# msle
# ----------------------------------------------------------------------

def test_msle__hand_computed_value():
    assert he.msle(SIM, OBS) == approx((np.log(2) ** 2 + np.log(1.25) ** 2 + np.log(1.5) ** 2) / 3)


def test_msle__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.msle(s, o) == approx(np.mean(_h10(s, o) ** 2))


def test_msle__perfect_simulation():
    assert he.msle(OBS_L.copy(), OBS_L) == approx(0.0)


def test_msle__invariant_to_common_rescaling():
    assert he.msle(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.msle(SIM_L, OBS_L))


def test_msle__constant_ratio():
    assert he.msle(3 * OBS_L, OBS_L) == approx(np.log(3) ** 2)


def test_msle__symmetric_in_arguments():
    assert he.msle(OBS_L, SIM_L) == approx(he.msle(SIM_L, OBS_L))


def test_msle__at_least_male_squared():
    assert he.msle(SIM_L, OBS_L) >= he.male(SIM_L, OBS_L) ** 2


def test_msle__order_of_pairs_is_irrelevant():
    assert he.msle(SIM_L[PERM], OBS_L[PERM]) == approx(he.msle(SIM_L, OBS_L))


def test_msle__accepts_integer_lists():
    got = he.msle([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.msle(SIM, OBS))


def test_msle__drops_nan_pairs_by_default():
    got = he.msle(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h10(s, o) ** 2))


def test_msle__drops_inf_pairs_by_default():
    got = he.msle(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h10(s, o) ** 2))


def test_msle__remove_neg_drops_pairs():
    got = he.msle(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h10(s, o) ** 2))


def test_msle__remove_zero_drops_pairs():
    got = he.msle(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h10(s, o) ** 2))


def test_msle__replace_nan_substitutes_value():
    got = he.msle(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(_h10(s, o) ** 2))


def test_msle__replace_inf_substitutes_value():
    got = he.msle(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(_h10(s, o) ** 2))


# ----------------------------------------------------------------------
# acc
# ----------------------------------------------------------------------

def test_acc__hand_computed_value():
    assert he.acc(SIM, OBS) == approx(16 / np.sqrt(26 * 14))


def test_acc__perfect_simulation():
    assert he.acc(OBS_L.copy(), OBS_L) == approx(1.0)


def test_acc__perfect_positive_is_one():
    assert he.acc(2 * OBS_L + 3, OBS_L) == approx(1.0)


def test_acc__perfect_negative_is_minus_one():
    assert he.acc(20 - 2 * OBS_L, OBS_L) == approx(-1.0)


def test_acc__uncorrelated_is_zero():
    assert he.acc([1.0, -1.0, -1.0, 1.0], [-3.0, -1.0, 1.0, 3.0]) == approx(0.0)


def test_acc__invariant_to_separate_positive_affine_transforms():
    assert he.acc(3 * SIM_L + 7, 0.5 * OBS_L - 4) == approx(he.acc(SIM_L, OBS_L))


def test_acc__negating_simulation_flips_sign():
    assert he.acc(-SIM_L, OBS_L) == approx(-he.acc(SIM_L, OBS_L))


def test_acc__symmetric_in_arguments():
    assert he.acc(OBS_L, SIM_L) == approx(he.acc(SIM_L, OBS_L))


def test_acc__within_documented_range():
    assert -1 <= he.acc(SIM_L, OBS_L) <= 1


def test_acc__order_of_pairs_is_irrelevant():
    assert he.acc(SIM_L[PERM], OBS_L[PERM]) == approx(he.acc(SIM_L, OBS_L))


def test_acc__accepts_integer_lists():
    got = he.acc([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.acc(SIM, OBS))


def test_acc__drops_nan_pairs_by_default():
    got = he.acc(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    assert got == approx(he.acc(np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])))


def test_acc__drops_inf_pairs_by_default():
    got = he.acc(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    assert got == approx(he.acc(np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])))


def test_acc__remove_neg_drops_pairs():
    got = he.acc(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    assert got == approx(he.acc(np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])))


def test_acc__remove_zero_drops_pairs():
    got = he.acc(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    assert got == approx(he.acc(np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])))


def test_acc__replace_nan_substitutes_value():
    got = he.acc(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    assert got == approx(he.acc(np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])))


def test_acc__replace_inf_substitutes_value():
    got = he.acc(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    assert got == approx(he.acc(np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])))


# ----------------------------------------------------------------------
# mapd
# ----------------------------------------------------------------------

def test_mapd__hand_computed_value():
    assert he.mapd(SIM, OBS) == approx(100 * 5 / 12)


def test_mapd__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.mapd(s, o) == approx(100 * np.sum(np.abs(s - o)) / np.sum(np.abs(o)))


def test_mapd__perfect_simulation():
    assert he.mapd(OBS_L.copy(), OBS_L) == approx(0.0)


def test_mapd__ten_percent_overprediction():
    assert he.mapd(1.1 * OBS_L, OBS_L) == approx(10.0)


def test_mapd__invariant_to_common_rescaling():
    assert he.mapd(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.mapd(SIM_L, OBS_L))


def test_mapd__negative_observations_use_absolute_value():
    assert he.mapd(-1.5 * OBS_L, -OBS_L) == approx(50.0)


def test_mapd__over_and_under_errors_add():
    assert he.mapd([0.0, 4.0], [2.0, 2.0]) == approx(100.0)


def test_mapd__order_of_pairs_is_irrelevant():
    assert he.mapd(SIM_L[PERM], OBS_L[PERM]) == approx(he.mapd(SIM_L, OBS_L))


def test_mapd__accepts_integer_lists():
    got = he.mapd([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.mapd(SIM, OBS))


def test_mapd__drops_nan_pairs_by_default():
    got = he.mapd(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(100 * np.sum(np.abs(s - o)) / np.sum(np.abs(o)))


def test_mapd__drops_inf_pairs_by_default():
    got = he.mapd(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(100 * np.sum(np.abs(s - o)) / np.sum(np.abs(o)))


def test_mapd__remove_neg_drops_pairs():
    got = he.mapd(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(100 * np.sum(np.abs(s - o)) / np.sum(np.abs(o)))


def test_mapd__remove_zero_drops_pairs():
    got = he.mapd(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(100 * np.sum(np.abs(s - o)) / np.sum(np.abs(o)))


def test_mapd__replace_nan_substitutes_value():
    got = he.mapd(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(100 * np.sum(np.abs(s - o)) / np.sum(np.abs(o)))


def test_mapd__replace_inf_substitutes_value():
    got = he.mapd(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(100 * np.sum(np.abs(s - o)) / np.sum(np.abs(o)))


# ----------------------------------------------------------------------
# h7_mhe
# ----------------------------------------------------------------------

def test_h7_mhe__hand_computed_value():
    assert he.h7_mhe(SIM, OBS) == approx((1 - 1 / 4 + 1 / 2) / 3)


def test_h7_mhe__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.h7_mhe(s, o) == approx(np.mean(_h7(s, o)))


def test_h7_mhe__perfect_simulation():
    assert he.h7_mhe(OBS_L.copy(), OBS_L) == approx(0.0)


def test_h7_mhe__swapping_arrays_flips_sign():
    assert he.h7_mhe(OBS_L, SIM_L) == approx(-he.h7_mhe(SIM_L, OBS_L))


def test_h7_mhe__invariant_to_common_rescaling():
    assert he.h7_mhe(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.h7_mhe(SIM_L, OBS_L))


def test_h7_mhe__constant_overprediction():
    assert he.h7_mhe(3 * OBS_L, OBS_L) == approx(2.0)


def test_h7_mhe__constant_underprediction():
    assert he.h7_mhe(OBS_L / 3, OBS_L) == approx(-2.0)


def test_h7_mhe__order_of_pairs_is_irrelevant():
    assert he.h7_mhe(SIM_L[PERM], OBS_L[PERM]) == approx(he.h7_mhe(SIM_L, OBS_L))


def test_h7_mhe__accepts_integer_lists():
    got = he.h7_mhe([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.h7_mhe(SIM, OBS))


def test_h7_mhe__drops_nan_pairs_by_default():
    got = he.h7_mhe(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h7(s, o)))


def test_h7_mhe__drops_inf_pairs_by_default():
    got = he.h7_mhe(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h7(s, o)))


def test_h7_mhe__remove_neg_drops_pairs():
    got = he.h7_mhe(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h7(s, o)))


def test_h7_mhe__remove_zero_drops_pairs():
    got = he.h7_mhe(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h7(s, o)))


def test_h7_mhe__replace_nan_substitutes_value():
    got = he.h7_mhe(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(_h7(s, o)))


def test_h7_mhe__replace_inf_substitutes_value():
    got = he.h7_mhe(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(_h7(s, o)))


# ----------------------------------------------------------------------
# h7_mahe
# ----------------------------------------------------------------------

def test_h7_mahe__hand_computed_value():
    assert he.h7_mahe(SIM, OBS) == approx((1 + 1 / 4 + 1 / 2) / 3)


def test_h7_mahe__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.h7_mahe(s, o) == approx(np.mean(np.abs(_h7(s, o))))


def test_h7_mahe__perfect_simulation():
    assert he.h7_mahe(OBS_L.copy(), OBS_L) == approx(0.0)


def test_h7_mahe__symmetric_in_arguments():
    assert he.h7_mahe(OBS_L, SIM_L) == approx(he.h7_mahe(SIM_L, OBS_L))


def test_h7_mahe__invariant_to_common_rescaling():
    assert he.h7_mahe(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.h7_mahe(SIM_L, OBS_L))


def test_h7_mahe__constant_overprediction():
    assert he.h7_mahe(3 * OBS_L, OBS_L) == approx(2.0)


def test_h7_mahe__constant_underprediction():
    assert he.h7_mahe(OBS_L / 3, OBS_L) == approx(2.0)


def test_h7_mahe__at_least_h8_mahe():
    assert he.h7_mahe(SIM_L, OBS_L) >= he.h8_mahe(SIM_L, OBS_L)


def test_h7_mahe__order_of_pairs_is_irrelevant():
    assert he.h7_mahe(SIM_L[PERM], OBS_L[PERM]) == approx(he.h7_mahe(SIM_L, OBS_L))


def test_h7_mahe__accepts_integer_lists():
    got = he.h7_mahe([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.h7_mahe(SIM, OBS))


def test_h7_mahe__drops_nan_pairs_by_default():
    got = he.h7_mahe(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h7(s, o))))


def test_h7_mahe__drops_inf_pairs_by_default():
    got = he.h7_mahe(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h7(s, o))))


def test_h7_mahe__remove_neg_drops_pairs():
    got = he.h7_mahe(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h7(s, o))))


def test_h7_mahe__remove_zero_drops_pairs():
    got = he.h7_mahe(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h7(s, o))))


def test_h7_mahe__replace_nan_substitutes_value():
    got = he.h7_mahe(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(np.abs(_h7(s, o))))


def test_h7_mahe__replace_inf_substitutes_value():
    got = he.h7_mahe(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(np.abs(_h7(s, o))))


# ----------------------------------------------------------------------
# h7_rmshe
# ----------------------------------------------------------------------

def test_h7_rmshe__hand_computed_value():
    assert he.h7_rmshe(SIM, OBS) == approx(np.sqrt((1 + 1 / 16 + 1 / 4) / 3))


def test_h7_rmshe__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.h7_rmshe(s, o) == approx(_rms(_h7(s, o)))


def test_h7_rmshe__perfect_simulation():
    assert he.h7_rmshe(OBS_L.copy(), OBS_L) == approx(0.0)


def test_h7_rmshe__symmetric_in_arguments():
    assert he.h7_rmshe(OBS_L, SIM_L) == approx(he.h7_rmshe(SIM_L, OBS_L))


def test_h7_rmshe__invariant_to_common_rescaling():
    assert he.h7_rmshe(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.h7_rmshe(SIM_L, OBS_L))


def test_h7_rmshe__constant_overprediction():
    assert he.h7_rmshe(3 * OBS_L, OBS_L) == approx(2.0)


def test_h7_rmshe__constant_underprediction():
    assert he.h7_rmshe(OBS_L / 3, OBS_L) == approx(2.0)


def test_h7_rmshe__at_least_h7_mahe():
    assert he.h7_rmshe(SIM_L, OBS_L) >= he.h7_mahe(SIM_L, OBS_L)


def test_h7_rmshe__order_of_pairs_is_irrelevant():
    assert he.h7_rmshe(SIM_L[PERM], OBS_L[PERM]) == approx(he.h7_rmshe(SIM_L, OBS_L))


def test_h7_rmshe__accepts_integer_lists():
    got = he.h7_rmshe([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.h7_rmshe(SIM, OBS))


def test_h7_rmshe__drops_nan_pairs_by_default():
    got = he.h7_rmshe(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(_h7(s, o)))


def test_h7_rmshe__drops_inf_pairs_by_default():
    got = he.h7_rmshe(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(_h7(s, o)))


def test_h7_rmshe__remove_neg_drops_pairs():
    got = he.h7_rmshe(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(_h7(s, o)))


def test_h7_rmshe__remove_zero_drops_pairs():
    got = he.h7_rmshe(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(_h7(s, o)))


def test_h7_rmshe__replace_nan_substitutes_value():
    got = he.h7_rmshe(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(_rms(_h7(s, o)))


def test_h7_rmshe__replace_inf_substitutes_value():
    got = he.h7_rmshe(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(_rms(_h7(s, o)))


# ----------------------------------------------------------------------
# h8_mhe
# ----------------------------------------------------------------------

def test_h8_mhe__hand_computed_value():
    assert he.h8_mhe(SIM, OBS) == approx((1 / 2 - 1 / 5 + 1 / 3) / 3)


def test_h8_mhe__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.h8_mhe(s, o) == approx(np.mean(_h8(s, o)))


def test_h8_mhe__perfect_simulation():
    assert he.h8_mhe(OBS_L.copy(), OBS_L) == approx(0.0)


def test_h8_mhe__swapping_arrays_flips_sign():
    assert he.h8_mhe(OBS_L, SIM_L) == approx(-he.h8_mhe(SIM_L, OBS_L))


def test_h8_mhe__invariant_to_common_rescaling():
    assert he.h8_mhe(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.h8_mhe(SIM_L, OBS_L))


def test_h8_mhe__constant_overprediction():
    assert he.h8_mhe(3 * OBS_L, OBS_L) == approx(2 / 3)


def test_h8_mhe__constant_underprediction():
    assert he.h8_mhe(OBS_L / 3, OBS_L) == approx(-2 / 3)


def test_h8_mhe__bounded_by_one_for_positive_data():
    assert -1 < he.h8_mhe(1000 * OBS_L, OBS_L) < 1


def test_h8_mhe__order_of_pairs_is_irrelevant():
    assert he.h8_mhe(SIM_L[PERM], OBS_L[PERM]) == approx(he.h8_mhe(SIM_L, OBS_L))


def test_h8_mhe__accepts_integer_lists():
    got = he.h8_mhe([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.h8_mhe(SIM, OBS))


def test_h8_mhe__drops_nan_pairs_by_default():
    got = he.h8_mhe(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h8(s, o)))


def test_h8_mhe__drops_inf_pairs_by_default():
    got = he.h8_mhe(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h8(s, o)))


def test_h8_mhe__remove_neg_drops_pairs():
    got = he.h8_mhe(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h8(s, o)))


def test_h8_mhe__remove_zero_drops_pairs():
    got = he.h8_mhe(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h8(s, o)))


def test_h8_mhe__replace_nan_substitutes_value():
    got = he.h8_mhe(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(_h8(s, o)))


def test_h8_mhe__replace_inf_substitutes_value():
    got = he.h8_mhe(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(_h8(s, o)))


# ----------------------------------------------------------------------
# h8_mahe
# ----------------------------------------------------------------------

def test_h8_mahe__hand_computed_value():
    assert he.h8_mahe(SIM, OBS) == approx((1 / 2 + 1 / 5 + 1 / 3) / 3)


def test_h8_mahe__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.h8_mahe(s, o) == approx(np.mean(np.abs(_h8(s, o))))


def test_h8_mahe__perfect_simulation():
    assert he.h8_mahe(OBS_L.copy(), OBS_L) == approx(0.0)


def test_h8_mahe__symmetric_in_arguments():
    assert he.h8_mahe(OBS_L, SIM_L) == approx(he.h8_mahe(SIM_L, OBS_L))


def test_h8_mahe__invariant_to_common_rescaling():
    assert he.h8_mahe(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.h8_mahe(SIM_L, OBS_L))


def test_h8_mahe__constant_overprediction():
    assert he.h8_mahe(3 * OBS_L, OBS_L) == approx(2 / 3)


def test_h8_mahe__constant_underprediction():
    assert he.h8_mahe(OBS_L / 3, OBS_L) == approx(2 / 3)


def test_h8_mahe__bounded_by_one_for_positive_data():
    assert 0 <= he.h8_mahe(1000 * OBS_L, OBS_L) < 1


def test_h8_mahe__order_of_pairs_is_irrelevant():
    assert he.h8_mahe(SIM_L[PERM], OBS_L[PERM]) == approx(he.h8_mahe(SIM_L, OBS_L))


def test_h8_mahe__accepts_integer_lists():
    got = he.h8_mahe([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.h8_mahe(SIM, OBS))


def test_h8_mahe__drops_nan_pairs_by_default():
    got = he.h8_mahe(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h8(s, o))))


def test_h8_mahe__drops_inf_pairs_by_default():
    got = he.h8_mahe(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h8(s, o))))


def test_h8_mahe__remove_neg_drops_pairs():
    got = he.h8_mahe(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h8(s, o))))


def test_h8_mahe__remove_zero_drops_pairs():
    got = he.h8_mahe(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h8(s, o))))


def test_h8_mahe__replace_nan_substitutes_value():
    got = he.h8_mahe(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(np.abs(_h8(s, o))))


def test_h8_mahe__replace_inf_substitutes_value():
    got = he.h8_mahe(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(np.abs(_h8(s, o))))


# ----------------------------------------------------------------------
# h8_rmshe
# ----------------------------------------------------------------------

def test_h8_rmshe__hand_computed_value():
    assert he.h8_rmshe(SIM, OBS) == approx(np.sqrt((1 / 4 + 1 / 25 + 1 / 9) / 3))


def test_h8_rmshe__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.h8_rmshe(s, o) == approx(_rms(_h8(s, o)))


def test_h8_rmshe__perfect_simulation():
    assert he.h8_rmshe(OBS_L.copy(), OBS_L) == approx(0.0)


def test_h8_rmshe__symmetric_in_arguments():
    assert he.h8_rmshe(OBS_L, SIM_L) == approx(he.h8_rmshe(SIM_L, OBS_L))


def test_h8_rmshe__invariant_to_common_rescaling():
    assert he.h8_rmshe(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.h8_rmshe(SIM_L, OBS_L))


def test_h8_rmshe__constant_overprediction():
    assert he.h8_rmshe(3 * OBS_L, OBS_L) == approx(2 / 3)


def test_h8_rmshe__constant_underprediction():
    assert he.h8_rmshe(OBS_L / 3, OBS_L) == approx(2 / 3)


def test_h8_rmshe__at_least_h8_mahe():
    assert he.h8_rmshe(SIM_L, OBS_L) >= he.h8_mahe(SIM_L, OBS_L)


def test_h8_rmshe__order_of_pairs_is_irrelevant():
    assert he.h8_rmshe(SIM_L[PERM], OBS_L[PERM]) == approx(he.h8_rmshe(SIM_L, OBS_L))


def test_h8_rmshe__accepts_integer_lists():
    got = he.h8_rmshe([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.h8_rmshe(SIM, OBS))


def test_h8_rmshe__drops_nan_pairs_by_default():
    got = he.h8_rmshe(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(_h8(s, o)))


def test_h8_rmshe__drops_inf_pairs_by_default():
    got = he.h8_rmshe(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(_h8(s, o)))


def test_h8_rmshe__remove_neg_drops_pairs():
    got = he.h8_rmshe(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(_h8(s, o)))


def test_h8_rmshe__remove_zero_drops_pairs():
    got = he.h8_rmshe(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(_h8(s, o)))


def test_h8_rmshe__replace_nan_substitutes_value():
    got = he.h8_rmshe(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(_rms(_h8(s, o)))


def test_h8_rmshe__replace_inf_substitutes_value():
    got = he.h8_rmshe(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(_rms(_h8(s, o)))


# ----------------------------------------------------------------------
# h10_mhe
# ----------------------------------------------------------------------

def test_h10_mhe__hand_computed_value():
    assert he.h10_mhe(SIM, OBS) == approx(np.log(2.4) / 3)


def test_h10_mhe__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.h10_mhe(s, o) == approx(np.mean(_h10(s, o)))


def test_h10_mhe__perfect_simulation():
    assert he.h10_mhe(OBS_L.copy(), OBS_L) == approx(0.0)


def test_h10_mhe__invariant_to_common_rescaling():
    assert he.h10_mhe(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.h10_mhe(SIM_L, OBS_L))


def test_h10_mhe__constant_ratio():
    assert he.h10_mhe(3 * OBS_L, OBS_L) == approx(np.log(3))


def test_h10_mhe__swapping_arrays_flips_sign():
    assert he.h10_mhe(OBS_L, SIM_L) == approx(-he.h10_mhe(SIM_L, OBS_L))


def test_h10_mhe__reciprocal_errors_cancel():
    assert he.h10_mhe([2.0, 3.0], [1.0, 6.0]) == approx(0.0)


def test_h10_mhe__equals_mle():
    assert he.h10_mhe(SIM_L, OBS_L) == approx(he.mle(SIM_L, OBS_L))


def test_h10_mhe__order_of_pairs_is_irrelevant():
    assert he.h10_mhe(SIM_L[PERM], OBS_L[PERM]) == approx(he.h10_mhe(SIM_L, OBS_L))


def test_h10_mhe__accepts_integer_lists():
    got = he.h10_mhe([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.h10_mhe(SIM, OBS))


def test_h10_mhe__drops_nan_pairs_by_default():
    got = he.h10_mhe(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h10(s, o)))


def test_h10_mhe__drops_inf_pairs_by_default():
    got = he.h10_mhe(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h10(s, o)))


def test_h10_mhe__remove_neg_drops_pairs():
    got = he.h10_mhe(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h10(s, o)))


def test_h10_mhe__remove_zero_drops_pairs():
    got = he.h10_mhe(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h10(s, o)))


def test_h10_mhe__replace_nan_substitutes_value():
    got = he.h10_mhe(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(_h10(s, o)))


def test_h10_mhe__replace_inf_substitutes_value():
    got = he.h10_mhe(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(_h10(s, o)))


# ----------------------------------------------------------------------
# h10_mahe
# ----------------------------------------------------------------------

def test_h10_mahe__hand_computed_value():
    assert he.h10_mahe(SIM, OBS) == approx(np.log(3.75) / 3)


def test_h10_mahe__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.h10_mahe(s, o) == approx(np.mean(np.abs(_h10(s, o))))


def test_h10_mahe__perfect_simulation():
    assert he.h10_mahe(OBS_L.copy(), OBS_L) == approx(0.0)


def test_h10_mahe__invariant_to_common_rescaling():
    assert he.h10_mahe(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.h10_mahe(SIM_L, OBS_L))


def test_h10_mahe__constant_ratio():
    assert he.h10_mahe(3 * OBS_L, OBS_L) == approx(np.log(3))


def test_h10_mahe__symmetric_in_arguments():
    assert he.h10_mahe(OBS_L, SIM_L) == approx(he.h10_mahe(SIM_L, OBS_L))


def test_h10_mahe__equals_male():
    assert he.h10_mahe(SIM_L, OBS_L) == approx(he.male(SIM_L, OBS_L))


def test_h10_mahe__order_of_pairs_is_irrelevant():
    assert he.h10_mahe(SIM_L[PERM], OBS_L[PERM]) == approx(he.h10_mahe(SIM_L, OBS_L))


def test_h10_mahe__accepts_integer_lists():
    got = he.h10_mahe([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.h10_mahe(SIM, OBS))


def test_h10_mahe__drops_nan_pairs_by_default():
    got = he.h10_mahe(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h10(s, o))))


def test_h10_mahe__drops_inf_pairs_by_default():
    got = he.h10_mahe(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h10(s, o))))


def test_h10_mahe__remove_neg_drops_pairs():
    got = he.h10_mahe(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h10(s, o))))


def test_h10_mahe__remove_zero_drops_pairs():
    got = he.h10_mahe(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(np.abs(_h10(s, o))))


def test_h10_mahe__replace_nan_substitutes_value():
    got = he.h10_mahe(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(np.abs(_h10(s, o))))


def test_h10_mahe__replace_inf_substitutes_value():
    got = he.h10_mahe(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(np.abs(_h10(s, o))))


# ----------------------------------------------------------------------
# h10_rmshe
# ----------------------------------------------------------------------

def test_h10_rmshe__hand_computed_value():
    assert he.h10_rmshe(SIM, OBS) == approx(np.sqrt((np.log(2) ** 2 + np.log(1.25) ** 2 + np.log(1.5) ** 2) / 3))


def test_h10_rmshe__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.h10_rmshe(s, o) == approx(_rms(_h10(s, o)))


def test_h10_rmshe__perfect_simulation():
    assert he.h10_rmshe(OBS_L.copy(), OBS_L) == approx(0.0)


def test_h10_rmshe__invariant_to_common_rescaling():
    assert he.h10_rmshe(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.h10_rmshe(SIM_L, OBS_L))


def test_h10_rmshe__constant_ratio():
    assert he.h10_rmshe(3 * OBS_L, OBS_L) == approx(np.log(3))


def test_h10_rmshe__symmetric_in_arguments():
    assert he.h10_rmshe(OBS_L, SIM_L) == approx(he.h10_rmshe(SIM_L, OBS_L))


def test_h10_rmshe__square_equals_msle():
    assert he.h10_rmshe(SIM_L, OBS_L) ** 2 == approx(he.msle(SIM_L, OBS_L))


def test_h10_rmshe__order_of_pairs_is_irrelevant():
    assert he.h10_rmshe(SIM_L[PERM], OBS_L[PERM]) == approx(he.h10_rmshe(SIM_L, OBS_L))


def test_h10_rmshe__accepts_integer_lists():
    got = he.h10_rmshe([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.h10_rmshe(SIM, OBS))


def test_h10_rmshe__drops_nan_pairs_by_default():
    got = he.h10_rmshe(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(_h10(s, o)))


def test_h10_rmshe__drops_inf_pairs_by_default():
    got = he.h10_rmshe(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(_h10(s, o)))


def test_h10_rmshe__remove_neg_drops_pairs():
    got = he.h10_rmshe(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(_h10(s, o)))


def test_h10_rmshe__remove_zero_drops_pairs():
    got = he.h10_rmshe(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(_h10(s, o)))


def test_h10_rmshe__replace_nan_substitutes_value():
    got = he.h10_rmshe(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(_rms(_h10(s, o)))


def test_h10_rmshe__replace_inf_substitutes_value():
    got = he.h10_rmshe(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(_rms(_h10(s, o)))


# ----------------------------------------------------------------------
# mean_var
# ----------------------------------------------------------------------

def test_mean_var__identical_series_give_zero():
    assert he.mean_var(OBS_L.copy(), OBS_L) == approx(0.0)


def test_mean_var__proportional_series_give_zero():
    assert he.mean_var(5 * OBS_L, OBS_L) == approx(0.0)


def test_mean_var__two_constant_series_give_zero():
    assert he.mean_var([2.0, 2.0, 2.0], [7.0, 7.0, 7.0]) == approx(0.0)


def test_mean_var__positive_when_observed_logs_vary_more():
    assert he.mean_var(np.sqrt(OBS_L), OBS_L) > 0


def test_mean_var__swapping_arrays_flips_sign():
    assert he.mean_var(OBS_L, SIM_L) == approx(-he.mean_var(SIM_L, OBS_L))


def test_mean_var__squared_simulation_identity():
    # var(ln O^2) = 4 var(ln O); a constant series has zero variance.
    var_log_obs = he.mean_var(np.ones_like(OBS_L), OBS_L)
    assert he.mean_var(OBS_L ** 2, OBS_L) == approx(-3 * var_log_obs)


def test_mean_var__each_series_may_be_reordered_alone():
    assert he.mean_var(SIM_L[PERM], OBS_L) == approx(he.mean_var(SIM_L, OBS_L))


def test_mean_var__order_of_pairs_is_irrelevant():
    assert he.mean_var(SIM_L[PERM], OBS_L[PERM]) == approx(he.mean_var(SIM_L, OBS_L))


def test_mean_var__accepts_integer_lists():
    got = he.mean_var([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.mean_var(SIM, OBS))


def test_mean_var__drops_nan_pairs_by_default():
    got = he.mean_var(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    assert got == approx(he.mean_var(np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])))


def test_mean_var__drops_inf_pairs_by_default():
    got = he.mean_var(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    assert got == approx(he.mean_var(np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])))


def test_mean_var__remove_neg_drops_pairs():
    got = he.mean_var(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    assert got == approx(he.mean_var(np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])))


def test_mean_var__remove_zero_drops_pairs():
    got = he.mean_var(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    assert got == approx(he.mean_var(np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])))


def test_mean_var__replace_nan_substitutes_value():
    got = he.mean_var(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    assert got == approx(he.mean_var(np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])))


def test_mean_var__replace_inf_substitutes_value():
    got = he.mean_var(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    assert got == approx(he.mean_var(np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])))


# ----------------------------------------------------------------------
# rmse
# ----------------------------------------------------------------------

def test_rmse__hand_computed_value():
    assert he.rmse(SIM, OBS) == approx(np.sqrt(11 / 3))


def test_rmse__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.rmse(s, o) == approx(_rms(s - o))


def test_rmse__perfect_simulation():
    assert he.rmse(OBS_L.copy(), OBS_L) == approx(0.0)


def test_rmse__symmetric_in_arguments():
    assert he.rmse(OBS_L, SIM_L) == approx(he.rmse(SIM_L, OBS_L))


def test_rmse__scales_with_data():
    assert he.rmse(4 * SIM_L, 4 * OBS_L) == approx(4 * he.rmse(SIM_L, OBS_L))


def test_rmse__constant_offset():
    assert he.rmse(OBS_L - 2.5, OBS_L) == approx(2.5)


def test_rmse__keeps_negatives_and_zeros_by_default():
    assert he.rmse([-1.0, 0.0, 2.0], [1.0, 0.0, -2.0]) == approx(np.sqrt(20 / 3))


def test_rmse__order_of_pairs_is_irrelevant():
    assert he.rmse(SIM_L[PERM], OBS_L[PERM]) == approx(he.rmse(SIM_L, OBS_L))


def test_rmse__accepts_integer_lists():
    got = he.rmse([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.rmse(SIM, OBS))


def test_rmse__drops_nan_pairs_by_default():
    got = he.rmse(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(s - o))


def test_rmse__drops_inf_pairs_by_default():
    got = he.rmse(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(s - o))


def test_rmse__remove_neg_drops_pairs():
    got = he.rmse(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(s - o))


def test_rmse__remove_zero_drops_pairs():
    got = he.rmse(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_rms(s - o))


def test_rmse__replace_nan_substitutes_value():
    got = he.rmse(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(_rms(s - o))


def test_rmse__replace_inf_substitutes_value():
    got = he.rmse(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(_rms(s - o))


# ----------------------------------------------------------------------
# nse
# ----------------------------------------------------------------------

def test_nse__hand_computed_value():
    assert he.nse(SIM, OBS) == approx(3 / 14)


def test_nse__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.nse(s, o) == approx(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))


def test_nse__perfect_simulation():
    assert he.nse(OBS_L.copy(), OBS_L) == approx(1.0)


def test_nse__mean_prediction_scores_zero():
    assert he.nse(np.full_like(OBS_L, OBS_L.mean()), OBS_L) == approx(0.0)


def test_nse__worse_than_mean_is_negative():
    assert he.nse([3.0, 2.0, 1.0], [1.0, 2.0, 3.0]) == approx(-3.0)


def test_nse__invariant_to_common_affine_transform():
    assert he.nse(3 * SIM_L + 11, 3 * OBS_L + 11) == approx(he.nse(SIM_L, OBS_L))


def test_nse__order_of_pairs_is_irrelevant():
    assert he.nse(SIM_L[PERM], OBS_L[PERM]) == approx(he.nse(SIM_L, OBS_L))


def test_nse__accepts_integer_lists():
    got = he.nse([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.nse(SIM, OBS))


def test_nse__drops_nan_pairs_by_default():
    got = he.nse(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))


def test_nse__drops_inf_pairs_by_default():
    got = he.nse(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))


def test_nse__remove_neg_drops_pairs():
    got = he.nse(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))


def test_nse__remove_zero_drops_pairs():
    got = he.nse(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))


def test_nse__replace_nan_substitutes_value():
    got = he.nse(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))


def test_nse__replace_inf_substitutes_value():
    got = he.nse(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))


# ----------------------------------------------------------------------
# mape
# ----------------------------------------------------------------------

def test_mape__hand_computed_value():
    assert he.mape(SIM, OBS) == approx(100 * (1 + 1 / 5 + 1 / 2) / 3)


def test_mape__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.mape(s, o) == approx(100 / len(o) * np.sum(np.abs((s - o) / o)))


def test_mape__perfect_simulation():
    assert he.mape(OBS_L.copy(), OBS_L) == approx(0.0)


def test_mape__ten_percent_overprediction():
    assert he.mape(1.1 * OBS_L, OBS_L) == approx(10.0)


def test_mape__invariant_to_common_rescaling():
    assert he.mape(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.mape(SIM_L, OBS_L))


def test_mape__negative_observations_use_absolute_value():
    assert he.mape(-1.5 * OBS_L, -OBS_L) == approx(50.0)


def test_mape__order_of_pairs_is_irrelevant():
    assert he.mape(SIM_L[PERM], OBS_L[PERM]) == approx(he.mape(SIM_L, OBS_L))


def test_mape__accepts_integer_lists():
    got = he.mape([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.mape(SIM, OBS))


def test_mape__drops_nan_pairs_by_default():
    got = he.mape(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(100 / len(o) * np.sum(np.abs((s - o) / o)))


def test_mape__drops_inf_pairs_by_default():
    got = he.mape(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(100 / len(o) * np.sum(np.abs((s - o) / o)))


def test_mape__remove_neg_drops_pairs():
    got = he.mape(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(100 / len(o) * np.sum(np.abs((s - o) / o)))


def test_mape__remove_zero_drops_pairs():
    got = he.mape(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(100 / len(o) * np.sum(np.abs((s - o) / o)))


def test_mape__replace_nan_substitutes_value():
    got = he.mape(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(100 / len(o) * np.sum(np.abs((s - o) / o)))


def test_mape__replace_inf_substitutes_value():
    got = he.mape(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(100 / len(o) * np.sum(np.abs((s - o) / o)))


# ----------------------------------------------------------------------
# pearson_r
# ----------------------------------------------------------------------

def test_pearson_r__hand_computed_value():
    assert he.pearson_r(SIM, OBS) == approx(16 / np.sqrt(26 * 14))


def test_pearson_r__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.pearson_r(s, o) == approx(_pearson(s, o))


def test_pearson_r__perfect_simulation():
    assert he.pearson_r(OBS_L.copy(), OBS_L) == approx(1.0)


def test_pearson_r__perfect_positive_is_one():
    assert he.pearson_r(2 * OBS_L + 3, OBS_L) == approx(1.0)


def test_pearson_r__perfect_negative_is_minus_one():
    assert he.pearson_r(20 - 2 * OBS_L, OBS_L) == approx(-1.0)


def test_pearson_r__uncorrelated_is_zero():
    assert he.pearson_r([1.0, -1.0, -1.0, 1.0], [-3.0, -1.0, 1.0, 3.0]) == approx(0.0)


def test_pearson_r__invariant_to_separate_positive_affine_transforms():
    assert he.pearson_r(3 * SIM_L + 7, 0.5 * OBS_L - 4) == approx(he.pearson_r(SIM_L, OBS_L))


def test_pearson_r__negating_simulation_flips_sign():
    assert he.pearson_r(-SIM_L, OBS_L) == approx(-he.pearson_r(SIM_L, OBS_L))


def test_pearson_r__symmetric_in_arguments():
    assert he.pearson_r(OBS_L, SIM_L) == approx(he.pearson_r(SIM_L, OBS_L))


def test_pearson_r__within_documented_range():
    assert -1 <= he.pearson_r(SIM_L, OBS_L) <= 1


def test_pearson_r__order_of_pairs_is_irrelevant():
    assert he.pearson_r(SIM_L[PERM], OBS_L[PERM]) == approx(he.pearson_r(SIM_L, OBS_L))


def test_pearson_r__accepts_integer_lists():
    got = he.pearson_r([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.pearson_r(SIM, OBS))


def test_pearson_r__drops_nan_pairs_by_default():
    got = he.pearson_r(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_pearson(s, o))


def test_pearson_r__drops_inf_pairs_by_default():
    got = he.pearson_r(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_pearson(s, o))


def test_pearson_r__remove_neg_drops_pairs():
    got = he.pearson_r(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_pearson(s, o))


def test_pearson_r__remove_zero_drops_pairs():
    got = he.pearson_r(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(_pearson(s, o))


def test_pearson_r__replace_nan_substitutes_value():
    got = he.pearson_r(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(_pearson(s, o))


def test_pearson_r__replace_inf_substitutes_value():
    got = he.pearson_r(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(_pearson(s, o))


# ----------------------------------------------------------------------
# h1_mhe
# ----------------------------------------------------------------------

def test_h1_mhe__hand_computed_value():
    assert he.h1_mhe(SIM, OBS) == approx((1 - 1 / 5 + 1 / 2) / 3)


def test_h1_mhe__matches_documented_formula():
    s, o = SIM_L, OBS_L
    assert he.h1_mhe(s, o) == approx(np.mean(_h1(s, o)))


def test_h1_mhe__perfect_simulation():
    assert he.h1_mhe(OBS_L.copy(), OBS_L) == approx(0.0)


def test_h1_mhe__invariant_to_common_rescaling():
    assert he.h1_mhe(7.5 * SIM_L, 7.5 * OBS_L) == approx(he.h1_mhe(SIM_L, OBS_L))


def test_h1_mhe__constant_overprediction():
    assert he.h1_mhe(3 * OBS_L, OBS_L) == approx(2.0)


def test_h1_mhe__constant_underprediction():
    assert he.h1_mhe(OBS_L / 3, OBS_L) == approx(-2 / 3)


def test_h1_mhe__order_of_pairs_is_irrelevant():
    assert he.h1_mhe(SIM_L[PERM], OBS_L[PERM]) == approx(he.h1_mhe(SIM_L, OBS_L))


def test_h1_mhe__accepts_integer_lists():
    got = he.h1_mhe([2, 4, 9], [1, 5, 6])
    assert isinstance(got, np.floating)
    assert got == approx(he.h1_mhe(SIM, OBS))


def test_h1_mhe__drops_nan_pairs_by_default():
    got = he.h1_mhe(np.array([2.0, np.nan, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.nan, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h1(s, o)))


def test_h1_mhe__drops_inf_pairs_by_default():
    got = he.h1_mhe(np.array([2.0, np.inf, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, np.inf, 4.0, 10.0]))
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h1(s, o)))


def test_h1_mhe__remove_neg_drops_pairs():
    got = he.h1_mhe(np.array([2.0, -2.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, -2.0, 4.0, 10.0]), remove_neg=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h1(s, o)))


def test_h1_mhe__remove_zero_drops_pairs():
    got = he.h1_mhe(np.array([2.0, 0.0, 4.0, 9.0, 3.0, 5.0, 8.0]), np.array([1.0, 3.0, 5.0, 6.0, 0.0, 4.0, 10.0]), remove_zero=True)
    s, o = np.array([2.0, 4.0, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 4.0, 10.0])
    assert got == approx(np.mean(_h1(s, o)))


def test_h1_mhe__replace_nan_substitutes_value():
    got = he.h1_mhe(np.array([2.0, np.nan, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.nan, 10.0]), replace_nan=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(_h1(s, o)))


def test_h1_mhe__replace_inf_substitutes_value():
    got = he.h1_mhe(np.array([2.0, np.inf, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, np.inf, 10.0]), replace_inf=3.5)
    s, o = np.array([2.0, 3.5, 9.0, 5.0, 8.0]), np.array([1.0, 5.0, 6.0, 3.5, 10.0])
    assert got == approx(np.mean(_h1(s, o)))
