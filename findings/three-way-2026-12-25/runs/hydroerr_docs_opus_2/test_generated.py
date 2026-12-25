"""Unit tests for HydroErr.HydroErr, written from the documentation only.

Expected values are worked out by hand from the documented formulas, or follow
from an identity of those formulas. Nothing here was copied from program output.

Most value tests share one small data set whose terms are exact:

    S = [2, 8, 1]        O = [1, 2, 4]
    S - O    = [1, 6, -3]
    S / O    = [2, 4, 1/4]
    ln(S/O)  = [L, 2L, -2L]   with L = ln 2

Tests of the missing-data options and of list input compare a function with its
own result on the clean data. They therefore check the option alone, and a wrong
formula shows up only in the value tests.

Three points are not settled by the documentation, so no test pins them alone:

* mapd: "100%" may mean the number 100 or the number 1 (no range is given).
* mean_var: "var" may be the population (n) or the sample (n - 1) variance.
* What happens when a formula is undefined (log of zero or a negative number,
  division by zero, constant series, no pairs left, unequal lengths).
"""

import math

import numpy as np
import pytest

import HydroErr.HydroErr as he

# The documentation is silent on warnings, so they must not decide a test.
pytestmark = pytest.mark.filterwarnings("ignore")

L = math.log(2.0)
SIM = (2.0, 8.0, 1.0)
OBS = (1.0, 2.0, 4.0)

# Five positive points with Pearson r = 8 / 10:
# X - 3 = [-2, -1, 0, 1, 2], Y - 3 = [-1, -2, 1, 0, 2].
X = (1.0, 2.0, 3.0, 4.0, 5.0)
Y = (2.0, 1.0, 4.0, 3.0, 5.0)


def approx(value):
    return pytest.approx(value, rel=1e-9, abs=1e-12)


def base():
    """Fresh copies of the shared data set."""
    return np.array(SIM), np.array(OBS)


def with_bad_pairs(bad):
    """The shared data set plus two pairs spoiled by `bad`.

    Position 1 is bad in the simulated array only, position 4 in the observed
    array only. Dropping both pairs gives back the shared data set.
    """
    return (
        np.array([2.0, bad, 8.0, 1.0, 5.0]),
        np.array([1.0, 3.0, 2.0, 4.0, bad]),
    )


def with_hole_in_sim(bad):
    """The shared data set with the simulated 8 replaced by `bad`."""
    return np.array([2.0, bad, 1.0]), np.array(OBS)


def with_hole_in_obs(bad):
    """The shared data set with the observed 4 replaced by `bad`."""
    return np.array(SIM), np.array([1.0, 2.0, bad])


# --------------------------------------------------------------------------
# mle = mean(ln(S / O));  shared data: (1 + 2 - 2) L / 3 = L / 3
# --------------------------------------------------------------------------


def test_mle__hand_computed_value():
    assert he.mle(*base()) == approx(L / 3)


def test_mle__single_pair_is_log_of_ratio():
    assert he.mle(np.array([math.e]), np.array([1.0])) == approx(1.0)


def test_mle__zero_for_identical_series():
    assert he.mle(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_mle__constant_factor_gives_log_of_factor():
    obs = np.array([0.5, 3.0, 20.0, 700.0])
    assert he.mle(3.0 * obs, obs) == approx(math.log(3.0))


def test_mle__opposite_ratios_cancel():
    assert he.mle(np.array([10.0, 1.0]), np.array([1.0, 10.0])) == approx(0.0)


def test_mle__swapping_series_flips_sign():
    sim, obs = base()
    assert he.mle(obs, sim) == approx(-L / 3)


def test_mle__unchanged_by_common_scaling():
    sim, obs = base()
    assert he.mle(1000.0 * sim, 1000.0 * obs) == approx(L / 3)


def test_mle__exponential_is_geometric_mean_ratio():
    # The product of the ratios is 2 * 4 / 4 = 2.
    assert math.exp(he.mle(*base())) == approx(2.0 ** (1 / 3))


def test_mle__accepts_lists_of_integers():
    expected = he.mle(*base())
    assert he.mle([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_mle__nan_pairs_removed_by_default():
    expected = he.mle(*base())
    assert he.mle(*with_bad_pairs(np.nan)) == approx(expected)


def test_mle__inf_pairs_removed_by_default():
    expected = he.mle(*base())
    assert he.mle(*with_bad_pairs(np.inf)) == approx(expected)


def test_mle__replace_nan_fills_either_array():
    expected = he.mle(*base())
    assert he.mle(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.mle(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)


def test_mle__replace_inf_fills_either_array():
    expected = he.mle(*base())
    assert he.mle(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.mle(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_mle__remove_neg_drops_pairs():
    expected = he.mle(*base())
    assert he.mle(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)


def test_mle__remove_zero_drops_pairs():
    expected = he.mle(*base())
    assert he.mle(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


# --------------------------------------------------------------------------
# male = mean(|ln(S / O)|);  shared data: (1 + 2 + 2) L / 3 = 5 L / 3
# --------------------------------------------------------------------------


def test_male__hand_computed_value():
    assert he.male(*base()) == approx(5 * L / 3)


def test_male__zero_for_identical_series():
    assert he.male(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_male__opposite_ratios_do_not_cancel():
    result = he.male(np.array([10.0, 1.0]), np.array([1.0, 10.0]))
    assert result == approx(math.log(10.0))


def test_male__symmetric_in_its_arguments():
    sim, obs = base()
    assert he.male(obs, sim) == approx(5 * L / 3)


def test_male__underestimate_by_constant_factor_is_positive():
    obs = np.array([0.5, 3.0, 20.0, 700.0])
    assert he.male(obs / 3.0, obs) == approx(math.log(3.0))


def test_male__unchanged_by_common_scaling():
    sim, obs = base()
    assert he.male(0.01 * sim, 0.01 * obs) == approx(5 * L / 3)


def test_male__accepts_lists_of_integers():
    expected = he.male(*base())
    assert he.male([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_male__nan_pairs_removed_by_default():
    expected = he.male(*base())
    assert he.male(*with_bad_pairs(np.nan)) == approx(expected)


def test_male__inf_pairs_removed_by_default():
    expected = he.male(*base())
    assert he.male(*with_bad_pairs(np.inf)) == approx(expected)


def test_male__replace_nan_fills_either_array():
    expected = he.male(*base())
    assert he.male(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.male(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)


def test_male__replace_inf_fills_either_array():
    expected = he.male(*base())
    assert he.male(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.male(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_male__remove_neg_drops_pairs():
    expected = he.male(*base())
    assert he.male(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)


def test_male__remove_zero_drops_pairs():
    expected = he.male(*base())
    assert he.male(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


# --------------------------------------------------------------------------
# msle = mean(ln(S / O)^2);  shared data: (1 + 4 + 4) L^2 / 3 = 3 L^2
# --------------------------------------------------------------------------


def test_msle__hand_computed_value():
    assert he.msle(*base()) == approx(3 * L**2)


def test_msle__zero_for_identical_series():
    assert he.msle(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_msle__constant_factor_gives_squared_log_of_factor():
    obs = np.array([0.5, 3.0, 20.0, 700.0])
    assert he.msle(3.0 * obs, obs) == approx(math.log(3.0) ** 2)


def test_msle__symmetric_in_its_arguments():
    sim, obs = base()
    assert he.msle(obs, sim) == approx(3 * L**2)


def test_msle__unchanged_by_common_scaling():
    sim, obs = base()
    assert he.msle(1000.0 * sim, 1000.0 * obs) == approx(3 * L**2)


def test_msle__squaring_every_ratio_quadruples_result():
    # ln(r^2) = 2 ln(r), so the squared term grows by a factor of 4.
    ratio = np.array([2.0, 4.0, 0.25])
    assert he.msle(ratio**2, np.ones(3)) == approx(12 * L**2)


def test_msle__accepts_lists_of_integers():
    expected = he.msle(*base())
    assert he.msle([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_msle__nan_pairs_removed_by_default():
    expected = he.msle(*base())
    assert he.msle(*with_bad_pairs(np.nan)) == approx(expected)


def test_msle__inf_pairs_removed_by_default():
    expected = he.msle(*base())
    assert he.msle(*with_bad_pairs(np.inf)) == approx(expected)


def test_msle__replace_nan_fills_either_array():
    expected = he.msle(*base())
    assert he.msle(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.msle(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)


def test_msle__replace_inf_fills_either_array():
    expected = he.msle(*base())
    assert he.msle(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.msle(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_msle__remove_neg_drops_pairs():
    expected = he.msle(*base())
    assert he.msle(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)


def test_msle__remove_zero_drops_pairs():
    expected = he.msle(*base())
    assert he.msle(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


# --------------------------------------------------------------------------
# acc = (1/n) sum((S - mean S)(O - mean O)) / (sigma_o sigma_s)
#
# The formula does not say which standard deviation sigma is. The documented
# range does: "1 indicates perfect correlation", "-1 indicates perfect negative
# correlation". With the leading 1/n that needs the population sigma. Only the
# two "perfect" tests rely on this; the others hold for either sigma.
# --------------------------------------------------------------------------


def test_acc__perfect_positive_correlation_is_one():
    x = np.array(X)
    assert he.acc(2.0 * x + 7.0, x) == approx(1.0)


def test_acc__perfect_negative_correlation_is_minus_one():
    x = np.array(X)
    assert he.acc(20.0 - 3.0 * x, x) == approx(-1.0)


def test_acc__value_relative_to_perfect_correlation():
    x, y = np.array(X), np.array(Y)
    assert he.acc(x, y) / he.acc(x, x) == approx(0.8)


def test_acc__zero_for_uncorrelated_anomalies():
    # Anomalies [-2, -1, 0, 1, 2] and [2, -1, -2, -1, 2] are orthogonal.
    result = he.acc(np.array(X), np.array([5.0, 2.0, 1.0, 2.0, 5.0]))
    assert result == approx(0.0)


def test_acc__symmetric_in_its_arguments():
    sim, obs = base()
    assert he.acc(sim, obs) == approx(he.acc(obs, sim))


def test_acc__unchanged_by_shift_and_positive_scaling():
    x, y = np.array(X), np.array(Y)
    assert he.acc(4.0 * x + 100.0, 0.5 * y + 3.0) == approx(he.acc(x, y))


def test_acc__negating_one_series_flips_sign():
    x, y = np.array(X), np.array(Y)
    assert he.acc(-x, y) == approx(-he.acc(x, y))


def test_acc__accepts_lists_of_integers():
    x, y = np.array(X), np.array(Y)
    assert he.acc([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == approx(he.acc(x, y))


def test_acc__nan_and_inf_pairs_removed_by_default():
    expected = he.acc(*base())
    assert he.acc(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.acc(*with_bad_pairs(np.inf)) == approx(expected)


def test_acc__replace_nan_and_replace_inf_fill_values():
    expected = he.acc(*base())
    assert he.acc(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.acc(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.acc(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.acc(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_acc__remove_neg_and_remove_zero_drop_pairs():
    expected = he.acc(*base())
    assert he.acc(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.acc(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


# --------------------------------------------------------------------------
# mapd = 100% * sum|S - O| / sum|O|;  shared data: 10/7 of 100%
#
# S = 2 O has a deviation of exactly 100%, so dividing by that case gives a
# number that does not depend on how "100%" is expressed.
# --------------------------------------------------------------------------


def mapd_in_units_of_100_percent(sim, obs):
    return he.mapd(sim, obs) / he.mapd(np.array([2.0]), np.array([1.0]))


def test_mapd__doubled_series_is_100_percent_as_one_or_hundred():
    obs = np.array(OBS)
    result = he.mapd(2.0 * obs, obs)
    assert result == approx(1.0) or result == approx(100.0)


def test_mapd__hand_computed_value_relative_to_100_percent():
    assert mapd_in_units_of_100_percent(*base()) == approx(10 / 7)


def test_mapd__zero_for_identical_series():
    assert he.mapd(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_mapd__all_zero_simulation_is_100_percent():
    result = mapd_in_units_of_100_percent(np.zeros(3), np.array(OBS))
    assert result == approx(1.0)


def test_mapd__ratio_of_sums_not_mean_of_ratios():
    # Deviations 1 and 0 over observed total 10: 1/10, not (1/1 + 0/9) / 2.
    result = mapd_in_units_of_100_percent(np.array([2.0, 9.0]), np.array([1.0, 9.0]))
    assert result == approx(0.1)


def test_mapd__denominator_uses_absolute_observations():
    # |-3 + 4| + |5 - 4| = 2 over |-4| + |4| = 8.
    result = mapd_in_units_of_100_percent(np.array([-3.0, 5.0]), np.array([-4.0, 4.0]))
    assert result == approx(0.25)


def test_mapd__unchanged_by_common_scaling():
    sim, obs = base()
    assert he.mapd(50.0 * sim, 50.0 * obs) == approx(he.mapd(sim, obs))


def test_mapd__accepts_lists_of_integers():
    expected = he.mapd(*base())
    assert he.mapd([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_mapd__nan_and_inf_pairs_removed_by_default():
    expected = he.mapd(*base())
    for bad in (np.nan, np.inf):
        result = he.mapd(*with_bad_pairs(bad))
        assert result == approx(expected)


def test_mapd__replace_nan_and_replace_inf_fill_values():
    expected = he.mapd(*base())
    assert he.mapd(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.mapd(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.mapd(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.mapd(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_mapd__remove_neg_and_remove_zero_drop_pairs():
    expected = he.mapd(*base())
    assert he.mapd(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.mapd(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


# --------------------------------------------------------------------------
# H7_i = (S_i - O_i) / min(O_i, S_i);  shared data: H7 = [1, 3, -3]
# The minimum is taken pair by pair, as its subscripts say.
# --------------------------------------------------------------------------


def test_h7_mhe__hand_computed_value():
    assert he.h7_mhe(*base()) == approx(1 / 3)


def test_h7_mhe__overestimate_divides_by_observed():
    assert he.h7_mhe(np.array([5.0]), np.array([4.0])) == approx(0.25)


def test_h7_mhe__underestimate_divides_by_simulated():
    assert he.h7_mhe(np.array([4.0]), np.array([5.0])) == approx(-0.25)


def test_h7_mhe__minimum_is_taken_per_pair():
    # 1/1 and 1/10; a single minimum for the whole series would differ.
    result = he.h7_mhe(np.array([2.0, 11.0]), np.array([1.0, 10.0]))
    assert result == approx(0.55)


def test_h7_mhe__opposite_ratios_cancel():
    result = he.h7_mhe(np.array([10.0, 1.0]), np.array([1.0, 10.0]))
    assert result == approx(0.0)


def test_h7_mhe__swapping_series_flips_sign():
    sim, obs = base()
    assert he.h7_mhe(obs, sim) == approx(-1 / 3)


def test_h7_mhe__zero_for_identical_series():
    assert he.h7_mhe(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_h7_mhe__unchanged_by_common_scaling():
    sim, obs = base()
    assert he.h7_mhe(1000.0 * sim, 1000.0 * obs) == approx(1 / 3)


def test_h7_mhe__accepts_lists_of_integers():
    expected = he.h7_mhe(*base())
    assert he.h7_mhe([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_h7_mhe__nan_and_inf_pairs_removed_by_default():
    expected = he.h7_mhe(*base())
    assert he.h7_mhe(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.h7_mhe(*with_bad_pairs(np.inf)) == approx(expected)


def test_h7_mhe__replace_nan_and_replace_inf_fill_values():
    expected = he.h7_mhe(*base())
    assert he.h7_mhe(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.h7_mhe(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.h7_mhe(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.h7_mhe(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_h7_mhe__remove_neg_and_remove_zero_drop_pairs():
    expected = he.h7_mhe(*base())
    assert he.h7_mhe(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.h7_mhe(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


def test_h7_mahe__hand_computed_value():
    assert he.h7_mahe(*base()) == approx(7 / 3)


def test_h7_mahe__opposite_ratios_do_not_cancel():
    result = he.h7_mahe(np.array([10.0, 1.0]), np.array([1.0, 10.0]))
    assert result == approx(9.0)


def test_h7_mahe__underestimate_is_positive():
    assert he.h7_mahe(np.array([4.0]), np.array([5.0])) == approx(0.25)


def test_h7_mahe__minimum_is_taken_per_pair():
    result = he.h7_mahe(np.array([2.0, 10.0]), np.array([1.0, 11.0]))
    assert result == approx(0.55)


def test_h7_mahe__symmetric_in_its_arguments():
    sim, obs = base()
    assert he.h7_mahe(obs, sim) == approx(7 / 3)


def test_h7_mahe__zero_for_identical_series():
    assert he.h7_mahe(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_h7_mahe__accepts_lists_of_integers():
    expected = he.h7_mahe(*base())
    assert he.h7_mahe([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_h7_mahe__nan_and_inf_pairs_removed_by_default():
    expected = he.h7_mahe(*base())
    assert he.h7_mahe(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.h7_mahe(*with_bad_pairs(np.inf)) == approx(expected)


def test_h7_mahe__replace_nan_and_replace_inf_fill_values():
    expected = he.h7_mahe(*base())
    assert he.h7_mahe(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.h7_mahe(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.h7_mahe(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.h7_mahe(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_h7_mahe__remove_neg_and_remove_zero_drop_pairs():
    expected = he.h7_mahe(*base())
    assert he.h7_mahe(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.h7_mahe(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


H7_RMS = math.sqrt(19 / 3)  # (1 + 9 + 9) / 3


def test_h7_rmshe__hand_computed_value():
    assert he.h7_rmshe(*base()) == approx(H7_RMS)


def test_h7_rmshe__single_pair_is_absolute_h():
    assert he.h7_rmshe(np.array([4.0]), np.array([5.0])) == approx(0.25)


def test_h7_rmshe__minimum_is_taken_per_pair():
    # H = [3, 4] gives sqrt(25 / 2).
    result = he.h7_rmshe(np.array([4.0, 50.0]), np.array([1.0, 10.0]))
    assert result == approx(math.sqrt(12.5))


def test_h7_rmshe__symmetric_in_its_arguments():
    sim, obs = base()
    assert he.h7_rmshe(obs, sim) == approx(H7_RMS)


def test_h7_rmshe__zero_for_identical_series():
    assert he.h7_rmshe(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_h7_rmshe__unchanged_by_common_scaling():
    sim, obs = base()
    assert he.h7_rmshe(0.01 * sim, 0.01 * obs) == approx(H7_RMS)


def test_h7_rmshe__accepts_lists_of_integers():
    expected = he.h7_rmshe(*base())
    assert he.h7_rmshe([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_h7_rmshe__nan_and_inf_pairs_removed_by_default():
    expected = he.h7_rmshe(*base())
    assert he.h7_rmshe(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.h7_rmshe(*with_bad_pairs(np.inf)) == approx(expected)


def test_h7_rmshe__replace_nan_and_replace_inf_fill_values():
    expected = he.h7_rmshe(*base())
    assert he.h7_rmshe(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.h7_rmshe(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.h7_rmshe(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.h7_rmshe(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_h7_rmshe__remove_neg_and_remove_zero_drop_pairs():
    expected = he.h7_rmshe(*base())
    assert he.h7_rmshe(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.h7_rmshe(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


# --------------------------------------------------------------------------
# H8_i = (S_i - O_i) / max(O_i, S_i);  shared data: H8 = [1/2, 3/4, -3/4]
# --------------------------------------------------------------------------


def test_h8_mhe__hand_computed_value():
    assert he.h8_mhe(*base()) == approx(1 / 6)


def test_h8_mhe__overestimate_divides_by_simulated():
    assert he.h8_mhe(np.array([5.0]), np.array([4.0])) == approx(0.2)


def test_h8_mhe__underestimate_divides_by_observed():
    assert he.h8_mhe(np.array([4.0]), np.array([5.0])) == approx(-0.2)


def test_h8_mhe__maximum_is_taken_per_pair():
    # 1/2 and 1/10; a single maximum for the whole series would differ.
    result = he.h8_mhe(np.array([2.0, 10.0]), np.array([1.0, 9.0]))
    assert result == approx(0.3)


def test_h8_mhe__opposite_ratios_cancel():
    result = he.h8_mhe(np.array([10.0, 1.0]), np.array([1.0, 10.0]))
    assert result == approx(0.0)


def test_h8_mhe__swapping_series_flips_sign():
    sim, obs = base()
    assert he.h8_mhe(obs, sim) == approx(-1 / 6)


def test_h8_mhe__zero_for_identical_series():
    assert he.h8_mhe(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_h8_mhe__unchanged_by_common_scaling():
    sim, obs = base()
    assert he.h8_mhe(1000.0 * sim, 1000.0 * obs) == approx(1 / 6)


def test_h8_mhe__accepts_lists_of_integers():
    expected = he.h8_mhe(*base())
    assert he.h8_mhe([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_h8_mhe__nan_and_inf_pairs_removed_by_default():
    expected = he.h8_mhe(*base())
    assert he.h8_mhe(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.h8_mhe(*with_bad_pairs(np.inf)) == approx(expected)


def test_h8_mhe__replace_nan_and_replace_inf_fill_values():
    expected = he.h8_mhe(*base())
    assert he.h8_mhe(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.h8_mhe(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.h8_mhe(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.h8_mhe(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_h8_mhe__remove_neg_and_remove_zero_drop_pairs():
    expected = he.h8_mhe(*base())
    assert he.h8_mhe(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.h8_mhe(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


def test_h8_mahe__hand_computed_value():
    assert he.h8_mahe(*base()) == approx(2 / 3)


def test_h8_mahe__opposite_ratios_do_not_cancel():
    result = he.h8_mahe(np.array([10.0, 1.0]), np.array([1.0, 10.0]))
    assert result == approx(0.9)


def test_h8_mahe__underestimate_is_positive():
    assert he.h8_mahe(np.array([4.0]), np.array([5.0])) == approx(0.2)


def test_h8_mahe__maximum_is_taken_per_pair():
    result = he.h8_mahe(np.array([2.0, 9.0]), np.array([1.0, 10.0]))
    assert result == approx(0.3)


def test_h8_mahe__symmetric_in_its_arguments():
    sim, obs = base()
    assert he.h8_mahe(obs, sim) == approx(2 / 3)


def test_h8_mahe__below_one_for_positive_data():
    # |S - O| < max(S, O) whenever both are positive.
    result = he.h8_mahe(np.array([1000.0, 0.001]), np.array([0.001, 1000.0]))
    assert result == approx(1.0 - 1e-6)


def test_h8_mahe__zero_for_identical_series():
    assert he.h8_mahe(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_h8_mahe__accepts_lists_of_integers():
    expected = he.h8_mahe(*base())
    assert he.h8_mahe([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_h8_mahe__nan_and_inf_pairs_removed_by_default():
    expected = he.h8_mahe(*base())
    assert he.h8_mahe(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.h8_mahe(*with_bad_pairs(np.inf)) == approx(expected)


def test_h8_mahe__replace_nan_and_replace_inf_fill_values():
    expected = he.h8_mahe(*base())
    assert he.h8_mahe(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.h8_mahe(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.h8_mahe(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.h8_mahe(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_h8_mahe__remove_neg_and_remove_zero_drop_pairs():
    expected = he.h8_mahe(*base())
    assert he.h8_mahe(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.h8_mahe(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


H8_RMS = math.sqrt(11 / 24)  # (4/16 + 9/16 + 9/16) / 3


def test_h8_rmshe__hand_computed_value():
    assert he.h8_rmshe(*base()) == approx(H8_RMS)


def test_h8_rmshe__single_pair_is_absolute_h():
    assert he.h8_rmshe(np.array([4.0]), np.array([5.0])) == approx(0.2)


def test_h8_rmshe__maximum_is_taken_per_pair():
    # H = [3/5, 4/5] gives sqrt(1 / 2).
    result = he.h8_rmshe(np.array([5.0, 50.0]), np.array([2.0, 10.0]))
    assert result == approx(math.sqrt(0.5))


def test_h8_rmshe__symmetric_in_its_arguments():
    sim, obs = base()
    assert he.h8_rmshe(obs, sim) == approx(H8_RMS)


def test_h8_rmshe__zero_for_identical_series():
    assert he.h8_rmshe(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_h8_rmshe__unchanged_by_common_scaling():
    sim, obs = base()
    assert he.h8_rmshe(0.01 * sim, 0.01 * obs) == approx(H8_RMS)


def test_h8_rmshe__accepts_lists_of_integers():
    expected = he.h8_rmshe(*base())
    assert he.h8_rmshe([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_h8_rmshe__nan_and_inf_pairs_removed_by_default():
    expected = he.h8_rmshe(*base())
    assert he.h8_rmshe(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.h8_rmshe(*with_bad_pairs(np.inf)) == approx(expected)


def test_h8_rmshe__replace_nan_and_replace_inf_fill_values():
    expected = he.h8_rmshe(*base())
    assert he.h8_rmshe(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.h8_rmshe(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.h8_rmshe(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.h8_rmshe(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_h8_rmshe__remove_neg_and_remove_zero_drop_pairs():
    expected = he.h8_rmshe(*base())
    assert he.h8_rmshe(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.h8_rmshe(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


# --------------------------------------------------------------------------
# H10_i = ln(S_i / O_i);  shared data: H10 = [L, 2L, -2L]
# --------------------------------------------------------------------------


def test_h10_mhe__hand_computed_value():
    assert he.h10_mhe(*base()) == approx(L / 3)


def test_h10_mhe__single_pair_is_log_of_ratio():
    assert he.h10_mhe(np.array([1.0]), np.array([math.e])) == approx(-1.0)


def test_h10_mhe__opposite_ratios_cancel():
    result = he.h10_mhe(np.array([10.0, 1.0]), np.array([1.0, 10.0]))
    assert result == approx(0.0)


def test_h10_mhe__swapping_series_flips_sign():
    sim, obs = base()
    assert he.h10_mhe(obs, sim) == approx(-L / 3)


def test_h10_mhe__zero_for_identical_series():
    assert he.h10_mhe(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_h10_mhe__unchanged_by_common_scaling():
    sim, obs = base()
    assert he.h10_mhe(1000.0 * sim, 1000.0 * obs) == approx(L / 3)


def test_h10_mhe__equals_mean_log_error():
    # H10 is the error term of mle, so both formulas are the same.
    sim, obs = np.array(X), np.array(Y)
    assert he.h10_mhe(sim, obs) == approx(he.mle(sim, obs))


def test_h10_mhe__accepts_lists_of_integers():
    expected = he.h10_mhe(*base())
    assert he.h10_mhe([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_h10_mhe__nan_and_inf_pairs_removed_by_default():
    expected = he.h10_mhe(*base())
    assert he.h10_mhe(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.h10_mhe(*with_bad_pairs(np.inf)) == approx(expected)


def test_h10_mhe__replace_nan_and_replace_inf_fill_values():
    expected = he.h10_mhe(*base())
    assert he.h10_mhe(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.h10_mhe(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.h10_mhe(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.h10_mhe(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_h10_mhe__remove_neg_and_remove_zero_drop_pairs():
    expected = he.h10_mhe(*base())
    assert he.h10_mhe(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.h10_mhe(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


def test_h10_mahe__hand_computed_value():
    assert he.h10_mahe(*base()) == approx(5 * L / 3)


def test_h10_mahe__opposite_ratios_do_not_cancel():
    result = he.h10_mahe(np.array([10.0, 1.0]), np.array([1.0, 10.0]))
    assert result == approx(math.log(10.0))


def test_h10_mahe__symmetric_in_its_arguments():
    sim, obs = base()
    assert he.h10_mahe(obs, sim) == approx(5 * L / 3)


def test_h10_mahe__zero_for_identical_series():
    assert he.h10_mahe(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_h10_mahe__unchanged_by_common_scaling():
    sim, obs = base()
    assert he.h10_mahe(0.01 * sim, 0.01 * obs) == approx(5 * L / 3)


def test_h10_mahe__equals_mean_absolute_log_error():
    sim, obs = np.array(X), np.array(Y)
    assert he.h10_mahe(sim, obs) == approx(he.male(sim, obs))


def test_h10_mahe__accepts_lists_of_integers():
    expected = he.h10_mahe(*base())
    assert he.h10_mahe([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_h10_mahe__nan_and_inf_pairs_removed_by_default():
    expected = he.h10_mahe(*base())
    assert he.h10_mahe(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.h10_mahe(*with_bad_pairs(np.inf)) == approx(expected)


def test_h10_mahe__replace_nan_and_replace_inf_fill_values():
    expected = he.h10_mahe(*base())
    assert he.h10_mahe(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.h10_mahe(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.h10_mahe(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.h10_mahe(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_h10_mahe__remove_neg_and_remove_zero_drop_pairs():
    expected = he.h10_mahe(*base())
    assert he.h10_mahe(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.h10_mahe(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


H10_RMS = math.sqrt(3) * L  # sqrt((1 + 4 + 4) / 3) * L


def test_h10_rmshe__hand_computed_value():
    assert he.h10_rmshe(*base()) == approx(H10_RMS)


def test_h10_rmshe__constant_factor_gives_absolute_log_of_factor():
    obs = np.array([0.5, 3.0, 20.0, 700.0])
    assert he.h10_rmshe(obs / 3.0, obs) == approx(math.log(3.0))


def test_h10_rmshe__symmetric_in_its_arguments():
    sim, obs = base()
    assert he.h10_rmshe(obs, sim) == approx(H10_RMS)


def test_h10_rmshe__zero_for_identical_series():
    assert he.h10_rmshe(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_h10_rmshe__unchanged_by_common_scaling():
    sim, obs = base()
    assert he.h10_rmshe(1000.0 * sim, 1000.0 * obs) == approx(H10_RMS)


def test_h10_rmshe__square_equals_mean_squared_log_error():
    sim, obs = np.array(X), np.array(Y)
    assert he.h10_rmshe(sim, obs) ** 2 == approx(he.msle(sim, obs))


def test_h10_rmshe__accepts_lists_of_integers():
    expected = he.h10_rmshe(*base())
    assert he.h10_rmshe([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_h10_rmshe__nan_and_inf_pairs_removed_by_default():
    expected = he.h10_rmshe(*base())
    assert he.h10_rmshe(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.h10_rmshe(*with_bad_pairs(np.inf)) == approx(expected)


def test_h10_rmshe__replace_nan_and_replace_inf_fill_values():
    expected = he.h10_rmshe(*base())
    assert he.h10_rmshe(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.h10_rmshe(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.h10_rmshe(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.h10_rmshe(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_h10_rmshe__remove_neg_and_remove_zero_drop_pairs():
    expected = he.h10_rmshe(*base())
    assert he.h10_rmshe(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.h10_rmshe(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


# --------------------------------------------------------------------------
# mean_var = var(ln O) - var(ln S)
#
# Shared data: ln O = [0, L, 2L], squared deviations sum to 2 L^2;
#              ln S = [L, 3L, 0], squared deviations sum to 14/3 L^2.
# The difference is -8/3 L^2, divided by n = 3 or by n - 1 = 2.
# --------------------------------------------------------------------------


def test_mean_var__value_with_population_or_sample_variance():
    result = he.mean_var(*base())
    assert result == approx(-8 * L**2 / 9) or result == approx(-4 * L**2 / 3)


def test_mean_var__value_relative_to_constant_simulation():
    # With S constant the result is var(ln O): (-8/3) / 2 = -4/3.
    sim, obs = base()
    reference = he.mean_var(np.full(3, 5.0), obs)
    assert he.mean_var(sim, obs) / reference == approx(-4 / 3)


def test_mean_var__positive_when_only_observations_vary():
    assert he.mean_var(np.full(3, 5.0), np.array(OBS)) > 0


def test_mean_var__negative_when_only_simulation_varies():
    assert he.mean_var(np.array(SIM), np.full(3, 5.0)) < 0


def test_mean_var__zero_for_identical_series():
    assert he.mean_var(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_mean_var__zero_when_simulation_is_reordered_observations():
    # A variance does not depend on the order of its values.
    assert he.mean_var(np.array([4.0, 1.0, 2.0]), np.array(OBS)) == approx(0.0)


def test_mean_var__swapping_series_flips_sign():
    sim, obs = base()
    assert he.mean_var(obs, sim) == approx(-he.mean_var(sim, obs))


def test_mean_var__unchanged_when_one_series_is_scaled():
    # Scaling shifts the logs by a constant, which leaves the variance alone.
    sim, obs = base()
    assert he.mean_var(7.0 * sim, 0.3 * obs) == approx(he.mean_var(sim, obs))


def test_mean_var__powers_of_observations_follow_variance_rule():
    # var(ln O^k) = k^2 var(ln O): (1 - 4) / (1 - 9) = 3 / 8.
    obs = np.array(OBS)
    ratio = he.mean_var(obs**2, obs) / he.mean_var(obs**3, obs)
    assert ratio == approx(3 / 8)


def test_mean_var__accepts_lists_of_integers():
    assert he.mean_var([2, 8, 1], [1, 2, 4]) == approx(he.mean_var(*base()))


def test_mean_var__nan_and_inf_pairs_removed_by_default():
    expected = he.mean_var(*base())
    assert he.mean_var(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.mean_var(*with_bad_pairs(np.inf)) == approx(expected)


def test_mean_var__replace_nan_and_replace_inf_fill_values():
    expected = he.mean_var(*base())
    assert he.mean_var(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.mean_var(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.mean_var(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.mean_var(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_mean_var__remove_neg_and_remove_zero_drop_pairs():
    expected = he.mean_var(*base())
    assert he.mean_var(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.mean_var(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


# --------------------------------------------------------------------------
# rmse = sqrt(mean((S - O)^2));  shared data: sqrt((1 + 36 + 9) / 3)
# --------------------------------------------------------------------------

RMSE = math.sqrt(46 / 3)


def test_rmse__hand_computed_value():
    assert he.rmse(*base()) == approx(RMSE)


def test_rmse__errors_of_three_and_four():
    result = he.rmse(np.array([3.0, 0.0]), np.array([0.0, 4.0]))
    assert result == approx(math.sqrt(12.5))


def test_rmse__zero_for_identical_series():
    assert he.rmse(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_rmse__constant_offset_gives_size_of_offset():
    obs = np.array([-1.0, 0.0, 2.0, 10.0])
    assert he.rmse(obs - 2.5, obs) == approx(2.5)


def test_rmse__symmetric_in_its_arguments():
    sim, obs = base()
    assert he.rmse(obs, sim) == approx(RMSE)


def test_rmse__scales_with_the_data():
    sim, obs = base()
    assert he.rmse(-10.0 * sim, -10.0 * obs) == approx(10.0 * RMSE)


def test_rmse__unchanged_by_common_shift():
    sim, obs = base()
    assert he.rmse(sim + 100.0, obs + 100.0) == approx(RMSE)


def test_rmse__negative_and_zero_values_kept_by_default():
    # Errors 2, 0 and -5.
    result = he.rmse(np.array([1.0, 0.0, -3.0]), np.array([-1.0, 0.0, 2.0]))
    assert result == approx(math.sqrt(29 / 3))


def test_rmse__accepts_lists_of_integers():
    expected = he.rmse(*base())
    assert he.rmse([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_rmse__nan_pairs_removed_by_default():
    expected = he.rmse(*base())
    assert he.rmse(*with_bad_pairs(np.nan)) == approx(expected)


def test_rmse__inf_pairs_removed_by_default():
    expected = he.rmse(*base())
    assert he.rmse(*with_bad_pairs(np.inf)) == approx(expected)


def test_rmse__replace_nan_fills_either_array():
    expected = he.rmse(*base())
    assert he.rmse(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.rmse(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)


def test_rmse__replace_inf_fills_either_array():
    expected = he.rmse(*base())
    assert he.rmse(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.rmse(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_rmse__remove_neg_drops_negative_pairs_but_keeps_zeros():
    sim = np.array([0.0, -1.0, 2.0, 6.0])
    obs = np.array([1.0, 5.0, 2.0, -4.0])
    assert he.rmse(sim, obs, remove_neg=True) == approx(math.sqrt(1 / 2))


def test_rmse__remove_zero_drops_zero_pairs_but_keeps_negatives():
    sim = np.array([-1.0, 0.0, 2.0, 6.0])
    obs = np.array([1.0, 5.0, 2.0, 0.0])
    assert he.rmse(sim, obs, remove_zero=True) == approx(math.sqrt(2.0))


def test_rmse__remove_neg_and_remove_zero_combine():
    expected = he.rmse(*base())
    sim = np.array([2.0, 0.0, 8.0, -4.0, 1.0])
    obs = np.array([1.0, 9.0, 2.0, 9.0, 4.0])
    assert he.rmse(sim, obs, remove_neg=True, remove_zero=True) == approx(expected)


# --------------------------------------------------------------------------
# nse = 1 - sum((S - O)^2) / sum((O - mean O)^2)
# Shared data: 1 - 46 / (14/3) = -62/7
# --------------------------------------------------------------------------


def test_nse__hand_computed_value():
    assert he.nse(*base()) == approx(-62 / 7)


def test_nse__one_for_identical_series():
    assert he.nse(np.array(OBS), np.array(OBS)) == approx(1.0)


def test_nse__zero_when_predicting_the_observed_mean():
    assert he.nse(np.full(3, 7 / 3), np.array(OBS)) == approx(0.0)


def test_nse__not_symmetric_because_only_observed_spread_counts():
    # Swapped: 1 - 46 / (86/3) = -26/43.
    sim, obs = base()
    assert he.nse(obs, sim) == approx(-26 / 43)


def test_nse__constant_bias_lowers_score():
    # 1 - 5 * 1^2 / 10.
    x = np.array(X)
    assert he.nse(x + 1.0, x) == approx(0.5)


def test_nse__least_squares_fit_equals_squared_correlation():
    # The regression of Y on X is 0.6 + 0.8 X, and r = 0.8.
    fitted = 0.6 + 0.8 * np.array(X)
    assert he.nse(fitted, np.array(Y)) == approx(0.64)


def test_nse__unchanged_by_common_shift_and_scaling():
    sim, obs = base()
    assert he.nse(-3.0 * sim + 5.0, -3.0 * obs + 5.0) == approx(-62 / 7)


def test_nse__accepts_lists_of_integers():
    expected = he.nse(*base())
    assert he.nse([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_nse__nan_and_inf_pairs_removed_by_default():
    expected = he.nse(*base())
    # The observed mean must also be taken over the remaining pairs only.
    assert he.nse(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.nse(*with_bad_pairs(np.inf)) == approx(expected)


def test_nse__replace_nan_and_replace_inf_fill_values():
    expected = he.nse(*base())
    assert he.nse(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.nse(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.nse(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.nse(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_nse__remove_neg_and_remove_zero_drop_pairs():
    expected = he.nse(*base())
    assert he.nse(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.nse(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


# --------------------------------------------------------------------------
# mape = (100% / n) sum|(S - O) / O|
# Shared data: 100 (1 + 3 + 3/4) / 3 = 475/3 percent
#
# Percent scale: the documented range is stated in percent, and Hyndman and
# Koehler (2006), cited in the rmse docstring, define MAPE as the mean of
# |100 e_t / Y_t|.
# --------------------------------------------------------------------------


def test_mape__hand_computed_value():
    assert he.mape(*base()) == approx(475 / 3)


def test_mape__zero_for_identical_series():
    assert he.mape(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_mape__ten_percent_error_everywhere():
    obs = np.array([10.0, 20.0, 50.0, 1000.0])
    sim = np.array([11.0, 18.0, 55.0, 900.0])
    assert he.mape(sim, obs) == approx(10.0)


def test_mape__all_zero_simulation_is_100_percent():
    assert he.mape(np.zeros(3), np.array(OBS)) == approx(100.0)


def test_mape__error_is_relative_to_observed_not_simulated():
    assert he.mape(np.array([2.0]), np.array([1.0])) == approx(100.0)
    assert he.mape(np.array([1.0]), np.array([2.0])) == approx(50.0)


def test_mape__negative_observations_give_positive_error():
    # |(-3 + 4) / -4| = 1/4 and |(5 - 4) / 4| = 1/4.
    result = he.mape(np.array([-3.0, 5.0]), np.array([-4.0, 4.0]))
    assert result == approx(25.0)


def test_mape__unchanged_by_common_scaling():
    sim, obs = base()
    assert he.mape(50.0 * sim, 50.0 * obs) == approx(475 / 3)


def test_mape__accepts_lists_of_integers():
    expected = he.mape(*base())
    assert he.mape([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_mape__nan_and_inf_pairs_removed_by_default():
    expected = he.mape(*base())
    assert he.mape(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.mape(*with_bad_pairs(np.inf)) == approx(expected)


def test_mape__replace_nan_and_replace_inf_fill_values():
    expected = he.mape(*base())
    assert he.mape(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.mape(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.mape(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.mape(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_mape__remove_neg_and_remove_zero_drop_pairs():
    expected = he.mape(*base())
    assert he.mape(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.mape(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


# --------------------------------------------------------------------------
# pearson_r;  shared data: (-11/3) / sqrt((14/3) (86/3)) = -11 / sqrt(1204)
# --------------------------------------------------------------------------

PEARSON = -11 / math.sqrt(1204)


def test_pearson_r__hand_computed_negative_value():
    assert he.pearson_r(*base()) == approx(PEARSON)


def test_pearson_r__hand_computed_positive_value():
    assert he.pearson_r(np.array(X), np.array(Y)) == approx(0.8)


def test_pearson_r__one_for_increasing_line():
    x = np.array(X)
    assert he.pearson_r(2.0 * x + 7.0, x) == approx(1.0)


def test_pearson_r__minus_one_for_decreasing_line():
    x = np.array(X)
    assert he.pearson_r(20.0 - 3.0 * x, x) == approx(-1.0)


def test_pearson_r__zero_for_symmetric_parabola():
    # Deviations [-2, -1, 0, 1, 2] and [2, -1, -2, -1, 2] are orthogonal.
    result = he.pearson_r(np.array(X), np.array([5.0, 2.0, 1.0, 2.0, 5.0]))
    assert result == approx(0.0)


def test_pearson_r__symmetric_in_its_arguments():
    sim, obs = base()
    assert he.pearson_r(obs, sim) == approx(PEARSON)


def test_pearson_r__unchanged_by_shift_and_positive_scaling():
    x, y = np.array(X), np.array(Y)
    assert he.pearson_r(4.0 * x + 100.0, 0.5 * y - 30.0) == approx(0.8)


def test_pearson_r__negating_one_series_flips_sign():
    x, y = np.array(X), np.array(Y)
    assert he.pearson_r(x, -y) == approx(-0.8)


def test_pearson_r__accepts_lists_of_integers():
    expected = he.pearson_r(np.array(X), np.array(Y))
    assert he.pearson_r([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == approx(expected)


def test_pearson_r__nan_and_inf_pairs_removed_by_default():
    expected = he.pearson_r(*base())
    assert he.pearson_r(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.pearson_r(*with_bad_pairs(np.inf)) == approx(expected)


def test_pearson_r__replace_nan_and_replace_inf_fill_values():
    expected = he.pearson_r(*base())
    assert he.pearson_r(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.pearson_r(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.pearson_r(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.pearson_r(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_pearson_r__remove_neg_and_remove_zero_drop_pairs():
    expected = he.pearson_r(*base())
    assert he.pearson_r(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.pearson_r(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)


# --------------------------------------------------------------------------
# h1_mhe = mean((S - O) / O);  shared data: (1 + 3 - 3/4) / 3 = 13/12
# --------------------------------------------------------------------------


def test_h1_mhe__hand_computed_value():
    assert he.h1_mhe(*base()) == approx(13 / 12)


def test_h1_mhe__zero_for_identical_series():
    assert he.h1_mhe(np.array(OBS), np.array(OBS)) == approx(0.0)


def test_h1_mhe__error_is_relative_to_observed_not_simulated():
    assert he.h1_mhe(np.array([5.0]), np.array([4.0])) == approx(0.25)
    assert he.h1_mhe(np.array([4.0]), np.array([5.0])) == approx(-0.2)


def test_h1_mhe__errors_of_opposite_sign_cancel():
    result = he.h1_mhe(np.array([12.0, 40.0]), np.array([10.0, 50.0]))
    assert result == approx(0.0)


def test_h1_mhe__all_zero_simulation_is_minus_one():
    assert he.h1_mhe(np.zeros(3), np.array(OBS)) == approx(-1.0)


def test_h1_mhe__mean_ratio_minus_one():
    # Mean of S / O is (2 + 4 + 1/4) / 3 = 25/12.
    sim, obs = base()
    assert he.h1_mhe(sim, obs) + 1.0 == approx(np.mean(sim / obs))


def test_h1_mhe__unchanged_by_common_scaling():
    sim, obs = base()
    assert he.h1_mhe(1000.0 * sim, 1000.0 * obs) == approx(13 / 12)


def test_h1_mhe__accepts_lists_of_integers():
    expected = he.h1_mhe(*base())
    assert he.h1_mhe([2, 8, 1], [1, 2, 4]) == approx(expected)


def test_h1_mhe__nan_and_inf_pairs_removed_by_default():
    expected = he.h1_mhe(*base())
    assert he.h1_mhe(*with_bad_pairs(np.nan)) == approx(expected)
    assert he.h1_mhe(*with_bad_pairs(np.inf)) == approx(expected)


def test_h1_mhe__replace_nan_and_replace_inf_fill_values():
    expected = he.h1_mhe(*base())
    assert he.h1_mhe(*with_hole_in_sim(np.nan), replace_nan=8.0) == approx(expected)
    assert he.h1_mhe(*with_hole_in_obs(np.nan), replace_nan=4.0) == approx(expected)
    assert he.h1_mhe(*with_hole_in_sim(np.inf), replace_inf=8.0) == approx(expected)
    assert he.h1_mhe(*with_hole_in_obs(np.inf), replace_inf=4.0) == approx(expected)


def test_h1_mhe__remove_neg_and_remove_zero_drop_pairs():
    expected = he.h1_mhe(*base())
    assert he.h1_mhe(*with_bad_pairs(-5.0), remove_neg=True) == approx(expected)
    assert he.h1_mhe(*with_bad_pairs(0.0), remove_zero=True) == approx(expected)
