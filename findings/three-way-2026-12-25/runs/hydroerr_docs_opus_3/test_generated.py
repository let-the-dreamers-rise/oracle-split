"""Unit tests for HydroErr.HydroErr, written from the documentation alone (SPEC.md).

Every expected value is worked out by hand from the documented formula, or is a mathematical
identity that follows from it. The example outputs printed in the documentation are not used.

Conventions the documentation leaves open, and how they are handled here:

* acc: the formula does not say whether sigma is the population (n) or sample (n - 1) standard
  deviation. The documented range does: with the 1/n factor, "1 indicates perfect correlation" is
  only reachable with the population one. The tests that need this say so; the others hold for both.
* mean_var: "var" is not defined as population or sample variance, so no test assumes either one.
* mapd and mape: both formulas carry an explicit "100%" factor, read here as "result in percent".
  For mapd that reading is confined to one test; the other mapd tests do not depend on it.
* Undefined cases (0/0, division by zero, log of zero or of a negative number, constant series in
  a correlation, empty input, unequal lengths) are not documented and are not tested.
"""
import math

import numpy as np
import pytest

import HydroErr.HydroErr as he

NAN = float("nan")
INF = float("inf")


def approx(value):
    return pytest.approx(value, rel=1e-9, abs=1e-12)


# --- Shared data -------------------------------------------------------------------------------
# One pair too low, one too high, one exact. With S = (2, 12, 5) and O = (4, 4, 5):
#   S - O           = (-2, 8, 0)
#   (S - O)/O       = (-1/2, 2, 0)        H1
#   (S - O)/min     = (-1, 2, 0)          H7
#   (S - O)/max     = (-1/2, 2/3, 0)      H8
#   ln(S/O)         = (-ln 2, ln 3, 0)    H10
SIM = np.array([2.0, 12.0, 5.0])
OBS = np.array([4.0, 4.0, 5.0])

LN2 = math.log(2)
LN3 = math.log(3)

# A longer, strictly positive pair of series for identities that hold for any data.
SIM_LONG = np.array([3.1, 0.7, 8.4, 5.5, 12.9, 2.2, 6.0])
OBS_LONG = np.array([2.6, 1.9, 7.7, 5.5, 9.3, 4.1, 6.8])

# Each case below reduces to exactly SIM and OBS under the documented parameter behaviour.
dropped_by_default = pytest.mark.parametrize(
    "sim, obs",
    [
        pytest.param([2, NAN, 12, 7, 5], [4, 3, 4, NAN, 5], id="nan"),
        pytest.param([2, INF, 12, 7, 5], [4, 3, 4, INF, 5], id="inf"),
        pytest.param([2, NAN, 12, 7, 5], [4, 3, 4, INF, 5], id="nan-and-inf"),
    ],
)
replaced_on_request = pytest.mark.parametrize(
    "sim, obs, options",
    [
        pytest.param([NAN, 12, 5], [4, 4, 5], {"replace_nan": 2.0}, id="nan-in-sim"),
        pytest.param([2, 12, 5], [NAN, 4, 5], {"replace_nan": 4.0}, id="nan-in-obs"),
        pytest.param([2, 12, NAN], [4, 4, NAN], {"replace_nan": 5.0}, id="nan-in-both"),
        pytest.param([2, INF, 5], [4, 4, 5], {"replace_inf": 12.0}, id="inf-in-sim"),
        pytest.param([2, 12, 5], [4, INF, 5], {"replace_inf": 4.0}, id="inf-in-obs"),
        pytest.param(
            [NAN, INF, 5], [4, 4, 5], {"replace_nan": 2.0, "replace_inf": 12.0}, id="nan-and-inf"
        ),
    ],
)
removed_on_request = pytest.mark.parametrize(
    "sim, obs, options",
    [
        pytest.param(
            [2.0, -1.0, 12.0, 7.0, 5.0], [4.0, 3.0, 4.0, -2.0, 5.0], {"remove_neg": True}, id="negative"
        ),
        pytest.param(
            [2.0, 0.0, 12.0, 7.0, 5.0], [4.0, 3.0, 4.0, 0.0, 5.0], {"remove_zero": True}, id="zero"
        ),
        pytest.param(
            [2.0, -1.0, 12.0, 7.0, 5.0],
            [4.0, 3.0, 4.0, 0.0, 5.0],
            {"remove_neg": True, "remove_zero": True},
            id="both",
        ),
    ],
)


# --- mle ----------------------------------------------------------------------------------------

def test_mle__hand_computed_value():
    # (-ln 2 + ln 3 + 0) / 3
    assert he.mle(SIM, OBS) == approx(math.log(1.5) / 3)


def test_mle__perfect_simulation_gives_zero():
    assert he.mle(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(math.e, 1.0), (10.0, math.log(10)), (0.5, -LN2)])
def test_mle__constant_ratio_gives_its_natural_log(factor, expected):
    assert he.mle(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_mle__opposite_log_ratios_cancel():
    # ln(2) and ln(1/2)
    assert he.mle(np.array([2.0, 4.0]), np.array([1.0, 8.0])) == approx(0.0)


def test_mle__swapping_the_series_flips_the_sign():
    assert he.mle(OBS, SIM) == approx(-math.log(1.5) / 3)


def test_mle__is_the_log_of_the_ratio_of_geometric_means():
    # geometric means: (1*4*16)^(1/3) = 4 and (1*1*8)^(1/3) = 2
    assert he.mle(np.array([1.0, 4.0, 16.0]), np.array([1.0, 1.0, 8.0])) == approx(LN2)


def test_mle__accepts_plain_integer_lists():
    assert he.mle([2, 12, 5], [4, 4, 5]) == approx(math.log(1.5) / 3)


@dropped_by_default
def test_mle__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.mle(np.array(sim), np.array(obs)) == approx(math.log(1.5) / 3)


@replaced_on_request
def test_mle__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.mle(np.array(sim), np.array(obs), **options) == approx(math.log(1.5) / 3)


@removed_on_request
def test_mle__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.mle(np.array(sim), np.array(obs), **options) == approx(math.log(1.5) / 3)


# --- male ---------------------------------------------------------------------------------------

def test_male__hand_computed_value():
    # (ln 2 + ln 3 + 0) / 3
    assert he.male(SIM, OBS) == approx(math.log(6) / 3)


def test_male__perfect_simulation_gives_zero():
    assert he.male(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(math.e, 1.0), (10.0, math.log(10)), (0.5, LN2)])
def test_male__constant_ratio_gives_its_absolute_natural_log(factor, expected):
    assert he.male(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_male__opposite_log_ratios_do_not_cancel():
    # |ln 2| and |ln(1/2)|
    assert he.male(np.array([2.0, 4.0]), np.array([1.0, 8.0])) == approx(LN2)


def test_male__is_symmetric_in_the_two_series():
    assert he.male(OBS, SIM) == approx(math.log(6) / 3)


def test_male__accepts_plain_integer_lists():
    assert he.male([2, 12, 5], [4, 4, 5]) == approx(math.log(6) / 3)


@dropped_by_default
def test_male__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.male(np.array(sim), np.array(obs)) == approx(math.log(6) / 3)


@replaced_on_request
def test_male__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.male(np.array(sim), np.array(obs), **options) == approx(math.log(6) / 3)


@removed_on_request
def test_male__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.male(np.array(sim), np.array(obs), **options) == approx(math.log(6) / 3)


# --- msle ---------------------------------------------------------------------------------------

def test_msle__hand_computed_value():
    # ((-ln 2)^2 + (ln 3)^2 + 0) / 3
    assert he.msle(SIM, OBS) == approx((LN2**2 + LN3**2) / 3)


def test_msle__perfect_simulation_gives_zero():
    assert he.msle(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(math.e, 1.0), (math.e**2, 4.0), (0.5, LN2**2)])
def test_msle__constant_ratio_gives_its_squared_natural_log(factor, expected):
    assert he.msle(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_msle__is_symmetric_in_the_two_series():
    assert he.msle(OBS, SIM) == approx((LN2**2 + LN3**2) / 3)


def test_msle__log_ratios_are_squared_before_averaging():
    # log ratios 1 and 3: mean of squares 5, not the square of the mean (4)
    assert he.msle(np.array([math.e, math.e**3]), np.array([1.0, 1.0])) == approx(5.0)


def test_msle__accepts_plain_integer_lists():
    assert he.msle([2, 12, 5], [4, 4, 5]) == approx((LN2**2 + LN3**2) / 3)


@dropped_by_default
def test_msle__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.msle(np.array(sim), np.array(obs)) == approx((LN2**2 + LN3**2) / 3)


@replaced_on_request
def test_msle__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.msle(np.array(sim), np.array(obs), **options) == approx((LN2**2 + LN3**2) / 3)


@removed_on_request
def test_msle__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.msle(np.array(sim), np.array(obs), **options) == approx((LN2**2 + LN3**2) / 3)


# --- acc ----------------------------------------------------------------------------------------
# The cleaning tests compare with the call on clean data, so they do not depend on sigma.

@pytest.mark.parametrize("n", [2, 5, 50])
def test_acc__perfect_correlation_gives_one_for_any_length(n):
    # Documented range: 1 is perfect correlation (needs the population sigma, see the file header).
    obs = np.arange(1.0, n + 1)
    assert he.acc(obs, obs) == approx(1.0)


def test_acc__perfect_negative_correlation_gives_minus_one():
    # Documented range: -1 is perfect negative correlation (population sigma, as above).
    assert he.acc(np.array([5.0, 4.0, 3.0, 2.0, 1.0]), np.array([1.0, 2.0, 3.0, 4.0, 5.0])) == approx(-1.0)


def test_acc__hand_computed_value():
    # Deviations (-1,-2,1,0,2) and (-2,-1,0,1,2): cross sum 8, both sums of squares 10.
    # With population sigmas: (8/5) / sqrt(2 * 2) = 0.8.
    assert he.acc(np.array([2.0, 1.0, 4.0, 3.0, 5.0]), np.array([1.0, 2.0, 3.0, 4.0, 5.0])) == approx(0.8)


def test_acc__relative_to_perfect_correlation_is_the_correlation():
    # Same data as above. Dividing by the perfect-correlation value at the same n cancels the
    # sigma convention, which leaves 8 / sqrt(10 * 10).
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert he.acc(np.array([2.0, 1.0, 4.0, 3.0, 5.0]), obs) / he.acc(obs, obs) == approx(0.8)


def test_acc__uncorrelated_series_give_zero():
    # Deviations (1,-2,1) and (-1,0,1): cross sum 0.
    assert he.acc(np.array([4.0, 1.0, 4.0]), np.array([1.0, 2.0, 3.0])) == approx(0.0)


def test_acc__unchanged_by_shift_and_positive_scale():
    assert he.acc(3.0 * SIM_LONG + 7.0, 0.5 * OBS_LONG - 2.0) == approx(he.acc(SIM_LONG, OBS_LONG))


def test_acc__negating_one_series_flips_the_sign():
    assert he.acc(-SIM_LONG, OBS_LONG) == approx(-he.acc(SIM_LONG, OBS_LONG))


def test_acc__is_symmetric_in_the_two_series():
    assert he.acc(OBS_LONG, SIM_LONG) == approx(he.acc(SIM_LONG, OBS_LONG))


def test_acc__accepts_plain_integer_lists():
    assert he.acc([2, 12, 5], [4, 4, 5]) == approx(he.acc(SIM, OBS))


@dropped_by_default
def test_acc__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.acc(np.array(sim), np.array(obs)) == approx(he.acc(SIM, OBS))


@replaced_on_request
def test_acc__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.acc(np.array(sim), np.array(obs), **options) == approx(he.acc(SIM, OBS))


@removed_on_request
def test_acc__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.acc(np.array(sim), np.array(obs), **options) == approx(he.acc(SIM, OBS))


# --- mapd ---------------------------------------------------------------------------------------
# The cleaning tests compare with the call on clean data, so they do not depend on the scale.

def test_mapd__result_is_in_percent():
    # 100% * (2 + 8 + 0) / (4 + 4 + 5). The only mapd test that relies on the percent scale.
    assert he.mapd(SIM, OBS) == approx(1000 / 13)


def test_mapd__equals_mape_when_all_observations_are_equal():
    # With O_i = c both documented formulas reduce to 100% * sum|S_i - c| / (n c), so the two
    # functions must agree whatever scale "100%" stands for.
    sim = np.array([3.0, 4.0, 6.0, 9.0])
    obs = np.full(4, 5.0)
    assert he.mapd(sim, obs) == approx(he.mape(sim, obs))


def test_mapd__is_a_ratio_of_sums():
    # (10/13) against (1 + 0)/(1 + 4) = 1/5: the quotient 50/13 does not depend on the scale.
    other = he.mapd(np.array([2.0, 4.0]), np.array([1.0, 4.0]))
    assert he.mapd(SIM, OBS) / other == approx(50 / 13)


def test_mapd__perfect_simulation_gives_zero():
    assert he.mapd(OBS_LONG, OBS_LONG) == approx(0.0)


def test_mapd__doubling_every_error_doubles_the_result():
    doubled = OBS_LONG + 2.0 * (SIM_LONG - OBS_LONG)
    assert he.mapd(doubled, OBS_LONG) == approx(2.0 * he.mapd(SIM_LONG, OBS_LONG))


def test_mapd__unchanged_by_the_unit_of_measurement():
    assert he.mapd(1000.0 * SIM_LONG, 1000.0 * OBS_LONG) == approx(he.mapd(SIM_LONG, OBS_LONG))


def test_mapd__denominator_uses_absolute_observations():
    # |S - O| = (2, 2) and sum|O| = 8 in both calls; the plain sum of O is 0 in the first.
    mixed = he.mapd(np.array([-2.0, 6.0]), np.array([-4.0, 4.0]))
    positive = he.mapd(np.array([2.0, 6.0]), np.array([4.0, 4.0]))
    assert mixed == approx(positive)


def test_mapd__remove_neg_keeps_zeros():
    # Zero is not negative: only the (-5, 1) pair goes.
    cleaned = he.mapd(np.array([0.0, 3.0, -5.0]), np.array([4.0, 3.0, 1.0]), remove_neg=True)
    assert cleaned == approx(he.mapd(np.array([0.0, 3.0]), np.array([4.0, 3.0])))


def test_mapd__accepts_plain_integer_lists():
    assert he.mapd([2, 12, 5], [4, 4, 5]) == approx(he.mapd(SIM, OBS))


@dropped_by_default
def test_mapd__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.mapd(np.array(sim), np.array(obs)) == approx(he.mapd(SIM, OBS))


@replaced_on_request
def test_mapd__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.mapd(np.array(sim), np.array(obs), **options) == approx(he.mapd(SIM, OBS))


@removed_on_request
def test_mapd__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.mapd(np.array(sim), np.array(obs), **options) == approx(he.mapd(SIM, OBS))


# --- h7_mhe -------------------------------------------------------------------------------------

def test_h7_mhe__hand_computed_value():
    # (-1 + 2 + 0) / 3
    assert he.h7_mhe(SIM, OBS) == approx(1 / 3)


def test_h7_mhe__perfect_simulation_gives_zero():
    assert he.h7_mhe(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(3.0, 2.0), (0.5, -1.0), (0.2, -4.0)])
def test_h7_mhe__constant_ratio(factor, expected):
    # S = kO: (k - 1)/min(1, k)
    assert he.h7_mhe(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_h7_mhe__swapping_the_series_flips_the_sign():
    assert he.h7_mhe(OBS, SIM) == approx(-(1 / 3))


def test_h7_mhe__doubling_and_halving_cancel():
    # (2 - 1)/1 = 1 and (4 - 8)/4 = -1
    assert he.h7_mhe(np.array([2.0, 4.0]), np.array([1.0, 8.0])) == approx(0.0)


def test_h7_mhe__accepts_plain_integer_lists():
    assert he.h7_mhe([2, 12, 5], [4, 4, 5]) == approx(1 / 3)


@dropped_by_default
def test_h7_mhe__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.h7_mhe(np.array(sim), np.array(obs)) == approx(1 / 3)


@replaced_on_request
def test_h7_mhe__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.h7_mhe(np.array(sim), np.array(obs), **options) == approx(1 / 3)


@removed_on_request
def test_h7_mhe__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.h7_mhe(np.array(sim), np.array(obs), **options) == approx(1 / 3)


# --- h7_mahe ------------------------------------------------------------------------------------

def test_h7_mahe__hand_computed_value():
    # (1 + 2 + 0) / 3
    assert he.h7_mahe(SIM, OBS) == approx(1.0)


def test_h7_mahe__perfect_simulation_gives_zero():
    assert he.h7_mahe(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(3.0, 2.0), (0.5, 1.0), (0.2, 4.0)])
def test_h7_mahe__constant_ratio(factor, expected):
    # S = kO: (k - 1)/min(1, k), in absolute value
    assert he.h7_mahe(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_h7_mahe__is_symmetric_in_the_two_series():
    assert he.h7_mahe(OBS, SIM) == approx(1.0)


def test_h7_mahe__is_at_least_the_mean_absolute_log_ratio():
    # For positive data |ln(S/O)| <= |S - O|/min(S, O), because ln x <= x - 1.
    bound = np.mean(np.abs(np.log(SIM_LONG / OBS_LONG)))
    assert he.h7_mahe(SIM_LONG, OBS_LONG) > bound


def test_h7_mahe__accepts_plain_integer_lists():
    assert he.h7_mahe([2, 12, 5], [4, 4, 5]) == approx(1.0)


@dropped_by_default
def test_h7_mahe__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.h7_mahe(np.array(sim), np.array(obs)) == approx(1.0)


@replaced_on_request
def test_h7_mahe__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.h7_mahe(np.array(sim), np.array(obs), **options) == approx(1.0)


@removed_on_request
def test_h7_mahe__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.h7_mahe(np.array(sim), np.array(obs), **options) == approx(1.0)


# --- h7_rmshe -----------------------------------------------------------------------------------

def test_h7_rmshe__hand_computed_value():
    # sqrt((1 + 4 + 0) / 3)
    assert he.h7_rmshe(SIM, OBS) == approx(math.sqrt(5 / 3))


def test_h7_rmshe__perfect_simulation_gives_zero():
    assert he.h7_rmshe(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(3.0, 2.0), (0.5, 1.0), (0.2, 4.0)])
def test_h7_rmshe__constant_ratio(factor, expected):
    # S = kO: (k - 1)/min(1, k), in absolute value
    assert he.h7_rmshe(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_h7_rmshe__is_symmetric_in_the_two_series():
    assert he.h7_rmshe(OBS, SIM) == approx(math.sqrt(5 / 3))


def test_h7_rmshe__errors_are_squared_before_averaging():
    # H7 = (1, 7): sqrt((1 + 49)/2) = 5, while the mean absolute error would be 4
    assert he.h7_rmshe(np.array([2.0, 8.0]), np.array([1.0, 1.0])) == approx(5.0)


def test_h7_rmshe__accepts_plain_integer_lists():
    assert he.h7_rmshe([2, 12, 5], [4, 4, 5]) == approx(math.sqrt(5 / 3))


@dropped_by_default
def test_h7_rmshe__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.h7_rmshe(np.array(sim), np.array(obs)) == approx(math.sqrt(5 / 3))


@replaced_on_request
def test_h7_rmshe__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.h7_rmshe(np.array(sim), np.array(obs), **options) == approx(math.sqrt(5 / 3))


@removed_on_request
def test_h7_rmshe__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.h7_rmshe(np.array(sim), np.array(obs), **options) == approx(math.sqrt(5 / 3))


# --- h8_mhe -------------------------------------------------------------------------------------

def test_h8_mhe__hand_computed_value():
    # (-1/2 + 2/3 + 0) / 3
    assert he.h8_mhe(SIM, OBS) == approx(1 / 18)


def test_h8_mhe__perfect_simulation_gives_zero():
    assert he.h8_mhe(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(4.0, 0.75), (0.5, -0.5), (0.2, -0.8)])
def test_h8_mhe__constant_ratio(factor, expected):
    # S = kO: (k - 1)/max(1, k)
    assert he.h8_mhe(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_h8_mhe__swapping_the_series_flips_the_sign():
    assert he.h8_mhe(OBS, SIM) == approx(-(1 / 18))


def test_h8_mhe__doubling_and_halving_cancel():
    # (2 - 1)/2 = 1/2 and (4 - 8)/8 = -1/2
    assert he.h8_mhe(np.array([2.0, 4.0]), np.array([1.0, 8.0])) == approx(0.0)


def test_h8_mhe__accepts_plain_integer_lists():
    assert he.h8_mhe([2, 12, 5], [4, 4, 5]) == approx(1 / 18)


@dropped_by_default
def test_h8_mhe__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.h8_mhe(np.array(sim), np.array(obs)) == approx(1 / 18)


@replaced_on_request
def test_h8_mhe__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.h8_mhe(np.array(sim), np.array(obs), **options) == approx(1 / 18)


@removed_on_request
def test_h8_mhe__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.h8_mhe(np.array(sim), np.array(obs), **options) == approx(1 / 18)


# --- h8_mahe ------------------------------------------------------------------------------------

def test_h8_mahe__hand_computed_value():
    # (1/2 + 2/3 + 0) / 3
    assert he.h8_mahe(SIM, OBS) == approx(7 / 18)


def test_h8_mahe__perfect_simulation_gives_zero():
    assert he.h8_mahe(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(4.0, 0.75), (0.5, 0.5), (0.2, 0.8)])
def test_h8_mahe__constant_ratio(factor, expected):
    # S = kO: (k - 1)/max(1, k), in absolute value
    assert he.h8_mahe(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_h8_mahe__is_symmetric_in_the_two_series():
    assert he.h8_mahe(OBS, SIM) == approx(7 / 18)


def test_h8_mahe__is_at_most_the_mean_absolute_log_ratio():
    # For positive data |S - O|/max(S, O) <= |ln(S/O)|, because 1 - 1/x <= ln x.
    bound = np.mean(np.abs(np.log(SIM_LONG / OBS_LONG)))
    assert 0.0 < he.h8_mahe(SIM_LONG, OBS_LONG) < bound


def test_h8_mahe__stays_below_one_for_positive_data():
    # |S - O| < max(S, O) when both are positive: here 0.999 and 0.999.
    assert he.h8_mahe(np.array([1000.0, 1.0]), np.array([1.0, 1000.0])) == approx(0.999)


def test_h8_mahe__accepts_plain_integer_lists():
    assert he.h8_mahe([2, 12, 5], [4, 4, 5]) == approx(7 / 18)


@dropped_by_default
def test_h8_mahe__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.h8_mahe(np.array(sim), np.array(obs)) == approx(7 / 18)


@replaced_on_request
def test_h8_mahe__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.h8_mahe(np.array(sim), np.array(obs), **options) == approx(7 / 18)


@removed_on_request
def test_h8_mahe__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.h8_mahe(np.array(sim), np.array(obs), **options) == approx(7 / 18)


# --- h8_rmshe -----------------------------------------------------------------------------------

def test_h8_rmshe__hand_computed_value():
    # sqrt((1/4 + 4/9 + 0) / 3) = sqrt(25/108)
    assert he.h8_rmshe(SIM, OBS) == approx(5 / (6 * math.sqrt(3)))


def test_h8_rmshe__perfect_simulation_gives_zero():
    assert he.h8_rmshe(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(4.0, 0.75), (0.5, 0.5), (0.2, 0.8)])
def test_h8_rmshe__constant_ratio(factor, expected):
    # S = kO: (k - 1)/max(1, k), in absolute value
    assert he.h8_rmshe(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_h8_rmshe__is_symmetric_in_the_two_series():
    assert he.h8_rmshe(OBS, SIM) == approx(5 / (6 * math.sqrt(3)))


def test_h8_rmshe__errors_are_squared_before_averaging():
    # H8 = (0.6, 0.8): sqrt((0.36 + 0.64)/2) = sqrt(1/2), while the mean absolute error would be 0.7
    assert he.h8_rmshe(np.array([2.5, 5.0]), np.array([1.0, 1.0])) == approx(math.sqrt(0.5))


def test_h8_rmshe__accepts_plain_integer_lists():
    assert he.h8_rmshe([2, 12, 5], [4, 4, 5]) == approx(5 / (6 * math.sqrt(3)))


@dropped_by_default
def test_h8_rmshe__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.h8_rmshe(np.array(sim), np.array(obs)) == approx(5 / (6 * math.sqrt(3)))


@replaced_on_request
def test_h8_rmshe__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.h8_rmshe(np.array(sim), np.array(obs), **options) == approx(5 / (6 * math.sqrt(3)))


@removed_on_request
def test_h8_rmshe__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.h8_rmshe(np.array(sim), np.array(obs), **options) == approx(5 / (6 * math.sqrt(3)))


# --- h10_mhe ------------------------------------------------------------------------------------

def test_h10_mhe__hand_computed_value():
    # (-ln 2 + ln 3 + 0) / 3
    assert he.h10_mhe(SIM, OBS) == approx(math.log(1.5) / 3)


def test_h10_mhe__perfect_simulation_gives_zero():
    assert he.h10_mhe(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(math.e, 1.0), (10.0, math.log(10)), (0.5, -LN2)])
def test_h10_mhe__constant_ratio(factor, expected):
    # S = kO: ln k
    assert he.h10_mhe(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_h10_mhe__swapping_the_series_flips_the_sign():
    assert he.h10_mhe(OBS, SIM) == approx(-(math.log(1.5) / 3))


def test_h10_mhe__log_changes_add_up_along_a_chain():
    # ln(C/A) = ln(C/B) + ln(B/A)
    middle = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    chained = he.h10_mhe(SIM_LONG, middle) + he.h10_mhe(middle, OBS_LONG)
    assert he.h10_mhe(SIM_LONG, OBS_LONG) == approx(chained)


def test_h10_mhe__equals_mle():
    # Both are documented as the mean of ln(S/O).
    assert he.h10_mhe(SIM_LONG, OBS_LONG) == approx(he.mle(SIM_LONG, OBS_LONG))


def test_h10_mhe__accepts_plain_integer_lists():
    assert he.h10_mhe([2, 12, 5], [4, 4, 5]) == approx(math.log(1.5) / 3)


@dropped_by_default
def test_h10_mhe__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.h10_mhe(np.array(sim), np.array(obs)) == approx(math.log(1.5) / 3)


@replaced_on_request
def test_h10_mhe__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.h10_mhe(np.array(sim), np.array(obs), **options) == approx(math.log(1.5) / 3)


@removed_on_request
def test_h10_mhe__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.h10_mhe(np.array(sim), np.array(obs), **options) == approx(math.log(1.5) / 3)


# --- h10_mahe -----------------------------------------------------------------------------------

def test_h10_mahe__hand_computed_value():
    # (ln 2 + ln 3 + 0) / 3
    assert he.h10_mahe(SIM, OBS) == approx(math.log(6) / 3)


def test_h10_mahe__perfect_simulation_gives_zero():
    assert he.h10_mahe(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(math.e, 1.0), (10.0, math.log(10)), (0.5, LN2)])
def test_h10_mahe__constant_ratio(factor, expected):
    # S = kO: ln k, in absolute value
    assert he.h10_mahe(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_h10_mahe__is_symmetric_in_the_two_series():
    assert he.h10_mahe(OBS, SIM) == approx(math.log(6) / 3)


def test_h10_mahe__equals_male():
    # Both are documented as the mean of |ln(S/O)|.
    assert he.h10_mahe(SIM_LONG, OBS_LONG) == approx(he.male(SIM_LONG, OBS_LONG))


def test_h10_mahe__accepts_plain_integer_lists():
    assert he.h10_mahe([2, 12, 5], [4, 4, 5]) == approx(math.log(6) / 3)


@dropped_by_default
def test_h10_mahe__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.h10_mahe(np.array(sim), np.array(obs)) == approx(math.log(6) / 3)


@replaced_on_request
def test_h10_mahe__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.h10_mahe(np.array(sim), np.array(obs), **options) == approx(math.log(6) / 3)


@removed_on_request
def test_h10_mahe__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.h10_mahe(np.array(sim), np.array(obs), **options) == approx(math.log(6) / 3)


# --- h10_rmshe ----------------------------------------------------------------------------------

def test_h10_rmshe__hand_computed_value():
    # sqrt((ln(2)^2 + ln(3)^2 + 0) / 3)
    assert he.h10_rmshe(SIM, OBS) == approx(math.sqrt((LN2**2 + LN3**2) / 3))


def test_h10_rmshe__perfect_simulation_gives_zero():
    assert he.h10_rmshe(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(math.e, 1.0), (10.0, math.log(10)), (0.5, LN2)])
def test_h10_rmshe__constant_ratio(factor, expected):
    # S = kO: ln k, in absolute value
    assert he.h10_rmshe(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_h10_rmshe__is_symmetric_in_the_two_series():
    assert he.h10_rmshe(OBS, SIM) == approx(math.sqrt((LN2**2 + LN3**2) / 3))


def test_h10_rmshe__squared_equals_msle():
    # sqrt(mean H^2) squared is the documented msle.
    assert he.h10_rmshe(SIM_LONG, OBS_LONG) ** 2 == approx(he.msle(SIM_LONG, OBS_LONG))


def test_h10_rmshe__errors_are_squared_before_averaging():
    # H10 = (1, 7): sqrt((1 + 49)/2) = 5, while the mean absolute error would be 4
    assert he.h10_rmshe(np.array([math.e, math.e**7]), np.array([1.0, 1.0])) == approx(5.0)


def test_h10_rmshe__accepts_plain_integer_lists():
    assert he.h10_rmshe([2, 12, 5], [4, 4, 5]) == approx(math.sqrt((LN2**2 + LN3**2) / 3))


@dropped_by_default
def test_h10_rmshe__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.h10_rmshe(np.array(sim), np.array(obs)) == approx(math.sqrt((LN2**2 + LN3**2) / 3))


@replaced_on_request
def test_h10_rmshe__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.h10_rmshe(np.array(sim), np.array(obs), **options) == approx(math.sqrt((LN2**2 + LN3**2) / 3))


@removed_on_request
def test_h10_rmshe__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.h10_rmshe(np.array(sim), np.array(obs), **options) == approx(math.sqrt((LN2**2 + LN3**2) / 3))


# --- mean_var -----------------------------------------------------------------------------------
# The cleaning tests compare with the call on clean data: the variance convention is undocumented.

def test_mean_var__is_the_difference_of_the_two_log_variances():
    # ln O = (0, 2, 4) and ln S = (0, 1, 2).
    # Population variances: 8/3 - 2/3 = 2. Sample variances: 4 - 1 = 3. The docs allow either.
    sim = np.exp([0.0, 1.0, 2.0])
    obs = np.exp([0.0, 2.0, 4.0])
    result = he.mean_var(sim, obs)
    assert result == approx(2.0) or result == approx(3.0)


def test_mean_var__squared_and_constant_simulations_have_ratio_minus_three():
    # S constant: var(ln O) - 0 = V. S = O^2: V - 4V = -3V. The variance convention cancels.
    constant = he.mean_var(np.full(OBS_LONG.size, 5.0), OBS_LONG)
    squared = he.mean_var(OBS_LONG**2, OBS_LONG)
    assert squared / constant == approx(-3.0)


def test_mean_var__sign_shows_which_series_varies_more():
    steady = np.array([2.0, 2.0, 2.0, 2.0])
    varied = np.array([1.0, 2.0, 4.0, 8.0])
    assert he.mean_var(steady, varied) > 0
    assert he.mean_var(varied, steady) < 0


def test_mean_var__swapping_the_series_flips_the_sign():
    assert he.mean_var(OBS_LONG, SIM_LONG) == approx(-he.mean_var(SIM_LONG, OBS_LONG))


def test_mean_var__perfect_simulation_gives_zero():
    assert he.mean_var(OBS_LONG, OBS_LONG) == approx(0.0)


def test_mean_var__proportional_simulation_gives_zero():
    # ln(cO) = ln c + ln O: a constant shift leaves the variance unchanged.
    assert he.mean_var(3.0 * OBS_LONG, OBS_LONG) == approx(0.0)


def test_mean_var__reciprocal_simulation_gives_zero():
    # ln(1/O) = -ln O, and var(-x) = var(x).
    assert he.mean_var(1.0 / OBS_LONG, OBS_LONG) == approx(0.0)


def test_mean_var__reordering_one_series_changes_nothing():
    # Each variance depends on its own series only.
    assert he.mean_var(SIM_LONG[::-1].copy(), OBS_LONG) == approx(he.mean_var(SIM_LONG, OBS_LONG))


def test_mean_var__accepts_plain_integer_lists():
    assert he.mean_var([2, 12, 5], [4, 4, 5]) == approx(he.mean_var(SIM, OBS))


@dropped_by_default
def test_mean_var__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.mean_var(np.array(sim), np.array(obs)) == approx(he.mean_var(SIM, OBS))


@replaced_on_request
def test_mean_var__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.mean_var(np.array(sim), np.array(obs), **options) == approx(he.mean_var(SIM, OBS))


@removed_on_request
def test_mean_var__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.mean_var(np.array(sim), np.array(obs), **options) == approx(he.mean_var(SIM, OBS))


# --- rmse ---------------------------------------------------------------------------------------

def test_rmse__hand_computed_value():
    # sqrt((4 + 64 + 0) / 3)
    assert he.rmse(SIM, OBS) == approx(math.sqrt(68 / 3))


def test_rmse__perfect_simulation_gives_zero():
    assert he.rmse(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("offset", [2.5, -2.5])
def test_rmse__constant_offset_gives_its_absolute_value(offset):
    assert he.rmse(OBS_LONG + offset, OBS_LONG) == approx(2.5)


def test_rmse__opposite_errors_do_not_cancel():
    # Documented note: "Random errors do not cancel". Errors +3, -3, +3, -3.
    assert he.rmse(np.array([4.0, 2.0, 6.0, 4.0]), np.array([1.0, 5.0, 3.0, 7.0])) == approx(3.0)


def test_rmse__errors_are_squared_before_averaging():
    # Errors (1, 7): sqrt((1 + 49)/2) = 5, while the mean absolute error would be 4
    assert he.rmse(np.array([1.0, 7.0]), np.array([0.0, 0.0])) == approx(5.0)


def test_rmse__is_symmetric_in_the_two_series():
    assert he.rmse(OBS, SIM) == approx(math.sqrt(68 / 3))


def test_rmse__scales_with_the_unit_of_measurement():
    assert he.rmse(10.0 * SIM, 10.0 * OBS) == approx(10.0 * math.sqrt(68 / 3))


def test_rmse__negatives_and_zeros_are_kept_by_default():
    # Errors (-1 - 1, 0 - 2, 3 - 3) = (-2, -2, 0)
    assert he.rmse(np.array([-1.0, 0.0, 3.0]), np.array([1.0, 2.0, 3.0])) == approx(math.sqrt(8 / 3))


def test_rmse__remove_neg_keeps_zeros():
    # Only the (-5, 1) pair goes: errors (-4, 0)
    result = he.rmse(np.array([0.0, 3.0, -5.0]), np.array([4.0, 3.0, 1.0]), remove_neg=True)
    assert result == approx(math.sqrt(8))


def test_rmse__remove_zero_keeps_negatives():
    # Only the (0, 4) pair goes: errors (0, -6)
    result = he.rmse(np.array([0.0, 3.0, -5.0]), np.array([4.0, 3.0, 1.0]), remove_zero=True)
    assert result == approx(math.sqrt(18))


def test_rmse__accepts_plain_integer_lists():
    assert he.rmse([2, 12, 5], [4, 4, 5]) == approx(math.sqrt(68 / 3))


@dropped_by_default
def test_rmse__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.rmse(np.array(sim), np.array(obs)) == approx(math.sqrt(68 / 3))


@replaced_on_request
def test_rmse__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.rmse(np.array(sim), np.array(obs), **options) == approx(math.sqrt(68 / 3))


@removed_on_request
def test_rmse__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.rmse(np.array(sim), np.array(obs), **options) == approx(math.sqrt(68 / 3))


# --- nse ----------------------------------------------------------------------------------------

def test_nse__hand_computed_value():
    # Squared errors 4 + 64 = 68; O has mean 13/3 and squared deviations summing to 2/3.
    # 1 - 68/(2/3) = -101
    assert he.nse(SIM, OBS) == approx(-101.0)


def test_nse__close_simulation():
    # Squared errors 1 + 1 = 2, squared deviations of O 10: 1 - 0.2
    assert he.nse(np.array([2.0, 2.0, 3.0, 4.0, 4.0]), np.array([1.0, 2.0, 3.0, 4.0, 5.0])) == approx(0.8)


def test_nse__perfect_simulation_gives_one():
    assert he.nse(OBS_LONG, OBS_LONG) == approx(1.0)


def test_nse__predicting_the_observed_mean_gives_zero():
    obs = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    assert he.nse(np.full(5, 4.0), obs) == approx(0.0)


def test_nse__denominator_uses_the_observed_series():
    # Squared error 25. O varies by 10, S by 50: 1 - 25/10, and swapped 1 - 25/50.
    sim = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert he.nse(sim, obs) == approx(-1.5)
    assert he.nse(obs, sim) == approx(0.5)


def test_nse__unchanged_by_a_common_shift_and_scale():
    assert he.nse(-2.0 * SIM_LONG + 9.0, -2.0 * OBS_LONG + 9.0) == approx(he.nse(SIM_LONG, OBS_LONG))


def test_nse__remove_neg_keeps_zeros():
    # Only the (-5, 9) pair goes. Squared error 1; O = (1, 3) varies by 2: 1 - 1/2
    result = he.nse(np.array([0.0, 3.0, -5.0]), np.array([1.0, 3.0, 9.0]), remove_neg=True)
    assert result == approx(0.5)


def test_nse__accepts_plain_integer_lists():
    assert he.nse([2, 12, 5], [4, 4, 5]) == approx(-101.0)


@dropped_by_default
def test_nse__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.nse(np.array(sim), np.array(obs)) == approx(-101.0)


@replaced_on_request
def test_nse__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.nse(np.array(sim), np.array(obs), **options) == approx(-101.0)


@removed_on_request
def test_nse__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.nse(np.array(sim), np.array(obs), **options) == approx(-101.0)


# --- mape ---------------------------------------------------------------------------------------

def test_mape__hand_computed_value():
    # 100%/3 * (1/2 + 2 + 0)
    assert he.mape(SIM, OBS) == approx(250 / 3)


def test_mape__perfect_simulation_gives_zero():
    assert he.mape(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(1.1, 10.0), (0.75, 25.0), (3.0, 200.0)])
def test_mape__constant_relative_error_gives_that_percentage(factor, expected):
    assert he.mape(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_mape__errors_are_relative_to_the_observations():
    # |4 - 2|/2 = 100%, and swapped |2 - 4|/4 = 50%
    assert he.mape(np.array([4.0]), np.array([2.0])) == approx(100.0)
    assert he.mape(np.array([2.0]), np.array([4.0])) == approx(50.0)


def test_mape__averages_the_ratios_not_the_sums():
    # (1/1 + 0/9)/2 = 50%, while the ratio of sums would be 10%
    assert he.mape(np.array([2.0, 9.0]), np.array([1.0, 9.0])) == approx(50.0)


def test_mape__negative_observations_give_positive_errors():
    # |(-2 + 4)/-4| = 50% and |(6 - 4)/4| = 50%
    assert he.mape(np.array([-2.0, 6.0]), np.array([-4.0, 4.0])) == approx(50.0)


def test_mape__remove_neg_keeps_zeros():
    # Only the (-5, 1) pair goes: (4/4 + 0)/2
    result = he.mape(np.array([0.0, 3.0, -5.0]), np.array([4.0, 3.0, 1.0]), remove_neg=True)
    assert result == approx(50.0)


def test_mape__accepts_plain_integer_lists():
    assert he.mape([2, 12, 5], [4, 4, 5]) == approx(250 / 3)


@dropped_by_default
def test_mape__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.mape(np.array(sim), np.array(obs)) == approx(250 / 3)


@replaced_on_request
def test_mape__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.mape(np.array(sim), np.array(obs), **options) == approx(250 / 3)


@removed_on_request
def test_mape__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.mape(np.array(sim), np.array(obs), **options) == approx(250 / 3)


# --- pearson_r ----------------------------------------------------------------------------------

def test_pearson_r__hand_computed_value():
    # Deviations (-13, 17, -4)/3 and (-1, -1, 2)/3: cross sum -12/9, sums of squares 474/9 and 6/9.
    # -12 / sqrt(474 * 6) = -2 / sqrt(79)
    assert he.pearson_r(SIM, OBS) == approx(-2 / math.sqrt(79))


def test_pearson_r__two_swapped_neighbours():
    # Deviations (-1,-2,1,0,2) and (-2,-1,0,1,2): 8 / sqrt(10 * 10)
    result = he.pearson_r(np.array([2.0, 1.0, 4.0, 3.0, 5.0]), np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert result == approx(0.8)


@pytest.mark.parametrize("slope, expected", [(2.5, 1.0), (-0.4, -1.0)])
def test_pearson_r__exact_line_gives_plus_or_minus_one(slope, expected):
    assert he.pearson_r(slope * OBS_LONG + 3.0, OBS_LONG) == approx(expected)


def test_pearson_r__uncorrelated_series_give_zero():
    # Deviations (1,-2,1) and (-1,0,1): cross sum 0
    assert he.pearson_r(np.array([4.0, 1.0, 4.0]), np.array([1.0, 2.0, 3.0])) == approx(0.0)


def test_pearson_r__is_symmetric_in_the_two_series():
    assert he.pearson_r(OBS, SIM) == approx(-2 / math.sqrt(79))


def test_pearson_r__unchanged_by_shift_and_positive_scale():
    assert he.pearson_r(10.0 * SIM - 4.0, 0.1 * OBS + 100.0) == approx(-2 / math.sqrt(79))


def test_pearson_r__accepts_plain_integer_lists():
    assert he.pearson_r([2, 12, 5], [4, 4, 5]) == approx(-2 / math.sqrt(79))


@dropped_by_default
def test_pearson_r__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.pearson_r(np.array(sim), np.array(obs)) == approx(-2 / math.sqrt(79))


@replaced_on_request
def test_pearson_r__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.pearson_r(np.array(sim), np.array(obs), **options) == approx(-2 / math.sqrt(79))


@removed_on_request
def test_pearson_r__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.pearson_r(np.array(sim), np.array(obs), **options) == approx(-2 / math.sqrt(79))


# --- h1_mhe -------------------------------------------------------------------------------------

def test_h1_mhe__hand_computed_value():
    # (-1/2 + 2 + 0) / 3
    assert he.h1_mhe(SIM, OBS) == approx(0.5)


def test_h1_mhe__perfect_simulation_gives_zero():
    assert he.h1_mhe(OBS_LONG, OBS_LONG) == approx(0.0)


@pytest.mark.parametrize("factor, expected", [(3.0, 2.0), (0.5, -0.5), (0.2, -0.8)])
def test_h1_mhe__constant_ratio(factor, expected):
    # S = kO: k - 1
    assert he.h1_mhe(factor * OBS_LONG, OBS_LONG) == approx(expected)


def test_h1_mhe__errors_are_relative_to_the_observations():
    # Swapped: (4 - 2)/2 = 1, (4 - 12)/12 = -2/3, 0, so the mean is 1/9 and not -0.5
    assert he.h1_mhe(OBS, SIM) == approx(1 / 9)


def test_h1_mhe__opposite_relative_errors_cancel():
    # (3 - 2)/2 = 1/2 and (4 - 8)/8 = -1/2
    assert he.h1_mhe(np.array([3.0, 4.0]), np.array([2.0, 8.0])) == approx(0.0)


def test_h1_mhe__remove_neg_keeps_zeros():
    # Only the (-5, 1) pair goes: (-4/4 + 0)/2
    result = he.h1_mhe(np.array([0.0, 3.0, -5.0]), np.array([4.0, 3.0, 1.0]), remove_neg=True)
    assert result == approx(-0.5)


def test_h1_mhe__accepts_plain_integer_lists():
    assert he.h1_mhe([2, 12, 5], [4, 4, 5]) == approx(0.5)


@dropped_by_default
def test_h1_mhe__nan_and_inf_pairs_are_dropped_by_default(sim, obs):
    assert he.h1_mhe(np.array(sim), np.array(obs)) == approx(0.5)


@replaced_on_request
def test_h1_mhe__nan_and_inf_are_replaced_when_a_value_is_given(sim, obs, options):
    assert he.h1_mhe(np.array(sim), np.array(obs), **options) == approx(0.5)


@removed_on_request
def test_h1_mhe__negative_and_zero_pairs_are_removed_on_request(sim, obs, options):
    assert he.h1_mhe(np.array(sim), np.array(obs), **options) == approx(0.5)
