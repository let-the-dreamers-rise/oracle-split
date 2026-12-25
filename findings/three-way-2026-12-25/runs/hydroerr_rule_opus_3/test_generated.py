"""Unit tests for selected metrics in HydroErr/HydroErr.py.

Where the expected values come from
-----------------------------------
Each test names its source in a comment. The sources are:

* "formula"   - the ``.. math::`` block in the function's docstring, worked by hand.
* "range"     - the ``**Range:**`` line in the docstring.
* "parameter docs" - the docstring text for replace_nan / replace_inf / remove_neg /
  remove_zero, combined with the formula applied to the pairs that remain.
* "TVV 1985"  - Tornqvist, Vartia & Vartia (1985), "How Should Relative Changes be
  Measured?", which the H-metrics and the log-error metrics cite. Used for
  H(y, x) = -H(x, y) (symmetric indicators) and H(ay, ax) = H(y, x) (unit independence).
  Both also follow directly from the documented formulas.
* "identity"  - a mathematical identity, stated in the comment.

No expected value was taken from the implementation or from running it. The numbers printed
in the docstrings' ``Examples`` sections are not used either: they look like recorded program
output, and several of them contradict the formula printed above them.

Some tests fail on purpose: the documentation implies one value and the code returns another.
Tests of the missing-value options are built, where possible, so that they do not depend on
those disagreements.
"""

from math import e, log, sqrt

import numpy as np
import pytest

import HydroErr.HydroErr as he

nan = np.nan
inf = np.inf


def close(expected):
    return pytest.approx(expected, rel=1e-9, abs=1e-12)


def arr(*values):
    return np.array(values, dtype=float)


# Shared pairs with simple ratios. S/O = 2, 1/2, 3 and S-O = 1, -4, 6.
SIM = arr(2, 4, 9)
OBS = arr(1, 8, 3)


# ---------------------------------------------------------------------------------------
# rmse:  ( (1/n) * sum (S-O)^2 )^(1/2)
# ---------------------------------------------------------------------------------------


def test_rmse__hand_worked_value():
    # Source: formula. Errors -1, -2, 0 -> squares 1, 4, 0 -> sqrt(5/3).
    assert he.rmse(arr(1, 2, 3), arr(2, 4, 3)) == close(sqrt(5 / 3))


def test_rmse__perfect_match_is_zero():
    # Source: formula and range (0 <= RMSE); every S-O is 0.
    assert he.rmse(OBS, OBS.copy()) == close(0.0)


def test_rmse__constant_offset_gives_its_magnitude():
    # Source: identity sqrt(mean(c^2)) = |c|, here c = -2.5.
    assert he.rmse(OBS - 2.5, OBS) == close(2.5)


def test_rmse__opposite_errors_do_not_cancel():
    # Source: formula, and the docstring note "Random errors do not cancel". Errors +3, -3.
    assert he.rmse(arr(4, 1), arr(1, 4)) == close(3.0)


def test_rmse__swapping_arguments_keeps_the_value():
    # Source: identity (S-O)^2 = (O-S)^2, so the value is again sqrt(5/3).
    assert he.rmse(arr(2, 4, 3), arr(1, 2, 3)) == close(sqrt(5 / 3))


def test_rmse__scales_with_the_data():
    # Source: identity RMSE(kS, kO) = |k| RMSE(S, O), with k = 10.
    assert he.rmse(arr(10, 20, 30), arr(20, 40, 30)) == close(10 * sqrt(5 / 3))


def test_rmse__accepts_plain_lists():
    # Source: InputArray type alias (Sequence[int | float]) and formula: errors 3, 4.
    assert he.rmse([3, 4], [0, 0]) == close(sqrt(25 / 2))


def test_rmse__nan_in_either_array_drops_the_pair():
    # Source: parameter docs (replace_nan=None). Remaining errors 1 and 3 -> sqrt(10/2).
    assert he.rmse(arr(2, nan, 7, 6), arr(1, 5, nan, 3)) == close(sqrt(5))


def test_rmse__inf_in_either_array_drops_the_pair():
    # Source: parameter docs (replace_inf=None). Remaining errors 1 and 3 -> sqrt(10/2).
    assert he.rmse(arr(2, inf, 7, 6), arr(1, 5, -inf, 3)) == close(sqrt(5))


def test_rmse__replace_nan_fills_both_arrays():
    # Source: parameter docs (replace_nan=1). Pairs (2,1), (1,5), (7,1): 1, 16, 36 -> 53/3.
    assert he.rmse(arr(2, nan, 7), arr(1, 5, nan), replace_nan=1) == close(sqrt(53 / 3))


def test_rmse__replace_inf_fills_both_arrays():
    # Source: parameter docs (replace_inf=1). Same pairs as the NaN case -> 53/3.
    assert he.rmse(arr(2, inf, 7), arr(1, 5, inf), replace_inf=1) == close(sqrt(53 / 3))


def test_rmse__replace_nan_alone_still_drops_inf_pairs():
    # Source: parameter docs (replace_nan=4, replace_inf=None). NaN -> 4, the inf pair goes:
    # errors 1, 1, 3 -> 11/3.
    result = he.rmse(arr(2, inf, nan, 6), arr(1, 5, 3, 3), replace_nan=4)
    assert result == close(sqrt(11 / 3))


def test_rmse__negatives_and_zeros_are_kept_by_default():
    # Source: parameter docs (both options default to False). Errors -3, -5, 0 -> 34/3.
    assert he.rmse(arr(-1, 0, 3), arr(2, 5, 3)) == close(sqrt(34 / 3))


def test_rmse__remove_neg_drops_negatives_but_not_zeros():
    # Source: parameter docs. (-1,2) goes, (0,5) stays: errors -5, 0 -> 25/2.
    assert he.rmse(arr(-1, 0, 3), arr(2, 5, 3), remove_neg=True) == close(sqrt(25 / 2))


def test_rmse__remove_zero_drops_zeros_but_not_negatives():
    # Source: parameter docs. (0,5) goes, (-1,2) stays: errors -3, 0 -> 9/2.
    assert he.rmse(arr(-1, 0, 3), arr(2, 5, 3), remove_zero=True) == close(sqrt(9 / 2))


# ---------------------------------------------------------------------------------------
# mle:  (1/n) * sum ln(S/O)
# ---------------------------------------------------------------------------------------


def test_mle__hand_worked_value():
    # Source: formula. ln(e) = 1 and ln(e^2) = 2 -> 3/2.
    assert he.mle(arr(e, e**2), arr(1, 1)) == close(1.5)


def test_mle__swapping_arguments_flips_the_sign():
    # Source: identity ln(O/S) = -ln(S/O); also TVV 1985 (symmetry of the log change).
    assert he.mle(arr(1, 1), arr(e, e**2)) == close(-1.5)


def test_mle__does_not_depend_on_units():
    # Source: identity ln(kS/kO) = ln(S/O), k = 100; also TVV 1985 (unit independence).
    assert he.mle(100 * arr(e, e**2), 100 * arr(1, 1)) == close(1.5)


def test_mle__perfect_match_is_zero():
    # Source: formula, ln(1) = 0.
    assert he.mle(OBS, OBS.copy()) == close(0.0)


def test_mle__reciprocal_errors_cancel():
    # Source: identity ln(2) + ln(1/2) = 0.
    assert he.mle(arr(2, 1), arr(1, 2)) == close(0.0)


def test_mle__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Only exact matches remain, so ln(1) = 0.
    assert he.mle(arr(1, nan, 3, inf, 5), arr(1, 2, 3, 4, 5)) == close(0.0)


def test_mle__replace_nan_uses_the_given_value():
    # Source: parameter docs. With NaN -> 1 the terms are ln(2) and ln(1/2), sum 0.
    # Dropping the pair instead would leave ln(2).
    assert he.mle(arr(2, nan), arr(1, 2), replace_nan=1) == close(0.0)


def test_mle__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only exact matches remain, so ln(1) = 0.
    sim, obs = arr(1, -0.5, 3, 0), arr(1, 2, 3, 4)
    assert he.mle(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


# ---------------------------------------------------------------------------------------
# male:  (1/n) * sum |ln(S/O)|
# ---------------------------------------------------------------------------------------


def test_male__hand_worked_value():
    # Source: formula. |ln(e)| = 1 and |ln(e^-2)| = 2 -> 3/2.
    assert he.male(arr(e, e**-2), arr(1, 1)) == close(1.5)


def test_male__reciprocal_errors_do_not_cancel():
    # Source: formula. |ln 2| and |ln 1/2| are both ln 2, so the mean is ln 2.
    assert he.male(arr(2, 1), arr(1, 2)) == close(log(2))


def test_male__does_not_depend_on_units():
    # Source: identity ln(kS/kO) = ln(S/O), k = 100; also TVV 1985 (unit independence).
    assert he.male(100 * arr(e, e**-2), 100 * arr(1, 1)) == close(1.5)


def test_male__perfect_match_is_zero():
    # Source: formula and range (0 <= MALE).
    assert he.male(OBS, OBS.copy()) == close(0.0)


def test_male__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Only exact matches remain, so |ln(1)| = 0.
    assert he.male(arr(1, nan, 3, 4, 5), arr(1, 2, 3, inf, 5)) == close(0.0)


def test_male__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only exact matches remain, so |ln(1)| = 0.
    sim, obs = arr(1, -0.5, 3, 0), arr(1, 2, 3, 4)
    assert he.male(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


# ---------------------------------------------------------------------------------------
# msle:  (1/n) * sum ln(S/O)^2
# ---------------------------------------------------------------------------------------


def test_msle__hand_worked_value():
    # Source: formula. 1^2 and (-2)^2 -> 5/2.
    assert he.msle(arr(e, e**-2), arr(1, 1)) == close(2.5)


def test_msle__swapping_arguments_keeps_the_value():
    # Source: identity ln(O/S)^2 = ln(S/O)^2.
    assert he.msle(arr(1, 1), arr(e, e**-2)) == close(2.5)


def test_msle__does_not_depend_on_units():
    # Source: identity ln(kS/kO) = ln(S/O), k = 100; also TVV 1985 (unit independence).
    assert he.msle(100 * arr(e, e**-2), 100 * arr(1, 1)) == close(2.5)


def test_msle__perfect_match_is_zero():
    # Source: formula and range (0 <= MSLE).
    assert he.msle(OBS, OBS.copy()) == close(0.0)


def test_msle__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Only exact matches remain, so ln(1)^2 = 0.
    assert he.msle(arr(1, nan, 3, inf, 5), arr(1, 2, 3, 4, 5)) == close(0.0)


def test_msle__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only exact matches remain, so ln(1)^2 = 0.
    sim, obs = arr(1, -0.5, 3, 0), arr(1, 2, 3, 4)
    assert he.msle(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


# ---------------------------------------------------------------------------------------
# pearson_r:  sum (O-Om)(S-Sm) / ( sqrt(sum (O-Om)^2) * sqrt(sum (S-Sm)^2) )
# ---------------------------------------------------------------------------------------

# Deviations -2..2 and -2, 0, 1, 0, 1: cross sum 6, squares 10 and 6 -> 6/sqrt(60) = sqrt(0.6).
CORR_SIM = arr(1, 2, 3, 4, 5)
CORR_OBS = arr(2, 4, 5, 4, 5)


def test_pearson_r__hand_worked_value():
    # Source: formula, worked in the comment above CORR_SIM.
    assert he.pearson_r(CORR_SIM, CORR_OBS) == close(sqrt(0.6))


def test_pearson_r__increasing_line_is_one():
    # Source: range ("1 indicates perfect positive correlation"); S = 3 O + 2.
    assert he.pearson_r(3 * OBS + 2, OBS) == close(1.0)


def test_pearson_r__decreasing_line_is_minus_one():
    # Source: range ("-1 indicates perfect negative correlation"); S = 10 - 2 O.
    assert he.pearson_r(10 - 2 * OBS, OBS) == close(-1.0)


def test_pearson_r__zero_covariance_is_zero():
    # Source: formula. Deviations -1, 0, 1 and 1/3, -2/3, 1/3: cross sum 0.
    assert he.pearson_r(arr(1, 2, 3), arr(1, 0, 1)) == close(0.0)


def test_pearson_r__swapping_arguments_keeps_the_value():
    # Source: the formula is symmetric in S and O.
    assert he.pearson_r(CORR_OBS, CORR_SIM) == close(sqrt(0.6))


def test_pearson_r__linear_rescaling_only_changes_the_sign():
    # Source: identity r(a S + b, O) = sign(a) r(S, O), with a = -4, b = 7.
    assert he.pearson_r(-4 * CORR_SIM + 7, CORR_OBS) == close(-sqrt(0.6))


def test_pearson_r__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. The pairs that remain are CORR_SIM and CORR_OBS.
    sim, obs = arr(1, 2, nan, 3, 4, 50, 5), arr(2, 4, 90, 5, 4, inf, 5)
    assert he.pearson_r(sim, obs) == close(sqrt(0.6))


def test_pearson_r__replace_nan_uses_the_given_value():
    # Source: parameter docs. NaN -> 3 restores CORR_SIM; dropping it would give another r.
    assert he.pearson_r(arr(1, 2, nan, 4, 5), CORR_OBS, replace_nan=3) == close(sqrt(0.6))


def test_pearson_r__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. The pairs that remain are CORR_SIM and CORR_OBS.
    sim, obs = arr(1, 2, -9, 3, 4, 40, 5), arr(2, 4, 8, 5, 4, 0, 5)
    result = he.pearson_r(sim, obs, remove_neg=True, remove_zero=True)
    assert result == close(sqrt(0.6))


# ---------------------------------------------------------------------------------------
# acc:  (1/n) * sum (S-Sm)(O-Om) / (sigma_o * sigma_s)
#
# The docstring does not say whether sigma divides by n or n-1, but the range settles it:
# "1 indicates perfect correlation" is only reachable, with the 1/n in front, when sigma
# divides by n. ACC is then equal to the Pearson coefficient.
# ---------------------------------------------------------------------------------------


def test_acc__increasing_line_is_one():
    # Source: range ("1 indicates perfect correlation"); S = 3 O + 2.
    assert he.acc(3 * OBS + 2, OBS) == close(1.0)


def test_acc__decreasing_line_is_minus_one():
    # Source: range ("-1 indicates perfect negative correlation"); S = 10 - 2 O.
    assert he.acc(10 - 2 * OBS, OBS) == close(-1.0)


def test_acc__hand_worked_value():
    # Source: formula with sigma dividing by n: (6/5) / sqrt(10/5 * 6/5) = sqrt(0.6).
    assert he.acc(CORR_SIM, CORR_OBS) == close(sqrt(0.6))


def test_acc__zero_covariance_is_zero():
    # Source: formula (numerator 0) and range ("0 indicates complete randomness").
    assert he.acc(arr(1, 2, 3), arr(1, 0, 1)) == close(0.0)


def test_acc__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. The remaining pairs (1,1), (2,0), (3,1) have covariance 0.
    assert he.acc(arr(1, nan, 2, 9, 3), arr(1, 7, 0, inf, 1)) == close(0.0)


def test_acc__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. The remaining pairs (1,2), (2,1), (3,2) have covariance 0.
    sim, obs = arr(1, -8, 2, 9, 3), arr(2, 7, 1, 0, 2)
    assert he.acc(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


def test_acc__name_and_abbr_properties():
    # Source: the example in the package docstring (HydroErr/__init__.py).
    assert he.acc.name == "Anomaly Correlation Coefficient"
    assert he.acc.abbr == "ACC"


# ---------------------------------------------------------------------------------------
# mape:  (100% / n) * sum |(S-O)/O|
# ---------------------------------------------------------------------------------------


def test_mape__hand_worked_value():
    # Source: formula. Relative errors 1, 1/2, 2 -> 100 * 3.5/3.
    assert he.mape(SIM, OBS) == close(350 / 3)


def test_mape__divides_by_the_observed_value():
    # Source: formula with the arrays swapped. 1/2, 1, 2/3 -> 100 * (13/6)/3.
    assert he.mape(OBS, SIM) == close(650 / 9)


def test_mape__ten_percent_errors_give_ten():
    # Source: formula, expressed in percent as in the range line. +10% and -10%.
    assert he.mape(arr(110, 180), arr(100, 200)) == close(10.0)


def test_mape__perfect_match_is_zero():
    # Source: range (0% is a perfect result).
    assert he.mape(OBS, OBS.copy()) == close(0.0)


def test_mape__negative_observations_count_by_magnitude():
    # Source: formula. |(-110 + 100)/(-100)| = 10%.
    assert he.mape(arr(-110), arr(-100)) == close(10.0)


def test_mape__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Remaining errors 50% and 0% -> 25%.
    assert he.mape(arr(3, nan, 8, 4), arr(2, 5, inf, 4)) == close(25.0)


def test_mape__replace_nan_uses_the_given_value():
    # Source: parameter docs. NaN -> 4: errors 50% and 100% -> 75%.
    assert he.mape(arr(3, nan), arr(2, 2), replace_nan=4) == close(75.0)


def test_mape__remove_zero_drops_zero_observations():
    # Source: parameter docs. (5,0) goes; the remaining error is 50%.
    assert he.mape(arr(5, 3), arr(0, 2), remove_zero=True) == close(50.0)


def test_mape__remove_neg_drops_negative_pairs():
    # Source: parameter docs. (-5,1) goes; the remaining error is 50%.
    assert he.mape(arr(-5, 3), arr(1, 2), remove_neg=True) == close(50.0)


# ---------------------------------------------------------------------------------------
# mapd:  100% * sum |S-O| / sum |O|
#
# Only the first test depends on the factor of 100. The others hold for a fraction too.
# ---------------------------------------------------------------------------------------


def test_mapd__is_expressed_in_percent():
    # Source: formula (leading 100%), read as in the MAPE docstring, and the name
    # "percentage deviation". Errors 1 + 4 + 6 = 11, observed sum 12 -> 100 * 11/12.
    assert he.mapd(SIM, OBS) == close(1100 / 12)


def test_mapd__depends_only_on_total_error_and_total_observed():
    # Source: formula. Both cases have sum |S-O| = 1 and sum |O| = 11, so the quotient is 1.
    # A mean of single percentages (MAPE) would give a quotient of 10.
    error_on_small = he.mapd(arr(2, 10), arr(1, 10))
    error_on_large = he.mapd(arr(1, 11), arr(1, 10))
    assert error_on_small > 0
    assert error_on_small / error_on_large == close(1.0)


def test_mapd__divides_by_the_observed_total():
    # Source: formula. (11/12) / (11/15) = 15/12, where 15 is the sum of SIM.
    assert he.mapd(SIM, OBS) / he.mapd(OBS, SIM) == close(1.25)


def test_mapd__opposite_errors_do_not_cancel():
    # Source: formula. Errors +1, -1 have the same absolute sum as +1, +1 -> quotient 1.
    mixed = he.mapd(arr(3, 1), arr(2, 2))
    same_sign = he.mapd(arr(3, 3), arr(2, 2))
    assert mixed > 0
    assert mixed / same_sign == close(1.0)


def test_mapd__perfect_match_is_zero():
    # Source: formula, every |S-O| is 0.
    assert he.mapd(OBS, OBS.copy()) == close(0.0)


def test_mapd__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Only exact matches remain -> 0.
    assert he.mapd(arr(1, nan, 3, 4), arr(1, 2, 3, inf)) == close(0.0)


def test_mapd__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only exact matches remain -> 0.
    sim, obs = arr(1, -2, 3, 4), arr(1, 2, 3, 0)
    assert he.mapd(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


# ---------------------------------------------------------------------------------------
# nse:  1 - sum (S-O)^2 / sum (O-Om)^2
# ---------------------------------------------------------------------------------------

# Squared errors 1, 0, 0, 0, 1 -> 2. NSE_OBS deviations -2..2 -> 10.
NSE_SIM = arr(2, 2, 3, 4, 4)
NSE_OBS = arr(1, 2, 3, 4, 5)


def test_nse__hand_worked_value():
    # Source: formula. 1 - 2/10.
    assert he.nse(NSE_SIM, NSE_OBS) == close(0.8)


def test_nse__divides_by_the_observed_variance():
    # Source: formula with the arrays swapped. Deviations -1, -1, 0, 1, 1 -> 1 - 2/4.
    assert he.nse(NSE_OBS, NSE_SIM) == close(0.5)


def test_nse__perfect_match_is_one():
    # Source: formula, 1 - 0; the optimum in Nash & Sutcliffe (1970).
    assert he.nse(NSE_OBS, NSE_OBS.copy()) == close(1.0)


def test_nse__predicting_the_observed_mean_is_zero():
    # Source: identity: with S = mean(O) both sums are equal, so 1 - 1. This is the "naive
    # prediction" benchmark in the docstring note and in Nash & Sutcliffe (1970).
    assert he.nse(arr(3, 3, 3, 3, 3), NSE_OBS) == close(0.0)


def test_nse__worse_than_the_mean_is_negative():
    # Source: formula. Reversed series: errors 4, 2, 0, -2, -4 -> 1 - 40/10.
    assert he.nse(NSE_OBS[::-1], NSE_OBS) == close(-3.0)


def test_nse__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. The pairs that remain are NSE_SIM and NSE_OBS.
    sim, obs = arr(2, nan, 2, 3, 70, 4, 4), arr(1, 80, 2, 3, inf, 4, 5)
    assert he.nse(sim, obs) == close(0.8)


def test_nse__replace_nan_uses_the_given_value():
    # Source: parameter docs. NaN -> 8 gives a squared error of 25: 1 - (2 + 25)/10.
    assert he.nse(arr(2, 2, nan, 4, 4), NSE_OBS, replace_nan=8) == close(-1.7)


def test_nse__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. The pairs that remain are NSE_SIM and NSE_OBS.
    sim, obs = arr(2, -6, 2, 3, 70, 4, 4), arr(1, 80, 2, 3, 0, 4, 5)
    assert he.nse(sim, obs, remove_neg=True, remove_zero=True) == close(0.8)


# ---------------------------------------------------------------------------------------
# h1_mhe:  H1 = (S-O)/O, averaged
# ---------------------------------------------------------------------------------------


def test_h1_mhe__hand_worked_value():
    # Source: formula. 1, -1/2, 2 -> 5/6.
    assert he.h1_mhe(SIM, OBS) == close(5 / 6)


def test_h1_mhe__divides_by_the_observed_value():
    # Source: formula with the arrays swapped. -1/2, 1, -2/3 -> -1/18.
    assert he.h1_mhe(OBS, SIM) == close(-1 / 18)


def test_h1_mhe__constant_relative_bias():
    # Source: identity: S = 0.9 O makes every H1 equal to -0.1.
    assert he.h1_mhe(0.9 * OBS, OBS) == close(-0.1)


def test_h1_mhe__does_not_depend_on_units():
    # Source: TVV 1985 (unit independence); the factor 100 cancels in the formula.
    assert he.h1_mhe(100 * SIM, 100 * OBS) == close(5 / 6)


def test_h1_mhe__perfect_match_is_zero():
    # Source: formula.
    assert he.h1_mhe(OBS, OBS.copy()) == close(0.0)


def test_h1_mhe__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Remaining H1 values 1/2 and 0 -> 1/4.
    assert he.h1_mhe(arr(3, nan, 8, 4), arr(2, 5, inf, 4)) == close(0.25)


def test_h1_mhe__replace_inf_uses_the_given_value():
    # Source: parameter docs. inf -> 4: H1 values 1/2 and 1 -> 3/4.
    assert he.h1_mhe(arr(3, inf), arr(2, 2), replace_inf=4) == close(0.75)


def test_h1_mhe__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only (3,2) remains -> 1/2.
    sim, obs = arr(3, -4, 5), arr(2, 1, 0)
    assert he.h1_mhe(sim, obs, remove_neg=True, remove_zero=True) == close(0.5)


# ---------------------------------------------------------------------------------------
# H7 = (S-O) / min(O_i, S_i), taken pair by pair.
# For SIM and OBS: 1/1, -4/4, 6/3 = 1, -1, 2.
# ---------------------------------------------------------------------------------------


def test_h7_mhe__hand_worked_value():
    # Source: formula. (1 - 1 + 2)/3.
    assert he.h7_mhe(SIM, OBS) == close(2 / 3)


def test_h7_mhe__swapping_arguments_flips_the_sign():
    # Source: TVV 1985 (symmetry); min(O,S) is symmetric, so only S-O changes sign.
    assert he.h7_mhe(OBS, SIM) == close(-2 / 3)


def test_h7_mhe__single_pair_divides_by_the_smaller_value():
    # Source: formula. (3-2)/min(2,3) = 1/2.
    assert he.h7_mhe(arr(3), arr(2)) == close(0.5)


def test_h7_mhe__perfect_match_is_zero():
    # Source: formula.
    assert he.h7_mhe(OBS, OBS.copy()) == close(0.0)


def test_h7_mhe__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Only exact matches remain -> 0.
    assert he.h7_mhe(arr(1, nan, 3, inf), arr(1, 2, 3, 4)) == close(0.0)


def test_h7_mhe__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only exact matches remain -> 0.
    sim, obs = arr(1, -2, 3, 4), arr(1, 2, 3, 0)
    assert he.h7_mhe(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


def test_h7_mahe__hand_worked_value():
    # Source: formula. (1 + 1 + 2)/3.
    assert he.h7_mahe(SIM, OBS) == close(4 / 3)


def test_h7_mahe__over_and_under_prediction_count_equally():
    # Source: TVV 1985 (symmetry). |3-2|/2 = |2-3|/2 = 1/2, so the mean is 1/2.
    assert he.h7_mahe(arr(3, 2), arr(2, 3)) == close(0.5)


def test_h7_mahe__perfect_match_is_zero():
    # Source: formula.
    assert he.h7_mahe(OBS, OBS.copy()) == close(0.0)


def test_h7_mahe__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Only exact matches remain -> 0.
    assert he.h7_mahe(arr(1, nan, 3, 4), arr(1, 2, 3, inf)) == close(0.0)


def test_h7_mahe__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only exact matches remain -> 0.
    sim, obs = arr(1, -2, 3, 4), arr(1, 2, 3, 0)
    assert he.h7_mahe(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


def test_h7_rmshe__hand_worked_value():
    # Source: formula. sqrt((1 + 1 + 4)/3) = sqrt(2).
    assert he.h7_rmshe(SIM, OBS) == close(sqrt(2))


def test_h7_rmshe__swapping_arguments_keeps_the_value():
    # Source: TVV 1985 (symmetry): H7 only changes sign, and it is squared here.
    assert he.h7_rmshe(OBS, SIM) == close(sqrt(2))


def test_h7_rmshe__perfect_match_is_zero():
    # Source: formula.
    assert he.h7_rmshe(OBS, OBS.copy()) == close(0.0)


def test_h7_rmshe__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Only exact matches remain -> 0.
    assert he.h7_rmshe(arr(1, 2, 3, inf), arr(1, nan, 3, 4)) == close(0.0)


def test_h7_rmshe__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only exact matches remain -> 0.
    sim, obs = arr(1, -2, 3, 4), arr(1, 2, 3, 0)
    assert he.h7_rmshe(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


# ---------------------------------------------------------------------------------------
# H8 = (S-O) / max(O_i, S_i), taken pair by pair.
# For SIM and OBS: 1/2, -4/8, 6/9 = 1/2, -1/2, 2/3.
# ---------------------------------------------------------------------------------------


def test_h8_mhe__hand_worked_value():
    # Source: formula. (1/2 - 1/2 + 2/3)/3.
    assert he.h8_mhe(SIM, OBS) == close(2 / 9)


def test_h8_mhe__swapping_arguments_flips_the_sign():
    # Source: TVV 1985 (symmetry); max(O,S) is symmetric, so only S-O changes sign.
    assert he.h8_mhe(OBS, SIM) == close(-2 / 9)


def test_h8_mhe__single_pair_divides_by_the_larger_value():
    # Source: formula. (2-3)/max(3,2) = -1/3.
    assert he.h8_mhe(arr(2), arr(3)) == close(-1 / 3)


def test_h8_mhe__perfect_match_is_zero():
    # Source: formula.
    assert he.h8_mhe(OBS, OBS.copy()) == close(0.0)


def test_h8_mhe__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Only exact matches remain -> 0.
    assert he.h8_mhe(arr(1, nan, 3, inf), arr(1, 2, 3, 4)) == close(0.0)


def test_h8_mhe__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only exact matches remain -> 0.
    sim, obs = arr(1, -2, 3, 4), arr(1, 2, 3, 0)
    assert he.h8_mhe(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


def test_h8_mahe__hand_worked_value():
    # Source: formula. (1/2 + 1/2 + 2/3)/3.
    assert he.h8_mahe(SIM, OBS) == close(5 / 9)


def test_h8_mahe__over_and_under_prediction_count_equally():
    # Source: TVV 1985 (symmetry). |3-2|/3 = |2-3|/3 = 1/3, so the mean is 1/3.
    assert he.h8_mahe(arr(3, 2), arr(2, 3)) == close(1 / 3)


def test_h8_mahe__perfect_match_is_zero():
    # Source: formula.
    assert he.h8_mahe(OBS, OBS.copy()) == close(0.0)


def test_h8_mahe__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Only exact matches remain -> 0.
    assert he.h8_mahe(arr(1, nan, 3, 4), arr(1, 2, 3, inf)) == close(0.0)


def test_h8_mahe__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only exact matches remain -> 0.
    sim, obs = arr(1, -2, 3, 4), arr(1, 2, 3, 0)
    assert he.h8_mahe(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


def test_h8_rmshe__hand_worked_value():
    # Source: formula. sqrt((1/4 + 1/4 + 4/9)/3) = sqrt(17/54).
    assert he.h8_rmshe(SIM, OBS) == close(sqrt(17 / 54))


def test_h8_rmshe__swapping_arguments_keeps_the_value():
    # Source: TVV 1985 (symmetry): H8 only changes sign, and it is squared here.
    assert he.h8_rmshe(OBS, SIM) == close(sqrt(17 / 54))


def test_h8_rmshe__perfect_match_is_zero():
    # Source: formula.
    assert he.h8_rmshe(OBS, OBS.copy()) == close(0.0)


def test_h8_rmshe__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Only exact matches remain -> 0.
    assert he.h8_rmshe(arr(1, 2, 3, inf), arr(1, nan, 3, 4)) == close(0.0)


def test_h8_rmshe__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only exact matches remain -> 0.
    sim, obs = arr(1, -2, 3, 4), arr(1, 2, 3, 0)
    assert he.h8_rmshe(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


# ---------------------------------------------------------------------------------------
# H10 = ln(S/O).  For SIM and OBS: ln 2, -ln 2, ln 3.
# ---------------------------------------------------------------------------------------


def test_h10_mhe__hand_worked_value():
    # Source: formula. (ln 2 - ln 2 + ln 3)/3.
    assert he.h10_mhe(SIM, OBS) == close(log(3) / 3)


def test_h10_mhe__swapping_arguments_flips_the_sign():
    # Source: TVV 1985 (symmetry); ln(O/S) = -ln(S/O).
    assert he.h10_mhe(OBS, SIM) == close(-log(3) / 3)


def test_h10_mhe__does_not_depend_on_units():
    # Source: TVV 1985 (unit independence); ln(kS/kO) = ln(S/O), k = 100.
    assert he.h10_mhe(100 * SIM, 100 * OBS) == close(log(3) / 3)


def test_h10_mhe__reciprocal_errors_cancel():
    # Source: identity ln(2) + ln(1/2) = 0.
    assert he.h10_mhe(arr(2, 1), arr(1, 2)) == close(0.0)


def test_h10_mhe__replace_nan_uses_the_given_value():
    # Source: parameter docs. With NaN -> 1 the terms are ln(2) and ln(1/2), sum 0.
    # Dropping the pair instead would leave ln(2).
    assert he.h10_mhe(arr(2, nan), arr(1, 2), replace_nan=1) == close(0.0)


def test_h10_mhe__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Only exact matches remain -> 0.
    assert he.h10_mhe(arr(1, nan, 3, inf), arr(1, 2, 3, 4)) == close(0.0)


def test_h10_mhe__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only exact matches remain -> 0.
    sim, obs = arr(1, -0.5, 3, 4), arr(1, 2, 3, 0)
    assert he.h10_mhe(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


def test_h10_mahe__hand_worked_value():
    # Source: formula. (ln 2 + ln 2 + ln 3)/3 = ln(12)/3.
    assert he.h10_mahe(SIM, OBS) == close(log(12) / 3)


def test_h10_mahe__over_and_under_prediction_count_equally():
    # Source: TVV 1985 (symmetry). |ln 2| = |ln 1/2| = ln 2.
    assert he.h10_mahe(arr(2, 1), arr(1, 2)) == close(log(2))


def test_h10_mahe__perfect_match_is_zero():
    # Source: formula.
    assert he.h10_mahe(OBS, OBS.copy()) == close(0.0)


def test_h10_mahe__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Only exact matches remain -> 0.
    assert he.h10_mahe(arr(1, nan, 3, 4), arr(1, 2, 3, inf)) == close(0.0)


def test_h10_mahe__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only exact matches remain -> 0.
    sim, obs = arr(1, -0.5, 3, 4), arr(1, 2, 3, 0)
    assert he.h10_mahe(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


def test_h10_rmshe__hand_worked_value():
    # Source: formula. H10 values 1 and -2 -> sqrt(5/2).
    assert he.h10_rmshe(arr(e, e**-2), arr(1, 1)) == close(sqrt(2.5))


def test_h10_rmshe__constant_ratio_gives_its_log():
    # Source: identity: S = O/5 makes every H10 equal to -ln 5, so the root mean square is ln 5.
    assert he.h10_rmshe(OBS / 5, OBS) == close(log(5))


def test_h10_rmshe__perfect_match_is_zero():
    # Source: formula.
    assert he.h10_rmshe(OBS, OBS.copy()) == close(0.0)


def test_h10_rmshe__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Only exact matches remain -> 0.
    assert he.h10_rmshe(arr(1, 2, 3, inf), arr(1, nan, 3, 4)) == close(0.0)


def test_h10_rmshe__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Only exact matches remain -> 0.
    sim, obs = arr(1, -0.5, 3, 4), arr(1, 2, 3, 0)
    assert he.h10_rmshe(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)


# ---------------------------------------------------------------------------------------
# mean_var:  var(ln O_1, ..., ln O_n) - var(ln S_1, ..., ln S_n)
#
# The docstring does not say whether var divides by n or n-1, so no test depends on it.
# ---------------------------------------------------------------------------------------


def test_mean_var__constant_simulation_leaves_the_observed_variance():
    # Source: formula. var(ln S) = 0, and ln O = 0, 2 has variance 1 (n) or 2 (n-1).
    result = he.mean_var(arr(1, 1), arr(1, e**2))
    assert result == close(1.0) or result == close(2.0)


def test_mean_var__constant_observation_gives_a_negative_value():
    # Source: formula. var(ln O) = 0, so the result is -var(ln S): -1 (n) or -2 (n-1).
    result = he.mean_var(arr(1, e**2), arr(1, 1))
    assert result == close(-1.0) or result == close(-2.0)


def test_mean_var__ignores_the_order_of_the_values():
    # Source: identity: a variance does not depend on order, so a reordered copy gives 0.
    assert he.mean_var(arr(9, 1, 4), arr(1, 4, 9)) == close(0.0)


def test_mean_var__constant_factor_has_no_effect():
    # Source: identity var(ln(2 O)) = var(ln 2 + ln O) = var(ln O), so the result is 0.
    assert he.mean_var(2 * OBS, OBS) == close(0.0)


def test_mean_var__identical_series_give_zero():
    # Source: formula, equal variances.
    assert he.mean_var(OBS, OBS.copy()) == close(0.0)


def test_mean_var__two_constant_series_give_zero():
    # Source: formula, 0 - 0; the two levels differ but neither series varies.
    assert he.mean_var(arr(2, 2, 2), arr(5, 5, 5)) == close(0.0)


def test_mean_var__nan_and_inf_pairs_are_dropped():
    # Source: parameter docs. Identical series remain -> 0.
    assert he.mean_var(arr(1, nan, 3, 9, inf), arr(1, 2, 3, 9, 4)) == close(0.0)


def test_mean_var__remove_neg_and_remove_zero_drop_pairs():
    # Source: parameter docs. Identical series remain -> 0.
    sim, obs = arr(1, -0.5, 3, 9, 4), arr(1, 2, 3, 9, 0)
    assert he.mean_var(sim, obs, remove_neg=True, remove_zero=True) == close(0.0)
