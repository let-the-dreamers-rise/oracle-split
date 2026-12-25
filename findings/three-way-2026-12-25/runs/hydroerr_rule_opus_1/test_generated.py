"""Unit tests for twenty metrics in HydroErr/HydroErr.py.

Where the expected values come from
-----------------------------------
Every expected value is worked out by hand from the formula in the function's docstring, from a
paper that docstring cites, or from a mathematical identity. The source is named in a comment.

* The outputs printed in the docstrings' "Examples" sections are NOT used. They look like pasted
  program output, and for many functions they contradict the formula in the same docstring.
* Where code and documentation disagree, the test follows the documentation and fails.
* Relation tests (symmetry, unit invariance, treatment of missing values) compare two calls. What
  they check is the relation, which comes from the documentation or from algebra. They stay
  meaningful even if the metric itself is wrong, so they separate the two kinds of fault.

Short names used in comments
----------------------------
"TVV 1985"      Tornqvist, Vartia & Vartia (1985), How Should Relative Changes Be Measured?
"ME 1989"       Murphy & Epstein (1989), Skill Scores and Correlation Coefficients...
"NS 1970"       Nash & Sutcliffe (1970), River flow forecasting through conceptual models.
"WM 2005"       Willmott & Matsuura (2005), Advantages of the MAE over the RMSE...
"Parameters"    The docstring's description of replace_nan, replace_inf, remove_neg, remove_zero.
"""

import math

import numpy as np
import pytest

import HydroErr.HydroErr as he

NAN = float("nan")
INF = float("inf")


def arr(*values):
    return np.array(values, dtype=float)


def close(expected):
    return pytest.approx(expected, rel=1e-9, abs=1e-12)


# Ordinary positive data for the relation tests. No pair is equal, the ratios S/O are all
# different, and some errors are positive and some negative.
SIM = arr(2.0, 3.0, 5.0, 7.5)
OBS = arr(1.0, 4.0, 6.0, 5.0)


# The four checks below state the "Parameters" section, which is the same for every metric.


def check_missing_pairs_are_dropped(metric):
    """Parameters: with no replacement given, a NaN or Inf in either array removes the pair."""
    clean = metric(SIM, OBS)
    assert np.isfinite(clean)
    for bad in (NAN, INF, -INF):
        sim = arr(2.0, bad, 3.0, 5.0, 9.0, 7.5)  # bad value in sim, partner 8 must go too
        obs = arr(1.0, 8.0, 4.0, 6.0, bad, 5.0)  # bad value in obs, partner 9 must go too
        assert metric(sim, obs) == close(clean), f"pairs containing {bad} were not dropped"


def check_nan_is_replaced(metric):
    """Parameters: replace_nan is the value that takes the place of NaN in either array."""
    clean = metric(SIM, OBS)
    assert np.isfinite(clean)
    # SIM[1] is 3 and OBS[2] is 6, so putting those numbers back restores the clean data.
    assert metric(arr(2.0, NAN, 5.0, 7.5), OBS, replace_nan=3.0) == close(clean)
    assert metric(SIM, arr(1.0, 4.0, NAN, 5.0), replace_nan=6.0) == close(clean)


def check_inf_is_replaced(metric):
    """Parameters: replace_inf is the value that takes the place of Inf in either array."""
    clean = metric(SIM, OBS)
    assert np.isfinite(clean)
    assert metric(arr(2.0, INF, 5.0, 7.5), OBS, replace_inf=3.0) == close(clean)
    assert metric(SIM, arr(1.0, 4.0, INF, 5.0), replace_inf=6.0) == close(clean)


def check_negative_and_zero_pairs_are_dropped(metric):
    """Parameters: remove_neg / remove_zero remove the pair if either member is negative / zero."""
    clean = metric(SIM, OBS)
    assert np.isfinite(clean)
    sim = arr(2.0, -8.0, 3.0, 5.0, 9.0, 7.5)
    obs = arr(1.0, 8.0, 4.0, 6.0, -9.0, 5.0)
    assert metric(sim, obs, remove_neg=True) == close(clean), "remove_neg"
    sim = arr(2.0, 0.0, 3.0, 5.0, 9.0, 7.5)
    obs = arr(1.0, 8.0, 4.0, 6.0, 0.0, 5.0)
    assert metric(sim, obs, remove_zero=True) == close(clean), "remove_zero"


# ------------------------------------------------------------------------------------------ acc
# Formula: ACC = (1/n) * sum((S - mean S)(O - mean O)) / (sigma_o * sigma_s)
# The docstring does not say which sigma is meant. Its Range settles it: ACC reaches 1 and -1 for
# perfect correlation, which with the factor 1/n is only true of the population sigma (divide by
# n). ME 1989 also treats the ACC as a correlation coefficient.


def test_acc__perfect_positive_correlation_is_one():
    # Source: documented range, "1 indicates perfect correlation". S = 2*O + 1.
    assert he.acc(arr(3, 5, 9, 15), arr(1, 2, 4, 7)) == close(1.0)


def test_acc__perfect_negative_correlation_is_minus_one():
    # Source: documented range, "-1 indicates perfect negative correlation". S = 10 - O.
    assert he.acc(arr(9, 8, 6, 3), arr(1, 2, 4, 7)) == close(-1.0)


def test_acc__hand_computed_value():
    # Source: formula. Deviations S: -1.5 .5 -.5 1.5, O: -1.5 -.5 .5 1.5. Sum of products = 4,
    # each sum of squares = 5, sigma^2 = 5/4, so ACC = (4/4) / (5/4) = 0.8.
    assert he.acc(arr(1, 3, 2, 4), arr(1, 2, 3, 4)) == close(0.8)


def test_acc__orthogonal_anomalies_give_zero():
    # Source: formula. Deviations S: 1 -1 -1 1, O: -1.5 -.5 .5 1.5. The products sum to 0.
    assert he.acc(arr(2, 0, 0, 2), arr(1, 2, 3, 4)) == close(0.0)


def test_acc__unchanged_by_shift_and_positive_scale():
    # Source: identity. Shifts cancel in the anomalies and scale cancels against sigma.
    assert he.acc(3 * SIM + 7, 0.5 * OBS - 2) == close(he.acc(SIM, OBS))


def test_acc__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.acc)


def test_acc__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.acc)


def test_acc__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.acc)


def test_acc__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.acc)


# ------------------------------------------------------------------------------------ pearson_r
# Formula: r = sum((O - mean O)(S - mean S)) / (sqrt(sum (O - mean O)^2) sqrt(sum (S - mean S)^2))


def test_pearson_r__perfect_positive_correlation_is_one():
    # Source: documented range, "1 indicates perfect positive correlation". S = 2*O + 1.
    assert he.pearson_r(arr(3, 5, 9, 15), arr(1, 2, 4, 7)) == close(1.0)


def test_pearson_r__perfect_negative_correlation_is_minus_one():
    # Source: documented range, "-1 indicates perfect negative correlation". S = 10 - O.
    assert he.pearson_r(arr(9, 8, 6, 3), arr(1, 2, 4, 7)) == close(-1.0)


def test_pearson_r__hand_computed_value():
    # Source: formula. Sum of products = 4, each sum of squares = 5, so r = 4/5.
    assert he.pearson_r(arr(1, 3, 2, 4), arr(1, 2, 3, 4)) == close(0.8)


def test_pearson_r__hand_computed_value_with_unequal_spread():
    # Source: formula. O = 0 0 3 (mean 1, SS 6), S = 0 3 3 (mean 2, SS 6),
    # products (-1)(-2) + (-1)(1) + (2)(1) = 3, so r = 3/6.
    assert he.pearson_r(arr(0, 3, 3), arr(0, 0, 3)) == close(0.5)


def test_pearson_r__orthogonal_deviations_give_zero():
    # Source: formula. Deviations S: 1 -1 -1 1, O: -1.5 -.5 .5 1.5. The products sum to 0.
    assert he.pearson_r(arr(2, 0, 0, 2), arr(1, 2, 3, 4)) == close(0.0)


def test_pearson_r__symmetric_in_its_arguments():
    # Source: identity. Swapping S and O leaves the formula unchanged.
    assert he.pearson_r(SIM, OBS) == close(he.pearson_r(OBS, SIM))


def test_pearson_r__negative_scale_only_flips_the_sign():
    # Source: identity. r(-2S + 5, O) = -r(S, O).
    assert he.pearson_r(-2 * SIM + 5, OBS) == close(-he.pearson_r(SIM, OBS))


def test_pearson_r__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.pearson_r)


def test_pearson_r__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.pearson_r)


def test_pearson_r__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.pearson_r)


def test_pearson_r__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.pearson_r)


# ----------------------------------------------------------------------------------------- rmse
# Formula: RMSE = sqrt((1/n) * sum((S - O)^2))


def test_rmse__zero_for_a_perfect_match():
    # Source: formula. Every S - O is 0.
    assert he.rmse(OBS, OBS) == close(0.0)


def test_rmse__hand_computed_value():
    # Source: formula. Errors 1 and 7, so sqrt((1 + 49)/2) = 5.
    assert he.rmse(arr(3, 12), arr(2, 5)) == close(5.0)


def test_rmse__constant_error_gives_its_magnitude():
    # Source: formula. Every error is -3, so sqrt(9) = 3.
    assert he.rmse(OBS - 3, OBS) == close(3.0)


def test_rmse__opposite_errors_do_not_cancel():
    # Source: documented note, "Random errors do not cancel", and formula. Errors 2 -2 2 -2.
    assert he.rmse(arr(3, 0, 5, 2), arr(1, 2, 3, 4)) == close(2.0)


def test_rmse__symmetric_in_its_arguments():
    # Source: identity. (S - O)^2 = (O - S)^2.
    assert he.rmse(SIM, OBS) == close(he.rmse(OBS, SIM))


def test_rmse__scales_with_the_data():
    # Source: identity. RMSE(cS, cO) = |c| RMSE(S, O), here with c = -4 and RMSE = 5.
    assert he.rmse(-4 * arr(3, 12), -4 * arr(2, 5)) == close(20.0)


def test_rmse__between_mean_and_largest_absolute_error():
    # Source: WM 2005, MAE <= RMSE <= sqrt(n) * MAE. Absolute errors 1 1 1 2.5 give MAE 1.375.
    assert 1.375 <= he.rmse(SIM, OBS) <= 2 * 1.375


def test_rmse__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.rmse)


def test_rmse__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.rmse)


def test_rmse__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.rmse)


def test_rmse__replace_nan_alone_still_drops_inf_pairs():
    # Source: Parameters, "If None, when an inf value is found ... removed". Only replace_nan is
    # given. NaN becomes 5 (error 3), the Inf pair goes, error 4 stays: sqrt((9 + 16)/2).
    result = he.rmse(arr(NAN, INF, 9), arr(2, 1, 5), replace_nan=5.0)
    assert result == close(math.sqrt(12.5))


def test_rmse__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.rmse)


# ------------------------------------------------------------------------------------------ nse
# Formula: NSE = 1 - sum((S - O)^2) / sum((O - mean O)^2)


def test_nse__perfect_match_is_one():
    # Source: formula and NS 1970. The numerator is 0.
    assert he.nse(OBS, OBS) == close(1.0)


def test_nse__predicting_the_observed_mean_is_zero():
    # Source: documented note (the benchmark is the average value) and NS 1970. S = mean O = 4.
    assert he.nse(arr(4, 4, 4, 4), arr(1, 4, 6, 5)) == close(0.0)


def test_nse__hand_computed_value():
    # Source: formula. Squared errors sum to 2, sum((O - 2.5)^2) = 5, so 1 - 2/5.
    assert he.nse(arr(1, 3, 2, 4), arr(1, 2, 3, 4)) == close(0.6)


def test_nse__negative_when_worse_than_the_mean():
    # Source: formula. S is O reversed: errors 3 1 -1 -3 give 20, and 1 - 20/5 = -3.
    assert he.nse(arr(4, 3, 2, 1), arr(1, 2, 3, 4)) == close(-3.0)


def test_nse__denominator_uses_the_observed_data():
    # Source: formula. The squared error is 4 both ways. With O = 0 2 the denominator is 2, so
    # NSE = -1. With O = 0 4 it is 8, so NSE = 0.5.
    assert he.nse(arr(0, 4), arr(0, 2)) == close(-1.0)
    assert he.nse(arr(0, 2), arr(0, 4)) == close(0.5)


def test_nse__unchanged_by_a_common_shift_and_scale():
    # Source: identity. Both sums are free of shifts and scale by c^2.
    assert he.nse(-3 * SIM + 8, -3 * OBS + 8) == close(he.nse(SIM, OBS))


def test_nse__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.nse)


def test_nse__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.nse)


def test_nse__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.nse)


def test_nse__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.nse)


# ----------------------------------------------------------------------------------------- mape
# Formula: MAPE = (100% / n) * sum(|(S - O) / O|)


def test_mape__zero_for_a_perfect_match():
    # Source: documented range, "0% indicates perfect correlation".
    assert he.mape(OBS, OBS) == close(0.0)


def test_mape__hand_computed_value_in_percent():
    # Source: formula. Relative errors 10%, 25%, 40%, mean 25%.
    assert he.mape(arr(110, 150, 7), arr(100, 200, 5)) == close(25.0)


def test_mape__each_pair_weighs_the_same():
    # Source: formula. Relative errors 100% (1 -> 2) and 0% (100 -> 100), mean 50%.
    assert he.mape(arr(2, 100), arr(1, 100)) == close(50.0)


def test_mape__relative_to_the_observed_data():
    # Source: formula. 2 against 1 is off by 100%, 1 against 2 by 50%.
    assert he.mape(arr(2), arr(1)) == close(100.0)
    assert he.mape(arr(1), arr(2)) == close(50.0)


def test_mape__negative_observations_count_as_positive_error():
    # Source: formula, absolute value of the whole ratio. |1/-2| = 50%, |-1/2| = 50%.
    assert he.mape(arr(-1, 1), arr(-2, 2)) == close(50.0)


def test_mape__unchanged_by_a_change_of_units():
    # Source: identity. A common factor cancels in (S - O)/O.
    assert he.mape(1000 * SIM, 1000 * OBS) == close(he.mape(SIM, OBS))


def test_mape__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.mape)


def test_mape__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.mape)


def test_mape__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.mape)


def test_mape__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.mape)


# ----------------------------------------------------------------------------------------- mapd
# Formula: MAPD = 100% * sum(|S - O|) / sum(|O|)
# Read as a percentage, exactly as for MAPE, whose formula carries the same "100%".


def test_mapd__zero_for_a_perfect_match():
    # Source: formula. The numerator is 0.
    assert he.mapd(OBS, OBS) == close(0.0)


def test_mapd__hand_computed_value_in_percent():
    # Source: formula. Absolute errors 10 + 50 + 0 = 60, observations 100 + 200 + 100 = 400.
    assert he.mapd(arr(110, 150, 100), arr(100, 200, 100)) == close(15.0)


def test_mapd__uses_absolute_observations():
    # Source: formula. Absolute errors 1 + 1 = 2, |O| = 2 + 2 = 4. A plain sum of O would be 0.
    assert he.mapd(arr(-1, 3), arr(-2, 2)) == close(50.0)


def test_mapd__error_ratio_does_not_depend_on_which_pair_is_off():
    # Source: identity. Only the total error matters, so an error of 1 on the small observation
    # and an error of 1 on the large one give the same MAPD (this is not true of MAPE).
    assert he.mapd(arr(2, 100), arr(1, 100)) == close(he.mapd(arr(1, 101), arr(1, 100)))


def test_mapd__proportional_to_the_error():
    # Source: identity. O fixed, all errors tripled, so MAPD triples.
    assert he.mapd(OBS + 3 * (SIM - OBS), OBS) == close(3 * he.mapd(SIM, OBS))


def test_mapd__unchanged_by_a_change_of_units():
    # Source: identity. A common factor cancels.
    assert he.mapd(1000 * SIM, 1000 * OBS) == close(he.mapd(SIM, OBS))


def test_mapd__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.mapd)


def test_mapd__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.mapd)


def test_mapd__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.mapd)


def test_mapd__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.mapd)


# ------------------------------------------------------------------------------------------ mle
# Formula: MLE = (1/n) * sum(ln(S / O))
# In the log tests S = O * exp(k), so that ln(S/O) = k exactly.


def test_mle__zero_for_a_perfect_match():
    # Source: formula. ln 1 = 0.
    assert he.mle(OBS, OBS) == close(0.0)


def test_mle__hand_computed_value():
    # Source: formula. Log ratios 1, -2, 4, mean 1.
    obs = arr(1, 2, 3)
    assert he.mle(obs * np.exp(arr(1, -2, 4)), obs) == close(1.0)


def test_mle__doubling_gives_ln_two():
    # Source: formula. Every S/O is 2.
    assert he.mle(2 * OBS, OBS) == close(math.log(2))


def test_mle__equal_and_opposite_ratios_cancel():
    # Source: formula. ln 2 + ln(1/2) = 0.
    assert he.mle(arr(2, 5), arr(1, 10)) == close(0.0)


def test_mle__swapping_the_arguments_flips_the_sign():
    # Source: TVV 1985, the log change is symmetric. ln(S/O) = -ln(O/S).
    assert he.mle(SIM, OBS) == close(-he.mle(OBS, SIM))


def test_mle__unchanged_by_a_change_of_units():
    # Source: TVV 1985, relative changes do not depend on the unit. (cS)/(cO) = S/O.
    assert he.mle(1000 * SIM, 1000 * OBS) == close(he.mle(SIM, OBS))


def test_mle__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.mle)


def test_mle__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.mle)


def test_mle__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.mle)


def test_mle__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.mle)


# ----------------------------------------------------------------------------------------- male
# Formula: MALE = (1/n) * sum(|ln(S / O)|)


def test_male__zero_for_a_perfect_match():
    # Source: formula. ln 1 = 0.
    assert he.male(OBS, OBS) == close(0.0)


def test_male__hand_computed_value():
    # Source: formula. Log ratios 1, -2, 6, absolute mean 3.
    obs = arr(1, 2, 3)
    assert he.male(obs * np.exp(arr(1, -2, 6)), obs) == close(3.0)


def test_male__opposite_ratios_do_not_cancel():
    # Source: formula. |ln 2| and |ln(1/2)| are both ln 2.
    assert he.male(arr(2, 5), arr(1, 10)) == close(math.log(2))


def test_male__symmetric_in_its_arguments():
    # Source: TVV 1985. |ln(S/O)| = |ln(O/S)|.
    assert he.male(SIM, OBS) == close(he.male(OBS, SIM))


def test_male__unchanged_by_a_change_of_units():
    # Source: TVV 1985. (cS)/(cO) = S/O.
    assert he.male(1000 * SIM, 1000 * OBS) == close(he.male(SIM, OBS))


def test_male__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.male)


def test_male__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.male)


def test_male__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.male)


def test_male__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.male)


# ----------------------------------------------------------------------------------------- msle
# Formula: MSLE = (1/n) * sum(ln(S / O)^2)


def test_msle__zero_for_a_perfect_match():
    # Source: formula. ln 1 = 0.
    assert he.msle(OBS, OBS) == close(0.0)


def test_msle__hand_computed_value():
    # Source: formula. Log ratios 1, -2, 4, squares 1 + 4 + 16 = 21, mean 7.
    obs = arr(1, 2, 3)
    assert he.msle(obs * np.exp(arr(1, -2, 4)), obs) == close(7.0)


def test_msle__opposite_ratios_do_not_cancel():
    # Source: formula. (ln 2)^2 and (-ln 2)^2 are equal.
    assert he.msle(arr(2, 5), arr(1, 10)) == close(math.log(2) ** 2)


def test_msle__symmetric_in_its_arguments():
    # Source: TVV 1985. ln(S/O)^2 = ln(O/S)^2.
    assert he.msle(SIM, OBS) == close(he.msle(OBS, SIM))


def test_msle__unchanged_by_a_change_of_units():
    # Source: TVV 1985. (cS)/(cO) = S/O.
    assert he.msle(1000 * SIM, 1000 * OBS) == close(he.msle(SIM, OBS))


def test_msle__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.msle)


def test_msle__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.msle)


def test_msle__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.msle)


def test_msle__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.msle)


# --------------------------------------------------------------------------------------- h1_mhe
# Formula: H1 = (S - O) / O, averaged with its sign.


def test_h1_mhe__zero_for_a_perfect_match():
    # Source: formula. Every S - O is 0.
    assert he.h1_mhe(OBS, OBS) == close(0.0)


def test_h1_mhe__hand_computed_value():
    # Source: formula. (2-1)/1 = 1 and (3-4)/4 = -0.25, mean 0.375.
    assert he.h1_mhe(arr(2, 3), arr(1, 4)) == close(0.375)


def test_h1_mhe__is_a_fraction_with_a_sign():
    # Source: formula. 20% too high everywhere is 0.2, 20% too low is -0.2.
    assert he.h1_mhe(1.2 * OBS, OBS) == close(0.2)
    assert he.h1_mhe(0.8 * OBS, OBS) == close(-0.2)


def test_h1_mhe__not_symmetric_in_its_arguments():
    # Source: TVV 1985, the ordinary relative change depends on the base. 1 -> 2 is +1,
    # 2 -> 1 is -0.5.
    assert he.h1_mhe(arr(2), arr(1)) == close(1.0)
    assert he.h1_mhe(arr(1), arr(2)) == close(-0.5)


def test_h1_mhe__unchanged_by_a_change_of_units():
    # Source: TVV 1985. A common factor cancels in (S - O)/O.
    assert he.h1_mhe(1000 * SIM, 1000 * OBS) == close(he.h1_mhe(SIM, OBS))


def test_h1_mhe__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.h1_mhe)


def test_h1_mhe__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.h1_mhe)


def test_h1_mhe__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.h1_mhe)


def test_h1_mhe__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.h1_mhe)


# ------------------------------------------------------------------------------------------- h7
# Formula: H7 = (S - O) / min(O_i, S_i), the minimum being taken pair by pair.
# Worked data for h7 and h8: S = 2 1 4, O = 1 4 4, so H7 = 1, -3, 0 and H8 = 0.5, -0.75, 0.


def test_h7_mhe__zero_for_a_perfect_match():
    # Source: formula. Every S - O is 0.
    assert he.h7_mhe(OBS, OBS) == close(0.0)


def test_h7_mhe__hand_computed_value():
    # Source: formula. (1 - 3 + 0)/3.
    assert he.h7_mhe(arr(2, 1, 4), arr(1, 4, 4)) == close(-2 / 3)


def test_h7_mhe__single_pair_divides_by_the_smaller_value():
    # Source: formula. (2-1)/1 = 1 and (1-2)/1 = -1.
    assert he.h7_mhe(arr(2), arr(1)) == close(1.0)
    assert he.h7_mhe(arr(1), arr(2)) == close(-1.0)


def test_h7_mhe__swapping_the_arguments_flips_the_sign():
    # Source: TVV 1985 and formula. min(O, S) is symmetric and S - O changes sign.
    assert he.h7_mhe(SIM, OBS) == close(-he.h7_mhe(OBS, SIM))


def test_h7_mhe__unchanged_by_a_change_of_units():
    # Source: TVV 1985. A common factor cancels.
    assert he.h7_mhe(1000 * SIM, 1000 * OBS) == close(he.h7_mhe(SIM, OBS))


def test_h7_mhe__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.h7_mhe)


def test_h7_mhe__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.h7_mhe)


def test_h7_mhe__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.h7_mhe)


def test_h7_mhe__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.h7_mhe)


def test_h7_mahe__zero_for_a_perfect_match():
    # Source: formula. Every S - O is 0.
    assert he.h7_mahe(OBS, OBS) == close(0.0)


def test_h7_mahe__hand_computed_value():
    # Source: formula. (1 + 3 + 0)/3.
    assert he.h7_mahe(arr(2, 1, 4), arr(1, 4, 4)) == close(4 / 3)


def test_h7_mahe__opposite_errors_do_not_cancel():
    # Source: formula. H7 = 1 and -1, absolute mean 1.
    assert he.h7_mahe(arr(2, 5), arr(1, 10)) == close(1.0)


def test_h7_mahe__symmetric_in_its_arguments():
    # Source: identity. |S - O| and min(O, S) are both symmetric.
    assert he.h7_mahe(SIM, OBS) == close(he.h7_mahe(OBS, SIM))


def test_h7_mahe__at_least_the_mean_absolute_log_ratio():
    # Source: identity. ln x <= x - 1 with x = max/min gives |ln(S/O)| <= |H7| for every pair.
    # The ratios max/min of SIM and OBS are 2, 4/3, 6/5 and 3/2.
    bound = (math.log(2) + math.log(4 / 3) + math.log(6 / 5) + math.log(3 / 2)) / 4
    assert he.h7_mahe(SIM, OBS) >= bound


def test_h7_mahe__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.h7_mahe)


def test_h7_mahe__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.h7_mahe)


def test_h7_mahe__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.h7_mahe)


def test_h7_mahe__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.h7_mahe)


def test_h7_rmshe__zero_for_a_perfect_match():
    # Source: formula. Every S - O is 0.
    assert he.h7_rmshe(OBS, OBS) == close(0.0)


def test_h7_rmshe__hand_computed_value():
    # Source: formula. sqrt((1 + 9 + 0)/3).
    assert he.h7_rmshe(arr(2, 1, 4), arr(1, 4, 4)) == close(math.sqrt(10 / 3))


def test_h7_rmshe__opposite_errors_do_not_cancel():
    # Source: formula. H7 = 1 and -1, root mean square 1.
    assert he.h7_rmshe(arr(2, 5), arr(1, 10)) == close(1.0)


def test_h7_rmshe__symmetric_in_its_arguments():
    # Source: identity. (S - O)^2 and min(O, S) are both symmetric.
    assert he.h7_rmshe(SIM, OBS) == close(he.h7_rmshe(OBS, SIM))


def test_h7_rmshe__unchanged_by_a_change_of_units():
    # Source: TVV 1985. A common factor cancels.
    assert he.h7_rmshe(1000 * SIM, 1000 * OBS) == close(he.h7_rmshe(SIM, OBS))


def test_h7_rmshe__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.h7_rmshe)


def test_h7_rmshe__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.h7_rmshe)


def test_h7_rmshe__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.h7_rmshe)


def test_h7_rmshe__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.h7_rmshe)


# ------------------------------------------------------------------------------------------- h8
# Formula: H8 = (S - O) / max(O_i, S_i), the maximum being taken pair by pair.


def test_h8_mhe__zero_for_a_perfect_match():
    # Source: formula. Every S - O is 0.
    assert he.h8_mhe(OBS, OBS) == close(0.0)


def test_h8_mhe__hand_computed_value():
    # Source: formula. (0.5 - 0.75 + 0)/3 = -1/12.
    assert he.h8_mhe(arr(2, 1, 4), arr(1, 4, 4)) == close(-1 / 12)


def test_h8_mhe__single_pair_divides_by_the_larger_value():
    # Source: formula. (2-1)/2 = 0.5 and (1-2)/2 = -0.5.
    assert he.h8_mhe(arr(2), arr(1)) == close(0.5)
    assert he.h8_mhe(arr(1), arr(2)) == close(-0.5)


def test_h8_mhe__swapping_the_arguments_flips_the_sign():
    # Source: TVV 1985 and formula. max(O, S) is symmetric and S - O changes sign.
    assert he.h8_mhe(SIM, OBS) == close(-he.h8_mhe(OBS, SIM))


def test_h8_mhe__unchanged_by_a_change_of_units():
    # Source: TVV 1985. A common factor cancels.
    assert he.h8_mhe(1000 * SIM, 1000 * OBS) == close(he.h8_mhe(SIM, OBS))


def test_h8_mhe__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.h8_mhe)


def test_h8_mhe__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.h8_mhe)


def test_h8_mhe__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.h8_mhe)


def test_h8_mhe__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.h8_mhe)


def test_h8_mahe__zero_for_a_perfect_match():
    # Source: formula. Every S - O is 0.
    assert he.h8_mahe(OBS, OBS) == close(0.0)


def test_h8_mahe__hand_computed_value():
    # Source: formula. (0.5 + 0.75 + 0)/3 = 5/12.
    assert he.h8_mahe(arr(2, 1, 4), arr(1, 4, 4)) == close(5 / 12)


def test_h8_mahe__opposite_errors_do_not_cancel():
    # Source: formula. H8 = 0.5 and -0.5, absolute mean 0.5.
    assert he.h8_mahe(arr(2, 5), arr(1, 10)) == close(0.5)


def test_h8_mahe__symmetric_in_its_arguments():
    # Source: identity. |S - O| and max(O, S) are both symmetric.
    assert he.h8_mahe(SIM, OBS) == close(he.h8_mahe(OBS, SIM))


def test_h8_mahe__below_one_for_positive_data():
    # Source: identity. For positive data |S - O| < max(O, S), however large the error.
    assert 0 < he.h8_mahe(arr(1000, 1), arr(1, 500)) < 1


def test_h8_mahe__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.h8_mahe)


def test_h8_mahe__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.h8_mahe)


def test_h8_mahe__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.h8_mahe)


def test_h8_mahe__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.h8_mahe)


def test_h8_rmshe__zero_for_a_perfect_match():
    # Source: formula. Every S - O is 0.
    assert he.h8_rmshe(OBS, OBS) == close(0.0)


def test_h8_rmshe__hand_computed_value():
    # Source: formula. sqrt((1/4 + 9/16 + 0)/3) = sqrt(13/48).
    assert he.h8_rmshe(arr(2, 1, 4), arr(1, 4, 4)) == close(math.sqrt(13 / 48))


def test_h8_rmshe__opposite_errors_do_not_cancel():
    # Source: formula. H8 = 0.5 and -0.5, root mean square 0.5.
    assert he.h8_rmshe(arr(2, 5), arr(1, 10)) == close(0.5)


def test_h8_rmshe__symmetric_in_its_arguments():
    # Source: identity. (S - O)^2 and max(O, S) are both symmetric.
    assert he.h8_rmshe(SIM, OBS) == close(he.h8_rmshe(OBS, SIM))


def test_h8_rmshe__unchanged_by_a_change_of_units():
    # Source: TVV 1985. A common factor cancels.
    assert he.h8_rmshe(1000 * SIM, 1000 * OBS) == close(he.h8_rmshe(SIM, OBS))


def test_h8_rmshe__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.h8_rmshe)


def test_h8_rmshe__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.h8_rmshe)


def test_h8_rmshe__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.h8_rmshe)


def test_h8_rmshe__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.h8_rmshe)


# ------------------------------------------------------------------------------------------ h10
# Formula: H10 = ln(S / O)


def test_h10_mhe__zero_for_a_perfect_match():
    # Source: formula. ln 1 = 0.
    assert he.h10_mhe(OBS, OBS) == close(0.0)


def test_h10_mhe__hand_computed_value():
    # Source: formula. Log ratios 1, -2, 4, mean 1.
    obs = arr(1, 2, 3)
    assert he.h10_mhe(obs * np.exp(arr(1, -2, 4)), obs) == close(1.0)


def test_h10_mhe__equal_and_opposite_ratios_cancel():
    # Source: formula. ln 2 + ln(1/2) = 0.
    assert he.h10_mhe(arr(2, 5), arr(1, 10)) == close(0.0)


def test_h10_mhe__swapping_the_arguments_flips_the_sign():
    # Source: TVV 1985, the log change is symmetric. ln(S/O) = -ln(O/S).
    assert he.h10_mhe(SIM, OBS) == close(-he.h10_mhe(OBS, SIM))


def test_h10_mhe__successive_changes_add_up():
    # Source: TVV 1985, the log change is additive. ln(S/M) + ln(M/O) = ln(S/O).
    middle = arr(3, 1, 8, 2)
    assert he.h10_mhe(SIM, middle) + he.h10_mhe(middle, OBS) == close(he.h10_mhe(SIM, OBS))


def test_h10_mhe__unchanged_by_a_change_of_units():
    # Source: TVV 1985. (cS)/(cO) = S/O.
    assert he.h10_mhe(1000 * SIM, 1000 * OBS) == close(he.h10_mhe(SIM, OBS))


def test_h10_mhe__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.h10_mhe)


def test_h10_mhe__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.h10_mhe)


def test_h10_mhe__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.h10_mhe)


def test_h10_mhe__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.h10_mhe)


def test_h10_mahe__zero_for_a_perfect_match():
    # Source: formula. ln 1 = 0.
    assert he.h10_mahe(OBS, OBS) == close(0.0)


def test_h10_mahe__hand_computed_value():
    # Source: formula. Log ratios 1, -2, 6, absolute mean 3.
    obs = arr(1, 2, 3)
    assert he.h10_mahe(obs * np.exp(arr(1, -2, 6)), obs) == close(3.0)


def test_h10_mahe__opposite_ratios_do_not_cancel():
    # Source: formula. |ln 2| and |ln(1/2)| are both ln 2.
    assert he.h10_mahe(arr(2, 5), arr(1, 10)) == close(math.log(2))


def test_h10_mahe__symmetric_in_its_arguments():
    # Source: TVV 1985. |ln(S/O)| = |ln(O/S)|.
    assert he.h10_mahe(SIM, OBS) == close(he.h10_mahe(OBS, SIM))


def test_h10_mahe__unchanged_by_a_change_of_units():
    # Source: TVV 1985. (cS)/(cO) = S/O.
    assert he.h10_mahe(1000 * SIM, 1000 * OBS) == close(he.h10_mahe(SIM, OBS))


def test_h10_mahe__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.h10_mahe)


def test_h10_mahe__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.h10_mahe)


def test_h10_mahe__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.h10_mahe)


def test_h10_mahe__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.h10_mahe)


def test_h10_rmshe__zero_for_a_perfect_match():
    # Source: formula. ln 1 = 0.
    assert he.h10_rmshe(OBS, OBS) == close(0.0)


def test_h10_rmshe__hand_computed_value():
    # Source: formula. Log ratios 1 and -7, sqrt((1 + 49)/2) = 5.
    obs = arr(1, 2)
    assert he.h10_rmshe(obs * np.exp(arr(1, -7)), obs) == close(5.0)


def test_h10_rmshe__opposite_ratios_do_not_cancel():
    # Source: formula. Both squares are (ln 2)^2, and the root gives ln 2.
    assert he.h10_rmshe(arr(2, 5), arr(1, 10)) == close(math.log(2))


def test_h10_rmshe__symmetric_in_its_arguments():
    # Source: TVV 1985. ln(S/O)^2 = ln(O/S)^2.
    assert he.h10_rmshe(SIM, OBS) == close(he.h10_rmshe(OBS, SIM))


def test_h10_rmshe__unchanged_by_a_change_of_units():
    # Source: TVV 1985. (cS)/(cO) = S/O.
    assert he.h10_rmshe(1000 * SIM, 1000 * OBS) == close(he.h10_rmshe(SIM, OBS))


def test_h10_rmshe__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.h10_rmshe)


def test_h10_rmshe__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.h10_rmshe)


def test_h10_rmshe__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.h10_rmshe)


def test_h10_rmshe__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.h10_rmshe)


# ------------------------------------------------------------------------------------- mean_var
# Formula: MV = var(ln O_1, ..., ln O_n) - var(ln S_1, ..., ln S_n)
# The docstring does not say whether var divides by n or n - 1. The tests hold for both.


def test_mean_var__zero_for_a_perfect_match():
    # Source: formula. Both variances are equal.
    assert he.mean_var(OBS, OBS) == close(0.0)


def test_mean_var__hand_computed_value():
    # Source: formula. ln O = 0 2 4: squared deviations sum to 8. ln S = 1 2 3: they sum to 2.
    # The difference is 6, so MV = 6/3 = 2 (divide by n) or 6/2 = 3 (divide by n - 1).
    result = he.mean_var(np.exp(arr(1, 2, 3)), np.exp(arr(0, 2, 4)))
    assert result == close(2.0) or result == close(3.0)


def test_mean_var__positive_when_the_observed_logs_vary_more():
    # Source: formula. A constant S has var(ln S) = 0, leaving var(ln O) > 0, and the reverse.
    assert he.mean_var(arr(3, 3, 3, 3), OBS) > 0
    assert he.mean_var(SIM, arr(3, 3, 3, 3)) < 0


def test_mean_var__swapping_the_arguments_flips_the_sign():
    # Source: identity. var(ln O) - var(ln S) = -(var(ln S) - var(ln O)).
    assert he.mean_var(SIM, OBS) == close(-he.mean_var(OBS, SIM))


def test_mean_var__zero_when_simulated_is_a_multiple_of_observed():
    # Source: identity. ln(cO) = ln c + ln O, and a shift does not change the variance.
    assert he.mean_var(10 * OBS, OBS) == close(0.0)


def test_mean_var__powers_scale_the_variance():
    # Source: identity. ln(O^k) = k ln O, so MV(O^k, O) = (1 - k^2) var(ln O). For k = 2 and 3
    # that is -3 and -8 times var(ln O), a ratio of 8/3 whichever divisor is used.
    assert he.mean_var(OBS**3, OBS) == close(8 / 3 * he.mean_var(OBS**2, OBS))


def test_mean_var__drops_pairs_with_nan_or_inf():
    # Source: Parameters.
    check_missing_pairs_are_dropped(he.mean_var)


def test_mean_var__replaces_nan_when_asked():
    # Source: Parameters.
    check_nan_is_replaced(he.mean_var)


def test_mean_var__replaces_inf_when_asked():
    # Source: Parameters.
    check_inf_is_replaced(he.mean_var)


def test_mean_var__remove_neg_and_remove_zero_drop_pairs():
    # Source: Parameters.
    check_negative_and_zero_pairs_are_dropped(he.mean_var)
