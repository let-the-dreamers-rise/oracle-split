"""Unit tests for a selection of the metrics in HydroErr/HydroErr.py.

Every expected value is worked out by hand from the formula in the function's docstring, or follows
from a mathematical identity; the comment next to it says which. S is simulated, O is observed.
"""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import HydroErr.HydroErr as he

LN2 = math.log(2)


def approx(expected: float) -> object:
    """Compare floats tightly, with an absolute tolerance so that zero works too."""
    return pytest.approx(expected, rel=1e-12, abs=1e-12)


def check_missing_value_options(metric: Callable[..., Any]) -> None:
    """Check the row treatment that every metric documents in its Parameters section.

    Removing rows 1 and 4 must give the metric of the four remaining pairs, and replacing a NaN
    must give the metric of the array with the replacement written in by hand.
    """
    clean = metric([2.0, 5.0, 3.0, 8.0], [1.0, 6.0, 4.0, 7.0])

    for bad_value, options in [
        (np.nan, {}),
        (np.inf, {}),
        (-np.inf, {}),
        (-3.0, {"remove_neg": True}),
        (0.0, {"remove_zero": True}),
    ]:
        sim = np.array([2.0, bad_value, 5.0, 3.0, 4.0, 8.0])
        obs = np.array([1.0, 5.0, 6.0, 4.0, bad_value, 7.0])
        with pytest.warns(UserWarning, match="removed"):
            assert metric(sim, obs, **options) == approx(clean), (bad_value, options)

    with pytest.warns(UserWarning, match="replaced"):
        replaced = metric([2.0, np.nan, 3.0], [1.0, 6.0, np.nan], replace_nan=9.0)
    assert replaced == approx(metric([2.0, 9.0, 3.0], [1.0, 6.0, 9.0]))


# acc: ACC = (1/n) * sum((S - mean(S)) * (O - mean(O))) / (sigma_o * sigma_s)


def test_acc__matches_documented_formula() -> None:
    # Deviations of S: -1, 1, 0; of O: -1, 0, 1. Sum of products = 1 and both variances are 2/3
    # (divisor n, as in the formula's 1/n), so ACC = (1/3) * 1 / (2/3) = 1/2.
    assert he.acc([1, 3, 2], [1, 2, 3]) == approx(0.5)


def test_acc__perfect_correlation_is_one() -> None:
    # Docstring range: "1 indicates perfect correlation".
    assert he.acc([1, 2, 3, 4], [1, 2, 3, 4]) == approx(1)


def test_acc__uncorrelated_anomalies_give_zero() -> None:
    # Deviations of S: 1/3, -2/3, 1/3; of O: -1, 0, 1. The products sum to 0.
    assert he.acc([1, 0, 1], [-1, 0, 1]) == approx(0)


def test_acc__unchanged_by_shift_and_positive_scaling() -> None:
    # Identity: shifts leave the anomalies as they are, and a scale factor cancels with sigma.
    sim, obs = np.array([1.0, 3.0, 2.0, 7.0]), np.array([2.0, 3.0, 5.0, 6.0])
    assert he.acc(4 * sim + 10, 0.5 * obs - 3) == approx(float(he.acc(sim, obs)))


def test_acc__reversing_the_anomalies_flips_the_sign() -> None:
    # Identity: S -> -S negates the numerator and leaves both sigmas unchanged.
    sim, obs = np.array([1.0, 3.0, 2.0, 7.0]), np.array([2.0, 3.0, 5.0, 6.0])
    assert he.acc(sim, obs) > 0
    assert he.acc(-sim, obs) == approx(-float(he.acc(sim, obs)))


def test_acc__missing_value_options() -> None:
    check_missing_value_options(he.acc)


# h1_mhe: H1 = (S - O) / O, averaged


def test_h1_mhe__matches_documented_formula() -> None:
    # H = 1/1, -1/4, -1/2; the mean is (1/4) / 3 = 1/12.
    assert he.h1_mhe([2, 3, 1], [1, 4, 2]) == approx(1 / 12)


def test_h1_mhe__perfect_simulation_is_zero() -> None:
    # Every S - O is 0.
    assert he.h1_mhe([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_h1_mhe__opposite_errors_cancel() -> None:
    # H = -1/2, 1/2.
    assert he.h1_mhe([1, 3], [2, 2]) == approx(0)


def test_h1_mhe__error_is_relative_to_observed() -> None:
    # Doubling: (2 - 1) / 1 = 1. Halving: (1 - 2) / 2 = -1/2.
    assert he.h1_mhe([2], [1]) == approx(1)
    assert he.h1_mhe([1], [2]) == approx(-0.5)


def test_h1_mhe__missing_value_options() -> None:
    check_missing_value_options(he.h1_mhe)


# h10_*: H10 = ln(S / O)
# In the formula tests S/O = 2, 1/2, 8, so H = ln2, -ln2, 3 ln2.


def test_h10_mahe__matches_documented_formula() -> None:
    # (1 + 1 + 3) ln2 / 3.
    assert he.h10_mahe([2, 1, 8], [1, 2, 1]) == approx(5 * LN2 / 3)


def test_h10_mahe__perfect_simulation_is_zero() -> None:
    # ln(1) = 0.
    assert he.h10_mahe([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_h10_mahe__symmetric_in_sim_and_obs() -> None:
    # Identity: |ln(S/O)| = |ln(O/S)|.
    sim, obs = [2.0, 1.0, 8.0], [1.0, 3.0, 5.0]
    assert he.h10_mahe(sim, obs) == approx(float(he.h10_mahe(obs, sim)))


def test_h10_mahe__opposite_errors_do_not_cancel() -> None:
    # |ln 2| and |ln 1/2| are both positive.
    assert he.h10_mahe([2, 1], [1, 2]) > 0.1


def test_h10_mahe__missing_value_options() -> None:
    check_missing_value_options(he.h10_mahe)


def test_h10_mhe__matches_documented_formula() -> None:
    # (1 - 1 + 3) ln2 / 3 = ln2.
    assert he.h10_mhe([2, 1, 8], [1, 2, 1]) == approx(LN2)


def test_h10_mhe__perfect_simulation_is_zero() -> None:
    # ln(1) = 0.
    assert he.h10_mhe([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_h10_mhe__reciprocal_ratios_cancel() -> None:
    # Identity: ln(2/1) + ln(1/2) = 0.
    assert he.h10_mhe([2, 1], [1, 2]) == approx(0)


def test_h10_mhe__swapping_sim_and_obs_flips_the_sign() -> None:
    # Identity: ln(S/O) = -ln(O/S). S > O everywhere here, so the error is positive.
    sim, obs = [2.0, 4.0, 8.0], [1.0, 3.0, 5.0]
    assert he.h10_mhe(sim, obs) > 0
    assert he.h10_mhe(obs, sim) == approx(-float(he.h10_mhe(sim, obs)))


def test_h10_mhe__missing_value_options() -> None:
    check_missing_value_options(he.h10_mhe)


def test_h10_rmshe__matches_documented_formula() -> None:
    # sqrt((1 + 1 + 9) ln2^2 / 3).
    assert he.h10_rmshe([2, 1, 8], [1, 2, 1]) == approx(LN2 * math.sqrt(11 / 3))


def test_h10_rmshe__perfect_simulation_is_zero() -> None:
    # ln(1) = 0.
    assert he.h10_rmshe([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_h10_rmshe__symmetric_in_sim_and_obs() -> None:
    # Identity: ln(S/O)^2 = ln(O/S)^2.
    sim, obs = [2.0, 1.0, 8.0], [1.0, 3.0, 5.0]
    assert he.h10_rmshe(sim, obs) == approx(float(he.h10_rmshe(obs, sim)))


def test_h10_rmshe__exceeds_mean_absolute_error_for_uneven_errors() -> None:
    # Identity: root mean square > mean of absolute values unless all |H| are equal.
    sim, obs = [2.0, 1.0, 8.0], [1.0, 3.0, 1.0]
    assert he.h10_rmshe(sim, obs) > he.h10_mahe(sim, obs)


def test_h10_rmshe__missing_value_options() -> None:
    check_missing_value_options(he.h10_rmshe)


# h7_*: H7 = (S - O) / min(O, S), with the minimum taken pair by pair
# In the formula tests the pairs (2, 1), (1, 2), (6, 2) give H = 1, -1, 2.


def test_h7_mahe__matches_documented_formula() -> None:
    # (1 + 1 + 2) / 3.
    assert he.h7_mahe([2, 1, 6], [1, 2, 2]) == approx(4 / 3)


def test_h7_mahe__perfect_simulation_is_zero() -> None:
    # Every S - O is 0.
    assert he.h7_mahe([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_h7_mahe__halving_every_value_is_one() -> None:
    # S = O/2, so min(O, S) = S and |H| = |S - 2S| / S = 1 for each pair.
    assert he.h7_mahe([1, 2, 3], [2, 4, 6]) == approx(1)


def test_h7_mahe__opposite_errors_do_not_cancel() -> None:
    # Identity: the mean of |H| > |mean of H| when H has both signs.
    sim, obs = [2.0, 1.0, 6.0], [1.0, 2.0, 2.0]
    assert he.h7_mahe(sim, obs) > abs(he.h7_mhe(sim, obs))


def test_h7_mahe__missing_value_options() -> None:
    check_missing_value_options(he.h7_mahe)


def test_h7_mhe__matches_documented_formula() -> None:
    # (1 - 1 + 2) / 3.
    assert he.h7_mhe([2, 1, 6], [1, 2, 2]) == approx(2 / 3)


def test_h7_mhe__perfect_simulation_is_zero() -> None:
    # Every S - O is 0.
    assert he.h7_mhe([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_h7_mhe__halving_every_value_is_minus_one() -> None:
    # S = O/2, so min(O, S) = S and H = (S - 2S) / S = -1 for each pair.
    assert he.h7_mhe([1, 2, 3], [2, 4, 6]) == approx(-1)


def test_h7_mhe__overestimation_is_positive() -> None:
    # S - O > 0 and min(O, S) > 0 for each pair.
    assert he.h7_mhe([2, 5, 9], [1, 4, 3]) > 0


def test_h7_mhe__missing_value_options() -> None:
    check_missing_value_options(he.h7_mhe)


def test_h7_rmshe__matches_documented_formula() -> None:
    # sqrt((1 + 1 + 4) / 3) = sqrt(2).
    assert he.h7_rmshe([2, 1, 6], [1, 2, 2]) == approx(math.sqrt(2))


def test_h7_rmshe__perfect_simulation_is_zero() -> None:
    # Every S - O is 0.
    assert he.h7_rmshe([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_h7_rmshe__halving_every_value_is_one() -> None:
    # H = -1 for each pair (see h7_mhe), so the root mean square is 1.
    assert he.h7_rmshe([1, 2, 3], [2, 4, 6]) == approx(1)


def test_h7_rmshe__exceeds_mean_absolute_error_for_uneven_errors() -> None:
    # Identity: root mean square > mean of absolute values unless all |H| are equal.
    sim, obs = [2.0, 1.0, 6.0], [1.0, 2.0, 2.0]
    assert he.h7_rmshe(sim, obs) > he.h7_mahe(sim, obs)


def test_h7_rmshe__missing_value_options() -> None:
    check_missing_value_options(he.h7_rmshe)


# h8_*: H8 = (S - O) / max(O, S), with the maximum taken pair by pair
# In the formula tests the pairs (2, 1), (1, 2), (4, 1) give H = 1/2, -1/2, 3/4.


def test_h8_mahe__matches_documented_formula() -> None:
    # (1/2 + 1/2 + 3/4) / 3 = 7/12.
    assert he.h8_mahe([2, 1, 4], [1, 2, 1]) == approx(7 / 12)


def test_h8_mahe__perfect_simulation_is_zero() -> None:
    # Every S - O is 0.
    assert he.h8_mahe([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_h8_mahe__doubling_every_value_is_one_half() -> None:
    # S = 2 O, so max(O, S) = S and H = (2 O - O) / 2 O = 1/2 for each pair.
    assert he.h8_mahe([2, 4, 6], [1, 2, 3]) == approx(0.5)


def test_h8_mahe__opposite_errors_do_not_cancel() -> None:
    # Identity: the mean of |H| > |mean of H| when H has both signs.
    sim, obs = [2.0, 1.0, 4.0], [1.0, 2.0, 1.0]
    assert he.h8_mahe(sim, obs) > abs(he.h8_mhe(sim, obs))


def test_h8_mahe__missing_value_options() -> None:
    check_missing_value_options(he.h8_mahe)


def test_h8_mhe__matches_documented_formula() -> None:
    # (1/2 - 1/2 + 3/4) / 3 = 1/4.
    assert he.h8_mhe([2, 1, 4], [1, 2, 1]) == approx(0.25)


def test_h8_mhe__perfect_simulation_is_zero() -> None:
    # Every S - O is 0.
    assert he.h8_mhe([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_h8_mhe__doubling_every_value_is_one_half() -> None:
    # S = 2 O, so max(O, S) = S and H = (2 O - O) / 2 O = 1/2 for each pair.
    assert he.h8_mhe([2, 4, 6], [1, 2, 3]) == approx(0.5)


def test_h8_mhe__underestimation_is_negative() -> None:
    # S - O < 0 and max(O, S) > 0 for each pair.
    assert he.h8_mhe([1, 4, 3], [2, 5, 9]) < 0


def test_h8_mhe__missing_value_options() -> None:
    check_missing_value_options(he.h8_mhe)


def test_h8_rmshe__matches_documented_formula() -> None:
    # sqrt((1/4 + 1/4 + 9/16) / 3) = sqrt(17/48).
    assert he.h8_rmshe([2, 1, 4], [1, 2, 1]) == approx(math.sqrt(17 / 48))


def test_h8_rmshe__perfect_simulation_is_zero() -> None:
    # Every S - O is 0.
    assert he.h8_rmshe([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_h8_rmshe__doubling_every_value_is_one_half() -> None:
    # H = 1/2 for each pair (see h8_mhe), so the root mean square is 1/2.
    assert he.h8_rmshe([2, 4, 6], [1, 2, 3]) == approx(0.5)


def test_h8_rmshe__exceeds_mean_absolute_error_for_uneven_errors() -> None:
    # Identity: root mean square > mean of absolute values unless all |H| are equal.
    sim, obs = [2.0, 1.0, 4.0], [1.0, 2.0, 1.0]
    assert he.h8_rmshe(sim, obs) > he.h8_mahe(sim, obs)


def test_h8_rmshe__missing_value_options() -> None:
    check_missing_value_options(he.h8_rmshe)


# male: MALE = mean(|ln(S / O)|)


def test_male__matches_documented_formula() -> None:
    # S/O = 2, 1/2, 8: (1 + 1 + 3) ln2 / 3.
    assert he.male([2, 1, 8], [1, 2, 1]) == approx(5 * LN2 / 3)


def test_male__perfect_simulation_is_zero() -> None:
    # ln(1) = 0.
    assert he.male([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_male__symmetric_in_sim_and_obs() -> None:
    # Identity: |ln(S/O)| = |ln(O/S)|.
    sim, obs = [2.0, 1.0, 8.0], [1.0, 3.0, 5.0]
    assert he.male(sim, obs) == approx(float(he.male(obs, sim)))


def test_male__agrees_with_h10_mahe() -> None:
    # Identity: the two docstrings give the same formula.
    sim, obs = [2.0, 1.0, 8.0], [1.0, 3.0, 5.0]
    assert he.male(sim, obs) == approx(float(he.h10_mahe(sim, obs)))


def test_male__missing_value_options() -> None:
    check_missing_value_options(he.male)


# mapd: MAPD = 100% * sum(|S - O|) / sum(|O|)


def test_mapd__is_expressed_in_percent() -> None:
    # sum|S - O| = 2 and sum|O| = 4, so MAPD = 100% * 2/4 = 50%. As with mape, whose docstring uses
    # the same "100%" factor, a percentage deviation of 50% is taken to be the number 50.
    assert he.mapd([1, 3], [2, 2]) == approx(50)


def test_mapd__perfect_simulation_is_zero() -> None:
    # Every S - O is 0.
    assert he.mapd([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_mapd__proportional_to_total_absolute_error() -> None:
    # With the same O, sum|S - O| is 2 in the first case and 6 in the second.
    small, large = he.mapd([1, 11], [2, 10]), he.mapd([4, 6], [2, 10])
    assert small > 0
    assert large / small == approx(3)


def test_mapd__divides_by_total_not_by_each_observation() -> None:
    # The same absolute error of 1 counts the same on the small and on the large observation.
    assert he.mapd([2, 100], [1, 100]) == approx(float(he.mapd([1, 101], [1, 100])))


def test_mapd__uses_the_magnitude_of_negative_observations() -> None:
    # |S - O| = 1, 1 and |O| = 2, 2 in both cases.
    assert he.mapd([-1, 3], [-2, 2]) == approx(float(he.mapd([1, 3], [2, 2])))


def test_mapd__missing_value_options() -> None:
    check_missing_value_options(he.mapd)


# mape: MAPE = (100% / n) * sum(|(S - O) / O|)


def test_mape__matches_documented_formula() -> None:
    # Relative errors 1/2, 1/2, 1/4 sum to 5/4, so MAPE = 100 * (5/4) / 3 = 125/3 percent.
    assert he.mape([1, 3, 5], [2, 2, 4]) == approx(125 / 3)


def test_mape__perfect_simulation_is_zero() -> None:
    # Docstring range: "0% indicates perfect correlation"; every S - O is 0.
    assert he.mape([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_mape__error_is_relative_to_observed() -> None:
    # |2 - 1| / 1 = 100% and |1 - 2| / 2 = 50%.
    assert he.mape([2], [1]) == approx(100)
    assert he.mape([1], [2]) == approx(50)


def test_mape__negative_observations_give_positive_error() -> None:
    # |(-1 + 2) / -2| = 1/2 and |(-6 + 4) / -4| = 1/2, so 50%.
    assert he.mape([-1, -6], [-2, -4]) == approx(50)


def test_mape__missing_value_options() -> None:
    check_missing_value_options(he.mape)


# mean_var: MV = var(ln O) - var(ln S)


def test_mean_var__matches_documented_formula() -> None:
    # ln O = 0, 2, 4 has variance 8/3 and ln S = 0, 1, 2 has variance 2/3 (divisor n), so MV = 2.
    obs, sim = np.exp([0.0, 2.0, 4.0]), np.exp([0.0, 1.0, 2.0])
    assert he.mean_var(sim, obs) == approx(2)


def test_mean_var__negative_when_simulation_is_more_variable() -> None:
    # O is constant, so var(ln O) = 0 and MV = -var(ln S) < 0, whichever divisor var uses.
    assert he.mean_var([1, 2, 4], [2, 2, 2]) < 0


def test_mean_var__perfect_simulation_is_zero() -> None:
    # The two variances are equal.
    assert he.mean_var([1, 2, 5, 3], [1, 2, 5, 3]) == approx(0)


def test_mean_var__constant_series_give_zero() -> None:
    # The variance of a constant is 0, so MV = 0 - 0.
    assert he.mean_var([7, 7, 7], [2, 2, 2]) == approx(0)


def test_mean_var__missing_value_options() -> None:
    check_missing_value_options(he.mean_var)


# mle: MLE = mean(ln(S / O))


def test_mle__matches_documented_formula() -> None:
    # S/O = 2, 1/2, 8: (1 - 1 + 3) ln2 / 3 = ln2.
    assert he.mle([2, 1, 8], [1, 2, 1]) == approx(LN2)


def test_mle__perfect_simulation_is_zero() -> None:
    # ln(1) = 0.
    assert he.mle([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_mle__swapping_sim_and_obs_flips_the_sign() -> None:
    # Identity: ln(S/O) = -ln(O/S). S > O everywhere here, so the error is positive.
    sim, obs = [2.0, 4.0, 8.0], [1.0, 3.0, 5.0]
    assert he.mle(sim, obs) > 0
    assert he.mle(obs, sim) == approx(-float(he.mle(sim, obs)))


def test_mle__agrees_with_h10_mhe() -> None:
    # Identity: the two docstrings give the same formula.
    sim, obs = [2.0, 1.0, 8.0], [1.0, 3.0, 5.0]
    assert he.mle(sim, obs) == approx(float(he.h10_mhe(sim, obs)))


def test_mle__missing_value_options() -> None:
    check_missing_value_options(he.mle)


# msle: MSLE = mean(ln(S / O)^2)


def test_msle__matches_documented_formula() -> None:
    # S/O = 2, 1/2, 8: (1 + 1 + 9) ln2^2 / 3.
    assert he.msle([2, 1, 8], [1, 2, 1]) == approx(11 * LN2**2 / 3)


def test_msle__perfect_simulation_is_zero() -> None:
    # ln(1) = 0.
    assert he.msle([1.5, 2, 30], [1.5, 2, 30]) == approx(0)


def test_msle__symmetric_in_sim_and_obs() -> None:
    # Identity: ln(S/O)^2 = ln(O/S)^2.
    sim, obs = [2.0, 1.0, 8.0], [1.0, 3.0, 5.0]
    assert he.msle(sim, obs) == approx(float(he.msle(obs, sim)))


def test_msle__is_the_square_of_h10_rmshe() -> None:
    # Identity: H10 rmshe is documented as sqrt(mean(ln(S/O)^2)).
    sim, obs = [2.0, 1.0, 8.0], [1.0, 3.0, 5.0]
    assert he.msle(sim, obs) == approx(float(he.h10_rmshe(sim, obs)) ** 2)


def test_msle__missing_value_options() -> None:
    check_missing_value_options(he.msle)


# nse: NSE = 1 - sum((S - O)^2) / sum((O - mean(O))^2)


def test_nse__matches_documented_formula() -> None:
    # Squared errors sum to 1 + 1 = 2; O has mean 3 and squared deviations summing to 10.
    assert he.nse([2, 2, 3, 4, 4], [1, 2, 3, 4, 5]) == approx(0.8)


def test_nse__perfect_simulation_is_one() -> None:
    # The numerator is 0.
    assert he.nse([1, 2, 5], [1, 2, 5]) == approx(1)


def test_nse__predicting_the_observed_mean_is_zero() -> None:
    # S = mean(O) makes the numerator equal to the denominator.
    assert he.nse([3, 3, 3, 3, 3], [1, 2, 3, 4, 5]) == approx(0)


def test_nse__worse_than_the_mean_is_negative() -> None:
    # Squared errors 16 + 4 + 0 + 4 + 16 = 40 over 10: 1 - 4 = -3.
    assert he.nse([5, 4, 3, 2, 1], [1, 2, 3, 4, 5]) == approx(-3)


def test_nse__normalised_by_observed_variation_only() -> None:
    # Squared errors sum to 1 + 9 = 10 both ways. O = 1, 3 deviates by 2 in total: 1 - 10/2 = -4.
    # O = 2, 6 deviates by 8 in total: 1 - 10/8 = -1/4.
    assert he.nse([2, 6], [1, 3]) == approx(-4)
    assert he.nse([1, 3], [2, 6]) == approx(-0.25)


def test_nse__missing_value_options() -> None:
    check_missing_value_options(he.nse)


# pearson_r: R = sum((O - mean(O)) (S - mean(S))) / (sqrt(sum((O - mean(O))^2)) sqrt(sum(...S...)))


def test_pearson_r__matches_documented_formula() -> None:
    # Deviations of S: -1, 1, 0; of O: -1, 0, 1. R = 1 / (sqrt(2) * sqrt(2)) = 1/2.
    assert he.pearson_r([1, 3, 2], [1, 2, 3]) == approx(0.5)


def test_pearson_r__increasing_line_is_one() -> None:
    # Identity: S = 3 O + 7 is an exact linear relation with a positive slope.
    assert he.pearson_r([10, 13, 22, 19], [1, 2, 5, 4]) == approx(1)


def test_pearson_r__decreasing_line_is_minus_one() -> None:
    # Identity: S = 10 - 2 O is an exact linear relation with a negative slope.
    assert he.pearson_r([8, 6, 0, 2], [1, 2, 5, 4]) == approx(-1)


def test_pearson_r__uncorrelated_series_give_zero() -> None:
    # Deviations of S: 1/3, -2/3, 1/3; of O: -1, 0, 1. The products sum to 0.
    assert he.pearson_r([1, 0, 1], [-1, 0, 1]) == approx(0)


def test_pearson_r__missing_value_options() -> None:
    check_missing_value_options(he.pearson_r)


# rmse: RMSE = sqrt(mean((S - O)^2))


def test_rmse__matches_documented_formula() -> None:
    # Errors 2, 1, -2: sqrt((4 + 1 + 4) / 3) = sqrt(3).
    assert he.rmse([3, 5, 2], [1, 4, 4]) == approx(math.sqrt(3))


def test_rmse__perfect_simulation_is_zero() -> None:
    # Every S - O is 0.
    assert he.rmse([1.5, -2, 30], [1.5, -2, 30]) == approx(0)


def test_rmse__constant_error_gives_its_magnitude() -> None:
    # sqrt(mean(2.5^2)) = 2.5, whatever the sign of the error; signs do not cancel.
    assert he.rmse([-1.5, 4.5, 12.5], [1, 2, 10]) == approx(2.5)


def test_rmse__scales_with_the_data() -> None:
    # Identity: multiplying S and O by -4 multiplies the RMSE by 4; sqrt(3) as in the first test.
    assert he.rmse([-12, -20, -8], [-4, -16, -16]) == approx(4 * math.sqrt(3))


def test_rmse__zero_and_negative_rows_are_kept_by_default() -> None:
    # remove_neg and remove_zero are off by default. Errors 0, 3, -4, 0: sqrt(25 / 4) = 2.5.
    assert he.rmse([1, 0, -5, 2], [1, -3, -1, 2]) == approx(2.5)


def test_rmse__missing_value_options() -> None:
    check_missing_value_options(he.rmse)


def test_rmse__replace_inf_and_replace_nan_together() -> None:
    # S becomes 4, 6, 3. Errors 3, 4, 0: sqrt(25 / 3).
    with pytest.warns(UserWarning, match="replaced"):
        result = he.rmse([np.inf, np.nan, 3.0], [1.0, 2.0, 3.0], replace_nan=6, replace_inf=4)
    assert result == approx(math.sqrt(25 / 3))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_rmse__replace_inf_works_without_replace_nan() -> None:
    # Docstring: "If given, indicates which value to replace Inf values with". S becomes 4, 2.
    # Errors 3, 0: sqrt(9 / 2).
    result = he.rmse([np.inf, 2.0], [1.0, 2.0], replace_inf=4)
    assert result == approx(3 / math.sqrt(2))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_rmse__inf_rows_are_removed_when_only_replace_nan_is_given() -> None:
    # Docstring, replace_inf: "If None, ... the i-th value ... are removed". The last two rows
    # remain, S becoming 6, 2. Errors 4, 0: sqrt(16 / 2) = sqrt(8).
    result = he.rmse([np.inf, np.nan, 2.0], [1.0, 2.0, 2.0], replace_nan=6)
    assert result == approx(math.sqrt(8))
