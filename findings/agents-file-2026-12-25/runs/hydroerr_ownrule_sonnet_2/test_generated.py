"""Unit tests derived from the docstrings in HydroErr/HydroErr.py (not from the code).

Shared data: S = [2, 2, 8, 5], O = [1, 4, 4, 5], so
    S - O    = [1, -2, 4, 0]
    S / O    = [2, 1/2, 2, 1]
    min(O,S) = [1, 2, 4, 5]
    max(O,S) = [2, 4, 8, 5]
"""

import math
import statistics

import numpy as np
import pytest

import HydroErr.HydroErr as he

SIM = np.array([2.0, 2.0, 8.0, 5.0])
OBS = np.array([1.0, 4.0, 4.0, 5.0])
LN2 = math.log(2)

# Pearson formula by hand: mean(O) = 3.5, mean(S) = 4.25,
# sum of cross products = 7.5, sum of squares: O = 9, S = 24.75.
R = 7.5 / math.sqrt(9 * 24.75)


def approx(value):
    return pytest.approx(value, rel=1e-12, abs=1e-12)


# acc
def test_acc__hand_worked_value():
    # Documented ACC formula. sigma is read as the population standard deviation, the only
    # reading under which the documented "1 indicates perfect correlation" holds.
    assert he.acc(SIM, OBS) == approx(R)


def test_acc__perfect_correlation_is_one():
    # Docstring Range: 1 indicates perfect correlation.
    assert he.acc(2 * OBS + 3, OBS) == approx(1.0)


def test_acc__perfect_negative_correlation_is_minus_one():
    # Docstring Range: -1 indicates perfect negative correlation.
    assert he.acc(-OBS, OBS) == approx(-1.0)


# h1_mhe
def test_h1_mhe__hand_worked_value():
    # Documented formula: mean of [1, -1/2, 1, 0].
    assert he.h1_mhe(SIM, OBS) == approx(0.375)


def test_h1_mhe__identical_series_is_zero():
    # Identity: S - O = 0.
    assert he.h1_mhe(OBS, OBS) == approx(0.0)


def test_h1_mhe__proportional_bias():
    # Identity: S = 1.2 O gives H1 = 0.2 everywhere.
    assert he.h1_mhe(1.2 * OBS, OBS) == approx(0.2)


# h7_mhe
def test_h7_mhe__hand_worked_value():
    # Documented formula: mean of [1, -1, 1, 0].
    assert he.h7_mhe(SIM, OBS) == approx(0.25)


def test_h7_mhe__swapping_arguments_flips_sign():
    # Identity: min(O, S) is symmetric and S - O is antisymmetric.
    assert he.h7_mhe(OBS, SIM) == approx(-0.25)


def test_h7_mhe__identical_series_is_zero():
    # Identity: S - O = 0.
    assert he.h7_mhe(OBS, OBS) == approx(0.0)


# h7_mahe
def test_h7_mahe__hand_worked_value():
    # Documented formula: mean of [1, 1, 1, 0].
    assert he.h7_mahe(SIM, OBS) == approx(0.75)


def test_h7_mahe__symmetric_in_arguments():
    # Identity: |S - O| / min(O, S) is symmetric.
    assert he.h7_mahe(OBS, SIM) == approx(0.75)


def test_h7_mahe__scale_invariant():
    # Identity: a common factor cancels in the ratio.
    assert he.h7_mahe(10 * SIM, 10 * OBS) == approx(0.75)


# h7_rmshe
def test_h7_rmshe__hand_worked_value():
    # Documented formula: sqrt(mean of [1, 1, 1, 0]).
    assert he.h7_rmshe(SIM, OBS) == approx(math.sqrt(0.75))


def test_h7_rmshe__identical_series_is_zero():
    # Identity: S - O = 0.
    assert he.h7_rmshe(OBS, OBS) == approx(0.0)


def test_h7_rmshe__symmetric_in_arguments():
    # Identity: H7 squared is symmetric.
    assert he.h7_rmshe(OBS, SIM) == approx(math.sqrt(0.75))


# h8_mhe
def test_h8_mhe__hand_worked_value():
    # Documented formula: mean of [1/2, -1/2, 1/2, 0].
    assert he.h8_mhe(SIM, OBS) == approx(0.125)


def test_h8_mhe__swapping_arguments_flips_sign():
    # Identity: max(O, S) is symmetric and S - O is antisymmetric.
    assert he.h8_mhe(OBS, SIM) == approx(-0.125)


def test_h8_mhe__doubled_simulation():
    # Identity: S = 2O gives (2O - O) / 2O = 1/2.
    assert he.h8_mhe(2 * OBS, OBS) == approx(0.5)


# h8_mahe
def test_h8_mahe__hand_worked_value():
    # Documented formula: mean of [1/2, 1/2, 1/2, 0].
    assert he.h8_mahe(SIM, OBS) == approx(0.375)


def test_h8_mahe__symmetric_in_arguments():
    # Identity: |S - O| / max(O, S) is symmetric.
    assert he.h8_mahe(OBS, SIM) == approx(0.375)


def test_h8_mahe__halved_simulation():
    # Identity: S = O/2 gives |-O/2| / O = 1/2.
    assert he.h8_mahe(OBS / 2, OBS) == approx(0.5)


# h8_rmshe
def test_h8_rmshe__hand_worked_value():
    # Documented formula: sqrt(mean of [1/4, 1/4, 1/4, 0]).
    assert he.h8_rmshe(SIM, OBS) == approx(math.sqrt(3 / 16))


def test_h8_rmshe__identical_series_is_zero():
    # Identity: S - O = 0.
    assert he.h8_rmshe(OBS, OBS) == approx(0.0)


def test_h8_rmshe__scale_invariant():
    # Identity: a common factor cancels in the ratio.
    assert he.h8_rmshe(10 * SIM, 10 * OBS) == approx(math.sqrt(3 / 16))


# h10_mhe
def test_h10_mhe__hand_worked_value():
    # Documented formula: mean of ln [2, 1/2, 2, 1].
    assert he.h10_mhe(SIM, OBS) == approx(LN2 / 4)


def test_h10_mhe__swapping_arguments_flips_sign():
    # Identity: ln(a/b) = -ln(b/a).
    assert he.h10_mhe(OBS, SIM) == approx(-LN2 / 4)


def test_h10_mhe__constant_factor():
    # Identity: ln(e O / O) = 1.
    assert he.h10_mhe(math.e * OBS, OBS) == approx(1.0)


# h10_mahe
def test_h10_mahe__hand_worked_value():
    # Documented formula: mean of |ln [2, 1/2, 2, 1]|.
    assert he.h10_mahe(SIM, OBS) == approx(3 * LN2 / 4)


def test_h10_mahe__symmetric_in_arguments():
    # Identity: |ln(a/b)| = |ln(b/a)|.
    assert he.h10_mahe(OBS, SIM) == approx(3 * LN2 / 4)


def test_h10_mahe__identical_series_is_zero():
    # Identity: ln 1 = 0.
    assert he.h10_mahe(OBS, OBS) == approx(0.0)


# h10_rmshe
def test_h10_rmshe__hand_worked_value():
    # Documented formula: sqrt(3 ln(2)^2 / 4).
    assert he.h10_rmshe(SIM, OBS) == approx(math.sqrt(3) * LN2 / 2)


def test_h10_rmshe__constant_factor_below_one():
    # Identity: |ln(1/e)| = 1.
    assert he.h10_rmshe(OBS / math.e, OBS) == approx(1.0)


def test_h10_rmshe__identical_series_is_zero():
    # Identity: ln 1 = 0.
    assert he.h10_rmshe(OBS, OBS) == approx(0.0)


# male
def test_male__hand_worked_value():
    # Documented formula: mean of |ln [2, 1/2, 2, 1]|.
    assert he.male(SIM, OBS) == approx(3 * LN2 / 4)


def test_male__over_and_under_prediction_do_not_cancel():
    # Identity: |ln 2| = |ln 1/2| = ln 2.
    assert he.male(np.array([2.0, 2.0]), np.array([1.0, 4.0])) == approx(LN2)


def test_male__remove_zero_drops_the_pair():
    # Docstring remove_zero: a zero in either array removes that index from both.
    sim = np.append(SIM, [0.0, 3.0])
    obs = np.append(OBS, [3.0, 0.0])
    assert he.male(sim, obs, remove_zero=True) == approx(3 * LN2 / 4)


# mapd
def test_mapd__hand_worked_value():
    # Documented formula: 100% * (1 + 2 + 4 + 0) / (1 + 4 + 4 + 5) = 50.
    assert he.mapd(SIM, OBS) == approx(50.0)


def test_mapd__doubled_simulation_is_100_percent():
    # Identity: sum|2O - O| / sum|O| = 1, times 100%.
    assert he.mapd(2 * OBS, OBS) == approx(100.0)


def test_mapd__identical_series_is_zero():
    # Identity: S - O = 0.
    assert he.mapd(OBS, OBS) == approx(0.0)


# mape
def test_mape__hand_worked_value():
    # Documented formula: 100/4 * (1 + 1/2 + 1 + 0).
    assert he.mape(SIM, OBS) == approx(62.5)


def test_mape__negative_observations_give_non_negative_error():
    # Documented formula takes the absolute value of the whole ratio; Range starts at 0%.
    assert he.mape(-SIM, -OBS) == approx(62.5)


def test_mape__remove_neg_drops_the_pair():
    # Docstring remove_neg: a negative value in either array removes that index from both.
    sim = np.append(SIM, [-1.0, 3.0])
    obs = np.append(OBS, [3.0, -1.0])
    assert he.mape(sim, obs, remove_neg=True) == approx(62.5)


# mean_var
def test_mean_var__value_follows_documented_difference_of_variances():
    # Documented formula: var(ln O) - var(ln S). The docstring does not say whether var is
    # the population or the sample variance, so either is accepted.
    ln_o = [math.log(v) for v in OBS]
    ln_s = [math.log(v) for v in SIM]
    population = statistics.pvariance(ln_o) - statistics.pvariance(ln_s)
    sample = statistics.variance(ln_o) - statistics.variance(ln_s)
    result = he.mean_var(SIM, OBS)
    assert result == approx(population) or result == approx(sample)


def test_mean_var__scaled_simulation_is_zero():
    # Identity: var(ln cO) = var(ln c + ln O) = var(ln O).
    assert he.mean_var(3 * OBS, OBS) == approx(0.0)


def test_mean_var__swapping_arguments_flips_sign():
    # Identity: a - b = -(b - a).
    assert he.mean_var(OBS, SIM) == approx(-he.mean_var(SIM, OBS))


# mle
def test_mle__hand_worked_value():
    # Documented formula: mean of ln [2, 1/2, 2, 1].
    assert he.mle(SIM, OBS) == approx(LN2 / 4)


def test_mle__opposite_errors_cancel():
    # Identity: ln 2 + ln 1/2 = 0.
    assert he.mle(np.array([2.0, 2.0]), np.array([1.0, 4.0])) == approx(0.0)


def test_mle__under_prediction_is_negative():
    # Identity: ln(1/2) = -ln 2.
    assert he.mle(OBS / 2, OBS) == approx(-LN2)


# msle
def test_msle__hand_worked_value():
    # Documented formula: mean of ln(S/O)^2.
    assert he.msle(SIM, OBS) == approx(3 * LN2**2 / 4)


def test_msle__symmetric_in_arguments():
    # Identity: ln(a/b)^2 = ln(b/a)^2.
    assert he.msle(OBS, SIM) == approx(3 * LN2**2 / 4)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_msle__nan_pair_is_removed():
    # Docstring replace_nan=None: a NaN in either array removes that index from both.
    sim = np.append(SIM, [np.nan, 3.0])
    obs = np.append(OBS, [3.0, np.nan])
    assert he.msle(sim, obs) == approx(3 * LN2**2 / 4)


# nse
def test_nse__hand_worked_value():
    # Documented formula: 1 - 21/9.
    assert he.nse(SIM, OBS) == approx(-4 / 3)


def test_nse__perfect_simulation_is_one():
    # Identity: zero residuals give 1 - 0.
    assert he.nse(OBS, OBS) == approx(1.0)


def test_nse__mean_of_observations_is_zero():
    # Identity: S = mean(O) makes numerator equal to denominator.
    assert he.nse(np.full(4, 3.5), OBS) == approx(0.0)


# pearson_r
def test_pearson_r__hand_worked_value():
    # Documented formula, sums worked at the top of the file.
    assert he.pearson_r(SIM, OBS) == approx(R)


def test_pearson_r__positive_linear_transform_is_one():
    # Docstring Range: 1 is perfect positive correlation.
    assert he.pearson_r(2 * OBS + 3, OBS) == approx(1.0)


def test_pearson_r__negative_linear_transform_is_minus_one():
    # Docstring Range: -1 is perfect negative correlation.
    assert he.pearson_r(10 - OBS, OBS) == approx(-1.0)


# rmse
def test_rmse__hand_worked_value():
    # Documented formula: sqrt(21 / 4).
    assert he.rmse(SIM, OBS) == approx(math.sqrt(21) / 2)


def test_rmse__constant_offset():
    # Identity: S = O - 3 gives sqrt(9) = 3.
    assert he.rmse(OBS - 3, OBS) == approx(3.0)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_rmse__replace_nan_substitutes_value():
    # Docstring replace_nan: NaN becomes the given value, so errors are [1, -2].
    sim = np.array([np.nan, 2.0])
    obs = np.array([1.0, 4.0])
    assert he.rmse(sim, obs, replace_nan=2.0) == approx(math.sqrt(2.5))
