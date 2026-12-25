"""Tests whose expected values come from the docstring formulas or mathematical identities."""

import numpy as np
import pytest
from numpy import log as ln

import HydroErr.HydroErr as he

# Shared data. S/O = (2, 1/2, 3), S-O = (1, -2, 6), mean(O) = 8/3, mean(S) = 13/3.
SIM = np.array([2.0, 2.0, 9.0])
OBS = np.array([1.0, 4.0, 3.0])


def approx(value):
    return pytest.approx(value, rel=1e-12, abs=1e-12)


# acc: ACC = (1/n) sum((S-Sbar)(O-Obar)) / (sigma_o sigma_s).
# The docstring does not define sigma. The population standard deviation is used here because
# it is the one that satisfies the documented "1 indicates perfect correlation".
def test_acc__matches_formula():
    # docstring formula: (1/3)(7/3) / sqrt((14/9)(98/9)) = 1/(2 sqrt 7)
    assert he.acc(SIM, OBS) == approx(1 / (2 * np.sqrt(7)))


def test_acc__perfect_positive_correlation_is_one():
    # docstring Range: 1 indicates perfect correlation
    assert he.acc(2 * OBS + 5, OBS) == approx(1)


def test_acc__perfect_negative_correlation_is_minus_one():
    # docstring Range: -1 indicates perfect negative correlation
    assert he.acc(20 - 2 * OBS, OBS) == approx(-1)


def test_acc__invariant_to_shift_and_positive_scale():
    # identity: standardized anomalies do not change under a*x + b with a > 0
    assert he.acc(3 * SIM + 7, OBS) == approx(he.acc(SIM, OBS))


# h1_mhe: mean of (S-O)/O
def test_h1_mhe__matches_formula():
    # docstring formula: (1 - 1/2 + 2) / 3
    assert he.h1_mhe(SIM, OBS) == approx(5 / 6)


def test_h1_mhe__perfect_simulation_is_zero():
    assert he.h1_mhe(OBS, OBS) == approx(0)  # identity: S-O = 0


def test_h1_mhe__keeps_sign_of_bias():
    assert he.h1_mhe(0.5 * OBS, OBS) == approx(-0.5)  # formula: (0.5 O - O)/O


def test_h1_mhe__scale_invariant():
    assert he.h1_mhe(10 * SIM, 10 * OBS) == approx(5 / 6)  # identity: factor cancels


# h7: H = (S-O)/min(O_i, S_i). For the shared data min = (1, 2, 3), so H = (1, -1, 2).
def test_h7_mhe__matches_formula():
    assert he.h7_mhe(SIM, OBS) == approx(2 / 3)  # docstring formula


def test_h7_mhe__perfect_simulation_is_zero():
    assert he.h7_mhe(OBS, OBS) == approx(0)  # identity: S-O = 0


def test_h7_mhe__swapping_arguments_negates():
    # identity: min is symmetric and S-O is antisymmetric
    assert he.h7_mhe(OBS, SIM) == approx(-he.h7_mhe(SIM, OBS))


def test_h7_mahe__matches_formula():
    assert he.h7_mahe(SIM, OBS) == approx(4 / 3)  # docstring formula


def test_h7_mahe__perfect_simulation_is_zero():
    assert he.h7_mahe(OBS, OBS) == approx(0)  # identity


def test_h7_mahe__symmetric_in_arguments():
    # identity: |S-O|/min(S,O) is symmetric
    assert he.h7_mahe(OBS, SIM) == approx(he.h7_mahe(SIM, OBS))


def test_h7_rmshe__matches_formula():
    assert he.h7_rmshe(SIM, OBS) == approx(np.sqrt(2))  # docstring formula: sqrt(6/3)


def test_h7_rmshe__perfect_simulation_is_zero():
    assert he.h7_rmshe(OBS, OBS) == approx(0)  # identity


def test_h7_rmshe__symmetric_in_arguments():
    assert he.h7_rmshe(OBS, SIM) == approx(he.h7_rmshe(SIM, OBS))  # identity: H^2 symmetric


# h8: H = (S-O)/max(O_i, S_i). For the shared data max = (2, 4, 9), so H = (1/2, -1/2, 2/3).
def test_h8_mhe__matches_formula():
    assert he.h8_mhe(SIM, OBS) == approx(2 / 9)  # docstring formula


def test_h8_mhe__perfect_simulation_is_zero():
    assert he.h8_mhe(OBS, OBS) == approx(0)  # identity


def test_h8_mhe__swapping_arguments_negates():
    assert he.h8_mhe(OBS, SIM) == approx(-he.h8_mhe(SIM, OBS))  # identity: antisymmetric


def test_h8_mahe__matches_formula():
    assert he.h8_mahe(SIM, OBS) == approx(5 / 9)  # docstring formula


def test_h8_mahe__perfect_simulation_is_zero():
    assert he.h8_mahe(OBS, OBS) == approx(0)  # identity


def test_h8_mahe__symmetric_in_arguments():
    assert he.h8_mahe(OBS, SIM) == approx(he.h8_mahe(SIM, OBS))  # identity


def test_h8_rmshe__matches_formula():
    assert he.h8_rmshe(SIM, OBS) == approx(np.sqrt(17 / 54))  # docstring formula


def test_h8_rmshe__perfect_simulation_is_zero():
    assert he.h8_rmshe(OBS, OBS) == approx(0)  # identity


def test_h8_rmshe__symmetric_in_arguments():
    assert he.h8_rmshe(OBS, SIM) == approx(he.h8_rmshe(SIM, OBS))  # identity


# h10 and the log errors use H = ln(S/O) = (ln 2, -ln 2, ln 3).
def test_h10_mhe__matches_formula():
    assert he.h10_mhe(SIM, OBS) == approx(ln(3) / 3)  # docstring formula


def test_h10_mhe__perfect_simulation_is_zero():
    assert he.h10_mhe(OBS, OBS) == approx(0)  # identity: ln 1 = 0


def test_h10_mhe__scale_invariant():
    assert he.h10_mhe(10 * SIM, 10 * OBS) == approx(he.h10_mhe(SIM, OBS))  # identity of ln(S/O)


def test_h10_mahe__matches_formula():
    assert he.h10_mahe(SIM, OBS) == approx((2 * ln(2) + ln(3)) / 3)  # docstring formula


def test_h10_mahe__perfect_simulation_is_zero():
    assert he.h10_mahe(OBS, OBS) == approx(0)  # identity


def test_h10_mahe__symmetric_in_arguments():
    assert he.h10_mahe(OBS, SIM) == approx(he.h10_mahe(SIM, OBS))  # identity: |ln(a/b)|


def test_h10_rmshe__matches_formula():
    expected = np.sqrt((2 * ln(2) ** 2 + ln(3) ** 2) / 3)  # docstring formula
    assert he.h10_rmshe(SIM, OBS) == approx(expected)


def test_h10_rmshe__perfect_simulation_is_zero():
    assert he.h10_rmshe(OBS, OBS) == approx(0)  # identity


def test_h10_rmshe__constant_ratio():
    assert he.h10_rmshe(2 * OBS, OBS) == approx(ln(2))  # formula: every H = ln 2


def test_mle__matches_formula():
    assert he.mle(SIM, OBS) == approx(ln(3) / 3)  # docstring formula


def test_mle__perfect_simulation_is_zero():
    assert he.mle(OBS, OBS) == approx(0)  # identity


def test_mle__constant_ratio():
    assert he.mle(2 * OBS, OBS) == approx(ln(2))  # formula: every ln(S/O) = ln 2


def test_male__matches_formula():
    assert he.male(SIM, OBS) == approx((2 * ln(2) + ln(3)) / 3)  # docstring formula


def test_male__perfect_simulation_is_zero():
    assert he.male(OBS, OBS) == approx(0)  # identity


def test_male__over_and_under_prediction_count_equally():
    assert he.male(2 * OBS, OBS) == approx(he.male(0.5 * OBS, OBS))  # |ln 2| = |ln 1/2|


def test_msle__matches_formula():
    assert he.msle(SIM, OBS) == approx((2 * ln(2) ** 2 + ln(3) ** 2) / 3)  # docstring formula


def test_msle__perfect_simulation_is_zero():
    assert he.msle(OBS, OBS) == approx(0)  # identity


def test_msle__constant_ratio():
    assert he.msle(2 * OBS, OBS) == approx(ln(2) ** 2)  # formula


def test_mape__matches_formula():
    assert he.mape(SIM, OBS) == approx(350 / 3)  # docstring formula: (100/3)(1 + 1/2 + 2)


def test_mape__perfect_simulation_is_zero():
    assert he.mape(OBS, OBS) == approx(0)  # docstring Range: 0% is perfect


def test_mape__ten_percent_over_is_ten():
    assert he.mape(1.1 * OBS, OBS) == approx(10)  # formula


def test_mapd__matches_formula():
    # docstring formula: 100% * 9/8, on the same percent scale as MAPE
    assert he.mapd(SIM, OBS) == approx(112.5)


def test_mapd__perfect_simulation_is_zero():
    assert he.mapd(OBS, OBS) == approx(0)  # identity


def test_mapd__ten_percent_over_is_ten():
    assert he.mapd(1.1 * OBS, OBS) == approx(10)  # formula, percent scale


# mean_var: var(ln O) - var(ln S). The docstring does not say which variance; population is assumed.
def test_mean_var__matches_formula():
    obs = np.array([1.0, 2.0, 4.0])  # var(ln O) = (2/3) ln^2 2
    sim = np.array([1.0, 4.0, 16.0])  # var(ln S) = (8/3) ln^2 2
    assert he.mean_var(sim, obs) == approx(-2 * ln(2) ** 2)


def test_mean_var__perfect_simulation_is_zero():
    assert he.mean_var(OBS, OBS) == approx(0)  # identity: a - a


def test_mean_var__constant_ratio_is_zero():
    assert he.mean_var(3 * OBS, OBS) == approx(0)  # identity: var(x + c) = var(x)


def test_mean_var__swapping_arguments_negates():
    assert he.mean_var(OBS, SIM) == approx(-he.mean_var(SIM, OBS))  # formula is antisymmetric


def test_nse__matches_formula():
    assert he.nse(SIM, OBS) == approx(-109 / 14)  # docstring formula: 1 - 41/(14/3)


def test_nse__perfect_simulation_is_one():
    assert he.nse(OBS, OBS) == approx(1)  # formula: 1 - 0


def test_nse__observed_mean_as_prediction_is_zero():
    assert he.nse(np.full(3, OBS.mean()), OBS) == approx(0)  # formula: 1 - 1


def test_pearson_r__matches_formula():
    assert he.pearson_r(SIM, OBS) == approx(1 / (2 * np.sqrt(7)))  # docstring formula


@pytest.mark.parametrize(("slope", "expected"), [(2, 1), (-2, -1)])
def test_pearson_r__linear_relation_gives_unit_correlation(slope, expected):
    assert he.pearson_r(slope * OBS + 20, OBS) == approx(expected)  # docstring Range


def test_pearson_r__symmetric_in_arguments():
    assert he.pearson_r(OBS, SIM) == approx(he.pearson_r(SIM, OBS))  # formula is symmetric


def test_rmse__matches_formula():
    assert he.rmse(SIM, OBS) == approx(np.sqrt(41 / 3))  # docstring formula


def test_rmse__perfect_simulation_is_zero():
    assert he.rmse(OBS, OBS) == approx(0)  # identity


def test_rmse__constant_offset():
    assert he.rmse(OBS - 2, OBS) == approx(2)  # formula: sqrt(mean(4))


def test_rmse__removes_nan_pairs_with_warning():
    # parameter docs: without replace_nan, rows holding NaN in either array are dropped
    sim = np.append(SIM, [np.nan, 5.0])
    obs = np.append(OBS, [5.0, np.nan])
    with pytest.warns(UserWarning):
        result = he.rmse(sim, obs)
    assert result == approx(np.sqrt(41 / 3))
