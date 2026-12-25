"""Unit tests for selected HydroErr metrics.

Expected values come only from the formulas written in each function's docstring, from
the mathematical identities named next to each test, or from the hand-worked literals
noted in the comments. Docstring example outputs and the implementation bodies were not
used to derive expected values.

Shared dataset (hand-checkable):
    S0 = [2, 4, 6, 8]     simulated
    O0 = [1, 4, 3, 10]    observed
    S0 - O0          = [ 1,  0,  3, -2]
    S0 / O0          = [ 2,  1,  2, 0.8]
    mean(O0)         = 4.5,   sum (O0 - mean(O0))^2 = 45
    mean(S0)         = 5,     sum (S0 - mean(S0))^2 = 20
    sum (S0 - O0)^2  = 14,    sum |O0| = 18,   sum |S0 - O0| = 6
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

S0 = np.array([2.0, 4.0, 6.0, 8.0])
O0 = np.array([1.0, 4.0, 3.0, 10.0])
KEEP_WITHOUT_1 = np.array([True, False, True, True])
KEEP_WITHOUT_2 = np.array([True, True, False, True])
KEEP_WITHOUT_3 = np.array([True, True, True, False])


# ---------------------------------------------------------------------------
# Reference implementations, written from the documented formulas only.
# ---------------------------------------------------------------------------

def _ref_mle(S, O):
    # MLE = (1/n) sum ln(S_i / O_i)            (docstring formula, Tornquist et al. 1985)
    return float(np.mean(np.log(S / O)))


def _ref_male(S, O):
    # MALE = (1/n) sum |ln(S_i / O_i)|         (docstring formula)
    return float(np.mean(np.abs(np.log(S / O))))


def _ref_msle(S, O):
    # MSLE = (1/n) sum (ln(S_i / O_i))^2       (docstring formula)
    return float(np.mean(np.log(S / O) ** 2))


def _ref_rmse(S, O):
    # RMSE = sqrt((1/n) sum (S_i - O_i)^2)      (docstring formula)
    return float(np.sqrt(np.mean((S - O) ** 2)))


def _ref_pearson_r(S, O):
    # Docstring formula: sum (O-Obar)(S-Sbar) / (sqrt(sum (O-Obar)^2) sqrt(sum (S-Sbar)^2))
    so = S - S.mean()
    oo = O - O.mean()
    return float(np.sum(oo * so) / (np.sqrt(np.sum(oo ** 2)) * np.sqrt(np.sum(so ** 2))))


def _ref_acc(S, O):
    # ACC = (1/n) sum (S-Sbar)(O-Obar) / (sigma_o sigma_s).
    # sigma is the population standard deviation (ddof=0); this is the only convention
    # under which the documented range (-1 to 1, and 1 for perfect correlation) holds.
    n = len(S)
    return float(np.sum((S - S.mean()) * (O - O.mean())) / n / (np.std(O) * np.std(S)))


def _ref_mape(S, O):
    # MAPE = (100% / n) sum |(S_i - O_i) / O_i|    (docstring formula, percent scale)
    return float(100.0 * np.mean(np.abs((S - O) / O)))


def _ref_mapd(S, O):
    # MAPD = 100% * sum |S_i - O_i| / sum |O_i|    (docstring formula, percent scale)
    return float(100.0 * np.sum(np.abs(S - O)) / np.sum(np.abs(O)))


def _ref_nse(S, O):
    # NSE = 1 - sum (S_i - O_i)^2 / sum (O_i - Obar)^2  (docstring formula, Nash & Sutcliffe 1970)
    return float(1.0 - np.sum((S - O) ** 2) / np.sum((O - O.mean()) ** 2))


def _H(S, O, kind):
    # H-family error terms, as written in each docstring (Tornquist et al. 1985).
    if kind == "h1":
        return (S - O) / O
    if kind == "h7":
        return (S - O) / np.minimum(O, S)
    if kind == "h8":
        return (S - O) / np.maximum(O, S)
    if kind == "h10":
        return np.log(S / O)
    raise ValueError(kind)


def _ref_H_mhe(S, O, kind):
    return float(np.mean(_H(S, O, kind)))


def _ref_H_mahe(S, O, kind):
    return float(np.mean(np.abs(_H(S, O, kind))))


def _ref_H_rmshe(S, O, kind):
    return float(np.sqrt(np.mean(_H(S, O, kind) ** 2)))


def _ref_h1_mhe(S, O):
    return _ref_H_mhe(S, O, "h1")


def _ref_h7_mhe(S, O):
    return _ref_H_mhe(S, O, "h7")


def _ref_h7_mahe(S, O):
    return _ref_H_mahe(S, O, "h7")


def _ref_h7_rmshe(S, O):
    return _ref_H_rmshe(S, O, "h7")


def _ref_h8_mhe(S, O):
    return _ref_H_mhe(S, O, "h8")


def _ref_h8_mahe(S, O):
    return _ref_H_mahe(S, O, "h8")


def _ref_h8_rmshe(S, O):
    return _ref_H_rmshe(S, O, "h8")


def _ref_h10_mhe(S, O):
    return _ref_H_mhe(S, O, "h10")


def _ref_h10_mahe(S, O):
    return _ref_H_mahe(S, O, "h10")


def _ref_h10_rmshe(S, O):
    return _ref_H_rmshe(S, O, "h10")


def _ref_mean_var(S, O):
    # MV = var(ln O_i) - var(ln S_i), population variance (ddof=0).
    return float(np.var(np.log(O)) - np.var(np.log(S)))


# ---------------------------------------------------------------------------
# Shared checks for the treatment parameters, documented in every function's docstring.
# ---------------------------------------------------------------------------

def _close(actual, expected):
    assert float(actual) == pytest.approx(expected, rel=1e-9, abs=1e-12)


def _check_nan_pair_removed(func, ref):
    S = S0.copy()
    S[1] = np.nan
    _close(func(S, O0), ref(S0[KEEP_WITHOUT_1], O0[KEEP_WITHOUT_1]))


def _check_replace_nan(func, ref):
    S = S0.copy()
    S[1] = np.nan
    expected_S = S0.copy()
    expected_S[1] = 1.0
    _close(func(S, O0, replace_nan=1.0), ref(expected_S, O0))


def _check_inf_pair_removed(func, ref):
    S = S0.copy()
    S[2] = np.inf
    _close(func(S, O0), ref(S0[KEEP_WITHOUT_2], O0[KEEP_WITHOUT_2]))


def _check_replace_inf(func, ref):
    S = S0.copy()
    S[2] = np.inf
    expected_S = S0.copy()
    expected_S[2] = 100.0
    _close(func(S, O0, replace_inf=100.0), ref(expected_S, O0))


def _check_remove_neg(func, ref):
    O = O0.copy()
    O[3] = -10.0
    _close(func(S0, O, remove_neg=True), ref(S0[KEEP_WITHOUT_3], O0[KEEP_WITHOUT_3]))


def _check_remove_zero(func, ref):
    O = O0.copy()
    O[1] = 0.0
    _close(func(S0, O, remove_zero=True), ref(S0[KEEP_WITHOUT_1], O0[KEEP_WITHOUT_1]))


# ---------------------------------------------------------------------------
# mle
# ---------------------------------------------------------------------------

def test_mle__known_value_small_example():
    # ln ratios are [ln2, 0, ln2, ln0.8]; hand-sum = (2 ln2 + ln0.8) / 4 = 0.29078770245...
    _close(he.mle(S0, O0), (2 * np.log(2) + np.log(0.8)) / 4)


def test_mle__perfect_match_is_zero():
    _close(he.mle(O0, O0), 0.0)


def test_mle__antisymmetric_under_swap():
    # ln(S/O) = -ln(O/S), so swapping the arguments flips the sign.
    _close(he.mle(S0, O0), -he.mle(O0, S0))


def test_mle__scale_invariant():
    # ln(cS / cO) = ln(S / O).
    _close(he.mle(3 * S0, 3 * O0), he.mle(S0, O0))


def test_mle__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.mle, _ref_mle)


def test_mle__replace_nan_substitutes_value():
    _check_replace_nan(he.mle, _ref_mle)


def test_mle__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.mle, _ref_mle)


def test_mle__replace_inf_substitutes_value():
    _check_replace_inf(he.mle, _ref_mle)


def test_mle__remove_neg_removes_pair():
    _check_remove_neg(he.mle, _ref_mle)


def test_mle__remove_zero_removes_pair():
    _check_remove_zero(he.mle, _ref_mle)


# ---------------------------------------------------------------------------
# male
# ---------------------------------------------------------------------------

def test_male__known_value_small_example():
    # |ln ratios| sum = 2 ln2 + ln(1.25) = ln5, so MALE = ln(5) / 4 = 0.40235947810852...
    _close(he.male(S0, O0), np.log(5) / 4)


def test_male__perfect_match_is_zero():
    _close(he.male(O0, O0), 0.0)


def test_male__symmetric_under_swap():
    # |ln(S/O)| = |ln(O/S)|.
    _close(he.male(S0, O0), he.male(O0, S0))


def test_male__at_least_absolute_mle():
    # Mean of absolute values is at least the absolute value of the mean.
    assert he.male(S0, O0) >= abs(he.mle(S0, O0)) - 1e-15


def test_male__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.male, _ref_male)


def test_male__replace_nan_substitutes_value():
    _check_replace_nan(he.male, _ref_male)


def test_male__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.male, _ref_male)


def test_male__replace_inf_substitutes_value():
    _check_replace_inf(he.male, _ref_male)


def test_male__remove_neg_removes_pair():
    _check_remove_neg(he.male, _ref_male)


def test_male__remove_zero_removes_pair():
    _check_remove_zero(he.male, _ref_male)


# ---------------------------------------------------------------------------
# msle
# ---------------------------------------------------------------------------

def test_msle__known_value_small_example():
    # (ln2^2 + 0 + ln2^2 + ln0.8^2) / 4
    _close(he.msle(S0, O0), (2 * np.log(2) ** 2 + np.log(0.8) ** 2) / 4)


def test_msle__perfect_match_is_zero():
    _close(he.msle(O0, O0), 0.0)


def test_msle__symmetric_under_swap():
    # (ln(S/O))^2 = (ln(O/S))^2.
    _close(he.msle(S0, O0), he.msle(O0, S0))


def test_msle__at_least_square_of_male():
    # E[X^2] >= (E|X|)^2 (Jensen / Cauchy-Schwarz).
    assert he.msle(S0, O0) >= he.male(S0, O0) ** 2 - 1e-15


def test_msle__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.msle, _ref_msle)


def test_msle__replace_nan_substitutes_value():
    _check_replace_nan(he.msle, _ref_msle)


def test_msle__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.msle, _ref_msle)


def test_msle__replace_inf_substitutes_value():
    _check_replace_inf(he.msle, _ref_msle)


def test_msle__remove_neg_removes_pair():
    _check_remove_neg(he.msle, _ref_msle)


def test_msle__remove_zero_removes_pair():
    _check_remove_zero(he.msle, _ref_msle)


# ---------------------------------------------------------------------------
# rmse
# ---------------------------------------------------------------------------

def test_rmse__known_value_small_example():
    # S-O = [1, 0, 3, -2]; squares sum 14; mean 3.5; RMSE = sqrt(3.5).
    _close(he.rmse(S0, O0), np.sqrt(3.5))


def test_rmse__perfect_match_is_zero():
    _close(he.rmse(O0, O0), 0.0)


def test_rmse__constant_offset_gives_absolute_offset():
    # S = O + c gives every residual equal to c.
    _close(he.rmse(O0 + 2.5, O0), 2.5)


def test_rmse__scales_linearly_with_units():
    # RMSE(cS, cO) = |c| RMSE(S, O).
    _close(he.rmse(2 * S0, 2 * O0), 2 * he.rmse(S0, O0))


def test_rmse__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.rmse, _ref_rmse)


def test_rmse__replace_nan_substitutes_value():
    _check_replace_nan(he.rmse, _ref_rmse)


def test_rmse__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.rmse, _ref_rmse)


def test_rmse__replace_inf_substitutes_value():
    _check_replace_inf(he.rmse, _ref_rmse)


def test_rmse__remove_neg_removes_pair():
    _check_remove_neg(he.rmse, _ref_rmse)


def test_rmse__remove_zero_removes_pair():
    _check_remove_zero(he.rmse, _ref_rmse)


# ---------------------------------------------------------------------------
# pearson_r
# ---------------------------------------------------------------------------

def test_pearson_r__known_value_small_example():
    # Sum (O-4.5)(S-5) = 26; sum (O-4.5)^2 = 45; sum (S-5)^2 = 20; r = 26 / sqrt(900) = 13/15.
    _close(he.pearson_r(S0, O0), 13 / 15)


def test_pearson_r__exact_linear_relation_is_one():
    # Perfect positive linear relation: r = 1 (docstring range).
    _close(he.pearson_r(3 * O0 + 1, O0), 1.0)


def test_pearson_r__invariant_to_positive_affine_transform():
    # r(aS + b, O) = r(S, O) for a > 0.
    _close(he.pearson_r(2 * S0 + 5, O0), he.pearson_r(S0, O0))


def test_pearson_r__negative_slope_flips_sign():
    # r(-S, O) = -r(S, O).
    _close(he.pearson_r(-S0, O0), -he.pearson_r(S0, O0))


def test_pearson_r__symmetric_under_swap():
    _close(he.pearson_r(S0, O0), he.pearson_r(O0, S0))


def test_pearson_r__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.pearson_r, _ref_pearson_r)


def test_pearson_r__replace_nan_substitutes_value():
    _check_replace_nan(he.pearson_r, _ref_pearson_r)


def test_pearson_r__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.pearson_r, _ref_pearson_r)


def test_pearson_r__replace_inf_substitutes_value():
    _check_replace_inf(he.pearson_r, _ref_pearson_r)


def test_pearson_r__remove_neg_removes_pair():
    _check_remove_neg(he.pearson_r, _ref_pearson_r)


def test_pearson_r__remove_zero_removes_pair():
    _check_remove_zero(he.pearson_r, _ref_pearson_r)


# ---------------------------------------------------------------------------
# acc
# ---------------------------------------------------------------------------

def test_acc__known_value_small_example():
    # With population sigma, ACC equals the Pearson form: 26/30 = 13/15.
    _close(he.acc(S0, O0), 13 / 15)


def test_acc__equals_pearson_r_identity():
    # With sigma = population std, (1/n) sum(dS dO) / (sigma_s sigma_o) = sum(dS dO) / sqrt(sum dS^2 sum dO^2).
    _close(he.acc(S0, O0), _ref_pearson_r(S0, O0))


def test_acc__perfect_positive_correlation_is_one():
    # Docstring: 1 indicates perfect correlation of the anomaly patterns.
    _close(he.acc(2 * O0 + 3, O0), 1.0)


def test_acc__perfect_negative_correlation_is_minus_one():
    # Docstring: -1 indicates perfect negative correlation of the anomaly patterns.
    _close(he.acc(-2 * O0 + 3, O0), -1.0)


def test_acc__invariant_to_constant_shift_of_simulated():
    # Anomalies remove the mean, so adding a constant to S leaves ACC unchanged.
    _close(he.acc(S0 + 100.0, O0), he.acc(S0, O0))


def test_acc__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.acc, _ref_acc)


def test_acc__replace_nan_substitutes_value():
    _check_replace_nan(he.acc, _ref_acc)


def test_acc__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.acc, _ref_acc)


def test_acc__replace_inf_substitutes_value():
    _check_replace_inf(he.acc, _ref_acc)


def test_acc__remove_neg_removes_pair():
    _check_remove_neg(he.acc, _ref_acc)


def test_acc__remove_zero_removes_pair():
    _check_remove_zero(he.acc, _ref_acc)


# ---------------------------------------------------------------------------
# mape
# ---------------------------------------------------------------------------

def test_mape__known_value_small_example():
    # |S-O|/O = [1, 0, 1, 0.2]; mean 0.55; MAPE = 55 (percent).
    _close(he.mape(S0, O0), 55.0)


def test_mape__perfect_match_is_zero():
    _close(he.mape(O0, O0), 0.0)


def test_mape__reports_percent_scale():
    # S = 1.1 O gives an error of 10% on every point.
    _close(he.mape(1.1 * O0, O0), 10.0)


def test_mape__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.mape, _ref_mape)


def test_mape__replace_nan_substitutes_value():
    _check_replace_nan(he.mape, _ref_mape)


def test_mape__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.mape, _ref_mape)


def test_mape__replace_inf_substitutes_value():
    _check_replace_inf(he.mape, _ref_mape)


def test_mape__remove_neg_removes_pair():
    _check_remove_neg(he.mape, _ref_mape)


def test_mape__remove_zero_removes_pair():
    _check_remove_zero(he.mape, _ref_mape)


# ---------------------------------------------------------------------------
# mapd
# ---------------------------------------------------------------------------

def test_mapd__known_value_small_example():
    # sum |S-O| = 6; sum |O| = 18; MAPD = 100 * 6 / 18 = 33.33...
    _close(he.mapd(S0, O0), 100.0 * 6 / 18)


def test_mapd__perfect_match_is_zero():
    _close(he.mapd(O0, O0), 0.0)


def test_mapd__reports_percent_scale():
    # S = 1.1 O gives sum|S-O| = 0.1 sum|O|, so MAPD = 10 (percent, as in the docstring formula).
    _close(he.mapd(1.1 * O0, O0), 10.0)


def test_mapd__constant_offset_uses_sum_of_observed():
    # S = O + 1: sum |S-O| = 4, sum |O| = 18, MAPD = 100 * 4 / 18.
    _close(he.mapd(O0 + 1.0, O0), 100.0 * 4 / 18)


def test_mapd__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.mapd, _ref_mapd)


def test_mapd__replace_nan_substitutes_value():
    _check_replace_nan(he.mapd, _ref_mapd)


def test_mapd__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.mapd, _ref_mapd)


def test_mapd__replace_inf_substitutes_value():
    _check_replace_inf(he.mapd, _ref_mapd)


def test_mapd__remove_neg_removes_pair():
    _check_remove_neg(he.mapd, _ref_mapd)


def test_mapd__remove_zero_removes_pair():
    _check_remove_zero(he.mapd, _ref_mapd)


# ---------------------------------------------------------------------------
# nse
# ---------------------------------------------------------------------------

def test_nse__known_value_small_example():
    # 1 - 14 / 45 = 31 / 45.
    _close(he.nse(S0, O0), 31 / 45)


def test_nse__perfect_match_is_one():
    _close(he.nse(O0, O0), 1.0)


def test_nse__mean_of_observed_predictor_is_zero():
    # Benchmark predictor: S = mean(O) everywhere gives NSE = 0 exactly.
    _close(he.nse(np.full(4, O0.mean()), O0), 0.0)


def test_nse__constant_offset_formula():
    # S = O + c: NSE = 1 - n c^2 / sum (O - Obar)^2 = 1 - 4 / 45 for c = 1.
    _close(he.nse(O0 + 1.0, O0), 1 - 4 / 45)


def test_nse__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.nse, _ref_nse)


def test_nse__replace_nan_substitutes_value():
    _check_replace_nan(he.nse, _ref_nse)


def test_nse__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.nse, _ref_nse)


def test_nse__replace_inf_substitutes_value():
    _check_replace_inf(he.nse, _ref_nse)


def test_nse__remove_neg_removes_pair():
    _check_remove_neg(he.nse, _ref_nse)


def test_nse__remove_zero_removes_pair():
    _check_remove_zero(he.nse, _ref_nse)


# ---------------------------------------------------------------------------
# h1_mhe   H1 = (S - O) / O
# ---------------------------------------------------------------------------

def test_h1_mhe__known_value_small_example():
    # H1 = [1, 0, 1, -0.2]; mean = 0.45.
    _close(he.h1_mhe(S0, O0), 0.45)


def test_h1_mhe__perfect_match_is_zero():
    _close(he.h1_mhe(O0, O0), 0.0)


def test_h1_mhe__double_simulated_gives_one():
    # S = 2O gives H1 = 1 at every point.
    _close(he.h1_mhe(2 * O0, O0), 1.0)


def test_h1_mhe__half_simulated_gives_minus_half():
    # S = O/2 gives H1 = -1/2 at every point.
    _close(he.h1_mhe(O0 / 2, O0), -0.5)


def test_h1_mhe__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.h1_mhe, _ref_h1_mhe)


def test_h1_mhe__replace_nan_substitutes_value():
    _check_replace_nan(he.h1_mhe, _ref_h1_mhe)


def test_h1_mhe__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.h1_mhe, _ref_h1_mhe)


def test_h1_mhe__replace_inf_substitutes_value():
    _check_replace_inf(he.h1_mhe, _ref_h1_mhe)


def test_h1_mhe__remove_neg_removes_pair():
    _check_remove_neg(he.h1_mhe, _ref_h1_mhe)


def test_h1_mhe__remove_zero_removes_pair():
    _check_remove_zero(he.h1_mhe, _ref_h1_mhe)


# ---------------------------------------------------------------------------
# h7 family   H7 = (S - O) / min(O, S)
# ---------------------------------------------------------------------------

def test_h7_mhe__known_value_small_example():
    # H7 = [1, 0, 1, -0.25]; mean = 7/16 = 0.4375.
    _close(he.h7_mhe(S0, O0), 0.4375)


def test_h7_mhe__perfect_match_is_zero():
    _close(he.h7_mhe(O0, O0), 0.0)


def test_h7_mhe__double_simulated_gives_one():
    # S = 2O: (O) / min(O, 2O) = O / O = 1.
    _close(he.h7_mhe(2 * O0, O0), 1.0)


def test_h7_mhe__half_simulated_gives_minus_one():
    # S = O/2: (-O/2) / min(O, O/2) = -1.
    _close(he.h7_mhe(O0 / 2, O0), -1.0)


def test_h7_mhe__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.h7_mhe, _ref_h7_mhe)


def test_h7_mhe__replace_nan_substitutes_value():
    _check_replace_nan(he.h7_mhe, _ref_h7_mhe)


def test_h7_mhe__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.h7_mhe, _ref_h7_mhe)


def test_h7_mhe__replace_inf_substitutes_value():
    _check_replace_inf(he.h7_mhe, _ref_h7_mhe)


def test_h7_mhe__remove_neg_removes_pair():
    _check_remove_neg(he.h7_mhe, _ref_h7_mhe)


def test_h7_mhe__remove_zero_removes_pair():
    _check_remove_zero(he.h7_mhe, _ref_h7_mhe)


def test_h7_mahe__known_value_small_example():
    # |H7| = [1, 0, 1, 0.25]; mean = 9/16 = 0.5625.
    _close(he.h7_mahe(S0, O0), 0.5625)


def test_h7_mahe__double_simulated_gives_one():
    _close(he.h7_mahe(2 * O0, O0), 1.0)


def test_h7_mahe__half_simulated_gives_one():
    # |H7| = 1 for S = O/2.
    _close(he.h7_mahe(O0 / 2, O0), 1.0)


def test_h7_mahe__at_least_absolute_h7_mhe():
    assert he.h7_mahe(S0, O0) >= abs(he.h7_mhe(S0, O0)) - 1e-15


def test_h7_mahe__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.h7_mahe, _ref_h7_mahe)


def test_h7_mahe__replace_nan_substitutes_value():
    _check_replace_nan(he.h7_mahe, _ref_h7_mahe)


def test_h7_mahe__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.h7_mahe, _ref_h7_mahe)


def test_h7_mahe__replace_inf_substitutes_value():
    _check_replace_inf(he.h7_mahe, _ref_h7_mahe)


def test_h7_mahe__remove_neg_removes_pair():
    _check_remove_neg(he.h7_mahe, _ref_h7_mahe)


def test_h7_mahe__remove_zero_removes_pair():
    _check_remove_zero(he.h7_mahe, _ref_h7_mahe)


def test_h7_rmshe__known_value_small_example():
    # H7^2 = [1, 0, 1, 1/16]; mean = 2.0625 / 4 = 0.515625; RMSHE = sqrt(0.515625).
    _close(he.h7_rmshe(S0, O0), np.sqrt(0.515625))


def test_h7_rmshe__double_simulated_gives_one():
    _close(he.h7_rmshe(2 * O0, O0), 1.0)


def test_h7_rmshe__half_simulated_gives_one():
    _close(he.h7_rmshe(O0 / 2, O0), 1.0)


def test_h7_rmshe__at_least_mean_absolute_h7():
    # Power-mean inequality: RMS >= mean of absolute values.
    assert he.h7_rmshe(S0, O0) >= he.h7_mahe(S0, O0) - 1e-15


def test_h7_rmshe__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.h7_rmshe, _ref_h7_rmshe)


def test_h7_rmshe__replace_nan_substitutes_value():
    _check_replace_nan(he.h7_rmshe, _ref_h7_rmshe)


def test_h7_rmshe__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.h7_rmshe, _ref_h7_rmshe)


def test_h7_rmshe__replace_inf_substitutes_value():
    _check_replace_inf(he.h7_rmshe, _ref_h7_rmshe)


def test_h7_rmshe__remove_neg_removes_pair():
    _check_remove_neg(he.h7_rmshe, _ref_h7_rmshe)


def test_h7_rmshe__remove_zero_removes_pair():
    _check_remove_zero(he.h7_rmshe, _ref_h7_rmshe)


# ---------------------------------------------------------------------------
# h8 family   H8 = (S - O) / max(O, S)
# ---------------------------------------------------------------------------

def test_h8_mhe__known_value_small_example():
    # H8 = [0.5, 0, 0.5, -0.2]; mean = 0.2.
    _close(he.h8_mhe(S0, O0), 0.2)


def test_h8_mhe__perfect_match_is_zero():
    _close(he.h8_mhe(O0, O0), 0.0)


def test_h8_mhe__double_simulated_gives_half():
    # S = 2O: O / max(O, 2O) = O / 2O = 1/2.
    _close(he.h8_mhe(2 * O0, O0), 0.5)


def test_h8_mhe__half_simulated_gives_minus_half():
    # S = O/2: (-O/2) / O = -1/2.
    _close(he.h8_mhe(O0 / 2, O0), -0.5)


def test_h8_mhe__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.h8_mhe, _ref_h8_mhe)


def test_h8_mhe__replace_nan_substitutes_value():
    _check_replace_nan(he.h8_mhe, _ref_h8_mhe)


def test_h8_mhe__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.h8_mhe, _ref_h8_mhe)


def test_h8_mhe__replace_inf_substitutes_value():
    _check_replace_inf(he.h8_mhe, _ref_h8_mhe)


def test_h8_mhe__remove_neg_removes_pair():
    _check_remove_neg(he.h8_mhe, _ref_h8_mhe)


def test_h8_mhe__remove_zero_removes_pair():
    _check_remove_zero(he.h8_mhe, _ref_h8_mhe)


def test_h8_mahe__known_value_small_example():
    # |H8| = [0.5, 0, 0.5, 0.2]; mean = 0.3.
    _close(he.h8_mahe(S0, O0), 0.3)


def test_h8_mahe__double_simulated_gives_half():
    _close(he.h8_mahe(2 * O0, O0), 0.5)


def test_h8_mahe__half_simulated_gives_half():
    _close(he.h8_mahe(O0 / 2, O0), 0.5)


def test_h8_mahe__at_least_absolute_h8_mhe():
    assert he.h8_mahe(S0, O0) >= abs(he.h8_mhe(S0, O0)) - 1e-15


def test_h8_mahe__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.h8_mahe, _ref_h8_mahe)


def test_h8_mahe__replace_nan_substitutes_value():
    _check_replace_nan(he.h8_mahe, _ref_h8_mahe)


def test_h8_mahe__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.h8_mahe, _ref_h8_mahe)


def test_h8_mahe__replace_inf_substitutes_value():
    _check_replace_inf(he.h8_mahe, _ref_h8_mahe)


def test_h8_mahe__remove_neg_removes_pair():
    _check_remove_neg(he.h8_mahe, _ref_h8_mahe)


def test_h8_mahe__remove_zero_removes_pair():
    _check_remove_zero(he.h8_mahe, _ref_h8_mahe)


def test_h8_rmshe__known_value_small_example():
    # H8^2 = [0.25, 0, 0.25, 0.04]; mean = 0.135; RMSHE = sqrt(0.135).
    _close(he.h8_rmshe(S0, O0), np.sqrt(0.135))


def test_h8_rmshe__perfect_match_is_zero():
    _close(he.h8_rmshe(O0, O0), 0.0)


def test_h8_rmshe__double_simulated_gives_half():
    _close(he.h8_rmshe(2 * O0, O0), 0.5)


def test_h8_rmshe__at_least_mean_absolute_h8():
    assert he.h8_rmshe(S0, O0) >= he.h8_mahe(S0, O0) - 1e-15


def test_h8_rmshe__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.h8_rmshe, _ref_h8_rmshe)


def test_h8_rmshe__replace_nan_substitutes_value():
    _check_replace_nan(he.h8_rmshe, _ref_h8_rmshe)


def test_h8_rmshe__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.h8_rmshe, _ref_h8_rmshe)


def test_h8_rmshe__replace_inf_substitutes_value():
    _check_replace_inf(he.h8_rmshe, _ref_h8_rmshe)


def test_h8_rmshe__remove_neg_removes_pair():
    _check_remove_neg(he.h8_rmshe, _ref_h8_rmshe)


def test_h8_rmshe__remove_zero_removes_pair():
    _check_remove_zero(he.h8_rmshe, _ref_h8_rmshe)


# ---------------------------------------------------------------------------
# h10 family   H10 = ln(S / O)
# ---------------------------------------------------------------------------

def test_h10_mhe__known_value_small_example():
    # ln ratios = [ln2, 0, ln2, ln0.8]; mean = (2 ln2 + ln0.8) / 4.
    _close(he.h10_mhe(S0, O0), (2 * np.log(2) + np.log(0.8)) / 4)


def test_h10_mhe__perfect_match_is_zero():
    _close(he.h10_mhe(O0, O0), 0.0)


def test_h10_mhe__constant_log_ratio_gives_that_constant():
    # S = e^0.3 O gives H10 = 0.3 everywhere.
    _close(he.h10_mhe(np.exp(0.3) * O0, O0), 0.3)


def test_h10_mhe__antisymmetric_under_swap():
    _close(he.h10_mhe(S0, O0), -he.h10_mhe(O0, S0))


def test_h10_mahe__known_value_small_example():
    # |ln ratios| sum = ln5, so the mean is ln(5) / 4.
    _close(he.h10_mahe(S0, O0), np.log(5) / 4)


def test_h10_mahe__constant_log_ratio_gives_absolute_constant():
    _close(he.h10_mahe(np.exp(-0.3) * O0, O0), 0.3)


def test_h10_mahe__symmetric_under_swap():
    _close(he.h10_mahe(S0, O0), he.h10_mahe(O0, S0))


def test_h10_rmshe__known_value_small_example():
    # mean of squared log ratios = (2 ln2^2 + ln0.8^2) / 4.
    _close(he.h10_rmshe(S0, O0), np.sqrt((2 * np.log(2) ** 2 + np.log(0.8) ** 2) / 4))


def test_h10_rmshe__constant_log_ratio_gives_absolute_constant():
    _close(he.h10_rmshe(np.exp(-0.3) * O0, O0), 0.3)


def test_h10_rmshe__at_least_mean_absolute_h10():
    assert he.h10_rmshe(S0, O0) >= he.h10_mahe(S0, O0) - 1e-15


def test_h10_mhe__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.h10_mhe, _ref_h10_mhe)


def test_h10_mhe__replace_nan_substitutes_value():
    _check_replace_nan(he.h10_mhe, _ref_h10_mhe)


def test_h10_mhe__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.h10_mhe, _ref_h10_mhe)


def test_h10_mhe__replace_inf_substitutes_value():
    _check_replace_inf(he.h10_mhe, _ref_h10_mhe)


def test_h10_mhe__remove_neg_removes_pair():
    _check_remove_neg(he.h10_mhe, _ref_h10_mhe)


def test_h10_mhe__remove_zero_removes_pair():
    _check_remove_zero(he.h10_mhe, _ref_h10_mhe)


def test_h10_mahe__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.h10_mahe, _ref_h10_mahe)


def test_h10_mahe__replace_nan_substitutes_value():
    _check_replace_nan(he.h10_mahe, _ref_h10_mahe)


def test_h10_mahe__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.h10_mahe, _ref_h10_mahe)


def test_h10_mahe__replace_inf_substitutes_value():
    _check_replace_inf(he.h10_mahe, _ref_h10_mahe)


def test_h10_mahe__remove_neg_removes_pair():
    _check_remove_neg(he.h10_mahe, _ref_h10_mahe)


def test_h10_mahe__remove_zero_removes_pair():
    _check_remove_zero(he.h10_mahe, _ref_h10_mahe)


def test_h10_rmshe__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.h10_rmshe, _ref_h10_rmshe)


def test_h10_rmshe__replace_nan_substitutes_value():
    _check_replace_nan(he.h10_rmshe, _ref_h10_rmshe)


def test_h10_rmshe__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.h10_rmshe, _ref_h10_rmshe)


def test_h10_rmshe__replace_inf_substitutes_value():
    _check_replace_inf(he.h10_rmshe, _ref_h10_rmshe)


def test_h10_rmshe__remove_neg_removes_pair():
    _check_remove_neg(he.h10_rmshe, _ref_h10_rmshe)


def test_h10_rmshe__remove_zero_removes_pair():
    _check_remove_zero(he.h10_rmshe, _ref_h10_rmshe)


# ---------------------------------------------------------------------------
# mean_var   MV = var(ln O) - var(ln S)
# ---------------------------------------------------------------------------

def test_mean_var__known_value_small_example():
    # Population variance of ln(O0) minus that of ln(S0), from the docstring formula.
    _close(he.mean_var(S0, O0), _ref_mean_var(S0, O0))


def test_mean_var__perfect_match_is_zero():
    _close(he.mean_var(O0, O0), 0.0)


def test_mean_var__antisymmetric_under_swap():
    # MV(O, S) = var(ln S) - var(ln O) = -MV(S, O).
    _close(he.mean_var(S0, O0), -he.mean_var(O0, S0))


def test_mean_var__scaled_simulated_gives_zero():
    # S = cO: ln S = ln O + ln c has the same variance as ln O.
    _close(he.mean_var(3 * O0, O0), 0.0)


def test_mean_var__nan_pair_removed_by_default():
    _check_nan_pair_removed(he.mean_var, _ref_mean_var)


def test_mean_var__replace_nan_substitutes_value():
    _check_replace_nan(he.mean_var, _ref_mean_var)


def test_mean_var__inf_pair_removed_by_default():
    _check_inf_pair_removed(he.mean_var, _ref_mean_var)


def test_mean_var__replace_inf_substitutes_value():
    _check_replace_inf(he.mean_var, _ref_mean_var)


def test_mean_var__remove_neg_removes_pair():
    _check_remove_neg(he.mean_var, _ref_mean_var)


def test_mean_var__remove_zero_removes_pair():
    _check_remove_zero(he.mean_var, _ref_mean_var)
