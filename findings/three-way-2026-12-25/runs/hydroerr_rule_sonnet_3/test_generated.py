"""Unit tests for 20 HydroErr metrics.

Expected values come from the formula in each function's docstring, a source that
docstring cites, or a mathematical identity. None were taken from the implementation
or from the docstring example outputs.

In all formulas S = simulated, O = observed. Argument order is (simulated, observed).
"""
import math

import numpy as np
import pytest

import HydroErr.HydroErr as he

ln = math.log


def arr(*values):
    return np.array(values, dtype=float)


def approx(x):
    return pytest.approx(x, rel=1e-9, abs=1e-12)


# Shared hand-worked data (all positive, errors of both signs).
#   S - O      = 1, -1, 3
#   (S-O)/O    = 1, -1/5, 1/2
#   min(O, S)  = 1, 4, 6    ->  H7 = 1, -1/4, 1/2
#   max(O, S)  = 2, 5, 9    ->  H8 = 1/2, -1/5, 1/3
#   S/O        = 2, 4/5, 3/2
SIM = arr(2, 4, 9)
OBS = arr(1, 5, 6)


# ---------------------------------------------------------------- acc
def test_acc__perfect_match_is_one():
    # Docstring "Range": 1 indicates perfect correlation of the anomaly pattern.
    assert he.acc(OBS, OBS) == approx(1.0)


def test_acc__mirrored_anomalies_are_minus_one():
    # Docstring "Range": -1 indicates perfect negative correlation. S = 8 - O.
    assert he.acc(8 - OBS, OBS) == approx(-1.0)


def test_acc__hand_worked_value():
    # Docstring formula with 1/n and the matching (population) sigma, the only choice
    # that satisfies the documented range end points. Anomalies: S -3,-1,4; O -3,1,2.
    # sum of products = 16, sums of squares = 26 and 14.
    assert he.acc(SIM, OBS) == approx(16 / math.sqrt(26 * 14))


def test_acc__uncorrelated_is_zero():
    # Identity: zero covariance gives zero for any sigma convention.
    assert he.acc(arr(1, 2, 3), arr(2, 1, 2)) == approx(0.0)


def test_acc__invariant_to_offset_and_positive_scale():
    # Identity: standardised anomalies are unchanged by a*x + b with a > 0.
    assert he.acc(3 * SIM + 10, OBS) == approx(he.acc(SIM, OBS))


# ---------------------------------------------------------------- h1_mhe
def test_h1_mhe__hand_worked_value():
    # Docstring formula: mean((S-O)/O) = (1 - 1/5 + 1/2) / 3.
    assert he.h1_mhe(SIM, OBS) == approx(13 / 30)


def test_h1_mhe__underprediction_is_negative():
    # Docstring formula: (1-2)/2 = -1/2 and (2-4)/4 = -1/2.
    assert he.h1_mhe(arr(1, 2), arr(2, 4)) == approx(-0.5)


def test_h1_mhe__divides_by_observed():
    # Docstring formula: the denominator is O_i, so (4-2)/2 = 1.
    assert he.h1_mhe(arr(4), arr(2)) == approx(1.0)


# ---------------------------------------------------------------- h7
def test_h7_mhe__hand_worked_value():
    # Docstring formula: (1 - 1/4 + 1/2) / 3.
    assert he.h7_mhe(SIM, OBS) == approx(5 / 12)


def test_h7_mhe__antisymmetric_under_swap():
    # Identity: min(O,S) is symmetric and S-O changes sign.
    assert he.h7_mhe(OBS, SIM) == approx(-5 / 12)


def test_h7_mahe__hand_worked_value():
    # Docstring formula: (1 + 1/4 + 1/2) / 3.
    assert he.h7_mahe(SIM, OBS) == approx(7 / 12)


def test_h7_mahe__symmetric_under_swap():
    # Identity: |H7| is symmetric in S and O.
    assert he.h7_mahe(OBS, SIM) == approx(7 / 12)


def test_h7_rmshe__hand_worked_value():
    # Docstring formula: sqrt((1 + 1/16 + 1/4) / 3) = sqrt(7/16).
    assert he.h7_rmshe(SIM, OBS) == approx(math.sqrt(7) / 4)


def test_h7_rmshe__symmetric_under_swap():
    # Identity: H7^2 is symmetric in S and O.
    assert he.h7_rmshe(OBS, SIM) == approx(math.sqrt(7) / 4)


# ---------------------------------------------------------------- h8
def test_h8_mhe__hand_worked_value():
    # Docstring formula: (1/2 - 1/5 + 1/3) / 3.
    assert he.h8_mhe(SIM, OBS) == approx(19 / 90)


def test_h8_mhe__antisymmetric_under_swap():
    # Identity: max(O,S) is symmetric and S-O changes sign.
    assert he.h8_mhe(OBS, SIM) == approx(-19 / 90)


def test_h8_mahe__hand_worked_value():
    # Docstring formula: (1/2 + 1/5 + 1/3) / 3.
    assert he.h8_mahe(SIM, OBS) == approx(31 / 90)


def test_h8_mahe__below_one_for_positive_data():
    # Identity: |S-O| < max(S,O) when S, O > 0.
    assert 0 <= he.h8_mahe(arr(1000, 0.001), arr(0.001, 1000)) < 1


def test_h8_rmshe__hand_worked_value():
    # Docstring formula: sqrt((1/4 + 1/25 + 1/9) / 3) = sqrt(361/2700).
    assert he.h8_rmshe(SIM, OBS) == approx(19 / math.sqrt(2700))


def test_h8_rmshe__symmetric_under_swap():
    # Identity: H8^2 is symmetric in S and O.
    assert he.h8_rmshe(OBS, SIM) == approx(19 / math.sqrt(2700))


# ---------------------------------------------------------------- h10
def test_h10_mhe__hand_worked_value():
    # Docstring formula: mean(ln(S/O)) = ln(2 * 4/5 * 3/2) / 3.
    assert he.h10_mhe(SIM, OBS) == approx(ln(2.4) / 3)


def test_h10_mhe__reciprocal_ratios_cancel():
    # Tornquist et al. 1985 (cited): the log change is symmetric, ln 2 + ln 1/2 = 0.
    assert he.h10_mhe(arr(2, 1), arr(1, 2)) == approx(0.0)


def test_h10_mahe__hand_worked_value():
    # Docstring formula: (ln 2 + ln 5/4 + ln 3/2) / 3 = ln(3.75) / 3.
    assert he.h10_mahe(SIM, OBS) == approx(ln(3.75) / 3)


def test_h10_mahe__symmetric_under_swap():
    # Identity: |ln(S/O)| = |ln(O/S)|.
    assert he.h10_mahe(OBS, SIM) == approx(ln(3.75) / 3)


def test_h10_rmshe__hand_worked_value():
    # Docstring formula.
    expected = math.sqrt((ln(2) ** 2 + ln(0.8) ** 2 + ln(1.5) ** 2) / 3)
    assert he.h10_rmshe(SIM, OBS) == approx(expected)


def test_h10_rmshe__constant_ratio():
    # Identity: if S = c*O then every |H10| = |ln c|.
    assert he.h10_rmshe(OBS / 4, OBS) == approx(ln(4))


# ---------------------------------------------------------------- male / mle / msle
def test_male__hand_worked_value():
    # Docstring formula: mean |ln(S/O)|.
    assert he.male(SIM, OBS) == approx(ln(3.75) / 3)


def test_male__opposite_errors_do_not_cancel():
    # Docstring formula: |ln 2| and |ln 1/2| are both ln 2.
    assert he.male(arr(2, 1), arr(1, 2)) == approx(ln(2))


def test_mle__hand_worked_value():
    # Docstring formula: mean ln(S/O).
    assert he.mle(SIM, OBS) == approx(ln(2.4) / 3)


def test_mle__antisymmetric_under_swap():
    # Identity: ln(O/S) = -ln(S/O).
    assert he.mle(OBS, SIM) == approx(-ln(2.4) / 3)


def test_msle__hand_worked_value():
    # Docstring formula: mean ln(S/O)^2.
    expected = (ln(2) ** 2 + ln(0.8) ** 2 + ln(1.5) ** 2) / 3
    assert he.msle(SIM, OBS) == approx(expected)


def test_msle__constant_ratio():
    # Identity: if S = e^2 * O then every squared log error is 4.
    assert he.msle(OBS * math.e ** 2, OBS) == approx(4.0)


# ---------------------------------------------------------------- mape / mapd
def test_mape__hand_worked_value():
    # Docstring formula: 100/3 * (1 + 1/5 + 1/2).
    assert he.mape(SIM, OBS) == approx(170 / 3)


def test_mape__double_is_one_hundred_percent():
    # Docstring formula: |2O - O| / |O| = 1 -> 100 %.
    assert he.mape(2 * OBS, OBS) == approx(100.0)


def test_mape__negative_observations_give_positive_error():
    # Docstring formula takes the absolute value of the ratio.
    assert he.mape(arr(-3, -6), arr(-2, -4)) == approx(50.0)


def test_mapd__hand_worked_value():
    # Docstring formula: 100% * sum|S-O| / sum|O| = 100 * 5/12, in percent like mape.
    assert he.mapd(SIM, OBS) == approx(500 / 12)


def test_mapd__double_is_one_hundred_percent():
    # Docstring formula: sum|O| / sum|O| times 100%.
    assert he.mapd(2 * OBS, OBS) == approx(100.0)


def test_mapd__negative_observations_use_absolute_denominator():
    # Docstring formula: sum|S-O| = 2, sum|O| = 3.
    assert he.mapd(arr(-1, 2), arr(-2, 1)) == approx(200 / 3)


def test_mapd__zero_for_perfect_match():
    # Docstring formula: numerator is zero.
    assert he.mapd(OBS, OBS) == approx(0.0)


# ---------------------------------------------------------------- mean_var
# The docstring does not say whether "var" divides by n or n-1, so both are accepted.
# ln O = 0,2,4 (var 8/3 or 4) and ln S = 0,1,2 (var 2/3 or 1).
MV_SIM = np.exp(arr(0, 1, 2))
MV_OBS = np.exp(arr(0, 2, 4))


def test_mean_var__hand_worked_value():
    # Docstring formula: var(ln O) - var(ln S).
    assert he.mean_var(MV_SIM, MV_OBS) in (approx(2.0), approx(3.0))


def test_mean_var__antisymmetric_under_swap():
    # Docstring formula: swapping the terms of a difference flips the sign.
    assert he.mean_var(MV_OBS, MV_SIM) in (approx(-2.0), approx(-3.0))


def test_mean_var__ignores_constant_multiplier():
    # Identity: var(ln(c*x)) = var(ln x).
    assert he.mean_var(7 * OBS, OBS) == approx(0.0)


# ---------------------------------------------------------------- nse
def test_nse__hand_worked_value():
    # Docstring formula (Nash & Sutcliffe 1970): 1 - 11/14.
    assert he.nse(SIM, OBS) == approx(3 / 14)


def test_nse__perfect_match_is_one():
    # Docstring formula: zero residual.
    assert he.nse(OBS, OBS) == approx(1.0)


def test_nse__observed_mean_as_prediction_is_zero():
    # Nash & Sutcliffe 1970: the observed mean is the zero-skill benchmark.
    assert he.nse(arr(4, 4, 4), OBS) == approx(0.0)


def test_nse__worse_than_mean_is_negative():
    # Docstring formula: SSE = 81 + 1 + 64 = 146, so 1 - 146/14.
    assert he.nse(arr(10, 4, -2), OBS) == approx(1 - 146 / 14)


# ---------------------------------------------------------------- pearson_r
def test_pearson_r__hand_worked_value():
    # Docstring formula (Pearson 1895): 16 / sqrt(26 * 14).
    assert he.pearson_r(SIM, OBS) == approx(16 / math.sqrt(364))


def test_pearson_r__positive_linear_relation_is_one():
    # Identity: S = a*O + b with a > 0.
    assert he.pearson_r(2 * OBS + 3, OBS) == approx(1.0)


def test_pearson_r__negative_linear_relation_is_minus_one():
    # Identity: S = a*O + b with a < 0.
    assert he.pearson_r(-2 * OBS + 3, OBS) == approx(-1.0)


def test_pearson_r__uncorrelated_is_zero():
    # Docstring formula: the centred cross product is zero.
    assert he.pearson_r(arr(1, 2, 3), arr(2, 1, 2)) == approx(0.0)


# ---------------------------------------------------------------- rmse
def test_rmse__hand_worked_value():
    # Docstring formula: sqrt((1 + 1 + 9) / 3).
    assert he.rmse(SIM, OBS) == approx(math.sqrt(11 / 3))


def test_rmse__constant_offset():
    # Identity: if every error is c, RMSE = |c|.
    assert he.rmse(OBS - 2.5, OBS) == approx(2.5)


def test_rmse__zero_for_perfect_match():
    # Docstring formula.
    assert he.rmse(OBS, OBS) == approx(0.0)


def test_rmse__scales_with_units():
    # Identity: RMSE(cS, cO) = |c| RMSE(S, O).
    assert he.rmse(10 * SIM, 10 * OBS) == approx(10 * math.sqrt(11 / 3))


# ---------------------------------------------------------------- input handling
# Source: the replace_nan / replace_inf / remove_neg / remove_zero parameter docs.
# Each function gets one test per option. The expected value is the hand-worked
# formula result on the data that should remain after the documented treatment.
def _rms(*v):
    return math.sqrt(sum(x * x for x in v) / len(v))


LOGS = (ln(2), ln(0.8), ln(1.5))

# name -> (simulated, observed, accepted results)
# For acc and mapd both normalisations are accepted here, so that these tests check
# input handling only. The normalisation itself is tested above.
R = 16 / math.sqrt(364)
CASES = {
    "acc": (SIM, OBS, (R, R * 2 / 3)),
    "mapd": (SIM, OBS, (500 / 12, 5 / 12)),
    "mean_var": (MV_SIM, MV_OBS, (2.0, 3.0)),
    "h1_mhe": (SIM, OBS, (13 / 30,)),
    "h7_mhe": (SIM, OBS, (5 / 12,)),
    "h7_mahe": (SIM, OBS, (7 / 12,)),
    "h7_rmshe": (SIM, OBS, (math.sqrt(7) / 4,)),
    "h8_mhe": (SIM, OBS, (19 / 90,)),
    "h8_mahe": (SIM, OBS, (31 / 90,)),
    "h8_rmshe": (SIM, OBS, (19 / math.sqrt(2700),)),
    "h10_mhe": (SIM, OBS, (ln(2.4) / 3,)),
    "h10_mahe": (SIM, OBS, (ln(3.75) / 3,)),
    "h10_rmshe": (SIM, OBS, (_rms(*LOGS),)),
    "male": (SIM, OBS, (ln(3.75) / 3,)),
    "mle": (SIM, OBS, (ln(2.4) / 3,)),
    "msle": (SIM, OBS, (_rms(*LOGS) ** 2,)),
    "mape": (SIM, OBS, (170 / 3,)),
    "nse": (SIM, OBS, (3 / 14,)),
    "pearson_r": (SIM, OBS, (16 / math.sqrt(364),)),
    "rmse": (SIM, OBS, (math.sqrt(11 / 3),)),
}


def _check(name, sim, obs, **options):
    result = getattr(he, name)(sim, obs, **options)
    assert any(result == approx(e) for e in CASES[name][2]), (result, CASES[name][2])


def _removal_test(name, bad, **options):
    def test():
        sim, obs, _ = CASES[name]
        # One bad pair with the bad value in S, another with it in O.
        _check(name,
               np.insert(sim, [1, 2], [bad, 3.0]),
               np.insert(obs, [1, 2], [8.0, bad]),
               **options)
    return test


def _replacement_test(name, bad, option):
    def test():
        sim, obs, _ = CASES[name]
        # Hide one simulated value and ask for it to be put back.
        dirty = sim.copy()
        dirty[0] = bad
        # Dropping the pair instead of replacing it gives a different result.
        _check(name, dirty, obs, **{option: float(sim[0])})
    return test


for _name in CASES:
    for _label, _test in {
        "drops_nan_pairs": _removal_test(_name, np.nan),
        "drops_inf_pairs": _removal_test(_name, np.inf),
        "remove_neg_drops_pairs": _removal_test(_name, -5.0, remove_neg=True),
        "remove_zero_drops_pairs": _removal_test(_name, 0.0, remove_zero=True),
        "replace_nan_substitutes_value": _replacement_test(_name, np.nan, "replace_nan"),
        "replace_inf_substitutes_value": _replacement_test(_name, np.inf, "replace_inf"),
    }.items():
        globals()[f"test_{_name}__{_label}"] = _test
