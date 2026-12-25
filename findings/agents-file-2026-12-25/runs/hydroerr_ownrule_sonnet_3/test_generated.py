"""Unit tests for a set of HydroErr metrics.

Every expected value comes from the formula in the function's docstring, from a
documented behavior (range, parameter description) or from a mathematical identity.
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

# Shared worked example:
#   S - O        = [1, 0, -12]
#   S / O        = [2, 1, 1/4]
#   min(O, S)    = [1, 4, 4]
#   max(O, S)    = [2, 4, 16]
SIM = np.array([2.0, 4.0, 4.0])
OBS = np.array([1.0, 4.0, 16.0])
LN2 = np.log(2.0)


def with_extra_pair(sim_value, obs_value):
    """Return SIM and OBS with one more (sim, obs) pair appended."""
    return np.append(SIM, sim_value), np.append(OBS, obs_value)


# --- acc ---
def test_acc__worked_example():
    # ACC formula, population sigma: (1/3) * 1 / (2/3) = 1/2
    assert he.acc(np.array([1.0, 3, 2]), np.array([1.0, 2, 3])) == pytest.approx(0.5)


def test_acc__identical_series_is_one():
    # Docstring range: 1 indicates perfect correlation
    assert he.acc(OBS, OBS) == pytest.approx(1.0)


def test_acc__mirrored_series_is_minus_one():
    # Docstring range: -1 indicates perfect negative correlation
    assert he.acc(-OBS, OBS) == pytest.approx(-1.0)


def test_acc__nan_row_is_removed():
    sim, obs = np.array([1.0, 3, 2, np.nan]), np.array([1.0, 2, 3, 9])
    with pytest.warns(UserWarning):
        # ACC formula on the three remaining pairs: 1/2
        assert he.acc(sim, obs) == pytest.approx(0.5)


# --- h1_mhe ---
def test_h1_mhe__worked_example():
    # H1 formula: mean([1, 0, -3/4]) = 1/12
    assert he.h1_mhe(SIM, OBS) == pytest.approx(1 / 12)


def test_h1_mhe__perfect_simulation_is_zero():
    # Identity: S = O makes every H zero
    assert he.h1_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h1_mhe__zero_pair_removed():
    with pytest.warns(UserWarning):
        # H1 formula on the original three pairs
        result = he.h1_mhe(*with_extra_pair(5.0, 0.0), remove_zero=True)
    assert result == pytest.approx(1 / 12)


# --- h10_mahe ---
def test_h10_mahe__worked_example():
    # H10 formula: mean(|[ln2, 0, -2 ln2]|) = ln2
    assert he.h10_mahe(SIM, OBS) == pytest.approx(LN2)


def test_h10_mahe__symmetric_in_arguments():
    # Identity: |ln(S/O)| = |ln(O/S)|
    assert he.h10_mahe(OBS, SIM) == pytest.approx(he.h10_mahe(SIM, OBS))


def test_h10_mahe__negative_pair_removed():
    with pytest.warns(UserWarning):
        result = he.h10_mahe(*with_extra_pair(-5.0, 2.0), remove_neg=True)
    # H10 formula on the original three pairs
    assert result == pytest.approx(LN2)


# --- h10_mhe ---
def test_h10_mhe__worked_example():
    # H10 formula: mean([ln2, 0, -2 ln2]) = -ln2 / 3
    assert he.h10_mhe(SIM, OBS) == pytest.approx(-LN2 / 3)


def test_h10_mhe__antisymmetric_in_arguments():
    # Identity: ln(S/O) = -ln(O/S)
    assert he.h10_mhe(OBS, SIM) == pytest.approx(LN2 / 3)


def test_h10_mhe__nan_row_is_removed():
    with pytest.warns(UserWarning):
        result = he.h10_mhe(*with_extra_pair(np.nan, 2.0))
    # H10 formula on the original three pairs
    assert result == pytest.approx(-LN2 / 3)


# --- h10_rmshe ---
def test_h10_rmshe__worked_example():
    # H10 formula: sqrt((1 + 0 + 4) ln2^2 / 3)
    assert he.h10_rmshe(SIM, OBS) == pytest.approx(LN2 * np.sqrt(5 / 3))


def test_h10_rmshe__constant_ratio():
    # Identity: S = eO gives H = 1 everywhere
    assert he.h10_rmshe(np.e * OBS, OBS) == pytest.approx(1.0)


def test_h10_rmshe__zero_pair_removed():
    with pytest.warns(UserWarning):
        result = he.h10_rmshe(*with_extra_pair(0.0, 2.0), remove_zero=True)
    # H10 formula on the original three pairs
    assert result == pytest.approx(LN2 * np.sqrt(5 / 3))


# --- h7_mahe ---
def test_h7_mahe__worked_example():
    # H7 formula: mean(|[1, 0, -3]|) = 4/3
    assert he.h7_mahe(SIM, OBS) == pytest.approx(4 / 3)


def test_h7_mahe__symmetric_in_arguments():
    # Identity: swapping S and O only flips the sign of H7
    assert he.h7_mahe(OBS, SIM) == pytest.approx(4 / 3)


def test_h7_mahe__nan_replaced():
    with pytest.warns(UserWarning):
        result = he.h7_mahe(*with_extra_pair(np.nan, 2.0), replace_nan=2.0)
    # H7 formula: the added pair has H = 0, so (1 + 0 + 3 + 0) / 4
    assert result == pytest.approx(1.0)


# --- h7_mhe ---
def test_h7_mhe__worked_example():
    # H7 formula: mean([1, 0, -3]) = -2/3
    assert he.h7_mhe(SIM, OBS) == pytest.approx(-2 / 3)


def test_h7_mhe__antisymmetric_in_arguments():
    # Identity: swapping S and O flips the sign of H7
    assert he.h7_mhe(OBS, SIM) == pytest.approx(2 / 3)


def test_h7_mhe__negative_pair_removed():
    with pytest.warns(UserWarning):
        result = he.h7_mhe(*with_extra_pair(3.0, -1.0), remove_neg=True)
    # H7 formula on the original three pairs
    assert result == pytest.approx(-2 / 3)


# --- h7_rmshe ---
def test_h7_rmshe__worked_example():
    # H7 formula: sqrt((1 + 0 + 9) / 3)
    assert he.h7_rmshe(SIM, OBS) == pytest.approx(np.sqrt(10 / 3))


def test_h7_rmshe__perfect_simulation_is_zero():
    # Identity: S = O makes every H zero
    assert he.h7_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h7_rmshe__symmetric_in_arguments():
    # Identity: H7 squared is unchanged by swapping S and O
    assert he.h7_rmshe(OBS, SIM) == pytest.approx(np.sqrt(10 / 3))


# --- h8_mahe ---
def test_h8_mahe__worked_example():
    # H8 formula: mean(|[1/2, 0, -3/4]|) = 5/12
    assert he.h8_mahe(SIM, OBS) == pytest.approx(5 / 12)


def test_h8_mahe__symmetric_in_arguments():
    # Identity: swapping S and O only flips the sign of H8
    assert he.h8_mahe(OBS, SIM) == pytest.approx(5 / 12)


def test_h8_mahe__nan_row_is_removed():
    with pytest.warns(UserWarning):
        result = he.h8_mahe(*with_extra_pair(3.0, np.nan))
    # H8 formula on the original three pairs
    assert result == pytest.approx(5 / 12)


# --- h8_mhe ---
def test_h8_mhe__worked_example():
    # H8 formula: mean([1/2, 0, -3/4]) = -1/12
    assert he.h8_mhe(SIM, OBS) == pytest.approx(-1 / 12)


def test_h8_mhe__antisymmetric_in_arguments():
    # Identity: swapping S and O flips the sign of H8
    assert he.h8_mhe(OBS, SIM) == pytest.approx(1 / 12)


def test_h8_mhe__zero_pair_removed():
    with pytest.warns(UserWarning):
        result = he.h8_mhe(*with_extra_pair(0.0, 7.0), remove_zero=True)
    # H8 formula on the original three pairs
    assert result == pytest.approx(-1 / 12)


# --- h8_rmshe ---
def test_h8_rmshe__worked_example():
    # H8 formula: sqrt((1/4 + 0 + 9/16) / 3) = sqrt(13/48)
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(np.sqrt(13 / 48))


def test_h8_rmshe__perfect_simulation_is_zero():
    # Identity: S = O makes every H zero
    assert he.h8_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h8_rmshe__accepts_lists():
    # H8 formula, same data as the worked example
    assert he.h8_rmshe([2.0, 4.0, 4.0], [1.0, 4.0, 16.0]) == pytest.approx(
        np.sqrt(13 / 48)
    )


# --- male ---
def test_male__worked_example():
    # MALE formula: mean(|[ln2, 0, -2 ln2]|) = ln2
    assert he.male(SIM, OBS) == pytest.approx(LN2)


def test_male__perfect_simulation_is_zero():
    # Identity: ln(1) = 0
    assert he.male(OBS, OBS) == pytest.approx(0.0)


def test_male__scale_invariant():
    # Identity: ln(cS / cO) = ln(S / O)
    assert he.male(10 * SIM, 10 * OBS) == pytest.approx(LN2)


# --- mapd ---
def test_mapd__worked_example():
    # MAPD formula: 100% * 13 / 21
    assert he.mapd(SIM, OBS) == pytest.approx(100 * 13 / 21)


def test_mapd__perfect_simulation_is_zero():
    # Identity: S = O makes the numerator zero
    assert he.mapd(OBS, OBS) == pytest.approx(0.0)


def test_mapd__double_simulation_is_hundred_percent():
    # MAPD formula: S = 2O gives 100% * sum|O| / sum|O|
    assert he.mapd(2 * OBS, OBS) == pytest.approx(100.0)


# --- mape ---
def test_mape__worked_example():
    # MAPE formula: 100/3 * (1 + 0 + 3/4) = 175/3
    assert he.mape(SIM, OBS) == pytest.approx(175 / 3)


def test_mape__negative_observations_use_absolute_ratio():
    # MAPE formula takes |(S - O) / O|, so negating both series changes nothing
    assert he.mape(-SIM, -OBS) == pytest.approx(175 / 3)


def test_mape__zero_pair_removed():
    with pytest.warns(UserWarning):
        result = he.mape(*with_extra_pair(5.0, 0.0), remove_zero=True)
    # MAPE formula on the original three pairs
    assert result == pytest.approx(175 / 3)


# --- mean_var ---
def test_mean_var__constant_ratio_is_zero():
    # Identity: var(ln O + c) = var(ln O)
    assert he.mean_var(3 * OBS, OBS) == pytest.approx(0.0)


def test_mean_var__constant_simulation_gives_observed_log_variance():
    # Formula: var(ln S) = 0, leaving var([0, 2, 4] * ln2). The docstring does not say which
    # degrees of freedom var uses, so population (8/3) and sample (4) are both accepted.
    result = he.mean_var(np.full(3, 5.0), OBS)
    assert any(result == pytest.approx(v * LN2**2) for v in (8 / 3, 4.0))


def test_mean_var__antisymmetric_in_arguments():
    # Identity: a - b = -(b - a)
    assert he.mean_var(OBS, SIM) == pytest.approx(-he.mean_var(SIM, OBS))


def test_mean_var__more_variable_simulation_is_negative():
    # Formula: S = O^2 gives var(ln O) - 4 var(ln O) < 0
    assert he.mean_var(OBS**2, OBS) < 0


# --- mle ---
def test_mle__worked_example():
    # MLE formula: mean([ln2, 0, -2 ln2]) = -ln2 / 3
    assert he.mle(SIM, OBS) == pytest.approx(-LN2 / 3)


def test_mle__constant_ratio():
    # Identity: S = eO gives ln(S/O) = 1
    assert he.mle(np.e * OBS, OBS) == pytest.approx(1.0)


def test_mle__negative_pair_removed():
    with pytest.warns(UserWarning):
        result = he.mle(*with_extra_pair(-1.0, -1.0), remove_neg=True)
    # MLE formula on the original three pairs
    assert result == pytest.approx(-LN2 / 3)


# --- msle ---
def test_msle__worked_example():
    # MSLE formula: (1 + 0 + 4) ln2^2 / 3
    assert he.msle(SIM, OBS) == pytest.approx(5 * LN2**2 / 3)


def test_msle__symmetric_in_arguments():
    # Identity: ln(S/O)^2 = ln(O/S)^2
    assert he.msle(OBS, SIM) == pytest.approx(5 * LN2**2 / 3)


def test_msle__nan_row_is_removed():
    with pytest.warns(UserWarning):
        result = he.msle(*with_extra_pair(np.nan, np.nan))
    # MSLE formula on the original three pairs
    assert result == pytest.approx(5 * LN2**2 / 3)


# --- nse ---
def test_nse__worked_example():
    # NSE formula: 1 - 145 / 126
    assert he.nse(SIM, OBS) == pytest.approx(-19 / 126)


def test_nse__perfect_simulation_is_one():
    # NSE formula with a zero numerator
    assert he.nse(OBS, OBS) == pytest.approx(1.0)


def test_nse__observed_mean_as_simulation_is_zero():
    # NSE formula: numerator equals denominator
    assert he.nse(np.full(3, 7.0), OBS) == pytest.approx(0.0)


# --- pearson_r ---
def test_pearson_r__worked_example():
    # Pearson formula: 1 / (sqrt(2) * sqrt(2))
    assert he.pearson_r(np.array([1.0, 3, 2]), np.array([1.0, 2, 3])) == pytest.approx(
        0.5
    )


def test_pearson_r__positive_linear_relation_is_one():
    # Identity: r = 1 for S = aO + b with a > 0
    assert he.pearson_r(3 * OBS + 2, OBS) == pytest.approx(1.0)


def test_pearson_r__negative_linear_relation_is_minus_one():
    # Identity: r = -1 for S = aO + b with a < 0
    assert he.pearson_r(-3 * OBS + 2, OBS) == pytest.approx(-1.0)


# --- rmse ---
def test_rmse__worked_example():
    # RMSE formula: sqrt((1 + 0 + 144) / 3)
    assert he.rmse(SIM, OBS) == pytest.approx(np.sqrt(145 / 3))


def test_rmse__constant_offset():
    # Identity: S = O - c gives RMSE = |c|
    assert he.rmse(OBS - 2, OBS) == pytest.approx(2.0)


def test_rmse__inf_replaced():
    # replace_inf parameter description: the Inf becomes 2, matching obs, so (1 + 0 + 144 + 0) / 4
    with pytest.warns(UserWarning):
        result = he.rmse(*with_extra_pair(np.inf, 2.0), replace_inf=2.0)
    assert result == pytest.approx(np.sqrt(145 / 4))


def test_rmse__inf_row_removed_by_default():
    with pytest.warns(UserWarning):
        result = he.rmse(*with_extra_pair(np.inf, 2.0))
    # RMSE formula on the original three pairs
    assert result == pytest.approx(np.sqrt(145 / 3))


def test_rmse__length_mismatch_raises():
    # The formula pairs S_i with O_i, so unequal lengths are undefined
    with pytest.raises(ValueError):
        he.rmse(SIM, OBS[:2])
