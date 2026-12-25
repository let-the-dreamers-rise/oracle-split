"""Unit tests for selected metrics in HydroErr/HydroErr.py.

Expected values come from the formulas in each function's docstring, worked by hand on
small arrays (or from a mathematical identity). They were not taken from running the code.

Shared dataset used by most tests:
    sim = [3, 1, 6], obs = [2, 4, 4]
    sim - obs = [1, -3, 2]
    sum((sim - obs)^2) = 14
    mean(obs) = 10/3, sum((obs - mean(obs))^2) = 8/3
    sum((sim - obs)) = 0
"""

import math

import numpy as np
import pytest

import HydroErr.HydroErr as he

SIM = np.array([3.0, 1.0, 6.0])
OBS = np.array([2.0, 4.0, 4.0])
NAN = np.nan
INF = np.inf


# --------------------------------------------------------------------------- acc
# ACC = (1/n) * sum((S-Sbar)(O-Obar)) / (sigma_o * sigma_s). The docstring leaves sigma
# undefined. With population standard deviations (sigma = sqrt(SS/n)) the formula reduces
# to Pearson r. Pearson r for the shared dataset is 2/sqrt(304).
ACC_R_SHARED = 2 / math.sqrt(304)


def test_acc__hand_computed_value() -> None:
    # Formula: ACC = (1/n) sum(dS dO) / (sigma_o sigma_s), population sigma.
    # sum(dS dO) = 2/3, SS_s = 38/3, SS_o = 8/3, so ACC = r = 2/sqrt(304).
    assert he.acc(SIM, OBS) == pytest.approx(ACC_R_SHARED, rel=1e-9)


def test_acc__perfect_positive_correlation_is_one() -> None:
    # Formula with population sigma reduces to Pearson r; r = 1 for S = 2*O + 5.
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    sim = 2 * obs + 5
    assert he.acc(sim, obs) == pytest.approx(1.0, rel=1e-9)


def test_acc__perfect_negative_correlation_is_negative() -> None:
    # Documented range is -1 <= ACC <= 1. Anti-correlated series must give a negative value.
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    sim = -obs
    assert he.acc(sim, obs) < 0


def test_acc__invariant_to_affine_transform_of_sim() -> None:
    # Anomaly correlation removes the mean and scales by sigma, so ACC is unchanged by
    # sim -> a*sim + b for a > 0. This holds for either sigma convention.
    base = he.acc(SIM, OBS)
    assert he.acc(4.0 * SIM + 7.0, OBS) == pytest.approx(base, rel=1e-9)


# --------------------------------------------------------------------------- h1_mhe
# H1 = (S-O)/O. Shared dataset: H1 = [1/2, -3/4, 2/4], mean = (1/2 - 3/4 + 1/2) / 3 = 1/12.


def test_h1_mhe__hand_computed_value() -> None:
    # H1 = [0.5, -0.75, 0.5]; mean = (0.5 - 0.75 + 0.5)/3 = 1/12.
    assert he.h1_mhe(SIM, OBS) == pytest.approx(1 / 12, rel=1e-9)


def test_h1_mhe__identical_series_is_zero() -> None:
    # H1 = (S-O)/O = 0 when S = O.
    assert he.h1_mhe(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_h1_mhe__nan_pair_removed() -> None:
    # Default behaviour removes the pair at index 1. Remaining H1 = [0.5, 0.5], mean 0.5.
    sim = np.array([3.0, NAN, 6.0])
    assert he.h1_mhe(sim, OBS) == pytest.approx(0.5, rel=1e-9)


def test_h1_mhe__remove_zero_drops_pair() -> None:
    # The zero observation at index 1 removes that pair. Remaining H1 = [0.5, 0.5], mean 0.5.
    obs = np.array([2.0, 0.0, 4.0])
    assert he.h1_mhe(SIM, obs, remove_zero=True) == pytest.approx(0.5, rel=1e-9)


# ------------------------------------------------------------------------ h10_mhe
# H10 = ln(S/O). Mean = (ln(3/2) + ln(1/4) + ln(6/4)) / 3 = (2 ln 1.5 + ln 0.25) / 3.
H10_MEAN_SHARED = (2 * math.log(1.5) + math.log(0.25)) / 3


def test_h10_mhe__hand_computed_value() -> None:
    assert he.h10_mhe(SIM, OBS) == pytest.approx(H10_MEAN_SHARED, rel=1e-9)


def test_h10_mhe__equals_mle() -> None:
    # Identity: H10 = ln(S/O) is the same error term as MLE, so the means are equal.
    assert he.h10_mhe(SIM, OBS) == pytest.approx(he.mle(SIM, OBS), rel=1e-12)


def test_h10_mhe__identical_series_is_zero() -> None:
    # ln(1) = 0 for every pair.
    assert he.h10_mhe(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_h10_mhe__remove_zero_drops_pair() -> None:
    # Pair at index 1 removed. Remaining ln(3/2) and ln(6/4) are equal, mean ln 1.5.
    obs = np.array([2.0, 0.0, 4.0])
    assert he.h10_mhe(SIM, obs, remove_zero=True) == pytest.approx(math.log(1.5), rel=1e-9)


# ----------------------------------------------------------------------- h10_mahe
# Mean absolute H10 = (|ln1.5| + |ln0.25| + |ln1.5|) / 3 = (2 ln 1.5 + ln 4) / 3.
H10_MAE_SHARED = (2 * math.log(1.5) + math.log(4.0)) / 3


def test_h10_mahe__hand_computed_value() -> None:
    assert he.h10_mahe(SIM, OBS) == pytest.approx(H10_MAE_SHARED, rel=1e-9)


def test_h10_mahe__equals_male() -> None:
    # Identity: H10 = ln(S/O), so mean |H10| equals MALE.
    assert he.h10_mahe(SIM, OBS) == pytest.approx(he.male(SIM, OBS), rel=1e-12)


def test_h10_mahe__never_negative() -> None:
    # Absolute values are non-negative for any input.
    obs = np.array([1.0, 2.0, 5.0, 9.0])
    sim = np.array([2.0, 1.0, 1.0, 20.0])
    assert he.h10_mahe(sim, obs) >= 0


def test_h10_mahe__nan_pair_removed() -> None:
    # Pair at index 1 removed. |ln1.5| and |ln1.5| give mean ln 1.5.
    sim = np.array([3.0, NAN, 6.0])
    assert he.h10_mahe(sim, OBS) == pytest.approx(math.log(1.5), rel=1e-9)


# ----------------------------------------------------------------------- h10_rmshe
# RMS of ln(S/O) = sqrt((ln1.5^2 + ln0.25^2 + ln1.5^2) / 3).
H10_RMS_SHARED = math.sqrt((2 * math.log(1.5) ** 2 + math.log(0.25) ** 2) / 3)


def test_h10_rmshe__hand_computed_value() -> None:
    assert he.h10_rmshe(SIM, OBS) == pytest.approx(H10_RMS_SHARED, rel=1e-9)


def test_h10_rmshe__equals_sqrt_msle() -> None:
    # Identity: RMS of ln(S/O) is sqrt of the mean squared log error.
    assert he.h10_rmshe(SIM, OBS) == pytest.approx(math.sqrt(he.msle(SIM, OBS)), rel=1e-12)


def test_h10_rmshe__identical_series_is_zero() -> None:
    assert he.h10_rmshe(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_h10_rmshe__at_least_absolute_mean() -> None:
    # Root mean square >= |mean| (Cauchy-Schwarz / Jensen) for any real sample.
    assert he.h10_rmshe(SIM, OBS) >= abs(he.h10_mhe(SIM, OBS))


# ------------------------------------------------------------------------ h7_mhe
# H7 = (S-O)/min(O,S). Shared dataset: min = [2, 1, 4], so H7 = [1/2, -3, 1/2], mean -2/3.


def test_h7_mhe__hand_computed_value() -> None:
    assert he.h7_mhe(SIM, OBS) == pytest.approx(-2 / 3, rel=1e-9)


def test_h7_mhe__uses_min_denominator_not_max() -> None:
    # With max(O,S) (H8) the mean is -1/36. Using min(O,S) gives -2/3, so the two differ.
    assert he.h7_mhe(SIM, OBS) != pytest.approx(-1 / 36, rel=1e-6)


def test_h7_mhe__identical_series_is_zero() -> None:
    assert he.h7_mhe(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_h7_mhe__nan_pair_removed() -> None:
    # Pair at index 1 removed. Remaining H7 = [1/2, 2/4] = [0.5, 0.5], mean 0.5.
    sim = np.array([3.0, NAN, 6.0])
    assert he.h7_mhe(sim, OBS) == pytest.approx(0.5, rel=1e-9)


# ----------------------------------------------------------------------- h7_mahe
# Mean |H7| = (1/2 + 3 + 1/2) / 3 = 4/3.


def test_h7_mahe__hand_computed_value() -> None:
    assert he.h7_mahe(SIM, OBS) == pytest.approx(4 / 3, rel=1e-9)


def test_h7_mahe__at_least_absolute_mean() -> None:
    # Mean of absolute values >= absolute value of mean.
    assert he.h7_mahe(SIM, OBS) >= abs(he.h7_mhe(SIM, OBS))


def test_h7_mahe__identical_series_is_zero() -> None:
    assert he.h7_mahe(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_h7_mahe__remove_neg_drops_pair() -> None:
    # Negative observed value at index 1 removes that pair. Remaining |H7| = [1/2, 1/2].
    obs = np.array([2.0, -4.0, 4.0])
    assert he.h7_mahe(SIM, obs, remove_neg=True) == pytest.approx(0.5, rel=1e-9)


# ----------------------------------------------------------------------- h7_rmshe
# RMS of H7 = sqrt((1/4 + 9 + 1/4) / 3) = sqrt(9.5 / 3).


def test_h7_rmshe__hand_computed_value() -> None:
    assert he.h7_rmshe(SIM, OBS) == pytest.approx(math.sqrt(9.5 / 3), rel=1e-9)


def test_h7_rmshe__at_least_absolute_mean() -> None:
    assert he.h7_rmshe(SIM, OBS) >= abs(he.h7_mhe(SIM, OBS))


def test_h7_rmshe__identical_series_is_zero() -> None:
    assert he.h7_rmshe(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_h7_rmshe__nan_pair_removed() -> None:
    # Remaining H7 = [0.5, 0.5], so RMS = 0.5.
    sim = np.array([3.0, NAN, 6.0])
    assert he.h7_rmshe(sim, OBS) == pytest.approx(0.5, rel=1e-9)


# ------------------------------------------------------------------------ h8_mhe
# H8 = (S-O)/max(O,S). Shared dataset: max = [3, 4, 6], so H8 = [1/3, -3/4, 1/3].
# Mean = (1/3 - 3/4 + 1/3) / 3 = -1/36.


def test_h8_mhe__hand_computed_value() -> None:
    assert he.h8_mhe(SIM, OBS) == pytest.approx(-1 / 36, rel=1e-9)


def test_h8_mhe__bounded_by_one() -> None:
    # |S-O| / max(O,S) <= 1 for non-negative data, so |H8| <= 1 and |mean| <= 1.
    assert abs(he.h8_mhe(SIM, OBS)) <= 1


def test_h8_mhe__identical_series_is_zero() -> None:
    assert he.h8_mhe(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_h8_mhe__nan_pair_removed() -> None:
    # Pair at index 1 removed. Remaining H8 = [1/3, 2/6] = [1/3, 1/3], mean 1/3.
    sim = np.array([3.0, NAN, 6.0])
    assert he.h8_mhe(sim, OBS) == pytest.approx(1 / 3, rel=1e-9)


# ----------------------------------------------------------------------- h8_mahe
# Mean |H8| = (1/3 + 3/4 + 1/3) / 3 = 17/36.


def test_h8_mahe__hand_computed_value() -> None:
    assert he.h8_mahe(SIM, OBS) == pytest.approx(17 / 36, rel=1e-9)


def test_h8_mahe__at_least_absolute_mean() -> None:
    assert he.h8_mahe(SIM, OBS) >= abs(he.h8_mhe(SIM, OBS))


def test_h8_mahe__identical_series_is_zero() -> None:
    assert he.h8_mahe(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_h8_mahe__remove_neg_drops_pair() -> None:
    # Negative observed value at index 1 removes that pair. Remaining |H8| = [1/3, 1/3].
    obs = np.array([2.0, -4.0, 4.0])
    assert he.h8_mahe(SIM, obs, remove_neg=True) == pytest.approx(1 / 3, rel=1e-9)


# ---------------------------------------------------------------------- h8_rmshe
# RMS of H8 = sqrt(((1/3)^2 + (3/4)^2 + (1/3)^2) / 3).
H8_RMS_SHARED = math.sqrt(((1 / 3) ** 2 + (3 / 4) ** 2 + (1 / 3) ** 2) / 3)


def test_h8_rmshe__hand_computed_value() -> None:
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(H8_RMS_SHARED, rel=1e-9)


def test_h8_rmshe__at_least_absolute_mean() -> None:
    assert he.h8_rmshe(SIM, OBS) >= abs(he.h8_mhe(SIM, OBS))


def test_h8_rmshe__identical_series_is_zero() -> None:
    assert he.h8_rmshe(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_h8_rmshe__nan_pair_removed() -> None:
    # Remaining H8 = [1/3, 1/3], so RMS = 1/3.
    sim = np.array([3.0, NAN, 6.0])
    assert he.h8_rmshe(sim, OBS) == pytest.approx(1 / 3, rel=1e-9)


# ------------------------------------------------------------------------ male
# MALE = (1/n) sum |ln(S/O)|. Shared dataset gives (2 ln 1.5 + ln 4) / 3.


def test_male__hand_computed_value() -> None:
    assert he.male(SIM, OBS) == pytest.approx(H10_MAE_SHARED, rel=1e-9)


def test_male__at_least_absolute_mle() -> None:
    # Mean of absolute values >= absolute value of mean.
    assert he.male(SIM, OBS) >= abs(he.mle(SIM, OBS))


def test_male__identical_series_is_zero() -> None:
    assert he.male(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_male__remove_neg_drops_pair() -> None:
    # Negative observed value at index 1 removes that pair. Remaining |ln1.5| twice.
    obs = np.array([2.0, -4.0, 4.0])
    assert he.male(SIM, obs, remove_neg=True) == pytest.approx(math.log(1.5), rel=1e-9)


# ------------------------------------------------------------------------ mle
# MLE = (1/n) sum ln(S/O) = (2 ln 1.5 + ln 0.25) / 3.


def test_mle__hand_computed_value() -> None:
    assert he.mle(SIM, OBS) == pytest.approx(H10_MEAN_SHARED, rel=1e-9)


def test_mle__constant_ratio_gives_log_of_ratio() -> None:
    # If S = 2*O every ln(S/O) = ln 2, so MLE = ln 2.
    assert he.mle(2 * OBS, OBS) == pytest.approx(math.log(2), rel=1e-12)


def test_mle__swapping_arguments_flips_sign() -> None:
    # ln(O/S) = -ln(S/O), so swapping sim and obs negates the result.
    assert he.mle(OBS, SIM) == pytest.approx(-he.mle(SIM, OBS), rel=1e-12)


def test_mle__remove_zero_drops_pair() -> None:
    # Zero observation at index 1 removes that pair. Remaining ln(3/2) twice.
    obs = np.array([2.0, 0.0, 4.0])
    assert he.mle(SIM, obs, remove_zero=True) == pytest.approx(math.log(1.5), rel=1e-9)


# ------------------------------------------------------------------------ msle
# MSLE = (1/n) sum (ln(S/O))^2 = (2 ln(1.5)^2 + ln(0.25)^2) / 3.


def test_msle__hand_computed_value() -> None:
    expected = (2 * math.log(1.5) ** 2 + math.log(0.25) ** 2) / 3
    assert he.msle(SIM, OBS) == pytest.approx(expected, rel=1e-9)


def test_msle__constant_ratio_gives_squared_log_ratio() -> None:
    # If S = 2*O every term is (ln 2)^2.
    assert he.msle(2 * OBS, OBS) == pytest.approx(math.log(2) ** 2, rel=1e-12)


def test_msle__identical_series_is_zero() -> None:
    assert he.msle(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_msle__nan_pair_removed() -> None:
    # Pair at index 1 removed. Remaining (ln 1.5)^2 twice.
    sim = np.array([3.0, NAN, 6.0])
    assert he.msle(sim, OBS) == pytest.approx(math.log(1.5) ** 2, rel=1e-9)


# ------------------------------------------------------------------------ rmse
# RMSE = sqrt((1/n) sum (S-O)^2) = sqrt(14/3).


def test_rmse__hand_computed_value() -> None:
    assert he.rmse(SIM, OBS) == pytest.approx(math.sqrt(14 / 3), rel=1e-9)


def test_rmse__identical_series_is_zero() -> None:
    assert he.rmse(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_rmse__symmetric_in_arguments() -> None:
    # (S-O)^2 = (O-S)^2, so swapping arguments leaves RMSE unchanged.
    assert he.rmse(OBS, SIM) == pytest.approx(he.rmse(SIM, OBS), rel=1e-12)


def test_rmse__nan_pair_removed() -> None:
    # Pair at index 1 removed. Remaining squared errors 1 and 4, mean 2.5, sqrt(2.5).
    sim = np.array([3.0, NAN, 6.0])
    assert he.rmse(sim, OBS) == pytest.approx(math.sqrt(2.5), rel=1e-9)


def test_rmse__replace_nan_uses_given_value() -> None:
    # replace_nan=1 puts 1 at index 1, so sim = [3, 1, 6] and RMSE = sqrt(14/3).
    sim = np.array([3.0, NAN, 6.0])
    assert he.rmse(sim, OBS, replace_nan=1) == pytest.approx(math.sqrt(14 / 3), rel=1e-9)


def test_rmse__negative_values_kept_by_default() -> None:
    # Without remove_neg the negative observation stays. Errors 1, 5, 2 give
    # sum of squares 30, mean 10, RMSE sqrt(10).
    obs = np.array([2.0, -4.0, 4.0])
    assert he.rmse(SIM, obs) == pytest.approx(math.sqrt(10), rel=1e-9)


# ------------------------------------------------------------------------ mape
# MAPE = (100%/n) sum |(S-O)/O|. Shared dataset: |H1| = [1/2, 3/4, 1/2], mean 7/12, so 58.33%.


def test_mape__hand_computed_value() -> None:
    assert he.mape(SIM, OBS) == pytest.approx(100 * (7 / 12), rel=1e-9)


def test_mape__identical_series_is_zero() -> None:
    assert he.mape(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_mape__scales_linearly_with_error_size() -> None:
    # Doubling the error (S - O) doubles every |(S-O)/O|, so MAPE doubles.
    sim_double_error = OBS + 2 * (SIM - OBS)
    assert he.mape(sim_double_error, OBS) == pytest.approx(2 * he.mape(SIM, OBS), rel=1e-9)


def test_mape__remove_zero_drops_pair() -> None:
    # Zero observation at index 1 removes that pair. Remaining |H1| = [1/2, 1/2], so 50%.
    obs = np.array([2.0, 0.0, 4.0])
    assert he.mape(SIM, obs, remove_zero=True) == pytest.approx(50.0, rel=1e-9)


# ------------------------------------------------------------------------ mapd
# MAPD = 100% * sum|S-O| / sum|O|. Shared dataset: sum|S-O| = 6, sum|O| = 10, so 60%.


def test_mapd__hand_computed_value() -> None:
    # The docstring formula includes a factor of 100%, so the expected value is 60.
    assert he.mapd(SIM, OBS) == pytest.approx(60.0, rel=1e-9)


def test_mapd__identical_series_is_zero() -> None:
    assert he.mapd(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_mapd__invariant_to_common_scaling() -> None:
    # Numerator and denominator both scale by k, so the ratio is unchanged.
    assert he.mapd(10 * SIM, 10 * OBS) == pytest.approx(he.mapd(SIM, OBS), rel=1e-9)


def test_mapd__replace_nan_keeps_pair_unlike_removal() -> None:
    # Replacing gives sim = [3, 1, 6]: sum|S-O| = 6, sum|O| = 10.
    # Removing gives pairs (3,2),(6,4): sum|S-O| = 3, sum|O| = 6.
    # Ratio of the two outputs must be (6/10) / (3/6) = 1.2, whatever the percent factor.
    sim = np.array([3.0, NAN, 6.0])
    replaced = he.mapd(sim, OBS, replace_nan=1)
    removed = he.mapd(sim, OBS)
    assert replaced / removed == pytest.approx(1.2, rel=1e-9)


# ------------------------------------------------------------------------ nse
# NSE = 1 - sum((S-O)^2) / sum((O-Obar)^2) = 1 - 14 / (8/3) = -4.25.


def test_nse__hand_computed_value() -> None:
    assert he.nse(SIM, OBS) == pytest.approx(-4.25, rel=1e-9)


def test_nse__perfect_simulation_is_one() -> None:
    # Zero numerator gives NSE = 1.
    assert he.nse(OBS, OBS) == pytest.approx(1.0, rel=1e-12)


def test_nse__mean_of_observations_as_prediction_is_zero() -> None:
    # Predicting the observed mean gives numerator = denominator, so NSE = 0.
    sim = np.full(3, OBS.mean())
    assert he.nse(sim, OBS) == pytest.approx(0.0, abs=1e-12)


def test_nse__nan_pair_removed() -> None:
    # Pairs (3,2),(6,4): sum((S-O)^2) = 1 + 4 = 5. Obs [2,4] mean 3, sum of squares 2.
    # NSE = 1 - 5/2 = -1.5.
    sim = np.array([3.0, NAN, 6.0])
    assert he.nse(sim, OBS) == pytest.approx(-1.5, rel=1e-9)


# ------------------------------------------------------------------ pearson_r
# r = sum(dO dS) / (sqrt(sum dO^2) sqrt(sum dS^2)) = (2/3) / sqrt((8/3)(38/3)) = 2/sqrt(304).


def test_pearson_r__hand_computed_value() -> None:
    assert he.pearson_r(SIM, OBS) == pytest.approx(2 / math.sqrt(304), rel=1e-9)


def test_pearson_r__perfect_positive_linear_is_one() -> None:
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert he.pearson_r(2 * obs + 5, obs) == pytest.approx(1.0, rel=1e-9)


def test_pearson_r__perfect_negative_linear_is_minus_one() -> None:
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert he.pearson_r(-3 * obs + 1, obs) == pytest.approx(-1.0, rel=1e-9)


def test_pearson_r__invariant_to_affine_transform_of_sim() -> None:
    assert he.pearson_r(5 * SIM - 2, OBS) == pytest.approx(he.pearson_r(SIM, OBS), rel=1e-9)


def test_pearson_r__nan_pair_removed() -> None:
    # Two remaining points (3,2),(6,4) lie on a line, so r = 1.
    sim = np.array([3.0, NAN, 6.0])
    assert he.pearson_r(sim, OBS) == pytest.approx(1.0, rel=1e-9)


# ----------------------------------------------------------------- mean_var
# MV = var(ln O) - var(ln S). Population variance is assumed: the docstring says only "var".
# For obs = [2, 4, 4] with sim = [1, 1, 1]: ln S = 0 so var(ln S) = 0.
# ln O = [ln2, 2ln2, 2ln2], mean 5ln2/3, sum of squared deviations 6 ln2^2 / 9,
# population variance = 2 ln2^2 / 9.


def test_mean_var__hand_computed_value_population_variance() -> None:
    sim = np.array([1.0, 1.0, 1.0])
    assert he.mean_var(sim, OBS) == pytest.approx(2 * math.log(2) ** 2 / 9, rel=1e-9)


def test_mean_var__scaled_sim_gives_zero() -> None:
    # sim = 2*obs gives ln S = ln O + ln 2, a constant shift, so variances match and MV = 0.
    assert he.mean_var(2 * OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def test_mean_var__swapping_arguments_flips_sign() -> None:
    # MV(sim, obs) = var(ln obs) - var(ln sim), so swapping arguments negates it.
    assert he.mean_var(OBS, SIM) == pytest.approx(-he.mean_var(SIM, OBS), rel=1e-9)


def test_mean_var__identical_series_is_zero() -> None:
    assert he.mean_var(OBS, OBS) == pytest.approx(0.0, abs=1e-12)
