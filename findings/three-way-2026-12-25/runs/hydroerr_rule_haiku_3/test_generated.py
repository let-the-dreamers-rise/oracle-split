"""Unit tests for selected HydroErr metrics.

Expected values come only from the formulas written in each function's docstring (and the
papers those docstrings cite), or from mathematical identities. Hand-checkable cases use small
arrays whose results are written as closed forms. "Reference B" literals are the documented
formula evaluated with plain numpy on the arrays below; they were not produced by HydroErr.
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

E = np.e
NAN = np.nan
INF = np.inf

# Reference dataset B (inputs from the HydroErr docstring examples).
SIM_B = np.array([5, 7, 9, 2, 4.5, 6.7])
OBS_B = np.array([4.7, 6, 10, 2.5, 4, 7])

# Dataset used for constant-ratio checks: sim = 2 * obs.
OBS_2 = np.array([1.0, 2.0, 3.0, 4.0])
SIM_2 = 2.0 * OBS_2


# ---------------------------------------------------------------- acc
# ACC formula (acc docstring, Murphy & Epstein 1989): (1/n) sum (S-Sbar)(O-Obar) / (sigma_o sigma_s).
# With population sigma this equals the Pearson correlation of the anomalies.


def test_acc__linear_positive_pattern_gives_one():
    # Identity: ACC is the correlation of anomalies; an exact positive linear relation gives 1.
    obs = np.array([1.0, 2.0, 3.0, 7.0])
    sim = 2.0 * obs + 3.0
    assert he.acc(sim, obs) == pytest.approx(1.0)


def test_acc__linear_negative_pattern_gives_minus_one():
    # Identity: an exact negative linear relation gives correlation -1 (range in acc docstring).
    obs = np.array([1.0, 2.0, 3.0, 7.0])
    sim = -obs
    assert he.acc(sim, obs) == pytest.approx(-1.0)


def test_acc__hand_computed_three_point_case():
    # obs anomalies (-1, 0, 1), sim anomalies (-1, 1, 0). Sum of products = 1, n = 3,
    # sigma_o = sigma_s = sqrt(2/3). ACC = (1/3)*1 / (2/3) = 0.5.
    obs = np.array([1.0, 2.0, 3.0])
    sim = np.array([1.0, 3.0, 2.0])
    assert he.acc(sim, obs) == pytest.approx(0.5)


def test_acc__matches_pearson_correlation_identity():
    # Identity from the formula: with population sigma, ACC equals the Pearson r of the same data.
    # Pearson r of reference B = 0.9610793632835262 (pearson_r docstring formula, evaluated).
    assert he.acc(SIM_B, OBS_B) == pytest.approx(0.9610793632835262)


def test_acc__nan_pair_is_removed_before_computation():
    # First pair contains NaN in sim and is removed; the rest is the three-point case above.
    sim = np.array([NAN, 1.0, 3.0, 2.0])
    obs = np.array([100.0, 1.0, 2.0, 3.0])
    assert he.acc(sim, obs) == pytest.approx(0.5)


# ---------------------------------------------------------------- mle
# MLE = (1/n) sum ln(S_i/O_i)  (mle docstring; Tornquist, Vartia & Vartia 1985).


def test_mle__perfect_fit_gives_zero():
    assert he.mle(OBS_B, OBS_B) == pytest.approx(0.0)


def test_mle__constant_ratio_e_gives_one():
    # ln(e * o / o) = 1 for every pair.
    obs = np.array([1.0, 2.0, 5.0])
    assert he.mle(E * obs, obs) == pytest.approx(1.0)


def test_mle__constant_ratio_two_gives_ln2():
    assert he.mle(SIM_2, OBS_2) == pytest.approx(np.log(2.0))


def test_mle__swapping_arguments_flips_sign():
    # Identity: ln(O/S) = -ln(S/O).
    assert he.mle(OBS_B, SIM_B) == pytest.approx(-he.mle(SIM_B, OBS_B))


def test_mle__reference_dataset_b():
    assert he.mle(SIM_B, OBS_B) == pytest.approx(-0.006416261738116603)


def test_mle__remove_zero_drops_pair_with_zero_sim():
    # Pair 0 has sim = 0 and is removed. Remaining ratios are 4/2 and 8/4, so MLE = ln 2.
    sim = np.array([0.0, 4.0, 8.0])
    obs = np.array([1.0, 2.0, 4.0])
    assert he.mle(sim, obs, remove_zero=True) == pytest.approx(np.log(2.0))


def test_mle__nan_pair_is_removed():
    sim = np.array([NAN, 2.0, 4.0, 8.0])
    obs = np.array([1000.0, 1.0, 2.0, 4.0])
    assert he.mle(sim, obs) == pytest.approx(np.log(2.0))


# ---------------------------------------------------------------- male
# MALE = (1/n) sum |ln(S_i/O_i)|  (male docstring; Tornquist et al. 1985).


def test_male__constant_ratio_gives_abs_log():
    obs = np.array([1.0, 2.0, 5.0])
    assert he.male(obs / E, obs) == pytest.approx(1.0)


def test_male__opposite_signs_do_not_cancel():
    # ln(e) = 1 and ln(1/e) = -1. Mean of signed values is 0, mean of absolute values is 1.
    obs = np.array([1.0, 1.0])
    sim = np.array([E, 1.0 / E])
    assert he.male(sim, obs) == pytest.approx(1.0)


def test_male__symmetric_under_swap():
    # Identity: |ln(S/O)| = |ln(O/S)|.
    assert he.male(OBS_B, SIM_B) == pytest.approx(he.male(SIM_B, OBS_B))


def test_male__reference_dataset_b():
    assert he.male(SIM_B, OBS_B) == pytest.approx(0.11768596813869303)


def test_male__replace_nan_uses_given_value_not_removal():
    # sim[0] = NaN is replaced by 8, so pair 0 is (8, 1): |ln 8| = 3 ln 2. Other pairs give 0.
    # Mean = 3 ln 2 / 3 = ln 2.
    sim = np.array([NAN, 2.0, 4.0])
    obs = np.array([1.0, 2.0, 4.0])
    assert he.male(sim, obs, replace_nan=8.0) == pytest.approx(np.log(2.0))


def test_male__remove_neg_drops_pair_with_negative_sim():
    # Pair 1 (sim = -4) is removed. Remaining ratios are 2 and 2, so MALE = ln 2.
    sim = np.array([2.0, -4.0, 8.0])
    obs = np.array([1.0, 2.0, 4.0])
    assert he.male(sim, obs, remove_neg=True) == pytest.approx(np.log(2.0))


# ---------------------------------------------------------------- msle
# MSLE = (1/n) sum (ln(S_i/O_i))^2  (msle docstring; Tornquist et al. 1985).


def test_msle__constant_ratio_e_gives_one():
    obs = np.array([1.0, 2.0, 5.0])
    assert he.msle(E * obs, obs) == pytest.approx(1.0)


def test_msle__opposite_log_ratios_square_to_one():
    # Ratios e and 1/e give log values +1 and -1; squares are both 1.
    obs = np.array([1.0, 1.0])
    sim = np.array([E, 1.0 / E])
    assert he.msle(sim, obs) == pytest.approx(1.0)


def test_msle__constant_ratio_two_gives_ln2_squared():
    assert he.msle(SIM_2, OBS_2) == pytest.approx(np.log(2.0) ** 2)


def test_msle__perfect_fit_gives_zero():
    assert he.msle(OBS_B, OBS_B) == pytest.approx(0.0)


def test_msle__reference_dataset_b():
    assert he.msle(SIM_B, OBS_B) == pytest.approx(0.017379398944911514)


def test_msle__remove_zero_drops_pair_with_zero_sim():
    sim = np.array([0.0, 4.0, 8.0])
    obs = np.array([1.0, 2.0, 4.0])
    assert he.msle(sim, obs, remove_zero=True) == pytest.approx(np.log(2.0) ** 2)


# ---------------------------------------------------------------- rmse
# RMSE = sqrt((1/n) sum (S_i - O_i)^2)  (rmse docstring; Willmott & Matsuura 2005).


def test_rmse__perfect_fit_gives_zero():
    assert he.rmse(OBS_B, OBS_B) == pytest.approx(0.0)


def test_rmse__constant_offset_equals_offset():
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    assert he.rmse(obs + 3.0, obs) == pytest.approx(3.0)


def test_rmse__hand_computed_case():
    # Squared errors 9 and 16, plus 0 and 0. Mean = 25/4 = 6.25, root = 2.5.
    sim = np.array([0.0, 0.0, 0.0, 0.0])
    obs = np.array([3.0, 4.0, 0.0, 0.0])
    assert he.rmse(sim, obs) == pytest.approx(2.5)


def test_rmse__scales_linearly_with_data_scale():
    # Identity: rmse(c*S, c*O) = c * rmse(S, O).
    assert he.rmse(2.0 * SIM_B, 2.0 * OBS_B) == pytest.approx(2.0 * 0.668331255192114)


def test_rmse__reference_dataset_b():
    assert he.rmse(SIM_B, OBS_B) == pytest.approx(0.668331255192114)


def test_rmse__nan_pair_is_removed():
    # Pair 0 (sim = NaN) is removed. Remaining squared errors 9, 16, 0 over 3 pairs: sqrt(25/3).
    sim = np.array([NAN, 0.0, 0.0, 0.0])
    obs = np.array([1000.0, 3.0, 4.0, 0.0])
    assert he.rmse(sim, obs) == pytest.approx(5.0 / np.sqrt(3.0))


def test_rmse__default_inf_pair_is_removed():
    # Pair 0 (sim = inf) is removed by default. Remaining squared errors 9, 16, 0 over 3 pairs.
    sim = np.array([INF, 0.0, 0.0, 0.0])
    obs = np.array([1.0, 3.0, 4.0, 0.0])
    assert he.rmse(sim, obs) == pytest.approx(5.0 / np.sqrt(3.0))


def test_rmse__replace_inf_uses_given_value():
    # sim[0] = inf replaced by 10: error 9 at pair 0. Squared errors 81, 9, 16, 0 over 4 pairs.
    sim = np.array([INF, 0.0, 0.0, 0.0])
    obs = np.array([1.0, 3.0, 4.0, 0.0])
    assert he.rmse(sim, obs, replace_inf=10.0) == pytest.approx(np.sqrt(106.0 / 4.0))


def test_rmse__remove_neg_drops_pair_with_negative_sim():
    # Pair 0 removed. Remaining errors 0 and -2, mean square 2, root sqrt(2).
    sim = np.array([-5.0, 3.0, 4.0])
    obs = np.array([1.0, 3.0, 6.0])
    assert he.rmse(sim, obs, remove_neg=True) == pytest.approx(np.sqrt(2.0))


# ---------------------------------------------------------------- pearson_r
# r = sum (O-Obar)(S-Sbar) / (sqrt(sum (O-Obar)^2) sqrt(sum (S-Sbar)^2))
# (pearson_r docstring; Pearson 1895).


def test_pearson_r__positive_linear_gives_one():
    obs = np.array([1.0, 2.0, 3.0, 7.0])
    assert he.pearson_r(2.0 * obs + 3.0, obs) == pytest.approx(1.0)


def test_pearson_r__negative_linear_gives_minus_one():
    obs = np.array([1.0, 2.0, 3.0, 7.0])
    assert he.pearson_r(-obs, obs) == pytest.approx(-1.0)


def test_pearson_r__hand_computed_three_point_case():
    # O anomalies (-1, 0, 1), S anomalies (-1, 1, 0). Products sum to 1.
    # Denominator sqrt(2) * sqrt(2) = 2. r = 0.5.
    obs = np.array([1.0, 2.0, 3.0])
    sim = np.array([1.0, 3.0, 2.0])
    assert he.pearson_r(sim, obs) == pytest.approx(0.5)


def test_pearson_r__invariant_to_affine_change_of_sim():
    # Identity: r(a*S + b, O) = r(S, O) for a > 0.
    assert he.pearson_r(10.0 * SIM_B + 5.0, OBS_B) == pytest.approx(0.9610793632835262)


def test_pearson_r__symmetric_in_arguments():
    assert he.pearson_r(OBS_B, SIM_B) == pytest.approx(he.pearson_r(SIM_B, OBS_B))


def test_pearson_r__reference_dataset_b():
    assert he.pearson_r(SIM_B, OBS_B) == pytest.approx(0.9610793632835262)


def test_pearson_r__nan_pair_is_removed():
    sim = np.array([NAN, 1.0, 3.0, 2.0])
    obs = np.array([100.0, 1.0, 2.0, 3.0])
    assert he.pearson_r(sim, obs) == pytest.approx(0.5)


# ---------------------------------------------------------------- nse
# NSE = 1 - sum (S-O)^2 / sum (O-Obar)^2  (nse docstring; Nash & Sutcliffe 1970).


def test_nse__perfect_fit_gives_one():
    assert he.nse(OBS_B, OBS_B) == pytest.approx(1.0)


def test_nse__predicting_observed_mean_gives_zero():
    # Obs mean is 2. Numerator sum (2-O)^2 = 2, denominator sum (O-2)^2 = 2. NSE = 0.
    obs = np.array([1.0, 2.0, 3.0])
    sim = np.array([2.0, 2.0, 2.0])
    assert he.nse(sim, obs) == pytest.approx(0.0)


def test_nse__constant_offset_of_one_gives_minus_half():
    # Numerator sum of 1s over 3 points = 3. Denominator = 2. NSE = 1 - 3/2 = -0.5.
    obs = np.array([1.0, 2.0, 3.0])
    sim = obs + 1.0
    assert he.nse(sim, obs) == pytest.approx(-0.5)


def test_nse__hand_computed_case():
    # Numerator = 0 + 0 + 1 = 1. Denominator = 1 + 0 + 1 = 2. NSE = 1 - 1/2 = 0.5.
    obs = np.array([1.0, 2.0, 3.0])
    sim = np.array([1.0, 2.0, 4.0])
    assert he.nse(sim, obs) == pytest.approx(0.5)


def test_nse__reference_dataset_b():
    assert he.nse(SIM_B, OBS_B) == pytest.approx(0.922093023255814)


def test_nse__nan_pair_is_removed():
    sim = np.array([NAN, 1.0, 2.0, 4.0])
    obs = np.array([100.0, 1.0, 2.0, 3.0])
    assert he.nse(sim, obs) == pytest.approx(0.5)


# ---------------------------------------------------------------- mape
# MAPE = (100% / n) sum |(S_i - O_i) / O_i|  (mape docstring).


def test_mape__perfect_fit_gives_zero():
    assert he.mape(OBS_B, OBS_B) == pytest.approx(0.0)


def test_mape__double_prediction_gives_hundred_percent():
    assert he.mape(SIM_2, OBS_2) == pytest.approx(100.0)


def test_mape__half_prediction_gives_fifty_percent():
    assert he.mape(0.5 * OBS_2, OBS_2) == pytest.approx(50.0)


def test_mape__hand_computed_case():
    # Relative errors 1/10 and 2/20 are both 0.1. Mean 0.1 gives 10 percent.
    obs = np.array([10.0, 20.0])
    sim = np.array([11.0, 18.0])
    assert he.mape(sim, obs) == pytest.approx(10.0)


def test_mape__reference_dataset_b():
    assert he.mape(SIM_B, OBS_B) == pytest.approx(11.639226612630866)


def test_mape__nan_pair_is_removed():
    sim = np.array([NAN, 11.0, 18.0])
    obs = np.array([7.0, 10.0, 20.0])
    assert he.mape(sim, obs) == pytest.approx(10.0)


# ---------------------------------------------------------------- mapd
# MAPD = 100% * sum |S_i - O_i| / sum |O_i|  (mapd docstring).


def test_mapd__perfect_fit_gives_zero():
    assert he.mapd(OBS_B, OBS_B) == pytest.approx(0.0)


def test_mapd__double_prediction_gives_hundred_percent():
    # sum|S-O| = sum O and sum|O| = sum O, so 100%.
    assert he.mapd(SIM_2, OBS_2) == pytest.approx(100.0)


def test_mapd__hand_computed_case():
    # Sum of absolute errors 2 + 0 = 2. Sum of |O| = 30. 100 * 2 / 30 = 6.6667.
    obs = np.array([10.0, 20.0])
    sim = np.array([12.0, 20.0])
    assert he.mapd(sim, obs) == pytest.approx(100.0 * 2.0 / 30.0)


def test_mapd__reference_dataset_b():
    # Formula gives 100 * 3.6 / 34.2 = 10.5263 (percent). The docstring example shows 0.10526.
    assert he.mapd(SIM_B, OBS_B) == pytest.approx(100.0 * 3.6 / 34.2)


def test_mapd__nan_pair_is_removed():
    sim = np.array([NAN, 12.0, 20.0])
    obs = np.array([7.0, 10.0, 20.0])
    assert he.mapd(sim, obs) == pytest.approx(100.0 * 2.0 / 30.0)


# ---------------------------------------------------------------- h1_mhe
# H1 = (S_i - O_i) / O_i ; mean H error = (1/n) sum H  (h1_mhe docstring; Tornquist et al. 1985).


def test_h1_mhe__perfect_fit_gives_zero():
    assert he.h1_mhe(OBS_B, OBS_B) == pytest.approx(0.0)


def test_h1_mhe__double_prediction_gives_one():
    # H1 = O / O = 1 for every pair.
    assert he.h1_mhe(SIM_2, OBS_2) == pytest.approx(1.0)


def test_h1_mhe__half_prediction_gives_minus_half():
    # H1 = (0.5 O - O) / O = -0.5.
    assert he.h1_mhe(0.5 * OBS_2, OBS_2) == pytest.approx(-0.5)


def test_h1_mhe__hand_computed_case():
    # H1 values: (2-1)/1 = 1 and (1-2)/2 = -0.5. Mean 0.25.
    obs = np.array([1.0, 2.0])
    sim = np.array([2.0, 1.0])
    assert he.h1_mhe(sim, obs) == pytest.approx(0.25)


def test_h1_mhe__reference_dataset_b():
    assert he.h1_mhe(SIM_B, OBS_B) == pytest.approx(0.002106551840594386)


def test_h1_mhe__nan_pair_is_removed():
    sim = np.array([NAN, 2.0, 1.0])
    obs = np.array([7.0, 1.0, 2.0])
    assert he.h1_mhe(sim, obs) == pytest.approx(0.25)


def test_h1_mhe__remove_zero_drops_pair_with_zero_obs():
    # H1 divides by O, so the pair with obs = 0 must be dropped for the result to be finite.
    sim = np.array([3.0, 2.0, 1.0])
    obs = np.array([0.0, 1.0, 2.0])
    assert he.h1_mhe(sim, obs, remove_zero=True) == pytest.approx(0.25)


# ---------------------------------------------------------------- h7_mhe
# H7 = (S_i - O_i) / min(O_i, S_i) ; mean H error  (h7_mhe docstring; Tornquist et al. 1985).


def test_h7_mhe__perfect_fit_gives_zero():
    assert he.h7_mhe(OBS_B, OBS_B) == pytest.approx(0.0)


def test_h7_mhe__double_prediction_gives_one():
    # min(O, 2O) = O, so H7 = O / O = 1.
    assert he.h7_mhe(SIM_2, OBS_2) == pytest.approx(1.0)


def test_h7_mhe__half_prediction_gives_minus_one():
    # min(O, 0.5 O) = 0.5 O, so H7 = (-0.5 O) / (0.5 O) = -1. Distinguishes H7 from H1 (-0.5).
    assert he.h7_mhe(0.5 * OBS_2, OBS_2) == pytest.approx(-1.0)


def test_h7_mhe__hand_computed_case():
    # Pair (1, 2): (1-2)/min(2,1) = -1. Pair (6, 4): (6-4)/min(4,6) = 0.5. Mean -0.25.
    obs = np.array([2.0, 4.0])
    sim = np.array([1.0, 6.0])
    assert he.h7_mhe(sim, obs) == pytest.approx(-0.25)


def test_h7_mhe__reference_dataset_b():
    assert he.h7_mhe(SIM_B, OBS_B) == pytest.approx(-0.008398462768897831)


def test_h7_mhe__remove_neg_drops_pair_with_negative_sim():
    # Pair 0 removed. Remaining pairs (1, 2) and (6, 4) give -1 and 0.5, mean -0.25.
    sim = np.array([-1.0, 1.0, 6.0])
    obs = np.array([2.0, 2.0, 4.0])
    assert he.h7_mhe(sim, obs, remove_neg=True) == pytest.approx(-0.25)


# ---------------------------------------------------------------- h7_mahe
# Absolute H7 error = (1/n) sum |H7|  (h7_mahe docstring).


def test_h7_mahe__perfect_fit_gives_zero():
    assert he.h7_mahe(OBS_B, OBS_B) == pytest.approx(0.0)


def test_h7_mahe__half_prediction_gives_one():
    assert he.h7_mahe(0.5 * OBS_2, OBS_2) == pytest.approx(1.0)


def test_h7_mahe__hand_computed_case():
    # |H7| values are 1 and 0.5. Mean 0.75.
    obs = np.array([2.0, 4.0])
    sim = np.array([1.0, 6.0])
    assert he.h7_mahe(sim, obs) == pytest.approx(0.75)


def test_h7_mahe__never_below_absolute_value_of_mean():
    # Identity: mean of |x| >= |mean of x|. Here |mean H7| = 0.25 and mean |H7| = 0.75.
    obs = np.array([2.0, 4.0])
    sim = np.array([1.0, 6.0])
    assert he.h7_mahe(sim, obs) >= abs(he.h7_mhe(sim, obs))


def test_h7_mahe__reference_dataset_b():
    assert he.h7_mahe(SIM_B, OBS_B) == pytest.approx(0.1268972807358009)


def test_h7_mahe__nan_pair_is_removed():
    sim = np.array([NAN, 1.0, 6.0])
    obs = np.array([9.0, 2.0, 4.0])
    assert he.h7_mahe(sim, obs) == pytest.approx(0.75)


# ---------------------------------------------------------------- h7_rmshe
# RMS H7 error = sqrt((1/n) sum H7^2)  (h7_rmshe docstring).


def test_h7_rmshe__perfect_fit_gives_zero():
    assert he.h7_rmshe(OBS_B, OBS_B) == pytest.approx(0.0)


def test_h7_rmshe__double_and_half_prediction_both_give_one():
    # H7 = +1 for double and -1 for half; squares are both 1.
    assert he.h7_rmshe(SIM_2, OBS_2) == pytest.approx(1.0)
    assert he.h7_rmshe(0.5 * OBS_2, OBS_2) == pytest.approx(1.0)


def test_h7_rmshe__hand_computed_case():
    # H7 = -1 and 0.5. Squares 1 and 0.25. Mean 0.625. Root sqrt(0.625).
    obs = np.array([2.0, 4.0])
    sim = np.array([1.0, 6.0])
    assert he.h7_rmshe(sim, obs) == pytest.approx(np.sqrt(0.625))


def test_h7_rmshe__reference_dataset_b():
    assert he.h7_rmshe(SIM_B, OBS_B) == pytest.approx(0.14394883315334478)


def test_h7_rmshe__remove_zero_drops_pair_with_zero_obs():
    sim = np.array([3.0, 1.0, 6.0])
    obs = np.array([0.0, 2.0, 4.0])
    assert he.h7_rmshe(sim, obs, remove_zero=True) == pytest.approx(np.sqrt(0.625))


# ---------------------------------------------------------------- h8_mhe
# H8 = (S_i - O_i) / max(O_i, S_i) ; mean H error  (h8_mhe docstring; Tornquist et al. 1985).


def test_h8_mhe__perfect_fit_gives_zero():
    assert he.h8_mhe(OBS_B, OBS_B) == pytest.approx(0.0)


def test_h8_mhe__double_prediction_gives_half():
    # max(O, 2O) = 2O, so H8 = O / (2O) = 0.5.
    assert he.h8_mhe(SIM_2, OBS_2) == pytest.approx(0.5)


def test_h8_mhe__half_prediction_gives_minus_half():
    # max(O, 0.5 O) = O, so H8 = -0.5.
    assert he.h8_mhe(0.5 * OBS_2, OBS_2) == pytest.approx(-0.5)


def test_h8_mhe__hand_computed_case():
    # Pair (1, 2): (1-2)/max(2,1) = -1/2. Pair (6, 4): (6-4)/max(4,6) = 1/3. Mean = -1/12.
    obs = np.array([2.0, 4.0])
    sim = np.array([1.0, 6.0])
    assert he.h8_mhe(sim, obs) == pytest.approx(-1.0 / 12.0)


def test_h8_mhe__reference_dataset_b():
    assert he.h8_mhe(SIM_B, OBS_B) == pytest.approx(-0.00481481481481482)


def test_h8_mhe__nan_pair_is_removed():
    sim = np.array([NAN, 1.0, 6.0])
    obs = np.array([9.0, 2.0, 4.0])
    assert he.h8_mhe(sim, obs) == pytest.approx(-1.0 / 12.0)


# ---------------------------------------------------------------- h8_mahe
# Absolute H8 error = (1/n) sum |H8|  (h8_mahe docstring).


def test_h8_mahe__perfect_fit_gives_zero():
    assert he.h8_mahe(OBS_B, OBS_B) == pytest.approx(0.0)


def test_h8_mahe__double_prediction_gives_half():
    assert he.h8_mahe(SIM_2, OBS_2) == pytest.approx(0.5)


def test_h8_mahe__hand_computed_case():
    # |H8| values are 1/2 and 1/3. Mean = 5/12.
    obs = np.array([2.0, 4.0])
    sim = np.array([1.0, 6.0])
    assert he.h8_mahe(sim, obs) == pytest.approx(5.0 / 12.0)


def test_h8_mahe__reference_dataset_b():
    assert he.h8_mahe(SIM_B, OBS_B) == pytest.approx(0.10947089947089948)


def test_h8_mahe__replace_nan_uses_given_value():
    # sim[0] replaced by 4 gives pair (4, 9): |(4-9)/max(9,4)| = 5/9. Other pairs: (1,2) and (6,4).
    # Absolute H8 values: 5/9, 1/2, 1/3. Mean = (5/9 + 1/2 + 1/3) / 3.
    sim = np.array([NAN, 1.0, 6.0])
    obs = np.array([9.0, 2.0, 4.0])
    expected = (5.0 / 9.0 + 0.5 + 1.0 / 3.0) / 3.0
    assert he.h8_mahe(sim, obs, replace_nan=4.0) == pytest.approx(expected)


# ---------------------------------------------------------------- h8_rmshe
# RMS H8 error = sqrt((1/n) sum H8^2)  (h8_rmshe docstring).


def test_h8_rmshe__perfect_fit_gives_zero():
    assert he.h8_rmshe(OBS_B, OBS_B) == pytest.approx(0.0)


def test_h8_rmshe__double_prediction_gives_half():
    assert he.h8_rmshe(SIM_2, OBS_2) == pytest.approx(0.5)


def test_h8_rmshe__hand_computed_case():
    # H8^2 values are 1/4 and 1/9. Mean 13/72. Root sqrt(13/72).
    obs = np.array([2.0, 4.0])
    sim = np.array([1.0, 6.0])
    assert he.h8_rmshe(sim, obs) == pytest.approx(np.sqrt(13.0 / 72.0))


def test_h8_rmshe__reference_dataset_b():
    assert he.h8_rmshe(SIM_B, OBS_B) == pytest.approx(0.1212370797044159)


def test_h8_rmshe__nan_pair_is_removed():
    sim = np.array([NAN, 1.0, 6.0])
    obs = np.array([9.0, 2.0, 4.0])
    assert he.h8_rmshe(sim, obs) == pytest.approx(np.sqrt(13.0 / 72.0))


# ---------------------------------------------------------------- h10_mhe
# H10 = ln(S_i / O_i) ; mean H error  (h10_mhe docstring; Tornquist et al. 1985).


def test_h10_mhe__perfect_fit_gives_zero():
    assert he.h10_mhe(OBS_B, OBS_B) == pytest.approx(0.0)


def test_h10_mhe__constant_ratio_e_gives_one():
    obs = np.array([1.0, 2.0, 5.0])
    assert he.h10_mhe(E * obs, obs) == pytest.approx(1.0)


def test_h10_mhe__constant_ratio_two_gives_ln2():
    assert he.h10_mhe(SIM_2, OBS_2) == pytest.approx(np.log(2.0))


def test_h10_mhe__identical_to_mle():
    # Identity: H10 = ln(S/O), so the mean H10 error equals MLE.
    assert he.h10_mhe(SIM_B, OBS_B) == pytest.approx(he.mle(SIM_B, OBS_B))


def test_h10_mhe__reference_dataset_b():
    assert he.h10_mhe(SIM_B, OBS_B) == pytest.approx(-0.006416261738116603)


def test_h10_mhe__remove_zero_drops_pair_with_zero_sim():
    sim = np.array([0.0, 4.0, 8.0])
    obs = np.array([1.0, 2.0, 4.0])
    assert he.h10_mhe(sim, obs, remove_zero=True) == pytest.approx(np.log(2.0))


# ---------------------------------------------------------------- h10_mahe
# Absolute H10 error = (1/n) sum |ln(S/O)|  (h10_mahe docstring).


def test_h10_mahe__constant_ratio_e_gives_one():
    obs = np.array([1.0, 2.0, 5.0])
    assert he.h10_mahe(E * obs, obs) == pytest.approx(1.0)


def test_h10_mahe__opposite_signs_do_not_cancel():
    # Log ratios +1 and -1. Signed mean is 0, absolute mean is 1.
    obs = np.array([1.0, 1.0])
    sim = np.array([E, 1.0 / E])
    assert he.h10_mahe(sim, obs) == pytest.approx(1.0)


def test_h10_mahe__identical_to_male():
    # Identity: |ln(S/O)| is the male integrand.
    assert he.h10_mahe(SIM_B, OBS_B) == pytest.approx(he.male(SIM_B, OBS_B))


def test_h10_mahe__reference_dataset_b():
    assert he.h10_mahe(SIM_B, OBS_B) == pytest.approx(0.11768596813869303)


def test_h10_mahe__nan_pair_is_removed():
    sim = np.array([NAN, 2.0, 4.0, 8.0])
    obs = np.array([1000.0, 1.0, 2.0, 4.0])
    assert he.h10_mahe(sim, obs) == pytest.approx(np.log(2.0))


# ---------------------------------------------------------------- h10_rmshe
# RMS H10 error = sqrt((1/n) sum H10^2)  (h10_rmshe docstring).


def test_h10_rmshe__perfect_fit_gives_zero():
    assert he.h10_rmshe(OBS_B, OBS_B) == pytest.approx(0.0)


def test_h10_rmshe__constant_ratio_e_gives_one():
    obs = np.array([1.0, 2.0, 5.0])
    assert he.h10_rmshe(E * obs, obs) == pytest.approx(1.0)


def test_h10_rmshe__squared_equals_msle():
    # Identity: (RMS of ln ratios)^2 = mean of (ln ratios)^2 = MSLE.
    assert he.h10_rmshe(SIM_B, OBS_B) ** 2 == pytest.approx(he.msle(SIM_B, OBS_B))


def test_h10_rmshe__reference_dataset_b():
    assert he.h10_rmshe(SIM_B, OBS_B) == pytest.approx(0.13183094835777945)


def test_h10_rmshe__remove_neg_drops_pair_with_negative_sim():
    # Pair 0 removed. Remaining ratios 2 and 2, so the RMS log error is ln 2.
    sim = np.array([-2.0, 2.0, 8.0])
    obs = np.array([1.0, 1.0, 4.0])
    assert he.h10_rmshe(sim, obs, remove_neg=True) == pytest.approx(np.log(2.0))


# ---------------------------------------------------------------- mean_var
# MV = var(ln O_1..ln O_n) - var(ln S_1..ln S_n)  (mean_var docstring).
# The docstring does not state the ddof of var. Tests that depend on the value use the
# population variance (divide by n), which is the 1/n convention used in the other formulas.


def test_mean_var__identical_series_gives_zero():
    assert he.mean_var(OBS_B, OBS_B) == pytest.approx(0.0)


def test_mean_var__constant_scaling_gives_zero():
    # Identity: scaling by c adds ln(c) to every log value, which leaves variance unchanged.
    assert he.mean_var(2.0 * OBS_B, OBS_B) == pytest.approx(0.0)


def test_mean_var__sign_is_positive_when_observed_log_spread_is_larger():
    # ln O = (0, 1), ln S = (0, 0). Var(ln O) > Var(ln S), so MV > 0.
    obs = np.array([1.0, E])
    sim = np.array([1.0, 1.0])
    assert he.mean_var(sim, obs) > 0.0


def test_mean_var__sign_is_negative_when_simulated_log_spread_is_larger():
    obs = np.array([1.0, 1.0])
    sim = np.array([1.0, E])
    assert he.mean_var(sim, obs) < 0.0


def test_mean_var__hand_computed_population_variance_case():
    # ln O = (0, 1): population variance 0.25. ln S = (0, 0): variance 0. MV = 0.25.
    obs = np.array([1.0, E])
    sim = np.array([1.0, 1.0])
    assert he.mean_var(sim, obs) == pytest.approx(0.25)


def test_mean_var__antisymmetric_under_swap():
    # Identity: MV(S, O) = -MV(O, S).
    assert he.mean_var(SIM_B, OBS_B) == pytest.approx(-he.mean_var(OBS_B, SIM_B))


def test_mean_var__nan_pair_is_removed():
    # After removing pair 0, sim = (1, 1) and obs = (1, e). Same as the population case above.
    sim = np.array([NAN, 1.0, 1.0])
    obs = np.array([7.0, 1.0, E])
    assert he.mean_var(sim, obs) == pytest.approx(0.25)
