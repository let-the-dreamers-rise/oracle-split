"""Unit tests for HydroErr metric functions.

Expected values come only from the formulas written in each function's docstring
(and the papers those docstrings cite), or from mathematical identities. The
reference helpers below are transcriptions of those formulas.

Conventions used by the reference helpers:
- ln is the natural logarithm.
- "var" in mean_var is the population variance (divisor n), i.e. np.var with ddof=0.
  The docstring does not say which divisor to use; this is the one choice made here.
- The standard deviations in acc are population standard deviations (divisor n),
  which makes acc equal to the Pearson r (see the acc identity test).
"""

import math

import numpy as np
import pytest

import HydroErr.HydroErr as he


# Hand-computed example: S = [1, 6], O = [2, 3].
#   S/O = [0.5, 2],  S-O = [-1, 3],  O-mean(O) = [-0.5, 0.5],  mean(O) = 2.5
SIM2 = np.array([1.0, 6.0])
OBS2 = np.array([2.0, 3.0])


# ---------------------------------------------------------------------------
# Reference formulas (transcribed from the docstrings)
# ---------------------------------------------------------------------------

def _ref_mle(s, o):
    # MLE = (1/n) sum ln(S_i/O_i)  (Tornquist, Vartia and Vartia 1985)
    return np.mean(np.log(s / o))


def _ref_male(s, o):
    # MALE = (1/n) sum |ln(S_i/O_i)|  (Tornquist et al. 1985)
    return np.mean(np.abs(np.log(s / o)))


def _ref_msle(s, o):
    # MSLE = (1/n) sum (ln(S_i/O_i))^2  (Tornquist et al. 1985)
    return np.mean(np.log(s / o) ** 2)


def _ref_rmse(s, o):
    # RMSE = sqrt((1/n) sum (S_i-O_i)^2)  (Willmott and Matsuura 2005)
    return np.sqrt(np.mean((s - o) ** 2))


def _ref_pearson_r(s, o):
    # R = sum (O_i-mean O)(S_i-mean S) / (sqrt(sum (O_i-mean O)^2) sqrt(sum (S_i-mean S)^2))
    # (Pearson 1895)
    do = o - o.mean()
    ds = s - s.mean()
    return np.sum(do * ds) / (np.sqrt(np.sum(do ** 2)) * np.sqrt(np.sum(ds ** 2)))


def _ref_acc(s, o):
    # ACC = (1/n) sum (S_i-mean S)(O_i-mean O) / (sigma_o sigma_s)
    # sigma is the population standard deviation (divisor n). Murphy and Epstein 1989.
    n = s.size
    return np.sum((s - s.mean()) * (o - o.mean())) / n / (np.std(o) * np.std(s))


def _ref_mape(s, o):
    # MAPE = (100 percent / n) sum |(S_i-O_i)/O_i|  (docstring formula)
    return 100.0 / s.size * np.sum(np.abs((s - o) / o))


def _ref_mapd(s, o):
    # MAPD = 100 percent * sum|S_i-O_i| / sum|O_i|  (docstring formula)
    return 100.0 * np.sum(np.abs(s - o)) / np.sum(np.abs(o))


def _ref_nse(s, o):
    # NSE = 1 - sum (S_i-O_i)^2 / sum (O_i-mean O)^2  (Nash and Sutcliffe 1970)
    return 1.0 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)


def _ref_h1_mhe(s, o):
    # H1 = (S_i-O_i)/O_i ; mean H  (Tornquist et al. 1985)
    return np.mean((s - o) / o)


def _ref_h7_mhe(s, o):
    # H7 = (S_i-O_i)/min(O_i,S_i) ; mean H  (Tornquist et al. 1985)
    return np.mean((s - o) / np.minimum(o, s))


def _ref_h7_mahe(s, o):
    # H7 ; mean |H|  (Tornquist et al. 1985)
    return np.mean(np.abs((s - o) / np.minimum(o, s)))


def _ref_h7_rmshe(s, o):
    # H7 ; sqrt(mean H^2)  (Tornquist et al. 1985)
    return np.sqrt(np.mean(((s - o) / np.minimum(o, s)) ** 2))


def _ref_h8_mhe(s, o):
    # H8 = (S_i-O_i)/max(O_i,S_i) ; mean H  (Tornquist et al. 1985)
    return np.mean((s - o) / np.maximum(o, s))


def _ref_h8_mahe(s, o):
    # H8 ; mean |H|  (Tornquist et al. 1985)
    return np.mean(np.abs((s - o) / np.maximum(o, s)))


def _ref_h8_rmshe(s, o):
    # H8 ; sqrt(mean H^2)  (Tornquist et al. 1985)
    return np.sqrt(np.mean(((s - o) / np.maximum(o, s)) ** 2))


def _ref_h10_mhe(s, o):
    # H10 = ln(S_i/O_i) ; mean H  (Tornquist et al. 1985)
    return np.mean(np.log(s / o))


def _ref_h10_mahe(s, o):
    # H10 ; mean |H|  (Tornquist et al. 1985)
    return np.mean(np.abs(np.log(s / o)))


def _ref_h10_rmshe(s, o):
    # H10 ; sqrt(mean H^2)  (Tornquist et al. 1985)
    return np.sqrt(np.mean(np.log(s / o) ** 2))


def _ref_mean_var(s, o):
    # MV = var(ln O_1..ln O_n) - var(ln S_1..ln S_n)  (docstring formula, population var)
    return np.var(np.log(o)) - np.var(np.log(s))


# ---------------------------------------------------------------------------
# Shared checks
# ---------------------------------------------------------------------------

def _random_pair():
    """Positive random observed and simulated series (fixed seed)."""
    rng = np.random.default_rng(20251225)
    obs = rng.uniform(0.5, 10.0, 40)
    sim = obs * rng.uniform(0.6, 1.6, 40)
    return sim, obs


def _drop(sim, obs, idx):
    """Remove the same positions from both series."""
    keep = np.ones(sim.size, dtype=bool)
    keep[idx] = False
    return sim[keep], obs[keep]


def _check_random(fn, ref):
    sim, obs = _random_pair()
    assert fn(sim, obs) == pytest.approx(ref(sim, obs), rel=1e-9)


def _check_nan_pairs(fn, ref):
    # Documented default: a NaN in either series removes that index from both series.
    sim, obs = _random_pair()
    sim[3] = np.nan
    obs[7] = np.nan
    s, o = _drop(sim, obs, [3, 7])
    assert fn(sim, obs) == pytest.approx(ref(s, o), rel=1e-9)


def _check_replace_nan(fn, ref, value=2.0):
    # Documented: replace_nan substitutes the given value for NaN in both arrays.
    sim, obs = _random_pair()
    sim_nan = sim.copy()
    sim_nan[3] = np.nan
    obs_nan = obs.copy()
    obs_nan[7] = np.nan
    exp_sim = sim.copy()
    exp_sim[3] = value
    exp_obs = obs.copy()
    exp_obs[7] = value
    got = fn(sim_nan, obs_nan, replace_nan=value)
    assert got == pytest.approx(ref(exp_sim, exp_obs), rel=1e-9)


def _check_remove_neg(fn, ref):
    # Documented: remove_neg drops the index from both series when either value is negative.
    sim, obs = _random_pair()
    sim_neg = sim.copy()
    sim_neg[2] = -1.5
    obs_neg = obs.copy()
    obs_neg[10] = -0.5
    s, o = _drop(sim, obs, [2, 10])
    assert fn(sim_neg, obs_neg, remove_neg=True) == pytest.approx(ref(s, o), rel=1e-9)


def _check_remove_zero(fn, ref):
    # Documented: remove_zero drops the index from both series when either value is zero.
    sim, obs = _random_pair()
    sim_zero = sim.copy()
    sim_zero[12] = 0.0
    obs_zero = obs.copy()
    obs_zero[4] = 0.0
    s, o = _drop(sim, obs, [4, 12])
    assert fn(sim_zero, obs_zero, remove_zero=True) == pytest.approx(ref(s, o), rel=1e-9)


# ---------------------------------------------------------------------------
# mle
# ---------------------------------------------------------------------------

def test_mle__matches_hand_computed_example():
    # ln(1/2) + ln(6/3) = -ln2 + ln2 = 0, so the mean is 0. Formula: MLE = mean ln(S/O).
    assert he.mle(SIM2, OBS2) == pytest.approx(0.0, abs=1e-12)


def test_mle__matches_formula_on_random_data():
    _check_random(he.mle, _ref_mle)


def test_mle__drops_nan_pairs_by_default():
    _check_nan_pairs(he.mle, _ref_mle)


def test_mle__replace_nan_substitutes_value():
    _check_replace_nan(he.mle, _ref_mle)


def test_mle__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.mle, _ref_mle)


def test_mle__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.mle, _ref_mle)


def test_mle__swapping_arguments_negates_result():
    # ln(O/S) = -ln(S/O), so swapping sim and obs flips the sign.
    sim, obs = _random_pair()
    assert he.mle(obs, sim) == pytest.approx(-he.mle(sim, obs), rel=1e-9)


# ---------------------------------------------------------------------------
# male
# ---------------------------------------------------------------------------

def test_male__matches_hand_computed_example():
    # |ln(1/2)| = ln2 and |ln(6/3)| = ln2, so the mean is ln2. Formula: mean |ln(S/O)|.
    assert he.male(SIM2, OBS2) == pytest.approx(math.log(2.0))


def test_male__matches_formula_on_random_data():
    _check_random(he.male, _ref_male)


def test_male__drops_nan_pairs_by_default():
    _check_nan_pairs(he.male, _ref_male)


def test_male__replace_nan_substitutes_value():
    _check_replace_nan(he.male, _ref_male)


def test_male__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.male, _ref_male)


def test_male__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.male, _ref_male)


def test_male__is_symmetric_under_swap_and_bounds_abs_mle():
    # |ln(S/O)| = |ln(O/S)|, so male is symmetric. Also mean|x| >= |mean x| (triangle inequality),
    # so male >= |mle|.
    sim, obs = _random_pair()
    assert he.male(obs, sim) == pytest.approx(he.male(sim, obs), rel=1e-9)
    assert he.male(sim, obs) >= abs(he.mle(sim, obs)) - 1e-12


# ---------------------------------------------------------------------------
# msle
# ---------------------------------------------------------------------------

def test_msle__matches_hand_computed_example():
    # ((ln 0.5)^2 + (ln 2)^2) / 2 = (ln 2)^2. Formula: mean (ln(S/O))^2.
    assert he.msle(SIM2, OBS2) == pytest.approx(math.log(2.0) ** 2)


def test_msle__matches_formula_on_random_data():
    _check_random(he.msle, _ref_msle)


def test_msle__drops_nan_pairs_by_default():
    _check_nan_pairs(he.msle, _ref_msle)


def test_msle__replace_nan_substitutes_value():
    _check_replace_nan(he.msle, _ref_msle)


def test_msle__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.msle, _ref_msle)


def test_msle__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.msle, _ref_msle)


def test_msle__constant_ratio_gives_squared_log_of_ratio():
    # If S = 2O for every i, ln(S/O) = ln2 at every point, so MSLE = (ln2)^2.
    sim, obs = _random_pair()
    assert he.msle(2.0 * obs, obs) == pytest.approx(math.log(2.0) ** 2, rel=1e-9)


# ---------------------------------------------------------------------------
# rmse
# ---------------------------------------------------------------------------

def test_rmse__matches_hand_computed_example():
    # Errors S-O = [-1, 3]; mean of squares = (1+9)/2 = 5; RMSE = sqrt(5).
    assert he.rmse(SIM2, OBS2) == pytest.approx(math.sqrt(5.0))


def test_rmse__matches_formula_on_random_data():
    _check_random(he.rmse, _ref_rmse)


def test_rmse__drops_nan_pairs_by_default():
    _check_nan_pairs(he.rmse, _ref_rmse)


def test_rmse__replace_nan_substitutes_value():
    _check_replace_nan(he.rmse, _ref_rmse)


def test_rmse__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.rmse, _ref_rmse)


def test_rmse__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.rmse, _ref_rmse)


def test_rmse__constant_offset_gives_offset_magnitude():
    # If S = O + c, every error is c, so RMSE = |c|.
    sim, obs = _random_pair()
    assert he.rmse(obs + 3.0, obs) == pytest.approx(3.0, rel=1e-9)


def test_rmse__identical_series_give_zero():
    _, obs = _random_pair()
    assert he.rmse(obs, obs) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# pearson_r
# ---------------------------------------------------------------------------

def test_pearson_r__matches_hand_computed_example():
    # Two points with both series increasing: r = 1 (Pearson 1895 formula gives 2.5/2.5).
    assert he.pearson_r(SIM2, OBS2) == pytest.approx(1.0)


def test_pearson_r__matches_formula_on_random_data():
    _check_random(he.pearson_r, _ref_pearson_r)


def test_pearson_r__drops_nan_pairs_by_default():
    _check_nan_pairs(he.pearson_r, _ref_pearson_r)


def test_pearson_r__replace_nan_substitutes_value():
    _check_replace_nan(he.pearson_r, _ref_pearson_r)


def test_pearson_r__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.pearson_r, _ref_pearson_r)


def test_pearson_r__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.pearson_r, _ref_pearson_r)


def test_pearson_r__positive_linear_relation_gives_one():
    _, obs = _random_pair()
    assert he.pearson_r(2.0 * obs + 5.0, obs) == pytest.approx(1.0, rel=1e-9)


def test_pearson_r__negative_linear_relation_gives_minus_one():
    _, obs = _random_pair()
    assert he.pearson_r(-obs, obs) == pytest.approx(-1.0, rel=1e-9)


def test_pearson_r__invariant_to_scaling_of_simulated_series():
    sim, obs = _random_pair()
    assert he.pearson_r(3.0 * sim, obs) == pytest.approx(he.pearson_r(sim, obs), rel=1e-9)


# ---------------------------------------------------------------------------
# acc
# ---------------------------------------------------------------------------

def test_acc__matches_hand_computed_example():
    # Two points: sigma_o = 0.5, sigma_s = 2.5, (1/2) sum (S-mean S)(O-mean O) = 1.25,
    # so ACC = 1.25 / (0.5 * 2.5) = 1.
    assert he.acc(SIM2, OBS2) == pytest.approx(1.0)


def test_acc__matches_formula_on_random_data():
    _check_random(he.acc, _ref_acc)


def test_acc__drops_nan_pairs_by_default():
    _check_nan_pairs(he.acc, _ref_acc)


def test_acc__replace_nan_substitutes_value():
    _check_replace_nan(he.acc, _ref_acc)


def test_acc__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.acc, _ref_acc)


def test_acc__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.acc, _ref_acc)


def test_acc__equals_pearson_r_with_population_std():
    # With population standard deviations, (1/n) sum(dS)(dO)/(sigma_s sigma_o) is exactly
    # the Pearson correlation, so ACC equals R.
    sim, obs = _random_pair()
    assert he.acc(sim, obs) == pytest.approx(he.pearson_r(sim, obs), rel=1e-9)


def test_acc__invariant_to_shift_of_simulated_series():
    # ACC uses anomalies (deviations from the mean), so adding a constant changes nothing.
    sim, obs = _random_pair()
    assert he.acc(sim + 10.0, obs) == pytest.approx(he.acc(sim, obs), rel=1e-9)


# ---------------------------------------------------------------------------
# mape
# ---------------------------------------------------------------------------

def test_mape__matches_hand_computed_example():
    # |(-1)/2| = 0.5 and |3/3| = 1; MAPE = 100 * (0.5 + 1) / 2 = 75 percent.
    assert he.mape(SIM2, OBS2) == pytest.approx(75.0)


def test_mape__matches_formula_on_random_data():
    _check_random(he.mape, _ref_mape)


def test_mape__drops_nan_pairs_by_default():
    _check_nan_pairs(he.mape, _ref_mape)


def test_mape__replace_nan_substitutes_value():
    _check_replace_nan(he.mape, _ref_mape)


def test_mape__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.mape, _ref_mape)


def test_mape__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.mape, _ref_mape)


def test_mape__ten_percent_overestimate_gives_ten():
    # If S = 1.1 O, every |(S-O)/O| = 0.1, so MAPE = 10 percent.
    _, obs = _random_pair()
    assert he.mape(1.1 * obs, obs) == pytest.approx(10.0, rel=1e-9)


def test_mape__identical_series_give_zero():
    _, obs = _random_pair()
    assert he.mape(obs, obs) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# mapd
# ---------------------------------------------------------------------------

def test_mapd__matches_hand_computed_example():
    # sum|S-O| = 1 + 3 = 4; sum|O| = 2 + 3 = 5; MAPD = 100 * 4 / 5 = 80 percent.
    assert he.mapd(SIM2, OBS2) == pytest.approx(80.0)


def test_mapd__matches_formula_on_random_data():
    _check_random(he.mapd, _ref_mapd)


def test_mapd__drops_nan_pairs_by_default():
    _check_nan_pairs(he.mapd, _ref_mapd)


def test_mapd__replace_nan_substitutes_value():
    _check_replace_nan(he.mapd, _ref_mapd)


def test_mapd__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.mapd, _ref_mapd)


def test_mapd__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.mapd, _ref_mapd)


def test_mapd__ten_percent_overestimate_gives_ten():
    # sum|S-O| = 0.1 sum|O| when S = 1.1 O, so MAPD = 10 percent.
    _, obs = _random_pair()
    assert he.mapd(1.1 * obs, obs) == pytest.approx(10.0, rel=1e-9)


def test_mapd__identical_series_give_zero():
    _, obs = _random_pair()
    assert he.mapd(obs, obs) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# nse
# ---------------------------------------------------------------------------

def test_nse__matches_hand_computed_example():
    # sum(S-O)^2 = 10; sum(O-mean O)^2 = 0.25 + 0.25 = 0.5; NSE = 1 - 10/0.5 = -19.
    assert he.nse(SIM2, OBS2) == pytest.approx(-19.0)


def test_nse__matches_formula_on_random_data():
    _check_random(he.nse, _ref_nse)


def test_nse__drops_nan_pairs_by_default():
    _check_nan_pairs(he.nse, _ref_nse)


def test_nse__replace_nan_substitutes_value():
    _check_replace_nan(he.nse, _ref_nse)


def test_nse__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.nse, _ref_nse)


def test_nse__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.nse, _ref_nse)


def test_nse__perfect_simulation_gives_one():
    _, obs = _random_pair()
    assert he.nse(obs, obs) == pytest.approx(1.0, rel=1e-9)


def test_nse__mean_of_observations_as_simulation_gives_zero():
    # If S_i = mean(O) for all i, the numerator equals the denominator, so NSE = 0.
    _, obs = _random_pair()
    sim = np.full(obs.size, obs.mean())
    assert he.nse(sim, obs) == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# h1_mhe
# ---------------------------------------------------------------------------

def test_h1_mhe__matches_hand_computed_example():
    # H1 = (S-O)/O: -1/2 = -0.5 and 3/3 = 1; mean = 0.25.
    assert he.h1_mhe(SIM2, OBS2) == pytest.approx(0.25)


def test_h1_mhe__matches_formula_on_random_data():
    _check_random(he.h1_mhe, _ref_h1_mhe)


def test_h1_mhe__drops_nan_pairs_by_default():
    _check_nan_pairs(he.h1_mhe, _ref_h1_mhe)


def test_h1_mhe__replace_nan_substitutes_value():
    _check_replace_nan(he.h1_mhe, _ref_h1_mhe)


def test_h1_mhe__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.h1_mhe, _ref_h1_mhe)


def test_h1_mhe__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.h1_mhe, _ref_h1_mhe)


def test_h1_mhe__double_simulation_gives_one():
    # S = 2O gives H1 = O/O = 1 at every point.
    _, obs = _random_pair()
    assert he.h1_mhe(2.0 * obs, obs) == pytest.approx(1.0, rel=1e-9)


# ---------------------------------------------------------------------------
# h7_mhe
# ---------------------------------------------------------------------------

def test_h7_mhe__matches_hand_computed_example():
    # H7 = (S-O)/min(O,S): -1/1 = -1 and 3/3 = 1; mean = 0.
    assert he.h7_mhe(SIM2, OBS2) == pytest.approx(0.0, abs=1e-12)


def test_h7_mhe__matches_formula_on_random_data():
    _check_random(he.h7_mhe, _ref_h7_mhe)


def test_h7_mhe__drops_nan_pairs_by_default():
    _check_nan_pairs(he.h7_mhe, _ref_h7_mhe)


def test_h7_mhe__replace_nan_substitutes_value():
    _check_replace_nan(he.h7_mhe, _ref_h7_mhe)


def test_h7_mhe__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.h7_mhe, _ref_h7_mhe)


def test_h7_mhe__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.h7_mhe, _ref_h7_mhe)


def test_h7_mhe__double_and_half_simulation_cancel_to_zero():
    # S = 2O: H7 = O/O = 1. S = O/2: H7 = (-O/2)/(O/2) = -1. Mean of +1 and -1 is 0.
    _, obs = _random_pair()
    sim = np.concatenate([2.0 * obs, 0.5 * obs])
    obs2 = np.concatenate([obs, obs])
    assert he.h7_mhe(sim, obs2) == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# h7_mahe
# ---------------------------------------------------------------------------

def test_h7_mahe__matches_hand_computed_example():
    # |H7| = |-1| and |1|; mean = 1.
    assert he.h7_mahe(SIM2, OBS2) == pytest.approx(1.0)


def test_h7_mahe__matches_formula_on_random_data():
    _check_random(he.h7_mahe, _ref_h7_mahe)


def test_h7_mahe__drops_nan_pairs_by_default():
    _check_nan_pairs(he.h7_mahe, _ref_h7_mahe)


def test_h7_mahe__replace_nan_substitutes_value():
    _check_replace_nan(he.h7_mahe, _ref_h7_mahe)


def test_h7_mahe__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.h7_mahe, _ref_h7_mahe)


def test_h7_mahe__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.h7_mahe, _ref_h7_mahe)


def test_h7_mahe__half_simulation_gives_one():
    # S = O/2: |H7| = |-O/2|/(O/2) = 1 at every point.
    _, obs = _random_pair()
    assert he.h7_mahe(0.5 * obs, obs) == pytest.approx(1.0, rel=1e-9)


# ---------------------------------------------------------------------------
# h7_rmshe
# ---------------------------------------------------------------------------

def test_h7_rmshe__matches_hand_computed_example():
    # H7 = [-1, 1]; sqrt(mean of squares) = sqrt(1) = 1.
    assert he.h7_rmshe(SIM2, OBS2) == pytest.approx(1.0)


def test_h7_rmshe__matches_formula_on_random_data():
    _check_random(he.h7_rmshe, _ref_h7_rmshe)


def test_h7_rmshe__drops_nan_pairs_by_default():
    _check_nan_pairs(he.h7_rmshe, _ref_h7_rmshe)


def test_h7_rmshe__replace_nan_substitutes_value():
    _check_replace_nan(he.h7_rmshe, _ref_h7_rmshe)


def test_h7_rmshe__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.h7_rmshe, _ref_h7_rmshe)


def test_h7_rmshe__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.h7_rmshe, _ref_h7_rmshe)


def test_h7_rmshe__scaled_simulation_gives_one_for_either_direction():
    # S = 2O and S = O/2 both give |H7| = 1 at every point.
    _, obs = _random_pair()
    assert he.h7_rmshe(2.0 * obs, obs) == pytest.approx(1.0, rel=1e-9)
    assert he.h7_rmshe(0.5 * obs, obs) == pytest.approx(1.0, rel=1e-9)


# ---------------------------------------------------------------------------
# h8_mhe
# ---------------------------------------------------------------------------

def test_h8_mhe__matches_hand_computed_example():
    # H8 = (S-O)/max(O,S): -1/2 = -0.5 and 3/6 = 0.5; mean = 0.
    assert he.h8_mhe(SIM2, OBS2) == pytest.approx(0.0, abs=1e-12)


def test_h8_mhe__matches_formula_on_random_data():
    _check_random(he.h8_mhe, _ref_h8_mhe)


def test_h8_mhe__drops_nan_pairs_by_default():
    _check_nan_pairs(he.h8_mhe, _ref_h8_mhe)


def test_h8_mhe__replace_nan_substitutes_value():
    _check_replace_nan(he.h8_mhe, _ref_h8_mhe)


def test_h8_mhe__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.h8_mhe, _ref_h8_mhe)


def test_h8_mhe__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.h8_mhe, _ref_h8_mhe)


def test_h8_mhe__double_simulation_gives_half():
    # S = 2O: H8 = O/(2O) = 0.5 at every point.
    _, obs = _random_pair()
    assert he.h8_mhe(2.0 * obs, obs) == pytest.approx(0.5, rel=1e-9)


def test_h8_mhe__half_simulation_gives_minus_half():
    # S = O/2: H8 = (-O/2)/O = -0.5 at every point.
    _, obs = _random_pair()
    assert he.h8_mhe(0.5 * obs, obs) == pytest.approx(-0.5, rel=1e-9)


# ---------------------------------------------------------------------------
# h8_mahe
# ---------------------------------------------------------------------------

def test_h8_mahe__matches_hand_computed_example():
    # |H8| = 0.5 and 0.5; mean = 0.5.
    assert he.h8_mahe(SIM2, OBS2) == pytest.approx(0.5)


def test_h8_mahe__matches_formula_on_random_data():
    _check_random(he.h8_mahe, _ref_h8_mahe)


def test_h8_mahe__drops_nan_pairs_by_default():
    _check_nan_pairs(he.h8_mahe, _ref_h8_mahe)


def test_h8_mahe__replace_nan_substitutes_value():
    _check_replace_nan(he.h8_mahe, _ref_h8_mahe)


def test_h8_mahe__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.h8_mahe, _ref_h8_mahe)


def test_h8_mahe__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.h8_mahe, _ref_h8_mahe)


def test_h8_mahe__scaled_simulation_gives_half_for_either_direction():
    # S = 2O and S = O/2 both give |H8| = 0.5 at every point.
    _, obs = _random_pair()
    assert he.h8_mahe(2.0 * obs, obs) == pytest.approx(0.5, rel=1e-9)
    assert he.h8_mahe(0.5 * obs, obs) == pytest.approx(0.5, rel=1e-9)


# ---------------------------------------------------------------------------
# h8_rmshe
# ---------------------------------------------------------------------------

def test_h8_rmshe__matches_hand_computed_example():
    # H8 = [-0.5, 0.5]; sqrt((0.25 + 0.25)/2) = 0.5.
    assert he.h8_rmshe(SIM2, OBS2) == pytest.approx(0.5)


def test_h8_rmshe__matches_formula_on_random_data():
    _check_random(he.h8_rmshe, _ref_h8_rmshe)


def test_h8_rmshe__drops_nan_pairs_by_default():
    _check_nan_pairs(he.h8_rmshe, _ref_h8_rmshe)


def test_h8_rmshe__replace_nan_substitutes_value():
    _check_replace_nan(he.h8_rmshe, _ref_h8_rmshe)


def test_h8_rmshe__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.h8_rmshe, _ref_h8_rmshe)


def test_h8_rmshe__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.h8_rmshe, _ref_h8_rmshe)


def test_h8_rmshe__scaled_simulation_gives_half_for_either_direction():
    _, obs = _random_pair()
    assert he.h8_rmshe(2.0 * obs, obs) == pytest.approx(0.5, rel=1e-9)
    assert he.h8_rmshe(0.5 * obs, obs) == pytest.approx(0.5, rel=1e-9)


# ---------------------------------------------------------------------------
# h10_mhe
# ---------------------------------------------------------------------------

def test_h10_mhe__matches_hand_computed_example():
    # H10 = ln(S/O): -ln2 and +ln2; mean = 0.
    assert he.h10_mhe(SIM2, OBS2) == pytest.approx(0.0, abs=1e-12)


def test_h10_mhe__matches_formula_on_random_data():
    _check_random(he.h10_mhe, _ref_h10_mhe)


def test_h10_mhe__drops_nan_pairs_by_default():
    _check_nan_pairs(he.h10_mhe, _ref_h10_mhe)


def test_h10_mhe__replace_nan_substitutes_value():
    _check_replace_nan(he.h10_mhe, _ref_h10_mhe)


def test_h10_mhe__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.h10_mhe, _ref_h10_mhe)


def test_h10_mhe__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.h10_mhe, _ref_h10_mhe)


def test_h10_mhe__double_simulation_gives_ln2():
    # S = 2O gives ln(2) at every point.
    _, obs = _random_pair()
    assert he.h10_mhe(2.0 * obs, obs) == pytest.approx(math.log(2.0), rel=1e-9)


def test_h10_mhe__half_simulation_gives_minus_ln2():
    _, obs = _random_pair()
    assert he.h10_mhe(0.5 * obs, obs) == pytest.approx(-math.log(2.0), rel=1e-9)


# ---------------------------------------------------------------------------
# h10_mahe
# ---------------------------------------------------------------------------

def test_h10_mahe__matches_hand_computed_example():
    # |ln(1/2)| = ln2 and |ln(2)| = ln2; mean = ln2.
    assert he.h10_mahe(SIM2, OBS2) == pytest.approx(math.log(2.0))


def test_h10_mahe__matches_formula_on_random_data():
    _check_random(he.h10_mahe, _ref_h10_mahe)


def test_h10_mahe__drops_nan_pairs_by_default():
    _check_nan_pairs(he.h10_mahe, _ref_h10_mahe)


def test_h10_mahe__replace_nan_substitutes_value():
    _check_replace_nan(he.h10_mahe, _ref_h10_mahe)


def test_h10_mahe__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.h10_mahe, _ref_h10_mahe)


def test_h10_mahe__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.h10_mahe, _ref_h10_mahe)


def test_h10_mahe__half_and_double_simulation_both_give_ln2():
    _, obs = _random_pair()
    assert he.h10_mahe(0.5 * obs, obs) == pytest.approx(math.log(2.0), rel=1e-9)
    assert he.h10_mahe(2.0 * obs, obs) == pytest.approx(math.log(2.0), rel=1e-9)


# ---------------------------------------------------------------------------
# h10_rmshe
# ---------------------------------------------------------------------------

def test_h10_rmshe__matches_hand_computed_example():
    # H10 = [-ln2, ln2]; sqrt(mean of squares) = ln2.
    assert he.h10_rmshe(SIM2, OBS2) == pytest.approx(math.log(2.0))


def test_h10_rmshe__matches_formula_on_random_data():
    _check_random(he.h10_rmshe, _ref_h10_rmshe)


def test_h10_rmshe__drops_nan_pairs_by_default():
    _check_nan_pairs(he.h10_rmshe, _ref_h10_rmshe)


def test_h10_rmshe__replace_nan_substitutes_value():
    _check_replace_nan(he.h10_rmshe, _ref_h10_rmshe)


def test_h10_rmshe__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.h10_rmshe, _ref_h10_rmshe)


def test_h10_rmshe__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.h10_rmshe, _ref_h10_rmshe)


def test_h10_rmshe__constant_ratio_gives_ln_of_ratio():
    _, obs = _random_pair()
    assert he.h10_rmshe(0.5 * obs, obs) == pytest.approx(math.log(2.0), rel=1e-9)


# ---------------------------------------------------------------------------
# mean_var
# ---------------------------------------------------------------------------

def test_mean_var__matches_hand_computed_example():
    # Population variance of two values a, b is ((b-a)/2)^2.
    # var(ln O) = (ln3 - ln2)^2 / 4 = (ln1.5)^2 / 4;  var(ln S) = (ln6 - ln1)^2 / 4 = (ln6)^2 / 4.
    expected = (math.log(1.5) ** 2 - math.log(6.0) ** 2) / 4.0
    assert he.mean_var(SIM2, OBS2) == pytest.approx(expected)


def test_mean_var__matches_formula_on_random_data():
    _check_random(he.mean_var, _ref_mean_var)


def test_mean_var__drops_nan_pairs_by_default():
    _check_nan_pairs(he.mean_var, _ref_mean_var)


def test_mean_var__replace_nan_substitutes_value():
    _check_replace_nan(he.mean_var, _ref_mean_var)


def test_mean_var__remove_neg_drops_negative_pairs():
    _check_remove_neg(he.mean_var, _ref_mean_var)


def test_mean_var__remove_zero_drops_zero_pairs():
    _check_remove_zero(he.mean_var, _ref_mean_var)


def test_mean_var__swapping_arguments_negates_result():
    # MV(S,O) = var(ln O) - var(ln S), so swapping the arguments flips the sign.
    sim, obs = _random_pair()
    assert he.mean_var(obs, sim) == pytest.approx(-he.mean_var(sim, obs), rel=1e-9)


def test_mean_var__scaling_simulation_leaves_result_unchanged():
    # ln(3S) = ln S + ln3 is a shift, which does not change the variance.
    sim, obs = _random_pair()
    assert he.mean_var(3.0 * sim, obs) == pytest.approx(he.mean_var(sim, obs), rel=1e-9)


def test_mean_var__identical_series_give_zero():
    _, obs = _random_pair()
    assert he.mean_var(obs, obs) == pytest.approx(0.0, abs=1e-12)
