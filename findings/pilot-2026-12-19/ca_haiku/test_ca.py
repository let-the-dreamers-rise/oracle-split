"""Unit tests for selected HydroErr metrics.

Notes on the expected values:
- Tests marked ``xfail(strict=True)`` encode the behaviour described in the docstring, which the
  current implementation does not produce. They are kept visible so the discrepancy is tracked.
- Tests that pin docstring example outputs are regression checks against the current code.
"""

import warnings

import numpy as np
import pytest

import HydroErr.HydroErr as he

# Data used in the library's docstring examples.
SIM = np.array([5, 7, 9, 2, 4.5, 6.7])
OBS = np.array([4.7, 6, 10, 2.5, 4, 7])

# Small hand-checkable pair used for several metrics.
SIM2 = np.array([2.0, 3.0])
OBS2 = np.array([1.0, 2.0])


def _rng_pair(seed=0, n=50):
    rng = np.random.default_rng(seed)
    return rng.uniform(1.0, 10.0, n), rng.uniform(1.0, 10.0, n)


# ----------------------------------------------------------------------------------------------
# mle
# ----------------------------------------------------------------------------------------------


def test_mle__identical_series_is_zero():
    x = np.array([1.0, 2.5, 3.0, 7.0])
    assert he.mle(x, x) == pytest.approx(0.0)


def test_mle__matches_mean_log1p_difference():
    expected = np.mean(np.log1p(SIM2) - np.log1p(OBS2))
    assert he.mle(SIM2, OBS2) == pytest.approx(expected)


def test_mle__positive_when_overestimating():
    assert he.mle(OBS2 * 3, OBS2) > 0


def test_mle__nan_pair_removed_with_warning():
    sim = np.array([2.0, np.nan, 3.0])
    obs = np.array([1.0, 2.0, 2.0])
    with pytest.warns(UserWarning):
        result = he.mle(sim, obs)
    assert result == pytest.approx(he.mle(SIM2, OBS2))


@pytest.mark.xfail(
    strict=True,
    reason="Docstring says MLE = mean(ln(S/O)); implementation uses log1p (ln(1+x)) differences.",
)
def test_mle__documented_log_ratio_formula():
    expected = np.mean(np.log(SIM2 / OBS2))
    assert he.mle(SIM2, OBS2) == pytest.approx(expected)


# ----------------------------------------------------------------------------------------------
# male
# ----------------------------------------------------------------------------------------------


def test_male__identical_series_is_zero():
    x = np.array([1.0, 2.5, 3.0, 7.0])
    assert he.male(x, x) == pytest.approx(0.0)


def test_male__matches_mean_abs_log1p_difference():
    sim = np.array([1.0, 4.0])
    obs = np.array([2.0, 2.0])
    expected = np.mean(np.abs(np.log1p(sim) - np.log1p(obs)))
    assert he.male(sim, obs) == pytest.approx(expected)


def test_male__nonnegative_and_bounds_mle():
    sim, obs = _rng_pair()
    result = he.male(sim, obs)
    assert result >= 0
    assert result >= abs(he.mle(sim, obs))


# ----------------------------------------------------------------------------------------------
# msle
# ----------------------------------------------------------------------------------------------


def test_msle__identical_series_is_zero():
    x = np.array([1.0, 2.5, 3.0, 7.0])
    assert he.msle(x, x) == pytest.approx(0.0)


def test_msle__matches_mean_squared_log1p_difference():
    expected = np.mean((np.log1p(SIM2) - np.log1p(OBS2)) ** 2)
    assert he.msle(SIM2, OBS2) == pytest.approx(expected)


def test_msle__at_least_squared_mle():
    sim, obs = _rng_pair(seed=1)
    assert he.msle(sim, obs) >= he.mle(sim, obs) ** 2


def test_msle__docstring_example():
    assert he.msle(SIM, OBS) == pytest.approx(0.010642164802448416)


# ----------------------------------------------------------------------------------------------
# acc
# ----------------------------------------------------------------------------------------------


def test_acc__docstring_example():
    assert he.acc(SIM, OBS) == pytest.approx(0.8008994694029383)


def test_acc__shift_invariant():
    sim, obs = _rng_pair(seed=2)
    assert he.acc(sim + 5.0, obs - 3.0) == pytest.approx(he.acc(sim, obs))


def test_acc__scale_invariant():
    sim, obs = _rng_pair(seed=3)
    assert he.acc(3.0 * sim, obs) == pytest.approx(he.acc(sim, obs))


def test_acc__negative_for_anticorrelated_anomalies():
    sim = np.array([1.0, 2.0, 3.0, 4.0])
    obs = sim[::-1].copy()
    assert he.acc(sim, obs) < 0


def test_acc__magnitude_bounded_by_one():
    sim, obs = _rng_pair(seed=4)
    assert abs(he.acc(sim, obs)) <= 1.0


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Docstring formula (1/n) * sum(anomalies) / (sigma_o * sigma_s) gives Pearson r for "
        "population std; implementation uses ddof=1 std, which scales the result by (n-1)/n."
    ),
)
def test_acc__perfect_match_is_one():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert he.acc(x, x) == pytest.approx(1.0)


# ----------------------------------------------------------------------------------------------
# mapd
# ----------------------------------------------------------------------------------------------


def test_mapd__known_value_as_fraction():
    # sum|S-O| = 2, sum|O| = 5 -> 0.4 (implementation returns a fraction, not a percentage)
    assert he.mapd(np.array([2.0, 3.0]), np.array([1.0, 4.0])) == pytest.approx(0.4)


@pytest.mark.xfail(
    strict=True,
    reason="Docstring formula has a 100% factor; implementation returns the fraction (no x100).",
)
def test_mapd__documented_percent_scale():
    assert he.mapd(np.array([2.0, 3.0]), np.array([1.0, 4.0])) == pytest.approx(40.0)


def test_mapd__perfect_is_zero():
    assert he.mapd(OBS, OBS) == pytest.approx(0.0)


def test_mapd__docstring_example():
    assert he.mapd(SIM, OBS) == pytest.approx(0.10526315789473682)


# ----------------------------------------------------------------------------------------------
# mape
# ----------------------------------------------------------------------------------------------


def test_mape__known_value():
    # |2-1|/1 = 1, |3-4|/4 = 0.25 -> mean 0.625 -> 62.5 %
    assert he.mape(np.array([2.0, 3.0]), np.array([1.0, 4.0])) == pytest.approx(62.5)


def test_mape__ten_percent_error_is_ten():
    assert he.mape(np.array([1.1, 0.9]), np.array([1.0, 1.0])) == pytest.approx(10.0)


def test_mape__perfect_is_zero():
    assert he.mape(OBS, OBS) == pytest.approx(0.0)


def test_mape__zero_observation_removed_with_remove_zero():
    sim = np.array([1.0, 2.0, 3.0])
    obs = np.array([0.0, 2.0, 3.0])
    with pytest.warns(UserWarning):
        result = he.mape(sim, obs, remove_zero=True)
    assert result == pytest.approx(0.0)


def test_mape__docstring_example():
    assert he.mape(SIM, OBS) == pytest.approx(11.639226612630866)


# ----------------------------------------------------------------------------------------------
# h7 family
# ----------------------------------------------------------------------------------------------


def test_h7_mhe__perfect_is_zero():
    assert he.h7_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h7_mhe__sign_follows_bias():
    assert he.h7_mhe(OBS * 2.0, OBS) > 0
    assert he.h7_mhe(OBS / 2.0, OBS) < 0


def test_h7_mhe__docstring_example():
    assert he.h7_mhe(SIM, OBS) == pytest.approx(0.0026331898007430263)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Docstring defines H7 = (S-O)/min(O,S) per element; implementation divides by the "
        "global minimum of S/O over the whole series."
    ),
)
def test_h7_mhe__documented_per_element_min():
    # S = [2, 3], O = [1, 2]: per element (S-O)/min(O,S) = [1, 0.5] -> mean 0.75
    assert he.h7_mhe(SIM2, OBS2) == pytest.approx(0.75)


def test_h7_mahe__perfect_is_zero():
    assert he.h7_mahe(OBS, OBS) == pytest.approx(0.0)


def test_h7_mahe__at_least_abs_mhe():
    sim, obs = _rng_pair(seed=5)
    assert he.h7_mahe(sim, obs) >= abs(he.h7_mhe(sim, obs)) - 1e-12


def test_h7_rmshe__perfect_is_zero():
    assert he.h7_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h7_rmshe__at_least_mahe():
    sim, obs = _rng_pair(seed=6)
    assert he.h7_rmshe(sim, obs) >= he.h7_mahe(sim, obs) - 1e-12


# ----------------------------------------------------------------------------------------------
# h8 family
# ----------------------------------------------------------------------------------------------


def test_h8_mhe__perfect_is_zero():
    assert he.h8_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h8_mhe__sign_follows_bias():
    assert he.h8_mhe(OBS * 2.0, OBS) > 0
    assert he.h8_mhe(OBS / 2.0, OBS) < 0


def test_h8_mhe__docstring_example():
    assert he.h8_mhe(SIM, OBS) == pytest.approx(0.0018056158633666466)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Docstring defines H8 = (S-O)/max(O,S) per element; implementation divides by the "
        "global maximum of S/O over the whole series."
    ),
)
def test_h8_mhe__documented_per_element_max():
    # S = [2, 3], O = [1, 2]: per element (S-O)/max(O,S) = [0.5, 1/3] -> mean 5/12
    assert he.h8_mhe(SIM2, OBS2) == pytest.approx(5.0 / 12.0)


def test_h8_mahe__perfect_is_zero():
    assert he.h8_mahe(OBS, OBS) == pytest.approx(0.0)


def test_h8_mahe__docstring_example():
    assert he.h8_mahe(SIM, OBS) == pytest.approx(0.099764799536836)


def test_h8_rmshe__perfect_is_zero():
    assert he.h8_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h8_rmshe__at_least_mahe():
    sim, obs = _rng_pair(seed=7)
    assert he.h8_rmshe(sim, obs) >= he.h8_mahe(sim, obs) - 1e-12


def test_h8_rmshe__docstring_example():
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(0.11027632503148076)


# ----------------------------------------------------------------------------------------------
# h10 family (log-ratio errors; implementation uses log1p differences)
# ----------------------------------------------------------------------------------------------


def test_h10_mhe__identical_is_zero():
    assert he.h10_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h10_mhe__matches_mean_log1p_difference():
    expected = np.mean(np.log1p(SIM2) - np.log1p(OBS2))
    assert he.h10_mhe(SIM2, OBS2) == pytest.approx(expected)


def test_h10_mhe__equals_mle():
    # Same log1p-difference definition as mle.
    assert he.h10_mhe(SIM, OBS) == pytest.approx(he.mle(SIM, OBS))


@pytest.mark.xfail(
    strict=True,
    reason="Docstring defines H10 = ln(S/O); implementation uses log1p(S) - log1p(O).",
)
def test_h10_mhe__documented_log_ratio_formula():
    expected = np.mean(np.log(SIM2 / OBS2))
    assert he.h10_mhe(SIM2, OBS2) == pytest.approx(expected)


def test_h10_mahe__identical_is_zero():
    assert he.h10_mahe(OBS, OBS) == pytest.approx(0.0)


def test_h10_mahe__matches_mean_abs_log1p_difference():
    expected = np.mean(np.abs(np.log1p(SIM2) - np.log1p(OBS2)))
    assert he.h10_mahe(SIM2, OBS2) == pytest.approx(expected)


def test_h10_mahe__docstring_example():
    assert he.h10_mahe(SIM, OBS) == pytest.approx(0.09463615654469641, abs=1e-12)


def test_h10_rmshe__identical_is_zero():
    assert he.h10_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h10_rmshe__matches_rms_log1p_difference():
    expected = np.sqrt(np.mean((np.log1p(SIM2) - np.log1p(OBS2)) ** 2))
    assert he.h10_rmshe(SIM2, OBS2) == pytest.approx(expected)


def test_h10_rmshe__at_least_mahe():
    sim, obs = _rng_pair(seed=8)
    assert he.h10_rmshe(sim, obs) >= he.h10_mahe(sim, obs) - 1e-12


# ----------------------------------------------------------------------------------------------
# mean_var
# ----------------------------------------------------------------------------------------------


def test_mean_var__identical_is_zero():
    assert he.mean_var(OBS, OBS) == pytest.approx(0.0)


def test_mean_var__matches_variance_of_log1p_difference():
    expected = np.var(np.log1p(OBS2) - np.log1p(SIM2))
    assert he.mean_var(SIM2, OBS2) == pytest.approx(expected)


def test_mean_var__symmetric_in_arguments():
    # Implementation takes the variance of the difference, which is symmetric in its arguments.
    assert he.mean_var(OBS2, SIM2) == pytest.approx(he.mean_var(SIM2, OBS2))


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Docstring formula is var(ln O) - var(ln S); implementation returns var(ln O - ln S)."
    ),
)
def test_mean_var__documented_difference_of_variances():
    expected = np.var(np.log1p(OBS2)) - np.var(np.log1p(SIM2))
    assert he.mean_var(SIM2, OBS2) == pytest.approx(expected)


def test_mean_var__docstring_example():
    assert he.mean_var(SIM, OBS) == pytest.approx(0.010640582571534449)


# ----------------------------------------------------------------------------------------------
# rmse
# ----------------------------------------------------------------------------------------------


def test_rmse__perfect_is_zero():
    assert he.rmse(OBS, OBS) == pytest.approx(0.0)


def test_rmse__known_value():
    sim = np.array([1.0, 2.0, 3.0])
    obs = np.array([1.0, 2.0, 5.0])
    # errors [0, 0, -2] -> sqrt(4/3)
    assert he.rmse(sim, obs) == pytest.approx(np.sqrt(4.0 / 3.0))


def test_rmse__symmetric_in_arguments():
    assert he.rmse(SIM, OBS) == pytest.approx(he.rmse(OBS, SIM))


def test_rmse__docstring_example():
    assert he.rmse(SIM, OBS) == pytest.approx(0.668331255192114)


def test_rmse__nan_pair_removed_with_warning():
    sim = np.array([1.0, np.nan, 3.0])
    obs = np.array([1.0, 2.0, 5.0])
    with pytest.warns(UserWarning):
        result = he.rmse(sim, obs)
    assert result == pytest.approx(np.sqrt(4.0 / 2.0))


def test_rmse__replace_nan_value_used_in_computation():
    sim = np.array([1.0, np.nan, 3.0])
    obs = np.array([1.0, 2.0, 5.0])
    with pytest.warns(UserWarning):
        result = he.rmse(sim, obs, replace_nan=2.0)
    assert result == pytest.approx(np.sqrt(4.0 / 3.0))


def test_rmse__inf_pair_removed_by_default():
    sim = np.array([2.0, np.inf, 3.0])
    obs = np.array([1.0, 2.0, 2.0])
    with pytest.warns(UserWarning):
        result = he.rmse(sim, obs)
    assert result == pytest.approx(np.sqrt((1.0 + 1.0) / 2.0))


@pytest.mark.xfail(
    strict=True,
    reason=(
        "replace_inf is ignored: treat_values checks replace_nan (not replace_inf) before "
        "replacing Inf values, so an Inf pair is dropped instead of replaced."
    ),
)
def test_rmse__replace_inf_value_used_in_computation():
    sim = np.array([2.0, np.inf, 3.0])
    obs = np.array([1.0, 2.0, 2.0])
    with pytest.warns(UserWarning):
        result = he.rmse(sim, obs, replace_inf=2.0)
    # Inf replaced by 2.0 -> errors [1, 0, 1]
    assert result == pytest.approx(np.sqrt(2.0 / 3.0))


def test_rmse__remove_neg_drops_pair():
    sim = np.array([2.0, -1.0, 3.0])
    obs = np.array([1.0, 2.0, 2.0])
    with pytest.warns(UserWarning):
        result = he.rmse(sim, obs, remove_neg=True)
    assert result == pytest.approx(np.sqrt(2.0 / 2.0))


# ----------------------------------------------------------------------------------------------
# nse
# ----------------------------------------------------------------------------------------------


def test_nse__perfect_is_one():
    assert he.nse(OBS, OBS) == pytest.approx(1.0)


def test_nse__predicting_observed_mean_is_zero():
    sim = np.full(OBS.size, OBS.mean())
    assert he.nse(sim, OBS) == pytest.approx(0.0, abs=1e-12)


def test_nse__known_value():
    # sum (S-O)^2 = 1, sum (O-mean O)^2 = 2 -> 1 - 0.5
    sim = np.array([1.0, 4.0])
    obs = np.array([1.0, 3.0])
    assert he.nse(sim, obs) == pytest.approx(0.5)


def test_nse__negative_when_worse_than_mean():
    assert he.nse(OBS + 10.0, OBS) < 0


def test_nse__docstring_example():
    assert he.nse(SIM, OBS) == pytest.approx(0.922093023255814)


# ----------------------------------------------------------------------------------------------
# pearson_r
# ----------------------------------------------------------------------------------------------


def test_pearson_r__perfect_positive_is_one():
    assert he.pearson_r(2.0 * OBS + 3.0, OBS) == pytest.approx(1.0)


def test_pearson_r__perfect_negative_is_minus_one():
    assert he.pearson_r(-OBS, OBS) == pytest.approx(-1.0)


def test_pearson_r__orthogonal_is_zero():
    sim = np.array([1.0, -1.0, 1.0, -1.0])
    obs = np.array([1.0, 1.0, -1.0, -1.0])
    assert he.pearson_r(sim, obs) == pytest.approx(0.0, abs=1e-12)


def test_pearson_r__invariant_to_positive_affine_transform_of_sim():
    sim, obs = _rng_pair(seed=9)
    assert he.pearson_r(4.0 * sim - 2.0, obs) == pytest.approx(he.pearson_r(sim, obs))


def test_pearson_r__matches_numpy_corrcoef():
    sim, obs = _rng_pair(seed=10)
    assert he.pearson_r(sim, obs) == pytest.approx(np.corrcoef(sim, obs)[0, 1])


def test_pearson_r__docstring_example():
    assert he.pearson_r(SIM, OBS) == pytest.approx(0.9610793632835262)


# ----------------------------------------------------------------------------------------------
# h1_mhe
# ----------------------------------------------------------------------------------------------


def test_h1_mhe__identical_is_zero():
    assert he.h1_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h1_mhe__known_value():
    # (S-O)/O = [1, 0.5] -> mean 0.75
    assert he.h1_mhe(SIM2, OBS2) == pytest.approx(0.75)


def test_h1_mhe__sign_follows_bias():
    assert he.h1_mhe(OBS / 2.0, OBS) < 0


def test_h1_mhe__zero_observation_removed_with_remove_zero():
    sim = np.array([2.0, 3.0, 5.0])
    obs = np.array([1.0, 0.0, 2.0])
    with pytest.warns(UserWarning):
        result = he.h1_mhe(sim, obs, remove_zero=True)
    # Remaining pairs (2,1) and (5,2): H = [1, 1.5] -> mean 1.25
    assert result == pytest.approx(1.25)


def test_h1_mhe__docstring_example():
    assert he.h1_mhe(SIM, OBS) == pytest.approx(0.002106551840594386)
