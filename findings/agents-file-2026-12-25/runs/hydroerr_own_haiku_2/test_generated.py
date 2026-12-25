"""Generated unit tests for selected HydroErr goodness-of-fit metrics.

Tests marked ``xfail(strict=True)`` encode a documented formula that the current
implementation does not follow. They are expected to fail today and will start
failing (XPASS -> error) once the implementation is fixed, at which point the
marker should be removed.
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

# Fixed example used across tests: n = 4, all values positive.
SIM = np.array([2.0, 4.0, 6.0, 8.0])
OBS = np.array([1.0, 2.0, 3.0, 5.0])

# Documented formulas that the implementation does not match.
DOC_MISMATCH_LOG = "Implementation uses log1p(S)-log1p(O); docstring says ln(S/O)."


def _ln_ratio() -> np.ndarray:
    return np.log(SIM / OBS)


# ---------------------------------------------------------------------------
# acc
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="acc divides by n * std(ddof=1) * std(ddof=1), giving (n-1)/n for perfect correlation",
)
def test_acc__identical_arrays_give_one() -> None:
    assert he.acc(OBS, OBS) == pytest.approx(1.0)


def test_acc__offset_invariant() -> None:
    assert he.acc(SIM + 10.0, OBS - 3.0) == pytest.approx(he.acc(SIM, OBS))


def test_acc__negated_anomalies_give_negative_value() -> None:
    assert he.acc(-OBS, OBS) < 0.0
    assert he.acc(-OBS, OBS) == pytest.approx(-he.acc(OBS, OBS))


def test_acc__nan_row_is_dropped() -> None:
    sim = SIM.copy()
    sim[1] = np.nan
    with pytest.warns(UserWarning):
        got = he.acc(sim, OBS)
    expected = he.acc(np.delete(SIM, 1), np.delete(OBS, 1))
    assert got == pytest.approx(expected)


def test_acc__zero_observation_row_removed_with_remove_zero() -> None:
    obs = OBS.copy()
    obs[0] = 0.0
    got = he.acc(SIM, obs, remove_zero=True)
    expected = he.acc(SIM[1:], obs[1:])
    assert got == pytest.approx(expected)


# ---------------------------------------------------------------------------
# h1_mhe  (H1 = (S - O) / O)
# ---------------------------------------------------------------------------


def test_h1_mhe__identical_arrays_give_zero() -> None:
    assert he.h1_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h1_mhe__known_value() -> None:
    # Per-element H1: 1, 1, 1, 0.6 -> mean 0.9
    assert he.h1_mhe(SIM, OBS) == pytest.approx(0.9)


def test_h1_mhe__double_forecast_gives_one() -> None:
    assert he.h1_mhe(2.0 * OBS, OBS) == pytest.approx(1.0)


def test_h1_mhe__nan_row_is_dropped() -> None:
    sim = SIM.copy()
    sim[2] = np.nan
    with pytest.warns(UserWarning):
        got = he.h1_mhe(sim, OBS)
    assert got == pytest.approx(he.h1_mhe(np.delete(SIM, 2), np.delete(OBS, 2)))


def test_h1_mhe__negative_simulated_row_removed_with_remove_neg() -> None:
    sim = SIM.copy()
    sim[0] = -2.0
    got = he.h1_mhe(sim, OBS, remove_neg=True)
    assert got == pytest.approx(he.h1_mhe(SIM[1:], OBS[1:]))


# ---------------------------------------------------------------------------
# h7_mhe / h7_mahe / h7_rmshe  (H7 = (S/O - 1) / min(S/O), as implemented)
# ---------------------------------------------------------------------------


def test_h7_mhe__identical_arrays_give_zero() -> None:
    assert he.h7_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h7_mhe__known_value() -> None:
    # Ratios S/O = 2, 2, 2, 1.6; min = 1.6; H7 = [0.625, 0.625, 0.625, 0.375] -> mean 0.5625
    assert he.h7_mhe(SIM, OBS) == pytest.approx(0.5625)


def test_h7_mhe__constant_ratio_gives_expected_value() -> None:
    # Constant ratio r = 2: H7 = (2 - 1) / 2 = 0.5 everywhere
    assert he.h7_mhe(2.0 * OBS, OBS) == pytest.approx(0.5)


def test_h7_mhe__zero_observation_row_removed_with_remove_zero() -> None:
    obs = OBS.copy()
    obs[3] = 0.0
    got = he.h7_mhe(SIM, obs, remove_zero=True)
    assert got == pytest.approx(he.h7_mhe(SIM[:3], obs[:3]))


def test_h7_mahe__known_value() -> None:
    assert he.h7_mahe(SIM, OBS) == pytest.approx(0.5625)


def test_h7_mahe__at_least_absolute_mean_error() -> None:
    sim = np.array([1.0, 3.0, 5.0, 2.0])
    obs = np.array([2.0, 2.5, 4.0, 6.0])
    assert he.h7_mahe(sim, obs) >= abs(he.h7_mhe(sim, obs)) - 1e-12


def test_h7_mahe__nan_row_is_dropped() -> None:
    sim = SIM.copy()
    sim[0] = np.nan
    with pytest.warns(UserWarning):
        got = he.h7_mahe(sim, OBS)
    assert got == pytest.approx(he.h7_mahe(SIM[1:], OBS[1:]))


def test_h7_rmshe__known_value() -> None:
    # sqrt(mean([0.625^2 x3, 0.375^2])) = sqrt(0.328125)
    assert he.h7_rmshe(SIM, OBS) == pytest.approx(np.sqrt(0.328125))


def test_h7_rmshe__at_least_mean_absolute_error() -> None:
    assert he.h7_rmshe(SIM, OBS) >= he.h7_mahe(SIM, OBS)


def test_h7_rmshe__identical_arrays_give_zero() -> None:
    assert he.h7_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h7_rmshe__nan_row_is_dropped() -> None:
    obs = OBS.copy()
    obs[1] = np.nan
    with pytest.warns(UserWarning):
        got = he.h7_rmshe(SIM, obs)
    assert got == pytest.approx(he.h7_rmshe(np.delete(SIM, 1), np.delete(obs, 1)))


# ---------------------------------------------------------------------------
# h8_mhe / h8_mahe / h8_rmshe  (H8 = (S/O - 1) / max(S/O), as implemented)
# ---------------------------------------------------------------------------


def test_h8_mhe__identical_arrays_give_zero() -> None:
    assert he.h8_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h8_mhe__known_value() -> None:
    # Ratios 2, 2, 2, 1.6; max = 2; H8 = [0.5, 0.5, 0.5, 0.3] -> mean 0.45
    assert he.h8_mhe(SIM, OBS) == pytest.approx(0.45)


def test_h8_mhe__constant_ratio_gives_expected_value() -> None:
    assert he.h8_mhe(2.0 * OBS, OBS) == pytest.approx(0.5)


def test_h8_mhe__negative_observed_row_removed_with_remove_neg() -> None:
    obs = OBS.copy()
    obs[2] = -3.0
    got = he.h8_mhe(SIM, obs, remove_neg=True)
    assert got == pytest.approx(he.h8_mhe(np.delete(SIM, 2), np.delete(obs, 2)))


def test_h8_mahe__known_value() -> None:
    assert he.h8_mahe(SIM, OBS) == pytest.approx(0.45)


def test_h8_mahe__at_least_absolute_mean_error() -> None:
    sim = np.array([1.0, 3.0, 5.0, 2.0])
    obs = np.array([2.0, 2.5, 4.0, 6.0])
    assert he.h8_mahe(sim, obs) >= abs(he.h8_mhe(sim, obs)) - 1e-12


def test_h8_mahe__nan_row_is_dropped() -> None:
    sim = SIM.copy()
    sim[3] = np.nan
    with pytest.warns(UserWarning):
        got = he.h8_mahe(sim, OBS)
    assert got == pytest.approx(he.h8_mahe(SIM[:3], OBS[:3]))


def test_h8_rmshe__known_value() -> None:
    # sqrt(mean([0.25, 0.25, 0.25, 0.09])) = sqrt(0.21)
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(np.sqrt(0.21))


def test_h8_rmshe__at_least_mean_absolute_error() -> None:
    assert he.h8_rmshe(SIM, OBS) >= he.h8_mahe(SIM, OBS)


def test_h8_rmshe__identical_arrays_give_zero() -> None:
    assert he.h8_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h8_rmshe__nan_row_is_dropped() -> None:
    obs = OBS.copy()
    obs[0] = np.nan
    with pytest.warns(UserWarning):
        got = he.h8_rmshe(SIM, obs)
    assert got == pytest.approx(he.h8_rmshe(SIM[1:], obs[1:]))


# ---------------------------------------------------------------------------
# h10_mhe / h10_mahe / h10_rmshe  (log-ratio family)
# ---------------------------------------------------------------------------


def test_h10_mhe__identical_arrays_give_zero() -> None:
    assert he.h10_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h10_mhe__sign_follows_bias() -> None:
    assert he.h10_mhe(SIM, OBS) > 0.0
    assert he.h10_mhe(OBS, SIM) < 0.0


def test_h10_mhe__antisymmetric_under_swap() -> None:
    assert he.h10_mhe(SIM, OBS) == pytest.approx(-he.h10_mhe(OBS, SIM))


def test_h10_mhe__nan_row_is_dropped() -> None:
    sim = SIM.copy()
    sim[1] = np.nan
    with pytest.warns(UserWarning):
        got = he.h10_mhe(sim, OBS)
    assert got == pytest.approx(he.h10_mhe(np.delete(SIM, 1), np.delete(OBS, 1)))


@pytest.mark.xfail(strict=True, reason=DOC_MISMATCH_LOG)
def test_h10_mhe__matches_documented_mean_log_ratio() -> None:
    assert he.h10_mhe(SIM, OBS) == pytest.approx(np.mean(_ln_ratio()))


def test_h10_mahe__identical_arrays_give_zero() -> None:
    assert he.h10_mahe(OBS, OBS) == pytest.approx(0.0)


def test_h10_mahe__at_least_absolute_mean_error() -> None:
    assert he.h10_mahe(SIM, OBS) >= abs(he.h10_mhe(SIM, OBS)) - 1e-12


def test_h10_mahe__nan_row_is_dropped() -> None:
    obs = OBS.copy()
    obs[2] = np.nan
    with pytest.warns(UserWarning):
        got = he.h10_mahe(SIM, obs)
    assert got == pytest.approx(he.h10_mahe(np.delete(SIM, 2), np.delete(obs, 2)))


@pytest.mark.xfail(strict=True, reason=DOC_MISMATCH_LOG)
def test_h10_mahe__matches_documented_mean_abs_log_ratio() -> None:
    assert he.h10_mahe(SIM, OBS) == pytest.approx(np.mean(np.abs(_ln_ratio())))


def test_h10_rmshe__at_least_mean_absolute_error() -> None:
    assert he.h10_rmshe(SIM, OBS) >= he.h10_mahe(SIM, OBS) - 1e-12


def test_h10_rmshe__identical_arrays_give_zero() -> None:
    assert he.h10_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h10_rmshe__nan_row_is_dropped() -> None:
    sim = SIM.copy()
    sim[3] = np.nan
    with pytest.warns(UserWarning):
        got = he.h10_rmshe(sim, OBS)
    assert got == pytest.approx(he.h10_rmshe(SIM[:3], OBS[:3]))


@pytest.mark.xfail(strict=True, reason=DOC_MISMATCH_LOG)
def test_h10_rmshe__matches_documented_root_mean_square_log_ratio() -> None:
    assert he.h10_rmshe(SIM, OBS) == pytest.approx(np.sqrt(np.mean(_ln_ratio() ** 2)))


# ---------------------------------------------------------------------------
# male (mean absolute log error)
# ---------------------------------------------------------------------------


def test_male__identical_arrays_give_zero() -> None:
    assert he.male(OBS, OBS) == pytest.approx(0.0)


def test_male__symmetric_under_swap() -> None:
    assert he.male(SIM, OBS) == pytest.approx(he.male(OBS, SIM))


def test_male__nonnegative() -> None:
    assert he.male(SIM, OBS) >= 0.0


def test_male__nan_row_is_dropped() -> None:
    sim = SIM.copy()
    sim[0] = np.nan
    with pytest.warns(UserWarning):
        got = he.male(sim, OBS)
    assert got == pytest.approx(he.male(SIM[1:], OBS[1:]))


@pytest.mark.xfail(strict=True, reason=DOC_MISMATCH_LOG)
def test_male__matches_documented_mean_abs_log_ratio() -> None:
    assert he.male(SIM, OBS) == pytest.approx(np.mean(np.abs(_ln_ratio())))


# ---------------------------------------------------------------------------
# mle (mean log error)
# ---------------------------------------------------------------------------


def test_mle__identical_arrays_give_zero() -> None:
    assert he.mle(OBS, OBS) == pytest.approx(0.0)


def test_mle__sign_follows_bias() -> None:
    assert he.mle(SIM, OBS) > 0.0
    assert he.mle(OBS, SIM) < 0.0


def test_mle__antisymmetric_under_swap() -> None:
    assert he.mle(SIM, OBS) == pytest.approx(-he.mle(OBS, SIM))


def test_mle__nan_row_is_dropped() -> None:
    obs = OBS.copy()
    obs[1] = np.nan
    with pytest.warns(UserWarning):
        got = he.mle(SIM, obs)
    assert got == pytest.approx(he.mle(np.delete(SIM, 1), np.delete(obs, 1)))


@pytest.mark.xfail(strict=True, reason=DOC_MISMATCH_LOG)
def test_mle__matches_documented_mean_log_ratio() -> None:
    assert he.mle(SIM, OBS) == pytest.approx(np.mean(_ln_ratio()))


# ---------------------------------------------------------------------------
# msle (mean squared log error)
# ---------------------------------------------------------------------------


def test_msle__identical_arrays_give_zero() -> None:
    assert he.msle(OBS, OBS) == pytest.approx(0.0)


def test_msle__symmetric_under_swap() -> None:
    assert he.msle(SIM, OBS) == pytest.approx(he.msle(OBS, SIM))


def test_msle__nonnegative() -> None:
    assert he.msle(SIM, OBS) >= 0.0


def test_msle__nan_row_is_dropped() -> None:
    sim = SIM.copy()
    sim[2] = np.nan
    with pytest.warns(UserWarning):
        got = he.msle(sim, OBS)
    assert got == pytest.approx(he.msle(np.delete(SIM, 2), np.delete(OBS, 2)))


@pytest.mark.xfail(strict=True, reason=DOC_MISMATCH_LOG)
def test_msle__matches_documented_mean_squared_log_ratio() -> None:
    assert he.msle(SIM, OBS) == pytest.approx(np.mean(_ln_ratio() ** 2))


# ---------------------------------------------------------------------------
# mapd (mean absolute percentage deviation)
# ---------------------------------------------------------------------------


def test_mapd__identical_arrays_give_zero() -> None:
    assert he.mapd(OBS, OBS) == pytest.approx(0.0)


def test_mapd__nonnegative() -> None:
    assert he.mapd(SIM, OBS) >= 0.0


def test_mapd__nan_row_is_dropped() -> None:
    sim = SIM.copy()
    sim[1] = np.nan
    with pytest.warns(UserWarning):
        got = he.mapd(sim, OBS)
    assert got == pytest.approx(he.mapd(np.delete(SIM, 1), np.delete(OBS, 1)))


@pytest.mark.xfail(
    strict=True,
    reason="Docstring gives MAPD as a percentage (100% * sum|S-O| / sum|O|); code returns a fraction",
)
def test_mapd__reports_percent_per_docstring() -> None:
    assert he.mapd(SIM, OBS) == pytest.approx(100.0 * 9.0 / 11.0)


# ---------------------------------------------------------------------------
# mape (mean absolute percentage error)
# ---------------------------------------------------------------------------


def test_mape__known_value() -> None:
    # |S-O|/O = 1, 1, 1, 0.6 -> mean 0.9 -> 90 %
    assert he.mape(SIM, OBS) == pytest.approx(90.0)


def test_mape__identical_arrays_give_zero() -> None:
    assert he.mape(OBS, OBS) == pytest.approx(0.0)


def test_mape__double_forecast_gives_hundred_percent() -> None:
    assert he.mape(2.0 * OBS, OBS) == pytest.approx(100.0)


def test_mape__nan_row_is_dropped() -> None:
    sim = SIM.copy()
    sim[0] = np.nan
    with pytest.warns(UserWarning):
        got = he.mape(sim, OBS)
    assert got == pytest.approx(he.mape(SIM[1:], OBS[1:]))


def test_mape__zero_observation_removed_with_remove_zero() -> None:
    obs = OBS.copy()
    obs[2] = 0.0
    got = he.mape(SIM, obs, remove_zero=True)
    assert np.isfinite(got)
    assert got == pytest.approx(he.mape(np.delete(SIM, 2), np.delete(obs, 2)))


# ---------------------------------------------------------------------------
# mean_var
# ---------------------------------------------------------------------------


def test_mean_var__identical_arrays_give_zero() -> None:
    assert he.mean_var(OBS, OBS) == pytest.approx(0.0)


def test_mean_var__nonnegative_for_implemented_formula() -> None:
    assert he.mean_var(SIM, OBS) >= 0.0


def test_mean_var__swap_invariant() -> None:
    assert he.mean_var(SIM, OBS) == pytest.approx(he.mean_var(OBS, SIM))


def test_mean_var__nan_row_is_dropped() -> None:
    sim = SIM.copy()
    sim[3] = np.nan
    with pytest.warns(UserWarning):
        got = he.mean_var(sim, OBS)
    assert got == pytest.approx(he.mean_var(SIM[:3], OBS[:3]))


@pytest.mark.xfail(
    strict=True,
    reason="Docstring: var(ln O) - var(ln S); code computes var(log1p(O) - log1p(S))",
)
def test_mean_var__matches_documented_variance_difference() -> None:
    expected = np.var(np.log(OBS)) - np.var(np.log(SIM))
    assert he.mean_var(SIM, OBS) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# nse (Nash-Sutcliffe efficiency)
# ---------------------------------------------------------------------------


def test_nse__known_value() -> None:
    # sum (S-O)^2 = 23, sum (O - mean O)^2 = 8.75 -> 1 - 23/8.75 = -57/35
    assert he.nse(SIM, OBS) == pytest.approx(-57.0 / 35.0)


def test_nse__perfect_simulation_gives_one() -> None:
    assert he.nse(OBS, OBS) == pytest.approx(1.0)


def test_nse__mean_benchmark_gives_zero() -> None:
    assert he.nse(np.full(OBS.size, OBS.mean()), OBS) == pytest.approx(0.0)


def test_nse__nan_row_is_dropped() -> None:
    obs = OBS.copy()
    obs[2] = np.nan
    with pytest.warns(UserWarning):
        got = he.nse(SIM, obs)
    assert got == pytest.approx(he.nse(np.delete(SIM, 2), np.delete(obs, 2)))


def test_nse__negative_simulated_row_removed_with_remove_neg() -> None:
    sim = SIM.copy()
    sim[0] = -1.0
    got = he.nse(sim, OBS, remove_neg=True)
    assert got == pytest.approx(he.nse(SIM[1:], OBS[1:]))


# ---------------------------------------------------------------------------
# pearson_r
# ---------------------------------------------------------------------------


def test_pearson_r__matches_numpy_corrcoef() -> None:
    assert he.pearson_r(SIM, OBS) == pytest.approx(np.corrcoef(SIM, OBS)[0, 1])


def test_pearson_r__identical_arrays_give_one() -> None:
    assert he.pearson_r(OBS, OBS) == pytest.approx(1.0)


def test_pearson_r__negated_array_gives_minus_one() -> None:
    assert he.pearson_r(-OBS, OBS) == pytest.approx(-1.0)


def test_pearson_r__affine_invariant() -> None:
    assert he.pearson_r(2.0 * OBS + 5.0, OBS) == pytest.approx(1.0)


def test_pearson_r__nan_row_is_dropped() -> None:
    sim = SIM.copy()
    sim[1] = np.nan
    with pytest.warns(UserWarning):
        got = he.pearson_r(sim, OBS)
    assert got == pytest.approx(he.pearson_r(np.delete(SIM, 1), np.delete(OBS, 1)))


# ---------------------------------------------------------------------------
# rmse
# ---------------------------------------------------------------------------


def test_rmse__known_value() -> None:
    # sqrt(mean([1, 4, 9, 9])) = sqrt(5.75)
    assert he.rmse(SIM, OBS) == pytest.approx(np.sqrt(5.75))


def test_rmse__identical_arrays_give_zero() -> None:
    assert he.rmse(OBS, OBS) == pytest.approx(0.0)


def test_rmse__symmetric_under_swap() -> None:
    assert he.rmse(SIM, OBS) == pytest.approx(he.rmse(OBS, SIM))


def test_rmse__nan_row_is_dropped() -> None:
    sim = SIM.copy()
    sim[1] = np.nan
    with pytest.warns(UserWarning):
        got = he.rmse(sim, OBS)
    assert got == pytest.approx(he.rmse(np.delete(SIM, 1), np.delete(OBS, 1)))


def test_rmse__replace_nan_substitutes_value() -> None:
    sim = SIM.copy()
    sim[1] = np.nan
    with pytest.warns(UserWarning):
        got = he.rmse(sim, OBS, replace_nan=OBS[1])
    # Errors become [1, 0, 9, 9] -> sqrt(mean) = sqrt(4.75)
    assert got == pytest.approx(np.sqrt(4.75))


def test_rmse__mismatched_lengths_raise_value_error() -> None:
    with pytest.raises(ValueError):
        he.rmse(SIM[:3], OBS)


def test_rmse__two_dimensional_input_raises_value_error() -> None:
    with pytest.raises(ValueError):
        he.rmse(np.ones((2, 2)), np.ones((2, 2)))


@pytest.mark.xfail(
    strict=True,
    reason="treat_values checks replace_nan (not replace_inf) in its Inf branch, so replace_inf is ignored",
)
def test_rmse__replace_inf_substitutes_value() -> None:
    sim = np.array([1.0, np.inf, 3.0])
    obs = np.array([1.0, 2.0, 3.0])
    with pytest.warns(UserWarning):
        got = he.rmse(sim, obs, replace_inf=0.0)
    # Inf replaced by 0 -> errors [0, -2, 0] -> sqrt(4/3)
    assert got == pytest.approx(np.sqrt(4.0 / 3.0))
