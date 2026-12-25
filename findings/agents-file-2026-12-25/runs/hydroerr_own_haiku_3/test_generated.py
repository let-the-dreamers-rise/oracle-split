"""Generated unit tests for selected goodness-of-fit functions in HydroErr/HydroErr.py."""

import numpy as np
import pytest

import HydroErr.HydroErr as he

# Small hand-checkable series used across the tests (n = 4).
SIM = np.array([2.0, 4.0, 6.0, 8.0])
OBS = np.array([1.0, 4.0, 5.0, 10.0])
# Differences sim - obs are [1, 0, 1, -2].


def _nan_case() -> tuple[np.ndarray, np.ndarray]:
    """Return copies of SIM and OBS with a NaN in sim (row 1) and in obs (row 3)."""
    sim = SIM.copy()
    obs = OBS.copy()
    sim[1] = np.nan
    obs[3] = np.nan
    return sim, obs


def _assert_nan_rows_removed(fn) -> None:
    """NaN rows are dropped with a warning; result equals the result on the kept rows."""
    sim, obs = _nan_case()
    keep = [0, 2]
    with pytest.warns(UserWarning, match="NaN"):
        value = fn(sim, obs)
    assert value == pytest.approx(fn(SIM[keep], OBS[keep]))


def _assert_replace_nan_used(fn) -> None:
    """With replace_nan set, NaNs are replaced by that value before computing."""
    sim = SIM.copy()
    obs = OBS.copy()
    sim[1] = np.nan
    obs[1] = np.nan
    # Replacement value 4.0 equals the original value in both arrays at index 1.
    with pytest.warns(UserWarning, match="replaced"):
        value = fn(sim, obs, replace_nan=4.0)
    assert value == pytest.approx(fn(SIM, OBS))


def _assert_length_mismatch_raises(fn) -> None:
    with pytest.raises(ValueError, match="not the same size"):
        fn(SIM, OBS[:3])


def _log_diff(sim: np.ndarray, obs: np.ndarray) -> np.ndarray:
    return np.log1p(sim) - np.log1p(obs)


# --------------------------------------------------------------------------- mle
def test_mle__matches_mean_log1p_difference() -> None:
    assert he.mle(SIM, OBS) == pytest.approx(np.mean(_log_diff(SIM, OBS)))


def test_mle__perfect_match_is_zero() -> None:
    assert he.mle(SIM, SIM) == pytest.approx(0.0, abs=1e-12)


def test_mle__sign_reflects_bias() -> None:
    assert he.mle(SIM, SIM * 2) < 0  # simulated below observed
    assert he.mle(SIM * 2, SIM) > 0  # simulated above observed


def test_mle__remove_neg_drops_negative_rows() -> None:
    obs = OBS.copy()
    obs[0] = -2.0
    with pytest.warns(UserWarning, match="negative"):
        value = he.mle(SIM, obs, remove_neg=True)
    assert value == pytest.approx(he.mle(SIM[1:], OBS[1:]))


def test_mle__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.mle)


def test_mle__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.mle)


def test_mle__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.mle)


# --------------------------------------------------------------------------- male
def test_male__matches_mean_abs_log1p_difference() -> None:
    assert he.male(SIM, OBS) == pytest.approx(np.mean(np.abs(_log_diff(SIM, OBS))))


def test_male__perfect_match_is_zero() -> None:
    assert he.male(SIM, SIM) == pytest.approx(0.0, abs=1e-12)


def test_male__is_symmetric_in_sign_of_bias() -> None:
    assert he.male(SIM, SIM * 2) == pytest.approx(he.male(SIM * 2, SIM))


def test_male__at_least_absolute_mle() -> None:
    assert he.male(SIM, OBS) >= abs(he.mle(SIM, OBS))


def test_male__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.male)


def test_male__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.male)


def test_male__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.male)


# --------------------------------------------------------------------------- msle
def test_msle__matches_mean_squared_log1p_difference() -> None:
    assert he.msle(SIM, OBS) == pytest.approx(np.mean(_log_diff(SIM, OBS) ** 2))


def test_msle__perfect_match_is_zero() -> None:
    assert he.msle(SIM, SIM) == pytest.approx(0.0, abs=1e-12)


def test_msle__remove_zero_drops_zero_rows() -> None:
    obs = OBS.copy()
    obs[2] = 0.0
    with pytest.warns(UserWarning, match="zero"):
        value = he.msle(SIM, obs, remove_zero=True)
    assert value == pytest.approx(he.msle(SIM[[0, 1, 3]], OBS[[0, 1, 3]]))


def test_msle__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.msle)


def test_msle__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.msle)


def test_msle__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.msle)


# --------------------------------------------------------------------------- rmse
def test_rmse__hand_computed_value() -> None:
    # squared errors [1, 0, 1, 4]; mean 1.5; sqrt(1.5)
    assert he.rmse(SIM, OBS) == pytest.approx(np.sqrt(1.5))


def test_rmse__perfect_match_is_zero() -> None:
    assert he.rmse(SIM, SIM) == pytest.approx(0.0)


def test_rmse__is_scale_equivariant() -> None:
    assert he.rmse(SIM * 3, OBS * 3) == pytest.approx(3 * he.rmse(SIM, OBS))


def test_rmse__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.rmse)


def test_rmse__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.rmse)


def test_rmse__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.rmse)


@pytest.mark.xfail(
    strict=True,
    reason="treat_values checks replace_nan, not replace_inf, so Inf values are removed "
    "instead of replaced",
)
def test_rmse__replace_inf_substitutes_inf_values() -> None:
    sim = SIM.copy()
    sim[1] = np.inf
    with pytest.warns(UserWarning):
        value = he.rmse(sim, OBS, replace_inf=4.0)
    assert value == pytest.approx(he.rmse(SIM, OBS))


@pytest.mark.xfail(
    strict=True,
    reason="with replace_nan set and replace_inf unset, Inf values are silently turned into NaN",
)
def test_rmse__inf_rows_removed_when_only_replace_nan_set() -> None:
    sim = SIM.copy()
    sim[1] = np.inf
    with pytest.warns(UserWarning):
        value = he.rmse(sim, OBS, replace_nan=0.0)
    assert np.isfinite(value)
    assert value == pytest.approx(he.rmse(SIM[[0, 2, 3]], OBS[[0, 2, 3]]))


# --------------------------------------------------------------------------- pearson_r
def test_pearson_r__matches_numpy_corrcoef() -> None:
    assert he.pearson_r(SIM, OBS) == pytest.approx(np.corrcoef(SIM, OBS)[0, 1])


def test_pearson_r__perfect_match_is_one() -> None:
    assert he.pearson_r(SIM, SIM) == pytest.approx(1.0)


def test_pearson_r__negated_series_is_minus_one() -> None:
    assert he.pearson_r(SIM, -SIM) == pytest.approx(-1.0)


def test_pearson_r__invariant_to_affine_rescaling() -> None:
    assert he.pearson_r(3 * SIM + 5, OBS) == pytest.approx(he.pearson_r(SIM, OBS))


def test_pearson_r__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.pearson_r)


def test_pearson_r__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.pearson_r)


def test_pearson_r__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.pearson_r)


# --------------------------------------------------------------------------- acc
def test_acc__matches_documented_formula_with_ddof1_std() -> None:
    # The implementation normalises with the sample (ddof=1) standard deviations.
    a = SIM - SIM.mean()
    b = OBS - OBS.mean()
    expected = np.sum(a * b) / (SIM.size * np.std(OBS, ddof=1) * np.std(SIM, ddof=1))
    assert he.acc(SIM, OBS) == pytest.approx(expected)


def test_acc__negated_series_is_negative() -> None:
    assert he.acc(SIM, -OBS) < 0


def test_acc__shift_invariant() -> None:
    assert he.acc(SIM + 10, OBS) == pytest.approx(he.acc(SIM, OBS))


def test_acc__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.acc)


def test_acc__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.acc)


def test_acc__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.acc)


@pytest.mark.xfail(
    strict=True,
    reason="the implementation divides by n * sample std (ddof=1), so a perfect match gives "
    "(n - 1) / n = 0.75 for n = 4 instead of the documented maximum of 1",
)
def test_acc__perfect_match_is_one() -> None:
    assert he.acc(SIM, SIM) == pytest.approx(1.0)


# --------------------------------------------------------------------------- mape
def test_mape__hand_computed_value() -> None:
    # |errors| / obs = [1, 0, 0.2, 0.2]; sum 1.4; * 100 / 4 = 35
    assert he.mape(SIM, OBS) == pytest.approx(35.0)


def test_mape__perfect_match_is_zero() -> None:
    assert he.mape(SIM, SIM) == pytest.approx(0.0)


def test_mape__remove_zero_drops_zero_observations() -> None:
    obs = OBS.copy()
    obs[0] = 0.0
    with pytest.warns(UserWarning, match="zero"):
        value = he.mape(SIM, obs, remove_zero=True)
    assert value == pytest.approx(he.mape(SIM[1:], OBS[1:]))


def test_mape__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.mape)


def test_mape__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.mape)


def test_mape__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.mape)


# --------------------------------------------------------------------------- mapd
def test_mapd__hand_computed_value() -> None:
    # sum |errors| = 4; sum |obs| = 20; ratio 0.2
    assert he.mapd(SIM, OBS) == pytest.approx(0.2)


def test_mapd__perfect_match_is_zero() -> None:
    assert he.mapd(SIM, SIM) == pytest.approx(0.0)


def test_mapd__scale_invariant() -> None:
    assert he.mapd(SIM * 7, OBS * 7) == pytest.approx(he.mapd(SIM, OBS))


def test_mapd__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.mapd)


def test_mapd__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.mapd)


def test_mapd__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.mapd)


# --------------------------------------------------------------------------- nse
def test_nse__hand_computed_value() -> None:
    # SSE = 6; SS(obs about its mean 5) = 42; 1 - 6/42
    assert he.nse(SIM, OBS) == pytest.approx(1 - 6 / 42)


def test_nse__perfect_match_is_one() -> None:
    assert he.nse(SIM, SIM) == pytest.approx(1.0)


def test_nse__predicting_obs_mean_gives_zero() -> None:
    sim = np.full_like(OBS, OBS.mean())
    assert he.nse(sim, OBS) == pytest.approx(0.0)


def test_nse__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.nse)


def test_nse__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.nse)


def test_nse__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.nse)


# --------------------------------------------------------------------------- h1_mhe
def test_h1_mhe__hand_computed_value() -> None:
    # (sim - obs) / obs = [1, 0, 0.2, -0.2]; mean 0.25
    assert he.h1_mhe(SIM, OBS) == pytest.approx(0.25)


def test_h1_mhe__perfect_match_is_zero() -> None:
    assert he.h1_mhe(SIM, SIM) == pytest.approx(0.0)


def test_h1_mhe__antisymmetric_when_swapped() -> None:
    # Swapping roles changes the denominator, so only the sign pattern is checked.
    assert he.h1_mhe(SIM, OBS) > 0
    assert he.h1_mhe(OBS, SIM) < 0


def test_h1_mhe__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.h1_mhe)


def test_h1_mhe__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.h1_mhe)


def test_h1_mhe__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.h1_mhe)


# --------------------------------------------------------------------------- h7_mhe
def test_h7_mhe__hand_computed_value() -> None:
    # r = sim/obs - 1 = [1, 0, 0.2, -0.2]; min(sim/obs) = 0.8; mean(r / 0.8) = 0.3125
    assert he.h7_mhe(SIM, OBS) == pytest.approx(0.3125)


def test_h7_mhe__perfect_match_is_zero() -> None:
    assert he.h7_mhe(SIM, SIM) == pytest.approx(0.0)


def test_h7_mhe__remove_zero_drops_zero_observations() -> None:
    obs = OBS.copy()
    obs[0] = 0.0
    with pytest.warns(UserWarning, match="zero"):
        value = he.h7_mhe(SIM, obs, remove_zero=True)
    assert value == pytest.approx(he.h7_mhe(SIM[1:], OBS[1:]))


def test_h7_mhe__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.h7_mhe)


def test_h7_mhe__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.h7_mhe)


def test_h7_mhe__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.h7_mhe)


# --------------------------------------------------------------------------- h7_mahe
def test_h7_mahe__hand_computed_value() -> None:
    # |r| / 0.8 = [1.25, 0, 0.25, 0.25]; mean 0.4375
    assert he.h7_mahe(SIM, OBS) == pytest.approx(0.4375)


def test_h7_mahe__at_least_absolute_h7_mhe() -> None:
    assert he.h7_mahe(SIM, OBS) >= abs(he.h7_mhe(SIM, OBS))


def test_h7_mahe__perfect_match_is_zero() -> None:
    assert he.h7_mahe(SIM, SIM) == pytest.approx(0.0)


def test_h7_mahe__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.h7_mahe)


def test_h7_mahe__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.h7_mahe)


def test_h7_mahe__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.h7_mahe)


# --------------------------------------------------------------------------- h7_rmshe
def test_h7_rmshe__hand_computed_value() -> None:
    # h = [1.25, 0, 0.25, -0.25]; sqrt(mean(h^2)) = sqrt(0.421875)
    assert he.h7_rmshe(SIM, OBS) == pytest.approx(np.sqrt(0.421875))


def test_h7_rmshe__at_least_absolute_h7_mahe() -> None:
    assert he.h7_rmshe(SIM, OBS) >= he.h7_mahe(SIM, OBS)


def test_h7_rmshe__perfect_match_is_zero() -> None:
    assert he.h7_rmshe(SIM, SIM) == pytest.approx(0.0)


def test_h7_rmshe__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.h7_rmshe)


def test_h7_rmshe__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.h7_rmshe)


def test_h7_rmshe__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.h7_rmshe)


# --------------------------------------------------------------------------- h8_mhe
def test_h8_mhe__hand_computed_value() -> None:
    # r = sim/obs - 1 = [1, 0, 0.2, -0.2]; max(sim/obs) = 2; mean(r / 2) = 0.125
    assert he.h8_mhe(SIM, OBS) == pytest.approx(0.125)


def test_h8_mhe__perfect_match_is_zero() -> None:
    assert he.h8_mhe(SIM, SIM) == pytest.approx(0.0)


def test_h8_mhe__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.h8_mhe)


def test_h8_mhe__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.h8_mhe)


def test_h8_mhe__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.h8_mhe)


# --------------------------------------------------------------------------- h8_mahe
def test_h8_mahe__hand_computed_value() -> None:
    # |r| / 2 = [0.5, 0, 0.1, 0.1]; mean 0.175
    assert he.h8_mahe(SIM, OBS) == pytest.approx(0.175)


def test_h8_mahe__at_least_absolute_h8_mhe() -> None:
    assert he.h8_mahe(SIM, OBS) >= abs(he.h8_mhe(SIM, OBS))


def test_h8_mahe__perfect_match_is_zero() -> None:
    assert he.h8_mahe(SIM, SIM) == pytest.approx(0.0)


def test_h8_mahe__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.h8_mahe)


def test_h8_mahe__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.h8_mahe)


def test_h8_mahe__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.h8_mahe)


# --------------------------------------------------------------------------- h8_rmshe
def test_h8_rmshe__hand_computed_value() -> None:
    # h = [0.5, 0, 0.1, -0.1]; sqrt(mean(h^2)) = sqrt(0.0675)
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(np.sqrt(0.0675))


def test_h8_rmshe__at_least_absolute_h8_mahe() -> None:
    assert he.h8_rmshe(SIM, OBS) >= he.h8_mahe(SIM, OBS)


def test_h8_rmshe__perfect_match_is_zero() -> None:
    assert he.h8_rmshe(SIM, SIM) == pytest.approx(0.0)


def test_h8_rmshe__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.h8_rmshe)


def test_h8_rmshe__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.h8_rmshe)


def test_h8_rmshe__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.h8_rmshe)


# --------------------------------------------------------------------------- h10_mhe
def test_h10_mhe__matches_mean_log1p_difference() -> None:
    assert he.h10_mhe(SIM, OBS) == pytest.approx(np.mean(_log_diff(SIM, OBS)))


def test_h10_mhe__antisymmetric_when_swapped() -> None:
    assert he.h10_mhe(SIM, OBS) == pytest.approx(-he.h10_mhe(OBS, SIM))


def test_h10_mhe__perfect_match_is_zero() -> None:
    assert he.h10_mhe(SIM, SIM) == pytest.approx(0.0, abs=1e-12)


def test_h10_mhe__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.h10_mhe)


def test_h10_mhe__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.h10_mhe)


def test_h10_mhe__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.h10_mhe)


# --------------------------------------------------------------------------- h10_mahe
def test_h10_mahe__matches_mean_abs_log1p_difference() -> None:
    assert he.h10_mahe(SIM, OBS) == pytest.approx(np.mean(np.abs(_log_diff(SIM, OBS))))


def test_h10_mahe__at_least_absolute_h10_mhe() -> None:
    assert he.h10_mahe(SIM, OBS) >= abs(he.h10_mhe(SIM, OBS))


def test_h10_mahe__perfect_match_is_zero() -> None:
    assert he.h10_mahe(SIM, SIM) == pytest.approx(0.0, abs=1e-12)


def test_h10_mahe__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.h10_mahe)


def test_h10_mahe__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.h10_mahe)


def test_h10_mahe__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.h10_mahe)


# --------------------------------------------------------------------------- h10_rmshe
def test_h10_rmshe__matches_rms_log1p_difference() -> None:
    assert he.h10_rmshe(SIM, OBS) == pytest.approx(np.sqrt(np.mean(_log_diff(SIM, OBS) ** 2)))


def test_h10_rmshe__at_least_absolute_h10_mhe() -> None:
    assert he.h10_rmshe(SIM, OBS) >= abs(he.h10_mhe(SIM, OBS))


def test_h10_rmshe__perfect_match_is_zero() -> None:
    assert he.h10_rmshe(SIM, SIM) == pytest.approx(0.0, abs=1e-12)


def test_h10_rmshe__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.h10_rmshe)


def test_h10_rmshe__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.h10_rmshe)


def test_h10_rmshe__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.h10_rmshe)


# --------------------------------------------------------------------------- mean_var
def test_mean_var__matches_variance_of_log1p_difference() -> None:
    expected = np.var(np.log1p(OBS) - np.log1p(SIM))
    assert he.mean_var(SIM, OBS) == pytest.approx(expected)


def test_mean_var__perfect_match_is_zero() -> None:
    assert he.mean_var(SIM, SIM) == pytest.approx(0.0, abs=1e-12)


def test_mean_var__symmetric_in_arguments() -> None:
    assert he.mean_var(SIM, OBS) == pytest.approx(he.mean_var(OBS, SIM))


def test_mean_var__constant_log_bias_gives_zero_variance() -> None:
    # A constant offset in log space has zero variance of the differences.
    sim = np.expm1(np.log1p(OBS) + 0.5)
    assert he.mean_var(sim, OBS) == pytest.approx(0.0, abs=1e-12)


def test_mean_var__nan_rows_are_removed() -> None:
    _assert_nan_rows_removed(he.mean_var)


def test_mean_var__replace_nan_substitutes_value() -> None:
    _assert_replace_nan_used(he.mean_var)


def test_mean_var__mismatched_lengths_raise() -> None:
    _assert_length_mismatch_raises(he.mean_var)
