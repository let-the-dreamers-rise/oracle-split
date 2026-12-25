"""Unit tests for selected HydroErr metrics.

Each test name follows test_<function name>__<what it checks>. Expected values are computed
with independent numpy formulas or hand-checked constants. Tests marked xfail(strict=True)
document places where the implementation and its docstring disagree; they will start failing
(XPASS -> error) once the implementation is changed to match the docstring.
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

SIM = np.array([1.0, 2.0, 3.0, 4.0])
OBS = np.array([1.5, 2.0, 2.0, 5.0])
REPLACE_VALUE = 2.5


def _nan_at(array, idx):
    out = array.copy()
    out[idx] = np.nan
    return out


def _drop_pair_expected(func, sim, obs, idx, **kwargs):
    return func(np.delete(sim, idx), np.delete(obs, idx), **kwargs)


# ---------------------------------------------------------------------------------------------
# acc
# ---------------------------------------------------------------------------------------------


def test_acc__matches_anomaly_formula_with_sample_std():
    n = SIM.size
    a = SIM - SIM.mean()
    b = OBS - OBS.mean()
    expected = np.sum(a * b) / (n * np.std(OBS, ddof=1) * np.std(SIM, ddof=1))
    assert he.acc(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_acc__equals_pearson_scaled_by_n_minus_one_over_n():
    n = SIM.size
    assert he.acc(SIM, OBS) == pytest.approx(he.pearson_r(SIM, OBS) * (n - 1) / n, rel=1e-12)


def test_acc__identical_arrays_give_n_minus_one_over_n():
    # Current behaviour: the 1/n factor combined with ddof=1 std gives (n-1)/n for identical data.
    n = SIM.size
    assert he.acc(SIM, SIM) == pytest.approx((n - 1) / n, rel=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason="Docstring says ACC is 1 for perfect correlation; identical arrays give (n-1)/n.",
)
def test_acc__identical_arrays_give_one_as_documented():
    assert he.acc(SIM, SIM) == pytest.approx(1.0, rel=1e-12)


def test_acc__invariant_to_constant_shift_of_simulated():
    assert he.acc(SIM + 10.0, OBS) == pytest.approx(he.acc(SIM, OBS), rel=1e-12)


def test_acc__invariant_to_positive_scaling_of_simulated():
    assert he.acc(SIM * 3.0, OBS) == pytest.approx(he.acc(SIM, OBS), rel=1e-12)


def test_acc__nan_pair_is_dropped():
    sim = _nan_at(SIM, 1)
    with pytest.warns(UserWarning):
        got = he.acc(sim, OBS)
    assert got == pytest.approx(_drop_pair_expected(he.acc, SIM, OBS, 1), rel=1e-12)


def test_acc__mismatched_lengths_raise():
    with pytest.raises(ValueError):
        he.acc(SIM, OBS[:3])


# ---------------------------------------------------------------------------------------------
# h1_mhe / h1_mahe / h1_rmshe   (H1 = (S - O) / O)
# ---------------------------------------------------------------------------------------------


def test_h1_mhe__matches_mean_relative_error():
    expected = np.mean((SIM - OBS) / OBS)
    assert he.h1_mhe(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_h1_mhe__identical_arrays_give_zero():
    assert he.h1_mhe(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


def test_h1_mhe__overestimate_by_factor_two_gives_one():
    assert he.h1_mhe(2 * OBS, OBS) == pytest.approx(1.0, rel=1e-12)


def test_h1_mhe__zero_observation_removed_with_remove_zero():
    obs = OBS.copy()
    obs[2] = 0.0
    with pytest.warns(UserWarning):
        got = he.h1_mhe(SIM, obs, remove_zero=True)
    assert got == pytest.approx(_drop_pair_expected(he.h1_mhe, SIM, obs, 2), rel=1e-12)


def test_h1_mhe__mismatched_lengths_raise():
    with pytest.raises(ValueError):
        he.h1_mhe(SIM, OBS[:2])


def test_h1_mahe__matches_mean_absolute_relative_error():
    expected = np.mean(np.abs((SIM - OBS) / OBS))
    assert he.h1_mahe(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_h1_mahe__is_at_least_absolute_value_of_h1_mhe():
    assert he.h1_mahe(SIM, OBS) >= abs(he.h1_mhe(SIM, OBS))


def test_h1_mahe__identical_arrays_give_zero():
    assert he.h1_mahe(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


def test_h1_mahe__zero_observation_removed_with_remove_zero():
    obs = OBS.copy()
    obs[0] = 0.0
    with pytest.warns(UserWarning):
        got = he.h1_mahe(SIM, obs, remove_zero=True)
    assert got == pytest.approx(_drop_pair_expected(he.h1_mahe, SIM, obs, 0), rel=1e-12)


def test_h1_rmshe__matches_root_mean_square_relative_error():
    h = (SIM - OBS) / OBS
    assert he.h1_rmshe(SIM, OBS) == pytest.approx(np.sqrt(np.mean(h**2)), rel=1e-12)


def test_h1_rmshe__is_at_least_h1_mahe():
    assert he.h1_rmshe(SIM, OBS) >= he.h1_mahe(SIM, OBS)


def test_h1_rmshe__identical_arrays_give_zero():
    assert he.h1_rmshe(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


def test_h1_rmshe__replace_nan_substitutes_value():
    sim = _nan_at(SIM, 1)
    expected_sim = SIM.copy()
    expected_sim[1] = REPLACE_VALUE
    with pytest.warns(UserWarning):
        got = he.h1_rmshe(sim, OBS, replace_nan=REPLACE_VALUE)
    assert got == pytest.approx(he.h1_rmshe(expected_sim, OBS), rel=1e-12)


# ---------------------------------------------------------------------------------------------
# h7_mhe / h7_mahe / h7_rmshe   (code: h = (S/O - 1) / min(S/O))
# ---------------------------------------------------------------------------------------------


def _h7_terms(sim, obs):
    ratio = sim / obs
    return (ratio - 1) / np.min(ratio)


def test_h7_mhe__matches_code_formula():
    assert he.h7_mhe(SIM, OBS) == pytest.approx(np.mean(_h7_terms(SIM, OBS)), rel=1e-12)


def test_h7_mhe__identical_arrays_give_zero():
    assert he.h7_mhe(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


def test_h7_mhe__uniform_double_simulation_gives_half():
    # ratio is constant 2, so (2 - 1) / 2 = 0.5 for every element
    assert he.h7_mhe(2 * OBS, OBS) == pytest.approx(0.5, rel=1e-12)


def test_h7_mhe__zero_observation_removed_with_remove_zero():
    obs = OBS.copy()
    obs[2] = 0.0
    with pytest.warns(UserWarning):
        got = he.h7_mhe(SIM, obs, remove_zero=True)
    assert got == pytest.approx(_drop_pair_expected(he.h7_mhe, SIM, obs, 2), rel=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason="Docstring defines H7 = (S-O)/min(O,S) per element; code uses (S/O-1)/min(S/O) globally.",
)
def test_h7_mhe__matches_documented_per_element_formula():
    expected = np.mean((SIM - OBS) / np.minimum(SIM, OBS))
    assert he.h7_mhe(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_h7_mahe__matches_mean_absolute_code_formula():
    assert he.h7_mahe(SIM, OBS) == pytest.approx(
        np.mean(np.abs(_h7_terms(SIM, OBS))), rel=1e-12
    )


def test_h7_mahe__is_at_least_absolute_value_of_h7_mhe():
    assert he.h7_mahe(SIM, OBS) >= abs(he.h7_mhe(SIM, OBS))


def test_h7_mahe__nan_pair_is_dropped():
    sim = _nan_at(SIM, 3)
    with pytest.warns(UserWarning):
        got = he.h7_mahe(sim, OBS)
    assert got == pytest.approx(_drop_pair_expected(he.h7_mahe, SIM, OBS, 3), rel=1e-12)


def test_h7_rmshe__matches_root_mean_square_code_formula():
    expected = np.sqrt(np.mean(_h7_terms(SIM, OBS) ** 2))
    assert he.h7_rmshe(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_h7_rmshe__is_at_least_h7_mahe():
    assert he.h7_rmshe(SIM, OBS) >= he.h7_mahe(SIM, OBS)


def test_h7_rmshe__identical_arrays_give_zero():
    assert he.h7_rmshe(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


# ---------------------------------------------------------------------------------------------
# h8_mhe / h8_mahe / h8_rmshe   (code: h = (S/O - 1) / max(S/O))
# ---------------------------------------------------------------------------------------------


def _h8_terms(sim, obs):
    ratio = sim / obs
    return (ratio - 1) / np.max(ratio)


def test_h8_mhe__matches_code_formula():
    assert he.h8_mhe(SIM, OBS) == pytest.approx(np.mean(_h8_terms(SIM, OBS)), rel=1e-12)


def test_h8_mhe__identical_arrays_give_zero():
    assert he.h8_mhe(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


def test_h8_mhe__uniform_double_simulation_gives_half():
    assert he.h8_mhe(2 * OBS, OBS) == pytest.approx(0.5, rel=1e-12)


def test_h8_mhe__zero_observation_removed_with_remove_zero():
    obs = OBS.copy()
    obs[1] = 0.0
    with pytest.warns(UserWarning):
        got = he.h8_mhe(SIM, obs, remove_zero=True)
    assert got == pytest.approx(_drop_pair_expected(he.h8_mhe, SIM, obs, 1), rel=1e-12)


def test_h8_mahe__matches_mean_absolute_code_formula():
    assert he.h8_mahe(SIM, OBS) == pytest.approx(
        np.mean(np.abs(_h8_terms(SIM, OBS))), rel=1e-12
    )


def test_h8_mahe__is_at_least_absolute_value_of_h8_mhe():
    assert he.h8_mahe(SIM, OBS) >= abs(he.h8_mhe(SIM, OBS))


def test_h8_mahe__nan_pair_is_dropped():
    sim = _nan_at(SIM, 0)
    with pytest.warns(UserWarning):
        got = he.h8_mahe(sim, OBS)
    assert got == pytest.approx(_drop_pair_expected(he.h8_mahe, SIM, OBS, 0), rel=1e-12)


def test_h8_rmshe__matches_root_mean_square_code_formula():
    expected = np.sqrt(np.mean(_h8_terms(SIM, OBS) ** 2))
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_h8_rmshe__is_at_least_h8_mahe():
    assert he.h8_rmshe(SIM, OBS) >= he.h8_mahe(SIM, OBS)


def test_h8_rmshe__identical_arrays_give_zero():
    assert he.h8_rmshe(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


# ---------------------------------------------------------------------------------------------
# h10_mhe / h10_mahe / h10_rmshe   (code: h = log1p(S) - log1p(O))
# ---------------------------------------------------------------------------------------------


def test_h10_mhe__matches_mean_log1p_difference():
    expected = np.mean(np.log1p(SIM) - np.log1p(OBS))
    assert he.h10_mhe(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_h10_mhe__identical_arrays_give_zero():
    assert he.h10_mhe(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


def test_h10_mhe__overestimate_gives_positive_value():
    assert he.h10_mhe(2 * OBS, OBS) > 0


def test_h10_mhe__nan_pair_is_dropped():
    sim = _nan_at(SIM, 2)
    with pytest.warns(UserWarning):
        got = he.h10_mhe(sim, OBS)
    assert got == pytest.approx(_drop_pair_expected(he.h10_mhe, SIM, OBS, 2), rel=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason="Docstring defines H10 = ln(S/O); code uses log1p(S) - log1p(O).",
)
def test_h10_mhe__matches_documented_log_ratio():
    assert he.h10_mhe(SIM, OBS) == pytest.approx(np.mean(np.log(SIM / OBS)), rel=1e-12)


def test_h10_mahe__matches_mean_absolute_log1p_difference():
    expected = np.mean(np.abs(np.log1p(SIM) - np.log1p(OBS)))
    assert he.h10_mahe(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_h10_mahe__is_at_least_absolute_value_of_h10_mhe():
    assert he.h10_mahe(SIM, OBS) >= abs(he.h10_mhe(SIM, OBS))


def test_h10_mahe__negative_value_removed_with_remove_neg():
    sim = SIM.copy()
    sim[0] = -1.0
    with pytest.warns(UserWarning):
        got = he.h10_mahe(sim, OBS, remove_neg=True)
    assert got == pytest.approx(_drop_pair_expected(he.h10_mahe, sim, OBS, 0), rel=1e-12)


def test_h10_rmshe__matches_root_mean_square_log1p_difference():
    h = np.log1p(SIM) - np.log1p(OBS)
    assert he.h10_rmshe(SIM, OBS) == pytest.approx(np.sqrt(np.mean(h**2)), rel=1e-12)


def test_h10_rmshe__is_at_least_h10_mahe():
    assert he.h10_rmshe(SIM, OBS) >= he.h10_mahe(SIM, OBS)


def test_h10_rmshe__replace_nan_substitutes_value():
    sim = _nan_at(SIM, 1)
    expected_sim = SIM.copy()
    expected_sim[1] = REPLACE_VALUE
    with pytest.warns(UserWarning):
        got = he.h10_rmshe(sim, OBS, replace_nan=REPLACE_VALUE)
    assert got == pytest.approx(he.h10_rmshe(expected_sim, OBS), rel=1e-12)


# ---------------------------------------------------------------------------------------------
# male / mle / msle   (log1p based)
# ---------------------------------------------------------------------------------------------


def test_mle__matches_mean_log1p_difference():
    expected = np.mean(np.log1p(SIM) - np.log1p(OBS))
    assert he.mle(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_mle__identical_arrays_give_zero():
    assert he.mle(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


def test_mle__overestimate_gives_positive_value():
    assert he.mle(2 * OBS, OBS) > 0


def test_mle__nan_pair_is_dropped():
    sim = _nan_at(SIM, 1)
    with pytest.warns(UserWarning):
        got = he.mle(sim, OBS)
    assert got == pytest.approx(_drop_pair_expected(he.mle, SIM, OBS, 1), rel=1e-12)


def test_mle__zero_observation_removed_with_remove_zero():
    obs = OBS.copy()
    obs[0] = 0.0
    with pytest.warns(UserWarning):
        got = he.mle(SIM, obs, remove_zero=True)
    assert got == pytest.approx(_drop_pair_expected(he.mle, SIM, obs, 0), rel=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason="Docstring defines MLE = mean ln(S/O); code uses log1p(S) - log1p(O).",
)
def test_mle__matches_documented_log_ratio():
    assert he.mle(SIM, OBS) == pytest.approx(np.mean(np.log(SIM / OBS)), rel=1e-12)


def test_male__matches_mean_absolute_log1p_difference():
    expected = np.mean(np.abs(np.log1p(SIM) - np.log1p(OBS)))
    assert he.male(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_male__is_at_least_absolute_value_of_mle():
    assert he.male(SIM, OBS) >= abs(he.mle(SIM, OBS))


def test_male__identical_arrays_give_zero():
    assert he.male(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


def test_male__replace_nan_substitutes_value():
    sim = _nan_at(SIM, 3)
    expected_sim = SIM.copy()
    expected_sim[3] = REPLACE_VALUE
    with pytest.warns(UserWarning):
        got = he.male(sim, OBS, replace_nan=REPLACE_VALUE)
    assert got == pytest.approx(he.male(expected_sim, OBS), rel=1e-12)


def test_male__two_dimensional_input_raises():
    with pytest.raises(ValueError):
        he.male(SIM.reshape(2, 2), OBS.reshape(2, 2))


def test_msle__matches_mean_squared_log1p_difference():
    d = np.log1p(SIM) - np.log1p(OBS)
    assert he.msle(SIM, OBS) == pytest.approx(np.mean(d**2), rel=1e-12)


def test_msle__is_at_least_square_of_male():
    assert he.msle(SIM, OBS) >= he.male(SIM, OBS) ** 2


def test_msle__identical_arrays_give_zero():
    assert he.msle(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


def test_msle__negative_value_removed_with_remove_neg():
    sim = SIM.copy()
    sim[2] = -0.5
    with pytest.warns(UserWarning):
        got = he.msle(sim, OBS, remove_neg=True)
    assert got == pytest.approx(_drop_pair_expected(he.msle, sim, OBS, 2), rel=1e-12)


# ---------------------------------------------------------------------------------------------
# mapd / mape
# ---------------------------------------------------------------------------------------------


def test_mapd__matches_sum_abs_error_over_sum_abs_obs():
    expected = np.sum(np.abs(SIM - OBS)) / np.sum(np.abs(OBS))
    assert he.mapd(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_mapd__identical_arrays_give_zero():
    assert he.mapd(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.xfail(
    strict=True,
    reason="Docstring defines MAPD = 100% * sum|S-O| / sum|O|; code returns the fraction only.",
)
def test_mapd__returns_percentage_as_documented():
    expected = 100.0 * np.sum(np.abs(SIM - OBS)) / np.sum(np.abs(OBS))
    assert he.mapd(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_mapd__invariant_to_common_scaling_of_both_series():
    assert he.mapd(SIM * 7.0, OBS * 7.0) == pytest.approx(he.mapd(SIM, OBS), rel=1e-12)


def test_mapd__zero_observation_removed_with_remove_zero():
    obs = OBS.copy()
    obs[3] = 0.0
    with pytest.warns(UserWarning):
        got = he.mapd(SIM, obs, remove_zero=True)
    assert got == pytest.approx(_drop_pair_expected(he.mapd, SIM, obs, 3), rel=1e-12)


def test_mape__matches_percentage_formula():
    expected = 100.0 / SIM.size * np.sum(np.abs((SIM - OBS) / OBS))
    assert he.mape(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_mape__identical_arrays_give_zero():
    assert he.mape(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


def test_mape__overestimate_by_factor_two_gives_100_percent():
    assert he.mape(2 * OBS, OBS) == pytest.approx(100.0, rel=1e-12)


def test_mape__invariant_to_common_scaling_of_both_series():
    assert he.mape(SIM * 10.0, OBS * 10.0) == pytest.approx(he.mape(SIM, OBS), rel=1e-12)


def test_mape__zero_observation_removed_with_remove_zero():
    obs = OBS.copy()
    obs[1] = 0.0
    with pytest.warns(UserWarning):
        got = he.mape(SIM, obs, remove_zero=True)
    assert got == pytest.approx(_drop_pair_expected(he.mape, SIM, obs, 1), rel=1e-12)


def test_mape__nan_pair_is_dropped():
    sim = _nan_at(SIM, 2)
    with pytest.warns(UserWarning):
        got = he.mape(sim, OBS)
    assert got == pytest.approx(_drop_pair_expected(he.mape, SIM, OBS, 2), rel=1e-12)


# ---------------------------------------------------------------------------------------------
# mean_var   (code: var(log1p(O) - log1p(S)))
# ---------------------------------------------------------------------------------------------


def test_mean_var__matches_variance_of_log1p_residual():
    expected = np.var(np.log1p(OBS) - np.log1p(SIM))
    assert he.mean_var(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_mean_var__identical_arrays_give_zero():
    assert he.mean_var(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


def test_mean_var__symmetric_under_swapping_inputs():
    assert he.mean_var(SIM, OBS) == pytest.approx(he.mean_var(OBS, SIM), rel=1e-12)


def test_mean_var__constant_offset_in_log_space_gives_zero_variance():
    # If simulated = observed * k, the log1p residual is not constant in general, so use a
    # simulated series that equals observed plus a constant in log1p space.
    obs = np.array([0.0, 1.0, 3.0, 7.0])
    sim = np.expm1(np.log1p(obs) + 0.4)
    assert he.mean_var(sim, obs) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason="Docstring defines MV = var(ln O) - var(ln S); code takes var of the log1p residual.",
)
def test_mean_var__matches_documented_difference_of_variances():
    expected = np.var(np.log(OBS)) - np.var(np.log(SIM))
    assert he.mean_var(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_mean_var__nan_pair_is_dropped():
    sim = _nan_at(SIM, 0)
    with pytest.warns(UserWarning):
        got = he.mean_var(sim, OBS)
    assert got == pytest.approx(_drop_pair_expected(he.mean_var, SIM, OBS, 0), rel=1e-12)


# ---------------------------------------------------------------------------------------------
# nse
# ---------------------------------------------------------------------------------------------


def test_nse__matches_nash_sutcliffe_formula():
    expected = 1 - np.sum((SIM - OBS) ** 2) / np.sum((OBS - OBS.mean()) ** 2)
    assert he.nse(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_nse__perfect_simulation_gives_one():
    assert he.nse(OBS, OBS) == pytest.approx(1.0, rel=1e-12)


def test_nse__predicting_observed_mean_gives_zero():
    sim = np.full_like(OBS, OBS.mean())
    assert he.nse(sim, OBS) == pytest.approx(0.0, abs=1e-12)


def test_nse__worse_than_mean_prediction_is_negative():
    sim = OBS + 10.0
    assert he.nse(sim, OBS) < 0


def test_nse__nan_pair_is_dropped():
    sim = _nan_at(SIM, 3)
    with pytest.warns(UserWarning):
        got = he.nse(sim, OBS)
    assert got == pytest.approx(_drop_pair_expected(he.nse, SIM, OBS, 3), rel=1e-12)


def test_nse__mismatched_lengths_raise():
    with pytest.raises(ValueError):
        he.nse(SIM[:2], OBS)


# ---------------------------------------------------------------------------------------------
# pearson_r
# ---------------------------------------------------------------------------------------------


def test_pearson_r__matches_numpy_corrcoef():
    expected = np.corrcoef(SIM, OBS)[0, 1]
    assert he.pearson_r(SIM, OBS) == pytest.approx(expected, rel=1e-12)


def test_pearson_r__perfect_positive_correlation_gives_one():
    assert he.pearson_r(3 * OBS + 2, OBS) == pytest.approx(1.0, rel=1e-12)


def test_pearson_r__negated_series_gives_minus_one():
    assert he.pearson_r(-OBS, OBS) == pytest.approx(-1.0, rel=1e-12)


def test_pearson_r__invariant_to_affine_transform_of_simulated():
    assert he.pearson_r(2 * SIM + 5, OBS) == pytest.approx(he.pearson_r(SIM, OBS), rel=1e-12)


def test_pearson_r__symmetric_under_swapping_inputs():
    assert he.pearson_r(SIM, OBS) == pytest.approx(he.pearson_r(OBS, SIM), rel=1e-12)


def test_pearson_r__nan_pair_is_dropped():
    sim = _nan_at(SIM, 2)
    with pytest.warns(UserWarning):
        got = he.pearson_r(sim, OBS)
    assert got == pytest.approx(_drop_pair_expected(he.pearson_r, SIM, OBS, 2), rel=1e-12)


# ---------------------------------------------------------------------------------------------
# rmse
# ---------------------------------------------------------------------------------------------


def test_rmse__hand_computed_value():
    # residuals are [-0.5, 0, 1, -1]; mean square = 0.5625; root = 0.75
    assert he.rmse(SIM, OBS) == pytest.approx(0.75, rel=1e-12)


def test_rmse__identical_arrays_give_zero():
    assert he.rmse(SIM, SIM) == pytest.approx(0.0, abs=1e-15)


def test_rmse__at_least_mae():
    assert he.rmse(SIM, OBS) >= np.mean(np.abs(SIM - OBS))


def test_rmse__accepts_plain_lists():
    assert he.rmse(list(SIM), list(OBS)) == pytest.approx(0.75, rel=1e-12)


def test_rmse__nan_pair_is_dropped():
    sim = _nan_at(SIM, 1)
    with pytest.warns(UserWarning):
        got = he.rmse(sim, OBS)
    assert got == pytest.approx(_drop_pair_expected(he.rmse, SIM, OBS, 1), rel=1e-12)


def test_rmse__replace_nan_substitutes_value():
    sim = _nan_at(SIM, 1)
    expected_sim = SIM.copy()
    expected_sim[1] = REPLACE_VALUE
    with pytest.warns(UserWarning):
        got = he.rmse(sim, OBS, replace_nan=REPLACE_VALUE)
    assert got == pytest.approx(he.rmse(expected_sim, OBS), rel=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason="treat_values checks replace_nan (not replace_inf) before substituting Inf values.",
)
def test_rmse__replace_inf_substitutes_value():
    sim = SIM.copy()
    sim[3] = np.inf
    expected_sim = SIM.copy()
    expected_sim[3] = 0.0
    with pytest.warns(UserWarning):
        got = he.rmse(sim, OBS, replace_inf=0.0)
    assert got == pytest.approx(he.rmse(expected_sim, OBS), rel=1e-12)


def test_rmse__mismatched_lengths_raise():
    with pytest.raises(ValueError):
        he.rmse(SIM, OBS[:3])


def test_rmse__two_dimensional_input_raises():
    with pytest.raises(ValueError):
        he.rmse(SIM.reshape(2, 2), OBS.reshape(2, 2))
