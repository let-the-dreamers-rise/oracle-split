"""Unit tests for selected HydroErr metrics.

Expected values come from the formulas in each function's docstring (or from a mathematical
identity), written out here in numpy. They are never copied from running the implementation.
Tests that fail show places where the implementation disagrees with its documentation.
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

# Shared small data sets. Hand-checked values are noted next to each test.
S_MIX = np.array([0.5, 3.0, 2.0])
O_MIX = np.array([1.0, 2.0, 4.0])

S_RATIO2 = np.array([2.0, 4.0, 8.0])  # S / O = 2 everywhere
O_RATIO2 = np.array([1.0, 2.0, 4.0])

S_NUM = np.array([1.0, 2.0, 3.0])
O_NUM = np.array([2.0, 2.0, 5.0])

S_COR = np.array([1.0, 3.0, 2.0])
O_COR = np.array([1.0, 2.0, 3.0])

S_PCT = np.array([1.5, 3.0, 9.0])
O_PCT = np.array([1.0, 4.0, 6.0])

K = 10.0  # common scale factor for scale-invariance checks


def _kept(sim, obs):
    """Rows where neither array is NaN."""
    keep = ~(np.isnan(sim) | np.isnan(obs))
    return sim[keep], obs[keep]


def _nan_rows_removed(fn, sim, obs):
    with pytest.warns(UserWarning):
        got = fn(sim, obs)
    assert got == pytest.approx(fn(*_kept(sim, obs)))


# ---------------------------------------------------------------------------------------------
# acc
# Doc formula: ACC = (1/n) * sum((S_i - Sbar)(O_i - Obar)) / (sigma_o * sigma_s)
# Doc range: -1 (perfect negative) to 1 (perfect positive correlation).
# sigma is taken as the population standard deviation (ddof=0): that is the reading under which
# the documented range holds (a perfect linear relation gives exactly 1).
# ---------------------------------------------------------------------------------------------


def _acc_reference(sim, obs):
    n = sim.size
    a = sim - sim.mean()
    b = obs - obs.mean()
    return np.sum(a * b) / n / (obs.std(ddof=0) * sim.std(ddof=0))


def test_acc__matches_documented_formula() -> None:
    # S_COR = [1,3,2], O_COR = [1,2,3]: a=[-1,1,0], b=[-1,0,1], sum(ab)=1,
    # sigma_o = sigma_s = sqrt(2/3), so ACC = (1/3) * 1 / (2/3) = 0.5.
    assert he.acc(S_COR, O_COR) == pytest.approx(0.5)
    assert he.acc(S_COR, O_COR) == pytest.approx(_acc_reference(S_COR, O_COR))


def test_acc__perfect_correlation_gives_one() -> None:
    # Doc range: "1 indicates perfect correlation". S = 2*O + 3 is a perfect linear relation.
    obs = np.array([1.0, 4.0, 2.0, 7.0])
    assert he.acc(2.0 * obs + 3.0, obs) == pytest.approx(1.0)


def test_acc__negated_series_gives_minus_one() -> None:
    # Doc range: "-1 indicates perfect negative correlation".
    obs = np.array([1.0, 4.0, 2.0, 7.0])
    assert he.acc(-obs, obs) == pytest.approx(-1.0)


def test_acc__invariant_to_constant_shift_of_simulated() -> None:
    # ACC uses anomalies (S - Sbar), so adding a constant to S cannot change it.
    assert he.acc(S_COR + 100.0, O_COR) == pytest.approx(he.acc(S_COR, O_COR))


def test_acc__nan_rows_are_removed() -> None:
    sim = np.array([1.0, np.nan, 3.0, 2.0])
    obs = np.array([1.0, 2.0, 3.0, 3.0])
    _nan_rows_removed(he.acc, sim, obs)


# ---------------------------------------------------------------------------------------------
# h1_mhe: H1 = (S_i - O_i) / O_i ; Mean H Error = (1/n) sum H
# ---------------------------------------------------------------------------------------------


def test_h1_mhe__matches_documented_formula() -> None:
    # S_MIX=[0.5,3,2], O_MIX=[1,2,4]: H1 = [-0.5, 0.5, -0.5], mean = -1/6.
    expected = np.mean((S_MIX - O_MIX) / O_MIX)
    assert he.h1_mhe(S_MIX, O_MIX) == pytest.approx(expected)
    assert he.h1_mhe(S_MIX, O_MIX) == pytest.approx(-1.0 / 6.0)


def test_h1_mhe__identical_series_gives_zero() -> None:
    assert he.h1_mhe(O_MIX, O_MIX) == pytest.approx(0.0)


def test_h1_mhe__ten_percent_overestimate_gives_point_one() -> None:
    # S = 1.1 * O gives H1 = 0.1 for every element.
    assert he.h1_mhe(1.1 * O_MIX, O_MIX) == pytest.approx(0.1)


def test_h1_mhe__nan_rows_are_removed() -> None:
    sim = np.array([1.0, np.nan, 3.0])
    obs = np.array([2.0, 2.0, 5.0])
    _nan_rows_removed(he.h1_mhe, sim, obs)


def test_h1_mhe__remove_zero_drops_zero_observations() -> None:
    # The first pair has O = 0, so it is removed; remaining H1 values are 0.5 and 0.5.
    sim = np.array([1.0, 3.0, 3.0])
    obs = np.array([0.0, 2.0, 2.0])
    assert he.h1_mhe(sim, obs, remove_zero=True) == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------
# h7: H7 = (S_i - O_i) / min(O_i, S_i), per element.
# ---------------------------------------------------------------------------------------------


def test_h7_mhe__matches_documented_formula() -> None:
    # S_MIX=[0.5,3,2], O_MIX=[1,2,4]: min(O,S)=[0.5,2,2], H7=[-1, 0.5, -1], mean = -0.5.
    expected = np.mean((S_MIX - O_MIX) / np.minimum(O_MIX, S_MIX))
    assert he.h7_mhe(S_MIX, O_MIX) == pytest.approx(expected)
    assert he.h7_mhe(S_MIX, O_MIX) == pytest.approx(-0.5)


def test_h7_mhe__equals_h1_when_simulated_never_below_observed() -> None:
    # If S >= O everywhere then min(O,S) = O, so H7 reduces to H1 (docs formulas).
    sim = np.array([2.0, 3.0, 5.0])
    obs = np.array([1.0, 2.0, 4.0])
    assert he.h7_mhe(sim, obs) == pytest.approx(he.h1_mhe(sim, obs))


def test_h7_mhe__identical_series_gives_zero() -> None:
    assert he.h7_mhe(O_MIX, O_MIX) == pytest.approx(0.0)


def test_h7_mhe__nan_rows_are_removed() -> None:
    sim = np.array([0.5, np.nan, 2.0])
    obs = np.array([1.0, 2.0, 4.0])
    _nan_rows_removed(he.h7_mhe, sim, obs)


def test_h7_mahe__matches_documented_formula() -> None:
    # |H7| = [1, 0.5, 1], mean = 2.5 / 3.
    expected = np.mean(np.abs((S_MIX - O_MIX) / np.minimum(O_MIX, S_MIX)))
    assert he.h7_mahe(S_MIX, O_MIX) == pytest.approx(expected)
    assert he.h7_mahe(S_MIX, O_MIX) == pytest.approx(2.5 / 3.0)


def test_h7_mahe__identical_series_gives_zero() -> None:
    assert he.h7_mahe(O_MIX, O_MIX) == pytest.approx(0.0)


def test_h7_mahe__at_least_absolute_value_of_mean_error() -> None:
    # Mean of |H| is never smaller than |mean of H|.
    assert he.h7_mahe(S_MIX, O_MIX) >= abs(he.h7_mhe(S_MIX, O_MIX))


def test_h7_mahe__nan_rows_are_removed() -> None:
    sim = np.array([0.5, np.nan, 2.0])
    obs = np.array([1.0, 2.0, 4.0])
    _nan_rows_removed(he.h7_mahe, sim, obs)


def test_h7_rmshe__matches_documented_formula() -> None:
    # H7 = [-1, 0.5, -1]; mean of squares = 2.25 / 3 = 0.75; root = sqrt(0.75).
    expected = np.sqrt(np.mean(((S_MIX - O_MIX) / np.minimum(O_MIX, S_MIX)) ** 2))
    assert he.h7_rmshe(S_MIX, O_MIX) == pytest.approx(expected)
    assert he.h7_rmshe(S_MIX, O_MIX) == pytest.approx(np.sqrt(0.75))


def test_h7_rmshe__identical_series_gives_zero() -> None:
    assert he.h7_rmshe(O_MIX, O_MIX) == pytest.approx(0.0)


def test_h7_rmshe__at_least_mean_absolute_error() -> None:
    # Root mean square is never smaller than the mean absolute value (Jensen / Cauchy-Schwarz).
    assert he.h7_rmshe(S_MIX, O_MIX) >= he.h7_mahe(S_MIX, O_MIX)


def test_h7_rmshe__nan_rows_are_removed() -> None:
    sim = np.array([0.5, np.nan, 2.0])
    obs = np.array([1.0, 2.0, 4.0])
    _nan_rows_removed(he.h7_rmshe, sim, obs)


# ---------------------------------------------------------------------------------------------
# h8: H8 = (S_i - O_i) / max(O_i, S_i), per element. |H8| <= 1 for non-negative data.
# ---------------------------------------------------------------------------------------------


def test_h8_mhe__matches_documented_formula() -> None:
    # max(O,S)=[1,3,4], H8=[-0.5, 1/3, -0.5], mean = -2/9.
    expected = np.mean((S_MIX - O_MIX) / np.maximum(O_MIX, S_MIX))
    assert he.h8_mhe(S_MIX, O_MIX) == pytest.approx(expected)
    assert he.h8_mhe(S_MIX, O_MIX) == pytest.approx(-2.0 / 9.0)


def test_h8_mhe__equals_h1_when_simulated_never_above_observed() -> None:
    # If S <= O everywhere then max(O,S) = O, so H8 reduces to H1.
    sim = np.array([0.5, 1.0, 2.0])
    obs = np.array([1.0, 2.0, 4.0])
    assert he.h8_mhe(sim, obs) == pytest.approx(he.h1_mhe(sim, obs))


def test_h8_mhe__identical_series_gives_zero() -> None:
    assert he.h8_mhe(O_MIX, O_MIX) == pytest.approx(0.0)


def test_h8_mhe__nan_rows_are_removed() -> None:
    sim = np.array([0.5, np.nan, 2.0])
    obs = np.array([1.0, 2.0, 4.0])
    _nan_rows_removed(he.h8_mhe, sim, obs)


def test_h8_mahe__matches_documented_formula() -> None:
    # |H8| = [0.5, 1/3, 0.5], mean = (4/3) / 3 = 4/9.
    expected = np.mean(np.abs((S_MIX - O_MIX) / np.maximum(O_MIX, S_MIX)))
    assert he.h8_mahe(S_MIX, O_MIX) == pytest.approx(expected)
    assert he.h8_mahe(S_MIX, O_MIX) == pytest.approx(4.0 / 9.0)


def test_h8_mahe__bounded_by_one_for_positive_data() -> None:
    # |S - O| <= max(S, O) for non-negative S and O, so every |H8| is at most 1.
    # S=[0.1,0.2], O=[1,1]: H8=[-0.9,-0.8], mean absolute = 0.85.
    sim = np.array([0.1, 0.2])
    obs = np.array([1.0, 1.0])
    assert he.h8_mahe(sim, obs) == pytest.approx(0.85)
    assert 0.0 <= he.h8_mahe(sim, obs) <= 1.0


def test_h8_mahe__identical_series_gives_zero() -> None:
    assert he.h8_mahe(O_MIX, O_MIX) == pytest.approx(0.0)


def test_h8_mahe__nan_rows_are_removed() -> None:
    sim = np.array([0.5, np.nan, 2.0])
    obs = np.array([1.0, 2.0, 4.0])
    _nan_rows_removed(he.h8_mahe, sim, obs)


def test_h8_rmshe__matches_documented_formula() -> None:
    # H8 = [-0.5, 1/3, -0.5]; mean of squares = (1/4 + 1/9 + 1/4) / 3.
    expected = np.sqrt(np.mean(((S_MIX - O_MIX) / np.maximum(O_MIX, S_MIX)) ** 2))
    assert he.h8_rmshe(S_MIX, O_MIX) == pytest.approx(expected)
    assert he.h8_rmshe(S_MIX, O_MIX) == pytest.approx(
        np.sqrt((0.25 + 1.0 / 9.0 + 0.25) / 3.0)
    )


def test_h8_rmshe__bounded_by_one_for_positive_data() -> None:
    # Same bound as H8: each |H8| <= 1 for non-negative data, so the RMS is at most 1.
    sim = np.array([0.1, 0.2])
    obs = np.array([1.0, 1.0])
    assert 0.0 <= he.h8_rmshe(sim, obs) <= 1.0


def test_h8_rmshe__identical_series_gives_zero() -> None:
    assert he.h8_rmshe(O_MIX, O_MIX) == pytest.approx(0.0)


def test_h8_rmshe__nan_rows_are_removed() -> None:
    sim = np.array([0.5, np.nan, 2.0])
    obs = np.array([1.0, 2.0, 4.0])
    _nan_rows_removed(he.h8_rmshe, sim, obs)


# ---------------------------------------------------------------------------------------------
# h10: H10 = ln(S_i / O_i). Mean / absolute / RMS variants.
# ---------------------------------------------------------------------------------------------


def test_h10_mhe__matches_documented_formula() -> None:
    # S/O = 2 everywhere, so H10 = ln 2 for each element.
    assert he.h10_mhe(S_RATIO2, O_RATIO2) == pytest.approx(np.log(2.0))


def test_h10_mhe__scaling_both_series_leaves_value_unchanged() -> None:
    # ln(kS / kO) = ln(S / O), so a common scale factor cannot change the metric.
    assert he.h10_mhe(K * S_RATIO2, K * O_RATIO2) == pytest.approx(
        he.h10_mhe(S_RATIO2, O_RATIO2)
    )


def test_h10_mhe__swapping_arguments_negates() -> None:
    # ln(O/S) = -ln(S/O).
    assert he.h10_mhe(O_RATIO2, S_RATIO2) == pytest.approx(
        -he.h10_mhe(S_RATIO2, O_RATIO2)
    )


def test_h10_mhe__nan_rows_are_removed() -> None:
    sim = np.array([2.0, np.nan, 8.0])
    obs = np.array([1.0, 2.0, 4.0])
    _nan_rows_removed(he.h10_mhe, sim, obs)


def test_h10_mahe__matches_documented_formula() -> None:
    assert he.h10_mahe(S_RATIO2, O_RATIO2) == pytest.approx(np.log(2.0))


def test_h10_mahe__symmetric_in_arguments() -> None:
    # |ln(S/O)| = |ln(O/S)|.
    assert he.h10_mahe(S_MIX, O_MIX) == pytest.approx(he.h10_mahe(O_MIX, S_MIX))


def test_h10_mahe__scaling_both_series_leaves_value_unchanged() -> None:
    assert he.h10_mahe(K * S_RATIO2, K * O_RATIO2) == pytest.approx(
        he.h10_mahe(S_RATIO2, O_RATIO2)
    )


def test_h10_mahe__identical_series_gives_zero() -> None:
    assert he.h10_mahe(O_MIX, O_MIX) == pytest.approx(0.0)


def test_h10_rmshe__matches_documented_formula() -> None:
    # Every H10 equals ln 2, so the root mean square is also ln 2.
    assert he.h10_rmshe(S_RATIO2, O_RATIO2) == pytest.approx(np.log(2.0))


def test_h10_rmshe__symmetric_in_arguments() -> None:
    assert he.h10_rmshe(S_MIX, O_MIX) == pytest.approx(he.h10_rmshe(O_MIX, S_MIX))


def test_h10_rmshe__scaling_both_series_leaves_value_unchanged() -> None:
    assert he.h10_rmshe(K * S_RATIO2, K * O_RATIO2) == pytest.approx(
        he.h10_rmshe(S_RATIO2, O_RATIO2)
    )


def test_h10_rmshe__nan_rows_are_removed() -> None:
    sim = np.array([2.0, np.nan, 8.0])
    obs = np.array([1.0, 2.0, 4.0])
    _nan_rows_removed(he.h10_rmshe, sim, obs)


# ---------------------------------------------------------------------------------------------
# mean_var: MV = var(ln O_1..n) - var(ln S_1..n). Population variance (ddof=0) is used because
# the docstring does not state a ddof; both terms use the same convention.
# ---------------------------------------------------------------------------------------------


def test_mean_var__matches_documented_formula() -> None:
    expected = np.var(np.log(O_MIX)) - np.var(np.log(S_MIX))
    assert he.mean_var(S_MIX, O_MIX) == pytest.approx(expected)


def test_mean_var__constant_simulated_gives_variance_of_log_observed() -> None:
    # With S constant, var(ln S) = 0, so MV = var(ln O).
    sim = np.array([1.0, 1.0, 1.0])
    assert he.mean_var(sim, O_MIX) == pytest.approx(np.var(np.log(O_MIX)))


def test_mean_var__identical_series_gives_zero() -> None:
    assert he.mean_var(O_MIX, O_MIX) == pytest.approx(0.0)


def test_mean_var__scaling_both_series_leaves_value_unchanged() -> None:
    # Multiplying both series by k adds ln k to every log value, which leaves variances unchanged.
    assert he.mean_var(K * S_MIX, K * O_MIX) == pytest.approx(he.mean_var(S_MIX, O_MIX))


def test_mean_var__swapping_arguments_negates() -> None:
    # MV(O, S) = var(ln S) - var(ln O) = -MV(S, O).
    assert he.mean_var(O_MIX, S_MIX) == pytest.approx(-he.mean_var(S_MIX, O_MIX))


def test_mean_var__nan_rows_are_removed() -> None:
    sim = np.array([0.5, np.nan, 2.0])
    obs = np.array([1.0, 2.0, 4.0])
    _nan_rows_removed(he.mean_var, sim, obs)


# ---------------------------------------------------------------------------------------------
# mle: MLE = (1/n) sum ln(S_i / O_i)
# ---------------------------------------------------------------------------------------------


def test_mle__matches_documented_formula() -> None:
    # S/O = 2 everywhere, so MLE = ln 2.
    assert he.mle(S_RATIO2, O_RATIO2) == pytest.approx(np.log(2.0))


def test_mle__identical_series_gives_zero() -> None:
    assert he.mle(O_MIX, O_MIX) == pytest.approx(0.0)


def test_mle__swapping_arguments_negates() -> None:
    assert he.mle(O_MIX, S_MIX) == pytest.approx(-he.mle(S_MIX, O_MIX))


def test_mle__scaling_both_series_leaves_value_unchanged() -> None:
    assert he.mle(K * S_RATIO2, K * O_RATIO2) == pytest.approx(
        he.mle(S_RATIO2, O_RATIO2)
    )


def test_mle__nan_rows_are_removed() -> None:
    sim = np.array([2.0, np.nan, 8.0])
    obs = np.array([1.0, 2.0, 4.0])
    _nan_rows_removed(he.mle, sim, obs)


# ---------------------------------------------------------------------------------------------
# male: MALE = (1/n) sum |ln(S_i / O_i)|
# ---------------------------------------------------------------------------------------------


def test_male__matches_documented_formula() -> None:
    assert he.male(S_RATIO2, O_RATIO2) == pytest.approx(np.log(2.0))


def test_male__nonnegative_and_at_least_abs_mle() -> None:
    value = he.male(S_MIX, O_MIX)
    assert value >= 0.0
    assert value >= abs(he.mle(S_MIX, O_MIX))


def test_male__symmetric_in_arguments() -> None:
    assert he.male(S_MIX, O_MIX) == pytest.approx(he.male(O_MIX, S_MIX))


def test_male__scaling_both_series_leaves_value_unchanged() -> None:
    assert he.male(K * S_RATIO2, K * O_RATIO2) == pytest.approx(
        he.male(S_RATIO2, O_RATIO2)
    )


def test_male__nan_rows_are_removed() -> None:
    sim = np.array([2.0, np.nan, 8.0])
    obs = np.array([1.0, 2.0, 4.0])
    _nan_rows_removed(he.male, sim, obs)


# ---------------------------------------------------------------------------------------------
# msle: MSLE = (1/n) sum (ln(S_i / O_i))^2
# ---------------------------------------------------------------------------------------------


def test_msle__matches_documented_formula() -> None:
    assert he.msle(S_RATIO2, O_RATIO2) == pytest.approx(np.log(2.0) ** 2)


def test_msle__identical_series_gives_zero() -> None:
    assert he.msle(O_MIX, O_MIX) == pytest.approx(0.0)


def test_msle__symmetric_in_arguments() -> None:
    # (ln(S/O))^2 = (ln(O/S))^2.
    assert he.msle(S_MIX, O_MIX) == pytest.approx(he.msle(O_MIX, S_MIX))


def test_msle__scaling_both_series_leaves_value_unchanged() -> None:
    assert he.msle(K * S_RATIO2, K * O_RATIO2) == pytest.approx(
        he.msle(S_RATIO2, O_RATIO2)
    )


def test_msle__nan_rows_are_removed() -> None:
    sim = np.array([2.0, np.nan, 8.0])
    obs = np.array([1.0, 2.0, 4.0])
    _nan_rows_removed(he.msle, sim, obs)


# ---------------------------------------------------------------------------------------------
# rmse: RMSE = sqrt((1/n) sum (S_i - O_i)^2)
# ---------------------------------------------------------------------------------------------


def test_rmse__matches_documented_formula() -> None:
    # Errors are [-1, 0, -2]; mean square = 5/3.
    assert he.rmse(S_NUM, O_NUM) == pytest.approx(np.sqrt(5.0 / 3.0))


def test_rmse__identical_series_gives_zero() -> None:
    assert he.rmse(O_NUM, O_NUM) == pytest.approx(0.0)


def test_rmse__scales_linearly_with_common_scale_factor() -> None:
    assert he.rmse(K * S_NUM, K * O_NUM) == pytest.approx(K * he.rmse(S_NUM, O_NUM))


def test_rmse__nan_rows_are_removed() -> None:
    sim = np.array([1.0, np.nan, 3.0])
    obs = np.array([2.0, 2.0, 5.0])
    # Remaining errors are [-1, -2]; mean square = 5/2.
    _nan_rows_removed(he.rmse, sim, obs)
    assert he.rmse(sim, obs) == pytest.approx(np.sqrt(5.0 / 2.0))


def test_rmse__replace_inf_replaces_infinite_values() -> None:
    # replace_inf=2.0 should turn the inf into 2.0, giving errors [-1, 0, -2] as above.
    sim = np.array([1.0, np.inf, 3.0])
    obs = np.array([2.0, 2.0, 5.0])
    with pytest.warns(UserWarning):
        got = he.rmse(sim, obs, replace_inf=2.0)
    assert got == pytest.approx(np.sqrt(5.0 / 3.0))


def test_rmse__remove_neg_drops_negative_rows() -> None:
    sim = np.array([1.0, -2.0, 3.0])
    obs = np.array([2.0, 2.0, 5.0])
    with pytest.warns(UserWarning):
        got = he.rmse(sim, obs, remove_neg=True)
    # Remaining errors are [-1, -2]; mean square = 5/2.
    assert got == pytest.approx(np.sqrt(5.0 / 2.0))


# ---------------------------------------------------------------------------------------------
# pearson_r: R = sum((O-Obar)(S-Sbar)) / (sqrt(sum (O-Obar)^2) sqrt(sum (S-Sbar)^2))
# ---------------------------------------------------------------------------------------------


def test_pearson_r__matches_documented_formula() -> None:
    # S_COR=[1,3,2], O_COR=[1,2,3]: numerator = 1, denominators sqrt(2)*sqrt(2) = 2, so R = 0.5.
    obs_dev = O_COR - O_COR.mean()
    sim_dev = S_COR - S_COR.mean()
    expected = np.sum(obs_dev * sim_dev) / (
        np.sqrt(np.sum(obs_dev**2)) * np.sqrt(np.sum(sim_dev**2))
    )
    assert he.pearson_r(S_COR, O_COR) == pytest.approx(expected)
    assert he.pearson_r(S_COR, O_COR) == pytest.approx(0.5)


def test_pearson_r__perfect_positive_gives_one() -> None:
    assert he.pearson_r(3.0 * O_NUM + 1.0, O_NUM) == pytest.approx(1.0)


def test_pearson_r__perfect_negative_gives_minus_one() -> None:
    assert he.pearson_r(-O_NUM, O_NUM) == pytest.approx(-1.0)


def test_pearson_r__invariant_to_positive_affine_transform_of_simulated() -> None:
    assert he.pearson_r(2.5 * S_COR - 7.0, O_COR) == pytest.approx(
        he.pearson_r(S_COR, O_COR)
    )


def test_pearson_r__nan_rows_are_removed() -> None:
    sim = np.array([1.0, np.nan, 2.0, 3.0])
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    _nan_rows_removed(he.pearson_r, sim, obs)


# ---------------------------------------------------------------------------------------------
# mape: MAPE = (100% / n) sum |(S_i - O_i) / O_i|
# ---------------------------------------------------------------------------------------------


def test_mape__matches_documented_formula() -> None:
    # |(S-O)/O| = [0.5, 0.25, 0.5]; sum = 1.25; mean = 1.25/3; times 100 percent.
    expected = 100.0 * np.mean(np.abs((S_PCT - O_PCT) / O_PCT))
    assert he.mape(S_PCT, O_PCT) == pytest.approx(expected)
    assert he.mape(S_PCT, O_PCT) == pytest.approx(100.0 * 1.25 / 3.0)


def test_mape__identical_series_gives_zero() -> None:
    assert he.mape(O_PCT, O_PCT) == pytest.approx(0.0)


def test_mape__doubling_simulated_gives_one_hundred_percent() -> None:
    # |(2O - O)/O| = 1 for each element, so MAPE = 100%.
    assert he.mape(2.0 * O_PCT, O_PCT) == pytest.approx(100.0)


def test_mape__remove_zero_drops_zero_observations() -> None:
    # Pair with O = 0 is dropped; remaining errors |1/2| = 0.5 and 0, mean 0.25, so 25%.
    sim = np.array([1.0, 3.0, 4.0])
    obs = np.array([0.0, 2.0, 4.0])
    with pytest.warns(UserWarning):
        got = he.mape(sim, obs, remove_zero=True)
    assert got == pytest.approx(25.0)


def test_mape__scaling_both_series_leaves_value_unchanged() -> None:
    assert he.mape(K * S_PCT, K * O_PCT) == pytest.approx(he.mape(S_PCT, O_PCT))


# ---------------------------------------------------------------------------------------------
# mapd: MAPD = 100% * sum |S_i - O_i| / sum |O_i|   (docstring writes it as a percentage)
# ---------------------------------------------------------------------------------------------


def test_mapd__matches_documented_formula() -> None:
    # sum |S-O| = 0.5 + 1 + 3 = 4.5; sum |O| = 11; 100% * 4.5 / 11.
    expected = 100.0 * np.sum(np.abs(S_PCT - O_PCT)) / np.sum(np.abs(O_PCT))
    assert he.mapd(S_PCT, O_PCT) == pytest.approx(expected)
    assert he.mapd(S_PCT, O_PCT) == pytest.approx(100.0 * 4.5 / 11.0)


def test_mapd__doubling_simulated_gives_one_hundred_percent() -> None:
    # sum |2O - O| / sum |O| = 1, so MAPD = 100%.
    assert he.mapd(2.0 * O_PCT, O_PCT) == pytest.approx(100.0)


def test_mapd__identical_series_gives_zero() -> None:
    assert he.mapd(O_PCT, O_PCT) == pytest.approx(0.0)


def test_mapd__scaling_both_series_leaves_value_unchanged() -> None:
    assert he.mapd(K * S_PCT, K * O_PCT) == pytest.approx(he.mapd(S_PCT, O_PCT))


def test_mapd__nan_rows_are_removed() -> None:
    sim = np.array([1.5, np.nan, 9.0])
    obs = np.array([1.0, 4.0, 6.0])
    _nan_rows_removed(he.mapd, sim, obs)


# ---------------------------------------------------------------------------------------------
# nse: NSE = 1 - sum (S_i - O_i)^2 / sum (O_i - Obar)^2
# ---------------------------------------------------------------------------------------------


def test_nse__matches_documented_formula() -> None:
    # Numerator = 1 + 0 + 4 = 5; Obar = 3, denominator = 1 + 1 + 4 = 6; NSE = 1/6.
    expected = 1.0 - np.sum((S_NUM - O_NUM) ** 2) / np.sum((O_NUM - O_NUM.mean()) ** 2)
    assert he.nse(S_NUM, O_NUM) == pytest.approx(expected)
    assert he.nse(S_NUM, O_NUM) == pytest.approx(1.0 / 6.0)


def test_nse__perfect_simulation_gives_one() -> None:
    assert he.nse(O_NUM, O_NUM) == pytest.approx(1.0)


def test_nse__predicting_observed_mean_gives_zero() -> None:
    # S = Obar everywhere gives numerator = denominator, so NSE = 0.
    sim = np.full_like(O_NUM, O_NUM.mean())
    assert he.nse(sim, O_NUM) == pytest.approx(0.0)


def test_nse__worse_than_mean_predictor_is_negative() -> None:
    # S = 5 everywhere: numerator = 9 + 9 + 0 = 18, denominator = 6, NSE = 1 - 3 = -2.
    sim = np.full_like(O_NUM, 5.0)
    assert he.nse(sim, O_NUM) == pytest.approx(-2.0)


def test_nse__nan_rows_are_removed() -> None:
    sim = np.array([1.0, np.nan, 3.0])
    obs = np.array([2.0, 2.0, 5.0])
    _nan_rows_removed(he.nse, sim, obs)
