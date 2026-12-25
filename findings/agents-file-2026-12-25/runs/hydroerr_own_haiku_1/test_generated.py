"""Unit tests for selected HydroErr metrics.

Expected values are computed independently (by hand or with plain numpy) rather than by
calling the implementation. Tests marked ``xfail(strict=True)`` encode the formula stated in
the function's docstring where the implementation is known to differ; they start failing (and
must be re-marked) once the implementation is corrected.
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

# Small hand-checkable arrays. S3 = 2 * O3, so the ratio sim/obs is constant (2).
S3 = np.array([2.0, 4.0, 6.0])
O3 = np.array([1.0, 2.0, 3.0])

# Arrays from the module docstrings.
S6 = np.array([5, 7, 9, 2, 4.5, 6.7])
O6 = np.array([4.7, 6, 10, 2.5, 4, 7])

# Non-constant ratio arrays used to separate per-element from global min/max H formulas.
S2 = np.array([1.0, 3.0])
O2 = np.array([2.0, 2.0])


def _h7_impl(s, o):
    """H computed as the implementation does: normalised by the global min of the ratio."""
    r = s / o
    return (r - 1) / np.min(r)


def _h7_doc(s, o):
    """H computed as the docstring states: per-element min(O_i, S_i)."""
    return (s - o) / np.minimum(s, o)


def _h8_impl(s, o):
    r = s / o
    return (r - 1) / np.max(r)


def _h8_doc(s, o):
    return (s - o) / np.maximum(s, o)


# --------------------------------------------------------------------------------------------
# acc
# --------------------------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="ACC divides by sample std (ddof=1) with a 1/n factor, so it returns (n-1)/n "
    "times the correlation: 2/3 for identical trends.",
)
def test_acc__perfect_correlation_scores_one() -> None:
    # Documented expectation: correlation of anomalies, so identical trends score 1.
    # Implementation divides by sample std (ddof=1) with a 1/n factor, returning (n-1)/n = 2/3.
    assert he.acc(S3, O3) == pytest.approx(1.0)


def test_acc__invariant_to_positive_scale_and_shift() -> None:
    assert he.acc(2.0 * S6 + 5.0, O6) == pytest.approx(he.acc(S6, O6))


def test_acc__changes_sign_when_sim_is_negated() -> None:
    assert he.acc(-S6, O6) == pytest.approx(-he.acc(S6, O6))


def test_acc__stays_within_unit_interval_on_random_data() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = rng.normal(size=12)
        o = rng.normal(size=12)
        assert -1.0 <= he.acc(s, o) <= 1.0


def test_acc__nan_row_is_dropped_with_warning() -> None:
    s_nan = S6.copy()
    s_nan[1] = np.nan
    with pytest.warns(UserWarning):
        result = he.acc(s_nan, O6)
    expected = he.acc(np.delete(S6, 1), np.delete(O6, 1))
    assert result == pytest.approx(expected)


def test_acc__mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        he.acc(S6, O6[:-1])


# --------------------------------------------------------------------------------------------
# h1_mhe
# --------------------------------------------------------------------------------------------


def test_h1_mhe__matches_mean_relative_error() -> None:
    expected = np.mean((S6 - O6) / O6)
    assert he.h1_mhe(S6, O6) == pytest.approx(expected)


def test_h1_mhe__double_simulation_gives_one() -> None:
    # (S - O) / O = 1 for every element when S = 2 O.
    assert he.h1_mhe(S3, O3) == pytest.approx(1.0)


def test_h1_mhe__zero_for_identical_inputs() -> None:
    assert he.h1_mhe(O6, O6) == pytest.approx(0.0)


def test_h1_mhe__negative_when_simulation_underestimates() -> None:
    assert he.h1_mhe(O3 * 0.5, O3) == pytest.approx(-0.5)


def test_h1_mhe__zero_observations_removed_when_remove_zero() -> None:
    s = np.array([1.0, 3.0, 4.0])
    o = np.array([0.0, 2.0, 4.0])
    with pytest.warns(UserWarning):
        result = he.h1_mhe(s, o, remove_zero=True)
    assert result == pytest.approx(he.h1_mhe(s[1:], o[1:]))


def test_h1_mhe__mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        he.h1_mhe(S6, O6[:-1])


# --------------------------------------------------------------------------------------------
# h7 family (H7 normaliser)
# --------------------------------------------------------------------------------------------


def test_h7_mhe__matches_implemented_global_min_normaliser() -> None:
    # Implementation normalises by min over the whole ratio array, not per element.
    assert he.h7_mhe(S6, O6) == pytest.approx(np.mean(_h7_impl(S6, O6)))


@pytest.mark.xfail(
    strict=True,
    reason="Docstring says H7 = (S-O)/min(O,S) per element; implementation uses the global "
    "min of S/O. Gives -0.25 vs 0.0 for S=[1,3], O=[2,2].",
)
def test_h7_mhe__matches_documented_per_element_normaliser() -> None:
    assert he.h7_mhe(S2, O2) == pytest.approx(np.mean(_h7_doc(S2, O2)))


def test_h7_mhe__zero_for_identical_inputs() -> None:
    assert he.h7_mhe(O6, O6) == pytest.approx(0.0)


def test_h7_mahe__equals_mean_absolute_h() -> None:
    assert he.h7_mahe(S6, O6) == pytest.approx(np.mean(np.abs(_h7_impl(S6, O6))))


def test_h7_mahe__nonnegative_and_at_least_abs_of_mhe() -> None:
    mahe = he.h7_mahe(S6, O6)
    assert mahe >= 0
    assert mahe >= abs(he.h7_mhe(S6, O6)) - 1e-12


def test_h7_rmshe__equals_root_mean_square_of_h() -> None:
    assert he.h7_rmshe(S6, O6) == pytest.approx(np.sqrt(np.mean(_h7_impl(S6, O6) ** 2)))


def test_h7_rmshe__zero_for_identical_inputs() -> None:
    assert he.h7_rmshe(O6, O6) == pytest.approx(0.0)


def test_h7_rmshe__mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        he.h7_rmshe(S6, O6[:-1])


# --------------------------------------------------------------------------------------------
# h8 family (H8 normaliser)
# --------------------------------------------------------------------------------------------


def test_h8_mhe__matches_implemented_global_max_normaliser() -> None:
    assert he.h8_mhe(S6, O6) == pytest.approx(np.mean(_h8_impl(S6, O6)))


@pytest.mark.xfail(
    strict=True,
    reason="Docstring says H8 = (S-O)/max(O,S) per element; implementation uses the global "
    "max of S/O. Gives -0.0833 vs 0.0 for S=[1,3], O=[2,2].",
)
def test_h8_mhe__matches_documented_per_element_normaliser() -> None:
    assert he.h8_mhe(S2, O2) == pytest.approx(np.mean(_h8_doc(S2, O2)))


def test_h8_mhe__zero_for_identical_inputs() -> None:
    assert he.h8_mhe(O6, O6) == pytest.approx(0.0)


def test_h8_mahe__equals_mean_absolute_h() -> None:
    assert he.h8_mahe(S6, O6) == pytest.approx(np.mean(np.abs(_h8_impl(S6, O6))))


def test_h8_mahe__nonnegative() -> None:
    assert he.h8_mahe(S6, O6) >= 0


def test_h8_rmshe__equals_root_mean_square_of_h() -> None:
    assert he.h8_rmshe(S6, O6) == pytest.approx(np.sqrt(np.mean(_h8_impl(S6, O6) ** 2)))


def test_h8_rmshe__zero_for_identical_inputs() -> None:
    assert he.h8_rmshe(O6, O6) == pytest.approx(0.0)


def test_h8_rmshe__nan_row_is_dropped_with_warning() -> None:
    s_nan = S6.copy()
    s_nan[0] = np.nan
    with pytest.warns(UserWarning):
        result = he.h8_rmshe(s_nan, O6)
    assert result == pytest.approx(he.h8_rmshe(S6[1:], O6[1:]))


# --------------------------------------------------------------------------------------------
# h10 family (log transform)
# --------------------------------------------------------------------------------------------


def test_h10_mhe__matches_implemented_log1p_difference() -> None:
    # Implementation uses log1p(S) - log1p(O), not ln(S/O) as the docstring states.
    expected = np.mean(np.log1p(S6) - np.log1p(O6))
    assert he.h10_mhe(S6, O6) == pytest.approx(expected)


@pytest.mark.xfail(
    strict=True,
    reason="Docstring says H10 = ln(S/O); implementation uses log1p(S) - log1p(O). "
    "Gives ln(3/2) mean instead of ln(2) for S=2*O.",
)
def test_h10_mhe__matches_documented_log_ratio() -> None:
    assert he.h10_mhe(S3, O3) == pytest.approx(np.log(2.0))


def test_h10_mhe__zero_for_identical_inputs() -> None:
    assert he.h10_mhe(O6, O6) == pytest.approx(0.0)


def test_h10_mhe__antisymmetric_under_swapping_sim_and_obs() -> None:
    assert he.h10_mhe(S6, O6) == pytest.approx(-he.h10_mhe(O6, S6))


def test_h10_mahe__equals_mean_absolute_log1p_difference() -> None:
    expected = np.mean(np.abs(np.log1p(S6) - np.log1p(O6)))
    assert he.h10_mahe(S6, O6) == pytest.approx(expected)


def test_h10_mahe__at_least_abs_of_mhe() -> None:
    assert he.h10_mahe(S6, O6) >= abs(he.h10_mhe(S6, O6)) - 1e-12


def test_h10_rmshe__equals_root_mean_square_log1p_difference() -> None:
    d = np.log1p(S6) - np.log1p(O6)
    assert he.h10_rmshe(S6, O6) == pytest.approx(np.sqrt(np.mean(d**2)))


def test_h10_rmshe__zero_for_identical_inputs() -> None:
    assert he.h10_rmshe(O6, O6) == pytest.approx(0.0)


def test_h10_rmshe__at_least_mahe() -> None:
    assert he.h10_rmshe(S6, O6) >= he.h10_mahe(S6, O6) - 1e-12


def test_h10_rmshe__negative_observation_removed_when_remove_neg() -> None:
    s = np.array([1.0, 2.0, 3.0])
    o = np.array([-0.5, 2.0, 3.0])
    with pytest.warns(UserWarning):
        result = he.h10_rmshe(s, o, remove_neg=True)
    assert result == pytest.approx(he.h10_rmshe(s[1:], o[1:]))


# --------------------------------------------------------------------------------------------
# male / mle / msle (log transform)
# --------------------------------------------------------------------------------------------


def test_mle__matches_implemented_log1p_difference() -> None:
    expected = np.mean(np.log1p(S6) - np.log1p(O6))
    assert he.mle(S6, O6) == pytest.approx(expected)


@pytest.mark.xfail(
    strict=True,
    reason="Docstring says MLE uses ln(S/O); implementation uses log1p(S) - log1p(O). "
    "Gives mean ln(3/2), ln(5/3), ln(7/4) instead of ln(2) for S=2*O.",
)
def test_mle__matches_documented_log_ratio() -> None:
    assert he.mle(S3, O3) == pytest.approx(np.log(2.0))


def test_mle__zero_for_identical_inputs() -> None:
    assert he.mle(O6, O6) == pytest.approx(0.0)


def test_mle__antisymmetric_under_swap() -> None:
    assert he.mle(S6, O6) == pytest.approx(-he.mle(O6, S6))


def test_mle__nan_replaced_when_replace_nan_given() -> None:
    s_nan = S6.copy()
    s_nan[2] = np.nan
    s_manual = S6.copy()
    s_manual[2] = 0.0
    with pytest.warns(UserWarning):
        result = he.mle(s_nan, O6, replace_nan=0.0)
    assert result == pytest.approx(he.mle(s_manual, O6))


def test_male__matches_implemented_mean_abs_log1p_difference() -> None:
    expected = np.mean(np.abs(np.log1p(S6) - np.log1p(O6)))
    assert he.male(S6, O6) == pytest.approx(expected)


@pytest.mark.xfail(
    strict=True,
    reason="Docstring says MALE uses |ln(S/O)|; implementation uses |log1p(S) - log1p(O)|. "
    "Gives mean ln(3/2)-type values instead of ln(2) for S=2*O.",
)
def test_male__matches_documented_abs_log_ratio() -> None:
    assert he.male(S3, O3) == pytest.approx(np.log(2.0))


def test_male__nonnegative_and_zero_for_identical() -> None:
    assert he.male(S6, O6) >= 0
    assert he.male(O6, O6) == pytest.approx(0.0)


def test_male__at_least_abs_of_mle() -> None:
    assert he.male(S6, O6) >= abs(he.mle(S6, O6)) - 1e-12


def test_msle__matches_implemented_mean_square_log1p_difference() -> None:
    expected = np.mean((np.log1p(S6) - np.log1p(O6)) ** 2)
    assert he.msle(S6, O6) == pytest.approx(expected)


@pytest.mark.xfail(
    strict=True,
    reason="Docstring says MSLE uses (ln(S/O))^2; implementation uses (log1p(S)-log1p(O))^2. "
    "Gives mean of squared ln(3/2) etc. instead of ln(2)^2 for S=2*O.",
)
def test_msle__matches_documented_squared_log_ratio() -> None:
    assert he.msle(S3, O3) == pytest.approx(np.log(2.0) ** 2)


def test_msle__zero_for_identical_inputs() -> None:
    assert he.msle(O6, O6) == pytest.approx(0.0)


def test_msle__symmetric_under_swap() -> None:
    assert he.msle(S6, O6) == pytest.approx(he.msle(O6, S6))


def test_msle__zero_observation_removed_when_remove_zero() -> None:
    s = np.array([1.0, 2.0, 3.0])
    o = np.array([0.0, 2.0, 4.0])
    with pytest.warns(UserWarning):
        result = he.msle(s, o, remove_zero=True)
    assert result == pytest.approx(he.msle(s[1:], o[1:]))


# --------------------------------------------------------------------------------------------
# mape / mapd
# --------------------------------------------------------------------------------------------


def test_mape__hand_computed_value_for_constant_ratio() -> None:
    # |S-O|/O = 1 for each element, so MAPE = 100%.
    assert he.mape(S3, O3) == pytest.approx(100.0)


def test_mape__matches_docstring_arrays() -> None:
    expected = 100.0 / O6.size * np.sum(np.abs((S6 - O6) / O6))
    assert he.mape(S6, O6) == pytest.approx(expected)


def test_mape__ten_percent_overestimate_gives_ten() -> None:
    assert he.mape(1.1 * O6, O6) == pytest.approx(10.0)


def test_mape__zero_for_identical_inputs() -> None:
    assert he.mape(O6, O6) == pytest.approx(0.0)


def test_mape__zero_observation_removed_when_remove_zero() -> None:
    s = np.array([1.0, 2.0, 3.0])
    o = np.array([0.0, 2.0, 2.0])
    with pytest.warns(UserWarning):
        result = he.mape(s, o, remove_zero=True)
    assert result == pytest.approx(he.mape(s[1:], o[1:]))


def test_mapd__hand_computed_value_for_constant_ratio() -> None:
    # sum|S-O| / sum|O| = 6 / 6 = 1.
    assert he.mapd(S3, O3) == pytest.approx(1.0)


def test_mapd__matches_docstring_example() -> None:
    # Module docstring prints 0.10526315789473682. The formula in the docstring carries a
    # 100% factor, but the function returns a fraction (see report notes).
    assert he.mapd(S6, O6) == pytest.approx(0.10526315789473682)


def test_mapd__zero_for_identical_inputs() -> None:
    assert he.mapd(O6, O6) == pytest.approx(0.0)


def test_mapd__scales_with_absolute_error() -> None:
    assert he.mapd(2.0 * O6, O6) == pytest.approx(1.0)


def test_mapd__mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        he.mapd(S6, O6[:-1])


# --------------------------------------------------------------------------------------------
# mean_var
# --------------------------------------------------------------------------------------------


def test_mean_var__matches_implemented_variance_of_log1p_difference() -> None:
    expected = np.var(np.log1p(O6) - np.log1p(S6))
    assert he.mean_var(S6, O6) == pytest.approx(expected)


@pytest.mark.xfail(
    strict=True,
    reason="Docstring says var(ln O) - var(ln S); implementation returns variance of "
    "log1p(O) - log1p(S). A constant sim/obs ratio gives 0 by the docstring but not in code.",
)
def test_mean_var__constant_ratio_gives_zero_as_documented() -> None:
    assert he.mean_var(S3, O3) == pytest.approx(0.0, abs=1e-12)


def test_mean_var__zero_for_identical_inputs() -> None:
    assert he.mean_var(O6, O6) == pytest.approx(0.0)


def test_mean_var__symmetric_under_swap() -> None:
    assert he.mean_var(S6, O6) == pytest.approx(he.mean_var(O6, S6))


def test_mean_var__nonnegative() -> None:
    assert he.mean_var(S6, O6) >= 0


def test_mean_var__nan_row_removed_with_warning() -> None:
    s_nan = S6.copy()
    s_nan[3] = np.nan
    with pytest.warns(UserWarning):
        result = he.mean_var(s_nan, O6)
    assert result == pytest.approx(he.mean_var(np.delete(S6, 3), np.delete(O6, 3)))


# --------------------------------------------------------------------------------------------
# nse
# --------------------------------------------------------------------------------------------


def test_nse__hand_computed_value_for_constant_ratio() -> None:
    # sum (S-O)^2 = 14, sum (O-mean O)^2 = 2, so NSE = 1 - 7 = -6.
    assert he.nse(S3, O3) == pytest.approx(-6.0)


def test_nse__perfect_simulation_gives_one() -> None:
    assert he.nse(O6, O6) == pytest.approx(1.0)


def test_nse__predicting_observed_mean_gives_zero() -> None:
    sim = np.full(O6.size, O6.mean())
    assert he.nse(sim, O6) == pytest.approx(0.0, abs=1e-12)


def test_nse__matches_formula_on_docstring_arrays() -> None:
    expected = 1 - np.sum((S6 - O6) ** 2) / np.sum((O6 - O6.mean()) ** 2)
    assert he.nse(S6, O6) == pytest.approx(expected)


def test_nse__replace_nan_matches_manual_replacement() -> None:
    s_nan = S6.copy()
    s_nan[4] = np.nan
    s_manual = S6.copy()
    s_manual[4] = 0.0
    with pytest.warns(UserWarning):
        result = he.nse(s_nan, O6, replace_nan=0.0)
    assert result == pytest.approx(he.nse(s_manual, O6))


def test_nse__mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        he.nse(S6, O6[:-1])


# --------------------------------------------------------------------------------------------
# pearson_r
# --------------------------------------------------------------------------------------------


def test_pearson_r__matches_numpy_corrcoef() -> None:
    assert he.pearson_r(S6, O6) == pytest.approx(np.corrcoef(S6, O6)[0, 1])


def test_pearson_r__perfect_linear_relation_gives_one() -> None:
    assert he.pearson_r(S3, O3) == pytest.approx(1.0)


def test_pearson_r__negated_sim_gives_minus_one() -> None:
    assert he.pearson_r(-S3, O3) == pytest.approx(-1.0)


def test_pearson_r__invariant_to_positive_affine_transform() -> None:
    assert he.pearson_r(3.0 * S6 - 2.0, O6) == pytest.approx(he.pearson_r(S6, O6))


def test_pearson_r__zero_variance_raises_or_returns_nan() -> None:
    # Constant sim has zero variance: result is undefined, must not be a finite correlation.
    with np.errstate(divide="ignore", invalid="ignore"):
        result = he.pearson_r(np.ones(4), np.array([1.0, 2.0, 3.0, 4.0]))
    assert not np.isfinite(result)


def test_pearson_r__mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        he.pearson_r(S6, O6[:-1])


# --------------------------------------------------------------------------------------------
# rmse
# --------------------------------------------------------------------------------------------


def test_rmse__hand_computed_value() -> None:
    # errors 1, 2, 3 -> mean square 14/3
    assert he.rmse(S3, O3) == pytest.approx(np.sqrt(14.0 / 3.0))


def test_rmse__zero_for_identical_inputs() -> None:
    assert he.rmse(O6, O6) == pytest.approx(0.0)


def test_rmse__symmetric_under_swap() -> None:
    assert he.rmse(S6, O6) == pytest.approx(he.rmse(O6, S6))


def test_rmse__nan_row_removed_with_warning() -> None:
    s_nan = S6.copy()
    s_nan[1] = np.nan
    with pytest.warns(UserWarning):
        result = he.rmse(s_nan, O6)
    assert result == pytest.approx(he.rmse(np.delete(S6, 1), np.delete(O6, 1)))


def test_rmse__negative_values_kept_by_default() -> None:
    s = np.array([-1.0, 2.0])
    o = np.array([1.0, 2.0])
    assert he.rmse(s, o) == pytest.approx(np.sqrt(2.0))


@pytest.mark.xfail(
    strict=True,
    reason="util.treat_values gates the inf branch on replace_nan, so replace_inf alone is "
    "ignored and the inf row is dropped instead of replaced.",
)
def test_rmse__replace_inf_is_applied() -> None:
    # Expected: replacing inf with 0 in sim should give the same result as the explicit array.
    s_inf = np.array([1.0, np.inf, 3.0])
    o = np.array([1.0, 2.0, 3.0])
    with pytest.warns(UserWarning):
        result = he.rmse(s_inf, o, replace_inf=0.0)
    assert result == pytest.approx(he.rmse(np.array([1.0, 0.0, 3.0]), o))


def test_rmse__mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        he.rmse(S6, O6[:-1])
