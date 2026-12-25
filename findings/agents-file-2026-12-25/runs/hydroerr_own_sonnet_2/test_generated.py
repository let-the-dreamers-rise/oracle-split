"""Unit tests for a selection of metrics in HydroErr.HydroErr.

Tests marked ``xfail`` assert what the function's docstring says, where the code does
something else. They are strict: once code or docstring is reconciled, revisit them.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import HydroErr.HydroErr as he

SIM = np.array([2.0, 4.0, 3.0, 8.0])
OBS = np.array([1.0, 5.0, 3.0, 6.0])


def assert_drops_nan_rows(metric: Callable[..., Any]) -> None:
    """A NaN in either array removes that row from both, with a warning."""
    sim = np.concatenate([SIM, [np.nan, 7.0]])
    obs = np.concatenate([OBS, [7.0, np.nan]])
    with pytest.warns(UserWarning, match="NaN"):
        value = metric(sim, obs)
    assert value == pytest.approx(metric(SIM, OBS))


def documented(reason: str) -> pytest.MarkDecorator:
    """Mark a known disagreement between a docstring and its code."""
    return pytest.mark.xfail(reason=reason, strict=True, raises=AssertionError)


def test_acc__is_antisymmetric_when_simulation_is_mirrored() -> None:
    assert he.acc(-SIM, OBS) == pytest.approx(-he.acc(SIM, OBS))


def test_acc__ignores_shift_and_positive_scale() -> None:
    assert he.acc(3 * SIM + 10, OBS) == pytest.approx(he.acc(SIM, OBS))


def test_acc__is_zero_for_uncorrelated_anomalies() -> None:
    assert he.acc(
        np.array([1.0, -1.0, -1.0, 1.0]), np.array([1.0, 2.0, 3.0, 4.0])
    ) == pytest.approx(0)


@documented(
    "docstring: 1 is perfect correlation; code returns (n-1)/n (ddof=1 std, divided by n)"
)
def test_acc__is_one_for_a_perfect_simulation() -> None:
    assert he.acc(OBS, OBS) == pytest.approx(1)


def test_acc__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.acc)


def test_acc__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.acc(SIM, OBS[:-1])


def test_h1_mhe__matches_hand_computed_value() -> None:
    # relative errors: 1, -1/5, 0, 1/3
    assert he.h1_mhe(SIM, OBS) == pytest.approx((1 - 0.2 + 0 + 1 / 3) / 4)


def test_h1_mhe__is_zero_for_a_perfect_simulation() -> None:
    assert he.h1_mhe(OBS, OBS) == 0


def test_h1_mhe__lets_opposite_errors_cancel() -> None:
    assert he.h1_mhe(np.array([3.0, 2.0]), np.array([2.0, 4.0])) == pytest.approx(0)


def test_h1_mhe__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.h1_mhe)


def test_h1_mhe__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.h1_mhe(SIM, OBS[:-1])


def test_h7_mhe__is_zero_for_a_perfect_simulation() -> None:
    assert he.h7_mhe(OBS, OBS) == pytest.approx(0)


def test_h7_mhe__does_not_depend_on_the_data_units() -> None:
    assert he.h7_mhe(10 * SIM, 10 * OBS) == pytest.approx(he.h7_mhe(SIM, OBS))


def test_h7_mhe__is_positive_when_always_overpredicting() -> None:
    assert he.h7_mhe(OBS + 1, OBS) > 0


@documented(
    "docstring divides each error by min(O_i, S_i); code divides S_i/O_i - 1 by the min of all S/O ratios"
)
def test_h7_mhe__matches_the_documented_formula() -> None:
    assert he.h7_mhe(np.array([2.0, 2.0]), np.array([1.0, 4.0])) == pytest.approx(0)


def test_h7_mhe__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.h7_mhe)


def test_h7_mhe__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.h7_mhe(SIM, OBS[:-1])


def test_h7_mahe__is_zero_for_a_perfect_simulation() -> None:
    assert he.h7_mahe(OBS, OBS) == pytest.approx(0)


def test_h7_mahe__does_not_depend_on_the_data_units() -> None:
    assert he.h7_mahe(10 * SIM, 10 * OBS) == pytest.approx(he.h7_mahe(SIM, OBS))


def test_h7_mahe__is_positive_when_underpredicting() -> None:
    assert he.h7_mahe(OBS / 2, OBS) > 0


@documented(
    "docstring divides each error by min(O_i, S_i); code divides S_i/O_i - 1 by the min of all S/O ratios"
)
def test_h7_mahe__matches_the_documented_formula() -> None:
    assert he.h7_mahe(np.array([2.0, 2.0]), np.array([1.0, 4.0])) == pytest.approx(1)


def test_h7_mahe__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.h7_mahe)


def test_h7_mahe__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.h7_mahe(SIM, OBS[:-1])


def test_h7_rmshe__is_zero_for_a_perfect_simulation() -> None:
    assert he.h7_rmshe(OBS, OBS) == pytest.approx(0)


def test_h7_rmshe__does_not_depend_on_the_data_units() -> None:
    assert he.h7_rmshe(10 * SIM, 10 * OBS) == pytest.approx(he.h7_rmshe(SIM, OBS))


def test_h7_rmshe__is_positive_when_underpredicting() -> None:
    assert he.h7_rmshe(OBS / 2, OBS) > 0


@documented(
    "docstring divides each error by min(O_i, S_i); code divides S_i/O_i - 1 by the min of all S/O ratios"
)
def test_h7_rmshe__matches_the_documented_formula() -> None:
    assert he.h7_rmshe(np.array([2.0, 2.0]), np.array([1.0, 4.0])) == pytest.approx(1)


def test_h7_rmshe__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.h7_rmshe)


def test_h7_rmshe__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.h7_rmshe(SIM, OBS[:-1])


def test_h8_mhe__is_zero_for_a_perfect_simulation() -> None:
    assert he.h8_mhe(OBS, OBS) == pytest.approx(0)


def test_h8_mhe__does_not_depend_on_the_data_units() -> None:
    assert he.h8_mhe(10 * SIM, 10 * OBS) == pytest.approx(he.h8_mhe(SIM, OBS))


def test_h8_mhe__is_positive_when_always_overpredicting() -> None:
    assert he.h8_mhe(OBS + 1, OBS) > 0


@documented(
    "docstring divides each error by max(O_i, S_i); code divides S_i/O_i - 1 by the max of all S/O ratios"
)
def test_h8_mhe__matches_the_documented_formula() -> None:
    assert he.h8_mhe(np.array([2.0, 2.0]), np.array([1.0, 4.0])) == pytest.approx(0)


def test_h8_mhe__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.h8_mhe)


def test_h8_mhe__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.h8_mhe(SIM, OBS[:-1])


def test_h8_mahe__is_zero_for_a_perfect_simulation() -> None:
    assert he.h8_mahe(OBS, OBS) == pytest.approx(0)


def test_h8_mahe__does_not_depend_on_the_data_units() -> None:
    assert he.h8_mahe(10 * SIM, 10 * OBS) == pytest.approx(he.h8_mahe(SIM, OBS))


def test_h8_mahe__is_positive_when_underpredicting() -> None:
    assert he.h8_mahe(OBS / 2, OBS) > 0


@documented(
    "docstring divides each error by max(O_i, S_i); code divides S_i/O_i - 1 by the max of all S/O ratios"
)
def test_h8_mahe__matches_the_documented_formula() -> None:
    assert he.h8_mahe(np.array([2.0, 2.0]), np.array([1.0, 4.0])) == pytest.approx(0.5)


def test_h8_mahe__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.h8_mahe)


def test_h8_mahe__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.h8_mahe(SIM, OBS[:-1])


def test_h8_rmshe__is_zero_for_a_perfect_simulation() -> None:
    assert he.h8_rmshe(OBS, OBS) == pytest.approx(0)


def test_h8_rmshe__does_not_depend_on_the_data_units() -> None:
    assert he.h8_rmshe(10 * SIM, 10 * OBS) == pytest.approx(he.h8_rmshe(SIM, OBS))


def test_h8_rmshe__is_positive_when_underpredicting() -> None:
    assert he.h8_rmshe(OBS / 2, OBS) > 0


@documented(
    "docstring divides each error by max(O_i, S_i); code divides S_i/O_i - 1 by the max of all S/O ratios"
)
def test_h8_rmshe__matches_the_documented_formula() -> None:
    assert he.h8_rmshe(np.array([2.0, 2.0]), np.array([1.0, 4.0])) == pytest.approx(0.5)


def test_h8_rmshe__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.h8_rmshe)


def test_h8_rmshe__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.h8_rmshe(SIM, OBS[:-1])


def test_h10_mhe__is_zero_for_a_perfect_simulation() -> None:
    assert he.h10_mhe(OBS, OBS) == 0


def test_h10_mhe__changes_sign_when_arrays_are_swapped() -> None:
    assert he.h10_mhe(OBS, SIM) == pytest.approx(-he.h10_mhe(SIM, OBS))


def test_h10_mhe__is_positive_when_always_overpredicting() -> None:
    assert he.h10_mhe(OBS + 1, OBS) > 0


@documented("docstring uses ln(S/O); code uses ln(1+S) - ln(1+O)")
def test_h10_mhe__matches_the_documented_formula() -> None:
    assert he.h10_mhe(np.array([2.0, 4.0]), np.array([1.0, 2.0])) == pytest.approx(
        np.log(2)
    )


def test_h10_mhe__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.h10_mhe)


def test_h10_mhe__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.h10_mhe(SIM, OBS[:-1])


def test_h10_mahe__is_zero_for_a_perfect_simulation() -> None:
    assert he.h10_mahe(OBS, OBS) == 0


def test_h10_mahe__is_unchanged_when_arrays_are_swapped() -> None:
    assert he.h10_mahe(OBS, SIM) == pytest.approx(he.h10_mahe(SIM, OBS))


def test_h10_mahe__grows_with_the_size_of_the_error() -> None:
    assert he.h10_mahe(OBS + 2, OBS) > he.h10_mahe(OBS + 1, OBS) > 0


@documented("docstring uses ln(S/O); code uses ln(1+S) - ln(1+O)")
def test_h10_mahe__matches_the_documented_formula() -> None:
    assert he.h10_mahe(np.array([2.0, 4.0]), np.array([1.0, 2.0])) == pytest.approx(
        np.log(2)
    )


def test_h10_mahe__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.h10_mahe)


def test_h10_mahe__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.h10_mahe(SIM, OBS[:-1])


def test_h10_rmshe__is_zero_for_a_perfect_simulation() -> None:
    assert he.h10_rmshe(OBS, OBS) == 0


def test_h10_rmshe__is_unchanged_when_arrays_are_swapped() -> None:
    assert he.h10_rmshe(OBS, SIM) == pytest.approx(he.h10_rmshe(SIM, OBS))


def test_h10_rmshe__grows_with_the_size_of_the_error() -> None:
    assert he.h10_rmshe(OBS + 2, OBS) > he.h10_rmshe(OBS + 1, OBS) > 0


@documented("docstring uses ln(S/O); code uses ln(1+S) - ln(1+O)")
def test_h10_rmshe__matches_the_documented_formula() -> None:
    assert he.h10_rmshe(np.array([2.0, 4.0]), np.array([1.0, 2.0])) == pytest.approx(
        np.log(2)
    )


def test_h10_rmshe__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.h10_rmshe)


def test_h10_rmshe__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.h10_rmshe(SIM, OBS[:-1])


def test_mle__is_zero_for_a_perfect_simulation() -> None:
    assert he.mle(OBS, OBS) == 0


def test_mle__changes_sign_when_arrays_are_swapped() -> None:
    assert he.mle(OBS, SIM) == pytest.approx(-he.mle(SIM, OBS))


def test_mle__is_positive_when_always_overpredicting() -> None:
    assert he.mle(OBS + 1, OBS) > 0


@documented("docstring uses ln(S/O); code uses ln(1+S) - ln(1+O)")
def test_mle__matches_the_documented_formula() -> None:
    assert he.mle(np.array([2.0, 4.0]), np.array([1.0, 2.0])) == pytest.approx(
        np.log(2)
    )


def test_mle__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.mle)


def test_mle__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.mle(SIM, OBS[:-1])


def test_male__is_zero_for_a_perfect_simulation() -> None:
    assert he.male(OBS, OBS) == 0


def test_male__is_unchanged_when_arrays_are_swapped() -> None:
    assert he.male(OBS, SIM) == pytest.approx(he.male(SIM, OBS))


def test_male__grows_with_the_size_of_the_error() -> None:
    assert he.male(OBS + 2, OBS) > he.male(OBS + 1, OBS) > 0


@documented("docstring uses ln(S/O); code uses ln(1+S) - ln(1+O)")
def test_male__matches_the_documented_formula() -> None:
    assert he.male(np.array([2.0, 4.0]), np.array([1.0, 2.0])) == pytest.approx(
        np.log(2)
    )


def test_male__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.male)


def test_male__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.male(SIM, OBS[:-1])


def test_msle__is_zero_for_a_perfect_simulation() -> None:
    assert he.msle(OBS, OBS) == 0


def test_msle__is_unchanged_when_arrays_are_swapped() -> None:
    assert he.msle(OBS, SIM) == pytest.approx(he.msle(SIM, OBS))


def test_msle__grows_with_the_size_of_the_error() -> None:
    assert he.msle(OBS + 2, OBS) > he.msle(OBS + 1, OBS) > 0


@documented("docstring uses ln(S/O); code uses ln(1+S) - ln(1+O)")
def test_msle__matches_the_documented_formula() -> None:
    assert he.msle(np.array([2.0, 4.0]), np.array([1.0, 2.0])) == pytest.approx(
        np.log(2) ** 2
    )


def test_msle__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.msle)


def test_msle__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.msle(SIM, OBS[:-1])


def test_male__does_not_let_opposite_errors_cancel() -> None:
    assert he.male(np.array([3.0, 1.0]), np.array([1.0, 3.0])) > 0


def test_msle__equals_male_squared_for_identical_errors() -> None:
    sim, obs = np.array([3.0, 3.0]), np.array([1.0, 1.0])
    assert he.msle(sim, obs) == pytest.approx(he.male(sim, obs) ** 2)


def test_mapd__is_zero_for_a_perfect_simulation() -> None:
    assert he.mapd(OBS, OBS) == 0


def test_mapd__is_proportional_to_the_size_of_the_error() -> None:
    assert he.mapd(OBS + 2, OBS) == pytest.approx(2 * he.mapd(OBS + 1, OBS))


def test_mapd__does_not_depend_on_the_data_units() -> None:
    assert he.mapd(10 * SIM, 10 * OBS) == pytest.approx(he.mapd(SIM, OBS))


@documented("docstring formula has a factor of 100%; code returns the bare fraction")
def test_mapd__is_reported_as_a_percentage() -> None:
    # total absolute error 4, total observed 15
    assert he.mapd(SIM, OBS) == pytest.approx(100 * 4 / 15)


def test_mapd__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.mapd)


def test_mapd__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.mapd(SIM, OBS[:-1])


def test_mape__matches_hand_computed_percentage() -> None:
    assert he.mape(SIM, OBS) == pytest.approx(100 * (1 + 0.2 + 0 + 1 / 3) / 4)


def test_mape__is_zero_for_a_perfect_simulation() -> None:
    assert he.mape(OBS, OBS) == 0


def test_mape__uses_the_magnitude_of_negative_observations() -> None:
    assert he.mape(np.array([-3.0]), np.array([-2.0])) == pytest.approx(50)


def test_mape__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.mape)


def test_mape__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.mape(SIM, OBS[:-1])


def test_mean_var__is_zero_for_a_perfect_simulation() -> None:
    assert he.mean_var(OBS, OBS) == 0


def test_mean_var__is_zero_for_a_single_pair() -> None:
    assert he.mean_var(np.array([5.0]), np.array([2.0])) == 0


def test_mean_var__ignores_the_order_of_the_pairs() -> None:
    assert he.mean_var(SIM[::-1], OBS[::-1]) == pytest.approx(he.mean_var(SIM, OBS))


@documented("docstring: var(ln O) - var(ln S); code: var(ln(1+O) - ln(1+S))")
def test_mean_var__matches_the_documented_formula() -> None:
    # var(ln O) is 0.25 and var(ln S) is 0
    assert he.mean_var(np.array([1.0, 1.0]), np.array([1.0, np.e])) == pytest.approx(
        0.25
    )


def test_mean_var__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.mean_var)


def test_mean_var__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.mean_var(SIM, OBS[:-1])


def test_nse__matches_hand_computed_value() -> None:
    # squared errors sum to 6; observed deviations from 3.75 squared sum to 14.75
    assert he.nse(SIM, OBS) == pytest.approx(1 - 6 / 14.75)


def test_nse__is_one_for_a_perfect_simulation() -> None:
    assert he.nse(OBS, OBS) == 1


def test_nse__is_zero_when_predicting_the_observed_mean() -> None:
    assert he.nse(np.full(4, OBS.mean()), OBS) == pytest.approx(0)


def test_nse__is_negative_when_worse_than_the_observed_mean() -> None:
    assert he.nse(-OBS, OBS) < 0


def test_nse__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.nse)


def test_nse__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.nse(SIM, OBS[:-1])


def test_pearson_r__matches_numpy_corrcoef() -> None:
    assert he.pearson_r(SIM, OBS) == pytest.approx(np.corrcoef(SIM, OBS)[0, 1])


def test_pearson_r__is_one_for_a_positive_linear_relation() -> None:
    assert he.pearson_r(2 * OBS + 3, OBS) == pytest.approx(1)


def test_pearson_r__is_minus_one_for_a_negative_linear_relation() -> None:
    assert he.pearson_r(-2 * OBS + 3, OBS) == pytest.approx(-1)


def test_pearson_r__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.pearson_r)


def test_pearson_r__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.pearson_r(SIM, OBS[:-1])


def test_rmse__matches_hand_computed_value() -> None:
    assert he.rmse(SIM, OBS) == pytest.approx(np.sqrt(6 / 4))


def test_rmse__is_zero_for_a_perfect_simulation() -> None:
    assert he.rmse(OBS, OBS) == 0


def test_rmse__scales_with_the_data_units() -> None:
    assert he.rmse(10 * SIM, 10 * OBS) == pytest.approx(10 * he.rmse(SIM, OBS))


def test_rmse__accepts_plain_lists() -> None:
    assert he.rmse([3.0, 3.0], [1.0, 1.0]) == pytest.approx(2)


def test_rmse__drops_rows_containing_nan() -> None:
    assert_drops_nan_rows(he.rmse)


def test_rmse__rejects_arrays_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.rmse(SIM, OBS[:-1])
