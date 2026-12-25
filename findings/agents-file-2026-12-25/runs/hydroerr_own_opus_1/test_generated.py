"""Unit tests for a subset of the metrics in HydroErr.HydroErr.

Expected values are worked out by hand from small inputs, or copied from the docstring examples.
Tests marked ``xfail`` state what the documentation promises where the code does something else.
They are strict, so they will flag themselves once the code (or the documentation) is corrected.
"""

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import HydroErr.HydroErr as he

Metric = Callable[..., np.floating[Any]]

# Data used by the docstring examples. mle, male and msle use a slightly different observed array.
DOC_SIM = np.array([5, 7, 9, 2, 4.5, 6.7])
DOC_OBS = np.array([4.7, 6, 10, 2.5, 4, 7])
DOC_OBS_LOG = np.array([4.7, 6, 10, 2.5, 4, 6.8])

# Clean rows to which the helpers below append rows that need treatment.
SIM = [5.0, 7.0, 9.0, 2.0]
OBS = [4.0, 6.0, 10.0, 3.0]

# Log errors of exactly +1 and -2 (the log metrics take the log of one plus each value).
LOG_SIM = [np.e - 1, 0.0]
LOG_OBS = [0.0, np.e**2 - 1]


def assert_handles_missing_values(metric: Metric) -> None:
    """Check that NaN and Inf rows are dropped by default and replaced when values are given."""
    clean = metric(SIM, OBS)

    with pytest.warns(UserWarning, match=r"Row\(s\) \[4 5\] contained NaN"):
        assert metric([*SIM, np.nan, 8.0], [*OBS, 8.0, np.nan]) == pytest.approx(clean)
    with pytest.warns(UserWarning, match=r"Row\(s\) \[4 5\] contained Inf"):
        assert metric([*SIM, np.inf, 8.0], [*OBS, 8.0, -np.inf]) == pytest.approx(clean)

    filled = metric([*SIM, 1.0, 12.0], [*OBS, 8.0, 5.0])
    with pytest.warns(UserWarning, match="have been replaced"):
        replaced = metric(
            [*SIM, np.nan, np.inf], [*OBS, 8.0, 5.0], replace_nan=1.0, replace_inf=12.0
        )
    assert replaced == pytest.approx(filled)


def assert_filters_zero_and_negative(metric: Metric) -> None:
    """Check that zero and negative rows are kept by default and dropped only by their own flag."""
    clean = metric(SIM, OBS)

    with pytest.warns(UserWarning, match=r"Row\(s\) \[4 5\] contained zero"):
        no_zero = metric([*SIM, 0.0, 5.0], [*OBS, 5.0, 0.0], remove_zero=True)
    assert no_zero == pytest.approx(clean)

    with pytest.warns(UserWarning, match=r"Row\(s\) \[4 5\] contained negative"):
        no_negative = metric([*SIM, -0.5, 5.0], [*OBS, 5.0, -0.5], remove_neg=True)
    assert no_negative == pytest.approx(clean)

    # Without the flags the rows count towards the result and nothing is reported. The h7 metrics
    # divide by zero here, which is expected, so only the row removal warnings are errors.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        assert metric([*SIM, 0.0], [*OBS, 5.0]) != pytest.approx(clean)
        assert metric([*SIM, -0.5], [*OBS, 5.0]) != pytest.approx(clean)


# acc


def test_acc__docstring_example() -> None:
    assert he.acc(DOC_SIM, DOC_OBS) == pytest.approx(0.8008994694029383)


def test_acc__zero_for_uncorrelated_anomalies() -> None:
    assert he.acc([1, 2, 3], [1, 0, 1]) == pytest.approx(0)


def test_acc__sign_flips_when_one_series_is_inverted() -> None:
    assert he.acc(-DOC_SIM, DOC_OBS) == pytest.approx(-0.8008994694029383)


def test_acc__ignores_offset_and_scale() -> None:
    assert he.acc(3 * DOC_SIM + 10, DOC_OBS) == pytest.approx(he.acc(DOC_SIM, DOC_OBS))


@pytest.mark.xfail(
    strict=True,
    reason="acc divides by n but uses ddof=1 deviations, so its maximum is (n - 1) / n",
)
def test_acc__one_for_perfect_correlation() -> None:
    assert he.acc([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1)


def test_acc__missing_values() -> None:
    assert_handles_missing_values(he.acc)


def test_acc__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.acc)


# h1_mhe


def test_h1_mhe__docstring_example() -> None:
    assert he.h1_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.002106551840594386)


def test_h1_mhe__averages_signed_relative_errors() -> None:
    # Relative errors: +1 and -0.75
    assert he.h1_mhe([4, 1], [2, 4]) == pytest.approx(0.125)


def test_h1_mhe__is_relative_to_the_observed_value() -> None:
    assert he.h1_mhe([4], [2]) == pytest.approx(1)
    assert he.h1_mhe([2], [4]) == pytest.approx(-0.5)


def test_h1_mhe__opposite_errors_cancel() -> None:
    assert he.h1_mhe([1, 6], [2, 4]) == pytest.approx(0)


def test_h1_mhe__missing_values() -> None:
    assert_handles_missing_values(he.h1_mhe)


def test_h1_mhe__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.h1_mhe)


# h10_mahe


def test_h10_mahe__docstring_example() -> None:
    assert he.h10_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.094636, abs=5e-7)


def test_h10_mahe__averages_error_magnitudes() -> None:
    assert he.h10_mahe(LOG_SIM, LOG_OBS) == pytest.approx(1.5)


def test_h10_mahe__zero_for_identical_series() -> None:
    assert he.h10_mahe(OBS, OBS) == 0


def test_h10_mahe__symmetric_in_its_arguments() -> None:
    assert he.h10_mahe(DOC_OBS, DOC_SIM) == pytest.approx(he.h10_mahe(DOC_SIM, DOC_OBS))


def test_h10_mahe__missing_values() -> None:
    assert_handles_missing_values(he.h10_mahe)


def test_h10_mahe__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.h10_mahe)


# h10_mhe


def test_h10_mhe__docstring_example() -> None:
    assert he.h10_mhe(DOC_SIM, DOC_OBS) == pytest.approx(-0.0012578676058971154)


def test_h10_mhe__averages_signed_errors() -> None:
    assert he.h10_mhe(LOG_SIM, LOG_OBS) == pytest.approx(-0.5)


def test_h10_mhe__zero_for_identical_series() -> None:
    assert he.h10_mhe(OBS, OBS) == 0


def test_h10_mhe__swapping_arguments_flips_the_sign() -> None:
    assert he.h10_mhe(LOG_OBS, LOG_SIM) == pytest.approx(0.5)


def test_h10_mhe__missing_values() -> None:
    assert_handles_missing_values(he.h10_mhe)


def test_h10_mhe__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.h10_mhe)


# h10_rmshe


def test_h10_rmshe__docstring_example() -> None:
    assert he.h10_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.103161, abs=5e-7)


def test_h10_rmshe__root_of_mean_squared_errors() -> None:
    assert he.h10_rmshe(LOG_SIM, LOG_OBS) == pytest.approx(np.sqrt(2.5))


def test_h10_rmshe__zero_for_identical_series() -> None:
    assert he.h10_rmshe(OBS, OBS) == 0


def test_h10_rmshe__missing_values() -> None:
    assert_handles_missing_values(he.h10_rmshe)


def test_h10_rmshe__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.h10_rmshe)


# h7_* and h8_*
#
# The documentation divides each error by min(O_i, S_i) or max(O_i, S_i), row by row. The code
# divides every row by the smallest or largest S/O ratio of the whole series. The two agree when
# every row but one matches exactly, so the passing tests use such data and the xfail tests use
# one row that is too high and one that is too low.

ROW_WISE_REASON = "the code normalises by the extreme S/O ratio of the series, not row by row"


# h7_mahe


def test_h7_mahe__underestimate_is_relative_to_simulated() -> None:
    # Errors: |1 - 2| / 1, 0 and 0
    assert he.h7_mahe([1, 3, 4], [2, 3, 4]) == pytest.approx(1 / 3)


def test_h7_mahe__overestimate_is_relative_to_observed() -> None:
    # Errors: |8 - 2| / 2 and 0
    assert he.h7_mahe([8, 3], [2, 3]) == pytest.approx(1.5)


def test_h7_mahe__zero_for_identical_series() -> None:
    assert he.h7_mahe(OBS, OBS) == 0


@pytest.mark.xfail(strict=True, reason=ROW_WISE_REASON)
def test_h7_mahe__each_row_uses_its_own_minimum() -> None:
    assert he.h7_mahe([4, 1], [2, 2]) == pytest.approx(1)


def test_h7_mahe__missing_values() -> None:
    assert_handles_missing_values(he.h7_mahe)


def test_h7_mahe__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.h7_mahe)


# h7_mhe


def test_h7_mhe__underestimate_is_negative() -> None:
    assert he.h7_mhe([1, 3, 4], [2, 3, 4]) == pytest.approx(-1 / 3)


def test_h7_mhe__overestimate_is_positive() -> None:
    assert he.h7_mhe([8, 3], [2, 3]) == pytest.approx(1.5)


def test_h7_mhe__zero_for_identical_series() -> None:
    assert he.h7_mhe(OBS, OBS) == 0


@pytest.mark.xfail(strict=True, reason=ROW_WISE_REASON)
def test_h7_mhe__doubling_and_halving_cancel() -> None:
    assert he.h7_mhe([4, 1], [2, 2]) == pytest.approx(0)


def test_h7_mhe__missing_values() -> None:
    assert_handles_missing_values(he.h7_mhe)


def test_h7_mhe__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.h7_mhe)


# h7_rmshe


def test_h7_rmshe__root_of_mean_squared_errors() -> None:
    # Errors: 1.5 / 0.5 = 3 and 0, so the mean of the squares is 4.5
    assert he.h7_rmshe([2, 3], [0.5, 3]) == pytest.approx(np.sqrt(4.5))


def test_h7_rmshe__underestimate_is_relative_to_simulated() -> None:
    assert he.h7_rmshe([1, 3, 4], [2, 3, 4]) == pytest.approx(np.sqrt(1 / 3))


def test_h7_rmshe__zero_for_identical_series() -> None:
    assert he.h7_rmshe(OBS, OBS) == 0


@pytest.mark.xfail(strict=True, reason=ROW_WISE_REASON)
def test_h7_rmshe__each_row_uses_its_own_minimum() -> None:
    assert he.h7_rmshe([4, 1], [2, 2]) == pytest.approx(1)


def test_h7_rmshe__missing_values() -> None:
    assert_handles_missing_values(he.h7_rmshe)


def test_h7_rmshe__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.h7_rmshe)


# h8_mahe


def test_h8_mahe__underestimate_is_relative_to_observed() -> None:
    # Errors: |1 - 2| / 2, 0 and 0
    assert he.h8_mahe([1, 3, 4], [2, 3, 4]) == pytest.approx(0.5 / 3)


def test_h8_mahe__overestimate_is_relative_to_simulated() -> None:
    # Errors: |8 - 2| / 8 and 0
    assert he.h8_mahe([8, 3], [2, 3]) == pytest.approx(0.375)


def test_h8_mahe__zero_for_identical_series() -> None:
    assert he.h8_mahe(OBS, OBS) == 0


@pytest.mark.xfail(strict=True, reason=ROW_WISE_REASON)
def test_h8_mahe__each_row_uses_its_own_maximum() -> None:
    assert he.h8_mahe([4, 1], [2, 2]) == pytest.approx(0.5)


def test_h8_mahe__missing_values() -> None:
    assert_handles_missing_values(he.h8_mahe)


def test_h8_mahe__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.h8_mahe)


# h8_mhe


def test_h8_mhe__underestimate_is_negative() -> None:
    assert he.h8_mhe([1, 3, 4], [2, 3, 4]) == pytest.approx(-0.5 / 3)


def test_h8_mhe__overestimate_is_positive() -> None:
    assert he.h8_mhe([8, 3], [2, 3]) == pytest.approx(0.375)


def test_h8_mhe__zero_for_identical_series() -> None:
    assert he.h8_mhe(OBS, OBS) == 0


@pytest.mark.xfail(strict=True, reason=ROW_WISE_REASON)
def test_h8_mhe__doubling_and_halving_cancel() -> None:
    assert he.h8_mhe([4, 1], [2, 2]) == pytest.approx(0)


def test_h8_mhe__missing_values() -> None:
    assert_handles_missing_values(he.h8_mhe)


def test_h8_mhe__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.h8_mhe)


# h8_rmshe


def test_h8_rmshe__root_of_mean_squared_errors() -> None:
    # Errors: 6 / 8 = 0.75 and 0
    assert he.h8_rmshe([8, 3], [2, 3]) == pytest.approx(np.sqrt(0.75**2 / 2))


def test_h8_rmshe__underestimate_is_relative_to_observed() -> None:
    assert he.h8_rmshe([1, 3, 4], [2, 3, 4]) == pytest.approx(np.sqrt(0.5**2 / 3))


def test_h8_rmshe__zero_for_identical_series() -> None:
    assert he.h8_rmshe(OBS, OBS) == 0


@pytest.mark.xfail(strict=True, reason=ROW_WISE_REASON)
def test_h8_rmshe__each_row_uses_its_own_maximum() -> None:
    assert he.h8_rmshe([4, 1], [2, 2]) == pytest.approx(0.5)


def test_h8_rmshe__missing_values() -> None:
    assert_handles_missing_values(he.h8_rmshe)


def test_h8_rmshe__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.h8_rmshe)


# male


def test_male__docstring_example() -> None:
    assert he.male(DOC_SIM, DOC_OBS_LOG) == pytest.approx(0.090417, abs=5e-7)


def test_male__averages_error_magnitudes() -> None:
    assert he.male(LOG_SIM, LOG_OBS) == pytest.approx(1.5)


def test_male__zero_for_identical_series() -> None:
    assert he.male(OBS, OBS) == 0


def test_male__symmetric_in_its_arguments() -> None:
    assert he.male(DOC_OBS, DOC_SIM) == pytest.approx(he.male(DOC_SIM, DOC_OBS))


def test_male__missing_values() -> None:
    assert_handles_missing_values(he.male)


def test_male__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.male)


# mapd


def test_mapd__docstring_example() -> None:
    # A fraction, not a percentage, unlike mape
    assert he.mapd(DOC_SIM, DOC_OBS) == pytest.approx(0.10526315789473682)


def test_mapd__total_error_over_total_observed() -> None:
    # (1 + 2) / (2 + 4)
    assert he.mapd([3, 2], [2, 4]) == pytest.approx(0.5)


def test_mapd__uses_magnitudes_of_negative_observations() -> None:
    # (1 + 1) / (2 + 4)
    assert he.mapd([-1, 3], [-2, 4]) == pytest.approx(1 / 3)


def test_mapd__zero_for_identical_series() -> None:
    assert he.mapd(OBS, OBS) == 0


def test_mapd__missing_values() -> None:
    assert_handles_missing_values(he.mapd)


def test_mapd__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.mapd)


# mape


def test_mape__docstring_example() -> None:
    assert he.mape(DOC_SIM, DOC_OBS) == pytest.approx(11.639226612630866)


def test_mape__averages_row_percentages() -> None:
    # 100 % and 25 %
    assert he.mape([4, 3], [2, 4]) == pytest.approx(62.5)


def test_mape__uses_magnitudes_of_negative_observations() -> None:
    assert he.mape([-1, -3], [-2, -2]) == pytest.approx(50)


def test_mape__zero_for_identical_series() -> None:
    assert he.mape(OBS, OBS) == 0


def test_mape__missing_values() -> None:
    assert_handles_missing_values(he.mape)


def test_mape__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.mape)


# mean_var


def test_mean_var__docstring_example() -> None:
    assert he.mean_var(DOC_SIM, DOC_OBS) == pytest.approx(0.010641, abs=5e-7)


def test_mean_var__variance_of_observed_logs_for_constant_simulation() -> None:
    # The logs of the observed values are 0 and 2, which have a population variance of 1
    assert he.mean_var([5, 5], [0, np.e**2 - 1]) == pytest.approx(1)


def test_mean_var__zero_for_identical_series() -> None:
    assert he.mean_var(OBS, OBS) == 0


@pytest.mark.xfail(
    strict=True,
    reason="the documentation gives var(ln O) - var(ln S), the code returns var(ln O - ln S)",
)
def test_mean_var__negative_when_simulation_varies_more() -> None:
    assert he.mean_var([0, np.e**2 - 1], [5, 5]) == pytest.approx(-1)


def test_mean_var__missing_values() -> None:
    assert_handles_missing_values(he.mean_var)


def test_mean_var__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.mean_var)


# mle


def test_mle__docstring_example() -> None:
    assert he.mle(DOC_SIM, DOC_OBS_LOG) == pytest.approx(0.002961767058151136)


def test_mle__averages_signed_errors() -> None:
    assert he.mle(LOG_SIM, LOG_OBS) == pytest.approx(-0.5)


def test_mle__zero_for_identical_series() -> None:
    assert he.mle(OBS, OBS) == 0


def test_mle__swapping_arguments_flips_the_sign() -> None:
    assert he.mle(LOG_OBS, LOG_SIM) == pytest.approx(0.5)


def test_mle__missing_values() -> None:
    assert_handles_missing_values(he.mle)


def test_mle__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.mle)


# msle


def test_msle__docstring_example() -> None:
    assert he.msle(DOC_SIM, DOC_OBS_LOG) == pytest.approx(0.010426, abs=5e-7)


def test_msle__averages_squared_errors() -> None:
    assert he.msle(LOG_SIM, LOG_OBS) == pytest.approx(2.5)


def test_msle__zero_for_identical_series() -> None:
    assert he.msle(OBS, OBS) == 0


def test_msle__missing_values() -> None:
    assert_handles_missing_values(he.msle)


def test_msle__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.msle)


# nse


def test_nse__docstring_example() -> None:
    assert he.nse(DOC_SIM, DOC_OBS) == pytest.approx(0.922093023255814)


def test_nse__one_for_identical_series() -> None:
    assert he.nse(OBS, OBS) == 1


def test_nse__zero_when_simulation_is_the_observed_mean() -> None:
    assert he.nse([2, 2, 2], [1, 2, 3]) == pytest.approx(0)


def test_nse__negative_when_worse_than_the_observed_mean() -> None:
    # 1 - (4 + 0 + 4) / (1 + 0 + 1)
    assert he.nse([3, 2, 1], [1, 2, 3]) == pytest.approx(-3)


def test_nse__missing_values() -> None:
    assert_handles_missing_values(he.nse)


def test_nse__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.nse)


# pearson_r


def test_pearson_r__docstring_example() -> None:
    assert he.pearson_r(DOC_SIM, DOC_OBS) == pytest.approx(0.9610793632835262)


def test_pearson_r__partial_correlation_by_hand() -> None:
    # 1 / (sqrt(2) * sqrt(2))
    assert he.pearson_r([1, 2, 3], [1, 3, 2]) == pytest.approx(0.5)


def test_pearson_r__one_for_increasing_linear_relation() -> None:
    assert he.pearson_r(3 * DOC_OBS + 10, DOC_OBS) == pytest.approx(1)


def test_pearson_r__minus_one_for_decreasing_linear_relation() -> None:
    assert he.pearson_r(-3 * DOC_OBS + 10, DOC_OBS) == pytest.approx(-1)


def test_pearson_r__nan_for_constant_series() -> None:
    with pytest.warns(RuntimeWarning):
        assert np.isnan(he.pearson_r([2, 2, 2], [1, 2, 3]))


def test_pearson_r__missing_values() -> None:
    assert_handles_missing_values(he.pearson_r)


def test_pearson_r__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.pearson_r)


# rmse


def test_rmse__docstring_example() -> None:
    assert he.rmse(DOC_SIM, DOC_OBS) == pytest.approx(0.668331255192114)


def test_rmse__root_of_mean_squared_errors() -> None:
    # sqrt((9 + 16) / 2)
    assert he.rmse([3, 0], [0, 4]) == pytest.approx(np.sqrt(12.5))


def test_rmse__zero_for_identical_series() -> None:
    assert he.rmse(OBS, OBS) == 0


def test_rmse__rejects_series_of_different_length() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.rmse([1, 2, 3], [1, 2])


def test_rmse__rejects_two_dimensional_input() -> None:
    with pytest.raises(ValueError, match="simulated array is not one dimensional"):
        he.rmse(np.ones((2, 2)), np.ones(4))
    with pytest.raises(ValueError, match="observed array is not one dimensional"):
        he.rmse(np.ones(4), np.ones((2, 2)))


def test_rmse__leaves_the_input_arrays_unchanged() -> None:
    sim = np.array([1.0, np.nan, 3.0])
    obs = np.array([2.0, 5.0, np.nan])
    with pytest.warns(UserWarning, match="have been replaced"):
        he.rmse(sim, obs, replace_nan=0.0)
    np.testing.assert_array_equal(sim, [1.0, np.nan, 3.0])
    np.testing.assert_array_equal(obs, [2.0, 5.0, np.nan])


def test_rmse__missing_values() -> None:
    assert_handles_missing_values(he.rmse)


def test_rmse__zero_and_negative_filters() -> None:
    assert_filters_zero_and_negative(he.rmse)


# The next two problems are in the shared treat_values helper, so they affect every metric.


@pytest.mark.xfail(
    strict=True, reason="treat_values ignores replace_inf unless replace_nan is given as well"
)
def test_rmse__replace_inf_works_without_replace_nan() -> None:
    with pytest.warns(UserWarning, match="Inf"):
        value = he.rmse([1.0, np.inf], [2.0, 7.0], replace_inf=4.0)
    assert value == pytest.approx(np.sqrt(5))


@pytest.mark.xfail(
    strict=True, reason="treat_values turns Inf into NaN when only replace_nan is given"
)
def test_rmse__drops_inf_rows_when_only_replace_nan_is_given() -> None:
    with pytest.warns(UserWarning, match="Inf"):
        value = he.rmse([1.0, np.inf], [2.0, 7.0], replace_nan=4.0)
    assert value == pytest.approx(1)
