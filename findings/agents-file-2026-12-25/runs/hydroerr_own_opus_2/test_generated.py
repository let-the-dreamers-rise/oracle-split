"""Unit tests for a selection of the HydroErr metrics.

Expected values are worked out by hand from small inputs. Where a docstring's formula and its
worked example disagree, the tests follow the example, which is also what the code returns:

- ``mle``, ``male``, ``msle``, ``h10_*`` and ``mean_var`` use ln(1 + x), not ln(x).
- ``mean_var`` is the variance of the log differences, not the difference of the log variances.
- ``h7_*`` and ``h8_*`` divide by the smallest or largest S/O ratio of the whole series, not by
  min(O_i, S_i) or max(O_i, S_i) of each pair.
- ``acc`` uses sample standard deviations, so it peaks at (n - 1) / n instead of 1.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import HydroErr.HydroErr as he

Metric = Callable[..., np.floating[Any]]

# The series used in the docstring examples.
DOC_SIM = [5, 7, 9, 2, 4.5, 6.7]
DOC_OBS = [4.7, 6, 10, 2.5, 4, 7]

# ln(1 + x) of these is [2, 1] and [0, 2], so the log errors are exactly [2, -1].
LOG_SIM = np.expm1([2.0, 1.0])
LOG_OBS = np.expm1([0.0, 2.0])

# The S/O ratios of these are [0.5, 2].
RATIO_SIM = [1.0, 8.0]
RATIO_OBS = [2.0, 4.0]


def assert_removes_invalid_rows(metric: Metric) -> None:
    """Check that rows with NaN, inf, zero or negative values do not affect the metric."""
    sim = [np.nan, 3.0, np.inf, 3.0, 0.0, 3.0, -1.0, 3.0, *DOC_SIM]
    obs = [3.0, np.nan, 3.0, -np.inf, 3.0, 0.0, 3.0, -1.0, *DOC_OBS]

    with pytest.warns(UserWarning, match="have been removed"):
        result = metric(sim, obs, remove_neg=True, remove_zero=True)

    assert result == pytest.approx(metric(DOC_SIM, DOC_OBS))


def assert_replaces_nan_and_inf(metric: Metric) -> None:
    """Check that NaN and inf are swapped for the given values and their rows are kept."""
    with pytest.warns(UserWarning, match="have been replaced"):
        result = metric(
            [np.nan, 3.0, np.inf, 5.0],
            [4.0, np.nan, 6.0, 7.0],
            replace_nan=2.0,
            replace_inf=9.0,
        )

    assert result == pytest.approx(metric([2.0, 3.0, 9.0, 5.0], [4.0, 2.0, 6.0, 7.0]))


# acc


def test_acc__docstring_example() -> None:
    assert he.acc(DOC_SIM, DOC_OBS) == pytest.approx(0.8008994694029383)


def test_acc__hand_computed_value() -> None:
    # Sum of cross products 4, both sums of squares 5, n = 4: (4 / (5 / 3)) / 4.
    assert he.acc([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.6)


@pytest.mark.parametrize("n", [2, 5, 100])
def test_acc__perfect_correlation_is_n_minus_one_over_n(n: int) -> None:
    obs = np.arange(n, dtype=float)

    assert he.acc(2 * obs + 3, obs) == pytest.approx((n - 1) / n)


def test_acc__opposite_anomalies_are_negative() -> None:
    assert he.acc([4, 3, 2, 1], [1, 2, 3, 4]) == pytest.approx(-0.75)


def test_acc__uncorrelated_series_is_zero() -> None:
    assert he.acc([1, 2, 3], [1, 0, 1]) == pytest.approx(0)


def test_acc__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.acc)


def test_acc__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.acc)


# h1_mhe


def test_h1_mhe__docstring_example() -> None:
    assert he.h1_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.002106551840594386)


def test_h1_mhe__hand_computed_value() -> None:
    # Relative errors 0.5 and -0.25.
    assert he.h1_mhe([3, 6], [2, 8]) == pytest.approx(0.125)


def test_h1_mhe__is_relative_to_observed() -> None:
    assert he.h1_mhe([4], [2]) == pytest.approx(1)
    assert he.h1_mhe([2], [4]) == pytest.approx(-0.5)


def test_h1_mhe__opposite_errors_cancel() -> None:
    assert he.h1_mhe([1, 3], [2, 2]) == pytest.approx(0)


def test_h1_mhe__zero_observation_is_infinite() -> None:
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        result = he.h1_mhe([1, 2], [0, 2])

    assert result == np.inf


def test_h1_mhe__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.h1_mhe)


def test_h1_mhe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h1_mhe)


# h10_mahe


def test_h10_mahe__docstring_example() -> None:
    assert he.h10_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.094636, abs=1e-6)


def test_h10_mahe__hand_computed_value() -> None:
    assert he.h10_mahe(LOG_SIM, LOG_OBS) == pytest.approx(1.5)


def test_h10_mahe__identical_series_is_zero() -> None:
    assert he.h10_mahe(DOC_OBS, DOC_OBS) == 0


def test_h10_mahe__is_symmetric() -> None:
    assert he.h10_mahe(DOC_OBS, DOC_SIM) == pytest.approx(he.h10_mahe(DOC_SIM, DOC_OBS))


def test_h10_mahe__zero_values_are_finite() -> None:
    assert he.h10_mahe([0, 0], [0, np.expm1(1)]) == pytest.approx(0.5)


def test_h10_mahe__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.h10_mahe)


def test_h10_mahe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h10_mahe)


# h10_mhe


def test_h10_mhe__docstring_example() -> None:
    assert he.h10_mhe(DOC_SIM, DOC_OBS) == pytest.approx(-0.0012578676058971154)


def test_h10_mhe__hand_computed_value() -> None:
    assert he.h10_mhe(LOG_SIM, LOG_OBS) == pytest.approx(0.5)


def test_h10_mhe__swapping_series_flips_sign() -> None:
    assert he.h10_mhe(LOG_OBS, LOG_SIM) == pytest.approx(-0.5)


def test_h10_mhe__opposite_errors_cancel() -> None:
    assert he.h10_mhe([1, 3], [3, 1]) == pytest.approx(0)


def test_h10_mhe__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.h10_mhe)


def test_h10_mhe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h10_mhe)


# h10_rmshe


def test_h10_rmshe__docstring_example() -> None:
    assert he.h10_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.103161, abs=1e-6)


def test_h10_rmshe__hand_computed_value() -> None:
    assert he.h10_rmshe(LOG_SIM, LOG_OBS) == pytest.approx(np.sqrt(2.5))


def test_h10_rmshe__identical_series_is_zero() -> None:
    assert he.h10_rmshe(DOC_OBS, DOC_OBS) == 0


def test_h10_rmshe__is_symmetric() -> None:
    assert he.h10_rmshe(DOC_OBS, DOC_SIM) == pytest.approx(he.h10_rmshe(DOC_SIM, DOC_OBS))


def test_h10_rmshe__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.h10_rmshe)


def test_h10_rmshe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h10_rmshe)


# h7_mahe


def test_h7_mahe__docstring_example() -> None:
    assert he.h7_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.14549033265788583)


def test_h7_mahe__divides_by_smallest_ratio_in_series() -> None:
    # (0.5 - 1) / 0.5 = -1 and (2 - 1) / 0.5 = 2.
    assert he.h7_mahe(RATIO_SIM, RATIO_OBS) == pytest.approx(1.5)


def test_h7_mahe__uniform_underestimate() -> None:
    # Every pair is (S - O) / min(O, S) = -1.
    assert he.h7_mahe([1, 2, 5], [2, 4, 10]) == pytest.approx(1)


def test_h7_mahe__identical_series_is_zero() -> None:
    assert he.h7_mahe(DOC_OBS, DOC_OBS) == 0


def test_h7_mahe__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.h7_mahe)


def test_h7_mahe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h7_mahe)


# h7_mhe


def test_h7_mhe__docstring_example() -> None:
    assert he.h7_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.0026331898007430263)


def test_h7_mhe__divides_by_smallest_ratio_in_series() -> None:
    # (0.5 - 1) / 0.5 = -1 and (2 - 1) / 0.5 = 2.
    assert he.h7_mhe(RATIO_SIM, RATIO_OBS) == pytest.approx(0.5)


def test_h7_mhe__uniform_underestimate_is_negative() -> None:
    # Every pair is (S - O) / min(O, S) = -1.
    assert he.h7_mhe([1, 2, 5], [2, 4, 10]) == pytest.approx(-1)


def test_h7_mhe__is_independent_of_units() -> None:
    sim, obs = np.array(DOC_SIM), np.array(DOC_OBS)

    assert he.h7_mhe(1000 * sim, 1000 * obs) == pytest.approx(he.h7_mhe(sim, obs))


def test_h7_mhe__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.h7_mhe)


def test_h7_mhe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h7_mhe)


# h7_rmshe


def test_h7_rmshe__docstring_example() -> None:
    assert he.h7_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.16081964067090945)


def test_h7_rmshe__divides_by_smallest_ratio_in_series() -> None:
    # (0.5 - 1) / 0.5 = -1 and (2 - 1) / 0.5 = 2.
    assert he.h7_rmshe(RATIO_SIM, RATIO_OBS) == pytest.approx(np.sqrt(2.5))


def test_h7_rmshe__uniform_underestimate() -> None:
    # Every pair is (S - O) / min(O, S) = -1.
    assert he.h7_rmshe([1, 2, 5], [2, 4, 10]) == pytest.approx(1)


def test_h7_rmshe__identical_series_is_zero() -> None:
    assert he.h7_rmshe(DOC_OBS, DOC_OBS) == 0


def test_h7_rmshe__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.h7_rmshe)


def test_h7_rmshe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h7_rmshe)


# h8_mahe


def test_h8_mahe__docstring_example() -> None:
    assert he.h8_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.099764799536836)


def test_h8_mahe__divides_by_largest_ratio_in_series() -> None:
    # (0.5 - 1) / 2 = -0.25 and (2 - 1) / 2 = 0.5.
    assert he.h8_mahe(RATIO_SIM, RATIO_OBS) == pytest.approx(0.375)


def test_h8_mahe__uniform_overestimate() -> None:
    # Every pair is (S - O) / max(O, S) = 0.5.
    assert he.h8_mahe([2, 4, 10], [1, 2, 5]) == pytest.approx(0.5)


def test_h8_mahe__identical_series_is_zero() -> None:
    assert he.h8_mahe(DOC_OBS, DOC_OBS) == 0


def test_h8_mahe__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.h8_mahe)


def test_h8_mahe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h8_mahe)


# h8_mhe


def test_h8_mhe__docstring_example() -> None:
    assert he.h8_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.0018056158633666466)


def test_h8_mhe__divides_by_largest_ratio_in_series() -> None:
    # (0.5 - 1) / 2 = -0.25 and (2 - 1) / 2 = 0.5.
    assert he.h8_mhe(RATIO_SIM, RATIO_OBS) == pytest.approx(0.125)


def test_h8_mhe__uniform_overestimate_is_positive() -> None:
    # Every pair is (S - O) / max(O, S) = 0.5.
    assert he.h8_mhe([2, 4, 10], [1, 2, 5]) == pytest.approx(0.5)


def test_h8_mhe__is_independent_of_units() -> None:
    sim, obs = np.array(DOC_SIM), np.array(DOC_OBS)

    assert he.h8_mhe(1000 * sim, 1000 * obs) == pytest.approx(he.h8_mhe(sim, obs))


def test_h8_mhe__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.h8_mhe)


def test_h8_mhe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h8_mhe)


# h8_rmshe


def test_h8_rmshe__docstring_example() -> None:
    assert he.h8_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.11027632503148076)


def test_h8_rmshe__divides_by_largest_ratio_in_series() -> None:
    # (0.5 - 1) / 2 = -0.25 and (2 - 1) / 2 = 0.5.
    assert he.h8_rmshe(RATIO_SIM, RATIO_OBS) == pytest.approx(np.sqrt(0.15625))


def test_h8_rmshe__uniform_overestimate() -> None:
    # Every pair is (S - O) / max(O, S) = 0.5.
    assert he.h8_rmshe([2, 4, 10], [1, 2, 5]) == pytest.approx(0.5)


def test_h8_rmshe__identical_series_is_zero() -> None:
    assert he.h8_rmshe(DOC_OBS, DOC_OBS) == 0


def test_h8_rmshe__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.h8_rmshe)


def test_h8_rmshe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h8_rmshe)


# male


def test_male__docstring_example() -> None:
    # This docstring example ends in 6.8, not 7.
    assert he.male(DOC_SIM, [*DOC_OBS[:-1], 6.8]) == pytest.approx(0.090417, abs=1e-6)


def test_male__hand_computed_value() -> None:
    assert he.male(LOG_SIM, LOG_OBS) == pytest.approx(1.5)


def test_male__identical_series_is_zero() -> None:
    assert he.male(DOC_OBS, DOC_OBS) == 0


def test_male__is_symmetric() -> None:
    assert he.male(DOC_OBS, DOC_SIM) == pytest.approx(he.male(DOC_SIM, DOC_OBS))


def test_male__zero_values_are_finite() -> None:
    assert he.male([0, 0], [0, np.expm1(1)]) == pytest.approx(0.5)


def test_male__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.male)


def test_male__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.male)


# mapd


def test_mapd__docstring_example() -> None:
    assert he.mapd(DOC_SIM, DOC_OBS) == pytest.approx(0.10526315789473682)


def test_mapd__returns_fraction_of_total_observed() -> None:
    # Absolute errors sum to 2 and observations to 6. The result is not multiplied by 100.
    assert he.mapd([1, 3], [2, 4]) == pytest.approx(1 / 3)


def test_mapd__uses_magnitude_of_negative_observations() -> None:
    assert he.mapd([-1, 3], [-2, 4]) == pytest.approx(1 / 3)


def test_mapd__tolerates_a_zero_observation() -> None:
    assert he.mapd([1, 4], [0, 4]) == pytest.approx(0.25)


def test_mapd__identical_series_is_zero() -> None:
    assert he.mapd(DOC_OBS, DOC_OBS) == 0


def test_mapd__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.mapd)


def test_mapd__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.mapd)


# mape


def test_mape__docstring_example() -> None:
    assert he.mape(DOC_SIM, DOC_OBS) == pytest.approx(11.639226612630866)


def test_mape__returns_mean_percentage() -> None:
    # Errors of 50 % and 25 %.
    assert he.mape([1, 3], [2, 4]) == pytest.approx(37.5)


def test_mape__uses_magnitude_of_negative_observations() -> None:
    assert he.mape([-1, 3], [-2, 4]) == pytest.approx(37.5)


def test_mape__is_relative_to_observed() -> None:
    assert he.mape([4], [2]) == pytest.approx(100)
    assert he.mape([2], [4]) == pytest.approx(50)


def test_mape__zero_observation_is_infinite() -> None:
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        result = he.mape([1, 3], [0, 4])

    assert result == np.inf


def test_mape__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.mape)


def test_mape__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.mape)


# mean_var


def test_mean_var__docstring_example() -> None:
    assert he.mean_var(DOC_SIM, DOC_OBS) == pytest.approx(0.010641, abs=1e-6)


def test_mean_var__hand_computed_value() -> None:
    # Log errors 2 and -1 lie 1.5 either side of their mean.
    assert he.mean_var(LOG_SIM, LOG_OBS) == pytest.approx(2.25)


def test_mean_var__constant_log_offset_is_zero() -> None:
    obs = np.array([1.0, 3.0, 7.0])

    # 1 + sim is twice 1 + obs, so every log error is ln(2).
    assert he.mean_var(2 * obs + 1, obs) == pytest.approx(0)


def test_mean_var__is_symmetric() -> None:
    assert he.mean_var(LOG_OBS, LOG_SIM) == pytest.approx(2.25)


def test_mean_var__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.mean_var)


def test_mean_var__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.mean_var)


# mle


def test_mle__docstring_example() -> None:
    # This docstring example ends in 6.8, not 7.
    result = he.mle(DOC_SIM, [*DOC_OBS[:-1], 6.8])

    assert result == pytest.approx(0.002961767058151136)


def test_mle__hand_computed_value() -> None:
    assert he.mle(LOG_SIM, LOG_OBS) == pytest.approx(0.5)


def test_mle__swapping_series_flips_sign() -> None:
    assert he.mle(LOG_OBS, LOG_SIM) == pytest.approx(-0.5)


def test_mle__opposite_errors_cancel() -> None:
    assert he.mle([1, 3], [3, 1]) == pytest.approx(0)


def test_mle__zero_values_are_finite() -> None:
    assert he.mle([0, 0], [0, np.expm1(1)]) == pytest.approx(-0.5)


def test_mle__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.mle)


def test_mle__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.mle)


# msle


def test_msle__docstring_example() -> None:
    # This docstring example ends in 6.8, not 7.
    assert he.msle(DOC_SIM, [*DOC_OBS[:-1], 6.8]) == pytest.approx(0.010426, abs=1e-6)


def test_msle__hand_computed_value() -> None:
    assert he.msle(LOG_SIM, LOG_OBS) == pytest.approx(2.5)


def test_msle__identical_series_is_zero() -> None:
    assert he.msle(DOC_OBS, DOC_OBS) == 0


def test_msle__is_symmetric() -> None:
    assert he.msle(LOG_OBS, LOG_SIM) == pytest.approx(2.5)


def test_msle__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.msle)


def test_msle__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.msle)


# nse


def test_nse__docstring_example() -> None:
    assert he.nse(DOC_SIM, DOC_OBS) == pytest.approx(0.922093023255814)


def test_nse__perfect_simulation_is_one() -> None:
    assert he.nse(DOC_OBS, DOC_OBS) == 1


def test_nse__simulating_the_observed_mean_is_zero() -> None:
    assert he.nse([3, 3, 3, 3, 3], [1, 2, 3, 4, 5]) == pytest.approx(0)


def test_nse__constant_bias_lowers_score() -> None:
    # Squared errors sum to 5, squared deviations of the observations to 10.
    assert he.nse([2, 3, 4, 5, 6], [1, 2, 3, 4, 5]) == pytest.approx(0.5)


def test_nse__worse_than_the_mean_is_negative() -> None:
    assert he.nse([5, 4, 3, 2, 1], [1, 2, 3, 4, 5]) == pytest.approx(-3)


def test_nse__normalises_by_observed_variance() -> None:
    assert he.nse([1, 2, 6], [1, 2, 3]) == pytest.approx(1 - 9 / 2)
    assert he.nse([1, 2, 3], [1, 2, 6]) == pytest.approx(1 - 9 / 14)


def test_nse__constant_observations_are_negative_infinity() -> None:
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        result = he.nse([1, 2, 3], [2, 2, 2])

    assert result == -np.inf


def test_nse__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.nse)


def test_nse__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.nse)


# pearson_r


def test_pearson_r__docstring_example() -> None:
    assert he.pearson_r(DOC_SIM, DOC_OBS) == pytest.approx(0.9610793632835262)


def test_pearson_r__hand_computed_value() -> None:
    # Sum of cross products 4, both sums of squares 5.
    assert he.pearson_r([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)


def test_pearson_r__increasing_linear_relation_is_one() -> None:
    obs = np.array(DOC_OBS)

    assert he.pearson_r(3 * obs + 10, obs) == pytest.approx(1)


def test_pearson_r__decreasing_linear_relation_is_minus_one() -> None:
    obs = np.array(DOC_OBS)

    assert he.pearson_r(-3 * obs + 10, obs) == pytest.approx(-1)


def test_pearson_r__uncorrelated_series_is_zero() -> None:
    assert he.pearson_r([1, 2, 3], [1, 0, 1]) == pytest.approx(0)


def test_pearson_r__constant_series_is_nan() -> None:
    with pytest.warns(RuntimeWarning, match="invalid value"):
        result = he.pearson_r([2, 2, 2], [1, 2, 3])

    assert np.isnan(result)


def test_pearson_r__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.pearson_r)


def test_pearson_r__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.pearson_r)


# rmse


def test_rmse__docstring_example() -> None:
    assert he.rmse(DOC_SIM, DOC_OBS) == pytest.approx(0.668331255192114)


def test_rmse__single_large_error_dominates() -> None:
    # The mean absolute error of this series would be 1.5.
    assert he.rmse([0, 0, 0, 6], [0, 0, 0, 0]) == pytest.approx(3)


def test_rmse__opposite_errors_do_not_cancel() -> None:
    assert he.rmse([1, 3], [3, 1]) == pytest.approx(2)


def test_rmse__identical_series_is_zero() -> None:
    assert he.rmse(DOC_OBS, DOC_OBS) == 0


def test_rmse__does_not_modify_inputs() -> None:
    sim = np.array([np.nan, 2.0])
    obs = np.array([1.0, 4.0])

    with pytest.warns(UserWarning, match="have been replaced"):
        he.rmse(sim, obs, replace_nan=0.0)

    np.testing.assert_array_equal(sim, [np.nan, 2.0])
    np.testing.assert_array_equal(obs, [1.0, 4.0])


def test_rmse__keeps_zero_and_negative_values_by_default() -> None:
    assert he.rmse([0, -3], [3, 0]) == pytest.approx(3)


def test_rmse__different_lengths_raise() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.rmse([1, 2, 3], [1, 2])


def test_rmse__two_dimensional_input_raises() -> None:
    with pytest.raises(ValueError, match="simulated array is not one dimensional"):
        he.rmse(np.ones((2, 2)), np.ones(4))
    with pytest.raises(ValueError, match="observed array is not one dimensional"):
        he.rmse(np.ones(4), np.ones((2, 2)))


def test_rmse__removes_invalid_rows() -> None:
    assert_removes_invalid_rows(he.rmse)


def test_rmse__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.rmse)


@pytest.mark.xfail(
    raises=AssertionError,
    strict=True,
    reason="treat_values checks replace_nan, not replace_inf, before replacing inf",
)
def test_rmse__replaces_inf_without_replace_nan() -> None:
    with pytest.warns(UserWarning, match="contained Inf"):
        result = he.rmse([np.inf, 2.0], [1.0, 2.0], replace_inf=3.0)

    assert result == pytest.approx(np.sqrt(2))


@pytest.mark.xfail(
    raises=AssertionError,
    strict=True,
    reason="treat_values checks replace_nan, not replace_inf, before replacing inf",
)
def test_rmse__removes_inf_rows_when_only_replace_nan_is_given() -> None:
    with pytest.warns(UserWarning, match="contained (NaN|Inf)"):
        result = he.rmse([np.inf, np.nan, 2.0], [1.0, 1.0, 2.0], replace_nan=3.0)

    assert result == pytest.approx(np.sqrt(2))
