"""Unit tests for a selection of the metrics in ``HydroErr.HydroErr``.

Expected values are either worked out by hand (the arithmetic is in the comments) or taken from the
"Examples" section of the function's docstring.

Several docstrings give a formula that differs from what the code computes, while the docstring's
own example agrees with the code. The tests follow the example and the code, and say so in a
comment marked "Docstring formula differs".
"""

import math
from collections.abc import Callable

import numpy as np
import pytest

import HydroErr.HydroErr as he

LN2 = math.log(2)

# The arrays used by the docstring examples.
SIM = [5, 7, 9, 2, 4.5, 6.7]
OBS = [4.7, 6, 10, 2.5, 4, 7]


def assert_drops_nan_and_inf_rows(metric: Callable[..., float]) -> None:
    """Rows with NaN or Inf in either array are dropped, with a warning, by default."""
    sim = [np.nan, 3, np.inf, 3, *SIM]
    obs = [3, np.nan, 3, -np.inf, *OBS]
    with (
        pytest.warns(UserWarning, match=r"Row\(s\) \[0 1\] contained NaN"),
        pytest.warns(UserWarning, match=r"Row\(s\) \[2 3\] contained Inf"),
    ):
        result = metric(sim, obs)
    assert result == pytest.approx(metric(SIM, OBS))


def assert_replaces_nan_and_inf(metric: Callable[..., float]) -> None:
    """NaN and Inf are swapped for the given values, and the rows are kept."""
    with (
        pytest.warns(UserWarning, match="NaN values .* have been replaced"),
        pytest.warns(UserWarning, match="Inf values .* have been replaced"),
    ):
        result = metric([np.nan, 6, *SIM], [2, np.inf, *OBS], replace_nan=3, replace_inf=8)
    assert result == pytest.approx(metric([3, 6, *SIM], [2, 8, *OBS]))


def assert_remove_neg_drops_only_negative_rows(metric: Callable[..., float]) -> None:
    """``remove_neg`` drops rows that are negative in either array, and is off by default."""
    sim = [-0.5, 3, *SIM]
    obs = [2, -0.5, *OBS]
    with pytest.warns(UserWarning, match=r"Row\(s\) \[0 1\] contained negative"):
        assert metric(sim, obs, remove_neg=True) == pytest.approx(metric(SIM, OBS))
    # Neither the default nor remove_zero may drop them.
    kept = metric(sim, obs)
    assert kept != pytest.approx(metric(SIM, OBS))
    assert metric(sim, obs, remove_zero=True) == pytest.approx(kept)


def assert_remove_zero_drops_only_zero_rows(metric: Callable[..., float]) -> None:
    """``remove_zero`` drops rows that are zero in either array, and is off by default."""
    sim = [0, 3, *SIM]
    obs = [2, 0, *OBS]
    with pytest.warns(UserWarning, match=r"Row\(s\) \[0 1\] contained zero"):
        assert metric(sim, obs, remove_zero=True) == pytest.approx(metric(SIM, OBS))
    # Neither the default nor remove_neg may drop them. Ratio metrics divide by zero here.
    with np.errstate(divide="ignore", invalid="ignore"):
        kept = metric(sim, obs)
        assert kept != pytest.approx(metric(SIM, OBS))
        assert metric(sim, obs, remove_neg=True) == pytest.approx(kept, nan_ok=True)


# --- acc ------------------------------------------------------------------------------------------


def test_acc__matches_docstring_example() -> None:
    assert he.acc(SIM, OBS) == pytest.approx(0.8008994694029383)


def test_acc__hand_computed_value() -> None:
    # Anomaly products sum to 1, both sample standard deviations are 1, n = 3.
    assert he.acc([1, 2, 3], [1, 3, 2]) == pytest.approx(1 / 3)


@pytest.mark.parametrize("n", [2, 4, 100])
def test_acc__perfect_match_gives_n_minus_1_over_n(n: int) -> None:
    # Docstring formula differs: it says 1 is a perfect correlation. The code divides by n but uses
    # sample (ddof=1) standard deviations, so a perfect match only reaches (n - 1) / n.
    x = np.arange(n)
    assert he.acc(x, x) == pytest.approx((n - 1) / n)


def test_acc__reversed_pattern_is_negative() -> None:
    assert he.acc([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-0.75)


def test_acc__ignores_offset_and_positive_scale() -> None:
    assert he.acc(np.array(SIM) * 3 + 10, OBS) == pytest.approx(he.acc(SIM, OBS))


def test_acc__constant_series_is_nan() -> None:
    with pytest.warns(RuntimeWarning):
        assert np.isnan(he.acc([2, 2, 2], [1, 2, 3]))


def test_acc__has_name_and_abbr() -> None:
    assert (he.acc.name, he.acc.abbr) == ("Anomaly Correlation Coefficient", "ACC")


def test_acc__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.acc)


def test_acc__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.acc)


def test_acc__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.acc)


def test_acc__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.acc)


# --- h1_mhe ---------------------------------------------------------------------------------------


def test_h1_mhe__matches_docstring_example() -> None:
    assert he.h1_mhe(SIM, OBS) == pytest.approx(0.002106551840594386)


def test_h1_mhe__hand_computed_value() -> None:
    # (1 - 2) / 2 = -0.5 and (10 - 8) / 8 = 0.25, mean -0.125.
    assert he.h1_mhe([1, 10], [2, 8]) == pytest.approx(-0.125)


def test_h1_mhe__opposite_errors_cancel() -> None:
    assert he.h1_mhe([1, 3], [2, 2]) == pytest.approx(0)


def test_h1_mhe__divides_by_signed_observation() -> None:
    # (-1 - -2) / -2 = -0.5
    assert he.h1_mhe([-1], [-2]) == pytest.approx(-0.5)


def test_h1_mhe__zero_observation_is_infinite() -> None:
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        assert he.h1_mhe([1, 2], [0, 2]) == np.inf


def test_h1_mhe__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.h1_mhe)


def test_h1_mhe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h1_mhe)


def test_h1_mhe__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.h1_mhe)


def test_h1_mhe__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.h1_mhe)


# --- h10_mahe, h10_mhe, h10_rmshe -----------------------------------------------------------------
# Docstring formula differs: it says ln(S / O), the code computes ln((1 + S) / (1 + O)).
# For sim [3, 0] and obs [1, 3] that is ln(4/2) = ln2 and ln(1/4) = -2 ln2.


def test_h10_mahe__matches_docstring_example() -> None:
    assert he.h10_mahe(SIM, OBS) == pytest.approx(0.094636, abs=5e-7)


def test_h10_mahe__hand_computed_value_with_a_zero() -> None:
    assert he.h10_mahe([3, 0], [1, 3]) == pytest.approx(1.5 * LN2)


def test_h10_mahe__is_symmetric() -> None:
    assert he.h10_mahe(OBS, SIM) == pytest.approx(he.h10_mahe(SIM, OBS))


def test_h10_mahe__identical_series_is_zero() -> None:
    assert he.h10_mahe(OBS, OBS) == 0


def test_h10_mahe__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.h10_mahe)


def test_h10_mahe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h10_mahe)


def test_h10_mahe__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.h10_mahe)


def test_h10_mahe__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.h10_mahe)


def test_h10_mhe__matches_docstring_example() -> None:
    assert he.h10_mhe(SIM, OBS) == pytest.approx(-0.0012578676058971154)


def test_h10_mhe__hand_computed_value_with_a_zero() -> None:
    assert he.h10_mhe([3, 0], [1, 3]) == pytest.approx(-0.5 * LN2)


def test_h10_mhe__swapping_series_flips_sign() -> None:
    assert he.h10_mhe(OBS, SIM) == pytest.approx(-he.h10_mhe(SIM, OBS))


def test_h10_mhe__opposite_log_errors_cancel() -> None:
    assert he.h10_mhe([1, 3], [3, 1]) == pytest.approx(0)


def test_h10_mhe__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.h10_mhe)


def test_h10_mhe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h10_mhe)


def test_h10_mhe__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.h10_mhe)


def test_h10_mhe__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.h10_mhe)


def test_h10_rmshe__matches_docstring_example() -> None:
    assert he.h10_rmshe(SIM, OBS) == pytest.approx(0.103161, abs=5e-7)


def test_h10_rmshe__hand_computed_value_with_a_zero() -> None:
    # sqrt((1 + 4) / 2) * ln2
    assert he.h10_rmshe([3, 0], [1, 3]) == pytest.approx(math.sqrt(2.5) * LN2)


def test_h10_rmshe__constant_log_error_equals_that_error() -> None:
    assert he.h10_rmshe([1, 3, 7], [0, 1, 3]) == pytest.approx(LN2)


def test_h10_rmshe__identical_series_is_zero() -> None:
    assert he.h10_rmshe(OBS, OBS) == 0


def test_h10_rmshe__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.h10_rmshe)


def test_h10_rmshe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h10_rmshe)


def test_h10_rmshe__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.h10_rmshe)


def test_h10_rmshe__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.h10_rmshe)


# --- h7_mahe, h7_mhe, h7_rmshe --------------------------------------------------------------------
# Docstring formula differs: it divides each error by min(O_i, S_i) of its own row. The code divides
# every S/O - 1 by the smallest S/O of the whole series.
# For sim [2, 4] and obs [1, 8]: S/O = [2, 0.5], S/O - 1 = [1, -0.5], smallest S/O = 0.5, so the
# terms are [2, -1]. The docstring formula would give [1, -1].


def test_h7_mahe__matches_docstring_example() -> None:
    assert he.h7_mahe(SIM, OBS) == pytest.approx(0.14549033265788583)


def test_h7_mahe__scales_by_smallest_ratio_of_the_series() -> None:
    assert he.h7_mahe([2, 4], [1, 8]) == pytest.approx(1.5)


def test_h7_mahe__single_underprediction() -> None:
    # |2 - 4| / min(4, 2) = 1. Code and docstring formula agree here.
    assert he.h7_mahe([2], [4]) == pytest.approx(1)


def test_h7_mahe__does_not_depend_on_units() -> None:
    assert he.h7_mahe(np.array(SIM) * 10, np.array(OBS) * 10) == pytest.approx(he.h7_mahe(SIM, OBS))


def test_h7_mahe__identical_series_is_zero() -> None:
    assert he.h7_mahe(OBS, OBS) == 0


def test_h7_mahe__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.h7_mahe)


def test_h7_mahe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h7_mahe)


def test_h7_mahe__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.h7_mahe)


def test_h7_mahe__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.h7_mahe)


def test_h7_mhe__matches_docstring_example() -> None:
    assert he.h7_mhe(SIM, OBS) == pytest.approx(0.0026331898007430263)


def test_h7_mhe__scales_by_smallest_ratio_of_the_series() -> None:
    assert he.h7_mhe([2, 4], [1, 8]) == pytest.approx(0.5)


def test_h7_mhe__single_underprediction_is_negative() -> None:
    # (2 - 4) / min(4, 2) = -1. Code and docstring formula agree here.
    assert he.h7_mhe([2], [4]) == pytest.approx(-1)


def test_h7_mhe__identical_series_is_zero() -> None:
    assert he.h7_mhe(OBS, OBS) == 0


def test_h7_mhe__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.h7_mhe)


def test_h7_mhe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h7_mhe)


def test_h7_mhe__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.h7_mhe)


def test_h7_mhe__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.h7_mhe)


def test_h7_rmshe__matches_docstring_example() -> None:
    assert he.h7_rmshe(SIM, OBS) == pytest.approx(0.16081964067090945)


def test_h7_rmshe__scales_by_smallest_ratio_of_the_series() -> None:
    # sqrt((4 + 1) / 2)
    assert he.h7_rmshe([2, 4], [1, 8]) == pytest.approx(math.sqrt(2.5))


def test_h7_rmshe__single_underprediction() -> None:
    assert he.h7_rmshe([2], [4]) == pytest.approx(1)


def test_h7_rmshe__identical_series_is_zero() -> None:
    assert he.h7_rmshe(OBS, OBS) == 0


def test_h7_rmshe__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.h7_rmshe)


def test_h7_rmshe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h7_rmshe)


def test_h7_rmshe__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.h7_rmshe)


def test_h7_rmshe__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.h7_rmshe)


# --- h8_mahe, h8_mhe, h8_rmshe --------------------------------------------------------------------
# Docstring formula differs in the same way as for H7, with the largest S/O of the whole series.
# For sim [2, 4] and obs [1, 8]: S/O - 1 = [1, -0.5], largest S/O = 2, so the terms are
# [0.5, -0.25]. The docstring formula would give [0.5, -0.5].


def test_h8_mahe__matches_docstring_example() -> None:
    assert he.h8_mahe(SIM, OBS) == pytest.approx(0.099764799536836)


def test_h8_mahe__scales_by_largest_ratio_of_the_series() -> None:
    assert he.h8_mahe([2, 4], [1, 8]) == pytest.approx(0.375)


def test_h8_mahe__single_overprediction() -> None:
    # |4 - 2| / max(2, 4) = 0.5. Code and docstring formula agree here.
    assert he.h8_mahe([4], [2]) == pytest.approx(0.5)


def test_h8_mahe__does_not_depend_on_units() -> None:
    assert he.h8_mahe(np.array(SIM) * 10, np.array(OBS) * 10) == pytest.approx(he.h8_mahe(SIM, OBS))


def test_h8_mahe__identical_series_is_zero() -> None:
    assert he.h8_mahe(OBS, OBS) == 0


def test_h8_mahe__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.h8_mahe)


def test_h8_mahe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h8_mahe)


def test_h8_mahe__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.h8_mahe)


def test_h8_mahe__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.h8_mahe)


def test_h8_mhe__matches_docstring_example() -> None:
    assert he.h8_mhe(SIM, OBS) == pytest.approx(0.0018056158633666466)


def test_h8_mhe__scales_by_largest_ratio_of_the_series() -> None:
    assert he.h8_mhe([2, 4], [1, 8]) == pytest.approx(0.125)


def test_h8_mhe__sign_shows_direction_of_bias() -> None:
    assert he.h8_mhe([4], [2]) == pytest.approx(0.5)
    assert he.h8_mhe([2, 3], [4, 4]) < 0


def test_h8_mhe__identical_series_is_zero() -> None:
    assert he.h8_mhe(OBS, OBS) == 0


def test_h8_mhe__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.h8_mhe)


def test_h8_mhe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h8_mhe)


def test_h8_mhe__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.h8_mhe)


def test_h8_mhe__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.h8_mhe)


def test_h8_rmshe__matches_docstring_example() -> None:
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(0.11027632503148076)


def test_h8_rmshe__scales_by_largest_ratio_of_the_series() -> None:
    # sqrt((0.25 + 0.0625) / 2)
    assert he.h8_rmshe([2, 4], [1, 8]) == pytest.approx(math.sqrt(0.15625))


def test_h8_rmshe__single_overprediction() -> None:
    assert he.h8_rmshe([4], [2]) == pytest.approx(0.5)


def test_h8_rmshe__identical_series_is_zero() -> None:
    assert he.h8_rmshe(OBS, OBS) == 0


def test_h8_rmshe__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.h8_rmshe)


def test_h8_rmshe__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.h8_rmshe)


def test_h8_rmshe__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.h8_rmshe)


def test_h8_rmshe__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.h8_rmshe)


# --- male -----------------------------------------------------------------------------------------
# Docstring formula differs for male, mle and msle: it says ln(S / O), the code computes
# ln((1 + S) / (1 + O)). For sim [3, 0] and obs [1, 3] that is ln2 and -2 ln2.


def test_male__matches_docstring_example() -> None:
    # The docstring example uses 6.8, not 7, as the last observation.
    assert he.male(SIM, [*OBS[:-1], 6.8]) == pytest.approx(0.090417, abs=5e-7)


def test_male__hand_computed_value_with_a_zero() -> None:
    assert he.male([3, 0], [1, 3]) == pytest.approx(1.5 * LN2)


def test_male__opposite_errors_do_not_cancel() -> None:
    assert he.male([1, 3], [3, 1]) == pytest.approx(LN2)


def test_male__identical_series_is_zero() -> None:
    assert he.male(OBS, OBS) == 0


def test_male__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.male)


def test_male__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.male)


def test_male__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.male)


def test_male__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.male)


# --- mapd -----------------------------------------------------------------------------------------


def test_mapd__matches_docstring_example() -> None:
    assert he.mapd(SIM, OBS) == pytest.approx(0.10526315789473682)


def test_mapd__hand_computed_value_is_a_fraction() -> None:
    # (1 + 2) / (2 + 8) = 0.3
    # Docstring formula differs: it multiplies by 100%, the code returns a fraction.
    assert he.mapd([1, 10], [2, 8]) == pytest.approx(0.3)


def test_mapd__uses_absolute_observations() -> None:
    # (1 + 2) / (|-2| + 8) = 0.3
    assert he.mapd([-1, 10], [-2, 8]) == pytest.approx(0.3)


def test_mapd__single_zero_observation_is_finite() -> None:
    assert he.mapd([1, 10], [0, 10]) == pytest.approx(0.1)


def test_mapd__all_zero_observations_is_infinite() -> None:
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        assert he.mapd([1, 2], [0, 0]) == np.inf


def test_mapd__identical_series_is_zero() -> None:
    assert he.mapd(OBS, OBS) == 0


def test_mapd__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.mapd)


def test_mapd__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.mapd)


def test_mapd__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.mapd)


def test_mapd__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.mapd)


# --- mape -----------------------------------------------------------------------------------------


def test_mape__matches_docstring_example() -> None:
    assert he.mape(SIM, OBS) == pytest.approx(11.639226612630866)


def test_mape__hand_computed_value_is_a_percentage() -> None:
    # |1 - 2| / 2 = 50% and |10 - 8| / 8 = 25%, mean 37.5%.
    assert he.mape([1, 10], [2, 8]) == pytest.approx(37.5)


def test_mape__negative_observations_give_positive_error() -> None:
    assert he.mape([-3], [-4]) == pytest.approx(25)


def test_mape__is_relative_to_the_observed_series() -> None:
    assert he.mape([1], [2]) == pytest.approx(50)
    assert he.mape([2], [1]) == pytest.approx(100)


def test_mape__zero_observation_is_infinite() -> None:
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        assert he.mape([1, 2], [0, 2]) == np.inf


def test_mape__identical_series_is_zero() -> None:
    assert he.mape(OBS, OBS) == 0


def test_mape__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.mape)


def test_mape__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.mape)


def test_mape__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.mape)


def test_mape__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.mape)


# --- mean_var -------------------------------------------------------------------------------------


def test_mean_var__matches_docstring_example() -> None:
    assert he.mean_var(SIM, OBS) == pytest.approx(0.010641, abs=5e-7)


def test_mean_var__hand_computed_value() -> None:
    # Log differences are -ln2 and 2 ln2: mean 0.5 ln2, both 1.5 ln2 away from it.
    # Docstring formula differs: it is a difference of variances, var(ln O) - var(ln S). The code
    # computes the variance of the difference, var(ln(1 + O) - ln(1 + S)), which is never negative.
    assert he.mean_var([3, 0], [1, 3]) == pytest.approx(2.25 * LN2**2)


def test_mean_var__constant_log_difference_is_zero() -> None:
    # 1 + S is twice 1 + O in every row.
    assert he.mean_var([1, 3, 7], [0, 1, 3]) == pytest.approx(0)


def test_mean_var__is_symmetric() -> None:
    assert he.mean_var(OBS, SIM) == pytest.approx(he.mean_var(SIM, OBS))


def test_mean_var__equals_msle_minus_squared_mle() -> None:
    expected = he.msle(SIM, OBS) - he.mle(SIM, OBS) ** 2
    assert he.mean_var(SIM, OBS) == pytest.approx(expected)


def test_mean_var__has_name_and_abbr() -> None:
    assert (he.mean_var.name, he.mean_var.abbr) == ("Mean Variance", "MV")


def test_mean_var__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.mean_var)


def test_mean_var__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.mean_var)


def test_mean_var__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.mean_var)


def test_mean_var__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.mean_var)


# --- mle ------------------------------------------------------------------------------------------


def test_mle__matches_docstring_example() -> None:
    # The docstring example uses 6.8, not 7, as the last observation.
    assert he.mle(SIM, [*OBS[:-1], 6.8]) == pytest.approx(0.002961767058151136)


def test_mle__hand_computed_value_with_a_zero() -> None:
    assert he.mle([3, 0], [1, 3]) == pytest.approx(-0.5 * LN2)


def test_mle__opposite_errors_cancel() -> None:
    assert he.mle([1, 3], [3, 1]) == pytest.approx(0)


def test_mle__swapping_series_flips_sign() -> None:
    assert he.mle(OBS, SIM) == pytest.approx(-he.mle(SIM, OBS))


def test_mle__simulated_minus_one_is_minus_infinity() -> None:
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        assert he.mle([-1, 2], [1, 2]) == -np.inf


def test_mle__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.mle)


def test_mle__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.mle)


def test_mle__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.mle)


def test_mle__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.mle)


# --- msle -----------------------------------------------------------------------------------------


def test_msle__matches_docstring_example() -> None:
    # The docstring example uses 6.8, not 7, as the last observation.
    assert he.msle(SIM, [*OBS[:-1], 6.8]) == pytest.approx(0.010426, abs=5e-7)


def test_msle__hand_computed_value_with_a_zero() -> None:
    # (1 + 4) / 2 * ln2^2
    assert he.msle([3, 0], [1, 3]) == pytest.approx(2.5 * LN2**2)


def test_msle__is_symmetric() -> None:
    assert he.msle(OBS, SIM) == pytest.approx(he.msle(SIM, OBS))


def test_msle__identical_series_is_zero() -> None:
    assert he.msle(OBS, OBS) == 0


def test_msle__value_below_minus_one_is_nan() -> None:
    with pytest.warns(RuntimeWarning, match="invalid value"):
        assert np.isnan(he.msle([-2, 2], [1, 2]))


def test_msle__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.msle)


def test_msle__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.msle)


def test_msle__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.msle)


def test_msle__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.msle)


# --- nse ------------------------------------------------------------------------------------------


def test_nse__matches_docstring_example() -> None:
    assert he.nse(SIM, OBS) == pytest.approx(0.922093023255814)


def test_nse__perfect_match_is_one() -> None:
    assert he.nse(OBS, OBS) == 1


def test_nse__predicting_the_observed_mean_is_zero() -> None:
    assert he.nse([2.5] * 4, [1, 2, 3, 4]) == pytest.approx(0)


def test_nse__constant_bias_lowers_the_score() -> None:
    # Squared errors sum to 4, squared deviations from the observed mean sum to 5.
    assert he.nse([2, 3, 4, 5], [1, 2, 3, 4]) == pytest.approx(0.2)


def test_nse__is_normalised_by_observed_variance_only() -> None:
    # Squared errors sum to 30. Deviations sum to 5 for [1, 2, 3, 4] and to 20 for [2, 4, 6, 8].
    assert he.nse([2, 4, 6, 8], [1, 2, 3, 4]) == pytest.approx(-5)
    assert he.nse([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(-0.5)


def test_nse__constant_observations_is_minus_infinity() -> None:
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        assert he.nse([1, 2], [3, 3]) == -np.inf


def test_nse__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.nse)


def test_nse__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.nse)


def test_nse__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.nse)


def test_nse__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.nse)


# --- pearson_r ------------------------------------------------------------------------------------


def test_pearson_r__matches_docstring_example() -> None:
    assert he.pearson_r(SIM, OBS) == pytest.approx(0.9610793632835262)


def test_pearson_r__hand_computed_value() -> None:
    # Products of deviations sum to 1, both sums of squares are 2.
    assert he.pearson_r([1, 2, 3], [1, 3, 2]) == pytest.approx(0.5)


def test_pearson_r__linear_relation_is_plus_or_minus_one() -> None:
    x = np.array([1, 2, 4, 8])
    assert he.pearson_r(3 * x + 5, x) == pytest.approx(1)
    assert he.pearson_r(-3 * x + 5, x) == pytest.approx(-1)


def test_pearson_r__uncorrelated_series_is_zero() -> None:
    assert he.pearson_r([1, 2, 3], [1, 0, 1]) == pytest.approx(0)


def test_pearson_r__constant_series_is_nan() -> None:
    with pytest.warns(RuntimeWarning, match="invalid value"):
        assert np.isnan(he.pearson_r([2, 2, 2], [1, 2, 3]))


def test_pearson_r__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.pearson_r)


def test_pearson_r__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.pearson_r)


def test_pearson_r__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.pearson_r)


def test_pearson_r__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.pearson_r)


# --- rmse -----------------------------------------------------------------------------------------


def test_rmse__matches_docstring_example() -> None:
    assert he.rmse(SIM, OBS) == pytest.approx(0.668331255192114)


def test_rmse__hand_computed_value() -> None:
    # Errors 3 and -4: sqrt((9 + 16) / 2)
    assert he.rmse([4, 1], [1, 5]) == pytest.approx(math.sqrt(12.5))


def test_rmse__constant_error_equals_that_error() -> None:
    assert he.rmse([-1, 0, 1], [1, 2, 3]) == pytest.approx(2)


def test_rmse__identical_series_is_zero() -> None:
    assert he.rmse(OBS, OBS) == 0


def test_rmse__accepts_lists_and_arrays_alike() -> None:
    assert he.rmse(np.array(SIM), np.array(OBS)) == he.rmse(SIM, OBS)


def test_rmse__does_not_modify_its_inputs() -> None:
    sim = np.array([np.nan, 2.0])
    obs = np.array([1.0, np.inf])
    with pytest.warns(UserWarning, match="have been replaced"):
        he.rmse(sim, obs, replace_nan=0, replace_inf=0)
    np.testing.assert_array_equal(sim, [np.nan, 2])
    np.testing.assert_array_equal(obs, [1, np.inf])


def test_rmse__different_lengths_raise() -> None:
    with pytest.raises(ValueError, match="not the same size"):
        he.rmse([1, 2, 3], [1, 2])


def test_rmse__two_dimensional_input_raises() -> None:
    with pytest.raises(ValueError, match="simulated array is not one dimensional"):
        he.rmse([[1, 2]], [1, 2])
    with pytest.raises(ValueError, match="observed array is not one dimensional"):
        he.rmse([1, 2], [[1, 2]])


def test_rmse__drops_nan_and_inf_rows() -> None:
    assert_drops_nan_and_inf_rows(he.rmse)


def test_rmse__replaces_nan_and_inf() -> None:
    assert_replaces_nan_and_inf(he.rmse)


def test_rmse__remove_neg_drops_only_negative_rows() -> None:
    assert_remove_neg_drops_only_negative_rows(he.rmse)


def test_rmse__remove_zero_drops_only_zero_rows() -> None:
    assert_remove_zero_drops_only_zero_rows(he.rmse)


# The next two fail because of a bug in util.treat_values: the Inf branch tests
# ``replace_nan is not None`` where it should test ``replace_inf``. Every metric shares it.


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.xfail(strict=True, reason="treat_values ignores replace_inf unless replace_nan is set")
def test_rmse__replace_inf_works_without_replace_nan() -> None:
    # Documented: Inf becomes 3, so the errors are 3 and 0.
    assert he.rmse([np.inf, 1], [0, 1], replace_inf=3) == pytest.approx(math.sqrt(4.5))


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.xfail(strict=True, reason="treat_values turns Inf into NaN if only replace_nan is set")
def test_rmse__replace_nan_alone_still_drops_inf_rows() -> None:
    # Documented: with replace_inf=None the Inf row is removed, leaving one error of 2.
    assert he.rmse([np.inf, 3], [0, 1], replace_nan=0) == pytest.approx(2)
