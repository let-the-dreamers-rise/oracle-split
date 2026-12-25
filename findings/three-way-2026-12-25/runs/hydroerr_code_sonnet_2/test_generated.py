"""Unit tests for a subset of the metrics in HydroErr.HydroErr.

Expected values are derived by hand from small inputs. Where the code and the docstring
disagree, the tests pin what the code does and say so in a comment.
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

# Errors (S - O) are 1, -2, 3. Ratios S / O are 2, 0.5, 1.5.
SIM = np.array([2.0, 2.0, 9.0])
OBS = np.array([1.0, 4.0, 6.0])

# log1p(LOG_SIM) - log1p(LOG_OBS) is 1, 0, -2.
LOG_SIM = np.expm1([1.0, 2.0, 3.0])
LOG_OBS = np.expm1([0.0, 2.0, 5.0])

DOC_SIM = np.array([5, 7, 9, 2, 4.5, 6.7])
DOC_OBS = np.array([4.7, 6, 10, 2.5, 4, 7])


def check_nan_row_dropped(metric, sim, obs, expected):
    """A row with NaN on either side must be removed from both arrays."""
    sim_nan = np.concatenate([sim, [np.nan, 3.0]])
    obs_nan = np.concatenate([obs, [3.0, np.nan]])
    with pytest.warns(UserWarning, match="NaN"):
        result = metric(sim_nan, obs_nan)
    assert result == pytest.approx(expected)


def test_mle__hand_computed():
    assert he.mle(LOG_SIM, LOG_OBS) == pytest.approx(-1 / 3)


def test_mle__drops_nan_rows():
    check_nan_row_dropped(he.mle, LOG_SIM, LOG_OBS, -1 / 3)


def test_mle__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.mle([1.0, 2.0], [1.0, 2.0, 3.0])


def test_mle__perfect_match_is_zero():
    assert he.mle(LOG_OBS, LOG_OBS) == pytest.approx(0.0)


def test_male__hand_computed():
    assert he.male(LOG_SIM, LOG_OBS) == pytest.approx(1.0)


def test_male__drops_nan_rows():
    check_nan_row_dropped(he.male, LOG_SIM, LOG_OBS, 1.0)


def test_male__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.male([1.0, 2.0], [1.0, 2.0, 3.0])


def test_male__perfect_match_is_zero():
    assert he.male(LOG_OBS, LOG_OBS) == pytest.approx(0.0)


def test_msle__hand_computed():
    assert he.msle(LOG_SIM, LOG_OBS) == pytest.approx(5 / 3)


def test_msle__drops_nan_rows():
    check_nan_row_dropped(he.msle, LOG_SIM, LOG_OBS, 5 / 3)


def test_msle__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.msle([1.0, 2.0], [1.0, 2.0, 3.0])


def test_msle__perfect_match_is_zero():
    assert he.msle(LOG_OBS, LOG_OBS) == pytest.approx(0.0)


def test_h10_mhe__hand_computed():
    assert he.h10_mhe(LOG_SIM, LOG_OBS) == pytest.approx(-1 / 3)


def test_h10_mhe__drops_nan_rows():
    check_nan_row_dropped(he.h10_mhe, LOG_SIM, LOG_OBS, -1 / 3)


def test_h10_mhe__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.h10_mhe([1.0, 2.0], [1.0, 2.0, 3.0])


def test_h10_mhe__perfect_match_is_zero():
    assert he.h10_mhe(LOG_OBS, LOG_OBS) == pytest.approx(0.0)


def test_h10_mahe__hand_computed():
    assert he.h10_mahe(LOG_SIM, LOG_OBS) == pytest.approx(1.0)


def test_h10_mahe__drops_nan_rows():
    check_nan_row_dropped(he.h10_mahe, LOG_SIM, LOG_OBS, 1.0)


def test_h10_mahe__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.h10_mahe([1.0, 2.0], [1.0, 2.0, 3.0])


def test_h10_mahe__perfect_match_is_zero():
    assert he.h10_mahe(LOG_OBS, LOG_OBS) == pytest.approx(0.0)


def test_h10_rmshe__hand_computed():
    assert he.h10_rmshe(LOG_SIM, LOG_OBS) == pytest.approx(np.sqrt(5 / 3))


def test_h10_rmshe__drops_nan_rows():
    check_nan_row_dropped(he.h10_rmshe, LOG_SIM, LOG_OBS, np.sqrt(5 / 3))


def test_h10_rmshe__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.h10_rmshe([1.0, 2.0], [1.0, 2.0, 3.0])


def test_h10_rmshe__perfect_match_is_zero():
    assert he.h10_rmshe(LOG_OBS, LOG_OBS) == pytest.approx(0.0)


def test_mle__is_antisymmetric():
    assert he.mle(LOG_OBS, LOG_SIM) == pytest.approx(-he.mle(LOG_SIM, LOG_OBS))


def test_h10_mhe__is_antisymmetric():
    assert he.h10_mhe(LOG_OBS, LOG_SIM) == pytest.approx(-he.h10_mhe(LOG_SIM, LOG_OBS))


def test_male__is_symmetric():
    assert he.male(LOG_OBS, LOG_SIM) == pytest.approx(he.male(LOG_SIM, LOG_OBS))


def test_msle__is_symmetric():
    assert he.msle(LOG_OBS, LOG_SIM) == pytest.approx(he.msle(LOG_SIM, LOG_OBS))


def test_h10_mahe__is_symmetric():
    assert he.h10_mahe(LOG_OBS, LOG_SIM) == pytest.approx(he.h10_mahe(LOG_SIM, LOG_OBS))


def test_h10_rmshe__is_symmetric():
    assert he.h10_rmshe(LOG_OBS, LOG_SIM) == pytest.approx(he.h10_rmshe(LOG_SIM, LOG_OBS))


def test_mle__uses_log_of_one_plus_value():
    # The docstring says ln(S / O), but the code computes ln((1 + S) / (1 + O)).
    assert he.mle([3.0], [1.0]) == pytest.approx(np.log(2))


def test_male__uses_log_of_one_plus_value():
    # The docstring says ln(S / O), but the code computes ln((1 + S) / (1 + O)).
    assert he.male([3.0], [1.0]) == pytest.approx(np.log(2))


def test_msle__uses_log_of_one_plus_value():
    # The docstring says ln(S / O), but the code computes ln((1 + S) / (1 + O)).
    assert he.msle([3.0], [1.0]) == pytest.approx(np.log(2) ** 2)


def test_h10_mhe__uses_log_of_one_plus_value():
    # The docstring says ln(S / O), but the code computes ln((1 + S) / (1 + O)).
    assert he.h10_mhe([3.0], [1.0]) == pytest.approx(np.log(2))


def test_h10_mahe__uses_log_of_one_plus_value():
    # The docstring says ln(S / O), but the code computes ln((1 + S) / (1 + O)).
    assert he.h10_mahe([3.0], [1.0]) == pytest.approx(np.log(2))


def test_h10_rmshe__uses_log_of_one_plus_value():
    # The docstring says ln(S / O), but the code computes ln((1 + S) / (1 + O)).
    assert he.h10_rmshe([3.0], [1.0]) == pytest.approx(np.log(2))


def test_h1_mhe__hand_computed():
    assert he.h1_mhe(SIM, OBS) == pytest.approx(1 / 3)


def test_h1_mhe__drops_nan_rows():
    check_nan_row_dropped(he.h1_mhe, SIM, OBS, 1 / 3)


def test_h1_mhe__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.h1_mhe([1.0, 2.0], [1.0, 2.0, 3.0])


def test_h1_mhe__perfect_match_is_zero():
    assert he.h1_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h1_mhe__is_scale_invariant():
    assert he.h1_mhe(SIM * 10, OBS * 10) == pytest.approx(he.h1_mhe(SIM, OBS))


def test_h7_mhe__hand_computed():
    assert he.h7_mhe(SIM, OBS) == pytest.approx(2 / 3)


def test_h7_mhe__drops_nan_rows():
    check_nan_row_dropped(he.h7_mhe, SIM, OBS, 2 / 3)


def test_h7_mhe__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.h7_mhe([1.0, 2.0], [1.0, 2.0, 3.0])


def test_h7_mhe__perfect_match_is_zero():
    assert he.h7_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h7_mhe__is_scale_invariant():
    assert he.h7_mhe(SIM * 10, OBS * 10) == pytest.approx(he.h7_mhe(SIM, OBS))


def test_h7_mahe__hand_computed():
    assert he.h7_mahe(SIM, OBS) == pytest.approx(4 / 3)


def test_h7_mahe__drops_nan_rows():
    check_nan_row_dropped(he.h7_mahe, SIM, OBS, 4 / 3)


def test_h7_mahe__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.h7_mahe([1.0, 2.0], [1.0, 2.0, 3.0])


def test_h7_mahe__perfect_match_is_zero():
    assert he.h7_mahe(OBS, OBS) == pytest.approx(0.0)


def test_h7_mahe__is_scale_invariant():
    assert he.h7_mahe(SIM * 10, OBS * 10) == pytest.approx(he.h7_mahe(SIM, OBS))


def test_h7_rmshe__hand_computed():
    assert he.h7_rmshe(SIM, OBS) == pytest.approx(np.sqrt(2))


def test_h7_rmshe__drops_nan_rows():
    check_nan_row_dropped(he.h7_rmshe, SIM, OBS, np.sqrt(2))


def test_h7_rmshe__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.h7_rmshe([1.0, 2.0], [1.0, 2.0, 3.0])


def test_h7_rmshe__perfect_match_is_zero():
    assert he.h7_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h7_rmshe__is_scale_invariant():
    assert he.h7_rmshe(SIM * 10, OBS * 10) == pytest.approx(he.h7_rmshe(SIM, OBS))


def test_h8_mhe__hand_computed():
    assert he.h8_mhe(SIM, OBS) == pytest.approx(1 / 6)


def test_h8_mhe__drops_nan_rows():
    check_nan_row_dropped(he.h8_mhe, SIM, OBS, 1 / 6)


def test_h8_mhe__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.h8_mhe([1.0, 2.0], [1.0, 2.0, 3.0])


def test_h8_mhe__perfect_match_is_zero():
    assert he.h8_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h8_mhe__is_scale_invariant():
    assert he.h8_mhe(SIM * 10, OBS * 10) == pytest.approx(he.h8_mhe(SIM, OBS))


def test_h8_mahe__hand_computed():
    assert he.h8_mahe(SIM, OBS) == pytest.approx(1 / 3)


def test_h8_mahe__drops_nan_rows():
    check_nan_row_dropped(he.h8_mahe, SIM, OBS, 1 / 3)


def test_h8_mahe__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.h8_mahe([1.0, 2.0], [1.0, 2.0, 3.0])


def test_h8_mahe__perfect_match_is_zero():
    assert he.h8_mahe(OBS, OBS) == pytest.approx(0.0)


def test_h8_mahe__is_scale_invariant():
    assert he.h8_mahe(SIM * 10, OBS * 10) == pytest.approx(he.h8_mahe(SIM, OBS))


def test_h8_rmshe__hand_computed():
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(np.sqrt(0.5) / 2)


def test_h8_rmshe__drops_nan_rows():
    check_nan_row_dropped(he.h8_rmshe, SIM, OBS, np.sqrt(0.5) / 2)


def test_h8_rmshe__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.h8_rmshe([1.0, 2.0], [1.0, 2.0, 3.0])


def test_h8_rmshe__perfect_match_is_zero():
    assert he.h8_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h8_rmshe__is_scale_invariant():
    assert he.h8_rmshe(SIM * 10, OBS * 10) == pytest.approx(he.h8_rmshe(SIM, OBS))


def test_h1_mhe__opposite_errors_cancel():
    assert he.h1_mhe([2.0, 2.0], [1.0, 4.0]) == pytest.approx(0.25)
    assert he.h1_mhe([3.0, 1.0], [2.0, 2.0]) == pytest.approx(0.0)


def test_h1_mhe__zero_observation_can_be_removed():
    with pytest.warns(UserWarning, match="zero"):
        result = he.h1_mhe([2.0, 5.0], [1.0, 0.0], remove_zero=True)
    assert result == pytest.approx(1.0)


def test_h7_mhe__normalises_by_one_ratio_for_the_whole_series():
    # The docstring divides each S - O by min(O_i, S_i). The code divides every
    # relative error by the single min of S / O over the whole series.
    ratio = SIM / OBS
    h = (ratio - 1) / np.min(ratio)
    assert he.h7_mhe(SIM, OBS) == pytest.approx(np.mean(h))


def test_h7_mahe__normalises_by_one_ratio_for_the_whole_series():
    # The docstring divides each S - O by min(O_i, S_i). The code divides every
    # relative error by the single min of S / O over the whole series.
    ratio = SIM / OBS
    h = (ratio - 1) / np.min(ratio)
    assert he.h7_mahe(SIM, OBS) == pytest.approx(np.mean(np.abs(h)))


def test_h7_rmshe__normalises_by_one_ratio_for_the_whole_series():
    # The docstring divides each S - O by min(O_i, S_i). The code divides every
    # relative error by the single min of S / O over the whole series.
    ratio = SIM / OBS
    h = (ratio - 1) / np.min(ratio)
    assert he.h7_rmshe(SIM, OBS) == pytest.approx(np.sqrt(np.mean(h**2)))


def test_h8_mhe__normalises_by_one_ratio_for_the_whole_series():
    # The docstring divides each S - O by max(O_i, S_i). The code divides every
    # relative error by the single max of S / O over the whole series.
    ratio = SIM / OBS
    h = (ratio - 1) / np.max(ratio)
    assert he.h8_mhe(SIM, OBS) == pytest.approx(np.mean(h))


def test_h8_mahe__normalises_by_one_ratio_for_the_whole_series():
    # The docstring divides each S - O by max(O_i, S_i). The code divides every
    # relative error by the single max of S / O over the whole series.
    ratio = SIM / OBS
    h = (ratio - 1) / np.max(ratio)
    assert he.h8_mahe(SIM, OBS) == pytest.approx(np.mean(np.abs(h)))


def test_h8_rmshe__normalises_by_one_ratio_for_the_whole_series():
    # The docstring divides each S - O by max(O_i, S_i). The code divides every
    # relative error by the single max of S / O over the whole series.
    ratio = SIM / OBS
    h = (ratio - 1) / np.max(ratio)
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(np.sqrt(np.mean(h**2)))


def test_rmse__hand_computed():
    assert he.rmse(SIM, OBS) == pytest.approx(np.sqrt(14 / 3))


def test_rmse__drops_nan_rows():
    check_nan_row_dropped(he.rmse, SIM, OBS, np.sqrt(14 / 3))


def test_rmse__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.rmse([1.0, 2.0], [1.0, 2.0, 3.0])


def test_rmse__perfect_match_is_zero():
    assert he.rmse(OBS, OBS) == pytest.approx(0.0)


def test_rmse__docstring_example():
    assert he.rmse(DOC_SIM, DOC_OBS) == pytest.approx(0.668331255192114)


def test_rmse__is_symmetric():
    assert he.rmse(OBS, SIM) == pytest.approx(he.rmse(SIM, OBS))


def test_rmse__negative_rows_can_be_removed():
    with pytest.warns(UserWarning, match="negative"):
        result = he.rmse([2.0, -1.0], [1.0, 4.0], remove_neg=True)
    assert result == pytest.approx(1.0)


def test_rmse__replaces_nan_when_asked():
    with pytest.warns(UserWarning, match="replaced"):
        result = he.rmse([np.nan, 2.0], [3.0, 2.0], replace_nan=0.0)
    assert result == pytest.approx(np.sqrt(4.5))


@pytest.mark.xfail(strict=True, reason="bug: replace_inf is ignored without replace_nan")
def test_rmse__replaces_inf_when_only_replace_inf_is_given():
    # treat_values checks replace_nan, not replace_inf, so the row is dropped instead.
    with pytest.warns(UserWarning):
        result = he.rmse([np.inf, 2.0], [3.0, 2.0], replace_inf=0.0)
    assert result == pytest.approx(np.sqrt(4.5))


@pytest.mark.xfail(strict=True, reason="bug: inf becomes NaN when only replace_nan is set")
def test_rmse__drops_inf_rows_when_only_replace_nan_is_given():
    # The inf is overwritten with replace_inf=None, which turns into NaN.
    with pytest.warns(UserWarning):
        result = he.rmse([np.inf, 2.0], [3.0, 2.0], replace_nan=0.0)
    assert result == pytest.approx(0.0)


def test_mape__hand_computed():
    assert he.mape(SIM, OBS) == pytest.approx(200 / 3)


def test_mape__drops_nan_rows():
    check_nan_row_dropped(he.mape, SIM, OBS, 200 / 3)


def test_mape__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.mape([1.0, 2.0], [1.0, 2.0, 3.0])


def test_mape__perfect_match_is_zero():
    assert he.mape(OBS, OBS) == pytest.approx(0.0)


def test_mape__docstring_example():
    assert he.mape(DOC_SIM, DOC_OBS) == pytest.approx(11.639226612630866)


def test_mape__is_relative_to_observed():
    assert he.mape([2.0], [1.0]) == pytest.approx(100.0)
    assert he.mape([1.0], [2.0]) == pytest.approx(50.0)


def test_mape__negative_observations_give_positive_error():
    assert he.mape([-2.0], [-1.0]) == pytest.approx(100.0)


def test_mapd__hand_computed():
    assert he.mapd(SIM, OBS) == pytest.approx(6 / 11)


def test_mapd__drops_nan_rows():
    check_nan_row_dropped(he.mapd, SIM, OBS, 6 / 11)


def test_mapd__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.mapd([1.0, 2.0], [1.0, 2.0, 3.0])


def test_mapd__perfect_match_is_zero():
    assert he.mapd(OBS, OBS) == pytest.approx(0.0)


def test_mapd__docstring_example():
    assert he.mapd(DOC_SIM, DOC_OBS) == pytest.approx(0.10526315789473682)


def test_mapd__returns_fraction_not_percent():
    # The docstring formula has a factor of 100% that the code does not apply.
    assert he.mapd([2.0], [1.0]) == pytest.approx(1.0)


def test_mapd__uses_absolute_observed_sum():
    assert he.mapd([-2.0, 2.0], [-1.0, 1.0]) == pytest.approx(1.0)


def test_nse__hand_computed():
    assert he.nse(SIM, OBS) == pytest.approx(-2 / 19)


def test_nse__drops_nan_rows():
    check_nan_row_dropped(he.nse, SIM, OBS, -2 / 19)


def test_nse__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.nse([1.0, 2.0], [1.0, 2.0, 3.0])


def test_nse__docstring_example():
    assert he.nse(DOC_SIM, DOC_OBS) == pytest.approx(0.922093023255814)


def test_nse__perfect_match_is_one():
    assert he.nse(OBS, OBS) == pytest.approx(1.0)


def test_nse__predicting_observed_mean_is_zero():
    assert he.nse(np.full(3, OBS.mean()), OBS) == pytest.approx(0.0)


def test_pearson_r__hand_computed():
    assert he.pearson_r(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0])) == pytest.approx(0.5)


def test_pearson_r__drops_nan_rows():
    check_nan_row_dropped(he.pearson_r, np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0]), 0.5)


def test_pearson_r__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.pearson_r([1.0, 2.0], [1.0, 2.0, 3.0])


def test_pearson_r__docstring_example():
    assert he.pearson_r(DOC_SIM, DOC_OBS) == pytest.approx(0.9610793632835262)


def test_pearson_r__is_symmetric():
    assert he.pearson_r(np.array([1.0, 3.0, 2.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(he.pearson_r(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0])))


def test_pearson_r__ignores_shift_and_positive_scale():
    assert he.pearson_r(5 * DOC_SIM + 7, DOC_OBS) == pytest.approx(he.pearson_r(DOC_SIM, DOC_OBS))


def test_acc__hand_computed():
    assert he.acc(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0])) == pytest.approx(1 / 3)


def test_acc__drops_nan_rows():
    check_nan_row_dropped(he.acc, np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0]), 1 / 3)


def test_acc__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.acc([1.0, 2.0], [1.0, 2.0, 3.0])


def test_acc__docstring_example():
    assert he.acc(DOC_SIM, DOC_OBS) == pytest.approx(0.8008994694029383)


def test_acc__is_symmetric():
    assert he.acc(np.array([1.0, 3.0, 2.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(he.acc(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0])))


def test_acc__ignores_shift_and_positive_scale():
    assert he.acc(5 * DOC_SIM + 7, DOC_OBS) == pytest.approx(he.acc(DOC_SIM, DOC_OBS))


def test_pearson_r__perfect_positive_is_one():
    assert he.pearson_r(2 * OBS + 1, OBS) == pytest.approx(1.0)


def test_pearson_r__perfect_negative_is_minus_one():
    assert he.pearson_r(-OBS, OBS) == pytest.approx(-1.0)


def test_acc__perfect_match_is_n_minus_1_over_n():
    # Sample std (ddof=1) is combined with division by n, so a perfect match is below 1.
    for n in (3, 10, 100):
        x = np.arange(n, dtype=float)
        assert he.acc(x, x) == pytest.approx((n - 1) / n)


def test_acc__equals_scaled_pearson_r():
    expected = he.pearson_r(DOC_SIM, DOC_OBS) * 5 / 6
    assert he.acc(DOC_SIM, DOC_OBS) == pytest.approx(expected)


def test_mean_var__hand_computed():
    assert he.mean_var(LOG_SIM, LOG_OBS) == pytest.approx(14 / 9)


def test_mean_var__drops_nan_rows():
    check_nan_row_dropped(he.mean_var, LOG_SIM, LOG_OBS, 14 / 9)


def test_mean_var__rejects_length_mismatch():
    with pytest.raises(ValueError, match="same size"):
        he.mean_var([1.0, 2.0], [1.0, 2.0, 3.0])


def test_mean_var__perfect_match_is_zero():
    assert he.mean_var(LOG_OBS, LOG_OBS) == pytest.approx(0.0)


def test_mean_var__docstring_example():
    assert np.round(he.mean_var(DOC_SIM, DOC_OBS), 6) == pytest.approx(0.010641)


def test_mean_var__constant_log_offset_is_zero():
    obs = np.array([1.0, 4.0, 6.0])
    sim = np.expm1(np.log1p(obs) + 0.7)
    assert he.mean_var(sim, obs) == pytest.approx(0.0)


def test_mean_var__is_variance_of_log_differences():
    # The docstring says var(ln O) - var(ln S). Here that would be 0, since S is O reversed.
    obs = np.expm1([1.0, 3.0])
    assert he.mean_var(obs[::-1], obs) == pytest.approx(4.0)


def test_mle__docstring_example():
    obs = np.array([4.7, 6, 10, 2.5, 4, 6.8])
    assert he.mle(DOC_SIM, obs) == pytest.approx(0.002961767058151136)


def test_male__docstring_example():
    obs = np.array([4.7, 6, 10, 2.5, 4, 6.8])
    assert np.round(he.male(DOC_SIM, obs), 6) == pytest.approx(0.090417)


def test_msle__docstring_example():
    obs = np.array([4.7, 6, 10, 2.5, 4, 6.8])
    assert np.round(he.msle(DOC_SIM, obs), 6) == pytest.approx(0.010426)


def test_h1_mhe__docstring_example():
    assert he.h1_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.002106551840594386)


def test_h7_mhe__docstring_example():
    assert he.h7_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.0026331898007430263)


def test_h7_mahe__docstring_example():
    assert he.h7_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.14549033265788583)


def test_h7_rmshe__docstring_example():
    assert he.h7_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.16081964067090945)


def test_h8_mhe__docstring_example():
    assert he.h8_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.0018056158633666466)


def test_h8_mahe__docstring_example():
    assert he.h8_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.099764799536836)


def test_h8_rmshe__docstring_example():
    assert he.h8_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.11027632503148076)


def test_h10_mhe__docstring_example():
    assert he.h10_mhe(DOC_SIM, DOC_OBS) == pytest.approx(-0.0012578676058971154)


def test_h10_mahe__docstring_example():
    assert np.round(he.h10_mahe(DOC_SIM, DOC_OBS), 6) == pytest.approx(0.094636)


def test_h10_rmshe__docstring_example():
    assert np.round(he.h10_rmshe(DOC_SIM, DOC_OBS), 6) == pytest.approx(0.103161)
