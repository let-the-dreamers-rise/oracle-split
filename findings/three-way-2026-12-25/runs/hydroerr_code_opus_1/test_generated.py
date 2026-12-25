"""Unit tests for a selection of the metrics in HydroErr/HydroErr.py.

Expected values are either the documented docstring examples or worked out by hand from small
inputs (the arithmetic is in the comments), not copied from the output of the code.

Where the code disagrees with its own docstring, the documented behaviour is asserted in a strict
xfail test, so the disagreement stays visible and the test reports when it is resolved.
"""

from math import e, log, sqrt

import numpy as np
import pytest

import HydroErr.HydroErr as he

NAN = float("nan")
INF = float("inf")

# Data used by the docstring examples. The log error metrics use a different last observation.
DOC_SIM = np.array([5, 7, 9, 2, 4.5, 6.7])
DOC_OBS = np.array([4.7, 6, 10, 2.5, 4, 7])
DOC_OBS_LOG = np.array([4.7, 6, 10, 2.5, 4, 6.8])

# Small data for hand calculation:
#   S - O     = 1, 2, -3
#   S / O     = 2, 3/2, 1/2
#   (1+S)/(1+O) = 3/2, 7/5, 4/7
SIM = [2, 6, 3]
OBS = [1, 4, 6]


def approx(value):
    return pytest.approx(value, rel=1e-9, abs=1e-12)


def known_mismatch(reason):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


# The checks below cover the arguments that every metric shares. SIM/OBS are the rows that must
# survive the treatment, and each metric has a separate test that pins its values.


def check_drops_nan_and_inf_rows(metric):
    sim = [2, NAN, 6, 5, 9, 3]
    obs = [1, 5, 4, NAN, INF, 6]
    with pytest.warns(UserWarning, match="removed"):
        result = metric(sim, obs)
    assert result == approx(metric(SIM, OBS))


def check_replaces_nan_and_inf(metric):
    sim = [2, NAN, 6, 3, 8]
    obs = [1, 4, INF, 6, 7]
    with pytest.warns(UserWarning, match="have been replaced"):
        result = metric(sim, obs, replace_nan=5, replace_inf=9)
    assert result == approx(metric([2, 5, 6, 3, 8], [1, 4, 9, 6, 7]))


def check_remove_zero(metric):
    sim = [2, 0, 6, 5, 3]
    obs = [1, 5, 4, 0, 6]
    with pytest.warns(UserWarning, match="contained zero values"):
        result = metric(sim, obs, remove_zero=True)
    assert result == approx(metric(SIM, OBS))
    with np.errstate(all="ignore"):
        assert metric(sim, obs) != approx(metric(SIM, OBS))  # zeros are kept by default


def check_remove_neg(metric):
    sim = [2, -0.5, 6, 5, 3]
    obs = [1, 5, 4, -0.25, 6]
    with pytest.warns(UserWarning, match="contained negative values"):
        result = metric(sim, obs, remove_neg=True)
    assert result == approx(metric(SIM, OBS))
    assert metric(sim, obs) != approx(metric(SIM, OBS))  # negatives are kept by default


def check_rejects_bad_shapes(metric):
    with pytest.raises(ValueError, match="not the same size"):
        metric([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="simulated array is not one dimensional"):
        metric([[1, 2], [3, 4]], [1, 2])
    with pytest.raises(ValueError, match="observed array is not one dimensional"):
        metric([1, 2], [[1, 2], [3, 4]])


# --------------------------------------------------------------------------------------- rmse


def test_rmse__docstring_example():
    assert he.rmse(DOC_SIM, DOC_OBS) == approx(0.668331255192114)


def test_rmse__hand_computed():
    assert he.rmse(SIM, OBS) == approx(sqrt((1 + 4 + 9) / 3))


def test_rmse__perfect_match_is_zero():
    assert he.rmse(OBS, OBS) == 0


def test_rmse__constant_offset_gives_the_offset():
    assert he.rmse([-2, 1, 7], [1, 4, 10]) == approx(3)


def test_rmse__symmetric_in_its_arguments():
    assert he.rmse(OBS, SIM) == approx(he.rmse(SIM, OBS))


def test_rmse__does_not_modify_its_inputs():
    sim, obs = np.array([2, NAN, 6.0]), np.array([1, 4, INF])
    with pytest.warns(UserWarning):
        he.rmse(sim, obs, replace_nan=5, replace_inf=9)
    np.testing.assert_array_equal(sim, [2, NAN, 6])
    np.testing.assert_array_equal(obs, [1, 4, INF])


def test_rmse__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.rmse)


def test_rmse__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.rmse)


@known_mismatch("treat_values tests replace_nan where it should test replace_inf")
def test_rmse__replace_inf_works_without_replace_nan():
    with pytest.warns(UserWarning):
        result = he.rmse([2, INF], [1, 4], replace_inf=6)
    assert result == approx(sqrt((1 + 4) / 2))  # the inf row is dropped instead, giving 1


@known_mismatch("treat_values tests replace_nan where it should test replace_inf")
def test_rmse__inf_rows_dropped_when_only_replace_nan_given():
    with pytest.warns(UserWarning):
        result = he.rmse([2.0, INF, 6.0], [1.0, 4.0, 4.0], replace_nan=5)
    # The inf is replaced with None instead: NaN for float arrays, TypeError if one is integer
    assert result == approx(sqrt((1 + 4) / 2))


def test_rmse__remove_zero():
    check_remove_zero(he.rmse)


def test_rmse__remove_neg():
    check_remove_neg(he.rmse)


def test_rmse__rejects_bad_shapes():
    check_rejects_bad_shapes(he.rmse)


# ---------------------------------------------------------------------------------------- mle


def test_mle__docstring_example():
    assert he.mle(DOC_SIM, DOC_OBS_LOG) == approx(0.002961767058151136)


def test_mle__hand_computed():
    # The code uses ln(1 + x): ln(3/2 * 7/5 * 4/7) / 3
    assert he.mle(SIM, OBS) == approx(log(1.2) / 3)


@known_mismatch("docstring says ln(S/O), code computes ln((1+S)/(1+O))")
def test_mle__documented_log_ratio():
    assert he.mle(SIM, OBS) == approx(log(2 * 1.5 * 0.5) / 3)


def test_mle__perfect_match_is_zero():
    assert he.mle(OBS, OBS) == 0


def test_mle__sign_shows_over_or_under_prediction():
    assert he.mle([2, 6], [1, 4]) > 0
    assert he.mle([1, 4], [2, 6]) == approx(-he.mle([2, 6], [1, 4]))


def test_mle__opposite_errors_cancel():
    assert he.mle([2, 5], [5, 2]) == approx(0)


def test_mle__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.mle)


def test_mle__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.mle)


def test_mle__remove_zero():
    check_remove_zero(he.mle)


def test_mle__remove_neg():
    check_remove_neg(he.mle)


def test_mle__rejects_bad_shapes():
    check_rejects_bad_shapes(he.mle)


# --------------------------------------------------------------------------------------- male


def test_male__docstring_example():
    assert he.male(DOC_SIM, DOC_OBS_LOG) == pytest.approx(0.090417, abs=5e-7)


def test_male__hand_computed():
    # The code uses ln(1 + x): (ln 3/2 + ln 7/5 + ln 7/4) / 3
    assert he.male(SIM, OBS) == approx(log(1.5 * 1.4 * 1.75) / 3)


@known_mismatch("docstring says ln(S/O), code computes ln((1+S)/(1+O))")
def test_male__documented_log_ratio():
    assert he.male(SIM, OBS) == approx(log(2 * 1.5 * 2) / 3)


def test_male__perfect_match_is_zero():
    assert he.male(OBS, OBS) == 0


def test_male__opposite_errors_do_not_cancel():
    # |ln(3/6)| and |ln(6/3)| are both ln 2
    assert he.male([2, 5], [5, 2]) == approx(log(2))


def test_male__symmetric_in_its_arguments():
    assert he.male(OBS, SIM) == approx(he.male(SIM, OBS))


def test_male__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.male)


def test_male__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.male)


def test_male__remove_zero():
    check_remove_zero(he.male)


def test_male__remove_neg():
    check_remove_neg(he.male)


def test_male__rejects_bad_shapes():
    check_rejects_bad_shapes(he.male)


# --------------------------------------------------------------------------------------- msle


def test_msle__docstring_example():
    assert he.msle(DOC_SIM, DOC_OBS_LOG) == pytest.approx(0.010426, abs=5e-7)


def test_msle__hand_computed():
    # The code uses ln(1 + x)
    expected = (log(1.5) ** 2 + log(1.4) ** 2 + log(1.75) ** 2) / 3
    assert he.msle(SIM, OBS) == approx(expected)


@known_mismatch("docstring says ln(S/O), code computes ln((1+S)/(1+O))")
def test_msle__documented_log_ratio():
    assert he.msle(SIM, OBS) == approx((2 * log(2) ** 2 + log(1.5) ** 2) / 3)


def test_msle__perfect_match_is_zero():
    assert he.msle(OBS, OBS) == 0


def test_msle__squares_each_log_error():
    # Log errors of 1, -2 and 3: (1 + 4 + 9) / 3
    sim, obs = [e - 1, 0, e**3 - 1], [0, e**2 - 1, 0]
    assert he.msle(sim, obs) == approx(14 / 3)


def test_msle__symmetric_in_its_arguments():
    assert he.msle(OBS, SIM) == approx(he.msle(SIM, OBS))


def test_msle__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.msle)


def test_msle__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.msle)


def test_msle__remove_zero():
    check_remove_zero(he.msle)


def test_msle__remove_neg():
    check_remove_neg(he.msle)


def test_msle__rejects_bad_shapes():
    check_rejects_bad_shapes(he.msle)


# ---------------------------------------------------------------------------------- pearson_r


def test_pearson_r__docstring_example():
    assert he.pearson_r(DOC_SIM, DOC_OBS) == approx(0.9610793632835262)


def test_pearson_r__hand_computed():
    # Deviations S: -5/3, 7/3, -2/3 and O: -8/3, 1/3, 7/3
    # Cross product 33/9, sums of squares 78/9 and 114/9
    assert he.pearson_r(SIM, OBS) == approx(33 / sqrt(78 * 114))


def test_pearson_r__positive_linear_relation_is_one():
    assert he.pearson_r([5, 7, 13], [1, 2, 5]) == approx(1)  # S = 2 * O + 3


def test_pearson_r__negative_linear_relation_is_minus_one():
    assert he.pearson_r([-1, -2, -5], [1, 2, 5]) == approx(-1)


def test_pearson_r__uncorrelated_is_zero():
    assert he.pearson_r([1, 0, 1], [1, 2, 3]) == approx(0)


def test_pearson_r__constant_input_is_nan():
    with np.errstate(invalid="ignore"):
        assert np.isnan(he.pearson_r([3, 3, 3], [1, 2, 5]))


def test_pearson_r__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.pearson_r)


def test_pearson_r__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.pearson_r)


def test_pearson_r__remove_zero():
    check_remove_zero(he.pearson_r)


def test_pearson_r__remove_neg():
    check_remove_neg(he.pearson_r)


def test_pearson_r__rejects_bad_shapes():
    check_rejects_bad_shapes(he.pearson_r)


# ---------------------------------------------------------------------------------------- acc


def test_acc__docstring_example():
    assert he.acc(DOC_SIM, DOC_OBS) == approx(0.8008994694029383)


def test_acc__hand_computed():
    # Cross product 33/9, sample variances (n - 1) 78/18 and 114/18, divided by n = 3
    assert he.acc(SIM, OBS) == approx((33 / 9) / (3 * sqrt(78 / 18 * 114 / 18)))


@known_mismatch("divides by n but uses n-1 standard deviations, so the maximum is (n-1)/n")
def test_acc__documented_maximum_of_one():
    assert he.acc([5, 7, 13], [1, 2, 5]) == approx(1)  # S = 2 * O + 3; the code gives 2/3


def test_acc__sign_follows_the_direction_of_the_relation():
    assert he.acc([1, 2, 5], [1, 2, 5]) > 0
    assert he.acc([-1, -2, -5], [1, 2, 5]) == approx(-he.acc([1, 2, 5], [1, 2, 5]))


def test_acc__uncorrelated_is_zero():
    assert he.acc([1, 0, 1], [1, 2, 3]) == approx(0)


def test_acc__unchanged_by_shift_and_positive_scale():
    shifted = [10 * s + 4 for s in SIM]
    assert he.acc(shifted, OBS) == approx(he.acc(SIM, OBS))


def test_acc__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.acc)


def test_acc__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.acc)


def test_acc__remove_zero():
    check_remove_zero(he.acc)


def test_acc__remove_neg():
    check_remove_neg(he.acc)


def test_acc__rejects_bad_shapes():
    check_rejects_bad_shapes(he.acc)


# --------------------------------------------------------------------------------------- mape


def test_mape__docstring_example():
    assert he.mape(DOC_SIM, DOC_OBS) == approx(11.639226612630866)


def test_mape__hand_computed_in_percent():
    # Relative errors 1, 1/2 and 1/2
    assert he.mape(SIM, OBS) == approx(100 * 2 / 3)


def test_mape__perfect_match_is_zero():
    assert he.mape(OBS, OBS) == 0


def test_mape__divides_by_observed_not_simulated():
    assert he.mape([2], [1]) == approx(100)
    assert he.mape([1], [2]) == approx(50)


def test_mape__negative_observations_give_positive_error():
    assert he.mape([-1, -6], [-2, -4]) == approx(50)


def test_mape__zero_observation_is_infinite():
    with np.errstate(divide="ignore"):
        assert he.mape([1, 2], [0, 2]) == INF


def test_mape__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.mape)


def test_mape__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.mape)


def test_mape__remove_zero():
    check_remove_zero(he.mape)


def test_mape__remove_neg():
    check_remove_neg(he.mape)


def test_mape__rejects_bad_shapes():
    check_rejects_bad_shapes(he.mape)


# --------------------------------------------------------------------------------------- mapd


def test_mapd__docstring_example():
    assert he.mapd(DOC_SIM, DOC_OBS) == approx(0.10526315789473682)


def test_mapd__hand_computed_as_a_fraction():
    # (1 + 2 + 3) / (1 + 4 + 6)
    assert he.mapd(SIM, OBS) == approx(6 / 11)


@known_mismatch("docstring formula has a factor of 100%, code returns a fraction")
def test_mapd__documented_percentage():
    assert he.mapd(SIM, OBS) == approx(100 * 6 / 11)


def test_mapd__perfect_match_is_zero():
    assert he.mapd(OBS, OBS) == 0


def test_mapd__uses_magnitude_of_negative_observations():
    # (1 + 1) / (2 + 2); without the absolute value the denominator would be 0
    assert he.mapd([-1, 3], [-2, 2]) == approx(0.5)


def test_mapd__zero_observation_is_allowed():
    assert he.mapd([1, 4], [0, 4]) == approx(0.25)


def test_mapd__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.mapd)


def test_mapd__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.mapd)


def test_mapd__remove_zero():
    check_remove_zero(he.mapd)


def test_mapd__remove_neg():
    check_remove_neg(he.mapd)


def test_mapd__rejects_bad_shapes():
    check_rejects_bad_shapes(he.mapd)


# ---------------------------------------------------------------------------------------- nse


def test_nse__docstring_example():
    assert he.nse(DOC_SIM, DOC_OBS) == approx(0.922093023255814)


def test_nse__hand_computed():
    # Squared errors sum to 14; squared deviations of O from its mean 11/3 sum to 114/9
    assert he.nse(SIM, OBS) == approx(1 - 14 / (114 / 9))


def test_nse__perfect_match_is_one():
    assert he.nse(OBS, OBS) == 1


def test_nse__predicting_the_observed_mean_is_zero():
    assert he.nse([3, 3, 3], [1, 2, 6]) == approx(0)


def test_nse__worse_than_the_mean_is_negative():
    # Squared errors 4 + 0 + 4, squared deviations 1 + 0 + 1
    assert he.nse([3, 2, 1], [1, 2, 3]) == approx(-3)


def test_nse__constant_observations_give_minus_infinity():
    with np.errstate(divide="ignore"):
        assert he.nse([1, 2, 3], [2, 2, 2]) == -INF


def test_nse__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.nse)


def test_nse__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.nse)


def test_nse__remove_zero():
    check_remove_zero(he.nse)


def test_nse__remove_neg():
    check_remove_neg(he.nse)


def test_nse__rejects_bad_shapes():
    check_rejects_bad_shapes(he.nse)


# ------------------------------------------------------------------------------------- h1_mhe


def test_h1_mhe__docstring_example():
    assert he.h1_mhe(DOC_SIM, DOC_OBS) == approx(0.002106551840594386)


def test_h1_mhe__hand_computed():
    # Relative errors 1, 1/2 and -1/2
    assert he.h1_mhe(SIM, OBS) == approx(1 / 3)


def test_h1_mhe__perfect_match_is_zero():
    assert he.h1_mhe(OBS, OBS) == 0


def test_h1_mhe__opposite_errors_cancel():
    assert he.h1_mhe([1, 3], [2, 2]) == approx(0)


def test_h1_mhe__divides_by_observed_not_simulated():
    assert he.h1_mhe([2], [1]) == approx(1)
    assert he.h1_mhe([1], [2]) == approx(-0.5)


def test_h1_mhe__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.h1_mhe)


def test_h1_mhe__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.h1_mhe)


def test_h1_mhe__remove_zero():
    check_remove_zero(he.h1_mhe)


def test_h1_mhe__remove_neg():
    check_remove_neg(he.h1_mhe)


def test_h1_mhe__rejects_bad_shapes():
    check_rejects_bad_shapes(he.h1_mhe)


# ----------------------------------------------------------------------------------------- h7
# The docstring divides each error by min(O_i, S_i). The code divides every S/O - 1 by the
# smallest S/O in the whole series. Both agree when the smallest ratio is exactly 1, which is
# the case for this data: ratios 1, 2, 3/2 give H = 0, 1, 1/2.
H7_SIM, H7_OBS = [4, 6, 3], [4, 3, 2]
H7_REASON = "code divides by the smallest S/O of the series, not by each min(O_i, S_i)"


def test_h7_mhe__docstring_example():
    assert he.h7_mhe(DOC_SIM, DOC_OBS) == approx(0.0026331898007430263)


def test_h7_mhe__hand_computed():
    assert he.h7_mhe(H7_SIM, H7_OBS) == approx(0.5)


@known_mismatch(H7_REASON)
def test_h7_mhe__documented_elementwise_minimum():
    # H = 1/1, 2/4, -3/3
    assert he.h7_mhe(SIM, OBS) == approx(0.5 / 3)


def test_h7_mhe__perfect_match_is_zero():
    assert he.h7_mhe(OBS, OBS) == 0


def test_h7_mhe__uniform_underprediction_is_negative():
    assert he.h7_mhe([1, 2, 5], [2, 4, 10]) == approx(-1)  # (S - O) / S


def test_h7_mhe__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.h7_mhe)


def test_h7_mhe__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.h7_mhe)


def test_h7_mhe__remove_zero():
    check_remove_zero(he.h7_mhe)


def test_h7_mhe__remove_neg():
    check_remove_neg(he.h7_mhe)


def test_h7_mhe__rejects_bad_shapes():
    check_rejects_bad_shapes(he.h7_mhe)


def test_h7_mahe__docstring_example():
    assert he.h7_mahe(DOC_SIM, DOC_OBS) == approx(0.14549033265788583)


def test_h7_mahe__hand_computed():
    assert he.h7_mahe(H7_SIM, H7_OBS) == approx(0.5)


@known_mismatch(H7_REASON)
def test_h7_mahe__documented_elementwise_minimum():
    # |H| = 1/1, 2/4, 3/3
    assert he.h7_mahe(SIM, OBS) == approx(2.5 / 3)


def test_h7_mahe__perfect_match_is_zero():
    assert he.h7_mahe(OBS, OBS) == 0


def test_h7_mahe__uniform_underprediction_is_positive():
    assert he.h7_mahe([1, 2, 5], [2, 4, 10]) == approx(1)


def test_h7_mahe__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.h7_mahe)


def test_h7_mahe__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.h7_mahe)


def test_h7_mahe__remove_zero():
    check_remove_zero(he.h7_mahe)


def test_h7_mahe__remove_neg():
    check_remove_neg(he.h7_mahe)


def test_h7_mahe__rejects_bad_shapes():
    check_rejects_bad_shapes(he.h7_mahe)


def test_h7_rmshe__docstring_example():
    assert he.h7_rmshe(DOC_SIM, DOC_OBS) == approx(0.16081964067090945)


def test_h7_rmshe__hand_computed():
    assert he.h7_rmshe(H7_SIM, H7_OBS) == approx(sqrt((0 + 1 + 0.25) / 3))


@known_mismatch(H7_REASON)
def test_h7_rmshe__documented_elementwise_minimum():
    # H**2 = 1, 1/4, 1
    assert he.h7_rmshe(SIM, OBS) == approx(sqrt(2.25 / 3))


def test_h7_rmshe__perfect_match_is_zero():
    assert he.h7_rmshe(OBS, OBS) == 0


def test_h7_rmshe__uniform_underprediction_is_positive():
    assert he.h7_rmshe([1, 2, 5], [4, 8, 20]) == approx(3)  # |S - O| / S


def test_h7_rmshe__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.h7_rmshe)


def test_h7_rmshe__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.h7_rmshe)


def test_h7_rmshe__remove_zero():
    check_remove_zero(he.h7_rmshe)


def test_h7_rmshe__remove_neg():
    check_remove_neg(he.h7_rmshe)


def test_h7_rmshe__rejects_bad_shapes():
    check_rejects_bad_shapes(he.h7_rmshe)


# ----------------------------------------------------------------------------------------- h8
# As for h7, with the maximum. Both definitions agree when the largest ratio is exactly 1, which
# is the case for this data: ratios 1, 1/2, 1/4 give H = 0, -1/2, -3/4.
H8_SIM, H8_OBS = [4, 3, 2], [4, 6, 8]
H8_REASON = "code divides by the largest S/O of the series, not by each max(O_i, S_i)"


def test_h8_mhe__docstring_example():
    assert he.h8_mhe(DOC_SIM, DOC_OBS) == approx(0.0018056158633666466)


def test_h8_mhe__hand_computed():
    assert he.h8_mhe(H8_SIM, H8_OBS) == approx(-1.25 / 3)


@known_mismatch(H8_REASON)
def test_h8_mhe__documented_elementwise_maximum():
    # H = 1/2, 2/6, -3/6
    assert he.h8_mhe(SIM, OBS) == approx(1 / 9)


def test_h8_mhe__perfect_match_is_zero():
    assert he.h8_mhe(OBS, OBS) == 0


def test_h8_mhe__uniform_overprediction_is_positive():
    assert he.h8_mhe([4, 8, 20], [1, 2, 5]) == approx(0.75)  # (S - O) / S


def test_h8_mhe__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.h8_mhe)


def test_h8_mhe__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.h8_mhe)


def test_h8_mhe__remove_zero():
    check_remove_zero(he.h8_mhe)


def test_h8_mhe__remove_neg():
    check_remove_neg(he.h8_mhe)


def test_h8_mhe__rejects_bad_shapes():
    check_rejects_bad_shapes(he.h8_mhe)


def test_h8_mahe__docstring_example():
    assert he.h8_mahe(DOC_SIM, DOC_OBS) == approx(0.099764799536836)


def test_h8_mahe__hand_computed():
    assert he.h8_mahe(H8_SIM, H8_OBS) == approx(1.25 / 3)


@known_mismatch(H8_REASON)
def test_h8_mahe__documented_elementwise_maximum():
    # |H| = 1/2, 2/6, 3/6
    assert he.h8_mahe(SIM, OBS) == approx(4 / 9)


def test_h8_mahe__perfect_match_is_zero():
    assert he.h8_mahe(OBS, OBS) == 0


def test_h8_mahe__uniform_overprediction():
    assert he.h8_mahe([4, 8, 20], [1, 2, 5]) == approx(0.75)


def test_h8_mahe__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.h8_mahe)


def test_h8_mahe__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.h8_mahe)


def test_h8_mahe__remove_zero():
    check_remove_zero(he.h8_mahe)


def test_h8_mahe__remove_neg():
    check_remove_neg(he.h8_mahe)


def test_h8_mahe__rejects_bad_shapes():
    check_rejects_bad_shapes(he.h8_mahe)


def test_h8_rmshe__docstring_example():
    assert he.h8_rmshe(DOC_SIM, DOC_OBS) == approx(0.11027632503148076)


def test_h8_rmshe__hand_computed():
    assert he.h8_rmshe(H8_SIM, H8_OBS) == approx(sqrt((0 + 0.25 + 0.5625) / 3))


@known_mismatch(H8_REASON)
def test_h8_rmshe__documented_elementwise_maximum():
    # H**2 = 1/4, 1/9, 1/4
    assert he.h8_rmshe(SIM, OBS) == approx(sqrt(11 / 54))


def test_h8_rmshe__perfect_match_is_zero():
    assert he.h8_rmshe(OBS, OBS) == 0


def test_h8_rmshe__uniform_overprediction():
    assert he.h8_rmshe([4, 8, 20], [1, 2, 5]) == approx(0.75)


def test_h8_rmshe__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.h8_rmshe)


def test_h8_rmshe__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.h8_rmshe)


def test_h8_rmshe__remove_zero():
    check_remove_zero(he.h8_rmshe)


def test_h8_rmshe__remove_neg():
    check_remove_neg(he.h8_rmshe)


def test_h8_rmshe__rejects_bad_shapes():
    check_rejects_bad_shapes(he.h8_rmshe)


# ---------------------------------------------------------------------------------------- h10
H10_REASON = "docstring says ln(S/O), code computes ln((1+S)/(1+O))"


def test_h10_mhe__docstring_example():
    assert he.h10_mhe(DOC_SIM, DOC_OBS) == approx(-0.0012578676058971154)


def test_h10_mhe__hand_computed():
    # The code uses ln(1 + x): ln(3/2 * 7/5 * 4/7) / 3
    assert he.h10_mhe(SIM, OBS) == approx(log(1.2) / 3)


@known_mismatch(H10_REASON)
def test_h10_mhe__documented_log_ratio():
    assert he.h10_mhe(SIM, OBS) == approx(log(2 * 1.5 * 0.5) / 3)


def test_h10_mhe__perfect_match_is_zero():
    assert he.h10_mhe(OBS, OBS) == 0


def test_h10_mhe__swapping_the_arguments_flips_the_sign():
    assert he.h10_mhe([2, 6], [1, 4]) > 0
    assert he.h10_mhe([1, 4], [2, 6]) == approx(-he.h10_mhe([2, 6], [1, 4]))


def test_h10_mhe__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.h10_mhe)


def test_h10_mhe__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.h10_mhe)


def test_h10_mhe__remove_zero():
    check_remove_zero(he.h10_mhe)


def test_h10_mhe__remove_neg():
    check_remove_neg(he.h10_mhe)


def test_h10_mhe__rejects_bad_shapes():
    check_rejects_bad_shapes(he.h10_mhe)


def test_h10_mahe__docstring_example():
    assert he.h10_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.094636, abs=5e-7)


def test_h10_mahe__hand_computed():
    # The code uses ln(1 + x): (ln 3/2 + ln 7/5 + ln 7/4) / 3
    assert he.h10_mahe(SIM, OBS) == approx(log(1.5 * 1.4 * 1.75) / 3)


@known_mismatch(H10_REASON)
def test_h10_mahe__documented_log_ratio():
    assert he.h10_mahe(SIM, OBS) == approx(log(2 * 1.5 * 2) / 3)


def test_h10_mahe__perfect_match_is_zero():
    assert he.h10_mahe(OBS, OBS) == 0


def test_h10_mahe__opposite_errors_do_not_cancel():
    # |ln(3/6)| and |ln(6/3)| are both ln 2
    assert he.h10_mahe([2, 5], [5, 2]) == approx(log(2))


def test_h10_mahe__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.h10_mahe)


def test_h10_mahe__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.h10_mahe)


def test_h10_mahe__remove_zero():
    check_remove_zero(he.h10_mahe)


def test_h10_mahe__remove_neg():
    check_remove_neg(he.h10_mahe)


def test_h10_mahe__rejects_bad_shapes():
    check_rejects_bad_shapes(he.h10_mahe)


def test_h10_rmshe__docstring_example():
    assert he.h10_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.103161, abs=5e-7)


def test_h10_rmshe__hand_computed():
    # The code uses ln(1 + x)
    expected = sqrt((log(1.5) ** 2 + log(1.4) ** 2 + log(1.75) ** 2) / 3)
    assert he.h10_rmshe(SIM, OBS) == approx(expected)


@known_mismatch(H10_REASON)
def test_h10_rmshe__documented_log_ratio():
    assert he.h10_rmshe(SIM, OBS) == approx(sqrt((2 * log(2) ** 2 + log(1.5) ** 2) / 3))


def test_h10_rmshe__perfect_match_is_zero():
    assert he.h10_rmshe(OBS, OBS) == 0


def test_h10_rmshe__root_of_mean_squared_log_errors():
    # Log errors of 1, -2 and 3: sqrt((1 + 4 + 9) / 3)
    sim, obs = [e - 1, 0, e**3 - 1], [0, e**2 - 1, 0]
    assert he.h10_rmshe(sim, obs) == approx(sqrt(14 / 3))


def test_h10_rmshe__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.h10_rmshe)


def test_h10_rmshe__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.h10_rmshe)


def test_h10_rmshe__remove_zero():
    check_remove_zero(he.h10_rmshe)


def test_h10_rmshe__remove_neg():
    check_remove_neg(he.h10_rmshe)


def test_h10_rmshe__rejects_bad_shapes():
    check_rejects_bad_shapes(he.h10_rmshe)


# ----------------------------------------------------------------------------------- mean_var


def test_mean_var__docstring_example():
    assert he.mean_var(DOC_SIM, DOC_OBS) == pytest.approx(0.010641, abs=5e-7)


def test_mean_var__hand_computed():
    # The code takes the population variance of ln(1+O) - ln(1+S), here -1, 2, -3:
    # mean of squares 14/3 minus squared mean 4/9
    sim, obs = [e - 1, 0, e**3 - 1], [0, e**2 - 1, 0]
    assert he.mean_var(sim, obs) == approx(14 / 3 - 4 / 9)


@known_mismatch("docstring says var(ln O) - var(ln S), code computes var(ln(1+O) - ln(1+S))")
def test_mean_var__documented_difference_of_variances():
    assert he.mean_var(SIM, OBS) == approx(np.var(np.log(OBS)) - np.var(np.log(SIM)))


def test_mean_var__perfect_match_is_zero():
    assert he.mean_var(OBS, OBS) == 0


def test_mean_var__constant_log_offset_is_zero():
    assert he.mean_var([1, 3, 9], [3, 7, 19]) == approx(0)  # 1 + O = 2 * (1 + S)


def test_mean_var__drops_nan_and_inf_rows():
    check_drops_nan_and_inf_rows(he.mean_var)


def test_mean_var__replaces_nan_and_inf():
    check_replaces_nan_and_inf(he.mean_var)


def test_mean_var__remove_zero():
    check_remove_zero(he.mean_var)


def test_mean_var__remove_neg():
    check_remove_neg(he.mean_var)


def test_mean_var__rejects_bad_shapes():
    check_rejects_bad_shapes(he.mean_var)
