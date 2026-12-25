"""Unit tests for a selection of the metrics in ``HydroErr/HydroErr.py``.

Expected values are worked out by hand from small inputs, or taken from the docstring examples.
Tests marked ``xfail(strict=True)`` assert documented behaviour that the code does not deliver
today; they will start failing the run (as XPASS) once the code is fixed, so the mark gets removed.
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

# Inputs used by every docstring example (mle, male and msle use 6.8 as the last observation).
DOC_SIM = np.array([5, 7, 9, 2, 4.5, 6.7])
DOC_OBS = np.array([4.7, 6, 10, 2.5, 4, 7])
DOC_OBS_LOG = np.array([4.7, 6, 10, 2.5, 4, 6.8])

# log1p(LOG_SIM) - log1p(LOG_OBS) is [1, -3].
LOG_SIM = np.expm1([2.0, 1.0])
LOG_OBS = np.expm1([1.0, 4.0])

# What is left of the dirty inputs below once the bad rows are gone.
CLEAN_SIM = np.array([2.0, 3.0, 5.0, 7.0])
CLEAN_OBS = np.array([1.0, 4.0, 6.0, 5.0])


def assert_drops_nan_and_inf_rows(func):
    sim = np.array([2.0, np.nan, 3.0, 5.0, 9.0, 7.0])
    obs = np.array([1.0, 8.0, 4.0, 6.0, np.inf, 5.0])
    with pytest.warns(UserWarning, match="removed"):
        result = func(sim, obs)
    assert result == pytest.approx(func(CLEAN_SIM, CLEAN_OBS))


def assert_replaces_nan_and_inf(func):
    sim = np.array([1.0, np.nan, 5.0, np.inf, 4.0])
    obs = np.array([2.0, 3.0, np.nan, 4.0, 6.0])
    with pytest.warns(UserWarning, match="replaced"):
        result = func(sim, obs, replace_nan=2.0, replace_inf=7.0)
    expected = func(np.array([1.0, 2.0, 5.0, 7.0, 4.0]), np.array([2.0, 3.0, 2.0, 4.0, 6.0]))
    assert result == pytest.approx(expected)


def assert_remove_neg_drops_rows(func):
    sim = np.array([2.0, -0.5, 3.0, 5.0, 9.0, 7.0])
    obs = np.array([1.0, 8.0, 4.0, 6.0, -0.25, 5.0])
    with pytest.warns(UserWarning, match="negative values"):
        result = func(sim, obs, remove_neg=True)
    assert result == pytest.approx(func(CLEAN_SIM, CLEAN_OBS))


def assert_remove_zero_drops_rows(func):
    sim = np.array([2.0, 0.0, 3.0, 5.0, 9.0, 7.0])
    obs = np.array([1.0, 8.0, 4.0, 6.0, 0.0, 5.0])
    with pytest.warns(UserWarning, match="zero values"):
        result = func(sim, obs, remove_zero=True)
    assert result == pytest.approx(func(CLEAN_SIM, CLEAN_OBS))


def assert_rejects_bad_shapes(func):
    with pytest.raises(ValueError, match="not the same size"):
        func(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="simulated array is not one dimensional"):
        func(np.ones((2, 2)), np.ones(4))
    with pytest.raises(ValueError, match="observed array is not one dimensional"):
        func(np.ones(4), np.ones((2, 2)))


# ------------------------------------------------------------------------------------------- acc


def test_acc__matches_docstring_example():
    assert he.acc(DOC_SIM, DOC_OBS) == pytest.approx(0.8008994694029383)


def test_acc__uncorrelated_data_gives_zero():
    assert he.acc(np.array([1.0, 2.0, 3.0]), np.array([1.0, -2.0, 1.0])) == pytest.approx(0.0)


def test_acc__sign_flips_when_simulation_is_mirrored():
    assert he.acc(-DOC_SIM, DOC_OBS) == pytest.approx(-he.acc(DOC_SIM, DOC_OBS))


def test_acc__unchanged_by_shift_and_positive_scale():
    assert he.acc(3 * DOC_SIM + 10, DOC_OBS) == pytest.approx(he.acc(DOC_SIM, DOC_OBS))


def test_acc__symmetric_in_its_arguments():
    assert he.acc(DOC_SIM, DOC_OBS) == pytest.approx(he.acc(DOC_OBS, DOC_SIM))


@pytest.mark.xfail(
    strict=True,
    reason="sample std (ddof=1) is combined with a 1/n factor, so the maximum is (n-1)/n, not 1",
)
def test_acc__perfect_correlation_gives_one():
    assert he.acc(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)


def test_acc__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.acc)


def test_acc__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.acc)


def test_acc__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.acc)


def test_acc__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.acc)


def test_acc__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.acc)


# ---------------------------------------------------------------------------------------- h1_mhe


def test_h1_mhe__matches_docstring_example():
    assert he.h1_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.002106551840594386)


def test_h1_mhe__is_relative_to_the_observed_value():
    sim, obs = np.array([2.0, 3.0]), np.array([1.0, 4.0])
    assert he.h1_mhe(sim, obs) == pytest.approx((1 - 0.25) / 2)
    assert he.h1_mhe(obs, sim) == pytest.approx((-1 / 2 + 1 / 3) / 2)


def test_h1_mhe__opposite_errors_cancel():
    assert he.h1_mhe(np.array([5.0, 15.0]), np.array([10.0, 10.0])) == pytest.approx(0.0)


def test_h1_mhe__underestimate_is_negative():
    assert he.h1_mhe(np.array([5.0, 10.0]), np.array([10.0, 20.0])) == pytest.approx(-0.5)


def test_h1_mhe__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.h1_mhe)


def test_h1_mhe__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.h1_mhe)


def test_h1_mhe__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.h1_mhe)


def test_h1_mhe__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.h1_mhe)


def test_h1_mhe__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.h1_mhe)


# --------------------------------------------------------------------------------------- h10_mhe


def test_h10_mhe__matches_docstring_example():
    assert he.h10_mhe(DOC_SIM, DOC_OBS) == pytest.approx(-0.0012578676058971154)


def test_h10_mhe__averages_signed_log1p_differences():
    assert he.h10_mhe(LOG_SIM, LOG_OBS) == pytest.approx(-1.0)


def test_h10_mhe__sign_flips_when_arguments_swap():
    assert he.h10_mhe(LOG_OBS, LOG_SIM) == pytest.approx(1.0)


def test_h10_mhe__zero_values_stay_finite():
    # The docstring formula is ln(S/O); the code uses log1p, which is defined at zero.
    assert he.h10_mhe(np.array([0.0, 0.0]), np.array([0.0, np.e - 1])) == pytest.approx(-0.5)


def test_h10_mhe__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.h10_mhe)


def test_h10_mhe__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.h10_mhe)


def test_h10_mhe__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.h10_mhe)


def test_h10_mhe__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.h10_mhe)


def test_h10_mhe__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.h10_mhe)


# -------------------------------------------------------------------------------------- h10_mahe


def test_h10_mahe__matches_docstring_example():
    assert he.h10_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.094636, abs=1e-6)


def test_h10_mahe__averages_absolute_log1p_differences():
    assert he.h10_mahe(LOG_SIM, LOG_OBS) == pytest.approx(2.0)


def test_h10_mahe__symmetric_in_its_arguments():
    assert he.h10_mahe(LOG_OBS, LOG_SIM) == pytest.approx(2.0)


def test_h10_mahe__identical_series_give_zero():
    assert he.h10_mahe(DOC_OBS, DOC_OBS) == 0.0


def test_h10_mahe__zero_values_stay_finite():
    assert he.h10_mahe(np.array([0.0, 0.0]), np.array([0.0, np.e - 1])) == pytest.approx(0.5)


def test_h10_mahe__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.h10_mahe)


def test_h10_mahe__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.h10_mahe)


def test_h10_mahe__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.h10_mahe)


def test_h10_mahe__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.h10_mahe)


def test_h10_mahe__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.h10_mahe)


# ------------------------------------------------------------------------------------- h10_rmshe


def test_h10_rmshe__matches_docstring_example():
    assert he.h10_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.103161, abs=1e-6)


def test_h10_rmshe__is_root_mean_square_of_log1p_differences():
    assert he.h10_rmshe(LOG_SIM, LOG_OBS) == pytest.approx(np.sqrt(5.0))


def test_h10_rmshe__symmetric_in_its_arguments():
    assert he.h10_rmshe(LOG_OBS, LOG_SIM) == pytest.approx(np.sqrt(5.0))


def test_h10_rmshe__identical_series_give_zero():
    assert he.h10_rmshe(DOC_OBS, DOC_OBS) == 0.0


def test_h10_rmshe__zero_values_stay_finite():
    result = he.h10_rmshe(np.array([0.0, 0.0]), np.array([0.0, np.e - 1]))
    assert result == pytest.approx(np.sqrt(0.5))


def test_h10_rmshe__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.h10_rmshe)


def test_h10_rmshe__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.h10_rmshe)


def test_h10_rmshe__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.h10_rmshe)


def test_h10_rmshe__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.h10_rmshe)


def test_h10_rmshe__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.h10_rmshe)


# ------------------------------------------------------------------------------------ h7 metrics
#
# The docstrings divide each error by min(O_i, S_i). The code divides S_i/O_i - 1 by the smallest
# ratio in the whole series. Both agree when no S_i is below O_i and one pair is equal, or when
# every ratio is the same value below 1, so the plain value tests use those two cases.

H7_XFAIL = pytest.mark.xfail(
    strict=True,
    reason="divides by the series-wide min(S/O) instead of the documented per-element min(O_i, S_i)",
)


def test_h7_mhe__matches_docstring_example():
    assert he.h7_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.0026331898007430263)


def test_h7_mhe__overestimates_are_relative_to_observed():
    sim, obs = np.array([2.0, 6.0, 3.0]), np.array([1.0, 4.0, 3.0])
    assert he.h7_mhe(sim, obs) == pytest.approx(0.5)


def test_h7_mhe__underestimates_are_negative_and_relative_to_simulated():
    assert he.h7_mhe(np.array([1.0, 2.0]), np.array([2.0, 4.0])) == pytest.approx(-1.0)


@H7_XFAIL
def test_h7_mhe__uses_the_smaller_value_of_each_pair():
    # (4-2)/2 = 1 and (1-2)/1 = -1
    assert he.h7_mhe(np.array([4.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(0.0)


def test_h7_mhe__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.h7_mhe)


def test_h7_mhe__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.h7_mhe)


def test_h7_mhe__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.h7_mhe)


def test_h7_mhe__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.h7_mhe)


def test_h7_mhe__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.h7_mhe)


def test_h7_mahe__matches_docstring_example():
    assert he.h7_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.14549033265788583)


def test_h7_mahe__overestimates_are_relative_to_observed():
    sim, obs = np.array([2.0, 6.0, 3.0]), np.array([1.0, 4.0, 3.0])
    assert he.h7_mahe(sim, obs) == pytest.approx(0.5)


def test_h7_mahe__underestimates_count_as_positive():
    assert he.h7_mahe(np.array([1.0, 2.0]), np.array([2.0, 4.0])) == pytest.approx(1.0)


@H7_XFAIL
def test_h7_mahe__uses_the_smaller_value_of_each_pair():
    assert he.h7_mahe(np.array([4.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(1.0)


def test_h7_mahe__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.h7_mahe)


def test_h7_mahe__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.h7_mahe)


def test_h7_mahe__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.h7_mahe)


def test_h7_mahe__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.h7_mahe)


def test_h7_mahe__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.h7_mahe)


def test_h7_rmshe__matches_docstring_example():
    assert he.h7_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.16081964067090945)


def test_h7_rmshe__is_root_mean_square_of_relative_errors():
    sim, obs = np.array([2.0, 6.0, 3.0]), np.array([1.0, 4.0, 3.0])
    assert he.h7_rmshe(sim, obs) == pytest.approx(np.sqrt((1 + 0.25 + 0) / 3))


def test_h7_rmshe__underestimates_count_as_positive():
    assert he.h7_rmshe(np.array([1.0, 2.0]), np.array([2.0, 4.0])) == pytest.approx(1.0)


@H7_XFAIL
def test_h7_rmshe__uses_the_smaller_value_of_each_pair():
    assert he.h7_rmshe(np.array([4.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(1.0)


def test_h7_rmshe__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.h7_rmshe)


def test_h7_rmshe__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.h7_rmshe)


def test_h7_rmshe__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.h7_rmshe)


def test_h7_rmshe__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.h7_rmshe)


def test_h7_rmshe__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.h7_rmshe)


# ------------------------------------------------------------------------------------ h8 metrics
#
# Same situation as h7, with max in place of min.

H8_XFAIL = pytest.mark.xfail(
    strict=True,
    reason="divides by the series-wide max(S/O) instead of the documented per-element max(O_i, S_i)",
)


def test_h8_mhe__matches_docstring_example():
    assert he.h8_mhe(DOC_SIM, DOC_OBS) == pytest.approx(0.0018056158633666466)


def test_h8_mhe__underestimates_are_negative_and_relative_to_observed():
    sim, obs = np.array([1.0, 3.0, 3.0]), np.array([2.0, 4.0, 3.0])
    assert he.h8_mhe(sim, obs) == pytest.approx(-0.25)


def test_h8_mhe__overestimates_are_relative_to_simulated():
    assert he.h8_mhe(np.array([2.0, 4.0]), np.array([1.0, 2.0])) == pytest.approx(0.5)


@H8_XFAIL
def test_h8_mhe__uses_the_larger_value_of_each_pair():
    # (4-2)/4 = 0.5 and (1-2)/2 = -0.5
    assert he.h8_mhe(np.array([4.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(0.0)


def test_h8_mhe__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.h8_mhe)


def test_h8_mhe__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.h8_mhe)


def test_h8_mhe__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.h8_mhe)


def test_h8_mhe__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.h8_mhe)


def test_h8_mhe__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.h8_mhe)


def test_h8_mahe__matches_docstring_example():
    assert he.h8_mahe(DOC_SIM, DOC_OBS) == pytest.approx(0.099764799536836)


def test_h8_mahe__underestimates_count_as_positive():
    sim, obs = np.array([1.0, 3.0, 3.0]), np.array([2.0, 4.0, 3.0])
    assert he.h8_mahe(sim, obs) == pytest.approx(0.25)


def test_h8_mahe__overestimates_are_relative_to_simulated():
    assert he.h8_mahe(np.array([2.0, 4.0]), np.array([1.0, 2.0])) == pytest.approx(0.5)


@H8_XFAIL
def test_h8_mahe__uses_the_larger_value_of_each_pair():
    assert he.h8_mahe(np.array([4.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(0.5)


def test_h8_mahe__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.h8_mahe)


def test_h8_mahe__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.h8_mahe)


def test_h8_mahe__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.h8_mahe)


def test_h8_mahe__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.h8_mahe)


def test_h8_mahe__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.h8_mahe)


def test_h8_rmshe__matches_docstring_example():
    assert he.h8_rmshe(DOC_SIM, DOC_OBS) == pytest.approx(0.11027632503148076)


def test_h8_rmshe__is_root_mean_square_of_relative_errors():
    sim, obs = np.array([1.0, 3.0, 3.0]), np.array([2.0, 4.0, 3.0])
    assert he.h8_rmshe(sim, obs) == pytest.approx(np.sqrt((0.25 + 0.0625 + 0) / 3))


def test_h8_rmshe__overestimates_are_relative_to_simulated():
    assert he.h8_rmshe(np.array([2.0, 4.0]), np.array([1.0, 2.0])) == pytest.approx(0.5)


@H8_XFAIL
def test_h8_rmshe__uses_the_larger_value_of_each_pair():
    assert he.h8_rmshe(np.array([4.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(0.5)


def test_h8_rmshe__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.h8_rmshe)


def test_h8_rmshe__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.h8_rmshe)


def test_h8_rmshe__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.h8_rmshe)


def test_h8_rmshe__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.h8_rmshe)


def test_h8_rmshe__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.h8_rmshe)


# ------------------------------------------------------------------------------------------- mle


def test_mle__matches_docstring_example():
    assert he.mle(DOC_SIM, DOC_OBS_LOG) == pytest.approx(0.002961767058151136)


def test_mle__averages_signed_log1p_differences():
    assert he.mle(LOG_SIM, LOG_OBS) == pytest.approx(-1.0)


def test_mle__sign_flips_when_arguments_swap():
    assert he.mle(LOG_OBS, LOG_SIM) == pytest.approx(1.0)


def test_mle__zero_values_stay_finite():
    # The docstring formula is ln(S/O); the code uses log1p, which is defined at zero.
    assert he.mle(np.array([0.0, 0.0]), np.array([0.0, np.e - 1])) == pytest.approx(-0.5)


def test_mle__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.mle)


def test_mle__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.mle)


def test_mle__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.mle)


def test_mle__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.mle)


def test_mle__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.mle)


# ------------------------------------------------------------------------------------------ male


def test_male__matches_docstring_example():
    assert he.male(DOC_SIM, DOC_OBS_LOG) == pytest.approx(0.090417, abs=1e-6)


def test_male__averages_absolute_log1p_differences():
    assert he.male(LOG_SIM, LOG_OBS) == pytest.approx(2.0)


def test_male__symmetric_in_its_arguments():
    assert he.male(LOG_OBS, LOG_SIM) == pytest.approx(2.0)


def test_male__identical_series_give_zero():
    assert he.male(DOC_OBS, DOC_OBS) == 0.0


def test_male__zero_values_stay_finite():
    assert he.male(np.array([0.0, 0.0]), np.array([0.0, np.e - 1])) == pytest.approx(0.5)


def test_male__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.male)


def test_male__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.male)


def test_male__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.male)


def test_male__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.male)


def test_male__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.male)


# ------------------------------------------------------------------------------------------ msle


def test_msle__matches_docstring_example():
    assert he.msle(DOC_SIM, DOC_OBS_LOG) == pytest.approx(0.010426, abs=1e-6)


def test_msle__averages_squared_log1p_differences():
    assert he.msle(LOG_SIM, LOG_OBS) == pytest.approx(5.0)


def test_msle__symmetric_in_its_arguments():
    assert he.msle(LOG_OBS, LOG_SIM) == pytest.approx(5.0)


def test_msle__identical_series_give_zero():
    assert he.msle(DOC_OBS, DOC_OBS) == 0.0


def test_msle__zero_values_stay_finite():
    assert he.msle(np.array([0.0, 0.0]), np.array([0.0, np.expm1(2.0)])) == pytest.approx(2.0)


def test_msle__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.msle)


def test_msle__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.msle)


def test_msle__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.msle)


def test_msle__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.msle)


def test_msle__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.msle)


# ------------------------------------------------------------------------------------------ mapd


def test_mapd__matches_docstring_example():
    assert he.mapd(DOC_SIM, DOC_OBS) == pytest.approx(0.10526315789473682)


def test_mapd__returns_total_error_over_total_observed_as_a_fraction():
    # A fraction, not a percentage: 2/5 is returned as 0.4 (mape, in contrast, returns percent).
    assert he.mapd(np.array([2.0, 3.0]), np.array([1.0, 4.0])) == pytest.approx(0.4)


def test_mapd__denominator_uses_absolute_observed_values():
    assert he.mapd(np.array([0.0, 4.0]), np.array([-1.0, 4.0])) == pytest.approx(0.2)


def test_mapd__single_zero_observation_is_allowed():
    assert he.mapd(np.array([1.0, 4.0]), np.array([0.0, 4.0])) == pytest.approx(0.25)


def test_mapd__identical_series_give_zero():
    assert he.mapd(DOC_OBS, DOC_OBS) == 0.0


def test_mapd__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.mapd)


def test_mapd__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.mapd)


def test_mapd__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.mapd)


def test_mapd__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.mapd)


def test_mapd__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.mapd)


# ------------------------------------------------------------------------------------------ mape


def test_mape__matches_docstring_example():
    assert he.mape(DOC_SIM, DOC_OBS) == pytest.approx(11.639226612630866)


def test_mape__is_a_percentage_of_the_observed_value():
    sim, obs = np.array([2.0, 3.0]), np.array([1.0, 4.0])
    assert he.mape(sim, obs) == pytest.approx((100 + 25) / 2)
    assert he.mape(obs, sim) == pytest.approx((50 + 100 / 3) / 2)


def test_mape__opposite_errors_do_not_cancel():
    assert he.mape(np.array([11.0, 18.0]), np.array([10.0, 20.0])) == pytest.approx(10.0)


def test_mape__negative_observation_gives_positive_error():
    assert he.mape(np.array([-9.0, 20.0]), np.array([-10.0, 20.0])) == pytest.approx(5.0)


def test_mape__zero_observation_gives_inf():
    with np.errstate(divide="ignore"):
        assert he.mape(np.array([1.0, 2.0]), np.array([0.0, 2.0])) == np.inf


def test_mape__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.mape)


def test_mape__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.mape)


def test_mape__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.mape)


def test_mape__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.mape)


def test_mape__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.mape)


# -------------------------------------------------------------------------------------- mean_var


def test_mean_var__matches_docstring_example():
    assert he.mean_var(DOC_SIM, DOC_OBS) == pytest.approx(0.010641, abs=1e-6)


def test_mean_var__is_population_variance_of_log1p_differences():
    # The differences are 1 and -3 (sign does not matter): mean -1, squared deviations 4 and 4.
    assert he.mean_var(LOG_SIM, LOG_OBS) == pytest.approx(4.0)


def test_mean_var__constant_log_offset_gives_zero():
    obs = np.array([1.0, 2.0, 4.0])
    assert he.mean_var(3 * (1 + obs) - 1, obs) == pytest.approx(0.0, abs=1e-12)


def test_mean_var__symmetric_in_its_arguments():
    assert he.mean_var(LOG_OBS, LOG_SIM) == pytest.approx(4.0)


@pytest.mark.xfail(
    strict=True,
    reason="returns var(ln O - ln S) instead of the documented var(ln O) - var(ln S)",
)
def test_mean_var__equal_spread_gives_zero():
    # Same values in another order, so both variances are equal.
    result = he.mean_var(np.array([1.0, 2.0, 4.0]), np.array([4.0, 2.0, 1.0]))
    assert result == pytest.approx(0.0, abs=1e-12)


def test_mean_var__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.mean_var)


def test_mean_var__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.mean_var)


def test_mean_var__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.mean_var)


def test_mean_var__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.mean_var)


def test_mean_var__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.mean_var)


# ------------------------------------------------------------------------------------------- nse


def test_nse__matches_docstring_example():
    assert he.nse(DOC_SIM, DOC_OBS) == pytest.approx(0.922093023255814)


def test_nse__perfect_simulation_gives_one():
    assert he.nse(DOC_OBS, DOC_OBS) == 1.0


def test_nse__predicting_the_observed_mean_gives_zero():
    assert he.nse(np.array([2.0, 2.0, 2.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(0.0)


def test_nse__is_scaled_by_the_spread_of_the_observations():
    sim, obs = np.array([1.0, 2.0, 5.0]), np.array([1.0, 2.0, 3.0])
    assert he.nse(sim, obs) == pytest.approx(1 - 4 / 2)
    assert he.nse(obs, sim) == pytest.approx(1 - 4 / (26 / 3))


def test_nse__constant_observations_give_minus_inf():
    with np.errstate(divide="ignore"):
        assert he.nse(np.array([1.0, 2.0]), np.array([3.0, 3.0])) == -np.inf


def test_nse__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.nse)


def test_nse__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.nse)


def test_nse__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.nse)


def test_nse__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.nse)


def test_nse__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.nse)


# ------------------------------------------------------------------------------------- pearson_r


def test_pearson_r__matches_docstring_example():
    assert he.pearson_r(DOC_SIM, DOC_OBS) == pytest.approx(0.9610793632835262)


def test_pearson_r__hand_computed_partial_correlation():
    assert he.pearson_r(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0])) == pytest.approx(0.5)


def test_pearson_r__linear_relation_gives_plus_or_minus_one():
    assert he.pearson_r(2 * DOC_OBS + 3, DOC_OBS) == pytest.approx(1.0)
    assert he.pearson_r(-2 * DOC_OBS + 3, DOC_OBS) == pytest.approx(-1.0)


def test_pearson_r__uncorrelated_data_gives_zero():
    result = he.pearson_r(np.array([1.0, 2.0, 3.0]), np.array([1.0, -2.0, 1.0]))
    assert result == pytest.approx(0.0)


def test_pearson_r__constant_series_gives_nan():
    with np.errstate(invalid="ignore"):
        assert np.isnan(he.pearson_r(np.array([2.0, 2.0, 2.0]), np.array([1.0, 2.0, 3.0])))


def test_pearson_r__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.pearson_r)


def test_pearson_r__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.pearson_r)


def test_pearson_r__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.pearson_r)


def test_pearson_r__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.pearson_r)


def test_pearson_r__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.pearson_r)


# ------------------------------------------------------------------------------------------ rmse


def test_rmse__matches_docstring_example():
    assert he.rmse(DOC_SIM, DOC_OBS) == pytest.approx(0.668331255192114)


def test_rmse__hand_computed_value():
    assert he.rmse(np.array([1.0, 2.0, 3.0]), np.array([1.0, 4.0, 7.0])) == pytest.approx(
        np.sqrt(20 / 3)
    )


def test_rmse__opposite_errors_do_not_cancel():
    assert he.rmse(np.array([4.0, -2.0]), np.array([1.0, 1.0])) == pytest.approx(3.0)


def test_rmse__identical_series_give_zero():
    assert he.rmse(DOC_OBS, DOC_OBS) == 0.0


def test_rmse__accepts_lists():
    assert he.rmse([1, 2, 3], [1, 4, 7]) == pytest.approx(np.sqrt(20 / 3))


def test_rmse__does_not_modify_its_inputs():
    sim, obs = np.array([1.0, np.nan, 3.0]), np.array([1.0, 2.0, np.inf])
    sim_before, obs_before = sim.copy(), obs.copy()
    with pytest.warns(UserWarning):
        he.rmse(sim, obs, replace_nan=0.0, replace_inf=0.0)
    np.testing.assert_array_equal(sim, sim_before)
    np.testing.assert_array_equal(obs, obs_before)


def test_rmse__negatives_and_zeros_are_kept_by_default():
    # Errors are -3, 0 and 0.
    result = he.rmse(np.array([-1.0, 0.0, 5.0]), np.array([2.0, 0.0, 5.0]))
    assert result == pytest.approx(np.sqrt(3.0))


def test_rmse__remove_neg_keeps_zeros():
    # Row 0 is dropped; the errors left are -4 and 0.
    with pytest.warns(UserWarning, match="negative values"):
        result = he.rmse(np.array([-1.0, 0.0, 5.0]), np.array([2.0, 4.0, 5.0]), remove_neg=True)
    assert result == pytest.approx(np.sqrt(8.0))


@pytest.mark.xfail(
    strict=True,
    reason="treat_values checks replace_nan, not replace_inf, so replace_inf alone is ignored",
)
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_rmse__replace_inf_works_without_replace_nan():
    result = he.rmse(np.array([1.0, np.inf]), np.array([1.0, 2.0]), replace_inf=4.0)
    assert result == pytest.approx(np.sqrt(2.0))


@pytest.mark.xfail(
    strict=True,
    reason="treat_values checks replace_nan, not replace_inf, so inf becomes None/NaN, not dropped",
)
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_rmse__inf_rows_are_dropped_when_only_replace_nan_is_given():
    result = he.rmse(np.array([4.0, np.inf]), np.array([1.0, 2.0]), replace_nan=0.0)
    assert result == pytest.approx(3.0)


def test_rmse__drops_nan_and_inf_rows():
    assert_drops_nan_and_inf_rows(he.rmse)


def test_rmse__replaces_nan_and_inf():
    assert_replaces_nan_and_inf(he.rmse)


def test_rmse__remove_neg_drops_rows():
    assert_remove_neg_drops_rows(he.rmse)


def test_rmse__remove_zero_drops_rows():
    assert_remove_zero_drops_rows(he.rmse)


def test_rmse__rejects_bad_shapes():
    assert_rejects_bad_shapes(he.rmse)
