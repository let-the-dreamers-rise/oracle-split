"""Unit tests for the HydroErr.HydroErr functions described in SPEC.md.

Expected values come from three places only: a closed form obtained by applying
the documented formula to the small inputs below, a mathematical identity that
follows from the documented formula, or a range stated in the docstring. The
spec's "UNTRUSTED examples" outputs are not used as expected values.

Where the documentation does not fix a value (for example the standard-deviation
convention in ACC and mean_var, or the behaviour of zero or negative values
without the remove flags) no value test is written.
"""
import math

import numpy as np
import pytest

import HydroErr.HydroErr as he

NAN = np.nan
INF = np.inf

# Hand-checkable inputs. S = simulated, O = observed.
#   S/O = [2, 3/4, 2]   so   sum ln(S/O) = ln(3)
#   S-O = [1, -1, 3]    sum |S-O| = 5, sum |O| = 8
SIM = np.array([2.0, 3.0, 6.0])
OBS = np.array([1.0, 4.0, 3.0])

LN2 = math.log(2.0)
LN34 = math.log(4.0 / 3.0)  # |ln(3/4)|


def _close(actual, expected, rel=1e-9):
    assert float(actual) == pytest.approx(float(expected), rel=rel, abs=1e-12)


def _random_pair():
    rng = np.random.default_rng(20251225)
    return rng.uniform(0.5, 10.0, 200), rng.uniform(0.5, 10.0, 200)


# ---------------------------------------------------------------------------
# Shared checks for the documented options (replace_nan, replace_inf,
# remove_neg, remove_zero) and for input/return types.
# ---------------------------------------------------------------------------

def _check_return_type(fn):
    assert isinstance(fn(SIM, OBS), np.floating)


def _check_list_input(fn):
    _close(fn(SIM.tolist(), OBS.tolist()), fn(SIM, OBS))


def _check_nan_pair_removed(fn):
    # Docs: a NaN in simulated OR observed removes that pair from both arrays.
    _close(fn(np.array([2.0, 3.0, 6.0, NAN]), np.array([1.0, 4.0, 3.0, 5.0])), fn(SIM, OBS))
    _close(fn(np.array([2.0, 3.0, 6.0, 5.0]), np.array([1.0, 4.0, 3.0, NAN])), fn(SIM, OBS))


def _check_inf_pair_removed(fn):
    # Docs: an Inf in simulated OR observed removes that pair from both arrays.
    _close(fn(np.array([2.0, 3.0, 6.0, INF]), np.array([1.0, 4.0, 3.0, 5.0])), fn(SIM, OBS))
    _close(fn(np.array([2.0, 3.0, 6.0, 5.0]), np.array([1.0, 4.0, 3.0, INF])), fn(SIM, OBS))


def _check_replace_nan(fn):
    # Docs: replace_nan gives the value that NaN is replaced with, in both arrays.
    _close(
        fn(np.array([2.0, 3.0, 6.0, NAN]), np.array([1.0, 4.0, 3.0, 5.0]), replace_nan=6.0),
        fn(np.array([2.0, 3.0, 6.0, 6.0]), np.array([1.0, 4.0, 3.0, 5.0])),
    )
    _close(
        fn(np.array([2.0, 3.0, 6.0, 5.0]), np.array([1.0, 4.0, 3.0, NAN]), replace_nan=5.0),
        fn(np.array([2.0, 3.0, 6.0, 5.0]), np.array([1.0, 4.0, 3.0, 5.0])),
    )


def _check_replace_inf(fn):
    _close(
        fn(np.array([2.0, 3.0, 6.0, INF]), np.array([1.0, 4.0, 3.0, 5.0]), replace_inf=6.0),
        fn(np.array([2.0, 3.0, 6.0, 6.0]), np.array([1.0, 4.0, 3.0, 5.0])),
    )
    _close(
        fn(np.array([2.0, 3.0, 6.0, 5.0]), np.array([1.0, 4.0, 3.0, INF]), replace_inf=5.0),
        fn(np.array([2.0, 3.0, 6.0, 5.0]), np.array([1.0, 4.0, 3.0, 5.0])),
    )


def _check_remove_neg(fn):
    # Docs: a negative value in simulated OR observed removes the pair from both.
    _close(
        fn(np.array([2.0, 3.0, -6.0]), OBS, remove_neg=True),
        fn(np.array([2.0, 3.0]), np.array([1.0, 4.0])),
    )
    _close(
        fn(SIM, np.array([1.0, -4.0, 3.0]), remove_neg=True),
        fn(np.array([2.0, 6.0]), np.array([1.0, 3.0])),
    )


def _check_remove_zero(fn):
    # Docs: a zero value in simulated OR observed removes the pair from both.
    _close(
        fn(np.array([2.0, 0.0, 6.0]), OBS, remove_zero=True),
        fn(np.array([2.0, 6.0]), np.array([1.0, 3.0])),
    )
    _close(
        fn(SIM, np.array([1.0, 0.0, 3.0]), remove_zero=True),
        fn(np.array([2.0, 6.0]), np.array([1.0, 3.0])),
    )


# ---------------------------------------------------------------------------
# mle: MLE = (1/n) sum ln(S_i/O_i)     range -inf < MLE < inf
# On SIM/OBS: sum ln(S/O) = ln(2) + ln(3/4) + ln(2) = ln(3), so MLE = ln(3)/3.
# ---------------------------------------------------------------------------

def test_mle__closed_form_value():
    _close(he.mle(SIM, OBS), math.log(3.0) / 3.0)


def test_mle__antisymmetric_under_swap():
    # ln(O/S) = -ln(S/O), so swapping the arguments negates the result.
    _close(he.mle(OBS, SIM), -he.mle(SIM, OBS))


def test_mle__constant_log_ratio_returns_that_log_ratio():
    # If S = e^0.3 * O then every ln(S/O) = 0.3.
    _close(he.mle(OBS * math.exp(0.3), OBS), 0.3)


def test_mle__finite_for_positive_data():
    S, O = _random_pair()
    assert np.isfinite(he.mle(S, O))


def test_mle__return_type_numpy_floating():
    _check_return_type(he.mle)


def test_mle__list_input_matches_arrays():
    _check_list_input(he.mle)


def test_mle__nan_pair_removed():
    _check_nan_pair_removed(he.mle)


def test_mle__inf_pair_removed():
    _check_inf_pair_removed(he.mle)


def test_mle__replace_nan_used():
    _check_replace_nan(he.mle)


def test_mle__replace_inf_used():
    _check_replace_inf(he.mle)


def test_mle__remove_neg_drops_pair():
    _check_remove_neg(he.mle)


def test_mle__remove_zero_drops_pair():
    _check_remove_zero(he.mle)


# ---------------------------------------------------------------------------
# male: MALE = (1/n) sum |ln(S_i/O_i)|     range 0 <= MALE < inf
# On SIM/OBS: (ln2 + ln(4/3) + ln2)/3 = ln(16/3)/3.
# ---------------------------------------------------------------------------

def test_male__closed_form_value():
    _close(he.male(SIM, OBS), math.log(16.0 / 3.0) / 3.0)


def test_male__symmetric_under_swap():
    # |ln(S/O)| = |ln(O/S)|.
    _close(he.male(OBS, SIM), he.male(SIM, OBS))


def test_male__constant_negative_log_ratio_returns_its_magnitude():
    _close(he.male(OBS * math.exp(-0.3), OBS), 0.3)


def test_male__non_negative_for_random_data():
    S, O = _random_pair()
    assert he.male(S, O) >= 0.0


def test_male__return_type_numpy_floating():
    _check_return_type(he.male)


def test_male__list_input_matches_arrays():
    _check_list_input(he.male)


def test_male__nan_pair_removed():
    _check_nan_pair_removed(he.male)


def test_male__inf_pair_removed():
    _check_inf_pair_removed(he.male)


def test_male__replace_nan_used():
    _check_replace_nan(he.male)


def test_male__replace_inf_used():
    _check_replace_inf(he.male)


def test_male__remove_neg_drops_pair():
    _check_remove_neg(he.male)


def test_male__remove_zero_drops_pair():
    _check_remove_zero(he.male)


# ---------------------------------------------------------------------------
# msle: MSLE = (1/n) sum (ln(S_i/O_i))^2     range 0 <= MSLE < inf
# On SIM/OBS: (2 ln(2)^2 + ln(4/3)^2)/3.
# ---------------------------------------------------------------------------

def test_msle__closed_form_value():
    _close(he.msle(SIM, OBS), (2.0 * LN2**2 + LN34**2) / 3.0)


def test_msle__symmetric_under_swap():
    # (ln(S/O))^2 = (ln(O/S))^2.
    _close(he.msle(OBS, SIM), he.msle(SIM, OBS))


def test_msle__constant_log_ratio_returns_its_square():
    _close(he.msle(OBS * math.exp(0.3), OBS), 0.3**2)


def test_msle__non_negative_for_random_data():
    S, O = _random_pair()
    assert he.msle(S, O) >= 0.0


def test_msle__return_type_numpy_floating():
    _check_return_type(he.msle)


def test_msle__list_input_matches_arrays():
    _check_list_input(he.msle)


def test_msle__nan_pair_removed():
    _check_nan_pair_removed(he.msle)


def test_msle__inf_pair_removed():
    _check_inf_pair_removed(he.msle)


def test_msle__replace_nan_used():
    _check_replace_nan(he.msle)


def test_msle__replace_inf_used():
    _check_replace_inf(he.msle)


def test_msle__remove_neg_drops_pair():
    _check_remove_neg(he.msle)


def test_msle__remove_zero_drops_pair():
    _check_remove_zero(he.msle)


# ---------------------------------------------------------------------------
# acc: ACC = (1/n) sum (S_i - Sbar)(O_i - Obar) / (sigma_o sigma_s)
# range -1 <= ACC <= 1. The docs give no closed value for SIM/OBS and do not
# fix the sigma convention, so only identities and the stated range are tested.
# ---------------------------------------------------------------------------

def test_acc__identical_series_gives_one():
    # Documented: "1 indicates perfect correlation". This holds when sigma is
    # the population standard deviation (the same convention that makes
    # ACC = Pearson r). A sample-sigma convention would give (n-1)/n instead.
    _close(he.acc(OBS, OBS), 1.0)


def test_acc__negated_simulated_flips_sign():
    _close(he.acc(-SIM, OBS), -he.acc(SIM, OBS))


def test_acc__invariant_to_positive_affine_change_of_simulated():
    _close(he.acc(2.0 * SIM + 5.0, OBS), he.acc(SIM, OBS))


def test_acc__within_minus_one_and_one_for_random_data():
    S, O = _random_pair()
    value = float(he.acc(S, O))
    assert -1.0 <= value <= 1.0


def test_acc__return_type_numpy_floating():
    _check_return_type(he.acc)


def test_acc__list_input_matches_arrays():
    _check_list_input(he.acc)


def test_acc__nan_pair_removed():
    _check_nan_pair_removed(he.acc)


def test_acc__inf_pair_removed():
    _check_inf_pair_removed(he.acc)


def test_acc__replace_nan_used():
    _check_replace_nan(he.acc)


def test_acc__replace_inf_used():
    _check_replace_inf(he.acc)


def test_acc__remove_neg_drops_pair():
    _check_remove_neg(he.acc)


def test_acc__remove_zero_drops_pair():
    _check_remove_zero(he.acc)


# ---------------------------------------------------------------------------
# mapd: MAPD = 100% * sum|S_i - O_i| / sum|O_i|
# The docstring "Range" and "Notes" are empty. The formula includes 100%, so the
# value is in percent. The spec's untrusted example prints a fraction (0.105...
# for its inputs) with no factor of 100; that conflicts with the formula, so the
# formula is followed here. On SIM/OBS: 100 * 5 / 8 = 62.5.
# ---------------------------------------------------------------------------

def test_mapd__closed_form_value():
    _close(he.mapd(SIM, OBS), 62.5)


def test_mapd__double_observed_gives_one_hundred_percent():
    # S = 2O gives sum|S-O| = sum|O|.
    _close(he.mapd(2.0 * OBS, OBS), 100.0)


def test_mapd__identical_series_gives_zero():
    _close(he.mapd(OBS, OBS), 0.0)


def test_mapd__invariant_to_common_scaling():
    _close(he.mapd(3.0 * SIM, 3.0 * OBS), he.mapd(SIM, OBS))


def test_mapd__return_type_numpy_floating():
    _check_return_type(he.mapd)


def test_mapd__list_input_matches_arrays():
    _check_list_input(he.mapd)


def test_mapd__nan_pair_removed():
    _check_nan_pair_removed(he.mapd)


def test_mapd__inf_pair_removed():
    _check_inf_pair_removed(he.mapd)


def test_mapd__replace_nan_used():
    _check_replace_nan(he.mapd)


def test_mapd__replace_inf_used():
    _check_replace_inf(he.mapd)


def test_mapd__remove_neg_drops_pair():
    _check_remove_neg(he.mapd)


def test_mapd__remove_zero_drops_pair():
    _check_remove_zero(he.mapd)


# ---------------------------------------------------------------------------
# h7_mhe: H7_i = (S_i - O_i)/min(O_i, S_i); result = mean(H7).
# H7 on SIM/OBS = [1, -1/3, 1], so the mean is 5/9.
# ---------------------------------------------------------------------------

def test_h7_mhe__closed_form_value():
    _close(he.h7_mhe(SIM, OBS), 5.0 / 9.0)


def test_h7_mhe__double_simulated_gives_one():
    # S = 2O: H7 = O / min(O, 2O) = O / O = 1.
    _close(he.h7_mhe(2.0 * OBS, OBS), 1.0)


def test_h7_mhe__half_simulated_gives_minus_one():
    # S = O/2: H7 = (-O/2) / min(O, O/2) = (-O/2)/(O/2) = -1.
    _close(he.h7_mhe(0.5 * OBS, OBS), -1.0)


def test_h7_mhe__identical_series_gives_zero():
    _close(he.h7_mhe(OBS, OBS), 0.0)


def test_h7_mhe__return_type_numpy_floating():
    _check_return_type(he.h7_mhe)


def test_h7_mhe__list_input_matches_arrays():
    _check_list_input(he.h7_mhe)


def test_h7_mhe__nan_pair_removed():
    _check_nan_pair_removed(he.h7_mhe)


def test_h7_mhe__inf_pair_removed():
    _check_inf_pair_removed(he.h7_mhe)


def test_h7_mhe__replace_nan_used():
    _check_replace_nan(he.h7_mhe)


def test_h7_mhe__replace_inf_used():
    _check_replace_inf(he.h7_mhe)


def test_h7_mhe__remove_neg_drops_pair():
    _check_remove_neg(he.h7_mhe)


def test_h7_mhe__remove_zero_drops_pair():
    _check_remove_zero(he.h7_mhe)


# ---------------------------------------------------------------------------
# h7_mahe: mean |H7|. On SIM/OBS: (1 + 1/3 + 1)/3 = 7/9.
# ---------------------------------------------------------------------------

def test_h7_mahe__closed_form_value():
    _close(he.h7_mahe(SIM, OBS), 7.0 / 9.0)


def test_h7_mahe__at_least_absolute_mean_h7_error():
    # Triangle inequality: |mean(H)| <= mean(|H|).
    assert float(he.h7_mahe(SIM, OBS)) >= abs(float(he.h7_mhe(SIM, OBS)))


def test_h7_mahe__double_simulated_gives_one():
    _close(he.h7_mahe(2.0 * OBS, OBS), 1.0)


def test_h7_mahe__return_type_numpy_floating():
    _check_return_type(he.h7_mahe)


def test_h7_mahe__list_input_matches_arrays():
    _check_list_input(he.h7_mahe)


def test_h7_mahe__nan_pair_removed():
    _check_nan_pair_removed(he.h7_mahe)


def test_h7_mahe__inf_pair_removed():
    _check_inf_pair_removed(he.h7_mahe)


def test_h7_mahe__replace_nan_used():
    _check_replace_nan(he.h7_mahe)


def test_h7_mahe__replace_inf_used():
    _check_replace_inf(he.h7_mahe)


def test_h7_mahe__remove_neg_drops_pair():
    _check_remove_neg(he.h7_mahe)


def test_h7_mahe__remove_zero_drops_pair():
    _check_remove_zero(he.h7_mahe)


# ---------------------------------------------------------------------------
# h7_rmshe: sqrt(mean(H7^2)). On SIM/OBS: sqrt((1 + 1/9 + 1)/3) = sqrt(19/27).
# ---------------------------------------------------------------------------

def test_h7_rmshe__closed_form_value():
    _close(he.h7_rmshe(SIM, OBS), math.sqrt(19.0 / 27.0))


def test_h7_rmshe__at_least_mean_absolute_h7_error():
    # Quadratic mean >= arithmetic mean of absolute values.
    assert float(he.h7_rmshe(SIM, OBS)) >= float(he.h7_mahe(SIM, OBS))


def test_h7_rmshe__double_simulated_gives_one():
    _close(he.h7_rmshe(2.0 * OBS, OBS), 1.0)


def test_h7_rmshe__return_type_numpy_floating():
    _check_return_type(he.h7_rmshe)


def test_h7_rmshe__list_input_matches_arrays():
    _check_list_input(he.h7_rmshe)


def test_h7_rmshe__nan_pair_removed():
    _check_nan_pair_removed(he.h7_rmshe)


def test_h7_rmshe__inf_pair_removed():
    _check_inf_pair_removed(he.h7_rmshe)


def test_h7_rmshe__replace_nan_used():
    _check_replace_nan(he.h7_rmshe)


def test_h7_rmshe__replace_inf_used():
    _check_replace_inf(he.h7_rmshe)


def test_h7_rmshe__remove_neg_drops_pair():
    _check_remove_neg(he.h7_rmshe)


def test_h7_rmshe__remove_zero_drops_pair():
    _check_remove_zero(he.h7_rmshe)


# ---------------------------------------------------------------------------
# h8_mhe: H8_i = (S_i - O_i)/max(O_i, S_i); result = mean(H8).
# H8 on SIM/OBS = [1/2, -1/4, 1/2], so the mean is 1/4.
# ---------------------------------------------------------------------------

def test_h8_mhe__closed_form_value():
    _close(he.h8_mhe(SIM, OBS), 0.25)


def test_h8_mhe__double_simulated_gives_half():
    # S = 2O: H8 = O / max(O, 2O) = 1/2.
    _close(he.h8_mhe(2.0 * OBS, OBS), 0.5)


def test_h8_mhe__half_simulated_gives_minus_half():
    # S = O/2: H8 = (-O/2)/O = -1/2.
    _close(he.h8_mhe(0.5 * OBS, OBS), -0.5)


def test_h8_mhe__identical_series_gives_zero():
    _close(he.h8_mhe(OBS, OBS), 0.0)


def test_h8_mhe__return_type_numpy_floating():
    _check_return_type(he.h8_mhe)


def test_h8_mhe__list_input_matches_arrays():
    _check_list_input(he.h8_mhe)


def test_h8_mhe__nan_pair_removed():
    _check_nan_pair_removed(he.h8_mhe)


def test_h8_mhe__inf_pair_removed():
    _check_inf_pair_removed(he.h8_mhe)


def test_h8_mhe__replace_nan_used():
    _check_replace_nan(he.h8_mhe)


def test_h8_mhe__replace_inf_used():
    _check_replace_inf(he.h8_mhe)


def test_h8_mhe__remove_neg_drops_pair():
    _check_remove_neg(he.h8_mhe)


def test_h8_mhe__remove_zero_drops_pair():
    _check_remove_zero(he.h8_mhe)


# ---------------------------------------------------------------------------
# h8_mahe: mean |H8|. On SIM/OBS: (1/2 + 1/4 + 1/2)/3 = 5/12.
# ---------------------------------------------------------------------------

def test_h8_mahe__closed_form_value():
    _close(he.h8_mahe(SIM, OBS), 5.0 / 12.0)


def test_h8_mahe__at_least_absolute_mean_h8_error():
    assert float(he.h8_mahe(SIM, OBS)) >= abs(float(he.h8_mhe(SIM, OBS)))


def test_h8_mahe__half_simulated_gives_half():
    _close(he.h8_mahe(0.5 * OBS, OBS), 0.5)


def test_h8_mahe__return_type_numpy_floating():
    _check_return_type(he.h8_mahe)


def test_h8_mahe__list_input_matches_arrays():
    _check_list_input(he.h8_mahe)


def test_h8_mahe__nan_pair_removed():
    _check_nan_pair_removed(he.h8_mahe)


def test_h8_mahe__inf_pair_removed():
    _check_inf_pair_removed(he.h8_mahe)


def test_h8_mahe__replace_nan_used():
    _check_replace_nan(he.h8_mahe)


def test_h8_mahe__replace_inf_used():
    _check_replace_inf(he.h8_mahe)


def test_h8_mahe__remove_neg_drops_pair():
    _check_remove_neg(he.h8_mahe)


def test_h8_mahe__remove_zero_drops_pair():
    _check_remove_zero(he.h8_mahe)


# ---------------------------------------------------------------------------
# h8_rmshe: sqrt(mean(H8^2)). On SIM/OBS: sqrt((1/4 + 1/16 + 1/4)/3) = sqrt(3)/4.
# ---------------------------------------------------------------------------

def test_h8_rmshe__closed_form_value():
    _close(he.h8_rmshe(SIM, OBS), math.sqrt(3.0) / 4.0)


def test_h8_rmshe__at_least_mean_absolute_h8_error():
    assert float(he.h8_rmshe(SIM, OBS)) >= float(he.h8_mahe(SIM, OBS))


def test_h8_rmshe__double_simulated_gives_half():
    _close(he.h8_rmshe(2.0 * OBS, OBS), 0.5)


def test_h8_rmshe__return_type_numpy_floating():
    _check_return_type(he.h8_rmshe)


def test_h8_rmshe__list_input_matches_arrays():
    _check_list_input(he.h8_rmshe)


def test_h8_rmshe__nan_pair_removed():
    _check_nan_pair_removed(he.h8_rmshe)


def test_h8_rmshe__inf_pair_removed():
    _check_inf_pair_removed(he.h8_rmshe)


def test_h8_rmshe__replace_nan_used():
    _check_replace_nan(he.h8_rmshe)


def test_h8_rmshe__replace_inf_used():
    _check_replace_inf(he.h8_rmshe)


def test_h8_rmshe__remove_neg_drops_pair():
    _check_remove_neg(he.h8_rmshe)


def test_h8_rmshe__remove_zero_drops_pair():
    _check_remove_zero(he.h8_rmshe)


# ---------------------------------------------------------------------------
# h10_mhe: H10_i = ln(S_i/O_i); result = mean(H10). Same as mle by definition.
# ---------------------------------------------------------------------------

def test_h10_mhe__closed_form_value():
    _close(he.h10_mhe(SIM, OBS), math.log(3.0) / 3.0)


def test_h10_mhe__equals_mle():
    # Identity: H10 is the log ratio that mle averages.
    _close(he.h10_mhe(SIM, OBS), he.mle(SIM, OBS))


def test_h10_mhe__constant_log_ratio_returns_that_log_ratio():
    _close(he.h10_mhe(OBS * math.exp(0.3), OBS), 0.3)


def test_h10_mhe__return_type_numpy_floating():
    _check_return_type(he.h10_mhe)


def test_h10_mhe__list_input_matches_arrays():
    _check_list_input(he.h10_mhe)


def test_h10_mhe__nan_pair_removed():
    _check_nan_pair_removed(he.h10_mhe)


def test_h10_mhe__inf_pair_removed():
    _check_inf_pair_removed(he.h10_mhe)


def test_h10_mhe__replace_nan_used():
    _check_replace_nan(he.h10_mhe)


def test_h10_mhe__replace_inf_used():
    _check_replace_inf(he.h10_mhe)


def test_h10_mhe__remove_neg_drops_pair():
    _check_remove_neg(he.h10_mhe)


def test_h10_mhe__remove_zero_drops_pair():
    _check_remove_zero(he.h10_mhe)


# ---------------------------------------------------------------------------
# h10_mahe: mean |H10|. Same as male by definition. On SIM/OBS: ln(16/3)/3.
# ---------------------------------------------------------------------------

def test_h10_mahe__closed_form_value():
    _close(he.h10_mahe(SIM, OBS), math.log(16.0 / 3.0) / 3.0)


def test_h10_mahe__equals_male():
    _close(he.h10_mahe(SIM, OBS), he.male(SIM, OBS))


def test_h10_mahe__constant_negative_log_ratio_returns_its_magnitude():
    _close(he.h10_mahe(OBS * math.exp(-0.3), OBS), 0.3)


def test_h10_mahe__return_type_numpy_floating():
    _check_return_type(he.h10_mahe)


def test_h10_mahe__list_input_matches_arrays():
    _check_list_input(he.h10_mahe)


def test_h10_mahe__nan_pair_removed():
    _check_nan_pair_removed(he.h10_mahe)


def test_h10_mahe__inf_pair_removed():
    _check_inf_pair_removed(he.h10_mahe)


def test_h10_mahe__replace_nan_used():
    _check_replace_nan(he.h10_mahe)


def test_h10_mahe__replace_inf_used():
    _check_replace_inf(he.h10_mahe)


def test_h10_mahe__remove_neg_drops_pair():
    _check_remove_neg(he.h10_mahe)


def test_h10_mahe__remove_zero_drops_pair():
    _check_remove_zero(he.h10_mahe)


# ---------------------------------------------------------------------------
# h10_rmshe: sqrt(mean(H10^2)). On SIM/OBS: sqrt((2 ln(2)^2 + ln(4/3)^2)/3).
# ---------------------------------------------------------------------------

def test_h10_rmshe__closed_form_value():
    _close(he.h10_rmshe(SIM, OBS), math.sqrt((2.0 * LN2**2 + LN34**2) / 3.0))


def test_h10_rmshe__square_equals_msle():
    # Identity: msle = mean(H10^2), so h10_rmshe^2 = msle.
    _close(he.h10_rmshe(SIM, OBS) ** 2, he.msle(SIM, OBS))


def test_h10_rmshe__constant_log_ratio_returns_its_magnitude():
    _close(he.h10_rmshe(OBS * math.exp(-0.3), OBS), 0.3)


def test_h10_rmshe__return_type_numpy_floating():
    _check_return_type(he.h10_rmshe)


def test_h10_rmshe__list_input_matches_arrays():
    _check_list_input(he.h10_rmshe)


def test_h10_rmshe__nan_pair_removed():
    _check_nan_pair_removed(he.h10_rmshe)


def test_h10_rmshe__inf_pair_removed():
    _check_inf_pair_removed(he.h10_rmshe)


def test_h10_rmshe__replace_nan_used():
    _check_replace_nan(he.h10_rmshe)


def test_h10_rmshe__replace_inf_used():
    _check_replace_inf(he.h10_rmshe)


def test_h10_rmshe__remove_neg_drops_pair():
    _check_remove_neg(he.h10_rmshe)


def test_h10_rmshe__remove_zero_drops_pair():
    _check_remove_zero(he.h10_rmshe)


# ---------------------------------------------------------------------------
# mean_var: var(ln O) - var(ln S). The docs do not say whether var uses ddof 0
# or 1, so no closed value is asserted. Identities and the sign only.
# ---------------------------------------------------------------------------

def test_mean_var__identical_series_gives_zero():
    _close(he.mean_var(OBS, OBS), 0.0)


def test_mean_var__antisymmetric_under_swap():
    # Swapping gives var(ln S) - var(ln O).
    _close(he.mean_var(OBS, SIM), -he.mean_var(SIM, OBS))


def test_mean_var__invariant_to_common_scaling():
    # Scaling both series by c adds ln(c) to every log, which leaves variances unchanged.
    _close(he.mean_var(3.0 * SIM, 3.0 * OBS), he.mean_var(SIM, OBS))


def test_mean_var__positive_when_observed_log_spread_is_larger():
    # obs logs are 0, 2.30, 4.61 (large spread); sim logs are close together.
    S = np.array([10.0, 10.5, 11.0])
    O = np.array([1.0, 10.0, 100.0])
    assert float(he.mean_var(S, O)) > 0.0


def test_mean_var__return_type_numpy_floating():
    _check_return_type(he.mean_var)


def test_mean_var__list_input_matches_arrays():
    _check_list_input(he.mean_var)


def test_mean_var__nan_pair_removed():
    _check_nan_pair_removed(he.mean_var)


def test_mean_var__inf_pair_removed():
    _check_inf_pair_removed(he.mean_var)


def test_mean_var__replace_nan_used():
    _check_replace_nan(he.mean_var)


def test_mean_var__replace_inf_used():
    _check_replace_inf(he.mean_var)


def test_mean_var__remove_neg_drops_pair():
    _check_remove_neg(he.mean_var)


def test_mean_var__remove_zero_drops_pair():
    _check_remove_zero(he.mean_var)


# ---------------------------------------------------------------------------
# rmse: sqrt((1/n) sum (S_i - O_i)^2)     range 0 <= RMSE < inf
# On SIM/OBS: sqrt((1 + 1 + 9)/3) = sqrt(11/3).
# ---------------------------------------------------------------------------

def test_rmse__closed_form_value():
    _close(he.rmse(SIM, OBS), math.sqrt(11.0 / 3.0))


def test_rmse__symmetric_under_swap():
    _close(he.rmse(OBS, SIM), he.rmse(SIM, OBS))


def test_rmse__constant_offset_gives_absolute_offset():
    # S = O + c gives every residual equal to c.
    _close(he.rmse(OBS + 0.5, OBS), 0.5)


def test_rmse__identical_series_gives_zero():
    _close(he.rmse(OBS, OBS), 0.0)


def test_rmse__non_negative_for_random_data():
    S, O = _random_pair()
    assert float(he.rmse(S, O)) >= 0.0


def test_rmse__return_type_numpy_floating():
    _check_return_type(he.rmse)


def test_rmse__list_input_matches_arrays():
    _check_list_input(he.rmse)


def test_rmse__nan_pair_removed():
    _check_nan_pair_removed(he.rmse)


def test_rmse__inf_pair_removed():
    _check_inf_pair_removed(he.rmse)


def test_rmse__replace_nan_used():
    _check_replace_nan(he.rmse)


def test_rmse__replace_inf_used():
    _check_replace_inf(he.rmse)


def test_rmse__remove_neg_drops_pair():
    _check_remove_neg(he.rmse)


def test_rmse__remove_zero_drops_pair():
    _check_remove_zero(he.rmse)


# ---------------------------------------------------------------------------
# nse: 1 - sum (S-O)^2 / sum (O - Obar)^2     range -inf < NSE < 1
# On SIM/OBS: sum (S-O)^2 = 11 and sum (O-Obar)^2 = 26 - 3*(8/3)^2 = 14/3,
# so NSE = 1 - 33/14 = -19/14.
# ---------------------------------------------------------------------------

def test_nse__closed_form_value():
    _close(he.nse(SIM, OBS), -19.0 / 14.0)


def test_nse__identical_series_gives_one():
    _close(he.nse(OBS, OBS), 1.0)


def test_nse__constant_mean_simulation_gives_zero():
    # S = Obar everywhere: numerator equals the denominator.
    _close(he.nse(np.full_like(OBS, OBS.mean()), OBS), 0.0)


def test_nse__below_one_for_random_data():
    S, O = _random_pair()
    assert float(he.nse(S, O)) < 1.0


def test_nse__return_type_numpy_floating():
    _check_return_type(he.nse)


def test_nse__list_input_matches_arrays():
    _check_list_input(he.nse)


def test_nse__nan_pair_removed():
    _check_nan_pair_removed(he.nse)


def test_nse__inf_pair_removed():
    _check_inf_pair_removed(he.nse)


def test_nse__replace_nan_used():
    _check_replace_nan(he.nse)


def test_nse__replace_inf_used():
    _check_replace_inf(he.nse)


def test_nse__remove_neg_drops_pair():
    _check_remove_neg(he.nse)


def test_nse__remove_zero_drops_pair():
    _check_remove_zero(he.nse)


# ---------------------------------------------------------------------------
# mape: MAPE = (100%/n) sum |(S_i - O_i)/O_i|     range 0 <= MAPE < inf
# On SIM/OBS: (100/3) * (1 + 1/4 + 1) = 75.
# ---------------------------------------------------------------------------

def test_mape__closed_form_value():
    _close(he.mape(SIM, OBS), 75.0)


def test_mape__double_observed_gives_one_hundred_percent():
    # S = 2O gives |S-O|/|O| = 1 for every pair.
    _close(he.mape(2.0 * OBS, OBS), 100.0)


def test_mape__identical_series_gives_zero():
    # Documented: 0% indicates perfect agreement.
    _close(he.mape(OBS, OBS), 0.0)


def test_mape__non_negative_for_random_data():
    S, O = _random_pair()
    assert float(he.mape(S, O)) >= 0.0


def test_mape__return_type_numpy_floating():
    _check_return_type(he.mape)


def test_mape__list_input_matches_arrays():
    _check_list_input(he.mape)


def test_mape__nan_pair_removed():
    _check_nan_pair_removed(he.mape)


def test_mape__inf_pair_removed():
    _check_inf_pair_removed(he.mape)


def test_mape__replace_nan_used():
    _check_replace_nan(he.mape)


def test_mape__replace_inf_used():
    _check_replace_inf(he.mape)


def test_mape__remove_neg_drops_pair():
    _check_remove_neg(he.mape)


def test_mape__remove_zero_drops_pair():
    _check_remove_zero(he.mape)


# ---------------------------------------------------------------------------
# pearson_r: sum (O-Obar)(S-Sbar) / (sqrt(sum (O-Obar)^2) sqrt(sum (S-Sbar)^2))
# range -1 <= R <= 1. On SIM/OBS: numerator 8/3, denominators give
# R = 4/sqrt(91).
# ---------------------------------------------------------------------------

def test_pearson_r__closed_form_value():
    _close(he.pearson_r(SIM, OBS), 4.0 / math.sqrt(91.0))


def test_pearson_r__symmetric_under_swap():
    _close(he.pearson_r(OBS, SIM), he.pearson_r(SIM, OBS))


def test_pearson_r__invariant_to_positive_affine_change_of_simulated():
    _close(he.pearson_r(2.0 * SIM + 5.0, OBS), he.pearson_r(SIM, OBS))


def test_pearson_r__negated_simulated_flips_sign():
    _close(he.pearson_r(-SIM, OBS), -he.pearson_r(SIM, OBS))


def test_pearson_r__within_minus_one_and_one_for_random_data():
    S, O = _random_pair()
    value = float(he.pearson_r(S, O))
    assert -1.0 <= value <= 1.0


def test_pearson_r__return_type_numpy_floating():
    _check_return_type(he.pearson_r)


def test_pearson_r__list_input_matches_arrays():
    _check_list_input(he.pearson_r)


def test_pearson_r__nan_pair_removed():
    _check_nan_pair_removed(he.pearson_r)


def test_pearson_r__inf_pair_removed():
    _check_inf_pair_removed(he.pearson_r)


def test_pearson_r__replace_nan_used():
    _check_replace_nan(he.pearson_r)


def test_pearson_r__replace_inf_used():
    _check_replace_inf(he.pearson_r)


def test_pearson_r__remove_neg_drops_pair():
    _check_remove_neg(he.pearson_r)


def test_pearson_r__remove_zero_drops_pair():
    _check_remove_zero(he.pearson_r)


# ---------------------------------------------------------------------------
# h1_mhe: H1_i = (S_i - O_i)/O_i; result = mean(H1). Equals mean(S/O) - 1.
# On SIM/OBS: (1 - 1/4 + 1)/3 = 7/12.
# ---------------------------------------------------------------------------

def test_h1_mhe__closed_form_value():
    _close(he.h1_mhe(SIM, OBS), 7.0 / 12.0)


def test_h1_mhe__equals_mean_ratio_minus_one():
    # Identity: (S-O)/O = S/O - 1.
    _close(he.h1_mhe(SIM, OBS), np.mean(SIM / OBS) - 1.0)


def test_h1_mhe__double_simulated_gives_one():
    _close(he.h1_mhe(2.0 * OBS, OBS), 1.0)


def test_h1_mhe__half_simulated_gives_minus_half():
    _close(he.h1_mhe(0.5 * OBS, OBS), -0.5)


def test_h1_mhe__identical_series_gives_zero():
    _close(he.h1_mhe(OBS, OBS), 0.0)


def test_h1_mhe__return_type_numpy_floating():
    _check_return_type(he.h1_mhe)


def test_h1_mhe__list_input_matches_arrays():
    _check_list_input(he.h1_mhe)


def test_h1_mhe__nan_pair_removed():
    _check_nan_pair_removed(he.h1_mhe)


def test_h1_mhe__inf_pair_removed():
    _check_inf_pair_removed(he.h1_mhe)


def test_h1_mhe__replace_nan_used():
    _check_replace_nan(he.h1_mhe)


def test_h1_mhe__replace_inf_used():
    _check_replace_inf(he.h1_mhe)


def test_h1_mhe__remove_neg_drops_pair():
    _check_remove_neg(he.h1_mhe)


def test_h1_mhe__remove_zero_drops_pair():
    _check_remove_zero(he.h1_mhe)
