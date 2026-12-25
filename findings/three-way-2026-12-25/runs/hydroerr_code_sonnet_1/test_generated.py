"""Unit tests for a selection of HydroErr metrics.

Expected values are worked out by hand from the small series below. Where the code and its
docstring disagree, the ordinary tests pin what the code does today and a strict xfail test
states what the docstring says.
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

SIM = np.array([2.0, 4.0, 9.0])
OBS = np.array([1.0, 5.0, 6.0])
# SIM - OBS = 1, -1, 3;  SIM / OBS = 2, 0.8, 1.5;  (SIM - OBS) / OBS = 1, -0.2, 0.5
# ln(1 + SIM) - ln(1 + OBS):
LOG = np.log(np.array([3 / 2, 5 / 6, 10 / 7]))
R = 16 / np.sqrt(14 * 26)

approx = pytest.approx


# acc
def test_acc__hand_computed_value():
    assert he.acc(SIM, OBS) == approx(R * 2 / 3)


def test_acc__identical_series_gives_n_minus_1_over_n():
    assert he.acc(OBS, OBS) == approx(2 / 3)


def test_acc__invariant_to_shift_and_positive_scale():
    assert he.acc(3 * SIM + 10, OBS) == approx(he.acc(SIM, OBS))


def test_acc__negating_simulation_flips_sign():
    assert he.acc(-SIM, OBS) == approx(-he.acc(SIM, OBS))


@pytest.mark.xfail(strict=True, reason="docstring: 1 is perfect; code gives (n-1)/n")
def test_acc__identical_series_gives_one_as_documented():
    assert he.acc(OBS, OBS) == approx(1.0)


# h1_mhe
def test_h1_mhe__hand_computed_value():
    assert he.h1_mhe(SIM, OBS) == approx(1.3 / 3)


def test_h1_mhe__perfect_match_is_zero():
    assert he.h1_mhe(OBS, OBS) == 0


def test_h1_mhe__underprediction_is_negative():
    assert he.h1_mhe(OBS / 2, OBS) == approx(-0.5)


def test_h1_mhe__remove_zero_drops_zero_observation():
    with pytest.warns(UserWarning, match="zero"):
        result = he.h1_mhe([7, 2, 4, 9], [0, 1, 5, 6], remove_zero=True)
    assert result == approx(1.3 / 3)


# h7_mhe, h7_mahe, h7_rmshe (relative errors divided by the smallest ratio, 0.8)
def test_h7_mhe__hand_computed_value():
    assert he.h7_mhe(SIM, OBS) == approx(1.3 / 3 / 0.8)


def test_h7_mhe__perfect_match_is_zero():
    assert he.h7_mhe(OBS, OBS) == 0


def test_h7_mhe__constant_ratio():
    assert he.h7_mhe(2 * OBS, OBS) == approx(0.5)


@pytest.mark.xfail(strict=True, reason="docstring divides each term by min(O_i, S_i)")
def test_h7_mhe__divides_each_term_by_its_own_minimum_as_documented():
    expected = np.mean((SIM - OBS) / np.minimum(SIM, OBS))
    assert he.h7_mhe(SIM, OBS) == approx(expected)


def test_h7_mahe__hand_computed_value():
    assert he.h7_mahe(SIM, OBS) == approx(1.7 / 3 / 0.8)


def test_h7_mahe__perfect_match_is_zero():
    assert he.h7_mahe(OBS, OBS) == 0


def test_h7_mahe__not_less_than_absolute_mean_error():
    assert he.h7_mahe(SIM, OBS) >= abs(he.h7_mhe(SIM, OBS))


def test_h7_rmshe__hand_computed_value():
    assert he.h7_rmshe(SIM, OBS) == approx(np.sqrt(0.43) / 0.8)


def test_h7_rmshe__perfect_match_is_zero():
    assert he.h7_rmshe(OBS, OBS) == 0


def test_h7_rmshe__not_less_than_mahe():
    assert he.h7_rmshe(SIM, OBS) >= he.h7_mahe(SIM, OBS)


# h8_mhe, h8_mahe, h8_rmshe (relative errors divided by the largest ratio, 2)
def test_h8_mhe__hand_computed_value():
    assert he.h8_mhe(SIM, OBS) == approx(1.3 / 3 / 2)


def test_h8_mhe__perfect_match_is_zero():
    assert he.h8_mhe(OBS, OBS) == 0


def test_h8_mhe__constant_ratio():
    assert he.h8_mhe(2 * OBS, OBS) == approx(0.5)


@pytest.mark.xfail(strict=True, reason="docstring divides each term by max(O_i, S_i)")
def test_h8_mhe__divides_each_term_by_its_own_maximum_as_documented():
    expected = np.mean((SIM - OBS) / np.maximum(SIM, OBS))
    assert he.h8_mhe(SIM, OBS) == approx(expected)


def test_h8_mahe__hand_computed_value():
    assert he.h8_mahe(SIM, OBS) == approx(1.7 / 3 / 2)


def test_h8_mahe__perfect_match_is_zero():
    assert he.h8_mahe(OBS, OBS) == 0


def test_h8_mahe__not_less_than_absolute_mean_error():
    assert he.h8_mahe(SIM, OBS) >= abs(he.h8_mhe(SIM, OBS))


def test_h8_rmshe__hand_computed_value():
    assert he.h8_rmshe(SIM, OBS) == approx(np.sqrt(0.43) / 2)


def test_h8_rmshe__perfect_match_is_zero():
    assert he.h8_rmshe(OBS, OBS) == 0


def test_h8_rmshe__not_less_than_mahe():
    assert he.h8_rmshe(SIM, OBS) >= he.h8_mahe(SIM, OBS)


# h10_mhe, h10_mahe, h10_rmshe
def test_h10_mhe__hand_computed_value():
    assert he.h10_mhe(SIM, OBS) == approx(LOG.mean())


def test_h10_mhe__swapping_arguments_flips_sign():
    assert he.h10_mhe(OBS, SIM) == approx(-he.h10_mhe(SIM, OBS))


def test_h10_mhe__zeros_are_finite_because_of_log1p():
    assert he.h10_mhe([0, 1], [0, 0]) == approx(np.log(2) / 2)


def test_h10_mahe__hand_computed_value():
    assert he.h10_mahe(SIM, OBS) == approx(np.abs(LOG).mean())


def test_h10_mahe__symmetric_in_arguments():
    assert he.h10_mahe(OBS, SIM) == approx(he.h10_mahe(SIM, OBS))


def test_h10_mahe__perfect_match_is_zero():
    assert he.h10_mahe(OBS, OBS) == 0


def test_h10_rmshe__hand_computed_value():
    assert he.h10_rmshe(SIM, OBS) == approx(np.sqrt((LOG**2).mean()))


def test_h10_rmshe__symmetric_in_arguments():
    assert he.h10_rmshe(OBS, SIM) == approx(he.h10_rmshe(SIM, OBS))


def test_h10_rmshe__perfect_match_is_zero():
    assert he.h10_rmshe(OBS, OBS) == 0


# male
def test_male__hand_computed_value():
    assert he.male(SIM, OBS) == approx(np.abs(LOG).mean())


def test_male__perfect_match_is_zero():
    assert he.male(OBS, OBS) == 0


def test_male__replace_nan_substitutes_value():
    with pytest.warns(UserWarning, match="replaced"):
        result = he.male([np.nan, 3], [1, 3], replace_nan=1.0)
    assert result == 0


# mapd (returns a fraction, not a percentage)
def test_mapd__hand_computed_fraction():
    assert he.mapd(SIM, OBS) == approx(5 / 12)


def test_mapd__negative_observations_use_absolute_values():
    assert he.mapd(-SIM, -OBS) == approx(5 / 12)


def test_mapd__single_zero_observation_is_allowed():
    assert he.mapd([1, 2], [0, 2]) == approx(0.5)


@pytest.mark.xfail(strict=True, reason="docstring formula includes a factor of 100%")
def test_mapd__returns_percentage_as_documented():
    assert he.mapd(SIM, OBS) == approx(100 * 5 / 12)


# mape
def test_mape__hand_computed_percentage():
    assert he.mape(SIM, OBS) == approx(100 * 1.7 / 3)


def test_mape__perfect_match_is_zero():
    assert he.mape(OBS, OBS) == 0


def test_mape__zero_observation_gives_inf():
    with np.errstate(divide="ignore"):
        assert np.isinf(he.mape([1, 2], [0, 2]))


def test_mape__remove_zero_uses_remaining_count():
    with pytest.warns(UserWarning, match="zero"):
        result = he.mape([1, 3], [0, 2], remove_zero=True)
    assert result == approx(50)


# mean_var (variance of the log differences)
def test_mean_var__hand_computed_value():
    assert he.mean_var(SIM, OBS) == approx(np.var(LOG))


def test_mean_var__constant_log_offset_is_zero():
    assert he.mean_var(2 * (OBS + 1) - 1, OBS) == approx(0, abs=1e-15)


def test_mean_var__symmetric_in_arguments():
    assert he.mean_var(OBS, SIM) == approx(he.mean_var(SIM, OBS))


# mle
def test_mle__hand_computed_value():
    assert he.mle(SIM, OBS) == approx(LOG.mean())


def test_mle__overprediction_positive_underprediction_negative():
    assert he.mle(OBS + 1, OBS) > 0
    assert he.mle(OBS - 1, OBS) < 0


def test_mle__remove_neg_drops_negative_row():
    with pytest.warns(UserWarning, match="negative"):
        result = he.mle([-3, 2, 4, 9], [1, 1, 5, 6], remove_neg=True)
    assert result == approx(LOG.mean())


# msle
def test_msle__hand_computed_value():
    assert he.msle(SIM, OBS) == approx((LOG**2).mean())


def test_msle__perfect_match_is_zero():
    assert he.msle(OBS, OBS) == 0


def test_msle__equals_square_of_h10_rmshe():
    assert he.msle(SIM, OBS) == approx(he.h10_rmshe(SIM, OBS) ** 2)


# nse
def test_nse__hand_computed_value():
    assert he.nse(SIM, OBS) == approx(3 / 14)


def test_nse__perfect_match_is_one():
    assert he.nse(OBS, OBS) == 1


def test_nse__predicting_observed_mean_is_zero():
    assert he.nse(np.full(3, OBS.mean()), OBS) == approx(0)


def test_nse__worse_than_mean_is_negative():
    assert he.nse(OBS[::-1], OBS) < 0


def test_nse__constant_observations_give_minus_inf():
    with np.errstate(divide="ignore"):
        assert he.nse([1, 3], [2, 2]) == -np.inf


# pearson_r
def test_pearson_r__hand_computed_value():
    assert he.pearson_r(SIM, OBS) == approx(R)


def test_pearson_r__linear_relationship_is_plus_or_minus_one():
    assert he.pearson_r(2 * OBS + 3, OBS) == approx(1)
    assert he.pearson_r(-2 * OBS + 3, OBS) == approx(-1)


def test_pearson_r__matches_numpy_corrcoef():
    rng = np.random.default_rng(0)
    sim, obs = rng.random(50), rng.random(50)
    assert he.pearson_r(sim, obs) == approx(np.corrcoef(sim, obs)[0, 1])


def test_pearson_r__constant_series_is_nan():
    with np.errstate(invalid="ignore"):
        assert np.isnan(he.pearson_r([1, 1, 1], OBS))


# rmse
def test_rmse__hand_computed_value():
    assert he.rmse(SIM, OBS) == approx(np.sqrt(11 / 3))


def test_rmse__accepts_integer_lists():
    assert he.rmse([2, 4, 9], [1, 5, 6]) == approx(np.sqrt(11 / 3))


def test_rmse__nan_row_is_removed_with_warning():
    with pytest.warns(UserWarning, match="NaN"):
        result = he.rmse([np.nan, 2, 4, 9], [3, 1, 5, 6])
    assert result == approx(np.sqrt(11 / 3))


def test_rmse__inf_row_is_removed_with_warning():
    with pytest.warns(UserWarning, match="Inf"):
        result = he.rmse([np.inf, 2, 4, 9], [3, 1, 5, 6])
    assert result == approx(np.sqrt(11 / 3))


def test_rmse__unequal_lengths_raise():
    with pytest.raises(ValueError, match="same size"):
        he.rmse([1, 2], [1, 2, 3])


def test_rmse__two_dimensional_input_raises():
    with pytest.raises(ValueError, match="not one dimensional"):
        he.rmse(np.ones((2, 2)), np.ones((2, 2)))


def test_rmse__does_not_modify_inputs():
    sim = np.array([np.nan, 2.0])
    with pytest.warns(UserWarning):
        he.rmse(sim, np.array([1.0, 2.0]), replace_nan=0.0)
    assert np.isnan(sim[0])


@pytest.mark.xfail(strict=True, reason="treat_values only replaces inf if replace_nan is set")
def test_rmse__replace_inf_works_without_replace_nan():
    with pytest.warns(UserWarning):
        result = he.rmse([np.inf, 1], [5, 1], replace_inf=3.0)
    assert result == approx(np.sqrt(2))
