"""Unit tests for a subset of the HydroErr metrics.

Expected values are worked out by hand for SIM and OBS:
    S - O     = [1, 1, -2]
    S / O     = [2, 1.25, 0.8]
    O - mean  = [-4, -1, 5]
    S - mean  = [-3, 0, 3]

Strict xfail tests mark places where the code disagrees with its own docstring.
"""

import numpy as np
import pytest

import HydroErr.HydroErr as he

SIM = np.array([2.0, 5.0, 8.0])
OBS = np.array([1.0, 4.0, 10.0])
LOG1P = np.log([3 / 2, 6 / 5, 9 / 11])  # ln((1 + S) / (1 + O))


# acc


def test_acc__hand_computed_value():
    assert he.acc(SIM, OBS) == pytest.approx(3 / np.sqrt(21))


def test_acc__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.acc(sim, obs)
    assert result == pytest.approx(3 / np.sqrt(21))


def test_acc__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.acc(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(3 / np.sqrt(21))


def test_acc__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.acc(SIM, OBS[:-1])


# h1_mhe


def test_h1_mhe__hand_computed_value():
    assert he.h1_mhe(SIM, OBS) == pytest.approx(0.35)


def test_h1_mhe__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.h1_mhe(sim, obs)
    assert result == pytest.approx(0.35)


def test_h1_mhe__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.h1_mhe(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(0.35)


def test_h1_mhe__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.h1_mhe(SIM, OBS[:-1])


def test_h1_mhe__perfect_match():
    assert he.h1_mhe(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# h10_mahe


def test_h10_mahe__hand_computed_value():
    assert he.h10_mahe(SIM, OBS) == pytest.approx(np.mean(np.abs(LOG1P)))


def test_h10_mahe__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.h10_mahe(sim, obs)
    assert result == pytest.approx(np.mean(np.abs(LOG1P)))


def test_h10_mahe__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.h10_mahe(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(np.mean(np.abs(LOG1P)))


def test_h10_mahe__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.h10_mahe(SIM, OBS[:-1])


def test_h10_mahe__perfect_match():
    assert he.h10_mahe(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# h10_mhe


def test_h10_mhe__hand_computed_value():
    assert he.h10_mhe(SIM, OBS) == pytest.approx(np.mean(LOG1P))


def test_h10_mhe__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.h10_mhe(sim, obs)
    assert result == pytest.approx(np.mean(LOG1P))


def test_h10_mhe__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.h10_mhe(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(np.mean(LOG1P))


def test_h10_mhe__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.h10_mhe(SIM, OBS[:-1])


def test_h10_mhe__perfect_match():
    assert he.h10_mhe(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# h10_rmshe


def test_h10_rmshe__hand_computed_value():
    assert he.h10_rmshe(SIM, OBS) == pytest.approx(np.sqrt(np.mean(LOG1P**2)))


def test_h10_rmshe__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.h10_rmshe(sim, obs)
    assert result == pytest.approx(np.sqrt(np.mean(LOG1P**2)))


def test_h10_rmshe__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.h10_rmshe(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(np.sqrt(np.mean(LOG1P**2)))


def test_h10_rmshe__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.h10_rmshe(SIM, OBS[:-1])


def test_h10_rmshe__perfect_match():
    assert he.h10_rmshe(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# h7_mahe


def test_h7_mahe__hand_computed_value():
    assert he.h7_mahe(SIM, OBS) == pytest.approx(1.8125 / 3)


def test_h7_mahe__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.h7_mahe(sim, obs)
    assert result == pytest.approx(1.8125 / 3)


def test_h7_mahe__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.h7_mahe(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(1.8125 / 3)


def test_h7_mahe__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.h7_mahe(SIM, OBS[:-1])


def test_h7_mahe__perfect_match():
    assert he.h7_mahe(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# h7_mhe


def test_h7_mhe__hand_computed_value():
    assert he.h7_mhe(SIM, OBS) == pytest.approx(0.4375)


def test_h7_mhe__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.h7_mhe(sim, obs)
    assert result == pytest.approx(0.4375)


def test_h7_mhe__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.h7_mhe(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(0.4375)


def test_h7_mhe__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.h7_mhe(SIM, OBS[:-1])


def test_h7_mhe__perfect_match():
    assert he.h7_mhe(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# h7_rmshe


def test_h7_rmshe__hand_computed_value():
    assert he.h7_rmshe(SIM, OBS) == pytest.approx(np.sqrt((1.25**2 + 0.3125**2 + 0.25**2) / 3))


def test_h7_rmshe__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.h7_rmshe(sim, obs)
    assert result == pytest.approx(np.sqrt((1.25**2 + 0.3125**2 + 0.25**2) / 3))


def test_h7_rmshe__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.h7_rmshe(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(np.sqrt((1.25**2 + 0.3125**2 + 0.25**2) / 3))


def test_h7_rmshe__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.h7_rmshe(SIM, OBS[:-1])


def test_h7_rmshe__perfect_match():
    assert he.h7_rmshe(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# h8_mahe


def test_h8_mahe__hand_computed_value():
    assert he.h8_mahe(SIM, OBS) == pytest.approx(0.725 / 3)


def test_h8_mahe__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.h8_mahe(sim, obs)
    assert result == pytest.approx(0.725 / 3)


def test_h8_mahe__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.h8_mahe(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(0.725 / 3)


def test_h8_mahe__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.h8_mahe(SIM, OBS[:-1])


def test_h8_mahe__perfect_match():
    assert he.h8_mahe(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# h8_mhe


def test_h8_mhe__hand_computed_value():
    assert he.h8_mhe(SIM, OBS) == pytest.approx(0.175)


def test_h8_mhe__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.h8_mhe(sim, obs)
    assert result == pytest.approx(0.175)


def test_h8_mhe__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.h8_mhe(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(0.175)


def test_h8_mhe__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.h8_mhe(SIM, OBS[:-1])


def test_h8_mhe__perfect_match():
    assert he.h8_mhe(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# h8_rmshe


def test_h8_rmshe__hand_computed_value():
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(np.sqrt((0.5**2 + 0.125**2 + 0.1**2) / 3))


def test_h8_rmshe__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.h8_rmshe(sim, obs)
    assert result == pytest.approx(np.sqrt((0.5**2 + 0.125**2 + 0.1**2) / 3))


def test_h8_rmshe__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.h8_rmshe(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(np.sqrt((0.5**2 + 0.125**2 + 0.1**2) / 3))


def test_h8_rmshe__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.h8_rmshe(SIM, OBS[:-1])


def test_h8_rmshe__perfect_match():
    assert he.h8_rmshe(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# male


def test_male__hand_computed_value():
    assert he.male(SIM, OBS) == pytest.approx(np.mean(np.abs(LOG1P)))


def test_male__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.male(sim, obs)
    assert result == pytest.approx(np.mean(np.abs(LOG1P)))


def test_male__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.male(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(np.mean(np.abs(LOG1P)))


def test_male__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.male(SIM, OBS[:-1])


def test_male__perfect_match():
    assert he.male(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# mapd


def test_mapd__hand_computed_value():
    assert he.mapd(SIM, OBS) == pytest.approx(4 / 15)


def test_mapd__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.mapd(sim, obs)
    assert result == pytest.approx(4 / 15)


def test_mapd__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.mapd(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(4 / 15)


def test_mapd__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.mapd(SIM, OBS[:-1])


def test_mapd__perfect_match():
    assert he.mapd(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# mape


def test_mape__hand_computed_value():
    assert he.mape(SIM, OBS) == pytest.approx(145 / 3)


def test_mape__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.mape(sim, obs)
    assert result == pytest.approx(145 / 3)


def test_mape__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.mape(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(145 / 3)


def test_mape__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.mape(SIM, OBS[:-1])


def test_mape__perfect_match():
    assert he.mape(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# mean_var


def test_mean_var__hand_computed_value():
    assert he.mean_var(SIM, OBS) == pytest.approx(np.mean((LOG1P - LOG1P.mean()) ** 2))


def test_mean_var__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.mean_var(sim, obs)
    assert result == pytest.approx(np.mean((LOG1P - LOG1P.mean()) ** 2))


def test_mean_var__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.mean_var(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(np.mean((LOG1P - LOG1P.mean()) ** 2))


def test_mean_var__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.mean_var(SIM, OBS[:-1])


def test_mean_var__perfect_match():
    assert he.mean_var(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# mle


def test_mle__hand_computed_value():
    assert he.mle(SIM, OBS) == pytest.approx(np.mean(LOG1P))


def test_mle__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.mle(sim, obs)
    assert result == pytest.approx(np.mean(LOG1P))


def test_mle__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.mle(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(np.mean(LOG1P))


def test_mle__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.mle(SIM, OBS[:-1])


def test_mle__perfect_match():
    assert he.mle(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# msle


def test_msle__hand_computed_value():
    assert he.msle(SIM, OBS) == pytest.approx(np.mean(LOG1P**2))


def test_msle__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.msle(sim, obs)
    assert result == pytest.approx(np.mean(LOG1P**2))


def test_msle__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.msle(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(np.mean(LOG1P**2))


def test_msle__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.msle(SIM, OBS[:-1])


def test_msle__perfect_match():
    assert he.msle(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# nse


def test_nse__hand_computed_value():
    assert he.nse(SIM, OBS) == pytest.approx(6 / 7)


def test_nse__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.nse(sim, obs)
    assert result == pytest.approx(6 / 7)


def test_nse__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.nse(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(6 / 7)


def test_nse__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.nse(SIM, OBS[:-1])


def test_nse__perfect_match():
    assert he.nse(OBS, OBS.copy()) == pytest.approx(1, abs=1e-12)


# pearson_r


def test_pearson_r__hand_computed_value():
    assert he.pearson_r(SIM, OBS) == pytest.approx(27 / np.sqrt(756))


def test_pearson_r__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.pearson_r(sim, obs)
    assert result == pytest.approx(27 / np.sqrt(756))


def test_pearson_r__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.pearson_r(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(27 / np.sqrt(756))


def test_pearson_r__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.pearson_r(SIM, OBS[:-1])


def test_pearson_r__perfect_match():
    assert he.pearson_r(OBS, OBS.copy()) == pytest.approx(1, abs=1e-12)


# rmse


def test_rmse__hand_computed_value():
    assert he.rmse(SIM, OBS) == pytest.approx(np.sqrt(2))


def test_rmse__drops_nan_and_inf_pairs():
    sim = np.r_[SIM, np.nan, 3.0]
    obs = np.r_[OBS, 3.0, np.inf]
    with pytest.warns(UserWarning):
        result = he.rmse(sim, obs)
    assert result == pytest.approx(np.sqrt(2))


def test_rmse__remove_neg_and_zero_drop_pairs():
    sim = np.r_[SIM, -3.0, 0.0]
    obs = np.r_[OBS, 3.0, 3.0]
    with pytest.warns(UserWarning):
        result = he.rmse(sim, obs, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(np.sqrt(2))


def test_rmse__rejects_unequal_lengths():
    with pytest.raises(ValueError, match="not the same size"):
        he.rmse(SIM, OBS[:-1])


def test_rmse__perfect_match():
    assert he.rmse(OBS, OBS.copy()) == pytest.approx(0, abs=1e-12)


# Behaviour specific to individual metrics


def test_acc__perfect_match_gives_n_minus_1_over_n():
    assert he.acc(OBS, OBS.copy()) == pytest.approx(2 / 3)


@pytest.mark.xfail(strict=True, reason="sample std (ddof=1) is combined with a 1/n factor")
def test_acc__perfect_match_is_one():
    assert he.acc(OBS, OBS.copy()) == pytest.approx(1)


def test_pearson_r__negative_linear_relation_is_minus_one():
    assert he.pearson_r(20 - 2 * OBS, OBS) == pytest.approx(-1)


def test_pearson_r__ignores_scale_and_offset():
    assert he.pearson_r(3 * SIM + 7, OBS) == pytest.approx(he.pearson_r(SIM, OBS))


def test_nse__predicting_observed_mean_is_zero():
    assert he.nse(np.full(3, OBS.mean()), OBS) == pytest.approx(0, abs=1e-12)


def test_nse__worse_than_mean_is_negative():
    assert he.nse(OBS[::-1], OBS) < 0


def test_rmse__symmetric_in_its_arguments():
    assert he.rmse(SIM, OBS) == pytest.approx(he.rmse(OBS, SIM))


def test_rmse__replace_nan_substitutes_value():
    with pytest.warns(UserWarning):
        result = he.rmse(np.array([np.nan, 2.0]), np.array([3.0, 2.0]), replace_nan=0)
    assert result == pytest.approx(np.sqrt(4.5))


@pytest.mark.xfail(strict=True, reason="treat_values only applies replace_inf when replace_nan is set")
def test_rmse__replace_inf_works_without_replace_nan():
    with pytest.warns(UserWarning):
        result = he.rmse(np.array([np.inf, 2.0]), np.array([3.0, 2.0]), replace_inf=0)
    assert result == pytest.approx(np.sqrt(4.5))


@pytest.mark.xfail(strict=True, reason="code divides by the min of all ratios, not min(O_i, S_i)")
def test_h7_mhe__matches_docstring_elementwise_min():
    assert he.h7_mhe(SIM, OBS) == pytest.approx(1 / 3)


@pytest.mark.xfail(strict=True, reason="code divides by the max of all ratios, not max(O_i, S_i)")
def test_h8_mhe__matches_docstring_elementwise_max():
    assert he.h8_mhe(SIM, OBS) == pytest.approx(1 / 6)


@pytest.mark.xfail(strict=True, reason="code uses log1p, the docstring says ln(S/O)")
def test_h10_mhe__matches_docstring_log_ratio():
    assert he.h10_mhe(SIM, OBS) == pytest.approx(np.mean(np.log(SIM / OBS)))


@pytest.mark.xfail(strict=True, reason="code uses log1p, the docstring says ln(S/O)")
def test_h10_mahe__matches_docstring_log_ratio():
    assert he.h10_mahe(SIM, OBS) == pytest.approx(np.mean(np.abs(np.log(SIM / OBS))))


@pytest.mark.xfail(strict=True, reason="code uses log1p, the docstring says ln(S/O)")
def test_h10_rmshe__matches_docstring_log_ratio():
    assert he.h10_rmshe(SIM, OBS) == pytest.approx(np.sqrt(np.mean(np.log(SIM / OBS) ** 2)))


@pytest.mark.xfail(strict=True, reason="code uses log1p, the docstring says ln(S/O)")
def test_male__matches_docstring_log_ratio():
    assert he.male(SIM, OBS) == pytest.approx(np.mean(np.abs(np.log(SIM / OBS))))


@pytest.mark.xfail(strict=True, reason="code uses log1p, the docstring says ln(S/O)")
def test_mle__matches_docstring_log_ratio():
    assert he.mle(SIM, OBS) == pytest.approx(np.mean(np.log(SIM / OBS)))


@pytest.mark.xfail(strict=True, reason="code uses log1p, the docstring says ln(S/O)")
def test_msle__matches_docstring_log_ratio():
    assert he.msle(SIM, OBS) == pytest.approx(np.mean(np.log(SIM / OBS) ** 2))


@pytest.mark.xfail(strict=True, reason="code returns the variance of the log differences")
def test_mean_var__matches_docstring_difference_of_variances():
    assert he.mean_var(SIM, OBS) == pytest.approx(np.var(np.log(OBS)) - np.var(np.log(SIM)))


@pytest.mark.xfail(strict=True, reason="formula says 100% but a fraction is returned")
def test_mapd__matches_docstring_percentage():
    assert he.mapd(SIM, OBS) == pytest.approx(100 * 4 / 15)
