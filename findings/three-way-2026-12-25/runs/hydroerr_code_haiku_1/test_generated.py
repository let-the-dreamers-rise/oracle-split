"""Unit tests for selected HydroErr metric functions."""

import numpy as np
import pytest

import HydroErr.HydroErr as he

# Series from the HydroErr docstring examples.
SIM = np.array([5, 7, 9, 2, 4.5, 6.7])
OBS = np.array([4.7, 6, 10, 2.5, 4, 6.8])

# Two-point series with hand-computable answers.
SMALL_SIM = np.array([2.0, 3.0])
SMALL_OBS = np.array([1.0, 4.0])


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _check_nan_pairs_dropped(fn):
    sim = SIM.copy()
    sim[1] = np.nan
    with pytest.warns(UserWarning):
        got = fn(sim, OBS)
    keep = np.arange(SIM.size) != 1
    assert got == pytest.approx(fn(SIM[keep], OBS[keep]))


def _check_replace_nan(fn):
    sim = SIM.copy()
    sim[1] = np.nan
    with pytest.warns(UserWarning):
        got = fn(sim, OBS, replace_nan=0.0)
    sim_zeroed = SIM.copy()
    sim_zeroed[1] = 0.0
    assert got == pytest.approx(fn(sim_zeroed, OBS))


def _check_bad_shapes(fn):
    with pytest.raises(ValueError):
        fn(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        fn(np.ones((2, 2)), np.ones((2, 2)))


def _check_neg_pairs_dropped(fn):
    sim = np.array([2.0, -1.0, 3.0, 5.0])
    obs = np.array([1.0, 2.0, 4.0, 4.0])
    with pytest.warns(UserWarning):
        got = fn(sim, obs, remove_neg=True)
    keep = np.array([True, False, True, True])
    assert got == pytest.approx(fn(sim[keep], obs[keep]))


def _check_zero_pairs_dropped(fn):
    sim = np.array([2.0, 0.0, 3.0, 5.0])
    obs = np.array([1.0, 2.0, 0.0, 4.0])
    with pytest.warns(UserWarning):
        got = fn(sim, obs, remove_zero=True)
    keep = np.array([True, False, False, True])
    assert got == pytest.approx(fn(sim[keep], obs[keep]))


def _check_list_input(fn):
    assert fn(list(SIM), list(OBS)) == pytest.approx(fn(SIM, OBS))


# ---------------------------------------------------------------------------
# acc
# ---------------------------------------------------------------------------


def test_acc__known_value_small_example():
    # Anomalies: sim [-0.5, 0.5], obs [-1.5, 1.5]; sample sds 0.7071 and 2.1213.
    assert he.acc(SMALL_SIM, SMALL_OBS) == pytest.approx(0.5, abs=1e-12)


def test_acc__matches_sample_std_reference():
    # Reference written out from the formula the implementation uses (ddof=1 sds, factor 1/n).
    n = SIM.size
    a = SIM - SIM.mean()
    b = OBS - OBS.mean()
    expected = np.sum(a * b) / (n * np.std(SIM, ddof=1) * np.std(OBS, ddof=1))
    assert he.acc(SIM, OBS) == pytest.approx(expected)


@pytest.mark.xfail(
    strict=True,
    reason="acc uses sample std (ddof=1) with a 1/n factor, so identical series give (n-1)/n",
)
def test_acc__perfect_agreement_is_one():
    assert he.acc(OBS, OBS) == pytest.approx(1.0)


def test_acc__invariant_to_common_offset():
    assert he.acc(SIM + 10.0, OBS + 10.0) == pytest.approx(he.acc(SIM, OBS))


def test_acc__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.acc)


def test_acc__replace_nan_substitutes_value():
    _check_replace_nan(he.acc)


def test_acc__rejects_bad_shapes():
    _check_bad_shapes(he.acc)


# ---------------------------------------------------------------------------
# h1_mhe / h1_mahe / h1_rmshe   (relative error (S - O) / O)
# ---------------------------------------------------------------------------


def test_h1_mhe__known_value_small_example():
    # Relative errors: (2-1)/1 = 1 and (3-4)/4 = -0.25; mean = 0.375.
    assert he.h1_mhe(SMALL_SIM, SMALL_OBS) == pytest.approx(0.375)


def test_h1_mhe__matches_numpy_reference():
    assert he.h1_mhe(SIM, OBS) == pytest.approx(np.mean((SIM - OBS) / OBS))


def test_h1_mhe__scaled_simulation_gives_constant_error():
    # sim = 2 * obs means every relative error is exactly 1.
    assert he.h1_mhe(2 * OBS, OBS) == pytest.approx(1.0)


def test_h1_mhe__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.h1_mhe)


def test_h1_mhe__zero_observations_removed():
    _check_zero_pairs_dropped(he.h1_mhe)


def test_h1_mahe__known_value_small_example():
    # |1| and |-0.25| -> mean 0.625.
    assert he.h1_mahe(SMALL_SIM, SMALL_OBS) == pytest.approx(0.625)


def test_h1_mahe__matches_numpy_reference():
    assert he.h1_mahe(SIM, OBS) == pytest.approx(np.mean(np.abs((SIM - OBS) / OBS)))


def test_h1_mahe__nonnegative_and_zero_for_perfect_fit():
    assert he.h1_mahe(OBS, OBS) == pytest.approx(0.0)
    assert he.h1_mahe(SIM, OBS) >= 0.0


def test_h1_rmshe__known_value_small_example():
    # sqrt(mean([1, 0.0625])) = sqrt(0.53125).
    assert he.h1_rmshe(SMALL_SIM, SMALL_OBS) == pytest.approx(np.sqrt(0.53125))


def test_h1_rmshe__matches_numpy_reference_and_bounds_mhe():
    expected = np.sqrt(np.mean(((SIM - OBS) / OBS) ** 2))
    assert he.h1_rmshe(SIM, OBS) == pytest.approx(expected)
    assert he.h1_rmshe(SIM, OBS) >= abs(he.h1_mhe(SIM, OBS))


def test_h1_rmshe__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.h1_rmshe)


def test_h1_rmshe__rejects_bad_shapes():
    _check_bad_shapes(he.h1_rmshe)


# ---------------------------------------------------------------------------
# h7_mhe / h7_mahe / h7_rmshe   (ratio-based, normalised by min(S/O))
# ---------------------------------------------------------------------------


def test_h7_mhe__known_value_small_example():
    # ratios [2, 0.75]; min 0.75; (ratio - 1)/min = [1.3333, -0.3333]; mean 0.5.
    assert he.h7_mhe(SMALL_SIM, SMALL_OBS) == pytest.approx(0.5)


def test_h7_mhe__matches_numpy_reference():
    ratio = SIM / OBS
    assert he.h7_mhe(SIM, OBS) == pytest.approx(np.mean((ratio - 1) / ratio.min()))


def test_h7_mhe__constant_ratio_two_gives_half():
    # ratio is 2 everywhere, so (2 - 1) / 2 = 0.5.
    assert he.h7_mhe(2 * OBS, OBS) == pytest.approx(0.5)


def test_h7_mhe__zero_simulated_values_removed():
    _check_zero_pairs_dropped(he.h7_mhe)


def test_h7_mahe__known_value_small_example():
    # |1.3333| and |-0.3333| -> mean 0.8333.
    assert he.h7_mahe(SMALL_SIM, SMALL_OBS) == pytest.approx(5.0 / 6.0)


def test_h7_mahe__matches_numpy_reference():
    ratio = SIM / OBS
    assert he.h7_mahe(SIM, OBS) == pytest.approx(np.mean(np.abs((ratio - 1) / ratio.min())))


def test_h7_mahe__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.h7_mahe)


def test_h7_rmshe__known_value_small_example():
    expected = np.sqrt(np.mean(np.array([1.0 / 0.75, -0.25 / 0.75]) ** 2))
    assert he.h7_rmshe(SMALL_SIM, SMALL_OBS) == pytest.approx(expected)


def test_h7_rmshe__perfect_fit_is_zero():
    assert he.h7_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h7_rmshe__rejects_bad_shapes():
    _check_bad_shapes(he.h7_rmshe)


# ---------------------------------------------------------------------------
# h8_mhe / h8_mahe / h8_rmshe   (ratio-based, normalised by max(S/O))
# ---------------------------------------------------------------------------


def test_h8_mhe__known_value_small_example():
    # ratios [2, 0.75]; max 2; (ratio - 1)/2 = [0.5, -0.125]; mean 0.1875.
    assert he.h8_mhe(SMALL_SIM, SMALL_OBS) == pytest.approx(0.1875)


def test_h8_mhe__matches_numpy_reference():
    ratio = SIM / OBS
    assert he.h8_mhe(SIM, OBS) == pytest.approx(np.mean((ratio - 1) / ratio.max()))


def test_h8_mhe__constant_ratio_two_gives_half():
    assert he.h8_mhe(2 * OBS, OBS) == pytest.approx(0.5)


def test_h8_mhe__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.h8_mhe)


def test_h8_mahe__known_value_small_example():
    assert he.h8_mahe(SMALL_SIM, SMALL_OBS) == pytest.approx(0.3125)


def test_h8_mahe__matches_numpy_reference():
    ratio = SIM / OBS
    assert he.h8_mahe(SIM, OBS) == pytest.approx(np.mean(np.abs((ratio - 1) / ratio.max())))


def test_h8_mahe__zero_observations_removed():
    _check_zero_pairs_dropped(he.h8_mahe)


def test_h8_rmshe__known_value_small_example():
    # sqrt(mean([0.5**2, 0.125**2])) = sqrt(0.1328125).
    assert he.h8_rmshe(SMALL_SIM, SMALL_OBS) == pytest.approx(np.sqrt(0.1328125))


def test_h8_rmshe__perfect_fit_is_zero():
    assert he.h8_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h8_rmshe__rejects_bad_shapes():
    _check_bad_shapes(he.h8_rmshe)


# ---------------------------------------------------------------------------
# h10_mhe / h10_mahe / h10_rmshe   (log1p differences)
# ---------------------------------------------------------------------------


def test_h10_mhe__known_value_small_example():
    # mean([ln3 - ln2, ln4 - ln5]) = mean([0.405465, -0.223144]).
    assert he.h10_mhe(SMALL_SIM, SMALL_OBS) == pytest.approx(0.091160, abs=1e-6)


def test_h10_mhe__same_values_as_mle():
    # h10_mhe and mle use the same log1p difference in the implementation.
    assert he.h10_mhe(SIM, OBS) == pytest.approx(he.mle(SIM, OBS))


def test_h10_mhe__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.h10_mhe)


def test_h10_mahe__known_value_small_example():
    assert he.h10_mahe(SMALL_SIM, SMALL_OBS) == pytest.approx(0.314305, abs=1e-6)


def test_h10_mahe__matches_numpy_reference():
    diff = np.log1p(SIM) - np.log1p(OBS)
    assert he.h10_mahe(SIM, OBS) == pytest.approx(np.mean(np.abs(diff)))


def test_h10_mahe__negative_values_removed():
    _check_neg_pairs_dropped(he.h10_mahe)


def test_h10_rmshe__known_value_small_example():
    # sqrt(mean(0.405465**2, 0.223144**2)) = sqrt(0.1070976).
    assert he.h10_rmshe(SMALL_SIM, SMALL_OBS) == pytest.approx(0.327258, abs=1e-6)


def test_h10_rmshe__perfect_fit_is_zero():
    assert he.h10_rmshe(OBS, OBS) == pytest.approx(0.0)


def test_h10_rmshe__rejects_bad_shapes():
    _check_bad_shapes(he.h10_rmshe)


# ---------------------------------------------------------------------------
# male
# ---------------------------------------------------------------------------


def test_male__known_value_small_example():
    # mean(|ln3 - ln2|, |ln4 - ln5|) = mean(0.405465, 0.223144).
    assert he.male(SMALL_SIM, SMALL_OBS) == pytest.approx(0.314305, abs=1e-6)


def test_male__matches_numpy_reference():
    expected = np.mean(np.abs(np.log1p(SIM) - np.log1p(OBS)))
    assert he.male(SIM, OBS) == pytest.approx(expected)


def test_male__symmetric_in_arguments():
    assert he.male(SIM, OBS) == pytest.approx(he.male(OBS, SIM))


def test_male__perfect_fit_is_zero():
    assert he.male(OBS, OBS) == pytest.approx(0.0)


def test_male__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.male)


def test_male__replace_nan_substitutes_value():
    _check_replace_nan(he.male)


def test_male__rejects_bad_shapes():
    _check_bad_shapes(he.male)


# ---------------------------------------------------------------------------
# mle
# ---------------------------------------------------------------------------


def test_mle__known_value_small_example():
    # mean(ln3 - ln2, ln4 - ln5) = mean(0.405465, -0.223144).
    assert he.mle(SMALL_SIM, SMALL_OBS) == pytest.approx(0.091160, abs=1e-6)


def test_mle__matches_docstring_example():
    assert he.mle(SIM, OBS) == pytest.approx(0.002961767058151136)


def test_mle__antisymmetric_in_arguments():
    assert he.mle(SIM, OBS) == pytest.approx(-he.mle(OBS, SIM))


def test_mle__zero_for_perfect_fit():
    assert he.mle(OBS, OBS) == pytest.approx(0.0)


def test_mle__negative_values_removed():
    _check_neg_pairs_dropped(he.mle)


def test_mle__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.mle)


def test_mle__rejects_bad_shapes():
    _check_bad_shapes(he.mle)


# ---------------------------------------------------------------------------
# mean_var
# ---------------------------------------------------------------------------


def test_mean_var__known_value_small_example():
    # d = log1p(obs) - log1p(sim) = [-0.405465, 0.223144]; population variance = 0.098788.
    assert he.mean_var(SMALL_SIM, SMALL_OBS) == pytest.approx(0.098788, abs=1e-6)


def test_mean_var__matches_numpy_reference():
    expected = np.var(np.log1p(OBS) - np.log1p(SIM))
    assert he.mean_var(SIM, OBS) == pytest.approx(expected)


def test_mean_var__symmetric_in_arguments():
    assert he.mean_var(SIM, OBS) == pytest.approx(he.mean_var(OBS, SIM))


def test_mean_var__zero_for_perfect_fit():
    assert he.mean_var(OBS, OBS) == pytest.approx(0.0)


def test_mean_var__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.mean_var)


def test_mean_var__rejects_bad_shapes():
    _check_bad_shapes(he.mean_var)


# ---------------------------------------------------------------------------
# mape
# ---------------------------------------------------------------------------


def test_mape__known_value_small_example():
    # 100/2 * (|2-1|/1 + |3-4|/4) = 50 * 1.25 = 62.5.
    assert he.mape(SMALL_SIM, SMALL_OBS) == pytest.approx(62.5)


def test_mape__matches_numpy_reference():
    expected = 100.0 * np.mean(np.abs(SIM - OBS) / np.abs(OBS))
    assert he.mape(SIM, OBS) == pytest.approx(expected)


def test_mape__zero_for_perfect_fit():
    assert he.mape(OBS, OBS) == pytest.approx(0.0)


def test_mape__zero_observations_removed():
    _check_zero_pairs_dropped(he.mape)


def test_mape__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.mape)


def test_mape__list_input_matches_array_input():
    _check_list_input(he.mape)


def test_mape__rejects_bad_shapes():
    _check_bad_shapes(he.mape)


# ---------------------------------------------------------------------------
# mapd
# ---------------------------------------------------------------------------


def test_mapd__known_value_small_example():
    # sum|diff| = 2, sum|obs| = 5 -> 0.4.
    assert he.mapd(SMALL_SIM, SMALL_OBS) == pytest.approx(0.4)


def test_mapd__matches_numpy_reference():
    expected = np.sum(np.abs(SIM - OBS)) / np.sum(np.abs(OBS))
    assert he.mapd(SIM, OBS) == pytest.approx(expected)


def test_mapd__scale_invariant():
    assert he.mapd(3.0 * SIM, 3.0 * OBS) == pytest.approx(he.mapd(SIM, OBS))


def test_mapd__zero_for_perfect_fit():
    assert he.mapd(OBS, OBS) == pytest.approx(0.0)


def test_mapd__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.mapd)


def test_mapd__negative_values_removed():
    _check_neg_pairs_dropped(he.mapd)


def test_mapd__rejects_bad_shapes():
    _check_bad_shapes(he.mapd)


# ---------------------------------------------------------------------------
# msle
# ---------------------------------------------------------------------------


def test_msle__known_value_small_example():
    # mean((ln3 - ln2)^2, (ln4 - ln5)^2) = mean(0.164402, 0.049793).
    assert he.msle(SMALL_SIM, SMALL_OBS) == pytest.approx(0.107098, abs=1e-6)


def test_msle__matches_numpy_reference():
    expected = np.mean((np.log1p(SIM) - np.log1p(OBS)) ** 2)
    assert he.msle(SIM, OBS) == pytest.approx(expected)


def test_msle__symmetric_and_nonnegative():
    assert he.msle(SIM, OBS) == pytest.approx(he.msle(OBS, SIM))
    assert he.msle(SIM, OBS) >= 0.0


def test_msle__zero_for_perfect_fit():
    assert he.msle(OBS, OBS) == pytest.approx(0.0)


def test_msle__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.msle)


def test_msle__replace_nan_substitutes_value():
    _check_replace_nan(he.msle)


# ---------------------------------------------------------------------------
# nse
# ---------------------------------------------------------------------------


def test_nse__known_value_small_example():
    # 1 - (1 + 1) / (2.25 + 2.25) = 5/9.
    assert he.nse(SMALL_SIM, SMALL_OBS) == pytest.approx(5.0 / 9.0)


def test_nse__matches_numpy_reference():
    expected = 1 - np.sum((SIM - OBS) ** 2) / np.sum((OBS - OBS.mean()) ** 2)
    assert he.nse(SIM, OBS) == pytest.approx(expected)


def test_nse__perfect_fit_is_one():
    assert he.nse(OBS, OBS) == pytest.approx(1.0)


def test_nse__predicting_observed_mean_is_zero():
    assert he.nse(np.full_like(OBS, OBS.mean()), OBS) == pytest.approx(0.0, abs=1e-12)


def test_nse__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.nse)


def test_nse__rejects_bad_shapes():
    _check_bad_shapes(he.nse)


# ---------------------------------------------------------------------------
# pearson_r
# ---------------------------------------------------------------------------


def test_pearson_r__known_value_perfect_positive():
    assert he.pearson_r(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])) == pytest.approx(1.0)


def test_pearson_r__known_value_perfect_negative():
    assert he.pearson_r(np.array([3.0, 2.0, 1.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(-1.0)


def test_pearson_r__matches_numpy_corrcoef():
    expected = np.corrcoef(SIM, OBS)[0, 1]
    assert he.pearson_r(SIM, OBS) == pytest.approx(expected)


def test_pearson_r__invariant_to_linear_rescaling_of_simulation():
    assert he.pearson_r(10.0 * SIM + 5.0, OBS) == pytest.approx(he.pearson_r(SIM, OBS))


def test_pearson_r__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.pearson_r)


def test_pearson_r__replace_nan_substitutes_value():
    _check_replace_nan(he.pearson_r)


def test_pearson_r__rejects_bad_shapes():
    _check_bad_shapes(he.pearson_r)


# ---------------------------------------------------------------------------
# rmse
# ---------------------------------------------------------------------------


def test_rmse__known_value_small_example():
    # diffs [1, -1] -> sqrt(mean(1, 1)) = 1.
    assert he.rmse(SMALL_SIM, SMALL_OBS) == pytest.approx(1.0)


def test_rmse__matches_numpy_reference():
    expected = np.sqrt(np.mean((SIM - OBS) ** 2))
    assert he.rmse(SIM, OBS) == pytest.approx(expected)


def test_rmse__zero_for_perfect_fit():
    assert he.rmse(OBS, OBS) == pytest.approx(0.0)


def test_rmse__symmetric_in_arguments():
    assert he.rmse(SIM, OBS) == pytest.approx(he.rmse(OBS, SIM))


def test_rmse__nan_pairs_dropped_with_warning():
    _check_nan_pairs_dropped(he.rmse)


def test_rmse__replace_nan_substitutes_value():
    _check_replace_nan(he.rmse)


@pytest.mark.xfail(
    strict=True,
    reason="treat_values checks replace_nan instead of replace_inf when handling Inf values",
)
def test_rmse__replace_inf_substitutes_value():
    # Replacing the Inf with 2.0 gives diffs [0, 0, 2] -> sqrt(4/3).
    # Dropping the row instead would give sqrt(2), so the two behaviours differ here.
    sim = np.array([1.0, np.inf, 3.0])
    obs = np.array([1.0, 2.0, 5.0])
    assert he.rmse(sim, obs, replace_inf=2.0) == pytest.approx(np.sqrt(4.0 / 3.0))


def test_rmse__negative_values_removed():
    _check_neg_pairs_dropped(he.rmse)


def test_rmse__rejects_bad_shapes():
    _check_bad_shapes(he.rmse)
