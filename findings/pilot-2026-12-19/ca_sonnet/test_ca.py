import math
import warnings

import numpy as np
import pytest

import HydroErr.HydroErr as he

SIM = np.array([5, 7, 9, 2, 4.5, 6.7])
OBS = np.array([4.7, 6, 10, 2.5, 4, 6.8])
S3 = [2.0, 4.0, 8.0]
O3 = [1.0, 4.0, 4.0]


def l1p(x):
    return math.log(1 + x)


def logdiffs(s, o):
    return [l1p(a) - l1p(b) for a, b in zip(s, o)]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


# ---------------------------------------------------------------- mle
def test_mle__docstring_example():
    assert he.mle(SIM, OBS) == pytest.approx(0.002961767058151136)


def test_mle__hand_computed():
    assert he.mle(S3, O3) == pytest.approx(mean(logdiffs(S3, O3)))


def test_mle__identical_is_zero():
    assert he.mle(OBS, OBS) == pytest.approx(0.0, abs=1e-15)


def test_mle__sign_follows_bias():
    assert he.mle([2.0, 3.0], [1.0, 2.0]) > 0
    assert he.mle([1.0, 2.0], [2.0, 3.0]) < 0


def test_mle__antisymmetric():
    assert he.mle(SIM, OBS) == pytest.approx(-he.mle(OBS, SIM))


def test_mle__nan_removed_by_default():
    with pytest.warns(UserWarning):
        r = he.mle([2.0, np.nan, 8.0], [1.0, 3.0, 4.0])
    assert r == pytest.approx(he.mle([2.0, 8.0], [1.0, 4.0]))


def test_mle__remove_neg_drops_row():
    with pytest.warns(UserWarning):
        r = he.mle([2.0, -3.0, 8.0], [1.0, 3.0, 4.0], remove_neg=True)
    assert r == pytest.approx(he.mle([2.0, 8.0], [1.0, 4.0]))


def test_mle__accepts_lists_and_arrays():
    assert he.mle(list(SIM), list(OBS)) == pytest.approx(he.mle(SIM, OBS))


# --------------------------------------------------------------- male
def test_male__hand_computed():
    assert he.male(S3, O3) == pytest.approx(mean(abs(d) for d in logdiffs(S3, O3)))


def test_male__identical_is_zero():
    assert he.male(OBS, OBS) == pytest.approx(0.0, abs=1e-15)


def test_male__nonnegative_and_symmetric():
    assert he.male(SIM, OBS) >= 0
    assert he.male(SIM, OBS) == pytest.approx(he.male(OBS, SIM))


def test_male__ge_abs_mle():
    assert he.male(SIM, OBS) >= abs(he.mle(SIM, OBS))


def test_male__opposite_errors_do_not_cancel():
    assert he.male([2.0, 1.0], [1.0, 2.0]) > 0
    assert he.mle([2.0, 1.0], [1.0, 2.0]) == pytest.approx(0.0, abs=1e-15)


def test_male__remove_zero_drops_row():
    with pytest.warns(UserWarning):
        r = he.male([2.0, 0.0, 8.0], [1.0, 3.0, 4.0], remove_zero=True)
    assert r == pytest.approx(he.male([2.0, 8.0], [1.0, 4.0]))


# --------------------------------------------------------------- msle
def test_msle__hand_computed():
    assert he.msle(S3, O3) == pytest.approx(mean(d * d for d in logdiffs(S3, O3)))


def test_msle__identical_is_zero():
    assert he.msle(OBS, OBS) == pytest.approx(0.0, abs=1e-15)


def test_msle__nonnegative_and_symmetric():
    assert he.msle(SIM, OBS) >= 0
    assert he.msle(SIM, OBS) == pytest.approx(he.msle(OBS, SIM))


def test_msle__is_square_of_h10_rmshe():
    assert he.msle(SIM, OBS) == pytest.approx(he.h10_rmshe(SIM, OBS) ** 2)


def test_msle__single_value():
    assert he.msle([3.0], [1.0]) == pytest.approx((l1p(3) - l1p(1)) ** 2)


# ---------------------------------------------------------------- acc
def test_acc__hand_computed():
    s, o = np.array(S3), np.array(O3)
    n = len(s)
    expected = (
        np.sum((s - s.mean()) * (o - o.mean())) / (n * np.std(s, ddof=1) * np.std(o, ddof=1))
    )
    assert he.acc(S3, O3) == pytest.approx(expected)


def test_acc__bounded():
    assert -1 <= he.acc(SIM, OBS) <= 1


def test_acc__anticorrelated_negative():
    assert he.acc([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]) < 0


def test_acc__correlated_positive():
    assert he.acc([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) > 0


def test_acc__invariant_to_shift_of_simulated():
    assert he.acc(SIM + 10, OBS) == pytest.approx(he.acc(SIM, OBS))


def test_acc__symmetric():
    assert he.acc(SIM, OBS) == pytest.approx(he.acc(OBS, SIM))


def test_acc__relationship_to_pearson():
    # acc = pearson * (n-1)/n with the implementation's ddof=1 std and 1/n normalisation
    n = len(SIM)
    assert he.acc(SIM, OBS) == pytest.approx(he.pearson_r(SIM, OBS) * (n - 1) / n)


# --------------------------------------------------------------- mapd
def test_mapd__hand_computed():
    assert he.mapd(S3, O3) == pytest.approx((1 + 0 + 4) / (1 + 4 + 4))


def test_mapd__docstring_data():
    expected = np.sum(np.abs(SIM - OBS)) / np.sum(OBS)
    assert he.mapd(SIM, OBS) == pytest.approx(expected)


def test_mapd__identical_is_zero():
    assert he.mapd(OBS, OBS) == 0.0


def test_mapd__is_fraction_not_percent():
    assert he.mapd([2.0], [1.0]) == pytest.approx(1.0)


def test_mapd__not_symmetric():
    assert he.mapd([2.0, 5.0], [1.0, 3.0]) != pytest.approx(he.mapd([1.0, 3.0], [2.0, 5.0]))


def test_mapd__scale_invariant():
    assert he.mapd(SIM * 7, OBS * 7) == pytest.approx(he.mapd(SIM, OBS))


# ------------------------------------------------------------ h7 family
def h7_vals(s, o):
    r = [a / b for a, b in zip(s, o)]
    m = min(r)
    return [(x - 1) / m for x in r]


def test_h7_mhe__docstring_example():
    obs = np.array([4.7, 6, 10, 2.5, 4, 7])
    assert he.h7_mhe(SIM, obs) == pytest.approx(0.0026331898007430263)


def test_h7_mhe__hand_computed():
    assert he.h7_mhe(S3, O3) == pytest.approx(mean(h7_vals(S3, O3)))


def test_h7_mhe__identical_is_zero():
    assert he.h7_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h7_mhe__overprediction_positive():
    assert he.h7_mhe([2.0, 4.0], [1.0, 2.0]) > 0


def test_h7_mhe__ge_negative_cancel():
    assert he.h7_mhe([2.0, 1.0], [1.0, 2.0]) == pytest.approx(
        mean(h7_vals([2.0, 1.0], [1.0, 2.0]))
    )


def test_h7_mahe__hand_computed():
    assert he.h7_mahe(S3, O3) == pytest.approx(mean(abs(v) for v in h7_vals(S3, O3)))


def test_h7_mahe__nonnegative():
    assert he.h7_mahe(SIM, OBS) >= 0


def test_h7_mahe__identical_is_zero():
    assert he.h7_mahe(OBS, OBS) == pytest.approx(0.0)


def test_h7_mahe__ge_abs_mhe():
    assert he.h7_mahe(SIM, OBS) >= abs(he.h7_mhe(SIM, OBS))


def test_h7_rmshe__hand_computed():
    assert he.h7_rmshe(S3, O3) == pytest.approx(math.sqrt(mean(v * v for v in h7_vals(S3, O3))))


def test_h7_rmshe__nonnegative_and_ge_mahe():
    assert he.h7_rmshe(SIM, OBS) >= he.h7_mahe(SIM, OBS) - 1e-12


def test_h7_rmshe__identical_is_zero():
    assert he.h7_rmshe(OBS, OBS) == pytest.approx(0.0)


# ------------------------------------------------------------ h8 family
def h8_vals(s, o):
    r = [a / b for a, b in zip(s, o)]
    m = max(r)
    return [(x - 1) / m for x in r]


def test_h8_mhe__hand_computed():
    assert he.h8_mhe(S3, O3) == pytest.approx(mean(h8_vals(S3, O3)))


def test_h8_mhe__identical_is_zero():
    assert he.h8_mhe(OBS, OBS) == pytest.approx(0.0)


def test_h8_mhe__values_bounded_by_one_for_overprediction():
    assert he.h8_mhe([2.0, 4.0, 9.0], [1.0, 1.0, 1.0]) < 1.0


def test_h8_mahe__hand_computed():
    assert he.h8_mahe(S3, O3) == pytest.approx(mean(abs(v) for v in h8_vals(S3, O3)))


def test_h8_mahe__nonnegative():
    assert he.h8_mahe(SIM, OBS) >= 0


def test_h8_mahe__identical_is_zero():
    assert he.h8_mahe(OBS, OBS) == pytest.approx(0.0)


def test_h8_rmshe__hand_computed():
    assert he.h8_rmshe(S3, O3) == pytest.approx(math.sqrt(mean(v * v for v in h8_vals(S3, O3))))


def test_h8_rmshe__ge_mahe():
    assert he.h8_rmshe(SIM, OBS) >= he.h8_mahe(SIM, OBS) - 1e-12


def test_h8_rmshe__identical_is_zero():
    assert he.h8_rmshe(OBS, OBS) == pytest.approx(0.0)


# ----------------------------------------------------------- h10 family
def test_h10_mhe__hand_computed():
    assert he.h10_mhe(S3, O3) == pytest.approx(mean(logdiffs(S3, O3)))


def test_h10_mhe__equals_mle():
    assert he.h10_mhe(SIM, OBS) == pytest.approx(he.mle(SIM, OBS))


def test_h10_mhe__identical_is_zero():
    assert he.h10_mhe(OBS, OBS) == pytest.approx(0.0, abs=1e-15)


def test_h10_mhe__sign():
    assert he.h10_mhe([3.0, 4.0], [1.0, 2.0]) > 0
    assert he.h10_mhe([1.0, 2.0], [3.0, 4.0]) < 0


def test_h10_mahe__hand_computed():
    assert he.h10_mahe(S3, O3) == pytest.approx(mean(abs(d) for d in logdiffs(S3, O3)))


def test_h10_mahe__equals_male():
    assert he.h10_mahe(SIM, OBS) == pytest.approx(he.male(SIM, OBS))


def test_h10_mahe__nonnegative():
    assert he.h10_mahe(SIM, OBS) >= 0


def test_h10_rmshe__hand_computed():
    assert he.h10_rmshe(S3, O3) == pytest.approx(math.sqrt(mean(d * d for d in logdiffs(S3, O3))))


def test_h10_rmshe__ge_mahe():
    assert he.h10_rmshe(SIM, OBS) >= he.h10_mahe(SIM, OBS) - 1e-12


def test_h10_rmshe__identical_is_zero():
    assert he.h10_rmshe(OBS, OBS) == pytest.approx(0.0, abs=1e-15)


# ------------------------------------------------------------ mean_var
def test_mean_var__docstring_example():
    obs = np.array([4.7, 6, 10, 2.5, 4, 7])
    assert np.round(he.mean_var(SIM, obs), 6) == 0.010641


def test_mean_var__hand_computed():
    d = logdiffs(O3, S3)  # ln(1+O) - ln(1+S)
    m = mean(d)
    assert he.mean_var(S3, O3) == pytest.approx(mean((x - m) ** 2 for x in d))


def test_mean_var__constant_ratio_in_log_space_is_zero():
    # constant log1p offset between arrays has zero variance
    s = np.array([1.0, 3.0, 7.0])
    o = np.expm1(np.log1p(s) + 0.5)
    assert he.mean_var(s, o) == pytest.approx(0.0, abs=1e-12)


def test_mean_var__identical_is_zero():
    assert he.mean_var(OBS, OBS) == pytest.approx(0.0, abs=1e-15)


def test_mean_var__nonnegative():
    assert he.mean_var(SIM, OBS) >= 0


def test_mean_var__symmetric():
    assert he.mean_var(SIM, OBS) == pytest.approx(he.mean_var(OBS, SIM))


def test_mean_var__single_value_is_zero():
    assert he.mean_var([3.0], [1.0]) == pytest.approx(0.0)


# ---------------------------------------------------------------- rmse
def test_rmse__basic():
    assert he.rmse([1.0, 2.0, 3.0], [1.0, 2.0, 5.0]) == pytest.approx(math.sqrt(4 / 3))


def test_rmse__hand_computed():
    expected = math.sqrt(mean((a - b) ** 2 for a, b in zip(SIM, OBS)))
    assert he.rmse(SIM, OBS) == pytest.approx(expected)


def test_rmse__identical_is_zero():
    assert he.rmse(OBS, OBS) == 0.0


def test_rmse__symmetric():
    assert he.rmse(SIM, OBS) == pytest.approx(he.rmse(OBS, SIM))


def test_rmse__constant_offset():
    assert he.rmse(OBS + 2.5, OBS) == pytest.approx(2.5)


def test_rmse__single_value():
    assert he.rmse([3.0], [1.0]) == pytest.approx(2.0)


def test_rmse__nan_removed_with_warning():
    with pytest.warns(UserWarning):
        r = he.rmse([1.0, np.nan, 3.0], [1.0, 2.0, 5.0])
    assert r == pytest.approx(math.sqrt(2.0))


def test_rmse__replace_nan():
    with pytest.warns(UserWarning):
        r = he.rmse([1.0, np.nan, 3.0], [1.0, 2.0, 3.0], replace_nan=2.0)
    assert r == pytest.approx(0.0)


def test_rmse__replace_inf_alone_replaces_values():
    # documented: replace_inf replaces Inf values with the given number
    s = [1.0, 2.0, np.inf, 4.0]
    o = [1.0, 2.0, 3.0, 5.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = he.rmse(s, o, replace_inf=3.0)
    assert r == pytest.approx(math.sqrt(1 / 4))


def test_rmse__inf_removed_by_default():
    s = [1.0, 2.0, np.inf, 4.0]
    o = [1.0, 2.0, 3.0, 5.0]
    with pytest.warns(UserWarning):
        r = he.rmse(s, o)
    assert r == pytest.approx(math.sqrt(1 / 3))


def test_rmse__remove_zero():
    with pytest.warns(UserWarning):
        r = he.rmse([0.0, 2.0], [1.0, 4.0], remove_zero=True)
    assert r == pytest.approx(2.0)


def test_rmse__remove_neg():
    with pytest.warns(UserWarning):
        r = he.rmse([-1.0, 2.0], [1.0, 4.0], remove_neg=True)
    assert r == pytest.approx(2.0)


def test_rmse__length_mismatch_raises():
    with pytest.raises(ValueError):
        he.rmse([1.0, 2.0], [1.0])


# ----------------------------------------------------------------- nse
def test_nse__perfect_is_one():
    assert he.nse(OBS, OBS) == pytest.approx(1.0)


def test_nse__mean_prediction_is_zero():
    assert he.nse([OBS.mean()] * len(OBS), OBS) == pytest.approx(0.0, abs=1e-12)


def test_nse__hand_computed():
    o = np.array([1.0, 2.0, 3.0, 4.0])
    s = np.array([1.5, 2.0, 2.5, 4.5])
    expected = 1 - (0.25 + 0 + 0.25 + 0.25) / (2.25 + 0.25 + 0.25 + 2.25)
    assert he.nse(s, o) == pytest.approx(expected)


def test_nse__worse_than_mean_is_negative():
    assert he.nse([10.0, 20.0, 30.0], [1.0, 2.0, 3.0]) < 0


def test_nse__le_one():
    assert he.nse(SIM, OBS) <= 1.0


def test_nse__docstring_data():
    assert he.nse(SIM, OBS) == pytest.approx(0.923333988598388)


def test_nse__not_symmetric():
    assert he.nse(SIM, OBS) != pytest.approx(he.nse(OBS, SIM))


def test_nse__constant_observed_is_not_finite():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = he.nse([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
    assert not np.isfinite(r)


# ---------------------------------------------------------------- mape
def test_mape__basic():
    # errors 100% and 50% -> mean 75%
    assert he.mape([2.0, 3.0], [1.0, 2.0]) == pytest.approx(75.0)


def test_mape__hand_computed():
    expected = 100 * mean(abs(a - b) / b for a, b in zip(SIM, OBS))
    assert he.mape(SIM, OBS) == pytest.approx(expected)


def test_mape__identical_is_zero():
    assert he.mape(OBS, OBS) == 0.0


def test_mape__nonnegative():
    assert he.mape(SIM, OBS) >= 0


def test_mape__is_percent():
    assert he.mape([2.0], [1.0]) == pytest.approx(100.0)


def test_mape__not_symmetric():
    assert he.mape([1.0], [2.0]) == pytest.approx(50.0)
    assert he.mape([2.0], [1.0]) == pytest.approx(100.0)


def test_mape__zero_observed_removed_with_remove_zero():
    with pytest.warns(UserWarning):
        r = he.mape([1.0, 3.0], [0.0, 2.0], remove_zero=True)
    assert r == pytest.approx(50.0)


def test_mape__zero_observed_gives_inf_otherwise():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = he.mape([1.0, 3.0], [0.0, 2.0])
    assert np.isinf(r)


def test_mape__scale_invariant():
    assert he.mape(SIM * 3, OBS * 3) == pytest.approx(he.mape(SIM, OBS))


# ------------------------------------------------------------ pearson_r
def test_pearson_r__perfect_positive():
    assert he.pearson_r([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == pytest.approx(1.0)


def test_pearson_r__perfect_negative():
    assert he.pearson_r([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)


def test_pearson_r__matches_numpy_corrcoef():
    assert he.pearson_r(SIM, OBS) == pytest.approx(np.corrcoef(SIM, OBS)[0, 1])


def test_pearson_r__symmetric():
    assert he.pearson_r(SIM, OBS) == pytest.approx(he.pearson_r(OBS, SIM))


def test_pearson_r__invariant_to_affine_transform():
    assert he.pearson_r(3 * SIM + 5, OBS) == pytest.approx(he.pearson_r(SIM, OBS))


def test_pearson_r__negative_scale_flips_sign():
    assert he.pearson_r(-SIM, OBS) == pytest.approx(-he.pearson_r(SIM, OBS))


def test_pearson_r__bounded():
    assert -1 <= he.pearson_r(SIM, OBS) <= 1


def test_pearson_r__uncorrelated_zero():
    assert he.pearson_r([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, -1.0, 0.0, -1.0, 1.0]) == pytest.approx(
        0.0, abs=1e-12
    )


def test_pearson_r__docstring_data():
    assert he.pearson_r(SIM, OBS) == pytest.approx(0.9615951377405804)


def test_pearson_r__nan_removed():
    with pytest.warns(UserWarning):
        r = he.pearson_r([1.0, np.nan, 3.0, 5.0], [2.0, 9.0, 5.0, 11.0])
    assert r == pytest.approx(np.corrcoef([1.0, 3.0, 5.0], [2.0, 5.0, 11.0])[0, 1])


# -------------------------------------------------------------- h1_mhe
def test_h1_mhe__basic():
    # relative errors +1.0 and -0.5 -> mean 0.25
    assert he.h1_mhe([2.0, 1.0], [1.0, 2.0]) == pytest.approx(0.25)


def test_h1_mhe__hand_computed():
    assert he.h1_mhe(SIM, OBS) == pytest.approx(mean((a - b) / b for a, b in zip(SIM, OBS)))


def test_h1_mhe__identical_is_zero():
    assert he.h1_mhe(OBS, OBS) == 0.0


def test_h1_mhe__overprediction_positive():
    assert he.h1_mhe([2.0, 4.0], [1.0, 2.0]) > 0


def test_h1_mhe__underprediction_negative():
    assert he.h1_mhe([0.5, 1.0], [1.0, 2.0]) == pytest.approx(-0.5)


def test_h1_mhe__errors_can_cancel():
    assert he.h1_mhe([1.5, 0.5], [1.0, 1.0]) == pytest.approx(0.0)


def test_h1_mhe__docstring_data():
    assert he.h1_mhe(SIM, OBS) == pytest.approx(0.006798428591294671)


def test_h1_mhe__zero_observed_removed_with_remove_zero():
    with pytest.warns(UserWarning):
        r = he.h1_mhe([5.0, 3.0], [0.0, 2.0], remove_zero=True)
    assert r == pytest.approx(0.5)
