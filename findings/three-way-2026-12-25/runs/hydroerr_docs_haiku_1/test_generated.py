"""Unit tests for the metric functions of HydroErr.HydroErr.

Written from /tmp/ws/w220/SPEC.md only. Expected values come from the
documented formulas, from identities that follow from those formulas, or from
hand-worked arithmetic on small inputs (the working is given in comments).
The spec's UNTRUSTED example outputs are not used as expected values.

Where the spec does not fix a convention (the degrees of freedom of "var" and
of "sigma" in mean_var and acc), the test accepts both readings and says so.
"""
import numpy as np
import pytest

import HydroErr.HydroErr as he

E = np.e
NAN = np.nan
INF = np.inf


def approx(x):
    return pytest.approx(x, rel=1e-9, abs=1e-12)


# ---------------------------------------------------------------------------
# mle: MLE = (1/n) * sum ln(S_i / O_i)
# ---------------------------------------------------------------------------

def test_mle__exact_mean_of_log_ratios():
    # ln(e/1) = 1 and ln(e^2/1) = 2, so MLE = (1 + 2) / 2
    sim = np.array([E, E ** 2])
    obs = np.array([1.0, 1.0])
    assert he.mle(sim, obs) == approx(1.5)


def test_mle__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.mle(x, x) == approx(0.0)


def test_mle__constant_ratio_gives_log_of_ratio():
    # ln(3 * O_i / O_i) = ln 3 for every i
    obs = np.array([2.0, 5.0, 0.5, 11.0])
    assert he.mle(3.0 * obs, obs) == approx(np.log(3.0))


def test_mle__swapping_arguments_negates_result():
    # ln(S/O) = -ln(O/S) term by term
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.mle(sim, obs) == approx(-he.mle(obs, sim))


def test_mle__nan_pair_dropped_by_default():
    sim = np.array([E, NAN, E ** 2])
    obs = np.array([1.0, 1.0, 1.0])
    assert he.mle(sim, obs) == approx(1.5)


def test_mle__replace_nan_uses_given_value():
    # NaN in sim replaced by 1.0 -> ln(1/1) = 0 -> mean(1, 0, 2) = 1
    sim = np.array([E, NAN, E ** 2])
    obs = np.array([1.0, 1.0, 1.0])
    assert he.mle(sim, obs, replace_nan=1.0) == approx(1.0)


def test_mle__inf_pair_dropped_by_default():
    sim = np.array([E, INF, E ** 2])
    obs = np.array([1.0, 1.0, 1.0])
    assert he.mle(sim, obs) == approx(1.5)


def test_mle__replace_inf_uses_given_value():
    # inf in sim replaced by e^3 -> ln(e^3 / 1) = 3 -> mean(1, 3, 2) = 2
    sim = np.array([E, INF, E ** 2])
    obs = np.array([1.0, 1.0, 1.0])
    assert he.mle(sim, obs, replace_inf=E ** 3) == approx(2.0)


def test_mle__remove_zero_drops_pair():
    # zero in sim would give ln(0) = -inf; the whole pair is removed
    sim = np.array([E, 0.0, E ** 2])
    obs = np.array([1.0, 1.0, 1.0])
    assert he.mle(sim, obs, remove_zero=True) == approx(1.5)


def test_mle__remove_neg_drops_pair_with_negative_observed():
    # negative observed value at index 1 removes that index from both arrays
    sim = np.array([E, E, E ** 2])
    obs = np.array([1.0, -1.0, 1.0])
    assert he.mle(sim, obs, remove_neg=True) == approx(1.5)


def test_mle__accepts_python_sequences():
    assert he.mle([E, E ** 2], [1.0, 1.0]) == approx(1.5)


def test_mle__returns_numpy_floating():
    assert isinstance(he.mle(np.array([E]), np.array([1.0])), np.floating)


# ---------------------------------------------------------------------------
# male: MALE = (1/n) * sum |ln(S_i / O_i)|
# ---------------------------------------------------------------------------

def test_male__exact_mean_absolute_log_ratio():
    # |ln e| = 1 and |ln e^-2| = 2, so MALE = (1 + 2) / 2
    sim = np.array([E, np.exp(-2.0)])
    obs = np.array([1.0, 1.0])
    assert he.male(sim, obs) == approx(1.5)


def test_male__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.male(x, x) == approx(0.0)


def test_male__constant_ratio_below_one_gives_abs_log():
    # |ln(0.25)| = ln 4
    obs = np.array([2.0, 5.0, 11.0])
    assert he.male(0.25 * obs, obs) == approx(np.log(4.0))


def test_male__symmetric_in_arguments():
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.male(sim, obs) == approx(he.male(obs, sim))


def test_male__at_least_absolute_value_of_mle():
    # |mean(x)| <= mean(|x|) for x_i = ln(S_i / O_i)
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.male(sim, obs) >= abs(he.mle(sim, obs)) - 1e-12


def test_male__replace_nan_uses_given_value():
    # |ln(1)| = 0 for the replaced pair -> (1 + 0 + 2) / 3 = 1
    sim = np.array([E, NAN, np.exp(-2.0)])
    obs = np.array([1.0, 1.0, 1.0])
    assert he.male(sim, obs, replace_nan=1.0) == approx(1.0)


def test_male__remove_zero_drops_pair():
    sim = np.array([E, 0.0, np.exp(-2.0)])
    obs = np.array([1.0, 1.0, 1.0])
    assert he.male(sim, obs, remove_zero=True) == approx(1.5)


# ---------------------------------------------------------------------------
# msle: MSLE = (1/n) * sum (ln(S_i / O_i))^2
# ---------------------------------------------------------------------------

def test_msle__exact_mean_squared_log_ratio():
    # (ln e)^2 = 1 and (ln e^2)^2 = 4, so MSLE = (1 + 4) / 2
    sim = np.array([E, E ** 2])
    obs = np.array([1.0, 1.0])
    assert he.msle(sim, obs) == approx(2.5)


def test_msle__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.msle(x, x) == approx(0.0)


def test_msle__constant_ratio_gives_squared_log():
    obs = np.array([2.0, 5.0, 11.0])
    assert he.msle(5.0 * obs, obs) == approx(np.log(5.0) ** 2)


def test_msle__symmetric_in_arguments():
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.msle(sim, obs) == approx(he.msle(obs, sim))


def test_msle__at_least_square_of_mle():
    # Jensen: mean(x^2) >= (mean x)^2
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.msle(sim, obs) >= he.mle(sim, obs) ** 2 - 1e-12


def test_msle__nan_pair_dropped_by_default():
    sim = np.array([E, NAN, E ** 2])
    obs = np.array([1.0, 1.0, 1.0])
    assert he.msle(sim, obs) == approx(2.5)


def test_msle__remove_neg_drops_pair_with_negative_observed():
    sim = np.array([E, E, E ** 2])
    obs = np.array([1.0, -1.0, 1.0])
    assert he.msle(sim, obs, remove_neg=True) == approx(2.5)


# ---------------------------------------------------------------------------
# acc: ACC = (1/n) * sum (S_i - Sbar)(O_i - Obar) / (sigma_o * sigma_s)
# The spec does not say whether sigma uses ddof 0 or ddof 1.
# ---------------------------------------------------------------------------

def test_acc__invariant_to_shift_of_simulated():
    # adding a constant to S changes no anomaly
    sim = np.array([5.0, 7.0, 9.0, 2.0, 4.5, 6.7])
    obs = np.array([4.7, 6.0, 10.0, 2.5, 4.0, 7.0])
    assert he.acc(sim + 7.0, obs) == approx(he.acc(sim, obs))


def test_acc__invariant_to_positive_scaling_of_simulated():
    # a > 0 scales anomalies and sigma_s by the same factor
    sim = np.array([5.0, 7.0, 9.0, 2.0, 4.5, 6.7])
    obs = np.array([4.7, 6.0, 10.0, 2.5, 4.0, 7.0])
    assert he.acc(3.0 * sim + 1.0, obs) == approx(he.acc(sim, obs))


def test_acc__perfect_positive_linear_relation_gives_one():
    obs = np.array([4.7, 6.0, 10.0, 2.5, 4.0, 7.0])
    assert he.acc(2.0 * obs + 5.0, obs) == approx(1.0)


def test_acc__perfect_negative_relation_gives_minus_one():
    obs = np.array([4.7, 6.0, 10.0, 2.5, 4.0, 7.0])
    assert he.acc(-obs, obs) == approx(-1.0)


def test_acc__bounded_between_minus_one_and_one():
    sim = np.array([5.0, 7.0, 9.0, 2.0, 4.5, 6.7])
    obs = np.array([4.7, 6.0, 10.0, 2.5, 4.0, 7.0])
    value = he.acc(sim, obs)
    assert -1.0 - 1e-12 <= value <= 1.0 + 1e-12


def test_acc__symmetric_in_arguments():
    sim = np.array([5.0, 7.0, 9.0, 2.0, 4.5, 6.7])
    obs = np.array([4.7, 6.0, 10.0, 2.5, 4.0, 7.0])
    assert he.acc(sim, obs) == approx(he.acc(obs, sim))


def test_acc__equals_pearson_r_up_to_sigma_convention():
    # With population sigma, ACC equals Pearson r. With sample sigma it equals
    # r * (n - 1) / n. The spec does not fix which one, so accept either.
    sim = np.array([5.0, 7.0, 9.0, 2.0, 4.5, 6.7])
    obs = np.array([4.7, 6.0, 10.0, 2.5, 4.0, 7.0])
    n = sim.size
    r = he.pearson_r(sim, obs)
    value = he.acc(sim, obs)
    assert any(value == approx(c) for c in (r, r * (n - 1) / n))


def test_acc__nan_pair_dropped_by_default():
    sim = np.array([5.0, NAN, 9.0, 2.0, 4.5, 6.7])
    obs = np.array([4.7, 6.0, 10.0, 2.5, 4.0, 7.0])
    keep = np.array([0, 2, 3, 4, 5])
    assert he.acc(sim, obs) == approx(he.acc(sim[keep], obs[keep]))


# ---------------------------------------------------------------------------
# mapd: MAPD = 100% * sum |S_i - O_i| / sum |O_i|
# ---------------------------------------------------------------------------

def test_mapd__exact_percentage():
    # sum|S-O| = 1 + 2 = 3, sum|O| = 2 + 4 = 6, so 100 * 3 / 6 = 50
    sim = np.array([1.0, 2.0])
    obs = np.array([2.0, 4.0])
    assert he.mapd(sim, obs) == approx(50.0)


def test_mapd__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.mapd(x, x) == approx(0.0)


def test_mapd__doubled_simulation_gives_one_hundred_percent():
    # sum|O| / sum|O| = 1, so MAPD = 100
    obs = np.array([1.0, 2.0, 7.5])
    assert he.mapd(2.0 * obs, obs) == approx(100.0)


def test_mapd__scale_invariant():
    sim = np.array([5.0, 7.0, 9.0])
    obs = np.array([4.7, 6.0, 10.0])
    assert he.mapd(2.0 * sim, 2.0 * obs) == approx(he.mapd(sim, obs))


def test_mapd__remove_zero_drops_pair():
    # zero observed at index 1 removes that pair; remaining |S-O| = 1 + 0,
    # remaining sum|O| = 1 + 5 = 6, so 100 * 1 / 6
    sim = np.array([2.0, 3.0, 5.0])
    obs = np.array([1.0, 0.0, 5.0])
    assert he.mapd(sim, obs, remove_zero=True) == approx(100.0 / 6.0)


def test_mapd__nan_pair_dropped_by_default():
    sim = np.array([1.0, NAN, 2.0, 5.0])
    obs = np.array([2.0, 4.0, 4.0, 1.0])
    keep = np.array([0, 2, 3])
    assert he.mapd(sim, obs) == approx(he.mapd(sim[keep], obs[keep]))


# ---------------------------------------------------------------------------
# h7_mhe: H7 = (S_i - O_i) / min(O_i, S_i); result is the mean of H7
# ---------------------------------------------------------------------------

def test_h7_mhe__exact_mean_of_h7():
    # sim=[3,1], obs=[1,4]: H1 = 2 / min(1,3) = 2; H2 = -3 / min(4,1) = -3; mean = -0.5
    sim = np.array([3.0, 1.0])
    obs = np.array([1.0, 4.0])
    assert he.h7_mhe(sim, obs) == approx(-0.5)


def test_h7_mhe__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.h7_mhe(x, x) == approx(0.0)


def test_h7_mhe__doubled_simulation_gives_one():
    # H7 = O / min(O, 2O) = O / O = 1 for positive O
    obs = np.array([1.0, 2.0, 7.5])
    assert he.h7_mhe(2.0 * obs, obs) == approx(1.0)


def test_h7_mhe__scale_invariant():
    sim = np.array([3.0, 1.0, 7.0])
    obs = np.array([1.0, 4.0, 2.0])
    assert he.h7_mhe(5.0 * sim, 5.0 * obs) == approx(he.h7_mhe(sim, obs))


def test_h7_mhe__negative_observed_dropped_with_remove_neg():
    sim = np.array([3.0, 1.0, 7.0])
    obs = np.array([1.0, 4.0, -2.0])
    assert he.h7_mhe(sim, obs, remove_neg=True) == approx(he.h7_mhe(sim[:2], obs[:2]))


def test_h7_mhe__nan_pair_dropped_by_default():
    sim = np.array([3.0, NAN, 1.0])
    obs = np.array([1.0, 2.0, 4.0])
    keep = np.array([0, 2])
    assert he.h7_mhe(sim, obs) == approx(he.h7_mhe(sim[keep], obs[keep]))


# ---------------------------------------------------------------------------
# h7_mahe: mean of |H7|
# ---------------------------------------------------------------------------

def test_h7_mahe__exact_mean_absolute_h7():
    # |H1| = 2, |H2| = 3, mean = 2.5
    sim = np.array([3.0, 1.0])
    obs = np.array([1.0, 4.0])
    assert he.h7_mahe(sim, obs) == approx(2.5)


def test_h7_mahe__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.h7_mahe(x, x) == approx(0.0)


def test_h7_mahe__doubled_simulation_gives_one():
    obs = np.array([1.0, 2.0, 7.5])
    assert he.h7_mahe(2.0 * obs, obs) == approx(1.0)


def test_h7_mahe__at_least_abs_of_h7_mhe():
    sim = np.array([3.0, 1.0, 7.0])
    obs = np.array([1.0, 4.0, 2.0])
    assert he.h7_mahe(sim, obs) >= abs(he.h7_mhe(sim, obs)) - 1e-12


def test_h7_mahe__scale_invariant():
    sim = np.array([3.0, 1.0, 7.0])
    obs = np.array([1.0, 4.0, 2.0])
    assert he.h7_mahe(5.0 * sim, 5.0 * obs) == approx(he.h7_mahe(sim, obs))


# ---------------------------------------------------------------------------
# h7_rmshe: sqrt(mean(H7^2))
# ---------------------------------------------------------------------------

def test_h7_rmshe__exact_root_mean_square_h7():
    # H = [2, -3]; mean of squares = (4 + 9) / 2 = 6.5
    sim = np.array([3.0, 1.0])
    obs = np.array([1.0, 4.0])
    assert he.h7_rmshe(sim, obs) == approx(np.sqrt(6.5))


def test_h7_rmshe__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.h7_rmshe(x, x) == approx(0.0)


def test_h7_rmshe__doubled_simulation_gives_one():
    obs = np.array([1.0, 2.0, 7.5])
    assert he.h7_rmshe(2.0 * obs, obs) == approx(1.0)


def test_h7_rmshe__at_least_h7_mahe():
    # RMS >= mean of absolute values
    sim = np.array([3.0, 1.0, 7.0])
    obs = np.array([1.0, 4.0, 2.0])
    assert he.h7_rmshe(sim, obs) >= he.h7_mahe(sim, obs) - 1e-12


def test_h7_rmshe__nan_pair_dropped_by_default():
    sim = np.array([3.0, NAN, 1.0])
    obs = np.array([1.0, 2.0, 4.0])
    keep = np.array([0, 2])
    assert he.h7_rmshe(sim, obs) == approx(he.h7_rmshe(sim[keep], obs[keep]))


# ---------------------------------------------------------------------------
# h8_mhe: H8 = (S_i - O_i) / max(O_i, S_i); result is the mean of H8
# ---------------------------------------------------------------------------

def test_h8_mhe__exact_mean_of_h8():
    # sim=[3,1], obs=[1,4]: H1 = 2/3; H2 = -3/4; mean = (2/3 - 3/4) / 2 = -1/24
    sim = np.array([3.0, 1.0])
    obs = np.array([1.0, 4.0])
    assert he.h8_mhe(sim, obs) == approx(-1.0 / 24.0)


def test_h8_mhe__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.h8_mhe(x, x) == approx(0.0)


def test_h8_mhe__doubled_simulation_gives_one_half():
    # H8 = O / (2O) = 1/2 for positive O
    obs = np.array([1.0, 2.0, 7.5])
    assert he.h8_mhe(2.0 * obs, obs) == approx(0.5)


def test_h8_mhe__bounded_in_open_unit_interval_for_positive_data():
    # for positive data |H8| < 1 element-wise, so the mean is too
    sim = np.array([3.0, 1.0, 7.0])
    obs = np.array([1.0, 4.0, 2.0])
    assert -1.0 < he.h8_mhe(sim, obs) < 1.0


def test_h8_mhe__scale_invariant():
    sim = np.array([3.0, 1.0, 7.0])
    obs = np.array([1.0, 4.0, 2.0])
    assert he.h8_mhe(5.0 * sim, 5.0 * obs) == approx(he.h8_mhe(sim, obs))


def test_h8_mhe__nan_pair_dropped_by_default():
    sim = np.array([3.0, NAN, 1.0])
    obs = np.array([1.0, 2.0, 4.0])
    keep = np.array([0, 2])
    assert he.h8_mhe(sim, obs) == approx(he.h8_mhe(sim[keep], obs[keep]))


# ---------------------------------------------------------------------------
# h8_mahe: mean of |H8|
# ---------------------------------------------------------------------------

def test_h8_mahe__exact_mean_absolute_h8():
    # |H1| = 2/3, |H2| = 3/4; mean = (2/3 + 3/4) / 2 = 17/24
    sim = np.array([3.0, 1.0])
    obs = np.array([1.0, 4.0])
    assert he.h8_mahe(sim, obs) == approx(17.0 / 24.0)


def test_h8_mahe__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.h8_mahe(x, x) == approx(0.0)


def test_h8_mahe__doubled_simulation_gives_one_half():
    obs = np.array([1.0, 2.0, 7.5])
    assert he.h8_mahe(2.0 * obs, obs) == approx(0.5)


def test_h8_mahe__at_least_abs_of_h8_mhe():
    sim = np.array([3.0, 1.0, 7.0])
    obs = np.array([1.0, 4.0, 2.0])
    assert he.h8_mahe(sim, obs) >= abs(he.h8_mhe(sim, obs)) - 1e-12


def test_h8_mahe__remove_zero_drops_pair():
    sim = np.array([3.0, 0.0, 1.0])
    obs = np.array([1.0, 1.0, 4.0])
    keep = np.array([0, 2])
    assert he.h8_mahe(sim, obs, remove_zero=True) == approx(he.h8_mahe(sim[keep], obs[keep]))


# ---------------------------------------------------------------------------
# h8_rmshe: sqrt(mean(H8^2))
# ---------------------------------------------------------------------------

def test_h8_rmshe__exact_root_mean_square_h8():
    # H = [2/3, -3/4]; mean of squares = (4/9 + 9/16) / 2 = 145/288
    sim = np.array([3.0, 1.0])
    obs = np.array([1.0, 4.0])
    assert he.h8_rmshe(sim, obs) == approx(np.sqrt(145.0 / 288.0))


def test_h8_rmshe__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.h8_rmshe(x, x) == approx(0.0)


def test_h8_rmshe__doubled_simulation_gives_one_half():
    obs = np.array([1.0, 2.0, 7.5])
    assert he.h8_rmshe(2.0 * obs, obs) == approx(0.5)


def test_h8_rmshe__at_least_h8_mahe():
    sim = np.array([3.0, 1.0, 7.0])
    obs = np.array([1.0, 4.0, 2.0])
    assert he.h8_rmshe(sim, obs) >= he.h8_mahe(sim, obs) - 1e-12


def test_h8_rmshe__scale_invariant():
    sim = np.array([3.0, 1.0, 7.0])
    obs = np.array([1.0, 4.0, 2.0])
    assert he.h8_rmshe(5.0 * sim, 5.0 * obs) == approx(he.h8_rmshe(sim, obs))


# ---------------------------------------------------------------------------
# h10_mhe: H10 = ln(S_i / O_i); result is the mean of H10.
# The formula is the same as mle, so these tests also cross-check mle.
# ---------------------------------------------------------------------------

def test_h10_mhe__exact_mean_of_h10():
    sim = np.array([E, E ** 2])
    obs = np.array([1.0, 1.0])
    assert he.h10_mhe(sim, obs) == approx(1.5)


def test_h10_mhe__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.h10_mhe(x, x) == approx(0.0)


def test_h10_mhe__equals_mle_on_same_input():
    # the documented H10 is ln(S/O), the same term as MLE
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.h10_mhe(sim, obs) == approx(he.mle(sim, obs))


def test_h10_mhe__scale_invariant():
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.h10_mhe(3.0 * sim, 3.0 * obs) == approx(he.h10_mhe(sim, obs))


def test_h10_mhe__remove_zero_drops_pair():
    sim = np.array([E, 0.0, E ** 2])
    obs = np.array([1.0, 1.0, 1.0])
    assert he.h10_mhe(sim, obs, remove_zero=True) == approx(1.5)


# ---------------------------------------------------------------------------
# h10_mahe: mean of |H10|. Same formula as male.
# ---------------------------------------------------------------------------

def test_h10_mahe__exact_mean_absolute_h10():
    sim = np.array([E, np.exp(-2.0)])
    obs = np.array([1.0, 1.0])
    assert he.h10_mahe(sim, obs) == approx(1.5)


def test_h10_mahe__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.h10_mahe(x, x) == approx(0.0)


def test_h10_mahe__equals_male_on_same_input():
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.h10_mahe(sim, obs) == approx(he.male(sim, obs))


def test_h10_mahe__at_least_abs_of_h10_mhe():
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.h10_mahe(sim, obs) >= abs(he.h10_mhe(sim, obs)) - 1e-12


def test_h10_mahe__constant_ratio_below_one():
    obs = np.array([2.0, 5.0, 11.0])
    assert he.h10_mahe(0.25 * obs, obs) == approx(np.log(4.0))


# ---------------------------------------------------------------------------
# h10_rmshe: sqrt(mean(H10^2)). Same term as msle, so sqrt(msle).
# ---------------------------------------------------------------------------

def test_h10_rmshe__exact_root_mean_square_h10():
    # H10 = [1, 2]; mean of squares = 2.5
    sim = np.array([E, E ** 2])
    obs = np.array([1.0, 1.0])
    assert he.h10_rmshe(sim, obs) == approx(np.sqrt(2.5))


def test_h10_rmshe__equals_sqrt_of_msle():
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.h10_rmshe(sim, obs) == approx(np.sqrt(he.msle(sim, obs)))


def test_h10_rmshe__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.h10_rmshe(x, x) == approx(0.0)


def test_h10_rmshe__constant_ratio_gives_abs_log():
    obs = np.array([2.0, 5.0, 11.0])
    assert he.h10_rmshe(0.25 * obs, obs) == approx(np.log(4.0))


def test_h10_rmshe__scale_invariant():
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.h10_rmshe(3.0 * sim, 3.0 * obs) == approx(he.h10_rmshe(sim, obs))


# ---------------------------------------------------------------------------
# mean_var: MV = var(ln O_1..ln O_n) - var(ln S_1..ln S_n)
# The spec does not say whether var uses ddof 0 or ddof 1.
# ---------------------------------------------------------------------------

def test_mean_var__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.mean_var(x, x) == approx(0.0)


def test_mean_var__proportional_series_gives_zero():
    # ln(4 * O) = ln 4 + ln O, and a shift does not change the variance
    obs = np.array([1.0, 2.0, 7.5, 3.0])
    assert he.mean_var(4.0 * obs, obs) == approx(0.0)


def test_mean_var__constant_simulation_gives_variance_of_log_observed():
    # obs = [1, e, e^2] -> ln O = [0, 1, 2]; var = 2/3 (ddof 0) or 1 (ddof 1);
    # sim = ones -> var(ln S) = 0
    sim = np.array([1.0, 1.0, 1.0])
    obs = np.array([1.0, E, E ** 2])
    value = he.mean_var(sim, obs)
    assert any(value == approx(c) for c in (2.0 / 3.0, 1.0))


def test_mean_var__swapping_arguments_negates_result():
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.mean_var(sim, obs) == approx(-he.mean_var(obs, sim))


def test_mean_var__invariant_to_scaling_either_series():
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    base = he.mean_var(sim, obs)
    assert he.mean_var(5.0 * sim, obs) == approx(base)
    assert he.mean_var(sim, 5.0 * obs) == approx(base)


def test_mean_var__nan_pair_dropped_by_default():
    sim = np.array([4.0, NAN, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    keep = np.array([0, 2])
    assert he.mean_var(sim, obs) == approx(he.mean_var(sim[keep], obs[keep]))


# ---------------------------------------------------------------------------
# rmse: sqrt((1/n) * sum (S_i - O_i)^2)
# ---------------------------------------------------------------------------

def test_rmse__exact_value():
    # diffs = [0, -2]; sqrt((0 + 4) / 2) = sqrt 2
    sim = np.array([1.0, 2.0])
    obs = np.array([1.0, 4.0])
    assert he.rmse(sim, obs) == approx(np.sqrt(2.0))


def test_rmse__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.rmse(x, x) == approx(0.0)


def test_rmse__constant_offset_gives_offset():
    obs = np.array([1.0, 2.0, 7.5])
    assert he.rmse(obs + 3.0, obs) == approx(3.0)


def test_rmse__symmetric_in_arguments():
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.rmse(sim, obs) == approx(he.rmse(obs, sim))


def test_rmse__at_least_absolute_mean_error():
    # RMS of residuals >= |mean residual|
    sim = np.array([4.0, 1.5, 9.0])
    obs = np.array([3.0, 2.0, 10.0])
    assert he.rmse(sim, obs) >= abs(np.mean(sim - obs)) - 1e-12


def test_rmse__replace_nan_uses_given_value():
    # sim becomes [1, 0, 2]; diffs = [0, -3, 0]; sqrt(9 / 3) = sqrt 3
    sim = np.array([1.0, NAN, 2.0])
    obs = np.array([1.0, 3.0, 2.0])
    assert he.rmse(sim, obs, replace_nan=0.0) == approx(np.sqrt(3.0))


def test_rmse__replace_inf_uses_given_value():
    # sim becomes [1, 5, 2]; diffs = [0, 2, 0]; sqrt(4 / 3)
    sim = np.array([1.0, INF, 2.0])
    obs = np.array([1.0, 3.0, 2.0])
    assert he.rmse(sim, obs, replace_inf=5.0) == approx(np.sqrt(4.0 / 3.0))


def test_rmse__nan_pair_dropped_by_default():
    # without replacement the NaN pair is removed; remaining diffs are 0
    sim = np.array([1.0, NAN, 2.0])
    obs = np.array([1.0, 3.0, 2.0])
    assert he.rmse(sim, obs) == approx(0.0)


# ---------------------------------------------------------------------------
# nse: 1 - sum (S_i - O_i)^2 / sum (O_i - Obar)^2
# ---------------------------------------------------------------------------

def test_nse__identical_series_gives_one():
    x = np.array([1.0, 2.0, 7.5])
    assert he.nse(x, x) == approx(1.0)


def test_nse__mean_of_observed_as_simulation_gives_zero():
    # numerator equals denominator when S_i = Obar for all i
    obs = np.array([1.0, 2.0, 6.0])
    sim = np.full(3, obs.mean())
    assert he.nse(sim, obs) == approx(0.0)


def test_nse__exact_value():
    # obs = [1,2,3], Obar = 2, denominator = 1 + 0 + 1 = 2
    # sim = [1,2,4], numerator = 0 + 0 + 1 = 1; NSE = 1 - 1/2
    sim = np.array([1.0, 2.0, 4.0])
    obs = np.array([1.0, 2.0, 3.0])
    assert he.nse(sim, obs) == approx(0.5)


def test_nse__constant_offset_value():
    # sim = obs + 1: numerator = n * 1 = 3; denominator = 2; NSE = 1 - 3/2
    obs = np.array([1.0, 2.0, 3.0])
    assert he.nse(obs + 1.0, obs) == approx(-0.5)


def test_nse__at_most_one():
    sim = np.array([5.0, 7.0, 9.0, 2.0, 4.5, 6.7])
    obs = np.array([4.7, 6.0, 10.0, 2.5, 4.0, 7.0])
    assert he.nse(sim, obs) <= 1.0 + 1e-12


def test_nse__nan_pair_dropped_by_default():
    sim = np.array([1.0, NAN, 4.0, 2.0])
    obs = np.array([1.0, 2.0, 3.0, 2.0])
    keep = np.array([0, 2, 3])
    assert he.nse(sim, obs) == approx(he.nse(sim[keep], obs[keep]))


# ---------------------------------------------------------------------------
# mape: (100% / n) * sum |(S_i - O_i) / O_i|
# ---------------------------------------------------------------------------

def test_mape__exact_value():
    # |1/1| = 1 and |-1/4| = 0.25; mean = 0.625; times 100 = 62.5
    sim = np.array([2.0, 3.0])
    obs = np.array([1.0, 4.0])
    assert he.mape(sim, obs) == approx(62.5)


def test_mape__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.mape(x, x) == approx(0.0)


def test_mape__doubled_simulation_gives_one_hundred():
    obs = np.array([1.0, 2.0, 7.5])
    assert he.mape(2.0 * obs, obs) == approx(100.0)


def test_mape__scale_invariant():
    sim = np.array([2.0, 3.0, 5.0])
    obs = np.array([1.0, 4.0, 2.5])
    assert he.mape(7.0 * sim, 7.0 * obs) == approx(he.mape(sim, obs))


def test_mape__remove_zero_drops_pair():
    # zero observed at index 1 removes that pair; remaining terms 1/1 and 0/5;
    # mean over n = 2 is 0.5; times 100 = 50
    sim = np.array([2.0, 3.0, 5.0])
    obs = np.array([1.0, 0.0, 5.0])
    assert he.mape(sim, obs, remove_zero=True) == approx(50.0)


def test_mape__nan_pair_dropped_by_default():
    sim = np.array([2.0, NAN, 3.0])
    obs = np.array([1.0, 4.0, 4.0])
    keep = np.array([0, 2])
    assert he.mape(sim, obs) == approx(he.mape(sim[keep], obs[keep]))


# ---------------------------------------------------------------------------
# pearson_r: sum (O-Obar)(S-Sbar) / (sqrt(sum (O-Obar)^2) * sqrt(sum (S-Sbar)^2))
# ---------------------------------------------------------------------------

def test_pearson_r__identical_series_gives_one():
    x = np.array([1.0, 2.0, 7.5])
    assert he.pearson_r(x, x) == approx(1.0)


def test_pearson_r__negated_series_gives_minus_one():
    obs = np.array([1.0, 2.0, 7.5])
    assert he.pearson_r(-obs, obs) == approx(-1.0)


def test_pearson_r__exact_value():
    # sim = [1,2,4], obs = [1,2,3]: sum dS*dO = 3, sum dO^2 = 2, sum dS^2 = 14/3
    # r = 3 / sqrt(2 * 14/3)
    sim = np.array([1.0, 2.0, 4.0])
    obs = np.array([1.0, 2.0, 3.0])
    assert he.pearson_r(sim, obs) == approx(3.0 / np.sqrt(2.0 * 14.0 / 3.0))


def test_pearson_r__invariant_to_positive_affine_map():
    obs = np.array([1.0, 2.0, 7.5, 3.0])
    sim = np.array([2.0, 1.0, 5.0, 4.0])
    assert he.pearson_r(3.0 * sim + 7.0, obs) == approx(he.pearson_r(sim, obs))


def test_pearson_r__negative_affine_map_flips_sign():
    obs = np.array([1.0, 2.0, 7.5, 3.0])
    sim = np.array([2.0, 1.0, 5.0, 4.0])
    assert he.pearson_r(-2.0 * sim + 1.0, obs) == approx(-he.pearson_r(sim, obs))


def test_pearson_r__symmetric_in_arguments():
    sim = np.array([2.0, 1.0, 5.0, 4.0])
    obs = np.array([1.0, 2.0, 7.5, 3.0])
    assert he.pearson_r(sim, obs) == approx(he.pearson_r(obs, sim))


def test_pearson_r__within_unit_interval():
    sim = np.array([2.0, 1.0, 5.0, 4.0])
    obs = np.array([1.0, 2.0, 7.5, 3.0])
    assert -1.0 - 1e-12 <= he.pearson_r(sim, obs) <= 1.0 + 1e-12


def test_pearson_r__nan_pair_dropped_by_default():
    sim = np.array([1.0, NAN, 4.0, 2.0])
    obs = np.array([1.0, 2.0, 3.0, 5.0])
    keep = np.array([0, 2, 3])
    assert he.pearson_r(sim, obs) == approx(he.pearson_r(sim[keep], obs[keep]))


# ---------------------------------------------------------------------------
# h1_mhe: H1 = (S_i - O_i) / O_i; result is the mean of H1
# ---------------------------------------------------------------------------

def test_h1_mhe__exact_mean_of_h1():
    # sim=[3,1], obs=[1,4]: H1 = 2/1 = 2; H2 = -3/4; mean = (2 - 0.75) / 2 = 0.625
    sim = np.array([3.0, 1.0])
    obs = np.array([1.0, 4.0])
    assert he.h1_mhe(sim, obs) == approx(0.625)


def test_h1_mhe__identical_series_gives_zero():
    x = np.array([1.0, 2.0, 7.5])
    assert he.h1_mhe(x, x) == approx(0.0)


def test_h1_mhe__doubled_simulation_gives_one():
    # H1 = (2O - O) / O = 1
    obs = np.array([1.0, 2.0, 7.5])
    assert he.h1_mhe(2.0 * obs, obs) == approx(1.0)


def test_h1_mhe__scale_invariant():
    sim = np.array([3.0, 1.0, 7.0])
    obs = np.array([1.0, 4.0, 2.0])
    assert he.h1_mhe(5.0 * sim, 5.0 * obs) == approx(he.h1_mhe(sim, obs))


def test_h1_mhe__remove_zero_drops_pair():
    # zero observed at index 1 removes that pair; remaining H1 = 1/1 and 0/5 -> mean 0.5
    sim = np.array([2.0, 3.0, 5.0])
    obs = np.array([1.0, 0.0, 5.0])
    assert he.h1_mhe(sim, obs, remove_zero=True) == approx(0.5)


def test_h1_mhe__nan_pair_dropped_by_default():
    sim = np.array([3.0, NAN, 1.0])
    obs = np.array([1.0, 2.0, 4.0])
    keep = np.array([0, 2])
    assert he.h1_mhe(sim, obs) == approx(he.h1_mhe(sim[keep], obs[keep]))
