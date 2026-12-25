"""Unit tests for selected HydroErr metrics.

Every expected value comes from the formula in the function's docstring (cited in a comment
next to the value), a hand computation from that formula, or a mathematical identity. No expected
value is taken from running the implementation or from the docstring examples.
"""

import math

import numpy as np
import pytest

import HydroErr.HydroErr as he

# Hand-computed example used throughout. Per-element values are worked out in the comments.
SIM = np.array([2.0, 6.0])
OBS = np.array([4.0, 3.0])


def _random_pair(seed: int, n: int = 20) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    obs = rng.uniform(0.5, 10.0, n)
    sim = obs * rng.uniform(0.5, 2.0, n)
    return sim, obs


# ---------------------------------------------------------------------------------------------
# mle: MLE = (1/n) sum ln(S_i / O_i)
# ---------------------------------------------------------------------------------------------


def test_mle__doubling_gives_ln2() -> None:
    # Source: MLE formula. S = 2 O gives ln(2) for every element, so the mean is ln(2).
    obs = np.array([1.0, 3.0, 7.0])
    assert he.mle(2 * obs, obs) == pytest.approx(math.log(2))


def test_mle__matches_mean_log_ratio_formula() -> None:
    # Source: MLE formula, (1/n) sum ln(S_i / O_i), evaluated directly in numpy.
    sim, obs = _random_pair(1)
    expected = np.mean(np.log(sim / obs))
    assert he.mle(sim, obs) == pytest.approx(expected)


def test_mle__identical_arrays_give_zero() -> None:
    # Source: MLE formula, ln(1) = 0 for every element.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.mle(obs, obs) == pytest.approx(0.0)


def test_mle__antisymmetric_when_arguments_swapped() -> None:
    # Source: identity ln(S/O) = -ln(O/S), so swapping the arguments flips the sign.
    sim, obs = _random_pair(2)
    assert he.mle(sim, obs) == pytest.approx(-he.mle(obs, sim))


def test_mle__replace_nan_uses_replacement_value() -> None:
    # Source: MLE formula. Sim NaN at index 1 is replaced by 3.0, so the ratio there is 3/3 = 1
    # (ln = 0). The other ratios are 2/1 and 6/3 = 2 (ln = ln 2). Mean = 2 ln(2) / 3.
    sim = np.array([2.0, np.nan, 6.0])
    obs = np.array([1.0, 3.0, 3.0])
    with pytest.warns(UserWarning):
        value = he.mle(sim, obs, replace_nan=3.0)
    assert value == pytest.approx(2 * math.log(2) / 3)


def test_mle__remove_neg_drops_pairs_with_negative_values() -> None:
    # Source: MLE formula on the remaining pairs. The pair with sim = -1 is removed, leaving
    # ratios 2/1 and 6/3 = 2, so the mean is ln(2).
    sim = np.array([2.0, -1.0, 6.0])
    obs = np.array([1.0, 3.0, 3.0])
    assert he.mle(sim, obs, remove_neg=True) == pytest.approx(math.log(2))


# ---------------------------------------------------------------------------------------------
# male: MALE = (1/n) sum |ln(S_i / O_i)|
# ---------------------------------------------------------------------------------------------


def test_male__doubling_gives_ln2() -> None:
    # Source: MALE formula. |ln(2)| = ln(2) for every element.
    obs = np.array([1.0, 3.0, 7.0])
    assert he.male(2 * obs, obs) == pytest.approx(math.log(2))


def test_male__halving_gives_ln2() -> None:
    # Source: MALE formula. |ln(1/2)| = ln(2), so the absolute value makes halving equal doubling.
    obs = np.array([1.0, 3.0, 7.0])
    assert he.male(obs / 2, obs) == pytest.approx(math.log(2))


def test_male__matches_mean_abs_log_ratio_formula() -> None:
    # Source: MALE formula, (1/n) sum |ln(S_i / O_i)|, evaluated directly in numpy.
    sim, obs = _random_pair(3)
    expected = np.mean(np.abs(np.log(sim / obs)))
    assert he.male(sim, obs) == pytest.approx(expected)


def test_male__identical_arrays_give_zero() -> None:
    # Source: MALE formula, |ln(1)| = 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.male(obs, obs) == pytest.approx(0.0)


def test_male__replace_nan_uses_replacement_value() -> None:
    # Source: MALE formula. Sim NaN at index 1 becomes 3.0, ratio 1 (abs ln = 0). Other ratios
    # are 2 and 2. Mean = 2 ln(2) / 3.
    sim = np.array([2.0, np.nan, 6.0])
    obs = np.array([1.0, 3.0, 3.0])
    with pytest.warns(UserWarning):
        value = he.male(sim, obs, replace_nan=3.0)
    assert value == pytest.approx(2 * math.log(2) / 3)


# ---------------------------------------------------------------------------------------------
# msle: MSLE = (1/n) sum (ln(S_i / O_i))^2
# ---------------------------------------------------------------------------------------------


def test_msle__doubling_gives_ln2_squared() -> None:
    # Source: MSLE formula. (ln 2)^2 for every element.
    obs = np.array([1.0, 3.0, 7.0])
    assert he.msle(2 * obs, obs) == pytest.approx(math.log(2) ** 2)


def test_msle__halving_equals_doubling() -> None:
    # Source: MSLE formula. (ln(1/2))^2 = (ln 2)^2, so halving and doubling give the same value.
    obs = np.array([1.0, 3.0, 7.0])
    assert he.msle(obs / 2, obs) == pytest.approx(he.msle(2 * obs, obs))


def test_msle__matches_mean_squared_log_ratio_formula() -> None:
    # Source: MSLE formula, (1/n) sum (ln(S_i / O_i))^2, evaluated directly in numpy.
    sim, obs = _random_pair(4)
    expected = np.mean(np.log(sim / obs) ** 2)
    assert he.msle(sim, obs) == pytest.approx(expected)


def test_msle__identical_arrays_give_zero() -> None:
    # Source: MSLE formula, (ln 1)^2 = 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.msle(obs, obs) == pytest.approx(0.0)


def test_msle__replace_nan_uses_replacement_value() -> None:
    # Source: MSLE formula. Ratios are 2, 1 (after replacing sim NaN with 3.0), and 2.
    # Squared logs: (ln 2)^2, 0, (ln 2)^2. Mean = 2 (ln 2)^2 / 3.
    sim = np.array([2.0, np.nan, 6.0])
    obs = np.array([1.0, 3.0, 3.0])
    with pytest.warns(UserWarning):
        value = he.msle(sim, obs, replace_nan=3.0)
    assert value == pytest.approx(2 * math.log(2) ** 2 / 3)


# ---------------------------------------------------------------------------------------------
# rmse: RMSE = (1/n sum (S_i - O_i)^2)^(1/2)
# ---------------------------------------------------------------------------------------------


def test_rmse__hand_example_gives_sqrt_6_5() -> None:
    # Source: RMSE formula. Differences are -2 and 3. Mean of squares = (4 + 9) / 2 = 6.5.
    assert he.rmse(SIM, OBS) == pytest.approx(math.sqrt(6.5))


def test_rmse__identical_arrays_give_zero() -> None:
    # Source: RMSE formula, all differences are 0.
    obs = np.array([1.0, 4.0, 2.5])
    assert he.rmse(obs, obs) == pytest.approx(0.0)


def test_rmse__constant_offset_gives_offset() -> None:
    # Source: RMSE formula. Every difference is c, so RMSE = sqrt(c^2) = |c|.
    obs = np.array([1.0, 4.0, 2.5, 8.0])
    assert he.rmse(obs + 1.5, obs) == pytest.approx(1.5)


def test_rmse__symmetric_in_arguments() -> None:
    # Source: RMSE formula. Squared differences do not depend on the sign of the difference.
    sim, obs = _random_pair(5)
    assert he.rmse(sim, obs) == pytest.approx(he.rmse(obs, sim))


def test_rmse__matches_formula_random() -> None:
    # Source: RMSE formula, evaluated directly in numpy.
    sim, obs = _random_pair(6)
    expected = np.sqrt(np.mean((sim - obs) ** 2))
    assert he.rmse(sim, obs) == pytest.approx(expected)


def test_rmse__remove_nan_pairs_matches_clean_arrays() -> None:
    # Source: RMSE formula on the pairs that remain. Dropping the NaN pair at index 1 leaves
    # SIM and OBS, so the answer is sqrt(6.5).
    sim = np.array([2.0, np.nan, 6.0])
    obs = np.array([4.0, 5.0, 3.0])
    with pytest.warns(UserWarning):
        value = he.rmse(sim, obs)
    assert value == pytest.approx(math.sqrt(6.5))


# ---------------------------------------------------------------------------------------------
# pearson_r: r = sum (O_i - Obar)(S_i - Sbar) / (sqrt(sum (O_i - Obar)^2) sqrt(sum (S_i - Sbar)^2))
# ---------------------------------------------------------------------------------------------


def test_pearson_r__perfect_positive_linear_gives_one() -> None:
    # Source: Pearson formula. For S = aO + b with a > 0 the correlation is exactly 1.
    obs = np.array([1.0, 2.0, 4.0, 7.0])
    assert he.pearson_r(2 * obs + 1, obs) == pytest.approx(1.0)


def test_pearson_r__perfect_negative_linear_gives_minus_one() -> None:
    # Source: Pearson formula. For S = aO + b with a < 0 the correlation is exactly -1.
    obs = np.array([1.0, 2.0, 4.0, 7.0])
    assert he.pearson_r(-obs, obs) == pytest.approx(-1.0)


def test_pearson_r__hand_example_gives_one_half() -> None:
    # Source: Pearson formula. obs = [1, 2, 3] has deviations [-1, 0, 1]. sim = [1, 3, 2] has
    # mean 2 and deviations [-1, 1, 0]. Numerator = 1 + 0 + 0 = 1. Denominator = sqrt(2) sqrt(2)
    # = 2. r = 1/2.
    obs = np.array([1.0, 2.0, 3.0])
    sim = np.array([1.0, 3.0, 2.0])
    assert he.pearson_r(sim, obs) == pytest.approx(0.5)


def test_pearson_r__invariant_to_positive_affine_rescaling_of_sim() -> None:
    # Source: Pearson formula. Shifting and positively scaling S leaves r unchanged.
    sim, obs = _random_pair(7)
    assert he.pearson_r(3.0 * sim + 10.0, obs) == pytest.approx(he.pearson_r(sim, obs))


def test_pearson_r__matches_formula_random() -> None:
    # Source: Pearson formula, evaluated directly in numpy.
    sim, obs = _random_pair(8)
    so, ss = obs - obs.mean(), sim - sim.mean()
    expected = np.sum(so * ss) / (np.sqrt(np.sum(so**2)) * np.sqrt(np.sum(ss**2)))
    assert he.pearson_r(sim, obs) == pytest.approx(expected)


# ---------------------------------------------------------------------------------------------
# acc: ACC = (1/n) sum (S_i - Sbar)(O_i - Obar) / (sigma_o sigma_s)
# The docstring does not say whether sigma is the population or sample standard deviation.
# The tests below use the population standard deviation (ddof = 0), which is the reading under
# which the 1/n factor gives the usual correlation.
# ---------------------------------------------------------------------------------------------


def test_acc__perfect_positive_linear_gives_one() -> None:
    # Source: ACC docstring, "1 indicates perfect correlation". Holds for S = 2O + 1.
    obs = np.array([1.0, 2.0, 4.0, 7.0])
    assert he.acc(2 * obs + 1, obs) == pytest.approx(1.0)


def test_acc__perfect_negative_linear_gives_minus_one() -> None:
    # Source: ACC docstring, "-1 indicates perfect negative correlation". Holds for S = -O.
    obs = np.array([1.0, 2.0, 4.0, 7.0])
    assert he.acc(-obs, obs) == pytest.approx(-1.0)


def test_acc__hand_example_gives_one_half() -> None:
    # Source: ACC formula with population sigma. obs = [1, 2, 3] has anomalies [-1, 0, 1].
    # sim = [1, 3, 2] has anomalies [-1, 1, 0]. Sum of products = 1. Each population sigma is
    # sqrt(2/3), so sigma_o sigma_s = 2/3. ACC = (1/3) * 1 / (2/3) = 1/2.
    obs = np.array([1.0, 2.0, 3.0])
    sim = np.array([1.0, 3.0, 2.0])
    assert he.acc(sim, obs) == pytest.approx(0.5)


def test_acc__equals_pearson_r_with_population_std() -> None:
    # Source: ACC formula with population sigma reduces to the Pearson correlation of the
    # anomalies, which is the Pearson formula in pearson_r's docstring.
    sim, obs = _random_pair(9)
    expected = np.corrcoef(sim, obs)[0, 1]
    assert he.acc(sim, obs) == pytest.approx(expected)


def test_acc__within_minus_one_and_one() -> None:
    # Source: ACC docstring range, -1 <= ACC <= 1.
    sim, obs = _random_pair(10)
    value = he.acc(sim, obs)
    assert -1.0 <= value <= 1.0


# ---------------------------------------------------------------------------------------------
# mape: MAPE = (100% / n) sum |(S_i - O_i) / O_i|
# ---------------------------------------------------------------------------------------------


def test_mape__hand_example_gives_75_percent() -> None:
    # Source: MAPE formula. Relative errors |(2-4)/4| = 0.5 and |(6-3)/3| = 1. Mean = 0.75, times
    # 100% = 75.
    assert he.mape(SIM, OBS) == pytest.approx(75.0)


def test_mape__identical_arrays_give_zero() -> None:
    # Source: MAPE formula, all errors are 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.mape(obs, obs) == pytest.approx(0.0)


def test_mape__ten_percent_overestimate_gives_ten_percent() -> None:
    # Source: MAPE formula. S = 1.1 O gives |0.1 O / O| = 0.1 for each element, times 100% = 10.
    obs = np.array([1.0, 3.0, 7.0])
    assert he.mape(1.1 * obs, obs) == pytest.approx(10.0)


def test_mape__remove_zero_drops_zero_observations() -> None:
    # Source: MAPE formula on the remaining pairs. The zero observation would divide by zero, so
    # it is removed together with its simulated partner, leaving the hand example (75).
    sim = np.array([2.0, 6.0, 5.0])
    obs = np.array([4.0, 3.0, 0.0])
    assert he.mape(sim, obs, remove_zero=True) == pytest.approx(75.0)


def test_mape__matches_formula_random() -> None:
    # Source: MAPE formula, evaluated directly in numpy.
    sim, obs = _random_pair(11)
    expected = 100.0 * np.mean(np.abs((sim - obs) / obs))
    assert he.mape(sim, obs) == pytest.approx(expected)


# ---------------------------------------------------------------------------------------------
# mapd: MAPD = 100% * sum |S_i - O_i| / sum |O_i|
# ---------------------------------------------------------------------------------------------


def test_mapd__hand_example_gives_percent() -> None:
    # Source: MAPD formula. sum |S - O| = 2 + 3 = 5. sum |O| = 4 + 3 = 7. MAPD = 100% * 5/7.
    assert he.mapd(SIM, OBS) == pytest.approx(100.0 * 5.0 / 7.0)


def test_mapd__identical_arrays_give_zero() -> None:
    # Source: MAPD formula, numerator is 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.mapd(obs, obs) == pytest.approx(0.0)


def test_mapd__ten_percent_bias_gives_ten_percent() -> None:
    # Source: MAPD formula. S = 1.1 O gives sum |0.1 O| / sum O = 0.1, times 100% = 10.
    obs = np.array([1.0, 3.0, 7.0])
    assert he.mapd(1.1 * obs, obs) == pytest.approx(10.0)


def test_mapd__remove_zero_drops_zero_observations() -> None:
    # Source: MAPD formula on the remaining pairs, which are the hand example. Result 100% * 5/7.
    sim = np.array([2.0, 6.0, 5.0])
    obs = np.array([4.0, 3.0, 0.0])
    assert he.mapd(sim, obs, remove_zero=True) == pytest.approx(100.0 * 5.0 / 7.0)


def test_mapd__matches_formula_random() -> None:
    # Source: MAPD formula, evaluated directly in numpy.
    sim, obs = _random_pair(12)
    expected = 100.0 * np.sum(np.abs(sim - obs)) / np.sum(np.abs(obs))
    assert he.mapd(sim, obs) == pytest.approx(expected)


# ---------------------------------------------------------------------------------------------
# nse: NSE = 1 - sum (S_i - O_i)^2 / sum (O_i - Obar)^2
# ---------------------------------------------------------------------------------------------


def test_nse__identical_arrays_give_one() -> None:
    # Source: NSE formula, numerator is 0 so NSE = 1 - 0 = 1.
    obs = np.array([1.0, 2.0, 3.0])
    assert he.nse(obs, obs) == pytest.approx(1.0)


def test_nse__hand_example_gives_one_half() -> None:
    # Source: NSE formula. obs = [1, 2, 3], sim = [1, 2, 4]. Numerator = 0 + 0 + 1 = 1. Denominator
    # = 1 + 0 + 1 = 2. NSE = 1 - 1/2 = 0.5.
    obs = np.array([1.0, 2.0, 3.0])
    sim = np.array([1.0, 2.0, 4.0])
    assert he.nse(sim, obs) == pytest.approx(0.5)


def test_nse__predicting_observed_mean_gives_zero() -> None:
    # Source: NSE docstring, NSE compares against the mean benchmark. Constant prediction at the
    # observed mean (2) gives numerator 1 + 0 + 1 = 2 = denominator, so NSE = 0.
    obs = np.array([1.0, 2.0, 3.0])
    sim = np.full(3, 2.0)
    assert he.nse(sim, obs) == pytest.approx(0.0)


def test_nse__constant_offset_hand_example_gives_minus_half() -> None:
    # Source: NSE formula. sim = obs + 1 gives numerator 1 + 1 + 1 = 3. Denominator = 2.
    # NSE = 1 - 3/2 = -0.5.
    obs = np.array([1.0, 2.0, 3.0])
    assert he.nse(obs + 1.0, obs) == pytest.approx(-0.5)


def test_nse__matches_formula_random() -> None:
    # Source: NSE formula, evaluated directly in numpy.
    sim, obs = _random_pair(13)
    expected = 1.0 - np.sum((sim - obs) ** 2) / np.sum((obs - obs.mean()) ** 2)
    assert he.nse(sim, obs) == pytest.approx(expected)


# ---------------------------------------------------------------------------------------------
# h1_mhe / h1_mahe: H_1 = (S_i - O_i) / O_i. Mean H and mean |H|.
# ---------------------------------------------------------------------------------------------


def test_h1_mhe__hand_example_gives_quarter() -> None:
    # Source: H1 formula. H = (2-4)/4 = -0.5 and (6-3)/3 = 1. Mean = 0.25.
    assert he.h1_mhe(SIM, OBS) == pytest.approx(0.25)


def test_h1_mhe__identical_arrays_give_zero() -> None:
    # Source: H1 formula, all H_i = 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.h1_mhe(obs, obs) == pytest.approx(0.0)


def test_h1_mhe__remove_zero_drops_zero_observations() -> None:
    # Source: H1 formula on the remaining pairs. The zero observation would divide by zero, so
    # it is removed, leaving the hand example (0.25).
    sim = np.array([2.0, 6.0, 1.0])
    obs = np.array([4.0, 3.0, 0.0])
    assert he.h1_mhe(sim, obs, remove_zero=True) == pytest.approx(0.25)


def test_h1_mhe__matches_formula_random() -> None:
    # Source: H1 formula, evaluated directly in numpy.
    sim, obs = _random_pair(14)
    assert he.h1_mhe(sim, obs) == pytest.approx(np.mean((sim - obs) / obs))


def test_h1_mahe__hand_example_gives_three_quarters() -> None:
    # Source: H1 absolute error formula. |H| = 0.5 and 1. Mean = 0.75.
    assert he.h1_mahe(SIM, OBS) == pytest.approx(0.75)


def test_h1_mahe__identical_arrays_give_zero() -> None:
    # Source: H1 absolute error formula, all |H_i| = 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.h1_mahe(obs, obs) == pytest.approx(0.0)


def test_h1_mahe__at_least_absolute_value_of_mean() -> None:
    # Source: triangle inequality on the H1 absolute error formula, mean |H| >= |mean H|.
    sim, obs = _random_pair(15)
    assert he.h1_mahe(sim, obs) >= abs(he.h1_mhe(sim, obs)) - 1e-12


def test_h1_mahe__matches_formula_random() -> None:
    # Source: H1 absolute error formula, evaluated directly in numpy.
    sim, obs = _random_pair(16)
    assert he.h1_mahe(sim, obs) == pytest.approx(np.mean(np.abs((sim - obs) / obs)))


# ---------------------------------------------------------------------------------------------
# h7: H_7 = (S_i - O_i) / min(O_i, S_i), per element.
# ---------------------------------------------------------------------------------------------


def test_h7_mhe__hand_example_gives_zero() -> None:
    # Source: H7 formula, per element min(O, S). H = (2-4)/min(4,2) = -1 and (6-3)/min(3,6) = 1.
    # Mean = 0.
    assert he.h7_mhe(SIM, OBS) == pytest.approx(0.0)


def test_h7_mhe__double_simulation_gives_one() -> None:
    # Source: H7 formula. S = 2O gives min(O, 2O) = O, so H = (2O - O)/O = 1 for every element.
    obs = np.array([1.0, 3.0, 7.0])
    assert he.h7_mhe(2 * obs, obs) == pytest.approx(1.0)


def test_h7_mhe__identical_arrays_give_zero() -> None:
    # Source: H7 formula, numerator is 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.h7_mhe(obs, obs) == pytest.approx(0.0)


def test_h7_mhe__matches_formula_random() -> None:
    # Source: H7 formula, per element (S - O)/min(O, S), averaged.
    sim, obs = _random_pair(17)
    expected = np.mean((sim - obs) / np.minimum(obs, sim))
    assert he.h7_mhe(sim, obs) == pytest.approx(expected)


def test_h7_mahe__hand_example_gives_one() -> None:
    # Source: H7 absolute error formula. |H| = 1 and 1. Mean = 1.
    assert he.h7_mahe(SIM, OBS) == pytest.approx(1.0)


def test_h7_mahe__halved_simulation_gives_one() -> None:
    # Source: H7 formula. S = O/2 gives min = S = O/2, so H = (O/2 - O)/(O/2) = -1 for every
    # element, and |H| = 1.
    obs = np.array([1.0, 3.0, 7.0])
    assert he.h7_mahe(obs / 2, obs) == pytest.approx(1.0)


def test_h7_mahe__identical_arrays_give_zero() -> None:
    # Source: H7 absolute error formula, all H_i = 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.h7_mahe(obs, obs) == pytest.approx(0.0)


def test_h7_mahe__matches_formula_random() -> None:
    # Source: H7 absolute error formula, per element |(S - O)/min(O, S)|, averaged.
    sim, obs = _random_pair(18)
    expected = np.mean(np.abs((sim - obs) / np.minimum(obs, sim)))
    assert he.h7_mahe(sim, obs) == pytest.approx(expected)


def test_h7_rmshe__hand_example_gives_one() -> None:
    # Source: H7 root mean square formula. H = -1 and 1. sqrt((1 + 1)/2) = 1.
    assert he.h7_rmshe(SIM, OBS) == pytest.approx(1.0)


def test_h7_rmshe__identical_arrays_give_zero() -> None:
    # Source: H7 root mean square formula, all H_i = 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.h7_rmshe(obs, obs) == pytest.approx(0.0)


def test_h7_rmshe__matches_formula_random() -> None:
    # Source: H7 root mean square formula, sqrt(mean H^2) with H = (S - O)/min(O, S).
    sim, obs = _random_pair(19)
    h = (sim - obs) / np.minimum(obs, sim)
    assert he.h7_rmshe(sim, obs) == pytest.approx(np.sqrt(np.mean(h**2)))


def test_h7_rmshe__at_least_mean_absolute_error() -> None:
    # Source: root mean square formula. sqrt(mean H^2) >= mean |H| (Jensen / power mean).
    sim, obs = _random_pair(20)
    assert he.h7_rmshe(sim, obs) >= he.h7_mahe(sim, obs) - 1e-12


# ---------------------------------------------------------------------------------------------
# h8: H_8 = (S_i - O_i) / max(O_i, S_i), per element.
# ---------------------------------------------------------------------------------------------


def test_h8_mhe__hand_example_gives_zero() -> None:
    # Source: H8 formula, per element max(O, S). H = (2-4)/max(4,2) = -0.5 and (6-3)/max(3,6) =
    # 0.5. Mean = 0.
    assert he.h8_mhe(SIM, OBS) == pytest.approx(0.0)


def test_h8_mhe__double_simulation_gives_half() -> None:
    # Source: H8 formula. S = 2O gives max = 2O, so H = (2O - O)/(2O) = 1/2 for every element.
    obs = np.array([1.0, 3.0, 7.0])
    assert he.h8_mhe(2 * obs, obs) == pytest.approx(0.5)


def test_h8_mhe__identical_arrays_give_zero() -> None:
    # Source: H8 formula, numerator is 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.h8_mhe(obs, obs) == pytest.approx(0.0)


def test_h8_mhe__matches_formula_random() -> None:
    # Source: H8 formula, per element (S - O)/max(O, S), averaged.
    sim, obs = _random_pair(21)
    expected = np.mean((sim - obs) / np.maximum(obs, sim))
    assert he.h8_mhe(sim, obs) == pytest.approx(expected)


def test_h8_mahe__hand_example_gives_half() -> None:
    # Source: H8 absolute error formula. |H| = 0.5 and 0.5. Mean = 0.5.
    assert he.h8_mahe(SIM, OBS) == pytest.approx(0.5)


def test_h8_mahe__identical_arrays_give_zero() -> None:
    # Source: H8 absolute error formula, all H_i = 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.h8_mahe(obs, obs) == pytest.approx(0.0)


def test_h8_mahe__matches_formula_random() -> None:
    # Source: H8 absolute error formula, per element |(S - O)/max(O, S)|, averaged.
    sim, obs = _random_pair(22)
    expected = np.mean(np.abs((sim - obs) / np.maximum(obs, sim)))
    assert he.h8_mahe(sim, obs) == pytest.approx(expected)


def test_h8_rmshe__hand_example_gives_half() -> None:
    # Source: H8 root mean square formula. H = -0.5 and 0.5. sqrt((0.25 + 0.25)/2) = 0.5.
    assert he.h8_rmshe(SIM, OBS) == pytest.approx(0.5)


def test_h8_rmshe__identical_arrays_give_zero() -> None:
    # Source: H8 root mean square formula, all H_i = 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.h8_rmshe(obs, obs) == pytest.approx(0.0)


def test_h8_rmshe__matches_formula_random() -> None:
    # Source: H8 root mean square formula, sqrt(mean H^2) with H = (S - O)/max(O, S).
    sim, obs = _random_pair(23)
    h = (sim - obs) / np.maximum(obs, sim)
    assert he.h8_rmshe(sim, obs) == pytest.approx(np.sqrt(np.mean(h**2)))


# ---------------------------------------------------------------------------------------------
# h10: H_10 = ln(S_i / O_i).
# ---------------------------------------------------------------------------------------------


def test_h10_mhe__doubling_gives_ln2() -> None:
    # Source: H10 formula. ln(2O / O) = ln 2 for every element.
    obs = np.array([1.0, 3.0, 7.0])
    assert he.h10_mhe(2 * obs, obs) == pytest.approx(math.log(2))


def test_h10_mhe__hand_example_gives_zero() -> None:
    # Source: H10 formula. ln(2/4) = -ln 2 and ln(6/3) = ln 2. Mean = 0.
    assert he.h10_mhe(SIM, OBS) == pytest.approx(0.0)


def test_h10_mhe__identical_arrays_give_zero() -> None:
    # Source: H10 formula, ln(1) = 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.h10_mhe(obs, obs) == pytest.approx(0.0)


def test_h10_mhe__matches_formula_random() -> None:
    # Source: H10 formula, (1/n) sum ln(S_i / O_i), evaluated directly in numpy.
    sim, obs = _random_pair(24)
    assert he.h10_mhe(sim, obs) == pytest.approx(np.mean(np.log(sim / obs)))


def test_h10_mahe__halving_gives_ln2() -> None:
    # Source: H10 absolute error formula. |ln(1/2)| = ln 2 for every element.
    obs = np.array([1.0, 3.0, 7.0])
    assert he.h10_mahe(obs / 2, obs) == pytest.approx(math.log(2))


def test_h10_mahe__identical_arrays_give_zero() -> None:
    # Source: H10 absolute error formula, ln(1) = 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.h10_mahe(obs, obs) == pytest.approx(0.0)


def test_h10_mahe__matches_formula_random() -> None:
    # Source: H10 absolute error formula, (1/n) sum |ln(S_i / O_i)|.
    sim, obs = _random_pair(25)
    assert he.h10_mahe(sim, obs) == pytest.approx(np.mean(np.abs(np.log(sim / obs))))


def test_h10_rmshe__doubling_gives_ln2() -> None:
    # Source: H10 root mean square formula. sqrt(mean (ln 2)^2) = ln 2.
    obs = np.array([1.0, 3.0, 7.0])
    assert he.h10_rmshe(2 * obs, obs) == pytest.approx(math.log(2))


def test_h10_rmshe__identical_arrays_give_zero() -> None:
    # Source: H10 root mean square formula, ln(1) = 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.h10_rmshe(obs, obs) == pytest.approx(0.0)


def test_h10_rmshe__matches_formula_random() -> None:
    # Source: H10 root mean square formula, sqrt(mean (ln(S_i/O_i))^2).
    sim, obs = _random_pair(26)
    assert he.h10_rmshe(sim, obs) == pytest.approx(np.sqrt(np.mean(np.log(sim / obs) ** 2)))


# ---------------------------------------------------------------------------------------------
# mean_var: MV = var(ln O_1, ..., ln O_n) - var(ln S_1, ..., ln S_n)
# The docstring does not say whether var is the population or sample variance. The tests below
# use the population variance (ddof = 0). The identity tests do not depend on that choice.
# ---------------------------------------------------------------------------------------------


def test_mean_var__identical_arrays_give_zero() -> None:
    # Source: mean variance formula, var(ln O) - var(ln O) = 0.
    obs = np.array([1.5, 2.0, 9.0])
    assert he.mean_var(obs, obs) == pytest.approx(0.0)


def test_mean_var__scaled_simulation_gives_zero() -> None:
    # Source: mean variance formula. S = 2O gives ln S = ln O + ln 2, a shift that leaves the
    # variance unchanged, so MV = var(ln O) - var(ln O) = 0.
    obs = np.array([1.0, 3.0, 7.0, 0.5])
    assert he.mean_var(2 * obs, obs) == pytest.approx(0.0)


def test_mean_var__constant_simulation_gives_variance_of_log_obs() -> None:
    # Source: mean variance formula. obs = [1, e, e^2] has ln O = [0, 1, 2], population variance
    # = mean of squared deviations from 1 = (1 + 0 + 1)/3 = 2/3. S = [1, 1, 1] has zero variance.
    obs = np.array([1.0, math.e, math.e**2])
    sim = np.ones(3)
    assert he.mean_var(sim, obs) == pytest.approx(2.0 / 3.0)


def test_mean_var__matches_formula_random() -> None:
    # Source: mean variance formula, var(ln O) - var(ln S), evaluated directly in numpy.
    sim, obs = _random_pair(27)
    expected = np.var(np.log(obs)) - np.var(np.log(sim))
    assert he.mean_var(sim, obs) == pytest.approx(expected)
