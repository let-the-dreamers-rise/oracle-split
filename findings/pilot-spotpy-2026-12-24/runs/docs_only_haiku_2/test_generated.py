"""Unit tests for spotpy.objectivefunctions, written from /tmp/p3/w544/SPEC.md only.

Expected values come from:
  * the formulas printed in the spec docstrings (agreementindex, bias,
    correlationcoefficient, covariance, decomposed_mse, lognashsutcliffe,
    mae, mse, nashsutcliffe, pbias, rmse, rrmse, rsquared, volume_error);
  * the papers the spec cites for kge (Gupta et al. 2009), rsr (Moriasi et al.
    2007) and kge_non_parametric (Pool et al. 2018). The spec gives no formula
    for these three, so only identities and the standard KGE / RSR definitions
    are used for them, and the formulas are not checked against the paper text;
  * mathematical identities (e.g. rmse squared equals mse, rsquared equals the
    square of correlationcoefficient, rsr squared equals 1 - nashsutcliffe).

No value test is written where the spec does not say what the function returns:
  * log_p: the spec only says "Logarithmic probability distribution" with rtype float;
  * kge / kge_non_parametric with return_all=True: the spec lists optional outputs
    (cc, alpha, beta) but not their structure;
  * decomposed_mse: the spec does not say whether sigma is the population or the
    sample standard deviation, so the identity dMSE == MSE is not tested;
  * lognashsutcliffe: the denominator in the garbled docstring formula is ambiguous
    (log of the mean or mean of the logs), so only results that hold under either
    reading are tested;
  * behaviour for constant observed data (zero denominators) is not documented.
"""

import math
import numbers

import spotpy.objectivefunctions as of


# ---------------------------------------------------------------------------
# agreementindex
# ---------------------------------------------------------------------------

def test_agreementindex__identical_series_give_one():
    # numerator is zero, so d = 1 - 0 = 1 (denominator is positive here)
    e = [1.0, 2.0, 3.0]
    assert of.agreementindex(e, list(e)) == 1.0


def test_agreementindex__known_value_from_formula():
    # ebar = 2. numerator = 1 + 1 + 1 = 3.
    # denominator terms (|s-ebar| + |e-ebar|)^2 = (0+1)^2, (1+0)^2, (2+1)^2 = 1 + 1 + 9 = 11.
    # d = 1 - 3/11 = 8/11
    d = of.agreementindex([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    assert abs(d - 8.0 / 11.0) < 1e-12


def test_agreementindex__known_value_constant_simulation():
    # ebar = 2. numerator = 1 + 0 + 1 = 2.
    # denominator = (0+1)^2 + (0+0)^2 + (0+1)^2 = 2, so d = 1 - 2/2 = 0
    d = of.agreementindex([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
    assert abs(d) < 1e-12


def test_agreementindex__stays_within_zero_and_one():
    # Per term |e-s| <= |s-ebar| + |e-ebar| (triangle inequality), so numerator <= denominator
    e = [1.0, 5.0, 2.0, 8.0]
    s = [3.0, 1.0, 7.0, 2.0]
    d = of.agreementindex(e, s)
    assert 0.0 <= d <= 1.0


# ---------------------------------------------------------------------------
# bias
# ---------------------------------------------------------------------------

def test_bias__zero_for_mean_matching_series():
    # sum(e - s) = -1 + 0 + 1 = 0
    assert of.bias([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]) == 0.0


def test_bias__known_value_from_formula():
    # (1/N) * sum(e - s) = (2 + 1 + 0) / 3 = 1
    assert abs(of.bias([3.0, 3.0, 3.0], [1.0, 2.0, 3.0]) - 1.0) < 1e-12


def test_bias__shift_gives_negative_shift():
    # s = e + c gives e - s = -c for every point, so bias = -c
    e = [1.0, 2.0, 3.0]
    s = [x + 3.0 for x in e]
    assert abs(of.bias(e, s) - (-3.0)) < 1e-12


def test_bias__is_antisymmetric_in_arguments():
    # bias(e, s) = (1/N) sum(e - s) and bias(s, e) = (1/N) sum(s - e)
    e = [1.0, 4.0, 2.0]
    s = [3.0, 1.0, 5.0]
    assert abs(of.bias(e, s) + of.bias(s, e)) < 1e-12
    assert abs(of.bias(e, s) - (-2.0 / 3.0)) < 1e-12


# ---------------------------------------------------------------------------
# correlationcoefficient
# ---------------------------------------------------------------------------

def test_correlationcoefficient__perfect_positive_linear_relation():
    e = [1.0, 2.0, 3.0]
    s = [2.0 * x + 1.0 for x in e]
    assert abs(of.correlationcoefficient(e, s) - 1.0) < 1e-12


def test_correlationcoefficient__perfect_negative_linear_relation():
    e = [1.0, 2.0, 3.0]
    s = [-x for x in e]
    assert abs(of.correlationcoefficient(e, s) - (-1.0)) < 1e-12


def test_correlationcoefficient__known_value_from_formula():
    # ebar = sbar = 2. (e-ebar) = [-1, 0, 1], (s-sbar) = [-1, 1, 0].
    # numerator = 1 + 0 + 0 = 1. denominator = sqrt(2) * sqrt(2) = 2. r = 0.5
    assert abs(of.correlationcoefficient([1.0, 2.0, 3.0], [1.0, 3.0, 2.0]) - 0.5) < 1e-12


def test_correlationcoefficient__invariant_to_positive_scaling_of_simulation():
    e = [1.0, 2.0, 3.0]
    s = [1.0, 3.0, 2.0]
    r1 = of.correlationcoefficient(e, s)
    r2 = of.correlationcoefficient(e, [5.0 * x for x in s])
    assert abs(r1 - r2) < 1e-12


def test_correlationcoefficient__bounded_by_one_in_absolute_value():
    # Cauchy-Schwarz: |numerator| <= denominator
    e = [1.0, 5.0, 2.0, 8.0]
    s = [3.0, 1.0, 7.0, 2.0]
    r = of.correlationcoefficient(e, s)
    assert -1.0 - 1e-12 <= r <= 1.0 + 1e-12


# ---------------------------------------------------------------------------
# covariance
# ---------------------------------------------------------------------------

def test_covariance__known_value_from_formula():
    # (e-ebar) = [-1, 0, 1], (s-sbar) = [-1, 1, 0]; sum of products = 1; divided by N = 3
    assert abs(of.covariance([1.0, 2.0, 3.0], [1.0, 3.0, 2.0]) - 1.0 / 3.0) < 1e-12


def test_covariance__self_covariance_is_population_variance():
    # cov(e, e) = (1/N) sum (e - ebar)^2 = (1 + 0 + 1) / 3 = 2/3
    e = [1.0, 2.0, 3.0]
    assert abs(of.covariance(e, e) - 2.0 / 3.0) < 1e-12


def test_covariance__constant_simulation_gives_zero():
    assert abs(of.covariance([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])) < 1e-12


def test_covariance__scales_linearly_with_simulation():
    e = [1.0, 2.0, 3.0]
    s = [1.0, 3.0, 2.0]
    base = of.covariance(e, s)
    assert abs(of.covariance(e, [2.0 * x for x in s]) - 2.0 * base) < 1e-12


def test_covariance__is_symmetric():
    e = [1.0, 4.0, 2.0]
    s = [3.0, 1.0, 5.0]
    assert abs(of.covariance(e, s) - of.covariance(s, e)) < 1e-12


# ---------------------------------------------------------------------------
# decomposed_mse
# ---------------------------------------------------------------------------

def test_decomposed_mse__zero_for_identical_series():
    # bias = 0, SDSD = 0, LCS = 2 sigma^2 (1 - 1) = 0
    e = [1.0, 2.0, 3.0]
    assert abs(of.decomposed_mse(e, list(e))) < 1e-12


def test_decomposed_mse__constant_shift_gives_squared_shift():
    # s = e + 2: bias = -2 so bias^2 = 4; both sigmas are equal so SDSD = 0;
    # r = 1 so LCS = 0. The result does not depend on the sigma convention.
    e = [1.0, 2.0, 3.0]
    s = [x + 2.0 for x in e]
    assert abs(of.decomposed_mse(e, s) - 4.0) < 1e-12


def test_decomposed_mse__is_nonnegative():
    # bias^2 >= 0, SDSD >= 0, and LCS >= 0 because r <= 1
    e = [1.0, 5.0, 2.0, 8.0]
    s = [3.0, 1.0, 7.0, 2.0]
    assert of.decomposed_mse(e, s) >= 0.0


# ---------------------------------------------------------------------------
# kge (Gupta et al. 2009: KGE = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2),
#      alpha = sigma_s / sigma_e, beta = mu_s / mu_e)
# ---------------------------------------------------------------------------

def test_kge__perfect_fit_gives_one():
    e = [1.0, 2.0, 3.0]
    assert abs(of.kge(e, list(e)) - 1.0) < 1e-12


def test_kge__mean_offset_known_value():
    # s = e + 1: r = 1, alpha = 1, beta = 3/2 (mu_e = 2, mu_s = 3). KGE = 1 - 0.5 = 0.5
    e = [1.0, 2.0, 3.0]
    s = [x + 1.0 for x in e]
    assert abs(of.kge(e, s) - 0.5) < 1e-12


def test_kge__double_scaling_known_value():
    # s = 2e: r = 1, alpha = 2, beta = 2. KGE = 1 - sqrt(0 + 1 + 1) = 1 - sqrt(2)
    e = [1.0, 2.0, 3.0]
    s = [2.0 * x for x in e]
    assert abs(of.kge(e, s) - (1.0 - math.sqrt(2.0))) < 1e-12


def test_kge__negated_simulation_known_value():
    # s = -e: r = -1, alpha = 1, beta = -1. KGE = 1 - sqrt(4 + 0 + 4) = 1 - 2 sqrt(2)
    e = [1.0, 2.0, 3.0]
    s = [-x for x in e]
    assert abs(of.kge(e, s) - (1.0 - 2.0 * math.sqrt(2.0))) < 1e-12


def test_kge__upper_bounded_by_one():
    # KGE is 1 minus a Euclidean norm, so it cannot exceed 1
    e = [1.0, 5.0, 2.0, 8.0]
    s = [3.0, 1.0, 7.0, 2.0]
    assert of.kge(e, s) <= 1.0 + 1e-12


def test_kge__return_all_false_matches_default_call():
    # return_all defaults to False and the output is documented as kge
    e = [1.0, 5.0, 2.0, 8.0]
    s = [3.0, 1.0, 7.0, 2.0]
    assert abs(of.kge(e, s) - of.kge(e, s, return_all=False)) < 1e-12


def test_kge__return_all_true_is_accepted():
    # Only checks that the optional flag is accepted; the structure of the
    # return_all output is not documented, so its value is not checked.
    e = [1.0, 5.0, 2.0, 8.0]
    s = [3.0, 1.0, 7.0, 2.0]
    of.kge(e, s, return_all=True)


# ---------------------------------------------------------------------------
# kge_non_parametric (Pool et al. 2018). The spec gives no formula, so only
# identities that follow from the KGE structure are tested.
# ---------------------------------------------------------------------------

def test_kge_non_parametric__perfect_fit_gives_one():
    e = [1.0, 2.0, 3.0, 7.0]
    assert abs(of.kge_non_parametric(e, list(e)) - 1.0) < 1e-12


def test_kge_non_parametric__upper_bounded_by_one():
    e = [1.0, 5.0, 2.0, 8.0]
    s = [3.0, 1.0, 7.0, 2.0]
    assert of.kge_non_parametric(e, s) <= 1.0 + 1e-12


def test_kge_non_parametric__default_return_is_real_number():
    e = [1.0, 5.0, 2.0, 8.0]
    s = [3.0, 1.0, 7.0, 2.0]
    value = of.kge_non_parametric(e, s)
    assert isinstance(value, numbers.Real)


def test_kge_non_parametric__return_all_true_is_accepted():
    # Only checks that the optional flag is accepted; the return_all structure is not documented.
    e = [1.0, 5.0, 2.0, 8.0]
    s = [3.0, 1.0, 7.0, 2.0]
    of.kge_non_parametric(e, s, return_all=True)


# ---------------------------------------------------------------------------
# log_p. The spec gives no formula and no value, only rtype float, so only
# the return type and call behaviour are tested.
# ---------------------------------------------------------------------------

def test_log_p__returns_single_real_number():
    e = [1.0, 2.0, 3.0]
    s = [1.5, 2.5, 2.0]
    value = of.log_p(e, s)
    assert isinstance(value, numbers.Real)


def test_log_p__is_deterministic_for_same_input():
    e = [1.0, 2.0, 3.0]
    s = [1.5, 2.5, 2.0]
    assert of.log_p(e, s) == of.log_p(e, s)


def test_log_p__accepts_mixed_int_and_float_lists():
    value = of.log_p([1, 2, 3], [1.5, 2, 2.5])
    assert isinstance(value, numbers.Real)


# ---------------------------------------------------------------------------
# lognashsutcliffe. The docstring formula is garbled, so only results that
# hold for either reading of the denominator (log of mean or mean of logs)
# are tested.
# ---------------------------------------------------------------------------

def test_lognashsutcliffe__identical_series_give_one():
    e = [1.0, 2.0, 4.0, 8.0]
    assert abs(of.lognashsutcliffe(e, list(e)) - 1.0) < 1e-12


def test_lognashsutcliffe__epsilon_allows_zero_values():
    # Zeros are shifted by epsilon before the log, so the result is finite.
    # Identical series still give 1.
    e = [0.0, 1.0, 2.0]
    assert abs(of.lognashsutcliffe(e, list(e), epsilon=0.001) - 1.0) < 1e-12


def test_lognashsutcliffe__finite_with_zeros_and_different_simulation():
    e = [0.0, 1.0, 2.0]
    s = [0.5, 1.0, 1.5]
    value = of.lognashsutcliffe(e, s, epsilon=0.1)
    assert math.isfinite(value)


def test_lognashsutcliffe__upper_bounded_by_one():
    # numerator is a sum of squares and the denominator is positive for non-constant data
    e = [1.0, 2.0, 4.0, 8.0]
    s = [2.0, 1.0, 5.0, 3.0]
    assert of.lognashsutcliffe(e, s) <= 1.0 + 1e-12


# ---------------------------------------------------------------------------
# mae
# ---------------------------------------------------------------------------

def test_mae__known_value_from_formula():
    # |1-2| + |2-0| + |3-3| = 3; divided by N = 3 gives 1
    assert abs(of.mae([1.0, 2.0, 3.0], [2.0, 0.0, 3.0]) - 1.0) < 1e-12


def test_mae__zero_for_identical_series():
    e = [1.0, 2.0, 3.0]
    assert of.mae(e, list(e)) == 0.0


def test_mae__constant_shift_gives_absolute_shift():
    # s = e - 2 gives |e - s| = 2 at every point
    e = [1.0, 2.0, 3.0]
    s = [x - 2.0 for x in e]
    assert abs(of.mae(e, s) - 2.0) < 1e-12


def test_mae__is_symmetric_in_arguments():
    e = [1.0, 4.0, 2.0]
    s = [3.0, 1.0, 5.0]
    assert abs(of.mae(e, s) - 8.0 / 3.0) < 1e-12
    assert abs(of.mae(e, s) - of.mae(s, e)) < 1e-12


def test_mae__not_larger_than_rmse():
    # mean |x| <= sqrt(mean x^2) (Jensen or Cauchy-Schwarz)
    e = [1.0, 2.0, 3.0]
    s = [2.0, 0.0, 3.0]
    assert of.mae(e, s) <= of.rmse(e, s) + 1e-12


# ---------------------------------------------------------------------------
# mse
# ---------------------------------------------------------------------------

def test_mse__known_value_from_formula():
    # (1 + 4 + 0) / 3 = 5/3
    assert abs(of.mse([1.0, 2.0, 3.0], [2.0, 0.0, 3.0]) - 5.0 / 3.0) < 1e-12


def test_mse__zero_for_identical_series():
    e = [1.0, 2.0, 3.0]
    assert of.mse(e, list(e)) == 0.0


def test_mse__constant_shift_gives_squared_shift():
    e = [1.0, 2.0, 3.0]
    s = [x + 3.0 for x in e]
    assert abs(of.mse(e, s) - 9.0) < 1e-12


def test_mse__equals_rmse_squared():
    # identity: rmse = sqrt(mse)
    e = [1.0, 2.0, 3.0]
    s = [2.0, 0.0, 3.0]
    assert abs(of.mse(e, s) - of.rmse(e, s) ** 2) < 1e-12


# ---------------------------------------------------------------------------
# nashsutcliffe
# ---------------------------------------------------------------------------

def test_nashsutcliffe__known_value_from_formula():
    # numerator = 1 + 4 + 0 = 5; ebar = 2, denominator = 1 + 0 + 1 = 2; NSE = 1 - 5/2 = -1.5
    assert abs(of.nashsutcliffe([1.0, 2.0, 3.0], [2.0, 0.0, 3.0]) - (-1.5)) < 1e-12


def test_nashsutcliffe__perfect_fit_gives_one():
    e = [1.0, 2.0, 3.0]
    assert abs(of.nashsutcliffe(e, list(e)) - 1.0) < 1e-12


def test_nashsutcliffe__mean_predictor_gives_zero():
    # s = ebar everywhere: numerator = denominator, so NSE = 0
    e = [1.0, 2.0, 3.0]
    assert abs(of.nashsutcliffe(e, [2.0, 2.0, 2.0])) < 1e-12


def test_nashsutcliffe__upper_bounded_by_one():
    e = [1.0, 5.0, 2.0, 8.0]
    s = [3.0, 1.0, 7.0, 2.0]
    assert of.nashsutcliffe(e, s) <= 1.0 + 1e-12


# ---------------------------------------------------------------------------
# pbias
# ---------------------------------------------------------------------------

def test_pbias__zero_for_equal_totals():
    # sum(e - s) = -1 + 0 + 1 = 0
    assert abs(of.pbias([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])) < 1e-12


def test_pbias__known_negative_value_from_formula():
    # sum(e - s) = -3, sum(e) = 6, so PBias = 100 * (-3) / 6 = -50
    assert abs(of.pbias([1.0, 2.0, 3.0], [2.0, 3.0, 4.0]) - (-50.0)) < 1e-12


def test_pbias__known_positive_value_from_formula():
    # sum(e - s) = 1 + 0 + 0 = 1, sum(e) = 6, so PBias = 100 / 6
    assert abs(of.pbias([1.0, 2.0, 3.0], [0.0, 2.0, 3.0]) - 100.0 / 6.0) < 1e-12


def test_pbias__halved_simulation_gives_fifty_percent():
    # s = e / 2: sum(e - s) = sum(e) / 2, so PBias = 50
    e = [1.0, 2.0, 3.0]
    s = [x / 2.0 for x in e]
    assert abs(of.pbias(e, s) - 50.0) < 1e-12


# ---------------------------------------------------------------------------
# rmse
# ---------------------------------------------------------------------------

def test_rmse__known_value_from_formula():
    # sqrt((1 + 4 + 0) / 3) = sqrt(5/3)
    assert abs(of.rmse([1.0, 2.0, 3.0], [2.0, 0.0, 3.0]) - math.sqrt(5.0 / 3.0)) < 1e-12


def test_rmse__zero_for_identical_series():
    e = [1.0, 2.0, 3.0]
    assert of.rmse(e, list(e)) == 0.0


def test_rmse__constant_shift_gives_absolute_shift():
    e = [1.0, 2.0, 3.0]
    s = [x + 3.0 for x in e]
    assert abs(of.rmse(e, s) - 3.0) < 1e-12


def test_rmse__is_symmetric_in_arguments():
    e = [1.0, 4.0, 2.0]
    s = [3.0, 1.0, 5.0]
    assert abs(of.rmse(e, s) - of.rmse(s, e)) < 1e-12


# ---------------------------------------------------------------------------
# rrmse
# ---------------------------------------------------------------------------

def test_rrmse__known_value_from_formula():
    # RMSE = sqrt(5/3), ebar = 2, so RRMSE = sqrt(5/3) / 2 = sqrt(15) / 6
    expected = math.sqrt(15.0) / 6.0
    assert abs(of.rrmse([1.0, 2.0, 3.0], [2.0, 0.0, 3.0]) - expected) < 1e-12


def test_rrmse__constant_shift_equal_to_one_when_shift_equals_mean():
    # s = e + 2: RMSE = 2, ebar = 2, so RRMSE = 1
    e = [1.0, 2.0, 3.0]
    s = [x + 2.0 for x in e]
    assert abs(of.rrmse(e, s) - 1.0) < 1e-12


def test_rrmse__zero_for_identical_series():
    e = [1.0, 2.0, 3.0]
    assert abs(of.rrmse(e, list(e))) < 1e-12


def test_rrmse__invariant_to_common_positive_scaling():
    # RMSE and ebar both scale by k, so the ratio is unchanged
    e = [1.0, 2.0, 3.0]
    s = [2.0, 0.0, 3.0]
    base = of.rrmse(e, s)
    scaled = of.rrmse([2.0 * x for x in e], [2.0 * x for x in s])
    assert abs(base - scaled) < 1e-12


# ---------------------------------------------------------------------------
# rsquared
# ---------------------------------------------------------------------------

def test_rsquared__known_value_from_formula():
    # r = 0.5 (see correlationcoefficient), so r^2 = 0.25
    assert abs(of.rsquared([1.0, 2.0, 3.0], [1.0, 3.0, 2.0]) - 0.25) < 1e-12


def test_rsquared__equals_correlation_coefficient_squared():
    e = [1.0, 2.0, 3.0]
    s = [1.0, 3.0, 2.0]
    r = of.correlationcoefficient(e, s)
    assert abs(of.rsquared(e, s) - r * r) < 1e-12


def test_rsquared__perfect_linear_relation_gives_one():
    e = [1.0, 2.0, 3.0]
    s = [3.0, 5.0, 7.0]
    assert abs(of.rsquared(e, s) - 1.0) < 1e-12


def test_rsquared__sign_independent_and_within_unit_interval():
    e = [1.0, 2.0, 3.0]
    s = [-x for x in e]
    value = of.rsquared(e, s)
    assert abs(value - 1.0) < 1e-12
    e2 = [1.0, 5.0, 2.0, 8.0]
    s2 = [3.0, 1.0, 7.0, 2.0]
    assert 0.0 <= of.rsquared(e2, s2) <= 1.0 + 1e-12


# ---------------------------------------------------------------------------
# rsr (Moriasi et al. 2007: RSR = RMSE / STDEV_obs. The N terms cancel, so
# RSR = sqrt(sum (e-s)^2) / sqrt(sum (e-ebar)^2).)
# ---------------------------------------------------------------------------

def test_rsr__known_value_from_formula():
    # sqrt(5) / sqrt(2) = sqrt(2.5)
    assert abs(of.rsr([1.0, 2.0, 3.0], [2.0, 0.0, 3.0]) - math.sqrt(2.5)) < 1e-12


def test_rsr__zero_for_identical_series():
    e = [1.0, 2.0, 3.0]
    assert abs(of.rsr(e, list(e))) < 1e-12


def test_rsr__predicting_the_mean_gives_one():
    # numerator = sum (e - ebar)^2 = denominator, so RSR = 1
    e = [1.0, 2.0, 3.0]
    assert abs(of.rsr(e, [2.0, 2.0, 2.0]) - 1.0) < 1e-12


def test_rsr__squared_equals_one_minus_nse():
    # RSR^2 = sum (e-s)^2 / sum (e-ebar)^2 = 1 - NSE
    e = [1.0, 2.0, 3.0]
    s = [2.0, 0.0, 3.0]
    assert abs(of.rsr(e, s) ** 2 - (1.0 - of.nashsutcliffe(e, s))) < 1e-12


def test_rsr__invariant_to_common_positive_scaling():
    e = [1.0, 2.0, 3.0]
    s = [2.0, 0.0, 3.0]
    base = of.rsr(e, s)
    scaled = of.rsr([3.0 * x for x in e], [3.0 * x for x in s])
    assert abs(base - scaled) < 1e-12


# ---------------------------------------------------------------------------
# volume_error (formula in docstring: sum(simulation - evaluation) / sum(simulation))
# ---------------------------------------------------------------------------

def test_volume_error__known_value_from_formula():
    # sum(s - e) = 1 + 1 + 1 = 3, sum(s) = 9, so Ve = 1/3
    assert abs(of.volume_error([1.0, 2.0, 3.0], [2.0, 3.0, 4.0]) - 1.0 / 3.0) < 1e-12


def test_volume_error__zero_for_identical_series():
    e = [1.0, 2.0, 3.0]
    assert abs(of.volume_error(e, list(e))) < 1e-12


def test_volume_error__underprediction_is_negative():
    # s = e / 2: sum(s - e) = -3, sum(s) = 3, so Ve = -1
    e = [1.0, 2.0, 3.0]
    s = [x / 2.0 for x in e]
    assert abs(of.volume_error(e, s) - (-1.0)) < 1e-12


def test_volume_error__doubled_simulation_known_value():
    # s = 2e: sum(s - e) = sum(e) = 6, sum(s) = 12, so Ve = 0.5
    e = [1.0, 2.0, 3.0]
    s = [2.0 * x for x in e]
    assert abs(of.volume_error(e, s) - 0.5) < 1e-12
