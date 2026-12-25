# -*- coding: utf-8 -*-
"""Unit tests for spotpy.objectivefunctions.

Every expected value comes from the formula in the function's docstring, from a
paper the docstring cites, or from a mathematical identity; the source is named
in a comment in each test. None was read off the implementation, so a failing
test marks a place where the code and its documentation disagree.

Worked example used throughout (e = evaluation, s = simulation, N = 4):

    e = 2 4 6 8       sum 20, mean 5, e - mean = -3 -1 1 3,  sum of squares 20
    s = 3 3 7 11      sum 24, mean 6, s - mean = -3 -3 1 5,  sum of squares 44
    e - s = -1 1 -1 -3     sum -4, sum of squares 12, sum of absolutes 6
    sum of (e - mean e)(s - mean s) = 9 + 3 + 1 + 15 = 28
"""

import math

import numpy as np
import pytest

import spotpy.objectivefunctions as of

EVAL = [2.0, 4.0, 6.0, 8.0]
SIM = [3.0, 3.0, 7.0, 11.0]
EVAL_MEAN = [5.0, 5.0, 5.0, 5.0]

# Irregular, tie-free, positive series for the identity tests.
EVAL_2 = [0.7, 3.1, 2.2, 9.4, 5.8, 1.3]
SIM_2 = [1.1, 2.4, 2.9, 7.7, 6.6, 0.4]

PAIRS = [(EVAL, SIM), (EVAL_2, SIM_2)]


def approx(value):
    return pytest.approx(value, rel=1e-9, abs=1e-9)


def scaled(series, factor):
    return [factor * v for v in series]


def shifted(series, offset):
    return [v + offset for v in series]


def assert_no_finite_value(func, evaluation, simulation):
    """The formulas pair e_i with s_i for i = 1..N, so they have no value for
    series of different length. NaN or an exception are both acceptable."""
    try:
        result = func(evaluation, simulation)
    except Exception:
        return
    assert not np.any(np.isfinite(result))


# --------------------------------------------------------------------- bias


def test_bias__worked_example():
    # Docstring formula: 1/N * sum(e - s) = -4 / 4
    assert of.bias(EVAL, SIM) == approx(-1.0)


def test_bias__perfect_simulation_is_zero():
    # Docstring formula: every e_i - s_i is 0
    assert of.bias(EVAL_2, EVAL_2) == approx(0.0)


def test_bias__constant_overestimation_is_negative_offset():
    # Docstring formula with s = e + 2.5: mean(e - s) = -2.5
    assert of.bias(EVAL_2, shifted(EVAL_2, 2.5)) == approx(-2.5)


def test_bias__opposite_errors_cancel():
    # Docstring formula: errors +1, -1, +2, -2 sum to 0
    assert of.bias([2, 4, 6, 8], [1, 5, 4, 10]) == approx(0.0)


def test_bias__swapping_the_series_flips_the_sign():
    # Identity: sum(e - s) = -sum(s - e)
    assert of.bias(SIM_2, EVAL_2) == approx(-of.bias(EVAL_2, SIM_2))


def test_bias__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(of.bias, [1.0, 2.0, 3.0], [1.0, 2.0])


# -------------------------------------------------------------------- pbias


def test_pbias__worked_example():
    # Docstring formula: 100 * sum(e - s) / sum(e) = 100 * -4 / 20
    assert of.pbias(EVAL, SIM) == approx(-20.0)


def test_pbias__underestimation_is_positive():
    # Docstring formula with s = 0.75 e: 100 * (1 - 0.75) = 25
    assert of.pbias(EVAL_2, scaled(EVAL_2, 0.75)) == approx(25.0)


def test_pbias__magnitude_of_worked_example():
    # Docstring formula, sign ignored: 100 * 4 / 20
    assert abs(of.pbias(EVAL, SIM)) == approx(20.0)


def test_pbias__perfect_simulation_is_zero():
    # Docstring formula: the numerator is 0
    assert of.pbias(EVAL_2, EVAL_2) == approx(0.0)


def test_pbias__unchanged_by_a_change_of_units():
    # Identity: a common factor cancels between numerator and denominator
    expected = of.pbias(EVAL_2, SIM_2)
    assert of.pbias(scaled(EVAL_2, 1000), scaled(SIM_2, 1000)) == approx(expected)


def test_pbias__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(of.pbias, [1.0, 2.0, 3.0], [1.0, 2.0])


# ------------------------------------------------------------ nashsutcliffe


def test_nashsutcliffe__worked_example():
    # Docstring formula: 1 - sum((e - s)^2) / sum((e - mean e)^2) = 1 - 12/20
    assert of.nashsutcliffe(EVAL, SIM) == approx(0.4)


def test_nashsutcliffe__perfect_simulation_is_one():
    # Docstring formula: the numerator is 0
    assert of.nashsutcliffe(EVAL_2, EVAL_2) == approx(1.0)


def test_nashsutcliffe__observed_mean_as_simulation_is_zero():
    # Docstring formula with s_i = mean(e): numerator equals denominator
    assert of.nashsutcliffe(EVAL, EVAL_MEAN) == approx(0.0)


def test_nashsutcliffe__worse_than_the_mean_is_negative():
    # Docstring formula, s = e reversed: 1 - (36 + 4 + 4 + 36)/20 = -3
    assert of.nashsutcliffe(EVAL, EVAL[::-1]) == approx(-3.0)


def test_nashsutcliffe__unchanged_by_a_common_linear_transform():
    # Identity: e -> 3e + 7, s -> 3s + 7 multiplies both sums by 9
    result = of.nashsutcliffe(
        shifted(scaled(EVAL, 3), 7), shifted(scaled(SIM, 3), 7)
    )
    assert result == approx(0.4)


def test_nashsutcliffe__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(of.nashsutcliffe, [1.0, 2.0, 3.0], [1.0, 2.0])


# --------------------------------------------------------- lognashsutcliffe
#
# The docstring's formula has a stray "-1)*-1" and an unbalanced bracket. Read
# as the efficiency it is named after, it is
#     1 - sum((log e - log s)^2) / sum((log e - log(mean e))^2)
# The reference term is explicit: the log of the mean, not the mean of the logs.


def test_lognashsutcliffe__worked_example():
    # Docstring formula. e = 2 2 4 8 has mean 4, and the log base cancels, so in
    # log2: e = 1 1 2 3, log(mean) = 2, denominator 1+1+0+1 = 3;
    # s = 2 1 3 3, numerator 1+0+1+0 = 2.
    assert of.lognashsutcliffe([2, 2, 4, 8], [4, 2, 8, 8]) == approx(1 / 3)


def test_lognashsutcliffe__observed_mean_as_simulation_is_zero():
    # Docstring formula with s_i = mean(e) = 4: numerator equals denominator
    assert of.lognashsutcliffe([2, 2, 4, 8], [4, 4, 4, 4]) == approx(0.0)


def test_lognashsutcliffe__perfect_simulation_is_one():
    # Docstring formula: the numerator is 0
    assert of.lognashsutcliffe(EVAL_2, EVAL_2) == approx(1.0)


def test_lognashsutcliffe__shortfall_grows_with_the_squared_log_error():
    # Docstring formula: for a fixed e the denominator is fixed, and
    # log(4e) - log(e) is twice log(2e) - log(e), so 1 - NSE is 4 times larger
    small = 1 - of.lognashsutcliffe(EVAL_2, scaled(EVAL_2, 2))
    large = 1 - of.lognashsutcliffe(EVAL_2, scaled(EVAL_2, 4))
    assert large == approx(4 * small)


def test_lognashsutcliffe__unchanged_by_a_change_of_units():
    # Identity: log(c x) - log(c y) = log(x) - log(y) in every term
    expected = of.lognashsutcliffe(EVAL_2, SIM_2)
    result = of.lognashsutcliffe(scaled(EVAL_2, 50), scaled(SIM_2, 50))
    assert result == approx(expected)


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    # Docstring of epsilon: "added to simulation and evaluation data"
    expected = of.lognashsutcliffe(shifted(EVAL_2, 0.5), shifted(SIM_2, 0.5))
    assert of.lognashsutcliffe(EVAL_2, SIM_2, epsilon=0.5) == approx(expected)


def test_lognashsutcliffe__epsilon_may_be_a_list():
    # Docstring of epsilon: "type: float or list", added element by element
    eps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    expected = of.lognashsutcliffe(
        [v + d for v, d in zip(EVAL_2, eps)], [v + d for v, d in zip(SIM_2, eps)]
    )
    assert of.lognashsutcliffe(EVAL_2, SIM_2, epsilon=eps) == approx(expected)


def test_lognashsutcliffe__epsilon_makes_zero_values_usable():
    # Docstring of epsilon: meant for data with zero values. A perfect
    # simulation then has efficiency 1 (numerator 0)
    data = [0.0, 1.0, 2.0, 5.0]
    assert of.lognashsutcliffe(data, data, epsilon=0.01) == approx(1.0)


def test_lognashsutcliffe__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(of.lognashsutcliffe, [1.0, 2.0, 3.0], [1.0, 2.0])


# -------------------------------------------------------------------- log_p
#
# The docstring gives no formula, only "Logarithmic probability distribution",
# and does not state the error scale. No absolute value can therefore be
# expected. The tests use properties of a Gaussian log-density of the errors,
# the error model documented for spotpy.likelihoods.logLikelihood; that log_p
# uses the same model is an assumption.


def test_log_p__perfect_simulation_has_the_highest_value():
    # Property: a Gaussian density peaks at zero error
    best = of.log_p(EVAL_2, EVAL_2)
    assert best > of.log_p(EVAL_2, SIM_2)
    assert best > of.log_p(EVAL_2, shifted(EVAL_2, 0.01))
    assert best > of.log_p(EVAL_2, shifted(EVAL_2, -0.01))


def test_log_p__decreases_as_the_error_grows():
    # Property: a Gaussian density falls monotonically away from its peak
    values = [of.log_p(EVAL_2, shifted(EVAL_2, d)) for d in (0.0, 0.5, 1.0, 2.0, 4.0)]
    assert all(a > b for a, b in zip(values, values[1:]))


def test_log_p__over_and_underestimation_are_equally_likely():
    # Property: a Gaussian density is symmetric about zero error
    over = of.log_p(EVAL_2, shifted(EVAL_2, 0.8))
    under = of.log_p(EVAL_2, shifted(EVAL_2, -0.8))
    assert over == approx(under)


def test_log_p__drop_from_the_peak_is_quadratic_in_the_error():
    # Property: log N(x) = const - x^2 / (2 sigma^2), so doubling every error
    # makes the drop 4 times larger, whatever sigma is
    peak = of.log_p(EVAL_2, EVAL_2)
    drop_1 = peak - of.log_p(EVAL_2, shifted(EVAL_2, 0.6))
    drop_2 = peak - of.log_p(EVAL_2, shifted(EVAL_2, 1.2))
    assert drop_1 > 0
    assert drop_2 == approx(4 * drop_1)


def test_log_p__order_of_the_time_steps_does_not_matter():
    # Property: a joint log-density of independent errors is a sum over i
    assert of.log_p(EVAL_2[::-1], SIM_2[::-1]) == approx(of.log_p(EVAL_2, SIM_2))


def test_log_p__unequal_lengths_give_no_finite_value():
    # An error e_i - s_i is undefined without a partner for each e_i
    assert_no_finite_value(of.log_p, [1.0, 2.0, 3.0], [1.0, 2.0])


# --------------------------------------------------- correlationcoefficient


def test_correlationcoefficient__worked_example():
    # Docstring formula: 28 / (sqrt(20) * sqrt(44))
    assert of.correlationcoefficient(EVAL, SIM) == approx(28 / math.sqrt(880))


def test_correlationcoefficient__increasing_line_is_one():
    # Identity: s = a e + b with a > 0 has r = 1
    assert of.correlationcoefficient(
        EVAL_2, shifted(scaled(EVAL_2, 3), -4)
    ) == approx(1.0)


def test_correlationcoefficient__decreasing_line_is_minus_one():
    # Identity: s = a e + b with a < 0 has r = -1
    assert of.correlationcoefficient(
        EVAL_2, shifted(scaled(EVAL_2, -0.5), 9)
    ) == approx(-1.0)


def test_correlationcoefficient__uncorrelated_series_are_zero():
    # Docstring formula: (-1)(1/3) + (0)(-2/3) + (1)(1/3) = 0
    assert of.correlationcoefficient([1, 2, 3], [1, 0, 1]) == approx(0.0)


@pytest.mark.parametrize("evaluation, simulation", PAIRS)
def test_correlationcoefficient__symmetric_in_its_arguments(evaluation, simulation):
    # Identity: the docstring formula is unchanged when e and s are swapped
    assert of.correlationcoefficient(simulation, evaluation) == approx(
        of.correlationcoefficient(evaluation, simulation)
    )


def test_correlationcoefficient__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(of.correlationcoefficient, [1.0, 2.0, 3.0], [1.0, 2.0])


# ----------------------------------------------------------------- rsquared


def test_rsquared__worked_example():
    # Docstring formula: 28^2 / (20 * 44) = 784 / 880 = 49 / 55
    assert of.rsquared(EVAL, SIM) == approx(49 / 55)


def test_rsquared__any_straight_line_is_one():
    # Identity: r = +1 or -1 for s = a e + b, and both square to 1
    assert of.rsquared(EVAL_2, shifted(scaled(EVAL_2, 2), 1)) == approx(1.0)
    assert of.rsquared(EVAL_2, shifted(scaled(EVAL_2, -2), 30)) == approx(1.0)


def test_rsquared__uncorrelated_series_are_zero():
    # Docstring formula: the covariance term is 0 (see the r test above)
    assert of.rsquared([1, 2, 3], [1, 0, 1]) == approx(0.0)


@pytest.mark.parametrize("evaluation, simulation", PAIRS)
def test_rsquared__is_the_share_of_variance_a_fitted_line_explains(
    evaluation, simulation
):
    # Identity: r^2 = 1 - SS_residual / SS_total of the least-squares line
    e, s = np.array(evaluation), np.array(simulation)
    slope, intercept = np.polyfit(s, e, 1)
    ss_res = np.sum((e - (slope * s + intercept)) ** 2)
    ss_tot = np.sum((e - e.mean()) ** 2)
    assert of.rsquared(evaluation, simulation) == approx(1 - ss_res / ss_tot)


def test_rsquared__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(of.rsquared, [1.0, 2.0, 3.0], [1.0, 2.0])


# ---------------------------------------------------------------------- mse


def test_mse__worked_example():
    # Docstring formula: 12 / 4
    assert of.mse(EVAL, SIM) == approx(3.0)


def test_mse__perfect_simulation_is_zero():
    # Docstring formula: every error is 0
    assert of.mse(EVAL_2, EVAL_2) == approx(0.0)


def test_mse__constant_offset_gives_its_square():
    # Docstring formula with e - s = -3 everywhere: 9
    assert of.mse(EVAL_2, shifted(EVAL_2, 3)) == approx(9.0)


def test_mse__scales_with_the_square_of_the_units():
    # Identity: (k e - k s)^2 = k^2 (e - s)^2, here 100 * 3
    assert of.mse(scaled(EVAL, 10), scaled(SIM, 10)) == approx(300.0)


@pytest.mark.parametrize("evaluation, simulation", PAIRS)
def test_mse__is_squared_mean_plus_variance_of_the_errors(evaluation, simulation):
    # Identity: mean(d^2) = mean(d)^2 + var(d) for d = e - s, var with 1/N
    d = np.array(evaluation) - np.array(simulation)
    assert of.mse(evaluation, simulation) == approx(d.mean() ** 2 + d.var())


def test_mse__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(of.mse, [1.0, 2.0, 3.0], [1.0, 2.0])


# --------------------------------------------------------------------- rmse


def test_rmse__worked_example():
    # Docstring formula: sqrt(12 / 4)
    assert of.rmse(EVAL, SIM) == approx(math.sqrt(3))


def test_rmse__perfect_simulation_is_zero():
    # Docstring formula: every error is 0
    assert of.rmse(EVAL_2, EVAL_2) == approx(0.0)


def test_rmse__constant_offset_gives_its_absolute_value():
    # Docstring formula: sqrt(mean((-2)^2)) = sqrt(mean(2^2)) = 2
    assert of.rmse(EVAL_2, shifted(EVAL_2, 2)) == approx(2.0)
    assert of.rmse(EVAL_2, shifted(EVAL_2, -2)) == approx(2.0)


def test_rmse__scales_with_the_units():
    # Identity: sqrt(k^2 x) = |k| sqrt(x)
    assert of.rmse(scaled(EVAL, 10), scaled(SIM, 10)) == approx(10 * math.sqrt(3))


@pytest.mark.parametrize("evaluation, simulation", PAIRS)
def test_rmse__squared_equals_mse(evaluation, simulation):
    # Identity from the two docstring formulas: RMSE^2 = MSE
    assert of.rmse(evaluation, simulation) ** 2 == approx(
        of.mse(evaluation, simulation)
    )


def test_rmse__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(of.rmse, [1.0, 2.0, 3.0], [1.0, 2.0])


# ---------------------------------------------------------------------- mae


def test_mae__worked_example():
    # Docstring formula: (1 + 1 + 1 + 3) / 4
    assert of.mae(EVAL, SIM) == approx(1.5)


def test_mae__perfect_simulation_is_zero():
    # Docstring formula: every error is 0
    assert of.mae(EVAL_2, EVAL_2) == approx(0.0)


def test_mae__opposite_errors_do_not_cancel():
    # Docstring formula: errors +1, -1, +2, -2 give 6 / 4
    assert of.mae([2, 4, 6, 8], [1, 5, 4, 10]) == approx(1.5)


def test_mae__symmetric_in_its_arguments():
    # Identity: |e - s| = |s - e|
    assert of.mae(SIM_2, EVAL_2) == approx(of.mae(EVAL_2, SIM_2))


@pytest.mark.parametrize("evaluation, simulation", PAIRS)
def test_mae__lies_between_absolute_bias_and_rmse(evaluation, simulation):
    # Identity: |mean d| <= mean |d| (triangle) <= sqrt(mean d^2) (Jensen)
    d = np.array(evaluation) - np.array(simulation)
    result = of.mae(evaluation, simulation)
    assert abs(d.mean()) - 1e-12 <= result <= math.sqrt(np.mean(d**2)) + 1e-12


def test_mae__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(of.mae, [1.0, 2.0, 3.0], [1.0, 2.0])


# -------------------------------------------------------------------- rrmse


def test_rrmse__worked_example():
    # Docstring formula: sqrt(12 / 4) / 5
    assert of.rrmse(EVAL, SIM) == approx(math.sqrt(3) / 5)


def test_rrmse__perfect_simulation_is_zero():
    # Docstring formula: every error is 0
    assert of.rrmse(EVAL_2, EVAL_2) == approx(0.0)


def test_rrmse__divides_by_the_observed_mean_not_the_simulated_mean():
    # Docstring formula: e = 4, s = 6 gives 2 / 4; dividing by mean(s) is 2 / 6
    assert of.rrmse([4, 4], [6, 6]) == approx(0.5)


def test_rrmse__unchanged_by_a_change_of_units():
    # Identity: a common positive factor cancels between RMSE and mean(e)
    assert of.rrmse(scaled(EVAL, 25), scaled(SIM, 25)) == approx(math.sqrt(3) / 5)


def test_rrmse__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(of.rrmse, [1.0, 2.0, 3.0], [1.0, 2.0])


# ----------------------------------------------------------- agreementindex


def test_agreementindex__worked_example():
    # Docstring formula (Willmott 1981): |s - 5| = 2 2 2 6, |e - 5| = 3 1 1 3,
    # denominator 25 + 9 + 9 + 81 = 124, so d = 1 - 12/124 = 28/31
    assert of.agreementindex(EVAL, SIM) == approx(28 / 31)


def test_agreementindex__perfect_simulation_is_one():
    # Docstring formula: the numerator is 0
    assert of.agreementindex(EVAL_2, EVAL_2) == approx(1.0)


def test_agreementindex__observed_mean_as_simulation_is_zero():
    # Docstring formula with s_i = mean(e): numerator equals denominator
    assert of.agreementindex(EVAL, EVAL_MEAN) == approx(0.0)


def test_agreementindex__mirrored_simulation_is_zero():
    # Docstring formula with s - mean(e) = -(e - mean(e)): (e - s)^2 and the
    # denominator term are both (2 |e - mean(e)|)^2
    assert of.agreementindex(EVAL, EVAL[::-1]) == approx(0.0)


@pytest.mark.parametrize("evaluation, simulation", PAIRS)
def test_agreementindex__lies_between_zero_and_one(evaluation, simulation):
    # Identity: |e - s| <= |s - mean e| + |e - mean e| (triangle inequality)
    assert 0 <= of.agreementindex(evaluation, simulation) <= 1
    assert 0 <= of.agreementindex(evaluation, scaled(simulation, -20)) <= 1


def test_agreementindex__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(of.agreementindex, [1.0, 2.0, 3.0], [1.0, 2.0])


# --------------------------------------------------------------- covariance


def test_covariance__worked_example():
    # Docstring formula: 28 / 4 (1/N, not 1/(N-1), which would give 28/3)
    assert of.covariance(EVAL, SIM) == approx(7.0)


def test_covariance__with_itself_is_the_variance():
    # Identity: cov(e, e) = var(e) = 20 / 4
    assert of.covariance(EVAL, EVAL) == approx(5.0)


def test_covariance__constant_simulation_is_zero():
    # Docstring formula: every s_i - mean(s) is 0
    assert of.covariance(EVAL_2, [3.0] * 6) == approx(0.0)


def test_covariance__symmetric_in_its_arguments():
    # Identity: cov(e, s) = cov(s, e)
    assert of.covariance(SIM_2, EVAL_2) == approx(of.covariance(EVAL_2, SIM_2))


def test_covariance__bilinear_and_unchanged_by_offsets():
    # Identity: cov(2e + 1, -3s + 4) = 2 * -3 * cov(e, s) = -6 * 7
    result = of.covariance(shifted(scaled(EVAL, 2), 1), shifted(scaled(SIM, -3), 4))
    assert result == approx(-42.0)


def test_covariance__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(of.covariance, [1.0, 2.0, 3.0], [1.0, 2.0])


# ----------------------------------------------------------- decomposed_mse


def test_decomposed_mse__worked_example():
    # Docstring formula: sd(e) = sqrt(5), sd(s) = sqrt(11), r = 28 / sqrt(880)
    # bias^2 = 1, SDSD = 16 - 2 sqrt(55), LCS = 2 sqrt(55) - 14, total 3
    assert of.decomposed_mse(EVAL, SIM) == approx(3.0)


@pytest.mark.parametrize("evaluation, simulation", PAIRS)
def test_decomposed_mse__components_add_up_to_the_mse(evaluation, simulation):
    # Kobayashi and Salam (2000): MSE = SB + SDSD + LCS
    d = np.array(evaluation) - np.array(simulation)
    assert of.decomposed_mse(evaluation, simulation) == approx(np.mean(d**2))


def test_decomposed_mse__pure_bias():
    # Docstring formula with s = e + 3: SDSD = LCS = 0, bias^2 = 9
    assert of.decomposed_mse(EVAL, shifted(EVAL, 3)) == approx(9.0)


def test_decomposed_mse__pure_difference_in_spread():
    # Docstring formula with s = 2e - 5: same mean 5, r = 1, sd(s) = 2 sd(e),
    # so only SDSD = sd(e)^2 = 5 remains
    assert of.decomposed_mse(EVAL, shifted(scaled(EVAL, 2), -5)) == approx(5.0)


def test_decomposed_mse__pure_lack_of_correlation():
    # Docstring formula, s = e reordered: same mean and sd, r = 12/20 = 0.6,
    # so only LCS = 2 * 5 * (1 - 0.6) = 4 remains
    assert of.decomposed_mse(EVAL, [4, 2, 8, 6]) == approx(4.0)


def test_decomposed_mse__perfect_simulation_is_zero():
    # Docstring formula: all three components are 0
    assert of.decomposed_mse(EVAL_2, EVAL_2) == approx(0.0)


def test_decomposed_mse__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(of.decomposed_mse, [1.0, 2.0, 3.0], [1.0, 2.0])


# ---------------------------------------------------------------------- kge
#
# Gupta et al. (2009), cited in the docstring:
#     KGE = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2)
#     alpha = sd(s) / sd(e),  beta = mean(s) / mean(e)


def test_kge__worked_example():
    # Gupta et al. (2009): r = 28/sqrt(880), alpha = sqrt(44/20), beta = 6/5
    r, alpha, beta = 28 / math.sqrt(880), math.sqrt(2.2), 1.2
    expected = 1 - math.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    assert of.kge(EVAL, SIM) == approx(expected)


def test_kge__return_all_gives_kge_cc_alpha_beta():
    # Docstring lists the outputs as kge, cc, alpha, beta. Gupta et al. (2009)
    # with s = 2e: r = 1, alpha = 2, beta = 2, KGE = 1 - sqrt(2)
    result = of.kge(EVAL_2, scaled(EVAL_2, 2), return_all=True)
    assert list(result) == approx([1 - math.sqrt(2), 1.0, 2.0, 2.0])


def test_kge__return_all_ratios_are_simulated_over_observed():
    # Gupta et al. (2009): alpha = sqrt(44/20), beta = 24/20 for the example
    _, cc, alpha, beta = of.kge(EVAL, SIM, return_all=True)
    assert cc == approx(28 / math.sqrt(880))
    assert alpha == approx(math.sqrt(2.2))
    assert beta == approx(1.2)


def test_kge__perfect_simulation_is_one():
    # Gupta et al. (2009): r = alpha = beta = 1
    assert of.kge(EVAL_2, EVAL_2) == approx(1.0)


def test_kge__pure_bias():
    # Gupta et al. (2009) with s = e + 5: r = alpha = 1, beta = 10/5, KGE = 0
    assert of.kge(EVAL, shifted(EVAL, 5)) == approx(0.0)


def test_kge__pure_loss_of_correlation():
    # Gupta et al. (2009), s = e reversed: alpha = beta = 1, r = -1, KGE = -1
    assert of.kge(EVAL, EVAL[::-1]) == approx(-1.0)


def test_kge__unequal_lengths_give_no_finite_value():
    # The correlation is undefined without a partner for each e_i
    assert_no_finite_value(of.kge, [1.0, 2.0, 3.0], [1.0, 2.0])


# ------------------------------------------------------- kge_non_parametric
#
# Pool, Vis and Seibert (2018), cited in the docstring:
#     R_NP = 1 - sqrt((r_s - 1)^2 + (alpha_NP - 1)^2 + (beta - 1)^2)
#     r_s      = Spearman rank correlation
#     alpha_NP = 1 - 1/2 sum_k |s_(k) / (n mean s) - e_(k) / (n mean e)|
#                (flow duration curves, i.e. sorted values)
#     beta     = mean(s) / mean(e)
# The docstring calls alpha the "ratio of the standard deviation", which is the
# parametric definition; the cited paper's definition is used here.


def test_kge_non_parametric__reordered_simulation_changes_only_the_rank_term():
    # Pool et al. (2018): same values in another order give alpha_NP = beta = 1.
    # Ranks 1 2 3 4 against 2 1 4 3: r_s = 1 - 6 * 4 / (4 * 15) = 0.6 = R_NP
    result = of.kge_non_parametric([1, 2, 3, 4], [2, 1, 4, 3], return_all=True)
    assert list(result) == approx([0.6, 0.6, 1.0, 1.0])


def test_kge_non_parametric__worked_example_for_the_flow_duration_term():
    # Pool et al. (2018): same ranks, so r_s = 1. Normalised curves
    # .1 .2 .3 .4 and .05 .1 .15 .7 differ by .05 + .1 + .15 + .3 = .6, so
    # alpha_NP = 1 - .6/2 = .7; beta = 5/2.5 = 2; R_NP = 1 - sqrt(.09 + 1)
    result = of.kge_non_parametric([1, 2, 3, 4], [1, 2, 3, 14], return_all=True)
    assert list(result) == approx([1 - math.sqrt(1.09), 1.0, 0.7, 2.0])


def test_kge_non_parametric__tied_values_share_their_mean_rank():
    # Pool et al. (2018) use the Spearman correlation, which is Pearson's r of
    # the ranks with ties given their mean rank. Ranks 1 2 3 4 against
    # 1 2.5 2.5 4: r_s = 4.5 / sqrt(5 * 4.5) = sqrt(0.9)
    _, cc, _, _ = of.kge_non_parametric([1, 2, 3, 4], [1, 2, 2, 3], return_all=True)
    assert cc == approx(math.sqrt(0.9))


def test_kge_non_parametric__scaled_simulation_changes_only_beta():
    # Pool et al. (2018) with s = 1.5 e: r_s = alpha_NP = 1 because the curves
    # are normalised by their means; beta = 1.5, so R_NP = 0.5
    result = of.kge_non_parametric(EVAL_2, scaled(EVAL_2, 1.5), return_all=True)
    assert list(result) == approx([0.5, 1.0, 1.0, 1.5])


def test_kge_non_parametric__rank_term_ignores_monotonic_distortion():
    # Identity: ranks, and so r_s, are unchanged by an increasing function
    _, cc, _, _ = of.kge_non_parametric(
        EVAL_2, [v**3 for v in EVAL_2], return_all=True
    )
    assert cc == approx(1.0)


def test_kge_non_parametric__perfect_simulation_is_one():
    # Pool et al. (2018): r_s = alpha_NP = beta = 1
    assert of.kge_non_parametric(EVAL_2, EVAL_2) == approx(1.0)


def test_kge_non_parametric__unequal_lengths_give_no_finite_value():
    # The rank correlation is undefined without a partner for each e_i
    assert_no_finite_value(of.kge_non_parametric, [1.0, 2.0, 3.0], [1.0, 2.0])


# ---------------------------------------------------------------------- rsr
#
# Moriasi et al. (2007), cited in the docstring:
#     RSR = RMSE / STDEV_obs = sqrt(sum((e - s)^2)) / sqrt(sum((e - mean e)^2))


def test_rsr__worked_example():
    # Moriasi et al. (2007): sqrt(12) / sqrt(20)
    assert of.rsr(EVAL, SIM) == approx(math.sqrt(0.6))


def test_rsr__perfect_simulation_is_zero():
    # Moriasi et al. (2007): the numerator is 0
    assert of.rsr(EVAL_2, EVAL_2) == approx(0.0)


def test_rsr__observed_mean_as_simulation_is_one():
    # Moriasi et al. (2007) with s_i = mean(e): numerator equals denominator
    assert of.rsr(EVAL, EVAL_MEAN) == approx(1.0)


@pytest.mark.parametrize("evaluation, simulation", PAIRS)
def test_rsr__squared_is_one_minus_nse(evaluation, simulation):
    # Identity from the two definitions: RSR^2 = 1 - NSE
    e, s = np.array(evaluation), np.array(simulation)
    one_minus_nse = np.sum((e - s) ** 2) / np.sum((e - e.mean()) ** 2)
    assert of.rsr(evaluation, simulation) ** 2 == approx(one_minus_nse)


def test_rsr__unchanged_by_a_common_linear_transform():
    # Identity: e -> 4e + 9, s -> 4s + 9 multiplies both roots by 4
    result = of.rsr(shifted(scaled(EVAL, 4), 9), shifted(scaled(SIM, 4), 9))
    assert result == approx(math.sqrt(0.6))


def test_rsr__unequal_lengths_give_no_finite_value():
    # The errors are undefined without a partner for each e_i
    assert_no_finite_value(of.rsr, [1.0, 2.0, 3.0], [1.0, 2.0])


# ------------------------------------------------------------- volume_error
#
# Arrays are used except in the list test, so that a problem with lists does not
# hide the value of the formula.


def test_volume_error__worked_example():
    # Docstring formula: sum(s - e) / sum(s) = 4 / 24
    assert of.volume_error(np.array(EVAL), np.array(SIM)) == approx(1 / 6)


def test_volume_error__accepts_python_lists():
    # Docstring: evaluation and simulation are of type list. Equal volumes, so
    # the documented formula gives 0
    assert of.volume_error([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == approx(0.0)


def test_volume_error__perfect_simulation_is_zero():
    # Docstring formula: the numerator is 0
    assert of.volume_error(np.array(EVAL_2), np.array(EVAL_2)) == approx(0.0)


def test_volume_error__equal_volumes_with_different_timing_are_zero():
    # Docstring formula: sum(s) = sum(e), so the numerator is 0
    assert of.volume_error(np.array(EVAL), np.array(EVAL[::-1])) == approx(0.0)


def test_volume_error__sign_shows_over_or_underestimation():
    # Docstring formula: sum(s - e) > 0 for too much volume, < 0 for too little
    e = np.array(EVAL_2)
    assert of.volume_error(e, e * 1.2) > 0
    assert of.volume_error(e, e * 0.8) < 0


def test_volume_error__unchanged_by_a_change_of_units():
    # Identity: a common factor cancels between numerator and denominator
    e, s = np.array(EVAL_2), np.array(SIM_2)
    assert of.volume_error(e * 86.4, s * 86.4) == approx(of.volume_error(e, s))


def test_volume_error__unequal_lengths_give_no_finite_value():
    # Docstring formula is undefined without a partner for each e_i
    assert_no_finite_value(
        of.volume_error, np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0])
    )
