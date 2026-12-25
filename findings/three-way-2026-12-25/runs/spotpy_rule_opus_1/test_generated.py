"""Unit tests for spotpy.objectivefunctions.

Every expected value comes from the formula in the function's docstring, from a
paper the docstring cites, or from a mathematical identity. The source is named
in a comment in each test. No expected value was taken from the implementation.

Most hand calculations use the series E and S below. By hand:

    e          = 2, 4, 6, 8      sum 20, mean 5
    s          = 1, 5, 4, 6      sum 16, mean 4
    e - s      = 1, -1, 2, 2     sum 4, absolute sum 6, square sum 10
    e - mean_e = -3, -1, 1, 3    square sum 20
    s - mean_s = -3, 1, 0, 2     square sum 14
    products of the two deviation rows = 9, -1, 0, 6, sum 14
"""

import math

import numpy as np
import pytest

import spotpy.objectivefunctions as of

E = [2, 4, 6, 8]
S = [1, 5, 4, 6]


def approx(value):
    return pytest.approx(value, rel=1e-9, abs=1e-12)


# --------------------------------------------------------------------- bias


def test_bias__hand_computed_value():
    # Docstring formula: 1/N * sum(e - s) = 4 / 4
    assert of.bias(E, S) == approx(1.0)


def test_bias__is_zero_for_perfect_simulation():
    # Docstring formula: every e - s is 0
    assert of.bias(E, E) == approx(0.0)


def test_bias__is_negative_when_simulation_is_too_high():
    # Docstring formula, sign convention e - s: a constant offset of +3 gives -3
    assert of.bias([1, 2, 3], [4, 5, 6]) == approx(-3.0)


def test_bias__opposite_errors_cancel():
    # Docstring formula: sum(e - s) = -2 + 0 + 2 = 0
    assert of.bias([1, 2, 3], [3, 2, 1]) == approx(0.0)


def test_bias__changes_sign_when_arguments_are_swapped():
    # Identity: sum(s - e) = -sum(e - s), so the swapped value is -1
    assert of.bias(S, E) == approx(-1.0)


# -------------------------------------------------------------------- pbias


def test_pbias__hand_computed_value():
    # Docstring formula: 100 * sum(e - s) / sum(e) = 100 * 4 / 20
    assert of.pbias(E, S) == approx(20.0)


def test_pbias__is_zero_for_perfect_simulation():
    # Docstring formula: the numerator is 0
    assert of.pbias(E, E) == approx(0.0)


def test_pbias__ten_percent_overestimation_is_minus_ten():
    # Docstring formula with s = 1.1 * e: 100 * (1 - 1.1) = -10
    assert of.pbias([10, 20, 30], [11, 22, 33]) == approx(-10.0)


def test_pbias__is_normalised_by_the_evaluation_sum():
    # Docstring formula with the roles swapped: 100 * (16 - 20) / 16 = -25
    assert of.pbias(S, E) == approx(-25.0)


def test_pbias__does_not_depend_on_units():
    # Identity: a common factor cancels in the ratio
    scaled = of.pbias([1000 * x for x in E], [1000 * x for x in S])
    assert scaled == approx(of.pbias(E, S))


# ------------------------------------------------------------ nashsutcliffe


def test_nashsutcliffe__hand_computed_value():
    # Docstring formula: 1 - sum((e - s)^2) / sum((e - mean_e)^2) = 1 - 10 / 20
    assert of.nashsutcliffe(E, S) == approx(0.5)


def test_nashsutcliffe__is_one_for_perfect_simulation():
    # Docstring formula: the numerator is 0
    assert of.nashsutcliffe(E, E) == approx(1.0)


def test_nashsutcliffe__is_zero_when_simulating_the_observed_mean():
    # Docstring formula: with s = mean_e numerator and denominator are equal
    assert of.nashsutcliffe(E, [5, 5, 5, 5]) == approx(0.0)


def test_nashsutcliffe__is_negative_when_worse_than_the_mean():
    # Docstring formula: 1 - (4 + 0 + 4) / (1 + 0 + 1) = -3
    assert of.nashsutcliffe([1, 2, 3], [3, 2, 1]) == approx(-3.0)


def test_nashsutcliffe__is_unchanged_by_common_scale_and_shift():
    # Identity: x -> 3x + 7 on both series multiplies both sums by 9
    e = [3 * x + 7 for x in E]
    s = [3 * x + 7 for x in S]
    assert of.nashsutcliffe(e, s) == approx(0.5)


# --------------------------------------------------------- lognashsutcliffe


def test_lognashsutcliffe__docstring_formula_with_log_of_the_mean():
    # Docstring formula: 1 - sum((log e - log s)^2) / sum((log e - log(mean_e))^2)
    # The denominator is written with log(\bar{e}), the log of the mean.
    # In base 2 (the base cancels): log e = 0, 1, 2, 0 and log(mean_e) = log 2 = 1,
    # so the denominator is 1 + 0 + 1 + 1 = 3. log e - log s = -1, 0, 0, 0,
    # so the numerator is 1 and the result is 1 - 1/3.
    assert of.lognashsutcliffe([1, 2, 4, 1], [2, 2, 4, 1]) == approx(2 / 3)


def test_lognashsutcliffe__is_one_for_perfect_simulation():
    # Docstring formula: the numerator is 0
    assert of.lognashsutcliffe([1, 2, 4, 1], [1, 2, 4, 1]) == approx(1.0)


def test_lognashsutcliffe__shortfall_grows_with_the_squared_log_error():
    # Docstring formula: 1 - NSE = sum((log e - log s)^2) / D, where D depends on e
    # only. A factor 2 on one of four values gives log(2)^2, on all four values
    # 4 * log(2)^2, so the shortfalls have the ratio 4.
    e = [1, 2, 4, 1]
    one_off = 1 - of.lognashsutcliffe(e, [2, 2, 4, 1])
    all_off = 1 - of.lognashsutcliffe(e, [2, 4, 8, 2])
    assert all_off / one_off == approx(4.0)


def test_lognashsutcliffe__does_not_depend_on_units():
    # Identity: log(k*a) - log(k*b) = log(a) - log(b), in numerator and denominator
    e, s = [1, 3, 9, 4], [2, 3, 7, 5]
    scaled = of.lognashsutcliffe([1000 * x for x in e], [1000 * x for x in s])
    assert scaled == approx(of.lognashsutcliffe(e, s))


def test_lognashsutcliffe__scalar_epsilon_is_added_to_both_series():
    # Docstring of epsilon: "added to simulation and evaluation data"
    with_epsilon = of.lognashsutcliffe([0, 1, 3, 0], [1, 1, 3, 0], epsilon=1)
    shifted_by_hand = of.lognashsutcliffe([1, 2, 4, 1], [2, 2, 4, 1])
    assert with_epsilon == approx(shifted_by_hand)


def test_lognashsutcliffe__list_epsilon_is_added_element_by_element():
    # Docstring of epsilon: "float or list", added to both series
    with_epsilon = of.lognashsutcliffe(
        [0, 1, 3, 0], [1, 1, 3, 0], epsilon=[1, 1, 1, 2]
    )
    shifted_by_hand = of.lognashsutcliffe([1, 2, 4, 2], [2, 2, 4, 2])
    assert with_epsilon == approx(shifted_by_hand)


# -------------------------------------------------------------------- log_p
# The docstring says only "Logarithmic probability distribution". It names no
# distribution, scale or aggregation, so these tests check properties that a
# log-probability of independent model errors centred on zero has, not values.


def test_log_p__is_highest_for_perfect_simulation():
    # Property: a distribution centred on zero error has its mode at zero error
    perfect = of.log_p(E, E)
    assert perfect > of.log_p(E, S)
    assert perfect > of.log_p(E, [3, 5, 7, 9])
    assert perfect > of.log_p(E, [1, 3, 5, 7])


def test_log_p__decreases_as_the_error_grows():
    # Property: a unimodal density falls with the distance from its mode
    values = [of.log_p(E, [x + d for x in E]) for d in (0, 1, 2, 4)]
    assert values[0] > values[1] > values[2] > values[3]


def test_log_p__does_not_depend_on_the_order_of_the_pairs():
    # Identity: the log-probability of independent errors combines one term per
    # pair, and a sum or mean does not depend on order
    assert of.log_p([8, 2, 6, 4], [6, 1, 4, 5]) == approx(of.log_p(E, S))


# --------------------------------------------------- correlationcoefficient


def test_correlationcoefficient__hand_computed_value():
    # Docstring formula: 14 / (sqrt(20) * sqrt(14)) = sqrt(0.7)
    assert of.correlationcoefficient(E, S) == approx(math.sqrt(0.7))


def test_correlationcoefficient__is_one_for_increasing_linear_relation():
    # Identity: s = 2e + 3 gives r = 1
    assert of.correlationcoefficient(E, [7, 11, 15, 19]) == approx(1.0)


def test_correlationcoefficient__is_minus_one_for_decreasing_linear_relation():
    # Identity: s = 10 - e gives r = -1
    assert of.correlationcoefficient(E, [8, 6, 4, 2]) == approx(-1.0)


def test_correlationcoefficient__is_zero_without_linear_relation():
    # Docstring formula: numerator = -1 * 1/3 + 0 * (-2/3) + 1 * 1/3 = 0
    assert of.correlationcoefficient([1, 2, 3], [1, 0, 1]) == approx(0.0)


def test_correlationcoefficient__is_symmetric():
    # Identity: the formula does not change when e and s swap places
    assert of.correlationcoefficient(S, E) == approx(math.sqrt(0.7))


# ----------------------------------------------------------------- rsquared


def test_rsquared__hand_computed_value():
    # Docstring formula: 14^2 / (20 * 14) = 0.7
    assert of.rsquared(E, S) == approx(0.7)


def test_rsquared__ignores_bias_and_scale():
    # Identity: s = 2e + 3 gives r = 1, so r^2 = 1 although s is far from e
    assert of.rsquared(E, [7, 11, 15, 19]) == approx(1.0)


def test_rsquared__is_one_for_perfect_negative_correlation():
    # Identity: r = -1 gives r^2 = 1
    assert of.rsquared(E, [8, 6, 4, 2]) == approx(1.0)


def test_rsquared__is_zero_without_linear_relation():
    # Docstring formula: numerator = -1 * 1/3 + 0 * (-2/3) + 1 * 1/3 = 0
    assert of.rsquared([1, 2, 3], [1, 0, 1]) == approx(0.0)


# ---------------------------------------------------------------------- mse


def test_mse__hand_computed_value():
    # Docstring formula: (1 + 1 + 4 + 4) / 4
    assert of.mse(E, S) == approx(2.5)


def test_mse__is_zero_for_perfect_simulation():
    # Docstring formula: every e - s is 0
    assert of.mse(E, E) == approx(0.0)


def test_mse__opposite_errors_do_not_cancel():
    # Docstring formula: ((-2)^2 + 0 + 2^2) / 3 = 8/3
    assert of.mse([1, 2, 3], [3, 2, 1]) == approx(8 / 3)


def test_mse__scales_with_the_square_of_the_unit():
    # Identity: (k*e - k*s)^2 = k^2 * (e - s)^2, so 10^2 * 2.5
    assert of.mse([10 * x for x in E], [10 * x for x in S]) == approx(250.0)


def test_mse__is_symmetric():
    # Identity: (e - s)^2 = (s - e)^2
    assert of.mse(S, E) == approx(2.5)


# --------------------------------------------------------------------- rmse


def test_rmse__hand_computed_value():
    # Docstring formula: sqrt(10 / 4)
    assert of.rmse(E, S) == approx(math.sqrt(2.5))


def test_rmse__is_zero_for_perfect_simulation():
    # Docstring formula: every e - s is 0
    assert of.rmse(E, E) == approx(0.0)


def test_rmse__constant_offset_gives_its_absolute_value():
    # Docstring formula: sqrt(mean((-3)^2)) = 3
    assert of.rmse(E, [x + 3 for x in E]) == approx(3.0)


def test_rmse__single_large_error():
    # Docstring formula: sqrt((0 + 0 + 0 + 6^2) / 4) = 3
    assert of.rmse([1, 1, 1, 1], [1, 1, 1, 7]) == approx(3.0)


def test_rmse__scales_linearly_with_the_unit():
    # Identity: sqrt(k^2 * MSE) = |k| * RMSE
    assert of.rmse([10 * x for x in E], [10 * x for x in S]) == approx(
        10 * math.sqrt(2.5)
    )


# ---------------------------------------------------------------------- mae


def test_mae__hand_computed_value():
    # Docstring formula: (1 + 1 + 2 + 2) / 4
    assert of.mae(E, S) == approx(1.5)


def test_mae__is_zero_for_perfect_simulation():
    # Docstring formula: every |e - s| is 0
    assert of.mae(E, E) == approx(0.0)


def test_mae__opposite_errors_do_not_cancel():
    # Docstring formula: (2 + 0 + 2) / 3
    assert of.mae([1, 2, 3], [3, 2, 1]) == approx(4 / 3)


def test_mae__single_large_error_is_averaged():
    # Docstring formula: (0 + 0 + 0 + 6) / 4
    assert of.mae([1, 1, 1, 1], [1, 1, 1, 7]) == approx(1.5)


def test_mae__is_symmetric():
    # Identity: |e - s| = |s - e|
    assert of.mae(S, E) == approx(1.5)


# -------------------------------------------------------------------- rrmse


def test_rrmse__hand_computed_value():
    # Docstring formula: sqrt(10 / 4) / 5
    assert of.rrmse(E, S) == approx(math.sqrt(2.5) / 5)


def test_rrmse__is_zero_for_perfect_simulation():
    # Docstring formula: the RMSE in the numerator is 0
    assert of.rrmse(E, E) == approx(0.0)


def test_rrmse__is_normalised_by_the_evaluation_mean():
    # Docstring formula with the roles swapped: the divisor is mean(S) = 4
    assert of.rrmse(S, E) == approx(math.sqrt(2.5) / 4)


def test_rrmse__does_not_depend_on_units():
    # Identity: RMSE and mean both scale with a positive factor, which cancels
    assert of.rrmse([1000 * x for x in E], [1000 * x for x in S]) == approx(
        math.sqrt(2.5) / 5
    )


# ----------------------------------------------------------- agreementindex


def test_agreementindex__hand_computed_value():
    # Docstring formula, mean_e = 5: |s - 5| + |e - 5| = 7, 1, 2, 4,
    # squares 49 + 1 + 4 + 16 = 70, so d = 1 - 10/70
    assert of.agreementindex(E, S) == approx(6 / 7)


def test_agreementindex__is_one_for_perfect_simulation():
    # Docstring formula: the numerator is 0
    assert of.agreementindex(E, E) == approx(1.0)


def test_agreementindex__is_zero_when_simulating_the_observed_mean():
    # Docstring formula: with s = mean_e numerator and denominator are equal
    assert of.agreementindex(E, [5, 5, 5, 5]) == approx(0.0)


def test_agreementindex__is_zero_for_mirrored_simulation():
    # Docstring formula: numerator 4 + 0 + 4 = 8, denominator 2^2 + 0 + 2^2 = 8
    assert of.agreementindex([1, 2, 3], [3, 2, 1]) == approx(0.0)


def test_agreementindex__stays_between_zero_and_one():
    # Identity (triangle inequality): |e - s| <= |s - mean_e| + |e - mean_e|,
    # so the fraction lies between 0 and 1 even for a very poor simulation
    assert 0.0 <= of.agreementindex(E, [500, -300, 0, 70]) <= 1.0


# --------------------------------------------------------------- covariance


def test_covariance__hand_computed_value():
    # Docstring formula, divisor N: 14 / 4
    assert of.covariance(E, S) == approx(3.5)


def test_covariance__with_itself_is_the_population_variance():
    # Identity: cov(e, e) = 1/N * sum((e - mean_e)^2) = 20 / 4
    assert of.covariance(E, E) == approx(5.0)


def test_covariance__is_negative_for_opposite_movement():
    # Docstring formula: (-1 * 1 + 0 + 1 * -1) / 3
    assert of.covariance([1, 2, 3], [3, 2, 1]) == approx(-2 / 3)


def test_covariance__is_zero_for_constant_simulation():
    # Docstring formula: every s - mean_s is 0
    assert of.covariance(E, [3, 3, 3, 3]) == approx(0.0)


def test_covariance__is_linear_in_the_simulation():
    # Identity: cov(e, 2s + 9) = 2 * cov(e, s) = 7
    assert of.covariance(E, [2 * x + 9 for x in S]) == approx(7.0)


# ----------------------------------------------------------- decomposed_mse


def test_decomposed_mse__hand_computed_value():
    # Docstring formula with variances 20/4 = 5 and 14/4 = 3.5:
    #   bias^2 = 1
    #   SDSD   = (sqrt(5) - sqrt(3.5))^2 = 8.5 - 2*sqrt(17.5)
    #   LCS    = 2*sqrt(17.5) * (1 - 3.5/sqrt(17.5)) = 2*sqrt(17.5) - 7
    # sum = 1 + 8.5 - 7
    assert of.decomposed_mse(E, S) == approx(2.5)


def test_decomposed_mse__is_zero_for_perfect_simulation():
    # Docstring formula: bias, SDSD and LCS are all 0
    assert of.decomposed_mse(E, E) == approx(0.0)


def test_decomposed_mse__constant_offset_leaves_only_the_squared_bias():
    # Docstring formula: SDSD = LCS = 0 and bias = -3
    assert of.decomposed_mse(E, [x + 3 for x in E]) == approx(9.0)


def test_decomposed_mse__spread_difference_leaves_only_sdsd():
    # Docstring formula: equal means, r = 1, sigma(e) = 1, sigma(s) = 3
    assert of.decomposed_mse([2, 4], [0, 6]) == approx(4.0)


def test_decomposed_mse__reordering_leaves_only_lcs():
    # Docstring formula: equal mean and sigma^2 = 1.25, r = 4/5,
    # LCS = 2 * 1.25 * (1 - 0.8)
    assert of.decomposed_mse([1, 2, 3, 4], [1, 3, 2, 4]) == approx(0.5)


def test_decomposed_mse__components_add_up_to_the_mse():
    # Kobayashi and Salam (2000): the three components sum to the MSE.
    # Differences 1.5, -2, 3, 0.5, -4: (2.25 + 4 + 9 + 0.25 + 16) / 5
    e = [3.5, 1, 9, 4, 2]
    s = [2, 3, 6, 3.5, 6]
    assert of.decomposed_mse(e, s) == approx(6.3)


# ---------------------------------------------------------------------- kge


def test_kge__is_one_for_perfect_simulation():
    # Gupta et al. (2009): r = alpha = beta = 1
    assert of.kge(E, E) == approx(1.0)


def test_kge__hand_computed_value():
    # Gupta et al. (2009): KGE = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)
    # e = 1..5 and s = 2p + 3 with p = 2, 1, 3, 4, 5:
    # r = (2 + 2 + 0 + 1 + 4) / 10 = 0.9, alpha = 2, beta = 9 / 3 = 3
    assert of.kge([1, 2, 3, 4, 5], [7, 5, 9, 11, 13]) == approx(1 - math.sqrt(5.01))


def test_kge__return_all_gives_kge_cc_alpha_beta():
    # Docstring output order, values as in the hand computation above:
    # alpha = sigma_s / sigma_e, beta = mean_s / mean_e (Gupta et al. 2009)
    result = of.kge([1, 2, 3, 4, 5], [7, 5, 9, 11, 13], return_all=True)
    assert list(result) == approx([1 - math.sqrt(5.01), 0.9, 2.0, 3.0])


def test_kge__correlation_error_only():
    # Gupta et al. (2009): a reordered series has alpha = beta = 1, here r = 4/5
    assert of.kge([1, 2, 3, 4], [1, 3, 2, 4]) == approx(0.8)


def test_kge__mean_error_only():
    # Gupta et al. (2009): s = e + 3 with mean_e = 3 gives r = alpha = 1, beta = 2
    assert of.kge([1, 2, 3, 4, 5], [4, 5, 6, 7, 8]) == approx(0.0)


def test_kge__doubled_simulation():
    # Gupta et al. (2009): s = 2e gives r = 1 and alpha = beta = 2
    assert of.kge(E, [2 * x for x in E]) == approx(1 - math.sqrt(2))


# ------------------------------------------------------- kge_non_parametric
# Pool et al. (2018): 1 - sqrt((beta-1)^2 + (alpha_NP-1)^2 + (r_S-1)^2) with
#   beta     = mean_s / mean_e
#   alpha_NP = 1 - 1/2 * sum(|sorted(s)_k / (n*mean_s) - sorted(e)_k / (n*mean_e)|)
#   r_S      = Spearman rank correlation


def test_kge_non_parametric__is_one_for_perfect_simulation():
    # Pool et al. (2018): all three components are 1
    assert of.kge_non_parametric([3, 1, 4, 2], [3, 1, 4, 2]) == approx(1.0)


def test_kge_non_parametric__doubled_simulation_is_a_pure_volume_error():
    # Pool et al. (2018): s = 2e keeps the ranks and the normalised flow duration
    # curve, so r_S = alpha_NP = 1 and beta = 2
    assert of.kge_non_parametric(E, [2 * x for x in E]) == approx(0.0)


def test_kge_non_parametric__reversed_order_is_a_pure_rank_error():
    # Pool et al. (2018): the same values in reverse give r_S = -1, others 1
    assert of.kge_non_parametric([1, 2, 3, 4], [4, 3, 2, 1]) == approx(-1.0)


def test_kge_non_parametric__hand_computed_value():
    # Pool et al. (2018), s = e^2: the ranks agree, so r_S = 1, and beta = 7.5/2.5.
    # Normalised curves 3,6,9,12 and 1,4,9,16 (all /30) differ by 2,2,0,4 (/30),
    # so alpha_NP = 1 - 1/2 * 8/30 = 13/15
    expected = 1 - math.sqrt((2 / 15) ** 2 + 2**2)
    assert of.kge_non_parametric([1, 2, 3, 4], [1, 4, 9, 16]) == approx(expected)


def test_kge_non_parametric__return_all_gives_kge_cc_alpha_beta():
    # Docstring output order with the components of Pool et al. (2018).
    # As above but the first two simulated values are swapped, so
    # r_S = 1 - 6 * (1 + 1) / (4 * 15) = 0.8, alpha_NP = 13/15, beta = 3
    result = of.kge_non_parametric([1, 2, 3, 4], [4, 1, 9, 16], return_all=True)
    expected = 1 - math.sqrt(0.2**2 + (2 / 15) ** 2 + 2**2)
    assert list(result) == approx([expected, 0.8, 13 / 15, 3.0])


def test_kge_non_parametric__tied_values_share_their_average_rank():
    # Spearman's r_S is Pearson's r of the ranks, where ties share the mean rank.
    # Ranks of e = 1, 2.5, 2.5, 4 and of s = 1, 3, 2, 4. Deviations
    # -1.5, 0, 0, 1.5 and -1.5, 0.5, -0.5, 1.5: r_S = 4.5 / sqrt(4.5 * 5)
    cc = of.kge_non_parametric([1, 2, 2, 3], [1, 3, 2, 4], return_all=True)[1]
    assert cc == approx(math.sqrt(0.9))


# ---------------------------------------------------------------------- rsr


def test_rsr__hand_computed_value():
    # Moriasi et al. (2007): sqrt(sum((e - s)^2)) / sqrt(sum((e - mean_e)^2))
    # = sqrt(10) / sqrt(20)
    assert of.rsr(E, S) == approx(math.sqrt(0.5))


def test_rsr__is_zero_for_perfect_simulation():
    # Moriasi et al. (2007): zero residuals give the optimal value 0
    assert of.rsr(E, E) == approx(0.0)


def test_rsr__is_one_when_simulating_the_observed_mean():
    # Moriasi et al. (2007): the residuals are then the deviations from the mean
    assert of.rsr(E, [5, 5, 5, 5]) == approx(1.0)


def test_rsr__can_exceed_one():
    # Moriasi et al. (2007): sqrt(4 + 0 + 4) / sqrt(1 + 0 + 1) = 2
    assert of.rsr([1, 2, 3], [3, 2, 1]) == approx(2.0)


def test_rsr__is_unchanged_by_common_scale_and_shift():
    # Identity: x -> 3x + 7 on both series multiplies both roots by 3
    e = [3 * x + 7 for x in E]
    s = [3 * x + 7 for x in S]
    assert of.rsr(e, s) == approx(math.sqrt(0.5))


# ------------------------------------------------------------- volume_error
# Arrays are used except in the list test, so that a problem with one input type
# does not hide the result of the formula.


def test_volume_error__accepts_python_lists():
    # Module docstring: "It takes Python-lists"; parameters are ":type: list".
    # Docstring formula: the numerator is 0 for a perfect simulation
    assert of.volume_error([2, 4, 6, 8], [2, 4, 6, 8]) == approx(0.0)


def test_volume_error__docstring_formula_divides_by_the_simulation_sum():
    # Docstring formula: sum(s - e) / sum(s) = -4 / 16
    assert of.volume_error(np.array(E), np.array(S)) == approx(-0.25)


def test_volume_error__is_zero_for_perfect_simulation():
    # Docstring formula: the numerator is 0
    assert of.volume_error(np.array(E), np.array(E)) == approx(0.0)


def test_volume_error__is_zero_when_only_the_timing_differs():
    # Docstring formula: equal totals give a numerator of 0
    assert of.volume_error(np.array(E), np.array([8, 2, 4, 6])) == approx(0.0)


def test_volume_error__sign_shows_over_and_underestimation():
    # Docstring formula, sign convention s - e with positive totals
    low, high = np.array([1, 2, 3]), np.array([2, 3, 4])
    assert of.volume_error(low, high) > 0
    assert of.volume_error(high, low) < 0


def test_volume_error__does_not_depend_on_units():
    # Identity: a common factor cancels in the ratio
    e, s = np.array(E), np.array(S)
    assert of.volume_error(1000 * e, 1000 * s) == approx(of.volume_error(e, s))
