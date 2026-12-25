"""Unit tests for spotpy.objectivefunctions.

Every expected value is derived by hand from the formula in the function's
docstring, from the paper that docstring cites, or from a mathematical
identity; the source is named in a comment in each test. No expected value was
obtained by running or reading the implementation. Where code and documentation
disagree, the test follows the documentation and is left to fail.

Notation follows the docstrings: e = evaluation, s = simulation, N = length.
Inputs are Python lists, as the module docstring specifies, except where noted.

Hand-computed quantities for the shared data set E, S:
    e - s         = [-1, 0, 1, 0, -5]        sum = -5, sum|.| = 7, sum(.^2) = 27
    mean(e) = 3,  mean(s) = 4,  sum(e) = 15,  sum(s) = 20
    e - mean(e)   = [-2, -1, 0, 1, 2]        sum of squares = 10
    s - mean(s)   = [-2, -2, -2, 0, 6]       sum of squares = 48
    sum((e - mean(e)) * (s - mean(s))) = 4 + 2 + 0 + 0 + 12 = 18
P is a reordering of E, so it has the same mean, spread and sorted values:
    sum((E - P)^2) = 4,  sum((E - mean) * (P - mean)) = 2 + 2 + 0 + 0 + 4 = 8
"""
from math import isfinite, sqrt

import numpy as np
import pytest

import spotpy.objectivefunctions as of

E = [1.0, 2.0, 3.0, 4.0, 5.0]
S = [2.0, 2.0, 2.0, 4.0, 10.0]
P = [2.0, 1.0, 4.0, 3.0, 5.0]


def approx(value):
    return pytest.approx(value, rel=1e-9, abs=1e-12)


def scaled(values, factor):
    return [factor * v for v in values]


def shifted(values, offset):
    return [v + offset for v in values]


# --------------------------------------------------------------------- bias


def test_bias__hand_computed_value():
    # Documented formula: (1/N) * sum(e - s) = -5 / 5
    assert of.bias(E, S) == approx(-1.0)


def test_bias__constant_offset_has_sign_of_e_minus_s():
    # Documented formula: every term is e - (e + 2.5) = -2.5
    assert of.bias(E, shifted(E, 2.5)) == approx(-2.5)
    assert of.bias(E, shifted(E, -2.5)) == approx(2.5)


def test_bias__errors_of_opposite_sign_cancel():
    # Documented formula: sum(e - s) = 0 because P is a reordering of E
    assert of.bias(E, P) == approx(0.0)


def test_bias__changes_sign_when_arguments_are_swapped():
    # Identity: sum(s - e) = -sum(e - s) = 5, divided by N = 5
    assert of.bias(S, E) == approx(1.0)


# -------------------------------------------------------------------- pbias


def test_pbias__hand_computed_value():
    # Documented formula: 100 * sum(e - s) / sum(e) = 100 * -5 / 15
    assert of.pbias(E, S) == approx(-100.0 / 3.0)


def test_pbias__half_the_observed_volume_gives_plus_50_percent():
    # Documented formula: 100 * (sum(e) - sum(e) / 2) / sum(e) = 50
    assert of.pbias(E, scaled(E, 0.5)) == approx(50.0)


def test_pbias__is_normalised_by_evaluation_not_simulation():
    # Documented formula with the roles swapped: 100 * 5 / 20
    assert of.pbias(S, E) == approx(25.0)


def test_pbias__is_zero_when_totals_match():
    # Documented formula: the numerator is 0 because P is a reordering of E
    assert of.pbias(E, P) == approx(0.0)


def test_pbias__does_not_depend_on_units():
    # Identity: a common factor cancels between numerator and denominator
    assert of.pbias(scaled(E, 7.0), scaled(S, 7.0)) == approx(-100.0 / 3.0)


# ----------------------------------------------------------- nashsutcliffe


def test_nashsutcliffe__perfect_simulation_is_one():
    # Documented formula: the numerator is 0, so NSE = 1 - 0
    assert of.nashsutcliffe(E, list(E)) == approx(1.0)


def test_nashsutcliffe__mean_of_observations_scores_zero():
    # Documented formula: with s = mean(e) numerator and denominator are equal
    assert of.nashsutcliffe(E, [3.0] * 5) == approx(0.0)


def test_nashsutcliffe__hand_computed_values():
    # Documented formula: 1 - 27 / 10 and 1 - 4 / 10
    assert of.nashsutcliffe(E, S) == approx(-1.7)
    assert of.nashsutcliffe(E, P) == approx(0.6)


def test_nashsutcliffe__denominator_uses_evaluation_spread():
    # Documented formula with the roles swapped: 1 - 27 / 48
    assert of.nashsutcliffe(S, E) == approx(0.4375)


def test_nashsutcliffe__is_invariant_under_common_linear_transform():
    # Identity: x -> 3x + 20 on both series multiplies both sums by 9
    e = shifted(scaled(E, 3.0), 20.0)
    s = shifted(scaled(S, 3.0), 20.0)
    assert of.nashsutcliffe(e, s) == approx(-1.7)


# -------------------------------------------------------- lognashsutcliffe


def test_lognashsutcliffe__perfect_simulation_is_one():
    # Documented formula: the numerator is 0, so the efficiency is 1
    assert of.lognashsutcliffe(E, list(E)) == approx(1.0)


def test_lognashsutcliffe__denominator_uses_log_of_the_mean_as_documented():
    # Documented formula: the denominator is sum((log(e) - log(mean(e)))^2),
    # i.e. the log of the mean, not the mean of the logs. (The docstring's
    # brackets are unbalanced and it ends in a stray "-1)*-1"; the term
    # log(\bar{e}) itself is explicit.) In log2 units, which cancel in the ratio:
    #   e = [1, 1, 4]: log(e) = [0, 0, 2], mean(e) = 2, log(mean(e)) = 1
    #   denominator = 1 + 1 + 1 = 3
    #   s = [2, 1, 4]: numerator = (0 - 1)^2 = 1
    # NSE = 1 - 1/3. (The mean of the logs would give 1 - 1/(8/3) = 0.625.)
    assert of.lognashsutcliffe([1.0, 1.0, 4.0], [2.0, 1.0, 4.0]) == approx(2.0 / 3.0)


def test_lognashsutcliffe__shortfall_is_proportional_to_squared_log_error():
    # Documented formula: 1 - NSE = sum((log e - log s)^2) / D, D depending on e
    # only. In log2 units the numerators are 1 for s1 and 1 + 1 + 1 = 3 for s2.
    e = [1.0, 1.0, 4.0]
    shortfall_1 = 1 - of.lognashsutcliffe(e, [2.0, 1.0, 4.0])
    shortfall_2 = 1 - of.lognashsutcliffe(e, [2.0, 0.5, 8.0])
    assert shortfall_1 > 0
    assert shortfall_2 / shortfall_1 == approx(3.0)


def test_lognashsutcliffe__does_not_depend_on_units():
    # Identity: log(c*e) - log(c*s) = log(e) - log(s), and
    # log(c*e) - log(c*mean(e)) = log(e) - log(mean(e))
    assert of.lognashsutcliffe(scaled(E, 10.0), scaled(S, 10.0)) == approx(
        of.lognashsutcliffe(E, S)
    )


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    # Docstring of epsilon: "Value which is added to simulation and evaluation
    # data", so epsilon = 1 must equal adding 1 to both series beforehand
    e, s = [0.0, 1.0, 3.0], [1.0, 0.0, 7.0]
    result = of.lognashsutcliffe(e, s, epsilon=1.0)
    assert isfinite(result)
    assert result == approx(of.lognashsutcliffe([1.0, 2.0, 4.0], [2.0, 1.0, 8.0]))


def test_lognashsutcliffe__epsilon_may_be_a_list():
    # Docstring of epsilon: type "float or list"; a list is added elementwise
    e, s = [0.0, 2.0, 4.0], [0.0, 1.0, 8.0]
    result = of.lognashsutcliffe(e, s, epsilon=[1.0, 0.0, 0.0])
    assert result == approx(of.lognashsutcliffe([1.0, 2.0, 4.0], [1.0, 1.0, 8.0]))


# ------------------------------------------------------------------- log_p
# The docstring gives only the name "Logarithmic probability distribution": no
# formula, distribution or scale. Absolute values therefore cannot be derived,
# and these tests check only what holds for the log-density of a zero-centred,
# symmetric, unimodal error distribution. E is fixed wherever values are
# compared, so any scale taken from the observations is the same on both sides.


def test_log_p__is_a_finite_number():
    # A density that is positive everywhere has a finite logarithm
    assert isfinite(of.log_p(E, S))


def test_log_p__is_largest_for_a_perfect_simulation():
    # Property: a zero-centred unimodal density is maximal at zero error
    best = of.log_p(E, list(E))
    for simulation in (S, P, shifted(E, 0.1), shifted(E, -0.1)):
        assert of.log_p(E, simulation) < best


def test_log_p__decreases_as_the_error_grows():
    # Property: a unimodal density falls with distance from its centre
    values = [of.log_p(E, shifted(E, d)) for d in (0.0, 0.5, 1.0, 2.0, 4.0)]
    assert all(a > b for a, b in zip(values, values[1:]))


def test_log_p__over_and_underestimation_count_equally():
    # Property: a symmetric density gives errors +d and -d the same probability
    assert of.log_p(E, shifted(E, 1.5)) == approx(of.log_p(E, shifted(E, -1.5)))


# -------------------------------------------------- correlationcoefficient


def test_correlationcoefficient__hand_computed_values():
    # Documented formula: 18 / sqrt(10 * 48) and 8 / sqrt(10 * 10)
    assert of.correlationcoefficient(E, S) == approx(18.0 / sqrt(480.0))
    assert of.correlationcoefficient(E, P) == approx(0.8)


def test_correlationcoefficient__increasing_line_gives_plus_one():
    # Identity: r = 1 for s = a + b*e with b > 0
    assert of.correlationcoefficient(E, shifted(scaled(E, 2.0), 7.0)) == approx(1.0)


def test_correlationcoefficient__decreasing_line_gives_minus_one():
    # Identity: r = -1 for s = a + b*e with b < 0
    assert of.correlationcoefficient(E, shifted(scaled(E, -0.5), 7.0)) == approx(-1.0)


def test_correlationcoefficient__is_zero_for_orthogonal_deviations():
    # Documented formula: deviations [-1, 0, 1] and [1/3, -2/3, 1/3] have
    # product sum -1/3 + 0 + 1/3 = 0
    assert of.correlationcoefficient([1.0, 2.0, 3.0], [1.0, 0.0, 1.0]) == approx(0.0)


def test_correlationcoefficient__is_symmetric():
    # Identity: the documented formula is unchanged when e and s are swapped
    assert of.correlationcoefficient(S, E) == approx(18.0 / sqrt(480.0))


# ---------------------------------------------------------------- rsquared


def test_rsquared__hand_computed_values():
    # Documented formula: (18 / sqrt(480))^2 = 324 / 480 and 0.8^2
    assert of.rsquared(E, S) == approx(0.675)
    assert of.rsquared(E, P) == approx(0.64)


def test_rsquared__is_one_for_any_exact_line_including_a_falling_one():
    # Identity: r = +1 or -1 for an exact line, and both square to 1
    assert of.rsquared(E, shifted(scaled(E, 3.0), -4.0)) == approx(1.0)
    assert of.rsquared(E, shifted(scaled(E, -3.0), 4.0)) == approx(1.0)


def test_rsquared__is_zero_for_orthogonal_deviations():
    # Documented formula: the product sum is 0, see the r test above
    assert of.rsquared([1.0, 2.0, 3.0], [1.0, 0.0, 1.0]) == approx(0.0)


def test_rsquared__ignores_offset_and_scale_of_the_simulation():
    # Identity: r^2 is invariant under s -> a + b*s for b != 0
    assert of.rsquared(E, shifted(scaled(S, -2.0), 100.0)) == approx(0.675)


# --------------------------------------------------------------------- mse


def test_mse__hand_computed_value():
    # Documented formula: 27 / 5
    assert of.mse(E, S) == approx(5.4)


def test_mse__perfect_simulation_is_zero():
    # Documented formula: every e - s is 0
    assert of.mse(E, list(E)) == approx(0.0)


def test_mse__constant_offset_gives_offset_squared():
    # Documented formula: every term is (-2.5)^2 = 6.25
    assert of.mse(E, shifted(E, 2.5)) == approx(6.25)


def test_mse__scales_with_the_square_of_the_units():
    # Identity: (3e - 3s)^2 = 9 (e - s)^2, so 9 * 5.4
    assert of.mse(scaled(E, 3.0), scaled(S, 3.0)) == approx(48.6)


# -------------------------------------------------------------------- rmse


def test_rmse__hand_computed_value():
    # Documented formula: sqrt(27 / 5)
    assert of.rmse(E, S) == approx(sqrt(5.4))


def test_rmse__perfect_simulation_is_zero():
    # Documented formula: every e - s is 0
    assert of.rmse(E, list(E)) == approx(0.0)


def test_rmse__constant_offset_gives_its_absolute_value():
    # Documented formula: sqrt((+-2.5)^2) = 2.5
    assert of.rmse(E, shifted(E, 2.5)) == approx(2.5)
    assert of.rmse(E, shifted(E, -2.5)) == approx(2.5)


def test_rmse__scales_linearly_with_the_units():
    # Identity: sqrt(9 * MSE) = 3 * sqrt(MSE)
    assert of.rmse(scaled(E, 3.0), scaled(S, 3.0)) == approx(3.0 * sqrt(5.4))


# --------------------------------------------------------------------- mae


def test_mae__hand_computed_value():
    # Documented formula: 7 / 5
    assert of.mae(E, S) == approx(1.4)


def test_mae__perfect_simulation_is_zero():
    # Documented formula: every e - s is 0
    assert of.mae(E, list(E)) == approx(0.0)


def test_mae__errors_of_opposite_sign_do_not_cancel():
    # Documented formula: |E - P| = [1, 1, 1, 1, 0], sum 4, although sum(e-s) = 0
    assert of.mae(E, P) == approx(0.8)


def test_mae__is_symmetric():
    # Identity: |e - s| = |s - e|
    assert of.mae(S, E) == approx(1.4)


# ------------------------------------------------------------------- rrmse


def test_rrmse__hand_computed_value():
    # Documented formula: sqrt(27 / 5) / mean(e) = sqrt(5.4) / 3
    assert of.rrmse(E, S) == approx(sqrt(5.4) / 3.0)


def test_rrmse__is_normalised_by_evaluation_mean():
    # Documented formula with the roles swapped: sqrt(5.4) / 4
    assert of.rrmse(S, E) == approx(sqrt(5.4) / 4.0)


def test_rrmse__offset_equal_to_the_mean_gives_one():
    # Documented formula: RMSE = 3 and mean(e) = 3
    assert of.rrmse(E, shifted(E, 3.0)) == approx(1.0)


def test_rrmse__does_not_depend_on_units():
    # Identity: a common positive factor cancels
    assert of.rrmse(scaled(E, 7.0), scaled(S, 7.0)) == approx(sqrt(5.4) / 3.0)


# ---------------------------------------------------------- agreementindex


def test_agreementindex__perfect_simulation_is_one():
    # Documented formula: the numerator is 0
    assert of.agreementindex(E, list(E)) == approx(1.0)


def test_agreementindex__hand_computed_value():
    # Documented formula: |s - 3| = [1, 1, 1, 1, 7], |e - 3| = [2, 1, 0, 1, 2],
    # sums [3, 2, 1, 2, 9], squares 9 + 4 + 1 + 4 + 81 = 99; d = 1 - 27/99
    assert of.agreementindex(E, S) == approx(8.0 / 11.0)


def test_agreementindex__mean_of_observations_scores_zero():
    # Documented formula: with s = mean(e) both sums equal sum((e - mean(e))^2)
    assert of.agreementindex(E, [3.0] * 5) == approx(0.0)


def test_agreementindex__mirrored_simulation_scores_zero():
    # Documented formula: s = 6 - e gives e - s = 2(e - 3), so the numerator is
    # 4 * 10 = 40; |s - 3| = |e - 3|, so the denominator is also 40
    assert of.agreementindex(E, [5.0, 4.0, 3.0, 2.0, 1.0]) == approx(0.0)


def test_agreementindex__deviations_are_from_the_evaluation_mean():
    # Documented formula: e = [0, 2], s = [2, 6]: numerator 4 + 16 = 20;
    # mean(e) = 1: |s - 1| = [1, 5], |e - 1| = [1, 1], squares 4 + 36 = 40;
    # d = 1 - 20/40. (Deviations from mean(s) = 4 would give 1 - 20/52.)
    assert of.agreementindex([0.0, 2.0], [2.0, 6.0]) == approx(0.5)
    # Skewed e = [0, 0, 3] (mean 1, median 0), s = [2, 0, 4]: numerator
    # 4 + 0 + 1 = 5; |s - 1| = [1, 1, 3], |e - 1| = [1, 1, 2], sums [2, 2, 5],
    # squares 4 + 4 + 25 = 33; d = 1 - 5/33
    assert of.agreementindex([0.0, 0.0, 3.0], [2.0, 0.0, 4.0]) == approx(28.0 / 33.0)


# -------------------------------------------------------------- covariance


def test_covariance__hand_computed_value_divides_by_n():
    # Documented formula: 18 / 5 (dividing by N - 1 would give 4.5)
    assert of.covariance(E, S) == approx(3.6)


def test_covariance__of_a_series_with_itself_is_its_variance():
    # Identity: cov(e, e) = (1/N) * sum((e - mean(e))^2) = 10 / 5
    assert of.covariance(E, list(E)) == approx(2.0)


def test_covariance__is_negative_for_opposing_series():
    # Documented formula: s = 6 - e has deviations of opposite sign: -10 / 5
    assert of.covariance(E, [5.0, 4.0, 3.0, 2.0, 1.0]) == approx(-2.0)


def test_covariance__ignores_offsets_and_is_bilinear():
    # Identity: cov(2e + 10, 3s - 7) = 6 * cov(e, s) = 6 * 3.6
    e = shifted(scaled(E, 2.0), 10.0)
    s = shifted(scaled(S, 3.0), -7.0)
    assert of.covariance(e, s) == approx(21.6)


# ---------------------------------------------------------- decomposed_mse


def test_decomposed_mse__equals_the_mse():
    # Kobayashi and Salam (2000): SB + SDSD + LCS is an exact decomposition of
    # the MSE (with sigma dividing by N), here 27 / 5
    assert of.decomposed_mse(E, S) == approx(5.4)


def test_decomposed_mse__squared_bias_term_only():
    # Documented formula: s = e + 3 has equal sigmas and r = 1, leaving (-3)^2
    assert of.decomposed_mse(E, shifted(E, 3.0)) == approx(9.0)


def test_decomposed_mse__sdsd_term_only():
    # Documented formula: s = 3 + 2(e - 3) has equal means and r = 1, leaving
    # (sqrt(2) - 2*sqrt(2))^2 = 2
    assert of.decomposed_mse(E, [-1.0, 1.0, 3.0, 5.0, 7.0]) == approx(2.0)


def test_decomposed_mse__lcs_term_only():
    # Documented formula: P has the mean and sigma of E, leaving
    # 2 * sqrt(2) * sqrt(2) * (1 - 0.8) = 0.8
    assert of.decomposed_mse(E, P) == approx(0.8)


def test_decomposed_mse__perfect_simulation_is_zero():
    # Documented formula: all three terms are 0
    assert of.decomposed_mse(E, list(E)) == approx(0.0)


# --------------------------------------------------------------------- kge
# Gupta et al. (2009): KGE = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2)
# with alpha = sigma_s / sigma_e and beta = mean_s / mean_e.


def test_kge__perfect_simulation_is_one():
    # Gupta et al. (2009): r = alpha = beta = 1
    assert of.kge(E, list(E)) == approx(1.0)


def test_kge__correlation_term_only():
    # Gupta et al. (2009): P gives alpha = beta = 1, r = 0.8, so KGE = 1 - 0.2
    assert of.kge(E, P) == approx(0.8)


def test_kge__variability_term_only():
    # Gupta et al. (2009): s = 3 + 2(e - 3) gives r = beta = 1, alpha = 2, so
    # KGE = 1 - 1 (the inverted ratio 1/2 would give 0.5)
    assert of.kge(E, [-1.0, 1.0, 3.0, 5.0, 7.0]) == approx(0.0)


def test_kge__bias_term_only():
    # Gupta et al. (2009): s = e + 3 gives r = alpha = 1, beta = 6/3 = 2, so
    # KGE = 1 - 1 (the inverted ratio 1/2 would give 0.5)
    assert of.kge(E, shifted(E, 3.0)) == approx(0.0)


def test_kge__doubled_simulation_combines_two_terms():
    # Gupta et al. (2009): s = 2e gives r = 1 and alpha = beta = 2
    assert of.kge(E, scaled(E, 2.0)) == approx(1.0 - sqrt(2.0))


def test_kge__mirrored_simulation_is_minus_one():
    # Gupta et al. (2009): s = 6 - e gives r = -1 and alpha = beta = 1
    assert of.kge(E, [5.0, 4.0, 3.0, 2.0, 1.0]) == approx(-1.0)


def test_kge__return_all_gives_kge_cc_alpha_beta():
    # Docstring: output kge, optional output cc, alpha, beta. By Gupta et al.
    # (2009): r = 18/sqrt(480), alpha = sqrt(48/10), beta = 4/3
    r, alpha, beta = 18.0 / sqrt(480.0), sqrt(4.8), 4.0 / 3.0
    expected = 1.0 - sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    result = of.kge(E, S, return_all=True)
    assert len(result) == 4
    assert list(result) == approx([expected, r, alpha, beta])


# ------------------------------------------------------ kge_non_parametric
# Pool et al. (2018): R_NP = 1 - sqrt((beta - 1)^2 + (alpha_NP - 1)^2
# + (r_s - 1)^2) with beta = mean_s / mean_e, r_s the Spearman rank correlation
# and alpha_NP = 1 - 1/2 * sum_k |s_(k) / (n * mean_s) - e_(k) / (n * mean_e)|
# over the sorted series (the normalised flow-duration curves).


def test_kge_non_parametric__perfect_simulation_is_one():
    # Pool et al. (2018): all three components are 1
    assert of.kge_non_parametric(E, list(E)) == approx(1.0)


def test_kge_non_parametric__rank_correlation_term_only():
    # Pool et al. (2018): P has the mean and sorted values of E. Spearman:
    # r_s = 1 - 6 * sum(d^2) / (n(n^2 - 1)) = 1 - 6 * 4 / 120 = 0.8
    assert of.kge_non_parametric(E, P) == approx(0.8)


def test_kge_non_parametric__bias_term_only():
    # Pool et al. (2018): s = 2e leaves ranks and the normalised curve
    # unchanged, beta = 2, so R_NP = 1 - 1
    assert of.kge_non_parametric(E, scaled(E, 2.0)) == approx(0.0)


def test_kge_non_parametric__flow_duration_curve_term_only():
    # Pool et al. (2018): e/10 = [.1, .2, .3, .4], s/10 = [.05, .15, .3, .5],
    # sum|diff| = .05 + .05 + 0 + .1 = .2, alpha_NP = 0.9, beta = r_s = 1
    e, s = [1.0, 2.0, 3.0, 4.0], [0.5, 1.5, 3.0, 5.0]
    assert of.kge_non_parametric(e, s) == approx(0.9)


def test_kge_non_parametric__combines_all_three_terms_for_skewed_data():
    # Pool et al. (2018): e = [1, 2, 7], e/10 = [.1, .2, .7]; sorted s/5 =
    # [.1, .3, .6], sum|diff| = .2, alpha_NP = 0.9; beta = 5/10 = 0.5; ranks of
    # s = [2, 1, 3], sum(d^2) = 2, r_s = 1 - 12/24 = 0.5;
    # R_NP = 1 - sqrt(.25 + .01 + .25)
    e, s = [1.0, 2.0, 7.0], [1.5, 0.5, 3.0]
    assert of.kge_non_parametric(e, s) == approx(1.0 - sqrt(0.51))


def test_kge_non_parametric__return_all_gives_kge_cc_alpha_beta():
    # Docstring: output kge, optional output cc, alpha, beta. By Pool et al.
    # (2018): sorted s/20 = [.05, .15, .3, .5] so alpha_NP = 0.9 as above;
    # ranks of s = [2, 1, 4, 3], sum(d^2) = 4, r_s = 1 - 24/60 = 0.6; beta = 2
    e, s = [1.0, 2.0, 3.0, 4.0], [3.0, 1.0, 10.0, 6.0]
    result = of.kge_non_parametric(e, s, return_all=True)
    assert len(result) == 4
    assert list(result) == approx([1.0 - sqrt(1.17), 0.6, 0.9, 2.0])


def test_kge_non_parametric__correlation_is_by_rank_not_by_value():
    # Spearman's definition: any strictly increasing map keeps the ranks, so
    # r_s = 1 for s = e^3 (the Pearson coefficient would be below 1)
    result = of.kge_non_parametric(E, [v**3 for v in E], return_all=True)
    assert result[1] == approx(1.0)


def test_kge_non_parametric__tied_values_share_their_average_rank():
    # Spearman's r_s is the Pearson correlation of the ranks, ties taking their
    # average rank: ranks of e = [1, 2, 3, 4], of s = [1.5, 1.5, 3.5, 3.5],
    # r_s = 4 / sqrt(5 * 4) = 2 / sqrt(5). Identity: reordering the (e, s) pairs
    # cannot change a correlation, so the reversed series give the same value.
    e, s = [1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 2.0, 2.0]
    forward = of.kge_non_parametric(e, s, return_all=True)[1]
    backward = of.kge_non_parametric(e[::-1], s[::-1], return_all=True)[1]
    assert [forward, backward] == approx([2.0 / sqrt(5.0)] * 2)


# --------------------------------------------------------------------- rsr
# Moriasi et al. (2007): RSR = RMSE / STDEV_obs
#                            = sqrt(sum((e - s)^2)) / sqrt(sum((e - mean(e))^2))


def test_rsr__hand_computed_value():
    # Moriasi et al. (2007): sqrt(27) / sqrt(10)
    assert of.rsr(E, S) == approx(sqrt(2.7))


def test_rsr__perfect_simulation_is_zero():
    # Moriasi et al. (2007): RSR is 0 for a perfect simulation
    assert of.rsr(E, list(E)) == approx(0.0)


def test_rsr__mean_of_observations_scores_one():
    # Moriasi et al. (2007): with s = mean(e) both sums are equal
    assert of.rsr(E, [3.0] * 5) == approx(1.0)


def test_rsr__is_normalised_by_evaluation_spread():
    # Moriasi et al. (2007) with the roles swapped: sqrt(27 / 48) = 0.75
    assert of.rsr(S, E) == approx(0.75)


def test_rsr__is_invariant_under_common_linear_transform():
    # Identity: x -> 3x + 20 on both series multiplies both sums by 9
    e = shifted(scaled(E, 3.0), 20.0)
    s = shifted(scaled(S, 3.0), 20.0)
    assert of.rsr(e, s) == approx(sqrt(2.7))


# ------------------------------------------------------------ volume_error
# The first test passes lists, the documented input type. The others pass numpy
# arrays, so that a problem with list input cannot hide what they check.


def test_volume_error__accepts_lists_as_documented():
    # Docstring: both arguments have type list. Documented formula: the
    # numerator sum(s - e) is 0 because P is a reordering of E
    assert of.volume_error(E, P) == approx(0.0)


def test_volume_error__is_normalised_by_simulation_as_documented():
    # Documented formula: sum(s - e) / sum(s) = 5 / 20
    # (dividing by sum(e) instead would give 5 / 15)
    assert of.volume_error(np.array(E), np.array(S)) == approx(0.25)


def test_volume_error__is_zero_when_totals_match():
    # Documented formula: the numerator is 0 because P is a reordering of E
    assert of.volume_error(np.array(E), np.array(P)) == approx(0.0)


def test_volume_error__sign_shows_over_or_underestimation():
    # Documented formula: the numerator is sum(s - e) and both totals are > 0
    e = np.array(E)
    assert of.volume_error(e, 1.5 * e) > 0
    assert of.volume_error(e, 0.5 * e) < 0


def test_volume_error__does_not_depend_on_units():
    # Identity: a common factor cancels between numerator and denominator
    e, s = np.array(E), np.array(S)
    assert of.volume_error(7.0 * e, 7.0 * s) == approx(of.volume_error(e, s))
