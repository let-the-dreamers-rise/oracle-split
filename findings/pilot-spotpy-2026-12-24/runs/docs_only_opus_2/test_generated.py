"""Tests for spotpy.objectivefunctions, written from SPEC.md only.

Every expected value is worked out by hand from the formula in the docstring,
from the paper the docstring cites, or from a mathematical identity. None was
obtained by running the library.

Most value tests share one small data set (observations e, simulation s):

    e       = 1  2  3  4 10      sum 20, mean 4
    s       = 3  1  3  2  6      sum 15, mean 3
    e - s   = -2 1  0  2  4      sum 5, sum |.| 9, sum of squares 25
    e - 4   = -3 -2 -1 0  6      sum of squares 50
    s - 3   = 0 -2  0 -1  3      sum of squares 14
    sum (e - 4)(s - 3) = 0 + 4 + 0 + 0 + 18 = 22

Formulas taken from the cited papers, where the docstring gives none:

* kge, Gupta et al. (2009):
    KGE = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2),
    alpha = sigma_s / sigma_e, beta = mean_s / mean_e, r = Pearson correlation.
* kge_non_parametric, Pool et al. (2018): the same distance, with
    r = Spearman rank correlation, beta = mean_s / mean_e and
    alpha = 1 - 1/2 * sum_k | s_(k) / (n mean_s) - e_(k) / (n mean_e) |,
    where x_(k) is the k-th largest value of x.
* rsr, Moriasi et al. (2007):
    RSR = sqrt(sum (e - s)^2) / sqrt(sum (e - mean_e)^2).

log_p has no value test: its docstring gives no formula and cites no paper.
"""
import math

import numpy as np
import pytest

import spotpy.objectivefunctions as of


def obs():
    return [1, 2, 3, 4, 10]


def sim():
    return [3, 1, 3, 2, 6]


def approx(value):
    return pytest.approx(value, rel=1e-9, abs=1e-9)


# --------------------------------------------------------------------------
# agreementindex: d = 1 - sum (e-s)^2 / sum (|s - mean_e| + |e - mean_e|)^2
# --------------------------------------------------------------------------


def test_agreementindex__perfect_fit_is_one():
    assert of.agreementindex(obs(), obs()) == approx(1.0)


def test_agreementindex__hand_computed_value():
    # |s-4| = 1 3 1 2 2 and |e-4| = 3 2 1 0 6, so the sums are 4 5 2 2 8 and
    # the denominator is 16 + 25 + 4 + 4 + 64 = 113.
    assert of.agreementindex(obs(), sim()) == approx(1 - 25 / 113)


def test_agreementindex__simulation_constant_at_observed_mean_is_zero():
    # |s - mean_e| vanishes, so numerator and denominator are equal.
    assert of.agreementindex(obs(), [4, 4, 4, 4, 4]) == approx(0.0)


def test_agreementindex__simulation_mirrored_about_observed_mean_is_zero():
    # s = 2 * mean_e - e: (e - s)^2 = (2|e - mean_e|)^2 = denominator term.
    assert of.agreementindex([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == approx(0.0)


def test_agreementindex__both_deviations_are_taken_from_the_observed_mean():
    # e = 1 2 3 (mean 2), s = 3 4 5 (mean 4): numerator 3 * 4 = 12,
    # denominator (1+1)^2 + (2+0)^2 + (3+1)^2 = 24.
    assert of.agreementindex([1, 2, 3], [3, 4, 5]) == approx(0.5)


def test_agreementindex__swapping_the_arguments_changes_the_reference_mean():
    # With s as observations the reference mean is 3:
    # |e-3| = 2 1 0 1 7 and |s-3| = 0 2 0 1 3, sums 2 3 0 2 10, squares 117.
    assert of.agreementindex(sim(), obs()) == approx(1 - 25 / 117)


def test_agreementindex__unchanged_by_common_scale_and_offset():
    e = [2.5 * x + 7 for x in obs()]
    s = [2.5 * x + 7 for x in sim()]
    assert of.agreementindex(e, s) == approx(1 - 25 / 113)


# --------------------------------------------------------------------------
# bias: 1/N * sum (e - s)
# --------------------------------------------------------------------------


def test_bias__perfect_fit_is_zero():
    assert of.bias(obs(), obs()) == approx(0.0)


def test_bias__hand_computed_value():
    assert of.bias(obs(), sim()) == approx(1.0)


def test_bias__is_negative_when_the_simulation_is_too_high():
    # Documented sign is evaluation minus simulation.
    assert of.bias([1, 2, 3], [3, 4, 5]) == approx(-2.0)


def test_bias__swapping_the_arguments_flips_the_sign():
    assert of.bias(sim(), obs()) == approx(-1.0)


def test_bias__errors_of_opposite_sign_cancel():
    assert of.bias([1, 2, 3, 4], [2, 1, 4, 3]) == approx(0.0)


def test_bias__scales_linearly_with_the_data():
    e = [-3 * x for x in obs()]
    s = [-3 * x for x in sim()]
    assert of.bias(e, s) == approx(-3.0)


# --------------------------------------------------------------------------
# correlationcoefficient: Pearson r
# --------------------------------------------------------------------------


def test_correlationcoefficient__hand_computed_value():
    assert of.correlationcoefficient(obs(), sim()) == approx(22 / math.sqrt(50 * 14))


def test_correlationcoefficient__hand_computed_value_for_swapped_neighbours():
    # Deviations -2 -1 0 1 2 and -1 -2 1 0 2: products sum to 8, squares to 10.
    assert of.correlationcoefficient([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == approx(0.8)


def test_correlationcoefficient__increasing_linear_relation_is_one():
    assert of.correlationcoefficient(obs(), [3 * x + 5 for x in obs()]) == approx(1.0)


def test_correlationcoefficient__decreasing_linear_relation_is_minus_one():
    s = [-0.5 * x + 2 for x in obs()]
    assert of.correlationcoefficient(obs(), s) == approx(-1.0)


def test_correlationcoefficient__orthogonal_deviations_give_zero():
    # Deviations -1 0 1 and 1 -2 1: products -1 + 0 + 1 = 0.
    assert of.correlationcoefficient([1, 2, 3], [3, 0, 3]) == approx(0.0)


def test_correlationcoefficient__is_symmetric_in_its_arguments():
    assert of.correlationcoefficient(sim(), obs()) == approx(22 / math.sqrt(50 * 14))


def test_correlationcoefficient__unchanged_by_scale_and_offset_of_simulation():
    s = [4 * x - 11 for x in sim()]
    assert of.correlationcoefficient(obs(), s) == approx(22 / math.sqrt(50 * 14))


# --------------------------------------------------------------------------
# covariance: 1/N * sum (e - mean_e)(s - mean_s)
# --------------------------------------------------------------------------


def test_covariance__hand_computed_value():
    assert of.covariance(obs(), sim()) == approx(22 / 5)


def test_covariance__divides_by_n_not_n_minus_one():
    # Deviations -1 and 1 against -2 and 2: (2 + 2) / 2 = 2 (N - 1 gives 4).
    assert of.covariance([0, 2], [0, 4]) == approx(2.0)


def test_covariance__of_a_series_with_itself_is_its_population_variance():
    assert of.covariance(obs(), obs()) == approx(50 / 5)


def test_covariance__is_symmetric_in_its_arguments():
    assert of.covariance(sim(), obs()) == approx(22 / 5)


def test_covariance__is_negative_for_opposed_series():
    # Deviations -2 -1 0 1 2 against 2 1 0 -1 -2: -10 / 5.
    assert of.covariance([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == approx(-2.0)


def test_covariance__constant_simulation_gives_zero():
    assert of.covariance(obs(), [7, 7, 7, 7, 7]) == approx(0.0)


def test_covariance__ignores_offsets_and_scales_bilinearly():
    e = [2 * x + 100 for x in obs()]
    s = [-3 * x - 50 for x in sim()]
    assert of.covariance(e, s) == approx(-6 * 22 / 5)


# --------------------------------------------------------------------------
# decomposed_mse: bias^2 + (sigma_e - sigma_s)^2 + 2 sigma_e sigma_s (1 - r)
# With population standard deviations this sum is algebraically the MSE.
# --------------------------------------------------------------------------


def test_decomposed_mse__perfect_fit_is_zero():
    assert of.decomposed_mse(obs(), obs()) == approx(0.0)


def test_decomposed_mse__hand_computed_value():
    # bias^2 = 1; sigma_e^2 = 10, sigma_s^2 = 2.8, covariance = 4.4, hence
    # SDSD + LCS = 10 + 2.8 - 2 * 4.4 = 4.
    assert of.decomposed_mse(obs(), sim()) == approx(5.0)


def test_decomposed_mse__constant_offset_leaves_only_the_squared_bias():
    assert of.decomposed_mse(obs(), [x + 3 for x in obs()]) == approx(9.0)


def test_decomposed_mse__pure_spread_error_leaves_only_sdsd():
    # s = 3 + 3 (e - 3): same mean, r = 1, sigma_s = 3 sigma_e, sigma_e^2 = 2,
    # so SDSD = (2 sigma_e)^2 = 8.
    assert of.decomposed_mse([1, 2, 3, 4, 5], [-3, 0, 3, 6, 9]) == approx(8.0)


def test_decomposed_mse__reversed_series_leaves_only_lcs():
    # Same mean and sigma, r = -1: LCS = 2 * sigma^2 * 2 = 4 * 2 = 8.
    assert of.decomposed_mse([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == approx(8.0)


def test_decomposed_mse__equals_mse():
    e = [0.3, 2.7, 1.1, 8.4, 5.5, 3.2]
    s = [1.9, 2.2, 0.4, 6.0, 7.3, 3.3]
    assert of.decomposed_mse(e, s) == approx(of.mse(e, s))


def test_decomposed_mse__is_symmetric_in_its_arguments():
    assert of.decomposed_mse(sim(), obs()) == approx(5.0)


# --------------------------------------------------------------------------
# kge: Gupta et al. (2009)
# --------------------------------------------------------------------------


def test_kge__perfect_fit_is_one():
    assert of.kge(obs(), obs()) == approx(1.0)


def test_kge__hand_computed_value_with_all_three_errors():
    r = 22 / math.sqrt(50 * 14)
    alpha = math.sqrt(14 / 50)
    beta = 3 / 4
    expected = 1 - math.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    assert of.kge(obs(), sim()) == approx(expected)


def test_kge__constant_offset_acts_through_beta_only():
    # Mean 4 becomes 5: beta = 1.25, r = alpha = 1.
    assert of.kge(obs(), [x + 1 for x in obs()]) == approx(0.75)


def test_kge__spread_error_acts_through_alpha_only():
    # s = 3 + 3 (e - 3): alpha = 3, r = beta = 1, so KGE = 1 - 2.
    assert of.kge([1, 2, 3, 4, 5], [-3, 0, 3, 6, 9]) == approx(-1.0)


def test_kge__reversed_series_acts_through_correlation_only():
    # r = -1, alpha = beta = 1, so KGE = 1 - 2.
    assert of.kge([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == approx(-1.0)


def test_kge__doubled_simulation():
    # r = 1, alpha = beta = 2.
    assert of.kge(obs(), [2 * x for x in obs()]) == approx(1 - math.sqrt(2))


def test_kge__ratios_are_simulation_over_observation():
    # Halved simulation: alpha = beta = 1/2 (the inverse ratios would be 2).
    s = [x / 2 for x in obs()]
    assert of.kge(obs(), s) == approx(1 - math.sqrt(0.5))


def test_kge__return_all_gives_kge_correlation_alpha_beta():
    # Order as listed in the docstring: kge, cc, alpha, beta.
    r = 22 / math.sqrt(50 * 14)
    alpha = math.sqrt(14 / 50)
    beta = 3 / 4
    result = of.kge(obs(), sim(), return_all=True)
    assert len(result) == 4
    assert result[0] == approx(
        1 - math.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    )
    assert result[1] == approx(r)
    assert result[2] == approx(alpha)
    assert result[3] == approx(beta)


def test_kge__default_returns_a_single_number():
    assert np.ndim(of.kge(obs(), sim())) == 0


# --------------------------------------------------------------------------
# kge_non_parametric: Pool et al. (2018)
# --------------------------------------------------------------------------


def np_obs():
    return [10, 1, 4, 2, 3]


def np_sim():
    # Paired with np_obs. Ranks of e: 5 1 4 2 3, ranks of s: 5 3 2 1 4,
    # sum d^2 = 0 + 4 + 4 + 1 + 1 = 10, r_s = 1 - 6 * 10 / (5 * 24) = 0.5.
    # Sorted shares: e .05 .10 .15 .20 .50, s .05 .10 .15 .30 .40,
    # sum |diff| = 0.2, alpha = 0.9. Means 4 and 8, beta = 2.
    return [16, 6, 4, 2, 12]


def test_kge_non_parametric__perfect_fit_is_one():
    assert of.kge_non_parametric(np_obs(), np_obs()) == approx(1.0)


def test_kge_non_parametric__hand_computed_value_with_all_three_errors():
    expected = 1 - math.sqrt(0.5**2 + 0.1**2 + 1.0**2)
    assert of.kge_non_parametric(np_obs(), np_sim()) == approx(expected)


def test_kge_non_parametric__scaled_simulation_acts_through_beta_only():
    # Ranks and normalised flow-duration curve do not change: 1 - |1.5 - 1|.
    s = [1.5 * x for x in np_obs()]
    assert of.kge_non_parametric(np_obs(), s) == approx(0.5)


def test_kge_non_parametric__same_values_in_another_order_give_spearman():
    # Same values, so alpha = beta = 1. sum d^2 = 4, r_s = 1 - 24 / 120 = 0.8.
    result = of.kge_non_parametric([1, 2, 3, 4, 5], [2, 1, 4, 3, 5])
    assert result == approx(0.8)


def test_kge_non_parametric__reversed_order_is_minus_one():
    assert of.kge_non_parametric([1, 2, 3, 4], [4, 3, 2, 1]) == approx(-1.0)


def test_kge_non_parametric__monotone_but_nonlinear_simulation():
    # Equal ranks, so r_s = 1. Shares e .1 .2 .3 .4 and
    # s .0625 .125 .1875 .625: sum |diff| = 0.45, alpha = 0.775; beta = 1.6.
    result = of.kge_non_parametric([1, 2, 3, 4], [1, 2, 3, 10])
    assert result == approx(1 - math.sqrt(0.225**2 + 0.6**2))


def test_kge_non_parametric__zero_flow_is_handled_by_the_formula():
    # Shares e 0 .1 .2 .3 .4 and s 0 .05 .1 .15 .7: sum |diff| = 0.6,
    # alpha = 0.7; beta = 2; r_s = 1.
    result = of.kge_non_parametric([0, 1, 2, 3, 4], [0, 1, 2, 3, 14])
    assert result == approx(1 - math.sqrt(0.3**2 + 1.0**2))


def test_kge_non_parametric__scaled_simulation_with_tied_values():
    # Ties fall on the same time steps in both series, so r_s = 1 whatever
    # rule is used for ties; alpha = 1 and beta = 2.
    e = [3, 1, 1, 5, 3, 0, 0]
    assert of.kge_non_parametric(e, [2 * x for x in e]) == approx(0.0)


def test_kge_non_parametric__time_order_of_the_pairs_does_not_matter():
    # Every term of the formula depends on the set of (e, s) pairs only,
    # also when values are tied.
    e = [0, 0, 0, 2, 5, 1]
    s = [1, 3, 2, 4, 9, 2]
    order = [2, 4, 1, 5, 0, 3]
    first = of.kge_non_parametric(e, s)
    second = of.kge_non_parametric([e[i] for i in order], [s[i] for i in order])
    assert second == approx(first)


def test_kge_non_parametric__return_all_gives_kge_spearman_and_mean_ratio():
    # alpha (index 2) is not checked here: the docstring calls it the ratio of
    # the standard deviations, the cited paper defines it by the flow-duration
    # curve, and the two differ for this data.
    result = of.kge_non_parametric(np_obs(), np_sim(), return_all=True)
    assert len(result) == 4
    assert result[0] == approx(1 - math.sqrt(0.5**2 + 0.1**2 + 1.0**2))
    assert result[1] == approx(0.5)
    assert result[3] == approx(2.0)


def test_kge_non_parametric__return_all_alpha_is_one_for_reordered_values():
    # Same values in another order: alpha is 1 under both definitions.
    result = of.kge_non_parametric([1, 2, 3, 4, 5], [2, 1, 4, 3, 5], return_all=True)
    assert result[2] == approx(1.0)


# --------------------------------------------------------------------------
# log_p: the docstring gives no formula and no reference, only a float return.
# No value is tested.
# --------------------------------------------------------------------------


def test_log_p__returns_a_single_float():
    result = of.log_p([1.0, 2.0, 3.0, 4.0, 10.0], [3.0, 1.0, 3.0, 2.0, 6.0])
    assert isinstance(result, (float, np.floating))


def test_log_p__accepts_the_documented_argument_names():
    e = [1.0, 2.0, 3.0, 4.0, 10.0]
    s = [3.0, 1.0, 3.0, 2.0, 6.0]
    by_name = of.log_p(simulation=s, evaluation=e)
    assert by_name == pytest.approx(of.log_p(e, s), nan_ok=True)


# --------------------------------------------------------------------------
# lognashsutcliffe: 1 - sum (log e - log s)^2 / sum (log e - log mean_e)^2
#
# The documented formula has unbalanced brackets and a stray "-1)*-1". It is
# read as 1 - ratio, which is also what (ratio - 1) * -1 gives. The denominator
# is documented with log(mean_e), not with the mean of log(e). The two tests
# named "..._log_of_the_observed_mean" depend on that; the others do not.
# --------------------------------------------------------------------------


def test_lognashsutcliffe__perfect_fit_is_one():
    assert of.lognashsutcliffe([2, 2, 4, 8], [2, 2, 4, 8]) == approx(1.0)


def test_lognashsutcliffe__hand_value_with_log_of_the_observed_mean():
    # In units of log 2: log e = 1 1 2 3, log mean_e = log 4 = 2, so the
    # denominator is 1 + 1 + 0 + 1 = 3. log s = 0 1 2 3, so the numerator is 1.
    assert of.lognashsutcliffe([2, 2, 4, 8], [1, 2, 4, 8]) == approx(2 / 3)


def test_lognashsutcliffe__constant_simulation_at_log_of_the_observed_mean():
    # s = mean_e = 4 makes numerator and denominator equal.
    assert of.lognashsutcliffe([2, 2, 4, 8], [4, 4, 4, 4]) == approx(0.0)


def test_lognashsutcliffe__shortfall_from_one_is_proportional_to_squared_log_error():
    # One value off by a factor 2 against three values off by a factor 4:
    # numerators 1 and 3 * 4 = 12 (units of log 2 squared), same denominator.
    e = [2, 2, 4, 8]
    one_off = 1 - of.lognashsutcliffe(e, [4, 2, 4, 8])
    three_off = 1 - of.lognashsutcliffe(e, [8, 2, 16, 32])
    assert one_off > 0
    assert three_off == approx(12 * one_off)


def test_lognashsutcliffe__doubling_and_halving_are_equally_bad():
    e = [1, 3, 9, 2]
    doubled = of.lognashsutcliffe(e, [2 * x for x in e])
    halved = of.lognashsutcliffe(e, [x / 2 for x in e])
    assert doubled < 1
    assert doubled == approx(halved)


def test_lognashsutcliffe__unchanged_when_both_series_are_scaled():
    # log(c x) = log c + log x and the constant cancels in every difference.
    e, s = [1, 3, 9, 2], [2, 3, 5, 4]
    scaled = of.lognashsutcliffe([10 * x for x in e], [10 * x for x in s])
    assert scaled == approx(of.lognashsutcliffe(e, s))


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    shifted = of.lognashsutcliffe([1.5, 3.5, 9.5, 2.5], [2.5, 3.5, 5.5, 4.5])
    result = of.lognashsutcliffe([1, 3, 9, 2], [2, 3, 5, 4], epsilon=0.5)
    assert result == approx(shifted)
    assert result != approx(of.lognashsutcliffe([1, 3, 9, 2], [2, 3, 5, 4]))


def test_lognashsutcliffe__epsilon_makes_zero_values_usable():
    result = of.lognashsutcliffe([0, 1, 3, 7], [1, 0, 3, 5], epsilon=1)
    assert result == approx(of.lognashsutcliffe([1, 2, 4, 8], [2, 1, 4, 6]))


def test_lognashsutcliffe__epsilon_list_is_added_element_by_element():
    result = of.lognashsutcliffe(
        [0, 1, 3, 7], [1, 0, 3, 5], epsilon=[1.0, 2.0, 0.0, 0.5]
    )
    assert result == approx(of.lognashsutcliffe([1, 3, 3, 7.5], [2, 2, 3, 5.5]))


def test_lognashsutcliffe__epsilon_defaults_to_zero():
    e, s = [1, 3, 9, 2], [2, 3, 5, 4]
    assert of.lognashsutcliffe(e, s) == approx(of.lognashsutcliffe(e, s, epsilon=0))


def test_lognashsutcliffe__second_call_on_the_same_lists_agrees():
    # The value depends on the data only, so epsilon must not build up.
    e, s = [0, 1, 3, 7], [1, 0, 3, 5]
    first = of.lognashsutcliffe(e, s, epsilon=1)
    assert of.lognashsutcliffe(e, s, epsilon=1) == approx(first)


# --------------------------------------------------------------------------
# mae: 1/N * sum |e - s|
# --------------------------------------------------------------------------


def test_mae__perfect_fit_is_zero():
    assert of.mae(obs(), obs()) == approx(0.0)


def test_mae__hand_computed_value():
    assert of.mae(obs(), sim()) == approx(9 / 5)


def test_mae__errors_of_opposite_sign_do_not_cancel():
    assert of.mae([1, 2, 3, 4], [2, 1, 4, 3]) == approx(1.0)


def test_mae__is_symmetric_in_its_arguments():
    assert of.mae(sim(), obs()) == approx(9 / 5)


def test_mae__constant_offset_gives_its_absolute_value():
    assert of.mae(obs(), [x - 2.5 for x in obs()]) == approx(2.5)


def test_mae__scales_with_the_absolute_factor():
    e = [-3 * x for x in obs()]
    s = [-3 * x for x in sim()]
    assert of.mae(e, s) == approx(3 * 9 / 5)


# --------------------------------------------------------------------------
# mse: 1/N * sum (e - s)^2
# --------------------------------------------------------------------------


def test_mse__perfect_fit_is_zero():
    assert of.mse(obs(), obs()) == approx(0.0)


def test_mse__hand_computed_value():
    assert of.mse(obs(), sim()) == approx(5.0)


def test_mse__constant_offset_gives_its_square():
    assert of.mse(obs(), [x + 3 for x in obs()]) == approx(9.0)


def test_mse__is_symmetric_in_its_arguments():
    assert of.mse(sim(), obs()) == approx(5.0)


def test_mse__scales_with_the_squared_factor():
    e = [-3 * x for x in obs()]
    s = [-3 * x for x in sim()]
    assert of.mse(e, s) == approx(45.0)


def test_mse__single_large_error_is_averaged_over_all_values():
    assert of.mse([0, 0, 0, 0], [0, 0, 6, 0]) == approx(9.0)


# --------------------------------------------------------------------------
# nashsutcliffe: 1 - sum (e - s)^2 / sum (e - mean_e)^2
# --------------------------------------------------------------------------


def test_nashsutcliffe__perfect_fit_is_one():
    assert of.nashsutcliffe(obs(), obs()) == approx(1.0)


def test_nashsutcliffe__hand_computed_value():
    assert of.nashsutcliffe(obs(), sim()) == approx(0.5)


def test_nashsutcliffe__simulation_constant_at_observed_mean_is_zero():
    assert of.nashsutcliffe(obs(), [4, 4, 4, 4, 4]) == approx(0.0)


def test_nashsutcliffe__is_negative_when_worse_than_the_mean():
    # Squared errors 16 4 0 4 16 = 40 against 10: 1 - 4.
    assert of.nashsutcliffe([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == approx(-3.0)


def test_nashsutcliffe__denominator_uses_the_evaluation_series():
    # With s as observations the denominator is 14.
    assert of.nashsutcliffe(sim(), obs()) == approx(1 - 25 / 14)


def test_nashsutcliffe__unchanged_by_common_scale_and_offset():
    e = [-2 * x + 30 for x in obs()]
    s = [-2 * x + 30 for x in sim()]
    assert of.nashsutcliffe(e, s) == approx(0.5)


# --------------------------------------------------------------------------
# pbias: 100 * sum (e - s) / sum e
# --------------------------------------------------------------------------


def test_pbias__perfect_fit_is_zero():
    assert of.pbias(obs(), obs()) == approx(0.0)


def test_pbias__hand_computed_value_is_in_percent():
    assert of.pbias(obs(), sim()) == approx(25.0)


def test_pbias__is_negative_when_the_simulation_is_too_high():
    # s = 1.1 e: 100 * (1 - 1.1).
    assert of.pbias(obs(), [1.1 * x for x in obs()]) == approx(-10.0)


def test_pbias__is_relative_to_the_evaluation_sum():
    # Swapped: 100 * (15 - 20) / 15.
    assert of.pbias(sim(), obs()) == approx(-100 / 3)


def test_pbias__zero_simulation_is_one_hundred_percent():
    assert of.pbias(obs(), [0, 0, 0, 0, 0]) == approx(100.0)


def test_pbias__errors_of_opposite_sign_cancel():
    assert of.pbias([1, 2, 3, 4], [2, 1, 4, 3]) == approx(0.0)


def test_pbias__unchanged_by_a_common_factor_even_a_negative_one():
    # The documented denominator is the signed sum of the evaluation data.
    e = [-2 * x for x in obs()]
    s = [-2 * x for x in sim()]
    assert of.pbias(e, s) == approx(25.0)


# --------------------------------------------------------------------------
# rmse: sqrt(1/N * sum (e - s)^2)
# --------------------------------------------------------------------------


def test_rmse__perfect_fit_is_zero():
    assert of.rmse(obs(), obs()) == approx(0.0)


def test_rmse__hand_computed_value():
    assert of.rmse(obs(), sim()) == approx(math.sqrt(5))


def test_rmse__constant_offset_gives_its_absolute_value():
    assert of.rmse(obs(), [x - 2.5 for x in obs()]) == approx(2.5)


def test_rmse__divides_by_n_inside_the_root():
    # sqrt(36 / 4) = 3.
    assert of.rmse([0, 0, 0, 0], [0, 0, 6, 0]) == approx(3.0)


def test_rmse__is_symmetric_in_its_arguments():
    assert of.rmse(sim(), obs()) == approx(math.sqrt(5))


def test_rmse__squared_equals_mse():
    e = [0.3, 2.7, 1.1, 8.4, 5.5, 3.2]
    s = [1.9, 2.2, 0.4, 6.0, 7.3, 3.3]
    assert of.rmse(e, s) ** 2 == approx(of.mse(e, s))


# --------------------------------------------------------------------------
# rrmse: rmse / mean_e
# --------------------------------------------------------------------------


def test_rrmse__perfect_fit_is_zero():
    assert of.rrmse(obs(), obs()) == approx(0.0)


def test_rrmse__hand_computed_value():
    assert of.rrmse(obs(), sim()) == approx(math.sqrt(5) / 4)


def test_rrmse__is_relative_to_the_evaluation_mean():
    # Swapped: the mean is now 3.
    assert of.rrmse(sim(), obs()) == approx(math.sqrt(5) / 3)


def test_rrmse__unchanged_by_a_common_positive_factor():
    e = [7 * x for x in obs()]
    s = [7 * x for x in sim()]
    assert of.rrmse(e, s) == approx(math.sqrt(5) / 4)


def test_rrmse__constant_offset_gives_offset_over_mean():
    assert of.rrmse(obs(), [x + 1 for x in obs()]) == approx(0.25)


def test_rrmse__takes_the_sign_of_the_evaluation_mean():
    # The documented denominator is the signed mean, here -4.
    e = [-x for x in obs()]
    s = [-x for x in sim()]
    assert of.rrmse(e, s) == approx(-math.sqrt(5) / 4)


# --------------------------------------------------------------------------
# rsquared: squared Pearson r
# --------------------------------------------------------------------------


def test_rsquared__hand_computed_value():
    assert of.rsquared(obs(), sim()) == approx(22**2 / (50 * 14))


def test_rsquared__any_linear_relation_is_one():
    assert of.rsquared(obs(), [3 * x + 5 for x in obs()]) == approx(1.0)
    assert of.rsquared(obs(), [-0.5 * x + 2 for x in obs()]) == approx(1.0)


def test_rsquared__orthogonal_deviations_give_zero():
    assert of.rsquared([1, 2, 3], [3, 0, 3]) == approx(0.0)


def test_rsquared__is_the_square_not_the_correlation_itself():
    # r = 0.8 for this pair.
    assert of.rsquared([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == approx(0.64)


def test_rsquared__is_symmetric_in_its_arguments():
    assert of.rsquared(sim(), obs()) == approx(22**2 / (50 * 14))


def test_rsquared__equals_squared_correlationcoefficient():
    e = [0.3, 2.7, 1.1, 8.4, 5.5, 3.2]
    s = [9.9, 2.2, 7.4, 1.0, 3.3, 3.3]
    assert of.rsquared(e, s) == approx(of.correlationcoefficient(e, s) ** 2)


# --------------------------------------------------------------------------
# rsr: Moriasi et al. (2007), sqrt(sum (e-s)^2) / sqrt(sum (e-mean_e)^2)
# --------------------------------------------------------------------------


def test_rsr__perfect_fit_is_zero():
    assert of.rsr(obs(), obs()) == approx(0.0)


def test_rsr__hand_computed_value():
    assert of.rsr(obs(), sim()) == approx(math.sqrt(25 / 50))


def test_rsr__simulation_constant_at_observed_mean_is_one():
    assert of.rsr(obs(), [4, 4, 4, 4, 4]) == approx(1.0)


def test_rsr__short_series_has_no_n_minus_one_factor():
    # Squared errors 0 + 4, squared deviations 1 + 1: sqrt(4 / 2).
    # Dividing the deviations by N - 1 would give 1 instead.
    assert of.rsr([0, 2], [0, 0]) == approx(math.sqrt(2))


def test_rsr__denominator_uses_the_evaluation_series():
    assert of.rsr(sim(), obs()) == approx(math.sqrt(25 / 14))


def test_rsr__squared_is_one_minus_nashsutcliffe():
    e = [0.3, 2.7, 1.1, 8.4, 5.5, 3.2]
    s = [1.9, 2.2, 0.4, 6.0, 7.3, 3.3]
    assert of.rsr(e, s) ** 2 == approx(1 - of.nashsutcliffe(e, s))


def test_rsr__unchanged_by_common_scale_and_offset():
    e = [-2 * x + 30 for x in obs()]
    s = [-2 * x + 30 for x in sim()]
    assert of.rsr(e, s) == approx(math.sqrt(0.5))


# --------------------------------------------------------------------------
# volume_error: sum (s - e) / sum s, with the SIMULATION sum as documented
# --------------------------------------------------------------------------


def test_volume_error__perfect_fit_is_zero():
    assert of.volume_error(obs(), obs()) == approx(0.0)


def test_volume_error__hand_computed_value():
    # (15 - 20) / 15.
    assert of.volume_error(obs(), sim()) == approx(-1 / 3)


def test_volume_error__is_relative_to_the_simulation_sum():
    # s = 2 e: (2 - 1) / 2. Dividing by the evaluation sum would give 1.
    assert of.volume_error(obs(), [2 * x for x in obs()]) == approx(0.5)


def test_volume_error__sign_is_positive_only_when_simulation_is_too_high():
    assert of.volume_error([1, 2, 3], [2, 3, 4]) > 0
    assert of.volume_error([2, 3, 4], [1, 2, 3]) < 0


def test_volume_error__equal_totals_give_zero():
    # Totals 10 and 10, although no single value agrees.
    assert of.volume_error([1, 2, 3, 4], [4, 3, 2, 1]) == approx(0.0)


def test_volume_error__unchanged_by_a_common_factor():
    e = [7 * x for x in obs()]
    s = [7 * x for x in sim()]
    assert of.volume_error(e, s) == approx(-1 / 3)
