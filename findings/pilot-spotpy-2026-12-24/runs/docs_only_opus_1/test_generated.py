"""Tests for spotpy.objectivefunctions, written from its documentation only.

e = evaluation (observed), s = simulation, N = number of pairs.

Every expected value comes from the documented formula, from the paper that the
documentation cites, or from an identity that follows from one of them. The
arithmetic is shown next to each value. Inputs are Python lists because the
documentation says that the functions take lists.

Left out on purpose, because the documentation does not settle them:
  * log_p: no formula and no paper, so there is no value test.
  * lognashsutcliffe: the printed formula is malformed, see that section.
  * kge_non_parametric: "alpha" on its own, see that section.
  * empty lists, NaN, unequal lengths, constant series (0/0): not documented.
"""
import itertools
import math

import numpy as np
import pytest

import spotpy.objectivefunctions as of

# Shared example.
#   e - s = -1, -2, 0, -5      sum(e - s)   = -8     sum((e - s)^2)   = 30
#   sum|e - s| = 8             mean(e)      = 2.5    sum((e - 2.5)^2) = 5
#   sum(e) = 10                sum(s)       = 18     mean(s)          = 4.5
E = [1, 2, 3, 4]
S = [2, 4, 3, 9]


def close(expected):
    return pytest.approx(expected, rel=1e-9, abs=1e-9)


def affine(values, a, b=0.0):
    """a * x + b for each x, as a list."""
    return [a * v + b for v in values]


# --------------------------------------------------------------------------
# agreementindex: d = 1 - sum((e-s)^2) / sum((|s-mean(e)| + |e-mean(e)|)^2)
# --------------------------------------------------------------------------

def test_agreementindex__hand_computed_value():
    # mean(e) = 3; numerator = 1+4+0+1 = 6
    # denominator = (1+2)^2 + (1+1)^2 + (0+0)^2 + (4+3)^2 = 62
    assert of.agreementindex([1, 2, 3, 6], [2, 4, 3, 7]) == close(1 - 6 / 62)


def test_agreementindex__deviations_are_taken_from_evaluation_mean():
    # Same pairs with the roles swapped: mean(e) = 4, numerator = 6
    # denominator = (3+2)^2 + (2+0)^2 + (1+1)^2 + (2+3)^2 = 58
    assert of.agreementindex([2, 4, 3, 7], [1, 2, 3, 6]) == close(1 - 6 / 58)


def test_agreementindex__perfect_simulation_is_one():
    assert of.agreementindex([1.5, 2.0, 7.25], [1.5, 2.0, 7.25]) == close(1.0)


def test_agreementindex__simulation_equal_to_evaluation_mean_is_zero():
    # s = mean(e): numerator and denominator are both sum((e - mean(e))^2)
    assert of.agreementindex(E, [2.5] * 4) == close(0.0)


def test_agreementindex__simulation_mirrored_at_mean_is_zero():
    # s = 2*mean(e) - e: both sums are sum((2*(e - mean(e)))^2)
    assert of.agreementindex([1, 2, 3, 4], [4, 3, 2, 1]) == close(0.0)


def test_agreementindex__stays_between_zero_and_one():
    # |e-s| <= |s-mean(e)| + |e-mean(e)| (triangle inequality)
    for s in ([100, -50, 3, 7], [4, 1, 3, 2], [0, 0, 0, 0], [-9, 8, -7, 6]):
        assert -1e-12 <= of.agreementindex(E, s) <= 1 + 1e-12


def test_agreementindex__unchanged_by_common_change_of_units():
    e, s = [1, 2, 3, 6], [2, 4, 3, 7]
    assert of.agreementindex(affine(e, 1.8, 32), affine(s, 1.8, 32)) == close(1 - 6 / 62)


# --------------------------------------------------------------------------
# bias: mean(e - s)
# --------------------------------------------------------------------------

def test_bias__hand_computed_value():
    assert of.bias(E, S) == close(-8 / 4)


def test_bias__positive_when_simulation_is_too_low():
    # (3 + 5) / 2
    assert of.bias([5, 9], [2, 4]) == close(4.0)


def test_bias__perfect_simulation_is_zero():
    assert of.bias([1.5, 2.5, 4.0], [1.5, 2.5, 4.0]) == close(0.0)


def test_bias__opposite_errors_cancel():
    # (-2 + 2) / 2
    assert of.bias([1, 3], [3, 1]) == close(0.0)


def test_bias__changes_sign_when_series_are_swapped():
    assert of.bias(S, E) == close(8 / 4)


def test_bias__constant_offset():
    assert of.bias([0.5, 1.5, 9.0], [0.75, 1.75, 9.25]) == close(-0.25)


def test_bias__documented_argument_names():
    assert of.bias(simulation=S, evaluation=E) == close(-2.0)


# --------------------------------------------------------------------------
# correlationcoefficient: Pearson r
# --------------------------------------------------------------------------

def test_correlationcoefficient__hand_computed_value():
    # deviations e: -2 -1 0 1 2, s: -1 -2 1 0 2; products sum to 8; squares 10, 10
    assert of.correlationcoefficient([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == close(0.8)


def test_correlationcoefficient__uses_values_not_ranks():
    # products of deviations sum to 10, squares to 5 and 29 (see covariance);
    # 10 / sqrt(145) = 0.830..., the rank correlation would be 0.8
    assert of.correlationcoefficient(E, S) == close(10 / math.sqrt(145))


def test_correlationcoefficient__increasing_linear_relation_is_one():
    e = [1, 2, 4, 8]
    assert of.correlationcoefficient(e, affine(e, 0.3, 5)) == close(1.0)


def test_correlationcoefficient__decreasing_linear_relation_is_minus_one():
    e = [1, 2, 4, 8]
    assert of.correlationcoefficient(e, affine(e, -2, 5)) == close(-1.0)


def test_correlationcoefficient__orthogonal_deviations_give_zero():
    # deviations e: -1 0 1, s: 1/3 -2/3 1/3
    assert of.correlationcoefficient([-1, 0, 1], [1, 0, 1]) == close(0.0)


def test_correlationcoefficient__symmetric():
    assert of.correlationcoefficient(S, E) == close(10 / math.sqrt(145))


def test_correlationcoefficient__unchanged_by_scale_and_offset():
    e, s = [1, 2, 3, 4, 5], [2, 1, 4, 3, 5]
    assert of.correlationcoefficient(affine(e, 10, -3), affine(s, 0.5, 100)) == close(0.8)


# --------------------------------------------------------------------------
# covariance: (1/N) * sum((e-mean(e)) * (s-mean(s)))
# --------------------------------------------------------------------------

def test_covariance__hand_computed_value():
    # deviations e: -1.5 -.5 .5 1.5, s: -2.5 -.5 -1.5 4.5
    # products: 3.75 + 0.25 - 0.75 + 6.75 = 10
    assert of.covariance(E, S) == close(10 / 4)


def test_covariance__divides_by_n_not_n_minus_one():
    # covariance(e, e) = population variance = 5/4 (5/3 with N-1)
    assert of.covariance(E, E) == close(1.25)


def test_covariance__negative_for_opposite_trends():
    # deviations -1 0 1 and 2 0 -2; -4/3
    assert of.covariance([1, 2, 3], [6, 4, 2]) == close(-4 / 3)


def test_covariance__constant_simulation_is_zero():
    assert of.covariance(E, [7, 7, 7, 7]) == close(0.0)


def test_covariance__symmetric():
    assert of.covariance(S, E) == close(2.5)


def test_covariance__offsets_drop_out_and_factors_multiply():
    # cov(2e+100, -3s+5) = 2 * -3 * cov(e, s)
    assert of.covariance(affine(E, 2, 100), affine(S, -3, 5)) == close(-15.0)


# --------------------------------------------------------------------------
# decomposed_mse: bias^2 + SDSD + LCS
# Kobayashi and Salam (2000) define the SDs with 1/N, which is what makes the
# three terms add up to the mean squared deviation.
# --------------------------------------------------------------------------

def test_decomposed_mse__terms_add_up_to_mean_squared_error():
    assert of.decomposed_mse(E, S) == close(30 / 4)


def test_decomposed_mse__adds_up_for_uneven_data():
    e = [0.3, 2.7, 1.1, 8.4, 5.0]
    s = [1.3, 0.7, 1.6, 8.4, 2.0]
    # errors -1, 2, -0.5, 0, 3: (1 + 4 + 0.25 + 0 + 9) / 5
    assert of.decomposed_mse(e, s) == close(14.25 / 5)


def test_decomposed_mse__perfect_simulation_is_zero():
    assert of.decomposed_mse(E, E) == close(0.0)


def test_decomposed_mse__only_bias_term_for_constant_offset():
    # equal SDs and r = 1, so SDSD = LCS = 0
    assert of.decomposed_mse(E, affine(E, 1, 3)) == close(9.0)


def test_decomposed_mse__only_sdsd_term_for_stretched_simulation():
    # s = 3 + 3*(e-3): no bias, r = 1, SD(s) = 3*SD(e), SD(e)^2 = 10/5 = 2
    # SDSD = (2*SD(e))^2 = 8
    assert of.decomposed_mse([1, 2, 3, 4, 5], [-3, 0, 3, 6, 9]) == close(8.0)


def test_decomposed_mse__only_lcs_term_for_mirrored_simulation():
    # no bias, equal SDs, r = -1: LCS = 2 * 2 * (1 - (-1)) = 8
    assert of.decomposed_mse([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == close(8.0)


def test_decomposed_mse__symmetric():
    assert of.decomposed_mse(S, E) == close(7.5)


# --------------------------------------------------------------------------
# kge, Gupta et al. (2009):
#   KGE = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)
#   r = Pearson correlation, alpha = SD(s)/SD(e), beta = mean(s)/mean(e)
# --------------------------------------------------------------------------

# For E and S the products of the deviations sum to 10, the squares to 5 and 29.
KGE_R = 10 / math.sqrt(145)
KGE_ALPHA = math.sqrt(29 / 5)  # N or N-1 cancels
KGE_BETA = 4.5 / 2.5
KGE_VALUE = 1 - math.sqrt((KGE_R - 1) ** 2 + (KGE_ALPHA - 1) ** 2 + (KGE_BETA - 1) ** 2)


def test_kge__hand_computed_value():
    assert of.kge(E, S) == close(KGE_VALUE)


def test_kge__perfect_simulation_is_one():
    assert of.kge([1.0, 2.5, 7.0], [1.0, 2.5, 7.0]) == close(1.0)


def test_kge__constant_offset_only_affects_beta():
    # r = alpha = 1, beta = (2.5 + 1) / 2.5 = 1.4
    assert of.kge(E, affine(E, 1, 1)) == close(1 - 0.4)


def test_kge__constant_factor_affects_alpha_and_beta():
    # r = 1, alpha = beta = 1.5
    assert of.kge(E, affine(E, 1.5)) == close(1 - math.sqrt(0.5))


def test_kge__stretch_about_mean_only_affects_alpha():
    # s = 3 + 2*(e-3): r = beta = 1, alpha = 2
    assert of.kge([1, 2, 3, 4, 5], [-1, 1, 3, 5, 7]) == close(0.0)


def test_kge__mirrored_simulation_only_affects_correlation():
    # alpha = beta = 1, r = -1
    assert of.kge(E, [4, 3, 2, 1]) == close(-1.0)


def test_kge__default_returns_only_one_number():
    assert np.ndim(of.kge(E, S)) == 0


def test_kge__return_all_gives_kge_cc_alpha_beta():
    # Read as a sequence in the order in which the docstring lists the outputs.
    result = of.kge(E, S, return_all=True)
    assert len(result) == 4
    assert [float(v) for v in result] == close([KGE_VALUE, KGE_R, KGE_ALPHA, KGE_BETA])


# --------------------------------------------------------------------------
# kge_non_parametric, Pool, Vis and Seibert (2018):
#   1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)
#   r = Spearman rank correlation, beta = mean(s)/mean(e)
#   alpha = 1 - 0.5 * sum_k |s_(k)/(N*mean(s)) - e_(k)/(N*mean(e))|, with the
#   k-th largest value of each series (normalised flow duration curves)
#
# The docstring calls alpha the "ratio of the standard deviation", which is the
# definition in kge and not the one in the cited paper. The overall value is
# tested after the paper; "alpha" from return_all has no value test.
# --------------------------------------------------------------------------

def test_kge_non_parametric__perfect_simulation_is_one():
    assert of.kge_non_parametric([1.0, 2.5, 7.0], [1.0, 2.5, 7.0]) == close(1.0)


def test_kge_non_parametric__same_values_in_other_order_only_affects_spearman():
    # alpha = beta = 1; rank differences 1 1 1 1: r = 1 - 6*4/(4*15) = 0.6
    assert of.kge_non_parametric([1, 2, 3, 4], [2, 1, 4, 3]) == close(0.6)


def test_kge_non_parametric__reversed_order_is_minus_one():
    # alpha = beta = 1, r = -1
    assert of.kge_non_parametric([1, 2, 5, 10], [10, 5, 2, 1]) == close(-1.0)


def test_kge_non_parametric__correlation_uses_ranks_not_values():
    # ranks e: 1 2 3 4, s: 1 3 2 4: r = 1 - 6*2/60 = 0.8
    # same set of values, so alpha = beta = 1
    assert of.kge_non_parametric([1, 2, 3, 1000], [1, 3, 2, 1000]) == close(0.8)


def test_kge_non_parametric__alpha_compares_flow_duration_curves():
    # Same order (r = 1) and same sum (beta = 1). Shares of the total:
    # e: .1 .2 .3 .4, s: .1 .15 .25 .5; absolute differences sum to .2; alpha = .9
    assert of.kge_non_parametric([1, 2, 3, 4], [1, 1.5, 2.5, 5]) == close(0.9)


def test_kge_non_parametric__constant_factor_only_affects_beta():
    # Normalised duration curves do not change with a factor: r = alpha = 1, beta = 1.3
    assert of.kge_non_parametric([1, 2, 3, 4], affine([1, 2, 3, 4], 1.3)) == close(1 - 0.3)


def test_kge_non_parametric__all_three_terms():
    # ranks e: 1 2 3 4, s: 2 1 3 4: r = 1 - 6*2/60 = 0.8
    # beta = 16/10; shares e: .1 .2 .3 .4, s sorted: .0625 .125 .1875 .625
    # differences .0375 .075 .1125 .225 sum to .45: alpha = .775
    expected = 1 - math.sqrt(0.2 ** 2 + 0.225 ** 2 + 0.6 ** 2)
    assert of.kge_non_parametric([1, 2, 3, 4], [2, 1, 3, 10]) == close(expected)


def test_kge_non_parametric__return_all_correlation_beta_and_total():
    # Order as listed in the docstring: kge, cc, alpha, beta.
    result = of.kge_non_parametric([1, 2, 3, 4], [2, 1, 3, 10], return_all=True)
    assert len(result) == 4
    total, cc, alpha, beta = [float(v) for v in result]
    assert cc == close(0.8)
    assert beta == close(1.6)
    assert total == close(1 - math.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def test_kge_non_parametric__perfect_simulation_with_repeated_values_is_one():
    e = [3, 1, 3, 2, 1, 5]
    assert of.kge_non_parametric(e, list(e)) == close(1.0)


def test_kge_non_parametric__order_of_pairs_does_not_matter_with_repeated_values():
    # Rank correlation, duration curves and means do not depend on the order in
    # which the pairs are listed. This makes no assumption on how ties are ranked,
    # only that equal values are treated alike.
    pairs = [(1, 2), (2, 1), (2, 3), (3, 3), (4, 5)]
    values = []
    for order in itertools.permutations(pairs):
        e, s = zip(*order)
        values.append(float(of.kge_non_parametric(list(e), list(s))))
    assert max(values) - min(values) < 1e-9


# --------------------------------------------------------------------------
# log_p: the documentation gives neither a formula nor a source ("Logarithmic
# probability distribution"), so only the documented call and type are checked.
# --------------------------------------------------------------------------

def test_log_p__takes_lists_and_returns_a_float():
    assert isinstance(of.log_p([1.2, 2.3, 3.1, 4.8], [1.0, 2.5, 3.0, 5.0]), float)


def test_log_p__is_not_nan_for_ordinary_data():
    assert not math.isnan(of.log_p([1.2, 2.3, 3.1, 4.8], [1.0, 2.5, 3.0, 5.0]))


def test_log_p__same_input_gives_same_result():
    e, s = [1.2, 2.3, 3.1, 4.8], [1.0, 2.5, 3.0, 5.0]
    assert of.log_p(e, s) == of.log_p(e, s)


# --------------------------------------------------------------------------
# lognashsutcliffe. The printed formula has unbalanced brackets and a stray
# "-1)*-1". The denominator is printed with log(mean(e)), while the usual log
# NSE (NSE of the log-transformed series) has mean(log(e)). Most tests below
# hold for both denominators; one checks the value against both.
# The base of the logarithm cancels.
# --------------------------------------------------------------------------

def test_lognashsutcliffe__perfect_simulation_is_one():
    assert of.lognashsutcliffe([1.0, 10.0, 50.0], [1.0, 10.0, 50.0]) == close(1.0)


def test_lognashsutcliffe__value_matches_one_reading_of_the_formula():
    # e = 1 10 100, s = 10 10 100, in log10: numerator = 1
    m = math.log10(37)  # log of mean(e)
    log_of_mean = 1 - 1 / (m ** 2 + (1 - m) ** 2 + (2 - m) ** 2)
    mean_of_log = 1 - 1 / 2
    value = of.lognashsutcliffe([1, 10, 100], [10, 10, 100])
    assert value == close(log_of_mean) or value == close(mean_of_log)


def test_lognashsutcliffe__error_term_is_sum_of_squared_log_errors():
    # The denominator depends on e only, so it cancels in the ratio.
    # Numerators in log10: 1 for s1, 1 + 4 = 5 for s2.
    e = [1, 10, 100]
    loss1 = 1 - of.lognashsutcliffe(e, [10, 10, 100])
    loss2 = 1 - of.lognashsutcliffe(e, [10, 10, 1])
    assert loss2 / loss1 == close(5.0)


def test_lognashsutcliffe__factor_and_inverse_factor_count_the_same():
    e = [2.0, 3.0, 7.0, 11.0]
    assert of.lognashsutcliffe(e, affine(e, 4)) == close(of.lognashsutcliffe(e, affine(e, 0.25)))


def test_lognashsutcliffe__unchanged_by_common_factor():
    # log(k*x) = log(k) + log(x), and mean(k*e) = k*mean(e)
    e, s = [2.0, 3.0, 7.0, 11.0], [2.5, 2.0, 9.0, 10.0]
    assert of.lognashsutcliffe(affine(e, 1000), affine(s, 1000)) == close(of.lognashsutcliffe(e, s))


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    e, s = [2.0, 3.0, 7.0, 11.0], [2.5, 2.0, 9.0, 10.0]
    shifted = of.lognashsutcliffe(affine(e, 1, 0.5), affine(s, 1, 0.5))
    assert of.lognashsutcliffe(e, s, epsilon=0.5) == close(shifted)


def test_lognashsutcliffe__epsilon_makes_zeros_usable():
    # 0 9 99 and 9 0 99, plus 1, are 1 10 100 and 10 1 100
    value = of.lognashsutcliffe([0, 9, 99], [9, 0, 99], epsilon=1)
    assert math.isfinite(value)
    assert value == close(of.lognashsutcliffe([1, 10, 100], [10, 1, 100]))


def test_lognashsutcliffe__epsilon_as_list_is_added_element_by_element():
    e, s = [2.0, 3.0, 7.0, 11.0], [2.5, 2.0, 9.0, 10.0]
    eps = [0.5, 1.0, 0.25, 2.0]
    shifted = of.lognashsutcliffe([a + b for a, b in zip(e, eps)], [a + b for a, b in zip(s, eps)])
    assert of.lognashsutcliffe(e, s, epsilon=eps) == close(shifted)


# --------------------------------------------------------------------------
# mae: mean(|e - s|)
# --------------------------------------------------------------------------

def test_mae__hand_computed_value():
    assert of.mae(E, S) == close(8 / 4)


def test_mae__opposite_errors_do_not_cancel():
    # (2 + 2 + 0) / 3
    assert of.mae([1, 3, 5], [3, 1, 5]) == close(4 / 3)


def test_mae__perfect_simulation_is_zero():
    assert of.mae([1.5, 2.5], [1.5, 2.5]) == close(0.0)


def test_mae__symmetric():
    assert of.mae(S, E) == close(2.0)


def test_mae__negative_values():
    # |-1-2| = 3, |-4-(-6)| = 2
    assert of.mae([-1, -4], [2, -6]) == close(2.5)


def test_mae__scales_with_the_data():
    assert of.mae(affine(E, -0.1, 7), affine(S, -0.1, 7)) == close(0.2)


# --------------------------------------------------------------------------
# mse: mean((e - s)^2)
# --------------------------------------------------------------------------

def test_mse__hand_computed_value():
    assert of.mse(E, S) == close(30 / 4)


def test_mse__perfect_simulation_is_zero():
    assert of.mse([1.5, 2.5], [1.5, 2.5]) == close(0.0)


def test_mse__symmetric():
    assert of.mse(S, E) == close(7.5)


def test_mse__negative_values():
    # (-3)^2 = 9, 2^2 = 4
    assert of.mse([-1, -4], [2, -6]) == close(6.5)


def test_mse__scales_with_square_of_the_data():
    assert of.mse(affine(E, 10), affine(S, 10)) == close(750.0)


def test_mse__single_pair():
    assert of.mse([2.0], [5.0]) == close(9.0)


# --------------------------------------------------------------------------
# nashsutcliffe: 1 - sum((e-s)^2) / sum((e-mean(e))^2)
# --------------------------------------------------------------------------

def test_nashsutcliffe__hand_computed_value():
    # 1 - 1/5
    assert of.nashsutcliffe(E, [1, 2, 3, 3]) == close(0.8)


def test_nashsutcliffe__negative_for_poor_simulation():
    # 1 - 30/5
    assert of.nashsutcliffe(E, S) == close(-5.0)


def test_nashsutcliffe__perfect_simulation_is_one():
    assert of.nashsutcliffe([1.5, 2.0, 7.25], [1.5, 2.0, 7.25]) == close(1.0)


def test_nashsutcliffe__evaluation_mean_as_simulation_is_zero():
    assert of.nashsutcliffe(E, [2.5] * 4) == close(0.0)


def test_nashsutcliffe__denominator_uses_evaluation():
    # Swapped: deviations of S from 4.5 are -2.5 -.5 -1.5 4.5, squares sum to 29
    assert of.nashsutcliffe(S, E) == close(1 - 30 / 29)


def test_nashsutcliffe__unchanged_by_common_change_of_units():
    assert of.nashsutcliffe(affine(E, 1.8, 32), affine(S, 1.8, 32)) == close(-5.0)


# --------------------------------------------------------------------------
# pbias: 100 * sum(e - s) / sum(e)
# --------------------------------------------------------------------------

def test_pbias__hand_computed_value():
    assert of.pbias(E, S) == close(-80.0)


def test_pbias__positive_when_simulation_is_too_low():
    # s = 0.75*e
    assert of.pbias(E, affine(E, 0.75)) == close(25.0)


def test_pbias__perfect_simulation_is_zero():
    assert of.pbias(E, E) == close(0.0)


def test_pbias__opposite_errors_cancel():
    assert of.pbias([1, 3], [3, 1]) == close(0.0)


def test_pbias__relative_to_sum_of_evaluation():
    # Swapped: 100 * 8 / 18
    assert of.pbias(S, E) == close(800 / 18)


def test_pbias__zero_simulation_is_hundred_percent():
    assert of.pbias(E, [0, 0, 0, 0]) == close(100.0)


def test_pbias__unchanged_by_common_factor():
    assert of.pbias(affine(E, 0.01), affine(S, 0.01)) == close(-80.0)


# --------------------------------------------------------------------------
# rmse: sqrt(mean((e - s)^2))
# --------------------------------------------------------------------------

def test_rmse__hand_computed_value():
    assert of.rmse(E, S) == close(math.sqrt(7.5))


def test_rmse__perfect_simulation_is_zero():
    assert of.rmse([1.5, 2.5], [1.5, 2.5]) == close(0.0)


def test_rmse__constant_offset_gives_its_size():
    assert of.rmse(E, affine(E, 1, -3)) == close(3.0)


def test_rmse__symmetric():
    assert of.rmse(S, E) == close(math.sqrt(7.5))


def test_rmse__single_large_error():
    # sqrt((0 + 0 + 0 + 6^2) / 4)
    assert of.rmse([1, 1, 1, 1], [1, 1, 1, 7]) == close(3.0)


def test_rmse__scales_with_the_data():
    assert of.rmse(affine(E, -10, 4), affine(S, -10, 4)) == close(10 * math.sqrt(7.5))


# --------------------------------------------------------------------------
# rrmse: rmse / mean(e)
# --------------------------------------------------------------------------

def test_rrmse__hand_computed_value():
    assert of.rrmse(E, S) == close(math.sqrt(7.5) / 2.5)


def test_rrmse__relative_to_evaluation_mean():
    # Swapped: the mean is now 4.5
    assert of.rrmse(S, E) == close(math.sqrt(7.5) / 4.5)


def test_rrmse__perfect_simulation_is_zero():
    assert of.rrmse(E, E) == close(0.0)


def test_rrmse__constant_offset():
    # 0.5 / 2.5
    assert of.rrmse(E, affine(E, 1, 0.5)) == close(0.2)


def test_rrmse__unchanged_by_common_factor():
    assert of.rrmse(affine(E, 1000), affine(S, 1000)) == close(math.sqrt(7.5) / 2.5)


# --------------------------------------------------------------------------
# rsquared: Pearson r, squared
# --------------------------------------------------------------------------

def test_rsquared__hand_computed_value():
    # r = 0.8, see correlationcoefficient
    assert of.rsquared([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == close(0.64)


def test_rsquared__uses_values_not_ranks():
    # 10^2 / (5 * 29), see correlationcoefficient; ranks would give 0.64
    assert of.rsquared(E, S) == close(100 / 145)


def test_rsquared__decreasing_linear_relation_is_one():
    assert of.rsquared([1, 2, 4, 8], [-1, -3, -7, -15]) == close(1.0)


def test_rsquared__ignores_scale_and_offset_errors():
    # Unlike the Nash-Sutcliffe efficiency
    assert of.rsquared(E, affine(E, 5, 100)) == close(1.0)


def test_rsquared__orthogonal_deviations_give_zero():
    assert of.rsquared([-1, 0, 1], [1, 0, 1]) == close(0.0)


def test_rsquared__symmetric():
    assert of.rsquared(S, E) == close(100 / 145)


# --------------------------------------------------------------------------
# rsr, Moriasi et al. (2007):
#   RSR = RMSE / STDEV_obs = sqrt(sum((e-s)^2)) / sqrt(sum((e-mean(e))^2))
# --------------------------------------------------------------------------

def test_rsr__hand_computed_value():
    # sqrt(30) / sqrt(5); N cancels
    assert of.rsr(E, S) == close(math.sqrt(6))


def test_rsr__perfect_simulation_is_zero():
    assert of.rsr(E, E) == close(0.0)


def test_rsr__evaluation_mean_as_simulation_is_one():
    assert of.rsr(E, [2.5] * 4) == close(1.0)


def test_rsr__denominator_uses_evaluation():
    # Swapped: squared deviations of S sum to 29
    assert of.rsr(S, E) == close(math.sqrt(30 / 29))


def test_rsr__constant_offset():
    # errors 1 1 1 1: sqrt(4 / 5)
    assert of.rsr(E, affine(E, 1, 1)) == close(math.sqrt(0.8))


def test_rsr__unchanged_by_common_change_of_units():
    assert of.rsr(affine(E, 1.8, 32), affine(S, 1.8, 32)) == close(math.sqrt(6))


# --------------------------------------------------------------------------
# volume_error: sum(s - e) / sum(s), as printed in the documentation.
# Only the first test depends on which series is in the denominator.
# --------------------------------------------------------------------------

def test_volume_error__documented_formula_divides_by_simulation_sum():
    # (18 - 10) / 18
    assert of.volume_error(E, S) == close(8 / 18)


def test_volume_error__perfect_simulation_is_zero():
    assert of.volume_error(E, E) == close(0.0)


def test_volume_error__equal_totals_give_zero():
    assert of.volume_error([1, 2, 3, 4], [4, 4, 1, 1]) == close(0.0)


def test_volume_error__sign_shows_over_and_underestimation():
    assert of.volume_error(E, affine(E, 1.5)) > 0
    assert of.volume_error(E, affine(E, 0.5)) < 0


def test_volume_error__unchanged_by_common_factor():
    assert of.volume_error(affine(E, 1000), affine(S, 1000)) == close(of.volume_error(E, S))


def test_volume_error__depends_only_on_totals():
    # sum(e) = 10 and sum(s) = 18 in both calls
    assert of.volume_error([7, 1, 1, 1], [0, 0, 9, 9]) == close(of.volume_error(E, S))
