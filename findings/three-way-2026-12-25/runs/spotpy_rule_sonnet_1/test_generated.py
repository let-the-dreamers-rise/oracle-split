"""Tests for spotpy.objectivefunctions.

Expected values come from the docstring formulas, the papers the docstrings
cite, or mathematical identities, never from the implementation's output.
"e" is evaluation (observed) and "s" is simulation, as in the docstrings.

Worked sample used in most tests:
    E = [1, 2, 3, 4]   S = [2, 2, 4, 6]
    e - s = [-1, 0, -1, -2], sum = -4, sum of squares = 6, sum |.| = 4
    mean(e) = 2.5, mean(s) = 3.5
    Sum (e-mean e)^2 = 5, Sum (s-mean s)^2 = 11, Sum of cross products = 7
"""

import numpy as np
import pytest
from pytest import approx

import spotpy.objectivefunctions as of

E = [1.0, 2.0, 3.0, 4.0]
S = [2.0, 2.0, 4.0, 6.0]
R = 7 / np.sqrt(5 * 11)


# ---------------------------------------------------------------- bias
def test_bias__documented_formula():
    # docstring: 1/N Sum(e - s) = -4/4
    assert of.bias(E, S) == approx(-1.0)


def test_bias__perfect_simulation_is_zero():
    # identity: e - e = 0
    assert of.bias(E, E) == approx(0.0)


def test_bias__swapping_arguments_flips_sign():
    # identity on the docstring formula: Sum(s - e) = -Sum(e - s)
    assert of.bias(S, E) == approx(1.0)


def test_bias__opposite_errors_cancel():
    # docstring formula: errors +1 and -1 sum to zero
    assert of.bias([2.0, 2.0], [1.0, 3.0]) == approx(0.0)


# ---------------------------------------------------------------- pbias
def test_pbias__documented_formula():
    # docstring: 100 * Sum(e - s) / Sum(e) = 100 * -4 / 10
    assert of.pbias(E, S) == approx(-40.0)


def test_pbias__underestimation_is_positive():
    # docstring: e > s makes Sum(e - s) positive; 100 * 5 / 10
    assert of.pbias(E, [0.5, 1.0, 1.5, 2.0]) == approx(50.0)


def test_pbias__perfect_simulation_is_zero():
    # identity: e - e = 0
    assert of.pbias(E, E) == approx(0.0)


def test_pbias__scale_invariant():
    # identity: a common factor cancels in the docstring ratio
    assert of.pbias([10 * v for v in E], [10 * v for v in S]) == approx(of.pbias(E, S))


# ---------------------------------------------------------------- nashsutcliffe
def test_nashsutcliffe__documented_formula():
    # docstring: 1 - 6/5
    assert of.nashsutcliffe(E, S) == approx(-0.2)


def test_nashsutcliffe__perfect_simulation_is_one():
    # identity: numerator is zero
    assert of.nashsutcliffe(E, E) == approx(1.0)


def test_nashsutcliffe__observed_mean_as_simulation_is_zero():
    # identity: numerator equals denominator when s = mean(e)
    assert of.nashsutcliffe(E, [2.5] * 4) == approx(0.0)


def test_nashsutcliffe__shift_invariant():
    # identity: a common offset cancels in every difference
    shifted = of.nashsutcliffe([v + 100 for v in E], [v + 100 for v in S])
    assert shifted == approx(-0.2)


# ---------------------------------------------------------------- lognashsutcliffe
LE = [1.0, 10.0, 100.0]
LS = [2.0, 10.0, 100.0]


def test_lognashsutcliffe__perfect_simulation_is_one():
    # identity: log(e) - log(e) = 0
    assert of.lognashsutcliffe(LE, LE) == approx(1.0)


def test_lognashsutcliffe__denominator_uses_log_of_mean():
    # docstring: denominator is Sum(log(e_i) - log(mean e))^2, mean e = 37.
    # The docstring's trailing "-1)*-1" has unbalanced brackets; the leading
    # "NSE = 1 - fraction" form is used here.
    num = np.log(2.0) ** 2
    den = sum((np.log(v) - np.log(37.0)) ** 2 for v in LE)
    assert of.lognashsutcliffe(LE, LS) == approx(1 - num / den, rel=1e-9)


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    # docstring: epsilon "is added to simulation and evaluation data"
    got = of.lognashsutcliffe([0.0, 9.0, 99.0], [1.0, 9.0, 99.0], epsilon=1)
    assert got == approx(of.lognashsutcliffe(LE, LS))


def test_lognashsutcliffe__epsilon_accepts_list():
    # docstring: epsilon type is "float or list"
    got = of.lognashsutcliffe([0.0, 9.0, 99.0], [1.0, 9.0, 99.0], epsilon=[1, 1, 1])
    assert got == approx(of.lognashsutcliffe(LE, LS))


def test_lognashsutcliffe__scale_invariant():
    # identity: log(k x) = log k + log x, so k cancels (also for log(mean e))
    got = of.lognashsutcliffe([5 * v for v in LE], [5 * v for v in LS])
    assert got == approx(of.lognashsutcliffe(LE, LS))


# ---------------------------------------------------------------- log_p
# The docstring gives no formula and no scale, so only properties that any
# "logarithmic probability" of the residuals must have are tested.
def test_log_p__perfect_simulation_beats_imperfect():
    # identity: a density centred on the observation peaks at zero residual
    assert of.log_p(E, E) > of.log_p(E, S)


def test_log_p__larger_errors_score_lower():
    # identity: a unimodal density falls as |residual| grows
    near = of.log_p(E, [v + 0.1 for v in E])
    far = of.log_p(E, [v + 0.5 for v in E])
    assert near > far


def test_log_p__pair_order_does_not_matter():
    # identity: a mean over pairs is permutation invariant
    assert of.log_p(E[::-1], S[::-1]) == approx(of.log_p(E, S))


def test_log_p__returns_finite_scalar():
    # docstring: return type float
    value = of.log_p(E, S)
    assert np.ndim(value) == 0 and np.isfinite(value)


# ---------------------------------------------------------------- correlationcoefficient
def test_correlationcoefficient__documented_formula():
    # docstring (Pearson): 7 / (sqrt(5) sqrt(11))
    assert of.correlationcoefficient(E, S) == approx(R)


def test_correlationcoefficient__positive_linear_is_one():
    # identity: r(x, a x + b) = 1 for a > 0
    assert of.correlationcoefficient(E, [3 * v + 7 for v in E]) == approx(1.0)


def test_correlationcoefficient__negative_linear_is_minus_one():
    # identity: r(x, -x) = -1
    assert of.correlationcoefficient(E, [-v for v in E]) == approx(-1.0)


def test_correlationcoefficient__symmetric():
    # identity: the formula is symmetric in e and s
    assert of.correlationcoefficient(S, E) == approx(R)


# ---------------------------------------------------------------- rsquared
def test_rsquared__documented_formula():
    # docstring: r^2 = 49/55
    assert of.rsquared(E, S) == approx(49 / 55)


def test_rsquared__negative_linear_is_one():
    # identity: (-1)^2 = 1
    assert of.rsquared(E, [-v for v in E]) == approx(1.0)


def test_rsquared__uncorrelated_is_zero():
    # identity: the cross product sum of these two series is zero
    assert of.rsquared([1, 2, 3, 4], [1, -1, -1, 1]) == approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- mse
def test_mse__documented_formula():
    # docstring: 6/4
    assert of.mse(E, S) == approx(1.5)


def test_mse__perfect_simulation_is_zero():
    # identity
    assert of.mse(E, E) == approx(0.0)


def test_mse__symmetric():
    # identity: (e - s)^2 = (s - e)^2
    assert of.mse(S, E) == approx(1.5)


def test_mse__constant_offset_gives_offset_squared():
    # identity: mean of c^2 is c^2
    assert of.mse(E, [v + 3 for v in E]) == approx(9.0)


# ---------------------------------------------------------------- rmse
def test_rmse__documented_formula():
    # docstring: sqrt(6/4)
    assert of.rmse(E, S) == approx(np.sqrt(1.5))


def test_rmse__perfect_simulation_is_zero():
    # identity
    assert of.rmse(E, E) == approx(0.0)


def test_rmse__constant_offset_gives_absolute_offset():
    # identity: sqrt(c^2) = |c|
    assert of.rmse(E, [v - 3 for v in E]) == approx(3.0)


# ---------------------------------------------------------------- mae
def test_mae__documented_formula():
    # docstring: 4/4
    assert of.mae(E, S) == approx(1.0)


def test_mae__opposite_errors_do_not_cancel():
    # docstring: absolute values, (1 + 1)/2
    assert of.mae([2.0, 2.0], [1.0, 3.0]) == approx(1.0)


def test_mae__perfect_simulation_is_zero():
    # identity
    assert of.mae(E, E) == approx(0.0)


def test_mae__not_above_rmse():
    # identity: mean |x| <= sqrt(mean x^2) (Cauchy-Schwarz)
    assert of.mae(E, S) <= of.rmse(E, S)


# ---------------------------------------------------------------- rrmse
def test_rrmse__documented_formula():
    # docstring: sqrt(1.5) / mean(e)
    assert of.rrmse(E, S) == approx(np.sqrt(1.5) / 2.5)


def test_rrmse__perfect_simulation_is_zero():
    # identity
    assert of.rrmse(E, E) == approx(0.0)


def test_rrmse__scale_invariant():
    # identity: a positive factor cancels between RMSE and mean(e)
    got = of.rrmse([10 * v for v in E], [10 * v for v in S])
    assert got == approx(np.sqrt(1.5) / 2.5)


# ---------------------------------------------------------------- agreementindex
def test_agreementindex__documented_formula():
    # docstring: |s-2.5| + |e-2.5| = [2, 1, 2, 5]; d = 1 - 6/34
    assert of.agreementindex(E, S) == approx(1 - 6 / 34)


def test_agreementindex__perfect_simulation_is_one():
    # identity: numerator is zero
    assert of.agreementindex(E, E) == approx(1.0)


def test_agreementindex__observed_mean_as_simulation_is_zero():
    # identity: numerator and denominator are both Sum(e - mean e)^2
    assert of.agreementindex(E, [2.5] * 4) == approx(0.0)


def test_agreementindex__bounded_between_zero_and_one():
    # Willmott (1981), cited in docstring: d lies in [0, 1] (triangle inequality)
    assert 0.0 <= of.agreementindex(E, [40.0, -3.0, 8.0, 0.0]) <= 1.0


# ---------------------------------------------------------------- covariance
def test_covariance__documented_formula():
    # docstring: (1/N) * 7, population form
    assert of.covariance(E, S) == approx(1.75)


def test_covariance__with_itself_is_population_variance():
    # identity: cov(x, x) = var(x) = 5/4
    assert of.covariance(E, E) == approx(1.25)


def test_covariance__constant_series_is_zero():
    # identity: deviations of a constant are zero
    assert of.covariance(E, [7.0] * 4) == approx(0.0)


def test_covariance__shift_invariant():
    # identity: offsets cancel with the means
    got = of.covariance([v + 10 for v in E], [v - 4 for v in S])
    assert got == approx(1.75)


# ---------------------------------------------------------------- decomposed_mse
def test_decomposed_mse__documented_formula():
    # docstring: bias^2 + SDSD + LCS with population sigma
    se, ss = np.sqrt(5 / 4), np.sqrt(11 / 4)
    expected = 1.0 + (se - ss) ** 2 + 2 * se * ss * (1 - R)
    assert of.decomposed_mse(E, S) == approx(expected)


def test_decomposed_mse__equals_mse():
    # Kobayashi and Salam (2000), cited: the components add up to the MSE = 6/4
    assert of.decomposed_mse(E, S) == approx(1.5)


def test_decomposed_mse__perfect_simulation_is_zero():
    # identity: every component vanishes
    assert of.decomposed_mse(E, E) == approx(0.0, abs=1e-12)


def test_decomposed_mse__pure_offset_is_bias_squared():
    # identity: equal sigma and r = 1 leave only bias^2
    assert of.decomposed_mse(E, [v + 3 for v in E]) == approx(9.0)


# ---------------------------------------------------------------- kge
# Gupta et al. (2009), cited: KGE = 1 - sqrt((r-1)^2 + (a-1)^2 + (b-1)^2),
# a = sigma_s / sigma_e, b = mu_s / mu_e
def test_kge__paper_formula():
    a, b = np.sqrt(11 / 5), 3.5 / 2.5
    expected = 1 - np.sqrt((R - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2)
    assert of.kge(E, S) == approx(expected)


def test_kge__return_all_gives_components():
    # docstring order: kge, then cc, alpha, beta
    kge, cc, alpha, beta = of.kge(E, S, return_all=True)
    assert (cc, alpha, beta) == approx((R, np.sqrt(11 / 5), 1.4))
    assert kge == approx(of.kge(E, S))


def test_kge__perfect_simulation_is_one():
    # identity: r = a = b = 1
    assert of.kge(E, E) == approx(1.0)


def test_kge__doubled_simulation():
    # paper formula: r = 1, a = 2, b = 2 gives 1 - sqrt(2)
    assert of.kge(E, [2 * v for v in E]) == approx(1 - np.sqrt(2))


# ---------------------------------------------------------------- kge_non_parametric
# Pool et al. (2018), cited: r is Spearman's rank correlation,
# a = 1 - 0.5 Sum |sorted s/(n mean s) - sorted e/(n mean e)|, b = mean ratio
NP_S = [2.0, 1.0, 4.0, 8.0]


def test_kge_non_parametric__paper_components():
    # ranks differ by d^2 sum 2: r = 1 - 6*2/(4*15) = 0.8
    # normalised curves [1,2,4,8]/15 vs [1,2,3,4]/10: a = 13/15; b = 3.75/2.5
    _, cc, alpha, beta = of.kge_non_parametric(E, NP_S, return_all=True)
    assert (cc, alpha, beta) == approx((0.8, 13 / 15, 1.5))


def test_kge_non_parametric__paper_total():
    expected = 1 - np.sqrt(0.2**2 + (2 / 15) ** 2 + 0.5**2)
    assert of.kge_non_parametric(E, NP_S) == approx(expected)


def test_kge_non_parametric__perfect_simulation_is_one():
    # identity: r = a = b = 1
    assert of.kge_non_parametric(E, E) == approx(1.0)


def test_kge_non_parametric__monotonic_transform_keeps_rank_correlation():
    # identity: Spearman depends only on ranks
    _, cc, _, _ = of.kge_non_parametric(E, [v**3 for v in E], return_all=True)
    assert cc == approx(1.0)


def test_kge_non_parametric__tied_values_share_average_rank():
    # Spearman's definition with ties (midranks): s ranks [1.5, 1.5, 3, 4]
    # against [1, 2, 3, 4] gives r = 4.5 / sqrt(5 * 4.5) = sqrt(0.9)
    _, cc, _, _ = of.kge_non_parametric(E, [1.0, 1.0, 2.0, 3.0], return_all=True)
    assert cc == approx(np.sqrt(0.9))


# ---------------------------------------------------------------- rsr
# Moriasi et al. (2007), cited: RSR = RMSE / STDEV_obs
#   = sqrt(Sum(o - s)^2) / sqrt(Sum(o - mean o)^2)
def test_rsr__paper_formula():
    assert of.rsr(E, S) == approx(np.sqrt(6 / 5))


def test_rsr__perfect_simulation_is_zero():
    # identity
    assert of.rsr(E, E) == approx(0.0)


def test_rsr__observed_mean_as_simulation_is_one():
    # identity: numerator equals denominator
    assert of.rsr(E, [2.5] * 4) == approx(1.0)


def test_rsr__squared_equals_one_minus_nse():
    # identity from the two formulas: RSR^2 = 1 - NSE = 6/5
    assert of.rsr(E, S) ** 2 == approx(1 - of.nashsutcliffe(E, S))


# ---------------------------------------------------------------- volume_error
# docstring formula: Sum(s - e) / Sum(s)
# Arrays are used so the formula tests do not depend on list support, which
# is checked on its own below.
def test_volume_error__documented_formula():
    # 4 / 14
    assert of.volume_error(np.array(E), np.array(S)) == approx(4 / 14)


def test_volume_error__perfect_simulation_is_zero():
    # identity
    assert of.volume_error(np.array(E), np.array(E)) == approx(0.0)


def test_volume_error__doubled_simulation_is_one_half():
    # docstring: (20 - 10) / 20
    assert of.volume_error(np.array(E), 2 * np.array(E)) == approx(0.5)


def test_volume_error__equal_totals_give_zero():
    # docstring: indicator of long-term water balance; Sum(s - e) = 0
    assert of.volume_error(np.array(E), np.array(E[::-1])) == approx(0.0)


def test_volume_error__accepts_lists():
    # docstring: both parameters have type list
    assert of.volume_error(E, E) == approx(0.0)
