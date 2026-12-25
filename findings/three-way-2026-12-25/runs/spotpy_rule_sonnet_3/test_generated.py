"""Unit tests for spotpy.objectivefunctions.

Expected values come from the docstring formulas, the papers they cite, or
mathematical identities, never from the implementation's output.

Shared data, with the arithmetic done by hand:
    E = [1, 2, 3, 4]   mean 2.5, sum 10, E - mean = [-1.5, -.5, .5, 1.5]
    S = [2, 2, 5, 3]   mean 3,   sum 12, S - mean = [-1, -1, 2, 0]
    E - S = [-1, 0, -2, 1]: sum -2, sum of squares 6, sum of magnitudes 4
    squared deviations: E 5, S 6; sum of cross products 3
"""

import math

import numpy as np
import pytest

import spotpy.objectivefunctions as of

E = [1.0, 2.0, 3.0, 4.0]
S = [2.0, 2.0, 5.0, 3.0]
R = 3 / math.sqrt(5 * 6)  # Pearson formula applied to E, S


def approx(x):
    return pytest.approx(x, rel=1e-10, abs=1e-10)


def assert_no_number(func, evaluation, simulation):
    # Identity: the formulas pair e_i with s_i for i = 1..N, so they are
    # undefined for unequal lengths. The docstrings do not say how that is
    # signalled, so either an exception or NaN is accepted.
    try:
        result = func(evaluation, simulation)
    except (ValueError, TypeError):
        return
    assert np.isnan(result)


# ---------------------------------------------------------------- bias
def test_bias__matches_documented_formula():
    # Docstring: (1/N) sum(e - s) = -2/4
    assert of.bias(E, S) == approx(-0.5)


def test_bias__perfect_simulation_is_zero():
    # Identity: e - e = 0
    assert of.bias(E, E) == approx(0)


def test_bias__antisymmetric_in_arguments():
    # Identity: sum(e - s) = -sum(s - e)
    assert of.bias(S, E) == approx(0.5)


def test_bias__constant_offset():
    # Docstring formula with s = e + 3 gives -3
    assert of.bias(E, [x + 3 for x in E]) == approx(-3)


def test_bias__unequal_lengths_give_no_number():
    assert_no_number(of.bias, E, S[:-1])


# ---------------------------------------------------------------- pbias
def test_pbias__matches_documented_formula():
    # Docstring: 100 * sum(e - s) / sum(e) = 100 * -2 / 10
    assert of.pbias(E, S) == approx(-20)


def test_pbias__underestimate_is_positive():
    # Docstring formula with s = e/2: 100 * 5 / 10
    assert of.pbias(E, [x / 2 for x in E]) == approx(50)


def test_pbias__perfect_simulation_is_zero():
    # Identity: e - e = 0
    assert of.pbias(E, E) == approx(0)


def test_pbias__scale_invariant():
    # Identity: a common factor cancels in the documented ratio
    assert of.pbias([7 * x for x in E], [7 * x for x in S]) == approx(of.pbias(E, S))


def test_pbias__unequal_lengths_give_no_number():
    assert_no_number(of.pbias, E, S[:-1])


# ---------------------------------------------------------------- nashsutcliffe
def test_nashsutcliffe__matches_documented_formula():
    # Docstring: 1 - 6/5
    assert of.nashsutcliffe(E, S) == approx(-0.2)


def test_nashsutcliffe__perfect_simulation_is_one():
    # Identity: zero numerator
    assert of.nashsutcliffe(E, E) == approx(1)


def test_nashsutcliffe__mean_as_simulation_is_zero():
    # Identity: numerator equals denominator
    assert of.nashsutcliffe(E, [2.5] * 4) == approx(0)


def test_nashsutcliffe__shift_invariant():
    # Identity: a common offset cancels in e - s and e - mean(e)
    assert of.nashsutcliffe([x + 10 for x in E], [x + 10 for x in S]) == approx(-0.2)


def test_nashsutcliffe__unequal_lengths_give_no_number():
    assert_no_number(of.nashsutcliffe, E, S[:-1])


# ---------------------------------------------------------------- lognashsutcliffe
def test_lognashsutcliffe__denominator_uses_log_of_mean():
    # Docstring denominator: sum (log e_i - log(mean e))^2, the log of the
    # mean rather than the mean of the logs. The docstring formula has a stray
    # trailing "-1)*-1"; only its "1 - numerator/denominator" part is used.
    e, s = [1.0, 1.0, 8.0], [1.0, 2.0, 4.0]
    log_mean = math.log(10 / 3)
    num = 2 * math.log(2) ** 2
    den = 2 * (0 - log_mean) ** 2 + (math.log(8) - log_mean) ** 2
    assert of.lognashsutcliffe(e, s) == approx(1 - num / den)


def test_lognashsutcliffe__perfect_simulation_is_one():
    # Identity: zero numerator
    assert of.lognashsutcliffe(E, E) == approx(1)


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    # Docstring: epsilon "is added to simulation and evaluation data"
    shifted = of.lognashsutcliffe([x + 0.5 for x in E], [x + 0.5 for x in S])
    assert of.lognashsutcliffe(E, S, epsilon=0.5) == approx(shifted)


def test_lognashsutcliffe__epsilon_handles_zeros():
    # Docstring: epsilon is for data with zeros; a perfect fit is then 1
    data = [0.0, 1.0, 2.0]
    assert of.lognashsutcliffe(data, data, epsilon=0.1) == approx(1)


def test_lognashsutcliffe__unequal_lengths_give_no_number():
    assert_no_number(of.lognashsutcliffe, E, S[:-1])


# ---------------------------------------------------------------- log_p
# The docstring gives only "Logarithmic probability distribution": no
# distribution, scale or paper. No numeric value can be derived, so these
# tests check weak properties only.
def test_log_p__returns_finite_scalar():
    # Identity: the log of a positive, finite probability density is finite
    result = of.log_p(E, S)
    assert np.ndim(result) == 0 and np.isfinite(result)


def test_log_p__closer_simulation_is_more_probable():
    # Assumption (not documented): probability of the observations is higher
    # for a simulation that matches them than for one far from them
    assert of.log_p(E, E) > of.log_p(E, [x + 1 for x in E])


def test_log_p__invariant_to_pair_order():
    # Identity: reordering (e_i, s_i) pairs leaves a joint/mean probability
    # of independent points unchanged
    assert of.log_p(E[::-1], S[::-1]) == approx(of.log_p(E, S))


def test_log_p__unequal_lengths_give_no_number():
    assert_no_number(of.log_p, E, S[:-1])


# ---------------------------------------------------------------- correlationcoefficient
def test_correlationcoefficient__matches_documented_formula():
    # Docstring Pearson formula
    assert of.correlationcoefficient(E, S) == approx(R)


def test_correlationcoefficient__linear_increasing_is_one():
    # Identity: s = a*e + b with a > 0 gives r = 1
    assert of.correlationcoefficient(E, [2 * x + 1 for x in E]) == approx(1)


def test_correlationcoefficient__linear_decreasing_is_minus_one():
    # Identity: s = -e gives r = -1
    assert of.correlationcoefficient(E, [-x for x in E]) == approx(-1)


def test_correlationcoefficient__symmetric():
    # Identity: the formula is symmetric in e and s
    assert of.correlationcoefficient(S, E) == approx(R)


def test_correlationcoefficient__unequal_lengths_give_no_number():
    assert_no_number(of.correlationcoefficient, E, S[:-1])


# ---------------------------------------------------------------- rsquared
def test_rsquared__matches_documented_formula():
    # Docstring: r^2 = 9/30
    assert of.rsquared(E, S) == approx(0.3)


def test_rsquared__perfect_negative_relation_is_one():
    # Identity: (-1)^2 = 1
    assert of.rsquared(E, [-x for x in E]) == approx(1)


def test_rsquared__uncorrelated_is_zero():
    # Pearson formula: deviations of [1,-1,-1,1] are orthogonal to those of E
    assert of.rsquared(E, [1.0, -1.0, -1.0, 1.0]) == approx(0)


def test_rsquared__unequal_lengths_give_no_number():
    assert_no_number(of.rsquared, E, S[:-1])


# ---------------------------------------------------------------- mse
def test_mse__matches_documented_formula():
    # Docstring: 6/4
    assert of.mse(E, S) == approx(1.5)


def test_mse__perfect_simulation_is_zero():
    # Identity
    assert of.mse(E, E) == approx(0)


def test_mse__symmetric():
    # Identity: (e - s)^2 = (s - e)^2
    assert of.mse(S, E) == approx(1.5)


def test_mse__unequal_lengths_give_no_number():
    assert_no_number(of.mse, E, S[:-1])


# ---------------------------------------------------------------- rmse
def test_rmse__matches_documented_formula():
    # Docstring: sqrt(6/4)
    assert of.rmse(E, S) == approx(math.sqrt(1.5))


def test_rmse__constant_offset_gives_its_magnitude():
    # Identity: sqrt(c^2) = |c|
    assert of.rmse(E, [x - 3 for x in E]) == approx(3)


def test_rmse__perfect_simulation_is_zero():
    # Identity
    assert of.rmse(E, E) == approx(0)


def test_rmse__unequal_lengths_give_no_number():
    assert_no_number(of.rmse, E, S[:-1])


# ---------------------------------------------------------------- mae
def test_mae__matches_documented_formula():
    # Docstring: 4/4
    assert of.mae(E, S) == approx(1)


def test_mae__errors_do_not_cancel():
    # Docstring formula: errors of +1 and -1 average to magnitude 1
    assert of.mae([1.0, 2.0], [2.0, 1.0]) == approx(1)


def test_mae__perfect_simulation_is_zero():
    # Identity
    assert of.mae(E, E) == approx(0)


def test_mae__unequal_lengths_give_no_number():
    assert_no_number(of.mae, E, S[:-1])


# ---------------------------------------------------------------- rrmse
def test_rrmse__matches_documented_formula():
    # Docstring: RMSE / mean(e)
    assert of.rrmse(E, S) == approx(math.sqrt(1.5) / 2.5)


def test_rrmse__scale_invariant():
    # Identity: a common factor cancels
    scaled = of.rrmse([5 * x for x in E], [5 * x for x in S])
    assert scaled == approx(math.sqrt(1.5) / 2.5)


def test_rrmse__perfect_simulation_is_zero():
    # Identity
    assert of.rrmse(E, E) == approx(0)


def test_rrmse__unequal_lengths_give_no_number():
    assert_no_number(of.rrmse, E, S[:-1])


# ---------------------------------------------------------------- agreementindex
def test_agreementindex__matches_documented_formula():
    # Docstring (Willmott 1981): |s - 2.5| + |e - 2.5| = [2,1,3,2],
    # squares sum to 18, so d = 1 - 6/18
    assert of.agreementindex(E, S) == approx(2 / 3)


def test_agreementindex__perfect_simulation_is_one():
    # Identity: zero numerator
    assert of.agreementindex(E, E) == approx(1)


def test_agreementindex__mean_as_simulation_is_zero():
    # Identity: numerator and denominator are both sum (e - mean)^2
    assert of.agreementindex(E, [2.5] * 4) == approx(0)


def test_agreementindex__bounded_between_zero_and_one():
    # Willmott 1981: 0 <= d <= 1 (triangle inequality)
    assert 0 <= of.agreementindex(E, [40.0, -3.0, 0.0, 9.0]) <= 1


def test_agreementindex__unequal_lengths_give_no_number():
    assert_no_number(of.agreementindex, E, S[:-1])


# ---------------------------------------------------------------- covariance
def test_covariance__matches_documented_formula():
    # Docstring (divisor N, not N-1): 3/4
    assert of.covariance(E, S) == approx(0.75)


def test_covariance__with_itself_is_population_variance():
    # Identity: cov(e, e) = var(e) = 5/4
    assert of.covariance(E, E) == approx(1.25)


def test_covariance__constant_simulation_is_zero():
    # Identity: s - mean(s) = 0
    assert of.covariance(E, [7.0] * 4) == approx(0)


def test_covariance__unequal_lengths_give_no_number():
    assert_no_number(of.covariance, E, S[:-1])


# ---------------------------------------------------------------- decomposed_mse
def test_decomposed_mse__matches_documented_terms():
    # Docstring: bias^2 + (sd_e - sd_s)^2 + 2 sd_e sd_s (1 - r), with
    # population sd (Kobayashi and Salam 2000 divide by n)
    se, ss = math.sqrt(1.25), math.sqrt(1.5)
    expected = 0.25 + (se - ss) ** 2 + 2 * se * ss * (1 - R)
    assert of.decomposed_mse(E, S) == approx(expected)


def test_decomposed_mse__equals_mse():
    # Kobayashi and Salam 2000: the components add up to the MSE = 6/4
    assert of.decomposed_mse(E, S) == approx(1.5)


def test_decomposed_mse__perfect_simulation_is_zero():
    # Identity: MSE of a perfect fit is 0
    assert of.decomposed_mse(E, E) == approx(0)


def test_decomposed_mse__unequal_lengths_give_no_number():
    assert_no_number(of.decomposed_mse, E, S[:-1])


# ---------------------------------------------------------------- kge
# Gupta et al. 2009: 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2),
# alpha = sd_s/sd_e, beta = mean_s/mean_e
def test_kge__matches_gupta_2009():
    expected = 1 - math.sqrt((R - 1) ** 2 + (math.sqrt(6 / 5) - 1) ** 2 + 0.2**2)
    assert of.kge(E, S) == approx(expected)


def test_kge__return_all_gives_components_in_documented_order():
    # Docstring order: kge, cc, alpha, beta
    value, cc, alpha, beta = of.kge(E, S, return_all=True)
    assert (cc, alpha, beta) == approx((R, math.sqrt(1.2), 1.2))
    assert value == approx(1 - math.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + 0.04))


def test_kge__perfect_simulation_is_one():
    # Identity: r = alpha = beta = 1
    assert of.kge(E, E) == approx(1)


def test_kge__doubled_simulation():
    # Gupta 2009: s = 2e gives r = 1, alpha = 2, beta = 2
    assert of.kge(E, [2 * x for x in E]) == approx(1 - math.sqrt(2))


def test_kge__unequal_lengths_give_no_number():
    assert_no_number(of.kge, E, S[:-1])


# ---------------------------------------------------------------- kge_non_parametric
# Pool, Vis and Seibert 2018 (cited): r = Spearman rank correlation,
# alpha = 1 - 0.5 sum |sorted(s)/sum(s) - sorted(e)/sum(e)|,
# beta = mean_s/mean_e, combined as in KGE.
# The docstring also calls alpha "ratio of the standard deviation", which
# contradicts the cited paper; the paper's definition is tested here.
def test_kge_non_parametric__matches_pool_2018():
    # s = [2,1,5,4]: rank differences are all 1, rho = 1 - 6*4/(4*15) = 0.6
    # FDC differences [1,2,2,1]/60 give alpha = 0.95; beta = 3/2.5
    value, cc, alpha, beta = of.kge_non_parametric(
        E, [2.0, 1.0, 5.0, 4.0], return_all=True
    )
    assert (cc, alpha, beta) == approx((0.6, 0.95, 1.2))
    assert value == approx(1 - math.sqrt(0.4**2 + 0.05**2 + 0.2**2))


def test_kge_non_parametric__tied_values_use_average_ranks():
    # Spearman's definition with ties: average ranks, then Pearson.
    # s ranks [1.5,1.5,3,4] against [1,2,3,4] give 4.5/sqrt(5*4.5)
    _, cc, _, _ = of.kge_non_parametric(E, [1.0, 1.0, 2.0, 3.0], return_all=True)
    assert cc == approx(math.sqrt(0.9))


def test_kge_non_parametric__perfect_simulation_is_one():
    # Identity: rho = alpha = beta = 1
    assert of.kge_non_parametric(E, E) == approx(1)


def test_kge_non_parametric__doubled_simulation():
    # Pool 2018: scaling keeps ranks and the normalised FDC; only beta = 2
    assert of.kge_non_parametric(E, [2 * x for x in E]) == approx(0)


def test_kge_non_parametric__unequal_lengths_give_no_number():
    assert_no_number(of.kge_non_parametric, E, S[:-1])


# ---------------------------------------------------------------- rsr
def test_rsr__matches_moriasi_2007():
    # Moriasi et al.: sqrt(sum (o-s)^2) / sqrt(sum (o-mean)^2) = sqrt(6/5)
    assert of.rsr(E, S) == approx(math.sqrt(1.2))


def test_rsr__perfect_simulation_is_zero():
    # Identity
    assert of.rsr(E, E) == approx(0)


def test_rsr__mean_as_simulation_is_one():
    # Identity: numerator equals denominator
    assert of.rsr(E, [2.5] * 4) == approx(1)


def test_rsr__squared_complements_nse():
    # Identity from the two formulas: NSE = 1 - RSR^2
    assert 1 - of.rsr(E, S) ** 2 == approx(-0.2)


def test_rsr__unequal_lengths_give_no_number():
    assert_no_number(of.rsr, E, S[:-1])


# ---------------------------------------------------------------- volume_error
# Docstring: Sum(simulation - evaluation) / sum(simulation).
# Arrays are used except where list input itself is under test.
def test_volume_error__matches_documented_formula():
    # (12 - 10) / 12
    assert of.volume_error(np.array(E), np.array(S)) == approx(1 / 6)


def test_volume_error__doubled_simulation():
    # Docstring: (20 - 10) / 20
    assert of.volume_error(np.array(E), 2 * np.array(E)) == approx(0.5)


def test_volume_error__perfect_simulation_is_zero():
    # Identity
    assert of.volume_error(np.array(E), np.array(E)) == approx(0)


def test_volume_error__accepts_lists():
    # Docstring: both arguments have type list
    assert of.volume_error(E, E) == approx(0)


def test_volume_error__unequal_lengths_give_no_number():
    assert_no_number(of.volume_error, np.array(E), np.array(S[:-1]))
