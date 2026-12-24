"""Unit tests for spotpy.objectivefunctions, written from /tmp/p3/w188/SPEC.md only.

Expected values come from the documented formulas in the spec, from the paper
the docstring cites (kge, via Gupta et al. 2009), or from mathematical identities.
Where the spec does not define a quantity (e.g. the sample vs population
standard deviation, the exact formula for kge_non_parametric, the return shape of
return_all, the behaviour on empty input), the tests either accept every
convention the spec leaves open or check only identities.
"""

import math

import pytest

import spotpy.objectivefunctions as of


# Worked example used throughout: N = 3
#   e = [1, 2, 3]   (mean 2, sum 6, sum of squared deviations 2)
#   s = [2, 2, 5]   (mean 3, sum 9, sum of squared deviations 6)
#   e - s = [-1, 0, -2]
E = [1.0, 2.0, 3.0]
S = [2.0, 2.0, 5.0]


def _mean(xs):
    return sum(xs) / len(xs)


def _std(xs, ddof=0):
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


def _pearson(e, s):
    me, ms = _mean(e), _mean(s)
    num = sum((a - me) * (b - ms) for a, b in zip(e, s))
    den = math.sqrt(sum((a - me) ** 2 for a in e)) * math.sqrt(sum((b - ms) ** 2 for b in s))
    return num / den


def _rmse(e, s):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(e, s)) / len(e))


def _scale(xs, k):
    return [k * x for x in xs]


def _shift(xs, c):
    return [x + c for x in xs]


# ---------------------------------------------------------------- agreementindex
# d = 1 - sum((e-s)^2) / sum((|s-ebar| + |e-ebar|)^2)   (Willmott 1981)

def test_agreementindex__worked_example():
    # ebar = 2. Numerator: 1 + 0 + 4 = 5.
    # Denominator: (|2-2|+|1-2|)^2 + (|2-2|+|2-2|)^2 + (|5-2|+|3-2|)^2 = 1 + 0 + 16 = 17.
    assert of.agreementindex(E, S) == pytest.approx(1 - 5 / 17)


def test_agreementindex__perfect_match_is_one():
    # Identity: s = e makes the numerator 0 (denominator is positive for non-constant e).
    assert of.agreementindex(E, E) == pytest.approx(1.0)


def test_agreementindex__bounded_between_zero_and_one():
    # Each |e-s| <= |s-ebar| + |e-ebar| (triangle inequality), so the numerator
    # never exceeds the denominator, which gives 0 <= d <= 1.
    for sim in (S, [0.0, 4.0, 1.0], [10.0, -3.0, 2.5]):
        d = of.agreementindex(E, sim)
        assert -1e-12 <= d <= 1 + 1e-12


def test_agreementindex__accepts_python_lists_and_returns_scalar():
    result = of.agreementindex(list(E), list(S))
    assert isinstance(result, (float, int))
    assert result == pytest.approx(12 / 17)


# ---------------------------------------------------------------- bias
# Bias = (1/N) * sum(e_i - s_i)

def test_bias__worked_example():
    # e - s = [-1, 0, -2], mean = -1
    assert of.bias(E, S) == pytest.approx(-1.0)


def test_bias__zero_for_identical_series():
    assert of.bias(E, E) == pytest.approx(0.0, abs=1e-12)


def test_bias__antisymmetric_in_arguments():
    # bias(e, s) = -bias(s, e) follows from the formula.
    assert of.bias(S, E) == pytest.approx(-of.bias(E, S))


def test_bias__constant_offset_equals_negative_offset():
    # s = e + c gives e - s = -c for every i, so bias = -c.
    assert of.bias(E, _shift(E, 0.75)) == pytest.approx(-0.75)


def test_bias__matches_mean_of_differences():
    e = [3.0, 4.0, 5.0]
    s = [1.0, 2.0, 3.0]
    assert of.bias(e, s) == pytest.approx(2.0)


# ---------------------------------------------------------------- correlationcoefficient
# r = sum((e-ebar)(s-sbar)) / (sqrt(sum((e-ebar)^2)) * sqrt(sum((s-sbar)^2)))

def test_correlationcoefficient__worked_example():
    # Products of deviations: 1 + 0 + 2 = 3; sqrt(2) * sqrt(6) = sqrt(12); r = 3/sqrt(12) = sqrt(3)/2
    assert of.correlationcoefficient(E, S) == pytest.approx(math.sqrt(3) / 2)


def test_correlationcoefficient__identical_series_is_one():
    assert of.correlationcoefficient(E, E) == pytest.approx(1.0)


def test_correlationcoefficient__negated_series_is_minus_one():
    assert of.correlationcoefficient(E, _scale(E, -1.0)) == pytest.approx(-1.0)


def test_correlationcoefficient__invariant_under_positive_affine_map():
    # r(e, 2e + 1) = 1 because the map is a positive affine transform of e.
    assert of.correlationcoefficient(E, _shift(_scale(E, 2.0), 1.0)) == pytest.approx(1.0)


def test_correlationcoefficient__symmetric_and_bounded():
    r_es = of.correlationcoefficient(E, S)
    r_se = of.correlationcoefficient(S, E)
    assert r_es == pytest.approx(r_se)
    assert -1 - 1e-12 <= r_es <= 1 + 1e-12


# ---------------------------------------------------------------- covariance
# Covariance = (1/N) * sum((e-ebar)(s-sbar))

def test_covariance__worked_example():
    # Deviation products: 1 + 0 + 2 = 3; divided by N = 3 gives 1.
    assert of.covariance(E, S) == pytest.approx(1.0)


def test_covariance__self_covariance_is_population_variance():
    # cov(e, e) = (1/N) * sum((e-ebar)^2) = 2/3
    assert of.covariance(E, E) == pytest.approx(2 / 3)


def test_covariance__symmetric_in_arguments():
    assert of.covariance(E, S) == pytest.approx(of.covariance(S, E))


def test_covariance__scales_linearly_with_one_argument():
    # cov(e, 2e) = 2 * cov(e, e) = 4/3
    assert of.covariance(E, _scale(E, 2.0)) == pytest.approx(4 / 3)


def test_covariance__shift_invariant():
    assert of.covariance(_shift(E, 5.0), _shift(S, -3.0)) == pytest.approx(of.covariance(E, S))


# ---------------------------------------------------------------- decomposed_mse
# dMSE = bias^2 + SDSD + LCS,  SDSD = (sigma_e - sigma_s)^2,
# LCS = 2 sigma_e sigma_s (1 - r).
# The spec does not say whether sigma is the population (ddof=0) or sample (ddof=1)
# standard deviation, so the value tests accept either convention.

def _dmse(e, s, ddof):
    bias = _mean([a - b for a, b in zip(e, s)])
    se, ss = _std(e, ddof), _std(s, ddof)
    return bias ** 2 + (se - ss) ** 2 + 2 * se * ss * (1 - _pearson(e, s))


def test_decomposed_mse__worked_example_matches_documented_terms():
    # bias = -1, so bias^2 = 1. Under ddof=0 the total is 5/3; under ddof=1 it is 2.
    value = of.decomposed_mse(E, S)
    candidates = [_dmse(E, S, 0), _dmse(E, S, 1)]
    assert any(value == pytest.approx(c, rel=1e-9) for c in candidates)


def test_decomposed_mse__worked_example_closed_form():
    # Only the bias term is convention-free in closed form: the total is at least bias^2 = 1.
    assert of.decomposed_mse(E, S) >= 1.0 - 1e-12


def test_decomposed_mse__identical_series_is_zero():
    # bias = 0, sigma_e = sigma_s, r = 1: every term vanishes, for either ddof.
    assert of.decomposed_mse(E, E) == pytest.approx(0.0, abs=1e-12)


def test_decomposed_mse__constant_offset_gives_squared_offset():
    # s = e - c: bias = c, sigmas equal, r = 1, so the value is c^2 (ddof independent).
    e = [3.0, 4.0, 5.0]
    s = [1.0, 2.0, 3.0]
    assert of.decomposed_mse(e, s) == pytest.approx(4.0)


def test_decomposed_mse__nonnegative():
    # Each of the three terms is a square or a product of non-negative factors (1 - r >= 0).
    assert of.decomposed_mse(E, S) >= 0.0


# ---------------------------------------------------------------- kge
# Gupta et al. (2009), the paper cited by the docstring:
#   KGE = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)
#   alpha = sigma_s / sigma_e (ratio of standard deviations), beta = mu_s / mu_e (ratio of means).
# The spec text gives only the citation, so these expected values rely on that paper.

def test_kge__perfect_match_is_one():
    # r = 1, alpha = 1, beta = 1.
    assert of.kge(E, E) == pytest.approx(1.0)


def test_kge__scaled_simulation():
    # s = 2e: r = 1, alpha = 2, beta = 2, so KGE = 1 - sqrt(0 + 1 + 1) = 1 - sqrt(2).
    assert of.kge(E, _scale(E, 2.0)) == pytest.approx(1 - math.sqrt(2))


def test_kge__mean_offset_only_affects_beta():
    # s = e + 1: r = 1, alpha = 1, beta = 3/2 (simulated mean 3 over observed mean 2),
    # so KGE = 1 - |3/2 - 1| = 0.5.
    assert of.kge(E, _shift(E, 1.0)) == pytest.approx(0.5)


def test_kge__worked_example_matches_components():
    r = _pearson(E, S)
    alpha = _std(S) / _std(E)  # ddof cancels in the ratio
    beta = _mean(S) / _mean(E)
    expected = 1 - math.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    assert of.kge(E, S) == pytest.approx(expected, rel=1e-9)


def test_kge__at_most_one():
    assert of.kge(E, S) <= 1.0 + 1e-12


# ---------------------------------------------------------------- kge_non_parametric
# The spec gives the citation (Pool, Vis and Seibert 2018) but no formula for the
# non-parametric components, so only identity-based checks are made.

def test_kge_non_parametric__perfect_match_is_one():
    # Every component equals 1 when s = e.
    assert of.kge_non_parametric(E, E) == pytest.approx(1.0)


def test_kge_non_parametric__default_return_all_is_false():
    # return_all defaults to False, so the default call matches the explicit call.
    assert of.kge_non_parametric(E, S) == pytest.approx(of.kge_non_parametric(E, S, return_all=False))


def test_kge_non_parametric__accepts_lists_without_error():
    value = of.kge_non_parametric(list(E), list(S))
    assert value is not None


# ---------------------------------------------------------------- log_p
# The spec gives only the title "Logarithmic probability distribution" and rtype float.
# No formula or value is documented, so no value test is written.

def test_log_p__returns_a_real_scalar():
    result = of.log_p(E, S)
    assert isinstance(result, (float, int))


def test_log_p__deterministic_for_same_input():
    assert of.log_p(E, S) == of.log_p(E, S)


def test_log_p__does_not_modify_inputs():
    e = list(E)
    s = list(S)
    of.log_p(e, s)
    assert e == E
    assert s == S


# ---------------------------------------------------------------- lognashsutcliffe
# The spec's formula is malformed (the closing parentheses are garbled), and the
# denominator is written with log(ebar), which may mean log of the mean or the mean
# of logs. Only identity-based tests are written.

def test_lognashsutcliffe__perfect_match_is_one():
    assert of.lognashsutcliffe(E, E) == pytest.approx(1.0)


def test_lognashsutcliffe__perfect_match_is_one_with_epsilon():
    assert of.lognashsutcliffe(E, E, epsilon=0.5) == pytest.approx(1.0)


def test_lognashsutcliffe__scale_invariant_on_log_scale():
    # log(k e) - log(k s) = log e - log s, and the denominator is also unchanged
    # when all logs shift by log k. So the value is invariant under k > 0.
    assert of.lognashsutcliffe(_scale(E, 3.0), _scale(S, 3.0)) == pytest.approx(
        of.lognashsutcliffe(E, S), rel=1e-9
    )


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    # The docstring says epsilon is added to simulation and evaluation data.
    assert of.lognashsutcliffe(E, S, epsilon=0.5) == pytest.approx(
        of.lognashsutcliffe(_shift(E, 0.5), _shift(S, 0.5)), rel=1e-9
    )


def test_lognashsutcliffe__default_epsilon_is_zero():
    assert of.lognashsutcliffe(E, S) == pytest.approx(of.lognashsutcliffe(E, S, epsilon=0), rel=1e-12)


# ---------------------------------------------------------------- mae
# MAE = (1/N) * sum(|e_i - s_i|)

def test_mae__worked_example():
    # |e - s| = [1, 0, 2], mean = 1
    assert of.mae(E, S) == pytest.approx(1.0)


def test_mae__zero_for_identical_series():
    assert of.mae(E, E) == pytest.approx(0.0, abs=1e-12)


def test_mae__symmetric_in_arguments():
    assert of.mae(E, S) == pytest.approx(of.mae(S, E))


def test_mae__shift_invariant():
    assert of.mae(_shift(E, 4.0), _shift(S, 4.0)) == pytest.approx(of.mae(E, S))


def test_mae__at_least_absolute_bias():
    # |mean(e - s)| <= mean(|e - s|) by the triangle inequality.
    assert of.mae(E, S) >= abs(of.bias(E, S)) - 1e-12


# ---------------------------------------------------------------- mse
# MSE = (1/N) * sum((e_i - s_i)^2)

def test_mse__worked_example():
    # (1 + 0 + 4) / 3 = 5/3
    assert of.mse(E, S) == pytest.approx(5 / 3)


def test_mse__zero_for_identical_series():
    assert of.mse(E, E) == pytest.approx(0.0, abs=1e-12)


def test_mse__equals_rmse_squared():
    assert of.mse(E, S) == pytest.approx(of.rmse(E, S) ** 2)


def test_mse__quadratic_scaling():
    # mse(k e, k s) = k^2 mse(e, s)
    assert of.mse(_scale(E, 2.0), _scale(S, 2.0)) == pytest.approx(4 * of.mse(E, S))


def test_mse__symmetric_in_arguments():
    assert of.mse(E, S) == pytest.approx(of.mse(S, E))


# ---------------------------------------------------------------- nashsutcliffe
# NSE = 1 - sum((e-s)^2) / sum((e-ebar)^2)

def test_nashsutcliffe__worked_example():
    # 1 - 5 / 2 = -1.5
    assert of.nashsutcliffe(E, S) == pytest.approx(-1.5)


def test_nashsutcliffe__perfect_match_is_one():
    assert of.nashsutcliffe(E, E) == pytest.approx(1.0)


def test_nashsutcliffe__mean_predictor_gives_zero():
    # Identity: simulating the observed mean everywhere gives numerator = denominator, so NSE = 0.
    assert of.nashsutcliffe(E, [2.0, 2.0, 2.0]) == pytest.approx(0.0, abs=1e-12)


def test_nashsutcliffe__equals_one_minus_mse_over_variance():
    # Dividing numerator and denominator by N: NSE = 1 - mse / (population variance of e).
    var_e = _std(E) ** 2  # 2/3
    assert of.nashsutcliffe(E, S) == pytest.approx(1 - of.mse(E, S) / var_e)


def test_nashsutcliffe__scale_invariant():
    assert of.nashsutcliffe(_scale(E, 5.0), _scale(S, 5.0)) == pytest.approx(of.nashsutcliffe(E, S))


# ---------------------------------------------------------------- pbias
# PBias = 100 * sum(e_i - s_i) / sum(e_i)

def test_pbias__worked_example():
    # sum(e - s) = -3, sum(e) = 6, so PBias = -50
    assert of.pbias(E, S) == pytest.approx(-50.0)


def test_pbias__zero_for_identical_series():
    assert of.pbias(E, E) == pytest.approx(0.0, abs=1e-12)


def test_pbias__doubled_simulation_gives_minus_hundred():
    # sum(e - 2e) = -sum(e), so PBias = 100 * (-1) = -100
    assert of.pbias(E, _scale(E, 2.0)) == pytest.approx(-100.0)


def test_pbias__scale_invariant():
    assert of.pbias(_scale(E, 3.0), _scale(S, 3.0)) == pytest.approx(of.pbias(E, S))


def test_pbias__uses_evaluation_sum_in_denominator():
    # Denominator is sum(e): swapping arguments changes the denominator to sum(S) = 9,
    # so pbias(S, E) = 100 * sum(S - E) / sum(S) = 100 * 3 / 9.
    assert of.pbias(S, E) == pytest.approx(100 * 3 / 9)


# ---------------------------------------------------------------- rmse
# RMSE = sqrt((1/N) * sum((e_i - s_i)^2))

def test_rmse__worked_example():
    assert of.rmse(E, S) == pytest.approx(math.sqrt(5 / 3))


def test_rmse__zero_for_identical_series():
    assert of.rmse(E, E) == pytest.approx(0.0, abs=1e-12)


def test_rmse__is_square_root_of_mse():
    assert of.rmse(E, S) == pytest.approx(math.sqrt(of.mse(E, S)))


def test_rmse__linear_scaling():
    assert of.rmse(_scale(E, 2.0), _scale(S, 2.0)) == pytest.approx(2 * of.rmse(E, S))


def test_rmse__at_least_mae_and_absolute_bias():
    # RMSE >= MAE and RMSE >= |bias| (power-mean inequalities).
    assert of.rmse(E, S) >= of.mae(E, S) - 1e-12
    assert of.rmse(E, S) >= abs(of.bias(E, S)) - 1e-12


# ---------------------------------------------------------------- rrmse
# RRMSE = RMSE / ebar, where ebar is the mean of the evaluation data

def test_rrmse__worked_example():
    # ebar = 2
    assert of.rrmse(E, S) == pytest.approx(math.sqrt(5 / 3) / 2)


def test_rrmse__zero_for_identical_series():
    assert of.rrmse(E, E) == pytest.approx(0.0, abs=1e-12)


def test_rrmse__scale_invariant():
    assert of.rrmse(_scale(E, 4.0), _scale(S, 4.0)) == pytest.approx(of.rrmse(E, S))


def test_rrmse__denominator_is_mean_of_first_argument():
    # With arguments swapped, the denominator is mean(S) = 3.
    assert of.rrmse(S, E) == pytest.approx(math.sqrt(5 / 3) / 3)


# ---------------------------------------------------------------- rsquared
# r^2 = (Pearson r)^2

def test_rsquared__worked_example():
    # r = sqrt(3)/2, so r^2 = 3/4
    assert of.rsquared(E, S) == pytest.approx(0.75)


def test_rsquared__equals_squared_correlationcoefficient():
    assert of.rsquared(E, S) == pytest.approx(of.correlationcoefficient(E, S) ** 2)


def test_rsquared__perfect_linear_relation_is_one():
    assert of.rsquared(E, _shift(_scale(E, 2.0), 1.0)) == pytest.approx(1.0)


def test_rsquared__negated_series_is_one():
    # r = -1 gives r^2 = 1.
    assert of.rsquared(E, _scale(E, -1.0)) == pytest.approx(1.0)


def test_rsquared__bounded_between_zero_and_one():
    value = of.rsquared(E, S)
    assert -1e-12 <= value <= 1 + 1e-12


# ---------------------------------------------------------------- rsr
# RSR = RMSE / standard deviation of the observations (name and docstring only; no formula).
# The spec does not say whether that standard deviation is ddof=0 or ddof=1, so the
# value test accepts either. The spec is silent on scale behaviour, but both RMSE and
# the standard deviation scale linearly, so the ratio is scale-invariant by identity.

def test_rsr__worked_example_matches_rmse_over_observed_std():
    value = of.rsr(E, S)
    # ddof=0: sqrt(5/3) / sqrt(2/3) = sqrt(5/2); ddof=1: sqrt(5/3) / 1
    candidates = [math.sqrt(5 / 2), math.sqrt(5 / 3)]
    assert any(value == pytest.approx(c, rel=1e-9) for c in candidates)


def test_rsr__zero_for_identical_series():
    assert of.rsr(E, E) == pytest.approx(0.0, abs=1e-12)


def test_rsr__scale_invariant():
    assert of.rsr(_scale(E, 3.0), _scale(S, 3.0)) == pytest.approx(of.rsr(E, S))


def test_rsr__shift_invariant():
    assert of.rsr(_shift(E, 10.0), _shift(S, 10.0)) == pytest.approx(of.rsr(E, S))


def test_rsr__nonnegative():
    assert of.rsr(E, S) >= 0.0


# ---------------------------------------------------------------- volume_error
# Ve = sum(simulation - evaluation) / sum(simulation)   (as written in the spec's math block)
# Note: the spec's denominator is sum(simulation), which differs from pbias.

def test_volume_error__worked_example():
    # sum(s - e) = 3, sum(s) = 9, so Ve = 1/3
    assert of.volume_error(E, S) == pytest.approx(1 / 3)


def test_volume_error__zero_for_identical_series():
    assert of.volume_error(E, E) == pytest.approx(0.0, abs=1e-12)


def test_volume_error__doubled_simulation_gives_one_half():
    # sum(2e - e) = sum(e) = 6, sum(2e) = 12, so Ve = 1/2
    assert of.volume_error(E, _scale(E, 2.0)) == pytest.approx(0.5)


def test_volume_error__swapping_arguments_uses_new_simulation_sum():
    # volume_error(S, E): sum(E - S) / sum(E) = -3 / 6 = -0.5
    assert of.volume_error(S, E) == pytest.approx(-0.5)


def test_volume_error__sign_follows_simulation_excess():
    # Simulation above observation (S over E here) gives a positive value.
    assert of.volume_error(E, S) > 0
    assert of.volume_error(S, E) < 0
