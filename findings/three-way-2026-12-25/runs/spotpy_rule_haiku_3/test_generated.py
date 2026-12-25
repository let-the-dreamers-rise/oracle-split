"""Unit tests for spotpy.objectivefunctions (every public function except calculate_all_functions).

Expected values come only from:
  - the formula written in each function's docstring,
  - the paper the docstring cites (cited in each test's comment), or
  - a mathematical identity.
They were worked out by hand from small datasets. Two datasets are used throughout:

  DATA_A: evaluation = [1, 2, 3, 4, 5], simulation = [2, 2, 4, 4, 6]
    sum(e) = 15, mean(e) = 3, sum(s) = 18, mean(s) = 3.6, N = 5
    e - s = [-1, 0, -1, 0, -1], sum(e - s) = -3, sum((e - s)^2) = 3
    sum((e - mean e)^2) = 10, sum((s - mean s)^2) = 11.2
    sum((e - mean e)(s - mean s)) = 10
    population std(e) = sqrt(2), population std(s) = sqrt(2.24)

  DATA_B: evaluation = [1, 2, 3, 4, 5], simulation = [1.5, 3, 2.5, 5, 4]
    no ties; Spearman rank correlation = 0.8 (rank differences d = [0, -1, 1, -1, 1])
"""

import numpy as np
import pytest

import spotpy.objectivefunctions as of

EVAL_A = [1.0, 2.0, 3.0, 4.0, 5.0]
SIM_A = [2.0, 2.0, 4.0, 4.0, 6.0]

EVAL_B = [1.0, 2.0, 3.0, 4.0, 5.0]
SIM_B = [1.5, 3.0, 2.5, 5.0, 4.0]


# ---------------------------------------------------------------- bias
# Source: bias docstring, Gupta and Sorooshian (1998): Bias = (1/N) sum(e_i - s_i).


def test_bias__matches_documented_formula_on_known_data():
    # (1/5) * (-3) = -0.6
    assert of.bias(EVAL_A, SIM_A) == pytest.approx(-0.6)


def test_bias__is_zero_for_identical_series():
    assert of.bias(EVAL_A, EVAL_A) == pytest.approx(0.0)


def test_bias__constant_offset_gives_negative_offset():
    # s = e + 2 gives e - s = -2 everywhere, so bias = -2.
    sim = [v + 2.0 for v in EVAL_A]
    assert of.bias(EVAL_A, sim) == pytest.approx(-2.0)


def test_bias__returns_float():
    assert isinstance(of.bias(EVAL_A, SIM_A), float)


# ---------------------------------------------------------------- pbias
# Source: pbias docstring: PBias = 100 * sum(e_i - s_i) / sum(e_i).


def test_pbias__matches_documented_formula_on_known_data():
    # 100 * (-3) / 15 = -20. The docstring formula has e - s in the numerator.
    assert of.pbias(EVAL_A, SIM_A) == pytest.approx(-20.0)


def test_pbias__is_zero_for_identical_series():
    assert of.pbias(EVAL_A, EVAL_A) == pytest.approx(0.0)


def test_pbias__scales_with_percent_of_observed_total():
    # s = 1.1 * e gives e - s = -0.1 e, so PBias = 100 * (-0.1) = -10.
    sim = [1.1 * v for v in EVAL_A]
    assert of.pbias(EVAL_A, sim) == pytest.approx(-10.0)


# ---------------------------------------------------------------- nashsutcliffe
# Source: nashsutcliffe docstring: NSE = 1 - sum((e - s)^2) / sum((e - mean e)^2).
# Nash and Sutcliffe (1970).


def test_nashsutcliffe__matches_documented_formula_on_known_data():
    # 1 - 3/10 = 0.7
    assert of.nashsutcliffe(EVAL_A, SIM_A) == pytest.approx(0.7)


def test_nashsutcliffe__is_one_for_perfect_simulation():
    assert of.nashsutcliffe(EVAL_A, EVAL_A) == pytest.approx(1.0)


def test_nashsutcliffe__is_zero_when_simulation_is_the_observed_mean():
    # Identity: predicting the mean of the observations gives NSE = 0.
    sim = [3.0] * 5
    assert of.nashsutcliffe(EVAL_A, sim) == pytest.approx(0.0)


# ---------------------------------------------------------------- lognashsutcliffe
# Source: lognashsutcliffe docstring formula, applied to logarithms (Krause et al. 2005 form).


def test_lognashsutcliffe__matches_documented_formula_with_literal_log_of_mean():
    # The docstring writes the denominator as sum((log e_i - log(mean e))^2).
    # Taken literally, with mean(e) = 3, this gives 0.65222...
    # Note: the docstring is ambiguous here. The code uses mean(log e) instead.
    e = np.array(EVAL_A)
    s = np.array(SIM_A)
    num = np.sum((np.log(s) - np.log(e)) ** 2)
    den = np.sum((np.log(e) - np.log(np.mean(e))) ** 2)
    expected = 1 - num / den
    assert of.lognashsutcliffe(EVAL_A, SIM_A) == pytest.approx(expected, rel=1e-9)


def test_lognashsutcliffe__is_one_for_perfect_simulation():
    assert of.lognashsutcliffe(EVAL_A, EVAL_A) == pytest.approx(1.0)


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    # Docstring: epsilon is added to simulation and evaluation before the logs.
    # Identity: f(e, s, eps=1) == f(e + 1, s + 1, eps=0).
    shifted_e = [v + 1.0 for v in EVAL_A]
    shifted_s = [v + 1.0 for v in SIM_A]
    assert of.lognashsutcliffe(EVAL_A, SIM_A, epsilon=1) == pytest.approx(
        of.lognashsutcliffe(shifted_e, shifted_s, epsilon=0), rel=1e-12
    )


# ---------------------------------------------------------------- log_p
# Source: log_p has no formula in its docstring. It is a log density. The Gaussian log
# density at residual r with sigma = 1 is -r^2/2 - log(sqrt(2*pi)). The scale is
# mean(e)/10, so mean(e) = 10 gives sigma = 1 and the test is unambiguous.


def test_log_p__zero_residual_gives_gaussian_log_normalizer():
    # sigma = 1, r = 0, so the mean log density is -0.5 * log(2*pi)
    ev = [8.0, 10.0, 12.0]  # mean 10 -> sigma = 1
    expected = -0.5 * np.log(2 * np.pi)
    assert of.log_p(ev, ev) == pytest.approx(expected)


def test_log_p__unit_residual_subtracts_half_squared_residual():
    # sigma = 1, r = -1 everywhere, so each term is -1/2 - 0.5*log(2*pi)
    ev = [8.0, 10.0, 12.0]
    sim = [9.0, 11.0, 13.0]
    expected = -0.5 - 0.5 * np.log(2 * np.pi)
    assert of.log_p(ev, sim) == pytest.approx(expected)


def test_log_p__is_mean_of_pointwise_log_density():
    # sigma = 1, residuals r = e - s = [0, -2, 0].
    # Mean of (-r^2/2 - 0.5 log 2pi) = (0 + (-2) + 0)/3 - 0.5 log 2pi = -2/3 - 0.5 log 2pi
    ev = [8.0, 10.0, 12.0]
    sim = [8.0, 12.0, 12.0]
    expected = -2.0 / 3.0 - 0.5 * np.log(2 * np.pi)
    assert of.log_p(ev, sim) == pytest.approx(expected)


# ---------------------------------------------------------------- correlationcoefficient
# Source: correlationcoefficient docstring: Pearson r = cov(e, s) / (sd(e) sd(s)).


def test_correlationcoefficient__matches_documented_formula_on_known_data():
    # sum of products of deviations = 10, sum of squares = 10 and 11.2
    # r = 10 / sqrt(10 * 11.2) = 10 / sqrt(112)
    assert of.correlationcoefficient(EVAL_A, SIM_A) == pytest.approx(10 / np.sqrt(112))


def test_correlationcoefficient__is_one_for_positive_linear_relation():
    sim = [2.0 * v + 5.0 for v in EVAL_A]
    assert of.correlationcoefficient(EVAL_A, sim) == pytest.approx(1.0)


def test_correlationcoefficient__is_minus_one_for_negative_linear_relation():
    sim = [-3.0 * v for v in EVAL_A]
    assert of.correlationcoefficient(EVAL_A, sim) == pytest.approx(-1.0)


def test_correlationcoefficient__is_invariant_to_affine_rescaling_of_simulation():
    # Identity: r(e, a*s + b) = r(e, s) for a > 0.
    sim = [0.5 * v + 7.0 for v in SIM_A]
    assert of.correlationcoefficient(EVAL_A, sim) == pytest.approx(
        of.correlationcoefficient(EVAL_A, SIM_A)
    )


# ---------------------------------------------------------------- rsquared
# Source: rsquared docstring: r^2 = (Pearson r)^2.


def test_rsquared__matches_documented_formula_on_known_data():
    # r^2 = 100 / 112
    assert of.rsquared(EVAL_A, SIM_A) == pytest.approx(100 / 112)


def test_rsquared__equals_squared_correlation_identity():
    r = of.correlationcoefficient(EVAL_A, SIM_A)
    assert of.rsquared(EVAL_A, SIM_A) == pytest.approx(r**2)


def test_rsquared__is_one_for_perfect_linear_relation():
    sim = [-2.0 * v + 1.0 for v in EVAL_A]
    assert of.rsquared(EVAL_A, sim) == pytest.approx(1.0)


def test_rsquared__is_never_negative():
    sim = [-3.0 * v for v in EVAL_A]
    assert of.rsquared(EVAL_A, sim) >= 0.0


# ---------------------------------------------------------------- mse
# Source: mse docstring: MSE = (1/N) sum((e_i - s_i)^2).


def test_mse__matches_documented_formula_on_known_data():
    # sum of squared differences = 3, N = 5, so 0.6
    assert of.mse(EVAL_A, SIM_A) == pytest.approx(0.6)


def test_mse__is_zero_for_identical_series():
    assert of.mse(EVAL_A, EVAL_A) == pytest.approx(0.0)


def test_mse__constant_offset_gives_square_of_offset():
    sim = [v + 2.0 for v in EVAL_A]
    assert of.mse(EVAL_A, sim) == pytest.approx(4.0)


# ---------------------------------------------------------------- rmse
# Source: rmse docstring: RMSE = sqrt((1/N) sum((e_i - s_i)^2)).


def test_rmse__matches_documented_formula_on_known_data():
    assert of.rmse(EVAL_A, SIM_A) == pytest.approx(np.sqrt(0.6))


def test_rmse__equals_square_root_of_mse_identity():
    assert of.rmse(EVAL_A, SIM_A) == pytest.approx(np.sqrt(of.mse(EVAL_A, SIM_A)))


def test_rmse__is_zero_for_identical_series():
    assert of.rmse(EVAL_A, EVAL_A) == pytest.approx(0.0)


# ---------------------------------------------------------------- mae
# Source: mae docstring: MAE = (1/N) sum(|e_i - s_i|).


def test_mae__matches_documented_formula_on_known_data():
    # |differences| = [1, 0, 1, 0, 1], sum 3, N 5
    assert of.mae(EVAL_A, SIM_A) == pytest.approx(0.6)


def test_mae__is_zero_for_identical_series():
    assert of.mae(EVAL_A, EVAL_A) == pytest.approx(0.0)


def test_mae__is_symmetric_in_arguments():
    assert of.mae(EVAL_A, SIM_A) == pytest.approx(of.mae(SIM_A, EVAL_A))


# ---------------------------------------------------------------- rrmse
# Source: rrmse docstring: RRMSE = RMSE / mean(e).


def test_rrmse__matches_documented_formula_on_known_data():
    # sqrt(0.6) / 3
    assert of.rrmse(EVAL_A, SIM_A) == pytest.approx(np.sqrt(0.6) / 3.0)


def test_rrmse__is_zero_for_identical_series():
    assert of.rrmse(EVAL_A, EVAL_A) == pytest.approx(0.0)


def test_rrmse__scales_inversely_with_observed_mean():
    # Scaling both series by 10 leaves RRMSE unchanged (RMSE and mean both scale by 10).
    ev10 = [10.0 * v for v in EVAL_A]
    sim10 = [10.0 * v for v in SIM_A]
    assert of.rrmse(ev10, sim10) == pytest.approx(of.rrmse(EVAL_A, SIM_A))


# ---------------------------------------------------------------- agreementindex
# Source: agreementindex docstring, Willmott (1981):
#   d = 1 - sum((e - s)^2) / sum((|s - mean e| + |e - mean e|)^2)


def test_agreementindex__matches_documented_formula_on_known_data():
    # numerator = 3; |s - 3| + |e - 3| = [3, 2, 1, 2, 5], squares sum to 43
    # d = 1 - 3/43 = 40/43
    assert of.agreementindex(EVAL_A, SIM_A) == pytest.approx(40 / 43)


def test_agreementindex__is_one_for_perfect_simulation():
    assert of.agreementindex(EVAL_A, EVAL_A) == pytest.approx(1.0)


def test_agreementindex__lies_between_zero_and_one_for_this_data():
    assert 0.0 <= of.agreementindex(EVAL_A, SIM_A) <= 1.0


# ---------------------------------------------------------------- covariance
# Source: covariance docstring: Cov = (1/N) sum((e_i - mean e)(s_i - mean s)), population form.


def test_covariance__matches_documented_formula_on_known_data():
    # sum of deviation products = 10, N = 5, so 2.0
    assert of.covariance(EVAL_A, SIM_A) == pytest.approx(2.0)


def test_covariance__of_series_with_itself_is_population_variance():
    # Identity: Cov(e, e) = Var(e) = sum((e - mean)^2) / N = 10 / 5 = 2
    assert of.covariance(EVAL_A, EVAL_A) == pytest.approx(2.0)


def test_covariance__is_unchanged_by_adding_constant_to_simulation():
    sim = [v + 100.0 for v in SIM_A]
    assert of.covariance(EVAL_A, sim) == pytest.approx(2.0)


# ---------------------------------------------------------------- decomposed_mse
# Source: decomposed_mse docstring, Kobayashi and Salam (2000):
#   dMSE = bias^2 + (sd(e) - sd(s))^2 + 2 sd(e) sd(s) (1 - r)
# Identity: dMSE equals MSE exactly.


def test_decomposed_mse__matches_documented_formula_on_known_data():
    # bias^2 = 0.36
    # sd(e) = sqrt(2), sd(s) = sqrt(2.24), r = 10 / sqrt(112)
    e_sd, s_sd = np.sqrt(2.0), np.sqrt(2.24)
    r = 10 / np.sqrt(112)
    expected = 0.36 + (e_sd - s_sd) ** 2 + 2 * e_sd * s_sd * (1 - r)
    assert of.decomposed_mse(EVAL_A, SIM_A) == pytest.approx(expected, rel=1e-9)


def test_decomposed_mse__equals_mse_identity():
    assert of.decomposed_mse(EVAL_A, SIM_A) == pytest.approx(0.6, rel=1e-9)


def test_decomposed_mse__is_zero_for_identical_series():
    assert of.decomposed_mse(EVAL_A, EVAL_A) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- kge
# Source: kge docstring, Gupta, Kling, Yilmaz and Martinez (2009):
#   KGE = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2)
#   alpha = sd(s) / sd(e), beta = mean(s) / mean(e)


def test_kge__matches_documented_formula_on_known_data():
    r = 10 / np.sqrt(112)
    alpha = np.sqrt(2.24) / np.sqrt(2.0)  # = sqrt(1.12)
    beta = 18.0 / 15.0
    expected = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    assert of.kge(EVAL_A, SIM_A) == pytest.approx(expected, rel=1e-9)


def test_kge__is_one_for_perfect_simulation():
    assert of.kge(EVAL_A, EVAL_A) == pytest.approx(1.0)


def test_kge__return_all_gives_components_from_formula():
    value, cc, alpha, beta = of.kge(EVAL_A, SIM_A, return_all=True)
    assert cc == pytest.approx(10 / np.sqrt(112))
    assert alpha == pytest.approx(np.sqrt(1.12))
    assert beta == pytest.approx(1.2)
    assert value == pytest.approx(
        1 - np.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    )


# ---------------------------------------------------------------- kge_non_parametric
# Source: kge_non_parametric docstring, Pool, Vis and Seibert (2018):
#   KGE_np = 1 - sqrt((r_s - 1)^2 + (alpha_np - 1)^2 + (beta - 1)^2)
#   r_s = Spearman rank correlation
#   alpha_np = 1 - 0.5 * sum |FDC_sim - FDC_obs|, with flow duration curves normalised
#              by total flow (each sorted value divided by mean * N)
#   beta = mean(s) / mean(e)
# DATA_B has no ties, so the Spearman value is 1 - 6 sum(d^2) / (N (N^2 - 1)) = 0.8.


def test_kge_non_parametric__matches_documented_formula_on_known_data():
    # r_s = 0.8. alpha_np = 0.95 (sum of |normalised FDC differences| = 0.1, times 0.5).
    # beta = 3.2 / 3
    alpha = 0.95
    beta = 3.2 / 3.0
    expected = 1 - np.sqrt((0.8 - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    assert of.kge_non_parametric(EVAL_B, SIM_B) == pytest.approx(expected, rel=1e-9)


def test_kge_non_parametric__return_all_gives_components_from_formula():
    value, cc, alpha, beta = of.kge_non_parametric(EVAL_B, SIM_B, return_all=True)
    assert cc == pytest.approx(0.8)
    assert alpha == pytest.approx(0.95)
    assert beta == pytest.approx(3.2 / 3.0)
    assert value == pytest.approx(
        1 - np.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    )


def test_kge_non_parametric__is_one_for_perfect_simulation():
    assert of.kge_non_parametric(EVAL_B, EVAL_B) == pytest.approx(1.0)


def test_kge_non_parametric__rank_correlation_is_one_for_monotone_transform():
    # Spearman r_s = 1 when simulation is a monotone increasing function of evaluation.
    # Here s = 2e is also proportional, so alpha_np = 1 and beta = 1 as well.
    sim = [2.0 * v for v in EVAL_B]
    value, cc, alpha, beta = of.kge_non_parametric(EVAL_B, sim, return_all=True)
    assert cc == pytest.approx(1.0)
    assert alpha == pytest.approx(1.0)
    assert beta == pytest.approx(2.0)
    assert value == pytest.approx(1 - np.sqrt(0 + 0 + 1.0))


# ---------------------------------------------------------------- rsr
# Source: rsr docstring, Moriasi et al. (2007):
#   RSR = sqrt(sum((e - s)^2)) / sqrt(sum((e - mean e)^2)), equivalently RMSE / sd(e).


def test_rsr__matches_documented_formula_on_known_data():
    # sqrt(3) / sqrt(10) = sqrt(0.3)
    assert of.rsr(EVAL_A, SIM_A) == pytest.approx(np.sqrt(0.3))


def test_rsr__equals_rmse_over_observed_standard_deviation_identity():
    assert of.rsr(EVAL_A, SIM_A) == pytest.approx(
        of.rmse(EVAL_A, SIM_A) / np.std(EVAL_A)
    )


def test_rsr__is_zero_for_perfect_simulation():
    assert of.rsr(EVAL_A, EVAL_A) == pytest.approx(0.0)


# ---------------------------------------------------------------- volume_error
# Source: volume_error docstring (Reynolds et al. 2017, J. Hydrology 550):
#   Ve = sum(simulation - evaluation) / sum(simulation)


def test_volume_error__matches_documented_formula_on_known_data():
    # sum(s - e) = 3, sum(s) = 18, so 3/18 = 1/6
    assert of.volume_error(EVAL_A, SIM_A) == pytest.approx(1 / 6)


def test_volume_error__matches_documented_formula_with_array_inputs():
    # Same data as a numpy array, to isolate the formula from list handling.
    # Ve = sum(s - e) / sum(s) = 3 / 18 = 1/6
    assert of.volume_error(np.array(EVAL_A), np.array(SIM_A)) == pytest.approx(1 / 6)


def test_volume_error__is_zero_for_identical_series():
    assert of.volume_error(EVAL_A, EVAL_A) == pytest.approx(0.0)


def test_volume_error__constant_scaling_of_simulation():
    # s = 2e gives sum(s - e) = sum(e) and sum(s) = 2 sum(e), so Ve = 1/2.
    sim = [2.0 * v for v in EVAL_A]
    assert of.volume_error(EVAL_A, sim) == pytest.approx(0.5)
