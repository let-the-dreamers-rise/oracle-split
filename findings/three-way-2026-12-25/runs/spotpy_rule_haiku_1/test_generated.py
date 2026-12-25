"""
Unit tests for the public functions of spotpy/objectivefunctions.py.

Expected values are derived by hand from the formulas in each function's
docstring, from the paper that docstring cites, or from a mathematical identity.
Each test names its source in a comment. Where the implementation disagrees with
its documentation, the test follows the documentation and is expected to fail.
"""

import numpy as np
import pytest

import spotpy.objectivefunctions as of


# Small data sets with values that can be checked by hand.
#   E3 / S3 : e=[1,2,3], s=[1,3,2]            (mean e = 2, mean s = 2)
#   D4      : e=[1,2,3,4], s=[2,2,2,2]        (mean e = 2.5, sum e = 10)
#   C4      : e=[1,2,3,4], s=[1,2,3,5]        (mean e = 2.5, mean s = 2.75)
E3 = [1.0, 2.0, 3.0]
S3_SWAPPED = [1.0, 3.0, 2.0]
E4 = [1.0, 2.0, 3.0, 4.0]
S4_CONST2 = [2.0, 2.0, 2.0, 2.0]
S4_C = [1.0, 2.0, 3.0, 5.0]


# ---------------------------------------------------------------- bias
# Docstring formula (Gupta et al. / Sorooshian 1998): Bias = (1/N) sum(e_i - s_i).

def test_bias__hand_computed_example():
    # e - s = [-1, 0, 1, 2], sum = 2, N = 4 -> bias = 0.5
    assert of.bias(E4, S4_CONST2) == pytest.approx(0.5, rel=1e-12)


def test_bias__identical_series_is_zero():
    # Identity: e - e = 0 for every i, so the mean is 0.
    assert of.bias(E4, E4) == pytest.approx(0.0, abs=1e-12)


def test_bias__antisymmetric_in_arguments():
    # Identity from the formula: bias(e, s) = -bias(s, e).
    assert of.bias(E4, S4_CONST2) == pytest.approx(-of.bias(S4_CONST2, E4), rel=1e-12)


def test_bias__constant_offset_equals_offset():
    # s = e + 3 gives e_i - s_i = -3 for all i, so bias = -3.
    sim = [v + 3.0 for v in E4]
    assert of.bias(E4, sim) == pytest.approx(-3.0, rel=1e-12)


def test_bias__length_mismatch_returns_nan():
    # Length check in the implementation; the docstring gives no explicit rule.
    # NaN is the only sensible return for unequal lengths.
    assert np.isnan(of.bias([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- pbias
# Docstring formula: PBias = 100 * sum(e_i - s_i) / sum(e_i).

def test_pbias__hand_computed_example():
    # sum(e - s) = 2, sum(e) = 10 -> PBias = 100 * 2 / 10 = 20
    assert of.pbias(E4, S4_CONST2) == pytest.approx(20.0, rel=1e-12)


def test_pbias__double_simulation_gives_minus_hundred():
    # s = 2e: sum(e - s) = -sum(e), so PBias = 100 * (-sum e) / sum e = -100
    sim = [2.0 * v for v in E4]
    assert of.pbias(E4, sim) == pytest.approx(-100.0, rel=1e-12)


def test_pbias__identical_series_is_zero():
    # Identity: e - e = 0.
    assert of.pbias(E4, E4) == pytest.approx(0.0, abs=1e-12)


def test_pbias__length_mismatch_returns_nan():
    assert np.isnan(of.pbias([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- nashsutcliffe
# Docstring formula: NSE = 1 - sum((e-s)^2) / sum((e - mean(e))^2).

def test_nashsutcliffe__hand_computed_example():
    # sum((e-s)^2) = 1+0+1+4 = 6; sum((e-2.5)^2) = 2.25+0.25+0.25+2.25 = 5
    # NSE = 1 - 6/5 = -0.2
    assert of.nashsutcliffe(E4, S4_CONST2) == pytest.approx(-0.2, rel=1e-12)


def test_nashsutcliffe__perfect_simulation_is_one():
    # Identity: e - e = 0 gives numerator 0, so NSE = 1.
    assert of.nashsutcliffe(E4, E4) == pytest.approx(1.0, rel=1e-12)


def test_nashsutcliffe__mean_predictor_is_zero():
    # Known property of the formula: predicting mean(e) everywhere gives
    # numerator = sum((e - mean)^2) = denominator, so NSE = 0.
    sim = [2.5] * 4
    assert of.nashsutcliffe(E4, sim) == pytest.approx(0.0, abs=1e-12)


def test_nashsutcliffe__length_mismatch_returns_nan():
    assert np.isnan(of.nashsutcliffe([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- lognashsutcliffe
# Docstring formula: log-NSE = 1 - sum((ln e - ln s)^2) / sum((ln e - mean(ln e))^2).

def test_lognashsutcliffe__hand_computed_example():
    # e = [1, 2, 4], s = [1, 4, 4]. With a = ln 2:
    #   ln e = [0, a, 2a], ln s = [0, 2a, 2a], mean(ln e) = a
    #   sum((ln e - ln s)^2) = a^2 ; sum((ln e - a)^2) = 2a^2
    #   log-NSE = 1 - a^2 / (2a^2) = 0.5
    assert of.lognashsutcliffe([1.0, 2.0, 4.0], [1.0, 4.0, 4.0]) == pytest.approx(0.5, rel=1e-12)


def test_lognashsutcliffe__epsilon_shifts_both_series():
    # With epsilon = 1, e and s become e' = [1, 2, 4] and s' = [1, 3, 4].
    # sum((ln e' - ln s')^2) = (ln(2/3))^2 ; sum((ln e' - mean)^2) = 2 (ln 2)^2
    expected = 1 - np.log(2 / 3) ** 2 / (2 * np.log(2) ** 2)
    got = of.lognashsutcliffe([0.0, 1.0, 3.0], [0.0, 2.0, 3.0], epsilon=1)
    assert got == pytest.approx(expected, rel=1e-12)


def test_lognashsutcliffe__perfect_simulation_is_one():
    # Identity: ln e - ln s = 0 gives numerator 0.
    assert of.lognashsutcliffe([1.0, 2.0, 4.0], [1.0, 2.0, 4.0]) == pytest.approx(1.0, rel=1e-12)


def test_lognashsutcliffe__length_mismatch_returns_nan():
    assert np.isnan(of.lognashsutcliffe([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- log_p
# The docstring gives no formula for log_p, only "logarithmic probability
# distribution". The test uses the standard log density of a normal distribution
# with mean 0 and standard deviation sigma, averaged over i. The implementation's
# scale rule (mean(e)/10, floored at 0.01) is taken from the code, not the docs.

def test_log_p__matches_normal_log_density():
    # mean(e) = 2.5 -> sigma = 0.25. Residuals r = e - s = [-1, 0, 1, 2].
    # log N(r; 0, sigma^2) = -0.5 ln(2 pi) - ln(sigma) - r^2 / (2 sigma^2)
    # mean over i: -0.5 ln(2 pi) - ln(0.25) - (sum r^2 / 4) / (2 * 0.0625)
    #            = -0.5 ln(2 pi) - ln(0.25) - 1.5 / 0.125
    expected = -0.5 * np.log(2 * np.pi) - np.log(0.25) - 12.0
    assert of.log_p(E4, S4_CONST2) == pytest.approx(expected, rel=1e-9)


def test_log_p__residual_sign_does_not_matter():
    # The density is symmetric in r, so s = e - 1 and s = e + 1 give the same value.
    below = [v - 1.0 for v in E4]
    above = [v + 1.0 for v in E4]
    assert of.log_p(E4, below) == pytest.approx(of.log_p(E4, above), rel=1e-12)


def test_log_p__closer_simulation_scores_higher():
    # The normal log density decreases as |residual| grows, so a perfect fit
    # must score higher than a shifted one.
    shifted = [v + 1.0 for v in E4]
    assert of.log_p(E4, E4) > of.log_p(E4, shifted)


def test_log_p__length_mismatch_returns_nan():
    assert np.isnan(of.log_p([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- correlationcoefficient
# Docstring formula: Pearson r = sum((e-ebar)(s-sbar)) / (sqrt(sum((e-ebar)^2)) sqrt(sum((s-sbar)^2))).

def test_correlationcoefficient__hand_computed_example():
    # dev e = [-1, 0, 1], dev s = [-1, 1, 0]. Sum of products = 1.
    # sum dev_e^2 = 2, sum dev_s^2 = 2. r = 1 / (sqrt2 * sqrt2) = 0.5
    assert of.correlationcoefficient(E3, S3_SWAPPED) == pytest.approx(0.5, rel=1e-12)


def test_correlationcoefficient__negated_series_is_minus_one():
    # s = -e is a perfect negative linear relation, so r = -1.
    neg = [-v for v in E4]
    assert of.correlationcoefficient(E4, neg) == pytest.approx(-1.0, rel=1e-12)


def test_correlationcoefficient__affine_transform_keeps_one():
    # Identity: r is invariant to positive affine maps, so r(e, 2e + 5) = 1.
    sim = [2.0 * v + 5.0 for v in E4]
    assert of.correlationcoefficient(E4, sim) == pytest.approx(1.0, rel=1e-12)


def test_correlationcoefficient__symmetric_in_arguments():
    # Identity: r(e, s) = r(s, e).
    a = of.correlationcoefficient(E3, S3_SWAPPED)
    b = of.correlationcoefficient(S3_SWAPPED, E3)
    assert a == pytest.approx(b, rel=1e-12)


def test_correlationcoefficient__length_mismatch_returns_nan():
    assert np.isnan(of.correlationcoefficient([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- rsquared
# Docstring formula: r^2 = (Pearson r)^2.

def test_rsquared__hand_computed_example():
    # r = 0.5 from E3 / S3_SWAPPED, so r^2 = 0.25
    assert of.rsquared(E3, S3_SWAPPED) == pytest.approx(0.25, rel=1e-12)


def test_rsquared__ignores_sign_of_correlation():
    # Identity: (-r)^2 = r^2, so a negative relation also gives 1.
    neg = [-v for v in E4]
    assert of.rsquared(E4, neg) == pytest.approx(1.0, rel=1e-12)


def test_rsquared__equals_correlation_squared():
    # Identity from the definition r^2 = (r)^2.
    r = of.correlationcoefficient(E3, S3_SWAPPED)
    assert of.rsquared(E3, S3_SWAPPED) == pytest.approx(r ** 2, rel=1e-12)


def test_rsquared__length_mismatch_returns_nan():
    assert np.isnan(of.rsquared([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- mse
# Docstring formula: MSE = (1/N) sum((e_i - s_i)^2).

def test_mse__hand_computed_example():
    # squared residuals: 1, 0, 1, 4 -> sum 6, N = 4 -> MSE = 1.5
    assert of.mse(E4, S4_CONST2) == pytest.approx(1.5, rel=1e-12)


def test_mse__three_point_example():
    # residuals -1, 0, 1 -> squares 1, 0, 1 -> MSE = 2/3
    assert of.mse(E3, [2.0, 2.0, 2.0]) == pytest.approx(2.0 / 3.0, rel=1e-12)


def test_mse__identical_series_is_zero():
    assert of.mse(E4, E4) == pytest.approx(0.0, abs=1e-12)


def test_mse__symmetric_in_arguments():
    # Identity: (e - s)^2 = (s - e)^2.
    assert of.mse(E4, S4_C) == pytest.approx(of.mse(S4_C, E4), rel=1e-12)


def test_mse__length_mismatch_returns_nan():
    assert np.isnan(of.mse([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- rmse
# Docstring formula: RMSE = sqrt((1/N) sum((e_i - s_i)^2)).

def test_rmse__hand_computed_example():
    # MSE = 1.5 from E4 / constant 2 -> RMSE = sqrt(1.5)
    assert of.rmse(E4, S4_CONST2) == pytest.approx(np.sqrt(1.5), rel=1e-12)


def test_rmse__three_point_example():
    # MSE = 2/3 -> RMSE = sqrt(2/3)
    assert of.rmse(E3, [2.0, 2.0, 2.0]) == pytest.approx(np.sqrt(2.0 / 3.0), rel=1e-12)


def test_rmse__is_square_root_of_mse():
    # Identity: RMSE^2 = MSE.
    assert of.rmse(E4, S4_CONST2) ** 2 == pytest.approx(of.mse(E4, S4_CONST2), rel=1e-12)


def test_rmse__identical_series_is_zero():
    assert of.rmse(E4, E4) == pytest.approx(0.0, abs=1e-12)


def test_rmse__length_mismatch_returns_nan():
    assert np.isnan(of.rmse([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- mae
# Docstring formula: MAE = (1/N) sum(|e_i - s_i|).

def test_mae__hand_computed_example():
    # |residuals| = 1, 0, 1, 2 -> sum 4 -> MAE = 1.0
    assert of.mae(E4, S4_CONST2) == pytest.approx(1.0, rel=1e-12)


def test_mae__three_point_example():
    # |residuals| = 1, 0, 1 -> MAE = 2/3
    assert of.mae(E3, [2.0, 2.0, 2.0]) == pytest.approx(2.0 / 3.0, rel=1e-12)


def test_mae__not_smaller_than_absolute_bias():
    # Identity: mean(|x|) >= |mean(x)|. Here mae = 1.0 and |bias| = 0.5.
    assert of.mae(E4, S4_CONST2) >= abs(of.bias(E4, S4_CONST2))


def test_mae__length_mismatch_returns_nan():
    assert np.isnan(of.mae([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- rrmse
# Docstring formula: RRMSE = RMSE / mean(e).

def test_rrmse__hand_computed_example():
    # RMSE = sqrt(1.5), mean(e) = 2.5 -> RRMSE = sqrt(1.5) / 2.5
    assert of.rrmse(E4, S4_CONST2) == pytest.approx(np.sqrt(1.5) / 2.5, rel=1e-12)


def test_rrmse__invariant_to_scaling_both_series():
    # Identity: RMSE and mean(e) both scale by k, so RRMSE is unitless.
    k = 10.0
    scaled_e = [k * v for v in E4]
    scaled_s = [k * v for v in S4_CONST2]
    assert of.rrmse(scaled_e, scaled_s) == pytest.approx(of.rrmse(E4, S4_CONST2), rel=1e-12)


def test_rrmse__identical_series_is_zero():
    assert of.rrmse(E4, E4) == pytest.approx(0.0, abs=1e-12)


def test_rrmse__length_mismatch_returns_nan():
    assert np.isnan(of.rrmse([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- agreementindex
# Docstring formula (Willmott 1981):
#   d = 1 - sum((e-s)^2) / sum((|s - ebar| + |e - ebar|)^2)

def test_agreementindex__hand_computed_example():
    # e = [1,2,3,4], s = [1,2,3,5], ebar = 2.5
    # numerator = 1 (only the last residual is -1)
    # per-i term |s-ebar| + |e-ebar| = 3, 1, 1, 4 -> squares sum 9+1+1+16 = 27
    # d = 1 - 1/27 = 26/27
    assert of.agreementindex(E4, S4_C) == pytest.approx(26.0 / 27.0, rel=1e-12)


def test_agreementindex__second_hand_example():
    # e = [1,2,3,4], s = [2,2,2,2], ebar = 2.5
    # numerator = 6; per-i terms 2, 1, 1, 2 -> squares sum 10; d = 1 - 6/10 = 0.4
    assert of.agreementindex(E4, S4_CONST2) == pytest.approx(0.4, rel=1e-12)


def test_agreementindex__perfect_simulation_is_one():
    assert of.agreementindex(E4, E4) == pytest.approx(1.0, rel=1e-12)


def test_agreementindex__length_mismatch_returns_nan():
    assert np.isnan(of.agreementindex([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- covariance
# Docstring formula: Cov = (1/N) sum((e_i - ebar)(s_i - sbar)).

def test_covariance__hand_computed_example():
    # dev e = [-1, 0, 1], dev s = [-1, 1, 0]; products 1, 0, 0; mean = 1/3
    assert of.covariance(E3, S3_SWAPPED) == pytest.approx(1.0 / 3.0, rel=1e-12)


def test_covariance__self_covariance_is_population_variance():
    # Identity: Cov(X, X) = Var(X). Var([1,2,3]) with 1/N = 2/3.
    assert of.covariance(E3, E3) == pytest.approx(2.0 / 3.0, rel=1e-12)


def test_covariance__equals_correlation_times_std_product():
    # Identity: Cov = r * sigma_e * sigma_s, with population std (1/N).
    # sigma_e = sigma_s = sqrt(2/3), r = 0.5 -> Cov = 0.5 * 2/3 = 1/3
    r = of.correlationcoefficient(E3, S3_SWAPPED)
    sig_e = np.std(E3)
    sig_s = np.std(S3_SWAPPED)
    assert of.covariance(E3, S3_SWAPPED) == pytest.approx(r * sig_e * sig_s, rel=1e-12)


def test_covariance__length_mismatch_returns_nan():
    assert np.isnan(of.covariance([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- decomposed_mse
# Docstring formula (Kobayashi and Salam 2000):
#   dMSE = bias^2 + (sigma_e - sigma_s)^2 + 2 sigma_e sigma_s (1 - r)
# Identity: this equals MSE when sigma uses 1/N, because
#   MSE = bias^2 + sigma_e^2 + sigma_s^2 - 2 r sigma_e sigma_s.

def test_decomposed_mse__hand_computed_example():
    # e = [1,2,3], s = [1,3,2]: bias = 0, sigma_e = sigma_s = sqrt(2/3), r = 0.5
    #   dMSE = 0 + 0 + 2 * (2/3) * (1 - 0.5) = 2/3
    assert of.decomposed_mse(E3, S3_SWAPPED) == pytest.approx(2.0 / 3.0, rel=1e-12)


def test_decomposed_mse__equals_mse_identity():
    # Identity above: dMSE = MSE for any pair of series. Here MSE(C4) = 0.25.
    assert of.decomposed_mse(E4, S4_C) == pytest.approx(of.mse(E4, S4_C), rel=1e-9)
    assert of.decomposed_mse(E4, S4_C) == pytest.approx(0.25, rel=1e-9)


def test_decomposed_mse__length_mismatch_returns_nan():
    assert np.isnan(of.decomposed_mse([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- kge
# Docstring/paper formula (Gupta et al. 2009):
#   KGE = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2)
#   alpha = sigma_s / sigma_e, beta = mean(s) / mean(e)

def test_kge__hand_computed_example():
    # r = 0.5, alpha = 1, beta = 1 -> KGE = 1 - sqrt(0.25) = 0.5
    assert of.kge(E3, S3_SWAPPED) == pytest.approx(0.5, rel=1e-12)


def test_kge__return_all_gives_components():
    # Same case: cc = 0.5, alpha = 1, beta = 1.
    val, cc, alpha, beta = of.kge(E3, S3_SWAPPED, return_all=True)
    assert val == pytest.approx(0.5, rel=1e-12)
    assert cc == pytest.approx(0.5, rel=1e-12)
    assert alpha == pytest.approx(1.0, rel=1e-12)
    assert beta == pytest.approx(1.0, rel=1e-12)


def test_kge__double_simulation():
    # s = 2e: r = 1, alpha = 2, beta = 2 -> KGE = 1 - sqrt(0 + 1 + 1) = 1 - sqrt(2)
    sim = [2.0 * v for v in E3]
    assert of.kge(E3, sim) == pytest.approx(1.0 - np.sqrt(2.0), rel=1e-12)


def test_kge__mean_shift_only():
    # s = e + 1 on [1,2,3]: r = 1, alpha = 1, beta = 9/6 = 1.5
    #   KGE = 1 - sqrt(0 + 0 + 0.25) = 0.5
    sim = [v + 1.0 for v in E3]
    assert of.kge(E3, sim) == pytest.approx(0.5, rel=1e-12)


def test_kge__perfect_simulation_is_one():
    assert of.kge(E4, E4) == pytest.approx(1.0, rel=1e-12)


def test_kge__length_mismatch_returns_nan():
    assert np.isnan(of.kge([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- kge_non_parametric
# Paper formula (Pool, Vis and Seibert 2018):
#   KGE' = 1 - sqrt((r_S - 1)^2 + (alpha_NP - 1)^2 + (beta - 1)^2)
#   alpha_NP = 1 - 0.5 * sum|F_sim,i - F_obs,i|, where F = sorted(x / (n * mean(x)))
#   r_S = Spearman rank correlation (ties get average ranks, the standard definition)

def test_kge_non_parametric__hand_computed_example():
    # e = [1,2,3,4], s = [1,2,3,5]. Ranks agree, so r_S = 1.
    # mean(s) = 2.75, n * mean(s) = 11 ; mean(e) = 2.5, n * mean(e) = 10
    # F_sim = [1,2,3,5]/11, F_obs = [1,2,3,4]/10
    # abs differences: 1/110, 2/110, 3/110, 6/110 -> sum 12/110 = 6/55
    # alpha_NP = 1 - 3/55 = 52/55 ; beta = 2.75 / 2.5 = 1.1
    # KGE' = 1 - sqrt((3/55)^2 + 0.1^2)
    expected = 1 - np.sqrt((3.0 / 55.0) ** 2 + 0.1 ** 2)
    assert of.kge_non_parametric(E4, S4_C) == pytest.approx(expected, rel=1e-9)


def test_kge_non_parametric__return_all_components():
    # Same case: cc = r_S = 1, alpha_NP = 52/55, beta = 1.1
    val, cc, alpha, beta = of.kge_non_parametric(E4, S4_C, return_all=True)
    assert cc == pytest.approx(1.0, rel=1e-9)
    assert alpha == pytest.approx(52.0 / 55.0, rel=1e-9)
    assert beta == pytest.approx(1.1, rel=1e-9)
    assert val == pytest.approx(1 - np.sqrt(0.0 + (52.0 / 55.0 - 1) ** 2 + 0.1 ** 2), rel=1e-9)


def test_kge_non_parametric__spearman_with_ties_uses_average_ranks():
    # Spearman's rho is the Pearson correlation of average ranks.
    # e = [1,1,2,3] -> average ranks [1.5, 1.5, 3, 4]; s = [1,2,3,4] -> ranks [1,2,3,4]
    # Pearson of these: sum of products = 4.5, sum sq x = 4.5, sum sq y = 5
    #   r_S = 4.5 / sqrt(4.5 * 5) = sqrt(0.9)
    e_ties = [1.0, 1.0, 2.0, 3.0]
    s_ties = [1.0, 2.0, 3.0, 4.0]
    _, cc, _, _ = of.kge_non_parametric(e_ties, s_ties, return_all=True)
    assert cc == pytest.approx(np.sqrt(0.9), rel=1e-9)


def test_kge_non_parametric__perfect_simulation_is_one():
    assert of.kge_non_parametric(E4, E4) == pytest.approx(1.0, rel=1e-9)


def test_kge_non_parametric__length_mismatch_returns_nan():
    assert np.isnan(of.kge_non_parametric([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- rsr
# Docstring/paper formula (Moriasi et al. 2007): RSR = RMSE / std(e), with the
# population std (1/N) so that it matches RMSE's 1/N convention.

def test_rsr__hand_computed_example():
    # RMSE = sqrt(0.25) = 0.5 ; std(e) = sqrt(1.25) -> RSR = 0.5 / sqrt(1.25) = sqrt(0.2)
    assert of.rsr(E4, S4_C) == pytest.approx(np.sqrt(0.2), rel=1e-12)


def test_rsr__equals_one_when_simulation_is_constant_mean_of_three():
    # e = [1,2,3], s = [2,2,2]: RMSE = sqrt(2/3) and std(e) = sqrt(2/3), so RSR = 1.
    assert of.rsr(E3, [2.0, 2.0, 2.0]) == pytest.approx(1.0, rel=1e-12)


def test_rsr__perfect_simulation_is_zero():
    assert of.rsr(E4, E4) == pytest.approx(0.0, abs=1e-12)


def test_rsr__length_mismatch_returns_nan():
    assert np.isnan(of.rsr([1.0, 2.0], [1.0, 2.0, 3.0]))


# ---------------------------------------------------------------- volume_error
# Docstring formula (Reynolds et al. 2017): Ve = sum(s - e) / sum(s).

def test_volume_error__hand_computed_example():
    # e = [1,2,3,4] (sum 10), s = [1,2,3,5] (sum 11). Docstring: Ve = (11 - 10) / 11 = 1/11
    assert of.volume_error(E4, S4_C) == pytest.approx(1.0 / 11.0, rel=1e-12)


def test_volume_error__hand_computed_example_with_arrays():
    # Same case as above, passed as numpy arrays, to test the formula itself.
    # Docstring: Ve = sum(s - e) / sum(s) = 1 / 11
    e = np.array(E4)
    s = np.array(S4_C)
    assert of.volume_error(e, s) == pytest.approx(1.0 / 11.0, rel=1e-12)


def test_volume_error__double_simulation():
    # e = [1,2,3], s = 2e = [2,4,6]: sum(s - e) = 6, sum(s) = 12 -> Ve = 0.5
    sim = [2.0 * v for v in E3]
    assert of.volume_error(E3, sim) == pytest.approx(0.5, rel=1e-12)


def test_volume_error__perfect_simulation_is_zero():
    assert of.volume_error(E4, E4) == pytest.approx(0.0, abs=1e-12)


def test_volume_error__length_mismatch_returns_nan():
    assert np.isnan(of.volume_error([1.0, 2.0], [1.0, 2.0, 3.0]))
