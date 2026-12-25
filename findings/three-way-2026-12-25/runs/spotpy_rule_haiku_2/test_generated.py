"""
Unit tests for the public functions in spotpy/objectivefunctions.py.

Expected values come only from the documented formulas, the papers the
docstrings cite, or mathematical identities. Each expected value names its
source in a comment. Where the code and its docstring disagree, the test
follows the docstring and is expected to fail.
"""

import math

import numpy as np
import pytest

import spotpy.objectivefunctions as of


def _mean(x):
    return sum(x) / len(x)


# ---------------------------------------------------------------------------
# bias
# Source: docstring formula Bias = (1/N) * sum(e_i - s_i)
# ---------------------------------------------------------------------------

def test_bias__hand_value_underestimate():
    # e - s = [-1, -1, -1]; (1/3) * (-3) = -1
    assert of.bias([1.0, 2.0, 3.0], [2.0, 3.0, 4.0]) == pytest.approx(-1.0)


def test_bias__hand_value_overestimate():
    # e = [3,3,3], s = [1,2,2]; e - s = [2,1,1]; (1/3) * 4 = 4/3
    assert of.bias([3.0, 3.0, 3.0], [1.0, 2.0, 2.0]) == pytest.approx(4.0 / 3.0)


def test_bias__zero_for_perfect_simulation():
    # e - s = 0 for every i
    e = [1.0, 2.5, -3.0, 4.0]
    assert of.bias(e, list(e)) == pytest.approx(0.0)


def test_bias__equals_difference_of_means():
    # Identity: (1/N) sum(e_i - s_i) = mean(e) - mean(s)
    e = [1.0, 5.0, 2.0, 8.0]
    s = [3.0, 1.0, 4.0, 4.0]
    assert of.bias(e, s) == pytest.approx(_mean(e) - _mean(s))


def test_bias__returns_float():
    assert isinstance(of.bias([1.0, 2.0], [1.0, 3.0]), float)


# ---------------------------------------------------------------------------
# pbias
# Source: docstring formula PBias = 100 * sum(e_i - s_i) / sum(e_i)
# ---------------------------------------------------------------------------

def test_pbias__matches_documented_formula():
    # e = [1,2,3,4] (sum 10); s = [2,2,5,3] (sum 12)
    # sum(e - s) = -2; PBias = 100 * (-2) / 10 = -20
    assert of.pbias([1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 5.0, 3.0]) == pytest.approx(-20.0)


def test_pbias__overestimate_is_negative_per_documented_formula():
    # e = [1,1,1,1], s = [2,2,2,2]; sum(e - s) = -4; sum(e) = 4
    # PBias = 100 * (-4) / 4 = -100 (documented sign convention)
    assert of.pbias([1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]) == pytest.approx(-100.0)


def test_pbias__zero_for_perfect_simulation():
    e = [1.0, 2.0, 3.0]
    assert of.pbias(e, list(e)) == pytest.approx(0.0)


def test_pbias__scale_invariant():
    # Identity: multiplying e and s by the same c leaves the ratio unchanged
    e = [1.0, 2.0, 3.0, 4.0]
    s = [2.0, 2.0, 5.0, 3.0]
    scaled = of.pbias([3.0 * x for x in e], [3.0 * x for x in s])
    assert scaled == pytest.approx(of.pbias(e, s))


# ---------------------------------------------------------------------------
# nashsutcliffe
# Source: docstring formula NSE = 1 - sum((e-s)^2) / sum((e-mean(e))^2)
# ---------------------------------------------------------------------------

def test_nashsutcliffe__perfect_simulation_gives_one():
    e = [1.0, 2.0, 3.0, 4.0]
    assert of.nashsutcliffe(e, list(e)) == pytest.approx(1.0)


def test_nashsutcliffe__mean_predictor_gives_zero():
    # s = mean(e) everywhere: numerator equals denominator, so NSE = 0
    e = [1.0, 2.0, 3.0]
    s = [2.0, 2.0, 2.0]
    assert of.nashsutcliffe(e, s) == pytest.approx(0.0)


def test_nashsutcliffe__hand_value():
    # e = [1,2,3,4], mean 2.5; s = [1,2,3,6]
    # numerator = 0 + 0 + 0 + 4 = 4
    # denominator = 2.25 + 0.25 + 0.25 + 2.25 = 5
    # NSE = 1 - 4/5 = 0.2
    assert of.nashsutcliffe([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 6.0]) == pytest.approx(0.2)


def test_nashsutcliffe__worse_than_mean_is_negative():
    # e = [1,2,3], s = [3,2,1]; numerator = 4 + 0 + 4 = 8; denominator = 2
    # NSE = 1 - 8/2 = -3
    assert of.nashsutcliffe([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-3.0)


# ---------------------------------------------------------------------------
# lognashsutcliffe
# Source: docstring formula, Nash-Sutcliffe applied to log values; epsilon is
# added to both series before the logarithm.
# ---------------------------------------------------------------------------

def test_lognashsutcliffe__perfect_simulation_gives_one():
    e = [1.0, 2.0, 4.0]
    assert of.lognashsutcliffe(e, list(e)) == pytest.approx(1.0)


def test_lognashsutcliffe__hand_value():
    # a = ln 2. e = [1,2,4] -> ln e = [0, a, 2a]; s = [2,2,4] -> ln s = [a, a, 2a]
    # numerator = a^2; mean(ln e) = a; denominator = a^2 + 0 + a^2 = 2a^2
    # NSE = 1 - a^2 / (2a^2) = 0.5
    assert of.lognashsutcliffe([1.0, 2.0, 4.0], [2.0, 2.0, 4.0]) == pytest.approx(0.5)


def test_lognashsutcliffe__epsilon_shift_follows_formula():
    # Documented: epsilon is added to e and s before taking logs.
    e = [0.0, 1.0, 3.0]
    s = [1.0, 1.0, 2.0]
    eps = 1.0
    e2 = [x + eps for x in e]
    s2 = [x + eps for x in s]
    le = [math.log(x) for x in e2]
    ls = [math.log(x) for x in s2]
    le_mean = _mean(le)
    expected = 1.0 - sum((a - b) ** 2 for a, b in zip(ls, le)) / sum(
        (x - le_mean) ** 2 for x in le
    )
    assert of.lognashsutcliffe(e, s, epsilon=eps) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# log_p
# The docstring gives no formula. The only checks below rely on the Gaussian
# log-density, log N(y | 0, 1) = -y^2/2 - 0.5*ln(2*pi), which the code's
# normpdf term matches, and on its error-sign symmetry.
# ---------------------------------------------------------------------------

def test_log_p__zero_error_gives_negative_half_log_two_pi():
    # Identity: at y = 0 the Gaussian log-density is -0.5 * ln(2*pi)
    e = [1.0, 2.0, 3.0, 4.0]
    assert of.log_p(e, list(e)) == pytest.approx(-0.5 * math.log(2.0 * math.pi))


def test_log_p__symmetric_in_sign_of_error():
    # Gaussian density depends on y^2 only. Reflecting s about e flips the
    # sign of every error and must leave the value unchanged.
    e = [1.0, 2.0, 3.0, 4.0]
    s = [1.5, 2.5, 2.0, 5.0]
    reflected = [2 * a - b for a, b in zip(e, s)]
    assert of.log_p(e, reflected) == pytest.approx(of.log_p(e, s))


def test_log_p__larger_error_gives_lower_value():
    # -y^2/2 decreases as |y| grows
    e = [1.0, 2.0, 3.0, 4.0]
    near = [x + 0.1 for x in e]
    far = [x + 2.0 for x in e]
    assert of.log_p(e, far) < of.log_p(e, near)


# ---------------------------------------------------------------------------
# correlationcoefficient
# Source: docstring formula (Pearson r)
# ---------------------------------------------------------------------------

def test_correlationcoefficient__perfect_positive_is_one():
    e = [1.0, 2.0, 3.0, 4.0]
    s = [10.0, 20.0, 30.0, 40.0]
    assert of.correlationcoefficient(e, s) == pytest.approx(1.0)


def test_correlationcoefficient__perfect_negative_is_minus_one():
    e = [1.0, 2.0, 3.0, 4.0]
    s = [7.0, 5.0, 3.0, 1.0]
    assert of.correlationcoefficient(e, s) == pytest.approx(-1.0)


def test_correlationcoefficient__hand_value():
    # e = [1,2,3]: deviations -1, 0, 1; sum of squares = 2
    # s = [1,2,4]: mean 7/3; deviations -4/3, -1/3, 5/3; sum of squares = 14/3
    # cross product sum = 4/3 + 0 + 5/3 = 3
    # r = 3 / sqrt(2 * 14/3)
    expected = 3.0 / math.sqrt(2.0 * 14.0 / 3.0)
    assert of.correlationcoefficient([1.0, 2.0, 3.0], [1.0, 2.0, 4.0]) == pytest.approx(expected)


def test_correlationcoefficient__invariant_under_affine_map_of_simulation():
    # Identity: r(e, a*s + b) = r(e, s) for a > 0
    e = [1.0, 2.0, 3.0, 4.0]
    s = [1.0, 2.0, 4.0, 3.0]
    transformed = [3.0 * x + 5.0 for x in s]
    assert of.correlationcoefficient(e, transformed) == pytest.approx(
        of.correlationcoefficient(e, s)
    )


# ---------------------------------------------------------------------------
# rsquared
# Source: docstring formula r^2 = (Pearson r)^2
# ---------------------------------------------------------------------------

def test_rsquared__hand_value():
    # r = 3 / sqrt(28/3) from the correlation hand calculation, so r^2 = 9 / (28/3) = 27/28
    assert of.rsquared([1.0, 2.0, 3.0], [1.0, 2.0, 4.0]) == pytest.approx(27.0 / 28.0)


def test_rsquared__perfect_negative_correlation_gives_one():
    # r = -1 so r^2 = 1
    assert of.rsquared([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(1.0)


def test_rsquared__never_negative():
    e = [1.0, 2.0, 3.0, 4.0]
    s = [4.0, 1.0, 3.0, 2.0]
    assert of.rsquared(e, s) >= 0.0


# ---------------------------------------------------------------------------
# mse
# Source: docstring formula MSE = (1/N) * sum((e_i - s_i)^2)
# ---------------------------------------------------------------------------

def test_mse__hand_value():
    # e = [1,2,3], s = [2,2,5]; squared errors 1, 0, 4; mean = 5/3
    assert of.mse([1.0, 2.0, 3.0], [2.0, 2.0, 5.0]) == pytest.approx(5.0 / 3.0)


def test_mse__zero_for_perfect_simulation():
    e = [1.0, 2.0, 3.0]
    assert of.mse(e, list(e)) == pytest.approx(0.0)


def test_mse__quadratic_scaling():
    # Identity: MSE(c*e, c*s) = c^2 * MSE(e, s)
    e = [1.0, 2.0, 3.0]
    s = [2.0, 2.0, 5.0]
    assert of.mse([2 * x for x in e], [2 * x for x in s]) == pytest.approx(
        4.0 * of.mse(e, s)
    )


def test_mse__accepts_numpy_arrays_like_lists():
    e = [1.0, 2.0, 3.0]
    s = [2.0, 2.0, 5.0]
    assert of.mse(np.array(e), np.array(s)) == pytest.approx(5.0 / 3.0)


# ---------------------------------------------------------------------------
# rmse
# Source: docstring formula RMSE = sqrt((1/N) * sum((e_i - s_i)^2))
# ---------------------------------------------------------------------------

def test_rmse__hand_value():
    # MSE = 5/3, so RMSE = sqrt(5/3)
    assert of.rmse([1.0, 2.0, 3.0], [2.0, 2.0, 5.0]) == pytest.approx(math.sqrt(5.0 / 3.0))


def test_rmse__constant_offset_gives_offset_magnitude():
    # e - s = -3 everywhere, so RMSE = |-3| = 3
    assert of.rmse([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) == pytest.approx(3.0)


def test_rmse__zero_for_perfect_simulation():
    e = [1.0, 2.0, 3.0]
    assert of.rmse(e, list(e)) == pytest.approx(0.0)


def test_rmse__is_square_root_of_mse():
    # Identity: RMSE = sqrt(MSE)
    e = [1.0, 2.0, 3.0, 4.0]
    s = [1.0, 2.0, 3.0, 6.0]
    assert of.rmse(e, s) == pytest.approx(math.sqrt(of.mse(e, s)))


# ---------------------------------------------------------------------------
# mae
# Source: docstring formula MAE = (1/N) * sum(|e_i - s_i|)
# ---------------------------------------------------------------------------

def test_mae__hand_value():
    # e = [1,2,3], s = [2,2,5]; absolute errors 1, 0, 2; mean = 1
    assert of.mae([1.0, 2.0, 3.0], [2.0, 2.0, 5.0]) == pytest.approx(1.0)


def test_mae__symmetric_in_arguments():
    # |e - s| = |s - e|
    e = [1.0, 2.0, 3.0]
    s = [2.0, 2.0, 5.0]
    assert of.mae(e, s) == pytest.approx(of.mae(s, e))


def test_mae__not_larger_than_rmse():
    # Identity: MAE <= RMSE (power-mean inequality)
    e = [1.0, 2.0, 3.0, 4.0]
    s = [2.0, 2.0, 5.0, 3.0]
    assert of.mae(e, s) <= of.rmse(e, s) + 1e-12


# ---------------------------------------------------------------------------
# rrmse
# Source: docstring formula RRMSE = RMSE / mean(e)
# ---------------------------------------------------------------------------

def test_rrmse__hand_value():
    # e = [1,2,3,4], mean 2.5; s = [1,2,3,6]; MSE = 4/4 = 1; RMSE = 1
    # RRMSE = 1 / 2.5 = 0.4
    assert of.rrmse([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 6.0]) == pytest.approx(0.4)


def test_rrmse__zero_for_perfect_simulation():
    e = [1.0, 2.0, 3.0]
    assert of.rrmse(e, list(e)) == pytest.approx(0.0)


def test_rrmse__equals_rmse_over_mean_of_evaluation():
    e = [2.0, 4.0, 6.0]
    s = [1.0, 5.0, 5.0]
    assert of.rrmse(e, s) == pytest.approx(of.rmse(e, s) / _mean(e))


# ---------------------------------------------------------------------------
# agreementindex
# Source: Willmott (1981), cited in docstring:
#   d = 1 - sum((s_i - e_i)^2) / sum((|s_i - mean(e)| + |e_i - mean(e)|)^2)
# ---------------------------------------------------------------------------

def test_agreementindex__perfect_simulation_gives_one():
    e = [1.0, 2.0, 3.0, 4.0]
    assert of.agreementindex(e, list(e)) == pytest.approx(1.0)


def test_agreementindex__hand_value():
    # e = [1,2,3], mean(e) = 2; s = [2,2,5]
    # numerator = 1 + 0 + 4 = 5
    # |s - 2| = [0,0,3], |e - 2| = [1,0,1], sum = [1,0,4]; squares sum = 1 + 0 + 16 = 17
    # d = 1 - 5/17 = 12/17
    assert of.agreementindex([1.0, 2.0, 3.0], [2.0, 2.0, 5.0]) == pytest.approx(12.0 / 17.0)


def test_agreementindex__within_zero_and_one_for_imperfect_fit():
    # Willmott's d lies in [0, 1] for any simulation with this denominator
    e = [1.0, 2.0, 3.0, 4.0]
    s = [4.0, 1.0, 3.0, 2.0]
    d = of.agreementindex(e, s)
    assert 0.0 <= d <= 1.0


# ---------------------------------------------------------------------------
# covariance
# Source: docstring formula Cov = (1/N) * sum((e_i - mean(e)) * (s_i - mean(s)))
# ---------------------------------------------------------------------------

def test_covariance__hand_value():
    # e = [1,2,3] (mean 2); s = [1,2,4] (mean 7/3)
    # cross sum = 3 (see correlation hand calculation); divided by N = 3 gives 1
    assert of.covariance([1.0, 2.0, 3.0], [1.0, 2.0, 4.0]) == pytest.approx(1.0)


def test_covariance__self_covariance_is_population_variance():
    # Identity: Cov(x, x) = (1/N) * sum((x_i - mean)^2)
    # x = [1,2,4]: mean 7/3; sum of squared deviations = 14/3; /3 = 14/9
    x = [1.0, 2.0, 4.0]
    assert of.covariance(x, x) == pytest.approx(14.0 / 9.0)


def test_covariance__symmetric_in_arguments():
    e = [1.0, 2.0, 3.0, 4.0]
    s = [4.0, 1.0, 3.0, 2.0]
    assert of.covariance(e, s) == pytest.approx(of.covariance(s, e))


# ---------------------------------------------------------------------------
# decomposed_mse
# Source: Kobayashi and Salam (2000), cited in docstring:
#   dMSE = bias^2 + (sigma_e - sigma_s)^2 + 2*sigma_e*sigma_s*(1 - r)
# The decomposition is an identity for the population MSE, so it must equal
# MSE. Hand values below use population standard deviations.
# ---------------------------------------------------------------------------

def test_decomposed_mse__equals_mse_identity():
    # e = [1,2,3], s = [2,2,5]; MSE = 5/3
    assert of.decomposed_mse([1.0, 2.0, 3.0], [2.0, 2.0, 5.0]) == pytest.approx(5.0 / 3.0)


def test_decomposed_mse__matches_documented_terms():
    e = [1.0, 2.0, 3.0]
    s = [2.0, 2.0, 5.0]
    bias_term = _mean([a - b for a, b in zip(e, s)]) ** 2   # = 1
    sd_e = math.sqrt(2.0 / 3.0)                             # population sd of e
    sd_s = math.sqrt(2.0)                                   # population sd of s
    r = 3.0 / math.sqrt(2.0 * 6.0)                          # r = 3 / sqrt(2*6)
    expected = bias_term + (sd_e - sd_s) ** 2 + 2 * sd_e * sd_s * (1 - r)
    assert of.decomposed_mse(e, s) == pytest.approx(expected)


def test_decomposed_mse__zero_for_perfect_simulation():
    e = [1.0, 2.0, 3.0]
    assert of.decomposed_mse(e, list(e)) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# kge
# Source: Gupta, Kling, Yilmaz, Martinez (2009):
#   KGE = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)
#   alpha = sigma_s / sigma_e, beta = mean(s) / mean(e)
# ---------------------------------------------------------------------------

def test_kge__perfect_simulation_gives_one():
    e = [1.0, 2.0, 3.0, 4.0]
    assert of.kge(e, list(e)) == pytest.approx(1.0)


def test_kge__scaled_simulation_hand_value():
    # s = 2e: r = 1, alpha = 2, beta = 2
    # KGE = 1 - sqrt(0 + 1 + 1) = 1 - sqrt(2)
    assert of.kge([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == pytest.approx(1.0 - math.sqrt(2.0))


def test_kge__general_hand_value():
    # e = [1,2,3], s = [1,2,4]
    # r = 3 / sqrt(28/3); alpha = sigma_s / sigma_e; beta = mean(s)/mean(e) = (7/3)/2 = 7/6
    e = [1.0, 2.0, 3.0]
    s = [1.0, 2.0, 4.0]
    r = 3.0 / math.sqrt(28.0 / 3.0)
    sd_e = math.sqrt(2.0 / 3.0)
    sd_s = math.sqrt(14.0 / 9.0)
    alpha = sd_s / sd_e
    beta = 7.0 / 6.0
    expected = 1.0 - math.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    assert of.kge(e, s) == pytest.approx(expected)


def test_kge__return_all_gives_components():
    # s = 2e: cc = 1, alpha = 2, beta = 2
    e = [1.0, 2.0, 3.0, 4.0]
    s = [2.0, 4.0, 6.0, 8.0]
    value, cc, alpha, beta = of.kge(e, s, return_all=True)
    assert value == pytest.approx(1.0 - math.sqrt(2.0))
    assert cc == pytest.approx(1.0)
    assert alpha == pytest.approx(2.0)
    assert beta == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# kge_non_parametric
# Source: Pool, Vis, Seibert (2018), Hydrological Sciences Journal:
#   cc is the Spearman rank correlation; alpha compares normalised sorted
#   flow duration curves; beta is mean(s)/mean(e). KGE combined as in kge.
# Spearman (no ties): rho = 1 - 6 * sum(d_i^2) / (n (n^2 - 1))
# ---------------------------------------------------------------------------

def test_kge_non_parametric__perfect_simulation_gives_one():
    e = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert of.kge_non_parametric(e, list(e)) == pytest.approx(1.0)


def test_kge_non_parametric__spearman_is_one_for_monotone_nonlinear_relation():
    # s = e^3 is strictly increasing, so the Spearman rank correlation is 1
    # (Spearman 1904 definition, cited by Pool et al. 2018)
    e = [1.0, 2.0, 3.0, 4.0]
    s = [x ** 3 for x in e]
    _, cc, _, _ = of.kge_non_parametric(e, s, return_all=True)
    assert cc == pytest.approx(1.0)


def test_kge_non_parametric__spearman_hand_value():
    # e = [1,2,3,4,5] ranks 1..5; s = [1,3,2,5,4] ranks 1,3,2,5,4
    # d = [0, -1, 1, -1, 1]; sum d^2 = 4
    # rho = 1 - 6*4 / (5*(25-1)) = 1 - 24/120 = 0.8
    e = [1.0, 2.0, 3.0, 4.0, 5.0]
    s = [1.0, 3.0, 2.0, 5.0, 4.0]
    _, cc, _, _ = of.kge_non_parametric(e, s, return_all=True)
    assert cc == pytest.approx(0.8)


def test_kge_non_parametric__scaled_simulation_components():
    # s = 2e: ranks identical so cc = 1; normalised FDCs identical so alpha = 1;
    # beta = 2; KGE = 1 - sqrt(0 + 0 + 1) = 0
    e = [1.0, 2.0, 3.0, 4.0, 5.0]
    s = [2.0 * x for x in e]
    value, cc, alpha, beta = of.kge_non_parametric(e, s, return_all=True)
    assert cc == pytest.approx(1.0)
    assert alpha == pytest.approx(1.0)
    assert beta == pytest.approx(2.0)
    assert value == pytest.approx(0.0, abs=1e-12)


def test_kge_non_parametric__beta_is_mean_ratio():
    # Documented beta = mean(s) / mean(e)
    e = [1.0, 2.0, 3.0, 4.0]
    s = [2.0, 2.0, 5.0, 3.0]
    _, _, _, beta = of.kge_non_parametric(e, s, return_all=True)
    assert beta == pytest.approx(_mean(s) / _mean(e))


# ---------------------------------------------------------------------------
# rsr
# Source: Moriasi et al. (2007), cited in docstring:
#   RSR = sqrt(sum((e-s)^2)) / sqrt(sum((e-mean(e))^2)) = RMSE / std(e)
# ---------------------------------------------------------------------------

def test_rsr__matches_moriasi_formula():
    # e = [1,2,3], s = [2,2,5]; sum sq error = 5; sum sq deviation of e = 2
    # RSR = sqrt(5) / sqrt(2) = sqrt(5/2)
    assert of.rsr([1.0, 2.0, 3.0], [2.0, 2.0, 5.0]) == pytest.approx(math.sqrt(5.0 / 2.0))


def test_rsr__equals_rmse_over_population_std_of_evaluation():
    # Identity: RSR = RMSE / std(e) where std uses N (the ratio of sums is ddof-free)
    e = [1.0, 2.0, 3.0]
    s = [2.0, 2.0, 5.0]
    sd_e = math.sqrt(2.0 / 3.0)
    assert of.rsr(e, s) == pytest.approx(of.rmse(e, s) / sd_e)


def test_rsr__zero_for_perfect_simulation():
    e = [1.0, 2.0, 3.0]
    assert of.rsr(e, list(e)) == pytest.approx(0.0)


def test_rsr__one_when_simulation_is_observed_mean():
    # s = mean(e) everywhere: sqrt(sum sq error) = sqrt(sum sq deviation), so RSR = 1
    e = [1.0, 2.0, 3.0]
    s = [2.0, 2.0, 2.0]
    assert of.rsr(e, s) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# volume_error
# Source: docstring formula VE = sum(s_i - e_i) / sum(s_i)
# (Reynolds et al. 2017, cited in docstring)
# ---------------------------------------------------------------------------

def test_volume_error__matches_documented_formula():
    # e = [1,2,3,4]; s = [2,2,5,3]
    # sum(s - e) = 2; sum(s) = 12; VE = 2/12 = 1/6
    assert of.volume_error([1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 5.0, 3.0]) == pytest.approx(1.0 / 6.0)


def test_volume_error__double_simulation_hand_value():
    # s = 2e: sum(s - e) = sum(e); sum(s) = 2 sum(e); VE = 1/2
    e = [1.0, 2.0, 3.0, 4.0]
    s = [2.0 * x for x in e]
    assert of.volume_error(e, s) == pytest.approx(0.5)


def test_volume_error__zero_for_perfect_simulation():
    e = [1.0, 2.0, 3.0]
    assert of.volume_error(e, list(e)) == pytest.approx(0.0)


def test_volume_error__matches_documented_formula_with_arrays():
    # Same data as above, passed as numpy arrays, to separate the denominator
    # check from the list-input check. Documented VE = sum(s-e)/sum(s) = 2/12 = 1/6
    e = np.array([1.0, 2.0, 3.0, 4.0])
    s = np.array([2.0, 2.0, 5.0, 3.0])
    assert of.volume_error(e, s) == pytest.approx(1.0 / 6.0)


def test_volume_error__zero_for_perfect_simulation_with_arrays():
    e = np.array([1.0, 2.0, 3.0])
    assert of.volume_error(e, e.copy()) == pytest.approx(0.0)
