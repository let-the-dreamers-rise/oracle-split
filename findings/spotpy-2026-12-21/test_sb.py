"""Independent checks for spotpy.objectivefunctions, written from the docstrings only.

Every expected value is recomputed here with plain numpy from the documented
formula (or from an identity that follows from it). The library is never used
to produce an expected value.
"""
import numpy as np
import pytest

import spotpy.objectivefunctions as of

REL = 1e-6

# Strictly positive, no ties, evaluation and simulation differ in mean and variance.
E_SMALL = np.array([0.05, 0.12, 0.31, 0.08, 0.45, 0.22, 0.17, 0.39])
S_SMALL = np.array([0.07, 0.10, 0.36, 0.13, 0.41, 0.30, 0.15, 0.48])
E_LARGE = np.array([120.0, 850.0, 2300.0, 430.0, 4800.0, 1500.0, 310.0, 3600.0])
S_LARGE = np.array([180.0, 700.0, 2900.0, 520.0, 4100.0, 1900.0, 260.0, 4400.0])


# ----------------------------------------------------------------------------
# numpy-only reference implementations of the documented formulas
# ----------------------------------------------------------------------------
def _r(e, s):
    de, ds = e - e.mean(), s - s.mean()
    return np.sum(de * ds) / (np.sqrt(np.sum(de ** 2)) * np.sqrt(np.sum(ds ** 2)))


def _agreementindex(e, s):
    return 1 - np.sum((e - s) ** 2) / np.sum(
        (np.abs(s - e.mean()) + np.abs(e - e.mean())) ** 2
    )


def _bias(e, s):
    return np.sum(e - s) / len(e)


def _covariance(e, s):
    return np.sum((e - e.mean()) * (s - s.mean())) / len(e)


def _pstd(x):
    # population standard deviation (1/N), written out explicitly
    return np.sqrt(np.sum((x - x.mean()) ** 2) / len(x))


def _decomposed_mse(e, s):
    # sigma taken as the population standard deviation (Kobayashi & Salam 2000)
    bias_sq = (np.sum(e - s) / len(e)) ** 2
    sdsd = (_pstd(e) - _pstd(s)) ** 2
    lcs = 2 * _pstd(e) * _pstd(s) * (1 - _r(e, s))
    return bias_sq + sdsd + lcs


def _kge(e, s):
    # Gupta et al. 2009: alpha = sigma_s/sigma_o, beta = mu_s/mu_o
    # (alpha is the same for sample or population standard deviation)
    alpha = _pstd(s) / _pstd(e)
    beta = s.mean() / e.mean()
    return 1 - np.sqrt((_r(e, s) - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def _ranks(x):
    # ranks 1..N; the data used here have no ties
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(1, len(x) + 1)
    return r


def _kge_np(e, s):
    # Pool et al. 2018: Spearman rank correlation, alpha from normalised
    # flow-duration curves, beta = mu_s/mu_o
    rs = _r(_ranks(e), _ranks(s))
    fdc_s = np.sort(s) / (len(s) * s.mean())
    fdc_e = np.sort(e) / (len(e) * e.mean())
    alpha = 1 - 0.5 * np.sum(np.abs(fdc_s - fdc_e))
    beta = s.mean() / e.mean()
    return 1 - np.sqrt((rs - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def _lognse(e, s):
    # documented denominator uses log(mean(e)), not mean(log(e)); the ratio does
    # not depend on the base of the logarithm
    return 1 - np.sum((np.log(e) - np.log(s)) ** 2) / np.sum(
        (np.log(e) - np.log(e.mean())) ** 2
    )


def _mae(e, s):
    return np.sum(np.abs(e - s)) / len(e)


def _mse(e, s):
    return np.sum((e - s) ** 2) / len(e)


def _nse(e, s):
    return 1 - np.sum((e - s) ** 2) / np.sum((e - e.mean()) ** 2)


def _pbias(e, s):
    return 100 * np.sum(e - s) / np.sum(e)


def _rmse(e, s):
    return np.sqrt(np.sum((e - s) ** 2) / len(e))


def _rrmse(e, s):
    return _rmse(e, s) / e.mean()


def _rsr(e, s):
    # Moriasi et al. 2007: sqrt(sum (o-s)^2) / sqrt(sum (o-mean(o))^2)
    return np.sqrt(np.sum((e - s) ** 2)) / np.sqrt(np.sum((e - e.mean()) ** 2))


def _volume_error(e, s):
    return np.sum(s - e) / np.sum(s)


# ----------------------------------------------------------------------------
# agreementindex
# ----------------------------------------------------------------------------
def test_agreementindex__formula_small_values():
    # documented formula
    assert of.agreementindex(E_SMALL, S_SMALL) == pytest.approx(
        _agreementindex(E_SMALL, S_SMALL), rel=REL
    )


def test_agreementindex__formula_large_values():
    # documented formula
    assert of.agreementindex(E_LARGE, S_LARGE) == pytest.approx(
        _agreementindex(E_LARGE, S_LARGE), rel=REL
    )


def test_agreementindex__perfect_simulation_is_one():
    # identity: numerator sum (e-s)^2 is 0 when s == e, so d = 1
    assert of.agreementindex(E_LARGE, E_LARGE.copy()) == pytest.approx(1.0, rel=REL)


def test_agreementindex__below_one_for_imperfect_simulation():
    # identity: numerator and denominator are positive when s != e, so d < 1
    assert of.agreementindex(E_SMALL, S_SMALL) < 1.0


# ----------------------------------------------------------------------------
# bias
# ----------------------------------------------------------------------------
def test_bias__formula_small_values():
    # documented formula
    assert of.bias(E_SMALL, S_SMALL) == pytest.approx(_bias(E_SMALL, S_SMALL), rel=REL)


def test_bias__formula_large_values():
    # documented formula
    assert of.bias(E_LARGE, S_LARGE) == pytest.approx(_bias(E_LARGE, S_LARGE), rel=REL)


def test_bias__perfect_simulation_is_zero():
    # identity: e - s == 0 everywhere
    assert of.bias(E_SMALL, E_SMALL.copy()) == pytest.approx(0.0, abs=1e-12)


def test_bias__negative_when_simulation_overestimates():
    # identity: formula is mean(e - s), so s = e + 3 gives exactly -3
    assert of.bias(E_LARGE, E_LARGE + 3.0) == pytest.approx(-3.0, rel=REL)


def test_bias__antisymmetric_under_swap():
    # identity: mean(e - s) == -mean(s - e)
    assert of.bias(E_LARGE, S_LARGE) == pytest.approx(
        -of.bias(S_LARGE, E_LARGE), rel=REL
    )


# ----------------------------------------------------------------------------
# correlationcoefficient
# ----------------------------------------------------------------------------
def test_correlationcoefficient__formula_small_values():
    # documented formula
    assert of.correlationcoefficient(E_SMALL, S_SMALL) == pytest.approx(
        _r(E_SMALL, S_SMALL), rel=REL
    )


def test_correlationcoefficient__formula_large_values():
    # documented formula
    assert of.correlationcoefficient(E_LARGE, S_LARGE) == pytest.approx(
        _r(E_LARGE, S_LARGE), rel=REL
    )


def test_correlationcoefficient__perfect_simulation_is_one():
    # identity: numerator equals denominator when s == e
    assert of.correlationcoefficient(E_SMALL, E_SMALL.copy()) == pytest.approx(
        1.0, rel=REL
    )


def test_correlationcoefficient__symmetric_under_swap():
    # identity: formula is symmetric in e and s
    assert of.correlationcoefficient(E_LARGE, S_LARGE) == pytest.approx(
        of.correlationcoefficient(S_LARGE, E_LARGE), rel=REL
    )


def test_correlationcoefficient__positive_linear_transform_is_one():
    # identity: s = a*e + b with a > 0 gives r = 1
    assert of.correlationcoefficient(E_LARGE, 2.5 * E_LARGE + 40.0) == pytest.approx(
        1.0, rel=REL
    )


def test_correlationcoefficient__negative_linear_transform_is_minus_one():
    # identity: s = b - a*e with a > 0 gives r = -1 (s stays strictly positive)
    assert of.correlationcoefficient(E_LARGE, 10000.0 - 2.0 * E_LARGE) == pytest.approx(
        -1.0, rel=REL
    )


# ----------------------------------------------------------------------------
# covariance
# ----------------------------------------------------------------------------
def test_covariance__formula_small_values():
    # documented formula (1/N normalisation)
    assert of.covariance(E_SMALL, S_SMALL) == pytest.approx(
        _covariance(E_SMALL, S_SMALL), rel=REL
    )


def test_covariance__formula_large_values():
    # documented formula (1/N normalisation)
    assert of.covariance(E_LARGE, S_LARGE) == pytest.approx(
        _covariance(E_LARGE, S_LARGE), rel=REL
    )


def test_covariance__symmetric_under_swap():
    # identity: formula is symmetric in e and s
    assert of.covariance(E_SMALL, S_SMALL) == pytest.approx(
        of.covariance(S_SMALL, E_SMALL), rel=REL
    )


def test_covariance__with_itself_is_population_variance():
    # identity: with s == e the documented 1/N formula is the population variance
    expected = np.sum((E_LARGE - E_LARGE.mean()) ** 2) / len(E_LARGE)
    assert of.covariance(E_LARGE, E_LARGE.copy()) == pytest.approx(expected, rel=REL)


def test_covariance__unchanged_by_constant_shift_of_simulation():
    # identity: s - mean(s) is invariant under s -> s + c
    assert of.covariance(E_LARGE, S_LARGE + 500.0) == pytest.approx(
        _covariance(E_LARGE, S_LARGE), rel=REL
    )


# ----------------------------------------------------------------------------
# decomposed_mse
# ----------------------------------------------------------------------------
def test_decomposed_mse__formula_small_values():
    # documented formula, sigma read as population standard deviation
    assert of.decomposed_mse(E_SMALL, S_SMALL) == pytest.approx(
        _decomposed_mse(E_SMALL, S_SMALL), rel=REL
    )


def test_decomposed_mse__formula_large_values():
    # documented formula, sigma read as population standard deviation
    assert of.decomposed_mse(E_LARGE, S_LARGE) == pytest.approx(
        _decomposed_mse(E_LARGE, S_LARGE), rel=REL
    )


def test_decomposed_mse__equals_plain_mse():
    # identity: bias^2 + SDSD + LCS = mean((e-s)^2) when sigma is the population
    # standard deviation (the decomposition of Kobayashi & Salam 2000)
    assert of.decomposed_mse(E_LARGE, S_LARGE) == pytest.approx(
        np.mean((E_LARGE - S_LARGE) ** 2), rel=REL
    )


def test_decomposed_mse__perfect_simulation_is_zero():
    # identity: bias = 0, sigma(e) = sigma(s), r = 1, so all three terms vanish
    assert of.decomposed_mse(E_LARGE, E_LARGE.copy()) == pytest.approx(0.0, abs=1e-6)


def test_decomposed_mse__symmetric_under_swap():
    # identity: each of the three terms is symmetric in e and s
    assert of.decomposed_mse(E_SMALL, S_SMALL) == pytest.approx(
        of.decomposed_mse(S_SMALL, E_SMALL), rel=REL
    )


# ----------------------------------------------------------------------------
# kge
# ----------------------------------------------------------------------------
def test_kge__formula_small_values():
    # published definition (Gupta et al. 2009, cited in the docstring; the
    # docstring itself gives no formula)
    assert of.kge(E_SMALL, S_SMALL) == pytest.approx(_kge(E_SMALL, S_SMALL), rel=REL)


def test_kge__formula_large_values():
    # published definition (Gupta et al. 2009, cited in the docstring)
    assert of.kge(E_LARGE, S_LARGE) == pytest.approx(_kge(E_LARGE, S_LARGE), rel=REL)


def test_kge__perfect_simulation_is_one():
    # identity: r = alpha = beta = 1 when s == e
    assert of.kge(E_LARGE, E_LARGE.copy()) == pytest.approx(1.0, rel=REL)


def test_kge__scaled_simulation():
    # identity: s = c*e gives r = 1, alpha = c, beta = c, so KGE = 1 - sqrt(2)*|c-1|
    c = 1.3
    assert of.kge(E_SMALL, c * E_SMALL) == pytest.approx(
        1 - np.sqrt(2.0) * abs(c - 1), rel=REL
    )


def test_kge__shifted_simulation():
    # identity: s = e + d gives r = 1, alpha = 1, beta = 1 + d/mean(e),
    # so KGE = 1 - |d|/mean(e)
    d = 200.0
    assert of.kge(E_LARGE, E_LARGE + d) == pytest.approx(
        1 - d / E_LARGE.mean(), rel=REL
    )


# ----------------------------------------------------------------------------
# kge_non_parametric
# ----------------------------------------------------------------------------
def test_kge_non_parametric__formula_small_values():
    # published definition (Pool et al. 2018, cited in the docstring; the
    # docstring itself gives no formula)
    assert of.kge_non_parametric(E_SMALL, S_SMALL) == pytest.approx(
        _kge_np(E_SMALL, S_SMALL), rel=REL
    )


def test_kge_non_parametric__formula_large_values():
    # published definition (Pool et al. 2018, cited in the docstring)
    assert of.kge_non_parametric(E_LARGE, S_LARGE) == pytest.approx(
        _kge_np(E_LARGE, S_LARGE), rel=REL
    )


def test_kge_non_parametric__perfect_simulation_is_one():
    # identity: rank correlation, alpha and beta are all 1 when s == e
    assert of.kge_non_parametric(E_LARGE, E_LARGE.copy()) == pytest.approx(
        1.0, rel=REL
    )


def test_kge_non_parametric__scaled_simulation():
    # identity: s = c*e keeps ranks and the normalised flow-duration curve, so
    # rank correlation = 1, alpha = 1, beta = c and KGE_np = 1 - |c-1|
    c = 1.3
    assert of.kge_non_parametric(E_SMALL, c * E_SMALL) == pytest.approx(
        1 - abs(c - 1), rel=REL
    )


# ----------------------------------------------------------------------------
# log_p  (no formula in the docstring: identity test only)
# ----------------------------------------------------------------------------
def test_log_p__perfect_simulation_not_worse_than_imperfect():
    # identity: a log-probability of the residuals cannot be higher for a
    # simulation with non-zero residuals than for one with zero residuals.
    # S_LARGE has the same order of magnitude as E_LARGE, so any data-dependent
    # scale is comparable in both calls.
    perfect = of.log_p(E_LARGE, E_LARGE.copy())
    imperfect = of.log_p(E_LARGE, S_LARGE)
    assert np.isfinite(perfect)
    assert np.isfinite(imperfect)
    assert perfect >= imperfect


# ----------------------------------------------------------------------------
# lognashsutcliffe
# ----------------------------------------------------------------------------
def test_lognashsutcliffe__formula_small_values():
    # documented formula, read as 1 - sum(log e - log s)^2 / sum(log e - log(mean e))^2
    assert of.lognashsutcliffe(E_SMALL, S_SMALL) == pytest.approx(
        _lognse(E_SMALL, S_SMALL), rel=REL
    )


def test_lognashsutcliffe__formula_large_values():
    # documented formula, read as 1 - sum(log e - log s)^2 / sum(log e - log(mean e))^2
    assert of.lognashsutcliffe(E_LARGE, S_LARGE) == pytest.approx(
        _lognse(E_LARGE, S_LARGE), rel=REL
    )


def test_lognashsutcliffe__perfect_simulation_is_one():
    # identity: log(e) - log(s) == 0 everywhere, so the efficiency is 1
    assert of.lognashsutcliffe(E_SMALL, E_SMALL.copy()) == pytest.approx(1.0, rel=REL)


def test_lognashsutcliffe__below_one_for_imperfect_simulation():
    # identity: numerator and denominator are positive when s != e
    assert of.lognashsutcliffe(E_LARGE, S_LARGE) < 1.0


# ----------------------------------------------------------------------------
# mae
# ----------------------------------------------------------------------------
def test_mae__formula_small_values():
    # documented formula
    assert of.mae(E_SMALL, S_SMALL) == pytest.approx(_mae(E_SMALL, S_SMALL), rel=REL)


def test_mae__formula_large_values():
    # documented formula
    assert of.mae(E_LARGE, S_LARGE) == pytest.approx(_mae(E_LARGE, S_LARGE), rel=REL)


def test_mae__perfect_simulation_is_zero():
    # identity: |e - s| == 0 everywhere
    assert of.mae(E_LARGE, E_LARGE.copy()) == pytest.approx(0.0, abs=1e-12)


def test_mae__symmetric_under_swap():
    # identity: |e - s| == |s - e|
    assert of.mae(E_SMALL, S_SMALL) == pytest.approx(of.mae(S_SMALL, E_SMALL), rel=REL)


def test_mae__constant_offset():
    # identity: s = e + d gives MAE = |d|
    assert of.mae(E_LARGE, E_LARGE + 7.0) == pytest.approx(7.0, rel=REL)


# ----------------------------------------------------------------------------
# mse
# ----------------------------------------------------------------------------
def test_mse__formula_small_values():
    # documented formula
    assert of.mse(E_SMALL, S_SMALL) == pytest.approx(_mse(E_SMALL, S_SMALL), rel=REL)


def test_mse__formula_large_values():
    # documented formula
    assert of.mse(E_LARGE, S_LARGE) == pytest.approx(_mse(E_LARGE, S_LARGE), rel=REL)


def test_mse__perfect_simulation_is_zero():
    # identity: (e - s)^2 == 0 everywhere
    assert of.mse(E_SMALL, E_SMALL.copy()) == pytest.approx(0.0, abs=1e-12)


def test_mse__symmetric_under_swap():
    # identity: (e - s)^2 == (s - e)^2
    assert of.mse(E_LARGE, S_LARGE) == pytest.approx(of.mse(S_LARGE, E_LARGE), rel=REL)


def test_mse__constant_offset():
    # identity: s = e + d gives MSE = d^2
    assert of.mse(E_LARGE, E_LARGE + 7.0) == pytest.approx(49.0, rel=REL)


# ----------------------------------------------------------------------------
# nashsutcliffe
# ----------------------------------------------------------------------------
def test_nashsutcliffe__formula_small_values():
    # documented formula
    assert of.nashsutcliffe(E_SMALL, S_SMALL) == pytest.approx(
        _nse(E_SMALL, S_SMALL), rel=REL
    )


def test_nashsutcliffe__formula_large_values():
    # documented formula
    assert of.nashsutcliffe(E_LARGE, S_LARGE) == pytest.approx(
        _nse(E_LARGE, S_LARGE), rel=REL
    )


def test_nashsutcliffe__perfect_simulation_is_one():
    # identity: numerator is 0 when s == e
    assert of.nashsutcliffe(E_LARGE, E_LARGE.copy()) == pytest.approx(1.0, rel=REL)


def test_nashsutcliffe__mean_of_observations_gives_zero():
    # identity: s_i = mean(e) makes numerator equal to denominator, so NSE = 0
    s = np.full_like(E_LARGE, E_LARGE.mean())
    assert of.nashsutcliffe(E_LARGE, s) == pytest.approx(0.0, abs=1e-9)


# ----------------------------------------------------------------------------
# pbias
# ----------------------------------------------------------------------------
def test_pbias__formula_small_values():
    # documented formula
    assert of.pbias(E_SMALL, S_SMALL) == pytest.approx(_pbias(E_SMALL, S_SMALL), rel=REL)


def test_pbias__formula_large_values():
    # documented formula
    assert of.pbias(E_LARGE, S_LARGE) == pytest.approx(_pbias(E_LARGE, S_LARGE), rel=REL)


def test_pbias__perfect_simulation_is_zero():
    # identity: sum(e - s) == 0
    assert of.pbias(E_LARGE, E_LARGE.copy()) == pytest.approx(0.0, abs=1e-12)


def test_pbias__ten_percent_overestimate_is_minus_ten():
    # identity: s = 1.1*e gives 100 * sum(e - 1.1e)/sum(e) = -10
    assert of.pbias(E_LARGE, 1.1 * E_LARGE) == pytest.approx(-10.0, rel=REL)


def test_pbias__twenty_percent_underestimate_is_plus_twenty():
    # identity: s = 0.8*e gives 100 * sum(e - 0.8e)/sum(e) = +20
    assert of.pbias(E_SMALL, 0.8 * E_SMALL) == pytest.approx(20.0, rel=REL)


# ----------------------------------------------------------------------------
# rmse
# ----------------------------------------------------------------------------
def test_rmse__formula_small_values():
    # documented formula
    assert of.rmse(E_SMALL, S_SMALL) == pytest.approx(_rmse(E_SMALL, S_SMALL), rel=REL)


def test_rmse__formula_large_values():
    # documented formula
    assert of.rmse(E_LARGE, S_LARGE) == pytest.approx(_rmse(E_LARGE, S_LARGE), rel=REL)


def test_rmse__perfect_simulation_is_zero():
    # identity: (e - s)^2 == 0 everywhere
    assert of.rmse(E_LARGE, E_LARGE.copy()) == pytest.approx(0.0, abs=1e-12)


def test_rmse__symmetric_under_swap():
    # identity: (e - s)^2 == (s - e)^2
    assert of.rmse(E_SMALL, S_SMALL) == pytest.approx(
        of.rmse(S_SMALL, E_SMALL), rel=REL
    )


def test_rmse__constant_offset():
    # identity: s = e + d gives RMSE = |d|
    assert of.rmse(E_LARGE, E_LARGE + 7.0) == pytest.approx(7.0, rel=REL)


# ----------------------------------------------------------------------------
# rrmse
# ----------------------------------------------------------------------------
def test_rrmse__formula_small_values():
    # documented formula
    assert of.rrmse(E_SMALL, S_SMALL) == pytest.approx(_rrmse(E_SMALL, S_SMALL), rel=REL)


def test_rrmse__formula_large_values():
    # documented formula
    assert of.rrmse(E_LARGE, S_LARGE) == pytest.approx(_rrmse(E_LARGE, S_LARGE), rel=REL)


def test_rrmse__perfect_simulation_is_zero():
    # identity: RMSE numerator is 0
    assert of.rrmse(E_SMALL, E_SMALL.copy()) == pytest.approx(0.0, abs=1e-12)


def test_rrmse__constant_offset():
    # identity: s = e + d gives RMSE = |d|, so RRMSE = |d| / mean(e)
    assert of.rrmse(E_LARGE, E_LARGE + 7.0) == pytest.approx(
        7.0 / E_LARGE.mean(), rel=REL
    )


def test_rrmse__normalised_by_evaluation_mean_not_simulation_mean():
    # identity: swapping the arguments changes only the denominator, so
    # rrmse(e, s) * mean(e) == rrmse(s, e) * mean(s)
    assert of.rrmse(E_LARGE, S_LARGE) * E_LARGE.mean() == pytest.approx(
        of.rrmse(S_LARGE, E_LARGE) * S_LARGE.mean(), rel=REL
    )


# ----------------------------------------------------------------------------
# rsquared
# ----------------------------------------------------------------------------
def test_rsquared__formula_small_values():
    # documented formula
    assert of.rsquared(E_SMALL, S_SMALL) == pytest.approx(
        _r(E_SMALL, S_SMALL) ** 2, rel=REL
    )


def test_rsquared__formula_large_values():
    # documented formula
    assert of.rsquared(E_LARGE, S_LARGE) == pytest.approx(
        _r(E_LARGE, S_LARGE) ** 2, rel=REL
    )


def test_rsquared__perfect_simulation_is_one():
    # identity: r = 1 when s == e
    assert of.rsquared(E_LARGE, E_LARGE.copy()) == pytest.approx(1.0, rel=REL)


def test_rsquared__symmetric_under_swap():
    # identity: formula is symmetric in e and s
    assert of.rsquared(E_SMALL, S_SMALL) == pytest.approx(
        of.rsquared(S_SMALL, E_SMALL), rel=REL
    )


def test_rsquared__negative_linear_transform_is_one():
    # identity: s = b - a*e gives r = -1 and therefore r^2 = 1
    assert of.rsquared(E_LARGE, 10000.0 - 2.0 * E_LARGE) == pytest.approx(1.0, rel=REL)


# ----------------------------------------------------------------------------
# rsr
# ----------------------------------------------------------------------------
def test_rsr__formula_small_values():
    # published definition (Moriasi et al. 2007, cited in the docstring; the
    # docstring itself gives no formula)
    assert of.rsr(E_SMALL, S_SMALL) == pytest.approx(_rsr(E_SMALL, S_SMALL), rel=REL)


def test_rsr__formula_large_values():
    # published definition (Moriasi et al. 2007, cited in the docstring)
    assert of.rsr(E_LARGE, S_LARGE) == pytest.approx(_rsr(E_LARGE, S_LARGE), rel=REL)


def test_rsr__perfect_simulation_is_zero():
    # identity: RMSE is 0 when s == e
    assert of.rsr(E_LARGE, E_LARGE.copy()) == pytest.approx(0.0, abs=1e-12)


def test_rsr__mean_of_observations_gives_one():
    # identity (Moriasi 2007 definition): s_i = mean(e) makes the numerator
    # equal to the denominator, so RSR = 1
    s = np.full_like(E_LARGE, E_LARGE.mean())
    assert of.rsr(E_LARGE, s) == pytest.approx(1.0, rel=REL)


# ----------------------------------------------------------------------------
# volume_error
# ----------------------------------------------------------------------------
def test_volume_error__formula_small_values():
    # documented formula: sum(simulation - evaluation) / sum(simulation)
    assert of.volume_error(E_SMALL, S_SMALL) == pytest.approx(
        _volume_error(E_SMALL, S_SMALL), rel=REL
    )


def test_volume_error__formula_large_values():
    # documented formula: sum(simulation - evaluation) / sum(simulation)
    assert of.volume_error(E_LARGE, S_LARGE) == pytest.approx(
        _volume_error(E_LARGE, S_LARGE), rel=REL
    )


def test_volume_error__perfect_simulation_is_zero():
    # identity: sum(s - e) == 0
    assert of.volume_error(E_LARGE, E_LARGE.copy()) == pytest.approx(0.0, abs=1e-12)


def test_volume_error__positive_when_simulation_overestimates():
    # identity: numerator sum(s - e) > 0 and the data are positive, so the sign
    # is positive whichever of the two sums is used as denominator
    assert of.volume_error(E_SMALL, 1.25 * E_SMALL) > 0


def test_volume_error__scaled_simulation_uses_simulation_sum():
    # identity from the documented formula: s = 1.25*e gives
    # sum(0.25 e) / sum(1.25 e) = 0.2
    assert of.volume_error(E_LARGE, 1.25 * E_LARGE) == pytest.approx(0.2, rel=REL)
