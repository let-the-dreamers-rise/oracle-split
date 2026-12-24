"""Unit tests for ``spotpy.objectivefunctions``, written from the documentation only.

Sources of the expected values
------------------------------
* the formula in each docstring,
* the paper a docstring cites (Gupta et al. 2009 for ``kge``, Pool et al. 2018
  for ``kge_non_parametric``, Moriasi et al. 2007 for ``rsr``, Kobayashi and
  Salam 2000 for ``decomposed_mse``),
* mathematical identities that follow from those formulas.

No expected value was taken from running or reading spotpy.

Places where the documentation is incomplete or contradicts itself
------------------------------------------------------------------
* ``log_p``: no formula and no reference, so there is NO value test. Only the
  documented return type and basic sanity are checked.
* ``lognashsutcliffe``: the printed formula has unbalanced brackets and a stray
  ``-1)*-1``. It is read as ``1 - A / B`` (the Nash-Sutcliffe efficiency that the
  docstring names). The denominator is printed with log(mean(e)), while the usual
  definition has mean(log(e)). Exactly one test depends on that choice:
  ``test_lognashsutcliffe__denominator_uses_log_of_mean_evaluation``.
* ``volume_error``: the printed formula divides by sum(simulation). The tests
  that depend on that denominator are kept apart from those that do not.
* ``kge_non_parametric``: the docstring calls ``alpha`` the "ratio of the standard
  deviation", but the cited paper replaces exactly that term by one based on the
  flow duration curve. The efficiency is tested against the paper. The ``alpha``
  returned by ``return_all=True`` has no test.

Empty input, unequal lengths, NaN, constant observations and zero sums are not
documented and are not tested.
"""

import math

import pytest

import spotpy.objectivefunctions as of


# Small series with easy arithmetic: mean 2.5, sum of squared deviations 5,
# population variance 1.25.
E4 = [1.0, 2.0, 3.0, 4.0]
# Same values in another order: correlation with E4 is 4 / 5 = 0.8.
S4 = [1.0, 3.0, 2.0, 4.0]
R4 = [4.0, 3.0, 2.0, 1.0]

# Positive, irregular series without ties, used with the formulas below.
OBS = [2.3, 5.1, 9.7, 14.2, 11.8, 7.4, 4.9, 3.6, 2.9, 6.5]
SIM = [2.9, 4.2, 11.3, 12.7, 13.1, 6.8, 5.5, 3.1, 1.7, 8.4]


def close(value, rel=1e-9, abs_=1e-9):
    return pytest.approx(value, rel=rel, abs=abs_)


def _mean(x):
    return math.fsum(x) / len(x)


def _sse(e, s):
    """Sum of squared errors."""
    return math.fsum((a - b) ** 2 for a, b in zip(e, s))


def _ssd(x):
    """Sum of squared deviations from the mean."""
    m = _mean(x)
    return math.fsum((a - m) ** 2 for a in x)


def _scp(e, s):
    """Sum of cross products of the deviations."""
    me, ms = _mean(e), _mean(s)
    return math.fsum((a - me) * (b - ms) for a, b in zip(e, s))


def _pearson(e, s):
    return _scp(e, s) / (math.sqrt(_ssd(e)) * math.sqrt(_ssd(s)))


def _ranks(x):
    """Ranks 1..n; only valid without ties."""
    assert len(set(x)) == len(x)
    order = sorted(x)
    return [float(order.index(v) + 1) for v in x]


def _affine(x, a, b):
    return [a * v + b for v in x]


# ---------------------------------------------------------------------------
# agreementindex: d = 1 - sum((e-s)^2) / sum((|s-mean(e)| + |e-mean(e)|)^2)
# ---------------------------------------------------------------------------


def test_agreementindex__perfect_simulation_is_one():
    assert of.agreementindex(OBS, list(OBS)) == close(1.0)


def test_agreementindex__simulation_equal_to_observed_mean_is_zero():
    # |s - mean(e)| = 0, so numerator and denominator are both sum((e-mean(e))^2).
    assert of.agreementindex(E4, [2.5] * 4) == close(0.0)


def test_agreementindex__hand_computed_value():
    # numerator 0+1+1+0 = 2, denominator 9+1+1+9 = 20
    assert of.agreementindex(E4, S4) == close(0.9)


def test_agreementindex__uses_mean_of_evaluation():
    # mean(e) = 2: numerator 1+4+9 = 14, denominator 1+4+25 = 30
    assert of.agreementindex([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == close(8.0 / 15.0)
    # Roles swapped, mean(e) = 4: numerator 14, denominator 25+4+9 = 38
    assert of.agreementindex([2.0, 4.0, 6.0], [1.0, 2.0, 3.0]) == close(12.0 / 19.0)


def test_agreementindex__matches_documented_formula():
    m = _mean(OBS)
    den = math.fsum((abs(s - m) + abs(e - m)) ** 2 for e, s in zip(OBS, SIM))
    assert of.agreementindex(OBS, SIM) == close(1.0 - _sse(OBS, SIM) / den)


def test_agreementindex__stays_between_zero_and_one():
    # The triangle inequality makes the denominator at least the numerator.
    for sim in (SIM, OBS[::-1], _affine(OBS, -3.0, 100.0), _affine(OBS, 50.0, 0.0)):
        assert -1e-12 <= of.agreementindex(OBS, sim) <= 1.0 + 1e-12


def test_agreementindex__unchanged_by_common_shift_and_scale():
    e, s = _affine(E4, 3.0, 7.0), _affine(S4, 3.0, 7.0)
    assert of.agreementindex(e, s) == close(0.9)


def test_agreementindex__returns_float():
    assert isinstance(of.agreementindex(OBS, SIM), float)


# ---------------------------------------------------------------------------
# bias: 1/N * sum(e - s)
# ---------------------------------------------------------------------------


def test_bias__perfect_simulation_is_zero():
    assert of.bias(OBS, list(OBS)) == close(0.0)


def test_bias__hand_computed_value():
    # differences e - s: 3, 1, 5, -1 -> 8 / 4
    assert of.bias([10.0, 20.0, 30.0, 40.0], [7.0, 19.0, 25.0, 41.0]) == close(2.0)


def test_bias__positive_when_simulation_too_low():
    # The formula is evaluation minus simulation.
    assert of.bias(E4, _affine(E4, 1.0, -0.75)) == close(0.75)


def test_bias__negative_when_simulation_too_high():
    assert of.bias(E4, _affine(E4, 1.0, 0.75)) == close(-0.75)


def test_bias__opposite_errors_cancel():
    assert of.bias(E4, R4) == close(0.0)


def test_bias__equals_difference_of_means():
    assert of.bias(OBS, SIM) == close(_mean(OBS) - _mean(SIM))


def test_bias__swapping_arguments_changes_sign():
    e, s = [1.0, 5.0, 9.0], [2.0, 2.0, 5.0]
    assert of.bias(e, s) == close(2.0)
    assert of.bias(s, e) == close(-2.0)


def test_bias__returns_float():
    assert isinstance(of.bias(OBS, SIM), float)


# ---------------------------------------------------------------------------
# correlationcoefficient: Pearson's r
# ---------------------------------------------------------------------------


def test_correlationcoefficient__increasing_linear_relation_is_one():
    assert of.correlationcoefficient(OBS, _affine(OBS, 2.5, -4.0)) == close(1.0)


def test_correlationcoefficient__decreasing_linear_relation_is_minus_one():
    assert of.correlationcoefficient(OBS, _affine(OBS, -0.5, 9.0)) == close(-1.0)


def test_correlationcoefficient__hand_computed_value():
    # cross products 2.25 - 0.25 - 0.25 + 2.25 = 4, both sums of squares are 5
    assert of.correlationcoefficient(E4, S4) == close(0.8)


def test_correlationcoefficient__uncorrelated_series_is_zero():
    assert of.correlationcoefficient([1.0, 2.0, 3.0], [1.0, 0.0, 1.0]) == close(0.0)


def test_correlationcoefficient__is_linear_not_rank_correlation():
    # A rank correlation would be 1. Pearson: 25 / sqrt(5 * 129)
    assert of.correlationcoefficient(E4, [1.0, 4.0, 9.0, 16.0]) == close(
        25.0 / math.sqrt(645.0)
    )


def test_correlationcoefficient__matches_documented_formula():
    assert of.correlationcoefficient(OBS, SIM) == close(_pearson(OBS, SIM))


def test_correlationcoefficient__symmetric_in_arguments():
    expected = _pearson(OBS, SIM)
    assert of.correlationcoefficient(SIM, OBS) == close(expected)


def test_correlationcoefficient__unchanged_by_positive_affine_transform():
    assert of.correlationcoefficient(E4, _affine(S4, 7.0, -3.0)) == close(0.8)


def test_correlationcoefficient__returns_float():
    assert isinstance(of.correlationcoefficient(OBS, SIM), float)


# ---------------------------------------------------------------------------
# covariance: 1/N * sum((e - mean(e)) * (s - mean(s)))
# ---------------------------------------------------------------------------


def test_covariance__hand_computed_value_with_divisor_n():
    # Sum of cross products is 4, divided by N = 4 (N - 1 would give 4/3).
    assert of.covariance(E4, S4) == close(1.0)


def test_covariance__with_itself_is_population_variance():
    assert of.covariance(E4, list(E4)) == close(1.25)


def test_covariance__negative_for_opposite_series():
    assert of.covariance(E4, R4) == close(-1.25)


def test_covariance__constant_simulation_is_zero():
    assert of.covariance(OBS, [3.0] * len(OBS)) == close(0.0)


def test_covariance__matches_documented_formula():
    assert of.covariance(OBS, SIM) == close(_scp(OBS, SIM) / len(OBS))


def test_covariance__symmetric_in_arguments():
    assert of.covariance(SIM, OBS) == close(_scp(OBS, SIM) / len(OBS))


def test_covariance__shift_has_no_effect_and_scale_is_linear():
    assert of.covariance(_affine(E4, 1.0, 100.0), _affine(S4, 1.0, -20.0)) == close(1.0)
    assert of.covariance(_affine(E4, 2.0, 0.0), _affine(S4, -3.0, 0.0)) == close(-6.0)


def test_covariance__returns_float():
    assert isinstance(of.covariance(OBS, SIM), float)


# ---------------------------------------------------------------------------
# decomposed_mse: bias^2 + SDSD + LCS (Kobayashi and Salam 2000).
# With population standard deviations the three parts add up to the MSE exactly.
# ---------------------------------------------------------------------------


def test_decomposed_mse__perfect_simulation_is_zero():
    assert of.decomposed_mse(OBS, list(OBS)) == close(0.0)


def test_decomposed_mse__only_bias_part():
    # Shifted by 3: equal standard deviations and r = 1.
    assert of.decomposed_mse(E4, _affine(E4, 1.0, 3.0)) == close(9.0)


def test_decomposed_mse__only_sdsd_part():
    # Same mean, r = 1, doubled spread: (sigma - 2 sigma)^2 = sigma^2 = 1.25
    assert of.decomposed_mse(E4, _affine(E4, 2.0, -2.5)) == close(1.25)


def test_decomposed_mse__only_lcs_part():
    # Same mean and spread, r = -1: 2 * 1.25 * (1 - (-1)) = 5
    assert of.decomposed_mse(E4, R4) == close(5.0)


def test_decomposed_mse__bias_and_sdsd_parts_add_up():
    # s = 2e: bias^2 = 6.25, SDSD = 1.25, LCS = 0
    assert of.decomposed_mse(E4, _affine(E4, 2.0, 0.0)) == close(7.5)


def test_decomposed_mse__equals_mean_squared_error():
    assert of.decomposed_mse(OBS, SIM) == close(_sse(OBS, SIM) / len(OBS))


def test_decomposed_mse__matches_documented_formula():
    n = len(OBS)
    sd_e, sd_s = math.sqrt(_ssd(OBS) / n), math.sqrt(_ssd(SIM) / n)
    bias_sq = (_mean(OBS) - _mean(SIM)) ** 2
    sdsd = (sd_e - sd_s) ** 2
    lcs = 2.0 * sd_e * sd_s * (1.0 - _pearson(OBS, SIM))
    assert of.decomposed_mse(OBS, SIM) == close(bias_sq + sdsd + lcs)


def test_decomposed_mse__returns_float():
    assert isinstance(of.decomposed_mse(OBS, SIM), float)


# ---------------------------------------------------------------------------
# kge (Gupta et al. 2009): 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)
# alpha = sd(sim) / sd(obs), beta = mean(sim) / mean(obs)
# ---------------------------------------------------------------------------

# r = 0.8, alpha = 1.3, beta = 1.6: 1 - sqrt(0.04 + 0.09 + 0.36) = 0.3
KGE_SIM = [2.05, 4.65, 3.35, 5.95]


def test_kge__perfect_simulation_is_one():
    assert of.kge(OBS, list(OBS)) == close(1.0)


def test_kge__only_correlation_term():
    # r = -1, alpha = beta = 1
    assert of.kge(E4, R4) == close(-1.0)


def test_kge__only_variability_term():
    # r = 1, alpha = 2, beta = 1
    assert of.kge(E4, _affine(E4, 2.0, -2.5)) == close(0.0)


def test_kge__only_bias_term():
    # r = 1, alpha = 1, beta = 2
    assert of.kge(E4, _affine(E4, 1.0, 2.5)) == close(0.0)


def test_kge__scaled_simulation_affects_alpha_and_beta():
    # alpha = beta = 2. The later 2012 variant (ratio of the coefficients of
    # variation) would give 0 here, so this pins the 2009 form.
    assert of.kge(E4, _affine(E4, 2.0, 0.0)) == close(1.0 - math.sqrt(2.0))


def test_kge__hand_computed_value_with_three_terms():
    assert of.kge(E4, KGE_SIM) == close(0.3)


def test_kge__ratios_are_simulation_over_evaluation():
    # s = e / 2: alpha = beta = 0.5 (the inverse ratios would be 2)
    assert of.kge(E4, _affine(E4, 0.5, 0.0)) == close(1.0 - math.sqrt(0.5))


def test_kge__matches_paper_formula():
    r = _pearson(OBS, SIM)
    alpha = math.sqrt(_ssd(SIM) / _ssd(OBS))
    beta = _mean(SIM) / _mean(OBS)
    expected = 1.0 - math.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    assert of.kge(OBS, SIM) == close(expected)


def test_kge__return_all_gives_components_in_documented_order():
    # The docstring lists kge, cc, alpha, beta.
    value, cc, alpha, beta = of.kge(E4, KGE_SIM, return_all=True)
    assert value == close(0.3)
    assert cc == close(0.8)
    assert alpha == close(1.3)
    assert beta == close(1.6)


def test_kge__return_all_defaults_to_false():
    assert of.kge(E4, KGE_SIM, return_all=False) == close(0.3)
    assert of.kge(E4, KGE_SIM) == of.kge(E4, KGE_SIM, return_all=False)


# ---------------------------------------------------------------------------
# kge_non_parametric (Pool, Vis and Seibert 2018):
#   1 - sqrt((beta-1)^2 + (alpha_NP-1)^2 + (r_S-1)^2)
#   beta     = mean(sim) / mean(obs)
#   alpha_NP = 1 - 1/2 * sum_k |sim_(k)/(n*mean(sim)) - obs_(k)/(n*mean(obs))|
#              with both series sorted (normalised flow duration curves)
#   r_S      = Spearman rank correlation
# ---------------------------------------------------------------------------

# Ranks 1, 3, 2, 4 -> r_S = 0.8; mean 3 -> beta = 1.2; sorted shares
# 0.05, 0.15, 0.35, 0.45 against 0.1, 0.2, 0.3, 0.4 -> alpha_NP = 0.9.
# 1 - sqrt(0.04 + 0.01 + 0.04) = 0.7
NP_SIM = [0.6, 4.2, 1.8, 5.4]


def test_kge_non_parametric__perfect_simulation_is_one():
    assert of.kge_non_parametric(OBS, list(OBS)) == close(1.0)


def test_kge_non_parametric__only_correlation_term():
    # Reversed order: r_S = -1, same flow duration curve, same mean.
    assert of.kge_non_parametric(E4, R4) == close(-1.0)


def test_kge_non_parametric__scaling_affects_only_beta():
    # The curves are normalised by the mean, so alpha_NP stays 1 and beta = 2.
    # With a ratio of standard deviations the result would be 1 - sqrt(2).
    assert of.kge_non_parametric(E4, _affine(E4, 2.0, 0.0)) == close(0.0)


def test_kge_non_parametric__only_variability_term_and_rank_correlation():
    # s = e^2 / 3: same mean and same ranks, so only alpha_NP differs from 1.
    # Shares 1/30, 4/30, 9/30, 16/30 against 3/30, 6/30, 9/30, 12/30:
    # sum of differences 8/30, alpha_NP = 1 - 4/30 = 13/15.
    sim = [1.0 / 3.0, 4.0 / 3.0, 3.0, 16.0 / 3.0]
    assert of.kge_non_parametric(E4, sim) == close(13.0 / 15.0)


def test_kge_non_parametric__constant_offset():
    # s = e + 2.5: r_S = 1, beta = 2, sum of share differences 0.2 -> 0.9
    assert of.kge_non_parametric(E4, _affine(E4, 1.0, 2.5)) == close(
        1.0 - math.sqrt(1.01)
    )


def test_kge_non_parametric__hand_computed_value_with_three_terms():
    assert of.kge_non_parametric(E4, NP_SIM) == close(0.7)


def test_kge_non_parametric__matches_paper_formula():
    n = len(OBS)
    r_s = _pearson(_ranks(OBS), _ranks(SIM))
    beta = _mean(SIM) / _mean(OBS)
    alpha = 1.0 - 0.5 * math.fsum(
        abs(s / (n * _mean(SIM)) - e / (n * _mean(OBS)))
        for e, s in zip(sorted(OBS), sorted(SIM))
    )
    expected = 1.0 - math.sqrt((beta - 1) ** 2 + (alpha - 1) ** 2 + (r_s - 1) ** 2)
    assert of.kge_non_parametric(OBS, SIM) == close(expected)


def test_kge_non_parametric__return_all_efficiency_correlation_and_beta():
    # Documented order: kge, cc, alpha, beta. alpha is left out on purpose:
    # the docstring and the cited paper define it differently.
    value, cc, _alpha, beta = of.kge_non_parametric(E4, NP_SIM, return_all=True)
    assert value == close(0.7)
    assert cc == close(0.8)
    assert beta == close(1.2)


def test_kge_non_parametric__return_all_defaults_to_false():
    assert of.kge_non_parametric(E4, NP_SIM, return_all=False) == close(0.7)
    assert of.kge_non_parametric(E4, NP_SIM) == of.kge_non_parametric(
        E4, NP_SIM, return_all=False
    )


# ---------------------------------------------------------------------------
# log_p: the documentation gives no formula and no reference -> no value test.
# ---------------------------------------------------------------------------


def test_log_p__returns_float():
    assert isinstance(of.log_p(OBS, SIM), float)


def test_log_p__is_not_nan_for_ordinary_data():
    assert not math.isnan(of.log_p(OBS, SIM))


def test_log_p__same_input_gives_same_result():
    assert of.log_p(OBS, SIM) == of.log_p(list(OBS), list(SIM))


# ---------------------------------------------------------------------------
# lognashsutcliffe: 1 - sum((log e - log s)^2) / B
# B does not depend on the simulation, so most tests avoid relying on its form.
# ---------------------------------------------------------------------------


def test_lognashsutcliffe__perfect_simulation_is_one():
    assert of.lognashsutcliffe(OBS, list(OBS)) == close(1.0)


def test_lognashsutcliffe__shortfall_grows_with_squared_log_error():
    # log error is log(2) for s = 2e and 2*log(2) for s = 4e.
    one = 1.0 - of.lognashsutcliffe(OBS, _affine(OBS, 2.0, 0.0))
    two = 1.0 - of.lognashsutcliffe(OBS, _affine(OBS, 4.0, 0.0))
    assert one > 0.0
    assert two == close(4.0 * one)


def test_lognashsutcliffe__halving_and_doubling_are_equally_bad():
    # (log e - log 2e)^2 = (log e - log e/2)^2
    double = of.lognashsutcliffe(OBS, _affine(OBS, 2.0, 0.0))
    half = of.lognashsutcliffe(OBS, _affine(OBS, 0.5, 0.0))
    assert double < 1.0
    assert double == close(half)


def test_lognashsutcliffe__shortfall_ratio_matches_documented_numerator():
    # B cancels in the ratio of two shortfalls for the same evaluation data.
    def numerator(sim):
        return math.fsum((math.log(e) - math.log(s)) ** 2 for e, s in zip(OBS, sim))

    other = OBS[::-1]
    ratio = (1.0 - of.lognashsutcliffe(OBS, SIM)) / (
        1.0 - of.lognashsutcliffe(OBS, other)
    )
    assert ratio == close(numerator(SIM) / numerator(other))


def test_lognashsutcliffe__denominator_uses_log_of_mean_evaluation():
    # Literal reading of the printed denominator, sum((log e - log(mean e))^2).
    # e = 1, 2, 3 has mean 2, so B = log(2)^2 + 0 + log(1.5)^2.
    # Fails if the code uses the more common mean(log e) instead.
    a = 3.0 * math.log(2.0) ** 2
    b = math.log(2.0) ** 2 + math.log(1.5) ** 2
    assert of.lognashsutcliffe([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == close(1.0 - a / b)


def test_lognashsutcliffe__unchanged_by_common_scale():
    # A common factor (a change of unit) cancels in every log difference.
    base = of.lognashsutcliffe(OBS, SIM)
    scaled = of.lognashsutcliffe(_affine(OBS, 1000.0, 0.0), _affine(SIM, 1000.0, 0.0))
    assert base < 1.0
    assert scaled == close(base)


def test_lognashsutcliffe__epsilon_is_added_to_both_series():
    e, s = [0.0, 1.0, 3.0, 7.0], [1.0, 0.0, 4.0, 5.0]
    shifted = of.lognashsutcliffe([1.0, 2.0, 4.0, 8.0], [2.0, 1.0, 5.0, 6.0])
    assert shifted < 1.0
    assert of.lognashsutcliffe(e, s, epsilon=1.0) == close(shifted)


def test_lognashsutcliffe__epsilon_allows_zero_values():
    data = [0.0, 1.0, 3.0, 7.0]
    assert of.lognashsutcliffe(data, list(data), epsilon=0.5) == close(1.0)


def test_lognashsutcliffe__epsilon_defaults_to_zero():
    default = of.lognashsutcliffe(OBS, SIM)
    assert default == close(of.lognashsutcliffe(OBS, SIM, epsilon=0))
    assert default != close(of.lognashsutcliffe(OBS, SIM, epsilon=5.0))


def test_lognashsutcliffe__epsilon_accepts_list():
    # The docstring allows "float or list".
    e, s, eps = [0.0, 1.0, 2.0], [1.0, 3.0, 0.0], [1.0, 2.0, 3.0]
    expected = of.lognashsutcliffe([1.0, 3.0, 5.0], [2.0, 5.0, 3.0])
    assert expected < 1.0
    assert of.lognashsutcliffe(e, s, epsilon=eps) == close(expected)


def test_lognashsutcliffe__returns_float():
    assert isinstance(of.lognashsutcliffe(OBS, SIM), float)


# ---------------------------------------------------------------------------
# mae: 1/N * sum(|e - s|)
# ---------------------------------------------------------------------------


def test_mae__perfect_simulation_is_zero():
    assert of.mae(OBS, list(OBS)) == close(0.0)


def test_mae__hand_computed_value():
    # |3| + |1| + |5| + |-1| = 10
    assert of.mae([10.0, 20.0, 30.0, 40.0], [7.0, 19.0, 25.0, 41.0]) == close(2.5)


def test_mae__opposite_errors_do_not_cancel():
    # 3 + 1 + 1 + 3 = 8
    assert of.mae(E4, R4) == close(2.0)


def test_mae__constant_offset_in_either_direction():
    assert of.mae(OBS, _affine(OBS, 1.0, 1.5)) == close(1.5)
    assert of.mae(OBS, _affine(OBS, 1.0, -1.5)) == close(1.5)


def test_mae__matches_documented_formula():
    expected = math.fsum(abs(e - s) for e, s in zip(OBS, SIM)) / len(OBS)
    assert of.mae(OBS, SIM) == close(expected)
    assert of.mae(SIM, OBS) == close(expected)


def test_mae__scales_with_the_data():
    assert of.mae(_affine(E4, -10.0, 0.0), _affine(R4, -10.0, 0.0)) == close(20.0)


def test_mae__returns_float():
    assert isinstance(of.mae(OBS, SIM), float)


# ---------------------------------------------------------------------------
# mse: 1/N * sum((e - s)^2)
# ---------------------------------------------------------------------------


def test_mse__perfect_simulation_is_zero():
    assert of.mse(OBS, list(OBS)) == close(0.0)


def test_mse__hand_computed_value():
    # 9 + 1 + 25 + 1 = 36
    assert of.mse([10.0, 20.0, 30.0, 40.0], [7.0, 19.0, 25.0, 41.0]) == close(9.0)


def test_mse__constant_offset_is_squared():
    assert of.mse(OBS, _affine(OBS, 1.0, -3.0)) == close(9.0)


def test_mse__matches_documented_formula():
    expected = _sse(OBS, SIM) / len(OBS)
    assert of.mse(OBS, SIM) == close(expected)
    assert of.mse(SIM, OBS) == close(expected)


def test_mse__equals_squared_bias_plus_error_variance():
    err = [e - s for e, s in zip(OBS, SIM)]
    assert of.mse(OBS, SIM) == close(_mean(err) ** 2 + _ssd(err) / len(err))


def test_mse__scales_quadratically():
    # Reversed E4 has MSE 5; both series times 3 gives 9 * 5.
    assert of.mse(_affine(E4, 3.0, 0.0), _affine(R4, 3.0, 0.0)) == close(45.0)


def test_mse__returns_float():
    assert isinstance(of.mse(OBS, SIM), float)


# ---------------------------------------------------------------------------
# nashsutcliffe: 1 - sum((e - s)^2) / sum((e - mean(e))^2)
# ---------------------------------------------------------------------------


def test_nashsutcliffe__perfect_simulation_is_one():
    assert of.nashsutcliffe(OBS, list(OBS)) == close(1.0)


def test_nashsutcliffe__simulation_equal_to_observed_mean_is_zero():
    assert of.nashsutcliffe(OBS, [_mean(OBS)] * len(OBS)) == close(0.0)


def test_nashsutcliffe__hand_computed_value():
    # 1 - 2 / 5
    assert of.nashsutcliffe(E4, S4) == close(0.6)


def test_nashsutcliffe__negative_when_worse_than_the_mean():
    # squared errors 9 + 1 + 1 + 9 = 20 -> 1 - 20 / 5
    assert of.nashsutcliffe(E4, R4) == close(-3.0)


def test_nashsutcliffe__denominator_uses_evaluation():
    # s = 2e, squared errors 30: 1 - 30/5. With the roles swapped: 1 - 30/20.
    double = _affine(E4, 2.0, 0.0)
    assert of.nashsutcliffe(E4, double) == close(-5.0)
    assert of.nashsutcliffe(double, E4) == close(-0.5)


def test_nashsutcliffe__matches_documented_formula():
    assert of.nashsutcliffe(OBS, SIM) == close(1.0 - _sse(OBS, SIM) / _ssd(OBS))


def test_nashsutcliffe__unchanged_by_common_shift_and_scale():
    assert of.nashsutcliffe(_affine(E4, 4.0, -9.0), _affine(S4, 4.0, -9.0)) == close(0.6)


def test_nashsutcliffe__returns_float():
    assert isinstance(of.nashsutcliffe(OBS, SIM), float)


# ---------------------------------------------------------------------------
# pbias: 100 * sum(e - s) / sum(e)
# ---------------------------------------------------------------------------


def test_pbias__perfect_simulation_is_zero():
    assert of.pbias(OBS, list(OBS)) == close(0.0)


def test_pbias__positive_when_simulation_too_low():
    # s = 0.9 e
    assert of.pbias(OBS, _affine(OBS, 0.9, 0.0)) == close(10.0)


def test_pbias__negative_when_simulation_too_high():
    # s = 1.25 e
    assert of.pbias(OBS, _affine(OBS, 1.25, 0.0)) == close(-25.0)


def test_pbias__hand_computed_value():
    # sum(e - s) = 8, sum(e) = 100
    assert of.pbias([10.0, 20.0, 30.0, 40.0], [7.0, 19.0, 25.0, 41.0]) == close(8.0)


def test_pbias__equal_totals_give_zero():
    assert of.pbias(E4, R4) == close(0.0)


def test_pbias__magnitude_is_relative_to_evaluation_total():
    # Independent of the sign convention: |6 - 12| / 6 and |12 - 6| / 12.
    e, s = [1.0, 2.0, 3.0], [2.0, 4.0, 6.0]
    assert abs(of.pbias(e, s)) == close(100.0)
    assert abs(of.pbias(s, e)) == close(50.0)


def test_pbias__matches_documented_formula():
    expected = 100.0 * (math.fsum(OBS) - math.fsum(SIM)) / math.fsum(OBS)
    assert of.pbias(OBS, SIM) == close(expected)


def test_pbias__returns_float():
    assert isinstance(of.pbias(OBS, SIM), float)


# ---------------------------------------------------------------------------
# rmse: sqrt(1/N * sum((e - s)^2))
# ---------------------------------------------------------------------------


def test_rmse__perfect_simulation_is_zero():
    assert of.rmse(OBS, list(OBS)) == close(0.0)


def test_rmse__hand_computed_value():
    # sqrt((9 + 1 + 25 + 1) / 4)
    assert of.rmse([10.0, 20.0, 30.0, 40.0], [7.0, 19.0, 25.0, 41.0]) == close(3.0)


def test_rmse__constant_offset_gives_its_magnitude():
    assert of.rmse(OBS, _affine(OBS, 1.0, 2.5)) == close(2.5)
    assert of.rmse(OBS, _affine(OBS, 1.0, -2.5)) == close(2.5)


def test_rmse__matches_documented_formula():
    expected = math.sqrt(_sse(OBS, SIM) / len(OBS))
    assert of.rmse(OBS, SIM) == close(expected)
    assert of.rmse(SIM, OBS) == close(expected)


def test_rmse__scales_linearly():
    # Reversed E4 has RMSE sqrt(5).
    assert of.rmse(_affine(E4, 3.0, 0.0), _affine(R4, 3.0, 0.0)) == close(
        3.0 * math.sqrt(5.0)
    )


def test_rmse__not_below_mean_absolute_error():
    mean_abs = math.fsum(abs(e - s) for e, s in zip(OBS, SIM)) / len(OBS)
    assert of.rmse(OBS, SIM) >= mean_abs


def test_rmse__returns_float():
    assert isinstance(of.rmse(OBS, SIM), float)


# ---------------------------------------------------------------------------
# rrmse: rmse / mean(e)
# ---------------------------------------------------------------------------


def test_rrmse__perfect_simulation_is_zero():
    assert of.rrmse(OBS, list(OBS)) == close(0.0)


def test_rrmse__hand_computed_value():
    # RMSE 3, mean(e) 25
    assert of.rrmse([10.0, 20.0, 30.0, 40.0], [7.0, 19.0, 25.0, 41.0]) == close(0.12)


def test_rrmse__divides_by_mean_of_evaluation():
    # RMSE is 5 both ways; the means are 2 and 7.
    low, high = [1.0, 2.0, 3.0], [6.0, 7.0, 8.0]
    assert of.rrmse(low, high) == close(5.0 / 2.0)
    assert of.rrmse(high, low) == close(5.0 / 7.0)


def test_rrmse__matches_documented_formula():
    expected = math.sqrt(_sse(OBS, SIM) / len(OBS)) / _mean(OBS)
    assert of.rrmse(OBS, SIM) == close(expected)


def test_rrmse__unchanged_by_common_scale():
    # A change of unit cancels: sqrt(5) / 2.5
    assert of.rrmse(_affine(E4, 40.0, 0.0), _affine(R4, 40.0, 0.0)) == close(
        math.sqrt(5.0) / 2.5
    )


def test_rrmse__returns_float():
    assert isinstance(of.rrmse(OBS, SIM), float)


# ---------------------------------------------------------------------------
# rsquared: square of Pearson's r
# ---------------------------------------------------------------------------


def test_rsquared__increasing_linear_relation_is_one():
    assert of.rsquared(OBS, _affine(OBS, 3.0, 2.0)) == close(1.0)


def test_rsquared__decreasing_linear_relation_is_one():
    assert of.rsquared(OBS, _affine(OBS, -3.0, 2.0)) == close(1.0)


def test_rsquared__hand_computed_value():
    # r = 0.8. (1 - SSE/SST, the other quantity called R^2, would be 0.6.)
    assert of.rsquared(E4, S4) == close(0.64)


def test_rsquared__uncorrelated_series_is_zero():
    assert of.rsquared([1.0, 2.0, 3.0], [1.0, 0.0, 1.0]) == close(0.0)


def test_rsquared__matches_documented_formula():
    expected = _pearson(OBS, SIM) ** 2
    assert of.rsquared(OBS, SIM) == close(expected)
    assert of.rsquared(SIM, OBS) == close(expected)


def test_rsquared__ignores_bias_and_scale_of_simulation():
    assert of.rsquared(E4, _affine(S4, -10.0, 500.0)) == close(0.64)


def test_rsquared__returns_float():
    assert isinstance(of.rsquared(OBS, SIM), float)


# ---------------------------------------------------------------------------
# rsr (Moriasi et al. 2007):
#   RMSE / STDEV_obs = sqrt(sum((o - s)^2)) / sqrt(sum((o - mean(o))^2))
# The number of values cancels, so RSR = sqrt(1 - NSE).
# ---------------------------------------------------------------------------


def test_rsr__perfect_simulation_is_zero():
    assert of.rsr(OBS, list(OBS)) == close(0.0)


def test_rsr__simulation_equal_to_observed_mean_is_one():
    assert of.rsr(OBS, [_mean(OBS)] * len(OBS)) == close(1.0)


def test_rsr__hand_computed_value():
    # squared errors 1 + 0.25 = 1.25, squared deviations 5 -> sqrt(1/4)
    assert of.rsr(E4, [2.0, 2.5, 3.0, 4.0]) == close(0.5)


def test_rsr__reversed_series():
    # sqrt(20 / 5)
    assert of.rsr(E4, R4) == close(2.0)


def test_rsr__standard_deviation_is_that_of_the_evaluation():
    # s = 2e, squared errors 30: sqrt(30/5). With the roles swapped: sqrt(30/20).
    double = _affine(E4, 2.0, 0.0)
    assert of.rsr(E4, double) == close(math.sqrt(6.0))
    assert of.rsr(double, E4) == close(math.sqrt(1.5))


def test_rsr__matches_paper_formula():
    assert of.rsr(OBS, SIM) == close(math.sqrt(_sse(OBS, SIM)) / math.sqrt(_ssd(OBS)))


def test_rsr__unchanged_by_common_shift_and_scale():
    assert of.rsr(_affine(E4, 6.0, 11.0), _affine(R4, 6.0, 11.0)) == close(2.0)


# ---------------------------------------------------------------------------
# volume_error: sum(simulation - evaluation) / sum(simulation)
# ---------------------------------------------------------------------------


def test_volume_error__perfect_simulation_is_zero():
    assert of.volume_error(OBS, list(OBS)) == close(0.0)


def test_volume_error__equal_totals_give_zero():
    # Only the totals (long-term water balance) matter, not the timing.
    assert of.volume_error(E4, R4) == close(0.0)


def test_volume_error__positive_when_simulation_too_high():
    assert of.volume_error(OBS, _affine(OBS, 1.0, 0.5)) > 0.0


def test_volume_error__negative_when_simulation_too_low():
    assert of.volume_error(OBS, _affine(OBS, 1.0, -0.5)) < 0.0


def test_volume_error__independent_of_order_in_time():
    assert of.volume_error(OBS, SIM) == close(of.volume_error(OBS[::-1], sorted(SIM)))


def test_volume_error__hand_computed_value():
    # (10 - 6) / 10. Dividing by the observed total would give 4/6.
    assert of.volume_error([1.0, 2.0, 3.0], [2.0, 3.0, 5.0]) == close(0.4)


def test_volume_error__denominator_is_simulated_total():
    # s = 2e: (2E - E) / 2E. s = e/2: (E/2 - E) / (E/2).
    assert of.volume_error(OBS, _affine(OBS, 2.0, 0.0)) == close(0.5)
    assert of.volume_error(OBS, _affine(OBS, 0.5, 0.0)) == close(-1.0)


def test_volume_error__matches_documented_formula():
    expected = math.fsum(s - e for e, s in zip(OBS, SIM)) / math.fsum(SIM)
    assert of.volume_error(OBS, SIM) == close(expected)


def test_volume_error__returns_float():
    assert isinstance(of.volume_error(OBS, SIM), float)
