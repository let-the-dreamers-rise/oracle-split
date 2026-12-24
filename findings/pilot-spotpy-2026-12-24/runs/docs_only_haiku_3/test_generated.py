"""Unit tests for spotpy.objectivefunctions, written from /tmp/p3/w528/SPEC.md only.

Every expected value comes from a formula written in the spec docstrings, from the
paper the docstring cites (Gupta et al. 2009 for kge, Moriasi et al. 2007 for rsr,
Willmott 1981 for agreementindex, Kobayashi and Salam 2000 for decomposed_mse), or
from a mathematical identity that follows from those formulas.

Where the spec gives no value (log_p has no formula; kge_non_parametric and
lognashsutcliffe are only partly specified, and the return_all container is not
described) the tests check only what the spec states or what an identity forces.

Assumptions (not stated in the spec, flagged where used):
  * sigma in decomposed_mse is the population standard deviation (ddof=0), the
    convention that makes the documented decomposition equal to the MSE.
  * In kge, alpha = sd(s)/sd(e) and beta = mean(s)/mean(e) (Gupta et al. 2009).
"""
import math

import numpy as np
import pytest

import spotpy.objectivefunctions as of


# ---------------------------------------------------------------------------
# Fixed data sets (hand-checked; see the comments on each literal expectation)
# ---------------------------------------------------------------------------
E1 = [1.0, 2.0, 3.0, 4.0, 5.0]
S1 = [1.0, 3.0, 2.0, 5.0, 4.0]
# For E1/S1: mean(e) = 3, mean(s) = 3, sum(e-s)^2 = 4, sum(e-ebar)^2 = 10,
# sum(e-ebar)(s-sbar) = 8, N = 5.
E2 = [2.0, 4.0, 6.0, 8.0, 10.0]
S2 = [3.0, 3.0, 7.0, 6.0, 13.0]


# ---------------------------------------------------------------------------
# Reference implementations of the documented formulas (test-side only)
# ---------------------------------------------------------------------------
def _arr(x):
    return np.asarray(x, dtype=float)


def _ref_bias(e, s):
    return float(np.mean(_arr(e) - _arr(s)))


def _ref_mse(e, s):
    return float(np.mean((_arr(e) - _arr(s)) ** 2))


def _ref_rmse(e, s):
    return math.sqrt(_ref_mse(e, s))


def _ref_mae(e, s):
    return float(np.mean(np.abs(_arr(e) - _arr(s))))


def _ref_r(e, s):
    e, s = _arr(e), _arr(s)
    de, ds = e - e.mean(), s - s.mean()
    return float((de * ds).sum() / math.sqrt((de ** 2).sum() * (ds ** 2).sum()))


def _ref_cov(e, s):
    e, s = _arr(e), _arr(s)
    return float(np.mean((e - e.mean()) * (s - s.mean())))


def _ref_nse(e, s):
    e, s = _arr(e), _arr(s)
    return float(1.0 - ((e - s) ** 2).sum() / ((e - e.mean()) ** 2).sum())


def _ref_pbias(e, s):
    e, s = _arr(e), _arr(s)
    return float(100.0 * (e - s).sum() / e.sum())


def _ref_volume_error(e, s):
    e, s = _arr(e), _arr(s)
    return float((s - e).sum() / s.sum())


def _ref_rrmse(e, s):
    return _ref_rmse(e, s) / float(np.mean(_arr(e)))


def _ref_rsr(e, s):
    e, s = _arr(e), _arr(s)
    return float(math.sqrt(((e - s) ** 2).sum() / ((e - e.mean()) ** 2).sum()))


def _ref_agreement(e, s):
    e, s = _arr(e), _arr(s)
    ebar = e.mean()
    denom = ((np.abs(s - ebar) + np.abs(e - ebar)) ** 2).sum()
    return float(1.0 - ((e - s) ** 2).sum() / denom)


def _ref_dmse(e, s):
    e, s = _arr(e), _arr(s)
    sd_e, sd_s = e.std(), s.std()  # population sd (ddof=0), see module docstring
    lcs = 2.0 * sd_e * sd_s * (1.0 - _ref_r(e, s))
    return float((_ref_bias(e, s)) ** 2 + (sd_e - sd_s) ** 2 + lcs)


def _ref_kge_parts(e, s):
    e, s = _arr(e), _arr(s)
    cc = _ref_r(e, s)
    alpha = s.std() / e.std()
    beta = s.mean() / e.mean()
    return cc, alpha, beta


def _ref_kge(e, s):
    cc, alpha, beta = _ref_kge_parts(e, s)
    return float(1.0 - math.sqrt((cc - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def _random_pair(seed, n=25):
    rng = np.random.default_rng(seed)
    e = rng.uniform(1.0, 10.0, n)
    s = rng.uniform(1.0, 10.0, n)
    return e.tolist(), s.tolist()


def _assert_scalar_float(value):
    assert np.ndim(value) == 0
    assert isinstance(value, (float, np.floating))


def _flatten_numbers(obj):
    if isinstance(obj, dict):
        items = list(obj.values())
    elif isinstance(obj, (tuple, list, np.ndarray)):
        items = list(obj)
    else:
        items = [obj]
    out = []
    for item in items:
        if isinstance(item, (tuple, list, np.ndarray, dict)):
            out.extend(_flatten_numbers(item))
        else:
            out.append(float(item))
    return out


# ---------------------------------------------------------------------------
# agreementindex: d = 1 - sum((e-s)^2) / sum((|s-ebar| + |e-ebar|)^2)  (Willmott 1981)
# ---------------------------------------------------------------------------
def test_agreementindex__matches_hand_computed_value():
    # sum((e-s)^2) = 4; |s-3| + |e-3| = [4, 1, 1, 3, 3]; squares sum to 36.
    assert of.agreementindex(E1, S1) == pytest.approx(8.0 / 9.0, abs=1e-12)


def test_agreementindex__perfect_simulation_gives_one():
    e, _ = _random_pair(1)
    assert of.agreementindex(e, e) == pytest.approx(1.0, abs=1e-12)


def test_agreementindex__simulation_equal_to_mean_gives_zero():
    # With s = ebar, |s - ebar| = 0, so each denominator term is (e-ebar)^2 and the
    # denominator equals sum((e-ebar)^2), which also equals the numerator. So d = 0.
    e, _ = _random_pair(2)
    s = [float(np.mean(_arr(e)))] * len(e)
    assert of.agreementindex(e, s) == pytest.approx(0.0, abs=1e-12)


def test_agreementindex__value_lies_between_zero_and_one():
    # Termwise |e-s| <= |s-ebar| + |e-ebar|, so 0 <= d <= 1.
    for seed in range(5):
        e, s = _random_pair(100 + seed)
        d = of.agreementindex(e, s)
        assert 0.0 <= d <= 1.0


def test_agreementindex__matches_formula_on_random_data():
    e, s = _random_pair(3)
    assert of.agreementindex(e, s) == pytest.approx(_ref_agreement(e, s), rel=1e-10)


def test_agreementindex__returns_scalar_float():
    _assert_scalar_float(of.agreementindex(E1, S1))


# ---------------------------------------------------------------------------
# bias: mean(e - s)  (Gupta et al. 1998)
# ---------------------------------------------------------------------------
def test_bias__matches_hand_computed_value():
    # e - s = [-1, 0, 1, 2], mean 0.5
    assert of.bias([1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0]) == pytest.approx(0.5, abs=1e-12)


def test_bias__identical_series_gives_zero():
    e, _ = _random_pair(4)
    assert of.bias(e, e) == pytest.approx(0.0, abs=1e-12)


def test_bias__constant_shift_gives_negative_shift():
    # s = e + c gives e - s = -c for every i.
    e, _ = _random_pair(5)
    c = 1.75
    s = [x + c for x in e]
    assert of.bias(e, s) == pytest.approx(-c, abs=1e-12)


def test_bias__swapping_arguments_flips_sign():
    e, s = _random_pair(6)
    assert of.bias(e, s) == pytest.approx(-of.bias(s, e), abs=1e-12)


def test_bias__matches_formula_on_random_data():
    e, s = _random_pair(7)
    assert of.bias(e, s) == pytest.approx(_ref_bias(e, s), rel=1e-10, abs=1e-12)


def test_bias__returns_scalar_float():
    _assert_scalar_float(of.bias(E1, S1))


# ---------------------------------------------------------------------------
# correlationcoefficient: Pearson r
# ---------------------------------------------------------------------------
def test_correlationcoefficient__matches_hand_computed_value():
    # sum(de*ds) = 8, sum(de^2) = 10, sum(ds^2) = 10  ->  r = 0.8
    assert of.correlationcoefficient(E1, S1) == pytest.approx(0.8, abs=1e-12)


def test_correlationcoefficient__positive_linear_relation_gives_one():
    e, _ = _random_pair(8)
    s = [2.0 * x + 3.0 for x in e]
    assert of.correlationcoefficient(e, s) == pytest.approx(1.0, abs=1e-10)


def test_correlationcoefficient__negative_linear_relation_gives_minus_one():
    e, _ = _random_pair(9)
    s = [-x for x in e]
    assert of.correlationcoefficient(e, s) == pytest.approx(-1.0, abs=1e-10)


def test_correlationcoefficient__invariant_to_positive_affine_change_of_simulation():
    e, s = _random_pair(10)
    s2 = [5.0 * x + 7.0 for x in s]
    assert of.correlationcoefficient(e, s2) == pytest.approx(of.correlationcoefficient(e, s), abs=1e-10)


def test_correlationcoefficient__symmetric_in_arguments():
    e, s = _random_pair(11)
    assert of.correlationcoefficient(e, s) == pytest.approx(of.correlationcoefficient(s, e), abs=1e-12)


def test_correlationcoefficient__negating_simulation_flips_sign():
    e, s = _random_pair(12)
    neg = [-x for x in s]
    assert of.correlationcoefficient(e, neg) == pytest.approx(-of.correlationcoefficient(e, s), abs=1e-10)


def test_correlationcoefficient__value_lies_in_minus_one_to_one():
    for seed in range(5):
        e, s = _random_pair(200 + seed)
        r = of.correlationcoefficient(e, s)
        assert -1.0 - 1e-12 <= r <= 1.0 + 1e-12


def test_correlationcoefficient__matches_formula_on_random_data():
    e, s = _random_pair(13)
    assert of.correlationcoefficient(e, s) == pytest.approx(_ref_r(e, s), rel=1e-10)


def test_correlationcoefficient__returns_scalar_float():
    _assert_scalar_float(of.correlationcoefficient(E1, S1))


# ---------------------------------------------------------------------------
# covariance: (1/N) sum((e-ebar)(s-sbar))
# ---------------------------------------------------------------------------
def test_covariance__matches_hand_computed_value():
    # sum(de*ds) = 8, N = 5 -> 1.6
    assert of.covariance(E1, S1) == pytest.approx(1.6, abs=1e-12)


def test_covariance__of_series_with_itself_is_population_variance():
    e, _ = _random_pair(14)
    assert of.covariance(e, e) == pytest.approx(float(np.var(_arr(e))), rel=1e-10)


def test_covariance__symmetric_in_arguments():
    e, s = _random_pair(15)
    assert of.covariance(e, s) == pytest.approx(of.covariance(s, e), abs=1e-12)


def test_covariance__constant_simulation_gives_zero():
    e, _ = _random_pair(16)
    s = [4.2] * len(e)
    assert of.covariance(e, s) == pytest.approx(0.0, abs=1e-12)


def test_covariance__scales_linearly_in_simulation():
    e, s = _random_pair(17)
    s2 = [2.0 * x for x in s]
    assert of.covariance(e, s2) == pytest.approx(2.0 * of.covariance(e, s), rel=1e-10)


def test_covariance__matches_formula_on_random_data():
    e, s = _random_pair(18)
    assert of.covariance(e, s) == pytest.approx(_ref_cov(e, s), rel=1e-10)


def test_covariance__returns_scalar_float():
    _assert_scalar_float(of.covariance(E1, S1))


# ---------------------------------------------------------------------------
# decomposed_mse: bias^2 + (sd_e - sd_s)^2 + 2 sd_e sd_s (1 - r)  (Kobayashi & Salam 2000)
# Value checks that depend on sigma being the population sd are marked as such.
# ---------------------------------------------------------------------------
def test_decomposed_mse__matches_hand_computed_value():
    # bias = 0; sd_e = sd_s = sqrt(2) (population), so SDSD = 0;
    # LCS = 2 * 2 * (1 - 0.8) = 0.8. Population sd assumed (see module docstring).
    assert of.decomposed_mse(E1, S1) == pytest.approx(0.8, abs=1e-12)


def test_decomposed_mse__identical_series_gives_zero():
    e, _ = _random_pair(19)
    assert of.decomposed_mse(e, e) == pytest.approx(0.0, abs=1e-12)


def test_decomposed_mse__constant_shift_gives_squared_shift():
    # s = e + c: bias^2 = c^2, same sd (SDSD = 0), r = 1 (LCS = 0).
    # Independent of the sd convention.
    e, _ = _random_pair(20)
    c = -2.5
    s = [x + c for x in e]
    assert of.decomposed_mse(e, s) == pytest.approx(c * c, rel=1e-10)


def test_decomposed_mse__equals_mse_by_decomposition_identity():
    # Population sd assumed; the documented terms sum to the MSE.
    for seed in range(3):
        e, s = _random_pair(300 + seed)
        assert of.decomposed_mse(e, s) == pytest.approx(of.mse(e, s), rel=1e-9)


def test_decomposed_mse__matches_formula_on_random_data():
    e, s = _random_pair(21)
    assert of.decomposed_mse(e, s) == pytest.approx(_ref_dmse(e, s), rel=1e-10)


def test_decomposed_mse__returns_scalar_float():
    _assert_scalar_float(of.decomposed_mse(E1, S1))


# ---------------------------------------------------------------------------
# kge: 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)  (Gupta et al. 2009)
# alpha = sd(s)/sd(e), beta = mean(s)/mean(e); return_all adds cc, alpha, beta.
# The spec does not describe the return_all container or order, so that test
# only checks that the four numbers are present, in any order.
# ---------------------------------------------------------------------------
def test_kge__matches_hand_computed_value():
    # E2/S2: r = 0.88724, alpha = 1.29615, beta = 1.06667
    assert of.kge(E2, S2) == pytest.approx(0.6761759405639778, abs=1e-9)


def test_kge__perfect_simulation_gives_one():
    e, _ = _random_pair(22)
    assert of.kge(e, e) == pytest.approx(1.0, abs=1e-10)


def test_kge__scaled_simulation_matches_paper_components():
    # s = 2e: r = 1, alpha = 2, beta = 2 -> KGE = 1 - sqrt(2).
    # With the reversed ratio convention this would be 1 - sqrt(0.5), so this
    # also checks the alpha/beta direction used in Gupta et al. (2009).
    e, _ = _random_pair(23)
    s = [2.0 * x for x in e]
    assert of.kge(e, s) == pytest.approx(1.0 - math.sqrt(2.0), abs=1e-10)


def test_kge__default_return_is_scalar_and_equals_return_all_false():
    e, s = _random_pair(24)
    value = of.kge(e, s)
    _assert_scalar_float(value)
    assert value == pytest.approx(of.kge(e, s, return_all=False), abs=1e-14)


def test_kge__return_all_contains_kge_cc_alpha_and_beta():
    # Container and order are not documented: check presence of the four values.
    e, s = E2, S2
    cc, alpha, beta = _ref_kge_parts(e, s)
    expected_kge = of.kge(e, s)
    values = _flatten_numbers(of.kge(e, s, return_all=True))
    assert len(values) == 4
    for target in (expected_kge, cc, alpha, beta):
        assert any(math.isclose(v, target, abs_tol=1e-9) for v in values)


def test_kge__value_is_at_most_one():
    for seed in range(5):
        e, s = _random_pair(400 + seed)
        assert of.kge(e, s) <= 1.0 + 1e-12


def test_kge__matches_formula_on_random_data():
    e, s = _random_pair(25)
    assert of.kge(e, s) == pytest.approx(_ref_kge(e, s), rel=1e-10)


# ---------------------------------------------------------------------------
# kge_non_parametric (Pool, Vis & Seibert 2018). The spec does not give the
# formula, so only identities and the shared return_all shape are tested.
# ---------------------------------------------------------------------------
def test_kge_non_parametric__perfect_simulation_gives_one():
    e, _ = _random_pair(26)
    assert of.kge_non_parametric(e, e) == pytest.approx(1.0, abs=1e-10)


def test_kge_non_parametric__value_is_at_most_one():
    for seed in range(5):
        e, s = _random_pair(500 + seed)
        assert of.kge_non_parametric(e, s) <= 1.0 + 1e-12


def test_kge_non_parametric__default_return_is_scalar():
    e, s = _random_pair(27)
    _assert_scalar_float(of.kge_non_parametric(e, s))


def test_kge_non_parametric__return_all_has_four_values_including_kge():
    e, s = _random_pair(28)
    value = of.kge_non_parametric(e, s)
    values = _flatten_numbers(of.kge_non_parametric(e, s, return_all=True))
    assert len(values) == 4
    assert any(math.isclose(v, value, abs_tol=1e-9) for v in values)


def test_kge_non_parametric__return_all_for_perfect_simulation_is_all_ones():
    e, _ = _random_pair(29)
    values = _flatten_numbers(of.kge_non_parametric(e, e, return_all=True))
    assert len(values) == 4
    for v in values:
        assert v == pytest.approx(1.0, abs=1e-10)


# ---------------------------------------------------------------------------
# log_p: the spec gives no formula, so no value test. Only the stated return
# type (float) and determinism are checked.
# ---------------------------------------------------------------------------
def test_log_p__returns_scalar_float_for_list_input():
    e, s = _random_pair(30)
    _assert_scalar_float(of.log_p(e, s))


def test_log_p__same_inputs_give_same_output():
    e, s = _random_pair(31)
    assert of.log_p(e, s) == of.log_p(e, s)


def test_log_p__accepts_plain_python_lists_of_equal_length():
    value = of.log_p([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
    _assert_scalar_float(value)
    assert math.isfinite(float(value))


# ---------------------------------------------------------------------------
# lognashsutcliffe: log-transformed NSE with optional epsilon. The formula in the
# spec is garbled, so tests use only the NSE form (1 - SSE/SS) and invariances
# that hold for any log-difference form.
# ---------------------------------------------------------------------------
def test_lognashsutcliffe__perfect_simulation_gives_one():
    # Assumes the usual NSE form: numerator is zero for s = e.
    e, _ = _random_pair(32)
    assert of.lognashsutcliffe(e, e) == pytest.approx(1.0, abs=1e-10)


def test_lognashsutcliffe__value_is_at_most_one():
    for seed in range(5):
        e, s = _random_pair(600 + seed)
        assert of.lognashsutcliffe(e, s) <= 1.0 + 1e-12


def test_lognashsutcliffe__invariant_to_common_positive_scaling():
    # log(k*e) - log(k*s) = log(e) - log(s), so the log-space NSE is unchanged.
    e, s = _random_pair(33)
    k = 7.5
    e2 = [k * x for x in e]
    s2 = [k * x for x in s]
    assert of.lognashsutcliffe(e2, s2) == pytest.approx(of.lognashsutcliffe(e, s), rel=1e-9)


def test_lognashsutcliffe__default_epsilon_equals_explicit_zero():
    e, s = _random_pair(34)
    assert of.lognashsutcliffe(e, s) == pytest.approx(of.lognashsutcliffe(e, s, epsilon=0), abs=1e-14)


def test_lognashsutcliffe__zeros_with_positive_epsilon_give_finite_value():
    # Spec: epsilon is added to the data where zeros occur, so log is defined.
    e = [0.0, 1.0, 2.0, 3.0, 4.0]
    s = [0.0, 1.5, 1.0, 3.5, 4.0]
    value = of.lognashsutcliffe(e, s, epsilon=0.1)
    _assert_scalar_float(value)
    assert math.isfinite(float(value))


def test_lognashsutcliffe__accepts_list_epsilon_of_same_length():
    e = [0.0, 1.0, 2.0, 3.0, 4.0]
    s = [0.0, 1.5, 1.0, 3.5, 4.0]
    value = of.lognashsutcliffe(e, s, epsilon=[0.1, 0.1, 0.1, 0.1, 0.1])
    assert math.isfinite(float(value))


# ---------------------------------------------------------------------------
# mae: mean(|e - s|)
# ---------------------------------------------------------------------------
def test_mae__matches_hand_computed_value():
    # |e-s| = [0, 1, 1, 1, 1], mean 0.8
    assert of.mae(E1, S1) == pytest.approx(0.8, abs=1e-12)


def test_mae__identical_series_gives_zero():
    e, _ = _random_pair(35)
    assert of.mae(e, e) == pytest.approx(0.0, abs=1e-12)


def test_mae__constant_shift_gives_absolute_shift():
    e, _ = _random_pair(36)
    s = [x - 3.0 for x in e]
    assert of.mae(e, s) == pytest.approx(3.0, abs=1e-12)


def test_mae__symmetric_in_arguments():
    e, s = _random_pair(37)
    assert of.mae(e, s) == pytest.approx(of.mae(s, e), abs=1e-12)


def test_mae__bounds_absolute_bias():
    # |mean(d)| <= mean(|d|)
    e, s = _random_pair(38)
    assert of.mae(e, s) >= abs(of.bias(e, s)) - 1e-12


def test_mae__matches_formula_on_random_data():
    e, s = _random_pair(39)
    assert of.mae(e, s) == pytest.approx(_ref_mae(e, s), rel=1e-10)


def test_mae__returns_scalar_float():
    _assert_scalar_float(of.mae(E1, S1))


# ---------------------------------------------------------------------------
# mse: mean((e - s)^2)
# ---------------------------------------------------------------------------
def test_mse__matches_hand_computed_value():
    # (e-s)^2 = [0, 1, 1, 1, 1], mean 0.8
    assert of.mse(E1, S1) == pytest.approx(0.8, abs=1e-12)


def test_mse__identical_series_gives_zero():
    e, _ = _random_pair(40)
    assert of.mse(e, e) == pytest.approx(0.0, abs=1e-12)


def test_mse__constant_shift_gives_squared_shift():
    e, _ = _random_pair(41)
    s = [x + 2.0 for x in e]
    assert of.mse(e, s) == pytest.approx(4.0, rel=1e-10)


def test_mse__is_at_least_squared_bias():
    # MSE = bias^2 + variance of (e - s) >= bias^2
    e, s = _random_pair(42)
    assert of.mse(e, s) >= of.bias(e, s) ** 2 - 1e-12


def test_mse__symmetric_in_arguments():
    e, s = _random_pair(43)
    assert of.mse(e, s) == pytest.approx(of.mse(s, e), rel=1e-12)


def test_mse__matches_formula_on_random_data():
    e, s = _random_pair(44)
    assert of.mse(e, s) == pytest.approx(_ref_mse(e, s), rel=1e-10)


def test_mse__returns_scalar_float():
    _assert_scalar_float(of.mse(E1, S1))


# ---------------------------------------------------------------------------
# nashsutcliffe: 1 - sum((e-s)^2) / sum((e-ebar)^2)
# ---------------------------------------------------------------------------
def test_nashsutcliffe__matches_hand_computed_value():
    # 1 - 4/10
    assert of.nashsutcliffe(E1, S1) == pytest.approx(0.6, abs=1e-12)


def test_nashsutcliffe__perfect_simulation_gives_one():
    e, _ = _random_pair(45)
    assert of.nashsutcliffe(e, e) == pytest.approx(1.0, abs=1e-12)


def test_nashsutcliffe__mean_simulation_gives_zero():
    # s = ebar makes numerator = denominator.
    e, _ = _random_pair(46)
    s = [float(np.mean(_arr(e)))] * len(e)
    assert of.nashsutcliffe(e, s) == pytest.approx(0.0, abs=1e-12)


def test_nashsutcliffe__equals_one_minus_mse_over_variance():
    e, s = _random_pair(47)
    expected = 1.0 - of.mse(e, s) / float(np.var(_arr(e)))
    assert of.nashsutcliffe(e, s) == pytest.approx(expected, rel=1e-10)


def test_nashsutcliffe__value_is_at_most_one():
    for seed in range(5):
        e, s = _random_pair(700 + seed)
        assert of.nashsutcliffe(e, s) <= 1.0 + 1e-12


def test_nashsutcliffe__matches_formula_on_random_data():
    e, s = _random_pair(48)
    assert of.nashsutcliffe(e, s) == pytest.approx(_ref_nse(e, s), rel=1e-10)


def test_nashsutcliffe__returns_scalar_float():
    _assert_scalar_float(of.nashsutcliffe(E1, S1))


# ---------------------------------------------------------------------------
# pbias: 100 * sum(e - s) / sum(e)
# ---------------------------------------------------------------------------
def test_pbias__matches_hand_computed_value():
    # e - s = [1, -2], sum -1; sum(e) = 30 -> 100 * -1/30 = -10/3
    assert of.pbias([10.0, 20.0], [9.0, 22.0]) == pytest.approx(-10.0 / 3.0, abs=1e-12)


def test_pbias__identical_series_gives_zero():
    e, _ = _random_pair(49)
    assert of.pbias(e, e) == pytest.approx(0.0, abs=1e-12)


def test_pbias__double_simulation_gives_minus_hundred():
    # s = 2e: 100 * (-sum e) / sum e = -100
    e, _ = _random_pair(50)
    s = [2.0 * x for x in e]
    assert of.pbias(e, s) == pytest.approx(-100.0, rel=1e-10)


def test_pbias__half_simulation_gives_fifty():
    # s = 0.5e: 100 * (0.5 sum e) / sum e = 50
    e, _ = _random_pair(51)
    s = [0.5 * x for x in e]
    assert of.pbias(e, s) == pytest.approx(50.0, rel=1e-10)


def test_pbias__matches_formula_on_random_data():
    e, s = _random_pair(52)
    assert of.pbias(e, s) == pytest.approx(_ref_pbias(e, s), rel=1e-10)


def test_pbias__returns_scalar_float():
    _assert_scalar_float(of.pbias([10.0, 20.0], [9.0, 22.0]))


# ---------------------------------------------------------------------------
# rmse: sqrt(mean((e - s)^2))
# ---------------------------------------------------------------------------
def test_rmse__matches_hand_computed_value():
    assert of.rmse(E1, S1) == pytest.approx(math.sqrt(0.8), abs=1e-12)


def test_rmse__identical_series_gives_zero():
    e, _ = _random_pair(53)
    assert of.rmse(e, e) == pytest.approx(0.0, abs=1e-12)


def test_rmse__constant_shift_gives_absolute_shift():
    e, _ = _random_pair(54)
    s = [x - 1.25 for x in e]
    assert of.rmse(e, s) == pytest.approx(1.25, rel=1e-10)


def test_rmse__is_square_root_of_mse():
    e, s = _random_pair(55)
    assert of.rmse(e, s) == pytest.approx(math.sqrt(of.mse(e, s)), rel=1e-12)


def test_rmse__is_at_least_mae():
    # Power-mean inequality: RMS >= mean absolute value.
    e, s = _random_pair(56)
    assert of.rmse(e, s) >= of.mae(e, s) - 1e-12


def test_rmse__matches_formula_on_random_data():
    e, s = _random_pair(57)
    assert of.rmse(e, s) == pytest.approx(_ref_rmse(e, s), rel=1e-10)


def test_rmse__returns_scalar_float():
    _assert_scalar_float(of.rmse(E1, S1))


# ---------------------------------------------------------------------------
# rrmse: rmse / mean(e)
# ---------------------------------------------------------------------------
def test_rrmse__matches_hand_computed_value():
    # sqrt(0.8) / 3
    assert of.rrmse(E1, S1) == pytest.approx(math.sqrt(0.8) / 3.0, abs=1e-12)


def test_rrmse__identical_series_gives_zero():
    e, _ = _random_pair(58)
    assert of.rrmse(e, e) == pytest.approx(0.0, abs=1e-12)


def test_rrmse__constant_shift_gives_shift_over_mean():
    e, _ = _random_pair(59)
    c = 0.5
    s = [x + c for x in e]
    assert of.rrmse(e, s) == pytest.approx(c / float(np.mean(_arr(e))), rel=1e-10)


def test_rrmse__equals_rmse_over_mean_of_observations():
    e, s = _random_pair(60)
    assert of.rrmse(e, s) == pytest.approx(of.rmse(e, s) / float(np.mean(_arr(e))), rel=1e-12)


def test_rrmse__is_invariant_to_common_scaling():
    # Both rmse and mean(e) scale with k.
    e, s = _random_pair(61)
    k = 3.0
    e2 = [k * x for x in e]
    s2 = [k * x for x in s]
    assert of.rrmse(e2, s2) == pytest.approx(of.rrmse(e, s), rel=1e-10)


def test_rrmse__matches_formula_on_random_data():
    e, s = _random_pair(62)
    assert of.rrmse(e, s) == pytest.approx(_ref_rrmse(e, s), rel=1e-10)


def test_rrmse__returns_scalar_float():
    _assert_scalar_float(of.rrmse(E1, S1))


# ---------------------------------------------------------------------------
# rsquared: r^2
# ---------------------------------------------------------------------------
def test_rsquared__matches_hand_computed_value():
    # r = 0.8 -> r^2 = 0.64
    assert of.rsquared(E1, S1) == pytest.approx(0.64, abs=1e-12)


def test_rsquared__equals_squared_correlation_coefficient():
    e, s = _random_pair(63)
    assert of.rsquared(e, s) == pytest.approx(of.correlationcoefficient(e, s) ** 2, rel=1e-10)


def test_rsquared__perfect_positive_linear_gives_one():
    e, _ = _random_pair(64)
    s = [3.0 * x - 1.0 for x in e]
    assert of.rsquared(e, s) == pytest.approx(1.0, abs=1e-10)


def test_rsquared__perfect_negative_linear_gives_one():
    e, _ = _random_pair(65)
    s = [-0.5 * x + 4.0 for x in e]
    assert of.rsquared(e, s) == pytest.approx(1.0, abs=1e-10)


def test_rsquared__value_lies_between_zero_and_one():
    for seed in range(5):
        e, s = _random_pair(800 + seed)
        assert -1e-12 <= of.rsquared(e, s) <= 1.0 + 1e-12


def test_rsquared__invariant_to_positive_affine_change_of_simulation():
    e, s = _random_pair(66)
    s2 = [5.0 * x + 7.0 for x in s]
    assert of.rsquared(e, s2) == pytest.approx(of.rsquared(e, s), abs=1e-10)


def test_rsquared__matches_formula_on_random_data():
    e, s = _random_pair(67)
    assert of.rsquared(e, s) == pytest.approx(_ref_r(e, s) ** 2, rel=1e-10)


def test_rsquared__returns_scalar_float():
    _assert_scalar_float(of.rsquared(E1, S1))


# ---------------------------------------------------------------------------
# rsr: RMSE / sd(e) (Moriasi et al. 2007)
# ---------------------------------------------------------------------------
def test_rsr__matches_hand_computed_value():
    # RMSE = sqrt(0.8), sd(e) = sqrt(2) -> sqrt(0.4)
    assert of.rsr(E1, S1) == pytest.approx(math.sqrt(0.4), abs=1e-12)


def test_rsr__perfect_simulation_gives_zero():
    e, _ = _random_pair(68)
    assert of.rsr(e, e) == pytest.approx(0.0, abs=1e-12)


def test_rsr__mean_simulation_gives_one():
    # RMSE with s = ebar equals the population sd of e, so the ratio is 1.
    e, _ = _random_pair(69)
    s = [float(np.mean(_arr(e)))] * len(e)
    assert of.rsr(e, s) == pytest.approx(1.0, abs=1e-10)


def test_rsr__squared_equals_one_minus_nse():
    e, s = _random_pair(70)
    assert of.rsr(e, s) ** 2 == pytest.approx(1.0 - of.nashsutcliffe(e, s), rel=1e-10)


def test_rsr__is_non_negative():
    e, s = _random_pair(71)
    assert of.rsr(e, s) >= 0.0


def test_rsr__is_invariant_to_common_scaling():
    e, s = _random_pair(72)
    e2 = [4.0 * x for x in e]
    s2 = [4.0 * x for x in s]
    assert of.rsr(e2, s2) == pytest.approx(of.rsr(e, s), rel=1e-10)


def test_rsr__matches_formula_on_random_data():
    e, s = _random_pair(73)
    assert of.rsr(e, s) == pytest.approx(_ref_rsr(e, s), rel=1e-10)


def test_rsr__returns_scalar_float():
    _assert_scalar_float(of.rsr(E1, S1))


# ---------------------------------------------------------------------------
# volume_error: sum(s - e) / sum(s)   (formula as written in the spec docstring)
# ---------------------------------------------------------------------------
def test_volume_error__matches_hand_computed_value():
    # sum(s-e) = 4, sum(s) = 14 -> 2/7
    assert of.volume_error([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]) == pytest.approx(2.0 / 7.0, abs=1e-12)


def test_volume_error__identical_series_gives_zero():
    e, _ = _random_pair(74)
    assert of.volume_error(e, e) == pytest.approx(0.0, abs=1e-12)


def test_volume_error__double_simulation_gives_half():
    # s = 2e: sum(e)/(2 sum(e)) = 0.5
    e, _ = _random_pair(75)
    s = [2.0 * x for x in e]
    assert of.volume_error(e, s) == pytest.approx(0.5, rel=1e-10)


def test_volume_error__half_simulation_gives_minus_one():
    # s = 0.5e: -0.5 sum(e) / (0.5 sum(e)) = -1
    e, _ = _random_pair(76)
    s = [0.5 * x for x in e]
    assert of.volume_error(e, s) == pytest.approx(-1.0, rel=1e-10)


def test_volume_error__matches_formula_on_random_data():
    e, s = _random_pair(77)
    assert of.volume_error(e, s) == pytest.approx(_ref_volume_error(e, s), rel=1e-10)


def test_volume_error__returns_scalar_float():
    _assert_scalar_float(of.volume_error([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]))
