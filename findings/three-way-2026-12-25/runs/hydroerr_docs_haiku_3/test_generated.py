"""Unit tests for the HydroErr.HydroErr functions described in SPEC.md.

Every expected value comes from a formula written in the spec, or from an
identity that follows from those formulas. Where the spec does not fix a
convention, the test says which one it uses:
- acc: sigma is taken as the population standard deviation (ddof=0). The spec's
  range statement (1 = perfect correlation) only holds under that convention.
- mean_var: the spec does not say which variance convention is used, so the
  formula test accepts either ddof=0 or ddof=1.

Not tested, because the spec does not say what should be returned: empty input,
mismatched lengths, zero denominators when no removal flag is set, the untrusted
example outputs, and the ranges the spec leaves blank.
"""
import numpy as np
import HydroErr.HydroErr as he

RTOL = 1e-9
ATOL = 1e-12
LN2 = np.log(2.0)
LN3 = np.log(3.0)

# Mixed positive data, used for formula, NaN/inf and removal checks.
SIM = np.array([5.0, 7.0, 9.0, 2.0, 4.5, 6.7])
OBS = np.array([4.7, 6.0, 10.0, 2.5, 4.0, 6.8])
# Simulated values are exactly twice the observed values, so ratios are 2.
SIM2 = np.array([2.0, 4.0, 8.0])
OBS2 = np.array([1.0, 2.0, 4.0])


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)


# Reference implementations, written directly from the spec formulas.
def _ref_mle(s, o):
    return np.mean(np.log(s / o))


def _ref_male(s, o):
    return np.mean(np.abs(np.log(s / o)))


def _ref_msle(s, o):
    return np.mean(np.log(s / o) ** 2)


def _ref_acc(s, o):
    # sigma = population standard deviation (ddof=0), see module docstring
    return np.mean((s - s.mean()) * (o - o.mean())) / (np.std(s) * np.std(o))


def _ref_mapd(s, o):
    return 100.0 * np.sum(np.abs(s - o)) / np.sum(np.abs(o))


def _ref_mape(s, o):
    return 100.0 * np.mean(np.abs((s - o) / o))


def _ref_rmse(s, o):
    return np.sqrt(np.mean((s - o) ** 2))


def _ref_nse(s, o):
    return 1.0 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)


def _ref_pearson(s, o):
    num = np.sum((o - o.mean()) * (s - s.mean()))
    den = np.sqrt(np.sum((o - o.mean()) ** 2) * np.sum((s - s.mean()) ** 2))
    return num / den


def _h1(s, o):
    return (s - o) / o


def _h7(s, o):
    return (s - o) / np.minimum(o, s)


def _h8(s, o):
    return (s - o) / np.maximum(o, s)


def _h10(s, o):
    return np.log(s / o)


def _ref_mhe(h):
    return lambda s, o: np.mean(h(s, o))


def _ref_mahe(h):
    return lambda s, o: np.mean(np.abs(h(s, o)))


def _ref_rmshe(h):
    return lambda s, o: np.sqrt(np.mean(h(s, o) ** 2))


# Shared checks. Each one applies to any function with the common signature.
def _check_formula(func, ref):
    _close(func(SIM, OBS), ref(SIM, OBS))


def _check_literal(func, expected):
    _close(func(SIM2, OBS2), expected)


def _check_returns_numpy_scalar(func):
    result = func(SIM, OBS)
    assert isinstance(result, np.floating)
    assert np.ndim(result) == 0


def _check_list_and_int_inputs(func):
    _close(func(SIM.tolist(), OBS.tolist()), func(SIM, OBS))
    _close(func(np.array([2, 4, 8]), np.array([1, 2, 4])), func(SIM2, OBS2))


def _check_nan_pairs_dropped(func):
    # NaN in simulated at index 2 and in observed at index 4: both pairs go.
    sim = SIM.copy()
    sim[2] = np.nan
    obs = OBS.copy()
    obs[4] = np.nan
    keep = [0, 1, 3, 5]
    _close(func(sim, obs), func(SIM[keep], OBS[keep]))


def _check_replace_nan(func):
    # SIM[2] is 9.0 and OBS[3] is 2.5, so substituting those values
    # must reproduce the unmodified result.
    sim = SIM.copy()
    sim[2] = np.nan
    _close(func(sim, OBS, replace_nan=9.0), func(SIM, OBS))
    obs = OBS.copy()
    obs[3] = np.nan
    _close(func(SIM, obs, replace_nan=2.5), func(SIM, OBS))


def _check_replace_inf(func):
    # SIM[0] is 5.0 and OBS[2] is 10.0.
    sim = SIM.copy()
    sim[0] = np.inf
    _close(func(sim, OBS, replace_inf=5.0), func(SIM, OBS))
    obs = OBS.copy()
    obs[2] = np.inf
    _close(func(SIM, obs, replace_inf=10.0), func(SIM, OBS))


def _check_remove_neg(func):
    # Negative simulated at index 3 and negative observed at index 1:
    # pairs 1 and 3 are removed from both arrays.
    sim = SIM.copy()
    sim[3] = -2.0
    obs = OBS.copy()
    obs[1] = -6.0
    keep = [0, 2, 4, 5]
    _close(func(sim, obs, remove_neg=True), func(SIM[keep], OBS[keep]))


def _check_remove_zero(func):
    # Zero simulated at index 3 and zero observed at index 5.
    sim = SIM.copy()
    sim[3] = 0.0
    obs = OBS.copy()
    obs[5] = 0.0
    keep = [0, 1, 2, 4]
    _close(func(sim, obs, remove_zero=True), func(SIM[keep], OBS[keep]))


# ---- mle ----

def test_mle__formula_on_mixed_data():
    _check_formula(he.mle, _ref_mle)

def test_mle__literal_value_on_doubling_data():
    _check_literal(he.mle, LN2)

def test_mle__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.mle)

def test_mle__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.mle)

def test_mle__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.mle)

def test_mle__replace_nan_substitutes_given_value():
    _check_replace_nan(he.mle)

def test_mle__replace_inf_substitutes_given_value():
    _check_replace_inf(he.mle)

def test_mle__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.mle)

def test_mle__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.mle)

def test_mle__antisymmetric_in_arguments():
    _close(he.mle(OBS, SIM), -he.mle(SIM, OBS))

def test_mle__adds_log_of_factor_when_simulated_scaled():
    _close(he.mle(3.0 * SIM, OBS), he.mle(SIM, OBS) + LN3)

def test_mle__zero_for_identical_arrays():
    _close(he.mle(SIM, SIM), 0.0)

# ---- male ----

def test_male__formula_on_mixed_data():
    _check_formula(he.male, _ref_male)

def test_male__literal_value_on_doubling_data():
    _check_literal(he.male, LN2)

def test_male__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.male)

def test_male__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.male)

def test_male__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.male)

def test_male__replace_nan_substitutes_given_value():
    _check_replace_nan(he.male)

def test_male__replace_inf_substitutes_given_value():
    _check_replace_inf(he.male)

def test_male__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.male)

def test_male__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.male)

def test_male__at_least_absolute_mle():
    assert he.male(SIM, OBS) >= abs(he.mle(SIM, OBS)) - ATOL

def test_male__symmetric_in_arguments():
    _close(he.male(OBS, SIM), he.male(SIM, OBS))

def test_male__zero_for_identical_arrays():
    _close(he.male(SIM, SIM), 0.0)

# ---- msle ----

def test_msle__formula_on_mixed_data():
    _check_formula(he.msle, _ref_msle)

def test_msle__literal_value_on_doubling_data():
    _check_literal(he.msle, LN2 ** 2)

def test_msle__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.msle)

def test_msle__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.msle)

def test_msle__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.msle)

def test_msle__replace_nan_substitutes_given_value():
    _check_replace_nan(he.msle)

def test_msle__replace_inf_substitutes_given_value():
    _check_replace_inf(he.msle)

def test_msle__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.msle)

def test_msle__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.msle)

def test_msle__at_least_squared_male():
    assert he.msle(SIM, OBS) >= he.male(SIM, OBS) ** 2 - ATOL

def test_msle__symmetric_in_arguments():
    _close(he.msle(OBS, SIM), he.msle(SIM, OBS))

def test_msle__zero_for_identical_arrays():
    _close(he.msle(SIM, SIM), 0.0)

# ---- acc ----

def test_acc__formula_on_mixed_data():
    _check_formula(he.acc, _ref_acc)

def test_acc__literal_value_on_doubling_data():
    _check_literal(he.acc, 1.0)

def test_acc__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.acc)

def test_acc__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.acc)

def test_acc__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.acc)

def test_acc__replace_nan_substitutes_given_value():
    _check_replace_nan(he.acc)

def test_acc__replace_inf_substitutes_given_value():
    _check_replace_inf(he.acc)

def test_acc__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.acc)

def test_acc__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.acc)

def test_acc__one_for_positive_linear_relation():
    _close(he.acc(2.5 * OBS + 1.0, OBS), 1.0)

def test_acc__minus_one_for_negative_linear_relation():
    _close(he.acc(-OBS + 10.0, OBS), -1.0)

def test_acc__invariant_to_positive_scaling_and_shift():
    _close(he.acc(3.0 * SIM + 7.0, OBS), he.acc(SIM, OBS))

def test_acc__flips_sign_when_simulated_negated():
    _close(he.acc(-SIM, OBS), -he.acc(SIM, OBS))

def test_acc__within_minus_one_and_one():
    v = he.acc(SIM, OBS)
    assert -1.0 - ATOL <= v <= 1.0 + ATOL

# ---- mapd ----

def test_mapd__formula_on_mixed_data():
    _check_formula(he.mapd, _ref_mapd)

def test_mapd__literal_value_on_doubling_data():
    _check_literal(he.mapd, 100.0)

def test_mapd__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.mapd)

def test_mapd__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.mapd)

def test_mapd__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.mapd)

def test_mapd__replace_nan_substitutes_given_value():
    _check_replace_nan(he.mapd)

def test_mapd__replace_inf_substitutes_given_value():
    _check_replace_inf(he.mapd)

def test_mapd__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.mapd)

def test_mapd__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.mapd)

def test_mapd__zero_for_identical_arrays():
    _close(he.mapd(SIM, SIM), 0.0)

def test_mapd__invariant_to_common_scaling():
    _close(he.mapd(4.0 * SIM, 4.0 * OBS), he.mapd(SIM, OBS))

def test_mapd__nonnegative():
    assert he.mapd(SIM, OBS) >= 0.0

# ---- mape ----

def test_mape__formula_on_mixed_data():
    _check_formula(he.mape, _ref_mape)

def test_mape__literal_value_on_doubling_data():
    _check_literal(he.mape, 100.0)

def test_mape__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.mape)

def test_mape__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.mape)

def test_mape__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.mape)

def test_mape__replace_nan_substitutes_given_value():
    _check_replace_nan(he.mape)

def test_mape__replace_inf_substitutes_given_value():
    _check_replace_inf(he.mape)

def test_mape__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.mape)

def test_mape__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.mape)

def test_mape__zero_for_identical_arrays():
    _close(he.mape(SIM, SIM), 0.0)

def test_mape__invariant_to_common_scaling():
    _close(he.mape(4.0 * SIM, 4.0 * OBS), he.mape(SIM, OBS))

def test_mape__nonnegative():
    assert he.mape(SIM, OBS) >= 0.0

# ---- h7_mhe ----

def test_h7_mhe__formula_on_mixed_data():
    _check_formula(he.h7_mhe, _ref_mhe(_h7))

def test_h7_mhe__literal_value_on_doubling_data():
    _check_literal(he.h7_mhe, 1.0)

def test_h7_mhe__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.h7_mhe)

def test_h7_mhe__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.h7_mhe)

def test_h7_mhe__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.h7_mhe)

def test_h7_mhe__replace_nan_substitutes_given_value():
    _check_replace_nan(he.h7_mhe)

def test_h7_mhe__replace_inf_substitutes_given_value():
    _check_replace_inf(he.h7_mhe)

def test_h7_mhe__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.h7_mhe)

def test_h7_mhe__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.h7_mhe)

def test_h7_mhe__zero_for_identical_arrays():
    _close(he.h7_mhe(SIM, SIM), 0.0)

def test_h7_mhe__invariant_to_common_scaling():
    _close(he.h7_mhe(4.0 * SIM, 4.0 * OBS), he.h7_mhe(SIM, OBS))

def test_h7_mhe__antisymmetric_in_arguments():
    _close(he.h7_mhe(OBS, SIM), -he.h7_mhe(SIM, OBS))

# ---- h7_mahe ----

def test_h7_mahe__formula_on_mixed_data():
    _check_formula(he.h7_mahe, _ref_mahe(_h7))

def test_h7_mahe__literal_value_on_doubling_data():
    _check_literal(he.h7_mahe, 1.0)

def test_h7_mahe__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.h7_mahe)

def test_h7_mahe__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.h7_mahe)

def test_h7_mahe__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.h7_mahe)

def test_h7_mahe__replace_nan_substitutes_given_value():
    _check_replace_nan(he.h7_mahe)

def test_h7_mahe__replace_inf_substitutes_given_value():
    _check_replace_inf(he.h7_mahe)

def test_h7_mahe__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.h7_mahe)

def test_h7_mahe__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.h7_mahe)

def test_h7_mahe__zero_for_identical_arrays():
    _close(he.h7_mahe(SIM, SIM), 0.0)

def test_h7_mahe__invariant_to_common_scaling():
    _close(he.h7_mahe(4.0 * SIM, 4.0 * OBS), he.h7_mahe(SIM, OBS))

def test_h7_mahe__symmetric_in_arguments():
    _close(he.h7_mahe(OBS, SIM), he.h7_mahe(SIM, OBS))

# ---- h7_rmshe ----

def test_h7_rmshe__formula_on_mixed_data():
    _check_formula(he.h7_rmshe, _ref_rmshe(_h7))

def test_h7_rmshe__literal_value_on_doubling_data():
    _check_literal(he.h7_rmshe, 1.0)

def test_h7_rmshe__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.h7_rmshe)

def test_h7_rmshe__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.h7_rmshe)

def test_h7_rmshe__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.h7_rmshe)

def test_h7_rmshe__replace_nan_substitutes_given_value():
    _check_replace_nan(he.h7_rmshe)

def test_h7_rmshe__replace_inf_substitutes_given_value():
    _check_replace_inf(he.h7_rmshe)

def test_h7_rmshe__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.h7_rmshe)

def test_h7_rmshe__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.h7_rmshe)

def test_h7_rmshe__zero_for_identical_arrays():
    _close(he.h7_rmshe(SIM, SIM), 0.0)

def test_h7_rmshe__symmetric_in_arguments():
    _close(he.h7_rmshe(OBS, SIM), he.h7_rmshe(SIM, OBS))

def test_h7_rmshe__at_least_absolute_mean_error():
    assert he.h7_rmshe(SIM, OBS) >= abs(he.h7_mhe(SIM, OBS)) - ATOL

def test_h7_rmshe__at_least_mean_absolute_error():
    assert he.h7_rmshe(SIM, OBS) >= he.h7_mahe(SIM, OBS) - ATOL

# ---- h8_mhe ----

def test_h8_mhe__formula_on_mixed_data():
    _check_formula(he.h8_mhe, _ref_mhe(_h8))

def test_h8_mhe__literal_value_on_doubling_data():
    _check_literal(he.h8_mhe, 0.5)

def test_h8_mhe__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.h8_mhe)

def test_h8_mhe__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.h8_mhe)

def test_h8_mhe__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.h8_mhe)

def test_h8_mhe__replace_nan_substitutes_given_value():
    _check_replace_nan(he.h8_mhe)

def test_h8_mhe__replace_inf_substitutes_given_value():
    _check_replace_inf(he.h8_mhe)

def test_h8_mhe__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.h8_mhe)

def test_h8_mhe__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.h8_mhe)

def test_h8_mhe__zero_for_identical_arrays():
    _close(he.h8_mhe(SIM, SIM), 0.0)

def test_h8_mhe__invariant_to_common_scaling():
    _close(he.h8_mhe(4.0 * SIM, 4.0 * OBS), he.h8_mhe(SIM, OBS))

def test_h8_mhe__antisymmetric_in_arguments():
    _close(he.h8_mhe(OBS, SIM), -he.h8_mhe(SIM, OBS))

# ---- h8_mahe ----

def test_h8_mahe__formula_on_mixed_data():
    _check_formula(he.h8_mahe, _ref_mahe(_h8))

def test_h8_mahe__literal_value_on_doubling_data():
    _check_literal(he.h8_mahe, 0.5)

def test_h8_mahe__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.h8_mahe)

def test_h8_mahe__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.h8_mahe)

def test_h8_mahe__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.h8_mahe)

def test_h8_mahe__replace_nan_substitutes_given_value():
    _check_replace_nan(he.h8_mahe)

def test_h8_mahe__replace_inf_substitutes_given_value():
    _check_replace_inf(he.h8_mahe)

def test_h8_mahe__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.h8_mahe)

def test_h8_mahe__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.h8_mahe)

def test_h8_mahe__zero_for_identical_arrays():
    _close(he.h8_mahe(SIM, SIM), 0.0)

def test_h8_mahe__invariant_to_common_scaling():
    _close(he.h8_mahe(4.0 * SIM, 4.0 * OBS), he.h8_mahe(SIM, OBS))

def test_h8_mahe__symmetric_in_arguments():
    _close(he.h8_mahe(OBS, SIM), he.h8_mahe(SIM, OBS))

# ---- h8_rmshe ----

def test_h8_rmshe__formula_on_mixed_data():
    _check_formula(he.h8_rmshe, _ref_rmshe(_h8))

def test_h8_rmshe__literal_value_on_doubling_data():
    _check_literal(he.h8_rmshe, 0.5)

def test_h8_rmshe__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.h8_rmshe)

def test_h8_rmshe__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.h8_rmshe)

def test_h8_rmshe__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.h8_rmshe)

def test_h8_rmshe__replace_nan_substitutes_given_value():
    _check_replace_nan(he.h8_rmshe)

def test_h8_rmshe__replace_inf_substitutes_given_value():
    _check_replace_inf(he.h8_rmshe)

def test_h8_rmshe__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.h8_rmshe)

def test_h8_rmshe__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.h8_rmshe)

def test_h8_rmshe__zero_for_identical_arrays():
    _close(he.h8_rmshe(SIM, SIM), 0.0)

def test_h8_rmshe__symmetric_in_arguments():
    _close(he.h8_rmshe(OBS, SIM), he.h8_rmshe(SIM, OBS))

def test_h8_rmshe__at_least_absolute_mean_error():
    assert he.h8_rmshe(SIM, OBS) >= abs(he.h8_mhe(SIM, OBS)) - ATOL

def test_h8_rmshe__at_least_mean_absolute_error():
    assert he.h8_rmshe(SIM, OBS) >= he.h8_mahe(SIM, OBS) - ATOL

# ---- h10_mhe ----

def test_h10_mhe__formula_on_mixed_data():
    _check_formula(he.h10_mhe, _ref_mhe(_h10))

def test_h10_mhe__literal_value_on_doubling_data():
    _check_literal(he.h10_mhe, LN2)

def test_h10_mhe__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.h10_mhe)

def test_h10_mhe__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.h10_mhe)

def test_h10_mhe__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.h10_mhe)

def test_h10_mhe__replace_nan_substitutes_given_value():
    _check_replace_nan(he.h10_mhe)

def test_h10_mhe__replace_inf_substitutes_given_value():
    _check_replace_inf(he.h10_mhe)

def test_h10_mhe__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.h10_mhe)

def test_h10_mhe__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.h10_mhe)

def test_h10_mhe__zero_for_identical_arrays():
    _close(he.h10_mhe(SIM, SIM), 0.0)

def test_h10_mhe__antisymmetric_in_arguments():
    _close(he.h10_mhe(OBS, SIM), -he.h10_mhe(SIM, OBS))

def test_h10_mhe__adds_log_of_factor_when_simulated_scaled():
    _close(he.h10_mhe(3.0 * SIM, OBS), he.h10_mhe(SIM, OBS) + LN3)

def test_h10_mhe__equals_mle_by_definition():
    _close(he.h10_mhe(SIM, OBS), he.mle(SIM, OBS))

# ---- h10_mahe ----

def test_h10_mahe__formula_on_mixed_data():
    _check_formula(he.h10_mahe, _ref_mahe(_h10))

def test_h10_mahe__literal_value_on_doubling_data():
    _check_literal(he.h10_mahe, LN2)

def test_h10_mahe__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.h10_mahe)

def test_h10_mahe__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.h10_mahe)

def test_h10_mahe__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.h10_mahe)

def test_h10_mahe__replace_nan_substitutes_given_value():
    _check_replace_nan(he.h10_mahe)

def test_h10_mahe__replace_inf_substitutes_given_value():
    _check_replace_inf(he.h10_mahe)

def test_h10_mahe__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.h10_mahe)

def test_h10_mahe__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.h10_mahe)

def test_h10_mahe__zero_for_identical_arrays():
    _close(he.h10_mahe(SIM, SIM), 0.0)

def test_h10_mahe__symmetric_in_arguments():
    _close(he.h10_mahe(OBS, SIM), he.h10_mahe(SIM, OBS))

def test_h10_mahe__equals_male_by_definition():
    _close(he.h10_mahe(SIM, OBS), he.male(SIM, OBS))

# ---- h10_rmshe ----

def test_h10_rmshe__formula_on_mixed_data():
    _check_formula(he.h10_rmshe, _ref_rmshe(_h10))

def test_h10_rmshe__literal_value_on_doubling_data():
    _check_literal(he.h10_rmshe, LN2)

def test_h10_rmshe__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.h10_rmshe)

def test_h10_rmshe__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.h10_rmshe)

def test_h10_rmshe__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.h10_rmshe)

def test_h10_rmshe__replace_nan_substitutes_given_value():
    _check_replace_nan(he.h10_rmshe)

def test_h10_rmshe__replace_inf_substitutes_given_value():
    _check_replace_inf(he.h10_rmshe)

def test_h10_rmshe__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.h10_rmshe)

def test_h10_rmshe__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.h10_rmshe)

def test_h10_rmshe__zero_for_identical_arrays():
    _close(he.h10_rmshe(SIM, SIM), 0.0)

def test_h10_rmshe__symmetric_in_arguments():
    _close(he.h10_rmshe(OBS, SIM), he.h10_rmshe(SIM, OBS))

def test_h10_rmshe__squared_equals_msle_by_definition():
    _close(he.h10_rmshe(SIM, OBS) ** 2, he.msle(SIM, OBS))

# ---- mean_var ----

def test_mean_var__formula_on_mixed_data():
    # The spec does not fix the variance convention, so accept ddof=0 or ddof=1.
    res = he.mean_var(SIM, OBS)
    cands = [np.var(np.log(OBS), ddof=d) - np.var(np.log(SIM), ddof=d) for d in (0, 1)]
    assert any(np.isclose(res, c, rtol=RTOL, atol=ATOL) for c in cands)

def test_mean_var__literal_value_on_doubling_data():
    _check_literal(he.mean_var, 0.0)

def test_mean_var__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.mean_var)

def test_mean_var__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.mean_var)

def test_mean_var__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.mean_var)

def test_mean_var__replace_nan_substitutes_given_value():
    _check_replace_nan(he.mean_var)

def test_mean_var__replace_inf_substitutes_given_value():
    _check_replace_inf(he.mean_var)

def test_mean_var__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.mean_var)

def test_mean_var__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.mean_var)

def test_mean_var__zero_for_identical_arrays():
    _close(he.mean_var(SIM, SIM), 0.0)

def test_mean_var__antisymmetric_in_arguments():
    _close(he.mean_var(SIM, OBS), -he.mean_var(OBS, SIM))

def test_mean_var__zero_when_simulated_is_scaled_observed():
    _close(he.mean_var(3.0 * OBS, OBS), 0.0)

def test_mean_var__squared_simulated_gives_minus_three_times_log_variance():
    res = he.mean_var(OBS ** 2, OBS)
    v0 = np.var(np.log(OBS))
    v1 = np.var(np.log(OBS), ddof=1)
    assert any(np.isclose(res, -3.0 * v, rtol=RTOL, atol=ATOL) for v in (v0, v1))

# ---- rmse ----

def test_rmse__formula_on_mixed_data():
    _check_formula(he.rmse, _ref_rmse)

def test_rmse__literal_value_on_doubling_data():
    _check_literal(he.rmse, np.sqrt(7.0))

def test_rmse__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.rmse)

def test_rmse__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.rmse)

def test_rmse__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.rmse)

def test_rmse__replace_nan_substitutes_given_value():
    _check_replace_nan(he.rmse)

def test_rmse__replace_inf_substitutes_given_value():
    _check_replace_inf(he.rmse)

def test_rmse__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.rmse)

def test_rmse__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.rmse)

def test_rmse__zero_for_identical_arrays():
    _close(he.rmse(SIM, SIM), 0.0)

def test_rmse__scales_linearly_with_common_scaling():
    _close(he.rmse(4.0 * SIM, 4.0 * OBS), 4.0 * he.rmse(SIM, OBS))

def test_rmse__nonnegative():
    assert he.rmse(SIM, OBS) >= 0.0

# ---- nse ----

def test_nse__formula_on_mixed_data():
    _check_formula(he.nse, _ref_nse)

def test_nse__literal_value_on_doubling_data():
    _check_literal(he.nse, -3.5)

def test_nse__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.nse)

def test_nse__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.nse)

def test_nse__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.nse)

def test_nse__replace_nan_substitutes_given_value():
    _check_replace_nan(he.nse)

def test_nse__replace_inf_substitutes_given_value():
    _check_replace_inf(he.nse)

def test_nse__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.nse)

def test_nse__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.nse)

def test_nse__one_for_identical_arrays():
    _close(he.nse(SIM, SIM), 1.0)

def test_nse__zero_when_simulated_is_constant_observed_mean():
    _close(he.nse(np.full(OBS.size, OBS.mean()), OBS), 0.0)

def test_nse__invariant_to_common_scaling():
    _close(he.nse(4.0 * SIM, 4.0 * OBS), he.nse(SIM, OBS))

def test_nse__at_most_one():
    assert he.nse(SIM, OBS) <= 1.0 + ATOL

# ---- pearson_r ----

def test_pearson_r__formula_on_mixed_data():
    _check_formula(he.pearson_r, _ref_pearson)

def test_pearson_r__literal_value_on_doubling_data():
    _check_literal(he.pearson_r, 1.0)

def test_pearson_r__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.pearson_r)

def test_pearson_r__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.pearson_r)

def test_pearson_r__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.pearson_r)

def test_pearson_r__replace_nan_substitutes_given_value():
    _check_replace_nan(he.pearson_r)

def test_pearson_r__replace_inf_substitutes_given_value():
    _check_replace_inf(he.pearson_r)

def test_pearson_r__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.pearson_r)

def test_pearson_r__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.pearson_r)

def test_pearson_r__one_for_positive_linear_relation():
    _close(he.pearson_r(2.5 * OBS + 1.0, OBS), 1.0)

def test_pearson_r__minus_one_for_negative_linear_relation():
    _close(he.pearson_r(-2.0 * OBS + 3.0, OBS), -1.0)

def test_pearson_r__symmetric_in_arguments():
    _close(he.pearson_r(OBS, SIM), he.pearson_r(SIM, OBS))

def test_pearson_r__invariant_to_affine_transform_of_simulated():
    _close(he.pearson_r(3.0 * SIM + 7.0, OBS), he.pearson_r(SIM, OBS))

def test_pearson_r__within_minus_one_and_one():
    v = he.pearson_r(SIM, OBS)
    assert -1.0 - ATOL <= v <= 1.0 + ATOL

# ---- h1_mhe ----

def test_h1_mhe__formula_on_mixed_data():
    _check_formula(he.h1_mhe, _ref_mhe(_h1))

def test_h1_mhe__literal_value_on_doubling_data():
    _check_literal(he.h1_mhe, 1.0)

def test_h1_mhe__returns_numpy_scalar():
    _check_returns_numpy_scalar(he.h1_mhe)

def test_h1_mhe__list_and_integer_inputs_match_float_arrays():
    _check_list_and_int_inputs(he.h1_mhe)

def test_h1_mhe__nan_pairs_dropped_by_default():
    _check_nan_pairs_dropped(he.h1_mhe)

def test_h1_mhe__replace_nan_substitutes_given_value():
    _check_replace_nan(he.h1_mhe)

def test_h1_mhe__replace_inf_substitutes_given_value():
    _check_replace_inf(he.h1_mhe)

def test_h1_mhe__remove_neg_drops_pair_from_both_arrays():
    _check_remove_neg(he.h1_mhe)

def test_h1_mhe__remove_zero_drops_pair_from_both_arrays():
    _check_remove_zero(he.h1_mhe)

def test_h1_mhe__zero_for_identical_arrays():
    _close(he.h1_mhe(SIM, SIM), 0.0)

def test_h1_mhe__equals_mean_ratio_minus_one():
    _close(he.h1_mhe(SIM, OBS), np.mean(SIM / OBS) - 1.0)

def test_h1_mhe__invariant_to_common_scaling():
    _close(he.h1_mhe(4.0 * SIM, 4.0 * OBS), he.h1_mhe(SIM, OBS))
