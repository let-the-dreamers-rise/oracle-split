"""Unit tests for a selection of the metrics in HydroErr/HydroErr.py.

Where the expected values come from
-----------------------------------
Every expected value is worked out from the formula in the function's docstring, from a paper that
docstring cites, or from a mathematical identity. Each test names its source in a comment. No
expected value was copied from the implementation or from its output.

Some docstrings contain an "Examples" output that contradicts the formula in the same docstring.
In those cases the formula decides (the range text and the cited paper agree with it) and the
comment says so. Tests that fail for this reason are meant to fail.

"Törnqvist et al. (1985)" is the paper cited by the H-error and log-error docstrings. It treats an
indicator of relative change as a function of the ratio S/O only, so it does not depend on the unit
of measurement, is 0 when S = O, and has the sign of S - O. It singles out ln(S/O) as the symmetric
and additive indicator.
"""

import math

import numpy as np
import pytest

import HydroErr.HydroErr as he

E = math.e
LN2 = math.log(2)
NAN = float("nan")
INF = float("inf")

# Inputs used in the docstring examples. The log-error docstrings end OBS with 6.8, not 7.
SIM = [5, 7, 9, 2, 4.5, 6.7]
OBS = [4.7, 6, 10, 2.5, 4, 7]
OBS_LOG = [4.7, 6, 10, 2.5, 4, 6.8]

# Clean pairs, and the same pairs with extra pairs that the documentation says are removed.
CLEAN_S = [3.0, 1.0, 4.0, 5.0]
CLEAN_O = [2.0, 2.0, 3.0, 7.0]
NONFINITE_S = [3.0, NAN, 1.0, 9.0, 4.0, INF, 5.0, 8.0, -INF]
NONFINITE_O = [2.0, 6.0, 2.0, NAN, 3.0, 6.0, 7.0, INF, 1.0]
NEG_S = [3.0, -1.0, 1.0, 4.0, 6.0, 5.0]
NEG_O = [2.0, 6.0, 2.0, 3.0, -2.0, 7.0]
ZERO_S = [3.0, 0.0, 1.0, 4.0, 6.0, 5.0]
ZERO_O = [2.0, 6.0, 2.0, 3.0, 0.0, 7.0]


def arr(*values):
    return np.array(values, dtype=float)


def close(expected):
    return pytest.approx(expected, rel=1e-10, abs=1e-12)


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def rms(values):
    return math.sqrt(mean(v * v for v in values))


def log_ratios(sim, obs):
    """ln(S_i / O_i), the documented error term of mle, male, msle and H10."""
    return [math.log(s / o) for s, o in zip(sim, obs)]


def h7_terms(sim, obs):
    """(S_i - O_i) / min(O_i, S_i), the documented H7."""
    return [(s - o) / min(o, s) for s, o in zip(sim, obs)]


def h8_terms(sim, obs):
    """(S_i - O_i) / max(O_i, S_i), the documented H8."""
    return [(s - o) / max(o, s) for s, o in zip(sim, obs)]


def assert_drops_nonfinite_pairs(metric):
    """Docstring of replace_nan / replace_inf: with None, the i-th value of both arrays is removed."""
    result = metric(np.array(NONFINITE_S), np.array(NONFINITE_O))
    assert math.isfinite(result)
    assert result == close(metric(np.array(CLEAN_S), np.array(CLEAN_O)))


def assert_remove_flags_drop_pairs(metric):
    """Docstring of remove_neg / remove_zero: the i-th value of both arrays is removed."""
    clean = metric(np.array(CLEAN_S), np.array(CLEAN_O))
    assert math.isfinite(clean)
    assert metric(np.array(NEG_S), np.array(NEG_O), remove_neg=True) == close(clean)
    assert metric(np.array(ZERO_S), np.array(ZERO_O), remove_zero=True) == close(clean)


# --------------------------------------------------------------------------------------- acc


def test_acc__perfect_correlation_is_one():
    # Docstring range: "1 indicates perfect correlation of the variation pattern".
    # The docstring example (0.8009) contradicts this: it equals r * (n - 1) / n.
    assert he.acc(arr(1, 2, 3, 4), arr(1, 2, 3, 4)) == close(1.0)


def test_acc__perfect_negative_correlation_is_minus_one():
    # Docstring range: "-1 indicates perfect negative correlation".
    assert he.acc(arr(4, 3, 2, 1), arr(1, 2, 3, 4)) == close(-1.0)


def test_acc__hand_worked_value():
    # Docstring formula. Deviations S: -1.5 -.5 .5 1.5, O: -1.5 .5 -.5 1.5. Products sum to 4.
    # sigma^2 = 5/4 for both, so ACC = (4 / 4) / (5 / 4) = 0.8. The factor 1/n and the documented
    # range -1..1 only fit together with the population standard deviation.
    assert he.acc(arr(1, 2, 3, 4), arr(1, 3, 2, 4)) == close(0.8)


def test_acc__example_inputs_give_the_correlation_coefficient():
    # Identity: covariance over the product of standard deviations is the correlation coefficient
    # (Murphy and Epstein 1989, cited in the docstring, treat the ACC as a correlation coefficient).
    ms, mo = mean(SIM), mean(OBS)
    cov = sum((s - ms) * (o - mo) for s, o in zip(SIM, OBS))
    expected = cov / math.sqrt(sum((s - ms) ** 2 for s in SIM) * sum((o - mo) ** 2 for o in OBS))
    assert he.acc(np.array(SIM), np.array(OBS)) == close(expected)


def test_acc__uncorrelated_is_zero():
    # Docstring formula: the products of deviations 1*1, 1*-1, -1*1, -1*-1 sum to 0.
    assert he.acc(arr(1, 1, -1, -1), arr(1, -1, 1, -1)) == close(0.0)


def test_acc__invariant_under_positive_linear_rescaling():
    # Identity: shifting leaves deviations unchanged and a positive scale cancels in (S - mean) / sigma.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.acc(3 * sim + 10, 0.5 * obs - 2) == close(he.acc(sim, obs))


def test_acc__symmetric_in_its_arguments():
    # Docstring formula: swapping S and O leaves the expression unchanged.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.acc(sim, obs) == close(he.acc(obs, sim))


def test_acc__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.acc)


def test_acc__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.acc)


def test_acc__name_and_abbr_properties():
    # Package docstring (HydroErr/__init__.py) shows exactly these two values.
    assert he.acc.name == "Anomaly Correlation Coefficient"
    assert he.acc.abbr == "ACC"


# ------------------------------------------------------------------------------------ h1_mhe


def test_h1_mhe__hand_worked_value():
    # Docstring formula: H = 1/2, -1/2, 2/2, so the mean is 1/3.
    assert he.h1_mhe(arr(3, 1, 4), arr(2, 2, 2)) == close(1 / 3)


def test_h1_mhe__example_inputs():
    # Docstring formula applied to the docstring example inputs.
    expected = mean((s - o) / o for s, o in zip(SIM, OBS))
    assert he.h1_mhe(np.array(SIM), np.array(OBS)) == close(expected)


def test_h1_mhe__perfect_simulation_is_zero():
    # Docstring formula: every S - O is 0.
    assert he.h1_mhe(np.array(OBS), np.array(OBS)) == close(0.0)


def test_h1_mhe__constant_ratio_gives_ratio_minus_one():
    # Identity: S = cO gives (cO - O) / O = c - 1.
    obs = np.array(OBS)
    assert he.h1_mhe(1.25 * obs, obs) == close(0.25)
    assert he.h1_mhe(0.4 * obs, obs) == close(-0.6)


def test_h1_mhe__observed_is_the_denominator():
    # Docstring formula, and Törnqvist et al. (1985): H1 is not symmetric. Doubling is +1 and
    # halving is -1/2.
    assert he.h1_mhe(arr(4), arr(2)) == close(1.0)
    assert he.h1_mhe(arr(2), arr(4)) == close(-0.5)


def test_h1_mhe__independent_of_unit():
    # Törnqvist et al. (1985): a relative change depends only on S/O.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h1_mhe(1000 * sim, 1000 * obs) == close(he.h1_mhe(sim, obs))


def test_h1_mhe__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.h1_mhe)


def test_h1_mhe__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.h1_mhe)


# ----------------------------------------------------------------------------------- h10_mhe


def test_h10_mhe__hand_worked_value():
    # Docstring formula: ln(e), ln(e^2), ln(1) = 1, 2, 0, so the mean is 1.
    assert he.h10_mhe(arr(E, E**2, 1), arr(1, 1, 1)) == close(1.0)


def test_h10_mhe__example_inputs():
    # Docstring formula applied to the docstring example inputs: about -0.006416. The docstring's
    # example output (-0.001258) does not follow from the formula.
    assert he.h10_mhe(np.array(SIM), np.array(OBS)) == close(mean(log_ratios(SIM, OBS)))


def test_h10_mhe__perfect_simulation_is_zero():
    # Docstring formula: ln(1) = 0.
    assert he.h10_mhe(np.array(OBS), np.array(OBS)) == close(0.0)


def test_h10_mhe__doubling_everything_gives_ln2():
    # Identity: S = 2O gives ln(2) for every pair, whatever the size of O.
    obs = arr(0.01, 1, 5, 1000)
    assert he.h10_mhe(2 * obs, obs) == close(LN2)


def test_h10_mhe__reciprocal_ratios_cancel():
    # Identity: ln(2) + ln(1/2) = 0.
    assert he.h10_mhe(arr(2, 5), arr(1, 10)) == close(0.0)


def test_h10_mhe__independent_of_unit():
    # Törnqvist et al. (1985): ln(kS / kO) = ln(S / O).
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h10_mhe(100 * sim, 100 * obs) == close(he.h10_mhe(sim, obs))


def test_h10_mhe__symmetric_and_additive():
    # Törnqvist et al. (1985): ln(a/b) = -ln(b/a), and ln(c/a) = ln(c/b) + ln(b/a).
    a, b, c = arr(1, 2, 5), arr(3, 1, 4), arr(2, 6, 9)
    assert he.h10_mhe(a, b) == close(-he.h10_mhe(b, a))
    assert he.h10_mhe(c, a) == close(he.h10_mhe(c, b) + he.h10_mhe(b, a))


def test_h10_mhe__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.h10_mhe)


def test_h10_mhe__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.h10_mhe)


# ---------------------------------------------------------------------------------- h10_mahe


def test_h10_mahe__hand_worked_value():
    # Docstring formula: |ln(e)|, |ln(1/e^2)|, |ln(1)| = 1, 2, 0, so the mean is 1.
    assert he.h10_mahe(arr(E, 1, 1), arr(1, E**2, 1)) == close(1.0)


def test_h10_mahe__example_inputs():
    # Docstring formula applied to the docstring example inputs: about 0.117686. The docstring's
    # example output (0.094636) does not follow from the formula.
    expected = mean(abs(h) for h in log_ratios(SIM, OBS))
    assert he.h10_mahe(np.array(SIM), np.array(OBS)) == close(expected)


def test_h10_mahe__perfect_simulation_is_zero():
    # Docstring formula: ln(1) = 0.
    assert he.h10_mahe(np.array(OBS), np.array(OBS)) == close(0.0)


def test_h10_mahe__reciprocal_ratios_do_not_cancel():
    # Identity: |ln(2)| = |ln(1/2)| = ln(2).
    assert he.h10_mahe(arr(2, 5), arr(1, 10)) == close(LN2)


def test_h10_mahe__independent_of_unit():
    # Törnqvist et al. (1985): ln(kS / kO) = ln(S / O).
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h10_mahe(100 * sim, 100 * obs) == close(he.h10_mahe(sim, obs))


def test_h10_mahe__symmetric_in_its_arguments():
    # Identity: |ln(a/b)| = |ln(b/a)|.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h10_mahe(sim, obs) == close(he.h10_mahe(obs, sim))


def test_h10_mahe__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.h10_mahe)


def test_h10_mahe__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.h10_mahe)


# --------------------------------------------------------------------------------- h10_rmshe


def test_h10_rmshe__hand_worked_value():
    # Docstring formula: H = 1, -2, 2, so sqrt((1 + 4 + 4) / 3) = sqrt(3).
    assert he.h10_rmshe(arr(E, 1, E**2), arr(1, E**2, 1)) == close(math.sqrt(3))


def test_h10_rmshe__example_inputs():
    # Docstring formula applied to the docstring example inputs: about 0.131831. The docstring's
    # example output (0.103161) does not follow from the formula.
    assert he.h10_rmshe(np.array(SIM), np.array(OBS)) == close(rms(log_ratios(SIM, OBS)))


def test_h10_rmshe__perfect_simulation_is_zero():
    # Docstring formula: ln(1) = 0.
    assert he.h10_rmshe(np.array(OBS), np.array(OBS)) == close(0.0)


def test_h10_rmshe__constant_ratio_gives_absolute_log_ratio():
    # Identity: the root mean square of a constant h is |h|.
    obs = arr(0.5, 2, 30)
    assert he.h10_rmshe(obs / 2, obs) == close(LN2)


def test_h10_rmshe__independent_of_unit():
    # Törnqvist et al. (1985): ln(kS / kO) = ln(S / O).
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h10_rmshe(100 * sim, 100 * obs) == close(he.h10_rmshe(sim, obs))


def test_h10_rmshe__not_below_mean_absolute_error():
    # Identity: the quadratic mean is at least the mean of the absolute values.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h10_rmshe(sim, obs) >= he.h10_mahe(sim, obs) > 0


def test_h10_rmshe__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.h10_rmshe)


def test_h10_rmshe__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.h10_rmshe)


# ------------------------------------------------------------------------------------ h7_mhe


def test_h7_mhe__hand_worked_value():
    # Docstring formula: H = 1/2, 2/2, -1/1 (minimum taken pair by pair), so the mean is 1/6.
    assert he.h7_mhe(arr(3, 4, 1), arr(2, 2, 2)) == close(1 / 6)


def test_h7_mhe__example_inputs():
    # Docstring formula applied to the docstring example inputs: about -0.008398. The docstring's
    # example output (0.002633) does not follow from the formula.
    assert he.h7_mhe(np.array(SIM), np.array(OBS)) == close(mean(h7_terms(SIM, OBS)))


def test_h7_mhe__perfect_simulation_is_zero():
    # Docstring formula: every S - O is 0.
    assert he.h7_mhe(np.array(OBS), np.array(OBS)) == close(0.0)


def test_h7_mhe__overestimate_divides_by_observed():
    # Docstring formula: S > O makes min(O, S) = O, so S = 1.5 O gives 0.5.
    obs = np.array(OBS)
    assert he.h7_mhe(1.5 * obs, obs) == close(0.5)


def test_h7_mhe__underestimate_divides_by_simulated():
    # Docstring formula: S < O makes min(O, S) = S, so S = O / 2 gives -1.
    obs = np.array(OBS)
    assert he.h7_mhe(0.5 * obs, obs) == close(-1.0)


def test_h7_mhe__swapping_arguments_flips_the_sign():
    # Identity: min(O, S) is symmetric and S - O changes sign.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h7_mhe(sim, obs) == close(-he.h7_mhe(obs, sim))


def test_h7_mhe__independent_of_unit():
    # Törnqvist et al. (1985): a relative change depends only on S/O.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h7_mhe(1000 * sim, 1000 * obs) == close(he.h7_mhe(sim, obs))


def test_h7_mhe__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.h7_mhe)


def test_h7_mhe__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.h7_mhe)


# ----------------------------------------------------------------------------------- h7_mahe


def test_h7_mahe__hand_worked_value():
    # Docstring formula: |H| = 1/2, 1, 1, so the mean is 5/6.
    assert he.h7_mahe(arr(3, 4, 1), arr(2, 2, 2)) == close(5 / 6)


def test_h7_mahe__example_inputs():
    # Docstring formula applied to the docstring example inputs: about 0.126897. The docstring's
    # example output (0.145490) does not follow from the formula.
    expected = mean(abs(h) for h in h7_terms(SIM, OBS))
    assert he.h7_mahe(np.array(SIM), np.array(OBS)) == close(expected)


def test_h7_mahe__perfect_simulation_is_zero():
    # Docstring formula: every S - O is 0.
    assert he.h7_mahe(np.array(OBS), np.array(OBS)) == close(0.0)


def test_h7_mahe__doubling_and_halving_count_the_same():
    # Docstring formula: (4 - 2) / 2 = 1 and |2 - 4| / 2 = 1.
    assert he.h7_mahe(arr(4, 2), arr(2, 4)) == close(1.0)


def test_h7_mahe__symmetric_in_its_arguments():
    # Identity: |S - O| and min(O, S) are both symmetric.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h7_mahe(sim, obs) == close(he.h7_mahe(obs, sim))


def test_h7_mahe__one_pair_does_not_change_another_pairs_term():
    # Docstring formula: H_i uses only O_i and S_i. Adding a pair with H = 0 to the pair (3, 2),
    # H = 1/2, halves the mean. Adding (1, 10), |H| = 9, gives (1/2 + 9) / 2.
    assert he.h7_mahe(arr(3, 5), arr(2, 5)) == close(0.25)
    assert he.h7_mahe(arr(3, 1), arr(2, 10)) == close(4.75)


def test_h7_mahe__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.h7_mahe)


def test_h7_mahe__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.h7_mahe)


# ---------------------------------------------------------------------------------- h7_rmshe


def test_h7_rmshe__hand_worked_value():
    # Docstring formula: H^2 = 1/4, 1, 1, so sqrt(9/4 / 3) = sqrt(3) / 2.
    assert he.h7_rmshe(arr(3, 4, 1), arr(2, 2, 2)) == close(math.sqrt(3) / 2)


def test_h7_rmshe__example_inputs():
    # Docstring formula applied to the docstring example inputs: about 0.143949. The docstring's
    # example output (0.160820) does not follow from the formula.
    assert he.h7_rmshe(np.array(SIM), np.array(OBS)) == close(rms(h7_terms(SIM, OBS)))


def test_h7_rmshe__perfect_simulation_is_zero():
    # Docstring formula: every S - O is 0.
    assert he.h7_rmshe(np.array(OBS), np.array(OBS)) == close(0.0)


def test_h7_rmshe__constant_overestimate():
    # Identity: S = 1.5 O gives H = 0.5 for every pair, and the root mean square of a constant is it.
    obs = np.array(OBS)
    assert he.h7_rmshe(1.5 * obs, obs) == close(0.5)


def test_h7_rmshe__symmetric_in_its_arguments():
    # Identity: (S - O)^2 and min(O, S) are both symmetric.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h7_rmshe(sim, obs) == close(he.h7_rmshe(obs, sim))


def test_h7_rmshe__not_below_mean_absolute_error():
    # Identity: the quadratic mean is at least the mean of the absolute values.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h7_rmshe(sim, obs) >= he.h7_mahe(sim, obs) > 0


def test_h7_rmshe__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.h7_rmshe)


def test_h7_rmshe__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.h7_rmshe)


# ------------------------------------------------------------------------------------ h8_mhe


def test_h8_mhe__hand_worked_value():
    # Docstring formula: H = 1/3, 2/4, -1/2 (maximum taken pair by pair), so the mean is 1/9.
    assert he.h8_mhe(arr(3, 4, 1), arr(2, 2, 2)) == close(1 / 9)


def test_h8_mhe__example_inputs():
    # Docstring formula applied to the docstring example inputs: about -0.004815. The docstring's
    # example output (0.001806) does not follow from the formula.
    assert he.h8_mhe(np.array(SIM), np.array(OBS)) == close(mean(h8_terms(SIM, OBS)))


def test_h8_mhe__perfect_simulation_is_zero():
    # Docstring formula: every S - O is 0.
    assert he.h8_mhe(np.array(OBS), np.array(OBS)) == close(0.0)


def test_h8_mhe__overestimate_divides_by_simulated():
    # Docstring formula: S > O makes max(O, S) = S, so S = 2 O gives 1/2.
    obs = np.array(OBS)
    assert he.h8_mhe(2 * obs, obs) == close(0.5)


def test_h8_mhe__underestimate_divides_by_observed():
    # Docstring formula: S < O makes max(O, S) = O, so S = O / 4 gives -3/4.
    obs = np.array(OBS)
    assert he.h8_mhe(0.25 * obs, obs) == close(-0.75)


def test_h8_mhe__swapping_arguments_flips_the_sign():
    # Identity: max(O, S) is symmetric and S - O changes sign.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h8_mhe(sim, obs) == close(-he.h8_mhe(obs, sim))


def test_h8_mhe__independent_of_unit():
    # Törnqvist et al. (1985): a relative change depends only on S/O.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h8_mhe(1000 * sim, 1000 * obs) == close(he.h8_mhe(sim, obs))


def test_h8_mhe__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.h8_mhe)


def test_h8_mhe__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.h8_mhe)


# ----------------------------------------------------------------------------------- h8_mahe


def test_h8_mahe__hand_worked_value():
    # Docstring formula: |H| = 1/3, 1/2, 1/2, so the mean is 4/9.
    assert he.h8_mahe(arr(3, 4, 1), arr(2, 2, 2)) == close(4 / 9)


def test_h8_mahe__example_inputs():
    # Docstring formula applied to the docstring example inputs: about 0.109471. The docstring's
    # example output (0.099765) does not follow from the formula.
    expected = mean(abs(h) for h in h8_terms(SIM, OBS))
    assert he.h8_mahe(np.array(SIM), np.array(OBS)) == close(expected)


def test_h8_mahe__perfect_simulation_is_zero():
    # Docstring formula: every S - O is 0.
    assert he.h8_mahe(np.array(OBS), np.array(OBS)) == close(0.0)


def test_h8_mahe__doubling_and_halving_count_the_same():
    # Docstring formula: (4 - 2) / 4 = 1/2 and |2 - 4| / 4 = 1/2.
    assert he.h8_mahe(arr(4, 2), arr(2, 4)) == close(0.5)


def test_h8_mahe__symmetric_in_its_arguments():
    # Identity: |S - O| and max(O, S) are both symmetric.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h8_mahe(sim, obs) == close(he.h8_mahe(obs, sim))


def test_h8_mahe__below_one_for_positive_data():
    # Identity: for positive S and O, |S - O| < max(O, S), so every |H| is below 1.
    # The pairs give 99/100 and 99/100.
    assert he.h8_mahe(arr(100, 1), arr(1, 100)) == close(0.99)


def test_h8_mahe__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.h8_mahe)


def test_h8_mahe__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.h8_mahe)


# ---------------------------------------------------------------------------------- h8_rmshe


def test_h8_rmshe__hand_worked_value():
    # Docstring formula: H^2 = 1/9, 1/4, 1/4, which sum to 11/18, so sqrt(11/54).
    assert he.h8_rmshe(arr(3, 4, 1), arr(2, 2, 2)) == close(math.sqrt(11 / 54))


def test_h8_rmshe__example_inputs():
    # Docstring formula applied to the docstring example inputs: about 0.121237. The docstring's
    # example output (0.110276) does not follow from the formula.
    assert he.h8_rmshe(np.array(SIM), np.array(OBS)) == close(rms(h8_terms(SIM, OBS)))


def test_h8_rmshe__perfect_simulation_is_zero():
    # Docstring formula: every S - O is 0.
    assert he.h8_rmshe(np.array(OBS), np.array(OBS)) == close(0.0)


def test_h8_rmshe__constant_underestimate():
    # Identity: S = O / 4 gives H = -3/4 for every pair, and the root mean square of a constant
    # is its absolute value.
    obs = np.array(OBS)
    assert he.h8_rmshe(0.25 * obs, obs) == close(0.75)


def test_h8_rmshe__symmetric_in_its_arguments():
    # Identity: (S - O)^2 and max(O, S) are both symmetric.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h8_rmshe(sim, obs) == close(he.h8_rmshe(obs, sim))


def test_h8_rmshe__not_below_mean_absolute_error():
    # Identity: the quadratic mean is at least the mean of the absolute values.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.h8_rmshe(sim, obs) >= he.h8_mahe(sim, obs) > 0


def test_h8_rmshe__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.h8_rmshe)


def test_h8_rmshe__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.h8_rmshe)


# --------------------------------------------------------------------------------------- mle


def test_mle__hand_worked_value():
    # Docstring formula: ln(e), ln(e^3), ln(1/e) = 1, 3, -1, so the mean is 1.
    assert he.mle(arr(E, E**3, 1), arr(1, 1, E)) == close(1.0)


def test_mle__example_inputs():
    # Docstring formula applied to the docstring example inputs: about -0.001585. The docstring's
    # example output (0.002962) does not follow from the formula.
    assert he.mle(np.array(SIM), np.array(OBS_LOG)) == close(mean(log_ratios(SIM, OBS_LOG)))


def test_mle__perfect_simulation_is_zero():
    # Docstring range: "closer to zero is better"; the formula gives ln(1) = 0.
    assert he.mle(np.array(OBS), np.array(OBS)) == close(0.0)


def test_mle__constant_ratio_gives_its_log():
    # Identity: S = O / 2 gives ln(1/2) = -ln(2) for every pair.
    obs = arr(0.01, 1, 5, 1000)
    assert he.mle(obs / 2, obs) == close(-LN2)


def test_mle__equals_log_of_geometric_mean_ratio():
    # Identity: the mean of ln(S/O) is ln(gmean(S) / gmean(O)). gmean(2, 8) = 4, gmean(1, 9) = 3.
    assert he.mle(arr(2, 8), arr(1, 9)) == close(math.log(4 / 3))


def test_mle__swapping_arguments_flips_the_sign():
    # Törnqvist et al. (1985): ln(S/O) = -ln(O/S).
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.mle(sim, obs) == close(-he.mle(obs, sim))


def test_mle__independent_of_unit():
    # Törnqvist et al. (1985): ln(kS / kO) = ln(S / O).
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.mle(100 * sim, 100 * obs) == close(he.mle(sim, obs))


def test_mle__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.mle)


def test_mle__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.mle)


# -------------------------------------------------------------------------------------- male


def test_male__hand_worked_value():
    # Docstring formula: |ln| = 1, 3, 1, so the mean is 5/3.
    assert he.male(arr(E, E**3, 1), arr(1, 1, E)) == close(5 / 3)


def test_male__example_inputs():
    # Docstring formula applied to the docstring example inputs: about 0.112855. The docstring's
    # example output (0.090417) does not follow from the formula.
    expected = mean(abs(v) for v in log_ratios(SIM, OBS_LOG))
    assert he.male(np.array(SIM), np.array(OBS_LOG)) == close(expected)


def test_male__perfect_simulation_is_zero():
    # Docstring range: 0 is the lower bound and best value; the formula gives |ln(1)| = 0.
    assert he.male(np.array(OBS), np.array(OBS)) == close(0.0)


def test_male__reciprocal_ratios_do_not_cancel():
    # Identity: |ln(2)| = |ln(1/2)| = ln(2).
    assert he.male(arr(2, 5), arr(1, 10)) == close(LN2)


def test_male__symmetric_in_its_arguments():
    # Identity: |ln(S/O)| = |ln(O/S)|.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.male(sim, obs) == close(he.male(obs, sim))


def test_male__weights_low_and_high_values_evenly():
    # Docstring notes: "more evenly weights high and low flows". By the formula, doubling a low flow
    # and doubling a high flow both contribute ln(2).
    assert he.male(arr(0.2), arr(0.1)) == close(LN2)
    assert he.male(arr(2000), arr(1000)) == close(LN2)


def test_male__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.male)


def test_male__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.male)


# -------------------------------------------------------------------------------------- msle


def test_msle__hand_worked_value():
    # Docstring formula: ln^2 = 1, 9, 1, so the mean is 11/3.
    assert he.msle(arr(E, E**3, 1), arr(1, 1, E)) == close(11 / 3)


def test_msle__example_inputs():
    # Docstring formula applied to the docstring example inputs: about 0.017096. The docstring's
    # example output (0.010426) does not follow from the formula.
    expected = mean(v * v for v in log_ratios(SIM, OBS_LOG))
    assert he.msle(np.array(SIM), np.array(OBS_LOG)) == close(expected)


def test_msle__perfect_simulation_is_zero():
    # Docstring range: 0 is the lower bound and best value; the formula gives ln(1)^2 = 0.
    assert he.msle(np.array(OBS), np.array(OBS)) == close(0.0)


def test_msle__constant_ratio_gives_its_squared_log():
    # Identity: S = 2O gives ln(2)^2 for every pair.
    obs = arr(0.01, 1, 5, 1000)
    assert he.msle(2 * obs, obs) == close(LN2**2)


def test_msle__symmetric_in_its_arguments():
    # Identity: ln(S/O)^2 = ln(O/S)^2.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.msle(sim, obs) == close(he.msle(obs, sim))


def test_msle__not_below_squared_mean_absolute_log_error():
    # Identity (Jensen): the mean of x^2 is at least the square of the mean of |x|.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.msle(sim, obs) >= he.male(sim, obs) ** 2 > 0


def test_msle__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.msle)


def test_msle__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.msle)


# -------------------------------------------------------------------------------------- mape


def test_mape__hand_worked_value():
    # Docstring formula: |-1/2|, |1/2|, |2/4| are all 1/2, so MAPE is 50 percent.
    assert he.mape(arr(1, 3, 6), arr(2, 2, 4)) == close(50.0)


def test_mape__example_inputs():
    # Docstring formula applied to the docstring example inputs.
    expected = 100 * mean(abs((s - o) / o) for s, o in zip(SIM, OBS))
    assert he.mape(np.array(SIM), np.array(OBS)) == close(expected)


def test_mape__perfect_simulation_is_zero():
    # Docstring range: 0% is the lower bound and best value.
    assert he.mape(np.array(OBS), np.array(OBS)) == close(0.0)


def test_mape__constant_relative_error():
    # Identity: S = 1.1 O and S = 0.9 O both give |0.1| for every pair, so 10 percent.
    obs = np.array(OBS)
    assert he.mape(1.1 * obs, obs) == close(10.0)
    assert he.mape(0.9 * obs, obs) == close(10.0)


def test_mape__observed_is_the_denominator():
    # Docstring formula: |4 - 2| / 2 = 100 percent, but |2 - 4| / 4 = 50 percent.
    assert he.mape(arr(4), arr(2)) == close(100.0)
    assert he.mape(arr(2), arr(4)) == close(50.0)


def test_mape__negative_observations_still_give_positive_error():
    # Docstring formula: the absolute value covers the whole ratio. |1 / -2| = |-1 / -2| = 1/2.
    assert he.mape(arr(-1, -3), arr(-2, -2)) == close(50.0)


def test_mape__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.mape)


def test_mape__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.mape)


# -------------------------------------------------------------------------------------- mapd
# The docstring formula has the factor 100%, written as in the mape docstring, and mape returns
# percent. The docstring's example output (0.105) is a fraction and contradicts that factor. The
# value tests below follow the formula. The other tests hold in either unit.


def test_mapd__hand_worked_value_in_percent():
    # Docstring formula: 100% * (1 + 1 + 2) / (2 + 2 + 4) = 50 percent.
    assert he.mapd(arr(1, 3, 6), arr(2, 2, 4)) == close(50.0)


def test_mapd__example_inputs_in_percent():
    # Docstring formula applied to the docstring example inputs: 100% * 3.6 / 34.2.
    assert he.mapd(np.array(SIM), np.array(OBS)) == close(100 * 3.6 / 34.2)


def test_mapd__equals_mape_formula_when_observations_are_equal():
    # Identity: if every O = 4, both documented formulas reduce to 100% * mean|S - O| / 4.
    # |S - O| = 1, 2, 3, so 100% * 2 / 4 = 50 percent.
    assert he.mapd(arr(5, 2, 7), arr(4, 4, 4)) == close(50.0)


def test_mapd__perfect_simulation_is_zero():
    # Docstring formula: every |S - O| is 0.
    assert he.mapd(np.array(OBS), np.array(OBS)) == close(0.0)


def test_mapd__error_is_proportional_to_the_deviations():
    # Docstring formula: tripling every S - O with O fixed triples the numerator only.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.mapd(obs + 3 * (sim - obs), obs) == close(3 * he.mapd(sim, obs))


def test_mapd__uses_absolute_observations_in_the_denominator():
    # Docstring formula: (|0 + 1| + |4 - 3|) / (|-1| + |3|) = 2/4, equal to (1 + 1) / (2 + 2).
    # Without the absolute value the first denominator would be 2.
    assert he.mapd(arr(0, 4), arr(-1, 3)) == close(he.mapd(arr(1, 3), arr(2, 2)))


def test_mapd__independent_of_unit():
    # Identity: a common factor cancels between numerator and denominator.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.mapd(1000 * sim, 1000 * obs) == close(he.mapd(sim, obs))


def test_mapd__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.mapd)


def test_mapd__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.mapd)


# ---------------------------------------------------------------------------------- mean_var
# The docstring does not say whether var divides by n or by n - 1, so the value test accepts both.
# The other tests do not depend on the choice.


def test_mean_var__hand_worked_value():
    # Docstring formula: ln(O) = 0, 4 has variance 4 (n) or 8 (n - 1); ln(S) = 0, 2 has variance
    # 1 or 2. So MV is 3 or 6.
    result = he.mean_var(arr(1, E**2), arr(1, E**4))
    assert result == close(3.0) or result == close(6.0)


def test_mean_var__perfect_simulation_is_zero():
    # Docstring formula: the two variances are equal.
    assert he.mean_var(np.array(OBS), np.array(OBS)) == close(0.0)


def test_mean_var__positive_when_observed_varies_more():
    # Docstring formula: var(ln O) comes first. A constant S has var(ln S) = 0.
    assert he.mean_var(arr(3, 3, 3), arr(1, 5, 20)) > 0
    assert he.mean_var(arr(1, 5, 20), arr(3, 3, 3)) < 0


def test_mean_var__example_inputs_have_negative_sign():
    # Docstring formula applied to the docstring example inputs: ln(S) varies more than ln(O), so
    # MV is negative (about -0.0395 with n, -0.0474 with n - 1). The docstring's example output
    # (+0.010641) does not follow from the formula.
    assert he.mean_var(np.array(SIM), np.array(OBS)) < 0


def test_mean_var__swapping_arguments_flips_the_sign():
    # Docstring formula: a - b = -(b - a).
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.mean_var(sim, obs) == close(-he.mean_var(obs, sim))


def test_mean_var__unchanged_by_scaling_one_series():
    # Identity: var(ln(kX)) = var(ln k + ln X) = var(ln X).
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.mean_var(50 * sim, obs) == close(he.mean_var(sim, obs))


def test_mean_var__multiple_of_observations_is_zero():
    # Identity: var(ln(kO)) = var(ln O), so a constant ratio gives 0.
    obs = np.array(OBS)
    assert he.mean_var(10 * obs, obs) == close(0.0)


def test_mean_var__powers_scale_the_variance():
    # Identity: var(ln(O^p)) = p^2 var(ln O), so MV(O^2, O) / MV(O^3, O) = (1 - 4) / (1 - 9) = 3/8.
    obs = np.array(OBS)
    assert he.mean_var(obs**2, obs) / he.mean_var(obs**3, obs) == close(3 / 8)


def test_mean_var__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.mean_var)


def test_mean_var__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.mean_var)


# --------------------------------------------------------------------------------------- nse


def test_nse__hand_worked_value():
    # Docstring formula: squared errors sum to 1, squared deviations of O sum to 5, so 1 - 1/5.
    assert he.nse(arr(1, 2, 3, 5), arr(1, 2, 3, 4)) == close(0.8)


def test_nse__example_inputs():
    # Docstring formula applied to the docstring example inputs.
    mo = mean(OBS)
    expected = 1 - sum((s - o) ** 2 for s, o in zip(SIM, OBS)) / sum((o - mo) ** 2 for o in OBS)
    assert he.nse(np.array(SIM), np.array(OBS)) == close(expected)


def test_nse__perfect_simulation_is_one():
    # Docstring formula: the numerator is 0. (The range text says NSE < 1, but the formula
    # reaches 1.)
    assert he.nse(np.array(OBS), np.array(OBS)) == close(1.0)


def test_nse__predicting_the_observed_mean_is_zero():
    # Docstring notes: the benchmark is the average value. S = mean(O) makes the ratio 1.
    assert he.nse(arr(2.5, 2.5, 2.5, 2.5), arr(1, 2, 3, 4)) == close(0.0)


def test_nse__worse_than_the_mean_is_negative():
    # Docstring formula: S = reversed O gives squared errors 9 + 1 + 1 + 9 = 20, so 1 - 20/5 = -3.
    assert he.nse(arr(4, 3, 2, 1), arr(1, 2, 3, 4)) == close(-3.0)


def test_nse__denominator_uses_the_observations():
    # Docstring formula with the arguments of the hand-worked test swapped: O = 1, 2, 3, 5 has mean
    # 2.75 and squared deviations that sum to 8.75, so 1 - 1/8.75.
    assert he.nse(arr(1, 2, 3, 4), arr(1, 2, 3, 5)) == close(1 - 1 / 8.75)


def test_nse__unchanged_by_a_common_linear_rescaling():
    # Identity: a shift cancels in S - O and O - mean(O), and a^2 cancels in the ratio.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.nse(-2 * sim + 7, -2 * obs + 7) == close(he.nse(sim, obs))


def test_nse__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.nse)


def test_nse__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.nse)


# --------------------------------------------------------------------------------- pearson_r


def test_pearson_r__hand_worked_value():
    # Docstring formula: products of deviations sum to 4, both sums of squares are 5, so 4/5.
    assert he.pearson_r(arr(1, 2, 3, 4), arr(1, 3, 2, 4)) == close(0.8)


def test_pearson_r__example_inputs():
    # Docstring formula applied to the docstring example inputs.
    ms, mo = mean(SIM), mean(OBS)
    top = sum((s - ms) * (o - mo) for s, o in zip(SIM, OBS))
    bottom = math.sqrt(sum((o - mo) ** 2 for o in OBS)) * math.sqrt(sum((s - ms) ** 2 for s in SIM))
    assert he.pearson_r(np.array(SIM), np.array(OBS)) == close(top / bottom)


def test_pearson_r__increasing_line_is_one():
    # Docstring range: 1 is perfect positive correlation. An exact line with positive slope gives 1.
    obs = np.array(OBS)
    assert he.pearson_r(3 * obs + 2, obs) == close(1.0)


def test_pearson_r__decreasing_line_is_minus_one():
    # Docstring range: -1 is perfect negative correlation. A negative slope gives -1.
    obs = np.array(OBS)
    assert he.pearson_r(-0.5 * obs + 2, obs) == close(-1.0)


def test_pearson_r__orthogonal_deviations_give_zero():
    # Docstring formula: S = O^2 on points symmetric about 0 gives products that sum to 0.
    assert he.pearson_r(arr(4, 1, 0, 1, 4), arr(-2, -1, 0, 1, 2)) == close(0.0)


def test_pearson_r__symmetric_in_its_arguments():
    # Docstring formula: swapping S and O leaves the expression unchanged.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.pearson_r(sim, obs) == close(he.pearson_r(obs, sim))


def test_pearson_r__negating_one_series_flips_the_sign():
    # Identity: the numerator changes sign and the sums of squares do not.
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.pearson_r(-sim, obs) == close(-he.pearson_r(sim, obs))


def test_pearson_r__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.pearson_r)


def test_pearson_r__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.pearson_r)


# -------------------------------------------------------------------------------------- rmse


def test_rmse__hand_worked_value():
    # Docstring formula: errors 3 and -4 give sqrt((9 + 16) / 2).
    assert he.rmse(arr(4, -2), arr(1, 2)) == close(math.sqrt(12.5))


def test_rmse__example_inputs():
    # Docstring formula applied to the docstring example inputs.
    expected = rms(s - o for s, o in zip(SIM, OBS))
    assert he.rmse(np.array(SIM), np.array(OBS)) == close(expected)


def test_rmse__perfect_simulation_is_zero():
    # Docstring range: 0 is the lower bound and best value.
    assert he.rmse(np.array(OBS), np.array(OBS)) == close(0.0)


def test_rmse__constant_offset_gives_its_size():
    # Identity: S - O = c for every pair gives sqrt(c^2) = |c|.
    obs = np.array(OBS)
    assert he.rmse(obs + 2.5, obs) == close(2.5)
    assert he.rmse(obs - 2.5, obs) == close(2.5)


def test_rmse__opposite_errors_do_not_cancel():
    # Docstring notes: "Random errors do not cancel". Errors +1 and -1 give 1.
    assert he.rmse(arr(3, 1), arr(2, 2)) == close(1.0)


def test_rmse__grows_when_the_same_total_error_is_concentrated():
    # Willmott and Matsuura (2005): with the mean absolute error fixed, RMSE runs from MAE (equal
    # errors) to sqrt(n) * MAE (one error holds everything). Here MAE = 2 and n = 4.
    obs = arr(1, 5, 2, 9)
    assert he.rmse(obs + arr(2, 2, 2, 2), obs) == close(2.0)
    assert he.rmse(obs + arr(8, 0, 0, 0), obs) == close(4.0)


def test_rmse__scales_with_the_unit():
    # Identity: sqrt(k^2 x) = |k| sqrt(x).
    sim, obs = np.array(SIM), np.array(OBS)
    assert he.rmse(-3 * sim, -3 * obs) == close(3 * he.rmse(sim, obs))


def test_rmse__drops_pairs_with_nan_or_inf():
    # Docstring of replace_nan and replace_inf.
    assert_drops_nonfinite_pairs(he.rmse)


def test_rmse__remove_neg_and_remove_zero_drop_pairs():
    # Docstring of remove_neg and remove_zero.
    assert_remove_flags_drop_pairs(he.rmse)


def test_rmse__replace_nan_uses_the_given_value():
    # Docstring of replace_nan: the value is replaced and the pair is kept.
    # Errors 4 - 1 = 3 and 0 give sqrt(9 / 2).
    assert he.rmse(arr(NAN, 2), arr(1, 2), replace_nan=4.0) == close(math.sqrt(4.5))


def test_rmse__replace_inf_uses_the_given_value():
    # Docstring of replace_inf: the value is replaced and the pair is kept.
    # Errors 0 and 6 - 2 = 4 give sqrt(16 / 2).
    assert he.rmse(arr(1, 6), arr(1, INF), replace_inf=2.0) == close(math.sqrt(8))


def test_rmse__replace_nan_alone_still_drops_inf_pairs():
    # Docstring of replace_inf: None means the pair with inf is removed, whatever replace_nan is.
    # NaN becomes 4, the inf pair goes, and errors 3 and 0 give sqrt(9 / 2).
    result = he.rmse(arr(NAN, 2, INF), arr(1, 2, 3), replace_nan=4.0)
    assert result == close(math.sqrt(4.5))


def test_rmse__remove_neg_keeps_zeros():
    # Docstring of remove_neg: only negative values are removed. The pairs (0, 3) and (5, 1) stay,
    # with errors -3 and 4.
    assert he.rmse(arr(0, 5, -1), arr(3, 1, 9), remove_neg=True) == close(math.sqrt(12.5))
