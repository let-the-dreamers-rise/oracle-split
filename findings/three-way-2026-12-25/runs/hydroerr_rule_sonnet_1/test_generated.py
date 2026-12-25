"""Tests for HydroErr metrics.

Expected values come from the formulas in the docstrings, the papers they cite, or mathematical
identities, never from running the implementation. The docstring "Examples" outputs are not used,
because they may have been produced by running the code.

Base data, worked by hand:
    S = [2, 4, 9], O = [1, 8, 6]
    S - O = [1, -4, 3];  S / O = [2, 1/2, 3/2];  mean(S) = mean(O) = 5
    S - mean(S) = [-3, -1, 4];  O - mean(O) = [-4, 3, 1]
"""

import numpy as np
import pytest
from numpy import log as ln
from numpy import sqrt

import HydroErr.HydroErr as he

S = np.array([2.0, 4.0, 9.0])
O = np.array([1.0, 8.0, 6.0])


def approx(x):
    return pytest.approx(x, rel=1e-12, abs=1e-12)


def padded(bad):
    """Base data plus one extra pair whose simulated value is `bad`."""
    return np.append(S, bad), np.append(O, 5.0)


# ---------------------------------------------------------------- acc
# Source: docstring formula ACC = (1/n) sum((S-Sbar)(O-Obar)) / (sigma_o sigma_s), and its
# "Range" section (-1..1, 1 = perfect correlation). The 1/n factor satisfies that range only if
# sigma is the population standard deviation, so that is what these tests assume.

def test_acc__hand_computed_value():
    # (1/3) * 13 / (26/3) = 0.5
    assert he.acc(S, O) == approx(0.5)


def test_acc__identical_series_give_one():
    # docstring range: 1 indicates perfect correlation
    assert he.acc(O, O) == approx(1.0)


def test_acc__mirrored_series_give_minus_one():
    # docstring range: -1 indicates perfect negative correlation (S = 10 - O)
    assert he.acc(10 - O, O) == approx(-1.0)


def test_acc__invariant_to_positive_linear_transform():
    # identity: standardised anomalies do not change under aS + b, a > 0
    assert he.acc(3 * S + 7, O) == approx(he.acc(S, O))


def test_acc__nan_pair_is_removed():
    # docstring replace_nan=None: the pair is removed from both arrays
    with pytest.warns(UserWarning):
        assert he.acc(*padded(np.nan)) == approx(he.acc(S, O))


# ---------------------------------------------------------------- pearson_r
# Source: docstring formula (Pearson 1895).

def test_pearson_r__hand_computed_value():
    # 13 / (sqrt(26) sqrt(26)) = 0.5
    assert he.pearson_r(S, O) == approx(0.5)


def test_pearson_r__positive_linear_relation_gives_one():
    # identity: Cauchy-Schwarz equality case
    assert he.pearson_r(2 * O + 3, O) == approx(1.0)


def test_pearson_r__negative_linear_relation_gives_minus_one():
    # identity: Cauchy-Schwarz equality case
    assert he.pearson_r(-2 * O + 30, O) == approx(-1.0)


def test_pearson_r__symmetric_in_arguments():
    # identity: the formula is symmetric in S and O
    assert he.pearson_r(S, O) == approx(he.pearson_r(O, S))


def test_pearson_r__orthogonal_anomalies_give_zero():
    # identity: observed anomalies [-1,0,1] and simulated [1,-2,1]/3 have zero dot product
    assert he.pearson_r([2, 1, 2], [1, 2, 3]) == approx(0.0)


# ---------------------------------------------------------------- rmse
# Source: docstring formula sqrt(mean((S-O)^2)); Hyndman & Koehler (2006).

def test_rmse__hand_computed_value():
    assert he.rmse(S, O) == approx(sqrt(26 / 3))


def test_rmse__identical_series_give_zero():
    # identity
    assert he.rmse(O, O) == 0


def test_rmse__constant_offset_equals_offset_size():
    # identity: sqrt(mean(c^2)) = |c|
    assert he.rmse(O - 2.5, O) == approx(2.5)


def test_rmse__scales_with_data_units():
    # identity: rmse(kS, kO) = |k| rmse(S, O); Hyndman & Koehler call it scale dependent
    assert he.rmse(10 * S, 10 * O) == approx(10 * sqrt(26 / 3))


def test_rmse__replace_nan_substitutes_value():
    # docstring replace_nan: NaN replaced by 5, so the extra pair has zero error
    with pytest.warns(UserWarning):
        assert he.rmse(*padded(np.nan), replace_nan=5.0) == approx(sqrt(26 / 4))


def test_rmse__replace_inf_substitutes_value():
    # docstring replace_inf: Inf replaced by 5 (independent of replace_nan)
    with pytest.warns(UserWarning):
        assert he.rmse(*padded(np.inf), replace_inf=5.0) == approx(sqrt(26 / 4))


def test_rmse__inf_pair_removed_when_only_replace_nan_given():
    # docstring replace_inf=None: the Inf pair is removed, whatever replace_nan is
    with pytest.warns(UserWarning):
        assert he.rmse(*padded(np.inf), replace_nan=5.0) == approx(sqrt(26 / 3))


def test_rmse__mismatched_lengths_rejected():
    # identity: the formula pairs S_i with O_i, so lengths must match
    with pytest.raises(ValueError):
        he.rmse([1, 2, 3], [1, 2])


# ---------------------------------------------------------------- mle
# Source: docstring formula mean(ln(S/O)); Tornqvist et al. (1985) log change.

def test_mle__hand_computed_value():
    # ln 2 + ln 1/2 cancel
    assert he.mle(S, O) == approx(ln(1.5) / 3)


def test_mle__constant_ratio_gives_log_of_ratio():
    # identity: ln(kO/O) = ln k
    assert he.mle(3 * O, O) == approx(ln(3))


def test_mle__swapping_arguments_flips_sign():
    # Tornqvist et al. (1985): the log change is antisymmetric
    assert he.mle(O, S) == approx(-ln(1.5) / 3)


def test_mle__remove_zero_drops_pair():
    # docstring remove_zero
    with pytest.warns(UserWarning):
        assert he.mle(*padded(0.0), remove_zero=True) == approx(ln(1.5) / 3)


# ---------------------------------------------------------------- male
# Source: docstring formula mean(|ln(S/O)|); Tornqvist et al. (1985).

def test_male__hand_computed_value():
    assert he.male(S, O) == approx((2 * ln(2) + ln(1.5)) / 3)


def test_male__symmetric_in_arguments():
    # identity: |ln(a/b)| = |ln(b/a)|
    assert he.male(O, S) == approx(he.male(S, O))


def test_male__over_and_under_by_same_factor_do_not_cancel():
    # identity: |ln 4| = |ln 1/4|
    assert he.male([4, 1], [1, 4]) == approx(ln(4))


def test_male__remove_neg_drops_pair():
    # docstring remove_neg
    with pytest.warns(UserWarning):
        assert he.male(*padded(-3.0), remove_neg=True) == approx((2 * ln(2) + ln(1.5)) / 3)


# ---------------------------------------------------------------- msle
# Source: docstring formula mean(ln(S/O)^2); Tornqvist et al. (1985).

def test_msle__hand_computed_value():
    assert he.msle(S, O) == approx((2 * ln(2) ** 2 + ln(1.5) ** 2) / 3)


def test_msle__identical_series_give_zero():
    # identity: ln 1 = 0
    assert he.msle(O, O) == 0


def test_msle__constant_ratio_gives_squared_log():
    # identity
    assert he.msle(O / 5, O) == approx(ln(5) ** 2)


def test_msle__unit_invariant():
    # identity: S/O is unchanged when both are rescaled
    assert he.msle(1000 * S, 1000 * O) == approx(he.msle(S, O))


# ---------------------------------------------------------------- mape
# Source: docstring formula (100/n) sum |(S-O)/O|.

def test_mape__hand_computed_value():
    # 100/3 * (1 + 0.5 + 0.5)
    assert he.mape(S, O) == approx(200 / 3)


def test_mape__ten_percent_high_gives_ten():
    # identity
    assert he.mape(1.1 * O, O) == approx(10.0)


def test_mape__identical_series_give_zero():
    # docstring range: 0% is perfect
    assert he.mape(O, O) == 0


def test_mape__negative_observations_stay_non_negative():
    # docstring formula takes |.| of the ratio; range 0 <= MAPE
    assert he.mape([-3, -3], [-2, -4]) == approx(100 * (0.5 + 0.25) / 2)


def test_mape__replace_inf_substitutes_value():
    # docstring replace_inf: Inf replaced by 5, extra pair has zero error
    with pytest.warns(UserWarning):
        assert he.mape(*padded(np.inf), replace_inf=5.0) == approx(200 / 4)


# ---------------------------------------------------------------- mapd
# Source: docstring formula 100% * sum|S-O| / sum|O|.

def test_mapd__hand_computed_value():
    # 100 * 8 / 15
    assert he.mapd(S, O) == approx(100 * 8 / 15)


def test_mapd__ten_percent_high_gives_ten():
    # docstring formula, including its 100% factor
    assert he.mapd(1.1 * O, O) == approx(10.0)


def test_mapd__identical_series_give_zero():
    # identity
    assert he.mapd(O, O) == 0


def test_mapd__negative_observations_use_absolute_sum():
    # docstring formula: denominator is sum|O| = 6, numerator 2
    assert he.mapd([-3, 3], [-2, 4]) == approx(100 * 2 / 6)


# ---------------------------------------------------------------- nse
# Source: docstring formula; Nash & Sutcliffe (1970).

def test_nse__hand_computed_value():
    # 1 - (1 + 1 + 0) / (16 + 9 + 1)
    assert he.nse([2, 7, 6], O) == approx(1 - 2 / 26)


def test_nse__perfect_simulation_gives_one():
    # identity: zero numerator
    assert he.nse(O, O) == approx(1.0)


def test_nse__observed_mean_as_prediction_gives_zero():
    # Nash & Sutcliffe (1970): the observed mean is the zero-skill benchmark
    assert he.nse([5, 5, 5], O) == approx(0.0)


def test_nse__worse_than_mean_is_negative():
    # docstring formula: 1 - (81 + 4 + 25) / 26
    assert he.nse([10, 10, 1], O) == approx(1 - 110 / 26)


def test_nse__replace_inf_substitutes_value():
    # docstring replace_inf. Pairs become S=[2,4,9,5], O=[1,8,6,5]; mean(O)=5, so
    # numerator 26 and denominator 26
    with pytest.warns(UserWarning):
        assert he.nse(*padded(np.inf), replace_inf=5.0) == approx(0.0)


# ---------------------------------------------------------------- H statistics
# Source for all H tests: the docstring formulas for H_i and its mean, mean absolute or root mean
# square; Tornqvist, Vartia & Vartia (1985).

# H1 = (S-O)/O = [1, -1/2, 1/2]

def test_h1_mhe__hand_computed_value():
    assert he.h1_mhe(S, O) == approx(1 / 3)


def test_h1_mhe__constant_relative_change():
    # identity: (1.2 O - O)/O = 0.2
    assert he.h1_mhe(1.2 * O, O) == approx(0.2)


def test_h1_mhe__denominator_is_observed():
    # Tornqvist et al.: H1 is relative to the base value O
    assert he.h1_mhe([2], [1]) == approx(1.0)
    assert he.h1_mhe([1], [2]) == approx(-0.5)


# H7 = (S-O)/min(O,S) = [1, -1, 1/2]

def test_h7_mhe__hand_computed_value():
    assert he.h7_mhe(S, O) == approx(1 / 6)


def test_h7_mhe__antisymmetric():
    # Tornqvist et al.: swapping S and O flips the sign, min is symmetric
    assert he.h7_mhe(O, S) == approx(-1 / 6)


def test_h7_mhe__negative_values_use_signed_minimum():
    # docstring formula: (-2 - -4) / min(-4, -2) = 2 / -4
    assert he.h7_mhe([-2], [-4]) == approx(-0.5)


def test_h7_mahe__hand_computed_value():
    assert he.h7_mahe(S, O) == approx(5 / 6)


def test_h7_mahe__symmetric_in_arguments():
    # identity: |S-O| and min are symmetric
    assert he.h7_mahe(O, S) == approx(5 / 6)


def test_h7_mahe__opposite_errors_do_not_cancel():
    # docstring formula: |3/1| and |-3/1|
    assert he.h7_mahe([4, 1], [1, 4]) == approx(3.0)


def test_h7_rmshe__hand_computed_value():
    assert he.h7_rmshe(S, O) == approx(sqrt((1 + 1 + 0.25) / 3))


def test_h7_rmshe__identical_series_give_zero():
    # identity
    assert he.h7_rmshe(O, O) == 0


def test_h7_rmshe__single_pair_equals_absolute_h():
    # identity: rms of one value is its absolute value
    assert he.h7_rmshe([2], [8]) == approx(3.0)


# H8 = (S-O)/max(O,S) = [1/2, -1/2, 1/3]

def test_h8_mhe__hand_computed_value():
    assert he.h8_mhe(S, O) == approx(1 / 9)


def test_h8_mhe__antisymmetric():
    # Tornqvist et al.: max is symmetric, numerator flips
    assert he.h8_mhe(O, S) == approx(-1 / 9)


def test_h8_mhe__negative_values_use_signed_maximum():
    # docstring formula: (-2 - -4) / max(-4, -2) = 2 / -2
    assert he.h8_mhe([-2], [-4]) == approx(-1.0)


def test_h8_mahe__hand_computed_value():
    assert he.h8_mahe(S, O) == approx(4 / 9)


def test_h8_mahe__symmetric_in_arguments():
    # identity
    assert he.h8_mahe(O, S) == approx(4 / 9)


def test_h8_mahe__unit_invariant():
    # identity: a relative change does not depend on units
    assert he.h8_mahe(100 * S, 100 * O) == approx(4 / 9)


def test_h8_rmshe__hand_computed_value():
    assert he.h8_rmshe(S, O) == approx(sqrt((0.25 + 0.25 + 1 / 9) / 3))


def test_h8_rmshe__identical_series_give_zero():
    # identity
    assert he.h8_rmshe(O, O) == 0


def test_h8_rmshe__doubling_gives_one_half():
    # docstring formula: (2O - O)/2O
    assert he.h8_rmshe(2 * O, O) == approx(0.5)


# H10 = ln(S/O) = [ln 2, -ln 2, ln 1.5]

def test_h10_mhe__hand_computed_value():
    assert he.h10_mhe(S, O) == approx(ln(1.5) / 3)


def test_h10_mhe__antisymmetric():
    # Tornqvist et al.: log change is antisymmetric
    assert he.h10_mhe(O, S) == approx(-ln(1.5) / 3)


def test_h10_mhe__constant_ratio():
    # identity
    assert he.h10_mhe(np.e * O, O) == approx(1.0)


def test_h10_mahe__hand_computed_value():
    assert he.h10_mahe(S, O) == approx((2 * ln(2) + ln(1.5)) / 3)


def test_h10_mahe__symmetric_in_arguments():
    # identity
    assert he.h10_mahe(O, S) == approx(he.h10_mahe(S, O))


def test_h10_mahe__identical_series_give_zero():
    # identity
    assert he.h10_mahe(O, O) == 0


def test_h10_rmshe__hand_computed_value():
    assert he.h10_rmshe(S, O) == approx(sqrt((2 * ln(2) ** 2 + ln(1.5) ** 2) / 3))


def test_h10_rmshe__reciprocal_ratios_give_common_magnitude():
    # identity: (ln 4)^2 = (ln 1/4)^2
    assert he.h10_rmshe([4, 1], [1, 4]) == approx(ln(4))


def test_h10_rmshe__not_below_mean_absolute():
    # identity: RMS >= mean of absolute values (Jensen)
    assert he.h10_rmshe(S, O) >= he.h10_mahe(S, O)


# ---------------------------------------------------------------- mean_var
# Source: docstring formula var(ln O) - var(ln S). It does not say whether var divides by n or
# n - 1, so the numeric test accepts either.

def test_mean_var__hand_computed_value_either_variance_convention():
    lo, ls = [0.0, ln(8), ln(6)], [ln(2), ln(4), ln(9)]

    def var(v, ddof):
        m = sum(v) / len(v)
        return sum((x - m) ** 2 for x in v) / (len(v) - ddof)

    got = he.mean_var(S, O)
    assert any(got == approx(var(lo, d) - var(ls, d)) for d in (0, 1))


def test_mean_var__identical_series_give_zero():
    # identity
    assert he.mean_var(O, O) == approx(0.0)


def test_mean_var__constant_factor_gives_zero():
    # identity: var(ln kO) = var(ln k + ln O) = var(ln O)
    assert he.mean_var(7 * O, O) == approx(0.0)


def test_mean_var__swapping_arguments_flips_sign():
    # identity from the formula
    assert he.mean_var(O, S) == approx(-he.mean_var(S, O))


def test_mean_var__order_of_subtraction_is_observed_minus_simulated():
    # formula: S = O^2 gives var(ln S) = 4 var(ln O), so MV = -3 var(ln O) < 0
    assert he.mean_var(O**2, O) < 0
