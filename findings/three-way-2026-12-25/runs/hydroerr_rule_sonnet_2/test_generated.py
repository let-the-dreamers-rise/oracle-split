"""Tests for 20 HydroErr metrics.

Expected values come from the formulas in each function's docstring (worked by hand below)
or from mathematical identities. The docstring example outputs are deliberately not used,
since they may have been produced by running the code.
"""

import math

import numpy as np
import pytest

import HydroErr.HydroErr as he

# Shared worked example. S - O = [2, -2, 0, -2], mean(O) = 21/4, mean(S) = 19/4.
SIM = np.array([4.0, 2.0, 5.0, 8.0])
OBS = np.array([2.0, 4.0, 5.0, 10.0])
L2, L8 = math.log(2), math.log(0.8)  # ln(S/O) = [L2, -L2, 0, L8]

# Deviations: sum(dO*dS) = 85/4, sum(dO^2) = 139/4, sum(dS^2) = 75/4
R = 21.25 / math.sqrt(34.75 * 18.75)


def close(value):
    return pytest.approx(value, rel=1e-10, abs=1e-12)


# --- acc: docstring formula (1/n) sum(dS dO) / (sigma_o sigma_s) ----------------------------
# The docstring does not define sigma. Only the population (1/n) form satisfies its statement
# that 1 means perfect correlation and -1 perfect negative correlation, so that form is used.
def test_acc__worked_example():
    assert he.acc(SIM, OBS) == close(R)  # formula, population sigma


def test_acc__identical_series_is_one():
    assert he.acc(OBS, OBS) == close(1.0)  # docstring Range/Notes


def test_acc__mirrored_series_is_minus_one():
    assert he.acc(-OBS, OBS) == close(-1.0)  # docstring Range/Notes


def test_acc__invariant_to_positive_linear_transform():
    assert he.acc(3 * OBS + 7, OBS) == close(1.0)  # identity: correlation of a linear map


# --- h1: H = (S - O) / O --------------------------------------------------------------------
def test_h1_mhe__worked_example():
    assert he.h1_mhe(SIM, OBS) == close((1 - 0.5 + 0 - 0.2) / 4)  # docstring formula


def test_h1_mhe__perfect_is_zero():
    assert he.h1_mhe(OBS, OBS) == close(0.0)  # formula with S = O


def test_h1_mhe__constant_ratio():
    assert he.h1_mhe(1.5 * OBS, OBS) == close(0.5)  # formula with S = kO gives k - 1


# --- h7: H = (S - O) / min(O, S) ------------------------------------------------------------
def test_h7_mhe__worked_example():
    assert he.h7_mhe(SIM, OBS) == close((1 - 1 + 0 - 0.25) / 4)  # docstring formula


def test_h7_mahe__worked_example():
    assert he.h7_mahe(SIM, OBS) == close(2.25 / 4)  # docstring formula


def test_h7_rmshe__worked_example():
    assert he.h7_rmshe(SIM, OBS) == close(math.sqrt(2.0625 / 4))  # docstring formula


# --- h8: H = (S - O) / max(O, S) ------------------------------------------------------------
def test_h8_mhe__worked_example():
    assert he.h8_mhe(SIM, OBS) == close((0.5 - 0.5 + 0 - 0.2) / 4)  # docstring formula


def test_h8_mahe__worked_example():
    assert he.h8_mahe(SIM, OBS) == close(1.2 / 4)  # docstring formula


def test_h8_rmshe__worked_example():
    assert he.h8_rmshe(SIM, OBS) == close(math.sqrt(0.54 / 4))  # docstring formula


# --- h10 and log errors: ln(S / O) ----------------------------------------------------------
def test_h10_mhe__worked_example():
    assert he.h10_mhe(SIM, OBS) == close(L8 / 4)  # docstring formula


def test_h10_mahe__worked_example():
    assert he.h10_mahe(SIM, OBS) == close((2 * L2 - L8) / 4)  # docstring formula


def test_h10_rmshe__worked_example():
    assert he.h10_rmshe(SIM, OBS) == close(math.sqrt((2 * L2**2 + L8**2) / 4))  # formula


def test_mle__worked_example():
    assert he.mle(SIM, OBS) == close(L8 / 4)  # docstring formula


def test_male__worked_example():
    assert he.male(SIM, OBS) == close((2 * L2 - L8) / 4)  # docstring formula


def test_msle__worked_example():
    assert he.msle(SIM, OBS) == close((2 * L2**2 + L8**2) / 4)  # docstring formula


@pytest.mark.parametrize("k", [0.5, 3.0])
def test_h10_mhe__constant_ratio(k):
    assert he.h10_mhe(k * OBS, OBS) == close(math.log(k))  # identity: ln(kO/O) = ln k


@pytest.mark.parametrize("k", [0.5, 3.0])
def test_h10_mahe__constant_ratio(k):
    assert he.h10_mahe(k * OBS, OBS) == close(abs(math.log(k)))  # identity


@pytest.mark.parametrize("k", [0.5, 3.0])
def test_h10_rmshe__constant_ratio(k):
    assert he.h10_rmshe(k * OBS, OBS) == close(abs(math.log(k)))  # identity


@pytest.mark.parametrize("k", [0.5, 3.0])
def test_mle__constant_ratio(k):
    assert he.mle(k * OBS, OBS) == close(math.log(k))  # identity


@pytest.mark.parametrize("k", [0.5, 3.0])
def test_male__constant_ratio(k):
    assert he.male(k * OBS, OBS) == close(abs(math.log(k)))  # identity


@pytest.mark.parametrize("k", [0.5, 3.0])
def test_msle__constant_ratio(k):
    assert he.msle(k * OBS, OBS) == close(math.log(k) ** 2)  # identity


def test_h10_mhe__swapping_arguments_flips_sign():
    # Tornquist et al. 1985 (cited): the log change is antisymmetric
    assert he.h10_mhe(OBS, SIM) == close(-L8 / 4)


def test_mle__swapping_arguments_flips_sign():
    assert he.mle(OBS, SIM) == close(-L8 / 4)  # Tornquist et al. 1985: antisymmetry


def test_h10_mahe__symmetric():
    assert he.h10_mahe(OBS, SIM) == close((2 * L2 - L8) / 4)  # |ln(a/b)| = |ln(b/a)|


def test_male__symmetric():
    assert he.male(OBS, SIM) == close((2 * L2 - L8) / 4)  # |ln(a/b)| = |ln(b/a)|


def test_h10_rmshe__symmetric():
    assert he.h10_rmshe(OBS, SIM) == close(math.sqrt((2 * L2**2 + L8**2) / 4))  # identity


def test_msle__symmetric():
    assert he.msle(OBS, SIM) == close((2 * L2**2 + L8**2) / 4)  # identity


def test_h7_mhe__swapping_arguments_flips_sign():
    assert he.h7_mhe(OBS, SIM) == close(0.0625)  # min(O,S) symmetric, numerator flips


def test_h7_mahe__symmetric():
    assert he.h7_mahe(OBS, SIM) == close(2.25 / 4)  # same identity under |.|


def test_h7_rmshe__symmetric():
    assert he.h7_rmshe(OBS, SIM) == close(math.sqrt(2.0625 / 4))  # same identity, squared


def test_h8_mhe__swapping_arguments_flips_sign():
    assert he.h8_mhe(OBS, SIM) == close(0.05)  # max(O,S) symmetric, numerator flips


def test_h8_mahe__symmetric():
    assert he.h8_mahe(OBS, SIM) == close(1.2 / 4)  # same identity under |.|


def test_h8_rmshe__symmetric():
    assert he.h8_rmshe(OBS, SIM) == close(math.sqrt(0.54 / 4))  # same identity, squared


# --- rmse -----------------------------------------------------------------------------------
def test_rmse__worked_example():
    assert he.rmse(SIM, OBS) == close(math.sqrt(3))  # docstring formula: sqrt(12/4)


def test_rmse__constant_offset():
    assert he.rmse(OBS - 2.5, OBS) == close(2.5)  # formula with S - O = c


def test_rmse__bias_variance_decomposition():
    # identity: MSE = mean(e)^2 + var(e), e = [2,-2,0,-2], mean -1/2, variance 11/4
    assert he.rmse(SIM, OBS) == close(math.sqrt(0.25 + 2.75))


# --- mape: (100%/n) sum |(S - O) / O| -------------------------------------------------------
def test_mape__worked_example():
    assert he.mape(SIM, OBS) == close(100 * (1 + 0.5 + 0 + 0.2) / 4)  # docstring formula


def test_mape__ten_percent_high():
    assert he.mape(1.1 * OBS, OBS) == close(10.0)  # formula with S = 1.1 O


def test_mape__negative_observations_give_non_negative_result():
    assert he.mape(-SIM, -OBS) == close(42.5)  # formula takes |ratio|; Range is >= 0%


# --- mapd: 100% sum|S - O| / sum|O| ---------------------------------------------------------
# "100%" is read as in mape (a factor of 100). The docstring example output for mapd is a
# fraction, so the docstring contradicts itself here.
def test_mapd__worked_example():
    assert he.mapd(SIM, OBS) == close(100 * 6 / 21)  # docstring formula


def test_mapd__ten_percent_high():
    assert he.mapd(1.1 * OBS, OBS) == close(10.0)  # formula with S = 1.1 O


def test_mapd__perfect_is_zero():
    assert he.mapd(OBS, OBS) == close(0.0)  # formula with S = O


def test_mapd__negative_observations_use_absolute_denominator():
    # formula has |.| in both sums, so negating S and O changes nothing (holds at any scale)
    assert he.mapd(-SIM, -OBS) == close(he.mapd(SIM, OBS))


# --- nse ------------------------------------------------------------------------------------
def test_nse__worked_example():
    assert he.nse(SIM, OBS) == close(1 - 12 / 34.75)  # docstring formula


def test_nse__perfect_is_one():
    assert he.nse(OBS, OBS) == close(1.0)  # Nash & Sutcliffe 1970 / formula


def test_nse__mean_benchmark_is_zero():
    assert he.nse(np.full(4, 5.25), OBS) == close(0.0)  # formula with S = mean(O)


def test_nse__can_be_negative():
    # formula with S = 2 mean(O) - O: errors are twice the deviations, so 1 - 4
    assert he.nse(10.5 - OBS, OBS) == close(-3.0)


# --- pearson_r ------------------------------------------------------------------------------
def test_pearson_r__worked_example():
    assert he.pearson_r(SIM, OBS) == close(R)  # docstring formula


@pytest.mark.parametrize(("a", "b", "r"), [(3, 7, 1.0), (-2, 1, -1.0)])
def test_pearson_r__linear_relation(a, b, r):
    assert he.pearson_r(a * OBS + b, OBS) == close(r)  # identity


def test_pearson_r__symmetric():
    assert he.pearson_r(OBS, SIM) == close(R)  # formula is symmetric in S and O


# --- mean_var: var(ln O) - var(ln S) --------------------------------------------------------
# The docstring does not say whether var is population or sample variance.
def test_mean_var__worked_example():
    # ln O = [0,1,2], ln S = [0,2,4]: 2/3 - 8/3 (population) or 1 - 4 (sample)
    obs, sim = np.exp([0.0, 1.0, 2.0]), np.exp([0.0, 2.0, 4.0])
    assert he.mean_var(sim, obs) in (close(-2.0), close(-3.0))


def test_mean_var__constant_factor_is_zero():
    assert he.mean_var(5 * OBS, OBS) == close(0.0)  # var(x + ln k) = var(x)


def test_mean_var__power_relation_ratio():
    # var(p x) = p^2 var(x): (1 - 4) / (1 - 9) = 3/8 for either variance convention
    assert he.mean_var(OBS**2, OBS) / he.mean_var(OBS**3, OBS) == close(3 / 8)


def test_mean_var__swapping_arguments_flips_sign():
    assert he.mean_var(OBS, SIM) == close(-he.mean_var(SIM, OBS))  # formula is a difference


# --- Input handling: the Parameters section of every docstring ------------------------------
NAMES = (
    "acc h1_mhe h10_mahe h10_mhe h10_rmshe h7_mahe h7_mhe h7_rmshe h8_mahe h8_mhe h8_rmshe "
    "male mapd mape mean_var mle msle nse pearson_r rmse"
).split()


def _with_row(sim_value, obs_value):
    return np.append(SIM, sim_value), np.append(OBS, obs_value)


# case name: (row added to the data, keyword arguments, row it should be equivalent to)
# A replacement of None means the docstring says the row is removed.
CASES = {
    "nan_row_removed": ((np.nan, 3.0), {}, None),
    "inf_row_removed": ((3.0, np.inf), {}, None),
    "replace_nan_used": ((np.nan, 3.0), {"replace_nan": 7.0}, (7.0, 3.0)),
    "replace_inf_used": ((3.0, np.inf), {"replace_inf": 7.0}, (3.0, 7.0)),
    "inf_removed_when_only_replace_nan_given": ((3.0, np.inf), {"replace_nan": 7.0}, None),
    "negative_row_removed": ((-1.0, 3.0), {"remove_neg": True}, None),
    "zero_row_removed": ((3.0, 0.0), {"remove_zero": True}, None),
}


def _make_test(name, row, kwargs, equivalent):
    def test():
        func = getattr(he, name)
        expected = func(SIM, OBS) if equivalent is None else func(*_with_row(*equivalent))
        with pytest.warns(UserWarning):
            actual = func(*_with_row(*row), **kwargs)
        assert actual == close(expected)

    return test


for _name in NAMES:
    for _case, _spec in CASES.items():
        globals()[f"test_{_name}__{_case}"] = _make_test(_name, *_spec)
