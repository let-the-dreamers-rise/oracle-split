"""Independent checks for 20 HydroErr metrics, derived only from the documented formulas.

Expected values are computed here with plain numpy from the formulas written in the
spec pack. Nothing is taken from doctest outputs.
"""
import numpy as np
import pytest

import HydroErr.HydroErr as he

RTOL = 1e-6
ATOL = 1e-12


def _close(actual, expected):
    assert np.isclose(float(actual), float(expected), rtol=RTOL, atol=ATOL), (
        f"actual={actual!r} expected={expected!r}"
    )


# Strictly positive data. "small" values are ~0.04-0.45, "large" values are ~100-5000.
# "mid" values are of order 1-10 (inputs only; their outputs were not used anywhere).
SIM_S = np.array([0.12, 0.30, 0.05, 0.45, 0.21, 0.08])
OBS_S = np.array([0.10, 0.36, 0.04, 0.40, 0.25, 0.09])
SIM_L = np.array([120.0, 850.5, 3300.0, 4999.0, 260.0, 1800.0])
OBS_L = np.array([100.0, 900.0, 3000.0, 4500.0, 300.0, 1750.0])
SIM_M = np.array([5.0, 7.0, 9.0, 2.0, 4.5, 6.7])
OBS_M = np.array([4.7, 6.0, 10.0, 2.5, 4.0, 7.0])


# ---- expected-value helpers, written from the documented formulas ----

def _mle(s, o):  # MLE = (1/n) sum ln(S/O)
    return np.mean(np.log(s / o))


def _male(s, o):  # MALE = (1/n) sum |ln(S/O)|
    return np.mean(np.abs(np.log(s / o)))


def _msle(s, o):  # MSLE = (1/n) sum (ln(S/O))^2
    return np.mean(np.log(s / o) ** 2)


def _acc(s, o):  # ACC = (1/n) sum (S-Sbar)(O-Obar) / (sigma_o sigma_s), population sigma
    sa = s - s.mean()
    oa = o - o.mean()
    return np.mean(sa * oa) / (np.std(o) * np.std(s))


def _mapd(s, o):  # MAPD = 100% * sum|S-O| / sum|O|
    return 100.0 * np.sum(np.abs(s - o)) / np.sum(np.abs(o))


def _h7(s, o):  # H7 = (S-O)/min(O,S)
    return (s - o) / np.minimum(o, s)


def _h8(s, o):  # H8 = (S-O)/max(O,S)
    return (s - o) / np.maximum(o, s)


def _h10(s, o):  # H10 = ln(S/O)
    return np.log(s / o)


def _h1(s, o):  # H1 = (S-O)/O
    return (s - o) / o


def _mean_var(s, o):  # MV = var(ln O) - var(ln S), population variance
    return np.var(np.log(o)) - np.var(np.log(s))


def _rmse(s, o):  # RMSE = sqrt((1/n) sum (S-O)^2)
    return np.sqrt(np.mean((s - o) ** 2))


def _nse(s, o):  # NSE = 1 - sum (S-O)^2 / sum (O-Obar)^2
    return 1.0 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)


def _mape(s, o):  # MAPE = 100% / n * sum |(S-O)/O|
    return 100.0 * np.mean(np.abs((s - o) / o))


def _pearson(s, o):  # R = sum (O-Obar)(S-Sbar) / (sqrt(sum (O-Obar)^2) sqrt(sum (S-Sbar)^2))
    do = o - o.mean()
    ds = s - s.mean()
    return np.sum(do * ds) / (np.sqrt(np.sum(do ** 2)) * np.sqrt(np.sum(ds ** 2)))


# ---- mle ----

def test_mle__formula_small_values():
    # Source: documented formula MLE = (1/n) sum ln(S_i/O_i), data around 0.04-0.45.
    _close(he.mle(SIM_S, OBS_S), _mle(SIM_S, OBS_S))


def test_mle__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.mle(SIM_L, OBS_L), _mle(SIM_L, OBS_L))


def test_mle__identity_perfect_simulation_is_zero():
    # Source: identity. If S = O then ln(S/O) = 0 for every element.
    _close(he.mle(OBS_L, OBS_L), 0.0)


def test_mle__identity_constant_ratio_gives_log_ratio():
    # Source: identity from formula. If S = 2*O then every ln(S/O) = ln 2.
    _close(he.mle(2.0 * OBS_M, OBS_M), np.log(2.0))


def test_mle__identity_swapping_arguments_negates():
    # Source: identity from formula. Swapping S and O negates ln(S/O) elementwise.
    _close(he.mle(OBS_S, SIM_S), -_mle(SIM_S, OBS_S))


# ---- male ----

def test_male__formula_small_values():
    # Source: documented formula MALE = (1/n) sum |ln(S_i/O_i)|, small data.
    _close(he.male(SIM_S, OBS_S), _male(SIM_S, OBS_S))


def test_male__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.male(SIM_L, OBS_L), _male(SIM_L, OBS_L))


def test_male__range_nonnegative_and_zero_when_perfect():
    # Source: documented range 0 <= MALE. Identity: perfect simulation gives 0.
    assert he.male(SIM_S, OBS_S) >= 0.0
    _close(he.male(OBS_L, OBS_L), 0.0)


def test_male__identity_constant_ratio_and_symmetry():
    # Source: identity from formula. S = 0.5*O gives |ln 0.5|. Swapping S and O leaves MALE unchanged.
    _close(he.male(0.5 * OBS_M, OBS_M), abs(np.log(0.5)))
    _close(he.male(OBS_S, SIM_S), _male(SIM_S, OBS_S))


# ---- msle ----

def test_msle__formula_small_values():
    # Source: documented formula MSLE = (1/n) sum (ln(S_i/O_i))^2, small data.
    _close(he.msle(SIM_S, OBS_S), _msle(SIM_S, OBS_S))


def test_msle__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.msle(SIM_L, OBS_L), _msle(SIM_L, OBS_L))


def test_msle__range_nonnegative_and_zero_when_perfect():
    # Source: documented range 0 <= MSLE. Identity: perfect simulation gives 0.
    assert he.msle(SIM_L, OBS_L) >= 0.0
    _close(he.msle(OBS_M, OBS_M), 0.0)


def test_msle__identity_constant_ratio_is_squared_log():
    # Source: identity from formula. S = 2*O gives (ln 2)^2 for each element.
    _close(he.msle(2.0 * OBS_M, OBS_M), np.log(2.0) ** 2)


# ---- acc ----

def test_acc__formula_small_values():
    # Source: documented formula ACC = (1/n) sum (S-Sbar)(O-Obar) / (sigma_o sigma_s).
    _close(he.acc(SIM_S, OBS_S), _acc(SIM_S, OBS_S))


def test_acc__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.acc(SIM_L, OBS_L), _acc(SIM_L, OBS_L))


def test_acc__identity_positive_affine_gives_one():
    # Source: documented range (1 = perfect correlation) and identity.
    # S = 3*O + 5 has perfectly correlated anomalies.
    _close(he.acc(3.0 * OBS_M + 5.0, OBS_M), 1.0)


def test_acc__range_perfect_negative_gives_minus_one():
    # Source: documented range -1 <= ACC <= 1; S = -O gives exact anti-correlation.
    _close(he.acc(-OBS_M, OBS_M), -1.0)
    assert -1.0 - 1e-12 <= he.acc(SIM_L, OBS_L) <= 1.0 + 1e-12


# ---- mapd ----

def test_mapd__formula_small_values():
    # Source: documented formula MAPD = 100% * sum|S-O| / sum|O|, small data.
    _close(he.mapd(SIM_S, OBS_S), _mapd(SIM_S, OBS_S))


def test_mapd__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.mapd(SIM_L, OBS_L), _mapd(SIM_L, OBS_L))


def test_mapd__identity_perfect_is_zero_and_double_gives_100():
    # Source: identity. S = O gives 0. S = 2*O gives sum|O| / sum|O| = 1, times 100%.
    _close(he.mapd(OBS_L, OBS_L), 0.0)
    _close(he.mapd(2.0 * OBS_M, OBS_M), 100.0)


# ---- h7_mhe ----

def test_h7_mhe__formula_small_values():
    # Source: documented formula H7 = (S-O)/min(O,S), mean over n. Small data.
    _close(he.h7_mhe(SIM_S, OBS_S), np.mean(_h7(SIM_S, OBS_S)))


def test_h7_mhe__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.h7_mhe(SIM_L, OBS_L), np.mean(_h7(SIM_L, OBS_L)))


def test_h7_mhe__identity_perfect_and_doubling():
    # Source: identity. S = O gives 0. S = 2*O gives min(O,2O)=O, so H7 = 1 for each element.
    _close(he.h7_mhe(OBS_M, OBS_M), 0.0)
    _close(he.h7_mhe(2.0 * OBS_M, OBS_M), 1.0)


# ---- h7_mahe ----

def test_h7_mahe__formula_small_values():
    # Source: documented formula, mean of |H7|. Small data.
    _close(he.h7_mahe(SIM_S, OBS_S), np.mean(np.abs(_h7(SIM_S, OBS_S))))


def test_h7_mahe__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.h7_mahe(SIM_L, OBS_L), np.mean(np.abs(_h7(SIM_L, OBS_L))))


def test_h7_mahe__identity_halving_and_perfect():
    # Source: identity. S = 0.5*O: H7 = -0.5*O / (0.5*O) = -1 for each element, so |H7| = 1.
    # S = O gives 0.
    _close(he.h7_mahe(0.5 * OBS_M, OBS_M), 1.0)
    _close(he.h7_mahe(OBS_M, OBS_M), 0.0)


# ---- h7_rmshe ----

def test_h7_rmshe__formula_small_values():
    # Source: documented formula sqrt((1/n) sum H7^2). Small data.
    _close(he.h7_rmshe(SIM_S, OBS_S), np.sqrt(np.mean(_h7(SIM_S, OBS_S) ** 2)))


def test_h7_rmshe__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.h7_rmshe(SIM_L, OBS_L), np.sqrt(np.mean(_h7(SIM_L, OBS_L) ** 2)))


def test_h7_rmshe__identity_perfect_and_doubling():
    # Source: identity. S = O gives 0. S = 2*O gives H7 = 1, so the root mean square is 1.
    _close(he.h7_rmshe(OBS_L, OBS_L), 0.0)
    _close(he.h7_rmshe(2.0 * OBS_M, OBS_M), 1.0)


# ---- h8_mhe ----

def test_h8_mhe__formula_small_values():
    # Source: documented formula H8 = (S-O)/max(O,S), mean over n. Small data.
    _close(he.h8_mhe(SIM_S, OBS_S), np.mean(_h8(SIM_S, OBS_S)))


def test_h8_mhe__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.h8_mhe(SIM_L, OBS_L), np.mean(_h8(SIM_L, OBS_L)))


def test_h8_mhe__identity_perfect_and_doubling():
    # Source: identity. S = O gives 0. S = 2*O gives max = 2O, so H8 = O/2O = 0.5.
    _close(he.h8_mhe(OBS_M, OBS_M), 0.0)
    _close(he.h8_mhe(2.0 * OBS_M, OBS_M), 0.5)


# ---- h8_mahe ----

def test_h8_mahe__formula_small_values():
    # Source: documented formula, mean of |H8|. Small data.
    _close(he.h8_mahe(SIM_S, OBS_S), np.mean(np.abs(_h8(SIM_S, OBS_S))))


def test_h8_mahe__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.h8_mahe(SIM_L, OBS_L), np.mean(np.abs(_h8(SIM_L, OBS_L))))


def test_h8_mahe__identity_halving_gives_minus_one_half():
    # Source: identity. S = 0.5*O: H8 = -0.5*O / O = -0.5, so |H8| = 0.5.
    _close(he.h8_mahe(0.5 * OBS_M, OBS_M), 0.5)


# ---- h8_rmshe ----

def test_h8_rmshe__formula_small_values():
    # Source: documented formula sqrt((1/n) sum H8^2). Small data.
    _close(he.h8_rmshe(SIM_S, OBS_S), np.sqrt(np.mean(_h8(SIM_S, OBS_S) ** 2)))


def test_h8_rmshe__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.h8_rmshe(SIM_L, OBS_L), np.sqrt(np.mean(_h8(SIM_L, OBS_L) ** 2)))


def test_h8_rmshe__identity_perfect_and_doubling():
    # Source: identity. S = O gives 0. S = 2*O gives H8 = 0.5, so the root mean square is 0.5.
    _close(he.h8_rmshe(OBS_L, OBS_L), 0.0)
    _close(he.h8_rmshe(2.0 * OBS_M, OBS_M), 0.5)


# ---- h10_mhe ----

def test_h10_mhe__formula_small_values():
    # Source: documented formula H10 = ln(S/O), mean over n. Small data.
    _close(he.h10_mhe(SIM_S, OBS_S), np.mean(_h10(SIM_S, OBS_S)))


def test_h10_mhe__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.h10_mhe(SIM_L, OBS_L), np.mean(_h10(SIM_L, OBS_L)))


def test_h10_mhe__identity_constant_ratio_and_perfect():
    # Source: identity. S = O gives 0. S = 2*O gives ln 2 for each element.
    _close(he.h10_mhe(OBS_L, OBS_L), 0.0)
    _close(he.h10_mhe(2.0 * OBS_M, OBS_M), np.log(2.0))


# ---- h10_mahe ----

def test_h10_mahe__formula_small_values():
    # Source: documented formula, mean of |ln(S/O)|. Small data.
    _close(he.h10_mahe(SIM_S, OBS_S), np.mean(np.abs(_h10(SIM_S, OBS_S))))


def test_h10_mahe__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.h10_mahe(SIM_L, OBS_L), np.mean(np.abs(_h10(SIM_L, OBS_L))))


def test_h10_mahe__identity_halving_gives_abs_log_half():
    # Source: identity. S = 0.5*O gives |ln 0.5| for each element.
    _close(he.h10_mahe(0.5 * OBS_M, OBS_M), abs(np.log(0.5)))


# ---- h10_rmshe ----

def test_h10_rmshe__formula_small_values():
    # Source: documented formula sqrt((1/n) sum H10^2). Small data.
    _close(he.h10_rmshe(SIM_S, OBS_S), np.sqrt(np.mean(_h10(SIM_S, OBS_S) ** 2)))


def test_h10_rmshe__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.h10_rmshe(SIM_L, OBS_L), np.sqrt(np.mean(_h10(SIM_L, OBS_L) ** 2)))


def test_h10_rmshe__identity_constant_ratio():
    # Source: identity. S = 2*O gives H10 = ln 2 everywhere, so the root mean square is ln 2.
    _close(he.h10_rmshe(2.0 * OBS_M, OBS_M), np.log(2.0))
    _close(he.h10_rmshe(OBS_L, OBS_L), 0.0)


# ---- mean_var ----

def test_mean_var__formula_small_values():
    # Source: documented formula MV = var(ln O) - var(ln S), population variance. Small data.
    _close(he.mean_var(SIM_S, OBS_S), _mean_var(SIM_S, OBS_S))


def test_mean_var__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.mean_var(SIM_L, OBS_L), _mean_var(SIM_L, OBS_L))


def test_mean_var__identity_common_scale_gives_zero():
    # Source: identity from formula. S = 3*O has the same log-spread as O, so MV = 0.
    _close(he.mean_var(3.0 * OBS_L, OBS_L), 0.0)


def test_mean_var__identity_swapping_arguments_negates():
    # Source: identity from formula. Swapping S and O flips the sign of MV.
    _close(he.mean_var(OBS_S, SIM_S), -_mean_var(SIM_S, OBS_S))


# ---- rmse ----

def test_rmse__formula_small_values():
    # Source: documented formula RMSE = (1/n sum (S-O)^2)^(1/2). Small data.
    _close(he.rmse(SIM_S, OBS_S), _rmse(SIM_S, OBS_S))


def test_rmse__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.rmse(SIM_L, OBS_L), _rmse(SIM_L, OBS_L))


def test_rmse__identity_constant_offset_and_perfect():
    # Source: identity. S = O + 2 gives every residual 2, so RMSE = 2. S = O gives 0.
    _close(he.rmse(OBS_M + 2.0, OBS_M), 2.0)
    _close(he.rmse(OBS_L, OBS_L), 0.0)


def test_rmse__range_nonnegative():
    # Source: documented range 0 <= RMSE.
    assert he.rmse(SIM_L, OBS_L) >= 0.0


# ---- nse ----

def test_nse__formula_small_values():
    # Source: documented formula NSE = 1 - sum (S-O)^2 / sum (O-Obar)^2. Small data.
    _close(he.nse(SIM_S, OBS_S), _nse(SIM_S, OBS_S))


def test_nse__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.nse(SIM_L, OBS_L), _nse(SIM_L, OBS_L))


def test_nse__identity_perfect_gives_one():
    # Source: documented range (NSE < 1) and identity: S = O gives numerator 0, so NSE = 1.
    _close(he.nse(OBS_L, OBS_L), 1.0)


def test_nse__identity_constant_offset_and_range_bound():
    # Source: identity from formula. S = O + d gives NSE = 1 - n d^2 / sum (O-Obar)^2.
    # Also documented range NSE < 1 must hold for any non-perfect simulation.
    d = 2.0
    expected = 1.0 - len(OBS_M) * d ** 2 / np.sum((OBS_M - OBS_M.mean()) ** 2)
    _close(he.nse(OBS_M + d, OBS_M), expected)
    assert he.nse(SIM_L, OBS_L) < 1.0


# ---- mape ----

def test_mape__formula_small_values():
    # Source: documented formula MAPE = 100%/n sum |(S-O)/O|. Small data.
    _close(he.mape(SIM_S, OBS_S), _mape(SIM_S, OBS_S))


def test_mape__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.mape(SIM_L, OBS_L), _mape(SIM_L, OBS_L))


def test_mape__identity_perfect_zero_and_doubling_100():
    # Source: documented range (0% indicates perfect) and identity. S = 2*O gives |(O)/O| = 1 -> 100%.
    _close(he.mape(OBS_L, OBS_L), 0.0)
    _close(he.mape(2.0 * OBS_M, OBS_M), 100.0)


def test_mape__range_nonnegative():
    # Source: documented range 0% <= MAPE.
    assert he.mape(SIM_L, OBS_L) >= 0.0


# ---- pearson_r ----

def test_pearson_r__formula_small_values():
    # Source: documented formula for the Pearson coefficient. Small data.
    _close(he.pearson_r(SIM_S, OBS_S), _pearson(SIM_S, OBS_S))


def test_pearson_r__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.pearson_r(SIM_L, OBS_L), _pearson(SIM_L, OBS_L))


def test_pearson_r__identity_positive_affine_gives_one():
    # Source: documented range (1 = perfect positive correlation). S = 3*O + 5 gives r = 1.
    _close(he.pearson_r(3.0 * OBS_M + 5.0, OBS_M), 1.0)


def test_pearson_r__range_perfect_negative_gives_minus_one():
    # Source: documented range -1 <= R <= 1. S = -O gives r = -1.
    _close(he.pearson_r(-OBS_M, OBS_M), -1.0)
    assert -1.0 - 1e-12 <= he.pearson_r(SIM_L, OBS_L) <= 1.0 + 1e-12


# ---- h1_mhe ----

def test_h1_mhe__formula_small_values():
    # Source: documented formula H1 = (S-O)/O, mean over n. Small data.
    _close(he.h1_mhe(SIM_S, OBS_S), np.mean(_h1(SIM_S, OBS_S)))


def test_h1_mhe__formula_large_values():
    # Source: documented formula, data around 100-5000.
    _close(he.h1_mhe(SIM_L, OBS_L), np.mean(_h1(SIM_L, OBS_L)))


def test_h1_mhe__identity_scaling_and_perfect():
    # Source: identity. S = c*O gives H1 = c - 1 for each element. S = O gives 0.
    _close(he.h1_mhe(2.0 * OBS_M, OBS_M), 1.0)
    _close(he.h1_mhe(0.5 * OBS_M, OBS_M), -0.5)
    _close(he.h1_mhe(OBS_L, OBS_L), 0.0)
