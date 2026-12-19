"""Spec-blind checks for 20 HydroErr metrics.

Every expected value is derived from the documented formula, the documented
range, or a mathematical identity that follows from the documented formula.
No expected value is taken from the library's own output or doctest examples.
"""
import numpy as np
import pytest

import HydroErr.HydroErr as he

RTOL = 1e-6

# Small-scale data (values around 0.01-0.5), strictly positive, 7 elements.
OBS_S = np.array([0.02, 0.15, 0.31, 0.07, 0.45, 0.11, 0.26])
SIM_S = np.array([0.03, 0.12, 0.35, 0.05, 0.40, 0.14, 0.22])

# Large-scale data (values around 100-5000), strictly positive, 7 elements.
OBS_L = np.array([120.0, 850.0, 4300.0, 2300.0, 510.0, 3100.0, 1750.0])
SIM_L = np.array([150.0, 790.0, 4650.0, 2100.0, 560.0, 2800.0, 1900.0])


def close(actual, expected, atol=0.0):
    return bool(np.isclose(float(actual), float(expected), rtol=RTOL, atol=atol))


# --------------------------------------------------------------------------
# Plain-numpy re-derivations of the documented formulas
# --------------------------------------------------------------------------
def exp_mle(s, o):
    # MLE = (1/n) * sum(ln(S_i / O_i))
    return np.sum(np.log(s / o)) / len(s)


def exp_male(s, o):
    # MALE = (1/n) * sum(|ln(S_i / O_i)|)
    return np.sum(np.abs(np.log(s / o))) / len(s)


def exp_msle(s, o):
    # MSLE = (1/n) * sum(ln(S_i / O_i)^2)
    return np.sum(np.log(s / o) ** 2) / len(s)


def exp_acc(s, o):
    # ACC = (1/n) * sum((S_i-Sbar)(O_i-Obar)) / (sigma_o * sigma_s)
    # sigma taken as the population standard deviation (divide by n): this is
    # the only reading under which the documented bounds -1 and 1 are attained.
    n = len(s)
    sig_s = np.sqrt(np.sum((s - s.mean()) ** 2) / n)
    sig_o = np.sqrt(np.sum((o - o.mean()) ** 2) / n)
    return np.sum((s - s.mean()) * (o - o.mean())) / n / (sig_o * sig_s)


def exp_mapd(s, o):
    # MAPD = 100% * sum(|S_i-O_i|) / sum(|O_i|), reported in percent units
    return 100.0 * np.sum(np.abs(s - o)) / np.sum(np.abs(o))


def h7(s, o):
    return (s - o) / np.minimum(o, s)


def h8(s, o):
    return (s - o) / np.maximum(o, s)


def h10(s, o):
    return np.log(s / o)


def h1(s, o):
    return (s - o) / o


def mean_h(h):
    return np.sum(h) / len(h)


def mean_abs_h(h):
    return np.sum(np.abs(h)) / len(h)


def rms_h(h):
    return np.sqrt(np.sum(h ** 2) / len(h))


def pop_var(x):
    return np.sum((x - np.sum(x) / len(x)) ** 2) / len(x)


def exp_mean_var(s, o):
    # MV = var(ln(O)) - var(ln(S)); "var" read as population variance (ddof=0)
    return pop_var(np.log(o)) - pop_var(np.log(s))


def exp_rmse(s, o):
    # RMSE = sqrt((1/n) * sum((S_i-O_i)^2))
    return np.sqrt(np.sum((s - o) ** 2) / len(s))


def exp_nse(s, o):
    # NSE = 1 - sum((S_i-O_i)^2) / sum((O_i-Obar)^2)
    return 1.0 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)


def exp_mape(s, o):
    # MAPE = (100%/n) * sum(|(S_i-O_i)/O_i|), reported in percent units
    return 100.0 / len(s) * np.sum(np.abs((s - o) / o))


def exp_pearson_r(s, o):
    # R = sum((O-Obar)(S-Sbar)) / (sqrt(sum((O-Obar)^2)) * sqrt(sum((S-Sbar)^2)))
    do = o - o.mean()
    ds = s - s.mean()
    return np.sum(do * ds) / (np.sqrt(np.sum(do ** 2)) * np.sqrt(np.sum(ds ** 2)))


# ==========================================================================
# mle
# ==========================================================================
def test_mle__formula_small_values():
    # documented formula
    assert close(he.mle(SIM_S, OBS_S), exp_mle(SIM_S, OBS_S))


def test_mle__formula_large_values():
    # documented formula
    assert close(he.mle(SIM_L, OBS_L), exp_mle(SIM_L, OBS_L))


def test_mle__perfect_simulation_is_zero():
    # identity: perfect simulation -> ln(1) = 0 ("closer to zero is better")
    assert close(he.mle(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.mle(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_mle__constant_ratio_gives_log_of_ratio():
    # identity from documented formula: S = k*O -> MLE = ln(k), any data scale
    assert close(he.mle(2.0 * OBS_L, OBS_L), np.log(2.0))
    assert close(he.mle(2.0 * OBS_S, OBS_S), np.log(2.0))


def test_mle__antisymmetric_under_swap():
    # identity from documented formula: ln(O/S) = -ln(S/O)
    assert close(he.mle(OBS_L, SIM_L), -exp_mle(SIM_L, OBS_L))
    assert close(he.mle(OBS_S, SIM_S), -exp_mle(SIM_S, OBS_S))


# ==========================================================================
# male
# ==========================================================================
def test_male__formula_small_values():
    # documented formula
    assert close(he.male(SIM_S, OBS_S), exp_male(SIM_S, OBS_S))


def test_male__formula_large_values():
    # documented formula
    assert close(he.male(SIM_L, OBS_L), exp_male(SIM_L, OBS_L))


def test_male__perfect_simulation_is_zero():
    # identity: perfect simulation; documented range lower bound 0
    assert close(he.male(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.male(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_male__range_non_negative():
    # documented range: 0 <= MALE
    assert float(he.male(SIM_S, OBS_S)) >= 0.0
    assert float(he.male(SIM_L, OBS_L)) >= 0.0


def test_male__constant_ratio_gives_abs_log_of_ratio():
    # identity from documented formula: S = k*O -> MALE = |ln(k)|
    assert close(he.male(0.5 * OBS_L, OBS_L), np.log(2.0))
    assert close(he.male(0.5 * OBS_S, OBS_S), np.log(2.0))


# ==========================================================================
# msle
# ==========================================================================
def test_msle__formula_small_values():
    # documented formula
    assert close(he.msle(SIM_S, OBS_S), exp_msle(SIM_S, OBS_S))


def test_msle__formula_large_values():
    # documented formula
    assert close(he.msle(SIM_L, OBS_L), exp_msle(SIM_L, OBS_L))


def test_msle__perfect_simulation_is_zero():
    # identity: perfect simulation; documented range lower bound 0
    assert close(he.msle(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.msle(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_msle__range_non_negative():
    # documented range: 0 <= MSLE
    assert float(he.msle(SIM_S, OBS_S)) >= 0.0
    assert float(he.msle(SIM_L, OBS_L)) >= 0.0


def test_msle__constant_ratio_gives_squared_log_of_ratio():
    # identity from documented formula: S = k*O -> MSLE = ln(k)^2
    assert close(he.msle(3.0 * OBS_L, OBS_L), np.log(3.0) ** 2)
    assert close(he.msle(3.0 * OBS_S, OBS_S), np.log(3.0) ** 2)


# ==========================================================================
# acc
# ==========================================================================
def test_acc__formula_small_values():
    # documented formula (sigma = population standard deviation)
    assert close(he.acc(SIM_S, OBS_S), exp_acc(SIM_S, OBS_S))


def test_acc__formula_large_values():
    # documented formula (sigma = population standard deviation)
    assert close(he.acc(SIM_L, OBS_L), exp_acc(SIM_L, OBS_L))


def test_acc__perfect_simulation_is_one():
    # identity: perfect simulation -> documented "1 indicates perfect correlation"
    assert close(he.acc(OBS_L.copy(), OBS_L), 1.0)
    assert close(he.acc(OBS_S.copy(), OBS_S), 1.0)


def test_acc__perfect_negative_correlation_is_minus_one():
    # documented range: -1 indicates perfect negative correlation of anomalies.
    # sim = c - obs (kept strictly positive) is perfectly anti-correlated.
    assert close(he.acc(6000.0 - OBS_L, OBS_L), -1.0)
    assert close(he.acc(1.0 - OBS_S, OBS_S), -1.0)


def test_acc__range_bounds():
    # documented range: -1 <= ACC <= 1
    for s, o in ((SIM_S, OBS_S), (SIM_L, OBS_L)):
        v = float(he.acc(s, o))
        assert -1.0 - 1e-12 <= v <= 1.0 + 1e-12


def test_acc__invariant_to_positive_affine_rescaling_of_sim():
    # identity from documented formula: anomalies and sigma scale together,
    # so sim -> a*sim + b (a > 0) leaves ACC unchanged
    assert close(he.acc(3.0 * SIM_L + 40.0, OBS_L), exp_acc(SIM_L, OBS_L))
    assert close(he.acc(3.0 * SIM_S + 0.2, OBS_S), exp_acc(SIM_S, OBS_S))


# ==========================================================================
# mapd
# ==========================================================================
def test_mapd__formula_small_values():
    # documented formula (with the documented 100% factor, i.e. percent units)
    assert close(he.mapd(SIM_S, OBS_S), exp_mapd(SIM_S, OBS_S))


def test_mapd__formula_large_values():
    # documented formula (with the documented 100% factor, i.e. percent units)
    assert close(he.mapd(SIM_L, OBS_L), exp_mapd(SIM_L, OBS_L))


def test_mapd__perfect_simulation_is_zero():
    # identity: perfect simulation -> numerator sum(|S-O|) = 0
    assert close(he.mapd(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.mapd(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_mapd__ten_percent_overestimate_gives_ten():
    # identity from documented formula: S = 1.1*O -> 100% * 0.1 = 10 (percent)
    assert close(he.mapd(1.1 * OBS_L, OBS_L), 10.0)
    assert close(he.mapd(1.1 * OBS_S, OBS_S), 10.0)


def test_mapd__invariant_to_common_rescaling():
    # identity from documented formula: ratio of sums is unit-free, so scaling
    # both series by the same factor does not change the value (holds whatever
    # the percent convention)
    assert close(he.mapd(1000.0 * SIM_S, 1000.0 * OBS_S), he.mapd(SIM_S, OBS_S))


# ==========================================================================
# h7_mhe / h7_mahe / h7_rmshe
# ==========================================================================
def test_h7_mhe__formula_small_values():
    # documented formula: mean of (S-O)/min(O,S)
    assert close(he.h7_mhe(SIM_S, OBS_S), mean_h(h7(SIM_S, OBS_S)))


def test_h7_mhe__formula_large_values():
    # documented formula: mean of (S-O)/min(O,S)
    assert close(he.h7_mhe(SIM_L, OBS_L), mean_h(h7(SIM_L, OBS_L)))


def test_h7_mhe__perfect_simulation_is_zero():
    # identity: perfect simulation -> S-O = 0
    assert close(he.h7_mhe(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.h7_mhe(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_h7_mhe__doubling_and_halving():
    # identity from documented formula: S = 2*O -> (2O-O)/O = 1;
    # S = O/2 -> (O/2-O)/(O/2) = -1
    assert close(he.h7_mhe(2.0 * OBS_L, OBS_L), 1.0)
    assert close(he.h7_mhe(0.5 * OBS_L, OBS_L), -1.0)
    assert close(he.h7_mhe(2.0 * OBS_S, OBS_S), 1.0)
    assert close(he.h7_mhe(0.5 * OBS_S, OBS_S), -1.0)


def test_h7_mahe__formula_small_values():
    # documented formula: mean of |(S-O)/min(O,S)|
    assert close(he.h7_mahe(SIM_S, OBS_S), mean_abs_h(h7(SIM_S, OBS_S)))


def test_h7_mahe__formula_large_values():
    # documented formula: mean of |(S-O)/min(O,S)|
    assert close(he.h7_mahe(SIM_L, OBS_L), mean_abs_h(h7(SIM_L, OBS_L)))


def test_h7_mahe__perfect_simulation_is_zero():
    # identity: perfect simulation
    assert close(he.h7_mahe(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.h7_mahe(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_h7_mahe__symmetric_under_swap():
    # identity from documented formula: swapping S and O only flips the sign
    # of H7 (min is symmetric), so the mean absolute value is unchanged
    assert close(he.h7_mahe(OBS_L, SIM_L), mean_abs_h(h7(SIM_L, OBS_L)))
    assert close(he.h7_mahe(OBS_S, SIM_S), mean_abs_h(h7(SIM_S, OBS_S)))


def test_h7_rmshe__formula_small_values():
    # documented formula: sqrt(mean(H7^2))
    assert close(he.h7_rmshe(SIM_S, OBS_S), rms_h(h7(SIM_S, OBS_S)))


def test_h7_rmshe__formula_large_values():
    # documented formula: sqrt(mean(H7^2))
    assert close(he.h7_rmshe(SIM_L, OBS_L), rms_h(h7(SIM_L, OBS_L)))


def test_h7_rmshe__perfect_simulation_is_zero():
    # identity: perfect simulation
    assert close(he.h7_rmshe(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.h7_rmshe(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_h7_rmshe__not_smaller_than_mean_absolute():
    # identity: root mean square >= mean absolute value of the same H terms
    assert float(he.h7_rmshe(SIM_L, OBS_L)) >= mean_abs_h(h7(SIM_L, OBS_L)) * (1 - 1e-9)
    assert float(he.h7_rmshe(SIM_S, OBS_S)) >= mean_abs_h(h7(SIM_S, OBS_S)) * (1 - 1e-9)


# ==========================================================================
# h8_mhe / h8_mahe / h8_rmshe
# ==========================================================================
def test_h8_mhe__formula_small_values():
    # documented formula: mean of (S-O)/max(O,S)
    assert close(he.h8_mhe(SIM_S, OBS_S), mean_h(h8(SIM_S, OBS_S)))


def test_h8_mhe__formula_large_values():
    # documented formula: mean of (S-O)/max(O,S)
    assert close(he.h8_mhe(SIM_L, OBS_L), mean_h(h8(SIM_L, OBS_L)))


def test_h8_mhe__perfect_simulation_is_zero():
    # identity: perfect simulation
    assert close(he.h8_mhe(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.h8_mhe(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_h8_mhe__doubling_and_halving():
    # identity from documented formula: S = 2*O -> (2O-O)/(2O) = 0.5;
    # S = O/2 -> (O/2-O)/O = -0.5
    assert close(he.h8_mhe(2.0 * OBS_L, OBS_L), 0.5)
    assert close(he.h8_mhe(0.5 * OBS_L, OBS_L), -0.5)
    assert close(he.h8_mhe(2.0 * OBS_S, OBS_S), 0.5)
    assert close(he.h8_mhe(0.5 * OBS_S, OBS_S), -0.5)


def test_h8_mahe__formula_small_values():
    # documented formula: mean of |(S-O)/max(O,S)|
    assert close(he.h8_mahe(SIM_S, OBS_S), mean_abs_h(h8(SIM_S, OBS_S)))


def test_h8_mahe__formula_large_values():
    # documented formula: mean of |(S-O)/max(O,S)|
    assert close(he.h8_mahe(SIM_L, OBS_L), mean_abs_h(h8(SIM_L, OBS_L)))


def test_h8_mahe__perfect_simulation_is_zero():
    # identity: perfect simulation
    assert close(he.h8_mahe(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.h8_mahe(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_h8_mahe__bounded_by_one_for_positive_data():
    # identity from documented formula: for positive data |S-O| < max(O,S),
    # so every |H8| < 1 and so is their mean
    assert 0.0 <= float(he.h8_mahe(SIM_L, OBS_L)) < 1.0
    assert 0.0 <= float(he.h8_mahe(SIM_S, OBS_S)) < 1.0
    assert 0.0 <= float(he.h8_mahe(40.0 * OBS_L, OBS_L)) < 1.0


def test_h8_rmshe__formula_small_values():
    # documented formula: sqrt(mean(H8^2))
    assert close(he.h8_rmshe(SIM_S, OBS_S), rms_h(h8(SIM_S, OBS_S)))


def test_h8_rmshe__formula_large_values():
    # documented formula: sqrt(mean(H8^2))
    assert close(he.h8_rmshe(SIM_L, OBS_L), rms_h(h8(SIM_L, OBS_L)))


def test_h8_rmshe__perfect_simulation_is_zero():
    # identity: perfect simulation
    assert close(he.h8_rmshe(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.h8_rmshe(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_h8_rmshe__constant_ratio():
    # identity from documented formula: S = 4*O -> every H8 = 3/4 -> RMS = 0.75
    assert close(he.h8_rmshe(4.0 * OBS_L, OBS_L), 0.75)
    assert close(he.h8_rmshe(4.0 * OBS_S, OBS_S), 0.75)


# ==========================================================================
# h10_mhe / h10_mahe / h10_rmshe
# ==========================================================================
def test_h10_mhe__formula_small_values():
    # documented formula: mean of ln(S/O)
    assert close(he.h10_mhe(SIM_S, OBS_S), mean_h(h10(SIM_S, OBS_S)))


def test_h10_mhe__formula_large_values():
    # documented formula: mean of ln(S/O)
    assert close(he.h10_mhe(SIM_L, OBS_L), mean_h(h10(SIM_L, OBS_L)))


def test_h10_mhe__perfect_simulation_is_zero():
    # identity: perfect simulation -> ln(1) = 0
    assert close(he.h10_mhe(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.h10_mhe(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_h10_mhe__constant_ratio_e_gives_one():
    # identity from documented formula: S = e*O -> ln(e) = 1, any data scale
    assert close(he.h10_mhe(np.e * OBS_L, OBS_L), 1.0)
    assert close(he.h10_mhe(np.e * OBS_S, OBS_S), 1.0)


def test_h10_mahe__formula_small_values():
    # documented formula: mean of |ln(S/O)|
    assert close(he.h10_mahe(SIM_S, OBS_S), mean_abs_h(h10(SIM_S, OBS_S)))


def test_h10_mahe__formula_large_values():
    # documented formula: mean of |ln(S/O)|
    assert close(he.h10_mahe(SIM_L, OBS_L), mean_abs_h(h10(SIM_L, OBS_L)))


def test_h10_mahe__perfect_simulation_is_zero():
    # identity: perfect simulation
    assert close(he.h10_mahe(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.h10_mahe(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_h10_mahe__symmetric_under_swap():
    # identity from documented formula: |ln(O/S)| = |ln(S/O)|
    assert close(he.h10_mahe(OBS_L, SIM_L), mean_abs_h(h10(SIM_L, OBS_L)))
    assert close(he.h10_mahe(OBS_S, SIM_S), mean_abs_h(h10(SIM_S, OBS_S)))


def test_h10_rmshe__formula_small_values():
    # documented formula: sqrt(mean(ln(S/O)^2))
    assert close(he.h10_rmshe(SIM_S, OBS_S), rms_h(h10(SIM_S, OBS_S)))


def test_h10_rmshe__formula_large_values():
    # documented formula: sqrt(mean(ln(S/O)^2))
    assert close(he.h10_rmshe(SIM_L, OBS_L), rms_h(h10(SIM_L, OBS_L)))


def test_h10_rmshe__perfect_simulation_is_zero():
    # identity: perfect simulation
    assert close(he.h10_rmshe(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.h10_rmshe(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_h10_rmshe__constant_ratio_gives_abs_log_of_ratio():
    # identity from documented formula: S = O/e -> every H10 = -1 -> RMS = 1
    assert close(he.h10_rmshe(OBS_L / np.e, OBS_L), 1.0)
    assert close(he.h10_rmshe(OBS_S / np.e, OBS_S), 1.0)


# ==========================================================================
# mean_var
# ==========================================================================
def test_mean_var__formula_small_values():
    # documented formula: var(ln(O)) - var(ln(S)), var = population variance
    assert close(he.mean_var(SIM_S, OBS_S), exp_mean_var(SIM_S, OBS_S))


def test_mean_var__formula_large_values():
    # documented formula: var(ln(O)) - var(ln(S)), var = population variance
    assert close(he.mean_var(SIM_L, OBS_L), exp_mean_var(SIM_L, OBS_L))


def test_mean_var__perfect_simulation_is_zero():
    # identity: perfect simulation -> identical variances cancel
    assert close(he.mean_var(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.mean_var(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_mean_var__antisymmetric_under_swap():
    # identity from documented formula: swapping S and O flips the sign
    # (holds for any variance normalisation)
    a = float(he.mean_var(SIM_L, OBS_L))
    b = float(he.mean_var(OBS_L, SIM_L))
    assert close(a, -b)
    c = float(he.mean_var(SIM_S, OBS_S))
    d = float(he.mean_var(OBS_S, SIM_S))
    assert close(c, -d)


def test_mean_var__sign_follows_observed_minus_simulated():
    # identity from documented formula: order is var(ln O) - var(ln S).
    # sim = sqrt(obs * c) halves the log-spread, so var(ln S) = var(ln O)/4 and
    # MV = 0.75 * var(ln O) > 0 (the 0.75 factor holds for any normalisation
    # only as a ratio, so compare against the population-variance value).
    sim = np.sqrt(OBS_L * 1000.0)
    assert float(he.mean_var(sim, OBS_L)) > 0.0
    assert close(he.mean_var(sim, OBS_L), 0.75 * pop_var(np.log(OBS_L)))
    sim_s = np.sqrt(OBS_S * 0.1)
    assert float(he.mean_var(sim_s, OBS_S)) > 0.0
    assert close(he.mean_var(sim_s, OBS_S), 0.75 * pop_var(np.log(OBS_S)))


def test_mean_var__invariant_to_rescaling_either_series():
    # identity from documented formula: ln(k*x) = ln(k) + ln(x) and variance
    # ignores a constant shift, so scaling sim and/or obs changes nothing
    assert close(he.mean_var(7.0 * SIM_S, 300.0 * OBS_S), exp_mean_var(SIM_S, OBS_S))
    assert close(he.mean_var(0.001 * SIM_L, 0.02 * OBS_L), exp_mean_var(SIM_L, OBS_L))


# ==========================================================================
# rmse
# ==========================================================================
def test_rmse__formula_small_values():
    # documented formula
    assert close(he.rmse(SIM_S, OBS_S), exp_rmse(SIM_S, OBS_S))


def test_rmse__formula_large_values():
    # documented formula
    assert close(he.rmse(SIM_L, OBS_L), exp_rmse(SIM_L, OBS_L))


def test_rmse__perfect_simulation_is_zero():
    # identity: perfect simulation; documented range lower bound 0
    assert close(he.rmse(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.rmse(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_rmse__range_non_negative():
    # documented range: 0 <= RMSE
    assert float(he.rmse(SIM_S, OBS_S)) >= 0.0
    assert float(he.rmse(SIM_L, OBS_L)) >= 0.0


def test_rmse__constant_offset_gives_offset():
    # identity from documented formula: S = O + c -> RMSE = |c|
    assert close(he.rmse(OBS_L + 25.0, OBS_L), 25.0)
    assert close(he.rmse(OBS_S + 0.05, OBS_S), 0.05)


def test_rmse__scales_linearly_with_data_units():
    # identity from documented formula: RMSE(k*S, k*O) = k * RMSE(S, O)
    assert close(he.rmse(1000.0 * SIM_S, 1000.0 * OBS_S), 1000.0 * exp_rmse(SIM_S, OBS_S))


# ==========================================================================
# nse
# ==========================================================================
def test_nse__formula_small_values():
    # documented formula
    assert close(he.nse(SIM_S, OBS_S), exp_nse(SIM_S, OBS_S))


def test_nse__formula_large_values():
    # documented formula
    assert close(he.nse(SIM_L, OBS_L), exp_nse(SIM_L, OBS_L))


def test_nse__perfect_simulation_is_one():
    # identity: perfect simulation -> numerator 0 -> NSE = 1 (documented upper end)
    assert close(he.nse(OBS_L.copy(), OBS_L), 1.0)
    assert close(he.nse(OBS_S.copy(), OBS_S), 1.0)


def test_nse__mean_of_observed_as_simulation_is_zero():
    # identity from documented formula: S_i = mean(O) -> ratio = 1 -> NSE = 0
    # (the "naive prediction" benchmark named in the documented notes)
    assert close(he.nse(np.full_like(OBS_L, OBS_L.mean()), OBS_L), 0.0, atol=1e-9)
    assert close(he.nse(np.full_like(OBS_S, OBS_S.mean()), OBS_S), 0.0, atol=1e-9)


def test_nse__range_upper_bound():
    # documented range: NSE never exceeds 1
    assert float(he.nse(SIM_S, OBS_S)) <= 1.0
    assert float(he.nse(SIM_L, OBS_L)) <= 1.0
    assert float(he.nse(5.0 * OBS_L, OBS_L)) <= 1.0


def test_nse__invariant_to_common_rescaling():
    # identity from documented formula: ratio of sums of squares is unit-free
    assert close(he.nse(1000.0 * SIM_S, 1000.0 * OBS_S), exp_nse(SIM_S, OBS_S))


# ==========================================================================
# mape
# ==========================================================================
def test_mape__formula_small_values():
    # documented formula (percent units, factor 100)
    assert close(he.mape(SIM_S, OBS_S), exp_mape(SIM_S, OBS_S))


def test_mape__formula_large_values():
    # documented formula (percent units, factor 100)
    assert close(he.mape(SIM_L, OBS_L), exp_mape(SIM_L, OBS_L))


def test_mape__perfect_simulation_is_zero():
    # identity: perfect simulation; documented "0% indicates perfect"
    assert close(he.mape(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.mape(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_mape__range_non_negative():
    # documented range: 0% <= MAPE
    assert float(he.mape(SIM_S, OBS_S)) >= 0.0
    assert float(he.mape(SIM_L, OBS_L)) >= 0.0


def test_mape__ten_percent_overestimate_gives_ten():
    # identity from documented formula: S = 1.1*O -> (100/n) * n * 0.1 = 10
    assert close(he.mape(1.1 * OBS_L, OBS_L), 10.0)
    assert close(he.mape(1.1 * OBS_S, OBS_S), 10.0)


# ==========================================================================
# pearson_r
# ==========================================================================
def test_pearson_r__formula_small_values():
    # documented formula
    assert close(he.pearson_r(SIM_S, OBS_S), exp_pearson_r(SIM_S, OBS_S))


def test_pearson_r__formula_large_values():
    # documented formula
    assert close(he.pearson_r(SIM_L, OBS_L), exp_pearson_r(SIM_L, OBS_L))


def test_pearson_r__perfect_simulation_is_one():
    # identity: perfect simulation -> documented "1 indicates perfect positive correlation"
    assert close(he.pearson_r(OBS_L.copy(), OBS_L), 1.0)
    assert close(he.pearson_r(OBS_S.copy(), OBS_S), 1.0)


def test_pearson_r__perfect_negative_correlation_is_minus_one():
    # documented range: -1 indicates perfect negative correlation
    assert close(he.pearson_r(6000.0 - OBS_L, OBS_L), -1.0)
    assert close(he.pearson_r(1.0 - OBS_S, OBS_S), -1.0)


def test_pearson_r__range_bounds():
    # documented range: -1 <= R <= 1
    for s, o in ((SIM_S, OBS_S), (SIM_L, OBS_L)):
        v = float(he.pearson_r(s, o))
        assert -1.0 - 1e-12 <= v <= 1.0 + 1e-12


def test_pearson_r__symmetric_and_affine_invariant():
    # identity from documented formula: symmetric in S and O, and unchanged by
    # a positive affine transform of either series
    assert close(he.pearson_r(OBS_L, SIM_L), exp_pearson_r(SIM_L, OBS_L))
    assert close(he.pearson_r(0.002 * SIM_L + 0.01, OBS_L), exp_pearson_r(SIM_L, OBS_L))
    assert close(he.pearson_r(500.0 * SIM_S + 100.0, OBS_S), exp_pearson_r(SIM_S, OBS_S))


# ==========================================================================
# h1_mhe
# ==========================================================================
def test_h1_mhe__formula_small_values():
    # documented formula: mean of (S-O)/O
    assert close(he.h1_mhe(SIM_S, OBS_S), mean_h(h1(SIM_S, OBS_S)))


def test_h1_mhe__formula_large_values():
    # documented formula: mean of (S-O)/O
    assert close(he.h1_mhe(SIM_L, OBS_L), mean_h(h1(SIM_L, OBS_L)))


def test_h1_mhe__perfect_simulation_is_zero():
    # identity: perfect simulation
    assert close(he.h1_mhe(OBS_L.copy(), OBS_L), 0.0, atol=1e-12)
    assert close(he.h1_mhe(OBS_S.copy(), OBS_S), 0.0, atol=1e-12)


def test_h1_mhe__constant_ratio():
    # identity from documented formula: S = k*O -> every H1 = k-1
    assert close(he.h1_mhe(1.25 * OBS_L, OBS_L), 0.25)
    assert close(he.h1_mhe(0.6 * OBS_L, OBS_L), -0.4)
    assert close(he.h1_mhe(1.25 * OBS_S, OBS_S), 0.25)
    assert close(he.h1_mhe(0.6 * OBS_S, OBS_S), -0.4)


def test_h1_mhe__signed_errors_cancel():
    # identity from documented formula: relative errors +r and -r on paired
    # elements cancel in the (signed) mean; 6 elements, 3 up / 3 down by 20%
    obs = np.array([200.0, 950.0, 3300.0, 410.0, 1200.0, 2750.0])
    sim = obs * np.array([1.2, 0.8, 1.2, 0.8, 1.2, 0.8])
    assert close(he.h1_mhe(sim, obs), 0.0, atol=1e-12)
    obs_s = obs / 10000.0
    sim_s = obs_s * np.array([1.2, 0.8, 1.2, 0.8, 1.2, 0.8])
    assert close(he.h1_mhe(sim_s, obs_s), 0.0, atol=1e-12)
