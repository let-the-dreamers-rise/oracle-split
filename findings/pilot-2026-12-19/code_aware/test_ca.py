"""Unit tests for a selection of HydroErr metrics.

Expected values are derived by hand from the formulas in the docstrings, not copied from the
implementation's output. Where the implementation does not follow its own documentation, the
documented behaviour is asserted in a strict ``xfail`` test (so the discrepancy stays visible and
the marker has to be removed once it is resolved), and the remaining tests for that function only
assert properties that hold under either reading.
"""

import warnings

import numpy as np
import pytest

import HydroErr.HydroErr as he

SIM = np.array([5, 7, 9, 2, 4.5, 6.7])
OBS = np.array([4.7, 6, 10, 2.5, 4, 6.8])

# Same six valid pairs as SIM/OBS, preceded by rows that each contain a NaN, an Inf, a zero or a
# negative value in one of the two arrays.
SIM_BAD = np.array([6, np.nan, 100, np.inf, 200, -np.inf, 300, 0, 400, -0.1, *SIM])
OBS_BAD = np.array([np.nan, 100, np.inf, 200, -np.inf, 300, 0, 400, -0.1, 500, *OBS])

LOG_MEAN = [he.mle, he.h10_mhe]
LOG_ABS = [he.male, he.h10_mahe]
LOG_SQUARE = [he.msle, he.h10_rmshe]
H7 = [he.h7_mhe, he.h7_mahe, he.h7_rmshe]
H8 = [he.h8_mhe, he.h8_mahe, he.h8_rmshe]
ALL = [
    he.mle, he.male, he.msle, he.acc, he.mapd,
    he.h7_mhe, he.h7_mahe, he.h7_rmshe,
    he.h8_mhe, he.h8_mahe, he.h8_rmshe,
    he.h10_mhe, he.h10_mahe, he.h10_rmshe,
    he.mean_var, he.rmse, he.nse, he.mape, he.pearson_r, he.h1_mhe,
]  # fmt: skip
# Metrics that are exactly zero when simulated == observed.
ZERO_WHEN_PERFECT = [f for f in ALL if f not in (he.acc, he.nse, he.pearson_r)]


def _quiet(func, *args, **kwargs):
    """Call ``func`` ignoring the UserWarnings emitted when rows are removed/replaced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return func(*args, **kwargs)


def _check_perfect_is_zero(func):
    assert func(OBS, OBS) == pytest.approx(0.0, abs=1e-12)


def _check_bad_rows_removed(func):
    expected = func(SIM, OBS)
    with pytest.warns(UserWarning):
        result = func(SIM_BAD, OBS_BAD, remove_neg=True, remove_zero=True)
    assert result == pytest.approx(expected, rel=1e-12)


def _check_validation(func):
    with pytest.raises(ValueError, match="same size"):
        func(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="simulated array is not one dimensional"):
        func(np.ones((2, 2)), np.ones(4))
    with pytest.raises(ValueError, match="observed array is not one dimensional"):
        func(np.ones(4), np.ones((2, 2)))


def _check_inputs_not_mutated(func):
    sim = np.array([1.0, np.nan, 3.0, 5.0, 2.0])
    obs = np.array([2.0, 2.0, np.inf, 4.0, 3.0])
    sim_before, obs_before = sim.copy(), obs.copy()
    _quiet(func, sim, obs)
    _quiet(func, sim, obs, replace_nan=1.0, replace_inf=1.0)
    np.testing.assert_array_equal(sim, sim_before)
    np.testing.assert_array_equal(obs, obs_before)


def _check_accepts_lists(func):
    assert func(SIM.tolist(), OBS.tolist()) == pytest.approx(func(SIM, OBS), rel=1e-12)


# --------------------------------------------------------------------------------------------------
# Behaviour shared by every metric (input treatment), one test function per metric.
# --------------------------------------------------------------------------------------------------


def _make_shared(func):
    name = func.__name__

    def bad_rows():
        _check_bad_rows_removed(func)

    def validation():
        _check_validation(func)

    def not_mutated():
        _check_inputs_not_mutated(func)

    def lists():
        _check_accepts_lists(func)

    out = {
        f"test_{name}__bad_rows_removed_with_warning": bad_rows,
        f"test_{name}__rejects_mismatched_or_non_1d_input": validation,
        f"test_{name}__does_not_mutate_inputs": not_mutated,
        f"test_{name}__accepts_python_lists": lists,
    }
    if func in ZERO_WHEN_PERFECT:

        def perfect():
            _check_perfect_is_zero(func)

        out[f"test_{name}__zero_for_identical_arrays"] = perfect
    return out


for _f in ALL:
    globals().update(_make_shared(_f))
del _f


# --------------------------------------------------------------------------------------------------
# rmse
# --------------------------------------------------------------------------------------------------


def test_rmse__basic():
    # errors 0, 0, -2 -> sqrt(4 / 3)
    assert he.rmse(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0])) == pytest.approx(
        np.sqrt(4 / 3)
    )


def test_rmse__constant_offset_equals_offset():
    assert he.rmse(OBS + 2.5, OBS) == pytest.approx(2.5)
    assert he.rmse(OBS - 2.5, OBS) == pytest.approx(2.5)


def test_rmse__symmetric_and_non_negative():
    assert he.rmse(SIM, OBS) == pytest.approx(he.rmse(OBS, SIM))
    assert he.rmse(SIM, OBS) > 0


def test_rmse__scales_linearly():
    assert he.rmse(3 * SIM, 3 * OBS) == pytest.approx(3 * he.rmse(SIM, OBS))


def test_rmse__not_smaller_than_mean_absolute_error():
    assert he.rmse(SIM, OBS) >= np.mean(np.abs(SIM - OBS))


def test_rmse__integer_input():
    assert he.rmse(np.array([3, 4]), np.array([0, 0])) == pytest.approx(np.sqrt(12.5))


def test_rmse__nan_rows_removed_by_default():
    sim = np.array([1.0, np.nan, 3.0, 9.0])
    obs = np.array([1.0, 2.0, 5.0, np.nan])
    with pytest.warns(UserWarning, match="NaN"):
        result = he.rmse(sim, obs)
    assert result == pytest.approx(np.sqrt(2.0))  # remaining errors: 0, -2


def test_rmse__replace_nan_substitutes_value():
    sim = np.array([1.0, np.nan, 3.0])
    obs = np.array([1.0, 2.0, 5.0])
    with pytest.warns(UserWarning, match="replaced"):
        result = he.rmse(sim, obs, replace_nan=0.0)
    assert result == pytest.approx(np.sqrt(8 / 3))  # errors 0, -2, -2


def test_rmse__inf_rows_removed_by_default():
    sim = np.array([1.0, 2.0, np.inf, 4.0])
    obs = np.array([1.0, 3.0, 3.0, -np.inf])
    with pytest.warns(UserWarning, match="Inf"):
        result = he.rmse(sim, obs)
    assert result == pytest.approx(np.sqrt(0.5))  # remaining errors: 0, -1


def test_rmse__replace_nan_and_replace_inf_together():
    sim = np.array([1.0, np.nan, np.inf])
    obs = np.array([1.0, 2.0, 5.0])
    result = _quiet(he.rmse, sim, obs, replace_nan=0.0, replace_inf=3.0)
    assert result == pytest.approx(np.sqrt(8 / 3))  # errors 0, -2, -2


@pytest.mark.xfail(
    strict=True,
    reason="treat_values only honours replace_inf when replace_nan is also given; "
    "with replace_inf alone the Inf rows are removed instead of replaced",
)
def test_rmse__replace_inf_substitutes_value():
    sim = np.array([1.0, 2.0, np.inf])
    obs = np.array([1.0, 2.0, 5.0])
    result = _quiet(he.rmse, sim, obs, replace_inf=3.0)
    assert result == pytest.approx(np.sqrt(4 / 3))  # errors 0, 0, -2


@pytest.mark.xfail(
    strict=True,
    reason="with replace_nan given and replace_inf left as None, Inf values are overwritten "
    "with None (NaN) instead of the rows being removed as documented",
)
def test_rmse__inf_rows_removed_when_only_replace_nan_given():
    sim = np.array([1.0, 2.0, np.inf])
    obs = np.array([1.0, 3.0, 5.0])
    result = _quiet(he.rmse, sim, obs, replace_nan=0.0)
    assert result == pytest.approx(np.sqrt(0.5))  # remaining errors: 0, -1


def test_rmse__remove_zero_and_remove_neg_are_opt_in():
    sim = np.array([0.0, -1.0, 3.0])
    obs = np.array([2.0, 1.0, 3.0])
    # Kept by default: errors -2, -2, 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert he.rmse(sim, obs) == pytest.approx(np.sqrt(8 / 3))
    with pytest.warns(UserWarning, match="zero"):
        assert he.rmse(sim, obs, remove_zero=True) == pytest.approx(np.sqrt(2.0))
    with pytest.warns(UserWarning, match="negative"):
        assert he.rmse(sim, obs, remove_neg=True) == pytest.approx(np.sqrt(2.0))


def test_rmse__no_warning_for_clean_data():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        he.rmse(SIM, OBS, remove_neg=True, remove_zero=True)


# --------------------------------------------------------------------------------------------------
# nse
# --------------------------------------------------------------------------------------------------


def test_nse__perfect_simulation_is_one():
    assert he.nse(OBS, OBS) == pytest.approx(1.0)


def test_nse__mean_of_observations_is_zero():
    assert he.nse(np.full(OBS.size, OBS.mean()), OBS) == pytest.approx(0.0, abs=1e-12)


def test_nse__basic():
    # sum sq err = 4, sum sq dev of obs = 2 -> 1 - 4/2
    assert he.nse(np.array([1.0, 2.0, 5.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(-1.0)


def test_nse__worse_than_mean_is_negative():
    assert he.nse(OBS + 10, OBS) < 0


def test_nse__not_symmetric():
    sim = np.array([1.0, 2.0, 5.0])
    obs = np.array([1.0, 2.0, 3.0])
    # swapped: sum sq err = 4, sum sq dev of [1, 2, 5] = 26/3
    assert he.nse(obs, sim) == pytest.approx(1 - 12 / 26)


def test_nse__invariant_to_common_affine_transform():
    assert he.nse(2 * SIM + 7, 2 * OBS + 7) == pytest.approx(he.nse(SIM, OBS))


def test_nse__matches_definition_on_sample_data():
    expected = 1 - np.sum((SIM - OBS) ** 2) / np.sum((OBS - OBS.mean()) ** 2)
    assert he.nse(SIM, OBS) == pytest.approx(expected)
    assert he.nse(SIM, OBS) < 1


# --------------------------------------------------------------------------------------------------
# mape / mapd
# --------------------------------------------------------------------------------------------------


def test_mape__basic_is_in_percent():
    # |10/100| and |-20/200| -> 10 % each
    assert he.mape(np.array([110.0, 180.0]), np.array([100.0, 200.0])) == pytest.approx(10.0)


def test_mape__uniform_overestimate():
    assert he.mape(1.25 * OBS, OBS) == pytest.approx(25.0)


def test_mape__errors_do_not_cancel():
    # +50 % and -50 %
    assert he.mape(np.array([3.0, 2.0]), np.array([2.0, 4.0])) == pytest.approx(50.0)


def test_mape__scale_invariant():
    assert he.mape(1000 * SIM, 1000 * OBS) == pytest.approx(he.mape(SIM, OBS))


def test_mape__negative_observations_use_absolute_ratio():
    assert he.mape(np.array([-110.0, 90.0]), np.array([-100.0, 100.0])) == pytest.approx(10.0)


def test_mape__zero_rows_removed_on_request():
    sim = np.array([5.0, 110.0, 180.0])
    obs = np.array([0.0, 100.0, 200.0])
    with pytest.warns(UserWarning, match="zero"):
        assert he.mape(sim, obs, remove_zero=True) == pytest.approx(10.0)


def test_mapd__basic_is_a_fraction():
    # sum|S - O| = 30, sum|O| = 300; unlike mape the result is not multiplied by 100
    assert he.mapd(np.array([110.0, 180.0]), np.array([100.0, 200.0])) == pytest.approx(0.1)


def test_mapd__weights_by_observation_magnitude():
    # mape would give (100 % + 0 %) / 2; mapd gives 1 / 101
    assert he.mapd(np.array([2.0, 100.0]), np.array([1.0, 100.0])) == pytest.approx(1 / 101)


def test_mapd__uniform_overestimate():
    assert he.mapd(1.25 * OBS, OBS) == pytest.approx(0.25)


def test_mapd__scale_invariant():
    assert he.mapd(1000 * SIM, 1000 * OBS) == pytest.approx(he.mapd(SIM, OBS))


def test_mapd__negative_observations_use_absolute_values():
    assert he.mapd(np.array([-110.0, 180.0]), np.array([-100.0, 200.0])) == pytest.approx(0.1)


# --------------------------------------------------------------------------------------------------
# pearson_r / acc
# --------------------------------------------------------------------------------------------------


def test_pearson_r__perfect_positive_linear():
    assert he.pearson_r(3 * OBS + 2, OBS) == pytest.approx(1.0)


def test_pearson_r__perfect_negative_linear():
    assert he.pearson_r(-3 * OBS + 2, OBS) == pytest.approx(-1.0)


def test_pearson_r__basic():
    # deviations: sim (-1.5, -.5, .5, 1.5), obs (-1.5, .5, -.5, 1.5) -> 4 / 5
    sim = np.array([1.0, 2.0, 3.0, 4.0])
    obs = np.array([1.0, 3.0, 2.0, 4.0])
    assert he.pearson_r(sim, obs) == pytest.approx(0.8)


def test_pearson_r__uncorrelated_is_zero():
    sim = np.array([1.0, -1.0, 1.0, -1.0])
    obs = np.array([1.0, 1.0, -1.0, -1.0])
    assert he.pearson_r(sim, obs) == pytest.approx(0.0, abs=1e-12)


def test_pearson_r__matches_numpy_corrcoef():
    assert he.pearson_r(SIM, OBS) == pytest.approx(np.corrcoef(SIM, OBS)[0, 1])


def test_pearson_r__symmetric_and_affine_invariant():
    r = he.pearson_r(SIM, OBS)
    assert he.pearson_r(OBS, SIM) == pytest.approx(r)
    assert he.pearson_r(5 * SIM - 3, 0.1 * OBS + 40) == pytest.approx(r)
    assert he.pearson_r(-SIM, OBS) == pytest.approx(-r)


def test_acc__sign_follows_correlation():
    assert he.acc(3 * OBS + 2, OBS) > 0
    assert he.acc(-3 * OBS + 2, OBS) < 0
    assert he.acc(-SIM, OBS) == pytest.approx(-he.acc(SIM, OBS))


def test_acc__uncorrelated_is_zero():
    sim = np.array([1.0, -1.0, 1.0, -1.0])
    obs = np.array([1.0, 1.0, -1.0, -1.0])
    assert he.acc(sim, obs) == pytest.approx(0.0, abs=1e-12)


def test_acc__symmetric_and_affine_invariant():
    a = he.acc(SIM, OBS)
    assert he.acc(OBS, SIM) == pytest.approx(a)
    assert he.acc(5 * SIM - 3, 0.1 * OBS + 40) == pytest.approx(a)


def test_acc__within_documented_range():
    rng = np.random.default_rng(0)
    for _ in range(20):
        sim, obs = rng.normal(size=(2, 15))
        assert -1 <= he.acc(sim, obs) <= 1


def test_acc__proportional_to_pearson_r():
    # Whatever normalisation of the standard deviations is used, ACC is a fixed multiple of
    # Pearson's r for a given sample size.
    rng = np.random.default_rng(1)
    ratios = []
    for _ in range(5):
        sim, obs = rng.normal(size=(2, 12))
        ratios.append(he.acc(sim, obs) / he.pearson_r(sim, obs))
    assert ratios == pytest.approx([ratios[0]] * 5)
    assert 0 < ratios[0] <= 1


@pytest.mark.xfail(
    strict=True,
    reason="acc divides by n but uses sample (ddof=1) standard deviations, so a perfect "
    "correlation yields (n-1)/n instead of the documented 1",
)
def test_acc__perfect_correlation_is_one():
    assert he.acc(3 * OBS + 2, OBS) == pytest.approx(1.0)


@pytest.mark.xfail(
    strict=True,
    reason="acc divides by n but uses sample (ddof=1) standard deviations, so a perfect "
    "anti-correlation yields -(n-1)/n instead of the documented -1",
)
def test_acc__perfect_negative_correlation_is_minus_one():
    assert he.acc(-3 * OBS + 2, OBS) == pytest.approx(-1.0)


# --------------------------------------------------------------------------------------------------
# h1_mhe
# --------------------------------------------------------------------------------------------------


def test_h1_mhe__basic():
    # (2-1)/1 = 1 and (6-4)/4 = 0.5
    assert he.h1_mhe(np.array([2.0, 6.0]), np.array([1.0, 4.0])) == pytest.approx(0.75)


def test_h1_mhe__signed_errors_cancel():
    # +1 and -0.5
    assert he.h1_mhe(np.array([2.0, 2.0]), np.array([1.0, 4.0])) == pytest.approx(0.25)


def test_h1_mhe__uniform_relative_bias():
    assert he.h1_mhe(1.2 * OBS, OBS) == pytest.approx(0.2)
    assert he.h1_mhe(0.8 * OBS, OBS) == pytest.approx(-0.2)


def test_h1_mhe__scale_invariant():
    assert he.h1_mhe(50 * SIM, 50 * OBS) == pytest.approx(he.h1_mhe(SIM, OBS))


def test_h1_mhe__is_mape_over_100_when_all_overestimated():
    sim = OBS * np.array([1.1, 1.5, 1.01, 2.0, 1.3, 1.0])
    assert he.h1_mhe(sim, OBS) == pytest.approx(he.mape(sim, OBS) / 100)


# --------------------------------------------------------------------------------------------------
# Log-ratio metrics: mle / male / msle and h10_mhe / h10_mahe / h10_rmshe.
#
# The docstrings define the error term as ln(S_i / O_i); the implementation uses
# ln((1 + S_i) / (1 + O_i)). The property tests below hold for both.
# --------------------------------------------------------------------------------------------------

LOG_DOC_REASON = (
    "documented error term is ln(S/O) but the implementation uses log1p(S) - log1p(O)"
)
# With S = e * O the documented error term ln(S/O) is exactly 1 for every element.
_LOG_OBS = np.array([1.0, 2.0, 4.0, 0.5])
_LOG_SIM = np.e * _LOG_OBS


def _check_log_mean_sign_and_antisymmetry(func):
    assert func(OBS * 1.5, OBS) > 0
    assert func(OBS * 0.5, OBS) < 0
    assert func(SIM, OBS) == pytest.approx(-func(OBS, SIM))


def _check_log_symmetric_non_negative(func):
    assert func(SIM, OBS) > 0
    assert func(SIM, OBS) == pytest.approx(func(OBS, SIM))


def test_mle__sign_and_antisymmetry():
    _check_log_mean_sign_and_antisymmetry(he.mle)


def test_h10_mhe__sign_and_antisymmetry():
    _check_log_mean_sign_and_antisymmetry(he.h10_mhe)


def test_male__symmetric_and_positive():
    _check_log_symmetric_non_negative(he.male)


def test_msle__symmetric_and_positive():
    _check_log_symmetric_non_negative(he.msle)


def test_h10_mahe__symmetric_and_positive():
    _check_log_symmetric_non_negative(he.h10_mahe)


def test_h10_rmshe__symmetric_and_positive():
    _check_log_symmetric_non_negative(he.h10_rmshe)


def test_mle__over_and_under_estimates_cancel():
    # Mixed-sign errors partly cancel in the signed mean but not in the absolute mean.
    sim = np.array([2.0, 8.0, 3.0, 12.0])
    obs = np.array([4.0, 4.0, 6.0, 6.0])
    assert abs(he.mle(sim, obs)) < he.male(sim, obs)


def test_male__equals_abs_mle_for_one_sided_errors():
    assert he.male(OBS * 1.5, OBS) == pytest.approx(he.mle(OBS * 1.5, OBS))
    assert he.male(OBS * 0.5, OBS) == pytest.approx(-he.mle(OBS * 0.5, OBS))


def test_male__bounds_abs_mle():
    assert he.male(SIM, OBS) >= abs(he.mle(SIM, OBS))


def test_msle__at_least_male_squared():
    # mean(x^2) >= mean(|x|)^2
    assert he.msle(SIM, OBS) >= he.male(SIM, OBS) ** 2


def test_msle__monotonic_in_error_size():
    assert he.msle(OBS * 3, OBS) > he.msle(OBS * 2, OBS) > he.msle(OBS * 1.1, OBS)


def test_h10_mhe__agrees_with_mle():
    assert he.h10_mhe(SIM, OBS) == pytest.approx(he.mle(SIM, OBS))


def test_h10_mahe__agrees_with_male():
    assert he.h10_mahe(SIM, OBS) == pytest.approx(he.male(SIM, OBS))


def test_h10_mahe__bounds_abs_h10_mhe():
    assert he.h10_mahe(SIM, OBS) >= abs(he.h10_mhe(SIM, OBS))


def test_h10_rmshe__is_sqrt_of_msle():
    assert he.h10_rmshe(SIM, OBS) == pytest.approx(np.sqrt(he.msle(SIM, OBS)))


def test_h10_rmshe__not_smaller_than_h10_mahe():
    assert he.h10_rmshe(SIM, OBS) >= he.h10_mahe(SIM, OBS)


@pytest.mark.xfail(strict=True, reason=LOG_DOC_REASON)
def test_mle__documented_log_ratio_formula():
    assert he.mle(_LOG_SIM, _LOG_OBS) == pytest.approx(1.0)
    assert he.mle(_LOG_OBS, _LOG_SIM) == pytest.approx(-1.0)


@pytest.mark.xfail(strict=True, reason=LOG_DOC_REASON)
def test_male__documented_log_ratio_formula():
    assert he.male(_LOG_SIM, _LOG_OBS) == pytest.approx(1.0)
    assert he.male(_LOG_OBS, _LOG_SIM) == pytest.approx(1.0)


@pytest.mark.xfail(strict=True, reason=LOG_DOC_REASON)
def test_msle__documented_log_ratio_formula():
    assert he.msle(_LOG_SIM**2 / _LOG_OBS, _LOG_OBS) == pytest.approx(4.0)  # ln(S/O) = 2


@pytest.mark.xfail(strict=True, reason=LOG_DOC_REASON)
def test_h10_mhe__documented_log_ratio_formula():
    assert he.h10_mhe(_LOG_SIM, _LOG_OBS) == pytest.approx(1.0)


@pytest.mark.xfail(strict=True, reason=LOG_DOC_REASON)
def test_h10_mahe__documented_log_ratio_formula():
    assert he.h10_mahe(_LOG_OBS, _LOG_SIM) == pytest.approx(1.0)


@pytest.mark.xfail(strict=True, reason=LOG_DOC_REASON)
def test_h10_rmshe__documented_log_ratio_formula():
    assert he.h10_rmshe(_LOG_SIM**2 / _LOG_OBS, _LOG_OBS) == pytest.approx(2.0)


@pytest.mark.xfail(strict=True, reason=LOG_DOC_REASON)
def test_mle__documented_formula_is_scale_invariant():
    # ln(S/O) does not depend on the units of the data.
    assert he.mle(1000 * SIM, 1000 * OBS) == pytest.approx(he.mle(SIM, OBS))


# --------------------------------------------------------------------------------------------------
# h7 (divide by min(O_i, S_i)) and h8 (divide by max(O_i, S_i)).
#
# The implementation divides the relative error (S_i - O_i) / O_i by the minimum (h7) or maximum
# (h8) of S/O over the *whole series* rather than by the per-element min/max. The two readings
# coincide for a single-element series in the directions used below and for identical arrays;
# other tests only assert properties valid for both.
# --------------------------------------------------------------------------------------------------

H7_DOC_REASON = (
    "documented H7 = (S_i - O_i) / min(O_i, S_i) element-wise, but the implementation divides "
    "(S_i/O_i - 1) by the series-wide minimum of S/O"
)
H8_DOC_REASON = (
    "documented H8 = (S_i - O_i) / max(O_i, S_i) element-wise, but the implementation divides "
    "(S_i/O_i - 1) by the series-wide maximum of S/O"
)
# H7 element-wise: -2/2 = -1 and 3/3 = 1.  H8 element-wise: -2/4 = -0.5 and 3/6 = 0.5.
_H_SIM = np.array([2.0, 6.0])
_H_OBS = np.array([4.0, 3.0])


def test_h7_mhe__single_underestimate():
    # (2 - 4) / min(4, 2)
    assert he.h7_mhe(np.array([2.0]), np.array([4.0])) == pytest.approx(-1.0)


def test_h7_mahe__single_underestimate():
    assert he.h7_mahe(np.array([2.0]), np.array([4.0])) == pytest.approx(1.0)


def test_h7_rmshe__single_underestimate():
    assert he.h7_rmshe(np.array([2.0]), np.array([4.0])) == pytest.approx(1.0)


def test_h8_mhe__single_overestimate():
    # (4 - 2) / max(2, 4)
    assert he.h8_mhe(np.array([4.0]), np.array([2.0])) == pytest.approx(0.5)


def test_h8_mahe__single_overestimate():
    assert he.h8_mahe(np.array([4.0]), np.array([2.0])) == pytest.approx(0.5)


def test_h8_rmshe__single_overestimate():
    assert he.h8_rmshe(np.array([4.0]), np.array([2.0])) == pytest.approx(0.5)


def _check_h_sign(func):
    assert func(OBS * 1.5, OBS) > 0
    assert func(OBS * 0.5, OBS) < 0


def _check_h_scale_invariant(func):
    assert func(1000 * SIM, 1000 * OBS) == pytest.approx(func(SIM, OBS))


def test_h7_mhe__sign_follows_bias():
    _check_h_sign(he.h7_mhe)


def test_h8_mhe__sign_follows_bias():
    _check_h_sign(he.h8_mhe)


def test_h7_mhe__scale_invariant():
    _check_h_scale_invariant(he.h7_mhe)


def test_h7_mahe__scale_invariant():
    _check_h_scale_invariant(he.h7_mahe)


def test_h7_rmshe__scale_invariant():
    _check_h_scale_invariant(he.h7_rmshe)


def test_h8_mhe__scale_invariant():
    _check_h_scale_invariant(he.h8_mhe)


def test_h8_mahe__scale_invariant():
    _check_h_scale_invariant(he.h8_mahe)


def test_h8_rmshe__scale_invariant():
    _check_h_scale_invariant(he.h8_rmshe)


def test_h7_mahe__bounds_abs_h7_mhe():
    assert he.h7_mahe(SIM, OBS) >= abs(he.h7_mhe(SIM, OBS))
    assert he.h7_mahe(SIM, OBS) > 0


def test_h7_rmshe__not_smaller_than_h7_mahe():
    assert he.h7_rmshe(SIM, OBS) >= he.h7_mahe(SIM, OBS)


def test_h8_mahe__bounds_abs_h8_mhe():
    assert he.h8_mahe(SIM, OBS) >= abs(he.h8_mhe(SIM, OBS))
    assert he.h8_mahe(SIM, OBS) > 0


def test_h8_rmshe__not_smaller_than_h8_mahe():
    assert he.h8_rmshe(SIM, OBS) >= he.h8_mahe(SIM, OBS)


def test_h8_mahe__not_larger_than_h7_mahe():
    # Dividing by the larger value can never give a bigger error than dividing by the smaller.
    assert he.h8_mahe(SIM, OBS) <= he.h7_mahe(SIM, OBS)


@pytest.mark.xfail(strict=True, reason=H7_DOC_REASON)
def test_h7_mhe__documented_elementwise_min():
    assert he.h7_mhe(_H_SIM, _H_OBS) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.xfail(strict=True, reason=H7_DOC_REASON)
def test_h7_mahe__documented_elementwise_min():
    assert he.h7_mahe(_H_SIM, _H_OBS) == pytest.approx(1.0)


@pytest.mark.xfail(strict=True, reason=H7_DOC_REASON)
def test_h7_rmshe__documented_elementwise_min():
    assert he.h7_rmshe(_H_SIM, _H_OBS) == pytest.approx(1.0)


@pytest.mark.xfail(strict=True, reason=H7_DOC_REASON)
def test_h7_mhe__single_overestimate():
    # (4 - 2) / min(2, 4)
    assert he.h7_mhe(np.array([4.0]), np.array([2.0])) == pytest.approx(1.0)


@pytest.mark.xfail(strict=True, reason=H8_DOC_REASON)
def test_h8_mhe__documented_elementwise_max():
    assert he.h8_mhe(_H_SIM, _H_OBS) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.xfail(strict=True, reason=H8_DOC_REASON)
def test_h8_mahe__documented_elementwise_max():
    assert he.h8_mahe(_H_SIM, _H_OBS) == pytest.approx(0.5)


@pytest.mark.xfail(strict=True, reason=H8_DOC_REASON)
def test_h8_rmshe__documented_elementwise_max():
    assert he.h8_rmshe(_H_SIM, _H_OBS) == pytest.approx(0.5)


@pytest.mark.xfail(strict=True, reason=H8_DOC_REASON)
def test_h8_mhe__single_underestimate():
    # (2 - 4) / max(4, 2)
    assert he.h8_mhe(np.array([2.0]), np.array([4.0])) == pytest.approx(-0.5)


# --------------------------------------------------------------------------------------------------
# mean_var
# --------------------------------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="documented MV = var(ln O) - var(ln S), but the implementation returns "
    "var(log1p(O) - log1p(S))",
)
def test_mean_var__documented_difference_of_log_variances():
    # O = 3 * S, so ln(O) = ln(S) + ln(3) and both log-variances are equal.
    sim = np.array([1.0, 2.0, 4.0])
    assert he.mean_var(sim, 3 * sim) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason="documented MV = var(ln O) - var(ln S), but the implementation returns "
    "var(log1p(O) - log1p(S)), which is symmetric and never negative",
)
def test_mean_var__documented_formula_is_antisymmetric():
    # Simulation with no variability vs. variable observations: positive one way round,
    # negative the other.
    flat = np.array([3.0, 3.0, 3.0, 3.0])
    varied = np.array([1.0, 2.0, 4.0, 8.0])
    assert he.mean_var(flat, varied) > 0
    assert he.mean_var(varied, flat) < 0
