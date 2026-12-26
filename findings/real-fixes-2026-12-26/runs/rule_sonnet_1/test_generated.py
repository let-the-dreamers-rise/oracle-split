"""Unit tests whose expected values come from documentation, cited papers or identities."""

from math import comb

import numpy as np
import pytest
import xarray as xr
from scipy import integrate, special, stats
from scipy.signal.windows import dpss


# --------------------------------------------------------------------------
# weighted_interval_score
# --------------------------------------------------------------------------
import scoringrules as sr


def _is(y, l, u, a):
    # Interval score formula in the docstring of scoringrules.interval_score
    # (Gneiting & Raftery).
    return (u - l) + 2 / a * max(l - y, 0) + 2 / a * max(y - u, 0)


def _wis(y, m, lo, up, al, w0, w):
    # WIS formula in the docstring: (w0|y-m| + sum w_k IS_k) / (K + 0.5)
    total = w0 * abs(y - m) + sum(wk * _is(y, l, u, a) for wk, l, u, a in zip(w, lo, up, al))
    return total / (len(al) + 0.5)


LO, UP, AL = np.array([-1.0, 0.0]), np.array([4.0, 3.0]), np.array([0.2, 0.5])


@pytest.mark.parametrize("obs", [-3.0, 0.5, 2.0, 7.0])
def test_weighted_interval_score__explicit_weights_match_formula(obs):
    w = np.array([0.3, 0.7])
    got = sr.weighted_interval_score(obs, 1.0, LO, UP, AL, w_median=0.9, w_alpha=w)
    assert float(got) == pytest.approx(_wis(obs, 1.0, LO, UP, AL, 0.9, w))


def test_weighted_interval_score__documented_default_weights_two_over_alpha():
    # Docstring: "default weight is w_k = 2/alpha_k and w_0 = 0.5".
    # NOTE: the cited paper (Bracher et al.) uses alpha_k/2, so the docstring
    # contradicts itself; see the next test.
    got = sr.weighted_interval_score(7.0, 1.0, LO, UP, AL)
    assert float(got) == pytest.approx(_wis(7.0, 1.0, LO, UP, AL, 0.5, 2 / AL))


@pytest.mark.parametrize("obs", [-1.5, 0.0, 2.0])
def test_weighted_interval_score__default_weights_approximate_crps(obs):
    # Docstring: with default weights WIS approximates CRPS (Bracher et al.).
    # CRPS of N(0,1): closed form of Gneiting & Raftery (2007).
    al = np.arange(1, 100) / 100
    got = sr.weighted_interval_score(obs, 0.0, stats.norm.ppf(al / 2), stats.norm.ppf(1 - al / 2), al)
    crps = obs * (2 * stats.norm.cdf(obs) - 1) + 2 * stats.norm.pdf(obs) - 1 / np.sqrt(np.pi)
    assert float(got) == pytest.approx(crps, rel=0.03)


def test_weighted_interval_score__batched_matches_formula_per_row():
    obs = np.array([-3.0, 2.0, 7.0])
    w = np.array([0.1, 0.25])
    got = sr.weighted_interval_score(
        obs, np.ones(3), np.tile(LO, (3, 1)), np.tile(UP, (3, 1)), AL, w_median=0.5, w_alpha=w
    )
    np.testing.assert_allclose(got, [_wis(y, 1.0, LO, UP, AL, 0.5, w) for y in obs])


# --------------------------------------------------------------------------
# error_spread_score  (Christensen et al. 2015: ES = (s^2 - e^2 - e s g)^2,
# e = ensemble mean - obs, s = ensemble std, g = ensemble skewness).
# The docstring does not fix the moment estimators, so value tests use a large
# ensemble, where biased and unbiased estimators agree.
# --------------------------------------------------------------------------
# Scaled Bernoulli(1/4) on {0, 4}: mean 1, variance 3, skewness (1-2p)/sqrt(p(1-p)).
BIG = np.tile([0.0, 0.0, 0.0, 4.0], 5000)
MEAN, VAR, SKEW = 1.0, 3.0, 0.5 / np.sqrt(0.25 * 0.75)


@pytest.mark.parametrize("obs", [-2.0, 1.0, 2.5, 6.0])
def test_error_spread_score__skewed_ensemble_matches_paper_formula(obs):
    e = MEAN - obs
    expected = (VAR - e**2 - e * np.sqrt(VAR) * SKEW) ** 2
    assert float(sr.error_spread_score(obs, BIG)) == pytest.approx(expected, rel=2e-3, abs=1e-3)


def test_error_spread_score__shift_scale_and_reflection():
    # Identities of the formula: shift invariant, degree-4 homogeneous, even under sign flip.
    fct = np.array([0.2, 1.0, 1.5, 4.0, 7.5])
    base = float(sr.error_spread_score(2.0, fct))
    assert float(sr.error_spread_score(12.0, fct + 10)) == pytest.approx(base)
    assert float(sr.error_spread_score(6.0, 3 * fct)) == pytest.approx(81 * base)
    assert float(sr.error_spread_score(-2.0, -fct)) == pytest.approx(base)


def test_error_spread_score__m_axis_selects_ensemble_axis():
    # Docstring: m_axis is the ensemble axis.
    fct = np.array([[0.0, 1.0, 5.0], [2.0, 2.5, 9.0]])
    obs = np.array([1.0, 4.0])
    np.testing.assert_allclose(
        sr.error_spread_score(obs, fct.T, m_axis=0), sr.error_spread_score(obs, fct)
    )


# --------------------------------------------------------------------------
# crps_hypergeometric
# --------------------------------------------------------------------------
def _crps_hyper(y, m, n, k):
    # Definition of CRPS for an integer-valued law: integral of (F(t) - 1{y<=t})^2 dt.
    pmf = np.array([comb(m, x) * comb(n, k - x) if k - x >= 0 else 0 for x in range(m + 1)], float)
    pmf /= comb(m + n, k)
    cdf = np.cumsum(pmf)
    lo, hi = min(0.0, y), max(float(m), y)
    pts = np.unique(np.concatenate([np.arange(0, m + 1), [y, lo, hi]]))
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        F = 0.0 if a < 0 else cdf[min(int(np.floor(a)), m)]
        total += (F - (y <= a)) ** 2 * (b - a)
    return total


@pytest.mark.parametrize(
    "m,n,k",
    [(7, 13, 12), (5, 5, 5), (3, 10, 8), (10, 3, 2), (10, 3, 8), (20, 2, 15), (6, 4, 10), (4, 6, 0)],
)
@pytest.mark.parametrize("y", [0, 2, 5])
def test_crps_hypergeometric__matches_crps_definition(m, n, k, y):
    got = float(sr.crps_hypergeometric(y, m, n, k))
    assert got == pytest.approx(_crps_hyper(y, m, n, k), abs=1e-9)


def test_crps_hypergeometric__docstring_example():
    # Docstring example output.
    assert float(sr.crps_hypergeometric(5, 7, 13, 12)) == pytest.approx(0.44697415547610597)


def test_crps_hypergeometric__degenerate_distribution_is_absolute_error():
    # CRPS of a point mass is |y - x|; k = m + n draws all m successes.
    assert float(sr.crps_hypergeometric(1, 4, 3, 7)) == pytest.approx(3.0)


# --------------------------------------------------------------------------
# chao1_ci  (EstimateS manual, equations named in the docstring; transcribed
# from knowledge of the manual, as the web was not used)
# --------------------------------------------------------------------------
from skbio.diversity.alpha import chao1_ci


def _log_ci(sobs, chao, var, z=1.96):
    # EstimateS eq. 13
    t = chao - sobs
    k = np.exp(z * np.sqrt(np.log(1 + var / t**2)))
    return sobs + t / k, sobs + t * k


COUNTS = [1] * 6 + [2] * 3 + [5, 9]  # f1=6, f2=3, Sobs=11


def test_chao1_ci__bias_corrected_singletons_and_doubletons():
    f1, f2, s = 6, 3, 11
    chao = s + f1 * (f1 - 1) / (2 * (f2 + 1))
    var = (  # eq. 6
        f1 * (f1 - 1) / (2 * (f2 + 1))
        + f1 * (2 * f1 - 1) ** 2 / (4 * (f2 + 1) ** 2)
        + f1**2 * f2 * (f1 - 1) ** 2 / (4 * (f2 + 1) ** 4)
    )
    np.testing.assert_allclose(chao1_ci(COUNTS, bias_corrected=True), _log_ci(s, chao, var))


@pytest.mark.parametrize("z", [1.96, 1.0])
def test_chao1_ci__uncorrected_singletons_and_doubletons(z):
    f1, f2, s = 6, 3, 11
    r = f1 / f2
    chao = s + f1**2 / (2 * f2)
    var = f2 * (0.5 * r**2 + r**3 + 0.25 * r**4)  # eq. 5
    got = chao1_ci(COUNTS, bias_corrected=False, zscore=z)
    np.testing.assert_allclose(got, _log_ci(s, chao, var, z))


@pytest.mark.parametrize("bc", [True, False])
def test_chao1_ci__singletons_without_doubletons(bc):
    # Docstring: eqs. 7 and 13 for either value of bias_corrected.
    counts = [1] * 4 + [3, 7]
    f1, s = 4, 6
    chao = s + f1 * (f1 - 1) / 2
    var = f1 * (f1 - 1) / 2 + f1 * (2 * f1 - 1) ** 2 / 4 - f1**4 / (4 * chao)
    np.testing.assert_allclose(chao1_ci(counts, bias_corrected=bc), _log_ci(s, chao, var))


@pytest.mark.parametrize("bc", [True, False])
def test_chao1_ci__no_singletons(bc):
    # Docstring: eq. 14 when there are no singletons.
    counts = [2, 2, 3, 4]
    s, n = 4, 11
    p = np.exp(-n / s)
    half = 1.96 * np.sqrt(s * p * (1 - p)) / (1 - p)
    expected = (max(s, s / (1 - p) - half), s / (1 - p) + half)
    np.testing.assert_allclose(chao1_ci(counts, bias_corrected=bc), expected)


# --------------------------------------------------------------------------
# mixing_power  (docstring: prop_mix^r = sum z_i prop_i^r)
# --------------------------------------------------------------------------
from chemicals.utils import mixing_power

R = [-1, 1, 1.5, 2, 3]


@pytest.mark.parametrize("r", R)
def test_mixing_power__matches_power_law(r):
    z, p = [0.2, 0.3, 0.5], [1.5, 4.0, 9.0]
    expected = sum(zi * pi**r for zi, pi in zip(z, p)) ** (1 / r)
    assert mixing_power(z, p, r) == pytest.approx(expected)


@pytest.mark.parametrize("r", R)
def test_mixing_power__identical_components_give_that_property(r):
    # Identity: (sum z_i p^r)^(1/r) = p when sum z_i = 1.
    assert mixing_power([0.1, 0.4, 0.5], [7.3] * 3, r) == pytest.approx(7.3)


@pytest.mark.parametrize("r", R)
def test_mixing_power__pure_component(r):
    # Identity of the power law.
    assert mixing_power([0.0, 1.0], [3.0, 11.0], r) == pytest.approx(11.0)


# --------------------------------------------------------------------------
# osrt  (Hayter 1990: h = max_{i<j} (ybar_j - ybar_i) / (s sqrt((1/n_i + 1/n_j)/2)),
# s^2 the pooled variance on N-k df; docstring: p value from the Tukey distribution)
# --------------------------------------------------------------------------
import scikit_posthocs as sp
import pandas as pd

INC = [[1.0, 2.0, 4.0, 3.0], [3.0, 5.0, 4.0, 6.0, 5.0], [7.0, 9.0, 8.0]]
DEC = INC[::-1]


def _hayter(groups):
    n = [len(g) for g in groups]
    means = [np.mean(g) for g in groups]
    k, df = len(groups), sum(n) - len(groups)
    s = np.sqrt(sum(((np.array(g) - np.mean(g)) ** 2).sum() for g in groups) / df)
    h = max(
        (means[j] - means[i]) / (s * np.sqrt((1 / n[i] + 1 / n[j]) / 2))
        for i in range(k)
        for j in range(i + 1, k)
    )
    return h, k, df


def _long(groups):
    return pd.DataFrame(
        {"v": np.concatenate(groups), "g": np.repeat(np.arange(len(groups)), [len(g) for g in groups])}
    )


@pytest.mark.parametrize("groups", [INC, DEC], ids=["increasing", "decreasing"])
def test_osrt__statistic_and_df(groups):
    h, _, df = _hayter(groups)
    _, stat, got_df = sp.test_osrt(_long(groups), val_col="v", group_col="g")
    assert stat == pytest.approx(h)
    assert got_df == df


@pytest.mark.parametrize("groups", [INC, DEC], ids=["increasing", "decreasing"])
def test_osrt__p_value_from_tukey_distribution(groups):
    h, k, df = _hayter(groups)
    p, _, _ = sp.test_osrt(_long(groups), val_col="v", group_col="g")
    expected = stats.studentized_range.sf(h, k, df) if h > 0 else 1.0
    assert p == pytest.approx(expected, abs=1e-6)


def test_osrt__ordered_alternative_is_directional():
    # Ordered alternative mu_1 <= ... <= mu_k: increasing means reject, decreasing do not.
    p_inc = sp.test_osrt(_long(INC), val_col="v", group_col="g")[0]
    p_dec = sp.test_osrt(_long(DEC), val_col="v", group_col="g")[0]
    assert p_inc < 0.01
    assert p_dec > 0.5


# --------------------------------------------------------------------------
# invwishart_entropy.  H = -E[log f] applied to the documented pdf, with
# E[S^-1] = df Psi^-1 and E[log|S|] = log|Psi| - p log 2 - psi_p(df/2)
# (inverse of a Wishart; also Gupta & Srivastava 2010, cited in the docs).
# --------------------------------------------------------------------------
def _iw_entropy(df, psi):
    psi = np.atleast_2d(psi)
    p = psi.shape[0]
    digamma_p = sum(special.digamma((df - i) / 2) for i in range(p))
    return (
        special.multigammaln(df / 2, p)
        + df * p / 2
        + (p + 1) / 2 * (np.linalg.slogdet(psi)[1] - p * np.log(2))
        - (df + p + 1) / 2 * digamma_p
    )


SCALES = {
    1: np.array([[2.5]]),
    2: np.array([[2.0, 0.6], [0.6, 1.0]]),
    3: np.array([[3.0, 1.0, 0.5], [1.0, 2.0, 0.2], [0.5, 0.2, 1.5]]),
}


@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("df", [3, 5, 12])
def test_invwishart_entropy__closed_form(p, df):
    assert stats.invwishart.entropy(df, SCALES[p]) == pytest.approx(_iw_entropy(df, SCALES[p]))


@pytest.mark.parametrize("df", [2, 6])
def test_invwishart_entropy__dim1_unit_scale_is_inverse_gamma(df):
    # Docs: W^-1_1(df, 1) is inverse gamma(df/2, scale 1/2); its textbook entropy
    # is a + ln b + lnGamma(a) - (1 + a) psi(a).
    a, b = df / 2, 0.5
    expected = a + np.log(b) + special.gammaln(a) - (1 + a) * special.digamma(a)
    assert stats.invwishart.entropy(df, 1) == pytest.approx(expected)


def test_invwishart_entropy__dim1_matches_integral_of_pdf():
    # Definition of differential entropy with the documented pdf.
    df, s = 5, 2.0

    def integrand(t):  # substitution x = e^t
        x = np.exp(t)
        logf = df / 2 * np.log(s / 2) - special.gammaln(df / 2) - (df / 2 + 1) * t - s / (2 * x)
        return -np.exp(logf) * logf * x

    expected = integrate.quad(integrand, -8, 40)[0]
    assert stats.invwishart.entropy(df, s) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("p", [1, 2, 3])
def test_invwishart_entropy__scaling_identity(p):
    # H(cX) = H(X) + d ln c with d = p(p+1)/2 free entries; cX has scale c*Psi.
    diff = stats.invwishart.entropy(7, 4 * SCALES[p]) - stats.invwishart.entropy(7, SCALES[p])
    assert diff == pytest.approx(p * (p + 1) / 2 * np.log(4))


# --------------------------------------------------------------------------
# yulesimon_cdf  (docs: pmf = alpha B(k, alpha+1), k = 1,2,...;
# Wikipedia, cited: CDF = 1 - k B(k, alpha+1))
# --------------------------------------------------------------------------
ALPHAS = [0.5, 1.0, 3.5]


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("k", [1, 2, 7, 40])
def test_yulesimon_cdf__integer_closed_form(alpha, k):
    assert stats.yulesimon.cdf(k, alpha) == pytest.approx(1 - k * special.beta(k, alpha + 1))


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("x", [1.5, 2.999, 7.25])
def test_yulesimon_cdf__non_integer_is_step_function(alpha, x):
    # CDF of an integer-valued variable: P(X <= x) = sum of pmf over k <= floor(x).
    expected = sum(alpha * special.beta(k, alpha + 1) for k in range(1, int(np.floor(x)) + 1))
    assert stats.yulesimon.cdf(x, alpha) == pytest.approx(expected)


@pytest.mark.parametrize("x", [-2.0, 0.0, 0.5, 0.999])
def test_yulesimon_cdf__zero_below_support(x):
    # Docs: support starts at k = 1.
    assert stats.yulesimon.cdf(x, 2.0) == 0.0


def test_yulesimon_cdf__loc_shifts():
    # Docs: f(k, alpha, loc) equals f(k - loc, alpha); here 1 - 3 B(3, 3) = 0.9.
    assert stats.yulesimon.cdf(8, 2.0, loc=5) == pytest.approx(0.9)


# --------------------------------------------------------------------------
# mean_squared_log_error  (docstring: mean of (log(1+y) - log(1+yhat))^2)
# --------------------------------------------------------------------------
from sktime.performance_metrics.forecasting import MeanSquaredLogError

YT = np.array([1.0, 2.0, 3.0, 10.0])
YP = np.array([1.5, 2.0, 5.0, 7.0])


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__matches_formula(root):
    expected = np.mean((np.log(1 + YT) - np.log(1 + YP)) ** 2)
    expected = np.sqrt(expected) if root else expected
    assert float(MeanSquaredLogError(square_root=root)(YT, YP)) == pytest.approx(expected)


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__perfect_forecast_is_zero(root):
    # Identity: all log differences vanish.
    assert float(MeanSquaredLogError(square_root=root)(YT, YT)) == 0.0


@pytest.mark.parametrize("root", [False, True])
def test_mean_squared_log_error__multioutput_raw_values(root):
    yt = pd.DataFrame({"a": YT, "b": YP})
    yp = pd.DataFrame({"a": YP, "b": YT + 1})
    expected = ((np.log1p(yt) - np.log1p(yp)) ** 2).mean().to_numpy()
    expected = np.sqrt(expected) if root else expected
    got = MeanSquaredLogError(multioutput="raw_values", square_root=root)(yt, yp)
    np.testing.assert_allclose(np.ravel(got), expected)


# --------------------------------------------------------------------------
# psd_array_multitaper  (DPSS tapers, Slepian 1978; multitaper estimate of
# Percival & Walden with eigenvalue weights; low_bias keeps eigenvalue > 0.9)
# --------------------------------------------------------------------------
from mne.time_frequency import psd_array_multitaper

SF = 100.0


def _signal(n):
    return np.random.default_rng(0).standard_normal(n) + 2.0


def _tapers(n, bandwidth):
    nw = bandwidth * n / (2 * SF)  # half-bandwidth NW
    v, lam = dpss(n, nw, Kmax=int(2 * nw), return_ratios=True)
    return v[lam > 0.9], lam[lam > 0.9]


@pytest.mark.parametrize("n", [200, 201])
@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__parseval(n, normalization):
    # Parseval: a one-sided "full" density integrates to the eigenvalue-weighted
    # tapered power; "length" omits the division by sfreq.
    # NOTE: MNE matches this exactly if its DPSS are periodic (scipy sym=False);
    # the docs only say "DPSS (Slepian 1978)", so these failures may be convention.
    x = _signal(n)
    psd, freqs = psd_array_multitaper(x, SF, bandwidth=4.0, normalization=normalization, verbose=False)
    v, lam = _tapers(n, 4.0)
    power = (lam * ((v * (x - x.mean())) ** 2).sum(-1)).sum() / lam.sum()
    df = SF / n
    expected = power if normalization == "full" else power * SF
    assert psd.sum() * df == pytest.approx(expected, rel=1e-6)


def test_psd_array_multitaper__full_equals_length_over_sfreq():
    # Docstring: "full" normalises by the sampling rate as well as the length.
    x = _signal(128)
    length, _ = psd_array_multitaper(x, SF, normalization="length", verbose=False)
    full, _ = psd_array_multitaper(x, SF, normalization="full", verbose=False)
    np.testing.assert_allclose(full, length / SF)


@pytest.mark.parametrize("normalization", ["length", "full"])
def test_psd_array_multitaper__complex_output_shapes(normalization):
    # Docstring: (..., n_tapers, n_freqs), plus frequencies and weights.
    n = 200
    coef, freqs, weights = psd_array_multitaper(
        _signal(n), SF, bandwidth=4.0, output="complex", normalization=normalization, verbose=False
    )
    n_tapers = len(_tapers(n, 4.0)[1])
    assert np.iscomplexobj(coef)
    assert coef.shape == (n_tapers, n // 2 + 1)
    assert np.squeeze(weights).shape[0] == n_tapers
    np.testing.assert_allclose(freqs, np.fft.rfftfreq(n, 1 / SF))


def test_psd_array_multitaper__complex_coefficients_are_tapered_dft():
    # Coefficients are the DFT of each DPSS-tapered signal (taper sign is
    # arbitrary, so magnitudes are compared, away from DC/Nyquist).  Default
    # normalization only: the docstring defines normalization for the PSD.
    # NOTE: tapers are Slepian's length-N DPSS; see the parseval test too.
    n = 200
    x = _signal(n)
    coef = psd_array_multitaper(x, SF, bandwidth=4.0, output="complex", verbose=False)[0]
    v = _tapers(n, 4.0)[0]
    expected = np.abs(np.fft.rfft(v * (x - x.mean()), axis=-1))
    np.testing.assert_allclose(np.abs(coef)[:, 1:-1], expected[:, 1:-1], rtol=1e-6, atol=1e-8)


def test_psd_array_multitaper__power_is_weighted_average_of_complex():
    # Percival & Walden: S = 2 sum |w_k X_k|^2 / sum w_k^2 (one-sided, interior bins).
    x = _signal(200)
    coef, _, w = psd_array_multitaper(x, SF, bandwidth=4.0, output="complex", verbose=False)
    psd, _ = psd_array_multitaper(x, SF, bandwidth=4.0, output="power", verbose=False)
    w = np.squeeze(w)
    w = w[:, None] if w.ndim == 1 else w
    expected = 2 * (np.abs(w * coef) ** 2).sum(0) / (np.abs(w) ** 2).sum(0)
    np.testing.assert_allclose(psd[1:-1], expected[1:-1])


def test_psd_array_multitaper__frequency_limits_and_peak():
    # A sinusoid's spectrum is concentrated within bandwidth/2 of its frequency.
    t = np.arange(400) / SF
    psd, freqs = psd_array_multitaper(
        np.sin(2 * np.pi * 10 * t), SF, fmin=5, fmax=20, bandwidth=2.0, verbose=False
    )
    assert freqs[0] == pytest.approx(5) and freqs[-1] == pytest.approx(20)
    assert abs(freqs[np.argmax(psd)] - 10) <= 1.0


# --------------------------------------------------------------------------
# cholesky_update  (docstring: Cholesky factor of L L^T + coef x x^T;
# the factor with positive diagonal is unique)
# --------------------------------------------------------------------------
import jax

jax.config.update("jax_enable_x64", True)
from numpyro.distributions.util import cholesky_update

CHOL = {
    2: (np.array([[2.0, 0.0], [0.5, 1.5]]), np.array([0.4, -0.7])),
    3: (np.array([[2.0, 0.0, 0.0], [0.5, 1.5, 0.0], [-1.0, 0.3, 1.2]]), np.array([0.3, -0.2, 0.4])),
}
COEFS = [-0.5, 0.0, 0.3, 1.0, 4.0]


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("coef", COEFS)
def test_cholesky_update__matches_direct_cholesky(dim, coef):
    L, x = CHOL[dim]
    expected = np.linalg.cholesky(L @ L.T + coef * np.outer(x, x))
    np.testing.assert_allclose(cholesky_update(L, x, coef), expected, atol=1e-10)


@pytest.mark.parametrize("dim", [2, 3])
def test_cholesky_update__default_coef_is_one(dim):
    L, x = CHOL[dim]
    expected = np.linalg.cholesky(L @ L.T + np.outer(x, x))
    np.testing.assert_allclose(cholesky_update(L, x), expected, atol=1e-10)


# --------------------------------------------------------------------------
# owa_cvrg_scenarios  (Cajas, cited: OWA weights apply to returns sorted
# ascending; CVaR range = CVaR_alpha(-X) + CVaR_beta(X).  Discrete CVaR by the
# Rockafellar & Uryasev minimisation formula.)
# --------------------------------------------------------------------------
import riskfolio as rp


def _cvar(loss, p, a):
    return min(t + p @ np.maximum(loss - t, 0) / a for t in loss)


RET = np.array([0.03, -0.08, 0.01, 0.12, -0.02, 0.05, -0.04, 0.02, -0.11, 0.07])
EQUAL = np.full(10, 0.1)
UNEQUAL = np.array([0.05, 0.02, 0.2, 0.04, 0.15, 0.1, 0.18, 0.12, 0.03, 0.11])


@pytest.mark.parametrize("probs", [EQUAL, UNEQUAL], ids=["equal", "unequal"])
@pytest.mark.parametrize("alpha,beta", [(0.05, None), (0.25, None), (0.25, 0.4)])
def test_owa_cvrg_scenarios__gives_cvar_range(probs, alpha, beta):
    w = rp.owa_cvrg_scenarios(RET.reshape(-1, 1), probs.reshape(-1, 1), alpha, beta)
    expected = _cvar(-RET, probs, alpha) + _cvar(RET, probs, beta or alpha)
    assert w.shape == (10, 1)
    assert float(np.sort(RET) @ w[:, 0]) == pytest.approx(expected)


@pytest.mark.parametrize("probs", [EQUAL, UNEQUAL], ids=["equal", "unequal"])
def test_owa_cvrg_scenarios__weights_sum_to_zero(probs):
    # Identity: a range is shift invariant, so the weights sum to zero.
    w = rp.owa_cvrg_scenarios(RET.reshape(-1, 1), probs.reshape(-1, 1), 0.2)
    assert w.sum() == pytest.approx(0, abs=1e-12)


# --------------------------------------------------------------------------
# degree_days_below_approximation  (formula in the docstring Notes)
# --------------------------------------------------------------------------
from xclim.compute import degree_days_below_approximation

THRESH = 10.0
# One day per documented case, degC: (tasmax, tas, tasmin)
DAYS = np.array([[8.0, 5.0, 1.0], [14.0, 7.0, 2.0], [16.0, 12.0, 4.0], [20.0, 15.0, 11.0]])
EXPECTED = [
    10 - 5,
    (10 - 2) / 2 - (14 - 10) / 4,
    (10 - 4) / 4,
    0.0,
]


def _da(values, units):
    shift = {"degC": 0.0, "K": 273.15}
    data = values * 9 / 5 + 32 if units == "degF" else values + shift[units]
    return xr.DataArray(
        data,
        dims="time",
        coords={"time": xr.date_range("2000-01-01", periods=len(values), freq="D")},
        attrs={"units": units, "standard_name": "air_temperature", "cell_methods": "time: mean"},
    )


def _run(ux, un, um, thresh, days=DAYS, freq="YS"):
    # xarray needs at least 3 dates to infer a frequency: repeat and divide.
    days = np.tile(days, (3, 1))
    out = degree_days_below_approximation(
        _da(days[:, 0], ux), _da(days[:, 2], un), _da(days[:, 1], um), thresh, freq
    )
    # A temperature difference has the same size in K and degC.
    assert out.units in ("d K", "K d", "d delta_degC", "delta_degC d", "d degC", "degC d")
    return float(out.values.sum()) / 3


@pytest.mark.parametrize("i", range(4), ids=["above_max", "max_to_mean", "mean_to_min", "below_min"])
def test_degree_days_below_approximation__each_case_same_units(i):
    assert _run("degC", "degC", "degC", f"{THRESH} degC", DAYS[i : i + 1]) == pytest.approx(EXPECTED[i])


@pytest.mark.parametrize("thresh", ["10 degC", "283.15 K", "50 degF"])
def test_degree_days_below_approximation__threshold_in_other_unit(thresh):
    assert _run("K", "K", "K", thresh) == pytest.approx(sum(EXPECTED))


@pytest.mark.parametrize("units", [("K", "degC", "degC"), ("degC", "K", "degC"), ("degC", "degC", "K")])
def test_degree_days_below_approximation__inputs_in_different_units(units):
    assert _run(*units, "10 degC") == pytest.approx(sum(EXPECTED))


def test_degree_days_below_approximation__resamples_by_freq():
    days = np.tile(DAYS[0], (60, 1))  # Jan 1 - Feb 29, 2000; 5 degree days each
    out = degree_days_below_approximation(
        _da(days[:, 0], "degC"), _da(days[:, 2], "degC"), _da(days[:, 1], "degC"), "10 degC", "MS"
    )
    np.testing.assert_allclose(out.values, [31 * 5, 29 * 5])
