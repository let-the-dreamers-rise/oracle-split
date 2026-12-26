"""One test for each bug. Expected values come from the named source, not from the packages.

All 13 fail on the released packages (pytest -p fixes test_bugs.py) and pass with the maintainers' fixes (FIX=1).
"""
import numpy as np, pandas as pd, pytest, scipy.stats as ss
from scipy.special import psi

def close(a, b): np.testing.assert_allclose(a, b, rtol=1e-5)

def test_weighted_interval_score():  # documented formula: (w0|y-m| + sum w_k IS_k) / (K + 1/2)
    import scoringrules as sr
    got = sr.weighted_interval_score(1.0, np.array(2.0), np.array([0.0]), np.array([3.0]), np.array([0.5]), 0.5, np.array([0.25]))
    close(got, (0.5 * 1 + 0.25 * 3) / 1.5)

def test_error_spread_score():  # Christensen et al. 2015, with the unbiased sample skewness
    import scoringrules as sr
    f, y = np.array([0.2, 1.0, 1.5, 4.0]), 2.0
    s, e, g = f.std(ddof=1), f.mean() - y, ss.skew(f, bias=False)
    m = len(f); g = m / ((m - 1) * (m - 2)) * (((f - f.mean()) / s) ** 3).sum()
    close(ss.skew(f, bias=False), g)
    close(sr.error_spread_score(y, f), (s**2 - e**2 - e * s * g) ** 2)

def test_crps_hypergeometric():  # definition of the CRPS: integral of (F(x) - 1{y <= x})^2
    import scoringrules as sr
    x = np.arange(0, 7)
    close(sr.crps_hypergeometric(5, 7, 2, 6), ((ss.hypergeom.cdf(x, 9, 7, 6) - (x >= 5)) ** 2).sum())

def test_chao1_ci():  # EstimateS equations 5 and 13
    from skbio.diversity.alpha import chao1_ci
    c = np.array([1, 1, 1, 2, 2, 5, 9]); f1, f2, s = 3, 2, 7
    r = f1 / f2; t = f1**2 / (2 * f2); var = f2 * (r**2 / 2 + r**3 + r**4 / 4)
    k = np.exp(1.96 * np.sqrt(np.log(1 + var / t**2)))
    close(chao1_ci(c, bias_corrected=False), (s + t / k, s + t * k))

def test_mixing_power():  # documented formula
    from chemicals.utils import mixing_power
    close(mixing_power([0.258, 0.742], [0.1692, 0.1528], 1.5), (0.258 * 0.1692**1.5 + 0.742 * 0.1528**1.5) ** (2 / 3))

def test_osrt__decreasing_means():  # Hayter 1990: the largest signed difference over i < j, so decreasing means give a negative statistic
    from scikit_posthocs import test_osrt as osrt
    x = pd.DataFrame({"v": [30, 31, 32, 20, 21, 22, 10, 11, 12.0], "g": list("aaabbbccc")})
    close(osrt(x, val_col="v", group_col="g")[1], -10 / np.sqrt(1 / 3))

def test_invwishart_entropy():  # change of variables from the Wishart entropy: H(1/W) = H(W) - (p+1) E log|W|
    v, p, df = np.array([[2.0, 0.3], [0.3, 1.0]]), 2, 5
    elog = sum(psi((df - i) / 2) for i in range(p)) + p * np.log(2) + np.log(np.linalg.det(v))
    close(ss.invwishart.entropy(df, np.linalg.inv(v)), ss.wishart.entropy(df, v) - (p + 1) * elog)

def test_yulesimon_cdf():  # definition of a CDF for a discrete variable
    close(ss.yulesimon.cdf(2.5, 3), ss.yulesimon.pmf([1, 2], 3).sum())

def test_mean_squared_log_error():  # documented formula: RMSLE = sqrt(MSLE)
    from sktime.performance_metrics.forecasting import MeanSquaredLogError
    y, p = np.array([1.0, 2.0, 3.0]), np.array([1.5, 2.0, 4.5])
    close(MeanSquaredLogError(square_root=True)(y, p), np.sqrt(np.mean((np.log1p(y) - np.log1p(p)) ** 2)))

def test_psd_array_multitaper():  # power is the weighted sum of the squared coefficients, whatever the normalisation
    from mne.time_frequency import psd_array_multitaper
    x, k = np.random.default_rng(0).normal(size=(1, 200)), dict(sfreq=100.0, bandwidth=4.0, verbose=False)
    c = lambda n: np.abs(psd_array_multitaper(x, output="complex", normalization=n, **k)[0]) ** 2
    p = lambda n: psd_array_multitaper(x, output="power", normalization=n, **k)[0]
    close((c("full") / c("length")).mean(), (p("full") / p("length")).mean())

def test_cholesky_update():  # definition: the Cholesky factor of L L' + coef x x'
    from numpyro.distributions.util import cholesky_update
    a, x = np.array([[2, 0.5, 0.1], [0.5, 1.5, 0.2], [0.1, 0.2, 1]]), np.array([1, -1, 0.5])
    np.testing.assert_allclose(cholesky_update(np.linalg.cholesky(a), x, 2.0), np.linalg.cholesky(a + 2 * np.outer(x, x)), atol=1e-5)

def test_owa_cvrg_scenarios():  # CVaR range = CVaR of the losses + CVaR of the gains
    import riskfolio as rp
    x, p, a = np.array([-0.05, 0.02, -0.01, 0.04, 0.015]), np.array([0.1, 0.3, 0.2, 0.25, 0.15]), 0.3
    def cvar(loss):
        i = np.argsort(-loss); return loss[i] @ np.diff(np.r_[0, np.minimum(np.cumsum(p[i]), a)]) / a
    close(np.sort(x) @ np.ravel(rp.owa_cvrg_scenarios(x, p, a)), cvar(-x) + cvar(x))

def test_degree_days_below_approximation():  # the result does not depend on the unit an input is given in
    import xarray as xr
    from xclim.compute import degree_days_below_approximation as f
    mk = lambda v, u: xr.DataArray(np.array(v), dims="time", coords={"time": pd.date_range("2000-01-01", periods=len(v))}, attrs={"units": u})
    lo, mean = mk([2.0, 4.0, 10.0], "degC"), mk([5.0, 8.0, 15.0], "degC")
    # documented cases, threshold 17: 17-5, 17-8, then (17-10)/2 - (20-17)/4
    close(f(mk([281.15, 285.15, 293.15], "K"), lo, mean, "17 degC", "YS"), 12 + 9 + 3.5 - 0.75)
