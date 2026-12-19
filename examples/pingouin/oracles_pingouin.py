"""Spec-blind oracles for pingouin (statistics for researchers).

Written from `oracle-split spec` packs only. References are independent implementations
(scipy, statsmodels) or the formulas printed in pingouin's own docstrings, re-typed in numpy.
"""
import math
import numpy as np
import pandas as pd
from scipy import stats, integrate
from hypothesis import assume, strategies as st
from oracle_split import oracle, approx_equal, OracleFailure
from oracle_split.gen import forall, vec, pair, nondegenerate, floats

P = "pingouin:"

def two(nmin=4, nmax=30):
    return st.tuples(vec(nmin, nmax, -50, 50), vec(nmin, nmax, -50, 50))

def ok(*xs):
    return all(nondegenerate(x) for x in xs)

# --------------------------------------------------------------------------- effect sizes
@oracle(P + "compute_effsize", kind="differential", source="docstring Notes: Cohen d with pooled SD (n-1 weights)")
def cohen_d_formula(impl):
    @forall(two(), examples=150)
    def p(xy):
        x, y = xy
        assume(ok(x, y))
        nx, ny = len(x), len(y)
        sp = math.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
        approx_equal(impl(x, y, eftype="cohen"), (x.mean() - y.mean()) / sp, rtol=1e-9)

@oracle(P + "compute_effsize", kind="differential", source="docstring Notes: paired d_avg = mean diff / sqrt((s1^2+s2^2)/2)")
def cohen_davg_formula(impl):
    @forall(pair(4, 30, -50, 50), examples=150)
    def p(xy):
        x, y = xy
        assume(ok(x, y))
        approx_equal(impl(x, y, paired=True, eftype="cohen"),
                     (x.mean() - y.mean()) / math.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2), rtol=1e-9)

@oracle(P + "compute_effsize", kind="differential", source="docstring Notes: d_z = t/sqrt(n), t from scipy.stats.ttest_rel")
def cohen_dz_is_t_over_sqrt_n(impl):
    @forall(pair(4, 30, -50, 50), examples=150)
    def p(xy):
        x, y = xy
        assume(ok(x - y))
        t = stats.ttest_rel(x, y).statistic
        approx_equal(impl(x, y, paired=True, eftype="cohen_dz"), t / math.sqrt(len(x)), rtol=1e-9)

@oracle(P + "compute_effsize", kind="metamorphic", source="definition: swapping groups negates d; location/scale change of both groups leaves d unchanged")
def cohen_d_symmetry_and_units(impl):
    @forall(two(), st.sampled_from([0.01, 2.54, 1000.0]), floats(-100, 100), examples=120)
    def p(xy, c, b):
        x, y = xy
        assume(ok(x, y))
        d = impl(x, y, eftype="cohen")
        approx_equal(impl(y, x, eftype="cohen"), -d, rtol=1e-9, msg="swap")
        approx_equal(impl(c * x + b, c * y + b, eftype="cohen"), d, rtol=1e-7, atol=1e-9, msg=f"affine c={c} b={b}")

@oracle(P + "compute_effsize", kind="differential", source="docstring: CLES = P(X>Y) + 0.5 P(X=Y) (Vargha & Delaney 2000), counted over all pairs")
def cles_by_counting(impl):
    @forall(two(3, 25), examples=150)
    def p(xy):
        x, y = xy
        x = np.round(x); y = np.round(y)  # force ties
        diff = x[:, None] - y[None, :]
        want = np.mean(diff > 0) + 0.5 * np.mean(diff == 0)
        approx_equal(impl(x, y, eftype="CLES"), want, rtol=1e-9)

@oracle(P + "compute_effsize", kind="identity", source="docstring: Hedges g is the small-sample corrected Cohen d, |g| < |d|, same sign")
def hedges_shrinks_d(impl):
    @forall(two(), examples=100)
    def p(xy):
        x, y = xy
        assume(ok(x, y))
        d = impl(x, y, eftype="cohen"); g = impl(x, y, eftype="hedges")
        if not (abs(g) <= abs(d) + 1e-12 and np.sign(g) == np.sign(d)):
            raise OracleFailure(f"g={g} d={d}")

@oracle(P + "compute_effsize", kind="differential", source="docstring: one-sample d = (mean(x)-mu)/sd(x)")
def one_sample_d(impl):
    @forall(vec(4, 30, -50, 50), floats(-50, 50), examples=100)
    def p(x, mu):
        assume(ok(x))
        approx_equal(impl(x, mu, eftype="cohen"), (x.mean() - mu) / x.std(ddof=1), rtol=1e-9)

CONV = {
    "eta_square": lambda d: (0.5 * d) ** 2 / (1 + (0.5 * d) ** 2),
    "odds_ratio": lambda d: math.exp(d * math.pi / math.sqrt(3)),
    "AUC": lambda d: stats.norm.cdf(d / math.sqrt(2)),
}
@oracle(P + "convert_effsize", kind="differential", source="convert_effsize docstring formulas (Cohen 1988; Borenstein 2009; Ruscio 2008)")
def convert_from_d(impl):
    @forall(floats(-4, 4), st.sampled_from(sorted(CONV)), examples=150)
    def p(d, out):
        approx_equal(impl(d, "cohen", out), CONV[out](d), rtol=1e-9, msg=out)

@oracle(P + "convert_effsize", kind="differential", source="convert_effsize docstring: r_pb -> d = 2r/sqrt(1-r^2) (Rosenthal 1994)")
def convert_r_to_d(impl):
    @forall(floats(-0.99, 0.99), examples=100)
    def p(r):
        approx_equal(impl(r, "pointbiserialr", "cohen"), 2 * r / math.sqrt(1 - r * r), rtol=1e-9)

@oracle(P + "convert_effsize", kind="differential", source="convert_effsize docstring: d -> r_pb with nx, ny (McGrath & Meyer 2006)")
def convert_d_to_r(impl):
    @forall(floats(-4, 4), st.integers(3, 200), st.integers(3, 200), examples=150)
    def p(d, nx, ny):
        a = ((nx + ny) ** 2 - 2 * (nx + ny)) / (nx * ny)
        approx_equal(impl(d, "cohen", "pointbiserialr", nx=nx, ny=ny), d / math.sqrt(d * d + a), rtol=1e-9)

# --------------------------------------------------------------------------- tests vs scipy
@oracle(P + "ttest", kind="differential", source="scipy.stats.ttest_ind / ttest_rel / ttest_1samp; docstring: 'auto' = Welch when sizes differ")
def ttest_vs_scipy(impl):
    @forall(two(4, 25), st.sampled_from(["two-sided", "greater", "less"]), examples=150)
    def p(xy, alt):
        x, y = xy
        assume(ok(x, y))
        res = impl(x, y, alternative=alt)
        ref = stats.ttest_ind(x, y, equal_var=(len(x) == len(y)), alternative=alt)
        approx_equal(res["T"].iloc[0], ref.statistic, rtol=1e-8, msg="T")
        approx_equal(res["p_val"].iloc[0], ref.pvalue, rtol=1e-6, atol=1e-14, msg=f"p ({alt})")

@oracle(P + "ttest", kind="differential", source="scipy.stats.ttest_rel; docstring CI95 = CI of the mean difference")
def ttest_paired_vs_scipy(impl):
    @forall(pair(4, 25, -50, 50), examples=120)
    def p(xy):
        x, y = xy
        assume(ok(x - y))
        res = impl(x, y, paired=True)
        ref = stats.ttest_rel(x, y)
        approx_equal(res["T"].iloc[0], ref.statistic, rtol=1e-8)
        approx_equal(res["p_val"].iloc[0], ref.pvalue, rtol=1e-6, atol=1e-14)
        ci = ref.confidence_interval(0.95)
        approx_equal(np.asarray(res["CI95"].iloc[0], float), [ci.low, ci.high], rtol=1e-6, atol=1e-9, msg="CI95")

@oracle(P + "ttest", kind="differential", source="docstring BF10 = JZS Bayes factor; integral re-derived with scipy.integrate.quad (Rouder et al. 2009)")
def ttest_bf_matches_integral(impl):
    @forall(two(5, 20), examples=40)
    def p(xy):
        x, y = xy
        assume(ok(x, y))
        assume(len(x) == len(y))
        res = impl(x, y)
        t = res["T"].iloc[0]; nx, ny = len(x), len(y)
        n = nx * ny / (nx + ny); v = nx + ny - 2; r = 0.707
        f = lambda g: (1 + n * g * r * r) ** -0.5 * (1 + t * t / ((1 + n * g * r * r) * v)) ** (-(v + 1) / 2) * (2 * math.pi) ** -0.5 * g ** -1.5 * math.exp(-1 / (2 * g))
        bf = integrate.quad(f, 0, np.inf)[0] / (1 + t * t / v) ** (-(v + 1) / 2)
        got = float(res["BF10"].iloc[0])
        if not np.isclose(got, bf, rtol=0.01):
            raise OracleFailure(f"BF10 {got} vs integral {bf:.6g} t={t:.4g}")

@oracle(P + "mwu", kind="differential", source="scipy.stats.mannwhitneyu; docstring: CLES = U1/(nx*ny), RBC = 2*CLES-1 (favourable minus unfavourable)")
def mwu_vs_scipy(impl):
    @forall(two(3, 25), st.sampled_from(["two-sided", "greater", "less"]), examples=150)
    def p(xy, alt):
        x, y = np.round(xy[0]), np.round(xy[1])
        assume(ok(np.concatenate([x, y])))
        res = impl(x, y, alternative=alt)
        ref = stats.mannwhitneyu(x, y, alternative=alt)
        approx_equal(res["U_val"].iloc[0], ref.statistic, rtol=1e-12, msg="U")
        approx_equal(res["p_val"].iloc[0], ref.pvalue, rtol=1e-8, msg="p")
        diff = x[:, None] - y[None, :]
        cl = np.mean(diff > 0) + 0.5 * np.mean(diff == 0)
        want_cles = cl if alt != "less" else 1 - cl
        approx_equal(res["CLES"].iloc[0], want_cles, rtol=1e-9, msg=f"CLES ({alt})")
        approx_equal(res["RBC"].iloc[0], np.mean(diff > 0) - np.mean(diff < 0), rtol=1e-9, atol=1e-12, msg="RBC")

@oracle(P + "wilcoxon", kind="differential", source="scipy.stats.wilcoxon with correction=True (docstring: pingouin always applies continuity correction)")
def wilcoxon_vs_scipy(impl):
    @forall(pair(6, 25, -50, 50), examples=120)
    def p(xy):
        x, y = xy
        d = x - y
        assume(np.count_nonzero(d) >= 5)
        res = impl(x, y)
        ref = stats.wilcoxon(x, y, correction=True)  # docstring: pingouin applies continuity correction
        approx_equal(res["W_val"].iloc[0], ref.statistic, rtol=1e-12)
        approx_equal(res["p_val"].iloc[0], ref.pvalue, rtol=1e-8)

@oracle(P + "power_ttest", kind="differential", source="statsmodels TTestIndPower / TTestPower (independent implementation of pwr.t.test)")
def power_vs_statsmodels(impl):
    from statsmodels.stats.power import TTestIndPower, TTestPower
    @forall(floats(0.05, 2.0), st.integers(4, 200), st.sampled_from(["two-sided", "greater"]), st.sampled_from(["two-samples", "paired"]), examples=150)
    def p(d, n, alt, contrast):
        alt_sm = {"two-sided": "two-sided", "greater": "larger"}[alt]
        if contrast == "two-samples":
            want = TTestIndPower().power(effect_size=d, nobs1=n, alpha=0.05, ratio=1.0, alternative=alt_sm)
        else:
            want = TTestPower().power(effect_size=d, nobs=n, alpha=0.05, alternative=alt_sm)
        assume(np.isfinite(want))  # statsmodels itself returns NaN for power ~ 1
        approx_equal(impl(d=d, n=n, contrast=contrast, alternative=alt), want, rtol=1e-6, atol=1e-9, msg=f"{contrast} {alt}")

@oracle(P + "power_ttest", kind="identity", source="docstring: exactly one of d, n, power, alpha is solved from the others (round trip)")
def power_round_trip(impl):
    @forall(floats(0.2, 1.5), st.integers(5, 150), examples=60)
    def p(d, n):
        pw = impl(d=d, n=n)
        assume(0.06 < pw < 0.999)
        approx_equal(impl(n=n, power=pw), d, rtol=1e-4, msg="solve d")

# --------------------------------------------------------------------------- correlation
@oracle(P + "corr", kind="differential", source="scipy.stats.pearsonr / spearmanr / kendalltau")
def corr_vs_scipy(impl):
    @forall(pair(5, 30, -50, 50), st.sampled_from(["pearson", "spearman", "kendall"]), examples=150)
    def p(xy, method):
        x, y = xy
        assume(ok(x, y))
        res = impl(x, y, method=method)
        ref = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}[method](x, y)
        approx_equal(res["r"].iloc[0], ref[0], rtol=1e-8, atol=1e-12, msg=method)
        approx_equal(res["p_val"].iloc[0], ref[1], rtol=1e-6, atol=1e-14, msg=f"{method} p")

@oracle(P + "partial_corr", kind="differential", source="definition: correlation of OLS residuals of x and y on covar (numpy lstsq)")
def partial_corr_residuals(impl):
    @forall(st.integers(8, 40).flatmap(lambda n: st.tuples(*[vec(n, n, -50, 50)] * 3)), examples=120)
    def p(xyz):
        x, y, z = xyz
        assume(ok(x, y, z))
        Z = np.column_stack([np.ones_like(z), z])
        rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
        ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
        assume(ok(rx, ry))
        df = pd.DataFrame({"x": x, "y": y, "z": z})
        approx_equal(impl(data=df, x="x", y="y", covar="z")["r"].iloc[0], np.corrcoef(rx, ry)[0, 1], rtol=1e-7, atol=1e-10)

@oracle(P + "distance_corr", kind="differential", source="docstring definition: double-centred distance matrices (Szekely 2007), re-derived")
def dcor_definition(impl):
    @forall(pair(4, 25, -50, 50), examples=120)
    def p(xy):
        x, y = xy
        assume(ok(x, y))
        def dc(a):
            D = np.abs(a[:, None] - a[None, :])
            return D - D.mean(0) - D.mean(1)[:, None] + D.mean()
        A, B = dc(x), dc(y)
        want = math.sqrt(max((A * B).mean(), 0)) / math.sqrt(math.sqrt((A * A).mean() * (B * B).mean()))
        approx_equal(impl(x, y, n_boot=None), want, rtol=1e-8)

@oracle(P + "distance_corr", kind="bound", source="docstring: 0 <= dCor <= 1; dCor(x, a*x+b) = 1")
def dcor_bounds(impl):
    @forall(pair(4, 25, -50, 50), floats(0.1, 10), examples=100)
    def p(xy, a):
        x, y = xy
        assume(ok(x, y))
        v = impl(x, y, n_boot=None)
        if not (-1e-12 <= v <= 1 + 1e-12):
            raise OracleFailure(f"dcor {v}")
        approx_equal(impl(x, a * x + 3, n_boot=None), 1.0, rtol=1e-9, msg="linear")

# --------------------------------------------------------------------------- robust / descriptive
@oracle(P + "mad", kind="differential", source="docstring: thin wrapper of scipy.stats.median_abs_deviation, normal-consistent scale")
def mad_vs_scipy(impl):
    @forall(vec(3, 40, -50, 50), st.booleans(), examples=100)
    def p(x, norm):
        want = stats.median_abs_deviation(x, scale="normal" if norm else 1.0)
        approx_equal(impl(x, normalize=norm), want, rtol=1e-9, atol=1e-12)

@oracle(P + "harrelldavis", kind="differential", source="scipy.stats.mstats.hdquantiles (independent Harrell-Davis 1982 implementation)")
def hd_vs_scipy(impl):
    from scipy.stats.mstats import hdquantiles
    @forall(vec(3, 40, -50, 50), st.sampled_from([0.1, 0.25, 0.5, 0.75, 0.9]), examples=150)
    def p(x, q):
        approx_equal(impl(x, quantile=q), float(hdquantiles(x, prob=[q])[0]), rtol=1e-7, atol=1e-9, msg=f"q={q}")

@oracle(P + "harrelldavis", kind="metamorphic", source="quantile estimator is affine-equivariant and order-invariant (Harrell & Davis 1982)")
def hd_affine(impl):
    @forall(vec(3, 30, -50, 50), floats(0.1, 10), floats(-50, 50), examples=100)
    def p(x, a, b):
        approx_equal(impl(a * x + b), a * impl(x) + b, rtol=1e-8, atol=1e-8)
        approx_equal(impl(x[::-1].copy()), impl(x), rtol=1e-12)

@oracle(P + "cronbach_alpha", kind="differential", source="docstring: alpha = k/(k-1) (1 - sum item var / var total); equals k*cbar/(vbar+(k-1)cbar)")
def cronbach_formula(impl):
    @forall(st.integers(2, 6).flatmap(lambda k: st.integers(5, 30).flatmap(
        lambda n: st.lists(vec(n, n, 0, 10), min_size=k, max_size=k))), examples=120)
    def p(cols):
        X = np.column_stack(cols)
        assume(all(nondegenerate(c) for c in cols) and nondegenerate(X.sum(1)))
        k = X.shape[1]
        want = k / (k - 1) * (1 - X.var(0, ddof=1).sum() / X.sum(1).var(ddof=1))
        C = np.cov(X, rowvar=False); cbar = C[~np.eye(k, dtype=bool)].mean(); vbar = np.diag(C).mean()
        approx_equal(want, k * cbar / (vbar + (k - 1) * cbar), rtol=1e-9, msg="two docstring formulas disagree")
        got = impl(pd.DataFrame(X))
        approx_equal(got[0], want, rtol=1e-9)

# --------------------------------------------------------------------------- circular statistics
@oracle(P + "circ_mean", kind="differential", source="scipy.stats.circmean (independent) and docstring angle(sum exp(i a))")
def circ_mean_vs_scipy(impl):
    @forall(vec(2, 40, -math.pi, math.pi), examples=150)
    def p(a):
        z = np.exp(1j * a).sum()
        assume(abs(z) > 1e-6 * len(a))
        got = impl(a)
        approx_equal(np.angle(np.exp(1j * (got - np.angle(z)))), 0.0, atol=1e-8, msg="vs angle(sum)")

@oracle(P + "circ_mean", kind="metamorphic", source="rotation equivariance of the mean direction (Berens 2009)")
def circ_mean_rotation(impl):
    @forall(vec(2, 40, 0, 2 * math.pi - 1e-9), floats(-math.pi, math.pi), examples=150)
    def p(a, rot):
        assume(abs(np.exp(1j * a).sum()) > 1e-6 * len(a))
        b = np.mod(a + rot, 2 * math.pi)
        d = np.angle(np.exp(1j * (impl(b) - impl(a) - rot)))
        approx_equal(d, 0.0, atol=1e-8, msg=f"rot={rot}")

@oracle(P + "circ_r", kind="differential", source="docstring: r = |mean exp(i a)|; invariant to rotation; 0<=r<=1")
def circ_r_formula(impl):
    @forall(vec(2, 40, -math.pi, math.pi), floats(-math.pi, math.pi), examples=150)
    def p(a, rot):
        want = abs(np.exp(1j * a).mean())
        approx_equal(impl(a), want, rtol=1e-9, atol=1e-12)
        approx_equal(impl(np.angle(np.exp(1j * (a + rot)))), want, rtol=1e-9, atol=1e-12, msg="rotation")

@oracle(P + "circ_rayleigh", kind="differential", source="Rayleigh test, Zar (1999) eq. 27.2-27.4 / CircStat circ_rtest: Z = n R^2, p = exp(sqrt(1+4n+4(n^2-R_n^2)) - (1+2n))")
def rayleigh_formula(impl):
    @forall(vec(5, 60, -math.pi, math.pi), examples=150)
    def p(a):
        n = len(a); r = abs(np.exp(1j * a).mean()); Rn = r * n
        z = n * r * r
        pv = math.exp(math.sqrt(1 + 4 * n + 4 * (n * n - Rn * Rn)) - (1 + 2 * n))
        gz, gp = impl(a)
        approx_equal(gz, z, rtol=1e-9, msg="Z")
        approx_equal(gp, pv, rtol=1e-6, atol=1e-15, msg="p")

@oracle(P + "circ_corrcc", kind="metamorphic", source="circular-circular correlation (Jammalamadaka & SenGupta 2001) is invariant to rotating x or y")
def corrcc_rotation(impl):
    @forall(pair(5, 40, -math.pi, math.pi), floats(-math.pi, math.pi), examples=150)
    def p(xy, rot):
        x, y = xy
        assume(abs(np.exp(1j * x).sum()) > 1e-3 and abs(np.exp(1j * y).sum()) > 1e-3)
        assume(np.ptp(np.sin(x - np.angle(np.exp(1j * x).sum()))) > 1e-3 and np.ptp(np.sin(y - np.angle(np.exp(1j * y).sum()))) > 1e-3)
        r0 = impl(x, y)[0]
        approx_equal(impl(np.angle(np.exp(1j * (x + rot))), y)[0], r0, rtol=1e-7, atol=1e-9, msg=f"rot={rot}")

@oracle(P + "circ_corrcc", kind="differential", source="Jammalamadaka & SenGupta 2001 eq. 8.2.2: r = sum sin(x-xbar)sin(y-ybar)/sqrt(sum sin^2 * sum sin^2)")
def corrcc_formula(impl):
    @forall(pair(5, 40, -math.pi, math.pi), examples=150)
    def p(xy):
        x, y = xy
        mx, my = np.angle(np.exp(1j * x).sum()), np.angle(np.exp(1j * y).sum())
        sx, sy = np.sin(x - mx), np.sin(y - my)
        assume(np.sum(sx ** 2) > 1e-9 and np.sum(sy ** 2) > 1e-9)
        approx_equal(impl(x, y)[0], np.sum(sx * sy) / math.sqrt(np.sum(sx ** 2) * np.sum(sy ** 2)), rtol=1e-8, atol=1e-10)

