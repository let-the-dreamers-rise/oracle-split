"""Spec-blind oracles for HydroErr (hydrological goodness-of-fit metrics).

Written from `oracle-split spec` packs only (docstring formulas, Range lines, parameter docs).
The implementation bodies were not read. Every oracle names where its expectation comes from.
"""
import math
import numpy as np
from scipy import stats
from hypothesis import assume, strategies as st
from oracle_split import oracle, approx_equal, OracleFailure
from oracle_split.gen import forall, pair, nondegenerate

M = "HydroErr.HydroErr:"
DOC = "HydroErr docstring formula"

def R(x):  # plain float
    return float(np.asarray(x, dtype=float))

# ---------------------------------------------------------------- independent re-derivations
# Each lambda is typed from the LaTeX in the spec pack, using plain numpy.
def _h(kind, s, o, k=1):
    if kind == 1: return (s - o) / o
    if kind == 2: return (s - o) / s
    if kind == 3: return (s - o) / (0.5 * (s + o))
    if kind == 4: return (s - o) / np.sqrt(s * o)
    if kind == 5: return (s - o) / (0.5 * (1 / o + 1 / s)) ** -1
    if kind == 6: return (s - o) / (0.5 * (o ** k + s ** k)) ** (1 / k)
    if kind == 7: return (s - o) / np.minimum(o, s)
    if kind == 8: return (s - o) / np.maximum(o, s)
    if kind == 10: return np.log(s / o)

def _abs_ag(s, o, ob, j):
    return np.sum((np.abs(s - ob) + np.abs(o - ob)) ** j)

FORMULAS = {
    "me":   (lambda s, o: np.mean(s - o), False),
    "mae":  (lambda s, o: np.mean(np.abs(s - o)), False),
    "mse":  (lambda s, o: np.mean((s - o) ** 2), False),
    "rmse": (lambda s, o: np.sqrt(np.mean((s - o) ** 2)), False),
    "ed":   (lambda s, o: np.sqrt(np.sum(np.abs(s - o) ** 2)), False),
    "mde":  (lambda s, o: np.median(s - o), False),
    "mdae": (lambda s, o: np.median(np.abs(s - o)), False),
    "mdse": (lambda s, o: np.median((s - o) ** 2), False),
    "nse":  (lambda s, o: 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2), False),
    "nse_rel": (lambda s, o: 1 - np.sum(np.abs((s - o) / o) ** 2) / np.sum(np.abs((o - o.mean()) / o.mean()) ** 2), True),
    "d":    (lambda s, o: 1 - np.sum((s - o) ** 2) / _abs_ag(s, o, o.mean(), 2), False),
    "d1":   (lambda s, o: 1 - np.sum(np.abs(s - o)) / _abs_ag(s, o, o.mean(), 1), False),
    "drel": (lambda s, o: 1 - np.sum(((s - o) / o) ** 2) / np.sum(((np.abs(s - o.mean()) + np.abs(o - o.mean())) / o.mean()) ** 2), True),
    "lm_index": (lambda s, o: 1 - np.sum(np.abs(s - o)) / np.sum(np.abs(o - o.mean())), False),
    "d1_p": (lambda s, o: 1 - np.sum(np.abs(s - o)) / _abs_ag(s, o, o.mean(), 1), False),
    "ve":   (lambda s, o: 1 - np.sum(np.abs(s - o)) / np.sum(o), True),
    "mapd": (lambda s, o: 100 * np.sum(np.abs(s - o)) / np.sum(np.abs(o)), False),
    "mape": (lambda s, o: 100 / len(o) * np.sum(np.abs((s - o) / o)), True),
    "maape": (lambda s, o: np.mean(np.arctan(np.abs((s - o) / o))), True),
    "smape1": (lambda s, o: 100 / len(o) * np.sum(np.abs(s - o) / (np.abs(s) + np.abs(o))), True),
    "smape2": (lambda s, o: 100 / len(o) * np.sum(np.abs((s - o) / ((s + o) / 2))), True),
    "male": (lambda s, o: np.mean(np.abs(np.log(s / o))), True),
    "mle":  (lambda s, o: np.mean(np.log(s / o)), True),
    "msle": (lambda s, o: np.mean(np.log(s / o) ** 2), True),
    "mean_var": (lambda s, o: np.var(np.log(o)) - np.var(np.log(s)), True),
    "pearson_r": (lambda s, o: np.sum((o - o.mean()) * (s - s.mean())) / (np.sqrt(np.sum((o - o.mean()) ** 2)) * np.sqrt(np.sum((s - s.mean()) ** 2))), False),
    "r_squared": (lambda s, o: np.sum((o - o.mean()) * (s - s.mean())) ** 2 / (np.sum((o - o.mean()) ** 2) * np.sum((s - s.mean()) ** 2)), False),
    "spearman_r": (lambda s, o: stats.spearmanr(o, s)[0], False),
    "mb_r": (lambda s, o: 1 - np.mean(np.abs(s - o)) / (np.sum(np.abs(s[:, None] - o[None, :])) / len(o) ** 2), False),
    "sa":   (lambda s, o: np.arccos(np.clip(np.dot(s, o) / (np.linalg.norm(s) * np.linalg.norm(o)), -1, 1)), False),
    "sc":   (lambda s, o: np.arccos(np.clip(np.dot(s - s.mean(), o - o.mean()) / (np.linalg.norm(s - s.mean()) * np.linalg.norm(o - o.mean())), -1, 1)), False),
    "sga":  (lambda s, o: (lambda a, b: np.arccos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))(np.diff(s), np.diff(o)), False),
    "ned":  (lambda s, o: np.sqrt(np.sum(np.abs(s / s.mean() - o / o.mean()) ** 2)), True),
    "nrmse_range": (lambda s, o: np.sqrt(np.mean((s - o) ** 2)) / (o.max() - o.min()), False),
    "nrmse_mean": (lambda s, o: np.sqrt(np.mean((s - o) ** 2)) / o.mean(), True),
    "irmse": (lambda s, o: np.sqrt(np.mean((s - o) ** 2)) / np.std(np.diff(o), ddof=1), False),
}
for _k, _name in [(1, "h1"), (2, "h2"), (3, "h3"), (4, "h4"), (5, "h5"), (6, "h6"), (7, "h7"), (8, "h8"), (10, "h10")]:
    FORMULAS[f"{_name}_mhe"] = ((lambda k: lambda s, o: np.mean(_h(k, s, o)))(_k), True)
    FORMULAS[f"{_name}_mahe"] = ((lambda k: lambda s, o: np.mean(np.abs(_h(k, s, o))))(_k), True)
    FORMULAS[f"{_name}_rmshe"] = ((lambda k: lambda s, o: np.sqrt(np.mean(_h(k, s, o) ** 2)))(_k), True)

def _make_formula(name, ref, positive):
    @oracle(M + name, kind="differential", source=f"{DOC} (re-derived in numpy)", tags=("formula",))
    def _o(impl):
        @forall(pair(4, 30, 0.5 if positive else -100, 100, positive=positive), examples=120)
        def p(so):
            s, o = so
            assume(nondegenerate(o) and nondegenerate(s))
            with np.errstate(all="ignore"):
                want = ref(s.copy(), o.copy())
            assume(np.isfinite(want))
            got = impl(s.copy(), o.copy())
            approx_equal(got, want, rtol=1e-7, atol=1e-9, msg=f"s={s.tolist()} o={o.tolist()}")
    _o.__name__ = f"formula_{name}"
    return _o

for _n, (_ref, _pos) in FORMULAS.items():
    globals()[f"formula_{_n}"] = _make_formula(_n, _ref, _pos)

# ---------------------------------------------------------------- generic contracts (all metrics)
ALL = ['acc', 'd', 'd1', 'd1_p', 'dmod', 'dr', 'drel', 'ed', 'g_mean_diff', 'irmse', 'kge_2009', 'kge_2012',
       'lm_index', 'maape', 'mae', 'male', 'mapd', 'mape', 'mase', 'mb_r', 'mdae', 'mde', 'mdse', 'me', 'mean_var',
       'mle', 'mse', 'msle', 'ned', 'nrmse_iqr', 'nrmse_mean', 'nrmse_range', 'nse', 'nse_mod', 'nse_rel', 'pearson_r',
       'r_squared', 'rmse', 'rmsle', 'sa', 'sc', 'sga', 'sid', 'smape1', 'smape2', 'spearman_r', 've', 'watt_m'] + \
      [f"h{i}_{m}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 10) for m in ("mhe", "mahe", "rmshe")]
ORDERED = {"irmse", "mase", "sga"}  # time-series metrics: pair order matters (docstring uses O_{i-1})
SRC_NAN = "parameter docs: replace_nan=None removes the i-th pair when either value is NaN"

def _filtered(name, s, o, mask):
    return np.asarray(getattr(__import__("HydroErr.HydroErr", fromlist=["x"]), name)(s[mask], o[mask]), dtype=float)

def _make_contracts(name):
    @oracle(M + name, kind="contract", source=SRC_NAN, tags=("contract",))
    def nan_pairs_removed(impl):
        @forall(pair(6, 25, 0.5, 100, positive=True), st.data(), examples=60)
        def p(so, data):
            s, o = so
            i = data.draw(st.integers(0, len(s) - 1)); which = data.draw(st.booleans())
            s2, o2 = s.copy(), o.copy()
            (s2 if which else o2)[i] = np.nan
            mask = np.ones(len(s), bool); mask[i] = False
            assume(nondegenerate(o[mask]) and nondegenerate(s[mask]))
            with np.errstate(all="ignore"):
                want = impl(s[mask].copy(), o[mask].copy())
            assume(np.all(np.isfinite(want)))
            approx_equal(impl(s2, o2), want, rtol=1e-9, msg=f"NaN at {'sim' if which else 'obs'}[{i}]")
    nan_pairs_removed.__name__ = f"contract_nan_{name}"

    @oracle(M + name, kind="contract", source="parameter docs: remove_neg / remove_zero drop the i-th pair", tags=("contract",))
    def neg_zero_removed(impl):
        @forall(pair(6, 25, 0.5, 100, positive=True), st.data(), examples=60)
        def p(so, data):
            s, o = so
            i = data.draw(st.integers(0, len(s) - 1)); bad = data.draw(st.sampled_from([0.0, -3.0]))
            s2 = s.copy(); s2[i] = bad
            mask = np.ones(len(s), bool); mask[i] = False
            assume(nondegenerate(o[mask]) and nondegenerate(s[mask]))
            want = impl(s[mask].copy(), o[mask].copy())
            assume(np.all(np.isfinite(want)))
            kw = {"remove_zero": True} if bad == 0 else {"remove_neg": True}
            approx_equal(impl(s2, o.copy(), **kw), want, rtol=1e-9, msg=f"{kw} sim[{i}]={bad}")
    neg_zero_removed.__name__ = f"contract_negzero_{name}"

    @oracle(M + name, kind="contract", source="signature: accepts NDArray or Sequence; inputs are read-only by convention", tags=("contract",))
    def list_input_and_no_mutation(impl):
        @forall(pair(5, 20, 0.5, 100, positive=True), examples=30)
        def p(so):
            s, o = so
            assume(nondegenerate(o) and nondegenerate(s))
            s0, o0 = s.copy(), o.copy()
            a = impl(s, o)
            if not (np.array_equal(s, s0) and np.array_equal(o, o0)):
                raise OracleFailure("input arrays were modified in place")
            approx_equal(impl(s0.tolist(), o0.tolist()), a, rtol=1e-12, msg="list vs ndarray")
    list_input_and_no_mutation.__name__ = f"contract_io_{name}"

    if name not in ORDERED:
        @oracle(M + name, kind="metamorphic", source="formula is a sum/median over pairs: invariant to reordering pairs", tags=("metamorphic",))
        def pair_permutation(impl):
            @forall(pair(5, 25, 0.5, 100, positive=True), st.randoms(use_true_random=False), examples=60)
            def p(so, rnd):
                s, o = so
                assume(nondegenerate(o) and nondegenerate(s))
                idx = list(range(len(s))); rnd.shuffle(idx)
                a = impl(s.copy(), o.copy())
                assume(np.all(np.isfinite(a)))
                approx_equal(impl(s[idx], o[idx]), a, rtol=1e-9, msg=f"perm={idx}")
        pair_permutation.__name__ = f"perm_{name}"

for _n in ALL:
    _make_contracts(_n)

# ---------------------------------------------------------------- identities and bounds from Range/Notes
PERFECT = {"nse": 1, "nse_mod": 1, "nse_rel": 1, "d": 1, "d1": 1, "dmod": 1, "dr": 1, "drel": 1, "lm_index": 1, "d1_p": 1,
           "kge_2009": 1, "kge_2012": 1, "pearson_r": 1, "r_squared": 1, "spearman_r": 1, "acc": 1, "watt_m": 1, "ve": 1,
           "mb_r": 1, "me": 0, "mae": 0, "mse": 0, "rmse": 0, "ed": 0, "mde": 0, "mdae": 0, "mdse": 0, "mape": 0,
           "mapd": 0, "maape": 0, "smape1": 0, "smape2": 0, "male": 0, "mle": 0, "msle": 0, "rmsle": 0, "sa": 0, "sc": 0,
           "sga": 0, "ned": 0, "sid": 0, "irmse": 0, "mase": 0, "nrmse_iqr": 0, "nrmse_mean": 0, "nrmse_range": 0,
           "mean_var": 0, "g_mean_diff": 1}

def _make_perfect(name, val):
    @oracle(M + name, kind="identity", source="docstring Range/Notes: value for a perfect simulation (S=O)", tags=("identity",))
    def _o(impl):
        @forall(pair(5, 25, 0.5, 100, positive=True), examples=40)
        def p(so):
            _, o = so
            assume(nondegenerate(o))
            approx_equal(impl(o.copy(), o.copy()), val, rtol=1e-9, atol=1e-9, msg=f"S=O={o.tolist()}")
    _o.__name__ = f"perfect_{name}"

for _n, _v in PERFECT.items():
    _make_perfect(_n, _v)

BOUNDS = {"pearson_r": (-1, 1), "r_squared": (0, 1), "spearman_r": (-1, 1), "acc": (-1, 1), "d": (0, 1), "d1": (0, 1),
          "dmod": (0, 1), "dr": (-1, 1), "maape": (0, math.pi / 2), "smape1": (0, 100), "smape2": (0, 200),
          "watt_m": (-1, 1), "mb_r": (0, 1), "mae": (0, math.inf), "rmse": (0, math.inf), "mse": (0, math.inf)}

def _make_bound(name, lo, hi):
    @oracle(M + name, kind="bound", source="docstring **Range:** line", tags=("bound",))
    def _o(impl):
        @forall(pair(4, 25, 0.5, 100, positive=True), examples=120)
        def p(so):
            s, o = so
            assume(nondegenerate(o) and nondegenerate(s))
            v = R(impl(s.copy(), o.copy()))
            if not (lo - 1e-12 <= v <= hi + 1e-12):
                raise OracleFailure(f"{v} outside documented range [{lo}, {hi}] s={s.tolist()} o={o.tolist()}")
    _o.__name__ = f"bound_{name}"

for _n, (_lo, _hi) in BOUNDS.items():
    _make_bound(_n, _lo, _hi)

# ---------------------------------------------------------------- metamorphic: units and symmetry
SCALE_DEG = {"me": 1, "mae": 1, "rmse": 1, "ed": 1, "mde": 1, "mdae": 1, "mse": 2, "mdse": 2}
DIMLESS = ["nse", "nse_mod", "nse_rel", "d", "d1", "dmod", "dr", "drel", "lm_index", "ve", "mapd", "mape", "maape",
           "smape1", "smape2", "pearson_r", "r_squared", "spearman_r", "kge_2009", "kge_2012", "sa", "sc", "sga", "ned",
           "nrmse_iqr", "nrmse_mean", "nrmse_range", "mase", "irmse", "watt_m", "mb_r", "acc", "male", "mle", "msle",
           "mean_var"] + [f"h{i}_{m}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 10) for m in ("mhe", "mahe", "rmshe")]

def _make_scale(name, deg):
    @oracle(M + name, kind="metamorphic", source=("docstring Range: 'data units'" if deg else "dimensionless ratio in docstring formula") + "; unit change S,O -> cS,cO",
            tags=("metamorphic",))
    def _o(impl):
        @forall(pair(5, 25, 0.5, 100, positive=True), st.sampled_from([0.001, 0.0283168, 3.6, 1000.0]), examples=60)
        def p(so, c):
            s, o = so
            assume(nondegenerate(o) and nondegenerate(s))
            a = impl(s.copy(), o.copy())
            assume(np.all(np.isfinite(a)))
            approx_equal(impl(c * s, c * o), np.asarray(a) * c ** deg, rtol=1e-8, atol=1e-12, msg=f"c={c}")
    _o.__name__ = f"scale_{name}"

for _n, _d in SCALE_DEG.items():
    _make_scale(_n, _d)
for _n in DIMLESS:
    _make_scale(_n, 0)

SHIFT_INV = ["me", "mae", "mse", "rmse", "ed", "mde", "mdae", "mdse", "nse", "nse_mod", "d", "d1", "dmod", "dr",
             "lm_index", "pearson_r", "r_squared", "spearman_r", "sc", "sga", "irmse", "mase", "nrmse_range",
             "nrmse_iqr", "watt_m", "mb_r"]

def _make_shift(name):
    @oracle(M + name, kind="metamorphic", source="docstring formula uses only differences S_i-O_i and deviations from means: offset S,O -> S+c,O+c",
            tags=("metamorphic",))
    def _o(impl):
        @forall(pair(5, 25, 0.5, 100, positive=True), st.sampled_from([-0.5, 1.0, 17.0, 273.15]), examples=60)
        def p(so, c):
            s, o = so
            assume(nondegenerate(o) and nondegenerate(s))
            a = impl(s.copy(), o.copy())
            assume(np.all(np.isfinite(a)))
            approx_equal(impl(s + c, o + c), a, rtol=1e-6, atol=1e-8, msg=f"c={c}")
    _o.__name__ = f"shift_{name}"

for _n in SHIFT_INV:
    _make_shift(_n)

SYM = {"mae": 1, "mse": 1, "rmse": 1, "ed": 1, "mdae": 1, "pearson_r": 1, "r_squared": 1, "spearman_r": 1, "smape1": 1,
       "smape2": 1, "sa": 1, "sc": 1, "me": -1, "mde": -1, "mle": -1, "male": 1, "msle": 1, "h10_mhe": -1, "h10_mahe": 1}

def _make_swap(name, sign):
    @oracle(M + name, kind="metamorphic", source="docstring formula is (anti)symmetric in S and O", tags=("metamorphic",))
    def _o(impl):
        @forall(pair(5, 25, 0.5, 100, positive=True), examples=60)
        def p(so):
            s, o = so
            assume(nondegenerate(o) and nondegenerate(s))
            approx_equal(impl(o.copy(), s.copy()), sign * np.asarray(impl(s.copy(), o.copy())), rtol=1e-9, atol=1e-12)
    _o.__name__ = f"swap_{name}"

for _n, _sg in SYM.items():
    _make_swap(_n, _sg)

# ---------------------------------------------------------------- parameterised metrics
@oracle(M + "dmod", kind="identity", source="docstring Notes: 'When j=1, this metric is the same as d1'")
def dmod_j1_is_d1(impl):
    import HydroErr.HydroErr as he
    @forall(pair(5, 25, -100, 100), examples=60)
    def p(so):
        s, o = so
        assume(nondegenerate(o))
        approx_equal(impl(s, o, j=1), he.d1(s, o), rtol=1e-9)

@oracle(M + "nse_mod", kind="identity", source="docstring formula: j=2 reduces NSE_mod to NSE")
def nse_mod_j2_is_nse(impl):
    import HydroErr.HydroErr as he
    @forall(pair(5, 25, -100, 100), examples=60)
    def p(so):
        s, o = so
        assume(nondegenerate(o))
        approx_equal(impl(s, o, j=2), he.nse(s, o), rtol=1e-9)

@oracle(M + "d1_p", kind="identity", source="parameter docs: obs_bar_p=None uses the mean of the observed array")
def d1_p_default_is_mean(impl):
    @forall(pair(5, 25, -100, 100), examples=60)
    def p(so):
        s, o = so
        assume(nondegenerate(o))
        approx_equal(impl(s, o), impl(s, o, obs_bar_p=float(np.mean(o))), rtol=1e-12)

@oracle(M + "lm_index", kind="identity", source="parameter docs: obs_bar_p=None uses the mean of the observed array")
def lm_default_is_mean(impl):
    @forall(pair(5, 25, -100, 100), examples=60)
    def p(so):
        s, o = so
        assume(nondegenerate(o))
        approx_equal(impl(s, o), impl(s, o, obs_bar_p=float(np.mean(o))), rtol=1e-12)

@oracle(M + "kge_2009", kind="differential", source="Gupta et al. 2009 eq. 9 with s=(1,1,1); r Pearson, alpha=sd_s/sd_o, beta=mu_s/mu_o")
def kge2009_formula(impl):
    @forall(pair(5, 30, 0.5, 100, positive=True), examples=100)
    def p(so):
        s, o = so
        assume(nondegenerate(o) and nondegenerate(s))
        r = np.corrcoef(s, o)[0, 1]
        for ddof in (0,):
            a = np.std(s, ddof=ddof) / np.std(o, ddof=ddof)
            b = s.mean() / o.mean()
            want = 1 - math.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2)
        approx_equal(impl(s, o, s=(1, 1, 1)), want, rtol=1e-7)

@oracle(M + "kge_2012", kind="differential", source="Kling et al. 2012 with s=(1,1,1); gamma=CV_s/CV_o")
def kge2012_formula(impl):
    @forall(pair(5, 30, 0.5, 100, positive=True), examples=100)
    def p(so):
        s, o = so
        assume(nondegenerate(o) and nondegenerate(s))
        r = np.corrcoef(s, o)[0, 1]
        g = (np.std(s) / s.mean()) / (np.std(o) / o.mean())
        b = s.mean() / o.mean()
        approx_equal(impl(s, o, s=(1, 1, 1)), 1 - math.sqrt((r - 1) ** 2 + (g - 1) ** 2 + (b - 1) ** 2), rtol=1e-7)

@oracle(M + "kge_2009", kind="identity", source="return_all docs: components are (r, alpha, beta); KGE=1-ED of them")
def kge2009_components(impl):
    @forall(pair(5, 30, 0.5, 100, positive=True), examples=60)
    def p(so):
        s, o = so
        assume(nondegenerate(o) and nondegenerate(s))
        out = impl(s, o, s=(1, 1, 1), return_all=True)
        r, a, b = [R(x) for x in list(out)[:3]]
        approx_equal(r, np.corrcoef(s, o)[0, 1], rtol=1e-9, msg="component r")
        approx_equal(b, s.mean() / o.mean(), rtol=1e-9, msg="component beta")

@oracle(M + "dr", kind="differential", source="Willmott et al. 2012 (piecewise formula in docstring)")
def dr_formula(impl):
    @forall(pair(5, 30, -100, 100), examples=150)
    def p(so):
        s, o = so
        assume(nondegenerate(o))
        a = np.sum(np.abs(s - o)); b = 2 * np.sum(np.abs(o - o.mean()))
        want = 1 - a / b if a <= b else b / a - 1
        approx_equal(impl(s, o), want, rtol=1e-9)

@oracle(M + "dmod", kind="differential", source=f"{DOC} with j in {{1,2,3}}")
def dmod_formula(impl):
    @forall(pair(5, 30, -100, 100), st.sampled_from([1, 2, 3]), examples=100)
    def p(so, j):
        s, o = so
        assume(nondegenerate(o))
        approx_equal(impl(s, o, j=j), 1 - np.sum(np.abs(s - o) ** j) / _abs_ag(s, o, o.mean(), j), rtol=1e-9)

@oracle(M + "nse_mod", kind="differential", source=f"{DOC} with j in {{1,2,3}}")
def nse_mod_formula(impl):
    @forall(pair(5, 30, -100, 100), st.sampled_from([1, 2, 3]), examples=100)
    def p(so, j):
        s, o = so
        assume(nondegenerate(o))
        approx_equal(impl(s, o, j=j), 1 - np.sum(np.abs(s - o) ** j) / np.sum(np.abs(o - o.mean()) ** j), rtol=1e-9)

@oracle(M + "mase", kind="differential", source="Hyndman & Koehler 2006 eq. for m=1 (in-sample naive forecast scaling)")
def mase_formula(impl):
    @forall(pair(5, 30, -100, 100), examples=100)
    def p(so):
        s, o = so
        assume(nondegenerate(np.diff(o)))
        want = np.mean(np.abs(s - o)) / np.mean(np.abs(np.diff(o)))
        approx_equal(impl(s, o), want, rtol=1e-9)

@oracle(M + "h6_mhe", kind="identity", source="H6 docstring: k=1 is the arithmetic-mean denominator, i.e. H3")
def h6_k1_is_h3(impl):
    import HydroErr.HydroErr as he
    @forall(pair(5, 25, 0.5, 100, positive=True), examples=60)
    def p(so):
        s, o = so
        approx_equal(impl(s, o, k=1), he.h3_mhe(s, o), rtol=1e-9)
