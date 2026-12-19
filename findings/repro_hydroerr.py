"""Reproduce the HydroErr findings (HydroErr 2.1.0, commit 5a63b43, 4 Dec 2026).

Each check prints the documented value next to what HydroErr returns.
Run: pip install HydroErr==2.1.0 numpy && python repro_hydroerr.py
"""
import numpy as np
import HydroErr.HydroErr as he

S = np.array([2.0, 3.0, 4.0])
O = np.array([1.0, 3.0, 5.0])

def show(name, doc, got):
    flag = "OK " if np.isclose(doc, got) else "DIFF"
    print(f"{flag} {name:38s} documented={doc!r:<24} HydroErr={got!r}")

# F1 mapd: docstring MAPD = 100% * sum|S-O| / sum|O|
show("mapd (percent, per docstring)", 100 * np.sum(np.abs(S - O)) / np.sum(np.abs(O)), he.mapd(S, O))

# F2 male/mle/msle/h10_*: docstring uses ln(S/O); code uses log1p, so the value depends on units
show("male m3/s", np.mean(np.abs(np.log(S / O))), he.male(S, O))
show("male same data in L/s (x1000)", np.mean(np.abs(np.log(S / O))), he.male(S * 1000, O * 1000))
show("mle", np.mean(np.log(S / O)), he.mle(S, O))
show("msle", np.mean(np.log(S / O) ** 2), he.msle(S, O))
show("h10_mhe", np.mean(np.log(S / O)), he.h10_mhe(S, O))

# F3 mean_var: docstring var(ln O) - var(ln S); code var(log1p(O) - log1p(S))
show("mean_var", np.var(np.log(O)) - np.var(np.log(S)), he.mean_var(S, O))

# F4 h7/h8: docstring (S_i-O_i)/min(O_i,S_i) elementwise; code divides by the min/max of the whole S/O array
S2, O2 = np.array([1.0, 2.0, 4.0]), np.array([2.0, 2.0, 2.0])
show("h7_mhe", np.mean((S2 - O2) / np.minimum(S2, O2)), he.h7_mhe(S2, O2))
show("h8_mhe", np.mean((S2 - O2) / np.maximum(S2, O2)), he.h8_mhe(S2, O2))

# F5 acc: docstring says 1 = perfect correlation; ACC(x, x) = (n-1)/n
x = np.array([0.1, 0.2, 0.7, 0.3, 0.9])
show("acc(x, x)", 1.0, he.acc(x, x))

# F6 sa/sc/sga: arccos of a ratio that rounds above 1 -> NaN for identical series
rng = np.random.default_rng(0)
n_nan = sum(np.isnan(he.sc(y, y)) for y in (rng.uniform(0.5, 100, rng.integers(5, 30)) for _ in range(2000)))
print(f"DIFF sc(y, y) is NaN for {n_nan}/2000 random positive series (documented: 0 = perfect match)")

# F7 mb_r: docstring range 0 <= MB R < 1, formula gives negatives
show("mb_r lower bound (doc: >= 0)", 0.0, max(0.0, he.mb_r([2, 1, 1, 1.0], [1, 2, 1, 1.0])) if he.mb_r([2, 1, 1, 1.0], [1, 2, 1, 1.0]) >= 0 else he.mb_r([2, 1, 1, 1.0], [1, 2, 1, 1.0]))

print("\nThe project's own tests (tests/test_hydroerr.py) assert the HydroErr values above as expected values,")
print("e.g. test_mapd expects 0.09999999999999998 and test_acc expects 0.8013292814504837.")
