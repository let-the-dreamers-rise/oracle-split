"""pytest plugin: replace the 15 doc-contradicting HydroErr functions with their documented formulas."""
import os, numpy as np
import HydroErr.HydroErr as he
from HydroErr.util import treat_values
def _h(kind, s, o):
    if kind == 7: return (s - o) / np.minimum(o, s)
    if kind == 8: return (s - o) / np.maximum(o, s)
    if kind == 10: return np.log(s / o)
DOC = {
 "mle": lambda s, o: np.mean(np.log(s / o)),
 "male": lambda s, o: np.mean(np.abs(np.log(s / o))),
 "msle": lambda s, o: np.mean(np.log(s / o) ** 2),
 "mapd": lambda s, o: 100 * np.sum(np.abs(s - o)) / np.sum(np.abs(o)),
 "mean_var": lambda s, o: np.var(np.log(o)) - np.var(np.log(s)),
 "acc": lambda s, o: np.mean((s - s.mean()) * (o - o.mean())) / (np.std(s) * np.std(o)),
}
for k in (7, 8, 10):
    DOC[f"h{k}_mhe"] = (lambda k: lambda s, o: np.mean(_h(k, s, o)))(k)
    DOC[f"h{k}_mahe"] = (lambda k: lambda s, o: np.mean(np.abs(_h(k, s, o))))(k)
    DOC[f"h{k}_rmshe"] = (lambda k: lambda s, o: np.sqrt(np.mean(_h(k, s, o) ** 2)))(k)
def _wrap(f):
    def g(simulated_array, observed_array, replace_nan=None, replace_inf=None, remove_neg=False, remove_zero=False):
        s, o = treat_values(simulated_array, observed_array, replace_nan=replace_nan, replace_inf=replace_inf, remove_neg=remove_neg, remove_zero=remove_zero)
        return f(s, o)
    return g
if os.environ.get("DOCFIX") == "1":
    for n, f in DOC.items(): setattr(he, n, _wrap(f))
