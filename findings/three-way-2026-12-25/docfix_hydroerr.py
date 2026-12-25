"""pytest plugin: with DOCFIX=1, replace the 15 doc-contradicting HydroErr functions with their documented formulas.

Only the lines after `treat_values(...)` change. They are edited in the source of HydroErr 2.1.0, so input
checks, warnings and docstrings stay the same. The .name and .abbr labels are copied over. (The first version,
pushed with the protocol, lost those labels, so tests of the labels looked "pinned". Fixed before reporting.)

DOCFIX=2 also repairs the separate `replace_inf` bug, to show which failures come from it.
"""
import inspect, os
import HydroErr, HydroErr.HydroErr as he

LOG = ("np.log1p(", "np.log(")
R7 = ("np.min(simulated_array / observed_array)", "(np.minimum(simulated_array, observed_array) / observed_array)")
R8 = ("np.max(simulated_array / observed_array)", "(np.maximum(simulated_array, observed_array) / observed_array)")
EDITS = {n: [LOG] for n in ("mle", "male", "msle", "h10_mhe", "h10_mahe", "h10_rmshe")}
EDITS |= {n: [R7] for n in ("h7_mhe", "h7_mahe", "h7_rmshe")} | {n: [R8] for n in ("h8_mhe", "h8_mahe", "h8_rmshe")}
EDITS |= {
    "acc": [("ddof=1", "ddof=0")],
    "mapd": [("return a / b", "return 100 * a / b")],
    "mean_var": [("np.var(np.log1p(observed_array) - np.log1p(simulated_array))", "np.var(np.log(observed_array)) - np.var(np.log(simulated_array))")],
}
MODE = os.environ.get("DOCFIX")
if MODE in ("1", "2"):
    for name, pairs in EDITS.items():
        src = inspect.getsource(getattr(he, name)); body = src.rindex("    )\n") if "    )\n" in src else 0
        head, tail = src[:body], src[body:]
        for old, new in pairs:
            assert old in tail, (name, old); tail = tail.replace(old, new)
        real = getattr(he, name)
        exec(compile(head + tail, f"<docfix {name}>", "exec"), he.__dict__)
        vars(getattr(he, name)).update(vars(real))
        if hasattr(HydroErr, name): setattr(HydroErr, name, getattr(he, name))
if MODE == "2":
    src = inspect.getsource(he.treat_values); at = src.index("np.isinf(obs_copy)")
    assert "if replace_nan is not None:" in src[at:]
    ns = dict(vars(inspect.getmodule(he.treat_values)))
    exec(compile(src[:at] + src[at:].replace("if replace_nan is not None:", "if replace_inf is not None:", 1), "<fix treat_values>", "exec"), ns)
    he.treat_values = ns["treat_values"]
