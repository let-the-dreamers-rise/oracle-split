"""pytest plugin: with DOCFIX=1, replace the 3 doc-contradicting spotpy functions with their documented formulas.

Only the formula line changes. It is edited in the source of spotpy 1.6.7, so type handling, the length check
and the logged warnings stay the same. (The first version of this file, pushed with the protocol, retyped the
functions and lost the logged warning. That made tests of the warning look "pinned". Fixed before reporting.)
"""
import inspect, os
import spotpy.objectivefunctions as of

EDITS = {
    "pbias": ("np.nansum(sim - obs)", "np.nansum(obs - sim)"),
    "lognashsutcliffe": ("np.mean(np.log(e))", "np.log(np.mean(e))"),
    "volume_error": ("/ np.sum(evaluation)", "/ np.sum(simulation)"),
}
if os.environ.get("DOCFIX") == "1":
    for name, (old, new) in EDITS.items():
        f = getattr(of, name); src = inspect.getsource(f)
        assert src.count(old) == 1, name
        i = of._all_functions.index(f)
        exec(compile(src.replace(old, new), f"<docfix {name}>", "exec"), of.__dict__)
        of._all_functions[i] = getattr(of, name)
