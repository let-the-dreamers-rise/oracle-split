"""pytest plugin: with DOCFIX=1, replace the 3 doc-contradicting spotpy functions with their documented formulas.

Same edits as ../pilot-spotpy-2026-12-24/docfix_plugin.py: only the formula line changes, in the source of spotpy 1.6.7.
DOCFIX=2 also gives tied values their average rank in kge_non_parametric, to show which failures come from that.
"""
import inspect, os
import spotpy.objectivefunctions as of

EDITS = {
    "pbias": ("np.nansum(sim - obs)", "np.nansum(obs - sim)"),
    "lognashsutcliffe": ("np.mean(np.log(e))", "np.log(np.mean(e))"),
    "volume_error": ("/ np.sum(evaluation)", "/ np.sum(simulation)"),
}
MODE = os.environ.get("DOCFIX")
if MODE in ("1", "2"):
    for name, (old, new) in EDITS.items():
        f = getattr(of, name); src = inspect.getsource(f)
        assert src.count(old) == 1, name
        i = of._all_functions.index(f)
        exec(compile(src.replace(old, new), f"<docfix {name}>", "exec"), of.__dict__)
        of._all_functions[i] = getattr(of, name)
if MODE == "2":
    from scipy.stats import spearmanr
    of._spearmann_corr = lambda x, y: float(spearmanr(x, y)[0])
