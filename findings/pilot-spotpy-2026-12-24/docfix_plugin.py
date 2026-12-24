"""pytest plugin: with DOCFIX=1, replace the 3 doc-contradicting spotpy functions with their documented formulas.

Only the formula changes. Type handling and the length check stay as in spotpy 1.6.7.
"""
import os, numpy as np
import spotpy.objectivefunctions as of

def pbias(evaluation, simulation):
    if len(evaluation) != len(simulation): return np.nan
    sim, obs = np.array(simulation), np.array(evaluation)
    return 100 * (float(np.nansum(obs - sim)) / float(np.nansum(obs)))

def lognashsutcliffe(evaluation, simulation, epsilon=0):
    if len(evaluation) != len(simulation): return np.nan
    s, e = np.array(simulation) + epsilon, np.array(evaluation) + epsilon
    return float(1 - sum((np.log(s) - np.log(e)) ** 2) / sum((np.log(e) - np.log(np.mean(e))) ** 2))

def volume_error(evaluation, simulation):
    if len(evaluation) != len(simulation): return np.nan
    return float(np.sum(simulation - evaluation) / np.sum(simulation))

if os.environ.get("DOCFIX") == "1":
    for f in (pbias, lognashsutcliffe, volume_error):
        old = getattr(of, f.__name__)
        of._all_functions[of._all_functions.index(old)] = f
        setattr(of, f.__name__, f)
