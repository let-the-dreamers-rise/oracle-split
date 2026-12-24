"""pytest plugin, NOT in the protocol: accept lists in volume_error, so its formula can be compared too.

Load after docfix_plugin. Works for both the real and the DOCFIX=1 version.
"""
import functools, numpy as np
import spotpy.objectivefunctions as of
_f = of.volume_error
@functools.wraps(_f)
def volume_error(evaluation, simulation): return _f(np.asarray(evaluation), np.asarray(simulation))
of.volume_error = volume_error
