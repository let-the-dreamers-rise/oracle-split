"""pytest plugin: accept lists in volume_error, so that its formula can be compared too.

Load after docfix_spotpy. It applies to both the real and the DOCFIX=1 version, except in the plain run (LISTS=0).
"""
import functools, os
import numpy as np
import spotpy.objectivefunctions as of

if os.environ.get("LISTS") != "0":
    _f = of.volume_error

    @functools.wraps(_f)
    def volume_error(evaluation, simulation):
        return _f(np.asarray(evaluation), np.asarray(simulation))

    of.volume_error = volume_error
