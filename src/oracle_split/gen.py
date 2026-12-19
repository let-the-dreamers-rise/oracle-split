"""Input generation helpers (thin wrappers over Hypothesis, deterministic by default)."""
from __future__ import annotations

import numpy as np
from hypothesis import given, settings, HealthCheck, strategies as st
from hypothesis.extra import numpy as hnp

SETTINGS = dict(deadline=None, derandomize=True, database=None,
                suppress_health_check=list(HealthCheck), print_blob=False)


def forall(*strats, examples: int = 150):
    """Run prop(*drawn) for many inputs; raise on the first (shrunk) failure."""
    def deco(prop):
        @settings(max_examples=examples, **SETTINGS)
        @given(st.tuples(*strats))
        def _t(args):
            prop(*args)
        _t()
        return prop
    return deco


def floats(lo=-1e3, hi=1e3):
    return st.floats(lo, hi, allow_nan=False, allow_infinity=False, width=64)


def pos(lo=1e-3, hi=1e3):
    return st.floats(lo, hi, allow_nan=False, allow_infinity=False, width=64)


def vec(n_min=3, n_max=40, lo=-1e3, hi=1e3, unique=False):
    return hnp.arrays(np.float64, st.integers(n_min, n_max), elements=floats(lo, hi), unique=unique)


def pvec(n_min=3, n_max=40, lo=1e-2, hi=1e3):
    return hnp.arrays(np.float64, st.integers(n_min, n_max), elements=pos(lo, hi))


def pair(n_min=3, n_max=40, lo=-1e3, hi=1e3, positive=False):
    """Two equal-length vectors."""
    el = pos(max(lo, 1e-2), hi) if positive else floats(lo, hi)
    return st.integers(n_min, n_max).flatmap(
        lambda n: st.tuples(hnp.arrays(np.float64, n, elements=el), hnp.arrays(np.float64, n, elements=el)))


def nondegenerate(x, rel=1e-6):
    x = np.asarray(x, dtype=float)
    return x.size > 1 and np.ptp(x) > rel * (1 + np.max(np.abs(x)))
