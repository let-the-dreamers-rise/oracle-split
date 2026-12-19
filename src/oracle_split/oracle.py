"""Declaring oracles.

Every oracle names its target, its kind and its *source*: where the expectation comes from
(a paper equation, the documentation, an independent library, a mathematical identity).
The source is mandatory. An oracle without a source outside the code is refused.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import math

import numpy as np

KINDS = {"identity", "metamorphic", "differential", "bound", "contract"}
REGISTRY: list["Oracle"] = []


class OracleFailure(AssertionError):
    pass


@dataclass
class Oracle:
    _name: str
    target: str
    kind: str
    source: str
    fn: Callable
    examples: int = 200
    tags: tuple = field(default_factory=tuple)

    @property
    def name(self):
        return f"{self.target.split(':')[-1]}::{getattr(self.fn, '__name__', self._name)}"

    def run(self, impl):
        return self.fn(impl)


def oracle(target: str, *, kind: str, source: str, examples: int = 200, tags=()):
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {sorted(KINDS)}")
    if not source or "code" == source.strip().lower():
        raise ValueError("an oracle needs a source outside the code under test")

    def deco(fn):
        o = Oracle(_name=fn.__name__, target=target, kind=kind,
                   source=source, fn=fn, examples=examples, tags=tuple(tags))
        REGISTRY.append(o)
        return fn
    return deco


def approx_equal(a, b, rtol=1e-7, atol=1e-10, msg=""):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise OracleFailure(f"shape {a.shape} != {b.shape} {msg}")
    both_nan = np.isnan(a) & np.isnan(b)
    ok = both_nan | np.isclose(a, b, rtol=rtol, atol=atol)
    if not np.all(ok):
        idx = np.argwhere(~ok)[0]
        raise OracleFailure(f"{a[tuple(idx)]!r} != {b[tuple(idx)]!r} (rtol={rtol}) {msg}")


def finite(x) -> bool:
    try:
        return bool(np.all(np.isfinite(np.asarray(x, dtype=float))))
    except (TypeError, ValueError):
        return False
