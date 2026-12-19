"""Subprocess entry: apply one mutant, then run either pytest or the oracles."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--mutant", type=int, default=-1)
    ap.add_argument("--mode", choices=["tests", "oracles"], required=True)
    ap.add_argument("--oracles", nargs="*", default=[])
    ap.add_argument("--out")
    ap.add_argument("pytest_args", nargs="*")
    a = ap.parse_args(argv)
    if a.mutant >= 0:
        from .mutate import apply
        apply(a.target, a.mutant)
    if a.mode == "tests":
        import pytest
        rc = pytest.main(["-q", "-x", "-p", "no:cacheprovider", "-p", "no:randomly", "--no-header", "-W", "ignore"] + a.pytest_args)
        sys.exit(int(rc))
    else:
        from .runner import run
        res = run(a.oracles, only_target=a.target, quiet=True)
        if a.out:
            with open(a.out, "w") as f:
                json.dump(res, f)
        sys.exit(1 if any(r["status"] in ("fail", "error") for r in res) else 0)


if __name__ == "__main__":
    main()
