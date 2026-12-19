"""Load oracle files, run them against the live implementation, report."""
from __future__ import annotations

import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

from .oracle import REGISTRY, OracleFailure
from .spec import resolve

try:
    from hypothesis.errors import Unsatisfiable, FailedHealthCheck
except Exception:  # pragma: no cover
    Unsatisfiable = FailedHealthCheck = ()


def load_oracles(paths):
    REGISTRY.clear()
    files = []
    for p in paths:
        p = Path(p)
        files += sorted(p.rglob("oracles_*.py")) if p.is_dir() else [p]
    for f in files:
        name = f"_oracles_{f.stem}_{abs(hash(str(f)))}"
        spec = importlib.util.spec_from_file_location(name, f)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return list(REGISTRY)


def run_one(o):
    t0 = time.time()
    try:
        _, _, impl = resolve(o.target)
        o.run(impl)
        status, detail = "pass", ""
    except OracleFailure as e:
        status, detail = "fail", str(e)
    except AssertionError as e:
        status, detail = "fail", str(e) or traceback.format_exc(limit=2)
    except Unsatisfiable as e:
        status, detail = "skip", f"unsatisfiable: {e}"
    except Exception as e:  # implementation crashed on spec-valid input
        status, detail = "error", f"{type(e).__name__}: {e}"
    return {"name": o.name, "target": o.target, "kind": o.kind, "source": o.source,
            "status": status, "detail": detail[:2000], "seconds": round(time.time() - t0, 2)}


def run(paths, only_target=None, quiet=False):
    results = []
    for o in load_oracles(paths):
        if only_target and o.target.replace(':', '.') != only_target.replace(':', '.'):
            continue
        r = run_one(o)
        results.append(r)
        if not quiet:
            mark = {"pass": ".", "fail": "F", "error": "E", "skip": "s"}[r["status"]]
            print(mark, end="", flush=True)
    if not quiet:
        print()
    return results


def summarize(results):
    out = {}
    for r in results:
        out[r["status"]] = out.get(r["status"], 0) + 1
    return out


def to_markdown(results):
    lines = ["| status | oracle | target | kind | source | detail |", "|---|---|---|---|---|---|"]
    for r in sorted(results, key=lambda r: (r["status"] == "pass", r["target"], r["name"])):
        d = r["detail"].replace("|", "\\|").replace("\n", " ")[:300]
        lines.append(f"| {r['status']} | `{r['name']}` | `{r['target']}` | {r['kind']} | {r['source']} | {d} |")
    return "\n".join(lines) + "\n"
