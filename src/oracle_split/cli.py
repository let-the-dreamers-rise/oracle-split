"""oracle-split command line.

  oracle-split spec  pkg.mod:func            print the spec pack (what an oracle author may read)
  oracle-split run   ORACLES...              run oracles against the installed code
  oracle-split mutate --target T --tests ... compare the project's tests and the oracles on mutants of T
  oracle-split sources TESTS...              list tests whose hard-coded results come with no explanation
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _sub(args, timeout):
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-m", "oracle_split.mutant_main"] + args,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout)
        return p.returncode, time.time() - t0
    except subprocess.TimeoutExpired:
        return "timeout", time.time() - t0


def _oracle_status(target, idx, oracles, timeout, tmp):
    out = Path(tmp) / f"o_{os.getpid()}_{idx}.json"
    if out.exists():
        out.unlink()
    rc, _ = _sub(["--target", target, "--mutant", str(idx), "--mode", "oracles", "--out", str(out), "--oracles", *oracles], timeout)
    if rc == "timeout" or not out.exists():
        return None, rc
    res = json.loads(out.read_text())
    return {r["name"]: r["status"] for r in res if r["target"] == target}, rc


def cmd_mutate(a):
    from .mutate import list_mutants
    muts = list_mutants(a.target)
    if a.limit:
        muts = muts[: a.limit]
    tmp = a.tmp or "/tmp"
    rc, dt = _sub(["--target", a.target, "--mutant", "-1", "--mode", "tests", "--", *a.tests], a.timeout)
    if rc != 0:
        print(f"baseline tests not green (rc={rc}); fix the test selection first", file=sys.stderr)
        sys.exit(2)
    base, _ = _oracle_status(a.target, -1, a.oracles, a.timeout, tmp)
    base_pass = {k for k, v in (base or {}).items() if v == "pass"}
    print(f"{a.target}: {len(muts)} mutants, {len(base_pass)}/{len(base or {})} oracles pass on original", file=sys.stderr)
    rows = []
    for m in muts:
        trc, _ = _sub(["--target", a.target, "--mutant", str(m.idx), "--mode", "tests", "--", *a.tests], a.timeout)
        st, orc = _oracle_status(a.target, m.idx, a.oracles, a.timeout, tmp)
        if st is None:
            killers = ["<timeout/crash>"]
        else:
            killers = sorted(k for k in base_pass if st.get(k) != "pass")
        row = {"target": a.target, "mutant": m.idx, "line": m.line, "op": m.op,
               "tests_kill": trc != 0, "tests_rc": str(trc), "oracles_kill": bool(killers), "killed_by": killers}
        rows.append(row)
        print(f"  #{m.idx:3d} L{m.line:<4d} {m.op:28s} tests={'K' if row['tests_kill'] else '-'} oracles={'K' if row['oracles_kill'] else '-'}", file=sys.stderr)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))
    n = len(rows)
    t = sum(r["tests_kill"] for r in rows)
    o = sum(r["oracles_kill"] for r in rows)
    surv = [r for r in rows if not r["tests_kill"]]
    add = sum(r["oracles_kill"] for r in surv)
    print(json.dumps({"target": a.target, "mutants": n, "killed_by_tests": t, "killed_by_oracles": o,
                      "survive_tests": len(surv), "of_those_killed_by_oracles": add}))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="oracle-split")
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("spec"); s.add_argument("target"); s.add_argument("--json", action="store_true")
    r = sp.add_parser("run"); r.add_argument("oracles", nargs="+"); r.add_argument("--json"); r.add_argument("--md"); r.add_argument("--target")
    m = sp.add_parser("mutate"); m.add_argument("--target", required=True); m.add_argument("--oracles", nargs="+", required=True)
    m.add_argument("--tests", nargs=argparse.REMAINDER, default=[]); m.add_argument("--timeout", type=float, default=300)
    m.add_argument("--limit", type=int, default=0); m.add_argument("--out"); m.add_argument("--tmp")
    u = sp.add_parser("sources"); u.add_argument("tests", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "spec":
        from .spec import spec_pack, spec_json
        print(spec_json(a.target) if a.json else spec_pack(a.target).to_markdown())
    elif a.cmd == "run":
        from .runner import run, summarize, to_markdown
        res = run(a.oracles, only_target=a.target)
        print(json.dumps(summarize(res)))
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1))
        if a.md:
            Path(a.md).write_text(to_markdown(res))
        sys.exit(1 if any(x["status"] in ("fail", "error") for x in res) else 0)
    elif a.cmd == "mutate":
        cmd_mutate(a)
    elif a.cmd == "sources":
        from .sources import scan
        rows = scan(a.tests)
        bad = [r for r in rows if not r[4]]
        for path, name, line, n, _ in bad:
            print(f"{path}:{line} {name} has {n} hard-coded result(s) and no comment or docstring")
        print(f"{len(bad)} of {len(rows)} tests with hard-coded results do not say where they came from", file=sys.stderr)


if __name__ == "__main__":
    main()
