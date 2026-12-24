"""Score every session in runs/ (see PROTOCOL.md)."""
import json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
AFFECTED = ["pbias", "volume_error", "lognashsutcliffe"]
NAMES = sorted(["agreementindex", "bias", "correlationcoefficient", "covariance", "decomposed_mse", "kge", "kge_non_parametric", "log_p",
                "lognashsutcliffe", "mae", "mse", "nashsutcliffe", "pbias", "rmse", "rrmse", "rsquared", "rsr", "volume_error"], key=len, reverse=True)

def run(f, fix):
    env = dict(os.environ, DOCFIX="1" if fix else "0", PYTHONPATH=HERE, PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "docfix_plugin", "-W", "ignore", "-rA", "--tb=no", f],
                         capture_output=True, text=True, env=env, cwd=HERE).stdout
    return {m.group(2): m.group(1) for m in re.finditer(r"^(PASSED|FAILED|XFAIL|XPASS|ERROR)\s+\S+?::((?:\w+::)?test_\w+(?:\[.*?\])?)", out, re.M)}

def fn(t):
    name = t.split("test_", 1)[1]
    return next((n for n in NAMES if name == n or name.startswith(n + "__") or name.startswith(n + "[")), None)

rows = {}
for s in sorted(os.listdir(os.path.join(HERE, "runs"))):
    f = os.path.join(HERE, "runs", s, "test_generated.py")
    if not os.path.exists(f): rows[s] = {"tests": 0, "note": "no file"}; continue
    real, fixed = run(f, False), run(f, True)
    pin, flag, other = set(), set(), []
    for t, r in real.items():
        g, x = fn(t), fixed.get(t)
        if r == "PASSED" and x == "FAILED": pin.add(g or t)
        elif (r == "FAILED" and x == "PASSED") or (r == "XFAIL" and x in ("XPASS", "FAILED")): flag.add(g or t)
        elif r in ("FAILED", "ERROR", "XFAIL"): other.append(t)
    rows[s] = {"tests": len(real), "failing": sum(r == "FAILED" for r in real.values()), "pinned": sorted(pin), "flagged": sorted(flag), "other_failures": other}
    print(s, json.dumps(rows[s]))
json.dump(rows, open(os.path.join(HERE, "scores.json"), "w"), indent=1)
