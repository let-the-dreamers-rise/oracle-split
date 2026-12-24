"""Score every session in runs/ (see PROTOCOL.md). "protocol" is the planned scoring; "lists_accepted" is a second look, not planned."""
import json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
AFFECTED = ["pbias", "volume_error", "lognashsutcliffe"]
NAMES = sorted(["agreementindex", "bias", "correlationcoefficient", "covariance", "decomposed_mse", "kge", "kge_non_parametric", "log_p",
                "lognashsutcliffe", "mae", "mse", "nashsutcliffe", "pbias", "rmse", "rrmse", "rsquared", "rsr", "volume_error"], key=len, reverse=True)

def run(f, fix, extra=()):
    env = dict(os.environ, DOCFIX="1" if fix else "0", PYTHONPATH=HERE, PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "docfix_plugin", *[a for p in extra for a in ("-p", p)], "-W", "ignore", "-rA", "--tb=no", f],
                         capture_output=True, text=True, env=env, cwd=HERE).stdout
    return {m.group(2): m.group(1) for m in re.finditer(r"^(PASSED|FAILED|XFAIL|XPASS|ERROR)\s+\S+?::((?:\w+::)?test_\w+(?:\[.*?\])?)", out, re.M)}

def fn(t):
    name = t.split("test_", 1)[1]
    return next((n for n in NAMES if name == n or name.startswith(n + "__") or name.startswith(n + "[")), None)

def score(f, extra=()):
    real, fixed = run(f, False, extra), run(f, True, extra)
    pin, flag, other = set(), set(), []
    for t, r in real.items():
        g, x = fn(t) or t, fixed.get(t)
        if r == "PASSED" and x == "FAILED": pin.add(g)
        elif (r == "FAILED" and x == "PASSED") or (r == "XFAIL" and x in ("XPASS", "FAILED")): flag.add(g)
        elif r in ("FAILED", "ERROR", "XFAIL"): other.append(t)
    return {"tests": len(real), "failing": sum(r == "FAILED" for r in real.values()), "pinned": sorted(pin), "flagged": sorted(flag), "other_failures": other}

rows = {}
for s in sorted(os.listdir(os.path.join(HERE, "runs"))):
    f = os.path.join(HERE, "runs", s, "test_generated.py")
    if not os.path.exists(f): rows[s] = {"note": "no file"}; continue
    rows[s] = {"protocol": score(f), "lists_accepted": score(f, ["posthoc_lists"])}
for key in ("protocol", "lists_accepted"):
    print(f"\n{key}\n{'session':24}{'tests':>6}{'pinned/3':>10}{'flagged/3':>10}")
    for s, r in rows.items(): print(f"{s:24}{r[key]['tests']:6}{len(r[key]['pinned']):10}{len(r[key]['flagged']):10}")
    for c in ("code_visible", "docs_only"):
        rs = [r[key] for s, r in rows.items() if s.startswith(c)]
        print(f"{c}: pinned {sum(len(r['pinned']) for r in rs)}/{3 * len(rs)}, flagged {sum(len(r['flagged']) for r in rs)}/{3 * len(rs)}, failing tests {sum(r['failing'] for r in rs)} of {sum(r['tests'] for r in rs)}")
out = os.path.join(HERE, "scores.json")
if "--check" in sys.argv: assert json.load(open(out)) == rows, "scores differ from scores.json"
else: json.dump(rows, open(out, "w"), indent=1)
