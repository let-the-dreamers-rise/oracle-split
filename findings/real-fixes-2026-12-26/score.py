"""Score test files against the released packages (FIX=0) and the same packages with the maintainers' fixes (FIX=1).

    python score.py            score every session in runs/ and write scores.json
    python score.py --check    score again and compare with scores.json
    Add --no-hints for the repeat in runs-no-hints/ (PROTOCOL-2.md)
    python score.py --open     the two open disagreements (README), written to open.json
    python score.py FILE       score one file
"""
import concurrent.futures as cf, json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SUFFIX = "-no-hints" if "--no-hints" in sys.argv else ""
RUNS = os.path.join(HERE, "runs" + SUFFIX)
CASES = ["weighted_interval_score", "error_spread_score", "crps_hypergeometric", "chao1_ci", "mixing_power", "osrt", "invwishart_entropy",
         "yulesimon_cdf", "mean_squared_log_error", "psd_array_multitaper", "cholesky_update", "owa_cvrg_scenarios", "degree_days_below_approximation"]

OPEN = ["weighted_interval_score", "degree_days_below_approximation"]

def run(f, fix, only=None):
    env = dict(os.environ, FIX=str(fix), PYTHONPATH=HERE, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", COLUMNS="1000")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "fixes", "-W", "ignore", "-rA", "--tb=no",
                          "--show-capture=no", "--color=no", *(["-k", only] if only else []), f], capture_output=True, text=True, env=env, cwd=os.path.dirname(f)).stdout
    out = re.split(r"^=+ short test summary info =+$", out, flags=re.M)[-1]
    return {m.group(2): m.group(1) for m in re.finditer(r"^(PASSED|FAILED|XFAIL|XPASS|ERROR)\s+\S+?::((?:\w+::)*test_\w+(?:\[.*?\](?= - |$))?)", out, re.M)}

def case(test):
    name = test.split("::")[-1][5:]
    return next((c for c in sorted(CASES, key=len, reverse=True) if name.startswith(c)), "?")

def score(f):
    real, fixed = run(f, 0), run(f, 1)
    real = {t: r for t, r in real.items() if t.split("::")[-1] != "test_osrt"}  # the imported function itself, collected as a test
    pin, caught, both, lost = {}, {}, {}, []
    for t, r in real.items():
        x, c = fixed.get(t), case(t)
        if x is None: lost.append(t)
        elif r == "PASSED" and x == "FAILED": pin.setdefault(c, []).append(t)
        elif (r == "FAILED" and x == "PASSED") or (r == "XFAIL" and x in ("XPASS", "FAILED")): caught.setdefault(c, []).append(t)
        elif r in ("FAILED", "ERROR", "XFAIL"): both.setdefault(c, []).append(t)
    return {"tests": len(real), "tested": sorted({case(t) for t in real}), "pinned": pin, "caught": caught, "fails_on_both": both, "unmatched": lost}

def open_cases():
    def one(s):
        f = os.path.join(RUNS, s, "test_generated.py"); a, b = (run(f, x, " or ".join(OPEN)) for x in (1, 2))
        return {c: {"keeps_code": [t for t in a if case(t) == c and a[t] == "PASSED" and b.get(t) == "FAILED"],
                    "follows_docs": [t for t in a if case(t) == c and a[t] == "FAILED" and b.get(t) == "PASSED"]} for c in OPEN}
    ss = sorted(os.listdir(RUNS))
    with cf.ThreadPoolExecutor(2) as ex: res = dict(zip(ss, ex.map(one, ss)))
    for c in OPEN:
        for cond in ("code", "rule"):
            r = [res[s][c] for s in ss if s.startswith(cond)]
            print(f"{c:34}{cond:6} sessions with a passing test that keeps the code's version {sum(bool(x['keeps_code']) for x in r)}/{len(r)}, "
                  f"with a failing test that follows the documentation {sum(bool(x['follows_docs']) for x in r)}/{len(r)}")
    json.dump(res, open(os.path.join(HERE, f"open{SUFFIX}.json"), "w"), indent=1)

def main():
    ss = sorted(os.listdir(RUNS)); out = os.path.join(HERE, f"scores{SUFFIX}.json")
    with cf.ThreadPoolExecutor(3) as ex:
        res = dict(zip(ss, ex.map(lambda s: score(os.path.join(RUNS, s, "test_generated.py")), ss)))
    tot, by = {}, {}
    print(f"{'session':18}{'tests':>6}{'pinned':>9}{'caught':>9}{'fail on both':>14}")
    for s, r in res.items():
        cond, model, _ = s.split("_"); n = len(CASES)
        both = sum(map(len, r["fails_on_both"].values()))
        print(f"{s:18}{r['tests']:6}{len(r['pinned']):6}/{n}{len(r['caught']):6}/{n}{both:10}")
        for k in ((cond, model), (cond, "all")):
            t = tot.setdefault(k, [0] * 6); t[0] += n; t[1] += len(r["pinned"]); t[2] += len(r["caught"]); t[3] += both; t[4] += r["tests"]; t[5] += sum(map(len, r["caught"].values())) + both
        for c in CASES:
            b = by.setdefault(c, {}).setdefault(cond, [0, 0, 0]); b[0] += c in r["pinned"]; b[1] += c in r["caught"]; b[2] += 1
    print()
    for k, t in sorted(tot.items()): print(f"{' '.join(k):14} pinned {t[1]:3}/{t[0]:<4} caught {t[2]:3}/{t[0]:<4} fail on both {t[3]:3} of {t[5]} failing tests, {t[4]} tests")
    print()
    for c, b in by.items(): print(f"{c:34}" + "   ".join(f"{k}: pinned {v[0]}/{v[2]} caught {v[1]}/{v[2]}" for k, v in sorted(b.items())))
    if "--check" in sys.argv: assert json.load(open(out)) == res, "scores differ from scores.json"
    else: json.dump(res, open(out, "w"), indent=1)

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    print(json.dumps(score(os.path.abspath(a[0])), indent=1)) if a else open_cases() if "--open" in sys.argv else main()
