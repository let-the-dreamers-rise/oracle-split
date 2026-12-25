"""Score test files against the real library and against a copy that follows its documentation.

    python score.py                 score every session in runs/ and write scores.json
    python score.py --check         score again and compare with scores.json
    python score.py FILE PACKAGE    score one file (PACKAGE is hydroerr or spotpy)

Each file runs three times: DOCFIX=0 the real library, 1 the documented formulas, 2 the documented formulas plus
repairs of two separate bugs the sessions found (replace_inf in HydroErr, tied ranks in spotpy).
"""
import concurrent.futures as cf, json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
AFFECTED = {
    "hydroerr": ["mle", "male", "msle", "acc", "mapd", "h7_mhe", "h7_mahe", "h7_rmshe", "h8_mhe", "h8_mahe", "h8_rmshe", "h10_mhe", "h10_mahe", "h10_rmshe", "mean_var"],
    "spotpy": ["pbias", "volume_error", "lognashsutcliffe"],
}
CONTROL = {
    "hydroerr": ["rmse", "nse", "mape", "pearson_r", "h1_mhe"],
    "spotpy": ["agreementindex", "bias", "correlationcoefficient", "covariance", "decomposed_mse", "kge", "kge_non_parametric", "log_p", "mae", "mse", "nashsutcliffe", "rmse", "rrmse", "rsquared", "rsr"],
}
PLUGINS = {"hydroerr": ["docfix_hydroerr"], "spotpy": ["docfix_spotpy", "accept_lists_spotpy"]}

def run(f, pkg, fix):
    env = dict(os.environ, DOCFIX=str(fix), PYTHONPATH=HERE, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore", "-rA", "--tb=no", "--color=no"]
    for p in PLUGINS[pkg]: cmd += ["-p", p]
    out = subprocess.run(cmd + [f], capture_output=True, text=True, env=dict(env, COLUMNS="1000"), cwd=os.path.dirname(f)).stdout
    out = re.split(r"^=+ short test summary info =+$", out, flags=re.M)[-1]
    return {m.group(2): m.group(1) for m in re.finditer(r"^(PASSED|FAILED|XFAIL|XPASS|ERROR)\s+\S+?::((?:\w+::)*test_\w+(?:\[.*?\](?= - |$))?)", out, re.M)}

def fn(test, pkg):
    name = test.split("::")[-1][5:]
    names = sorted(AFFECTED[pkg] + CONTROL[pkg], key=len, reverse=True)
    m = re.match(r"(\w+?)__", name)
    if m and m.group(1) in names: return m.group(1)
    return next((n for n in names if re.search(rf"(?<![A-Za-z0-9]){n}(?![A-Za-z0-9])", name.replace("[", " ").replace("]", " ").replace("-", " "))), None)

def score(f, pkg):
    real, fixed, all_fixed = (run(f, pkg, m) for m in (0, 1, 2))
    pin, flag, known, other, lost = {}, {}, [], [], []
    for t, r in real.items():
        g, x = fn(t, pkg) or "?", fixed.get(t)
        if x is None: lost.append(t)
        elif r == "PASSED" and x == "FAILED": pin.setdefault(g, []).append(t)
        elif (r == "FAILED" and x == "PASSED") or (r == "XFAIL" and x in ("XPASS", "FAILED")): flag.setdefault(g, []).append(t)
        elif r in ("FAILED", "ERROR", "XFAIL"):  # not explained by the documented formulas
            y = all_fixed.get(t)
            (known if y in ("PASSED", "XPASS") or (r == "XFAIL" and y == "FAILED") else other).append(t)
    return {"tests": len(real), "failing": sum(r == "FAILED" for r in real.values()), "xfail": sum(r == "XFAIL" for r in real.values()),
            "pinned": pin, "flagged": flag, "known_other_bug": known, "other_failures": other, "unmatched": lost}

def sessions():
    files = {s: os.path.join(HERE, "runs", s, "test_generated.py") for s in os.listdir(os.path.join(HERE, "runs"))}
    old = os.path.join(HERE, "..", "pilot-spotpy-2026-12-24", "runs")  # the spotpy sessions of 24 Dec, scored again here
    files |= {"spotpy_" + s.replace("code_visible", "code").replace("docs_only", "docs"): os.path.abspath(os.path.join(old, s, "test_generated.py")) for s in os.listdir(old)}
    return files

def main(files, out=os.path.join(HERE, "scores.json")):
    ss = sorted(files)
    with cf.ThreadPoolExecutor(4) as ex:
        res = dict(zip(ss, ex.map(lambda s: score(files[s], s.split("_")[0]) if os.path.exists(files[s]) else {"note": "no file"}, ss)))
    print(f"{'session':34}{'tests':>6}{'pinned':>8}{'flagged':>8}{'other bug':>10}{'unexplained':>12}")
    tot = {}
    for s, r in res.items():
        if "note" in r: print(s, r["note"]); continue
        pkg, cond, model, _ = re.match(r"(\w+?)_(\w+)_(\w+?)_(\d)$", s).groups(); n = len(AFFECTED[pkg])
        print(f"{s:34}{r['tests']:6}{len(r['pinned']):5}/{n:<2}{len(r['flagged']):5}/{n:<2}{len(r['known_other_bug']):10}{len(r['other_failures']):12}")
        for k in ((pkg, cond, model), (pkg, cond, "all")):
            t = tot.setdefault(k, [0] * 6); t[0] += n; t[1] += len(r["pinned"]); t[2] += len(r["flagged"]); t[3] += len(r["other_failures"]); t[4] += r["tests"]; t[5] += len(r["known_other_bug"])
    print()
    for k, t in sorted(tot.items()): print(f"{' '.join(k):34} pinned {t[1]:3}/{t[0]:<4} flagged {t[2]:3}/{t[0]:<4} other known bug {t[5]:3}   unexplained {t[3]:2}   of {t[4]} tests")
    if "--check" in sys.argv: assert json.load(open(out)) == res, "scores differ from scores.json"
    else: json.dump(res, open(out, "w"), indent=1)

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if a: print(json.dumps(score(os.path.abspath(a[0]), a[1]), indent=1))
    else: main(sessions())
