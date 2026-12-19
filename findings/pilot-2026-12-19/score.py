import subprocess, sys, os, re, json
HERE = os.path.dirname(os.path.abspath(__file__))
AFFECTED = ["mle","male","msle","acc","mapd","h7_mhe","h7_mahe","h7_rmshe","h8_mhe","h8_mahe","h8_rmshe","h10_mhe","h10_mahe","h10_rmshe","mean_var"]
CONTROL = ["rmse","nse","mape","pearson_r","h1_mhe"]
def run(f, fix):
    env = dict(os.environ, DOCFIX="1" if fix else "0", PYTHONPATH=HERE, PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "docfix_plugin", "-W", "ignore", "-rA", "--tb=no", f], capture_output=True, text=True, env=env).stdout
    res = {}
    for m in re.finditer(r"^(PASSED|FAILED|XFAIL|XPASS|ERROR)\s+\S+::(test_\w+)", out, re.M): res[m.group(2)] = m.group(1)
    return res
def fn(t):
    return t[5:].split("__")[0]
rows = {}
for label, f in [("frontier, code visible",HERE + "/code_aware/test_ca.py"),("mid-tier (Sonnet), code visible",HERE + "/ca_sonnet/test_ca.py"),("small (Haiku), code visible",HERE + "/ca_haiku/test_ca.py"),("frontier, docs only",HERE + "/spec_blind/test_sb.py"),("small (Haiku), docs only",HERE + "/sb_haiku/test_sb.py")]:
    real, fixed = run(f, False), run(f, True)
    flag, pin, ctrl_fail = set(), set(), set()
    npin = nflag = 0
    for t, r in real.items():
        g = fn(t)
        if g in AFFECTED:
            if r in ("FAILED", "XFAIL"): flag.add(g); nflag += 1
            elif r == "PASSED" and fixed.get(t) == "FAILED": pin.add(g); npin += 1
        elif r == "FAILED": ctrl_fail.add(t)
    rows[label] = dict(tests=len(real), flagged=len(flag), pinned=len(pin), pinned_only=len(pin - flag), neither=len(set(AFFECTED) - flag - pin), pin_tests=npin, flag_tests=nflag, other_fail=sorted(ctrl_fail), pinned_fns=sorted(pin), unflagged=sorted(set(AFFECTED) - flag))
    print(label, json.dumps(rows[label]))
json.dump(rows, open(HERE + "/pilot_scores.json", "w"), indent=1)
