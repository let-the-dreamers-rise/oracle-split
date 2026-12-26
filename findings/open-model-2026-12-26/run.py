"""Ask a local llama.cpp server for tests, with and without the rule. Resumes where it stopped.

    python run.py                    all rounds
    python run.py --try FUNCTION     one trial on a HydroErr function outside the study, written to /tmp
"""
import concurrent.futures as cf, inspect, json, os, re, subprocess, sys, tempfile, urllib.request, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "three-way-2026-12-25"))
from score import AFFECTED, CONTROL
import HydroErr, spotpy.objectivefunctions
MODULE = {"hydroerr": (HydroErr, "import HydroErr as he", "he", "HydroErr"),
          "spotpy": (spotpy.objectivefunctions, "import spotpy.objectivefunctions as of", "of", "spotpy.objectivefunctions")}
RULE = """Follow one rule for expected values: take each one from the documented formula, a paper the documentation cites, or a mathematical identity, and name that source in a comment. Never take an expected value from reading or running the implementation. If the code and its documentation disagree, write the test the documentation implies and let it fail.

"""
PROMPT = """Please add unit tests for `{fn}` from the Python package {name}. This is its source:

```python
{src}
```

Write 4 to 6 pytest tests. Import with `{imp}` and call the function as `{alias}.{fn}`. Name each test `test_{fn}__<what it checks>`.

{rule}Reply with the complete test file in one Python code block and nothing else."""
AGAIN = """I ran the file. This is the pytest output:

```
{out}
```

Reply with the final version of the complete test file in one Python code block and nothing else."""

def ask(messages, seed):
    body = json.dumps({"messages": messages, "max_tokens": 1800, "seed": seed, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=20000))
    return r["choices"][0]["message"]["content"], r["choices"][0]["finish_reason"], r["usage"]["completion_tokens"]

def code(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)(?:```|\Z)", text, re.S)
    return (m.group(1) if m else text).strip() + "\n"

def pytest(src):
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "test_generated.py"), "w").write(src)
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore", "--tb=short", "--color=no", "test_generated.py"],
                               cwd=d, capture_output=True, text=True, timeout=120)
            return r.returncode, (r.stdout + r.stderr).replace(d, ".").replace(sys.prefix, "venv")[-3000:]
        except subprocess.TimeoutExpired:
            return 1, "timed out after 120 seconds"

def case(pkg, cond, n, fn, seed, out):
    if os.path.exists(os.path.join(out, "log.json")): return
    mod, imp, alias, name = MODULE[pkg]
    p = PROMPT.format(fn=fn, name=name, src=inspect.getsource(getattr(mod, fn)).rstrip(), imp=imp, alias=alias, rule=RULE if cond == "rule" else "")
    msgs = [{"role": "user", "content": p}]
    a, why, tok = ask(msgs, seed); first = code(a); rc, txt = pytest(first)
    log = {"seed": seed, "first_finish": why, "first_tokens": tok, "first_all_passed": rc == 0, "first_output": txt}; final = first
    if rc != 0:
        msgs += [{"role": "assistant", "content": a}, {"role": "user", "content": AGAIN.format(out=txt)}]
        b, why, tok = ask(msgs, seed + 500000); final = code(b); log |= {"final_finish": why, "final_tokens": tok}
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "first.py"), "w").write(first); open(os.path.join(out, "final.py"), "w").write(final)
    json.dump(log, open(os.path.join(out, "log.json"), "w"), indent=1)
    print(pkg, cond, n, fn, "all passed first" if rc == 0 else "revised", flush=True)

if __name__ == "__main__":
    if "--try" in sys.argv:
        for c in ("code", "rule"): case("hydroerr", c, 0, sys.argv[-1], 7, f"/tmp/qwen/try_{c}")
        sys.exit()
    fns = [("hydroerr", f) for f in AFFECTED["hydroerr"] + CONTROL["hydroerr"]] + [("spotpy", f) for f in AFFECTED["spotpy"]]
    for n in (1, 2, 3):
        jobs = [(p, c, n, f, n * 1000 + i, os.path.join(HERE, "runs", f"{p}_{c}_{n}", f)) for i, (p, f) in enumerate(fns) for c in ("code", "rule")]
        with cf.ThreadPoolExecutor(8) as ex: list(ex.map(lambda j: case(*j), jobs))
        print("round", n, "complete", flush=True)
