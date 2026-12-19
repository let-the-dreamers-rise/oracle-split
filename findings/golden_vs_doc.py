"""For each HydroErr test: does the golden expected value match the metric's own documented formula?"""
import ast, sys, json, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "hydroerr"))
import oracles_hydroerr as O
F = dict(O.FORMULAS)
F["acc"] = (lambda s, o: np.mean((s - s.mean()) * (o - o.mean())) / (np.std(s) * np.std(o)), False)
# usage: python findings/golden_vs_doc.py path/to/HydroErr/tests/test_hydroerr.py  (HydroErr commit 5a63b43)
src = open(sys.argv[1]).read()
tree = ast.parse(src)
sim = np.array([5, 7, 9, 2, 4.5, 6.7]); obs = np.array([4.7, 6, 10, 2.5, 4, 6.8])
rows = []
for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]:
    exp = None; func = None; extra = False
    for st in fn.body:
        if isinstance(st, ast.Assign) and getattr(st.targets[0], "id", "") == "expected_value":
            try: exp = ast.literal_eval(st.value)
            except Exception: exp = None
        if isinstance(st, ast.Assign) and getattr(st.targets[0], "id", "") == "test_value" and func is None:
            c = st.value
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute):
                func = c.func.attr; extra = len(c.args) > 2 or bool(c.keywords)
    status = "no-scalar-golden" if exp is None or not isinstance(exp, (int, float)) else ("no-doc-rederivation" if func not in F or extra else None)
    doc = None
    if status is None:
        doc = float(F[func][0](sim, obs))
        status = "agrees-with-doc" if np.isclose(doc, exp, rtol=1e-6, atol=1e-9) else "CONTRADICTS-doc"
    rows.append(dict(test=fn.name, func=func, golden=exp, documented=doc, status=status))
from collections import Counter
c = Counter(r["status"] for r in rows); print(c)
assert c["CONTRADICTS-doc"] == 15, c
for r in rows:
    if r["status"] == "CONTRADICTS-doc": print(f'{r["test"]:22s} golden={r["golden"]:.6g}  documented={r["documented"]:.6g}')
print("unchecked:", [r["test"] for r in rows if r["status"] in ("no-scalar-golden","no-doc-rederivation")])
json.dump(rows, open(ROOT / "findings" / "golden_vs_doc.json", "w"), indent=1)
