"""Find test functions that check hard-coded results and say nothing about where the numbers came from.

A "hard-coded result" is a decimal number with at least four significant digits inside an assert or a
comparison helper (approx, isclose, allclose, assert_*), directly or through a local variable. Numbers passed to
the function under test are inputs and do not count. A test counts as "unexplained" if it holds one and has no
comment and no docstring at all: not in the function, not on the lines directly above it, not on its class. This is
a lower bound, because a comment may be about something else. It does not judge whether a number is right.
"""
from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

HELPER = re.compile(r"approx|isclose|allclose|close_to|almost|^assert_|^assertE|^assertA")


WRAPPERS = {"array", "asarray", "abs", "fabs", "absolute", "all", "any", "list", "tuple", "float", "float64", "Quantity", "round"}


def _digits(text: str) -> int:
    return len(re.sub(r"[eE].*$", "", text).replace(".", "").replace("_", "").strip("0"))


def _is_result(node, src) -> bool:
    if not (isinstance(node, ast.Constant) and isinstance(node.value, float)):
        return False
    text = ast.get_source_segment(src, node) or ""
    return _digits(text) >= 4


def _name(call) -> str:
    return getattr(call.func, "attr", getattr(call.func, "id", ""))


def _results(node, env, src, seen=()):
    """Hard-coded results in the value being compared. Arguments of the function under test are inputs, so skip them."""
    if _is_result(node, src):
        yield node
    elif isinstance(node, ast.Name) and node.id in env and node.id not in seen:
        for v in env[node.id]:
            yield from _results(v, env, src, (*seen, node.id))
    elif isinstance(node, ast.Call):
        if HELPER.search(_name(node)) or _name(node) in WRAPPERS:
            for a in node.args:  # keywords such as rtol= are tolerances, not results
                yield from _results(a, env, src, seen)
    else:
        for c in ast.iter_child_nodes(node):
            yield from _results(c, env, src, seen)


def _hardcoded(fn, src):
    env = {}
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    env.setdefault(t.id, []).append(n.value)
    found = {}
    for n in ast.walk(fn):
        if isinstance(n, ast.Assert):
            roots = [n.test]
        elif isinstance(n, ast.Call) and HELPER.search(_name(n)):
            roots = [n]
        else:
            continue
        for r in roots:
            found.update((id(c), c) for c in _results(r, env, src))
    return list(found.values())


def scan_source(src: str):
    """Yield (name, line, number of hard-coded results, explained) for each test with a hard-coded result."""
    tree = ast.parse(src)
    comments = {t.start[0] for t in tokenize.generate_tokens(io.StringIO(src).readline)
                if t.type == tokenize.COMMENT and not re.match(r"#\s*(noqa|type:|fmt:|pylint|pragma|ruff|nopep8)", t.string)}

    def visit(body, cls_doc):
        for n in body:
            if isinstance(n, ast.ClassDef):
                yield from visit(n.body, cls_doc or bool(ast.get_docstring(n)))
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test"):
                hits = _hardcoded(n, src)
                if not hits:
                    continue
                first = min([n.lineno, *(d.lineno for d in n.decorator_list)])
                above = first - 1
                while above in comments:
                    above -= 1
                explained = cls_doc or bool(ast.get_docstring(n)) or any(first - 1 <= c <= n.end_lineno for c in comments) or above < first - 1
                yield n.name, n.lineno, len(hits), explained

    yield from visit(tree.body, False)


def scan(paths):
    rows = []
    for p in paths:
        p = Path(p)
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*.py") if f.name.startswith("test") or f.stem.endswith("_test"))
        for f in files:
            try:
                rows += [(str(f), *r) for r in scan_source(f.read_text(encoding="utf-8"))]
            except (SyntaxError, UnicodeDecodeError, tokenize.TokenError):
                continue
    return rows
