"""Small, deterministic AST mutation of a single function.

A mutant is applied *in process*: the mutated function is compiled into the defining module's
globals and every loaded module attribute that pointed at the original object is re-pointed,
so `pkg.f`, `from pkg import f` (when imported after patching) and same-module callers all see it.
"""
from __future__ import annotations

import ast
import copy
import importlib
import inspect
import sys
import textwrap
from dataclasses import dataclass

from .spec import resolve

BINOP_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult,
              ast.Pow: ast.Mult, ast.FloorDiv: ast.Div, ast.Mod: ast.FloorDiv}
CMP_SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
            ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
CALL_SWAP = {"mean": "median", "median": "mean", "sum": "mean", "nansum": "nanmean",
             "nanmean": "nanmedian", "max": "min", "min": "max", "nanmax": "nanmin", "nanmin": "nanmax",
             "log": "log10", "log10": "log", "std": "var", "var": "std", "argmax": "argmin",
             "argmin": "argmax", "abs": None, "sqrt": None, "fabs": None, "absolute": None}


@dataclass
class Mutant:
    idx: int
    line: int
    op: str


def _func_node(src):
    tree = ast.parse(src)
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return tree, n
    raise ValueError("no function in source")


def _sites(fn_node):
    """Yield (path-independent) mutation sites in a stable order."""
    sites = []
    skip_doc = None
    if fn_node.body and isinstance(fn_node.body[0], ast.Expr) and isinstance(getattr(fn_node.body[0], "value", None), ast.Constant):
        skip_doc = fn_node.body[0].value
    skip = set()
    for d in fn_node.decorator_list + fn_node.args.defaults + [k for k in fn_node.args.kw_defaults if k is not None]:
        skip.update(id(x) for x in ast.walk(d))
    if fn_node.returns is not None:
        skip.update(id(x) for x in ast.walk(fn_node.returns))
    for a in fn_node.args.args + fn_node.args.kwonlyargs:
        if a.annotation is not None:
            skip.update(id(x) for x in ast.walk(a.annotation))
    for node in ast.walk(fn_node):
        if node is fn_node or id(node) in skip:
            continue
        if isinstance(node, ast.BinOp) and type(node.op) in BINOP_SWAP:
            sites.append((node, "binop", f"{type(node.op).__name__}->{BINOP_SWAP[type(node.op)].__name__}"))
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in CMP_SWAP:
            sites.append((node, "cmp", f"{type(node.ops[0]).__name__}->{CMP_SWAP[type(node.ops[0])].__name__}"))
        elif isinstance(node, ast.Constant) and node is not skip_doc and type(node.value) in (int, float) and not isinstance(node.value, bool):
            sites.append((node, "const+1", f"{node.value!r}->{node.value + 1!r}"))
            if node.value != 0:
                sites.append((node, "const0", f"{node.value!r}->0"))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            sites.append((node, "neg", "drop unary minus"))
        elif isinstance(node, ast.BoolOp):
            sites.append((node, "bool", f"{type(node.op).__name__}->{'Or' if isinstance(node.op, ast.And) else 'And'}"))
        elif isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
            if name in CALL_SWAP and node.args:
                new = CALL_SWAP[name]
                sites.append((node, "call", f"{name}->{new or 'identity'}"))
    sites.sort(key=lambda s: (getattr(s[0], "lineno", 0), getattr(s[0], "col_offset", 0), s[1], s[2]))
    return sites


class _Apply(ast.NodeTransformer):
    def __init__(self, target, kind):
        self.target, self.kind = target, kind

    def generic_visit(self, node):
        node = super().generic_visit(node)
        if node is not self.target_copy:
            return node
        k = self.kind
        if k == "binop":
            node.op = BINOP_SWAP[type(node.op)]()
        elif k == "cmp":
            node.ops = [CMP_SWAP[type(node.ops[0])]()]
        elif k == "const+1":
            node.value = node.value + 1
        elif k == "const0":
            node.value = 0
        elif k == "neg":
            return node.operand
        elif k == "bool":
            node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        elif k == "call":
            name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
            new = CALL_SWAP[name]
            if new is None:
                return node.args[0]
            if isinstance(node.func, ast.Attribute):
                node.func.attr = new
            else:
                node.func.id = new
        return node


def _source(obj):
    raw = inspect.unwrap(obj)
    return textwrap.dedent(inspect.getsource(raw)), raw


def list_mutants(target):
    _, _, obj = resolve(target)
    src, _ = _source(obj)
    _, fn = _func_node(src)
    return [Mutant(i, getattr(n, "lineno", 0), f"{kind}:{desc}") for i, (n, kind, desc) in enumerate(_sites(fn))]


def mutated_source(target, idx):
    _, _, obj = resolve(target)
    src, raw = _source(obj)
    tree, fn = _func_node(src)
    sites = _sites(fn)
    node, kind, desc = sites[idx]
    tr = _Apply(node, kind)
    tr.target_copy = node
    tree = tr.visit(tree)
    ast.fix_missing_locations(tree)
    return tree, raw, desc


def apply(target, idx):
    """Patch the live process so `target` is replaced by mutant `idx`. Returns description."""
    mod, qual, obj = resolve(target)
    top = mod.__name__.split(".")[0]
    importlib.import_module(top)
    tree, raw, desc = mutated_source(target, idx)
    fn = tree.body[[i for i, n in enumerate(tree.body) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))][0]]
    fn.decorator_list = []  # re-wrap below with the original wrapper chain if any
    code = compile(ast.Module(body=[fn], type_ignores=[]), filename=f"<mutant {target}#{idx}>", mode="exec")
    g = raw.__globals__
    ns = {}
    exec(code, g, ns)
    new = ns[fn.name]
    if raw.__closure__:
        raise RuntimeError("closures not supported")
    new.__qualname__ = raw.__qualname__
    # Swap the code object in place: every reference (package namespace, `from x import f`,
    # same-module callers, functools.wraps wrappers) points at this one function object.
    raw.__code__ = new.__code__
    raw.__defaults__ = new.__defaults__
    raw.__kwdefaults__ = new.__kwdefaults__
    return desc
