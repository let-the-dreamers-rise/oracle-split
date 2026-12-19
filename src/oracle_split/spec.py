"""Build a *spec pack* for a function: everything an oracle author may read, and nothing else.

The spec pack is the isolation boundary. It holds the signature, the docstring and the
module docstring. It never holds the function body. Doctest-style examples inside the
docstring are kept but marked UNTRUSTED, because their outputs are usually produced by
running the code itself, which is exactly the circular source the tool avoids.
"""
from __future__ import annotations

import importlib
import inspect
import json
import re
from dataclasses import dataclass, asdict

EXAMPLE_RE = re.compile(r"^\s*(>>>|\.\.\.)", re.M)


def resolve(target: str):
    """'pkg.mod:func' or 'pkg.mod.func' -> (module, qualname, object)."""
    if ":" in target:
        mod_name, qual = target.split(":", 1)
    else:
        mod_name, _, qual = target.rpartition(".")
    mod = importlib.import_module(mod_name)
    obj = mod
    for part in qual.split("."):
        obj = getattr(obj, part)
    return mod, qual, obj


@dataclass
class SpecPack:
    target: str
    signature: str
    docstring: str
    untrusted_examples: list[str]
    module_doc: str

    def to_markdown(self) -> str:
        out = [f"# Spec pack: `{self.target}`", "", "## Signature", "```python",
               f"def {self.target.split(':')[-1].split('.')[-1]}{self.signature}", "```", "",
               "## Docstring (examples removed)", "```", self.docstring.strip() or "(none)", "```", ""]
        if self.untrusted_examples:
            out += ["## UNTRUSTED examples", "Outputs below were most likely produced by running the code. "
                    "Do not use them as expected values.", "```"] + self.untrusted_examples + ["```", ""]
        if self.module_doc.strip():
            out += ["## Module docstring", "```", self.module_doc.strip()[:3000], "```"]
        return "\n".join(out) + "\n"


def split_examples(doc: str) -> tuple[str, list[str]]:
    keep, examples, in_ex = [], [], False
    for line in doc.splitlines():
        if EXAMPLE_RE.match(line):
            in_ex = True
            examples.append(line.strip())
            continue
        if in_ex and line.strip() and not line.strip().endswith(":") and not re.match(r"^[A-Z][a-z]+\s*$", line.strip()):
            # output lines of an example block
            examples.append(line.strip())
            continue
        in_ex = False
        keep.append(line)
    return "\n".join(keep), examples


def spec_pack(target: str) -> SpecPack:
    mod, qual, obj = resolve(target)
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        sig = "(...)"
    doc = inspect.getdoc(obj) or ""
    doc, examples = split_examples(doc)
    return SpecPack(target=f"{mod.__name__}:{qual}", signature=sig, docstring=doc,
                    untrusted_examples=examples, module_doc=inspect.getdoc(mod) or "")


def spec_json(target: str) -> str:
    return json.dumps(asdict(spec_pack(target)), indent=2)
