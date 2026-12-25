---
name: docs-only-tests
description: Write tests for a documented Python function from its documentation only, so the tests cannot copy the function's own mistakes. Use when asked to add tests to scientific or numerical code that documents its formulas.
---

# Docs-only tests

**Try the rule in [`AGENTS-snippet.md`](../../AGENTS-snippet.md) first.** It is one paragraph, it lets the AI see the code, and it
worked about as well (2 of 162 locked in, against 0 of 162 here). Use this stricter version when you want the tests written
without sight of the code.

Tests written while reading the code tend to assert whatever the code returns. If the formula is
wrong, the test then protects the mistake. Work in this order instead.

1. **Get the spec, not the source.** Run `oracle-split spec package.module:function > SPEC.md`. It
   prints the signature, docstring and documented formulas, and leaves out the body.
2. **Write the tests in a fresh session that sees only `SPEC.md`.** Do not open, import or run the
   library while writing them.
3. **Name a source for every expected value:** a documented formula, a documented range, a
   reference library or paper, or a mathematical identity. "The function returned it" is not a
   source. If the documentation does not say, write no test and list the function as not checkable.
4. **Compute expected values from the source,** in the test, with plain NumPy. Treat example outputs
   in docstrings as untrusted, because they are often pasted from the code.
5. **Run the tests against the library.** Do not edit a failing test to make it pass.
6. **Triage each failure by hand.** Decide between a wrong test, wrong documentation and wrong code.
   A failure is a candidate, not a bug. Check open issues before you report it.
7. **Then do a normal review with the code visible.** Docs-only tests cannot see bugs in behaviour
   that is not documented.

Limits: the model may remember a public library from training, and step 2 is an instruction, not a
sandbox. Evidence so far is small: see `findings/three-way-2026-12-25/`.
