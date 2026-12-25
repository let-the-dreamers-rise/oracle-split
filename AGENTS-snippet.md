# A section for your project's AGENTS.md or CLAUDE.md

Copy the block below. In our test on one package it cut the functions whose mistakes were locked in by AI-written tests
from 105 of 135 to 0 of 135. Method and limits: [`findings/agents-file-2026-12-25/`](findings/agents-file-2026-12-25/).

```markdown
## Expected values in tests

- Take every expected value from the documented formula, a paper the documentation cites, or a
  mathematical identity. Name that source in a comment next to the value.
- Never take an expected value from reading or running the implementation. Example outputs in docstrings
  and values in existing tests may have come from running the code, so they are not sources.
- If the code and its documentation disagree, write the test the documentation implies, let it fail,
  and say so.
```

A failing test is a question for the maintainer: the code may be wrong, or the documentation may be. The rule gives you
nothing where the documentation does not say what the result should be, and it does not fix tests you already have.
