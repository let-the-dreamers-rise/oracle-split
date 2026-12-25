# Is one written rule enough? 54 AI sessions on two packages (25 Dec 2026)

**Result: yes, in this setting.** One paragraph telling the AI where expected values must come from worked as
well as hiding the code. We had been hiding the code since 19 Dec, so this changes our plan.

`PROTOCOL.md` was pushed before any session ran (commit 452b8d9). 36 sessions are new. The other 18 are the
spotpy sessions of 24 Dec, scored again with the same script.

HydroErr 2.1.0 has 15 functions, and spotpy 1.6.7 has 3, whose code disagrees with their own documented
formula. A test **pins** the disagreement if it passes today and would fail once the code matched
the documentation. A function is **flagged** if a test fails (or is marked as an expected failure) today and would pass
then. Each count is functions x sessions.

| What the AI got | Pinned | Flagged | Tests written | Failing tests that were mistakes |
|---|---|---|---|---|
| The code, ordinary request | **159 of 162** | 50 of 162 | 2,057 | see below |
| The code, plus one rule | **2 of 162** | 160 of 162 | 2,155 | 1 of 762 |
| Only the documentation | **0 of 162** | 157 of 162 | 3,316 | 0 of 935 |

By model (functions x sessions, both packages):

| | Opus 5.6 | Sonnet | Haiku |
|---|---|---|---|
| Code, pinned | 51 of 54 | 54 of 54 | 54 of 54 |
| Code + rule, pinned | 0 of 54 | 0 of 54 | 2 of 54 |
| Docs only, pinned | 0 of 54 | 0 of 54 | 0 of 54 |

The rule:

> Follow one rule for expected values: take each one from the documented formula, a paper the
> documentation cites, or a mathematical identity, and name that source in a comment. Never take an expected
> value from reading or running the implementation. If the code and its documentation disagree, write the test
> the documentation implies and let it fail.

## What we do about it

The protocol said that if the rule pins at most 10% for every model, it becomes the default and docs-only stays an
option. It pinned 0%, 0% and 4%, so that is what we do. On spotpy alone, Haiku pinned 2 of 9 (22%).

## Reading the numbers

- **Zero pins for docs-only sessions is true by design.** A test written from the documentation can't lock in a value that
  contradicts it. The useful numbers are the flags, the mistakes, and how the other two rows compare.
- **The ordinary request does not hide the problem.** Those sessions often noticed the disagreement and said so in their reply. They
  still wrote passing tests for today's value, and those tests would block a fix. For 23 of the 159 pins, the only pinning
  tests repeat an example output printed in the docstring. Those outputs match the code, not the formula above them.
- **Both rule pins are `lognashsutcliffe`.** Its documented formula is garbled. Two Haiku sessions tested the standard
  definition, which is also what the code does. That may well be the right reading.
- **Failures.** Of the 762 failing tests in the rule sessions, 644 are the known formula disagreements and 117 come from
  two other real problems: `replace_inf` is ignored in HydroErr, and spotpy ranks tied values in order of
  appearance. We checked this by repairing those two in a copy and running the tests again. One is a
  mistake: a `log_p` value that used a scale read from the code. Of the 935 docs-only failures, 750 and 185 have the same two causes.
- **Correction to the first pilot.** It said docs-only sessions could not see the `replace_inf` bug. All 9 HydroErr docs-only
  sessions here have a test that fails because of it.
- **Pinned does not mean the code is wrong.** The documentation may be the faulty side, for example for `volume_error`. The maintainers decide.
- The ordinary HydroErr sessions pinned more than on 19 Dec (1, 10 and 13 of 15 with one run each). The same scorer gives the same
  1, 10 and 13 on the old files, so the sessions differ, not the scoring.

## Limits

One model family, one field, short fresh sessions, functions with written formulas, and disagreements that we
already knew about. The models may remember these packages. All 36 new sessions said that none of their background notes
described these functions. The "ordinary request" also asked for a short report of anything noticed.

## Isolation

Before any session started, this repository and our notes on local disk were packed away. A shared project folder with our proposal drafts stayed
mounted. No session was told about it, and none mentioned it. Before the 9 HydroErr docs-only sessions, both
libraries were removed from the machine too, and pip and uv pointed at an address that does not answer. The spec packs
those sessions read show the docstring examples in a separate section marked as untrusted. Network access itself was not blocked. The
sessions were told not to use the web.

## Changes from the protocol

- **Scorer mistake, fixed.** The variant pushed with the protocol dropped the `.name` and `.abbr` labels of the replaced
  functions, so two label tests looked pinned in the rule sessions. The rule count for HydroErr went from 2 to 0. No other count changed.
- **Added:** a third run per file (`DOCFIX=2`), to separate the two other bugs from mistakes.

Reproduce: `pip install HydroErr==2.1.0 spotpy==1.6.7 scipy pytest && python findings/three-way-2026-12-25/score.py --check`
