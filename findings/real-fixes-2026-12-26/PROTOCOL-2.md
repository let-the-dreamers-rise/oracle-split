# Repeat without hints

Written and pushed on 26 December 2026, after the first 18 sessions were scored and before any session of this repeat.

**Why.** In the first round the request named the option to cover, such as "both values of `square_root`". That may have led the sessions to the
bugs. This round asks for the same 13 functions and says nothing about options.

**What changes.** The words in brackets are deleted from LIST, in both prompts. Everything else stays: the prompts, the packages, the three
models, three runs each with and without the rule (18 new sessions), the scoring and the decision thresholds in `PROTOCOL.md`. Runs are saved in
`runs-no-hints/`.

**What I will report.** Locked in and caught, of 117 per condition, next to the first round. If the application quotes a catch rate, it quotes this
round's. A function whose tests never reach the bug counts as neither locked in nor caught, so I expect both numbers to be lower. The two open
disagreements are scored again with `--open`. This time that comparison is planned: I expect more failing tests with the rule than without.

**Isolation.** As before, and the repository's `.git` folder is moved away too. The session logs are not available on this machine. Instead, the
archive with the hidden material gets an old access time before the sessions start, and I check afterwards that nothing has read it.
