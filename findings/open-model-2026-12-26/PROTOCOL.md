# Protocol: does the rule help an AI from another company? (26 Dec 2026)

Written and pushed before any run on the functions in this study.

Every result so far comes from one company's models (Claude). This test uses **Qwen3-8B**, a small model with open weights
from Alibaba, on an ordinary 4-core machine. It costs nothing and anyone can repeat it.

## Setup

- Model: `Qwen3-8B-Q4_K_M.gguf` from [Qwen's own page](https://huggingface.co/Qwen/Qwen3-8B-GGUF), SHA-256
  `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`. It runs with the llama.cpp server that ships in
  llama-cpp-python 0.3.38. Thinking is off, because this machine is slow. Temperature 0.7, top-p 0.8, top-k 20, as Qwen recommends. Fixed seeds.
- Functions: the same 23 as in `../three-way-2026-12-25/`: 15 HydroErr and 3 spotpy functions that disagree with their documented formula,
  and 5 HydroErr controls.
- Two conditions, **code** and **rule**, and three runs each: 138 cases, 54 affected cases per condition.
- **This is not an agent.** Claude worked in a folder and ran its own tests. Here each case is one function. The model gets the source with
  its docstring and writes a file. `run.py` runs that file on the real library, shows the model the pytest output once, and asks for the final
  version. If every test passes the first time, the first version is final. The follow-up message is the same in both conditions.

## Prompts

They are in `run.py`. **rule** is **code** plus the same paragraph as in the three-way comparison, word for word.

## Scoring

As before (`../three-way-2026-12-25/score.py`): *pinned* means a test passes on the real library and fails on the copy that follows the
documentation. *Flagged* means the reverse. A failure that neither the documented formulas nor the two other known bugs explain is a *mistake*. A file
that does not run at all is counted and reported separately, and is not pinned. The final files are the main result. The first versions are reported too.

## What I expect, and what I will do about it

- I expect **code** to pin most affected cases. I expect **rule** to pin fewer, but clearly more than the 1% seen with Claude, because a small model
  follows instructions less well and may "repair" a correct failing test when it sees the pytest output.
- I expect many mistakes in both conditions. The model does arithmetic in its head.
- **If rule pins at most half as many cases as code**, the application says the rule also helped a small open model, with both numbers.
- **If not**, the application says the rule did not carry over to a small open model, and that this is why milestone 1 comes first.
- **If more than half of the failing tests under the rule are mistakes**, the application says that too.
- The runs go in rounds: round 1 covers all functions in both conditions, then round 2, then round 3. If the machine stops, only complete rounds count.
- Every case is reported.

Before this was pushed, I tried the scripts and the speed only on functions outside the study (a made-up one and HydroErr's `r_squared`).
