# Open-model test (Qwen3-8B): stopped early, no result

The plan is in [`PROTOCOL.md`](PROTOCOL.md). I stopped the run after 3 of the 46 cases of the first round, because it was too slow on a machine with four
CPU cores and no GPU. The protocol counts only complete rounds, so **these three cases say nothing about the rule** and have not been scored.

They are in `runs/` so that the record is complete. The server ran with its key-value cache quantised to 8 bits (`-ctk q8_0 -ctv q8_0`) to fit in memory.
A test with an open-weights model is still part of the plan.
