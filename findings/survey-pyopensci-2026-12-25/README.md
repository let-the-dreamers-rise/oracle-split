# Where do expected values come from in reviewed research packages? (25 Dec 2026)

pyOpenSci reviews scientific Python packages. I took its public package list (16 Dec 2026): 81 packages, 77 on GitHub, 76
reachable. `survey.csv` gives the commit read for each one. Nothing was installed or run.

- **11 of 76 have an instruction file for AI coding agents** at the usual path (`AGENTS.md`, `CLAUDE.md`,
  `.github/copilot-instructions.md`). I read all of them. Nearly all tell the agent to write or run tests, and some set a coverage
  floor. **None says where a test's expected value should come from.**
- **40 of 76 have tests with a hard-coded result** of at least four significant digits. Of those 1,017 tests, **374 (37%) have no
  comment and no docstring**, so a reader cannot see where the number came from. Without the largest contributor
  (PyAutoGalaxy, 91) it is 283 of 885 (32%).

## How to read this

- **This does not say that any of these numbers is wrong.** Many are easy to check by hand, and a regression test is a fair choice.
- The count is an approximation in both directions. Any comment at all counts as an explanation. The source can also be in
  a commit message, a paper or a notebook that the count does not see. I read a random sample of 14 listed tests, and all 14 did
  compare with a bare number.
- Tests that read expected values from data files or image baselines are not counted.
- Packages are listed so that the count can be repeated, not to rank them.

To repeat it, clone the repositories in `survey.csv` and run `python survey.py list.txt CLONES_DIR`.
