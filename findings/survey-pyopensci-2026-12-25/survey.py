"""Two counts over the packages reviewed by pyOpenSci: AI-agent instruction files, and unexplained hard-coded test results.

    python survey.py list.txt CLONES_DIR     list.txt has one "owner/repo" per line; CLONES_DIR/owner+repo is a shallow clone

The clones are only read. Nothing in them is imported or run.
"""
import csv, os, subprocess, sys
from oracle_split.sources import scan

AGENT = ["AGENTS.md", "CLAUDE.md", ".claude/CLAUDE.md", ".github/copilot-instructions.md", "GEMINI.md", ".cursorrules"]
HERE = os.path.dirname(os.path.abspath(__file__))

rows = []
for line in open(sys.argv[1]):
    repo = line.split()[0]; d = os.path.join(sys.argv[2], repo.replace("/", "+"))
    head = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    found = scan([d])
    rows.append([repo, head[:10], " ".join(a for a in AGENT if os.path.exists(os.path.join(d, a))), len(found), sum(not r[4] for r in found)])
with open(os.path.join(HERE, "survey.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["repository", "commit", "agent_files", "tests_with_hard_coded_results", "of_those_no_comment_or_docstring"]); w.writerows(rows)

def report(name, rs):
    t, b = sum(r[3] for r in rs), sum(r[4] for r in rs); have = [r for r in rs if r[3]]
    print(f"{name}: {len(rs)} packages, {len(have)} with hard-coded results, {b} of {t} tests unexplained ({100 * b / max(t, 1):.0f}%)")
report("all", rows)
report("with agent files", [r for r in rows if r[2]])
