"""Score the instruction-file sessions with ../three-way-2026-12-25/score.py. --check compares with scores.json."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "three-way-2026-12-25"))
import score

runs = os.path.join(HERE, "runs")
score.main({s: os.path.join(runs, s, "test_generated.py") for s in os.listdir(runs)}, os.path.join(HERE, "scores.json"))
