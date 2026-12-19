"""Re-runs the spec-blind HydroErr oracles and checks the failing set matches the triaged baseline."""
import json, pathlib
import pytest
pytest.importorskip("HydroErr")
from oracle_split.runner import run

ROOT = pathlib.Path(__file__).resolve().parents[1]

def test_hydroerr_failures_match_triaged_baseline():
    results = run([str(ROOT / "examples" / "hydroerr")], quiet=True)
    failing = sorted(r["name"] for r in results if r["status"] != "pass")
    expected = json.loads((ROOT / "baselines" / "hydroerr-2.1.0-failing.json").read_text())
    assert failing == expected
