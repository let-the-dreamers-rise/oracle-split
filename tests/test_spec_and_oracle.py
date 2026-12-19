import pytest
from oracle_split import oracle, approx_equal, OracleFailure
from oracle_split.spec import spec_pack

def test_spec_pack_hides_body_and_marks_doctests():
    import statistics
    sp = spec_pack("statistics:mean")
    md = sp.to_markdown()
    assert "def mean" not in md or "return" not in md.split("def mean", 1)[-1][:200]
    assert "UNTRUSTED" in md or not sp.untrusted_examples

def test_oracle_requires_external_source():
    with pytest.raises(Exception):
        @oracle("statistics:mean", kind="identity", source="code")
        def _bad(impl): pass

def test_approx_equal_nan_aware():
    approx_equal(float("nan"), float("nan"))
    with pytest.raises(OracleFailure):
        approx_equal(1.0, 2.0)
