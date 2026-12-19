"""oracle-split: test oracles whose expectations do not come from the code under test."""
from .oracle import oracle, Oracle, REGISTRY, approx_equal, OracleFailure
__all__ = ["oracle", "Oracle", "REGISTRY", "approx_equal", "OracleFailure"]
__version__ = "0.1.0"
