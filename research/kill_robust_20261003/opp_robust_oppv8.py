"""Fan-out wrapper ``opp-robust-oppv8-v1``: checkpoint opponents run v8 (see :mod:`.opp_robust`)."""

from research.kill_robust_20261003.opp_robust import DOMAIN, make_spec

SPEC = make_spec("oppv8")
__all__ = ["DOMAIN", "SPEC"]
