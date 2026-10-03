"""Fan-out wrapper ``opp-robust-base-v1``: opponents as rostered (see :mod:`.opp_robust`)."""

from research.kill_robust_20261003.opp_robust import DOMAIN, make_spec

SPEC = make_spec("base")
__all__ = ["DOMAIN", "SPEC"]
