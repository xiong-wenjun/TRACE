"""Single-intervention definitions for the seven-arm STALE governance ablation."""

from dataclasses import dataclass
from enum import Enum


class CoreArm(str, Enum):
    TRACE = "trace"
    NO_IMPLICIT = "without_implicit_invalidation"
    NO_SCANNER = "without_dependency_scanner"
    NO_VERIFIER = "without_grounded_verifier"
    NO_SELECTION = "without_obligation_selection"
    NO_GATE = "without_complete_view_gate"
    NO_PRIVATE = "without_source_bound_private_readmission"


@dataclass(frozen=True)
class Mechanisms:
    implicit_invalidation: bool = True
    dependency_scanner: bool = True
    grounded_verifier: bool = True
    obligation_selection: bool = True
    complete_view_gate: bool = True
    source_bound_private_readmission: bool = True

    @classmethod
    def for_arm(cls, arm: CoreArm | str) -> "Mechanisms":
        arm = CoreArm(arm)
        return cls(
            implicit_invalidation=arm != CoreArm.NO_IMPLICIT,
            dependency_scanner=arm != CoreArm.NO_SCANNER,
            grounded_verifier=arm != CoreArm.NO_VERIFIER,
            obligation_selection=arm != CoreArm.NO_SELECTION,
            complete_view_gate=arm != CoreArm.NO_GATE,
            source_bound_private_readmission=arm != CoreArm.NO_PRIVATE,
        )
