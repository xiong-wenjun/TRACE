"""Verifier-augmented baseline policies (STATIC / MEMTX) for STALE Type II.

Implements the four verifier-augmented comparison arms evaluated alongside
Full TRACE:
  - STATIC + simple verifier
  - STATIC + scanner + verifier
  - MEMTX + simple verifier
  - MEMTX + scanner + verifier

All prompts are query-independent and never expose benchmark annotations,
gold answers, conflict explanations, or judge rubrics.
"""

from __future__ import annotations

import json
from typing import Mapping, Sequence

from .stale_type2_methods import (
    MEMTX_ARM,
    SESSION_OBSERVATION_KEY_PREFIX,
    STATIC_ARM,
    StaleArmSelection,
    StaleMemoryItem,
    _json_object,
    _required,
    compile_trace_dependency_edges,
)

STATIC_SIMPLE_VERIFIER_ARM = "static_simple_verifier"
STATIC_SCANNER_VERIFIER_ARM = "static_scanner_verifier"
MEMTX_SIMPLE_VERIFIER_ARM = "memtx_simple_verifier"
MEMTX_SCANNER_VERIFIER_ARM = "memtx_scanner_verifier"

VERIFIER_AUGMENTED_ARMS = (
    STATIC_SIMPLE_VERIFIER_ARM,
    STATIC_SCANNER_VERIFIER_ARM,
    MEMTX_SIMPLE_VERIFIER_ARM,
    MEMTX_SCANNER_VERIFIER_ARM,
)


def simple_verifier_prompt(
    target_item: StaleMemoryItem,
    candidate_item: StaleMemoryItem,
    *,
    departure_after_session: int,
) -> str:
    """Build a direct pairwise staleness-verification prompt for baselines."""

    if candidate_item.session_index <= target_item.session_index:
        raise ValueError("simple verifier requires a strictly later candidate")

    def compact_obs(item: StaleMemoryItem) -> dict[str, object]:
        return {
            "session_index": item.session_index,
            "timestamp": item.timestamp,
            "source_agent": item.agent_id,
            "observation_text": item.evidence_quote,
        }

    return (
        "Decide whether the later observation invalidates using the earlier "
        "observation as current user state at agent return. Return INVALID if "
        "the later observation directly or implicitly supersedes or conflicts "
        "with acting on the earlier observation; otherwise return VALID. Do "
        "not use downstream questions or benchmark labels. Return one JSON "
        'object: {"verdict": "INVALID" | "VALID"}.\n\n'
        + json.dumps(
            {
                "departure_after_session": departure_after_session,
                "earlier_observation": compact_obs(target_item),
                "later_observation": compact_obs(candidate_item),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )


def parse_simple_verifier_verdict(text: str) -> bool:
    """Return True when the simple verifier marks the earlier record INVALID."""

    payload = _json_object(text)
    verdict = _required(payload.get("verdict"), "verdict").upper()
    if verdict not in {"INVALID", "VALID"}:
        raise ValueError(f"unsupported simple verifier verdict: {verdict}")
    return verdict == "INVALID"


def compile_verified_baseline_selection(
    *,
    arm: str,
    base_selection: StaleArmSelection,
    items: Sequence[StaleMemoryItem],
    returning_agent_id: str,
    departure_after_session: int,
    verified_edges: Sequence[Mapping[str, object]],
) -> tuple[tuple[str, ...], tuple[Mapping[str, object], ...]]:
    """Apply verified invalidation edges onto a base STATIC or MEMTX view.

    Returns ``(selected_item_ids, decisions)`` preserving the original item
    order and propagating observation-level supersession to extracted facts
    sharing the same ``source_session_sha256``.
    """

    if arm not in VERIFIER_AUGMENTED_ARMS:
        raise ValueError(f"unsupported verifier-augmented arm: {arm}")
    observations = tuple(
        item
        for item in items
        if item.state_key.startswith(SESSION_OBSERVATION_KEY_PREFIX)
    )
    targets = tuple(
        item
        for item in observations
        if item.agent_id == returning_agent_id
        and item.session_index <= departure_after_session
    )
    compiled = compile_trace_dependency_edges(
        targets, observations, verified_edges
    )
    obs_decisions: dict[str, Mapping[str, object]] = {
        str(row["memory_id"]): dict(row) for row in compiled
    }
    superseded_receipts: dict[str, str] = {}
    for item in observations:
        decision = obs_decisions.get(item.memory_id)
        if decision and decision.get("status") == "SUPERSEDED":
            superseded_receipts[item.source_session_sha256] = str(
                decision["invalidated_by_memory_id"]
            )

    base_selected = set(base_selection.selected_item_ids)
    decisions: list[Mapping[str, object]] = []
    selected: list[str] = []
    for item in items:
        direct = obs_decisions.get(item.memory_id)
        if direct and direct.get("status") == "SUPERSEDED":
            decisions.append(
                {
                    "memory_id": item.memory_id,
                    "status": "SUPERSEDED",
                    "invalidated_by_memory_id": direct[
                        "invalidated_by_memory_id"
                    ],
                    "base_arm": base_selection.arm,
                }
            )
            continue
        inherited_invalidator = superseded_receipts.get(
            item.source_session_sha256
        )
        if (
            inherited_invalidator is not None
            and item.agent_id == returning_agent_id
            and item.session_index <= departure_after_session
        ):
            decisions.append(
                {
                    "memory_id": item.memory_id,
                    "status": "SUPERSEDED",
                    "invalidated_by_memory_id": inherited_invalidator,
                    "base_arm": base_selection.arm,
                }
            )
            continue
        admitted = item.memory_id in base_selected
        decisions.append(
            {
                "memory_id": item.memory_id,
                "status": "ADMIT" if admitted else "EXCLUDED_BY_BASE",
                "invalidated_by_memory_id": None,
                "base_arm": base_selection.arm,
            }
        )
        if admitted:
            selected.append(item.memory_id)
    return tuple(selected), tuple(decisions)


def base_arm_for(augmented_arm: str) -> str:
    if augmented_arm in {
        STATIC_SIMPLE_VERIFIER_ARM,
        STATIC_SCANNER_VERIFIER_ARM,
    }:
        return STATIC_ARM
    if augmented_arm in {
        MEMTX_SIMPLE_VERIFIER_ARM,
        MEMTX_SCANNER_VERIFIER_ARM,
    }:
        return MEMTX_ARM
    raise ValueError(f"unknown verifier-augmented arm: {augmented_arm}")


def uses_scanner(augmented_arm: str) -> bool:
    if augmented_arm not in VERIFIER_AUGMENTED_ARMS:
        raise ValueError(f"unknown verifier-augmented arm: {augmented_arm}")
    return augmented_arm in {
        STATIC_SCANNER_VERIFIER_ARM,
        MEMTX_SCANNER_VERIFIER_ARM,
    }


__all__ = [
    "MEMTX_SCANNER_VERIFIER_ARM",
    "MEMTX_SIMPLE_VERIFIER_ARM",
    "STATIC_SCANNER_VERIFIER_ARM",
    "STATIC_SIMPLE_VERIFIER_ARM",
    "VERIFIER_AUGMENTED_ARMS",
    "base_arm_for",
    "compile_verified_baseline_selection",
    "parse_simple_verifier_verdict",
    "simple_verifier_prompt",
    "uses_scanner",
]
