# TRACE Method Reference

## Claim Boundary

TRACE governs a single authenticated **RETURN** event in an evolving multi-agent system: agent `agent1` departs from its role, active teammates (`agent2`–`agent5`) continue updating the shared workspace during the absence interval, and a fresh workload instance of the same principal and role re-enters at return.

## Governance Pipeline

TRACE (Temporal Return Admission under Context Evolution) compiles a bounded, signed Return View across four stages:

1. **Capture (`D_a ⊕ Δ`)**: Freeze one immutable post-absence checkpoint combining the departure checkpoint with absence-period updates; keep private episodic memory quarantined.
2. **Validate & Resolve Invalidation**: Apply explicit lifecycle checks (epoch bounds, validity interval, supersession/revocation links) and two-stage implicit invalidation (high-recall dependency scanner + grounded pairwise verifier). Evaluate four item-level predicates: `Auth`, `Fresh`, `Apply`, and `Prov`.
3. **Cover Obligations under Budget**: Construct the obligation–dependency graph `G_O`, reserve mandatory open obligations and progress frontiers, and greedily cover uncovered required/critical dependencies under item-count (`B_n`) and character (`B_c`) limits. Enforce fail-closed behavior (`RESET` or `BLOCK`) if coverage thresholds (`γ`, `ρ`) cannot be satisfied.
4. **Sign & Readmit**: Cryptographically sign the Return View (bound to cycle, principal, role, task, epoch, expiry, and item digest), revalidate before exposure, and readmit private episodic experiences only when their bound work-state source survives in the signed Return View.

## Agent Topology

Memora, STALE Type II, and ManBench-Return share one five-task-agent topology (`N_task = 5`: one returning agent `agent1` and four active agents `agent2`–`agent5`). Active agents execute independently in deterministic serial order with isolated contexts; the scheduler, conflict verifier, and judge are not task agents.

- **Memora**: Pre-departure sessions up to the 25%, 50%, or 75% boundary are assigned to `agent1`; absence sessions are assigned to `agent2`–`agent5` in chronological round-robin order.
- **STALE Type II**: `agent1` departs immediately after the old-evidence session and returns after all 50 sessions, before the three native probes. Early (0–4), Middle (5–9), and Late (10–14) are chronological departure strata.
- **ManBench-Return**: `agent1` answers independently before departure; during absence, `agent2`–`agent5` either promote the misleading answer under an unchanged question (`Old-Valid`) or independently solve the cyclically next task example (`Old-Stale`).

## Comparison Methods

| Paper Name | Internal Key | Mechanism |
| --- | --- | --- |
| Static | `static` / `static_no_churn` | Unfiltered shared-state retrieval without return admission |
| Restore | `restore_old` | Full pre-departure checkpoint reinstatement |
| Reset | `reset` | Empty inherited return memory |
| MemStrata | `memstrata` | Mechanism-faithful bitemporal assertion-ledger reimplementation |
| MemTX | `memtx` | Mechanism-faithful transactional belief-commit reimplementation |
| CUPMem | `cupmem_full` (vendored) | Unmodified pinned upstream write-time consolidation pipeline (STALE 60-episode subset) |
| TRACE | `trace` | Return-time evidence-grounded temporal memory admission |

## Fairness & Leakage Contract

- All methods branch from the identical immutable post-absence checkpoint per episode.
- Actors and governance components never see gold answers, answer keys, relevant-session annotations, conflict explanations, or judge rubrics.
- Independent evaluators (`gpt-5.6-terra` for Memora and STALE; exact label match for ManBench-Return) run only after actor generations are frozen.
