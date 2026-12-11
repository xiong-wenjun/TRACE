# STALE Core Governance Ablation Harness

This package (`src/trace/ablations/`) integrates the full `ReturnMemoryGovernor` (item-level validation, obligation-aware greedy selection, complete-view gate, cryptographic signing, and source-bound private readmission) with the STALE Type-II benchmark.

## Modules

- `core.py`: Single-intervention toggles (`CoreArm` and `Mechanisms`) for `trace`, `without_implicit_invalidation`, `without_dependency_scanner`, `without_grounded_verifier`, `without_obligation_selection`, `without_complete_view_gate`, and `without_source_bound_private_readmission`.
- `planning.py`: Per-probe isolated evidence catalog construction (700-character verbatim source spans), paginated single-question shortlisting, and requirement-group parsing bound to source offsets.
- `selection.py`: `StudyGovernor`, overriding only `_select_items` to implement relevance-ranked selection while preserving mandatory declarations, budgets, and coverage checks.
- `stale.py`: Maps STALE observations, explicit/implicit invalidations, obligation plans, and `agent1` departure private memories onto `ReturnMemoryGovernor` (with CVG bounded completion before fail-closed `RESET`) and `PrivateEpisodicMemory`, plus shared main-runner compilation (`compile_stale_governed_view`).
- `support_recovery.py`: Bounded per-probe paginated review for uncovered evidence groups over verified post-invalidation sources, keeping unresolved groups fail-closed.

## Default Context Budgets

- Public Return View: `B_n = 24` items, `B_c = 24,000` characters (`MAX_RETURN_ITEM_CHARS = 4,096` per item).
- Private episodic retrieval: `3` items, `3,600` serialized characters (`k1 = 5`, `k2 = 3`, `utility_weight = 0.0`).

## Execution

```bash
python3 scripts/experiments/run_stale_core_ablation.py \
  --mode preflight --config configs/ablations/stale_core_qwen200_v2.json \
  --output-dir results/stale_core_preflight

python3 scripts/experiments/run_stale_core_ablation.py \
  --config configs/ablations/stale_core_qwen200_v2.json \
  --output-dir results/stale_core_ablation
```
