# TRACE Codebase Map

## Core Governance Engine (`src/trace/`)

- `return_governance.py`: Item-level gates (`Auth`, `Fresh`, `Apply`, `Prov`), obligation–dependency graph (`ReturnObligationGraph`), cost-aware greedy set-cover selector, fail-closed coverage gate, HMAC-SHA256 Return View signing, and admission revalidation.
- `router_return_protocol.py`: Task DAG, membership lifecycle, obligations, shared workstate, departure checkpoint, and immutable post-absence checkpoint.
- `router_return_governance.py`: Bridges frozen Router checkpoints into `ReturnMemoryGovernor` (`compile_router_trace`) and renders matched return forks.
- `private_episodic_memory.py`: Principal-confined episodic memory bank, departure quarantine, and source-workstate-bound return readmission (`SBPR`).
- `unified_mas_contract.py`: Shared five-task-agent topology (`agent1` returning, `agent2`–`agent5` active) across all three benchmarks.
- `return_methods/`: Modular method registry for `Static`, `Restore`, `Reset`, `MemStrata` (`temporal/memstrata.py`), `MemTX` (`transactional/memtx.py`), `CUPMem` (`semantic_state/cupmem.py`), and `TRACE` (`governance/trace.py`).
- `memory_backends/`: Common admission adapters for `ScopedMem` (`asvm.py`), `Mem0` (`mem0.py`), `Memobase` (`memobase.py`), and `A-MEM` (`amem.py`).

## Benchmark Adapters

- **Memora**: `memora_return.py`, `memora_predicted.py`, `mas_return_pipeline.py`, `memora_statistics.py`.
- **STALE Type II**: `stale_type2_return.py`, `stale_type2_methods.py`, `stale_trace_ablations.py`, `stale_verifier_baselines.py`, `token_budget.py`, and `ablations/` (`core.py`, `planning.py`, `selection.py`, `stale.py`, `support_recovery.py`).
- **ManBench-Return**: `manbench_return.py`, `statistics.py`.

## Entry Points

- `eval.py`: Unified evaluation CLI (`manbench`, `stale`, `memora`, `memora-score`).
- `analyze.py`: Statistical reporting CLI (`manbench`, `memora`).
- `prepare_data.py`: Pinned dataset downloader and SHA-256 verifier.
- `scripts/experiments/`: Underlying Python runners for Memora, STALE Type II, CUPMem (STALE subset), ManBench-Return, and STALE core ablations.
- `scripts/launchers/`: Shell launchers for formal multi-stratum / multi-shard panels.
