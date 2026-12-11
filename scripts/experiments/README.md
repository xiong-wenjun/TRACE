# Experiment Entry Points

This directory contains the maintained Python experiment scripts invoked directly or through root `eval.py` and `analyze.py`.

## Memora

- `materialize_memora_return.py`: materialize frozen Memora return manifests.
- `generate_memora_mas_return.py`: build predicted-state checkpoints and generate independent method forks.
- `score_memora_generations.py`: score frozen generations independently using `gpt-5.6-terra`.
- `report_memora_return_statistics.py`: compute paired `P`, `F`, Criterion Acc., and `FAMA` aggregates.
- `run_memora_mas_return.py`: underlying Memora generation/scoring library used by the wrappers above.

## STALE Type II

- `materialize_stale_type2_mas_return.py`: build metadata-only five-agent sidecars without modifying official records.
- `run_stale_type2_mas_return.py`: run Early/Middle/Late strata and TRACE dependency ablations.
- `audit_stale_type2_mas_return.py`: audit label isolation, coverage, and digest contracts.
- `run_cupmem_stale.py`: run pinned unmodified upstream CUPMem on the 60-episode STALE cost subset.
- `run_stale_core_ablation.py`: run full-governor 7-arm core mechanism ablations (`src/trace/ablations/`).
- `run_stale_verifier_baselines.py`: run verifier-augmented `STATIC` and `MEMTX` baselines (`src/trace/stale_verifier_baselines.py`).
- `run_stale_matched_token_caps.py`: run matched per-episode actor-token cap sweeps (`0.5M / 1M / 2M`, `src/trace/token_budget.py`).

## ManBench-Return

- `run_manbench_return_batch.py`: run balanced Old-Valid/Old-Stale episodes and team-scale sweeps.
- `report_manbench_return_statistics.py`: report `Acc.`, `FRR`, `FAR`, `HTER`, and `RSR`.
