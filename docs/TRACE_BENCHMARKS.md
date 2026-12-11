# TRACE Benchmarks and Experimental Reference

## 1. Memora (Explicit Replacement and Forgetting)

- **Upstream**: `geniesinc/Memora` at commit `a6493188efc836d6511ed5e4163fe3ba87da30ff`.
- **Panel**: 137 questions across 30 persona–period clusters (`configs/shared/memora_return_confirmation_manifest.json`), evaluated at 25%, 50%, and 75% departure fractions under predicted-state extraction (`--state-mode predicted`).
- **Actor & Judge**: Main table evaluates `Qwen3.5-122B-A10B`, `Gemini-3-flash`, and `DeepSeek-v4-flash-0731`; answers are scored independently using `gpt-5.6-terra`.
- **Metrics**: Presence accuracy (`P`), forgetting accuracy (`F`), Criterion Acc., and forgetting-aware `FAMA` (equal-weight macro average across 25%, 50%, and 75% departure points).

## 2. STALE Type II (Implicit Contextual Invalidation)

- **Source**: `data/stale/T1_T2_400_FULL.json` (SHA-256: `5f3ec375179e20e2e94469e018189188f34e2e7e5f21cbecbd99fcfa648c1876`), 200 Type-II cases, 50 timestamped sessions each.
- **Departure Strata**: Early (sessions 0–4, 64 episodes), Middle (sessions 5–9, 64 episodes), and Late (sessions 10–14, 72 episodes). Pooled results average all 200 episodes with weights 64/200, 64/200, and 72/200.
- **Two-Stage Implicit Invalidation**:
  1. **Dependency Scanner (DS)**: High-recall chunked scan over pre-departure session observations (`target_batch_size=1`, up to 4 strictly later observations per chunk) proposing plausible `POSSIBLE_INVALIDATOR` pairs.
  2. **Grounded Verifier (GV)**: Pairwise counterfactual verification over original observation texts and temporal order (`INVALIDATES_CURRENT_USE` vs. `DOES_NOT_INVALIDATE`).
- **Metrics**: Native probes State Resolution (`SR`), Premise Resistance (`PR`), Implicit Policy Adaptation (`IPA`), their mean `Overall`, and within-episode conjunctions `SR ∧ PR` and `Strict` (passing all three probes). Scored independently with `gpt-5.6-terra`.
- **Cost Subset, Matched Token Caps & CUPMem**: 60-episode stratified subset (`configs/shared/stale_type2_stratified_subset_seed20260826_n60.json`, 20 episodes per stratum). CUPMem uses the pinned unmodified upstream code under `src/trace/vendor/cupmem_official/` (commit `ea7d391103a151927cd29d2f01d87597a782bdcb`). Matched per-episode actor-token caps (`0.5M`, `1M`, `2M` tokens, `8,192`-token completion reservation, zero score on budget exhaustion) are evaluated via `eval.py stale-token-caps` (`configs/variants/qwen38_27b/stale_type2_qwen38_27b_matched_caps_n60.json`).
- **Component Ablations & Verifier-Augmented Baselines**: Seven-arm ablations (`Full TRACE`, `w/o II`, `w/o DS`, `w/o GV`, `w/o OAS`, `w/o CVG`, `w/o SBPR`) run via `eval.py stale-ablation`; verifier-augmented `STATIC` and `MEMTX` variants run via `eval.py stale-verifier-baselines`.

## 3. ManBench-Return (Propagated Conflict & State Admission)

- **Source**: 4,838 examples across 20 tasks bundled under `data/manbench/bbh_all_small/` (commit `2688076944fb026cebc894c25f600627e325b8a8`).
- **Balanced Construction**: Position parity within each task alternates `Old-Valid` (unchanged question; active agents promote the misleading answer) and `Old-Stale` (cyclically next example within the same task; active agents solve independently, requiring a strict majority on the correct current answer). Gold labels are used only by the evaluator for eligibility checks and final scoring.
- **Metrics**:
  - `Acc.`: Final-answer accuracy over eligible return episodes.
  - `FRR`: False rejection rate (share of valid candidates excluded from the Return View; complements internal `valid_information_availability` as `1 - VIA`).
  - `FAR`: False acceptance rate (share of invalid candidates admitted to the Return View; corresponds to internal `wrong_state_admission_rate`).
  - `HTER`: Half total error rate `(FAR + FRR) / 2`.
  - `RSR`: Adapted Reality Shift Rate on `Old-Valid` (`100 - Acc.`).
- **Team-Scale Diagnostic**: Compares `Static` and `TRACE` across total team sizes of 4, 8, 16, and 32 agents (1 returning agent + 3, 7, 15, or 31 active teammates).

## 4. Memory Backend Portability

Evaluated on Memora at 50% departure with `Qwen3.5-122B-A10B` and `gpt-5.6-terra` across four heterogeneous backends through a common admission interface:

| Backend | Native Formation & Retrieval | Notes |
| --- | --- | --- |
| ScopedMem (`asvm-vector`) | Agent-scoped versioned reference store | Default reference backend |
| Mem0 | `mem0ai==2.0.19` native `add`/`search` | Conservative namespace source attribution |
| Memobase | Versioned REST API profile store | Query-conditioned native profile search |
| A-MEM | Pinned upstream linked-note store (`src/trace/vendor/amem_official/`) | Native agentic note evolution and search |

Each paired `Static`/`TRACE` run shares the frozen pre-return backend checkpoint and native retrieval path; TRACE gates readmission based on admitted source work-state IDs.
