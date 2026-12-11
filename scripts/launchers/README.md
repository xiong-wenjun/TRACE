# Launcher Entry Points

Maintained shell launchers corresponding directly to the paper's evaluations:

- **Memora**:
  - `launch_memora_deepseek_three_departures.sh`
  - `launch_memora_qwen_backend_portability.sh`
- **STALE Type II**:
  - `launch_stale_qwen_six_governance.sh`
  - `launch_stale_qwen_memstrata_memtx.sh`
  - `launch_stale_qwen_cupmem.sh` (60-episode cost subset)
  - `launch_stale_qwen_trace_ablation200.sh`
  - `launch_stale_gemini_core.sh`
  - `launch_stale_deepseek_core.sh`
- **ManBench-Return**:
  - `launch_manbench_return_formal.sh`
  - `launch_manbench_gemini_memstrata_memtx.sh`
  - `launch_manbench_agent_scale_qwen_static_trace.sh`

All launchers source `environment.sh` and write local outputs under ignored `results/`.
