# Canonical Model Configurations

Each model directory provides canonical settings aligned with the paper's main evaluation:

| Directory | Memora | ManBench-Return | STALE Type II |
| --- | --- | --- | --- |
| `qwen35_122b_a10b` | `memora.json` (137Q, 25/50/75%) | `manbench.json` (6-method balanced full panel) | `stale_type2.json` (6-method 200-record T2 split) |
| `gemini_3_flash` | uses shared manifest + CLI | `manbench.json` (6-method balanced full panel) | `stale_type2.json` (Early stratum; Middle/Late in `../variants/`) |
| `deepseek_v4_flash_0731` | uses shared manifest + CLI | `manbench.json` (6-method balanced full panel) | `stale_type2.json` (Early stratum; Middle/Late in `../variants/`) |

Multi-stratum STALE panels, the 60-episode CUPMem cost subset, and the ManBench team-scale sweep live under `../variants/`.
