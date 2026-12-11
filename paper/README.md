# Paper Artifacts

## `figures/`

`generate_qwen_stale60_cost_figures.py` regenerates the 60-episode STALE Type II accuracy-vs-token figure and CSV corresponding to Table 6 and Table 7 of the paper (Qwen3.5-122B-A10B, all 60 planned episodes retained in the denominator).

```bash
python3 paper/figures/generate_qwen_stale60_cost_figures.py --output-dir paper/figures
```
