# Provider Setup and Reproduction Notes

## Configuration Layout

- `configs/models/`: Canonical model and benchmark configurations.
- `configs/shared/`: Frozen dataset manifests and natural departure strata.
- `configs/variants/`: Formal multi-bucket, multi-method, and team-scale panels used by maintained launchers.
- `configs/ablations/`: STALE core governance ablation configurations.

## Provider Configuration

Only environment-variable **names** (never real API keys) are stored in JSON configurations. Copy `.env.example` to `.env` locally and load credentials before running online evaluations:

```bash
cp .env.example .env
set +x
set -a
source .env
set +a
```

| Provider | Default Endpoint | Credential Variable |
| --- | --- | --- |
| OpenAI / Judge (`gpt-5.6-terra`) | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| DeepSeek (`DeepSeek-v4-flash-0731`) | `https://api.deepseek.com` | `DEEPSEEK_API_KEY` |
| Gemini (`Gemini-3-flash`) | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` |
| Qwen / Embeddings (`Qwen3.5-122B-A10B`, `Qwen3-Embedding-8B`) | `https://dashscope-us.aliyuncs.com/compatible-mode/v1` | `DASHSCOPE_API_KEY` |

JSON-based runners accept optional `TRACE_ACTOR_*`, `TRACE_JUDGE_*`, and `TRACE_EMBEDDING_*` environment overrides (`BASE_URL`, `MODEL`, `API_KEY_ENV`).

## Offline Validation

```bash
python -m pytest -q
python prepare_data.py --dataset manbench --verify-only
```

These offline checks verify CLI entry points, configuration syntax, manifest digests, and dataset checksums without making API calls.
