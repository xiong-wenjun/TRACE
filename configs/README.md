# Configuration Index

```text
configs/
  models/       canonical model and benchmark configurations
  shared/       frozen dataset manifests, natural departure strata, and 60-episode STALE subset
  variants/     multi-stratum, six-method, CUPMem-subset, and team-scale panels
  ablations/    STALE core governance ablation configurations
```

Start with [models/README.md](models/README.md) and [../SUBMISSION.md](../SUBMISSION.md).

Benchmark inputs:
- ManBench-Return is bundled under `data/manbench/`.
- STALE Type II and Memora are downloaded and SHA-256 verified via `python prepare_data.py`.
