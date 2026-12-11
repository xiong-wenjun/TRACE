# Reproducibility Guide

This repository separates benchmark materialization, actor generation, independent judging, and statistical reporting. Raw API responses, caches, logs, and credentials are local artifacts ignored by Git.

## 1. Environment

TRACE requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,cupmem,figures]'
```

For cross-backend portability runs (`Mem0`, `Memobase`, `A-MEM`):

```bash
python -m pip install -e '.[memory-backends]'
```

Copy `.env.example` to `.env` and fill in provider keys locally. Never commit credentials, raw generations, or logs.

## 2. Method Identity

The validated method registry lives in `src/trace/return_methods/registry.py`. Paper-facing names are `Static`, `Restore`, `Reset`, `MemStrata`, `MemTX`, `TRACE`, and `CUPMem` (STALE 60-episode subset).

## 3. Paired Evaluation Contract

For every episode, all methods branch from one immutable post-absence checkpoint. Actors and governance components never see gold answers, relevant-session annotations, conflict explanations, or judge rubrics. Changing the method set, prompt contract, or model requires a fresh output directory.

## 4. Offline Validation

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m pytest -q -p no:cacheprovider
python3 prepare_data.py --dataset manbench --verify-only
```
