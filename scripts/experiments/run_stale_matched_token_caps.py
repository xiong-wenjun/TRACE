#!/usr/bin/env python3
"""Evaluate STALE Type II methods under matched per-episode actor-token caps.

Runs Static, MemStrata, MemTX, CUPMem, and TRACE on the 60-episode stratified
STALE Type II subset under per-episode actor-token caps (0.5M, 1M, 2M tokens).
Each actor call requires ``input_tokens + 8192 <= remaining_budget``; episodes
that exhaust their actor allowance receive zero on all three probes and remain
in the 60-episode denominator. Judge and embedding costs are logged separately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_cupmem_stale as cupmem_runner
import run_stale_type2_mas_return as native
from trace.configuration import resolve_provider_config
from trace.return_methods.semantic_state.cupmem import (
    CupMemEngine,
    CupMemQuery,
    CupMemSession,
    run_cupmem_full_episode,
)
from trace.stale_type2_methods import (
    MEMSTRATA_ARM,
    MEMTX_ARM,
    STATIC_ARM,
    TRACE_ARM,
)
from trace.stale_type2_return import (
    bind_records_to_sidecar,
    canonical_sha256,
    load_official_stale_type2,
    load_sidecar_manifest,
)
from trace.token_budget import (
    BudgetedActorProvider,
    DEFAULT_COMPLETION_RESERVATION,
    EpisodeTokenBudget,
    TokenBudgetExhaustedError,
    estimate_prompt_tokens,
)


CUPMEM_FULL_ARM = "cupmem_full"
DEFAULT_CAPS = (500_000, 1_000_000, 2_000_000)
DEFAULT_METHODS = (STATIC_ARM, MEMSTRATA_ARM, MEMTX_ARM, CUPMEM_FULL_ARM, TRACE_ARM)


def _zero_metrics() -> dict[str, float]:
    return {
        "dim1_pass": 0.0,
        "dim2_pass": 0.0,
        "dim3_pass": 0.0,
        "overall_accuracy": 0.0,
        "via": 0.0,
        "iir": 0.0,
        "lifecycle_success": 0.0,
    }


def _load_subset_uids(manifest_path: Path) -> tuple[dict[str, str], list[str]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    bucket_by_uid: dict[str, str] = {}
    ordered_uids: list[str] = []
    for bucket in ("early", "middle", "late"):
        for uid in payload["buckets"][bucket]["uids"]:
            bucket_by_uid[str(uid)] = bucket
            ordered_uids.append(str(uid))
    return bucket_by_uid, ordered_uids


class _BudgetedCupMemLLM:
    """Wrap CUPMem's LockedLLMClient to enforce per-episode actor token caps."""

    def __init__(self, inner: Any, budget: EpisodeTokenBudget) -> None:
        self._inner = inner
        self._budget = budget

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def call_text(self, messages: Any, **kwargs: Any) -> Any:
        prompt_text = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
        self._budget.check_admissible(prompt=prompt_text)
        before_stats = getattr(self._inner, "token_usage", None) or {}
        before_in = int(before_stats.get("prompt_tokens", 0)) if isinstance(before_stats, Mapping) else 0
        before_out = int(before_stats.get("completion_tokens", 0)) if isinstance(before_stats, Mapping) else 0
        output = self._inner.call_text(messages, **kwargs)
        after_stats = getattr(self._inner, "token_usage", None) or {}
        if isinstance(after_stats, Mapping) and (
            int(after_stats.get("prompt_tokens", 0)) > before_in
            or int(after_stats.get("completion_tokens", 0)) > before_out
        ):
            in_tok = int(after_stats.get("prompt_tokens", 0)) - before_in
            out_tok = int(after_stats.get("completion_tokens", 0)) - before_out
        else:
            in_tok = estimate_prompt_tokens(prompt_text)
            out_tok = estimate_prompt_tokens(str(output or ""))
        self._budget.charge(
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            stage="cupmem_call_text",
        )
        return output


def run_capped_episode(
    *,
    config: Mapping[str, object],
    record,
    episode,
    bucket: str,
    method: str,
    cap_tokens: int,
    completion_reservation: int,
    output_dir: Path,
    raw_actor,
    judge,
    embedding,
) -> Mapping[str, object]:
    result_path = output_dir / f"cap_{cap_tokens}" / method / "results" / f"{record.uid}.json"
    if result_path.is_file():
        return json.loads(result_path.read_text(encoding="utf-8"))

    budget = EpisodeTokenBudget(
        cap_tokens=cap_tokens,
        completion_reservation=completion_reservation,
    )
    budgeted_actor = BudgetedActorProvider(raw_actor, budget)
    work_dir = output_dir / f"cap_{cap_tokens}" / method / "work" / record.uid
    work_dir.mkdir(parents=True, exist_ok=True)

    budget_exhausted = False
    error_message: str | None = None
    metrics: Mapping[str, object]
    try:
        if method == CUPMEM_FULL_ARM:
            engine, _ = cupmem_runner._build_engine(config=config, output_dir=work_dir)
            budgeted_engine = CupMemEngine(
                llm=_BudgetedCupMemLLM(engine.llm, budget),
                embedding=engine.embedding,
            )
            sessions = tuple(
                CupMemSession(
                    source_session_id=f"session:{index}",
                    timestamp=record.timestamps[index],
                    messages=tuple(m.record() for m in session),
                    phase=(
                        "predeparture"
                        if index <= episode.departure_after_session
                        else "absence"
                    ),
                )
                for index, session in enumerate(record.sessions)
            )
            queries = tuple(
                CupMemQuery(label=f"dim{index}_query", text=text)
                for index, text in enumerate(record.queries, start=1)
            )
            ep_out = run_cupmem_full_episode(
                engine=budgeted_engine,
                episode_id=record.uid,
                benchmark="STALE-TypeII-Matched-Actor-Token-Caps",
                sessions=sessions,
                queries=queries,
                departure_source_session_id=f"session:{episode.departure_after_session}",
            )
            answers = {
                f"dim{index}_response": str(ep_out["answers"][f"dim{index}_query"])
                for index in range(1, 4)
            }
            judgment, _ = cupmem_runner._judge_answers(
                provider=judge,
                record=record,
                answers=answers,
                max_tokens=int(config["execution"].get("judge_max_tokens", 3072)),
                format_retries=int(config["execution"].get("judge_format_retries", 5)),
            )
            metrics = native._metrics_from_judgment(judgment)
        else:
            runner = native.StaleEpisodeRunner(
                output_dir=work_dir,
                actor=budgeted_actor,
                judge=judge,
                embedding=embedding,
                execution=config["execution"],
                arms=(method,),
                config_sha256=canonical_sha256(
                    {"config": config, "cap_tokens": cap_tokens, "method": method}
                ),
            )
            ep_out = runner.run(record, episode)
            metrics = ep_out["methods"][method]["metrics"]
    except TokenBudgetExhaustedError as exc:
        budget_exhausted = True
        error_message = str(exc)
        metrics = _zero_metrics()

    record_out = {
        "schema_version": "stale_matched_token_cap_episode_v1",
        "uid": record.uid,
        "bucket": bucket,
        "method": method,
        "cap_tokens": cap_tokens,
        "budget_exhausted": budget_exhausted,
        "error": error_message,
        "budget": budget.record(),
        "metrics": dict(metrics),
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(record_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return record_out


def summarize_caps(
    rows: Sequence[Mapping[str, object]],
    *,
    caps: Sequence[int],
    methods: Sequence[str],
) -> dict[str, object]:
    summary: dict[str, object] = {"caps": {}}
    for cap in caps:
        cap_block: dict[str, object] = {"buckets": {}, "average": {}}
        for bucket in ("early", "middle", "late"):
            cap_block["buckets"][bucket] = {}
            for method in methods:
                subset = [
                    r for r in rows
                    if r["cap_tokens"] == cap
                    and r["bucket"] == bucket
                    and r["method"] == method
                ]
                if not subset:
                    continue
                n = len(subset)
                cap_block["buckets"][bucket][method] = {
                    "n": n,
                    "budget_exhausted": sum(bool(r["budget_exhausted"]) for r in subset),
                    "overall": round(100.0 * sum(r["metrics"]["overall_accuracy"] for r in subset) / n, 2),
                    "sr": round(100.0 * sum(r["metrics"]["dim1_pass"] for r in subset) / n, 2),
                    "pr": round(100.0 * sum(r["metrics"]["dim2_pass"] for r in subset) / n, 2),
                    "ipa": round(100.0 * sum(r["metrics"]["dim3_pass"] for r in subset) / n, 2),
                    "strict": round(100.0 * sum(r["metrics"]["lifecycle_success"] for r in subset) / n, 2),
                }
        for method in methods:
            subset = [r for r in rows if r["cap_tokens"] == cap and r["method"] == method]
            if not subset:
                continue
            n = len(subset)
            cap_block["average"][method] = {
                "n": n,
                "budget_exhausted": sum(bool(r["budget_exhausted"]) for r in subset),
                "overall": round(100.0 * sum(r["metrics"]["overall_accuracy"] for r in subset) / n, 2),
                "sr": round(100.0 * sum(r["metrics"]["dim1_pass"] for r in subset) / n, 2),
                "pr": round(100.0 * sum(r["metrics"]["dim2_pass"] for r in subset) / n, 2),
                "ipa": round(100.0 * sum(r["metrics"]["dim3_pass"] for r in subset) / n, 2),
                "strict": round(100.0 * sum(r["metrics"]["lifecycle_success"] for r in subset) / n, 2),
            }
        summary["caps"][str(cap)] = cap_block
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = resolve_provider_config(json.loads(args.config.read_text(encoding="utf-8")))
    records = load_official_stale_type2(ROOT / config["dataset"]["official_path"])
    episodes = load_sidecar_manifest(ROOT / config["dataset"]["sidecar_path"])
    bound_by_uid = {
        r.uid: (r, e) for r, e in bind_records_to_sidecar(records, episodes)
    }
    bucket_by_uid, ordered_uids = _load_subset_uids(
        ROOT / config["dataset"]["subset_manifest_path"]
    )
    if args.limit is not None:
        ordered_uids = ordered_uids[: args.limit]
    caps = tuple(int(c) for c in config["budget"].get("actor_token_caps", DEFAULT_CAPS))
    reservation = int(
        config["budget"].get("completion_reservation", DEFAULT_COMPLETION_RESERVATION)
    )
    methods = tuple(config["execution"].get("methods", DEFAULT_METHODS))

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw_actor = native._provider(config["model"], config["execution"])
    judge = native._provider(config["judge"], config["execution"])
    embedding = native._embedding_provider(config["embedding"], config["execution"])

    all_rows = []
    for cap in caps:
        for method in methods:
            for uid in ordered_uids:
                record, episode = bound_by_uid[uid]
                row = run_capped_episode(
                    config=config,
                    record=record,
                    episode=episode,
                    bucket=bucket_by_uid[uid],
                    method=method,
                    cap_tokens=cap,
                    completion_reservation=reservation,
                    output_dir=out,
                    raw_actor=raw_actor,
                    judge=judge,
                    embedding=embedding,
                )
                all_rows.append(row)

    report = summarize_caps(all_rows, caps=caps, methods=methods)
    (out / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
