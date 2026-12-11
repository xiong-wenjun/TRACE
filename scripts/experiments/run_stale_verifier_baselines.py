#!/usr/bin/env python3
"""Run verifier-augmented STATIC and MEMTX baselines on STALE Type II.

Evaluates the four augmented baseline policies alongside their base methods:
  - static_no_churn (STATIC)
  - static_simple_verifier (STATIC + simple verifier)
  - static_scanner_verifier (STATIC + scanner + verifier)
  - memtx (MEMTX)
  - memtx_simple_verifier (MEMTX + simple verifier)
  - memtx_scanner_verifier (MEMTX + scanner + verifier)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from typing import Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_stale_type2_mas_return as native
from trace.configuration import resolve_provider_config
from trace.stale_type2_methods import (
    MEMTX_ARM,
    SESSION_OBSERVATION_KEY_PREFIX,
    STATIC_ARM,
    StaleMemoryItem,
    chunk_trace_candidate_observations,
    deterministic_arm_selections,
    memory_items_sha256,
    parse_trace_dependency_candidates,
    retrieve_for_queries,
    trace_dependency_candidate_prompt,
)
from trace.stale_type2_return import (
    bind_records_to_sidecar,
    canonical_sha256,
    leakage_audit,
    load_official_stale_type2,
    load_sidecar_manifest,
)
from trace.stale_verifier_baselines import (
    VERIFIER_AUGMENTED_ARMS,
    base_arm_for,
    compile_verified_baseline_selection,
    parse_simple_verifier_verdict,
    simple_verifier_prompt,
    uses_scanner,
)


def _bucket_name(departure_after_session: int) -> str:
    if departure_after_session <= 4:
        return "early"
    if departure_after_session <= 9:
        return "middle"
    return "late"


def _scan_candidate_pairs(
    runner: native.StaleEpisodeRunner,
    *,
    uid: str,
    observations: Sequence[StaleMemoryItem],
    targets: Sequence[StaleMemoryItem],
    departure_after_session: int,
) -> list[tuple[str, str]]:
    max_items_per_chunk = int(
        runner.execution.get("trace_dependency_later_items_per_chunk", 4)
    )
    max_prompt_chars = int(
        runner.execution.get("trace_dependency_max_prompt_chars", 24_000)
    )
    proposed: list[tuple[str, str]] = []
    for target_index, target in enumerate(targets):
        later_items = tuple(
            item
            for item in observations
            if item.session_index > target.session_index
        )
        chunks = chunk_trace_candidate_observations(
            target,
            later_items,
            departure_after_session=departure_after_session,
            max_prompt_chars=max_prompt_chars,
            max_items_per_chunk=max_items_per_chunk,
        )
        for chunk_index, later_chunk in enumerate(chunks):
            prompt = trace_dependency_candidate_prompt(
                target,
                later_chunk,
                departure_after_session=departure_after_session,
            )
            candidate_ids, _ = native._call_and_parse(
                runner.actor,
                prompt=prompt,
                system=(
                    "You are the TRACE high-recall lifecycle candidate scanner. "
                    "Classify every supplied later observation and return strict JSON."
                ),
                seed=native._paired_arm_seed(
                    uid, f"vb_scan:{target_index}:{chunk_index}"
                ),
                max_tokens=int(
                    runner.execution.get("trace_dependency_scan_max_tokens", 512)
                ),
                retries=int(runner.execution["format_retries"]),
                parse=lambda text, t=target, c=later_chunk: parse_trace_dependency_candidates(
                    text, target_item=t, later_items=c
                ),
            )
            for cid in candidate_ids:
                proposed.append((target.memory_id, cid))
    return sorted(set(proposed))


def _run_simple_verifier(
    runner: native.StaleEpisodeRunner,
    *,
    uid: str,
    observations: Sequence[StaleMemoryItem],
    pairs: Sequence[tuple[str, str]],
    departure_after_session: int,
) -> list[dict[str, str]]:
    by_id = {item.memory_id: item for item in observations}
    verified: list[dict[str, str]] = []
    max_tokens = int(
        runner.execution.get("simple_verifier_max_tokens", 256)
    )
    for target_id, cand_id in pairs:
        prompt = simple_verifier_prompt(
            by_id[target_id],
            by_id[cand_id],
            departure_after_session=departure_after_session,
        )
        is_invalid, _ = native._call_and_parse(
            runner.actor,
            prompt=prompt,
            system="You are a concise temporal validity verifier. Return strict JSON.",
            seed=native._paired_arm_seed(
                uid, f"simple_verify:{target_id}:{cand_id}"
            ),
            max_tokens=max_tokens,
            retries=int(runner.execution["format_retries"]),
            parse=parse_simple_verifier_verdict,
        )
        if is_invalid:
            verified.append(
                {
                    "target_memory_id": target_id,
                    "invalidated_by_memory_id": cand_id,
                }
            )
    return verified


def run_episode(
    runner: native.StaleEpisodeRunner,
    *,
    record,
    episode,
    arms: Sequence[str],
    output_dir: Path,
) -> Mapping[str, object]:
    out_path = output_dir / "results" / f"{record.uid}.json"
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8"))
    audit = leakage_audit(record, episode)
    if not audit["passed"]:
        raise RuntimeError(f"leakage audit failed: {record.uid}")
    items = runner._extract(record, episode)
    base_selections = deterministic_arm_selections(
        items, returning_agent_id=episode.returning_agent_id
    )
    observations = tuple(
        item
        for item in items
        if item.state_key.startswith(SESSION_OBSERVATION_KEY_PREFIX)
    )
    targets = tuple(
        item
        for item in observations
        if item.agent_id == episode.returning_agent_id
        and item.session_index <= episode.departure_after_session
    )
    all_pairs = sorted(
        (t.memory_id, l.memory_id)
        for t in targets
        for l in observations
        if l.session_index > t.session_index
    )

    verified_all_edges: list[dict[str, str]] | None = None
    verified_scanned_edges: list[dict[str, str]] | None = None
    if any(arm in VERIFIER_AUGMENTED_ARMS and not uses_scanner(arm) for arm in arms):
        verified_all_edges = _run_simple_verifier(
            runner,
            uid=record.uid,
            observations=observations,
            pairs=all_pairs,
            departure_after_session=episode.departure_after_session,
        )
    if any(arm in VERIFIER_AUGMENTED_ARMS and uses_scanner(arm) for arm in arms):
        scanned_pairs = _scan_candidate_pairs(
            runner,
            uid=record.uid,
            observations=observations,
            targets=targets,
            departure_after_session=episode.departure_after_session,
        )
        verified_scanned_edges = _run_simple_verifier(
            runner,
            uid=record.uid,
            observations=observations,
            pairs=scanned_pairs,
            departure_after_session=episode.departure_after_session,
        )

    embedding_inputs = [
        f"{item.state_key}\n{item.statement}\n{item.evidence_quote}"
        for item in items
    ] + list(record.queries)
    vectors = runner.embedding.embed(embedding_inputs) if embedding_inputs else []
    item_vectors = {item.memory_id: vectors[i] for i, item in enumerate(items)}
    query_vectors = vectors[len(items) :]
    item_by_id = {item.memory_id: item for item in items}

    methods: dict[str, object] = {}
    for arm in arms:
        if arm in VERIFIER_AUGMENTED_ARMS:
            base_arm = base_arm_for(arm)
            edges = (
                verified_scanned_edges
                if uses_scanner(arm)
                else verified_all_edges
            ) or ()
            selected_ids, decisions = compile_verified_baseline_selection(
                arm=arm,
                base_selection=base_selections[base_arm],
                items=items,
                returning_agent_id=episode.returning_agent_id,
                departure_after_session=episode.departure_after_session,
                verified_edges=edges,
            )
        else:
            selected_ids = base_selections[arm].selected_item_ids
            decisions = base_selections[arm].decisions
        selected_items = tuple(item_by_id[mid] for mid in selected_ids)
        retrieved = (
            retrieve_for_queries(
                selected_items,
                record.queries,
                item_embeddings=item_vectors,
                query_embeddings=query_vectors,
                top_k_per_query=int(runner.execution["retrieval_top_k_per_query"]),
                max_union_items=int(runner.execution["retrieval_max_union_items"]),
            )
            if selected_items
            else ()
        )
        answers, _ = runner._answers(record=record, arm=arm, items=retrieved)
        judgment, _ = runner._judge(record=record, arm=arm, answers=answers)
        methods[arm] = {
            "selected_item_ids": list(selected_ids),
            "retrieved_item_ids": [m.memory_id for m in retrieved],
            "decision_count": len(decisions),
            "answers": answers,
            "official_judge": judgment,
            "metrics": native._metrics_from_judgment(judgment),
        }

    result = {
        "schema_version": "stale_verifier_augmented_baselines_v1",
        "uid": record.uid,
        "bucket": _bucket_name(episode.departure_after_session),
        "departure_after_session": episode.departure_after_session,
        "extracted_memory_sha256": memory_items_sha256(items),
        "methods": methods,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def summarize(results: Sequence[Mapping[str, object]], arms: Sequence[str]) -> dict[str, object]:
    summary: dict[str, object] = {"episodes": len(results), "pooled": {}, "buckets": {}}
    for arm in arms:
        rows = [r["methods"][arm]["metrics"] for r in results]
        n = len(rows) or 1
        summary["pooled"][arm] = {
            "overall": round(100.0 * sum(x["overall_accuracy"] for x in rows) / n, 2),
            "sr": round(100.0 * sum(x["dim1_pass"] for x in rows) / n, 2),
            "pr": round(100.0 * sum(x["dim2_pass"] for x in rows) / n, 2),
            "ipa": round(100.0 * sum(x["dim3_pass"] for x in rows) / n, 2),
            "strict": round(100.0 * sum(x["lifecycle_success"] for x in rows) / n, 2),
        }
    for bucket in ("early", "middle", "late"):
        subset = [r for r in results if r["bucket"] == bucket]
        if not subset:
            continue
        summary["buckets"][bucket] = {}
        for arm in arms:
            rows = [r["methods"][arm]["metrics"] for r in subset]
            n = len(rows)
            summary["buckets"][bucket][arm] = {
                "n": n,
                "overall": round(100.0 * sum(x["overall_accuracy"] for x in rows) / n, 2),
                "sr": round(100.0 * sum(x["dim1_pass"] for x in rows) / n, 2),
                "pr": round(100.0 * sum(x["dim2_pass"] for x in rows) / n, 2),
                "ipa": round(100.0 * sum(x["dim3_pass"] for x in rows) / n, 2),
                "strict": round(100.0 * sum(x["lifecycle_success"] for x in rows) / n, 2),
            }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = resolve_provider_config(json.loads(args.config.read_text(encoding="utf-8")))
    records = load_official_stale_type2(ROOT / config["dataset"]["official_path"])
    episodes = load_sidecar_manifest(ROOT / config["dataset"]["sidecar_path"])
    bound = list(bind_records_to_sidecar(records, episodes))
    if args.limit is not None:
        bound = bound[: args.limit]
    arms = tuple(
        config["execution"].get(
            "fork_arms",
            [STATIC_ARM, MEMTX_ARM, *VERIFIER_AUGMENTED_ARMS],
        )
    )
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    actor = native._provider(config["model"], config["execution"])
    judge = native._provider(config["judge"], config["execution"])
    embedding = native._embedding_provider(config["embedding"], config["execution"])
    runner = native.StaleEpisodeRunner(
        output_dir=out,
        actor=actor,
        judge=judge,
        embedding=embedding,
        execution=config["execution"],
        arms=(STATIC_ARM, MEMTX_ARM),
        config_sha256=canonical_sha256(config),
    )
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(
                run_episode,
                runner,
                record=record,
                episode=episode,
                arms=arms,
                output_dir=out,
            )
            for record, episode in bound
        ]
        for fut in as_completed(futures):
            results.append(fut.result())
    report = summarize(results, arms)
    (out / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
