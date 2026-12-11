"""Per-probe task-conditioned evidence requirements with program-bound excerpts.

Each probe question is planned independently so cues from one probe never leak
into evidence requirement planning for another probe. The model selects local
integer catalog indices; it cannot write answers, quotes, or source IDs into
the Return View.
"""

import json
from collections.abc import Mapping, Sequence

from trace.stale_type2_methods import StaleMemoryItem


def evidence_catalog(items: Sequence[StaleMemoryItem], span_chars: int = 700) -> list[dict]:
    """Expose every character of the shortlisted evidence, in bounded spans."""
    catalog = []
    for item in items:
        for start in range(0, len(item.evidence_quote), span_chars):
            catalog.append({"index": len(catalog), "memory_id": item.memory_id,
                "session_index": item.session_index, "start": start,
                "text": item.evidence_quote[start:start + span_chars]})
    return catalog


def candidate_closure(items: Sequence[StaleMemoryItem], seeds: Sequence[str],
                      relations: Mapping[str, str]) -> tuple[StaleMemoryItem, ...]:
    """Include all available successor evidence, without filtering any arm."""
    index = {m.memory_id: m for m in items}
    chosen = set(seeds)
    if not chosen.issubset(index):
        raise ValueError("unknown retrieval candidate")
    frontier = list(chosen)
    while frontier:
        next_id = relations.get(frontier.pop())
        if next_id in index and next_id not in chosen:
            chosen.add(next_id)
            frontier.append(next_id)
    return tuple(m for m in items if m.memory_id in chosen)


def _load(text):
    text = text.strip()
    if text.startswith("```"):
        text = text[text.find("{"):text.rfind("}") + 1]
    return json.loads(text)


def _indices(value, allowed, limit):
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError(f"evidence indices must be an array of at most {limit} integers")
    if any(type(i) is not int or i not in allowed for i in value):
        raise ValueError("evidence index is not in the supplied catalog")
    return list(dict.fromkeys(value))


def parse_shortlist(text: str, catalog: Sequence[Mapping]) -> list[int]:
    """Parse single-question page shortlist indices."""
    value = _load(text)
    if not isinstance(value, dict) or set(value) != {"evidence_indices"}:
        raise ValueError("expected evidence_indices only")
    allowed = {e["index"] for e in catalog}
    return _indices(value["evidence_indices"], allowed, 12)


def parse_single_requirement(
    text: str,
    catalog: Sequence[Mapping],
    question: str,
    query_index: int,
) -> dict:
    """Parse evidence requirement groups for one isolated probe question."""
    value = _load(text)
    if not isinstance(value, dict) or set(value) != {"evidence_groups"}:
        raise ValueError("expected evidence_groups only")
    groups = value["evidence_groups"]
    if not isinstance(groups, list) or not 1 <= len(groups) <= 4:
        raise ValueError("one to four evidence groups required; use [] within a group for missing evidence")
    index = {e["index"]: e for e in catalog}
    deps = []
    for di, group in enumerate(groups):
        selected = _indices(group, index, 8)
        # Empty support remains an explicit unmet requirement, never success.
        supports = [{"memory_id": index[i]["memory_id"], "quote": index[i]["text"],
                     "span_start": index[i]["start"]} for i in selected]
        deps.append({
            "id": f"q{query_index}_dep{di}",
            "description": f"Evidence requirement {di + 1} for question {query_index + 1}",
            "critical": True,
            "supports": supports,
        })
    return {"id": f"q{query_index}", "description": question, "dependencies": deps}


def build_obligation_plan(obligations: Sequence[Mapping]) -> dict:
    """Assemble independently planned single-probe obligations into one plan."""
    if not obligations:
        raise ValueError("at least one planned obligation is required")
    return {"obligations": [dict(obligation) for obligation in obligations]}


def parse_requirements(
    texts: Sequence[str],
    catalog: Sequence[Mapping],
    queries: Sequence[str],
) -> dict:
    """Parse per-probe JSON responses independently into one obligation plan."""
    if len(texts) != len(queries):
        raise ValueError("requirement response count must match query count")
    obligations = [
        parse_single_requirement(text, catalog, query, qi)
        for qi, (text, query) in enumerate(zip(texts, queries))
    ]
    return build_obligation_plan(obligations)


def planning_prompt(
    catalog: Sequence[Mapping],
    question: str,
    *,
    shortlist: bool = False,
) -> str:
    """Build a strictly single-question planning prompt (Prompt 6).

    Never accepts multiple probe questions simultaneously, preventing
    cross-probe premise leakage (e.g., from SR/PR into IPA).
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("planning_prompt requires a single non-empty question string")
    instruction = (
        "The task is to answer this user question after return. Identify evidence "
        "requirements for ONLY this question, not tasks from unrelated past conversations. "
        "The question can contain an outdated or false premise: never treat its claims as facts. "
        "Use the historical evidence below, including later events that change the applicability "
        "of an older fact even when the topics differ. Do not answer the question. "
        "Do not output prose, quotes, descriptions, or memory IDs. Output integer catalog indices only. "
    )
    if shortlist:
        instruction += (
            "This is one page of evidence. Return up to 12 potentially useful "
            "indices from this page, including both historical premises and relevant later changes. "
            "If nothing is relevant, return an empty array. Return JSON: "
            '{"evidence_indices":[0,1]}.'
        )
    else:
        instruction += (
            "Identify 1 to 4 indispensable evidence needs for this question. Each inner group "
            "lists up to 8 alternative evidence indices for ONE need; different groups are "
            "jointly required. A need concerns a state attribute or constraint, not a fixed "
            "historical value: include evidence of its different values and state-changing events "
            "as alternatives when they address that same need. Do not add requirements for "
            "incidental topics. If a necessary need lacks evidence use an empty inner group. "
            "Return JSON: "
            '{"evidence_groups":[[0,1],[2]]}.'
        )
    # Source IDs are bound in code; the model only needs local indices and session indices.
    return instruction + "\n" + json.dumps(
        {
            "question": question,
            "evidence": [{k: e[k] for k in ("index", "session_index", "text")} for e in catalog],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def catalog_pages(catalog: Sequence[Mapping], question: str, max_chars: int) -> list[list[Mapping]]:
    pages, page = [], []
    for entry in catalog:
        if len(planning_prompt([*page, entry], question, shortlist=True)) > max_chars:
            if not page:
                raise ValueError("one evidence span exceeds planner budget")
            pages.append(page)
            page = []
        page.append(entry)
    if page:
        pages.append(page)
    return pages


def merge_shortlists(
    shortlists: Sequence[Sequence[int]],
    catalog: Sequence[Mapping],
    question: str,
    max_chars: int,
) -> list[Mapping]:
    """Round-robin across pages for one question; never privilege the first sessions."""
    by_index = {e["index"]: e for e in catalog}
    candidates, seen = [], set()
    for rank in range(12):
        for page in shortlists:
            if rank >= len(page):
                continue
            i = page[rank]
            if i not in seen:
                seen.add(i)
                candidates.append(by_index[i])
    selected = []
    for entry in candidates:
        if len(planning_prompt([*selected, entry], question)) <= max_chars:
            selected.append(entry)
    return sorted(selected, key=lambda e: e["index"])


def render_evidence(plan: Mapping, items: Sequence[StaleMemoryItem]) -> dict[str, str]:
    """Bind selected spans to exact source offsets and preserve them for the actor."""
    index = {m.memory_id: m for m in items}
    spans = {}
    for o in plan["obligations"]:
        for d in o["dependencies"]:
            for link in d["supports"]:
                mid, start, quote = link["memory_id"], link["span_start"], link["quote"]
                if mid not in index or index[mid].evidence_quote[start:start + len(quote)] != quote:
                    raise ValueError("evidence span does not match its bound source offset")
                spans.setdefault(mid, {})[start] = quote
    return {mid: "\n[... intervening source text omitted ...]\n".join(q for _, q in sorted(parts.items()))
            for mid, parts in spans.items()}
