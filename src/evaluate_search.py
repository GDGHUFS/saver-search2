import argparse
import asyncio
import hashlib
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import asyncpg

from src.api import (
    DEFAULT_CANDIDATE_MULTIPLIER,
    DEFAULT_DENSE_SIMILARITY_THRESHOLD,
    DEFAULT_EXCERPT_CHARS,
    DEFAULT_HYBRID_CANDIDATE_LIMIT,
    DEFAULT_RRF_K,
    SearchFilters,
    apply_dense_similarity_threshold,
    build_dense_sql,
    build_keyword_sql,
    encode_query_vector,
    fuse_rrf_results,
    get_database_settings,
    get_model_settings,
    make_candidate_filters,
    make_filters,
    serialize_dense_result,
    serialize_keyword_result,
)
from src.embed_chunks import load_embedding_model

DEFAULT_DATASET_PATH = Path("data/evaluation/search_eval.jsonl")
DEFAULT_TOP_K = 10
ALLOWED_QUERY_TYPES = {
    "exact",
    "spacing",
    "semantic",
    "section",
    "filter",
    "no_result",
}
ALLOWED_SPLITS = {"validation", "test"}


@dataclass(frozen=True, slots=True)
class Judgment:
    source_type: str
    source_id: int
    relevance: int
    expected_heading: str | None
    expected_section_path: str | None
    evidence: str | None

    @property
    def key(self) -> tuple[str, int]:
        return self.source_type, self.source_id


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    query_id: str
    intent_group_id: str
    split: str
    query: str
    query_type: str
    filters: dict[str, str | None]
    judgments: tuple[Judgment, ...]
    expected_no_result: bool
    notes: str | None


def parse_judgment(raw: Any, *, query_id: str) -> Judgment:
    if not isinstance(raw, dict):
        raise ValueError(f"{query_id}: judgment는 object여야 합니다.")
    source_type = raw.get("source_type")
    source_id = raw.get("source_id")
    relevance = raw.get("relevance")
    if source_type not in {"blog", "hufspress"}:
        raise ValueError(f"{query_id}: 잘못된 source_type={source_type!r}")
    if not isinstance(source_id, int) or source_id <= 0:
        raise ValueError(f"{query_id}: source_id는 양의 정수여야 합니다.")
    if not isinstance(relevance, int) or not 0 <= relevance <= 3:
        raise ValueError(f"{query_id}: relevance는 0부터 3 사이 정수여야 합니다.")
    return Judgment(
        source_type=source_type,
        source_id=source_id,
        relevance=relevance,
        expected_heading=raw.get("expected_heading"),
        expected_section_path=raw.get("expected_section_path"),
        evidence=raw.get("evidence"),
    )


def parse_case(raw: Any, *, line_number: int) -> EvaluationCase:
    if not isinstance(raw, dict):
        raise ValueError(f"{line_number}번째 줄: JSON object여야 합니다.")

    query_id = raw.get("query_id")
    if not isinstance(query_id, str) or not query_id.strip():
        raise ValueError(f"{line_number}번째 줄: query_id가 필요합니다.")
    query = raw.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"{query_id}: query가 비어 있습니다.")
    query_type = raw.get("query_type")
    if query_type not in ALLOWED_QUERY_TYPES:
        raise ValueError(f"{query_id}: 잘못된 query_type={query_type!r}")
    split = raw.get("split", "validation")
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"{query_id}: split은 validation 또는 test여야 합니다.")

    raw_filters = raw.get("filters") or {}
    if not isinstance(raw_filters, dict):
        raise ValueError(f"{query_id}: filters는 object여야 합니다.")
    unknown_filters = set(raw_filters) - {"source_type", "category", "topic"}
    if unknown_filters:
        raise ValueError(f"{query_id}: 알 수 없는 filter={sorted(unknown_filters)}")
    source_type = raw_filters.get("source_type")
    if source_type not in {None, "blog", "hufspress"}:
        raise ValueError(f"{query_id}: filter source_type이 잘못됐습니다.")

    raw_judgments = raw.get("judgments", [])
    if not isinstance(raw_judgments, list):
        raise ValueError(f"{query_id}: judgments는 array여야 합니다.")
    judgments = tuple(
        parse_judgment(item, query_id=query_id) for item in raw_judgments
    )
    judgment_keys = [judgment.key for judgment in judgments]
    if len(judgment_keys) != len(set(judgment_keys)):
        raise ValueError(f"{query_id}: 같은 문서의 judgment가 중복됐습니다.")

    expected_no_result = bool(raw.get("expected_no_result", False))
    has_relevant = any(judgment.relevance > 0 for judgment in judgments)
    if expected_no_result and has_relevant:
        raise ValueError(f"{query_id}: 결과 없음 질의에 관련 문서가 지정됐습니다.")
    if not expected_no_result and not has_relevant:
        raise ValueError(f"{query_id}: 관련 문서가 한 건 이상 필요합니다.")

    return EvaluationCase(
        query_id=query_id,
        intent_group_id=str(raw.get("intent_group_id") or query_id),
        split=split,
        query=query.strip(),
        query_type=query_type,
        filters={
            "source_type": source_type,
            "category": raw_filters.get("category"),
            "topic": raw_filters.get("topic"),
        },
        judgments=judgments,
        expected_no_result=expected_no_result,
        notes=raw.get("notes"),
    )


def load_dataset(
    path: Path,
    *,
    split: str,
    query_type: str | None,
    case_limit: int | None,
) -> list[EvaluationCase]:
    if not path.is_file():
        raise FileNotFoundError(f"평가셋을 찾을 수 없습니다: {path}")

    cases: list[EvaluationCase] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{line_number}번째 줄 JSON이 올바르지 않습니다: {error}"
            ) from error
        case = parse_case(raw, line_number=line_number)
        if split != "all" and case.split != split:
            continue
        if query_type and case.query_type != query_type:
            continue
        cases.append(case)

    query_ids = [case.query_id for case in cases]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("선택된 평가셋에 중복 query_id가 있습니다.")
    if case_limit is not None:
        cases = cases[:case_limit]
    if not cases:
        raise ValueError("조건에 맞는 평가 질의가 없습니다.")
    return cases


async def fetch_document_catalog(
    connection: asyncpg.Connection,
) -> list[dict[str, Any]]:
    document_rows = await connection.fetch(
        """
        SELECT
            d.id,
            d.source_type,
            d.source_id,
            d.title,
            d.category,
            d.author,
            d.published_at,
            ARRAY(
                SELECT dt.name
                FROM document_topics AS dt
                WHERE dt.document_id = d.id
                ORDER BY dt.name
            ) AS topics
        FROM documents AS d
        ORDER BY d.source_type, d.source_id
        """
    )
    section_rows = await connection.fetch(
        """
        SELECT
            document_id,
            section_path,
            heading,
            COUNT(*)::int AS chunk_count
        FROM document_chunks
        GROUP BY document_id, section_path, heading
        ORDER BY document_id, MIN(chunk_index)
        """
    )
    sections_by_document: dict[int, list[dict[str, Any]]] = {}
    for row in section_rows:
        sections_by_document.setdefault(int(row["document_id"]), []).append(
            {
                "section_path": row["section_path"],
                "heading": row["heading"],
                "chunk_count": int(row["chunk_count"]),
            }
        )

    catalog: list[dict[str, Any]] = []
    for row in document_rows:
        published_at = row["published_at"]
        document_id = int(row["id"])
        catalog.append(
            {
                "source_type": str(row["source_type"]),
                "source_id": int(row["source_id"]),
                "title": str(row["title"]),
                "category": row["category"],
                "author": row["author"],
                "published_at": published_at.isoformat() if published_at else None,
                "topics": list(row["topics"]),
                "sections": sections_by_document.get(document_id, []),
            }
        )
    return catalog


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    path.write_text(text, encoding="utf-8")


def make_search_filters(
    case: EvaluationCase,
    *,
    top_k: int,
    candidate_multiplier: int,
) -> SearchFilters:
    return make_filters(
        q=case.query,
        source_type=case.filters["source_type"],
        category=case.filters["category"],
        topic=case.filters["topic"],
        limit=top_k,
        excerpt_chars=DEFAULT_EXCERPT_CHARS,
        dedupe_documents=True,
        candidate_multiplier=candidate_multiplier,
    )


def result_key(result: dict[str, Any]) -> tuple[str, int]:
    return str(result["source_type"]), int(result["source_id"])


def dcg(relevances: list[int], *, k: int) -> float:
    return sum(
        (2**relevance - 1) / math.log2(rank + 1)
        for rank, relevance in enumerate(relevances[:k], start=1)
    )


def calculate_query_metrics(
    case: EvaluationCase,
    results: list[dict[str, Any]],
    *,
    ks: list[int],
    top_k: int,
) -> dict[str, Any]:
    relevance_by_key = {
        judgment.key: judgment.relevance
        for judgment in case.judgments
        if judgment.relevance > 0
    }
    if case.expected_no_result:
        return {
            "expected_no_result": True,
            "no_result_correct": len(results) == 0,
            "returned_count": len(results),
        }

    retrieved_relevances = [
        relevance_by_key.get(result_key(result), 0) for result in results[:top_k]
    ]
    relevant_count = len(relevance_by_key)
    judgments_by_key = {
        judgment.key: judgment
        for judgment in case.judgments
        if judgment.relevance > 0
    }
    metrics: dict[str, Any] = {
        "expected_no_result": False,
        "relevant_document_count": relevant_count,
        "section_evaluated": any(
            judgment.expected_heading or judgment.expected_section_path
            for judgment in case.judgments
            if judgment.relevance > 0
        ),
    }
    for k in ks:
        found = sum(
            1
            for result in results[:k]
            if result_key(result) in relevance_by_key
        )
        metrics[f"hit@{k}"] = float(found > 0)
        metrics[f"recall@{k}"] = found / relevant_count
        ideal_relevances = sorted(relevance_by_key.values(), reverse=True)
        ideal_dcg = dcg(ideal_relevances, k=k)
        metrics[f"ndcg@{k}"] = (
            dcg(retrieved_relevances, k=k) / ideal_dcg if ideal_dcg else 0.0
        )
        section_matches: list[bool] = []
        for result in results[:k]:
            judgment = judgments_by_key.get(result_key(result))
            if judgment is None:
                continue
            if not judgment.expected_heading and not judgment.expected_section_path:
                continue
            chunk = result["chunk"]
            heading_matches = (
                judgment.expected_heading is None
                or chunk["heading"] == judgment.expected_heading
            )
            section_path_matches = (
                judgment.expected_section_path is None
                or chunk["section_path"] == judgment.expected_section_path
            )
            section_matches.append(heading_matches and section_path_matches)
        metrics[f"section_hit@{k}"] = float(any(section_matches))

    reciprocal_rank = 0.0
    for rank, result in enumerate(results[:top_k], start=1):
        if result_key(result) in relevance_by_key:
            reciprocal_rank = 1.0 / rank
            break
    metrics[f"mrr@{top_k}"] = reciprocal_rank
    return metrics


def compact_result(
    result: dict[str, Any],
    *,
    rank: int,
    relevance_by_key: dict[tuple[str, int], int],
    method: str,
) -> dict[str, Any]:
    compact = {
        "rank": rank,
        "source_type": result["source_type"],
        "source_id": result["source_id"],
        "title": result["title"],
        "relevance": relevance_by_key.get(result_key(result), 0),
        "chunk_heading": result["chunk"]["heading"],
        "section_path": result["chunk"]["section_path"],
    }
    if method == "keyword":
        compact["score"] = result["keyword_score"]
    elif method == "dense":
        compact["score"] = result["similarity"]
    else:
        compact["score"] = result["rrf_score"]
        compact["ranks"] = result["ranks"]
    return compact


def result_matches_filters(
    case: EvaluationCase,
    result: dict[str, Any],
) -> bool:
    source_type = case.filters["source_type"]
    category = case.filters["category"]
    topic = case.filters["topic"]
    return (
        (source_type is None or result["source_type"] == source_type)
        and (category is None or result["category"] == category)
        and (topic is None or topic in result["topics"])
    )


def result_matches_expected_section(
    result: dict[str, Any],
    judgment: Judgment,
) -> bool:
    chunk = result["chunk"]
    return (
        (
            judgment.expected_heading is None
            or chunk["heading"] == judgment.expected_heading
        )
        and (
            judgment.expected_section_path is None
            or chunk["section_path"] == judgment.expected_section_path
        )
    )


def top_score_evidence(
    method: str,
    results: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not results:
        return None
    top = results[0]
    if method == "keyword":
        return {
            "keyword_score": top["keyword_score"],
            "pgroonga_score": top["pgroonga_score"],
            "matches": top["matches"],
        }
    if method == "dense":
        return {
            "similarity": top["similarity"],
            "cosine_distance": top["cosine_distance"],
        }
    dense_evidence = top["evidence"]["dense"]
    return {
        "rrf_score": top["rrf_score"],
        "ranks": top["ranks"],
        "matched_by": top["matched_by"],
        "dense_similarity": (
            dense_evidence["similarity"] if dense_evidence is not None else None
        ),
    }


def diagnose_method(
    case: EvaluationCase,
    results: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    method: str,
) -> dict[str, Any]:
    reasons: list[str] = []
    filter_violation_count = sum(
        not result_matches_filters(case, result) for result in results
    )
    if filter_violation_count:
        reasons.append("filter_violation")

    diagnostics: dict[str, Any] = {
        "status": "pass",
        "failure_reasons": reasons,
        "candidate_count": len(candidates),
        "returned_count": len(results),
        "filter_violation_count": filter_violation_count,
        "top_score": top_score_evidence(method, results),
        "first_relevant_candidate_rank": None,
        "first_relevant_rank": None,
        "expected_section_matched": None,
    }
    if case.expected_no_result:
        if results:
            reasons.append("unexpected_result")
        diagnostics["status"] = "pass" if not reasons else "fail"
        return diagnostics

    judgments_by_key = {
        judgment.key: judgment
        for judgment in case.judgments
        if judgment.relevance > 0
    }
    first_candidate_rank = next(
        (
            rank
            for rank, result in enumerate(candidates, start=1)
            if result_key(result) in judgments_by_key
        ),
        None,
    )
    first_relevant_rank = next(
        (
            rank
            for rank, result in enumerate(results, start=1)
            if result_key(result) in judgments_by_key
        ),
        None,
    )
    diagnostics["first_relevant_candidate_rank"] = first_candidate_rank
    diagnostics["first_relevant_rank"] = first_relevant_rank

    if first_candidate_rank is None:
        reasons.append("relevant_document_missing_from_candidates")
    elif first_relevant_rank is None:
        reasons.append("relevant_document_below_top_k")
    else:
        relevant_result = results[first_relevant_rank - 1]
        judgment = judgments_by_key[result_key(relevant_result)]
        expects_section = bool(
            judgment.expected_heading or judgment.expected_section_path
        )
        section_matched = (
            result_matches_expected_section(relevant_result, judgment)
            if expects_section
            else None
        )
        diagnostics["expected_section_matched"] = section_matched
        if first_relevant_rank > 1:
            reasons.append("relevant_document_low_rank")
        if section_matched is False:
            reasons.append("wrong_section")

    diagnostics["status"] = "pass" if not reasons else "fail"
    return diagnostics


async def evaluate_case(
    connection: asyncpg.Connection,
    model: Any,
    model_settings: Any,
    case: EvaluationCase,
    *,
    top_k: int,
    candidate_limit: int,
    candidate_multiplier: int,
    rrf_k: int,
    ks: list[int],
    similarity_threshold: float | None,
) -> dict[str, Any]:
    filters = make_search_filters(
        case,
        top_k=top_k,
        candidate_multiplier=candidate_multiplier,
    )
    candidate_filters = make_candidate_filters(
        filters,
        candidate_limit=candidate_limit,
    )

    encode_started_at = perf_counter()
    query_vector = await asyncio.to_thread(
        encode_query_vector,
        model,
        model_settings,
        filters.query,
    )
    encode_ms = (perf_counter() - encode_started_at) * 1000

    keyword_sql, keyword_values = build_keyword_sql(candidate_filters)
    keyword_started_at = perf_counter()
    keyword_rows = await connection.fetch(keyword_sql, *keyword_values)
    keyword_ms = (perf_counter() - keyword_started_at) * 1000

    dense_sql, dense_values = build_dense_sql(
        candidate_filters,
        query_vector=query_vector,
        model_name=model_settings.name,
        allow_any_model=False,
    )
    dense_started_at = perf_counter()
    dense_rows = await connection.fetch(dense_sql, *dense_values)
    dense_ms = (perf_counter() - dense_started_at) * 1000

    keyword_candidates = [serialize_keyword_result(row) for row in keyword_rows]
    dense_candidates_before_threshold = [
        serialize_dense_result(row) for row in dense_rows
    ]
    dense_candidates = (
        apply_dense_similarity_threshold(
            dense_candidates_before_threshold,
            threshold=similarity_threshold,
        )
        if similarity_threshold is not None
        else dense_candidates_before_threshold
    )
    keyword_results = keyword_candidates[:top_k]
    dense_results = dense_candidates[:top_k]

    fusion_started_at = perf_counter()
    hybrid_candidates = fuse_rrf_results(
        keyword_candidates,
        dense_candidates,
        rrf_k=rrf_k,
        limit=candidate_limit,
    )
    hybrid_results = hybrid_candidates[:top_k]
    fusion_ms = (perf_counter() - fusion_started_at) * 1000

    relevance_by_key = {
        judgment.key: judgment.relevance for judgment in case.judgments
    }
    method_results = {
        "keyword": keyword_results,
        "dense": dense_results,
        "hybrid": hybrid_results,
    }
    method_candidates = {
        "keyword": keyword_candidates,
        "dense": dense_candidates,
        "hybrid": hybrid_candidates,
    }
    latencies = {
        "keyword": keyword_ms,
        "dense": encode_ms + dense_ms,
        "hybrid": encode_ms + keyword_ms + dense_ms + fusion_ms,
    }
    methods: dict[str, Any] = {}
    for method, results in method_results.items():
        methods[method] = {
            "latency_ms": round(latencies[method], 3),
            "diagnostics": diagnose_method(
                case,
                results,
                method_candidates[method],
                method=method,
            ),
            "metrics": calculate_query_metrics(
                case,
                results,
                ks=ks,
                top_k=top_k,
            ),
            "results": [
                compact_result(
                    result,
                    rank=rank,
                    relevance_by_key=relevance_by_key,
                    method=method,
                )
                for rank, result in enumerate(results, start=1)
            ],
        }

    return {
        "query_id": case.query_id,
        "intent_group_id": case.intent_group_id,
        "split": case.split,
        "query": case.query,
        "query_type": case.query_type,
        "filters": case.filters,
        "expected_no_result": case.expected_no_result,
        "judgments": [
            {
                "source_type": judgment.source_type,
                "source_id": judgment.source_id,
                "relevance": judgment.relevance,
                "expected_heading": judgment.expected_heading,
                "expected_section_path": judgment.expected_section_path,
            }
            for judgment in case.judgments
        ],
        "timing_components_ms": {
            "encode": round(encode_ms, 3),
            "keyword_db": round(keyword_ms, 3),
            "dense_db": round(dense_ms, 3),
            "rrf_fusion": round(fusion_ms, 3),
        },
        "thresholding": {
            "similarity_threshold": similarity_threshold,
            "dense_candidate_count_before": len(
                dense_candidates_before_threshold
            ),
            "dense_candidate_count_after": len(dense_candidates),
        },
        "methods": methods,
    }


def rounded_mean(values: list[float]) -> float | None:
    return round(mean(values), 6) if values else None


def percentile(values: list[float], value: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * value
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 6)
    interpolated = ordered[lower] + (ordered[upper] - ordered[lower]) * (
        position - lower
    )
    return round(interpolated, 6)


def summarize_method(
    query_results: list[dict[str, Any]],
    *,
    method: str,
    ks: list[int],
    top_k: int,
) -> dict[str, Any]:
    positives = [item for item in query_results if not item["expected_no_result"]]
    no_results = [item for item in query_results if item["expected_no_result"]]
    latency_values = [
        float(item["methods"][method]["latency_ms"]) for item in query_results
    ]
    summary: dict[str, Any] = {
        "query_count": len(query_results),
        "positive_query_count": len(positives),
        "no_result_query_count": len(no_results),
        "section_query_count": sum(
            item["methods"][method]["metrics"]["section_evaluated"]
            for item in positives
        ),
        "pass_count": sum(
            item["methods"][method]["diagnostics"]["status"] == "pass"
            for item in query_results
        ),
        "avg_latency_ms": rounded_mean(latency_values),
        "p50_latency_ms": percentile(latency_values, 0.50),
        "p95_latency_ms": percentile(latency_values, 0.95),
    }
    failure_counts = Counter(
        reason
        for item in query_results
        for reason in item["methods"][method]["diagnostics"]["failure_reasons"]
    )
    summary["failure_counts"] = dict(sorted(failure_counts.items()))
    for k in ks:
        for metric_name in ("hit", "recall", "ndcg", "section_hit"):
            key = f"{metric_name}@{k}"
            metric_items = positives
            if metric_name == "section_hit":
                metric_items = [
                    item
                    for item in positives
                    if item["methods"][method]["metrics"]["section_evaluated"]
                ]
            summary[key] = rounded_mean(
                [
                    float(item["methods"][method]["metrics"][key])
                    for item in metric_items
                ]
            )
    mrr_key = f"mrr@{top_k}"
    summary[mrr_key] = rounded_mean(
        [float(item["methods"][method]["metrics"][mrr_key]) for item in positives]
    )
    summary["no_result_accuracy"] = rounded_mean(
        [
            float(item["methods"][method]["metrics"]["no_result_correct"])
            for item in no_results
        ]
    )
    return summary


def build_summary(
    query_results: list[dict[str, Any]],
    *,
    ks: list[int],
    top_k: int,
) -> dict[str, Any]:
    methods = ("keyword", "dense", "hybrid")
    overall = {
        method: summarize_method(
            query_results,
            method=method,
            ks=ks,
            top_k=top_k,
        )
        for method in methods
    }
    by_query_type: dict[str, Any] = {}
    for query_type in sorted({item["query_type"] for item in query_results}):
        selected = [
            item for item in query_results if item["query_type"] == query_type
        ]
        by_query_type[query_type] = {
            method: summarize_method(
                selected,
                method=method,
                ks=ks,
                top_k=top_k,
            )
            for method in methods
        }
    return {"overall": overall, "by_query_type": by_query_type}


def calculate_answerability_metrics(
    query_results: list[dict[str, Any]],
    *,
    threshold: float,
    keyword_fallback: bool,
) -> dict[str, Any]:
    true_positive = 0
    false_negative = 0
    true_negative = 0
    false_positive = 0

    for item in query_results:
        top_score = item["methods"]["dense"]["diagnostics"]["top_score"]
        similarity = (
            float(top_score["similarity"]) if top_score is not None else None
        )
        dense_accepted = similarity is not None and similarity >= threshold
        keyword_accepted = (
            item["methods"]["keyword"]["diagnostics"]["returned_count"] > 0
        )
        predicted_has_result = dense_accepted or (
            keyword_fallback and keyword_accepted
        )
        expected_has_result = not item["expected_no_result"]

        if expected_has_result and predicted_has_result:
            true_positive += 1
        elif expected_has_result:
            false_negative += 1
        elif predicted_has_result:
            false_positive += 1
        else:
            true_negative += 1

    positive_count = true_positive + false_negative
    negative_count = true_negative + false_positive
    positive_recall = true_positive / positive_count if positive_count else 0.0
    no_result_accuracy = true_negative / negative_count if negative_count else 0.0
    total = positive_count + negative_count
    accuracy = (true_positive + true_negative) / total if total else 0.0
    balanced_accuracy = (positive_recall + no_result_accuracy) / 2
    precision_denominator = true_positive + false_positive
    precision = (
        true_positive / precision_denominator if precision_denominator else 0.0
    )
    f1 = (
        2 * precision * positive_recall / (precision + positive_recall)
        if precision + positive_recall
        else 0.0
    )
    return {
        "threshold": round(threshold, 6),
        "true_positive": true_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "positive_recall": round(positive_recall, 6),
        "no_result_accuracy": round(no_result_accuracy, 6),
        "accuracy": round(accuracy, 6),
        "balanced_accuracy": round(balanced_accuracy, 6),
        "precision": round(precision, 6),
        "f1": round(f1, 6),
    }


def build_threshold_analysis(
    query_results: list[dict[str, Any]],
) -> dict[str, Any]:
    similarities = sorted(
        {
            float(top_score["similarity"])
            for item in query_results
            if (
                top_score := item["methods"]["dense"]["diagnostics"]["top_score"]
            )
            is not None
        }
    )
    if not similarities:
        return {"status": "unavailable", "reason": "dense 결과 점수가 없습니다."}

    candidate_thresholds = [0.0]
    candidate_thresholds.extend(
        (left + right) / 2 for left, right in pairwise(similarities)
    )
    candidate_thresholds.append(min(1.0, similarities[-1] + 0.000001))

    policies = {
        "dense_only": False,
        "hybrid_keyword_or_dense": True,
    }
    analysis: dict[str, Any] = {"status": "ok", "policies": {}}
    for policy_name, keyword_fallback in policies.items():
        candidates = [
            calculate_answerability_metrics(
                query_results,
                threshold=threshold,
                keyword_fallback=keyword_fallback,
            )
            for threshold in candidate_thresholds
        ]
        ranked = sorted(
            candidates,
            key=lambda item: (
                -item["balanced_accuracy"],
                -item["no_result_accuracy"],
                -item["positive_recall"],
                item["threshold"],
            ),
        )
        analysis["policies"][policy_name] = {
            "recommended": ranked[0],
            "top_candidates": ranked[:10],
        }
    analysis["selection_basis"] = (
        "validation split에서 balanced_accuracy를 우선 최대화하고, "
        "동률이면 no_result_accuracy와 positive_recall 순으로 선택"
    )
    return analysis


async def validate_judgments(
    connection: asyncpg.Connection,
    cases: list[EvaluationCase],
) -> None:
    document_rows = await connection.fetch(
        "SELECT id, source_type, source_id FROM documents"
    )
    document_ids = {
        (str(row["source_type"]), int(row["source_id"])): int(row["id"])
        for row in document_rows
    }
    missing = sorted(
        {
            judgment.key
            for case in cases
            for judgment in case.judgments
            if judgment.key not in document_ids
        }
    )
    if missing:
        raise ValueError(f"DB에 없는 정답 문서가 있습니다: {missing}")

    chunk_rows = await connection.fetch(
        "SELECT document_id, heading, section_path FROM document_chunks"
    )
    chunks_by_document: dict[int, list[tuple[str | None, str | None]]] = {}
    for row in chunk_rows:
        chunks_by_document.setdefault(int(row["document_id"]), []).append(
            (row["heading"], row["section_path"])
        )

    missing_sections: list[str] = []
    for case in cases:
        for judgment in case.judgments:
            if not judgment.expected_heading and not judgment.expected_section_path:
                continue
            chunks = chunks_by_document.get(document_ids[judgment.key], [])
            matches = any(
                (
                    judgment.expected_heading is None
                    or heading == judgment.expected_heading
                )
                and (
                    judgment.expected_section_path is None
                    or section_path == judgment.expected_section_path
                )
                for heading, section_path in chunks
            )
            if not matches:
                missing_sections.append(
                    f"{case.query_id}: {judgment.key}, "
                    f"heading={judgment.expected_heading!r}, "
                    f"section_path={judgment.expected_section_path!r}"
                )
    if missing_sections:
        details = "\n".join(missing_sections)
        raise ValueError(f"DB chunk에 없는 정답 section이 있습니다:\n{details}")


async def run_evaluation(arguments: argparse.Namespace) -> dict[str, Any]:
    database_settings = get_database_settings()
    connection = await asyncpg.connect(
        host=database_settings.host,
        port=database_settings.port,
        database=database_settings.database,
        user=database_settings.user,
        password=database_settings.password,
        command_timeout=60,
    )
    try:
        if arguments.export_catalog:
            catalog = await fetch_document_catalog(connection)
            write_jsonl(arguments.export_catalog, catalog)
            return {
                "mode": "catalog",
                "output": str(arguments.export_catalog),
                "document_count": len(catalog),
                "section_count": sum(len(item["sections"]) for item in catalog),
            }

        cases = load_dataset(
            arguments.dataset,
            split=arguments.split,
            query_type=arguments.query_type,
            case_limit=arguments.case_limit,
        )
        await validate_judgments(connection, cases)
        if arguments.validate_only:
            split_counts = Counter(case.split for case in cases)
            type_counts = Counter(case.query_type for case in cases)
            return {
                "mode": "validate",
                "dataset": str(arguments.dataset),
                "case_count": len(cases),
                "positive_query_count": sum(
                    not case.expected_no_result for case in cases
                ),
                "no_result_query_count": sum(
                    case.expected_no_result for case in cases
                ),
                "count_by_split": dict(sorted(split_counts.items())),
                "count_by_query_type": dict(sorted(type_counts.items())),
                "status": "ok",
            }
        snapshot_row = await connection.fetchrow(
            """
            SELECT
                (SELECT COUNT(*) FROM documents)::int AS documents,
                (SELECT COUNT(*) FROM document_topics)::int AS document_topics,
                (SELECT COUNT(*) FROM document_chunks)::int AS document_chunks,
                (SELECT COUNT(*) FROM document_chunks WHERE embedding IS NOT NULL)::int
                    AS embedded_chunks
            """
        )
        model_settings = get_model_settings()
        print(
            f"임베딩 모델 로드: {model_settings.name}",
            file=sys.stderr,
        )
        model = await asyncio.to_thread(
            load_embedding_model,
            model_name=model_settings.name,
            device=model_settings.device,
            cache_folder=model_settings.cache_folder,
            trust_remote_code=model_settings.trust_remote_code,
        )

        ks = sorted({k for k in (1, 3, 5, arguments.top_k) if k <= arguments.top_k})
        query_results: list[dict[str, Any]] = []
        evaluation_started_at = perf_counter()
        for index, case in enumerate(cases, start=1):
            print(
                f"[{index}/{len(cases)}] {case.query_id} {case.query}",
                file=sys.stderr,
            )
            query_results.append(
                await evaluate_case(
                    connection,
                    model,
                    model_settings,
                    case,
                    top_k=arguments.top_k,
                    candidate_limit=arguments.candidate_limit,
                    candidate_multiplier=arguments.candidate_multiplier,
                    rrf_k=arguments.rrf_k,
                    ks=ks,
                    similarity_threshold=arguments.similarity_threshold,
                )
            )
        elapsed_seconds = perf_counter() - evaluation_started_at

        count_by_type = Counter(case.query_type for case in cases)
        report = {
            "dataset": {
                "path": str(arguments.dataset),
                "sha256": hashlib.sha256(arguments.dataset.read_bytes()).hexdigest(),
                "split": arguments.split,
                "query_type": arguments.query_type,
                "case_count": len(cases),
                "positive_query_count": sum(
                    not case.expected_no_result for case in cases
                ),
                "no_result_query_count": sum(
                    case.expected_no_result for case in cases
                ),
                "count_by_query_type": dict(sorted(count_by_type.items())),
            },
            "configuration": {
                "model": model_settings.name,
                "top_k": arguments.top_k,
                "candidate_limit": arguments.candidate_limit,
                "candidate_multiplier": arguments.candidate_multiplier,
                "rrf_k": arguments.rrf_k,
                "similarity_threshold": arguments.similarity_threshold,
            },
            "database_snapshot": {
                key: int(value) for key, value in dict(snapshot_row).items()
            },
            "elapsed_seconds": round(elapsed_seconds, 3),
            "summary": build_summary(
                query_results,
                ks=ks,
                top_k=arguments.top_k,
            ),
            "threshold_analysis": (
                build_threshold_analysis(query_results)
                if arguments.similarity_threshold is None
                else {
                    "status": "skipped",
                    "reason": "이미 임계값을 적용한 평가입니다.",
                }
            ),
            "queries": query_results,
        }
        if arguments.output:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        return report
    finally:
        await connection.close()


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("정수여야 합니다.") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("양의 정수여야 합니다.")
    return parsed


def similarity_threshold(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("실수여야 합니다.") from error
    if not -1.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("-1.0부터 1.0 사이여야 합니다.")
    return parsed


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Saver keyword/dense/hybrid 검색 품질 평가"
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--export-catalog",
        type=Path,
        default=None,
        help="평가 대신 현재 DB 문서/section 목록을 JSONL로 저장합니다.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="모델을 로드하지 않고 평가셋 JSON과 정답 문서/section만 검증합니다.",
    )
    parser.add_argument(
        "--split",
        choices=("all", "validation", "test"),
        default="all",
    )
    parser.add_argument(
        "--query-type",
        choices=tuple(sorted(ALLOWED_QUERY_TYPES)),
        default=None,
    )
    parser.add_argument("--case-limit", type=positive_int, default=None)
    parser.add_argument("--top-k", type=positive_int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--candidate-limit",
        type=positive_int,
        default=DEFAULT_HYBRID_CANDIDATE_LIMIT,
    )
    parser.add_argument(
        "--candidate-multiplier",
        type=positive_int,
        default=DEFAULT_CANDIDATE_MULTIPLIER,
    )
    parser.add_argument("--rrf-k", type=positive_int, default=DEFAULT_RRF_K)
    parser.add_argument(
        "--similarity-threshold",
        type=similarity_threshold,
        default=None,
        help=(
            "dense 후보에 적용할 cosine similarity 하한값입니다. "
            f"운영 기본 후보는 {DEFAULT_DENSE_SIMILARITY_THRESHOLD}입니다."
        ),
    )
    arguments = parser.parse_args()
    if arguments.candidate_limit < arguments.top_k:
        parser.error("--candidate-limit은 --top-k보다 크거나 같아야 합니다.")
    return arguments


def main() -> None:
    arguments = parse_arguments()
    report = asyncio.run(run_evaluation(arguments))
    if (
        arguments.output
        and not arguments.export_catalog
        and not arguments.validate_only
    ):
        visible = {
            "output": str(arguments.output),
            "dataset": report["dataset"],
            "configuration": report["configuration"],
            "elapsed_seconds": report["elapsed_seconds"],
            "overall": report["summary"]["overall"],
        }
    else:
        visible = report
    print(json.dumps(visible, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
