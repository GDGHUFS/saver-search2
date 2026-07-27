import asyncio
import os
import unicodedata
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import asyncpg
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.embed_chunks import (
    DEFAULT_EXPECTED_DIM,
    DEFAULT_MODEL_NAME,
    load_embedding_model,
    normalize_embedding,
    to_pgvector_literal,
)

DEFAULT_EXCERPT_CHARS = 500
DEFAULT_LIMIT = 10
DEFAULT_CANDIDATE_MULTIPLIER = 5
DEFAULT_HYBRID_CANDIDATE_LIMIT = 50
DEFAULT_RRF_K = 60
DEFAULT_DENSE_SIMILARITY_THRESHOLD = 0.47


SourceType = Literal["blog", "hufspress"]


class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(
        min_length=1,
        max_length=200,
        description="검색할 문자열",
        examples=["팀플할 장소가 부족함"],
    )

    @field_validator("query")
    @classmethod
    def normalize_and_validate_query(cls, value: str) -> str:
        if any(ord(character) < 32 for character in value):
            raise ValueError("검색어에는 제어 문자를 사용할 수 없습니다.")
        normalized = " ".join(unicodedata.normalize("NFKC", value).split())
        if not normalized:
            raise ValueError("검색어는 비어 있을 수 없습니다.")
        return normalized


class SearchChunkResponse(BaseModel):
    chunk_id: int
    chunk_index: int
    heading: str | None
    section_path: str | None
    excerpt: str


class SearchResultResponse(BaseModel):
    rank: int
    document_id: int
    source_type: SourceType
    source_id: int
    title: str
    category: str | None
    author: str | None
    published_at: str | None
    topics: list[str]
    chunk: SearchChunkResponse
    score: float
    matched_by: list[Literal["keyword", "dense"]]


class SearchResponse(BaseModel):
    query: str
    normalized_query: str
    search_mode: Literal["hybrid"] = "hybrid"
    similarity_threshold: float
    no_result: bool
    result_count: int
    results: list[SearchResultResponse]


@dataclass(frozen=True, slots=True)
class DatabaseSettings:
    host: str
    port: int
    database: str
    user: str
    password: str


@dataclass(frozen=True, slots=True)
class ModelSettings:
    name: str
    expected_dim: int
    device: str | None
    cache_folder: Path | None
    trust_remote_code: bool
    normalize_embeddings: bool


@dataclass(frozen=True, slots=True)
class SearchFilters:
    raw_query: str
    query: str
    compact_query: str
    terms: tuple[str, ...]
    source_type: str | None
    category: str | None
    topic: str | None
    limit: int
    excerpt_chars: int
    dedupe_documents: bool
    candidate_multiplier: int


def get_database_settings() -> DatabaseSettings:
    return DatabaseSettings(
        host=os.getenv("PGHOST", "127.0.0.1"),
        port=int(os.getenv("PGPORT", os.getenv("POSTGRES_PORT", "15432"))),
        database=os.getenv("PGDATABASE", os.getenv("POSTGRES_DB", "saver_search")),
        user=os.getenv("PGUSER", os.getenv("POSTGRES_USER", "saver")),
        password=os.getenv(
            "PGPASSWORD",
            os.getenv("POSTGRES_PASSWORD", "saver_local_password"),
        ),
    )


def get_model_settings() -> ModelSettings:
    cache_home = os.getenv("SENTENCE_TRANSFORMERS_HOME")
    return ModelSettings(
        name=os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL_NAME),
        expected_dim=int(os.getenv("EMBEDDING_DIM", str(DEFAULT_EXPECTED_DIM))),
        device=os.getenv("EMBEDDING_DEVICE"),
        cache_folder=Path(cache_home) if cache_home else None,
        trust_remote_code=os.getenv("EMBEDDING_TRUST_REMOTE_CODE", "false").lower()
        in {"1", "true", "yes"},
        normalize_embeddings=os.getenv("EMBEDDING_NORMALIZE", "true").lower()
        not in {"0", "false", "no"},
    )


def get_dense_similarity_threshold() -> float:
    raw_value = os.getenv(
        "DENSE_SIMILARITY_THRESHOLD",
        str(DEFAULT_DENSE_SIMILARITY_THRESHOLD),
    )
    try:
        threshold = float(raw_value)
    except ValueError as error:
        raise ValueError(
            "DENSE_SIMILARITY_THRESHOLD는 실수여야 합니다."
        ) from error
    if not -1.0 <= threshold <= 1.0:
        raise ValueError(
            "DENSE_SIMILARITY_THRESHOLD는 -1.0부터 1.0 사이여야 합니다."
        )
    return threshold


def get_cors_origins() -> list[str]:
    raw_value = os.getenv(
        "SAVER_CORS_ORIGINS",
        "https://saver.hufstech.com,"
        "http://localhost:3000,http://127.0.0.1:3000",
    )
    return [
        origin.strip()
        for origin in raw_value.split(",")
        if origin.strip()
    ]


def normalize_excerpt(value: str) -> str:
    return " ".join(value.split())


def normalize_keyword_query(value: str) -> tuple[str, str, tuple[str, ...]]:
    normalized = " ".join(unicodedata.normalize("NFKC", value).split())
    compact = "".join(normalized.split())
    terms = tuple(dict.fromkeys(normalized.split()))
    return normalized, compact, terms


def serialize_common_result(row: asyncpg.Record) -> dict[str, Any]:
    published_at = row["published_at"]
    return {
        "document_id": int(row["document_id"]),
        "source_type": str(row["source_type"]),
        "source_id": int(row["source_id"]),
        "title": str(row["title"]),
        "category": row["category"],
        "author": row["author"],
        "published_at": published_at.isoformat() if published_at else None,
        "topics": list(row["topics"]),
        "chunk": {
            "chunk_id": int(row["chunk_id"]),
            "chunk_index": int(row["chunk_index"]),
            "heading": row["heading"],
            "section_path": row["section_path"],
            "excerpt": normalize_excerpt(str(row["excerpt"])),
        },
    }


def serialize_keyword_result(row: asyncpg.Record) -> dict[str, Any]:
    result = serialize_common_result(row)
    result.update(
        {
            "matches": {
                "content": bool(row["content_matched"]),
                "section_path": bool(row["section_path_matched"]),
                "heading": bool(row["heading_matched"]),
                "body": bool(row["body_matched"]),
                "compact": bool(row["compact_matched"]),
                "compact_exact": bool(row["compact_exact_matched"]),
                "all_terms": bool(row["all_terms_matched"]),
                "all_compact_terms": bool(
                    row["all_compact_terms_matched"]
                ),
            },
            "pgroonga_score": float(row["pgroonga_score"]),
            "keyword_score": float(row["keyword_score"]),
        }
    )
    return result


def serialize_dense_result(row: asyncpg.Record) -> dict[str, Any]:
    result = serialize_common_result(row)
    result.update(
        {
            "embedding_model": row["embedding_model"],
            "cosine_distance": round(float(row["cosine_distance"]), 6),
            "similarity": round(float(row["similarity"]), 6),
        }
    )
    return result


def apply_dense_similarity_threshold(
    results: list[dict[str, Any]],
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    return [
        result for result in results if float(result["similarity"]) >= threshold
    ]


def make_candidate_filters(
    filters: SearchFilters,
    *,
    candidate_limit: int,
) -> SearchFilters:
    return SearchFilters(
        raw_query=filters.raw_query,
        query=filters.query,
        compact_query=filters.compact_query,
        terms=filters.terms,
        source_type=filters.source_type,
        category=filters.category,
        topic=filters.topic,
        limit=candidate_limit,
        excerpt_chars=filters.excerpt_chars,
        dedupe_documents=True,
        candidate_multiplier=filters.candidate_multiplier,
    )


def make_rrf_evidence(
    result: dict[str, Any] | None,
    *,
    rank: int | None,
    contribution: float,
    source: Literal["keyword", "dense"],
) -> dict[str, Any] | None:
    if result is None or rank is None:
        return None

    evidence: dict[str, Any] = {
        "rank": rank,
        "contribution": round(contribution, 9),
        "chunk": result["chunk"],
    }
    if source == "keyword":
        evidence.update(
            {
                "keyword_score": result["keyword_score"],
                "matches": result["matches"],
            }
        )
    else:
        evidence.update(
            {
                "similarity": result["similarity"],
                "cosine_distance": result["cosine_distance"],
            }
        )
    return evidence


def fuse_rrf_results(
    keyword_results: list[dict[str, Any]],
    dense_results: list[dict[str, Any]],
    *,
    rrf_k: int,
    limit: int,
) -> list[dict[str, Any]]:
    fused_by_document: dict[int, dict[str, Any]] = {}

    for source, results in (
        ("keyword", keyword_results),
        ("dense", dense_results),
    ):
        for rank, result in enumerate(results, start=1):
            document_id = int(result["document_id"])
            entry = fused_by_document.setdefault(
                document_id,
                {
                    "keyword_result": None,
                    "dense_result": None,
                    "keyword_rank": None,
                    "dense_rank": None,
                },
            )
            result_key = f"{source}_result"
            if entry[result_key] is not None:
                continue
            entry[result_key] = result
            entry[f"{source}_rank"] = rank

    fused_results: list[dict[str, Any]] = []
    for document_id, entry in fused_by_document.items():
        keyword_rank = entry["keyword_rank"]
        dense_rank = entry["dense_rank"]
        keyword_contribution = (
            1.0 / (rrf_k + keyword_rank) if keyword_rank is not None else 0.0
        )
        dense_contribution = (
            1.0 / (rrf_k + dense_rank) if dense_rank is not None else 0.0
        )
        rrf_score = keyword_contribution + dense_contribution

        if keyword_rank is not None and (
            dense_rank is None or keyword_rank <= dense_rank
        ):
            representative_source = "keyword"
            representative = entry["keyword_result"]
        else:
            representative_source = "dense"
            representative = entry["dense_result"]

        matched_by = [
            source
            for source, rank in (
                ("keyword", keyword_rank),
                ("dense", dense_rank),
            )
            if rank is not None
        ]
        fused_results.append(
            {
                "document_id": document_id,
                "source_type": representative["source_type"],
                "source_id": representative["source_id"],
                "title": representative["title"],
                "category": representative["category"],
                "author": representative["author"],
                "published_at": representative["published_at"],
                "topics": representative["topics"],
                "chunk": representative["chunk"],
                "representative_source": representative_source,
                "matched_by": matched_by,
                "rrf_score": round(rrf_score, 9),
                "ranks": {
                    "keyword": keyword_rank,
                    "dense": dense_rank,
                },
                "contributions": {
                    "keyword": round(keyword_contribution, 9),
                    "dense": round(dense_contribution, 9),
                },
                "evidence": {
                    "keyword": make_rrf_evidence(
                        entry["keyword_result"],
                        rank=keyword_rank,
                        contribution=keyword_contribution,
                        source="keyword",
                    ),
                    "dense": make_rrf_evidence(
                        entry["dense_result"],
                        rank=dense_rank,
                        contribution=dense_contribution,
                        source="dense",
                    ),
                },
            }
        )

    fused_results.sort(
        key=lambda result: (
            -result["rrf_score"],
            -len(result["matched_by"]),
            min(rank for rank in result["ranks"].values() if rank is not None),
            result["document_id"],
        )
    )
    return fused_results[:limit]


def build_keyword_sql(filters: SearchFilters) -> tuple[str, list[Any]]:
    values: list[Any] = [filters.query, filters.compact_query]
    query_placeholder = "$1"
    compact_placeholder = "$2"

    def field_match(field: str, placeholder: str) -> str:
        return f"COALESCE({field} &@ {placeholder}, FALSE)"

    def any_field_match(placeholder: str) -> str:
        return f"""
        (
            {field_match('c.content', placeholder)}
            OR {field_match('c.section_path', placeholder)}
            OR {field_match('c.heading', placeholder)}
            OR {field_match('c.body', placeholder)}
        )
        """

    term_match_sql: list[str] = []
    compact_term_match_sql: list[str] = []
    heading_term_score_sql: list[str] = []
    section_term_score_sql: list[str] = []
    body_term_score_sql: list[str] = []
    compact_term_score_sql: list[str] = []
    for term in filters.terms:
        values.append(term)
        placeholder = f"${len(values)}"
        term_match_sql.append(any_field_match(placeholder))
        compact_term_match = field_match(
            "c.search_text_compact",
            placeholder,
        )
        compact_term_match_sql.append(compact_term_match)
        heading_term_score_sql.append(
            f"CASE WHEN {field_match('c.heading', placeholder)} "
            "THEN 4.0 ELSE 0.0 END"
        )
        section_term_score_sql.append(
            f"CASE WHEN {field_match('c.section_path', placeholder)} "
            "THEN 3.0 ELSE 0.0 END"
        )
        body_term_score_sql.append(
            f"CASE WHEN {field_match('c.body', placeholder)} "
            "THEN 1.0 ELSE 0.0 END"
        )
        compact_term_score_sql.append(
            f"CASE WHEN {compact_term_match} THEN 2.0 ELSE 0.0 END"
        )
    all_terms_sql = (
        "(" + " AND ".join(term_match_sql) + ")" if term_match_sql else "FALSE"
    )
    all_compact_terms_sql = (
        "(" + " AND ".join(compact_term_match_sql) + ")"
        if compact_term_match_sql
        else "FALSE"
    )
    per_term_score_sql = " + ".join(
        heading_term_score_sql
        + section_term_score_sql
        + body_term_score_sql
        + compact_term_score_sql
    )
    if not per_term_score_sql:
        per_term_score_sql = "0.0"
    normal_match_sql = any_field_match(query_placeholder)
    compact_match_sql = field_match("c.search_text_compact", compact_placeholder)

    conditions = [
        f"""
        (
            {normal_match_sql}
            OR {compact_match_sql}
            OR {all_terms_sql}
            OR {all_compact_terms_sql}
        )
        """
    ]

    if filters.source_type:
        values.append(filters.source_type)
        conditions.append(f"d.source_type = ${len(values)}")
    if filters.category:
        values.append(filters.category)
        conditions.append(f"d.category = ${len(values)}")
    if filters.topic:
        values.append(filters.topic)
        conditions.append(
            f"""
            EXISTS (
                SELECT 1
                FROM document_topics AS filter_topic
                WHERE
                    filter_topic.document_id = d.id
                    AND filter_topic.name = ${len(values)}
            )
            """
        )

    values.append(filters.excerpt_chars)
    excerpt_chars_placeholder = f"${len(values)}"

    content_match_sql = field_match("c.content", query_placeholder)
    section_match_sql = field_match("c.section_path", query_placeholder)
    heading_match_sql = field_match("c.heading", query_placeholder)
    body_match_sql = field_match("c.body", query_placeholder)
    heading_exact_sql = (
        f"strpos(COALESCE(c.heading, ''), {query_placeholder}) > 0"
    )
    section_exact_sql = (
        f"strpos(COALESCE(c.section_path, ''), {query_placeholder}) > 0"
    )
    body_exact_sql = f"strpos(COALESCE(c.body, ''), {query_placeholder}) > 0"
    compact_exact_sql = (
        f"strpos(c.search_text_compact, {compact_placeholder}) > 0"
    )
    weighted_score_sql = f"""
        (
            CASE WHEN {heading_exact_sql} THEN 20.0 ELSE 0.0 END
            + CASE WHEN {section_exact_sql} THEN 14.0 ELSE 0.0 END
            + CASE WHEN {body_exact_sql} THEN 8.0 ELSE 0.0 END
            + CASE WHEN {heading_match_sql} THEN 8.0 ELSE 0.0 END
            + CASE WHEN {section_match_sql} THEN 5.0 ELSE 0.0 END
            + CASE WHEN {compact_exact_sql} THEN 5.0 ELSE 0.0 END
            + CASE WHEN {compact_match_sql} THEN 3.0 ELSE 0.0 END
            + CASE WHEN {body_match_sql} THEN 2.0 ELSE 0.0 END
            + CASE WHEN {content_match_sql} THEN 1.0 ELSE 0.0 END
            + CASE WHEN {all_terms_sql} THEN 1.0 ELSE 0.0 END
            + CASE WHEN {all_compact_terms_sql} THEN 2.0 ELSE 0.0 END
            + ({per_term_score_sql})
            + COALESCE(pgroonga_score(c.tableoid, c.ctid), 0.0)
        )
    """
    where_sql = " AND ".join(conditions)
    base_sql = f"""
        SELECT
            d.id AS document_id,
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
            ) AS topics,
            c.id AS chunk_id,
            c.chunk_index,
            c.heading,
            c.section_path,
            left(COALESCE(c.body, c.content), {excerpt_chars_placeholder}) AS excerpt,
            {section_match_sql} AS section_path_matched,
            {heading_match_sql} AS heading_matched,
            {body_match_sql} AS body_matched,
            {content_match_sql} AS content_matched,
            {compact_match_sql} AS compact_matched,
            {compact_exact_sql} AS compact_exact_matched,
            {all_terms_sql} AS all_terms_matched,
            {all_compact_terms_sql} AS all_compact_terms_matched,
            COALESCE(pgroonga_score(c.tableoid, c.ctid), 0.0) AS pgroonga_score,
            {weighted_score_sql} AS keyword_score
        FROM document_chunks AS c
        JOIN documents AS d ON d.id = c.document_id
        WHERE {where_sql}
    """
    order_sql = """
        keyword_score DESC,
        heading_matched DESC,
        section_path_matched DESC,
        body_matched DESC,
        pgroonga_score DESC,
        published_at DESC NULLS LAST,
        document_id,
        chunk_index
    """
    if filters.dedupe_documents:
        candidate_limit = min(filters.limit * filters.candidate_multiplier, 1000)
        values.append(candidate_limit)
        candidate_limit_placeholder = f"${len(values)}"
        values.append(filters.limit)
        limit_placeholder = f"${len(values)}"
        return (
            f"""
            WITH ranked_chunks AS (
                {base_sql}
                ORDER BY {order_sql}
                LIMIT {candidate_limit_placeholder}
            ),
            best_per_document AS (
                SELECT DISTINCT ON (document_id) *
                FROM ranked_chunks
                ORDER BY
                    document_id,
                    keyword_score DESC,
                    heading_matched DESC,
                    section_path_matched DESC,
                    body_matched DESC,
                    pgroonga_score DESC,
                    chunk_index
            )
            SELECT *
            FROM best_per_document
            ORDER BY {order_sql}
            LIMIT {limit_placeholder}
            """,
            values,
        )

    values.append(filters.limit)
    limit_placeholder = f"${len(values)}"
    return (
        f"""
        {base_sql}
        ORDER BY {order_sql}
        LIMIT {limit_placeholder}
        """,
        values,
    )


def build_dense_sql(
    filters: SearchFilters,
    *,
    query_vector: str,
    model_name: str,
    allow_any_model: bool,
) -> tuple[str, list[Any]]:
    values: list[Any] = [query_vector]
    query_vector_placeholder = "$1"
    conditions = ["c.embedding IS NOT NULL"]

    if not allow_any_model:
        values.append(model_name)
        conditions.append(f"c.embedding_model = ${len(values)}")
    if filters.source_type:
        values.append(filters.source_type)
        conditions.append(f"d.source_type = ${len(values)}")
    if filters.category:
        values.append(filters.category)
        conditions.append(f"d.category = ${len(values)}")
    if filters.topic:
        values.append(filters.topic)
        conditions.append(
            f"""
            EXISTS (
                SELECT 1
                FROM document_topics AS filter_topic
                WHERE
                    filter_topic.document_id = d.id
                    AND filter_topic.name = ${len(values)}
            )
            """
        )

    values.append(filters.excerpt_chars)
    excerpt_chars_placeholder = f"${len(values)}"

    distance_sql = f"c.embedding <=> {query_vector_placeholder}::vector"
    where_sql = " AND ".join(conditions)
    base_sql = f"""
        SELECT
            d.id AS document_id,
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
            ) AS topics,
            c.id AS chunk_id,
            c.chunk_index,
            c.heading,
            c.section_path,
            left(COALESCE(c.body, c.content), {excerpt_chars_placeholder}) AS excerpt,
            c.embedding_model,
            {distance_sql} AS cosine_distance,
            1 - ({distance_sql}) AS similarity
        FROM document_chunks AS c
        JOIN documents AS d ON d.id = c.document_id
        WHERE {where_sql}
    """
    if filters.dedupe_documents:
        candidate_limit = min(filters.limit * filters.candidate_multiplier, 1000)
        values.append(candidate_limit)
        candidate_limit_placeholder = f"${len(values)}"
        values.append(filters.limit)
        limit_placeholder = f"${len(values)}"
        return (
            f"""
            WITH ranked_chunks AS (
                {base_sql}
                ORDER BY cosine_distance
                LIMIT {candidate_limit_placeholder}
            ),
            best_per_document AS (
                SELECT DISTINCT ON (document_id) *
                FROM ranked_chunks
                ORDER BY document_id, cosine_distance
            )
            SELECT *
            FROM best_per_document
            ORDER BY cosine_distance
            LIMIT {limit_placeholder}
            """,
            values,
        )

    values.append(filters.limit)
    limit_placeholder = f"${len(values)}"
    return (
        f"""
        {base_sql}
        ORDER BY cosine_distance
        LIMIT {limit_placeholder}
        """,
        values,
    )


def encode_query_vector(model: Any, model_settings: ModelSettings, query: str) -> str:
    embedding = model.encode(
        [query],
        batch_size=1,
        convert_to_numpy=True,
        normalize_embeddings=model_settings.normalize_embeddings,
        show_progress_bar=False,
    )[0]
    vector = normalize_embedding(embedding, expected_dim=model_settings.expected_dim)
    return to_pgvector_literal(vector)


async def fetch_status(pool: asyncpg.Pool) -> dict[str, int]:
    async with pool.acquire() as connection:
        row = await connection.fetchrow(
            """
            SELECT
                (SELECT COUNT(*) FROM documents)::int AS documents,
                (SELECT COUNT(*) FROM document_topics)::int AS document_topics,
                (SELECT COUNT(*) FROM document_chunks)::int AS document_chunks,
                (SELECT COUNT(*) FROM document_chunks WHERE embedding IS NOT NULL)::int
                    AS embedded_chunks,
                (SELECT COUNT(DISTINCT section_path) FROM document_chunks)::int
                    AS section_paths
            """
        )
    if row is None:
        raise RuntimeError("DB 상태를 읽지 못했습니다.")
    return {key: int(value) for key, value in dict(row).items()}


@asynccontextmanager
async def lifespan(application: FastAPI):
    database_settings = get_database_settings()
    model_settings = get_model_settings()
    dense_similarity_threshold = get_dense_similarity_threshold()

    pool = await asyncpg.create_pool(
        host=database_settings.host,
        port=database_settings.port,
        database=database_settings.database,
        user=database_settings.user,
        password=database_settings.password,
        min_size=1,
        max_size=5,
        command_timeout=30,
    )
    model = await asyncio.to_thread(
        load_embedding_model,
        model_name=model_settings.name,
        device=model_settings.device,
        cache_folder=model_settings.cache_folder,
        trust_remote_code=model_settings.trust_remote_code,
    )

    application.state.pool = pool
    application.state.model = model
    application.state.model_settings = model_settings
    application.state.dense_similarity_threshold = dense_similarity_threshold
    application.state.model_lock = asyncio.Lock()
    try:
        yield
    finally:
        await pool.close()


app = FastAPI(
    title="Saver Search Engine API",
    version="0.2.0",
    description="Saver 웹에서 사용하는 PGroonga·pgvector 하이브리드 검색 API입니다.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def make_filters(
    *,
    q: str,
    source_type: SourceType | None,
    category: str | None,
    topic: str | None,
    limit: int,
    excerpt_chars: int,
    dedupe_documents: bool,
    candidate_multiplier: int,
) -> SearchFilters:
    normalized_query, compact_query, terms = normalize_keyword_query(q)
    if not normalized_query:
        raise HTTPException(status_code=422, detail="q는 비어 있을 수 없습니다.")
    return SearchFilters(
        raw_query=q,
        query=normalized_query,
        compact_query=compact_query,
        terms=terms,
        source_type=source_type,
        category=category.strip() if category and category.strip() else None,
        topic=topic.strip() if topic and topic.strip() else None,
        limit=limit,
        excerpt_chars=excerpt_chars,
        dedupe_documents=dedupe_documents,
        candidate_multiplier=candidate_multiplier,
    )


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/search/status", tags=["search"])
async def search_status(request: Request) -> dict[str, Any]:
    status = await fetch_status(request.app.state.pool)
    return {
        "database": status,
        "model": {
            "name": request.app.state.model_settings.name,
            "expected_dim": request.app.state.model_settings.expected_dim,
            "normalize_embeddings": request.app.state.model_settings.normalize_embeddings,
            "dense_similarity_threshold": (
                request.app.state.dense_similarity_threshold
            ),
        },
    }


@app.get("/search/keyword", tags=["search"])
async def keyword_search(
    request: Request,
    q: str = Query(..., min_length=1, description="검색어"),
    source_type: SourceType | None = Query(None),
    category: str | None = Query(None),
    topic: str | None = Query(None),
    limit: int = Query(DEFAULT_LIMIT, ge=1, le=100),
    excerpt_chars: int = Query(DEFAULT_EXCERPT_CHARS, ge=80, le=2000),
    dedupe_documents: bool = Query(False),
    candidate_multiplier: int = Query(DEFAULT_CANDIDATE_MULTIPLIER, ge=1, le=50),
) -> dict[str, Any]:
    filters = make_filters(
        q=q,
        source_type=source_type,
        category=category,
        topic=topic,
        limit=limit,
        excerpt_chars=excerpt_chars,
        dedupe_documents=dedupe_documents,
        candidate_multiplier=candidate_multiplier,
    )
    sql, values = build_keyword_sql(filters)
    started_at = perf_counter()
    async with request.app.state.pool.acquire() as connection:
        rows = await connection.fetch(sql, *values)
    elapsed_ms = (perf_counter() - started_at) * 1000
    return {
        "query": filters.raw_query,
        "normalized_query": filters.query,
        "compact_query": filters.compact_query,
        "terms": list(filters.terms),
        "filters": {
            "source_type": filters.source_type,
            "category": filters.category,
            "topic": filters.topic,
        },
        "limit": filters.limit,
        "dedupe_documents": filters.dedupe_documents,
        "result_count": len(rows),
        "elapsed_ms": round(elapsed_ms, 3),
        "results": [serialize_keyword_result(row) for row in rows],
    }


@app.get("/search/dense", tags=["search"])
async def dense_search(
    request: Request,
    q: str = Query(..., min_length=1, description="검색어"),
    source_type: SourceType | None = Query(None),
    category: str | None = Query(None),
    topic: str | None = Query(None),
    limit: int = Query(DEFAULT_LIMIT, ge=1, le=100),
    excerpt_chars: int = Query(DEFAULT_EXCERPT_CHARS, ge=80, le=2000),
    dedupe_documents: bool = Query(False),
    candidate_multiplier: int = Query(DEFAULT_CANDIDATE_MULTIPLIER, ge=1, le=50),
    allow_any_model: bool = Query(False),
) -> dict[str, Any]:
    filters = make_filters(
        q=q,
        source_type=source_type,
        category=category,
        topic=topic,
        limit=limit,
        excerpt_chars=excerpt_chars,
        dedupe_documents=dedupe_documents,
        candidate_multiplier=candidate_multiplier,
    )

    encode_started_at = perf_counter()
    async with request.app.state.model_lock:
        query_vector = await asyncio.to_thread(
            encode_query_vector,
            request.app.state.model,
            request.app.state.model_settings,
            filters.query,
        )
    encode_ms = (perf_counter() - encode_started_at) * 1000

    sql, values = build_dense_sql(
        filters,
        query_vector=query_vector,
        model_name=request.app.state.model_settings.name,
        allow_any_model=allow_any_model,
    )
    search_started_at = perf_counter()
    async with request.app.state.pool.acquire() as connection:
        rows = await connection.fetch(sql, *values)
    search_ms = (perf_counter() - search_started_at) * 1000
    dense_results_before_threshold = [
        serialize_dense_result(row) for row in rows
    ]
    threshold = request.app.state.dense_similarity_threshold
    dense_results = apply_dense_similarity_threshold(
        dense_results_before_threshold,
        threshold=threshold,
    )
    return {
        "query": filters.raw_query,
        "normalized_query": filters.query,
        "filters": {
            "source_type": filters.source_type,
            "category": filters.category,
            "topic": filters.topic,
        },
        "model": {
            "name": request.app.state.model_settings.name,
            "expected_dim": request.app.state.model_settings.expected_dim,
            "allow_any_model": allow_any_model,
        },
        "limit": filters.limit,
        "dedupe_documents": filters.dedupe_documents,
        "similarity_threshold": threshold,
        "candidate_count_before_threshold": len(dense_results_before_threshold),
        "result_count": len(dense_results),
        "no_result": len(dense_results) == 0,
        "elapsed_ms": {
            "encode": round(encode_ms, 3),
            "search": round(search_ms, 3),
            "total": round(encode_ms + search_ms, 3),
        },
        "results": dense_results,
    }


@app.get("/search/hybrid", tags=["search"])
async def hybrid_search(
    request: Request,
    q: str = Query(..., min_length=1, description="검색어"),
    source_type: SourceType | None = Query(None),
    category: str | None = Query(None),
    topic: str | None = Query(None),
    limit: int = Query(DEFAULT_LIMIT, ge=1, le=100),
    candidate_limit: int = Query(DEFAULT_HYBRID_CANDIDATE_LIMIT, ge=1, le=200),
    rrf_k: int = Query(DEFAULT_RRF_K, ge=1, le=1000),
    excerpt_chars: int = Query(DEFAULT_EXCERPT_CHARS, ge=80, le=2000),
    candidate_multiplier: int = Query(DEFAULT_CANDIDATE_MULTIPLIER, ge=1, le=50),
) -> dict[str, Any]:
    if candidate_limit < limit:
        raise HTTPException(
            status_code=422,
            detail="candidate_limit은 limit보다 크거나 같아야 합니다.",
        )

    total_started_at = perf_counter()
    filters = make_filters(
        q=q,
        source_type=source_type,
        category=category,
        topic=topic,
        limit=limit,
        excerpt_chars=excerpt_chars,
        dedupe_documents=True,
        candidate_multiplier=candidate_multiplier,
    )
    candidate_filters = make_candidate_filters(
        filters,
        candidate_limit=candidate_limit,
    )
    keyword_sql, keyword_values = build_keyword_sql(candidate_filters)

    encode_started_at = perf_counter()
    async with request.app.state.model_lock:
        query_vector = await asyncio.to_thread(
            encode_query_vector,
            request.app.state.model,
            request.app.state.model_settings,
            filters.query,
        )
    encode_ms = (perf_counter() - encode_started_at) * 1000
    dense_sql, dense_values = build_dense_sql(
        candidate_filters,
        query_vector=query_vector,
        model_name=request.app.state.model_settings.name,
        allow_any_model=False,
    )

    async with request.app.state.pool.acquire() as connection:
        keyword_started_at = perf_counter()
        keyword_rows = await connection.fetch(keyword_sql, *keyword_values)
        keyword_ms = (perf_counter() - keyword_started_at) * 1000

        dense_started_at = perf_counter()
        dense_rows = await connection.fetch(dense_sql, *dense_values)
        dense_ms = (perf_counter() - dense_started_at) * 1000

    keyword_results = [serialize_keyword_result(row) for row in keyword_rows]
    dense_results_before_threshold = [
        serialize_dense_result(row) for row in dense_rows
    ]
    threshold = request.app.state.dense_similarity_threshold
    dense_results = apply_dense_similarity_threshold(
        dense_results_before_threshold,
        threshold=threshold,
    )
    fusion_started_at = perf_counter()
    hybrid_results = fuse_rrf_results(
        keyword_results,
        dense_results,
        rrf_k=rrf_k,
        limit=limit,
    )
    fusion_ms = (perf_counter() - fusion_started_at) * 1000
    total_ms = (perf_counter() - total_started_at) * 1000

    return {
        "query": filters.raw_query,
        "normalized_query": filters.query,
        "compact_query": filters.compact_query,
        "terms": list(filters.terms),
        "filters": {
            "source_type": filters.source_type,
            "category": filters.category,
            "topic": filters.topic,
        },
        "rrf": {
            "k": rrf_k,
            "formula": "1 / (k + rank)",
            "ranking_unit": "document",
        },
        "limit": limit,
        "candidate_limit": candidate_limit,
        "similarity_threshold": threshold,
        "candidate_counts": {
            "keyword": len(keyword_results),
            "dense_before_threshold": len(dense_results_before_threshold),
            "dense": len(dense_results),
            "union": len(
                {
                    result["document_id"]
                    for result in keyword_results + dense_results
                }
            ),
        },
        "result_count": len(hybrid_results),
        "no_result": len(hybrid_results) == 0,
        "elapsed_ms": {
            "dense_encode": round(encode_ms, 3),
            "keyword_search": round(keyword_ms, 3),
            "dense_search": round(dense_ms, 3),
            "fusion": round(fusion_ms, 3),
            "total": round(total_ms, 3),
        },
        "results": hybrid_results,
    }


@app.post(
    "/search/work",
    tags=["search"],
    response_model=SearchResponse,
    response_model_by_alias=True,
    summary="Saver 검색 작업",
    description=(
        "Saver 프런트엔드에서 검색어를 받아 RRF hybrid 검색 결과를 반환합니다."
    ),
    responses={
        200: {"description": "검색 성공"},
        422: {"description": "검색 요청 형식이 올바르지 않음"},
    },
)
async def search_work(
    request: Request,
    search_request: SearchRequest,
) -> SearchResponse:
    hybrid_response = await hybrid_search(
        request=request,
        q=search_request.query,
        source_type=None,
        category=None,
        topic=None,
        limit=DEFAULT_LIMIT,
        candidate_limit=DEFAULT_HYBRID_CANDIDATE_LIMIT,
        rrf_k=DEFAULT_RRF_K,
        excerpt_chars=DEFAULT_EXCERPT_CHARS,
        candidate_multiplier=DEFAULT_CANDIDATE_MULTIPLIER,
    )
    results = [
        SearchResultResponse(
            rank=rank,
            document_id=result["document_id"],
            source_type=result["source_type"],
            source_id=result["source_id"],
            title=result["title"],
            category=result["category"],
            author=result["author"],
            published_at=result["published_at"],
            topics=result["topics"],
            chunk=SearchChunkResponse(**result["chunk"]),
            score=result["rrf_score"],
            matched_by=result["matched_by"],
        )
        for rank, result in enumerate(hybrid_response["results"], start=1)
    ]
    return SearchResponse(
        query=search_request.query,
        normalized_query=hybrid_response["normalized_query"],
        similarity_threshold=hybrid_response["similarity_threshold"],
        no_result=hybrid_response["no_result"],
        result_count=len(results),
        results=results,
    )


@app.get("/search/compare", tags=["search"])
async def compare_search(
    request: Request,
    q: str = Query(..., min_length=1, description="검색어"),
    source_type: SourceType | None = Query(None),
    category: str | None = Query(None),
    topic: str | None = Query(None),
    limit: int = Query(5, ge=1, le=50),
    excerpt_chars: int = Query(DEFAULT_EXCERPT_CHARS, ge=80, le=2000),
    dedupe_documents: bool = Query(True),
    candidate_multiplier: int = Query(DEFAULT_CANDIDATE_MULTIPLIER, ge=1, le=50),
) -> dict[str, Any]:
    filters = make_filters(
        q=q,
        source_type=source_type,
        category=category,
        topic=topic,
        limit=limit,
        excerpt_chars=excerpt_chars,
        dedupe_documents=dedupe_documents,
        candidate_multiplier=candidate_multiplier,
    )

    keyword_sql, keyword_values = build_keyword_sql(filters)
    encode_started_at = perf_counter()
    async with request.app.state.model_lock:
        query_vector = await asyncio.to_thread(
            encode_query_vector,
            request.app.state.model,
            request.app.state.model_settings,
            filters.query,
        )
    encode_ms = (perf_counter() - encode_started_at) * 1000
    dense_sql, dense_values = build_dense_sql(
        filters,
        query_vector=query_vector,
        model_name=request.app.state.model_settings.name,
        allow_any_model=False,
    )

    async with request.app.state.pool.acquire() as connection:
        keyword_started_at = perf_counter()
        keyword_rows = await connection.fetch(keyword_sql, *keyword_values)
        keyword_ms = (perf_counter() - keyword_started_at) * 1000

        dense_started_at = perf_counter()
        dense_rows = await connection.fetch(dense_sql, *dense_values)
        dense_ms = (perf_counter() - dense_started_at) * 1000

    keyword_results = [serialize_keyword_result(row) for row in keyword_rows]
    dense_results_before_threshold = [
        serialize_dense_result(row) for row in dense_rows
    ]
    threshold = request.app.state.dense_similarity_threshold
    dense_results = apply_dense_similarity_threshold(
        dense_results_before_threshold,
        threshold=threshold,
    )
    keyword_docs = {
        (result["source_type"], result["source_id"]) for result in keyword_results
    }
    dense_docs = {(result["source_type"], result["source_id"]) for result in dense_results}
    overlap = sorted(keyword_docs & dense_docs)
    return {
        "query": filters.raw_query,
        "normalized_query": filters.query,
        "compact_query": filters.compact_query,
        "terms": list(filters.terms),
        "filters": {
            "source_type": filters.source_type,
            "category": filters.category,
            "topic": filters.topic,
        },
        "limit": filters.limit,
        "dedupe_documents": filters.dedupe_documents,
        "similarity_threshold": threshold,
        "overlap": {
            "document_count": len(overlap),
            "documents": [
                {"source_type": source_type_value, "source_id": source_id}
                for source_type_value, source_id in overlap
            ],
        },
        "elapsed_ms": {
            "keyword": round(keyword_ms, 3),
            "dense_encode": round(encode_ms, 3),
            "dense_search": round(dense_ms, 3),
        },
        "keyword": {
            "result_count": len(keyword_results),
            "results": keyword_results,
        },
        "dense": {
            "candidate_count_before_threshold": len(
                dense_results_before_threshold
            ),
            "result_count": len(dense_results),
            "results": dense_results,
        },
    }
