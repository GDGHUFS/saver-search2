import asyncio
import math
import os
import unicodedata
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import asyncpg
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import RedirectResponse

from src.api_schemas import (
    CompareSearchResponse,
    DenseSearchResponse,
    HealthResponse,
    HybridSearchResponse,
    KeywordSearchResponse,
    SearchStatusResponse,
)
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


API_DESCRIPTION = """
Saver Search API는 블로그와 학보 문서를 Markdown section 단위로 검색합니다.

## 검색 방식

- **키워드 검색**은 PGroonga 전문 검색과 제목·본문·section별 가중치를 사용합니다.
- **의미 검색**은 Qwen embedding과 pgvector cosine 거리를 사용합니다.
- **하이브리드 검색**은 두 후보 순위를 Reciprocal Rank Fusion(RRF)으로 결합합니다.
- **비교 검색**은 같은 조건의 키워드·의미 검색 결과와 교집합을 나란히 보여줍니다.

검색 전 `import_sqlite.py`, `chunk_documents.py`, `embed_chunks.py` 순서로 데이터가
준비되어야 합니다. 모든 검색 API는 읽기 전용이며, 결과의 `elapsed_ms`는 로컬
관찰용 처리시간입니다.
"""


OPENAPI_TAGS = [
    {
        "name": "system",
        "description": "프로세스 준비 상태와 기본 연결 상태를 확인합니다.",
    },
    {
        "name": "search",
        "description": (
            "검색 데이터 적재 상태를 확인하고 PGroonga, pgvector, RRF 검색을 실행합니다."
        ),
    },
]


SEARCH_VALIDATION_RESPONSES = {
    422: {
        "description": (
            "쿼리 파라미터의 범위·형식이 잘못되었거나 정규화한 검색어가 비어 있습니다."
        ),
        "content": {
            "application/json": {
                "examples": {
                    "empty_query": {
                        "summary": "공백으로만 구성된 검색어",
                        "value": {"detail": "q는 비어 있을 수 없습니다."},
                    },
                }
            }
        },
    }
}


HYBRID_VALIDATION_RESPONSES = {
    422: {
        "description": (
            "쿼리 파라미터가 잘못되었거나, 검색어가 비어 있거나, 후보 수가 결과 수보다 "
            "작습니다."
        ),
        "content": {
            "application/json": {
                "examples": {
                    "empty_query": {
                        "summary": "공백으로만 구성된 검색어",
                        "value": {"detail": "q는 비어 있을 수 없습니다."},
                    },
                    "invalid_candidate_limit": {
                        "summary": "하이브리드 후보 수 오류",
                        "value": {
                            "detail": "candidate_limit은 limit보다 크거나 같아야 합니다."
                        },
                    },
                }
            }
        },
    }
}


SourceType = Literal["blog", "hufspress"]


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
    for term in filters.terms:
        values.append(term)
        term_match_sql.append(any_field_match(f"${len(values)}"))
    all_terms_sql = (
        "(" + " AND ".join(term_match_sql) + ")" if term_match_sql else "FALSE"
    )
    normal_match_sql = any_field_match(query_placeholder)
    compact_match_sql = field_match("c.search_text_compact", compact_placeholder)

    conditions = [
        f"""
        (
            {normal_match_sql}
            OR {compact_match_sql}
            OR {all_terms_sql}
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
    return {key: int(row[key]) for key in row.keys()}


@asynccontextmanager
async def lifespan(application: FastAPI):
    database_settings = get_database_settings()
    model_settings = get_model_settings()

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
    application.state.model_lock = asyncio.Lock()
    try:
        yield
    finally:
        await pool.close()


app = FastAPI(
    title="Saver 문서 검색 API",
    summary="PGroonga와 pgvector를 결합한 한국어 문서 검색 API",
    version="0.2.0",
    description=API_DESCRIPTION,
    openapi_tags=OPENAPI_TAGS,
    lifespan=lifespan,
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


@app.get(
    "/health",
    tags=["system"],
    response_model=HealthResponse,
    summary="API 준비 상태 확인",
    description=(
        "애플리케이션 lifespan이 완료되어 DB pool과 embedding 모델을 사용할 수 있으면 "
        "`ok`를 반환합니다. 컨테이너 healthcheck가 이 엔드포인트를 사용합니다."
    ),
    response_description="API가 요청을 처리할 수 있는 상태",
    operation_id="get_health",
)
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get(
    "/search/status",
    tags=["search"],
    response_model=SearchStatusResponse,
    summary="검색 데이터와 모델 상태 조회",
    description=(
        "문서·토픽·chunk·embedding 적재 건수와 현재 API가 질의 embedding에 사용하는 "
        "모델 설정을 반환합니다. `embedded_chunks`가 `document_chunks`보다 작으면 의미 "
        "검색에서 일부 chunk가 제외될 수 있습니다."
    ),
    response_description="DB 적재 건수와 embedding 모델 설정",
    operation_id="get_search_status",
)
async def search_status(request: Request) -> dict[str, Any]:
    status = await fetch_status(request.app.state.pool)
    return {
        "database": status,
        "model": {
            "name": request.app.state.model_settings.name,
            "expected_dim": request.app.state.model_settings.expected_dim,
            "normalize_embeddings": request.app.state.model_settings.normalize_embeddings,
        },
    }


@app.get(
    "/search/keyword",
    tags=["search"],
    response_model=KeywordSearchResponse,
    summary="PGroonga 키워드 검색",
    description=(
        "검색어를 NFKC 및 공백 정규화한 뒤 제목, section 경로, 본문과 공백 제거 "
        "텍스트를 PGroonga로 검색합니다. `keyword_score`는 필드별 가중치와 "
        "`pgroonga_score`를 합한 정렬 점수입니다."
    ),
    response_description="가중치가 높은 순서로 정렬한 키워드 검색 결과",
    responses=SEARCH_VALIDATION_RESPONSES,
    operation_id="search_keyword",
)
async def keyword_search(
    request: Request,
    q: str = Query(
        ...,
        min_length=1,
        description="검색할 한국어 문장 또는 키워드. 공백만 입력할 수 없습니다.",
        examples=["인공지능 교육"],
    ),
    source_type: SourceType | None = Query(
        None,
        description="원본 종류 필터: `blog` 또는 `hufspress`",
        examples=["blog"],
    ),
    category: str | None = Query(
        None,
        description="문서 카테고리 완전 일치 필터",
        examples=["기술"],
    ),
    topic: str | None = Query(
        None,
        description="문서 토픽 이름 완전 일치 필터",
        examples=["AI"],
    ),
    limit: int = Query(
        DEFAULT_LIMIT,
        ge=1,
        le=100,
        description="반환할 최대 결과 수",
    ),
    excerpt_chars: int = Query(
        DEFAULT_EXCERPT_CHARS,
        ge=80,
        le=2000,
        description="각 결과에 포함할 chunk 본문 최대 글자 수",
    ),
    dedupe_documents: bool = Query(
        False,
        description="참이면 같은 문서에서 점수가 가장 높은 chunk 하나만 반환",
    ),
    candidate_multiplier: int = Query(
        DEFAULT_CANDIDATE_MULTIPLIER,
        ge=1,
        le=50,
        description=(
            "문서 중복 제거 전에 가져올 후보 배수. `dedupe_documents=true`일 때만 사용"
        ),
    ),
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


@app.get(
    "/search/dense",
    tags=["search"],
    response_model=DenseSearchResponse,
    summary="pgvector 의미 검색",
    description=(
        "검색어를 현재 Qwen 모델로 embedding한 뒤 pgvector cosine 거리로 유사한 "
        "chunk를 찾습니다. 기본적으로 API와 동일한 모델로 생성된 문서 embedding만 "
        "검색합니다. `similarity`는 `1 - cosine_distance`입니다."
    ),
    response_description="cosine 거리가 가까운 순서로 정렬한 의미 검색 결과",
    responses=SEARCH_VALIDATION_RESPONSES,
    operation_id="search_dense",
)
async def dense_search(
    request: Request,
    q: str = Query(
        ...,
        min_length=1,
        description="의미가 유사한 문서를 찾을 한국어 문장",
        examples=["학생이 인공지능을 학습에 활용하는 방법"],
    ),
    source_type: SourceType | None = Query(
        None,
        description="원본 종류 필터: `blog` 또는 `hufspress`",
        examples=["hufspress"],
    ),
    category: str | None = Query(
        None,
        description="문서 카테고리 완전 일치 필터",
        examples=["교육"],
    ),
    topic: str | None = Query(
        None,
        description="문서 토픽 이름 완전 일치 필터",
        examples=["AI"],
    ),
    limit: int = Query(
        DEFAULT_LIMIT,
        ge=1,
        le=100,
        description="반환할 최대 결과 수",
    ),
    excerpt_chars: int = Query(
        DEFAULT_EXCERPT_CHARS,
        ge=80,
        le=2000,
        description="각 결과에 포함할 chunk 본문 최대 글자 수",
    ),
    dedupe_documents: bool = Query(
        False,
        description="참이면 같은 문서에서 가장 유사한 chunk 하나만 반환",
    ),
    candidate_multiplier: int = Query(
        DEFAULT_CANDIDATE_MULTIPLIER,
        ge=1,
        le=50,
        description=(
            "문서 중복 제거 전에 가져올 후보 배수. `dedupe_documents=true`일 때만 사용"
        ),
    ),
    allow_any_model: bool = Query(
        False,
        description=(
            "참이면 `embedding_model`이 현재 질의 모델과 다른 chunk도 검색. 서로 다른 "
            "embedding 공간의 점수는 비교 의미가 없을 수 있으므로 진단 용도로만 권장"
        ),
    ),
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
        "result_count": len(rows),
        "elapsed_ms": {
            "encode": round(encode_ms, 3),
            "search": round(search_ms, 3),
            "total": round(encode_ms + search_ms, 3),
        },
        "results": [serialize_dense_result(row) for row in rows],
    }


@app.get(
    "/search/hybrid",
    tags=["search"],
    response_model=HybridSearchResponse,
    summary="RRF 하이브리드 검색",
    description=(
        "키워드 검색과 의미 검색에서 문서별 후보를 수집하고 Reciprocal Rank "
        "Fusion(RRF)으로 순위를 결합합니다. 각 방식의 기여도는 "
        "`1 / (rrf_k + rank)`이며 원시 점수의 척도가 달라도 안정적으로 합칠 수 "
        "있습니다. 결과의 `evidence`에서 방식별 대표 chunk와 순위를 확인할 수 있습니다."
    ),
    response_description="문서 단위로 융합하고 RRF 점수순으로 정렬한 결과",
    responses=HYBRID_VALIDATION_RESPONSES,
    operation_id="search_hybrid",
)
async def hybrid_search(
    request: Request,
    q: str = Query(
        ...,
        min_length=1,
        description="키워드와 의미를 함께 반영할 검색어",
        examples=["대학생의 생성형 AI 활용"],
    ),
    source_type: SourceType | None = Query(
        None,
        description="원본 종류 필터: `blog` 또는 `hufspress`",
    ),
    category: str | None = Query(
        None,
        description="문서 카테고리 완전 일치 필터",
    ),
    topic: str | None = Query(
        None,
        description="문서 토픽 이름 완전 일치 필터",
    ),
    limit: int = Query(
        DEFAULT_LIMIT,
        ge=1,
        le=100,
        description="융합 후 반환할 최대 문서 수",
    ),
    candidate_limit: int = Query(
        DEFAULT_HYBRID_CANDIDATE_LIMIT,
        ge=1,
        le=200,
        description="키워드와 의미 검색에서 각각 수집할 최대 후보 문서 수. `limit` 이상",
    ),
    rrf_k: int = Query(
        DEFAULT_RRF_K,
        ge=1,
        le=1000,
        description=(
            "RRF 순위 완화 상수. 값이 크면 상위 순위 간 기여도 차이가 완만해짐"
        ),
    ),
    excerpt_chars: int = Query(
        DEFAULT_EXCERPT_CHARS,
        ge=80,
        le=2000,
        description="각 근거 chunk에 포함할 본문 최대 글자 수",
    ),
    candidate_multiplier: int = Query(
        DEFAULT_CANDIDATE_MULTIPLIER,
        ge=1,
        le=50,
        description="방식별 문서 중복 제거 전에 확보할 chunk 후보 배수",
    ),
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
    dense_results = [serialize_dense_result(row) for row in dense_rows]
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
        "candidate_counts": {
            "keyword": len(keyword_results),
            "dense": len(dense_results),
            "union": len(
                {
                    result["document_id"]
                    for result in keyword_results + dense_results
                }
            ),
        },
        "result_count": len(hybrid_results),
        "elapsed_ms": {
            "dense_encode": round(encode_ms, 3),
            "keyword_search": round(keyword_ms, 3),
            "dense_search": round(dense_ms, 3),
            "fusion": round(fusion_ms, 3),
            "total": round(total_ms, 3),
        },
        "results": hybrid_results,
    }


@app.get(
    "/search/compare",
    tags=["search"],
    response_model=CompareSearchResponse,
    summary="키워드·의미 검색 비교",
    description=(
        "같은 검색어와 필터로 키워드 검색과 의미 검색을 각각 실행해 결과를 나란히 "
        "반환합니다. `overlap`은 두 방식에 공통으로 나타난 원본 문서를 보여주며, 검색 "
        "품질을 관찰하거나 RRF 후보 구성을 조정할 때 사용할 수 있습니다. 순위를 "
        "융합하지 않는 진단용 엔드포인트입니다."
    ),
    response_description="검색 방식별 결과·처리시간과 문서 교집합",
    responses=SEARCH_VALIDATION_RESPONSES,
    operation_id="compare_search_methods",
)
async def compare_search(
    request: Request,
    q: str = Query(
        ...,
        min_length=1,
        description="두 검색 방식에 동일하게 적용할 검색어",
        examples=["인공지능이 바꾸는 대학 교육"],
    ),
    source_type: SourceType | None = Query(
        None,
        description="원본 종류 필터: `blog` 또는 `hufspress`",
    ),
    category: str | None = Query(
        None,
        description="문서 카테고리 완전 일치 필터",
    ),
    topic: str | None = Query(
        None,
        description="문서 토픽 이름 완전 일치 필터",
    ),
    limit: int = Query(
        5,
        ge=1,
        le=50,
        description="각 검색 방식에서 반환할 최대 결과 수",
    ),
    excerpt_chars: int = Query(
        DEFAULT_EXCERPT_CHARS,
        ge=80,
        le=2000,
        description="각 결과에 포함할 chunk 본문 최대 글자 수",
    ),
    dedupe_documents: bool = Query(
        True,
        description="참이면 검색 방식별로 문서당 대표 chunk 하나만 반환",
    ),
    candidate_multiplier: int = Query(
        DEFAULT_CANDIDATE_MULTIPLIER,
        ge=1,
        le=50,
        description=(
            "문서 중복 제거 전에 가져올 후보 배수. `dedupe_documents=true`일 때만 사용"
        ),
    ),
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
    dense_results = [serialize_dense_result(row) for row in dense_rows]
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
            "result_count": len(dense_results),
            "results": dense_results,
        },
    }
