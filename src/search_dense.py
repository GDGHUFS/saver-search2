import argparse
import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import asyncpg

from embed_chunks import (
    DEFAULT_EXPECTED_DIM,
    DEFAULT_MODEL_NAME,
    load_embedding_model,
    normalize_embedding,
    to_pgvector_literal,
)


@dataclass(frozen=True, slots=True)
class DatabaseSettings:
    host: str
    port: int
    database: str
    user: str
    password: str


@dataclass(frozen=True, slots=True)
class SearchOptions:
    query: str
    source_type: str | None
    category: str | None
    topic: str | None
    limit: int
    excerpt_chars: int
    model_name: str
    expected_dim: int
    device: str | None
    cache_folder: Path | None
    trust_remote_code: bool
    normalize_embeddings: bool
    allow_any_model: bool
    dedupe_documents: bool
    candidate_multiplier: int


def normalize_excerpt(value: str) -> str:
    return " ".join(value.split())


def encode_query(options: SearchOptions) -> tuple[str, float]:
    started_at = perf_counter()
    model = load_embedding_model(
        model_name=options.model_name,
        device=options.device,
        cache_folder=options.cache_folder,
        trust_remote_code=options.trust_remote_code,
    )
    embedding = model.encode(
        [options.query],
        batch_size=1,
        convert_to_numpy=True,
        normalize_embeddings=options.normalize_embeddings,
        show_progress_bar=False,
    )[0]
    vector = normalize_embedding(embedding, expected_dim=options.expected_dim)
    elapsed_ms = (perf_counter() - started_at) * 1000
    return to_pgvector_literal(vector), elapsed_ms


def build_search_sql(options: SearchOptions) -> tuple[str, list[Any]]:
    values: list[Any] = []

    values.append(None)
    query_vector_placeholder = f"${len(values)}"

    conditions = ["c.embedding IS NOT NULL"]

    if not options.allow_any_model:
        values.append(options.model_name)
        conditions.append(f"c.embedding_model = ${len(values)}")

    if options.source_type:
        values.append(options.source_type)
        conditions.append(f"d.source_type = ${len(values)}")

    if options.category:
        values.append(options.category)
        conditions.append(f"d.category = ${len(values)}")

    if options.topic:
        values.append(options.topic)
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

    values.append(options.excerpt_chars)
    excerpt_chars_placeholder = f"${len(values)}"

    where_sql = " AND ".join(conditions)
    distance_sql = f"c.embedding <=> {query_vector_placeholder}::vector"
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

    if options.dedupe_documents:
        candidate_limit = min(options.limit * options.candidate_multiplier, 1000)
        values.append(candidate_limit)
        candidate_limit_placeholder = f"${len(values)}"
        values.append(options.limit)
        limit_placeholder = f"${len(values)}"

        sql = f"""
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
        """
        return sql, values

    values.append(options.limit)
    limit_placeholder = f"${len(values)}"
    sql = f"""
        {base_sql}
        ORDER BY cosine_distance
        LIMIT {limit_placeholder}
    """
    values[0] = None
    return sql, values


def serialize_result(row: asyncpg.Record) -> dict[str, Any]:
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
        "embedding_model": row["embedding_model"],
        "cosine_distance": round(float(row["cosine_distance"]), 6),
        "similarity": round(float(row["similarity"]), 6),
    }


async def search_dense(
    settings: DatabaseSettings,
    options: SearchOptions,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    query_vector, encode_elapsed_ms = encode_query(options)
    sql, values = build_search_sql(options)
    values[0] = query_vector

    connection = await asyncpg.connect(
        host=settings.host,
        port=settings.port,
        database=settings.database,
        user=settings.user,
        password=settings.password,
        command_timeout=30,
    )
    try:
        async with connection.transaction(readonly=True):
            search_started_at = perf_counter()
            rows = await connection.fetch(sql, *values)
            search_elapsed_ms = (perf_counter() - search_started_at) * 1000
        return [serialize_result(row) for row in rows], {
            "encode_ms": encode_elapsed_ms,
            "search_ms": search_elapsed_ms,
            "total_ms": encode_elapsed_ms + search_elapsed_ms,
        }
    finally:
        await connection.close()


def positive_int_range(*, name: str, minimum: int, maximum: int) -> Any:
    def parser(value: str) -> int:
        try:
            parsed = int(value)
        except ValueError as error:
            raise argparse.ArgumentTypeError(f"{name}은 정수여야 합니다.") from error
        if not minimum <= parsed <= maximum:
            raise argparse.ArgumentTypeError(
                f"{name}은 {minimum}부터 {maximum} 사이여야 합니다."
            )
        return parsed

    return parser


def parse_arguments() -> tuple[SearchOptions, DatabaseSettings]:
    parser = argparse.ArgumentParser(
        description="pgvector 기반 Saver dense search 기준선"
    )
    parser.add_argument("query", help="검색어")
    parser.add_argument(
        "--source-type",
        choices=("blog", "hufspress"),
        default=None,
    )
    parser.add_argument("--category", default=None)
    parser.add_argument("--topic", default=None)
    parser.add_argument(
        "--limit",
        type=positive_int_range(name="limit", minimum=1, maximum=100),
        default=10,
    )
    parser.add_argument(
        "--excerpt-chars",
        type=positive_int_range(name="excerpt-chars", minimum=80, maximum=2000),
        default=500,
    )
    parser.add_argument(
        "--model-name",
        default=os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL_NAME),
    )
    parser.add_argument(
        "--expected-dim",
        type=int,
        default=int(os.getenv("EMBEDDING_DIM", str(DEFAULT_EXPECTED_DIM))),
    )
    parser.add_argument(
        "--device",
        default=os.getenv("EMBEDDING_DEVICE"),
        help="예: cpu, mps, cuda. 미지정 시 sentence-transformers가 자동 선택합니다.",
    )
    parser.add_argument(
        "--cache-folder",
        type=Path,
        default=Path(os.getenv("SENTENCE_TRANSFORMERS_HOME"))
        if os.getenv("SENTENCE_TRANSFORMERS_HOME")
        else None,
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="기본값은 DB 적재와 동일하게 cosine 검색용 정규화 임베딩입니다.",
    )
    parser.add_argument(
        "--allow-any-model",
        action="store_true",
        help="embedding_model이 달라도 검색합니다. 기본값은 현재 모델명과 같은 chunk만 검색합니다.",
    )
    parser.add_argument(
        "--dedupe-documents",
        action="store_true",
        help="문서당 가장 가까운 chunk 하나만 반환합니다.",
    )
    parser.add_argument(
        "--candidate-multiplier",
        type=positive_int_range(name="candidate-multiplier", minimum=1, maximum=50),
        default=5,
        help="--dedupe-documents 사용 시 limit의 몇 배 chunk를 후보로 볼지 정합니다.",
    )
    parser.add_argument("--pg-host", default=os.getenv("PGHOST", "127.0.0.1"))
    parser.add_argument(
        "--pg-port",
        type=int,
        default=int(os.getenv("PGPORT", os.getenv("POSTGRES_PORT", "15432"))),
    )
    parser.add_argument(
        "--pg-database",
        default=os.getenv("PGDATABASE", os.getenv("POSTGRES_DB", "saver_search")),
    )
    parser.add_argument(
        "--pg-user",
        default=os.getenv("PGUSER", os.getenv("POSTGRES_USER", "saver")),
    )
    parser.add_argument(
        "--pg-password",
        default=os.getenv(
            "PGPASSWORD",
            os.getenv("POSTGRES_PASSWORD", "saver_local_password"),
        ),
    )
    arguments = parser.parse_args()

    query = arguments.query.strip()
    if not query:
        parser.error("검색어는 비어 있을 수 없습니다.")
    if arguments.expected_dim <= 0:
        parser.error("--expected-dim은 1 이상이어야 합니다.")

    options = SearchOptions(
        query=query,
        source_type=arguments.source_type,
        category=arguments.category,
        topic=arguments.topic,
        limit=arguments.limit,
        excerpt_chars=arguments.excerpt_chars,
        model_name=arguments.model_name,
        expected_dim=arguments.expected_dim,
        device=arguments.device,
        cache_folder=arguments.cache_folder,
        trust_remote_code=arguments.trust_remote_code,
        normalize_embeddings=not arguments.no_normalize,
        allow_any_model=arguments.allow_any_model,
        dedupe_documents=arguments.dedupe_documents,
        candidate_multiplier=arguments.candidate_multiplier,
    )
    settings = DatabaseSettings(
        host=arguments.pg_host,
        port=arguments.pg_port,
        database=arguments.pg_database,
        user=arguments.pg_user,
        password=arguments.pg_password,
    )
    return options, settings


def main() -> None:
    options, settings = parse_arguments()
    results, elapsed = asyncio.run(search_dense(settings, options))
    output = {
        "query": options.query,
        "filters": {
            "source_type": options.source_type,
            "category": options.category,
            "topic": options.topic,
        },
        "model": {
            "name": options.model_name,
            "expected_dim": options.expected_dim,
            "allow_any_model": options.allow_any_model,
            "dedupe_documents": options.dedupe_documents,
        },
        "limit": options.limit,
        "result_count": len(results),
        "elapsed_ms": {
            "encode": round(elapsed["encode_ms"], 3),
            "search": round(elapsed["search_ms"], 3),
            "total": round(elapsed["total_ms"], 3),
        },
        "results": results,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
