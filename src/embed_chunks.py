import argparse
import asyncio
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import asyncpg

DEFAULT_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_EXPECTED_DIM = 1024
DEFAULT_BATCH_SIZE = 8


@dataclass(frozen=True, slots=True)
class DatabaseSettings:
    host: str
    port: int
    database: str
    user: str
    password: str


@dataclass(frozen=True, slots=True)
class Chunk:
    id: int
    document_id: int
    source_type: str
    source_id: int
    chunk_index: int
    content: str
    content_hash: str

    @property
    def label(self) -> str:
        return f"{self.source_type}:{self.source_id}#{self.chunk_index}"


@dataclass(frozen=True, slots=True)
class ChunkStatus:
    total_chunks: int
    embedded_chunks: int
    missing_chunks: int


@dataclass(frozen=True, slots=True)
class EmbeddingRunResult:
    selected_chunks: int
    updated_chunks: int
    skipped_stale_chunks: int
    elapsed_seconds: float


def require_sentence_transformer() -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "sentence-transformers가 설치되어 있지 않습니다. "
            "먼저 `uv pip install -r requirements.txt` 또는 "
            "`pip install -r requirements.txt`를 실행하세요."
        ) from error
    return SentenceTransformer


def load_embedding_model(
    *,
    model_name: str,
    device: str | None,
    cache_folder: Path | None,
    trust_remote_code: bool,
) -> Any:
    SentenceTransformer = require_sentence_transformer()
    kwargs: dict[str, Any] = {}
    if device:
        kwargs["device"] = device
    if cache_folder:
        kwargs["cache_folder"] = str(cache_folder)
    if trust_remote_code:
        kwargs["trust_remote_code"] = True

    return SentenceTransformer(model_name, **kwargs)


def normalize_embedding(raw_embedding: Any, *, expected_dim: int) -> list[float]:
    if hasattr(raw_embedding, "tolist"):
        raw_embedding = raw_embedding.tolist()

    if not isinstance(raw_embedding, list):
        raise TypeError(f"임베딩 결과가 list가 아닙니다: {type(raw_embedding)}")

    vector = [float(value) for value in raw_embedding]
    if len(vector) != expected_dim:
        raise ValueError(
            f"임베딩 차원이 DB 스키마와 다릅니다. "
            f"expected={expected_dim}, actual={len(vector)}"
        )

    invalid_values = [
        value for value in vector if math.isnan(value) or math.isinf(value)
    ]
    if invalid_values:
        raise ValueError("임베딩에 NaN 또는 Infinity 값이 포함되어 있습니다.")

    return vector


def to_pgvector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{value:.9g}" for value in vector) + "]"


def build_chunk_query(
    *,
    mode: str,
    model_name: str,
    source_type: str | None,
    document_id: int | None,
    limit: int | None,
) -> tuple[str, list[Any]]:
    conditions: list[str] = []
    values: list[Any] = []

    if mode == "missing":
        conditions.append("c.embedding IS NULL")
    elif mode == "model":
        values.append(model_name)
        conditions.append(
            f"(c.embedding IS NULL OR c.embedding_model IS DISTINCT FROM ${len(values)})"
        )
    elif mode == "all":
        pass
    else:
        raise ValueError(f"지원하지 않는 mode입니다: {mode}")

    if source_type:
        values.append(source_type)
        conditions.append(f"d.source_type = ${len(values)}")

    if document_id is not None:
        values.append(document_id)
        conditions.append(f"c.document_id = ${len(values)}")

    where_sql = "WHERE " + " AND ".join(conditions) if conditions else ""

    limit_sql = ""
    if limit is not None:
        values.append(limit)
        limit_sql = f"LIMIT ${len(values)}"

    query = f"""
        SELECT
            c.id,
            c.document_id,
            d.source_type,
            d.source_id,
            c.chunk_index,
            c.content,
            c.content_hash
        FROM document_chunks AS c
        JOIN documents AS d ON d.id = c.document_id
        {where_sql}
        ORDER BY c.id
        {limit_sql}
    """
    return query, values


async def fetch_status(connection: asyncpg.Connection) -> ChunkStatus:
    row = await connection.fetchrow(
        """
        SELECT
            COUNT(*)::int AS total_chunks,
            COUNT(*) FILTER (WHERE embedding IS NOT NULL)::int AS embedded_chunks,
            COUNT(*) FILTER (WHERE embedding IS NULL)::int AS missing_chunks
        FROM document_chunks
        """
    )
    if row is None:
        raise RuntimeError("document_chunks 상태를 읽지 못했습니다.")
    return ChunkStatus(
        total_chunks=int(row["total_chunks"]),
        embedded_chunks=int(row["embedded_chunks"]),
        missing_chunks=int(row["missing_chunks"]),
    )


async def fetch_target_chunks(
    connection: asyncpg.Connection,
    *,
    mode: str,
    model_name: str,
    source_type: str | None,
    document_id: int | None,
    limit: int | None,
) -> tuple[Chunk, ...]:
    query, values = build_chunk_query(
        mode=mode,
        model_name=model_name,
        source_type=source_type,
        document_id=document_id,
        limit=limit,
    )
    rows = await connection.fetch(query, *values)
    return tuple(
        Chunk(
            id=int(row["id"]),
            document_id=int(row["document_id"]),
            source_type=str(row["source_type"]),
            source_id=int(row["source_id"]),
            chunk_index=int(row["chunk_index"]),
            content=str(row["content"]),
            content_hash=str(row["content_hash"]),
        )
        for row in rows
    )


async def update_embeddings(
    connection: asyncpg.Connection,
    *,
    chunks: tuple[Chunk, ...],
    embedding_literals: tuple[str, ...],
    model_name: str,
) -> int:
    if len(chunks) != len(embedding_literals):
        raise ValueError("chunk 수와 embedding 수가 다릅니다.")

    rows = await connection.fetch(
        """
        WITH updates(id, embedding, content_hash) AS (
            SELECT *
            FROM unnest($1::bigint[], $2::text[], $3::text[])
        )
        UPDATE document_chunks AS c
        SET
            embedding = updates.embedding::vector,
            embedding_model = $4
        FROM updates
        WHERE c.id = updates.id
          AND c.content_hash = updates.content_hash
        RETURNING c.id
        """,
        [chunk.id for chunk in chunks],
        list(embedding_literals),
        [chunk.content_hash for chunk in chunks],
        model_name,
    )
    return len(rows)


def encode_texts(
    model: Any,
    texts: list[str],
    *,
    batch_size: int,
    normalize_embeddings: bool,
    expected_dim: int,
) -> tuple[str, ...]:
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
        show_progress_bar=False,
    )
    return tuple(
        to_pgvector_literal(
            normalize_embedding(embedding, expected_dim=expected_dim)
        )
        for embedding in embeddings
    )


def iter_batches(items: tuple[Chunk, ...], batch_size: int) -> tuple[tuple[Chunk, ...], ...]:
    return tuple(
        items[index : index + batch_size]
        for index in range(0, len(items), batch_size)
    )


async def run_embedding_sync(
    settings: DatabaseSettings,
    *,
    model_name: str,
    mode: str,
    source_type: str | None,
    document_id: int | None,
    limit: int | None,
    batch_size: int,
    expected_dim: int,
    device: str | None,
    cache_folder: Path | None,
    trust_remote_code: bool,
    normalize_embeddings: bool,
    dry_run: bool,
) -> tuple[ChunkStatus, tuple[Chunk, ...], EmbeddingRunResult | None]:
    connection = await asyncpg.connect(
        host=settings.host,
        port=settings.port,
        database=settings.database,
        user=settings.user,
        password=settings.password,
        command_timeout=120,
    )
    try:
        status = await fetch_status(connection)
        chunks = await fetch_target_chunks(
            connection,
            mode=mode,
            model_name=model_name,
            source_type=source_type,
            document_id=document_id,
            limit=limit,
        )

        if dry_run:
            return status, chunks, None

        if not chunks:
            return status, chunks, EmbeddingRunResult(
                selected_chunks=0,
                updated_chunks=0,
                skipped_stale_chunks=0,
                elapsed_seconds=0.0,
            )

        started_at = time.perf_counter()
        model = load_embedding_model(
            model_name=model_name,
            device=device,
            cache_folder=cache_folder,
            trust_remote_code=trust_remote_code,
        )

        updated_chunks = 0
        for batch in iter_batches(chunks, batch_size):
            texts = [chunk.content for chunk in batch]
            embedding_literals = encode_texts(
                model,
                texts,
                batch_size=batch_size,
                normalize_embeddings=normalize_embeddings,
                expected_dim=expected_dim,
            )
            updated_chunks += await update_embeddings(
                connection,
                chunks=batch,
                embedding_literals=embedding_literals,
                model_name=model_name,
            )

        elapsed_seconds = time.perf_counter() - started_at
        return status, chunks, EmbeddingRunResult(
            selected_chunks=len(chunks),
            updated_chunks=updated_chunks,
            skipped_stale_chunks=len(chunks) - updated_chunks,
            elapsed_seconds=elapsed_seconds,
        )
    finally:
        await connection.close()


def print_summary(
    *,
    status: ChunkStatus,
    chunks: tuple[Chunk, ...],
    result: EmbeddingRunResult | None,
    model_name: str,
    mode: str,
    dry_run: bool,
) -> None:
    print("[현재 상태]")
    print(f"전체 chunk: {status.total_chunks}건")
    print(f"임베딩 있음: {status.embedded_chunks}건")
    print(f"임베딩 없음: {status.missing_chunks}건")
    print()
    print("[실행 대상]")
    print(f"모델: {model_name}")
    print(f"mode: {mode}")
    print(f"선택된 chunk: {len(chunks)}건")

    if chunks:
        preview = ", ".join(chunk.label for chunk in chunks[:5])
        suffix = " ..." if len(chunks) > 5 else ""
        print(f"미리보기: {preview}{suffix}")

    if dry_run:
        print()
        print("dry-run이므로 모델을 로드하지 않고 PostgreSQL도 변경하지 않았습니다.")
        return

    if result is None:
        raise RuntimeError("실행 결과가 없습니다.")

    print()
    print("[적재 결과]")
    print(f"갱신 성공: {result.updated_chunks}건")
    print(f"건너뜀: {result.skipped_stale_chunks}건")
    print(f"소요 시간: {result.elapsed_seconds:.2f}초")


def parse_arguments() -> tuple[argparse.Namespace, DatabaseSettings]:
    parser = argparse.ArgumentParser(
        description="document_chunks.content를 임베딩하여 embedding 컬럼에 저장합니다."
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--model-name",
        default=os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL_NAME),
    )
    parser.add_argument(
        "--mode",
        choices=("missing", "model", "all"),
        default=os.getenv("EMBEDDING_MODE", "missing"),
        help=(
            "missing=embedding이 비어 있는 chunk만, "
            "model=모델명이 다르거나 비어 있는 chunk, "
            "all=선택된 모든 chunk를 다시 계산"
        ),
    )
    parser.add_argument(
        "--source-type",
        choices=("blog", "hufspress"),
        default=None,
    )
    parser.add_argument("--document-id", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("EMBEDDING_BATCH_SIZE", str(DEFAULT_BATCH_SIZE))),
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
        help="기본값은 cosine 검색용 정규화 임베딩입니다.",
    )
    parser.add_argument(
        "--pg-host",
        default=os.getenv("PGHOST", "127.0.0.1"),
    )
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

    if arguments.batch_size <= 0:
        parser.error("--batch-size는 1 이상이어야 합니다.")
    if arguments.expected_dim <= 0:
        parser.error("--expected-dim은 1 이상이어야 합니다.")
    if arguments.limit is not None and arguments.limit <= 0:
        parser.error("--limit은 1 이상이어야 합니다.")
    if arguments.document_id is not None and arguments.document_id <= 0:
        parser.error("--document-id는 1 이상이어야 합니다.")

    settings = DatabaseSettings(
        host=arguments.pg_host,
        port=arguments.pg_port,
        database=arguments.pg_database,
        user=arguments.pg_user,
        password=arguments.pg_password,
    )
    return arguments, settings


def main() -> None:
    arguments, settings = parse_arguments()
    status, chunks, result = asyncio.run(
        run_embedding_sync(
            settings,
            model_name=arguments.model_name,
            mode=arguments.mode,
            source_type=arguments.source_type,
            document_id=arguments.document_id,
            limit=arguments.limit,
            batch_size=arguments.batch_size,
            expected_dim=arguments.expected_dim,
            device=arguments.device,
            cache_folder=arguments.cache_folder,
            trust_remote_code=arguments.trust_remote_code,
            normalize_embeddings=not arguments.no_normalize,
            dry_run=arguments.dry_run,
        )
    )
    print_summary(
        status=status,
        chunks=chunks,
        result=result,
        model_name=arguments.model_name,
        mode=arguments.mode,
        dry_run=arguments.dry_run,
    )


if __name__ == "__main__":
    main()
