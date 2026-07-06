import argparse
import asyncio
import hashlib
import json
import os
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import asyncpg

EXPECTED_COLUMNS = {
    "blog": {"id", "title", "content"},
    "topic": {"name", "blog_id"},
    "hufspress": {"id", "title", "category", "author", "content", "date"},
}
MANAGED_SOURCE_TYPES = ("blog", "hufspress")


@dataclass(frozen=True, slots=True)
class SourceDocument:
    source_type: str
    source_id: int
    title: str
    content: str
    category: str | None
    author: str | None
    published_at: date | None
    topics: tuple[str, ...]
    source_hash: str

    @property
    def key(self) -> tuple[str, int]:
        return self.source_type, self.source_id


@dataclass(frozen=True, slots=True)
class ChangePlan:
    inserted: tuple[SourceDocument, ...]
    updated: tuple[SourceDocument, ...]
    deleted: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class DatabaseSettings:
    host: str
    port: int
    database: str
    user: str
    password: str


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def required_text(value: Any, *, field: str, source: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{source}: {field} 값이 비어 있습니다.")
    return value.strip()


def optional_text(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def parse_korean_date(value: Any, *, source: str) -> date | None:
    normalized = optional_text(value)
    if normalized is None:
        return None
    try:
        return datetime.strptime(normalized, "%Y년%m월%d일").date()
    except ValueError as error:
        raise ValueError(f"{source}: 날짜 형식이 올바르지 않습니다: {normalized}") from error


def calculate_source_hash(
    *,
    source_type: str,
    source_id: int,
    title: str,
    content: str,
    category: str | None,
    author: str | None,
    published_at: date | None,
    topics: tuple[str, ...],
) -> str:
    canonical = json.dumps(
        {
            "source_type": source_type,
            "source_id": source_id,
            "title": title,
            "content": content,
            "category": category,
            "author": author,
            "published_at": published_at.isoformat() if published_at else None,
            "topics": topics,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_sqlite(connection: sqlite3.Connection) -> None:
    integrity = connection.execute("PRAGMA integrity_check").fetchone()
    if integrity is None or integrity[0] != "ok":
        raise ValueError(f"SQLite 무결성 검사에 실패했습니다: {integrity}")

    foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
    if foreign_key_errors:
        raise ValueError(f"SQLite 외래키 오류가 있습니다: {foreign_key_errors}")

    for table, required_columns in EXPECTED_COLUMNS.items():
        rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
        actual_columns = {row[1] for row in rows}
        missing_columns = required_columns - actual_columns
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{table} 테이블에 필요한 컬럼이 없습니다: {missing}")


def make_document(
    *,
    source_type: str,
    source_id: int,
    title: str,
    content: str,
    category: str | None = None,
    author: str | None = None,
    published_at: date | None = None,
    topics: tuple[str, ...] = (),
) -> SourceDocument:
    source_hash = calculate_source_hash(
        source_type=source_type,
        source_id=source_id,
        title=title,
        content=content,
        category=category,
        author=author,
        published_at=published_at,
        topics=topics,
    )
    return SourceDocument(
        source_type=source_type,
        source_id=source_id,
        title=title,
        content=content,
        category=category,
        author=author,
        published_at=published_at,
        topics=topics,
        source_hash=source_hash,
    )


def load_source_documents(sqlite_path: Path) -> tuple[SourceDocument, ...]:
    if not sqlite_path.is_file():
        raise FileNotFoundError(f"SQLite 파일을 찾을 수 없습니다: {sqlite_path}")

    sqlite_uri = f"{sqlite_path.resolve().as_uri()}?mode=ro"
    with sqlite3.connect(sqlite_uri, uri=True) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        validate_sqlite(connection)

        blog_rows = connection.execute("SELECT id, title, content FROM blog ORDER BY id").fetchall()
        topic_rows = connection.execute(
            "SELECT blog_id, name FROM topic ORDER BY blog_id, name"
        ).fetchall()
        hufspress_rows = connection.execute(
            """
            SELECT id, title, category, author, content, date
            FROM hufspress
            ORDER BY id
            """
        ).fetchall()

    blog_ids = {int(row["id"]) for row in blog_rows}
    topics_by_blog: defaultdict[int, list[str]] = defaultdict(list)
    for row in topic_rows:
        blog_id = int(row["blog_id"])
        if blog_id not in blog_ids:
            raise ValueError(f"topic.blog_id={blog_id}: 연결된 blog가 없습니다.")
        topics_by_blog[blog_id].append(
            required_text(
                row["name"],
                field="name",
                source=f"topic(blog_id={blog_id})",
            )
        )

    documents: list[SourceDocument] = []
    for row in blog_rows:
        source_id = int(row["id"])
        source = f"blog(id={source_id})"
        topics = tuple(sorted(set(topics_by_blog[source_id])))
        documents.append(
            make_document(
                source_type="blog",
                source_id=source_id,
                title=required_text(row["title"], field="title", source=source),
                content=required_text(row["content"], field="content", source=source),
                topics=topics,
            )
        )

    for row in hufspress_rows:
        source_id = int(row["id"])
        source = f"hufspress(id={source_id})"
        documents.append(
            make_document(
                source_type="hufspress",
                source_id=source_id,
                title=required_text(row["title"], field="title", source=source),
                content=required_text(row["content"], field="content", source=source),
                category=optional_text(row["category"]),
                author=optional_text(row["author"]),
                published_at=parse_korean_date(row["date"], source=source),
            )
        )

    keys = [document.key for document in documents]
    if len(keys) != len(set(keys)):
        raise ValueError("원본 데이터에 중복된 (source_type, source_id)가 있습니다.")

    if not documents:
        raise ValueError("적재할 문서가 없습니다.")

    return tuple(documents)


async def fetch_existing_hashes(
    connection: asyncpg.Connection,
) -> dict[tuple[str, int], str]:
    rows = await connection.fetch(
        """
        SELECT source_type, source_id, source_hash
        FROM documents
        WHERE source_type = ANY($1::text[])
        """,
        list(MANAGED_SOURCE_TYPES),
    )
    return {
        (str(row["source_type"]), int(row["source_id"])): str(row["source_hash"]) for row in rows
    }


def build_change_plan(
    documents: tuple[SourceDocument, ...],
    existing_hashes: dict[tuple[str, int], str],
) -> ChangePlan:
    incoming = {document.key: document for document in documents}
    inserted = tuple(document for key, document in incoming.items() if key not in existing_hashes)
    updated = tuple(
        document
        for key, document in incoming.items()
        if key in existing_hashes and existing_hashes[key] != document.source_hash
    )
    deleted = tuple(sorted(set(existing_hashes) - set(incoming)))
    return ChangePlan(inserted=inserted, updated=updated, deleted=deleted)


async def upsert_document(
    connection: asyncpg.Connection,
    document: SourceDocument,
    *,
    remove_stale_chunks: bool,
) -> None:
    document_id = await connection.fetchval(
        """
        INSERT INTO documents (
            source_type,
            source_id,
            title,
            content,
            category,
            author,
            published_at,
            source_hash
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
        ON CONFLICT (source_type, source_id)
        DO UPDATE SET
            title = EXCLUDED.title,
            content = EXCLUDED.content,
            category = EXCLUDED.category,
            author = EXCLUDED.author,
            published_at = EXCLUDED.published_at,
            source_hash = EXCLUDED.source_hash
        RETURNING id
        """,
        document.source_type,
        document.source_id,
        document.title,
        document.content,
        document.category,
        document.author,
        document.published_at,
        document.source_hash,
    )
    if document_id is None:
        raise RuntimeError(f"문서 ID를 가져오지 못했습니다: {document.key}")

    if remove_stale_chunks:
        await connection.execute(
            "DELETE FROM document_chunks WHERE document_id = $1",
            document_id,
        )

    await connection.execute(
        "DELETE FROM document_topics WHERE document_id = $1",
        document_id,
    )
    if document.topics:
        await connection.executemany(
            """
            INSERT INTO document_topics (document_id, name)
            VALUES ($1, $2)
            """,
            [(document_id, topic) for topic in document.topics],
        )


async def synchronize_documents(
    documents: tuple[SourceDocument, ...],
    settings: DatabaseSettings,
    *,
    dry_run: bool,
) -> ChangePlan:
    connection = await asyncpg.connect(
        host=settings.host,
        port=settings.port,
        database=settings.database,
        user=settings.user,
        password=settings.password,
        command_timeout=60,
    )
    try:
        if dry_run:
            existing_hashes = await fetch_existing_hashes(connection)
            return build_change_plan(documents, existing_hashes)

        async with connection.transaction():
            await connection.fetchval(
                "SELECT pg_advisory_xact_lock(hashtext($1))",
                "saver_search_sqlite_import",
            )
            existing_hashes = await fetch_existing_hashes(connection)
            plan = build_change_plan(documents, existing_hashes)

            for document in plan.inserted:
                await upsert_document(
                    connection,
                    document,
                    remove_stale_chunks=False,
                )
            for document in plan.updated:
                await upsert_document(
                    connection,
                    document,
                    remove_stale_chunks=True,
                )
            for source_type, source_id in plan.deleted:
                await connection.execute(
                    """
                    DELETE FROM documents
                    WHERE source_type = $1 AND source_id = $2
                    """,
                    source_type,
                    source_id,
                )

            return plan
    finally:
        await connection.close()


def print_summary(
    documents: tuple[SourceDocument, ...],
    plan: ChangePlan,
    *,
    sqlite_hash: str,
    dry_run: bool,
) -> None:
    blog_count = sum(document.source_type == "blog" for document in documents)
    hufspress_count = sum(document.source_type == "hufspress" for document in documents)
    topic_count = sum(len(document.topics) for document in documents)

    print("[원본]")
    print(f"블로그: {blog_count}건")
    print(f"학보: {hufspress_count}건")
    print(f"토픽: {topic_count}건")
    print(f"SQLite SHA-256: {sqlite_hash}")
    print()
    print("[변경 계획]" if dry_run else "[적재 결과]")
    print(f"추가: {len(plan.inserted)}건")
    print(f"수정: {len(plan.updated)}건")
    print(f"삭제: {len(plan.deleted)}건")
    if dry_run:
        print("dry-run이므로 PostgreSQL을 변경하지 않았습니다.")


def parse_arguments() -> tuple[argparse.Namespace, DatabaseSettings]:
    parser = argparse.ArgumentParser(
        description="Saver SQLite 원본을 PostgreSQL 검색 테이블에 동기화합니다."
    )
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=Path(os.getenv("SQLITE_PATH", "data/raw/검색엔진데이터.db")),
    )
    parser.add_argument("--dry-run", action="store_true")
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
    sqlite_path = arguments.sqlite_path
    hash_before = file_sha256(sqlite_path)
    documents = load_source_documents(sqlite_path)
    hash_after_read = file_sha256(sqlite_path)
    if hash_before != hash_after_read:
        raise RuntimeError("SQLite 파일이 읽는 동안 변경되어 적재를 중단합니다.")

    plan = asyncio.run(
        synchronize_documents(
            documents,
            settings,
            dry_run=arguments.dry_run,
        )
    )
    hash_after_sync = file_sha256(sqlite_path)
    if hash_before != hash_after_sync:
        raise RuntimeError("SQLite 파일의 SHA-256이 실행 중 변경되었습니다.")

    print_summary(
        documents,
        plan,
        sqlite_hash=hash_before,
        dry_run=arguments.dry_run,
    )
    print("원본 SQLite 무변경: 확인")


if __name__ == "__main__":
    main()
