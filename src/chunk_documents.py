import argparse
import asyncio
import hashlib
import os
import re
import unicodedata
from dataclasses import dataclass

import asyncpg

DEFAULT_TARGET_CHARS = 1000
DEFAULT_OVERLAP_CHARS = 150

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")


@dataclass(frozen=True, slots=True)
class DatabaseSettings:
    host: str
    port: int
    database: str
    user: str
    password: str


@dataclass(frozen=True, slots=True)
class Document:
    id: int
    source_type: str
    source_id: int
    title: str
    content: str

    @property
    def label(self) -> str:
        return f"{self.source_type}:{self.source_id}"


@dataclass(frozen=True, slots=True)
class MarkdownSection:
    heading: str | None
    section_path: str
    body: str


@dataclass(frozen=True, slots=True)
class DesiredChunk:
    chunk_index: int
    content: str
    heading: str | None
    section_path: str
    body: str
    search_text_compact: str
    content_hash: str


@dataclass(frozen=True, slots=True)
class DocumentChunkPlan:
    document: Document
    existing_hashes: tuple[tuple[int, str], ...]
    desired_chunks: tuple[DesiredChunk, ...]

    @property
    def changed(self) -> bool:
        desired_hashes = tuple(
            (chunk.chunk_index, chunk.content_hash) for chunk in self.desired_chunks
        )
        return self.existing_hashes != desired_hashes

    @property
    def existing_count(self) -> int:
        return len(self.existing_hashes)

    @property
    def desired_count(self) -> int:
        return len(self.desired_chunks)


@dataclass(frozen=True, slots=True)
class ChunkSyncPlan:
    document_plans: tuple[DocumentChunkPlan, ...]

    @property
    def changed_documents(self) -> tuple[DocumentChunkPlan, ...]:
        return tuple(plan for plan in self.document_plans if plan.changed)

    @property
    def unchanged_document_count(self) -> int:
        return len(self.document_plans) - len(self.changed_documents)

    @property
    def existing_chunk_count(self) -> int:
        return sum(plan.existing_count for plan in self.document_plans)

    @property
    def desired_chunk_count(self) -> int:
        return sum(plan.desired_count for plan in self.document_plans)

    @property
    def section_count(self) -> int:
        return sum(
            len({chunk.section_path for chunk in plan.desired_chunks})
            for plan in self.document_plans
        )


def normalize_content(value: str) -> str:
    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]

    compact_lines: list[str] = []
    previous_was_blank = False
    for line in lines:
        if line.strip():
            compact_lines.append(line)
            previous_was_blank = False
        elif not previous_was_blank:
            compact_lines.append("")
            previous_was_blank = True

    while compact_lines and not compact_lines[0].strip():
        compact_lines.pop(0)
    while compact_lines and not compact_lines[-1].strip():
        compact_lines.pop()

    return "\n".join(compact_lines).strip()


def compact_search_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    return "".join(normalized.split())


def strip_yaml_front_matter(content: str) -> str:
    text = content.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return text

    for index, line in enumerate(lines[1:80], start=1):
        if line.strip() == "---":
            return "\n".join(lines[index + 1 :])
    return text


def clean_heading_text(value: str) -> str:
    text = value.strip()
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"[*_~]+", "", text)
    return " ".join(text.split())


def comparable_heading(value: str) -> str:
    return re.sub(r"\s+", "", clean_heading_text(value)).lower()


def make_section_path(document_title: str, headings: list[str]) -> str:
    document_title = clean_heading_text(document_title) or document_title.strip()
    path: list[str] = [document_title]
    for heading in headings:
        normalized_heading = clean_heading_text(heading)
        if not normalized_heading:
            continue
        if comparable_heading(path[-1]) == comparable_heading(normalized_heading):
            continue
        path.append(normalized_heading)
    return " > ".join(path)


def starts_fence(line: str) -> str | None:
    stripped = line.lstrip()
    if stripped.startswith("```"):
        return "```"
    if stripped.startswith("~~~"):
        return "~~~"
    return None


def parse_markdown_sections(document: Document) -> tuple[MarkdownSection, ...]:
    text = strip_yaml_front_matter(document.content)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    sections: list[MarkdownSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_heading: str | None = None
    current_path = clean_heading_text(document.title) or document.title.strip()
    current_lines: list[str] = []
    fence: str | None = None

    def flush_current() -> None:
        body = normalize_content("\n".join(current_lines))
        if not body and current_heading is None:
            return
        if not body:
            body = current_heading or document.title
        sections.append(
            MarkdownSection(
                heading=current_heading,
                section_path=current_path,
                body=body,
            )
        )

    for line in lines:
        fence_marker = starts_fence(line)
        if fence_marker is not None:
            if fence is None:
                fence = fence_marker
            elif fence == fence_marker:
                fence = None
            current_lines.append(line)
            continue

        heading_match = HEADING_RE.match(line) if fence is None else None
        if heading_match is None:
            current_lines.append(line)
            continue

        flush_current()
        level = len(heading_match.group(1))
        heading = clean_heading_text(heading_match.group(2))
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, heading))

        current_heading = heading
        current_path = make_section_path(
            document.title,
            [stack_heading for _, stack_heading in heading_stack],
        )
        current_lines = []

    flush_current()

    if not sections:
        body = normalize_content(document.content)
        if not body:
            raise ValueError(f"{document.label}: 빈 문서는 chunk로 만들 수 없습니다.")
        return (
            MarkdownSection(
                heading=None,
                section_path=clean_heading_text(document.title) or document.title.strip(),
                body=body,
            ),
        )

    return tuple(sections)


def choose_split_end(text: str, start: int, hard_end: int) -> int:
    if hard_end >= len(text):
        return hard_end

    lower_bound = start + max(1, int((hard_end - start) * 0.6))
    preferred_tokens = ("\n\n", "\n", "다. ", "요. ", ". ", "? ", "! ")
    for token in preferred_tokens:
        position = text.rfind(token, lower_bound, hard_end)
        if position != -1:
            return position + len(token)

    for punctuation in (".", "?", "!", "。", "…"):
        position = text.rfind(punctuation, lower_bound, hard_end)
        if position != -1:
            return position + 1

    position = text.rfind(" ", lower_bound, hard_end)
    if position != -1:
        return position

    return hard_end


def split_body_into_chunks(
    content: str,
    *,
    target_chars: int,
    overlap_chars: int,
) -> tuple[str, ...]:
    text = normalize_content(content)
    if not text:
        raise ValueError("빈 문서는 chunk로 만들 수 없습니다.")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        hard_end = min(start + target_chars, len(text))
        end = choose_split_end(text, start, hard_end)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        next_start = max(0, end - overlap_chars)
        while next_start < len(text) and text[next_start].isspace():
            next_start += 1
        if next_start <= start:
            next_start = end
        start = next_start

    if not chunks:
        raise ValueError("chunk 생성 결과가 비어 있습니다.")
    return tuple(chunks)


def make_chunk_content(
    document: Document,
    *,
    heading: str | None,
    section_path: str,
    body: str,
) -> str:
    document_title = clean_heading_text(document.title) or document.title.strip()
    lines = [
        f"문서 제목: {document_title}",
        f"원본 유형: {document.source_type}",
        f"섹션 경로: {section_path.strip()}",
    ]
    if heading:
        lines.append(f"현재 섹션: {heading.strip()}")
    lines.extend(["", "본문:", body.strip()])
    return "\n".join(lines).strip()


def calculate_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def make_desired_chunks(
    document: Document,
    *,
    target_chars: int,
    overlap_chars: int,
) -> tuple[DesiredChunk, ...]:
    sections = parse_markdown_sections(document)
    desired_chunks: list[DesiredChunk] = []

    for section in sections:
        body_chunks = split_body_into_chunks(
            section.body,
            target_chars=target_chars,
            overlap_chars=overlap_chars,
        )
        for body_chunk in body_chunks:
            content = make_chunk_content(
                document,
                heading=section.heading,
                section_path=section.section_path,
                body=body_chunk,
            )
            desired_chunks.append(
                DesiredChunk(
                    chunk_index=len(desired_chunks),
                    content=content,
                    heading=section.heading,
                    section_path=section.section_path,
                    body=body_chunk,
                    search_text_compact=compact_search_text(content),
                    content_hash=calculate_content_hash(content),
                )
            )

    if not desired_chunks:
        raise ValueError(f"{document.label}: chunk 생성 결과가 비어 있습니다.")
    return tuple(desired_chunks)


async def ensure_chunk_schema(connection: asyncpg.Connection) -> None:
    await connection.execute(
        "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS heading TEXT"
    )
    await connection.execute(
        "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS section_path TEXT"
    )
    await connection.execute(
        "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS body TEXT"
    )
    await connection.execute(
        "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS search_text_compact TEXT"
    )
    rows = await connection.fetch(
        "SELECT id, content, search_text_compact FROM document_chunks ORDER BY id"
    )
    compact_updates: list[tuple[str, int]] = []
    for row in rows:
        compact_text = compact_search_text(str(row["content"]))
        if row["search_text_compact"] != compact_text:
            compact_updates.append((compact_text, int(row["id"])))
    if compact_updates:
        await connection.executemany(
            "UPDATE document_chunks SET search_text_compact = $1 WHERE id = $2",
            compact_updates,
        )
    await connection.execute(
        "ALTER TABLE document_chunks ALTER COLUMN search_text_compact SET NOT NULL"
    )
    await connection.execute(
        """
        CREATE INDEX IF NOT EXISTS document_chunks_section_path_idx
        ON document_chunks (section_path)
        WHERE section_path IS NOT NULL
        """
    )
    await connection.execute(
        """
        CREATE INDEX IF NOT EXISTS document_chunks_text_pgroonga_idx
        ON document_chunks
        USING pgroonga (content, section_path, heading, body)
        """
    )
    await connection.execute(
        """
        CREATE INDEX IF NOT EXISTS document_chunks_compact_pgroonga_idx
        ON document_chunks
        USING pgroonga (search_text_compact)
        """
    )


async def fetch_documents(connection: asyncpg.Connection) -> tuple[Document, ...]:
    rows = await connection.fetch(
        """
        SELECT id, source_type, source_id, title, content
        FROM documents
        ORDER BY id
        """
    )
    documents = tuple(
        Document(
            id=int(row["id"]),
            source_type=str(row["source_type"]),
            source_id=int(row["source_id"]),
            title=str(row["title"]),
            content=str(row["content"]),
        )
        for row in rows
    )
    if not documents:
        raise ValueError("documents 테이블에 chunk로 만들 문서가 없습니다.")
    return documents


async def fetch_existing_chunk_hashes(
    connection: asyncpg.Connection,
) -> dict[int, tuple[tuple[int, str], ...]]:
    rows = await connection.fetch(
        """
        SELECT document_id, chunk_index, content_hash
        FROM document_chunks
        ORDER BY document_id, chunk_index
        """
    )
    hashes_by_document_id: dict[int, list[tuple[int, str]]] = {}
    for row in rows:
        document_id = int(row["document_id"])
        hashes_by_document_id.setdefault(document_id, []).append(
            (int(row["chunk_index"]), str(row["content_hash"]))
        )
    return {
        document_id: tuple(chunk_hashes)
        for document_id, chunk_hashes in hashes_by_document_id.items()
    }


def build_plan(
    documents: tuple[Document, ...],
    existing_hashes_by_document_id: dict[int, tuple[tuple[int, str], ...]],
    *,
    target_chars: int,
    overlap_chars: int,
) -> ChunkSyncPlan:
    document_plans = tuple(
        DocumentChunkPlan(
            document=document,
            existing_hashes=existing_hashes_by_document_id.get(document.id, ()),
            desired_chunks=make_desired_chunks(
                document,
                target_chars=target_chars,
                overlap_chars=overlap_chars,
            ),
        )
        for document in documents
    )
    return ChunkSyncPlan(document_plans=document_plans)


async def apply_document_plan(
    connection: asyncpg.Connection,
    document_plan: DocumentChunkPlan,
) -> None:
    await connection.execute(
        "DELETE FROM document_chunks WHERE document_id = $1",
        document_plan.document.id,
    )
    await connection.executemany(
        """
        INSERT INTO document_chunks (
            document_id,
            chunk_index,
            content,
            heading,
            section_path,
            body,
            search_text_compact,
            content_hash
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
        """,
        [
            (
                document_plan.document.id,
                chunk.chunk_index,
                chunk.content,
                chunk.heading,
                chunk.section_path,
                chunk.body,
                chunk.search_text_compact,
                chunk.content_hash,
            )
            for chunk in document_plan.desired_chunks
        ],
    )


async def synchronize_chunks(
    settings: DatabaseSettings,
    *,
    target_chars: int,
    overlap_chars: int,
    dry_run: bool,
) -> ChunkSyncPlan:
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
            documents = await fetch_documents(connection)
            existing_hashes = await fetch_existing_chunk_hashes(connection)
            return build_plan(
                documents,
                existing_hashes,
                target_chars=target_chars,
                overlap_chars=overlap_chars,
            )

        async with connection.transaction():
            await connection.fetchval(
                "SELECT pg_advisory_xact_lock(hashtext($1))",
                "saver_search_chunk_documents",
            )
            await ensure_chunk_schema(connection)
            documents = await fetch_documents(connection)
            existing_hashes = await fetch_existing_chunk_hashes(connection)
            plan = build_plan(
                documents,
                existing_hashes,
                target_chars=target_chars,
                overlap_chars=overlap_chars,
            )
            for document_plan in plan.changed_documents:
                await apply_document_plan(connection, document_plan)
            return plan
    finally:
        await connection.close()


def print_summary(plan: ChunkSyncPlan, *, dry_run: bool) -> None:
    changed_documents = plan.changed_documents
    print("[대상]")
    print(f"문서: {len(plan.document_plans)}건")
    print(f"기존 chunk: {plan.existing_chunk_count}건")
    print(f"목표 chunk: {plan.desired_chunk_count}건")
    print(f"section 경로: {plan.section_count}개")
    print()
    print("[변경 계획]" if dry_run else "[생성 결과]")
    print(f"유지 문서: {plan.unchanged_document_count}건")
    print(f"재생성 문서: {len(changed_documents)}건")

    if changed_documents:
        print()
        print("재생성 대상:")
        for document_plan in changed_documents:
            document = document_plan.document
            print(
                "- "
                f"{document.label} "
                f"(document_id={document.id}, "
                f"chunks {document_plan.existing_count}->{document_plan.desired_count})"
            )

    print()
    if dry_run:
        print("dry-run이므로 PostgreSQL 데이터를 변경하지 않았습니다.")
    else:
        print("document_chunks Markdown 구조 기반 동기화 완료")
        print("chunk 내용이 바뀐 문서는 기존 embedding이 삭제되므로 재임베딩이 필요합니다.")


def parse_arguments() -> tuple[argparse.Namespace, DatabaseSettings]:
    parser = argparse.ArgumentParser(
        description=(
            "documents 테이블의 Markdown heading/section 구조를 반영해 "
            "document_chunks를 재생성합니다."
        )
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--target-chars",
        type=int,
        default=int(os.getenv("CHUNK_TARGET_CHARS", str(DEFAULT_TARGET_CHARS))),
        help=f"section 본문이 긴 경우 나눌 목표 길이입니다. 기본값: {DEFAULT_TARGET_CHARS}",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=int(os.getenv("CHUNK_OVERLAP_CHARS", str(DEFAULT_OVERLAP_CHARS))),
        help=f"긴 section을 나눌 때 인접 chunk 사이에 겹칠 글자 수입니다. 기본값: {DEFAULT_OVERLAP_CHARS}",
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

    if arguments.target_chars < 200:
        parser.error("--target-chars는 200 이상이어야 합니다.")
    if arguments.overlap_chars < 0:
        parser.error("--overlap-chars는 0 이상이어야 합니다.")
    if arguments.overlap_chars >= arguments.target_chars:
        parser.error("--overlap-chars는 --target-chars보다 작아야 합니다.")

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
    plan = asyncio.run(
        synchronize_chunks(
            settings,
            target_chars=arguments.target_chars,
            overlap_chars=arguments.overlap_chars,
            dry_run=arguments.dry_run,
        )
    )
    print_summary(plan, dry_run=arguments.dry_run)


if __name__ == "__main__":
    main()
