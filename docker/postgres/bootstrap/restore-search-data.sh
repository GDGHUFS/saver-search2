#!/bin/sh
set -eu

backup_file="${SEARCH_DATA_DUMP_PATH:-/backup/saver_search_data.dump}"

if [ ! -f "$backup_file" ]; then
    echo "[복원 실패] 검색 데이터 백업 파일을 찾을 수 없습니다: $backup_file" >&2
    exit 1
fi

export PGPASSWORD="${POSTGRES_PASSWORD:?POSTGRES_PASSWORD가 필요합니다.}"
database="${POSTGRES_DB:-saver_search}"
user="${POSTGRES_USER:-saver}"
host="${PGHOST:-postgres}"
port="${PGPORT:-5432}"

psql_base="postgresql://${user}@${host}:${port}/${database}"
document_count="$(
    psql "$psql_base" -v ON_ERROR_STOP=1 -At \
        -c "SELECT COUNT(*) FROM documents"
)"

if [ "$document_count" -eq 0 ]; then
    echo "[검색 데이터 복원] PostgreSQL 백업을 복원합니다."
    pg_restore \
        --dbname="$psql_base" \
        --data-only \
        --no-owner \
        --no-privileges \
        --single-transaction \
        --exit-on-error \
        "$backup_file"
else
    echo "[검색 데이터 복원] 기존 문서 ${document_count}건이 있어 복원을 건너뜁니다."
fi

status="$(
    psql "$psql_base" -v ON_ERROR_STOP=1 -At -F '|' -c "
        SELECT
            (SELECT COUNT(*) FROM documents),
            (SELECT COUNT(*) FROM document_topics),
            (SELECT COUNT(*) FROM document_chunks),
            (SELECT COUNT(*) FROM document_chunks WHERE embedding IS NOT NULL)
    "
)"

old_ifs="$IFS"
IFS='|'
set -- $status
IFS="$old_ifs"

documents="${1:-0}"
topics="${2:-0}"
chunks="${3:-0}"
embedded_chunks="${4:-0}"

if [ "$documents" -eq 0 ] || [ "$chunks" -eq 0 ]; then
    echo "[검증 실패] 검색할 문서 또는 청크가 없습니다." >&2
    exit 1
fi

if [ "$chunks" -ne "$embedded_chunks" ]; then
    echo \
        "[검증 실패] 전체 청크(${chunks})와 임베딩 청크(${embedded_chunks}) 수가 다릅니다." \
        >&2
    exit 1
fi

echo \
    "[복원 완료] documents=${documents}, topics=${topics}, " \
    "chunks=${chunks}, embedded_chunks=${embedded_chunks}"
