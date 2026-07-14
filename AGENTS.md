# AGENTS.md

## Scope and working agreement

This file applies to the entire repository.

- Treat the working tree as potentially dirty. Existing edits belong to the user; inspect
  `git status` and `git diff` before changing overlapping files.
- Do not stash, reset, switch branches, delete volumes, or discard files unless the user
  explicitly requests it. In particular, `podman compose down -v` deletes both PostgreSQL
  data and the Hugging Face model cache.
- Use `apply_patch` for source and documentation edits. Keep secrets out of command output,
  logs, diffs, and commits. Never print `.env` or an expanded `HF_TOKEN`.
- User-facing documentation, API descriptions, validation messages, and operational notes
  are written in Korean. Code identifiers remain in English.

## Repository purpose

Saver imports Korean blog and university-press documents from a SQLite file, stores and
indexes them in PostgreSQL, creates Markdown-aware chunks, generates embeddings, and exposes
keyword, dense, hybrid, and comparison search through FastAPI.

The required data flow is:

```text
PostgreSQL ready
  -> src/import_sqlite.py
  -> src/chunk_documents.py
  -> src/embed_chunks.py
  -> src/api.py
```

The order is significant:

- `import_sqlite.py` validates the SQLite schema, reads the source in read-only mode, checks
  its SHA-256 before and after the run, and synchronizes documents by `(source_type,
  source_id)`.
- `chunk_documents.py` parses Markdown headings and sections. A changed chunk invalidates its
  previous embedding, so embedding must run afterward.
- `embed_chunks.py` defaults to `mode=missing`, making normal reruns incremental.
- The API loads the same embedding model used for document chunks and will not complete
  startup until both the DB pool and model are ready.

These jobs are designed to be idempotent. Preserve that property when changing them.

## Important files

- `compose.yaml`: rootless Podman/Docker Compose topology and service ordering.
- `docker/postgres/Dockerfile`: PGroonga PostgreSQL 17 image plus pgvector.
- `docker/postgres/init/01_extensions.sql`: creates `pgroonga` and `vector` extensions.
- `docker/postgres/init/02_schema.sql`: tables, constraints, indexes, and triggers.
- `docker/app/Dockerfile`: non-root Python 3.12 application image with CPU-only PyTorch.
- `src/import_sqlite.py`: source validation and document synchronization.
- `src/chunk_documents.py`: Markdown section parsing and chunk synchronization.
- `src/embed_chunks.py`: model loading, embedding generation, and pgvector writes.
- `src/api.py`: FastAPI lifecycle, SQL, ranking, endpoint behavior, and OpenAPI operations.
- `src/api_schemas.py`: Pydantic response schemas and OpenAPI field descriptions/examples.
- `src/search_dense.py`: standalone dense-search CLI.
- `README.md`: end-user setup and operational commands; update it when workflows change.

## Container environment

The supported local container runtime is rootless Podman on an SELinux-enforcing Fedora
host. `podman compose` delegates to the installed Docker Compose provider in the current
environment.

Default endpoints:

- PostgreSQL: `127.0.0.1:15432`
- API: `127.0.0.1:18000`
- Swagger UI: `http://127.0.0.1:18000/docs`
- ReDoc: `http://127.0.0.1:18000/redoc`

The full Compose chain is:

```text
postgres -> import-sqlite -> chunk-documents -> embed-chunks -> api
```

Operational constraints:

- The source DB defaults to `data/raw/검색엔진데이터.db`. Compose bind-mounts it read-only
  at `/app/data/raw/검색엔진데이터.db`. Use `SQLITE_SOURCE_PATH` for another host path.
- Keep SELinux relabel options on bind mounts (`:z`/`:Z` as appropriate). Removing them
  causes `Permission denied` under rootless Podman on this host.
- `postgres_data` persists DB state. PostgreSQL entrypoint SQL runs only when this volume is
  empty; changing an init SQL file does not migrate an existing database automatically.
- `huggingface_cache` persists downloaded model files and is shared by `embed-chunks` and
  `api`.
- Compose passes `HF_TOKEN` from `.env`, but application code does not itself parse `.env`.
- The application image runs as UID 10001 and must remain able to write the model cache.

### CPU decision

Compose intentionally uses CPU for embedding and API inference:

- `docker/app/Dockerfile` installs PyTorch from the official CPU wheel index.
- `embed-chunks` explicitly runs with `--device cpu`.
- `EMBEDDING_DEVICE=cpu` is set for both embedding and API services.

Do not change the default Compose path to CUDA casually. GPU containers require a separate
CUDA-capable PyTorch image plus NVIDIA/CDI configuration for rootless Podman. The prior host
Python 3.14 CUDA environment also failed when Triton attempted to compile a helper extension
without `Python.h`; CPU mode avoids that host toolchain dependency.

### PostgreSQL image caveat

The pinned `groonga/pgroonga:4.0.6-debian-17` base contains an outdated Apache Arrow APT key.
`docker/postgres/Dockerfile` must install the latest `apache-arrow-apt-source` package before
running `apt-get update`; otherwise builds fail with a missing signing key and exit status
100. Avoid adding a blanket `apt-get upgrade`, which makes the base image less reproducible.

## Local Python environment

The documented interpreter is Python 3.12:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

For host-side embedding diagnostics, prefer explicit CPU unless the CUDA development
environment is known to be complete:

```bash
python src/embed_chunks.py --device cpu
```

The dependencies in `requirements.txt` are currently unpinned. Any dependency change must be
validated by rebuilding the app image and regenerating OpenAPI, because FastAPI, Pydantic,
Transformers, PyTorch, and Triton behavior can change together.

## Database and data safety

- Treat `data/raw/검색엔진데이터.db` as immutable source data. Never modify or copy it into an
  image; `.dockerignore` excludes `data`.
- Use `--dry-run` before host-side import or chunk changes where possible.
- Do not remove `postgres_data` to make a test pass. Prefer a separate Compose project/volume
  for destructive initialization tests.
- Keep asyncpg values parameterized with `$1`, `$2`, and so on. Never interpolate user input
  into SQL text.
- Search endpoints are read-only. Data mutation belongs in the three pipeline CLIs.
- The schema expects a 1024-dimensional vector from `Qwen/Qwen3-Embedding-0.6B`; model name,
  dimension, and DB vector definition must change together.

## API and OpenAPI conventions

The API exposes six documented operations:

- `GET /health`
- `GET /search/status`
- `GET /search/keyword`
- `GET /search/dense`
- `GET /search/hybrid`
- `GET /search/compare`

`GET /` redirects to Swagger UI and is intentionally excluded from the schema.

When changing API output:

1. Update the serializer/return structure in `src/api.py`.
2. Update the matching model in `src/api_schemas.py`.
3. Keep Korean endpoint summaries, descriptions, parameter documentation, and examples
   accurate.
4. Keep operation IDs unique and stable.
5. Generate `app.openapi()` without starting lifespan and then validate a real response when
   practical.

Dense model access is serialized with `model_lock` and blocking encoding runs through
`asyncio.to_thread`; preserve those safeguards. Hybrid search performs document-level RRF
with `1 / (k + rank)`. If ranking output changes, update both the response schema and its RRF
documentation.

## Validation workflow

There is currently no committed automated test suite. Use checks proportional to the change.
The minimum source/OpenAPI checks are:

```bash
python -m compileall -q src
python -c "from src.api import app; schema = app.openapi(); print(schema['openapi'], len(schema['paths']), len(schema['components']['schemas']))"
git diff --check
```

Expected current OpenAPI shape: version 3.1, 6 paths, 29 component schemas.

For Compose changes, mask the token before printing resolved configuration:

```bash
HF_TOKEN=__REDACTED__ podman compose config
podman compose build
podman compose up -d --no-build
podman compose ps --all
podman compose logs --no-color import-sqlite chunk-documents embed-chunks api
```

Successful one-shot services must exit with code 0, while `postgres` and `api` remain running.
Confirm API health and, for API/schema changes, call all six operations with small limits and
validate the returned JSON against the corresponding Pydantic response models.

Useful non-destructive inspection commands:

```bash
podman inspect saver-search2-api-1 --format '{{json .State.Health}}'
curl -sS http://127.0.0.1:18000/health
```

Do not claim a fresh embedding run was tested if `embed-chunks` selected zero rows because all
chunks were already embedded. Report that distinction explicitly.
