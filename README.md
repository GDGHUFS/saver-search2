# 공공API 활용 포털 서비스: Saver

## Python 환경 준비

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

## 컨테이너로 전체 서비스 실행

Compose는 다음 순서로 서비스를 실행합니다.

1. PostgreSQL과 `pgroonga`, `vector` 확장을 준비합니다.
2. SQLite 원본을 PostgreSQL에 동기화합니다.
3. 문서를 검색용 chunk로 나눕니다.
4. CPU에서 chunk embedding을 생성합니다.
5. 검색 API를 시작합니다.

원본 SQLite 파일을 기본 위치에 준비합니다.

```text
data/raw/검색엔진데이터.db
```

다른 위치의 파일을 사용하려면 Git에 포함되지 않는 `.env` 파일에 절대 경로나
프로젝트 기준 상대 경로를 지정합니다.

```dotenv
SQLITE_SOURCE_PATH=/path/to/검색엔진데이터.db
```

rootless Podman에서 전체 파이프라인과 API를 시작합니다.

```bash
podman compose up -d --build
podman compose ps --all
```

첫 실행에는 애플리케이션 이미지 빌드와 embedding 모델 다운로드가 포함됩니다.
모델은 `huggingface_cache` named volume에 저장되어 다음 실행부터 재사용됩니다.
`.env`의 `HF_TOKEN`은 컨테이너에 전달됩니다.

API가 준비되면 다음 주소를 사용할 수 있습니다.

- Swagger UI: <http://127.0.0.1:18000/docs>
- ReDoc: <http://127.0.0.1:18000/redoc>
- 상태 확인: <http://127.0.0.1:18000/health>

로컬 접속 정보:

- 호스트: `127.0.0.1`
- 포트: `15432`
- 데이터베이스: `saver_search`
- 사용자: `saver`
- 비밀번호: `saver_local_password`
- API 포트: `18000`

개발 기본값을 변경하려면 Git에 포함되지 않는 `.env` 파일에 다음 값을 지정합니다.

```dotenv
POSTGRES_DB=saver_search
POSTGRES_USER=saver
POSTGRES_PASSWORD=변경할_비밀번호
POSTGRES_PORT=15432
API_PORT=18000
SQLITE_SOURCE_PATH=./data/raw/검색엔진데이터.db
HF_TOKEN=선택사항
```

확장과 테이블을 확인합니다.

```bash
podman compose exec postgres psql -U saver -d saver_search -c "\dx"
podman compose exec postgres psql -U saver -d saver_search -c "\dt"
```

데이터베이스를 중지합니다.

```bash
podman compose down
```

`podman compose down -v`는 PostgreSQL 데이터와 모델 캐시를 삭제하므로 초기화할
때만 사용합니다.

`embed-chunks`와 API는 컨테이너 안에서 CPU 전용 PyTorch를 사용합니다. 이 구성은
NVIDIA 드라이버, CUDA toolkit, Python 개발 헤더가 없어도 동일하게 동작하는 것을
우선합니다. GPU 실행은 별도 이미지와 Podman CDI 설정이 필요하므로 기본 Compose
경로에는 포함하지 않습니다.

원본 파일을 바꾼 뒤 파이프라인을 다시 실행하려면 one-shot 서비스와 API를 다시
생성합니다.

```bash
podman compose up -d --force-recreate import-sqlite chunk-documents embed-chunks api
```

## 로컬 Python 환경에서 개별 실행

컨테이너 대신 로컬 Python 환경에서 각 단계를 확인할 수도 있습니다. 먼저 원본
SQLite를 읽기 전용으로 검사하고 PostgreSQL 변경 내용을 미리 확인합니다.

```bash
python src/import_sqlite.py --dry-run
```

검사 결과에 문제가 없으면 실제로 동기화합니다.

```bash
python src/import_sqlite.py
```

프로그램은 `(source_type, source_id)`를 기준으로 새 문서를 추가하고, 해시가
변경된 문서를 갱신하며, 원본에서 사라진 문서를 삭제합니다. 같은 원본을 다시
실행하면 추가·수정·삭제가 모두 0건이어야 합니다.

그다음 chunk와 embedding을 순서대로 동기화합니다. 로컬 환경에서는 NVIDIA GPU가 없다면 CUDA/Triton
컴파일러 차이를 피하기 위해 CPU를 명시합니다.

```bash
python src/chunk_documents.py
python src/embed_chunks.py --device cpu
```

API를 실행합니다.

```bash
uvicorn src.api:app --host 127.0.0.1 --port 18000
```
