from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


SourceTypeValue = Literal["blog", "hufspress"]
SearchMethod = Literal["keyword", "dense"]


class ApiSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HealthResponse(ApiSchema):
    status: Literal["ok"] = Field(description="API 프로세스의 준비 상태")

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {"status": "ok"}},
    )


class DatabaseStatus(ApiSchema):
    documents: int = Field(ge=0, description="원본 문서 수")
    document_topics: int = Field(ge=0, description="문서에 연결된 토픽 행 수")
    document_chunks: int = Field(ge=0, description="검색 단위로 분리된 chunk 수")
    embedded_chunks: int = Field(ge=0, description="embedding이 생성된 chunk 수")
    section_paths: int = Field(ge=0, description="서로 다른 Markdown section 경로 수")


class ModelStatus(ApiSchema):
    name: str = Field(description="질의와 문서 embedding에 사용하는 Hugging Face 모델")
    expected_dim: int = Field(gt=0, description="DB vector 컬럼과 일치해야 하는 차원")
    normalize_embeddings: bool = Field(description="cosine 검색 전 L2 정규화 적용 여부")


class SearchStatusResponse(ApiSchema):
    database: DatabaseStatus
    model: ModelStatus

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "database": {
                    "documents": 42,
                    "document_topics": 73,
                    "document_chunks": 172,
                    "embedded_chunks": 172,
                    "section_paths": 31,
                },
                "model": {
                    "name": "Qwen/Qwen3-Embedding-0.6B",
                    "expected_dim": 1024,
                    "normalize_embeddings": True,
                },
            }
        },
    )


class SearchFilterValues(ApiSchema):
    source_type: SourceTypeValue | None = Field(
        description="원본 종류 필터. blog는 블로그, hufspress는 학보"
    )
    category: str | None = Field(description="원본 문서의 카테고리 완전 일치 필터")
    topic: str | None = Field(description="문서 토픽 이름 완전 일치 필터")


class ChunkHit(ApiSchema):
    chunk_id: int = Field(gt=0, description="검색에 일치한 chunk의 내부 ID")
    chunk_index: int = Field(ge=0, description="문서 안에서의 0 기반 chunk 순서")
    heading: str | None = Field(description="chunk가 속한 가장 가까운 Markdown 제목")
    section_path: str | None = Field(description="상위 제목을 포함한 section 경로")
    excerpt: str = Field(description="일치한 chunk 본문의 축약문")


class SearchResultBase(ApiSchema):
    document_id: int = Field(gt=0, description="PostgreSQL documents 내부 ID")
    source_type: SourceTypeValue = Field(description="원본 데이터 종류")
    source_id: int = Field(gt=0, description="원본 SQLite에서 사용하는 문서 ID")
    title: str = Field(description="문서 제목")
    category: str | None = Field(description="문서 카테고리")
    author: str | None = Field(description="문서 작성자")
    published_at: date | None = Field(description="원본 문서 게시일")
    topics: list[str] = Field(description="문서에 연결된 토픽 목록")
    chunk: ChunkHit


class KeywordMatches(ApiSchema):
    content: bool = Field(description="전체 chunk 텍스트 일치 여부")
    section_path: bool = Field(description="section 경로 일치 여부")
    heading: bool = Field(description="제목 일치 여부")
    body: bool = Field(description="본문 일치 여부")
    compact: bool = Field(description="공백 제거 검색어 일치 여부")
    compact_exact: bool = Field(description="공백 제거 검색어의 부분 문자열 일치 여부")
    all_terms: bool = Field(description="분리된 검색어가 모두 일치했는지 여부")


class KeywordSearchResult(SearchResultBase):
    matches: KeywordMatches
    pgroonga_score: float = Field(description="PGroonga가 계산한 원시 관련도 점수")
    keyword_score: float = Field(description="필드별 가중치와 PGroonga 점수를 합친 점수")


class DenseSearchResult(SearchResultBase):
    embedding_model: str | None = Field(description="문서 chunk embedding을 만든 모델")
    cosine_distance: float = Field(description="질의와 chunk 사이 cosine 거리. 낮을수록 유사")
    similarity: float = Field(description="1 - cosine_distance로 계산한 유사도")


class KeywordSearchResponse(ApiSchema):
    query: str = Field(description="사용자가 전달한 원본 검색어")
    normalized_query: str = Field(description="NFKC와 공백 정규화를 적용한 검색어")
    compact_query: str = Field(description="공백을 모두 제거한 보조 검색어")
    terms: list[str] = Field(description="중복을 제거한 검색어 토큰")
    filters: SearchFilterValues
    limit: int = Field(gt=0, description="요청한 최대 결과 수")
    dedupe_documents: bool = Field(description="문서당 최상위 chunk 하나만 반환했는지 여부")
    result_count: int = Field(ge=0, description="실제로 반환된 결과 수")
    elapsed_ms: float = Field(ge=0, description="DB 키워드 검색 소요시간(ms)")
    results: list[KeywordSearchResult]

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "query": "인공지능 교육",
                "normalized_query": "인공지능 교육",
                "compact_query": "인공지능교육",
                "terms": ["인공지능", "교육"],
                "filters": {"source_type": "blog", "category": None, "topic": None},
                "limit": 10,
                "dedupe_documents": True,
                "result_count": 1,
                "elapsed_ms": 4.218,
                "results": [
                    {
                        "document_id": 1,
                        "source_type": "blog",
                        "source_id": 101,
                        "title": "교육 현장의 인공지능",
                        "category": "기술",
                        "author": "Saver",
                        "published_at": "2026-01-15",
                        "topics": ["AI", "교육"],
                        "chunk": {
                            "chunk_id": 1,
                            "chunk_index": 0,
                            "heading": "활용 사례",
                            "section_path": "인공지능 > 활용 사례",
                            "excerpt": "교육 현장에서 활용되는 인공지능 사례를 소개합니다.",
                        },
                        "matches": {
                            "content": True,
                            "section_path": False,
                            "heading": False,
                            "body": True,
                            "compact": True,
                            "compact_exact": True,
                            "all_terms": True,
                        },
                        "pgroonga_score": 2.5,
                        "keyword_score": 19.5,
                    }
                ],
            }
        },
    )


class DenseModelMetadata(ApiSchema):
    name: str = Field(description="질의 embedding에 사용한 모델")
    expected_dim: int = Field(gt=0, description="질의 vector 차원")
    allow_any_model: bool = Field(description="다른 모델로 만든 문서 embedding도 검색했는지 여부")


class DenseElapsed(ApiSchema):
    encode: float = Field(ge=0, description="질의 embedding 생성 소요시간(ms)")
    search: float = Field(ge=0, description="pgvector 검색 소요시간(ms)")
    total: float = Field(ge=0, description="embedding 생성과 검색을 합한 시간(ms)")


class DenseSearchResponse(ApiSchema):
    query: str
    normalized_query: str
    filters: SearchFilterValues
    model: DenseModelMetadata
    limit: int = Field(gt=0)
    dedupe_documents: bool
    result_count: int = Field(ge=0)
    elapsed_ms: DenseElapsed
    results: list[DenseSearchResult]

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "query": "학생을 위한 AI 활용법",
                "normalized_query": "학생을 위한 AI 활용법",
                "filters": {"source_type": None, "category": None, "topic": "AI"},
                "model": {
                    "name": "Qwen/Qwen3-Embedding-0.6B",
                    "expected_dim": 1024,
                    "allow_any_model": False,
                },
                "limit": 10,
                "dedupe_documents": True,
                "result_count": 1,
                "elapsed_ms": {"encode": 72.1, "search": 3.7, "total": 75.8},
                "results": [
                    {
                        "document_id": 1,
                        "source_type": "blog",
                        "source_id": 101,
                        "title": "교육 현장의 인공지능",
                        "category": "기술",
                        "author": "Saver",
                        "published_at": "2026-01-15",
                        "topics": ["AI", "교육"],
                        "chunk": {
                            "chunk_id": 1,
                            "chunk_index": 0,
                            "heading": "활용 사례",
                            "section_path": "인공지능 > 활용 사례",
                            "excerpt": "교육 현장에서 활용되는 인공지능 사례를 소개합니다.",
                        },
                        "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
                        "cosine_distance": 0.142857,
                        "similarity": 0.857143,
                    }
                ],
            }
        },
    )


class RrfMetadata(ApiSchema):
    k: int = Field(gt=0, description="RRF 순위 완화 상수")
    formula: str = Field(description="각 검색 방식의 순위 기여도 공식")
    ranking_unit: Literal["document"] = Field(description="융합 순위의 중복 제거 단위")


class CandidateCounts(ApiSchema):
    keyword: int = Field(ge=0, description="키워드 후보 문서 수")
    dense: int = Field(ge=0, description="dense 후보 문서 수")
    union: int = Field(ge=0, description="두 후보 집합을 합친 고유 문서 수")


class HybridElapsed(ApiSchema):
    dense_encode: float = Field(ge=0, description="질의 embedding 생성 시간(ms)")
    keyword_search: float = Field(ge=0, description="키워드 후보 검색 시간(ms)")
    dense_search: float = Field(ge=0, description="dense 후보 검색 시간(ms)")
    fusion: float = Field(ge=0, description="RRF 융합과 정렬 시간(ms)")
    total: float = Field(ge=0, description="전체 요청 처리 시간(ms)")


class RrfRanks(ApiSchema):
    keyword: int | None = Field(ge=1, description="키워드 후보 목록 순위")
    dense: int | None = Field(ge=1, description="dense 후보 목록 순위")


class RrfContributions(ApiSchema):
    keyword: float = Field(ge=0, description="키워드 순위의 RRF 점수 기여분")
    dense: float = Field(ge=0, description="dense 순위의 RRF 점수 기여분")


class KeywordEvidence(ApiSchema):
    rank: int = Field(ge=1)
    contribution: float = Field(ge=0)
    chunk: ChunkHit
    keyword_score: float
    matches: KeywordMatches


class DenseEvidence(ApiSchema):
    rank: int = Field(ge=1)
    contribution: float = Field(ge=0)
    chunk: ChunkHit
    similarity: float
    cosine_distance: float


class RrfEvidence(ApiSchema):
    keyword: KeywordEvidence | None
    dense: DenseEvidence | None


class HybridSearchResult(SearchResultBase):
    representative_source: SearchMethod = Field(description="대표 chunk를 선택한 검색 방식")
    matched_by: list[SearchMethod] = Field(description="후보에 포함시킨 검색 방식 목록")
    rrf_score: float = Field(ge=0, description="각 검색 방식의 RRF 기여도를 합한 최종 점수")
    ranks: RrfRanks
    contributions: RrfContributions
    evidence: RrfEvidence


class HybridSearchResponse(ApiSchema):
    query: str
    normalized_query: str
    compact_query: str
    terms: list[str]
    filters: SearchFilterValues
    rrf: RrfMetadata
    limit: int = Field(gt=0)
    candidate_limit: int = Field(gt=0, description="검색 방식별 최대 후보 문서 수")
    candidate_counts: CandidateCounts
    result_count: int = Field(ge=0)
    elapsed_ms: HybridElapsed
    results: list[HybridSearchResult]


class OverlapDocument(ApiSchema):
    source_type: SourceTypeValue
    source_id: int = Field(gt=0)


class OverlapSummary(ApiSchema):
    document_count: int = Field(ge=0, description="두 검색 결과에 공통으로 포함된 문서 수")
    documents: list[OverlapDocument]


class CompareElapsed(ApiSchema):
    keyword: float = Field(ge=0, description="키워드 검색 시간(ms)")
    dense_encode: float = Field(ge=0, description="질의 embedding 생성 시간(ms)")
    dense_search: float = Field(ge=0, description="dense 검색 시간(ms)")


class KeywordResultCollection(ApiSchema):
    result_count: int = Field(ge=0)
    results: list[KeywordSearchResult]


class DenseResultCollection(ApiSchema):
    result_count: int = Field(ge=0)
    results: list[DenseSearchResult]


class CompareSearchResponse(ApiSchema):
    query: str
    normalized_query: str
    compact_query: str
    terms: list[str]
    filters: SearchFilterValues
    limit: int = Field(gt=0)
    dedupe_documents: bool
    overlap: OverlapSummary
    elapsed_ms: CompareElapsed
    keyword: KeywordResultCollection
    dense: DenseResultCollection
