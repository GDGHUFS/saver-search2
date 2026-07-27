import asyncio
import os
import unicodedata
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import asyncpg
from fastapi import Body, FastAPI, HTTPException, Query, Request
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
SearchMethod = Literal["keyword", "dense"]


class SearchRequest(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "examples": [
                {"query": "팀플할 장소가 부족함"},
                {"query": "도서관 이용 시간"},
            ]
        },
    )

    query: str = Field(
        min_length=1,
        max_length=200,
        description=(
            "검색할 자연어 문장입니다. 서버는 NFKC 유니코드 정규화를 적용하고 "
            "연속 공백을 하나로 합칩니다. ASCII 제어 문자는 허용하지 않습니다."
        ),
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


class ValidationIssue(BaseModel):
    loc: list[str | int] = Field(
        description="오류가 발생한 요청 위치입니다.",
        examples=[["query", "limit"]],
    )
    msg: str = Field(
        description="사람이 읽을 수 있는 검증 오류 메시지입니다.",
        examples=["Input should be less than or equal to 100"],
    )
    type: str = Field(
        description="클라이언트가 분기 처리할 수 있는 검증 오류 코드입니다.",
        examples=["less_than_equal"],
    )
    input: Any | None = Field(
        default=None,
        description="검증에 실패한 입력값입니다. 오류 종류에 따라 생략될 수 있습니다.",
    )


class ValidationErrorResponse(BaseModel):
    detail: str | list[ValidationIssue] = Field(
        description=(
            "교차 필드 검증 오류일 때는 문자열이고, FastAPI/Pydantic 요청 검증 "
            "오류일 때는 구조화된 오류 배열입니다."
        ),
    )


class HealthResponse(BaseModel):
    status: Literal["ok"] = Field(
        description=(
            "API 프로세스가 요청을 처리할 수 있으면 `ok`입니다. 이 endpoint는 "
            "DB나 임베딩 모델의 상세 상태까지 검사하지 않습니다."
        ),
        examples=["ok"],
    )


class DatabaseStatusResponse(BaseModel):
    documents: int = Field(
        ge=0,
        description="검색 대상 문서 수입니다.",
        examples=[37],
    )
    document_topics: int = Field(
        ge=0,
        description="문서에 연결된 주제 레코드 수입니다.",
        examples=[43],
    )
    document_chunks: int = Field(
        ge=0,
        description="키워드 및 벡터 검색의 실제 검색 단위인 전체 청크 수입니다.",
        examples=[172],
    )
    embedded_chunks: int = Field(
        ge=0,
        description="임베딩 벡터가 저장된 청크 수입니다.",
        examples=[172],
    )
    section_paths: int = Field(
        ge=0,
        description="청크에 저장된 고유 섹션 경로 수입니다.",
        examples=[71],
    )


class SearchModelStatusResponse(BaseModel):
    name: str = Field(
        description="검색 쿼리 임베딩에 사용하는 Hugging Face 모델 식별자입니다.",
        examples=["Qwen/Qwen3-Embedding-0.6B"],
    )
    expected_dim: int = Field(
        ge=1,
        description="쿼리 및 저장 임베딩이 가져야 하는 벡터 차원입니다.",
        examples=[1024],
    )
    normalize_embeddings: bool = Field(
        description="쿼리 임베딩을 단위 벡터로 정규화하는지 여부입니다.",
        examples=[True],
    )
    dense_similarity_threshold: float = Field(
        ge=-1.0,
        le=1.0,
        description=(
            "dense 결과를 응답에 포함하기 위한 최소 cosine similarity입니다."
        ),
        examples=[0.47],
    )


class SearchStatusResponse(BaseModel):
    database: DatabaseStatusResponse = Field(
        description="현재 검색 데이터베이스의 레코드 통계입니다."
    )
    model: SearchModelStatusResponse = Field(
        description="현재 로드된 임베딩 모델과 dense 검색 설정입니다."
    )


class AppliedSearchFilters(BaseModel):
    source_type: SourceType | None = Field(
        default=None,
        description="적용된 원본 종류 필터입니다. `null`이면 제한하지 않습니다.",
        examples=["hufspress"],
    )
    category: str | None = Field(
        default=None,
        description="적용된 문서 카테고리 정확 일치 필터입니다.",
        examples=["기획"],
    )
    topic: str | None = Field(
        default=None,
        description="적용된 문서 주제 정확 일치 필터입니다.",
        examples=["학사"],
    )


class SearchChunkResponse(BaseModel):
    chunk_id: int = Field(
        ge=1,
        description="검색 근거가 된 청크의 내부 식별자입니다.",
        examples=[244],
    )
    chunk_index: int = Field(
        ge=0,
        description="문서 안에서 청크가 등장하는 0 기반 순서입니다.",
        examples=[1],
    )
    heading: str | None = Field(
        description="청크의 가장 가까운 제목입니다. 제목이 없으면 `null`입니다.",
        examples=["공유 학습 공간 현황"],
    )
    section_path: str | None = Field(
        description=(
            "상위 제목을 포함한 청크의 문서 내 섹션 경로입니다. 값이 없으면 "
            "`null`입니다."
        ),
        examples=["캠퍼스 생활 > 공유 학습 공간"],
    )
    excerpt: str = Field(
        description=(
            "검색 결과 미리보기 문자열입니다. `excerpt_chars`까지 잘린 후 "
            "공백이 정규화됩니다."
        ),
        examples=[
            "현재 서울캠퍼스에는 학생들이 활용할 수 있는 공유 학습 공간이 있다."
        ],
    )


class SearchDocumentResult(BaseModel):
    document_id: int = Field(
        ge=1,
        description="Saver 검색 DB 내부 문서 식별자입니다.",
        examples=[25],
    )
    source_type: SourceType = Field(
        description=(
            "문서 원본 종류입니다. `blog`는 블로그, `hufspress`는 "
            "외대학보 데이터를 뜻합니다."
        ),
        examples=["hufspress"],
    )
    source_id: int = Field(
        ge=1,
        description="원본 시스템에서 사용하는 문서 식별자입니다.",
        examples=[2],
    )
    title: str = Field(
        description="문서 제목입니다.",
        examples=["팀플과 학회는 늘어나는데...열악한 서울캠퍼스 공유 학습 공간"],
    )
    category: str | None = Field(
        description="문서 카테고리입니다. 원본에 값이 없으면 `null`입니다.",
        examples=["기획"],
    )
    author: str | None = Field(
        description="문서 작성자입니다. 원본에 값이 없으면 `null`입니다.",
        examples=["강승주"],
    )
    published_at: date | None = Field(
        description="원본 문서 게시일입니다. 값이 없으면 `null`입니다.",
        examples=["2026-06-10"],
    )
    topics: list[str] = Field(
        description="문서에 연결된 주제 이름을 오름차순으로 반환합니다.",
        examples=[["학사", "학생생활"]],
    )
    chunk: SearchChunkResponse = Field(
        description="이 검색 결과를 대표하는 청크와 미리보기입니다."
    )


class KeywordMatchFlags(BaseModel):
    content: bool = Field(description="전체 청크 본문이 검색어와 일치했는지 여부입니다.")
    section_path: bool = Field(
        description="섹션 경로가 검색어와 일치했는지 여부입니다."
    )
    heading: bool = Field(description="제목이 검색어와 일치했는지 여부입니다.")
    body: bool = Field(description="청크 본문이 검색어와 일치했는지 여부입니다.")
    compact: bool = Field(
        description="공백을 제거한 검색용 문자열이 일치했는지 여부입니다."
    )
    compact_exact: bool = Field(
        description="공백 제거 문자열에 검색어가 그대로 포함됐는지 여부입니다."
    )
    all_terms: bool = Field(
        description="공백으로 나눈 모든 검색어 토큰이 문서에 일치했는지 여부입니다."
    )
    all_compact_terms: bool = Field(
        description=(
            "모든 검색어 토큰이 공백 제거 검색용 문자열에 일치했는지 여부입니다."
        )
    )


class KeywordSearchResult(SearchDocumentResult):
    matches: KeywordMatchFlags = Field(
        description="키워드 점수를 구성한 필드별 일치 근거입니다."
    )
    pgroonga_score: float = Field(
        description="PGroonga가 계산한 원시 관련도 점수입니다.",
        examples=[1.0],
    )
    keyword_score: float = Field(
        description=(
            "제목·섹션·본문·공백 제거 일치와 PGroonga 점수를 합산한 서버의 "
            "가중 키워드 점수입니다. 서로 다른 API 버전 사이의 절대값 비교에는 "
            "사용하지 마세요."
        ),
        examples=[24.0],
    )


class DenseSearchResult(SearchDocumentResult):
    embedding_model: str = Field(
        description="이 청크의 저장 임베딩을 생성한 모델 식별자입니다.",
        examples=["Qwen/Qwen3-Embedding-0.6B"],
    )
    cosine_distance: float = Field(
        description="pgvector cosine distance입니다. 작을수록 쿼리와 가깝습니다.",
        examples=[0.312451],
    )
    similarity: float = Field(
        ge=-1.0,
        le=1.0,
        description="`1 - cosine_distance`로 계산한 유사도입니다.",
        examples=[0.687549],
    )


class KeywordSearchResponse(BaseModel):
    query: str = Field(description="클라이언트가 전달한 원본 검색어입니다.")
    normalized_query: str = Field(
        description="NFKC 및 공백 정규화를 적용한 검색어입니다."
    )
    compact_query: str = Field(
        description="정규화된 검색어에서 모든 공백을 제거한 문자열입니다."
    )
    terms: list[str] = Field(
        description="정규화 검색어를 공백 기준으로 나눈 중복 없는 토큰입니다."
    )
    filters: AppliedSearchFilters = Field(
        description="서버가 정규화해 실제 적용한 검색 필터입니다."
    )
    limit: int = Field(ge=1, le=100, description="요청된 최대 결과 수입니다.")
    dedupe_documents: bool = Field(
        description=(
            "`true`이면 문서별 최고 점수 청크만 반환합니다. `false`이면 한 "
            "문서의 여러 청크가 결과에 포함될 수 있습니다."
        )
    )
    result_count: int = Field(
        ge=0,
        description="실제로 반환된 결과 배열 길이입니다.",
    )
    elapsed_ms: float = Field(
        ge=0,
        description="DB 키워드 검색에 걸린 서버 측 시간(ms)입니다.",
    )
    results: list[KeywordSearchResult] = Field(
        description="가중 키워드 점수 내림차순으로 정렬된 검색 결과입니다."
    )


class DenseModelInfo(BaseModel):
    name: str = Field(description="쿼리 임베딩 모델 식별자입니다.")
    expected_dim: int = Field(
        ge=1,
        description="쿼리 임베딩의 예상 차원입니다.",
    )
    allow_any_model: bool = Field(
        description=(
            "`false`이면 동일 모델로 생성된 청크만 검색합니다. `true`이면 "
            "저장 모델 이름을 제한하지 않습니다."
        )
    )


class DenseElapsedMs(BaseModel):
    encode: float = Field(
        ge=0,
        description="검색어 임베딩 생성 시간(ms)입니다.",
    )
    search: float = Field(
        ge=0,
        description="pgvector 검색 시간(ms)입니다.",
    )
    total: float = Field(
        ge=0,
        description="임베딩 생성과 DB 검색 시간의 합(ms)입니다.",
    )


class DenseSearchResponse(BaseModel):
    query: str = Field(description="클라이언트가 전달한 원본 검색어입니다.")
    normalized_query: str = Field(
        description="NFKC 및 공백 정규화를 적용한 검색어입니다."
    )
    filters: AppliedSearchFilters = Field(
        description="서버가 정규화해 실제 적용한 검색 필터입니다."
    )
    model: DenseModelInfo = Field(
        description="이 요청의 쿼리 임베딩과 후보 필터에 사용한 모델 설정입니다."
    )
    limit: int = Field(ge=1, le=100, description="요청된 최대 결과 수입니다.")
    dedupe_documents: bool = Field(
        description="문서별 최고 유사도 청크만 반환하는지 여부입니다."
    )
    similarity_threshold: float = Field(
        ge=-1.0,
        le=1.0,
        description="응답 결과에 적용된 최소 cosine similarity입니다.",
    )
    candidate_count_before_threshold: int = Field(
        ge=0,
        description="유사도 임계값을 적용하기 전 DB 후보 수입니다.",
    )
    result_count: int = Field(
        ge=0,
        description="임계값을 통과해 실제 반환된 결과 수입니다.",
    )
    no_result: bool = Field(
        description="임계값을 통과한 검색 결과가 없으면 `true`입니다."
    )
    elapsed_ms: DenseElapsedMs = Field(
        description="임베딩 생성과 벡터 검색의 서버 측 구간별 실행 시간입니다."
    )
    results: list[DenseSearchResult] = Field(
        description="cosine distance 오름차순으로 정렬된 임계값 통과 결과입니다."
    )


class RrfConfig(BaseModel):
    k: int = Field(
        ge=1,
        le=1000,
        description="RRF 순위 완화 상수입니다.",
        examples=[60],
    )
    formula: Literal["1 / (k + rank)"] = Field(
        description="검색 방식별 RRF 기여도 계산식입니다."
    )
    ranking_unit: Literal["document"] = Field(
        description="RRF가 청크가 아니라 문서 단위로 결합됨을 나타냅니다."
    )


class HybridCandidateCounts(BaseModel):
    keyword: int = Field(
        ge=0,
        description="키워드 검색이 반환한 문서 후보 수입니다.",
    )
    dense_before_threshold: int = Field(
        ge=0,
        description="유사도 임계값 적용 전 dense 후보 수입니다.",
    )
    dense: int = Field(
        ge=0,
        description="유사도 임계값을 통과한 dense 후보 수입니다.",
    )
    union: int = Field(
        ge=0,
        description="두 검색 후보를 합친 고유 문서 수입니다.",
    )


class HybridElapsedMs(BaseModel):
    dense_encode: float = Field(ge=0, description="검색어 임베딩 생성 시간(ms)입니다.")
    keyword_search: float = Field(ge=0, description="키워드 검색 시간(ms)입니다.")
    dense_search: float = Field(ge=0, description="dense 검색 시간(ms)입니다.")
    fusion: float = Field(ge=0, description="RRF 결합과 정렬 시간(ms)입니다.")
    total: float = Field(ge=0, description="하이브리드 검색 전체 시간(ms)입니다.")


class HybridRanks(BaseModel):
    keyword: int | None = Field(
        ge=1,
        description="키워드 후보 목록 순위입니다. 해당 방식에서 미일치하면 `null`입니다.",
    )
    dense: int | None = Field(
        ge=1,
        description="dense 후보 목록 순위입니다. 해당 방식에서 미일치하면 `null`입니다.",
    )


class HybridContributions(BaseModel):
    keyword: float = Field(
        ge=0,
        description="키워드 순위가 최종 RRF 점수에 기여한 값입니다.",
    )
    dense: float = Field(
        ge=0,
        description="dense 순위가 최종 RRF 점수에 기여한 값입니다.",
    )


class KeywordRrfEvidence(BaseModel):
    rank: int = Field(ge=1, description="키워드 후보 목록 순위입니다.")
    contribution: float = Field(ge=0, description="키워드 RRF 기여도입니다.")
    chunk: SearchChunkResponse = Field(
        description="키워드 검색에서 이 문서를 대표한 청크입니다."
    )
    keyword_score: float = Field(description="대표 키워드 청크의 가중 점수입니다.")
    matches: KeywordMatchFlags = Field(
        description="대표 키워드 청크의 필드별 일치 근거입니다."
    )


class DenseRrfEvidence(BaseModel):
    rank: int = Field(ge=1, description="dense 후보 목록 순위입니다.")
    contribution: float = Field(ge=0, description="dense RRF 기여도입니다.")
    chunk: SearchChunkResponse = Field(
        description="dense 검색에서 이 문서를 대표한 청크입니다."
    )
    similarity: float = Field(
        ge=-1.0,
        le=1.0,
        description="대표 dense 청크의 cosine similarity입니다.",
    )
    cosine_distance: float = Field(
        description="대표 dense 청크의 cosine distance입니다."
    )


class HybridEvidence(BaseModel):
    keyword: KeywordRrfEvidence | None = Field(
        description="키워드 검색 근거입니다. 미일치하면 `null`입니다."
    )
    dense: DenseRrfEvidence | None = Field(
        description="dense 검색 근거입니다. 임계값 미달 또는 미일치이면 `null`입니다."
    )


class HybridSearchResult(SearchDocumentResult):
    representative_source: SearchMethod = Field(
        description=(
            "최종 응답의 `chunk`를 선택한 검색 방식입니다. 두 방식 모두 "
            "일치하면 더 높은 순위의 방식을 사용합니다."
        )
    )
    matched_by: list[SearchMethod] = Field(
        min_length=1,
        description="이 문서를 후보로 찾은 검색 방식 목록입니다.",
        examples=[["keyword", "dense"]],
    )
    rrf_score: float = Field(
        gt=0,
        description="검색 방식별 RRF 기여도를 합한 최종 정렬 점수입니다.",
    )
    ranks: HybridRanks = Field(
        description="검색 방식별 후보 목록에서의 순위입니다."
    )
    contributions: HybridContributions = Field(
        description="검색 방식별 최종 RRF 점수 기여도입니다."
    )
    evidence: HybridEvidence = Field(
        description="검색 방식별 대표 청크와 점수 산출 근거입니다."
    )


class HybridSearchResponse(BaseModel):
    query: str = Field(description="클라이언트가 전달한 원본 검색어입니다.")
    normalized_query: str = Field(
        description="NFKC 및 공백 정규화를 적용한 검색어입니다."
    )
    compact_query: str = Field(
        description="정규화된 검색어에서 모든 공백을 제거한 문자열입니다."
    )
    terms: list[str] = Field(
        description="정규화 검색어를 공백 기준으로 나눈 중복 없는 토큰입니다."
    )
    filters: AppliedSearchFilters = Field(
        description="서버가 정규화해 실제 적용한 검색 필터입니다."
    )
    rrf: RrfConfig = Field(description="이 요청에 적용된 RRF 결합 설정입니다.")
    limit: int = Field(ge=1, le=100, description="요청된 최대 최종 결과 수입니다.")
    candidate_limit: int = Field(
        ge=1,
        le=200,
        description="키워드와 dense 검색 각각에서 수집하는 최대 문서 후보 수입니다.",
    )
    similarity_threshold: float = Field(
        ge=-1.0,
        le=1.0,
        description="dense 후보에 적용된 최소 cosine similarity입니다.",
    )
    candidate_counts: HybridCandidateCounts = Field(
        description="검색 방식별 후보 수와 결합 전 고유 문서 수입니다."
    )
    result_count: int = Field(
        ge=0,
        description="실제로 반환된 최종 문서 수입니다.",
    )
    no_result: bool = Field(description="최종 검색 결과가 없으면 `true`입니다.")
    elapsed_ms: HybridElapsedMs = Field(
        description="하이브리드 검색의 서버 측 구간별 실행 시간입니다."
    )
    results: list[HybridSearchResult] = Field(
        description="RRF 점수 내림차순으로 정렬된 고유 문서 결과입니다."
    )


class SearchResultResponse(BaseModel):
    rank: int = Field(
        ge=1,
        description="1부터 시작하는 최종 검색 결과 순위입니다.",
        examples=[1],
    )
    document_id: int = Field(
        ge=1,
        description="Saver 검색 DB 내부 문서 식별자입니다.",
    )
    source_type: SourceType = Field(description="문서 원본 종류입니다.")
    source_id: int = Field(
        ge=1,
        description="원본 시스템에서 사용하는 문서 식별자입니다.",
    )
    title: str = Field(description="문서 제목입니다.")
    category: str | None = Field(description="문서 카테고리입니다.")
    author: str | None = Field(description="문서 작성자입니다.")
    published_at: date | None = Field(description="원본 문서 게시일입니다.")
    topics: list[str] = Field(description="문서에 연결된 주제 이름 목록입니다.")
    chunk: SearchChunkResponse = Field(description="최종 결과를 대표하는 청크입니다.")
    score: float = Field(
        gt=0,
        description=(
            "RRF 최종 점수입니다. 순위 결정용 상대값이며 검색어 간 절대 비교에는 "
            "적합하지 않습니다."
        ),
    )
    matched_by: list[SearchMethod] = Field(
        min_length=1,
        description="이 문서를 찾은 검색 방식 목록입니다.",
    )


class SearchResponse(BaseModel):
    query: str = Field(
        description=(
            "요청 검증 과정에서 NFKC 및 공백 정규화를 마친 검색어입니다. "
            "현재 `normalized_query`와 동일한 값입니다."
        )
    )
    normalized_query: str = Field(
        description="NFKC 및 공백 정규화를 적용한 실제 검색어입니다."
    )
    search_mode: Literal["hybrid"] = Field(
        default="hybrid",
        description="이 계약에서는 항상 `hybrid`입니다.",
    )
    similarity_threshold: float = Field(
        ge=-1.0,
        le=1.0,
        description="dense 후보에 적용된 최소 cosine similarity입니다.",
    )
    no_result: bool = Field(description="검색 결과가 없으면 `true`입니다.")
    result_count: int = Field(
        ge=0,
        description="`results` 배열 길이입니다.",
    )
    results: list[SearchResultResponse] = Field(
        description="RRF 점수 내림차순으로 정렬된 검색 결과입니다."
    )


class OverlapDocument(BaseModel):
    source_type: SourceType = Field(description="겹치는 문서의 원본 종류입니다.")
    source_id: int = Field(
        ge=1,
        description="겹치는 문서의 원본 시스템 식별자입니다.",
    )


class SearchOverlap(BaseModel):
    document_count: int = Field(
        ge=0,
        description="키워드와 dense 결과에 모두 포함된 고유 문서 수입니다.",
    )
    documents: list[OverlapDocument] = Field(
        description="두 방식에 공통으로 포함된 문서 식별자 목록입니다."
    )


class CompareElapsedMs(BaseModel):
    keyword: float = Field(ge=0, description="키워드 검색 시간(ms)입니다.")
    dense_encode: float = Field(ge=0, description="검색어 임베딩 생성 시간(ms)입니다.")
    dense_search: float = Field(ge=0, description="dense 검색 시간(ms)입니다.")


class KeywordResultSet(BaseModel):
    result_count: int = Field(ge=0, description="키워드 결과 수입니다.")
    results: list[KeywordSearchResult] = Field(
        description="키워드 점수 내림차순으로 정렬된 결과입니다."
    )


class DenseResultSet(BaseModel):
    candidate_count_before_threshold: int = Field(
        ge=0,
        description="유사도 임계값 적용 전 dense 후보 수입니다.",
    )
    result_count: int = Field(
        ge=0,
        description="유사도 임계값을 통과한 dense 결과 수입니다.",
    )
    results: list[DenseSearchResult] = Field(
        description="cosine distance 오름차순으로 정렬된 dense 결과입니다."
    )


class CompareSearchResponse(BaseModel):
    query: str = Field(description="클라이언트가 전달한 원본 검색어입니다.")
    normalized_query: str = Field(
        description="NFKC 및 공백 정규화를 적용한 검색어입니다."
    )
    compact_query: str = Field(
        description="정규화된 검색어에서 공백을 제거한 문자열입니다."
    )
    terms: list[str] = Field(description="중복을 제거한 검색어 토큰입니다.")
    filters: AppliedSearchFilters = Field(
        description="두 검색 방식에 공통으로 적용한 검색 필터입니다."
    )
    limit: int = Field(ge=1, le=50, description="검색 방식별 최대 결과 수입니다.")
    dedupe_documents: bool = Field(
        description="각 검색 방식에서 문서 중복을 제거하는지 여부입니다."
    )
    similarity_threshold: float = Field(
        ge=-1.0,
        le=1.0,
        description="dense 결과에 적용된 최소 cosine similarity입니다.",
    )
    overlap: SearchOverlap = Field(
        description="키워드와 dense 결과에 공통으로 포함된 문서입니다."
    )
    elapsed_ms: CompareElapsedMs = Field(
        description="검색 방식별 서버 측 실행 시간입니다."
    )
    keyword: KeywordResultSet = Field(
        description="PGroonga 키워드 검색 결과 묶음입니다."
    )
    dense: DenseResultSet = Field(
        description="pgvector 검색 및 임계값 적용 결과 묶음입니다."
    )


OPENAPI_TAGS = [
    {
        "name": "system",
        "description": (
            "프로세스 생존 여부와 검색 데이터·임베딩 모델의 준비 상태를 "
            "확인하는 endpoint입니다."
        ),
    },
    {
        "name": "search",
        "description": (
            "PGroonga 키워드 검색, pgvector 의미 검색, RRF 하이브리드 검색을 "
            "제공합니다. frontend의 일반 검색 화면은 `POST /search/work` 계약을 "
            "우선 사용하고, GET endpoint는 검색 튜닝·분석 기능에 사용합니다."
        ),
    },
]

VALIDATION_ERROR_RESPONSES = {
    422: {
        "model": ValidationErrorResponse,
        "description": (
            "요청 본문·쿼리 파라미터가 스키마 제약을 위반했거나 파라미터 조합이 "
            "유효하지 않습니다."
        ),
        "content": {
            "application/json": {
                "examples": {
                    "field_error": {
                        "summary": "필드 값 범위 오류",
                        "value": {
                            "detail": [
                                {
                                    "loc": ["query", "limit"],
                                    "msg": (
                                        "Input should be less than or equal to 100"
                                    ),
                                    "type": "less_than_equal",
                                    "input": "101",
                                }
                            ]
                        },
                    },
                    "cross_field_error": {
                        "summary": "파라미터 조합 오류",
                        "value": {
                            "detail": (
                                "candidate_limit은 limit보다 크거나 같아야 합니다."
                            )
                        },
                    },
                }
            }
        },
    }
}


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
    summary="Saver 서비스의 문서 검색 API",
    version="0.2.0",
    description=(
        "Saver frontend가 블로그와 외대학보 문서를 검색할 때 사용하는 "
        "API입니다.\n\n"
        "## 검색 방식\n\n"
        "- **keyword**: PGroonga 필드별 일치와 서버 가중 점수를 사용합니다.\n"
        "- **dense**: 질의 임베딩과 저장 청크 사이의 cosine similarity를 "
        "사용합니다.\n"
        "- **hybrid**: keyword와 dense 문서 순위를 Reciprocal Rank Fusion"
        "(RRF)으로 결합합니다.\n\n"
        "일반 사용자 검색 화면은 간결하고 안정적인 계약인 "
        "`POST /search/work`를 사용하세요. `/search/keyword`, "
        "`/search/dense`, `/search/hybrid`, `/search/compare`는 검색 분석과 "
        "튜닝에 필요한 상세 정보를 반환합니다.\n\n"
        "모든 시간 값의 단위는 밀리초(ms)이며, 날짜 문자열은 ISO 8601 "
        "`YYYY-MM-DD` 형식입니다."
    ),
    openapi_tags=OPENAPI_TAGS,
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


@app.get(
    "/health",
    tags=["system"],
    response_model=HealthResponse,
    operation_id="health",
    summary="API 프로세스 상태 확인",
    description=(
        "API 프로세스가 HTTP 요청을 처리할 수 있는지 확인하는 가벼운 liveness "
        "endpoint입니다. DB 레코드와 임베딩 모델 상태는 `/search/status`를 "
        "사용하세요."
    ),
    responses={200: {"description": "API 프로세스가 정상 동작 중입니다."}},
)
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get(
    "/search/status",
    tags=["system"],
    response_model=SearchStatusResponse,
    operation_id="getSearchStatus",
    summary="검색 시스템 준비 상태 확인",
    description=(
        "검색 DB의 문서·청크·임베딩 수와 현재 로드된 임베딩 모델 설정을 "
        "반환합니다. `document_chunks`와 `embedded_chunks`가 다르면 일부 "
        "청크는 dense 검색 대상에서 제외됩니다."
    ),
    responses={200: {"description": "검색 데이터 및 모델 상태 조회 성공"}},
)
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


@app.get(
    "/search/keyword",
    tags=["search"],
    response_model=KeywordSearchResponse,
    operation_id="searchKeyword",
    summary="PGroonga 키워드 검색",
    description=(
        "제목, 섹션 경로, 본문, 공백 제거 문자열을 PGroonga로 검색합니다. "
        "응답에는 필드별 일치 여부, PGroonga 원시 점수, 서버의 가중 키워드 "
        "점수가 포함됩니다.\n\n"
        "`dedupe_documents=false`이면 한 문서의 여러 청크가 각각 결과로 "
        "나올 수 있습니다. 문서 카드 목록을 만들 때는 `true`를 권장합니다."
    ),
    responses={
        200: {"description": "키워드 검색 성공"},
        **VALIDATION_ERROR_RESPONSES,
    },
)
async def keyword_search(
    request: Request,
    q: str = Query(
        ...,
        min_length=1,
        description=(
            "검색할 문자열입니다. NFKC와 공백 정규화 후 검색하며, 공백만 있는 "
            "값은 422를 반환합니다."
        ),
        examples=["도서관 이용 시간"],
    ),
    source_type: SourceType | None = Query(
        None,
        description=(
            "문서 원본 종류 정확 일치 필터입니다. 생략하면 모든 원본을 검색합니다."
        ),
    ),
    category: str | None = Query(
        None,
        description=(
            "문서 카테고리 정확 일치 필터입니다. 앞뒤 공백은 제거되며 빈 값은 "
            "필터를 적용하지 않습니다."
        ),
        examples=["기획"],
    ),
    topic: str | None = Query(
        None,
        description=(
            "문서 주제 정확 일치 필터입니다. 앞뒤 공백은 제거되며 빈 값은 "
            "필터를 적용하지 않습니다."
        ),
        examples=["학생생활"],
    ),
    limit: int = Query(
        DEFAULT_LIMIT,
        ge=1,
        le=100,
        description="반환할 최대 청크 또는 문서 수입니다.",
    ),
    excerpt_chars: int = Query(
        DEFAULT_EXCERPT_CHARS,
        ge=80,
        le=2000,
        description="각 결과 미리보기의 최대 문자 수입니다.",
    ),
    dedupe_documents: bool = Query(
        False,
        description=(
            "문서별 결과를 하나로 제한할지 여부입니다. `true`이면 최고 점수 "
            "청크만 대표 청크로 반환합니다."
        ),
    ),
    candidate_multiplier: int = Query(
        DEFAULT_CANDIDATE_MULTIPLIER,
        ge=1,
        le=50,
        description=(
            "문서 중복 제거 전에 수집할 청크 후보 배수입니다. "
            "`dedupe_documents=false`이면 결과에 영향을 주지 않습니다."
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
    operation_id="searchDense",
    summary="pgvector 의미 검색",
    description=(
        "검색어를 현재 임베딩 모델로 벡터화한 뒤 pgvector cosine distance로 "
        "가까운 청크를 찾습니다. DB 후보를 조회한 후 서버 설정의 "
        "`similarity_threshold`보다 낮은 결과를 제거합니다.\n\n"
        "일반적으로 `allow_any_model=false`를 사용해야 합니다. 다른 모델로 "
        "생성된 벡터는 차원이 같더라도 의미 공간이 달라 점수를 비교할 수 없을 "
        "수 있습니다."
    ),
    responses={
        200: {"description": "dense 검색 성공"},
        **VALIDATION_ERROR_RESPONSES,
    },
)
async def dense_search(
    request: Request,
    q: str = Query(
        ...,
        min_length=1,
        description=(
            "의미적으로 검색할 자연어 문자열입니다. NFKC와 공백 정규화 후 "
            "임베딩합니다."
        ),
        examples=["조별 과제를 할 공간이 필요해"],
    ),
    source_type: SourceType | None = Query(
        None,
        description=(
            "문서 원본 종류 정확 일치 필터입니다. 생략하면 모든 원본을 검색합니다."
        ),
    ),
    category: str | None = Query(
        None,
        description="문서 카테고리 정확 일치 필터입니다.",
        examples=["기획"],
    ),
    topic: str | None = Query(
        None,
        description="문서 주제 정확 일치 필터입니다.",
        examples=["학생생활"],
    ),
    limit: int = Query(
        DEFAULT_LIMIT,
        ge=1,
        le=100,
        description=(
            "DB에서 조회하고 임계값 적용 후 반환할 최대 청크 또는 문서 수입니다."
        ),
    ),
    excerpt_chars: int = Query(
        DEFAULT_EXCERPT_CHARS,
        ge=80,
        le=2000,
        description="각 결과 미리보기의 최대 문자 수입니다.",
    ),
    dedupe_documents: bool = Query(
        False,
        description=(
            "문서별 결과를 하나로 제한할지 여부입니다. `true`이면 cosine "
            "distance가 가장 작은 청크만 반환합니다."
        ),
    ),
    candidate_multiplier: int = Query(
        DEFAULT_CANDIDATE_MULTIPLIER,
        ge=1,
        le=50,
        description=(
            "문서 중복 제거 전에 수집할 벡터 후보 배수입니다. "
            "`dedupe_documents=false`이면 결과에 영향을 주지 않습니다."
        ),
    ),
    allow_any_model: bool = Query(
        False,
        description=(
            "`false`이면 현재 쿼리 모델과 동일한 `embedding_model`의 청크만 "
            "검색합니다. 모델 마이그레이션 진단 외에는 `false`를 권장합니다."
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


@app.get(
    "/search/hybrid",
    tags=["search"],
    response_model=HybridSearchResponse,
    operation_id="searchHybrid",
    summary="RRF 하이브리드 검색",
    description=(
        "PGroonga 키워드 순위와 pgvector dense 순위를 문서 단위 RRF로 "
        "결합합니다. 각 검색 방식에서 `candidate_limit`개 문서를 수집하며, "
        "dense 후보에는 서버의 cosine similarity 임계값을 적용합니다.\n\n"
        "최종 `rrf_score`는 `1 / (k + rank)` 기여도의 합입니다. 점수는 같은 "
        "요청 안에서 정렬할 때만 사용하고, 퍼센트나 신뢰도로 표시하지 마세요. "
        "`evidence`에는 검색 방식별 대표 청크와 점수 근거가 들어 있습니다."
    ),
    responses={
        200: {"description": "하이브리드 검색 성공"},
        **VALIDATION_ERROR_RESPONSES,
    },
)
async def hybrid_search(
    request: Request,
    q: str = Query(
        ...,
        min_length=1,
        description="키워드 및 의미 검색에 함께 사용할 검색 문자열입니다.",
        examples=["팀플할 장소가 부족함"],
    ),
    source_type: SourceType | None = Query(
        None,
        description=(
            "문서 원본 종류 정확 일치 필터입니다. 생략하면 모든 원본을 검색합니다."
        ),
    ),
    category: str | None = Query(
        None,
        description="문서 카테고리 정확 일치 필터입니다.",
        examples=["기획"],
    ),
    topic: str | None = Query(
        None,
        description="문서 주제 정확 일치 필터입니다.",
        examples=["학생생활"],
    ),
    limit: int = Query(
        DEFAULT_LIMIT,
        ge=1,
        le=100,
        description="RRF 결합 후 반환할 최대 고유 문서 수입니다.",
    ),
    candidate_limit: int = Query(
        DEFAULT_HYBRID_CANDIDATE_LIMIT,
        ge=1,
        le=200,
        description=(
            "키워드와 dense 검색 각각에서 RRF 결합 전에 수집할 최대 문서 "
            "수입니다. 반드시 `limit` 이상이어야 합니다."
        ),
    ),
    rrf_k: int = Query(
        DEFAULT_RRF_K,
        ge=1,
        le=1000,
        description=(
            "RRF 공식 `1 / (k + rank)`의 완화 상수입니다. 값이 클수록 상위와 "
            "하위 후보 사이의 점수 차이가 작아집니다."
        ),
    ),
    excerpt_chars: int = Query(
        DEFAULT_EXCERPT_CHARS,
        ge=80,
        le=2000,
        description="대표 청크 미리보기의 최대 문자 수입니다.",
    ),
    candidate_multiplier: int = Query(
        DEFAULT_CANDIDATE_MULTIPLIER,
        ge=1,
        le=50,
        description=(
            "검색 방식별 문서 중복 제거 전에 수집할 청크 후보 배수입니다."
        ),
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
    operation_id="searchWork",
    summary="frontend용 Saver 검색",
    description=(
        "Saver frontend 검색 화면을 위한 기본 계약입니다. 요청 본문은 검색어 "
        "하나만 받고, 서버 기본값으로 문서 단위 RRF 하이브리드 검색을 "
        "수행합니다.\n\n"
        "현재 적용되는 기본값은 최종 결과 10건, 검색 방식별 후보 50건, "
        "`rrf_k=60`, 미리보기 500자입니다. 응답은 분석용 endpoint보다 "
        "간결하며 `rank`, `score`, `matched_by`, 대표 `chunk`를 제공합니다.\n\n"
        "`no_result=true`이면 정상적인 빈 검색 결과이므로 오류 화면 대신 빈 "
        "상태 UI를 표시하세요. `score`는 RRF 상대 점수이며 퍼센트로 변환하면 "
        "안 됩니다."
    ),
    responses={
        200: {"description": "frontend용 하이브리드 검색 성공"},
        **VALIDATION_ERROR_RESPONSES,
    },
)
async def search_work(
    request: Request,
    search_request: SearchRequest = Body(
        ...,
        openapi_examples={
            "natural_language": {
                "summary": "자연어 요구사항 검색",
                "value": {"query": "팀플할 장소가 부족함"},
            },
            "keyword": {
                "summary": "짧은 키워드 검색",
                "value": {"query": "도서관"},
            },
            "normalized": {
                "summary": "공백과 호환 문자가 정규화되는 요청",
                "description": (
                    "연속 공백과 전각 문자는 서버에서 NFKC 및 단일 공백으로 "
                    "정규화됩니다."
                ),
                "value": {"query": "  도서관   이용 시간  "},
            },
        },
    ),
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


@app.get(
    "/search/compare",
    tags=["search"],
    response_model=CompareSearchResponse,
    operation_id="compareSearch",
    summary="키워드·dense 결과 비교",
    description=(
        "동일한 검색어와 필터로 keyword와 dense 검색을 각각 실행하고 두 결과 "
        "목록 및 공통 문서를 나란히 반환합니다. RRF 결합은 수행하지 않습니다. "
        "검색 품질 분석, 임계값 조정, 회귀 평가용 endpoint입니다."
    ),
    responses={
        200: {"description": "키워드·dense 검색 비교 성공"},
        **VALIDATION_ERROR_RESPONSES,
    },
)
async def compare_search(
    request: Request,
    q: str = Query(
        ...,
        min_length=1,
        description="두 검색 방식에 동일하게 적용할 검색 문자열입니다.",
        examples=["도서관 이용 시간"],
    ),
    source_type: SourceType | None = Query(
        None,
        description=(
            "문서 원본 종류 정확 일치 필터입니다. 생략하면 모든 원본을 검색합니다."
        ),
    ),
    category: str | None = Query(
        None,
        description="문서 카테고리 정확 일치 필터입니다.",
        examples=["기획"],
    ),
    topic: str | None = Query(
        None,
        description="문서 주제 정확 일치 필터입니다.",
        examples=["학생생활"],
    ),
    limit: int = Query(
        5,
        ge=1,
        le=50,
        description="keyword와 dense 각각에서 반환할 최대 결과 수입니다.",
    ),
    excerpt_chars: int = Query(
        DEFAULT_EXCERPT_CHARS,
        ge=80,
        le=2000,
        description="각 결과 미리보기의 최대 문자 수입니다.",
    ),
    dedupe_documents: bool = Query(
        True,
        description=(
            "각 검색 방식에서 문서별 최고 순위 청크만 유지할지 여부입니다."
        ),
    ),
    candidate_multiplier: int = Query(
        DEFAULT_CANDIDATE_MULTIPLIER,
        ge=1,
        le=50,
        description=(
            "문서 중복 제거 전에 수집할 청크 후보 배수입니다. "
            "`dedupe_documents=false`이면 결과에 영향을 주지 않습니다."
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
