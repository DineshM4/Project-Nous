"""Request and response contracts shared by the HTTP endpoints."""

from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from ingestion.contracts import (CollectionModel, Contract, Digest, EncoderKey, PaperLocation,
                                 Preset, PrivateLocation, RecordLocation, Text)
from ingestion.library import DEFAULT_MODEL

from .. import answers, retrieval, rewriting
from ..context import (DEFAULT_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS, MIN_CONTEXT_TOKENS,
                       Expansion, SearchContext)

BundleAlias = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


class HealthQuery(Contract):
    bundle_alias: BundleAlias | None = None


class SearchRequest(Contract):
    generate: bool = Field(default=False, strict=True)
    bundle_alias: BundleAlias
    expected_bundle_id: Digest | None = None
    query: rewriting.Question
    rewrite: bool = Field(default=False, strict=True)
    reuse: rewriting.Rewrite | None = Field(default=None, exclude=True)
    document_ids: list[Annotated[Text, Field(max_length=256)]] | None = Field(
        default=None, min_length=1, max_length=retrieval.MAX_DOCUMENTS)
    mode: Literal["lexical", "dense", "hybrid"] = "lexical"
    dense_backend: Literal["qdrant", "qdrant-exact"] | None = None
    component_depth: int | None = Field(default=None, strict=True, ge=1, le=retrieval.MAX_DEPTH)
    rrf_constant: int | None = Field(default=None, strict=True, ge=1, le=retrieval.MAX_RRF_CONSTANT)
    rerank: bool = Field(default=False, strict=True)
    k: int = Field(default=retrieval.DEFAULT_TOP_K, strict=True, ge=1, le=retrieval.MAX_TOP_K)
    expansion: Expansion = "flat"
    mmr_relevance: retrieval.MMRRelevance = "cosine"
    mmr_pool: int | None = Field(default=None, strict=True, ge=2, le=retrieval.MIN_RERANK_POOL)
    mmr_lambda: float | None = Field(default=None, strict=True, ge=0, le=1)
    context_tokens: int = Field(default=DEFAULT_CONTEXT_TOKENS, strict=True, ge=MIN_CONTEXT_TOKENS, le=MAX_CONTEXT_TOKENS)


class SearchHit(Contract):
    rank: int
    score: float
    passage_id: str
    document_id: str
    dataset_id: str
    text: str
    content_sha256: Digest
    locator: Annotated[PaperLocation | PrivateLocation | RecordLocation, Field(discriminator="kind")]
    attribution: str | dict
    license: str | dict
    reuse: str
    title: str | None = None


class BranchHit(Contract):
    passage_id: str
    rank: int
    score: float
    contribution: float | None


class QdrantTrace(Contract):
    collection: str
    exact: bool
    ef: int | None


class RankMovement(Contract):
    passage_id: str
    before_rank: int
    after_rank: int
    displacement: int
    retrieval_score: float
    score: float


class RerankTrace(Contract):
    key: str
    model: str
    revision: str
    snapshot_sha256: Digest
    max_wordpieces: int
    activation: Literal["identity"]
    device: str
    batch_size: int
    pool_size: int
    movements: list[RankMovement]


class SearchResult(Contract):
    rewrite: rewriting.Rewrite
    answer: answers.Answer | None
    mmr: list[str] | None
    reranker: RerankTrace | None
    qdrant: QdrantTrace | None
    branches: dict[str, list[BranchHit]]
    timings_ms: dict[str, float]
    encoder: dict | None
    query_truncated: bool
    request_id: str
    bundle_id: Digest
    dataset_id: str
    config: SearchRequest
    results: list[SearchHit]
    context: SearchContext
    retrieval_ms: float
    packing_ms: float


class CreateRequest(Contract):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    model: CollectionModel = DEFAULT_MODEL
    chunk_profile: EncoderKey | None = None
    preset: Preset = "structure"


class ArxivRequest(Contract):
    arxiv: Annotated[str, StringConstraints(min_length=1, max_length=256)]


class BuildRequest(Contract):
    model: CollectionModel | None = None
    chunk_profile: EncoderKey | None = None
    preset: Preset | None = None
