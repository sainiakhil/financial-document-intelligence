"""Pydantic request / response models for the extraction API."""

from __future__ import annotations
from pydantic import BaseModel, Field


class PageResult(BaseModel):
    page: int
    entities: dict
    method: str = Field(description="'ml' or 'baseline'")
    latency_ms: float
    ocr_text: str


class ExtractionResponse(BaseModel):
    filename: str
    total_pages: int
    pages: list[PageResult]


class QARequest(BaseModel):
    question: str
    entities: list[dict] = Field(
        description="Paste the 'pages' array from /extract response directly here"
    )
    groq_api_key: str


class QAResponse(BaseModel):
    answer: str
    source_fields: list[str]


class HealthResponse(BaseModel):
    status: str
    version: str = "1.0.0"


# --- RAG models ---

class RAGAddRequest(BaseModel):
    filename: str
    pages: list[dict] = Field(
        description="The 'pages' array from the /extract response"
    )
    doc_id: str | None = Field(None, description="Optional custom ID; auto-generated if omitted")


class RAGAddResponse(BaseModel):
    doc_id: str
    filename: str
    chunks_indexed: int


class RAGQueryRequest(BaseModel):
    question: str
    groq_api_key: str
    k: int = Field(4, description="Number of chunks to retrieve", ge=1, le=20)


class RAGQueryResponse(BaseModel):
    answer: str
    sources: list[dict]


class RAGDocumentEntry(BaseModel):
    doc_id: str
    filename: str
    pages: int
