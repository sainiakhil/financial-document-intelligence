"""FastAPI backend for Financial Document Intelligence."""

from __future__ import annotations
import json
import os
import sys

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pipeline.extraction import DocumentEntities, extract_entities
from pipeline.ingestion import load_document_from_bytes
from pipeline.ocr import run_ocr_on_pages
from pipeline.rag import get_rag_store

from .models import (
    ExtractionResponse,
    HealthResponse,
    PageResult,
    QARequest,
    QAResponse,
    RAGAddRequest,
    RAGAddResponse,
    RAGDocumentEntry,
    RAGQueryRequest,
    RAGQueryResponse,
)

app = FastAPI(
    title="Financial Document Intelligence API",
    description="Extract structured entities from invoices, receipts, and bank statements.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "eval", "results.json")
_DEFAULT_REPO = os.getenv("HF_MODEL_REPO", "Akky3/layoutlmv3-cord-financial")


@app.get("/health", response_model=HealthResponse, tags=["Meta"])
def health():
    return HealthResponse(status="ok")

@app.get("/", tags=["Meta"])
def root():
    return {"message": "Welcome to the Financial Document Intelligence API"}

@app.post("/extract", response_model=ExtractionResponse, tags=["Extraction"])
async def extract(
    file: UploadFile = File(..., description="PDF or image (jpg/png/tiff)"),
    use_ml: bool = Query(True, description="Use LayoutLMv3 ML model; False falls back to rule-based"),
    ml_repo: str = Query(_DEFAULT_REPO, description="HuggingFace repo ID of fine-tuned model"),
):
    """
    Extract structured entities from a financial document.

    Returns per-page entities including vendor name, amounts, line items,
    the extraction method used, and per-page latency.
    """
    file_bytes = await file.read()

    try:
        pages = load_document_from_bytes(file_bytes, file.filename or "upload")
    except ValueError as e:
        raise HTTPException(status_code=415, detail=str(e))

    ocr_results = run_ocr_on_pages(pages)

    page_results: list[PageResult] = []
    for i, (page, ocr) in enumerate(zip(pages, ocr_results), 1):
        result = extract_entities(
            ocr_result=ocr,
            image=page if use_ml else None,
            ml_repo=ml_repo if use_ml else None,
        )
        page_results.append(PageResult(
            page=i,
            entities=result.entities.to_dict(),
            method=result.method,
            latency_ms=round(result.latency_ms, 2),
            ocr_text=ocr.full_text,
        ))

    return ExtractionResponse(
        filename=file.filename or "upload",
        total_pages=len(pages),
        pages=page_results,
    )


@app.post("/ask", response_model=QAResponse, tags=["QA"])
def ask(request: QARequest):
    """
    Answer a natural language question over previously extracted entities.

    Pass the `entities` list from the `/extract` response directly.
    Requires a Groq API key (free at console.groq.com).
    """
    try:
        from langchain_groq import ChatGroq
    except ImportError:
        raise HTTPException(status_code=500, detail="langchain-groq not installed.")

    from pipeline.qa import answer_question

    llm = ChatGroq(model="llama-3.1-8b-instant", api_key=request.groq_api_key, temperature=0)

    entities_list: list[DocumentEntities] = []
    for raw in request.entities:
        # Accept both page objects {"entities": {...}, "method": ...} from /extract
        # and bare entity dicts {"vendor_name": ..., "total_amount": ...}
        entity_data = raw.get("entities", raw)
        ent = DocumentEntities(
            vendor_name=entity_data.get("vendor_name"),
            invoice_number=entity_data.get("invoice_number"),
            invoice_date=entity_data.get("invoice_date"),
            subtotal=entity_data.get("subtotal"),
            discount=entity_data.get("discount"),
            tax_amount=entity_data.get("tax_amount"),
            total_amount=entity_data.get("total_amount"),
            total_qty=entity_data.get("total_qty"),
            gstin=entity_data.get("gstin"),
            line_items=entity_data.get("line_items", []),
        )
        entities_list.append(ent)

    try:
        result = answer_question(request.question, entities_list, llm)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")

    return QAResponse(answer=result.answer, source_fields=result.source_fields)


@app.get("/metrics", tags=["Meta"])
def metrics():
    """Return field-level precision/recall/F1 benchmark results from the eval harness."""
    if not os.path.exists(_RESULTS_PATH):
        raise HTTPException(
            status_code=404,
            detail="Eval results not found. Run notebooks/03_eval_harness.ipynb first.",
        )
    with open(_RESULTS_PATH) as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# RAG endpoints
# --------------------------------------------------------------------------- #

@app.post("/rag/add", response_model=RAGAddResponse, tags=["RAG"])
def rag_add(request: RAGAddRequest):
    """
    Add an extracted document to the multi-document vector store.

    Pass the 'pages' array from the /extract response directly.
    The document is chunked, embedded, and indexed into FAISS.
    """
    store = get_rag_store()
    pages = [
        {
            "entities": p.get("entities", {}),
            "ocr_text": p.get("ocr_text", ""),
        }
        for p in request.pages
    ]
    result = store.add_document(
        filename=request.filename,
        pages=pages,
        doc_id=request.doc_id,
    )
    return RAGAddResponse(**result)


@app.post("/rag/query", response_model=RAGQueryResponse, tags=["RAG"])
def rag_query(request: RAGQueryRequest):
    """
    Answer a question across all documents in the vector store.

    Retrieves the top-k relevant chunks via semantic search,
    then generates an answer with source citations.
    """
    try:
        from langchain_groq import ChatGroq
    except ImportError:
        raise HTTPException(status_code=500, detail="langchain-groq not installed.")

    store = get_rag_store()
    llm = ChatGroq(model="llama-3.1-8b-instant", api_key=request.groq_api_key, temperature=0)

    try:
        result = store.query(request.question, llm, k=request.k)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"RAG query failed: {e}")

    return RAGQueryResponse(**result)


@app.get("/rag/documents", response_model=list[RAGDocumentEntry], tags=["RAG"])
def rag_list_documents():
    """List all documents currently indexed in the vector store."""
    return get_rag_store().list_documents()


@app.delete("/rag/clear", tags=["RAG"])
def rag_clear():
    """Clear all documents and reset the vector store."""
    get_rag_store().clear()
    return {"status": "cleared", "message": "Vector store has been reset."}
