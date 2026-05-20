"""Multi-document RAG pipeline — BM25 retrieval + no embedding model download.

BM25 is deliberately chosen over dense retrieval for financial documents:
invoice numbers, amounts, and vendor names are exact keyword matches,
not semantic concepts — BM25 outperforms embeddings here with zero cold-start cost.
"""

from __future__ import annotations
import json
import uuid
from dataclasses import dataclass, field
from typing import Optional

from langchain_community.retrievers import BM25Retriever
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


_RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a financial document assistant with access to a library of documents.
Answer the question using ONLY the provided document excerpts.
When comparing across documents, explicitly reference each document by filename.
If the answer is not in the excerpts, say so clearly — do not guess.

Document excerpts:
{context}"""),
    ("human", "{question}"),
])


@dataclass
class DocumentRecord:
    doc_id: str
    filename: str
    n_pages: int


@dataclass
class RAGStore:
    """In-memory multi-document store with BM25 keyword retrieval."""

    _documents: list[DocumentRecord] = field(default_factory=list)
    _chunks: list[Document] = field(default_factory=list)
    _retriever: Optional[BM25Retriever] = field(default=None, repr=False)

    def add_document(self, filename: str, pages: list[dict], doc_id: str | None = None) -> dict:
        """
        Index all pages of a document into the BM25 store.

        Each page dict must have keys: 'entities' (dict), 'ocr_text' (str).
        Returns {doc_id, filename, chunks_indexed}.
        """
        doc_id = doc_id or str(uuid.uuid4())
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

        new_chunks: list[Document] = []
        for page_idx, page in enumerate(pages):
            entities = {
                k: v for k, v in page.get("entities", {}).items()
                if v is not None and v != []
            }
            entity_block = "Extracted fields:\n" + json.dumps(entities, indent=2)
            ocr_text = page.get("ocr_text", "").strip()
            combined = f"{entity_block}\n\n{ocr_text}" if ocr_text else entity_block

            page_chunks = splitter.create_documents(
                [combined],
                metadatas=[{
                    "doc_id": doc_id,
                    "filename": filename,
                    "page": page_idx + 1,
                }],
            )
            new_chunks.extend(page_chunks)

        self._chunks.extend(new_chunks)
        # Rebuild retriever from all accumulated chunks
        self._retriever = BM25Retriever.from_documents(self._chunks)

        self._documents.append(DocumentRecord(doc_id=doc_id, filename=filename, n_pages=len(pages)))
        return {"doc_id": doc_id, "filename": filename, "chunks_indexed": len(new_chunks)}

    def query(self, question: str, llm: BaseChatModel, k: int = 4) -> dict:
        """Retrieve top-k chunks via BM25, answer with LLM, return sources."""
        if self._retriever is None or not self._documents:
            return {
                "answer": "No documents in the library yet. Add documents first.",
                "sources": [],
            }

        self._retriever.k = k
        source_docs = self._retriever.invoke(question)

        def _format_docs(docs: list[Document]) -> str:
            parts = []
            for doc in docs:
                meta = doc.metadata
                parts.append(f"[{meta['filename']} — Page {meta['page']}]\n{doc.page_content}")
            return "\n\n---\n\n".join(parts)

        context = _format_docs(source_docs)
        chain = _RAG_PROMPT | llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})

        seen: set[tuple] = set()
        sources: list[dict] = []
        for doc in source_docs:
            key = (doc.metadata["filename"], doc.metadata["page"])
            if key not in seen:
                seen.add(key)
                sources.append({"filename": doc.metadata["filename"], "page": doc.metadata["page"]})

        return {"answer": answer, "sources": sources}

    def list_documents(self) -> list[dict]:
        return [
            {"doc_id": d.doc_id, "filename": d.filename, "pages": d.n_pages}
            for d in self._documents
        ]

    def clear(self) -> None:
        self._documents = []
        self._chunks = []
        self._retriever = None


_store = RAGStore()


def get_rag_store() -> RAGStore:
    return _store
