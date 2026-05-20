import hashlib
import os

import requests
import streamlit as st
from dotenv import load_dotenv

from pipeline.ingestion import load_document_from_bytes

load_dotenv()

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Financial Doc Intelligence", layout="wide")
st.title("Financial Document Intelligence")
st.caption("Upload an invoice, receipt, or bank statement to extract structured data.")

# --- Sidebar ---
with st.sidebar:
    st.header("Settings")

    api_url = st.text_input("API URL", value=API_URL)

    try:
        health = requests.get(f"{api_url}/health", timeout=3).json()
        st.success(f"API connected — v{health.get('version', '?')}")
    except Exception:
        st.error("API not reachable. Run: `uvicorn api.main:app --reload`")

    st.divider()

    ml_repo = st.text_input(
        "HuggingFace model repo",
        value=os.getenv("HF_MODEL_REPO", "Akky3/layoutlmv3-cord-financial"),
    )
    use_ml = st.toggle("Use ML extraction (LayoutLMv3)", value=True)
    st.caption("Toggle off to use rule-based baseline.")

    st.divider()
    st.markdown("**Baseline Macro F1:** 0.6715 → **ML Macro F1:** 0.7566")

    st.header("QA / RAG Settings")
    groq_key = st.text_input(
        "Groq API key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
    )
    st.caption("Free tier at console.groq.com")

# =========================================================================== #
# Tab layout
# =========================================================================== #
tab_extract, tab_rag = st.tabs(["Extract Document", "Document Library (RAG)"])

# =========================================================================== #
# Tab 1 — Extract
# =========================================================================== #
with tab_extract:
    uploaded = st.file_uploader(
        "Upload document (PDF or image)",
        type=["pdf", "jpg", "jpeg", "png", "tiff"],
        key="uploader",
    )

    if uploaded:
        file_bytes = uploaded.read()
        file_hash = hashlib.md5(file_bytes).hexdigest()
        cache_key = f"{file_hash}_{use_ml}_{ml_repo}"

        if st.session_state.get("cache_key") != cache_key:
            with st.spinner("Calling /extract API..."):
                try:
                    resp = requests.post(
                        f"{api_url}/extract",
                        files={"file": (uploaded.name, file_bytes, "application/octet-stream")},
                        params={"use_ml": use_ml, "ml_repo": ml_repo},
                        timeout=300,
                    )
                    resp.raise_for_status()
                    extraction = resp.json()
                except requests.exceptions.HTTPError as e:
                    try:
                        detail = resp.json().get("detail", resp.text)
                    except Exception:
                        detail = resp.text or str(e)
                    st.error(f"API error {resp.status_code}: {detail}")
                    st.stop()
                except Exception as e:
                    st.error(f"Could not reach API: {e}")
                    st.stop()

            pages = load_document_from_bytes(file_bytes, uploaded.name)
            st.session_state["cache_key"] = cache_key
            st.session_state["extraction"] = extraction
            st.session_state["pages"] = pages
            st.session_state["current_filename"] = uploaded.name

        extraction = st.session_state["extraction"]
        pages = st.session_state["pages"]
        api_pages = extraction["pages"]

        st.success(f"Processed {extraction['total_pages']} page(s).")

        # --- Add to Library button ---
        col_status, col_btn = st.columns([3, 1])
        with col_btn:
            if groq_key and st.button("Add to Library", type="primary"):
                with st.spinner("Indexing into vector store..."):
                    try:
                        resp = requests.post(
                            f"{api_url}/rag/add",
                            json={
                                "filename": st.session_state["current_filename"],
                                "pages": api_pages,
                            },
                            timeout=60,
                        )
                        resp.raise_for_status()
                        result = resp.json()
                        st.success(
                            f"Added to library — {result['chunks_indexed']} chunks indexed."
                        )
                    except Exception as e:
                        st.error(f"Failed to add to library: {e}")

        # --- Per-page results ---
        for page_data in api_pages:
            idx = page_data["page"] - 1
            st.divider()
            st.subheader(f"Page {page_data['page']}")

            col_img, col_entities = st.columns([1, 1])

            with col_img:
                if idx < len(pages):
                    st.image(pages[idx], caption="Document preview", use_container_width=True)

            with col_entities:
                badge = "ML (LayoutLMv3)" if page_data["method"] == "ml" else "Rule-based baseline"
                st.markdown(f"**Extraction method:** {badge}")
                st.caption(f"Latency: {page_data['latency_ms']:.0f} ms")

                st.subheader("Extracted Entities")
                for field_name, value in page_data["entities"].items():
                    if field_name == "line_items":
                        if value:
                            st.markdown(f"**line_items** ({len(value)} items)")
                            for item in value:
                                parts = " | ".join(f"{k}: {v}" for k, v in item.items())
                                st.markdown(f"  - {parts}")
                    elif value is not None:
                        st.markdown(f"**{field_name}:** `{value}`")
                    else:
                        st.markdown(f"~~{field_name}~~ —")

                with st.expander("Raw OCR text"):
                    st.text(page_data["ocr_text"])

        # --- Single-document QA ---
        if api_pages and groq_key:
            st.divider()
            st.subheader("Ask about this document")
            question = st.text_input(
                "e.g. 'What is the total amount?' / 'List all line items.'",
                key="qa_single",
            )
            if question:
                with st.spinner("Calling /ask API..."):
                    try:
                        resp = requests.post(
                            f"{api_url}/ask",
                            json={
                                "question": question,
                                "entities": api_pages,
                                "groq_api_key": groq_key,
                            },
                            timeout=30,
                        )
                        resp.raise_for_status()
                        qa = resp.json()
                        st.markdown(f"**Answer:** {qa['answer']}")
                        if qa.get("source_fields"):
                            st.caption(f"Fields used: {', '.join(qa['source_fields'])}")
                    except requests.exceptions.HTTPError as e:
                        try:
                            detail = resp.json().get("detail", resp.text)
                        except Exception:
                            detail = resp.text or str(e)
                        st.error(f"QA error {resp.status_code}: {detail}")
                    except Exception as e:
                        st.error(f"QA failed: {e}")

        elif api_pages and not groq_key:
            st.info("Add a Groq API key in the sidebar to enable QA.")

# =========================================================================== #
# Tab 2 — Document Library (RAG)
# =========================================================================== #
with tab_rag:
    st.subheader("Document Library")
    st.caption(
        "Upload and extract documents in the **Extract** tab, then click **Add to Library** "
        "to index them here. Query across all indexed documents below."
    )

    # --- Library contents ---
    col_list, col_clear = st.columns([4, 1])
    with col_clear:
        if st.button("Clear Library", type="secondary"):
            try:
                requests.delete(f"{api_url}/rag/clear", timeout=10).raise_for_status()
                st.success("Library cleared.")
            except Exception as e:
                st.error(f"Failed to clear: {e}")

    try:
        docs = requests.get(f"{api_url}/rag/documents", timeout=5).json()
    except Exception:
        docs = []

    if docs:
        st.markdown(f"**{len(docs)} document(s) indexed:**")
        for doc in docs:
            st.markdown(f"- `{doc['filename']}` — {doc['pages']} page(s)")
    else:
        st.info("No documents in the library yet. Extract a document and click **Add to Library**.")

    # --- Cross-document RAG query ---
    if docs and groq_key:
        st.divider()
        st.subheader("Ask across all documents")
        rag_question = st.text_input(
            "e.g. 'Which receipt has the highest total?' / 'Compare tax amounts across all documents.'",
            key="qa_rag",
        )
        if rag_question:
            with st.spinner("Searching document library..."):
                try:
                    resp = requests.post(
                        f"{api_url}/rag/query",
                        json={
                            "question": rag_question,
                            "groq_api_key": groq_key,
                            "k": 4,
                        },
                        timeout=30,
                    )
                    resp.raise_for_status()
                    rag_result = resp.json()

                    st.markdown(f"**Answer:** {rag_result['answer']}")

                    if rag_result.get("sources"):
                        st.caption("Sources:")
                        for src in rag_result["sources"]:
                            st.caption(f"  - {src['filename']} — page {src['page']}")
                except requests.exceptions.HTTPError as e:
                    try:
                        detail = resp.json().get("detail", resp.text)
                    except Exception:
                        detail = resp.text or str(e)
                    st.error(f"RAG error {resp.status_code}: {detail}")
                except Exception as e:
                    st.error(f"RAG query failed: {e}")

    elif docs and not groq_key:
        st.info("Add a Groq API key in the sidebar to query the library.")
