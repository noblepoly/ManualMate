"""Streamlit UI for ManualMate — Grounded RAG for INVT XD7-10KTL User Manual."""

from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st

import baseline
import generator
import ingest

DEFAULT_STORAGE_DIR = "storage"
UPLOADED_STORAGE_DIR = "storage_uploaded"
DEFAULT_MANUAL_NAME = "INVT XD7-10KTL Hybrid Inverter Manual"

SAMPLE_QUERIES = [
    ("Fault 01-01 (PV Reverse)", "What does fault code 01-01 mean and how do I fix it?"),
    ("Fault 11-01 (Relay Failure)", "What should I do for fault code 11-01 relay failure?"),
    ("Grid Over-Frequency 33-02", "How do I troubleshoot fault code 33-02?"),
    ("Out-of-Scope (Refusal Test)", "How do I reset the Wi-Fi password on a Tesla Powerwall?"),
]


def render_active_manual_badge(manual_name: str, storage_dir: str, is_uploaded: bool) -> None:
    """Render a clear active-manual badge at the top of the app."""
    bg = "#0f5132" if is_uploaded else "#1f6feb"
    source_label = f"Uploaded PDF (`{storage_dir}`)" if is_uploaded else f"Default (`{storage_dir}`)"
    st.markdown(
        f'<div style="display:inline-flex;align-items:center;gap:8px;'
        f'background-color:{bg};color:#ffffff;padding:6px 14px;border-radius:16px;'
        f'font-size:0.9rem;font-weight:600;margin-bottom:8px;">'
        f'<span>Active Manual: {manual_name}</span>'
        f'<span style="opacity:0.85;font-weight:400;">| {source_label}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_page_badges(pages: list[int], label: str = "Verified Citations") -> None:
    """Render verified [Page X] pill badges."""
    if not pages:
        st.caption(f"{label}: None")
        return

    badges_html = " ".join(
        f'<span style="display:inline-block;background-color:#1f6feb;color:#ffffff;'
        f'padding:3px 10px;border-radius:12px;font-size:0.85rem;font-weight:600;'
        f'margin-right:6px;margin-bottom:4px;">[Page {p}]</span>'
        for p in pages
    )
    st.markdown(f"**{label}:**<br>{badges_html}", unsafe_allow_html=True)


def render_source_cards(sources: list[dict], page_prefix: str = "Page") -> None:
    """Render expandable source text cards for retrieved chunks."""
    if not sources:
        st.info("No source chunks retrieved.")
        return

    st.markdown("**Retrieved Source Chunks**")
    for src in sources:
        header = (
            f"{page_prefix} {src['page_num']}  |  Chunk: `{src['chunk_id']}`  |  "
            f"Score: `{src['score']:.4f}`"
        )
        with st.expander(header, expanded=False):
            st.write(src["text"])


def run_manualmate(query: str, storage_dir: str = DEFAULT_STORAGE_DIR, manual_key: str = "default") -> dict:
    """Cache ManualMate results in session_state per manual and query."""
    cache: dict[tuple[str, str, str], dict] = st.session_state.setdefault("mm_cache", {})
    cache_key = (storage_dir, manual_key, query)
    if cache_key not in cache:
        cache[cache_key] = generator.answer_query(query, storage_dir=storage_dir)
    return cache[cache_key]


def run_baseline(query: str, storage_dir: str = DEFAULT_STORAGE_DIR, manual_key: str = "default") -> dict:
    """Cache baseline.py search + unguarded generation in session_state per manual and query."""
    cache: dict[tuple[str, str, str], dict] = st.session_state.setdefault("bl_cache", {})
    cache_key = (storage_dir, manual_key, query)
    if cache_key not in cache:
        res = baseline.search_baseline(query, top_k=5, storage_dir=storage_dir)
        chunks = res.get("chunks", [])
        if not chunks:
            cache[cache_key] = {
                "answer": "No keyword matches found in baseline search.",
                "cited_pages": [],
                "sources": [],
                "top_score": 0.0,
            }
        else:
            context = "\n\n".join(
                f"[Page {c['page_num']}] {c['text']}" for c in chunks
            )
            client = generator._get_client()
            resp = client.models.generate_content(
                model=generator.MODEL_NAME,
                contents=(
                    "Answer the question using these excerpts and cite [Page X].\n\n"
                    f"{context}\n\nQuestion: {query}"
                ),
                config=generator.types.GenerateContentConfig(
                    thinking_config=generator.types.ThinkingConfig(thinking_level="LOW"),
                    temperature=0.3,
                ),
            )
            ans = (resp.text or "").strip()
            cited = sorted({int(p) for p in generator._PAGE_TAG_RE.findall(ans)})
            cache[cache_key] = {
                "answer": ans,
                "cited_pages": cited,
                "sources": chunks,
                "top_score": res.get("top_score", 0.0),
            }
    return cache[cache_key]


def main() -> None:
    st.set_page_config(
        page_title="ManualMate | Technical Manual Assistant",
        page_icon="📘",
        layout="wide",
    )

    if "query_input" not in st.session_state:
        st.session_state["query_input"] = ""

    active_storage_dir = DEFAULT_STORAGE_DIR
    active_manual_name = DEFAULT_MANUAL_NAME
    active_manual_key = "default"
    is_uploaded = False
    upload_error: str | None = None

    # Sidebar: PDF uploader + conditional INVT sample queries
    with st.sidebar:
        st.header("Equipment Manual")
        uploaded_file = st.file_uploader(
            "Upload a different equipment manual (PDF)",
            type=["pdf"],
            accept_multiple_files=False,
        )

        if uploaded_file is not None:
            pdf_bytes = uploaded_file.getvalue()
            file_hash = hashlib.sha256(pdf_bytes).hexdigest()
            uploaded_index_ready = (
                st.session_state.get("uploaded_pdf_hash") == file_hash
                and (Path(UPLOADED_STORAGE_DIR) / "chunks.json").exists()
            )
            if not uploaded_index_ready:
                try:
                    with st.spinner(f"Indexing {uploaded_file.name}..."):
                        stats = ingest.ingest_uploaded_pdf(pdf_bytes, out_dir=UPLOADED_STORAGE_DIR)
                    st.session_state["uploaded_pdf_hash"] = file_hash
                    st.session_state["uploaded_pdf_stats"] = stats
                except Exception as exc:
                    upload_error = f"Failed to index `{uploaded_file.name}`: {exc}"

            if upload_error is None:
                active_storage_dir = UPLOADED_STORAGE_DIR
                active_manual_name = uploaded_file.name
                active_manual_key = file_hash
                is_uploaded = True
                stats = st.session_state.get("uploaded_pdf_stats")
                if stats:
                    st.caption(f"Indexed {stats['num_pages']} pages ({stats['num_chunks']} chunks).")
        else:
            st.session_state.pop("uploaded_pdf_hash", None)
            st.session_state.pop("uploaded_pdf_stats", None)

        if not is_uploaded:
            st.divider()
            st.header("Sample Technician Queries")
            st.write("Click a sample query to populate and run it:")
            for label, sample_q in SAMPLE_QUERIES:
                if st.button(label, use_container_width=True):
                    st.session_state["query_input"] = sample_q
                    st.session_state["active_query"] = sample_q

        st.divider()
        st.markdown(
            "**Guardrails Active**\n"
            "- Model: `gemini-3.5-flash-lite` (`LOW` thinking)\n"
            "- Stage 1: Retrieval score threshold\n"
            "- Stage 2: `INSUFFICIENT_CONTEXT` gate\n"
            "- Regex `[Page X]` citation validator"
        )

    if st.session_state.get("last_manual_key") != active_manual_key:
        if "last_manual_key" in st.session_state:
            st.session_state["query_input"] = ""
            st.session_state["active_query"] = ""
        st.session_state["last_manual_key"] = active_manual_key

    st.title("📘 ManualMate")
    render_active_manual_badge(active_manual_name, active_storage_dir, is_uploaded)
    if upload_error:
        st.error(upload_error)
    st.caption(
        f"Hybrid RAG assistant for **{active_manual_name}** "
        "with page-locked chunking, two-stage refusal, and verified `[Page X]` citations."
    )

    # Technician question input
    placeholder_text = (
        "Ask a technical question about the uploaded manual..."
        if is_uploaded
        else "e.g., What does fault code 01-01 mean and how do I fix it?"
    )
    with st.form("query_form", clear_on_submit=False):
        col_input, col_btn = st.columns([5, 1])
        with col_input:
            typed_query = st.text_input(
                "Technician Question",
                value=st.session_state.get("query_input", ""),
                placeholder=placeholder_text,
                label_visibility="collapsed",
            )
        with col_btn:
            submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

    if submitted:
        st.session_state["query_input"] = typed_query
        st.session_state["active_query"] = typed_query.strip()

    active_query = st.session_state.get("active_query", "").strip()
    page_prefix = "Page" if is_uploaded else "Printed Page"

    tab_main, tab_compare = st.tabs(
        ["ManualMate Answer", "Side-by-Side Comparison (vs baseline.py)"]
    )

    with tab_main:
        if not active_query:
            if is_uploaded:
                st.info("Enter a question above about the uploaded equipment manual.")
            else:
                st.info("Enter a technician question above or select one of the 4 sample queries in the sidebar.")
        else:
            with st.spinner("Searching manual and verifying citations..."):
                mm_res = run_manualmate(active_query, storage_dir=active_storage_dir, manual_key=active_manual_key)

            if mm_res["refused"]:
                st.warning(f"**Refused (Guardrail Triggered):** {mm_res['answer']}")
            else:
                st.markdown("### Answer")
                st.markdown(mm_res["answer"])
                render_page_badges(mm_res["verified_pages"], label="Verified [Page X] Citations")

            st.divider()
            render_source_cards(mm_res["sources"], page_prefix=page_prefix)

    with tab_compare:
        if not active_query:
            st.info("Run a query first to compare ManualMate side-by-side against `baseline.py`.")
        else:
            col_mm, col_bl = st.columns(2)

            with col_mm:
                st.subheader("ManualMate (Page-Locked + Guardrails)")
                with st.spinner("Running ManualMate..."):
                    mm_res = run_manualmate(active_query, storage_dir=active_storage_dir, manual_key=active_manual_key)

                if mm_res["refused"]:
                    st.warning(f"**Refused:** {mm_res['answer']}")
                else:
                    st.success("Grounded & Citation-Verified")
                    st.markdown(mm_res["answer"])
                    render_page_badges(mm_res["verified_pages"], label="Verified Pages")

                render_source_cards(mm_res["sources"], page_prefix=page_prefix)

            with col_bl:
                st.subheader("baseline.py (Keyword Search, No Guardrails)")
                with st.spinner("Running baseline.py..."):
                    bl_res = run_baseline(active_query, storage_dir=active_storage_dir, manual_key=active_manual_key)

                st.info("No Refusal Gate / No Citation Validator")
                st.markdown(bl_res["answer"])
                render_page_badges(bl_res["cited_pages"], label="Unverified Cited Pages")
                render_source_cards(bl_res["sources"], page_prefix="Page")


if __name__ == "__main__":
    main()
