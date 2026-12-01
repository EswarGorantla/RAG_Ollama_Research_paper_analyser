import os
import re
import time
import streamlit as st
from dotenv import load_dotenv

from src.pipeline import RAGPipeline
from src.pdf_reader import extract_text

# ----------------- PAGE CONFIG -----------------
st.set_page_config(
    page_title="Research Paper Intelligence Assistant",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()


# ----------------- CACHED RESOURCES & DATA -----------------
@st.cache_resource(show_spinner="Initializing neural models and vector store...")
def get_shared_pipeline() -> RAGPipeline:
    """Loads SentenceTransformer, CrossEncoder, and ChromaDB once per server process."""
    return RAGPipeline()


@st.cache_data(ttl="30s")
def get_ollama_models(_pipeline: RAGPipeline) -> list[str]:
    """Queries available local Ollama models with short TTL caching."""
    return _pipeline.generator.get_available_models()


@st.cache_data(max_entries=20)
def load_pdf_pages(pdf_path: str, mtime: float) -> list[dict]:
    """Extracts and caches PDF pages keyed by file path and modification timestamp."""
    return extract_text(pdf_path)


pipeline: RAGPipeline = get_shared_pipeline()

# ----------------- SESSION STATE -----------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ----------------- UI HELPERS -----------------
def render_assistant_details(
    citations: list[dict],
    context: list[dict],
    timings: dict,
    audit: dict,
    model_name: str,
) -> None:
    """Renders verified citations, latency telemetry, and retrieved evidence."""
    if timings:
        saved = audit.get("tokens_saved_percent", 0)
        st.caption(
            f"⚡ **{timings.get('total', 0)} ms** "
            f"(Retrieval: {timings.get('retrieval', 0)} ms | "
            f"Rerank: {timings.get('rerank', 0)} ms | "
            f"Compression: {timings.get('compression', 0)} ms) • "
            f"**{saved}% tokens saved** • Model: `{model_name}`"
        )

    if citations:
        st.markdown("##### Verified citations and page references")
        cit_cols = st.columns(min(3, len(citations)))
        for idx, cit in enumerate(citations):
            with cit_cols[idx % len(cit_cols)]:
                with st.container(border=True):
                    st.markdown(f"**{cit['paper_name']}**")
                    st.markdown(
                        f":green-badge[Page {cit['page']}] `{cit['chunk_id']}`"
                    )

    if context:
        with st.expander("Inspect retrieved and compressed evidence"):
            for i, ctx in enumerate(context, start=1):
                st.markdown(
                    f"**Excerpt #{i} — [{ctx.get('paper_name')}, Page {ctx.get('page')}]**"
                )
                if "rerank_score" in ctx:
                    orig_len = ctx.get("original_chars", len(ctx.get("text", "")))
                    comp_len = ctx.get(
                        "compressed_chars", len(ctx.get("compressed_text", ""))
                    )
                    st.caption(
                        f"Cross-Encoder score: {ctx['rerank_score']} | "
                        f"Original: {orig_len} chars → Compressed: {comp_len} chars"
                    )
                st.code(
                    ctx.get("compressed_text", ctx.get("text", "")),
                    language="text",
                )


# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.header("Research repository", divider="gray")

    sample_pdf_path = os.path.join("data", "papers", "sample.pdf")

    col_sample, col_clear = st.columns(2)
    with col_sample:
        if st.button(
            "Load sample",
            icon=":material/auto_awesome:",
            help="Index the 3-page Landmark Transformer sample paper",
            width="stretch",
            key="btn_load_sample",
        ):
            if os.path.exists(sample_pdf_path):
                with st.spinner("Indexing sample paper..."):
                    summary = pipeline.ingest_paper(sample_pdf_path)
                st.success(f"Indexed {summary['paper_name']}.")
                st.rerun()
            else:
                st.error("sample.pdf not found in data/papers/.")

    with col_clear:
        if st.button(
            "Reset DB",
            icon=":material/delete_sweep:",
            help="Clear all indexed papers and reset the vector database",
            width="stretch",
            key="btn_reset_db",
        ):
            pipeline.clear_database()
            st.session_state.chat_history = []
            load_pdf_pages.clear()
            st.warning("Database cleared.")
            st.rerun()

    st.subheader("Upload research papers")
    uploaded_files = st.file_uploader(
        "Upload PDF files for RAG analysis",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload single or multiple papers for synthesis and comparison",
        key="pdf_uploader",
    )

    if uploaded_files:
        if st.button(
            "Ingest uploaded papers",
            icon=":material/upload_file:",
            type="primary",
            width="stretch",
            key="btn_ingest_pdfs",
        ):
            papers_dir = os.path.join("data", "papers")
            os.makedirs(papers_dir, exist_ok=True)
            prog_bar = st.progress(0)
            total = len(uploaded_files)

            for i, uploaded_file in enumerate(uploaded_files):
                safe_name = os.path.basename(uploaded_file.name)
                save_path = os.path.join(papers_dir, safe_name)
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                with st.spinner(f"Processing ({i + 1}/{total}) '{safe_name}'..."):
                    pipeline.ingest_paper(save_path)

                prog_bar.progress((i + 1) / total)

            load_pdf_pages.clear()
            st.success(f"Successfully indexed {total} paper(s).")
            st.rerun()

    # Indexed documents inventory
    stats = pipeline.get_stats()
    st.subheader("Indexed documents", divider="gray")

    stat_c1, stat_c2 = st.columns(2)
    stat_c1.metric("Papers", stats["total_papers"], border=True, height="stretch")
    stat_c2.metric("Chunks", stats["total_chunks"], border=True, height="stretch")

    if stats["paper_names"]:
        for p in stats["paper_names"]:
            p_chunks = stats["paper_stats"].get(p, 0)
            p_col1, p_col2 = st.columns([4, 1], vertical_alignment="center")
            with p_col1:
                st.caption(f"📄 **{p}** ({p_chunks} chunks)")
            with p_col2:
                if st.button(
                    "✕",
                    key=f"del_{p}",
                    help=f"Delete {p} from database",
                ):
                    pipeline.delete_paper(p)
                    load_pdf_pages.clear()
                    st.rerun()
    else:
        st.info("No papers indexed yet. Click Load sample or upload a PDF above.")

    # Engine settings
    st.divider()
    with st.expander("Engine settings", icon=":material/tune:", expanded=False):
        available_models = get_ollama_models(pipeline)
        resolved_default = pipeline.generator.resolve_model()

        if available_models:
            default_idx = (
                available_models.index(resolved_default)
                if resolved_default in available_models
                else 0
            )
            selected_model = st.selectbox(
                "Local Ollama model",
                options=available_models,
                index=default_idx,
                key="ollama_model_select",
                help="Models currently available in your local Ollama server.",
            )
            st.caption(":green-badge[:material/check_circle: Ollama connected]")
        else:
            selected_model = resolved_default
            st.text_input(
                "Local Ollama model",
                value=selected_model,
                disabled=True,
                key="ollama_model_fallback",
            )
            st.warning(
                "Ollama server not detected at localhost:11434. Start Ollama to run queries.",
                icon=":material/warning:",
            )

        temp_val = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.2,
            step=0.05,
            help="Lower values keep answers strictly grounded.",
            key="slider_temp",
        )
        candidate_k = st.slider(
            "Initial hybrid candidates (k)",
            min_value=4,
            max_value=16,
            value=6,
            step=2,
            key="slider_candidate_k",
        )
        top_k = st.slider(
            "Reranker top-k chunks",
            min_value=1,
            max_value=6,
            value=2,
            step=1,
            key="slider_top_k",
        )
        max_sentences = st.slider(
            "Compression sentences per chunk",
            min_value=1,
            max_value=6,
            value=3,
            step=1,
            key="slider_max_sentences",
        )


# ----------------- HEADER -----------------
st.title("Research Paper Intelligence Assistant")
st.caption(
    "Multi-stage RAG: PyMuPDF text cleaning • ChromaDB dense vectors (384d) • "
    "BM25 keyword heap • Batched Cross-Encoder reranker • Extractive compression • Local Ollama"
)
st.markdown(
    ":green-badge[:material/database: ChromaDB 384d] "
    ":green-badge[:material/search: BM25 + RRF] "
    ":green-badge[:material/swap_vert: MS-MARCO Reranker] "
    ":green-badge[:material/compress: Sentence Compressor] "
    f":blue-badge[:material/smart_toy: Ollama ({selected_model})]"
)


# ----------------- MAIN TABS -----------------
tab_qa, tab_compare, tab_xray, tab_viewer = st.tabs([
    ":material/chat: Research Q&A",
    ":material/compare_arrows: Multi-paper comparison",
    ":material/analytics: Pipeline X-ray",
    ":material/menu_book: Document browser",
])


# ==============================================================================
# TAB 1: RESEARCH Q&A
# ==============================================================================
with tab_qa:
    indexed_papers = pipeline.get_indexed_papers()

    scope_c1, scope_c2 = st.columns([1, 2], vertical_alignment="bottom")
    with scope_c1:
        qa_scope = st.segmented_control(
            "Search scope",
            options=["All indexed papers", "Specific paper"],
            default="All indexed papers",
            required=True,
            key="qa_scope",
        )
    with scope_c2:
        selected_paper_target = None
        if qa_scope == "Specific paper":
            if indexed_papers:
                selected_paper_target = st.selectbox(
                    "Select paper to analyze",
                    options=indexed_papers,
                    key="qa_target_paper",
                )
            else:
                st.warning("No papers indexed yet.")

    st.markdown("**Quick research inquiries**")
    q_col1, q_col2, q_col3, q_col4 = st.columns(4)

    prompt_trigger = None
    if q_col1.button("Model architecture", icon=":material/psychology:", width="stretch", key="qp_arch"):
        prompt_trigger = (
            "What is the detailed model architecture, attention mechanism, "
            "and total parameter count?"
        )
    if q_col2.button("Hardware latency", icon=":material/speed:", width="stretch", key="qp_latency"):
        prompt_trigger = (
            "What is the CPU and GPU latency, model size, "
            "and real-time execution performance?"
        )
    if q_col3.button("Datasets & benchmarks", icon=":material/dataset:", width="stretch", key="qp_data"):
        prompt_trigger = (
            "What datasets, cross-validations, and benchmarks were evaluated in the paper?"
        )
    if q_col4.button("Ablations & findings", icon=":material/science:", width="stretch", key="qp_findings"):
        prompt_trigger = (
            "What key findings, ablation studies, or architectural comparisons are reported?"
        )

    # Render existing conversation in chronological order
    if st.session_state.chat_history:
        _, clear_col = st.columns([5, 1])
        with clear_col:
            if st.button("Clear chat", icon=":material/clear_all:", width="stretch", key="btn_clear_chat"):
                st.session_state.chat_history = []
                st.rerun()

        for chat_item in st.session_state.chat_history:
            with st.chat_message("user"):
                st.markdown(chat_item["question"])

            with st.chat_message("assistant"):
                st.markdown(chat_item["answer"])
                render_assistant_details(
                    citations=chat_item.get("citations", []),
                    context=chat_item.get("context", []),
                    timings=chat_item.get("timings", {}),
                    audit=chat_item.get("audit", {}),
                    model_name=chat_item.get("model", selected_model),
                )
    elif not prompt_trigger:
        st.info("Select a quick inquiry above or type your research question below.")

    user_query = st.chat_input(
        "Ask a question about the research papers...",
        submit_mode="disable",
        key="qa_chat_input",
    )
    if prompt_trigger:
        user_query = prompt_trigger

    if user_query:
        if not indexed_papers:
            st.error("Please upload a paper or click Load sample in the sidebar first.")
        else:
            with st.chat_message("user"):
                st.markdown(user_query)

            with st.chat_message("assistant"):
                t_start = time.perf_counter()
                with st.spinner("Running hybrid retrieval, reranking, and compression..."):
                    stream, citations, context, prep_timings, audit, model_used = (
                        pipeline.query_stream(
                            question=user_query,
                            target_paper=(
                                selected_paper_target
                                if qa_scope == "Specific paper"
                                else None
                            ),
                            top_k=top_k,
                            candidate_k=candidate_k,
                            temperature=temp_val,
                            model_name=selected_model,
                            max_sentences=max_sentences,
                        )
                    )

                full_answer = st.write_stream(stream)
                total_duration_ms = round((time.perf_counter() - t_start) * 1000, 1)
                prep_timings["total"] = total_duration_ms

                render_assistant_details(
                    citations=citations,
                    context=context,
                    timings=prep_timings,
                    audit=audit,
                    model_name=model_used,
                )

            st.session_state.chat_history.append({
                "question": user_query,
                "answer": full_answer,
                "citations": citations,
                "context": context,
                "timings": prep_timings,
                "audit": audit,
                "model": model_used,
            })


# ==============================================================================
# TAB 2: MULTI-PAPER COMPARATIVE MATRIX
# ==============================================================================
with tab_compare:
    st.subheader("Multi-paper comparative analysis")
    st.write(
        "Generate a side-by-side comparative matrix evaluating architectures, "
        "datasets, parameter counts, and benchmark results across papers."
    )

    indexed_papers = pipeline.get_indexed_papers()

    if len(indexed_papers) < 2:
        st.warning(
            f"Currently {len(indexed_papers)} paper(s) indexed. "
            "Upload at least 2 papers in the sidebar to compare."
        )
    else:
        selected_for_comp = st.multiselect(
            "Select papers to compare",
            options=indexed_papers,
            default=indexed_papers[: min(3, len(indexed_papers))],
            key="comp_papers_select",
        )

        if st.button(
            "Generate comparative matrix",
            icon=":material/bolt:",
            type="primary",
            key="btn_generate_comp",
        ):
            if len(selected_for_comp) < 2:
                st.warning("Please select at least two papers to compare.")
            else:
                comp_query = (
                    f"Compare the following papers: {', '.join(selected_for_comp)} across:\n"
                    "1. Core Problem & Novelty\n"
                    "2. Model Architecture & Layer Design\n"
                    "3. Total Parameter Count & Memory\n"
                    "4. Hardware Latency & Efficiency\n"
                    "5. Datasets, Evaluation Metrics & Accuracy\n\n"
                    "Format the comparison into an executive summary followed by a "
                    "Markdown Comparison Table with verified page citations for every cell."
                )

                with st.spinner("Extracting balanced evidence and synthesizing comparison..."):
                    comp_result = pipeline.query(
                        question=comp_query,
                        compare_papers=selected_for_comp,
                        top_k=max(4, len(selected_for_comp) * 2),
                        candidate_k=16,
                        temperature=0.1,
                        model_name=selected_model,
                        max_sentences=max_sentences,
                    )

                st.markdown("#### Comparative synthesis result")
                st.markdown(comp_result["answer"])

                st.download_button(
                    label="Download comparison report (Markdown)",
                    icon=":material/download:",
                    data=comp_result["answer"],
                    file_name="comparative_research_matrix.md",
                    mime="text/markdown",
                    width="stretch",
                    key="btn_download_comp",
                )

                if comp_result["citations"]:
                    st.markdown("##### Citations across compared papers")
                    for cit in comp_result["citations"]:
                        st.markdown(
                            f"- **{cit['paper_name']}** — Page {cit['page']} (`{cit['chunk_id']}`)"
                        )


# ==============================================================================
# TAB 3: PIPELINE X-RAY
# ==============================================================================
with tab_xray:
    st.subheader("Pipeline X-ray and retrieval audit trail")
    st.write(
        "Inspect how the RAG pipeline transforms raw document chunks through "
        "Hybrid Retrieval (RRF), Cross-Encoder Reranking, and Contextual Compression."
    )

    if not st.session_state.chat_history:
        st.info("Run a query in the Research Q&A tab to inspect retrieval audit logs.")
    else:
        latest = st.session_state.chat_history[-1]
        st.markdown(f"**Inspecting latest query:** *'{latest['question']}'*")

        audit = latest.get("audit", {})
        timings = latest.get("timings", {})

        eff_c1, eff_c2, eff_c3, eff_c4 = st.columns(4)
        eff_c1.metric(
            "Initial hybrid candidates",
            audit.get("initial_candidates_count", 0),
            border=True,
            height="stretch",
        )
        eff_c2.metric(
            "Top-k post-rerank",
            audit.get("reranked_count", 0),
            border=True,
            height="stretch",
        )
        eff_c3.metric(
            "Context tokens saved",
            f"{audit.get('tokens_saved_percent', 0)}%",
            border=True,
            height="stretch",
        )
        eff_c4.metric(
            "Total latency",
            f"{timings.get('total', 0)} ms",
            border=True,
            height="stretch",
        )

        st.markdown("#### 1. Cross-encoder reranking")
        reranked_items = audit.get("candidates_post_rerank", [])
        if reranked_items:
            table_rows = [
                {
                    "Rank": rank,
                    "Paper": item.get("paper_name"),
                    "Page": item.get("page"),
                    "Chunk ID": item.get("chunk_id"),
                    "Cross-Encoder Score": item.get("rerank_score", "N/A"),
                    "Preview": item.get("text", "")[:120] + "...",
                }
                for rank, item in enumerate(reranked_items, start=1)
            ]
            st.dataframe(
                table_rows,
                hide_index=True,
                alt="Cross-encoder reranked candidate chunks and relevance scores",
            )

        st.markdown("#### 2. Sentence-level contextual compression")
        for idx, item in enumerate(latest.get("context", []), start=1):
            with st.expander(
                f"Chunk #{idx} — [{item.get('paper_name')}, Page {item.get('page')}]"
            ):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Original extracted chunk**")
                    orig_chars = item.get("original_chars", len(item.get("text", "")))
                    st.caption(f"Length: {orig_chars} characters")
                    st.text(item.get("text", ""))
                with c2:
                    st.markdown("**Compressed query-focused content**")
                    comp_chars = item.get(
                        "compressed_chars", len(item.get("compressed_text", ""))
                    )
                    st.caption(f"Length: {comp_chars} characters")
                    st.text(item.get("compressed_text", item.get("text", "")))


# ==============================================================================
# TAB 4: PDF DOCUMENT & PAGE BROWSER
# ==============================================================================
with tab_viewer:
    st.subheader("PDF document and page browser")
    st.write(
        "Browse any page of your indexed research papers to verify citations "
        "and inspect extracted text."
    )

    indexed_papers = pipeline.get_indexed_papers()

    if not indexed_papers:
        st.info("No papers indexed yet.")
    else:
        v_col1, v_col2 = st.columns([2, 1])
        with v_col1:
            browse_paper = st.selectbox(
                "Select paper",
                options=indexed_papers,
                key="viewer_paper_select",
            )

        paper_path = os.path.join("data", "papers", browse_paper)
        pages_data = (
            load_pdf_pages(paper_path, os.path.getmtime(paper_path))
            if os.path.exists(paper_path)
            else []
        )

        if not pages_data:
            st.warning(
                f"Could not load PDF source file for {browse_paper}. "
                "Ensure it exists in data/papers/."
            )
        else:
            with v_col2:
                selected_page_num = st.selectbox(
                    "Select page",
                    options=[p["page"] for p in pages_data],
                    format_func=lambda x: f"Page {x}",
                    key="viewer_page_select",
                )

            search_highlight = st.text_input(
                "Highlight keyword on this page",
                value="",
                placeholder="Type a term to highlight...",
                key="viewer_highlight",
            )

            page_entry = next(
                (p for p in pages_data if p["page"] == selected_page_num),
                None,
            )

            if page_entry:
                st.markdown(
                    f"#### {browse_paper} — Page {selected_page_num} of {len(pages_data)}"
                )
                page_text = page_entry["text"]

                if search_highlight.strip():
                    pattern = re.compile(re.escape(search_highlight.strip()), re.IGNORECASE)
                    highlighted = pattern.sub(
                        lambda m: f"**:orange[{m.group(0)}]**",
                        page_text,
                    )
                    # Preserve visual line breaks when rendering as Markdown
                    st.markdown(highlighted.replace("\n", "  \n"))
                else:
                    st.code(page_text, language="text")
