
"""
Ask My Documents Pro — Advanced Local RAG Dashboard
"""

import time
import json
from pathlib import Path
from datetime import datetime

import streamlit as st
import chromadb
import ollama

from config import (
    DB_PATH,
    COLLECTION_NAME,
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    DEFAULT_N_RESULTS,
    MIN_RELEVANCE_SCORE,
    PAGE_TITLE,
    PAGE_ICON,
    MAX_UPLOAD_MB,
    ENABLE_MULTI_QUERY,
    ENABLE_HYDE,
    ENABLE_QUERY_REWRITE,
)

from ingestion import extract_text, chunk_document
from retrieval import HybridRetriever, rewrite_query_with_history

from generation import (
    is_small_talk,
    small_talk_reply,
    stream_answer,
    suggest_followups,
    summarize_document,
    check_ollama,
    NO_CONTEXT_MESSAGE,
)

from evaluation import run_eval_suite, summarize


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout="wide",
)


# =========================================================
# CUSTOM STYLING
# =========================================================

st.markdown(
    """
<style>
    :root {
        --ink: #29263a; --muted: #77738b; --plum: #7656a8;
        --plum-dark: #5d4389; --lavender: #eee8fb; --mint: #e8f5ef;
        --line: #ece7f2;
    }
    #MainMenu, footer, header { visibility: hidden; }
    .stApp {
        background: radial-gradient(ellipse at 8% 0%, rgba(232,221,255,.55), transparent 34%),
                    radial-gradient(ellipse at 95% 8%, rgba(255,231,216,.48), transparent 30%),
                    #fbf9fd;
        color: var(--ink);
    }
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px; }
    h1, h2, h3 { color: var(--ink); letter-spacing: -.035em; font-weight: 750; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f2edfb 0%, #fff8f2 100%);
        border-right: 1px solid #e9e1f2;
    }
    [data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: #44365f; }

    .stTabs [data-baseweb="tab-list"] {
        gap: 9px; background: rgba(238,232,249,.72);
        border: 1px solid #e9e1f2; padding: 7px; border-radius: 16px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px; border-radius: 11px; padding: 0 17px;
        font-weight: 650; color: #69627b; background: transparent;
        transition: all .18s ease;
    }
    .stTabs [data-baseweb="tab"]:hover { background: #fff; color: var(--plum-dark); }
    .stTabs [aria-selected="true"] {
        background: #fff !important; color: var(--plum-dark) !important;
        box-shadow: 0 3px 12px rgba(87,63,125,.10);
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 12px; border: 1px solid #e5dcef; font-weight: 650;
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-1px); box-shadow: 0 5px 14px rgba(91,67,137,.12);
        border-color: #c9b8e5;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #8061b2, #a17bc8);
        border: 0; color: white;
    }
    [data-baseweb="input"] input, [data-baseweb="textarea"] textarea,
    [data-baseweb="select"] > div { border-radius: 11px !important; }

    [data-testid="stMetric"] {
        background: rgba(255,255,255,.88); border: 1px solid var(--line);
        border-radius: 16px; padding: 17px 18px;
        box-shadow: 0 5px 18px rgba(65,48,91,.045);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-weight: 650; }
    [data-testid="stMetricValue"] { color: var(--plum-dark); font-weight: 800; }

    .metric-card {
        background: #fff; border: 1px solid var(--line); border-radius: 16px;
        padding: 18px; text-align: center; box-shadow: 0 5px 18px rgba(65,48,91,.045);
    }
    .metric-val { font-size: 1.8rem; font-weight: 800; color: var(--plum); }
    .metric-lbl { font-size: .82rem; color: var(--muted); font-weight: 600; margin-top: 4px; }
    .doc-pill, .source-tag {
        display: inline-block; padding: 5px 11px; border-radius: 999px;
        font-size: .78rem; margin: 3px 4px 3px 0; font-weight: 650;
    }
    .doc-pill { background: var(--lavender); color: #5c4784; }
    .source-tag { background: var(--mint); color: #386b55; }
    .score-pill {
        display: inline-block; background: #f2edfb; color: #62498b;
        padding: 3px 9px; border-radius: 999px; font-size: .75rem;
        font-weight: 700; margin-left: 6px;
    }
    .meta-chip {
        display: inline-block; background: #faf7fd; color: #716a80;
        border: 1px solid var(--line); padding: 3px 9px;
        border-radius: 8px; font-size: .72rem; margin-right: 6px;
    }
    .status-ok { color: #23845f; font-weight: 700; }
    .status-bad { color: #c44f5d; font-weight: 700; }

    [data-testid="stChatMessage"] {
        background: rgba(255,255,255,.88); border: 1px solid #eee8f4;
        border-radius: 17px; padding: 15px 17px; margin-bottom: 12px;
        box-shadow: 0 4px 14px rgba(65,48,91,.035);
    }
    [data-testid="stExpander"] {
        border: 1px solid #ebe4f2; border-radius: 13px;
        background: rgba(255,255,255,.72); overflow: hidden;
    }
    [data-testid="stAlert"] { border-radius: 13px; }
    hr { border-color: #ece6f2; }
    @media (max-width: 700px) {
        .block-container { padding: 1rem .8rem 2rem .8rem; }
        .stTabs [data-baseweb="tab"] { padding: 0 10px; font-size: .82rem; }
    }
</style>
""",
    unsafe_allow_html=True,
)


# =========================================================
# CHROMADB COLLECTION
# =========================================================

@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path=str(DB_PATH))
    return client.get_or_create_collection(name=COLLECTION_NAME)


collection = get_collection()


# =========================================================
# SESSION STATE INITIALIZATION
# =========================================================

if "retriever" not in st.session_state:
    st.session_state.retriever = HybridRetriever(collection)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "followups" not in st.session_state:
    st.session_state.followups = []

if "doc_summaries" not in st.session_state:
    st.session_state.doc_summaries = {}

if "chat_model" not in st.session_state:
    st.session_state.chat_model = DEFAULT_CHAT_MODEL

if "embed_model" not in st.session_state:
    st.session_state.embed_model = DEFAULT_EMBED_MODEL

if "n_results" not in st.session_state:
    st.session_state.n_results = DEFAULT_N_RESULTS

if "enable_multi_query" not in st.session_state:
    st.session_state.enable_multi_query = ENABLE_MULTI_QUERY

if "enable_hyde" not in st.session_state:
    st.session_state.enable_hyde = ENABLE_HYDE

if "enable_query_rewrite" not in st.session_state:
    st.session_state.enable_query_rewrite = ENABLE_QUERY_REWRITE

if "selected_sources" not in st.session_state:
    st.session_state.selected_sources = []

if "last_eval_results" not in st.session_state:
    st.session_state.last_eval_results = None


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def known_sources() -> list[str]:
    data = collection.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    return sorted(
        {
            metadata.get("source", "unknown")
            for metadata in metadatas
            if metadata
        }
    )


def export_chat_markdown() -> str:
    lines = [
        f"# Ask My Documents Pro — Chat Export "
        f"({datetime.now().strftime('%Y-%m-%d %H:%M')})\n"
    ]

    for message in st.session_state.messages:
        role = "User" if message["role"] == "user" else "Assistant"

        lines.append(
            f"### {role}\n{message['content']}\n"
        )

        if message.get("sources"):
            lines.append(
                f"*Sources used: {', '.join(message['sources'])}*\n"
            )

    return "\n".join(lines)


def display_metric(value, percentage=False, suffix=""):
    if value is None:
        return "N/A"

    if percentage:
        return f"{value:.1%}"

    return f"{value:.3f}{suffix}"


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("⚡ RAG Control Panel")
    st.caption("Privacy-first local intelligence engine")

    ok, status_msg = check_ollama(
        st.session_state.chat_model
    )

    if ok:
        st.markdown(
            f'<span class="status-ok">● {status_msg}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<span class="status-bad">● {status_msg}</span>',
            unsafe_allow_html=True,
        )

    st.divider()

    # -----------------------------------------------------
    # DOCUMENTS
    # -----------------------------------------------------

    st.subheader("📁 Documents")

    existing = known_sources()
    stats = st.session_state.retriever.stats()

    if existing:

        st.markdown(
            "".join(
                f'<span class="doc-pill">{name}</span>'
                for name in existing
            ),
            unsafe_allow_html=True,
        )

        st.caption(
            f"**{stats['total_chunks']}** indexed chunks across "
            f"**{len(existing)}** document(s)"
        )

        with st.expander("Manage & Delete Documents"):

            for name in existing:

                col1, col2 = st.columns([3, 1])

                with col1:
                    st.write(
                        f"**{name}** "
                        f"({stats['sources'].get(name, 0)} chunks)"
                    )

                with col2:
                    if st.button(
                        "🗑",
                        key=f"del_{name}",
                        help=f"Delete {name}",
                    ):
                        deleted = st.session_state.retriever.delete_by_source(
                            name
                        )

                        st.session_state.doc_summaries.pop(
                            name,
                            None,
                        )

                        st.success(
                            f"Removed {deleted} chunks"
                        )

                        st.rerun()

        st.session_state.selected_sources = st.multiselect(
            "Filter Search Scope",
            options=existing,
            default=existing,
            help="Select specific files to constrain retrieval scope.",
        )

    else:
        st.info("No documents uploaded yet.")

    # -----------------------------------------------------
    # DOCUMENT UPLOAD
    # -----------------------------------------------------

    st.subheader("➕ Upload Document")

    uploaded_file = st.file_uploader(
        "Choose file",
        type=["txt", "pdf", "docx", "md", "json", "csv"],
        label_visibility="collapsed",
        help=f"Max size ~{MAX_UPLOAD_MB} MB",
    )

    if uploaded_file is not None and st.button(
        "Process & Index Document",
        use_container_width=True,
        type="primary",
    ):

        progress = st.progress(
            0,
            text="Extracting text...",
        )

        try:
            segments = extract_text(uploaded_file)

        except Exception as exc:
            progress.empty()
            st.error(f"Failed to process file: {exc}")
            segments = None

        if not segments:

            progress.empty()

            st.error(
                "Could not extract readable text from document."
            )

        else:

            chunks = chunk_document(segments)
            total = len(chunks) or 1

            full_text = " ".join(
                chunk["text"]
                for chunk in chunks
            )

            try:

                for index, chunk in enumerate(chunks):

                    embedding = ollama.embeddings(
                        model=st.session_state.embed_model,
                        prompt=chunk["text"],
                    )["embedding"]

                    collection.add(
                        ids=[
                            f"{uploaded_file.name}_chunk_{index}"
                        ],
                        embeddings=[embedding],
                        documents=[chunk["text"]],
                        metadatas=[
                            {
                                "source": uploaded_file.name,
                                "chunk_index": index,
                                "page": (
                                    chunk["page"]
                                    if chunk["page"] is not None
                                    else -1
                                ),
                            }
                        ],
                    )

                    progress.progress(
                        (index + 1) / total,
                        text=f"Embedding chunk {index + 1}/{total}...",
                    )

                st.session_state.retriever.refresh_bm25_index()

                progress.progress(
                    1.0,
                    text="Generating document summary...",
                )

                summary = summarize_document(
                    st.session_state.chat_model,
                    full_text,
                )

                st.session_state.doc_summaries[
                    uploaded_file.name
                ] = summary

                progress.empty()

                st.success(
                    f"Successfully indexed {uploaded_file.name} "
                    f"({len(chunks)} chunks)"
                )

                st.rerun()

            except Exception as exc:

                progress.empty()

                st.error(
                    f"Document indexing failed: {exc}"
                )

    # -----------------------------------------------------
    # CHAT AND KNOWLEDGE BASE CONTROLS
    # -----------------------------------------------------

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "Clear Chat",
            use_container_width=True,
        ):
            st.session_state.messages = []
            st.session_state.followups = []
            st.rerun()

    with col2:

        if st.button(
            "Reset KB",
            use_container_width=True,
        ):

            data = collection.get()
            ids = data.get("ids") or []

            if ids:
                collection.delete(ids=ids)

                st.session_state.retriever.refresh_bm25_index()
                st.session_state.doc_summaries = {}

            st.session_state.messages = []
            st.session_state.followups = []

            st.rerun()


# =========================================================
# MAIN APPLICATION LAYOUT
# =========================================================

st.title("📄 Ask My Documents Pro")

st.markdown(
    "Your documents, one friendly place to search and chat."
)

tab_chat, tab_eval, tab_inspector, tab_settings = st.tabs(
    [
        "💬 Chat Studio",
        "📊 RAG Analytics & Eval",
        "🧠 Vector Store Inspector",
        "⚙️ Engine Tuning",
    ]
)


# =========================================================
# TAB 1: CHAT STUDIO
# =========================================================

with tab_chat:

    # -----------------------------------------------------
    # CHAT HISTORY
    # -----------------------------------------------------

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.write(message["content"])

            if message["role"] == "assistant":

                if message.get("sources"):

                    st.markdown(
                        "".join(
                            f'<span class="source-tag">📄 {name}</span>'
                            for name in message["sources"]
                        ),
                        unsafe_allow_html=True,
                    )

                if message.get("latency_ms"):

                    st.caption(
                        f"⚡ Response generated in "
                        f"{message['latency_ms']} ms "
                        f"| Retrieval k={st.session_state.n_results}"
                    )

    # -----------------------------------------------------
    # EMPTY STATE
    # -----------------------------------------------------

    if not known_sources():

        st.info(
            "👋 **Welcome to Ask My Documents Pro!** "
            "Upload a PDF, DOCX, TXT, MD, JSON, or CSV file "
            "in the sidebar to begin asking questions."
        )

    elif not st.session_state.messages:

        st.info(
            "💡 **Ready to chat:** Your document knowledge base "
            "is loaded. Ask any question below."
        )

    # -----------------------------------------------------
    # FOLLOW-UP SUGGESTIONS
    # -----------------------------------------------------

    if st.session_state.followups:

        st.markdown("**Suggested Follow-ups:**")

        cols = st.columns(
            min(3, len(st.session_state.followups))
        )

        for index, question in enumerate(
            st.session_state.followups
        ):

            with cols[index % len(cols)]:

                if st.button(
                    question,
                    key=f"fu_{index}",
                    use_container_width=True,
                ):

                    st.session_state._pending_question = question
                    st.session_state.followups = []

                    st.rerun()

    # -----------------------------------------------------
    # USER INPUT
    # -----------------------------------------------------

    question = st.chat_input(
        "Ask anything about your documents..."
    )

    if "_pending_question" in st.session_state:

        question = st.session_state.pop(
            "_pending_question"
        )

    if question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            # -------------------------------------------------
            # SMALL TALK
            # -------------------------------------------------

            if is_small_talk(question):

                with st.spinner("Responding..."):

                    answer = small_talk_reply(
                        st.session_state.chat_model,
                        question,
                    )

                st.write(answer)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                    }
                )

                st.session_state.followups = []

            # -------------------------------------------------
            # NO DOCUMENTS
            # -------------------------------------------------

            elif not known_sources():

                answer = (
                    "No documents loaded yet — "
                    "please upload a document first!"
                )

                st.write(answer)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                    }
                )

            # -------------------------------------------------
            # RAG PIPELINE
            # -------------------------------------------------

            else:

                t0 = time.time()

                sources_filter = (
                    st.session_state.selected_sources or None
                )

                # Query rewriting
                search_query = question

                if (
                    st.session_state.enable_query_rewrite
                    and len(st.session_state.messages) > 1
                ):

                    with st.spinner(
                        "Rewriting query for history context..."
                    ):

                        search_query = rewrite_query_with_history(
                            st.session_state.chat_model,
                            question,
                            st.session_state.messages[:-1],
                        )

                # Hybrid retrieval
                with st.spinner(
                    "Performing hybrid retrieval "
                    "(BM25 + Chroma Vector RRF)..."
                ):

                    chunks = st.session_state.retriever.search(
                        search_query,
                        n_results=st.session_state.n_results,
                        sources=sources_filter,
                        multi_query=st.session_state.enable_multi_query,
                        hyde=st.session_state.enable_hyde,
                        chat_model=st.session_state.chat_model,
                    )

                best_score = max(
                    (chunk["score"] for chunk in chunks),
                    default=0,
                )

                # -------------------------------------------------
                # RELEVANCE CHECK
                # -------------------------------------------------

                if (
                    best_score < MIN_RELEVANCE_SCORE
                    or not chunks
                ):

                    answer = NO_CONTEXT_MESSAGE

                    st.write(answer)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                        }
                    )

                    st.session_state.followups = []

                # -------------------------------------------------
                # GENERATE ANSWER
                # -------------------------------------------------

                else:

                    answer_placeholder = st.empty()
                    answer = ""

                    history_for_model = [
                        {
                            "role": message["role"],
                            "content": message["content"],
                        }
                        for message in st.session_state.messages[:-1]
                    ]

                    for token in stream_answer(
                        st.session_state.chat_model,
                        question,
                        chunks,
                        history=history_for_model,
                    ):

                        answer += token
                        answer_placeholder.write(answer)

                    latency_ms = round(
                        (time.time() - t0) * 1000,
                        2,
                    )

                    sources_used = sorted(
                        {
                            chunk["metadata"].get(
                                "source",
                                "unknown",
                            )
                            for chunk in chunks
                        }
                    )

                    st.markdown(
                        "".join(
                            f'<span class="source-tag">📄 {name}</span>'
                            for name in sources_used
                        ),
                        unsafe_allow_html=True,
                    )

                    st.caption(
                        f"⚡ Generated in {latency_ms} ms"
                    )

                    # Retrieved context viewer
                    with st.expander(
                        "🔍 View Retrieved Context Excerpts & RRF Scores",
                        expanded=False,
                    ):

                        for index, chunk in enumerate(chunks):

                            metadata = chunk["metadata"]

                            page = metadata.get("page", -1)

                            page_label = (
                                f", Page {page}"
                                if page and page != -1
                                else ""
                            )

                            st.markdown(
                                f"**[{index + 1}] "
                                f"{metadata.get('source', 'unknown')}"
                                f"{page_label}**"
                                f' <span class="score-pill">'
                                f"RRF Score: {chunk['score']:.4f}"
                                f"</span>",
                                unsafe_allow_html=True,
                            )

                            st.write(chunk["document"])
                            st.divider()

                    # Save assistant response
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources_used,
                            "latency_ms": latency_ms,
                        }
                    )

                    # Follow-up suggestions
                    with st.spinner(
                        "Generating follow-up suggestions..."
                    ):

                        st.session_state.followups = suggest_followups(
                            st.session_state.chat_model,
                            question,
                            answer,
                            chunks,
                        )

                    if st.session_state.followups:
                        st.rerun()

    # -----------------------------------------------------
    # EXPORT CHAT
    # -----------------------------------------------------

    if st.session_state.messages:

        st.divider()

        md_data = export_chat_markdown()

        st.download_button(
            "📥 Export Chat Transcript (.md)",
            data=md_data,
            file_name=(
                f"rag_chat_export_"
                f"{datetime.now().strftime('%Y%m%d_%H%M')}.md"
            ),
            mime="text/markdown",
        )


# =========================================================
# TAB 2: RAG ANALYTICS & EVALUATION
# =========================================================

with tab_eval:

    st.subheader("📊 Offline RAG Evaluation Suite")

    st.caption(
        "Measure retrieval quality, answer quality, and "
        "pipeline performance locally using LLM-as-a-Judge."
    )

    eval_path = Path("eval_dataset.json")
    eval_cases = []

    if eval_path.exists():

        try:

            with open(
                eval_path,
                "r",
                encoding="utf-8",
            ) as file:

                eval_cases = json.load(file)

        except Exception as exc:

            st.error(
                f"Could not read evaluation dataset: {exc}"
            )

    st.write(
        f"Loaded **{len(eval_cases)}** evaluation test cases "
        "from `eval_dataset.json`."
    )

    with st.expander("View / Edit Test Cases"):

        st.json(eval_cases)

    # -----------------------------------------------------
    # RUN EVALUATION
    # -----------------------------------------------------

    if st.button(
        "🚀 Run Full Evaluation Benchmark",
        type="primary",
    ):

        if not known_sources():

            st.warning(
                "Please upload documents before running evaluation."
            )

        elif not eval_cases:

            st.error(
                "No evaluation cases found in eval_dataset.json."
            )

        else:

            progress_bar = st.progress(
                0,
                text="Starting evaluation...",
            )

            def update_progress(current, total, message):

                progress_bar.progress(
                    current / total,
                    text=message,
                )

            def eval_answer_fn(question, chunks):

                return "".join(
                    stream_answer(
                        st.session_state.chat_model,
                        question,
                        chunks,
                    )
                )

            try:

                results = run_eval_suite(
                    dataset_path="eval_dataset.json",
                    retriever=st.session_state.retriever,
                    answer_fn=eval_answer_fn,
                    judge_model=st.session_state.chat_model,
                    progress_cb=update_progress,
                    n_results=st.session_state.n_results,
                    retrieval_kwargs={
                        "multi_query": (
                            st.session_state.enable_multi_query
                        ),
                        "hyde": (
                            st.session_state.enable_hyde
                        ),
                        "chat_model": (
                            st.session_state.chat_model
                        ),
                    },
                )

                st.session_state.last_eval_results = results

                progress_bar.empty()

                st.success(
                    "Evaluation benchmark completed!"
                )

            except Exception as exc:

                progress_bar.empty()

                st.error(
                    f"Evaluation failed: {exc}"
                )

    # -----------------------------------------------------
    # DISPLAY EVALUATION RESULTS
    # -----------------------------------------------------

    if st.session_state.last_eval_results:

        results = st.session_state.last_eval_results

        summary = summarize(results)

        st.divider()

        # -------------------------------------------------
        # RETRIEVAL METRICS
        # -------------------------------------------------

        st.subheader("1. Retrieval Performance")

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Hit Rate",
                display_metric(
                    summary["retrieval_hit_rate"],
                    percentage=True,
                ),
            )

        with col2:

            st.metric(
                "Precision@K",
                display_metric(
                    summary["avg_precision"]
                ),
            )

        with col3:

            st.metric(
                "Recall@K",
                display_metric(
                    summary["avg_recall"]
                ),
            )

        with col4:

            st.metric(
                "Mean Reciprocal Rank",
                display_metric(
                    summary["mrr"]
                ),
            )

        st.divider()

        # -------------------------------------------------
        # ANSWER QUALITY METRICS
        # -------------------------------------------------

        st.subheader("2. Answer Quality")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Average Faithfulness",
                display_metric(
                    summary["avg_faithfulness"]
                ),
            )

        with col2:

            st.metric(
                "Average Answer Relevance",
                display_metric(
                    summary["avg_relevance"]
                ),
            )

        st.divider()

        # -------------------------------------------------
        # LATENCY METRICS
        # -------------------------------------------------

        st.subheader("3. Pipeline Performance")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Retrieval Latency",
                display_metric(
                    summary["avg_retrieval_latency_ms"],
                    suffix=" ms",
                ),
            )

        with col2:

            st.metric(
                "Generation Latency",
                display_metric(
                    summary["avg_generation_latency_ms"],
                    suffix=" ms",
                ),
            )

        with col3:

            st.metric(
                "Total Latency",
                display_metric(
                    summary["avg_total_latency_ms"],
                    suffix=" ms",
                ),
            )

        st.divider()

        # -------------------------------------------------
        # DETAILED EVALUATION BREAKDOWN
        # -------------------------------------------------

        st.subheader("4. Detailed Evaluation Breakdown")

        for index, result in enumerate(results):

            with st.expander(
                f"Question {index + 1}: {result['question']}",
                expanded=(index == 0),
            ):

                st.write("**Retrieval Metrics**")

                if result["retrieval_hit"] is None:

                    st.write("Hit: N/A")

                else:

                    st.write(
                        "Hit: "
                        + (
                            "✅ Yes"
                            if result["retrieval_hit"]
                            else "❌ No"
                        )
                    )

                st.write(
                    "Precision@K: "
                    + display_metric(
                        result["precision_at_k"]
                    )
                )

                st.write(
                    "Recall@K: "
                    + display_metric(
                        result["recall_at_k"]
                    )
                )

                st.write(
                    "Reciprocal Rank: "
                    + display_metric(
                        result["reciprocal_rank"]
                    )
                )

                st.write("**Retrieved Sources**")

                st.write(
                    result["retrieved_sources"]
                )

                st.write("**Retrieved Chunk IDs**")

                st.code(
                    "\n".join(result["retrieved_ids"])
                    if result["retrieved_ids"]
                    else "No chunks retrieved."
                )

                st.divider()

                st.write("**Answer Quality**")

                st.write(
                    "Faithfulness: "
                    + display_metric(
                        result["faithfulness"]
                    )
                )

                st.caption(
                    result["faithfulness_reason"]
                )

                st.write(
                    "Answer Relevance: "
                    + display_metric(
                        result["relevance"]
                    )
                )

                st.caption(
                    result["relevance_reason"]
                )

                st.divider()

                st.write("**Latency**")

                st.write(
                    f"Retrieval: "
                    f"{result['retrieval_latency_ms']:.2f} ms"
                )

                st.write(
                    f"Generation: "
                    f"{result['generation_latency_ms']:.2f} ms"
                )

                st.write(
                    f"Total: "
                    f"{result['total_latency_ms']:.2f} ms"
                )

                st.divider()

                st.write("**Generated Answer**")

                st.info(
                    result["answer"]
                )


# =========================================================
# TAB 3: VECTOR STORE & DOCUMENT INSPECTOR
# =========================================================

with tab_inspector:

    st.subheader("🧠 Vector Store & Chunk Explorer")

    st.caption(
        "Inspect indexed ChromaDB chunks, embeddings status, "
        "and test similarity search directly."
    )

    all_chunks = st.session_state.retriever.get_all_chunks()

    st.write(
        f"Total Chunks in ChromaDB Collection: **{len(all_chunks)}**"
    )

    # -----------------------------------------------------
    # SEARCH TEST LAB
    # -----------------------------------------------------

    st.subheader("🔎 Search Test Lab")

    test_query = st.text_input(
        "Test retrieval query:",
        placeholder="Type a search query to test RRF scoring...",
    )

    if test_query:

        test_hits = st.session_state.retriever.search(
            test_query,
            n_results=st.session_state.n_results,
            multi_query=st.session_state.enable_multi_query,
            hyde=st.session_state.enable_hyde,
            chat_model=st.session_state.chat_model,
        )

        st.write(
            f"Top {len(test_hits)} Retrieved Chunks:"
        )

        for index, hit in enumerate(test_hits):

            st.markdown(
                f"**Rank #{index + 1} — "
                f"{hit['metadata'].get('source')}** "
                f'<span class="score-pill">'
                f"Score: {hit['score']:.4f}"
                f"</span>",
                unsafe_allow_html=True,
            )

            st.code(
                hit["document"]
            )

    st.divider()

    # -----------------------------------------------------
    # ALL INDEXED CHUNKS
    # -----------------------------------------------------

    st.subheader("📋 All Indexed Document Chunks")

    if all_chunks:

        for index, chunk in enumerate(all_chunks[:30]):

            metadata = chunk["metadata"] or {}

            with st.expander(
                f"Chunk #{index + 1} — "
                f"{metadata.get('source', 'Unknown')} "
                f"(ID: {chunk['id']})"
            ):

                st.json(metadata)

                st.text_area(
                    "Chunk Content",
                    chunk["document"],
                    height=100,
                    key=f"chunk_text_{index}",
                )

        if len(all_chunks) > 30:

            st.caption(
                f"Showing first 30 of {len(all_chunks)} chunks."
            )

    else:

        st.caption(
            "No chunks currently in database."
        )


# =========================================================
# TAB 4: ENGINE TUNING & CONFIGURATION
# =========================================================

with tab_settings:

    st.subheader("⚙️ Advanced RAG Hyperparameter Tuning")

    st.caption(
        "Adjust pipeline parameters to optimize retrieval "
        "precision and response generation."
    )

    col1, col2 = st.columns(2)

    # -----------------------------------------------------
    # MODEL AND RETRIEVAL SETTINGS
    # -----------------------------------------------------

    with col1:

        st.session_state.chat_model = st.text_input(
            "Ollama LLM Model",
            value=st.session_state.chat_model,
            help=(
                "Chat generation model "
                "(e.g. llama3.2, mistral, llama3, phi3)."
            ),
        )

        st.session_state.embed_model = st.text_input(
            "Ollama Embedding Model",
            value=st.session_state.embed_model,
            help=(
                "Embedding model for vector index "
                "(e.g. nomic-embed-text, mxbai-embed-large)."
            ),
        )

        st.session_state.n_results = st.slider(
            "Retrieval Top-K Chunks",
            min_value=2,
            max_value=15,
            value=st.session_state.n_results,
            help="Number of chunks passed into context window.",
        )

    # -----------------------------------------------------
    # ADVANCED RETRIEVAL SETTINGS
    # -----------------------------------------------------

    with col2:

        st.session_state.enable_multi_query = st.toggle(
            "Multi-Query Expansion",
            value=st.session_state.enable_multi_query,
            help=(
                "Generates 2 query variations and fuses "
                "RRF results to increase search recall."
            ),
        )

        st.session_state.enable_hyde = st.toggle(
            "HyDE (Hypothetical Document Embeddings)",
            value=st.session_state.enable_hyde,
            help=(
                "Generates a hypothetical passage "
                "before vector search."
            ),
        )

        st.session_state.enable_query_rewrite = st.toggle(
            "Contextual Query Rewriting",
            value=st.session_state.enable_query_rewrite,
            help=(
                "Rewrites multi-turn user follow-up questions "
                "using prior chat history."
            ),
        )

    st.success(
        "Settings apply immediately to new queries."
    )
