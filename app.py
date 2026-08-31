"""
RAGForge AI
Interactive Local RAG Knowledge Assistant.

Features:
- Upload PDF / TXT / MD / DOCX
- Ollama model auto-detection
- ChromaDB indexing
- Semantic retrieval
- Relevance threshold
- Source citations
- Conversation history
- Quick actions
- Chat export
- Attractive Streamlit dashboard
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from rag.chat import answer_question

from rag.config import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    UPLOADS_DIR,
    ensure_dirs,
)

from rag.ingest import (
    clear_index,
    count_indexed_chunks,
    ingest_files,
)

from rag.ollama_health import (
    list_local_models,
    require_models,
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="RAGForge AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM DASHBOARD THEME
# ============================================================

# Use HTML only for CSS.
# All visible page content below uses native Streamlit widgets.

st.markdown(
    """
<style>

/* ==========================================================
   GLOBAL APPLICATION BACKGROUND
========================================================== */

.stApp {
    background:
        radial-gradient(
            circle at 8% 5%,
            rgba(79, 70, 229, 0.18),
            transparent 28%
        ),
        radial-gradient(
            circle at 92% 16%,
            rgba(147, 51, 234, 0.14),
            transparent 30%
        ),
        radial-gradient(
            circle at 55% 100%,
            rgba(6, 182, 212, 0.09),
            transparent 35%
        ),
        linear-gradient(
            135deg,
            #050816 0%,
            #090e1c 45%,
            #101827 100%
        );

    color: #f8fafc;
}


/* ==========================================================
   MAIN PAGE CONTAINER
========================================================== */

.block-container {
    max-width: 1500px;
    padding-top: 1.5rem;
    padding-bottom: 5rem;
}


/* ==========================================================
   SIDEBAR
========================================================== */

section[data-testid="stSidebar"] {
    background:
        linear-gradient(
            180deg,
            rgba(8, 13, 27, 0.98),
            rgba(15, 23, 42, 0.98)
        );

    border-right:
        1px solid rgba(148, 163, 184, 0.12);
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.1rem;
}


/* ==========================================================
   TITLES
========================================================== */

h1 {
    font-weight: 800 !important;
    letter-spacing: -0.035em !important;
}

h2,
h3 {
    letter-spacing: -0.02em !important;
}


/* ==========================================================
   METRIC CARDS
========================================================== */

div[data-testid="stMetric"] {
    background:
        linear-gradient(
            145deg,
            rgba(30, 41, 59, 0.76),
            rgba(15, 23, 42, 0.74)
        );

    border:
        1px solid rgba(148, 163, 184, 0.14);

    padding: 20px;

    border-radius: 18px;

    backdrop-filter: blur(14px);

    box-shadow:
        0 10px 30px rgba(0, 0, 0, 0.20);

    transition:
        transform 0.2s ease,
        border-color 0.2s ease,
        box-shadow 0.2s ease;
}


div[data-testid="stMetric"]:hover {
    transform: translateY(-4px);

    border-color:
        rgba(129, 140, 248, 0.50);

    box-shadow:
        0 16px 35px rgba(0, 0, 0, 0.30);
}


div[data-testid="stMetricLabel"] {
    color: #94a3b8;
}


div[data-testid="stMetricValue"] {
    font-weight: 800;

    background:
        linear-gradient(
            90deg,
            #818cf8,
            #c084fc,
            #22d3ee
        );

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}


/* ==========================================================
   BUTTONS
========================================================== */

.stButton > button {
    border-radius: 12px;

    border:
        1px solid rgba(148, 163, 184, 0.18);

    background:
        linear-gradient(
            135deg,
            rgba(30, 41, 59, 0.96),
            rgba(15, 23, 42, 0.96)
        );

    color: #f8fafc;

    font-weight: 600;

    min-height: 43px;

    transition:
        all 0.20s ease;

    box-shadow:
        0 4px 12px rgba(0, 0, 0, 0.14);
}


.stButton > button:hover {
    border-color: #818cf8;

    transform: translateY(-2px);

    box-shadow:
        0 8px 22px rgba(79, 70, 229, 0.25);
}


/* Primary action button */

button[kind="primary"] {
    background:
        linear-gradient(
            90deg,
            #4f46e5,
            #7c3aed
        ) !important;

    border: none !important;

    color: white !important;

    font-weight: 700 !important;
}


button[kind="primary"]:hover {
    background:
        linear-gradient(
            90deg,
            #6366f1,
            #8b5cf6
        ) !important;
}


/* ==========================================================
   CHAT MESSAGE CARDS
========================================================== */

div[data-testid="stChatMessage"] {
    background:
        linear-gradient(
            135deg,
            rgba(15, 23, 42, 0.70),
            rgba(30, 41, 59, 0.48)
        );

    border:
        1px solid rgba(148, 163, 184, 0.12);

    border-radius: 18px;

    padding: 14px 16px;

    margin-bottom: 12px;

    backdrop-filter: blur(12px);

    box-shadow:
        0 8px 24px rgba(0, 0, 0, 0.15);
}


/* ==========================================================
   CHAT INPUT
========================================================== */

div[data-testid="stChatInput"] {
    background:
        rgba(15, 23, 42, 0.95);

    border:
        1px solid rgba(129, 140, 248, 0.35);

    border-radius: 18px;

    box-shadow:
        0 10px 28px rgba(0, 0, 0, 0.25);
}


/* ==========================================================
   FILE UPLOADER
========================================================== */

section[data-testid="stFileUploaderDropzone"] {
    background:
        rgba(30, 41, 59, 0.48);

    border:
        1px dashed rgba(129, 140, 248, 0.55);

    border-radius: 16px;

    transition:
        all 0.2s ease;
}


section[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #818cf8;

    background:
        rgba(79, 70, 229, 0.10);
}


/* ==========================================================
   INPUT BOXES
========================================================== */

div[data-baseweb="input"] {
    background:
        rgba(15, 23, 42, 0.86) !important;

    border-radius: 10px !important;
}


/* ==========================================================
   SELECT BOX
========================================================== */

div[data-baseweb="select"] > div {
    background:
        rgba(15, 23, 42, 0.86);

    border-radius: 10px;
}


/* ==========================================================
   EXPANDERS
========================================================== */

details {
    background:
        rgba(15, 23, 42, 0.58);

    border:
        1px solid rgba(148, 163, 184, 0.12);

    border-radius: 14px;
}


/* ==========================================================
   STATUS BOXES
========================================================== */

div[data-testid="stAlert"] {
    border-radius: 14px;

    border:
        1px solid rgba(148, 163, 184, 0.12);

    backdrop-filter: blur(10px);
}


/* ==========================================================
   DOWNLOAD BUTTON
========================================================== */

.stDownloadButton > button {
    border-radius: 12px;
    min-height: 42px;
}


/* ==========================================================
   DIVIDERS
========================================================== */

hr {
    border-color:
        rgba(148, 163, 184, 0.12);
}


/* ==========================================================
   SCROLLBAR
========================================================== */

::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}

::-webkit-scrollbar-track {
    background:
        rgba(15, 23, 42, 0.4);
}

::-webkit-scrollbar-thumb {
    background:
        linear-gradient(
            #6366f1,
            #8b5cf6
        );

    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: #818cf8;
}


/* ==========================================================
   HIDE STREAMLIT FOOTER
========================================================== */

footer {
    visibility: hidden;
}


/* ==========================================================
   MOBILE
========================================================== */

@media (max-width: 768px) {

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

}

</style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# INITIALIZE DIRECTORIES
# ============================================================

ensure_dirs()


# ============================================================
# SAFE DEFAULT VALUES
# ============================================================

# These guarantee that the dashboard can render even if
# Ollama or ChromaDB temporarily fails.

indexed_count = 0

top_k = DEFAULT_TOP_K

score_threshold = DEFAULT_SCORE_THRESHOLD

temperature = DEFAULT_TEMPERATURE

base_url = DEFAULT_OLLAMA_URL

embed_model = DEFAULT_EMBED_MODEL

chat_model = DEFAULT_CHAT_MODEL

installed_models: list[str] = []


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# HELPER: SELECT BEST DEFAULT MODEL
# ============================================================

def preferred_model_index(
    models: list[str],
    preferred: str,
) -> int:
    """
    Find the best matching installed model.

    Example:

    preferred:
        nomic-embed-text

    installed:
        nomic-embed-text:latest
    """

    if not models:
        return 0

    # Exact match
    if preferred in models:
        return models.index(preferred)

    # Match untagged default to tagged Ollama model
    for index, model in enumerate(models):

        if model.startswith(
            f"{preferred}:"
        ):
            return index

    return 0


# ============================================================
# HELPER: RENDER SOURCES
# ============================================================

def render_sources(
    sources: list[dict],
) -> None:
    """
    Display retrieved evidence with:
    - filename
    - page
    - chunk
    - relevance score
    - source snippet
    """

    if not sources:
        return

    with st.expander(
        f"📚 Evidence & Sources ({len(sources)})",
        expanded=False,
    ):

        for source in sources:

            file_name = source.get(
                "file",
                "Unknown document",
            )

            page = source.get(
                "page"
            )

            chunk = source.get(
                "chunk"
            )

            score = float(
                source.get(
                    "score",
                    0.0,
                )
            )

            snippet = source.get(
                "snippet",
                "",
            )

            label = source.get(
                "label",
                "Source",
            )

            st.markdown(
                f"#### 🔹 {label}"
            )

            st.markdown(
                f"**{file_name}**"
            )

            metadata = []

            if page is not None:
                metadata.append(
                    f"Page {page}"
                )

            if chunk is not None:
                metadata.append(
                    f"Chunk {chunk}"
                )

            metadata.append(
                f"Relevance {score:.3f}"
            )

            st.caption(
                " · ".join(metadata)
            )

            if snippet:

                st.write(
                    snippet
                )

            st.divider()


# ============================================================
# HELPER: EXPORT CONVERSATION
# ============================================================

def chat_as_markdown() -> str:
    """
    Export chat conversation as Markdown.
    """

    output = [
        "# RAGForge AI Chat Export",
        "",
    ]

    for message in st.session_state.messages:

        role = message.get(
            "role",
            "assistant",
        )

        content = message.get(
            "content",
            "",
        )

        if role == "user":
            heading = "User"

        else:
            heading = "RAGForge AI"

        output.append(
            f"## {heading}"
        )

        output.append(
            content
        )

        output.append("")

        # Add sources underneath assistant messages
        if (
            role == "assistant"
            and message.get("sources")
        ):

            output.append(
                "### Sources"
            )

            for source in message["sources"]:

                file_name = source.get(
                    "file",
                    "Unknown",
                )

                page = source.get(
                    "page"
                )

                score = float(
                    source.get(
                        "score",
                        0.0,
                    )
                )

                source_line = (
                    f"- {file_name}"
                )

                if page is not None:

                    source_line += (
                        f", page {page}"
                    )

                source_line += (
                    f" — relevance {score:.3f}"
                )

                output.append(
                    source_line
                )

            output.append("")

    return "\n".join(
        output
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    # ========================================================
    # SIDEBAR HEADER
    # ========================================================

    st.markdown(
        "## ⚙️ RAG Control Center"
    )

    st.caption(
        "Local AI configuration & knowledge management"
    )

    st.divider()


    # ========================================================
    # OLLAMA
    # ========================================================

    st.markdown(
        "### 🦙 Ollama"
    )

    ollama_base = st.text_input(
        "Ollama URL",
        value=DEFAULT_OLLAMA_URL,
        help=(
            "Default local Ollama server: "
            "http://127.0.0.1:11434"
        ),
    )

    base_url = (
        ollama_base.strip()
        or DEFAULT_OLLAMA_URL
    )

    # Make the selected URL available to other modules
    os.environ[
        "OLLAMA_BASE_URL"
    ] = base_url


    # ========================================================
    # DETECT INSTALLED MODELS
    # ========================================================

    try:

        installed_models = (
            list_local_models(
                base_url
            )
        )

        st.success(
            "🟢 Ollama connected"
        )

        st.caption(
            f"{len(installed_models)} "
            "installed model(s) detected"
        )

    except Exception as exc:

        installed_models = []

        st.error(
            f"🔴 Ollama unavailable\n\n{exc}"
        )


    # ========================================================
    # SEPARATE EMBEDDING AND CHAT MODELS
    # ========================================================

    embedding_models = [
        model
        for model in installed_models
        if "embed" in model.lower()
    ]

    chat_models = [
        model
        for model in installed_models
        if "embed" not in model.lower()
    ]


    # ========================================================
    # EMBEDDING MODEL
    # ========================================================

    if embedding_models:

        embed_index = (
            preferred_model_index(
                embedding_models,
                DEFAULT_EMBED_MODEL,
            )
        )

        embed_model = st.selectbox(
            "Embedding model",
            options=embedding_models,
            index=embed_index,
            help=(
                "Converts documents and questions "
                "into numerical vectors."
            ),
        )

    else:

        embed_model = st.text_input(
            "Embedding model",
            value=DEFAULT_EMBED_MODEL,
            help="Example: nomic-embed-text",
        )


    # ========================================================
    # CHAT MODEL
    # ========================================================

    if chat_models:

        chat_index = (
            preferred_model_index(
                chat_models,
                DEFAULT_CHAT_MODEL,
            )
        )

        chat_model = st.selectbox(
            "Chat model",
            options=chat_models,
            index=chat_index,
            help=(
                "Local LLM used to generate "
                "the final grounded answer."
            ),
        )

    else:

        chat_model = st.text_input(
            "Chat model",
            value=DEFAULT_CHAT_MODEL,
            help="Example: qwen2.5:1.5b",
        )


    # ========================================================
    # RETRIEVAL SETTINGS
    # ========================================================

    st.divider()

    with st.expander(
        "🎛️ Retrieval Settings",
        expanded=False,
    ):

        top_k = st.slider(
            "Chunks to retrieve",
            min_value=1,
            max_value=12,
            value=DEFAULT_TOP_K,
            help=(
                "Maximum number of document chunks "
                "retrieved for each question."
            ),
        )

        score_threshold = st.slider(
            "Minimum relevance",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_SCORE_THRESHOLD,
            step=0.05,
            help=(
                "Retrieved chunks below this relevance "
                "score will be ignored."
            ),
        )

        temperature = st.slider(
            "Answer creativity",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_TEMPERATURE,
            step=0.1,
            help=(
                "For factual RAG, keep this around "
                "0.0 to 0.2."
            ),
        )


    # ========================================================
    # KNOWLEDGE BASE
    # ========================================================

    st.divider()

    st.markdown(
        "### 📄 Knowledge Base"
    )

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=[
            "pdf",
            "txt",
            "md",
            "docx",
        ],
        accept_multiple_files=True,
        help=(
            "Upload one or more files "
            "to build your local knowledge base."
        ),
    )

    replace_index = st.checkbox(
        "Replace existing index",
        value=False,
        help=(
            "Remove previously indexed documents "
            "before indexing the uploaded files."
        ),
    )


    # ========================================================
    # INDEX DOCUMENTS
    # ========================================================

    if st.button(
        "⚡ Build Knowledge Index",
        type="primary",
        use_container_width=True,
    ):

        if not uploaded_files:

            st.warning(
                "Please select at least one document."
            )

        else:

            try:

                # Ensure embedding model is available
                require_models(
                    base_url,
                    [embed_model],
                )

                paths: list[Path] = []


                # Save uploaded files locally
                for uploaded_file in uploaded_files:

                    # Prevent unsafe paths
                    safe_name = Path(
                        uploaded_file.name
                    ).name

                    destination = (
                        UPLOADS_DIR
                        / safe_name
                    )

                    destination.write_bytes(
                        uploaded_file.getvalue()
                    )

                    paths.append(
                        destination
                    )


                # =================================================
                # INDEX PROGRESS
                # =================================================

                with st.status(
                    "Building your AI knowledge base...",
                    expanded=True,
                ) as status:

                    st.write(
                        "📄 Reading uploaded documents..."
                    )

                    st.write(
                        "✂️ Splitting content into "
                        "retrieval chunks..."
                    )

                    st.write(
                        "🧠 Generating local embeddings "
                        f"with `{embed_model}`..."
                    )

                    chunks_indexed = ingest_files(
                        paths,
                        embed_model=embed_model,
                        replace=replace_index,
                    )

                    status.update(
                        label=(
                            f"✅ Indexed "
                            f"{chunks_indexed} chunks "
                            f"from {len(paths)} file(s)"
                        ),
                        state="complete",
                        expanded=False,
                    )


                st.success(
                    "Knowledge base updated successfully."
                )

                st.rerun()

            except Exception as exc:

                st.error(
                    f"Indexing failed: {exc}"
                )


    # ========================================================
    # CURRENT INDEX STATUS
    # ========================================================

    try:

        indexed_count = (
            count_indexed_chunks(
                embed_model
            )
        )

    except Exception as exc:

        indexed_count = 0

        st.warning(
            f"Could not read index status: {exc}"
        )


    if indexed_count > 0:

        st.success(
            f"✅ Knowledge base ready\n\n"
            f"**{indexed_count} chunks indexed**"
        )

    else:

        st.info(
            "📭 No documents indexed yet."
        )


    # ========================================================
    # MANAGEMENT BUTTONS
    # ========================================================

    clear_index_col, clear_chat_col = (
        st.columns(2)
    )


    with clear_index_col:

        if st.button(
            "🗑️ Clear Index",
            use_container_width=True,
            help="Delete indexed knowledge.",
        ):

            try:

                clear_index()

                st.success(
                    "Knowledge index cleared."
                )

                st.rerun()

            except Exception as exc:

                st.error(
                    f"Could not clear index: {exc}"
                )


    with clear_chat_col:

        if st.button(
            "🧹 Clear Chat",
            use_container_width=True,
            help="Clear current conversation.",
        ):

            st.session_state.messages = []

            st.rerun()


    # ========================================================
    # EXPORT CHAT
    # ========================================================

    if st.session_state.messages:

        st.download_button(
            label="⬇️ Export Conversation",
            data=chat_as_markdown(),
            file_name="ragforge_chat.md",
            mime="text/markdown",
            use_container_width=True,
        )


# ============================================================
# MAIN DASHBOARD HEADER
# ============================================================

st.caption(
    "LOCAL AI • PRIVATE RAG • DOCUMENT INTELLIGENCE"
)

st.title(
    "🧠 RAGForge AI"
)

st.markdown(
    """
Turn your documents into an intelligent, searchable **local AI
knowledge assistant**.

Retrieve evidence, ask follow-up questions, and generate grounded
answers from your own knowledge base — without sending your
documents to a cloud LLM.
"""
)


# ============================================================
# SYSTEM STATUS
# ============================================================

st.markdown(
    "### System Status"
)

status_1, status_2, status_3 = (
    st.columns(3)
)


with status_1:

    if installed_models:

        st.success(
            "🟢 Ollama Online"
        )

    else:

        st.error(
            "🔴 Ollama Offline"
        )


with status_2:

    if indexed_count > 0:

        st.success(
            "🟢 Knowledge Base Ready"
        )

    else:

        st.info(
            "⚪ Knowledge Base Empty"
        )


with status_3:

    st.info(
        "🔒 Local Processing"
    )


# ============================================================
# DASHBOARD METRICS
# ============================================================

metric_1, metric_2, metric_3 = (
    st.columns(3)
)


with metric_1:

    st.metric(
        label="📚 Knowledge Chunks",
        value=indexed_count,
        help=(
            "Number of text chunks currently "
            "stored in ChromaDB."
        ),
    )


with metric_2:

    st.metric(
        label="💬 Messages",
        value=len(
            st.session_state.messages
        ),
        help=(
            "Number of messages in the "
            "current chat session."
        ),
    )


with metric_3:

    st.metric(
        label="🔎 Retrieval Top-K",
        value=top_k,
        help=(
            "Maximum number of document chunks "
            "retrieved for each query."
        ),
    )


# ============================================================
# QUICK INTELLIGENCE
# ============================================================

st.markdown(
    "## ⚡ Quick Intelligence"
)

st.caption(
    "Instantly analyze your indexed knowledge base."
)


quick_1, quick_2, quick_3, quick_4 = (
    st.columns(4)
)


quick_prompt = None


quick_actions_disabled = (
    indexed_count == 0
)


with quick_1:

    if st.button(
        "✨ Summary",
        use_container_width=True,
        disabled=quick_actions_disabled,
        help="Generate a grounded document summary.",
    ):

        quick_prompt = (
            "Summarize the most important information "
            "in the indexed documents. "
            "Organize the answer clearly and cite "
            "the supporting sources."
        )


with quick_2:

    if st.button(
        "🔑 Key Points",
        use_container_width=True,
        disabled=quick_actions_disabled,
        help="Extract the main points.",
    ):

        quick_prompt = (
            "List the most important key points "
            "from the indexed documents. "
            "Group related information where useful "
            "and cite the supporting sources."
        )


with quick_3:

    if st.button(
        "🧠 Generate Q&A",
        use_container_width=True,
        disabled=quick_actions_disabled,
        help="Generate questions and answers.",
    ):

        quick_prompt = (
            "Create 5 useful questions and answers "
            "based only on the indexed documents. "
            "Do not invent any information."
        )


with quick_4:

    if st.button(
        "📊 Extract Facts",
        use_container_width=True,
        disabled=quick_actions_disabled,
        help="Extract important factual information.",
    ):

        quick_prompt = (
            "Extract the most important names, dates, "
            "numbers, facts and key details from the "
            "indexed documents. Cite the supporting sources."
        )


if indexed_count == 0:

    st.caption(
        "Upload and index at least one document "
        "to enable Quick Intelligence."
    )


st.divider()


# ============================================================
# CHAT SECTION
# ============================================================

st.markdown(
    "## 💬 Ask Your Knowledge Base"
)

st.caption(
    "Answers are generated using retrieved evidence "
    "from your indexed documents."
)


# ============================================================
# DISPLAY PREVIOUS CONVERSATION
# ============================================================

for message in st.session_state.messages:

    role = message.get(
        "role",
        "assistant",
    )

    content = message.get(
        "content",
        "",
    )

    with st.chat_message(
        role
    ):

        st.markdown(
            content
        )

        if role == "assistant":

            render_sources(
                message.get(
                    "sources",
                    [],
                )
            )


# ============================================================
# USER CHAT INPUT
# ============================================================

typed_prompt = st.chat_input(
    "Ask anything about your documents...",
    disabled=(indexed_count == 0),
)


# Quick button or manually typed message
prompt = (
    quick_prompt
    or typed_prompt
)


# ============================================================
# PROCESS USER QUESTION
# ============================================================

if prompt:

    # --------------------------------------------------------
    # SAVE USER MESSAGE
    # --------------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )


    # --------------------------------------------------------
    # DISPLAY USER MESSAGE
    # --------------------------------------------------------

    with st.chat_message(
        "user"
    ):

        st.markdown(
            prompt
        )


    # --------------------------------------------------------
    # GENERATE ASSISTANT RESPONSE
    # --------------------------------------------------------

    with st.chat_message(
        "assistant"
    ):

        try:

            # Make sure required models are installed
            require_models(
                base_url,
                [
                    embed_model,
                    chat_model,
                ],
            )


            with st.spinner(
                "🔎 Retrieving evidence and "
                "generating a grounded answer..."
            ):

                answer, sources = (
                    answer_question(
                        prompt,
                        embed_model=embed_model,
                        chat_model=chat_model,
                        k=top_k,
                        score_threshold=score_threshold,
                        temperature=temperature,

                        # Previous messages only.
                        # Do not duplicate current prompt.
                        history=(
                            st.session_state.messages[
                                :-1
                            ]
                        ),
                    )
                )


        except Exception as exc:

            answer = (
                f"**Error:** {exc}"
            )

            sources = []


        # ----------------------------------------------------
        # DISPLAY ANSWER
        # ----------------------------------------------------

        st.markdown(
            answer
        )


        # ----------------------------------------------------
        # DISPLAY SUPPORTING SOURCES
        # ----------------------------------------------------

        render_sources(
            sources
        )


    # --------------------------------------------------------
    # SAVE ASSISTANT RESPONSE
    # --------------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )