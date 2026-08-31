"""RAG question answering using Ollama + ChromaDB."""

from __future__ import annotations

from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from rag.config import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    MAX_HISTORY_MESSAGES,
    ollama_base_url,
)

from rag.ingest import get_vectorstore


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a precise local RAG knowledge assistant.

Your job is to answer questions using the uploaded documents.

STRICT RULES:

1. Answer using ONLY the retrieved document context.

2. If the answer is not supported by the retrieved context,
   clearly say:

   "The uploaded documents do not contain enough information
   to answer this question."

3. Never invent:
   - facts
   - names
   - dates
   - marks
   - numbers
   - qualifications
   - projects
   - claims

4. Cite supporting evidence using:
   [Source 1]
   [Source 2]
   [Source 3]

5. Give the direct answer first.

6. Then provide supporting details when useful.

7. If two sources disagree, mention the disagreement.

8. Previous conversation may help understand the user's
   follow-up question, but previous conversation is NOT
   considered factual evidence.

9. The uploaded documents are the authoritative source.

10. Be concise unless the user asks for detailed explanation.


Retrieved document context:

{context}


Recent conversation:

{history}
"""


# ============================================================
# CONVERSATION HISTORY
# ============================================================

def _history_text(
    history: list[dict[str, Any]] | None,
) -> str:
    """
    Convert recent Streamlit chat history into text.

    This lets the assistant understand follow-up questions
    such as:

    "What about his projects?"
    "Explain the second one."
    """

    if not history:
        return "No previous conversation."

    recent_messages = history[-MAX_HISTORY_MESSAGES:]

    rows = []

    for message in recent_messages:

        role = str(
            message.get(
                "role",
                "user",
            )
        ).upper()

        content = str(
            message.get(
                "content",
                "",
            )
        ).strip()

        if content:
            rows.append(
                f"{role}: {content}"
            )

    if not rows:
        return "No previous conversation."

    return "\n".join(rows)


# ============================================================
# MAIN RAG FUNCTION
# ============================================================

def answer_question(
    question: str,
    *,
    embed_model: str | None = None,
    chat_model: str | None = None,
    k: int = DEFAULT_TOP_K,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    temperature: float = DEFAULT_TEMPERATURE,
    history: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Complete RAG pipeline.

    Steps:

    1. Load ChromaDB
    2. Embed user question
    3. Semantic similarity search
    4. Filter weak retrieval results
    5. Build document context
    6. Send context + question to Qwen via Ollama
    7. Return answer + structured sources
    """

    # --------------------------------------------------------
    # VALIDATE QUESTION
    # --------------------------------------------------------

    question = question.strip()

    if not question:
        return (
            "Please enter a question.",
            [],
        )


    # --------------------------------------------------------
    # LOAD VECTOR DATABASE
    # --------------------------------------------------------

    vectorstore = get_vectorstore(
        embed_model
    )

    if vectorstore is None:

        return (
            "No documents are indexed yet. "
            "Upload documents and click "
            "**Index uploaded documents** first.",
            [],
        )


    # --------------------------------------------------------
    # SEMANTIC RETRIEVAL
    # --------------------------------------------------------

    try:

        results = (
            vectorstore
            .similarity_search_with_relevance_scores(
                question,
                k=k,
            )
        )

    except Exception as exc:

        return (
            f"Retrieval failed: {exc}",
            [],
        )


    # --------------------------------------------------------
    # FILTER BY RELEVANCE
    # --------------------------------------------------------

    filtered_results = []

    for document, score in results:

        score = float(score)

        if score >= score_threshold:

            filtered_results.append(
                (
                    document,
                    score,
                )
            )


    if not filtered_results:

        return (
            "I could not find sufficiently relevant "
            "information in the uploaded documents.",
            [],
        )


    # --------------------------------------------------------
    # BUILD CONTEXT + SOURCES
    # --------------------------------------------------------

    context_parts = []

    sources = []

    for index, (
        document,
        score,
    ) in enumerate(
        filtered_results,
        start=1,
    ):

        # Source filename
        source_file = (
            document.metadata.get(
                "source_file"
            )
            or document.metadata.get(
                "source"
            )
            or "Unknown document"
        )

        # PDF page number
        page = document.metadata.get(
            "page"
        )

        if isinstance(page, int):

            page_number = page + 1

        else:

            page_number = None


        # Chunk number
        chunk_index = document.metadata.get(
            "chunk_index"
        )


        # ----------------------------------------------------
        # Human-readable location
        # ----------------------------------------------------

        location = str(
            source_file
        )

        if page_number is not None:

            location += (
                f", page {page_number}"
            )


        # ----------------------------------------------------
        # Add to LLM context
        # ----------------------------------------------------

        context_parts.append(
            f"""
[Source {index}]
Document: {location}

{document.page_content}
""".strip()
        )


        # ----------------------------------------------------
        # Source preview for Streamlit
        # ----------------------------------------------------

        snippet = (
            document.page_content[
                :500
            ]
            .replace(
                "\n",
                " ",
            )
            .strip()
        )


        sources.append(
            {
                "label": f"Source {index}",
                "file": str(source_file),
                "page": page_number,
                "chunk": chunk_index,
                "score": score,
                "snippet": snippet,
            }
        )


    # --------------------------------------------------------
    # COMBINE RETRIEVED CONTEXT
    # --------------------------------------------------------

    context = "\n\n---\n\n".join(
        context_parts
    )


    # --------------------------------------------------------
    # CONVERSATION HISTORY
    # --------------------------------------------------------

    history_text = _history_text(
        history
    )


    # --------------------------------------------------------
    # INITIALIZE LOCAL QWEN / OLLAMA
    # --------------------------------------------------------

    llm = ChatOllama(
        model=(
            chat_model
            or DEFAULT_CHAT_MODEL
        ),
        base_url=ollama_base_url(),
        temperature=temperature,
    )


    # --------------------------------------------------------
    # CREATE PROMPT
    # --------------------------------------------------------

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                SYSTEM_PROMPT,
            ),
            (
                "human",
                "{question}",
            ),
        ]
    )


    # --------------------------------------------------------
    # BUILD LANGCHAIN PIPELINE
    # --------------------------------------------------------

    chain = (
        prompt
        | llm
    )


    # --------------------------------------------------------
    # GENERATE ANSWER
    # --------------------------------------------------------

    try:

        message = chain.invoke(
            {
                "context": context,
                "history": history_text,
                "question": question,
            }
        )

    except Exception as exc:

        return (
            f"LLM generation failed: {exc}",
            sources,
        )


    # --------------------------------------------------------
    # EXTRACT TEXT
    # --------------------------------------------------------

    if hasattr(
        message,
        "content",
    ):

        answer = message.content

    else:

        answer = str(
            message
        )


    return (
        answer.strip(),
        sources,
    )