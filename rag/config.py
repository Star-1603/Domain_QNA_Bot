"""Central configuration for the local RAG application."""

from __future__ import annotations

import os
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

# Root project directory:
#
# Domain_QNA_Bot/
# ├── app.py
# ├── data/
# └── rag/
#     └── config.py
#
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

UPLOADS_DIR = DATA_DIR / "uploads"

CHROMA_DIR = DATA_DIR / "chroma"


# ============================================================
# OLLAMA CONFIGURATION
# ============================================================

DEFAULT_OLLAMA_URL = os.environ.get(
    "OLLAMA_BASE_URL",
    "http://127.0.0.1:11434",
)


# ============================================================
# EMBEDDING MODEL
# ============================================================

DEFAULT_EMBED_MODEL = os.environ.get(
    "OLLAMA_EMBED_MODEL",
    "nomic-embed-text",
)


# ============================================================
# CHAT / LLM MODEL
# ============================================================

DEFAULT_CHAT_MODEL = os.environ.get(
    "OLLAMA_CHAT_MODEL",
    "qwen2.5:1.5b",
)


# ============================================================
# CHROMADB CONFIGURATION
# ============================================================

CHROMA_COLLECTION = os.environ.get(
    "CHROMA_COLLECTION",
    "domain_docs",
)


# ============================================================
# DOCUMENT CHUNKING
# ============================================================

# Size of each text chunk.
#
# 1000 works well as a starting point for:
# - resumes
# - notes
# - manuals
# - reports
# - academic PDFs

CHUNK_SIZE = int(
    os.environ.get(
        "RAG_CHUNK_SIZE",
        "1000",
    )
)


# Amount of text shared between neighbouring chunks.
#
# Helps prevent information from being lost at chunk boundaries.

CHUNK_OVERLAP = int(
    os.environ.get(
        "RAG_CHUNK_OVERLAP",
        "200",
    )
)


# ============================================================
# RETRIEVAL DEFAULTS
# ============================================================

DEFAULT_TOP_K = int(
    os.environ.get(
        "RAG_TOP_K",
        "4",
    )
)


DEFAULT_SCORE_THRESHOLD = float(
    os.environ.get(
        "RAG_SCORE_THRESHOLD",
        "0.0",
    )
)


# ============================================================
# LLM GENERATION SETTINGS
# ============================================================

DEFAULT_TEMPERATURE = float(
    os.environ.get(
        "RAG_TEMPERATURE",
        "0.1",
    )
)


# Number of previous chat messages that can be supplied
# as conversational context.

MAX_HISTORY_MESSAGES = int(
    os.environ.get(
        "RAG_HISTORY_MESSAGES",
        "6",
    )
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def ollama_base_url() -> str:
    """
    Return the current Ollama server URL.

    Reading the environment variable each time allows
    Streamlit to modify OLLAMA_BASE_URL during runtime.
    """

    return os.environ.get(
        "OLLAMA_BASE_URL",
        DEFAULT_OLLAMA_URL,
    )


def ensure_dirs() -> None:
    """
    Create all directories required by the application.
    """

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    UPLOADS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    CHROMA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )