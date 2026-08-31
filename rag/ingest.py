"""Load domain files, chunk them, and persist them in ChromaDB."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_EMBED_MODEL,
    ollama_base_url,
)


# ============================================================
# FILE HASHING
# ============================================================

def _file_hash(path: Path) -> str:
    """
    Generate a SHA-256 hash for a file.

    Used to uniquely identify documents and reduce
    duplicate indexing.
    """

    hasher = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(block)

    return hasher.hexdigest()


# ============================================================
# DOCUMENT LOADING
# ============================================================

def _load_one(path: Path) -> List[Document]:
    """
    Load one supported document.

    Supported:
    - PDF
    - TXT
    - Markdown
    - DOCX
    """

    suffix = path.suffix.lower()

    # ---------------- PDF ----------------
    if suffix == ".pdf":
        docs = PyPDFLoader(str(path)).load()

    # ---------------- TXT / Markdown ----------------
    elif suffix in (".txt", ".md"):
        docs = TextLoader(
            str(path),
            encoding="utf-8",
        ).load()

    # ---------------- DOCX ----------------
    elif suffix == ".docx":
        from docx import Document as DocxDocument

        document = DocxDocument(str(path))

        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        )

        docs = [
            Document(
                page_content=text,
            )
        ]

    else:
        raise ValueError(
            f"Unsupported file type: {suffix}. "
            "Use .pdf, .txt, .md, or .docx"
        )

    # Generate one hash for the complete original file
    digest = _file_hash(path)

    # Add useful metadata to every loaded document/page
    for doc in docs:
        doc.metadata["source_file"] = path.name
        doc.metadata["file_hash"] = digest

    return docs


# ============================================================
# LOAD + CHUNK DOCUMENTS
# ============================================================

def load_and_split_files(
    paths: List[Path],
) -> List[Document]:
    """
    Load multiple documents and split them into smaller chunks.
    """

    all_docs: List[Document] = []

    # Load every uploaded file
    for path in paths:
        all_docs.extend(
            _load_one(path)
        )

    # Use chunk settings from config.py
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )

    chunks = splitter.split_documents(
        all_docs
    )

    # Assign chunk numbers for metadata/citations/debugging
    counters = {}

    for chunk in chunks:

        source = str(
            chunk.metadata.get(
                "source_file",
                "unknown",
            )
        )

        file_hash = str(
            chunk.metadata.get(
                "file_hash",
                "",
            )
        )

        key = (
            source,
            file_hash,
        )

        chunk_index = counters.get(
            key,
            0,
        )

        chunk.metadata["chunk_index"] = chunk_index

        counters[key] = chunk_index + 1

    return chunks


# ============================================================
# OLLAMA EMBEDDINGS
# ============================================================

def get_embeddings(
    model: str | None = None,
) -> OllamaEmbeddings:
    """
    Return the Ollama embedding model.
    """

    return OllamaEmbeddings(
        model=model or DEFAULT_EMBED_MODEL,
        base_url=ollama_base_url(),
    )


# ============================================================
# VECTOR STORE
# ============================================================

def get_vectorstore(
    embed_model: str | None = None,
) -> Chroma | None:
    """
    Return the existing persisted Chroma vector store.

    Returns None if no valid index currently exists.
    """

    if (
        not CHROMA_DIR.exists()
        or not any(CHROMA_DIR.iterdir())
    ):
        return None

    try:
        return Chroma(
            collection_name=CHROMA_COLLECTION,
            embedding_function=get_embeddings(
                embed_model
            ),
            persist_directory=str(
                CHROMA_DIR
            ),
        )

    except Exception:
        return None


# ============================================================
# COUNT INDEXED CHUNKS
# ============================================================

def count_indexed_chunks(
    embed_model: str | None = None,
) -> int:
    """
    Return the number of chunks currently stored in Chroma.
    """

    store = get_vectorstore(
        embed_model
    )

    if store is None:
        return 0

    try:
        result = store.get()

        return len(
            result.get(
                "ids",
                [],
            )
        )

    except Exception:
        return 0


# ============================================================
# UNIQUE CHUNK ID
# ============================================================

def _chunk_id(
    doc: Document,
) -> str:
    """
    Generate a deterministic unique ID for each chunk.

    Same document + same chunk = same ID.

    This helps prevent duplicate indexing.
    """

    raw = "|".join(
        [
            str(
                doc.metadata.get(
                    "file_hash",
                    "",
                )
            ),
            str(
                doc.metadata.get(
                    "page",
                    "",
                )
            ),
            str(
                doc.metadata.get(
                    "chunk_index",
                    "",
                )
            ),
            doc.page_content,
        ]
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


# ============================================================
# INGEST / INDEX DOCUMENTS
# ============================================================

def ingest_files(
    paths: List[Path],
    embed_model: str | None = None,
    replace: bool = False,
) -> int:
    """
    Index uploaded documents into ChromaDB.

    Parameters
    ----------
    paths:
        Files to index.

    embed_model:
        Ollama embedding model.

    replace:
        If True, completely remove the previous knowledge base
        before indexing these files.

    Returns
    -------
    int
        Number of chunks processed.
    """

    if not paths:
        return 0

    # Delete old database if requested
    if replace:
        clear_index()

    # Load + chunk documents
    chunks = load_and_split_files(
        paths
    )

    if not chunks:
        return 0

    # Create deterministic IDs
    ids = [
        _chunk_id(chunk)
        for chunk in chunks
    ]

    embeddings = get_embeddings(
        embed_model
    )

    # Try loading existing vector database
    store = get_vectorstore(
        embed_model
    )

    # ========================================================
    # EXISTING DATABASE
    # ========================================================

    if store is not None:

        # Delete chunks with identical IDs first.
        #
        # This prevents:
        #
        # Resume.pdf -> index
        # Resume.pdf -> index again
        #
        # from producing duplicate vectors.
        try:
            store.delete(
                ids=ids
            )

        except Exception:
            pass

        store.add_documents(
            documents=chunks,
            ids=ids,
        )

    # ========================================================
    # NEW DATABASE
    # ========================================================

    else:

        CHROMA_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            ids=ids,
            persist_directory=str(
                CHROMA_DIR
            ),
            collection_name=CHROMA_COLLECTION,
        )

    return len(chunks)


# ============================================================
# CLEAR VECTOR DATABASE
# ============================================================

def clear_index() -> None:
    """
    Clear the Chroma collection safely.

    We delete the Chroma collection instead of deleting
    the complete Chroma directory.

    This avoids Windows WinError 32 when Chroma files
    are still being used by the Python process.
    """

    import chromadb

    # Nothing to clear
    if not CHROMA_DIR.exists():
        CHROMA_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )
        return

    try:

        client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        # Get existing collection names
        collections = client.list_collections()

        collection_names = []

        for collection in collections:

            if isinstance(collection, str):
                collection_names.append(
                    collection
                )

            else:
                name = getattr(
                    collection,
                    "name",
                    None,
                )

                if name:
                    collection_names.append(
                        name
                    )

        # Delete only our RAG collection
        if CHROMA_COLLECTION in collection_names:

            client.delete_collection(
                name=CHROMA_COLLECTION
            )

    except Exception as exc:

        raise RuntimeError(
            f"Could not clear Chroma index: {exc}"
        ) from exc