"""Optional ChromaDB document retrieval for NARRATHEX."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable


class RAGStoreError(RuntimeError):
    """Raised when optional RAG dependencies or storage fail."""


def _chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    current = 0
    while current < len(words):
        chunk = " ".join(words[current : current + chunk_size])
        chunks.append(chunk)
        current += step
    return chunks


def add_documents(files: Iterable[tuple[str, bytes]], persist_dir: str = ".chroma") -> int:
    """Index uploaded TXT, MD, or PDF documents and return chunk count."""
    try:
        import chromadb
    except ImportError as exc:
        raise RAGStoreError("ChromaDB is not installed.") from exc

    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(name="mythosmind_notes")
    chunk_count = 0

    for filename, data in files:
        suffix = Path(filename).suffix.lower()
        if suffix == ".pdf":
            try:
                from pypdf import PdfReader
                import io

                text = "\n".join(
                    page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages
                )
            except Exception as exc:
                raise RAGStoreError(f"Could not read PDF '{filename}': {exc}") from exc
        elif suffix in {".txt", ".md"}:
            text = data.decode("utf-8", errors="replace")
        else:
            continue

        chunks = _chunk_text(text)
        if not chunks:
            continue
        base = hashlib.sha256(data).hexdigest()[:12]
        ids = [f"{base}-{index}" for index in range(len(chunks))]
        metadatas = [{"source": filename} for _ in chunks]
        collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
        chunk_count += len(chunks)

    return chunk_count


def retrieve(query: str, persist_dir: str = ".chroma", limit: int = 4) -> str:
    """Retrieve relevant note passages; returns a friendly empty string on no data."""
    if not os.path.isdir(persist_dir):
        return ""
    try:
        import chromadb

        client = chromadb.PersistentClient(path=persist_dir)
        collection = client.get_collection(name="mythosmind_notes")
        result = collection.query(query_texts=[query], n_results=min(limit, 10))
        documents = result.get("documents", [[]])
        metadatas = result.get("metadatas", [[]])
        if not documents or not documents[0]:
            return ""
        passages: list[str] = []
        for text, metadata in zip(documents[0], metadatas[0]):
            source = metadata.get("source", "uploaded note") if metadata else "uploaded note"
            passages.append(f"[Source: {source}] {text}")
        return "\n\n".join(passages)
    except Exception:
        return ""

