"""Step 5: Vector Store — Persist chunks, embeddings, and page metadata in ChromaDB."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List

import chromadb
import numpy as np

from src.config import CHROMA_COLLECTION_NAME, CHROMA_DIR
from src.step3_chunk import SemanticChunk


def build_vector_store(
    chunks: List[SemanticChunk],
    embeddings: np.ndarray,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    fresh: bool = True,
) -> chromadb.Collection:
    """Create (or rebuild) a persistent ChromaDB collection storing chunks and page numbers."""
    if fresh and chroma_dir.exists():
        shutil.rmtree(chroma_dir)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[
            {
                "page_number": int(c.page_number),
                "sentence_count": int(c.sentence_count),
                "char_count": len(c.text),
            }
            for c in chunks
        ],
    )
    return collection


def load_vector_store(
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> chromadb.Collection:
    """Load an existing ChromaDB collection."""
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_collection(name=collection_name)
