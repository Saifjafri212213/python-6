"""Step 4: Embed — Encode semantic chunks using Sentence Transformers (all-MiniLM-L6-v2)."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL_NAME
from src.step3_chunk import SemanticChunk


def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load the SBERT embedding model."""
    return SentenceTransformer(model_name)


def embed_chunks(
    chunks: List[SemanticChunk],
    model: SentenceTransformer | None = None,
) -> Tuple[np.ndarray, SentenceTransformer]:
    """Generate normalized dense vector embeddings for all semantic chunks."""
    if model is None:
        model = get_embedding_model()

    texts = [c.text for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(embeddings, dtype=np.float32), model
