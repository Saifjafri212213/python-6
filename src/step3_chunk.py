"""Step 3: Chunk — Semantic Chunking using sentence embeddings & cosine similarity."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_MODEL_NAME,
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
    SEMANTIC_BREAKPOINT_PERCENTILE,
    SEMANTIC_SIMILARITY_FLOOR,
)
from src.step2_clean import CleanedPage


@dataclass
class SemanticChunk:
    chunk_id: str
    page_number: int
    text: str
    sentence_count: int


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")
_HEADING_RE = re.compile(r"^\d+(?:\.\d+)?\.?\s+[A-Z].{0,100}$")


def _split_into_units(page_text: str) -> List[str]:
    """Split cleaned page text into semantic sentence units while preserving headings."""
    units: List[str] = []
    for block in page_text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if _HEADING_RE.match(block):
            units.append(block)
        else:
            sents = _SENTENCE_SPLIT_RE.split(block)
            for s in sents:
                s_clean = s.strip()
                if s_clean:
                    units.append(s_clean)
    return units


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def semantic_chunk_pages(
    cleaned_pages: List[CleanedPage],
    model: SentenceTransformer | None = None,
) -> List[SemanticChunk]:
    """Group sentences on each page into semantically coherent chunks using SBERT cosine similarity."""
    if model is None:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    all_chunks: List[SemanticChunk] = []
    global_idx = 1

    for page in cleaned_pages:
        units = _split_into_units(page.cleaned_text)
        if not units:
            continue

        if len(units) == 1:
            all_chunks.append(
                SemanticChunk(
                    chunk_id=f"p{page.page_number}_c{global_idx:03d}",
                    page_number=page.page_number,
                    text=units[0],
                    sentence_count=1,
                )
            )
            global_idx += 1
            continue

        embeddings = model.encode(units, normalize_embeddings=True, show_progress_bar=False)
        similarities = [
            _cosine_similarity(embeddings[i], embeddings[i + 1])
            for i in range(len(units) - 1)
        ]

        pct_thresh = float(np.percentile(similarities, SEMANTIC_BREAKPOINT_PERCENTILE))
        threshold = max(pct_thresh, SEMANTIC_SIMILARITY_FLOOR)

        groups: List[List[str]] = [[units[0]]]
        for i, sim in enumerate(similarities):
            next_unit = units[i + 1]
            curr_text_len = sum(len(u) for u in groups[-1])
            is_heading = bool(_HEADING_RE.match(next_unit))

            should_split = (
                (sim < threshold and curr_text_len >= MIN_CHUNK_CHARS)
                or (is_heading and curr_text_len >= MIN_CHUNK_CHARS)
                or (curr_text_len + len(next_unit) > MAX_CHUNK_CHARS)
            )
            if should_split:
                groups.append([next_unit])
            else:
                groups[-1].append(next_unit)

        if len(groups) > 1 and sum(len(u) for u in groups[-1]) < MIN_CHUNK_CHARS:
            groups[-2].extend(groups[-1])
            groups.pop()

        for grp in groups:
            chunk_text = " ".join(grp)
            all_chunks.append(
                SemanticChunk(
                    chunk_id=f"p{page.page_number}_c{global_idx:03d}",
                    page_number=page.page_number,
                    text=chunk_text,
                    sentence_count=len(grp),
                )
            )
            global_idx += 1

    return all_chunks
