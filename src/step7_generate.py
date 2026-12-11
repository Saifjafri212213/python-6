"""Step 7: Generate answer — Grounded Anthropic / Ollama / Local Extractive generation with citations & refusal."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import requests
from anthropic import Anthropic
from sentence_transformers import SentenceTransformer

from src.config import (
    ANTHROPIC_AUTH_TOKEN,
    ANTHROPIC_BASE_URL,
    ANTHROPIC_MODEL,
    LLM_PROVIDER,
    LOCAL_SENTENCE_RELEVANCE_THRESHOLD,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    REFUSAL_PHRASE,
)
from src.step4_embed import get_embedding_model
from src.step6_retrieve import RetrievedChunk, tokenize_for_bm25

SYSTEM_PROMPT = (
    "You are a precise technical assistant answering questions strictly from the Meridian Cloud Systems "
    "Internal Operations Handbook.\n"
    "RULES (follow every rule strictly):\n"
    "1. Answer ONLY using facts explicitly stated in the provided Retrieved Context chunks.\n"
    "2. Cite the exact source page number for every fact using [Page X] notation (e.g., [Page 3]).\n"
    "3. If the retrieved context does not contain enough information to answer the question—or if the "
    "question asks about topics not covered in the retrieved chunks—you MUST refuse by replying:\n"
    f'   "{REFUSAL_PHRASE}. The retrieved pages do not contain this information."\n'
    "4. Do NOT use outside knowledge, do NOT guess, and do NOT invent policies, numbers, or commands.\n"
    "5. Verify all numeric comparisons, thresholds, and tier boundaries accurately before answering."
)

_STOPWORDS = {
    "the", "and", "for", "are", "with", "that", "this", "from", "how", "what", "when", "who",
    "which", "does", "can", "must", "our", "they", "their", "any", "not", "into", "was", "were",
    "had", "have", "has", "many", "much", "get", "one", "about", "than", "before", "after",
    "during", "only", "per", "too", "very", "just", "because", "been", "being", "will", "would",
}


@dataclass
class GenerationResult:
    answer: str
    cited_pages: List[int]
    refused: bool


def resolve_provider(provider: str = LLM_PROVIDER) -> str:
    """Resolve active generation backend ('anthropic', 'ollama', or 'local')."""
    choice = (provider or "auto").strip().lower()
    if choice in {"anthropic", "ollama", "local"}:
        return choice
    if os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY") or ANTHROPIC_AUTH_TOKEN:
        return "anthropic"
    if os.environ.get("OLLAMA_MODEL") or OLLAMA_MODEL:
        return "ollama"
    return "local"


def describe_active_llm(provider: str) -> str:
    if provider == "anthropic":
        return ANTHROPIC_MODEL
    if provider == "ollama":
        return f"ollama:{os.environ.get('OLLAMA_MODEL') or OLLAMA_MODEL}"
    return "local-grounded-extractive (set ANTHROPIC_API_KEY for claude-haiku-5.5)"


def get_llm_client() -> Anthropic:
    """Create Anthropic client using configured base URL and auth token / API key."""
    token = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY") or ANTHROPIC_AUTH_TOKEN
    if not token:
        raise RuntimeError(
            "Anthropic API credentials are not set. Set ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN "
            "in your environment or .env file to run Anthropic generation."
        )
    if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return Anthropic(
            auth_token=token,
            base_url=ANTHROPIC_BASE_URL,
            timeout=30.0,
            max_retries=2,
        )
    return Anthropic(
        api_key=token,
        base_url=ANTHROPIC_BASE_URL,
        timeout=30.0,
        max_retries=2,
    )


def format_context(chunks: List[RetrievedChunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(f"[Chunk {i} | Page {c.page_number} | ID: {c.chunk_id}]\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def is_refusal_response(text: str) -> bool:
    """Detect whether the LLM output is a refusal."""
    lower = text.lower()
    refusal_signals = [
        "cannot answer this based on the provided document",
        "not contain this information",
        "not contain enough information",
        "not mentioned in the provided",
        "not covered in the provided",
        "not in the document",
        "cannot find this information",
        "do not contain information",
        "does not contain information",
        "unable to answer",
        "no information about",
    ]
    return any(sig in lower for sig in refusal_signals)


def extract_cited_pages(text: str) -> List[int]:
    matches = re.findall(r"\[Page\s+(\d+)\]", text, flags=re.IGNORECASE)
    seen: List[int] = []
    for m in matches:
        p = int(m)
        if p not in seen:
            seen.append(p)
    return seen


def _split_chunk_sentences(chunk_text: str) -> List[str]:
    """Split a chunk into clean sentences without altering source wording."""
    raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", chunk_text)
    sents = []
    for s in raw_sents:
        s_clean = re.sub(r"\s+", " ", s).strip()
        if len(s_clean) >= 20:
            sents.append(s_clean)
    return sents or [chunk_text.strip()]


def _is_near_duplicate(candidate: str, selected_texts: List[str]) -> bool:
    c_toks = set(tokenize_for_bm25(candidate))
    if not c_toks:
        return True
    for prev in selected_texts:
        p_toks = set(tokenize_for_bm25(prev))
        if not p_toks:
            continue
        overlap = len(c_toks & p_toks) / min(len(c_toks), len(p_toks))
        if overlap >= 0.82:
            return True
    return False


def generate_answer_local(
    question: str,
    retrieved_chunks: List[RetrievedChunk],
    embed_model: Optional[SentenceTransformer] = None,
    threshold: float = LOCAL_SENTENCE_RELEVANCE_THRESHOLD,
) -> GenerationResult:
    """Generate a strictly grounded extractive answer with [Page X] citations or refusal."""
    if not retrieved_chunks:
        ans = f"{REFUSAL_PHRASE}. The retrieved pages do not contain this information."
        return GenerationResult(answer=ans, cited_pages=[], refused=True)

    if embed_model is None:
        embed_model = get_embedding_model()

    q_vec = embed_model.encode([question], normalize_embeddings=True, show_progress_bar=False)[0]
    q_tokens = {t for t in tokenize_for_bm25(question) if len(t) >= 3 and t not in _STOPWORDS}

    candidates: List[Tuple[float, float, int, int, str, set[str]]] = []
    seen_texts = set()
    for chunk_idx, chunk in enumerate(retrieved_chunks):
        for sent in _split_chunk_sentences(chunk.text):
            canon = sent.lower()
            if canon in seen_texts:
                continue
            seen_texts.add(canon)
            s_vec = embed_model.encode([sent], normalize_embeddings=True, show_progress_bar=False)[0]
            sem_sim = float(np.dot(q_vec, s_vec))
            s_tokens = set(tokenize_for_bm25(sent))
            tok_cov = len(q_tokens & s_tokens) / max(1, len(q_tokens))
            combined = 0.78 * sem_sim + 0.22 * tok_cov
            candidates.append((combined, sem_sim, chunk_idx, chunk.page_number, sent, s_tokens))

    if not candidates:
        ans = f"{REFUSAL_PHRASE}. The retrieved pages do not contain this information."
        return GenerationResult(answer=ans, cited_pages=[], refused=True)

    best_sem = max(item[1] for item in candidates)
    if best_sem < threshold:
        ans = f"{REFUSAL_PHRASE}. The retrieved pages do not contain this information."
        return GenerationResult(answer=ans, cited_pages=[], refused=True)

    # Greedily select up to 4 non-duplicate sentences that maximize semantic relevance + uncovered question-token coverage
    selected: List[Tuple[int, int, str]] = []
    selected_texts: List[str] = []
    covered_tokens: set[str] = set()
    remaining = list(candidates)

    while remaining and len(selected) < 4:
        scored_step = []
        for item in remaining:
            combined, sem_sim, chunk_idx, page_num, sent, s_tokens = item
            if _is_near_duplicate(sent, selected_texts):
                continue
            uncovered = len((q_tokens - covered_tokens) & s_tokens) / max(1, len(q_tokens))
            step_score = combined + (0.35 * uncovered if selected else 0.0)
            scored_step.append((step_score, sem_sim, uncovered, item))
        if not scored_step:
            break
        scored_step.sort(key=lambda x: x[0], reverse=True)
        top_step_score, top_sem_sim, top_uncovered, best_item = scored_step[0]
        if selected and top_sem_sim < 0.24 and top_uncovered == 0:
            break
        if selected and top_sem_sim < 0.22:
            break
        _, _, chunk_idx, page_num, sent, s_tokens = best_item
        selected.append((chunk_idx, page_num, sent))
        selected_texts.append(sent)
        covered_tokens |= (q_tokens & s_tokens)
        remaining.remove(best_item)

    selected.sort(key=lambda item: (item[1], item[0]))
    formatted_lines = [f"{sent} [Page {page_num}]" for _, page_num, sent in selected]
    answer_text = " ".join(formatted_lines)

    return GenerationResult(
        answer=answer_text,
        cited_pages=extract_cited_pages(answer_text),
        refused=False,
    )


def _generate_answer_ollama(question: str, retrieved_chunks: List[RetrievedChunk]) -> str:
    model_name = os.environ.get("OLLAMA_MODEL") or OLLAMA_MODEL
    if not model_name:
        raise RuntimeError("OLLAMA_MODEL is not set.")
    context_str = format_context(retrieved_chunks)
    user_prompt = (
        f"Retrieved Context:\n{context_str}\n\n"
        f"User Question: {question}\n\n"
        "Provide a concise, accurate answer strictly from the Retrieved Context above, "
        "citing [Page X] for every fact, or refuse if the answer is not in the retrieved context."
    )
    resp = requests.post(
        f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat",
        json={
            "model": model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=60,
    )
    resp.raise_for_status()
    return str(resp.json().get("message", {}).get("content", "")).strip()


def generate_answer(
    question: str,
    retrieved_chunks: List[RetrievedChunk],
    client: Anthropic | None = None,
    model: str = ANTHROPIC_MODEL,
    provider: str = LLM_PROVIDER,
    embed_model: Optional[SentenceTransformer] = None,
) -> GenerationResult:
    """Generate a grounded, page-cited answer or explicit refusal from top-3 retrieved chunks."""
    active = resolve_provider(provider)
    if active == "local":
        return generate_answer_local(question, retrieved_chunks, embed_model=embed_model)

    if active == "ollama":
        answer_text = _generate_answer_ollama(question, retrieved_chunks)
        return GenerationResult(
            answer=answer_text,
            cited_pages=extract_cited_pages(answer_text),
            refused=is_refusal_response(answer_text),
        )

    if client is None:
        client = get_llm_client()

    context_str = format_context(retrieved_chunks)
    user_prompt = (
        f"Retrieved Context:\n{context_str}\n\n"
        f"User Question: {question}\n\n"
        "Provide a concise, accurate answer strictly from the Retrieved Context above, "
        "citing [Page X] for every fact, or refuse if the answer is not in the retrieved context."
    )

    resp = client.messages.create(
        model=model,
        max_tokens=450,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    answer_text = "".join(
        block.text for block in resp.content if getattr(block, "type", None) == "text"
    ).strip()

    return GenerationResult(
        answer=answer_text,
        cited_pages=extract_cited_pages(answer_text),
        refused=is_refusal_response(answer_text),
    )
