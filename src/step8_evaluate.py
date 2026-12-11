"""Step 8: Evaluate — Run Baseline A (plain top-3 dense) vs Pipeline B (Hybrid RRF + Steps 1-7)."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from anthropic import Anthropic
from sentence_transformers import SentenceTransformer

from src.config import ANTHROPIC_MODEL, GOLDEN_TEST_PATH, LLM_PROVIDER, RESULTS_PATH, TOP_K
from src.step4_embed import get_embedding_model
from src.step6_retrieve import HybridRetriever, RetrievedChunk, tokenize_for_bm25
from src.step7_generate import (
    extract_cited_pages,
    format_context,
    generate_answer,
    get_llm_client,
    resolve_provider,
)

_STOPWORDS = {
    "the", "and", "for", "are", "with", "that", "this", "from", "how", "what", "when", "who",
    "which", "does", "can", "must", "our", "they", "their", "any", "not", "into", "was", "were",
    "had", "have", "has", "many", "much", "get", "one", "about", "than", "before", "after",
    "during", "only", "per", "too", "very", "just", "because", "been", "being", "will", "would",
}


@dataclass
class PipelineMetrics:
    pipeline_name: str
    hit_rate_at_3: float
    mrr_at_3: float
    answer_correctness: float
    faithfulness: float
    refusal_rate: float
    wrongly_refused_in_scope: int
    avg_time_sec: float


def _parse_expected_pages(val) -> List[int]:
    if pd.isna(val) or str(val).strip() == "":
        return []
    pages: List[int] = []
    for x in str(val).split(","):
        s = x.strip()
        if not s:
            continue
        try:
            pages.append(int(float(s)))
        except ValueError:
            continue
    return pages


def _compute_retrieval_metrics(
    retrieved: List[RetrievedChunk],
    expected_pages: List[int],
) -> Tuple[float, float]:
    """Compute Hit@3 and Reciprocal Rank@3 for an answerable question."""
    if not expected_pages:
        return float("nan"), float("nan")
    retrieved_pages = [c.page_number for c in retrieved]
    hit = 1.0 if any(p in expected_pages for p in retrieved_pages) else 0.0
    rr = 0.0
    for rank, p in enumerate(retrieved_pages, start=1):
        if p in expected_pages:
            rr = 1.0 / rank
            break
    return hit, rr


def _judge_answer_local(
    reference_answer: str,
    generated_answer: str,
    retrieved_chunks: List[RetrievedChunk],
    should_refuse: bool,
    refused: bool,
    embed_model: SentenceTransformer,
) -> Tuple[float, float]:
    """Deterministic semantic + lexical evaluation judge when running in local mode."""
    if should_refuse:
        return float("nan"), (1.0 if refused else 0.0)
    if refused:
        return 0.0, 1.0

    clean_gen = re.sub(r"\[Page\s+\d+\]", "", generated_answer, flags=re.IGNORECASE).strip()
    vecs = embed_model.encode([reference_answer, clean_gen], normalize_embeddings=True, show_progress_bar=False)
    sem_sim = max(0.0, min(1.0, float(np.dot(vecs[0], vecs[1]))))

    ref_tokens = {t for t in tokenize_for_bm25(reference_answer) if len(t) >= 2 and t not in _STOPWORDS}
    gen_tokens = set(tokenize_for_bm25(clean_gen))
    tok_recall = len(ref_tokens & gen_tokens) / max(1, len(ref_tokens))

    correctness = round(max(0.0, min(1.0, 0.55 * sem_sim + 0.45 * tok_recall)), 2)

    retrieved_pages = {c.page_number for c in retrieved_chunks}
    cited_pages = set(extract_cited_pages(generated_answer))
    ctx_tokens = set(tokenize_for_bm25(" ".join(c.text for c in retrieved_chunks)))
    gen_content = {t for t in tokenize_for_bm25(clean_gen) if len(t) >= 2 and t not in _STOPWORDS}
    ctx_overlap = len(gen_content & ctx_tokens) / max(1, len(gen_content))
    valid_citations = 1.0 if (cited_pages and cited_pages.issubset(retrieved_pages)) else 0.5
    faithfulness = round(max(0.0, min(1.0, ctx_overlap * valid_citations)), 2)

    return correctness, faithfulness


def _judge_answer(
    client: Anthropic,
    question: str,
    reference_answer: str,
    generated_answer: str,
    retrieved_chunks: List[RetrievedChunk],
    should_refuse: bool,
    refused: bool,
    model: str = ANTHROPIC_MODEL,
) -> Tuple[float, float]:
    """Use LLM-as-judge to score Answer Correctness (0-1) and Faithfulness (0-1)."""
    context_str = format_context(retrieved_chunks)

    if should_refuse:
        return float("nan"), (1.0 if refused else 0.0)

    if refused:
        return 0.0, 1.0

    judge_prompt = (
        "You are an objective RAG evaluation judge. Score the Candidate Answer on two metrics from 0.0 to 1.0:\n"
        "1. answer_correctness: How accurately and completely the Candidate Answer matches the Reference Answer "
        "(1.0 = all key facts & commands/numbers match; 0.5 = partially correct; 0.0 = wrong or misses key facts).\n"
        "2. faithfulness: Whether EVERY factual claim and page citation in the Candidate Answer is directly supported "
        "by the Retrieved Context without hallucinated facts (1.0 = fully supported; 0.5 = minor unsupported detail; 0.0 = hallucinated).\n\n"
        f"Question: {question}\n\n"
        f"Reference Answer: {reference_answer}\n\n"
        f"Retrieved Context:\n{context_str}\n\n"
        f"Candidate Answer: {generated_answer}\n\n"
        'Respond ONLY with valid JSON: {"answer_correctness": <float>, "faithfulness": <float>}'
    )

    resp = client.messages.create(
        model=model,
        max_tokens=120,
        messages=[{"role": "user", "content": judge_prompt}],
    )
    raw = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            corr = max(0.0, min(1.0, float(data.get("answer_correctness", 0.0))))
            faith = max(0.0, min(1.0, float(data.get("faithfulness", 0.0))))
            return corr, faith
        except (ValueError, json.JSONDecodeError):
            pass
    return 0.0, 0.0


def run_evaluation(
    retriever: HybridRetriever,
    golden_path: Path = GOLDEN_TEST_PATH,
    results_path: Path = RESULTS_PATH,
    client: Anthropic | None = None,
    provider: str = LLM_PROVIDER,
    embed_model: Optional[SentenceTransformer] = None,
) -> Tuple[pd.DataFrame, List[PipelineMetrics]]:
    """Run Naive RAG baseline and Required pipeline over golden_test_set.csv."""
    active = resolve_provider(provider)
    if active == "anthropic" and client is None:
        client = get_llm_client()
    if embed_model is None:
        embed_model = getattr(retriever, "embed_model", None) or get_embedding_model()

    df_golden = pd.read_csv(golden_path, dtype={"expected_pages": str})
    rows: List[Dict] = []

    pipelines = [
        ("Naive RAG", retriever.retrieve_dense_only),
        ("Required", retriever.retrieve_hybrid_rrf),
    ]

    for pipe_name, retrieve_fn in pipelines:
        for _, item in df_golden.iterrows():
            qid = str(item["question_id"])
            question = str(item["question"])
            expected_pages = _parse_expected_pages(item["expected_pages"])
            ref_answer = "" if pd.isna(item["reference_answer"]) else str(item["reference_answer"])
            should_refuse = str(item["should_refuse"]).strip().lower() == "true"
            category = str(item["category"])

            t0 = time.perf_counter()
            chunks = retrieve_fn(question, top_k=TOP_K)
            gen = generate_answer(
                question,
                chunks,
                client=client,
                provider=active,
                embed_model=embed_model,
            )
            elapsed = time.perf_counter() - t0

            hit, rr = _compute_retrieval_metrics(chunks, expected_pages)
            if active == "anthropic":
                corr, faith = _judge_answer(
                    client=client,
                    question=question,
                    reference_answer=ref_answer,
                    generated_answer=gen.answer,
                    retrieved_chunks=chunks,
                    should_refuse=should_refuse,
                    refused=gen.refused,
                )
            else:
                corr, faith = _judge_answer_local(
                    reference_answer=ref_answer,
                    generated_answer=gen.answer,
                    retrieved_chunks=chunks,
                    should_refuse=should_refuse,
                    refused=gen.refused,
                    embed_model=embed_model,
                )

            rows.append(
                {
                    "pipeline": pipe_name,
                    "question_id": qid,
                    "category": category,
                    "should_refuse": should_refuse,
                    "expected_pages": ",".join(map(str, expected_pages)),
                    "retrieved_pages": ",".join(str(c.page_number) for c in chunks),
                    "retrieved_chunk_ids": ",".join(c.chunk_id for c in chunks),
                    "hit_at_3": hit,
                    "rr_at_3": rr,
                    "answer_correctness": corr,
                    "faithfulness": faith,
                    "refused": gen.refused,
                    "cited_pages": ",".join(map(str, gen.cited_pages)),
                    "latency_sec": round(elapsed, 3),
                    "question": question,
                    "generated_answer": gen.answer,
                }
            )

    df_results = pd.DataFrame(rows)
    df_results.to_csv(results_path, index=False)

    summaries: List[PipelineMetrics] = []
    for pipe_name, _ in pipelines:
        sub = df_results[df_results["pipeline"] == pipe_name]
        ans_sub = sub[sub["should_refuse"] == False]
        ref_sub = sub[sub["should_refuse"] == True]

        summaries.append(
            PipelineMetrics(
                pipeline_name=pipe_name,
                hit_rate_at_3=float(ans_sub["hit_at_3"].mean()),
                mrr_at_3=float(ans_sub["rr_at_3"].mean()),
                answer_correctness=float(ans_sub["answer_correctness"].mean()),
                faithfulness=float(sub["faithfulness"].mean()),
                refusal_rate=float(ref_sub["refused"].mean()) if len(ref_sub) else 0.0,
                wrongly_refused_in_scope=int(ans_sub["refused"].sum()) if len(ans_sub) else 0,
                avg_time_sec=float(sub["latency_sec"].mean()),
            )
        )

    return df_results, summaries
