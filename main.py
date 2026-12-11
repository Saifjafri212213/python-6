"""End-to-end runner matching the Terminal Output Guide (STEP 0 through STEP 8 + RUN COMPLETE)."""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

import logging

logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

import argparse
import importlib.metadata
import io
import platform
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime

import pandas as pd

from src.config import (
    CASE_STUDY_LABEL,
    CHROMA_COLLECTION_NAME,
    DENSE_RELEVANCE_THRESHOLD,
    EMBEDDING_MODEL_NAME,
    GOLDEN_TEST_PATH,
    LLM_PROVIDER,
    LOCAL_SENTENCE_RELEVANCE_THRESHOLD,
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
    PDF_PATH,
    RESULTS_PATH,
    RRF_K,
    SEMANTIC_BREAKPOINT_PERCENTILE,
    SEMANTIC_SIMILARITY_FLOOR,
    STUDENT_TEAM,
    TERMINAL_OUTPUT_PATH,
    TOP_K,
)
from src.pdf_generator import generate_scanned_pdf
from src.step1_ocr import load_and_extract_ocr
from src.step2_clean import clean_ocr_pages
from src.step3_chunk import semantic_chunk_pages
from src.step4_embed import embed_chunks, get_embedding_model
from src.step5_store import build_vector_store
from src.step6_retrieve import HybridRetriever
from src.step7_generate import describe_active_llm, generate_answer, get_llm_client, resolve_provider
from src.step8_evaluate import run_evaluation

DEMO_Q1 = (
    "Our deployment failed on Friday afternoon at 15:30 UTC because a release was blocked—"
    "when are standard production deployments allowed and who must approve an emergency fix during a freeze?"
)
DEMO_Q2 = (
    "An enterprise customer's integration is failing with ERR-429-QUOTA during their product launch—"
    "how can we verify the error came from the edge gateway and temporarily raise their limit?"
)
DEMO_Q3_OUT_OF_SCOPE = (
    "What is the corporate Wi-Fi password and guest network VLAN for the Frankfurt office?"
)


class _TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def _pkg_ver(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "installed"


def run_pipeline(
    student: str = STUDENT_TEAM,
    demo_mode: bool = False,
    instructor_question: str | None = None,
    skip_eval: bool = False,
    skip_llm: bool = False,
    provider: str = LLM_PROVIDER,
) -> None:
    run_t0 = time.perf_counter()
    started_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    active_provider = resolve_provider(provider)
    llm_label = describe_active_llm(active_provider)

    # =========================================================================
    # STEP 0: RUN INFO
    # =========================================================================
    libs = [
        f"pymupdf=={_pkg_ver('pymupdf')}",
        f"pytesseract=={_pkg_ver('pytesseract')}",
        f"pillow=={_pkg_ver('pillow')}",
        f"sentence-transformers=={_pkg_ver('sentence-transformers')}",
        f"chromadb=={_pkg_ver('chromadb')}",
        f"rank-bm25=={_pkg_ver('rank-bm25')}",
        f"anthropic=={_pkg_ver('anthropic')}",
        f"pandas=={_pkg_ver('pandas')}",
        f"numpy=={_pkg_ver('numpy')}",
    ]
    print("========== STEP 0: RUN INFO ==========")
    print(f"Student / team : {student}")
    print(f"Case study     : {CASE_STUDY_LABEL}")
    print(f"Python version : {platform.python_version()}")
    print(f"Libraries      : {', '.join(libs)}")
    print(f"LLM used       : {llm_label}")
    print(f"Run started    : {started_str}")
    print()

    pdf_path = generate_scanned_pdf(PDF_PATH)

    # =========================================================================
    # STEP 1: LOAD & EXTRACT
    # =========================================================================
    ocr_pages = load_and_extract_ocr(pdf_path=pdf_path)
    total_chars = sum(p.ocr_char_count for p in ocr_pages)
    print("========== STEP 1: LOAD & EXTRACT ==========")
    print(f"File: {pdf_path.name}")
    print(f"Pages loaded: {len(ocr_pages)}")
    print("Page | Characters extracted | Method used")
    for p in ocr_pages:
        print(f"{p.page_number:<4} | {p.ocr_char_count:<20} | pytesseract OCR (embedded PDF chars: {p.embedded_pdf_chars})")
    print(f"Total characters: {total_chars}")
    print()

    # =========================================================================
    # STEP 2: CLEAN
    # =========================================================================
    clean_report = clean_ocr_pages(ocr_pages)
    chars_after = sum(p.cleaned_char_count for p in clean_report.pages)
    print("========== STEP 2: CLEAN ==========")
    print(f"Characters before cleaning: {total_chars}")
    print(f"Characters after cleaning : {chars_after}")
    print(f"{'Method':<31} | {'What was removed or fixed':<42} | Count")
    print(f"{'Text Normalization':<31} | {'NFKC, smart quotes, dashes, soft-hyphens':<42} | {clean_report.normalized_chars_changed}")
    print(f"{'Header & Footer Removal':<31} | {'Recurring top/bottom document banners':<42} | {clean_report.headers_footers_removed}")
    print(f"{'Page Number Removal':<31} | {'Stripped body page labels (kept metadata)':<42} | {clean_report.page_numbers_removed}")
    print(f"{'Whitespace Cleaning':<31} | {'Collapsed extra spaces & rejoined wraps':<42} | {clean_report.whitespace_fixes}")
    print(f"{'Duplicate Text Removal':<31} | {'Removed repeated notices & duplicate lines':<42} | {clean_report.duplicates_removed}")
    print("--- Sample BEFORE (page 1, first 300 characters) ---")
    print(ocr_pages[0].raw_text[:300].replace("\n", " "))
    print("--- Sample AFTER (same page, first 300 characters) ---")
    print(clean_report.pages[0].cleaned_text[:300].replace("\n", " "))
    print()

    # =========================================================================
    # STEP 3: CHUNK
    # =========================================================================
    embed_model = get_embedding_model(EMBEDDING_MODEL_NAME)
    chunks = semantic_chunk_pages(clean_report.pages, model=embed_model)
    lengths = [len(c.text) for c in chunks]
    print("========== STEP 3: CHUNK ==========")
    print("Method: Semantic Chunking (SBERT sentence cosine similarity breakpoints)")
    print(
        f"Parameters: percentile={SEMANTIC_BREAKPOINT_PERCENTILE}, "
        f"sim_floor={SEMANTIC_SIMILARITY_FLOOR}, min_chars={MIN_CHUNK_CHARS}, max_chars={MAX_CHUNK_CHARS}"
    )
    print(f"Number of chunks: {len(chunks)}")
    print(f"Chunk length (characters): min {min(lengths)} | avg {sum(lengths)/len(lengths):.1f} | max {max(lengths)}")
    print("--- Sample chunk 1 ---")
    print(f"id: {chunks[0].chunk_id} | metadata: page={chunks[0].page_number}, sentences={chunks[0].sentence_count}")
    print(chunks[0].text)
    if len(chunks) > 1:
        print("--- Sample chunk 2 ---")
        print(f"id: {chunks[1].chunk_id} | metadata: page={chunks[1].page_number}, sentences={chunks[1].sentence_count}")
        print(chunks[1].text)
    print()

    # =========================================================================
    # STEP 4: EMBED
    # =========================================================================
    t_emb0 = time.perf_counter()
    embeddings, embed_model = embed_chunks(chunks, model=embed_model)
    t_emb = time.perf_counter() - t_emb0
    print("========== STEP 4: EMBED ==========")
    print(f"Model: {EMBEDDING_MODEL_NAME}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"Vectors created: {embeddings.shape[0]}")
    print(f"Time taken: {t_emb:.3f} s")
    print()

    # =========================================================================
    # STEP 5: VECTOR STORE
    # =========================================================================
    collection = build_vector_store(chunks, embeddings, fresh=True)
    print("========== STEP 5: VECTOR STORE ==========")
    print("Store: ChromaDB")
    print(f"Collection / index name: {CHROMA_COLLECTION_NAME}")
    print(f"Vectors stored: {collection.count()}")
    print("Distance metric: cosine")
    print()

    retriever = HybridRetriever(collection=collection, embed_model=embed_model)

    # =========================================================================
    # STEP 6: RETRIEVE (demo question 1)
    # =========================================================================
    q1_chunks = retriever.retrieve_hybrid_rrf(DEMO_Q1, top_k=TOP_K, rrf_k=RRF_K)
    print("========== STEP 6: RETRIEVE ==========")
    print(f"Question: {DEMO_Q1}")
    print("Rank | Chunk id  | Score  | Dense rank | BM25 rank | RRF score")
    for r_idx, ch in enumerate(q1_chunks, start=1):
        d_r = str(ch.dense_rank) if ch.dense_rank is not None else "-"
        b_r = str(ch.bm25_rank) if ch.bm25_rank is not None else "-"
        print(f"{r_idx:<4} | {ch.chunk_id:<9} | {ch.score:.4f} | {d_r:<10} | {b_r:<9} | {ch.score:.4f}")
    print()

    if skip_llm:
        total_elapsed = time.perf_counter() - run_t0
        print("========== LLM STEPS SKIPPED (--skip-llm) ==========")
        print("Set ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN and re-run without --skip-llm to execute Steps 7 and 8.")
        print(f"========== RUN COMPLETE: {total_elapsed:.2f} s ==========")
        return

    llm_client = get_llm_client() if active_provider == "anthropic" else None

    # =========================================================================
    # STEP 7: ANSWERS (3 demo questions + optional 1 instructor question)
    # =========================================================================
    q2_chunks = retriever.retrieve_hybrid_rrf(DEMO_Q2, top_k=TOP_K, rrf_k=RRF_K)
    q3_chunks = retriever.retrieve_hybrid_rrf(DEMO_Q3_OUT_OF_SCOPE, top_k=TOP_K, rrf_k=RRF_K)

    a1 = generate_answer(DEMO_Q1, q1_chunks, client=llm_client, provider=active_provider, embed_model=embed_model)
    a2 = generate_answer(DEMO_Q2, q2_chunks, client=llm_client, provider=active_provider, embed_model=embed_model)
    a3 = generate_answer(
        DEMO_Q3_OUT_OF_SCOPE,
        q3_chunks,
        client=llm_client,
        provider=active_provider,
        embed_model=embed_model,
    )

    def _fmt_sources(chs) -> str:
        return ", ".join(f"{c.chunk_id} (Page {c.page_number})" for c in chs)

    print("========== STEP 7: ANSWERS ==========")
    print(f"Q1: {DEMO_Q1}")
    print(f"A1: {a1.answer}")
    print(f"Sources: {_fmt_sources(q1_chunks)}")
    print("----------")
    print(f"Q2: {DEMO_Q2}")
    print(f"A2: {a2.answer}")
    print(f"Sources: {_fmt_sources(q2_chunks)}")
    print("----------")
    top_dense_sim_q3 = max((c.dense_similarity for c in q3_chunks), default=0.0)
    thresh_used = DENSE_RELEVANCE_THRESHOLD if active_provider == "anthropic" else LOCAL_SENTENCE_RELEVANCE_THRESHOLD
    print(f"Q3 (out of scope): {DEMO_Q3_OUT_OF_SCOPE}")
    print(f"A3: {a3.answer}")
    print(
        f"Refused: {'YES' if a3.refused else 'NO'} "
        f"(top chunk score {top_dense_sim_q3:.4f}, threshold {thresh_used:.2f})"
    )

    live_q = instructor_question
    if not live_q and demo_mode:
        try:
            entered = input("\n[Demo] Enter 1 live question from the instructor (or press Enter to skip): ").strip()
            if entered:
                live_q = entered
        except EOFError:
            pass
    if live_q:
        q4_chunks = retriever.retrieve_hybrid_rrf(live_q, top_k=TOP_K, rrf_k=RRF_K)
        a4 = generate_answer(live_q, q4_chunks, client=llm_client, provider=active_provider, embed_model=embed_model)
        print("----------")
        print(f"Q4 (instructor): {live_q}")
        print(f"A4: {a4.answer}")
        print(f"Sources: {_fmt_sources(q4_chunks)}")
    print()

    # =========================================================================
    # STEP 8: EVALUATION (K = 3)
    # =========================================================================
    if not skip_eval:
        df_results, summaries = run_evaluation(
            retriever=retriever,
            golden_path=GOLDEN_TEST_PATH,
            results_path=RESULTS_PATH,
            client=llm_client,
            provider=active_provider,
            embed_model=embed_model,
        )
        print("========== STEP 8: EVALUATION (K = 3) ==========")
        for pipe_name in ("Naive RAG", "Required"):
            print(f"Pipeline: {pipe_name}")
            print("ID   | Hit@3 | RR   | Answer Correctness | Faithfulness | Refused")
            sub = df_results[df_results["pipeline"] == pipe_name]
            for _, row in sub.iterrows():
                hit_s = "-" if pd.isna(row["hit_at_3"]) else f"{int(row['hit_at_3'])}"
                rr_s = "-" if pd.isna(row["rr_at_3"]) else f"{row['rr_at_3']:.2f}"
                corr_s = "-" if pd.isna(row["answer_correctness"]) else f"{row['answer_correctness']:.2f}"
                faith_s = f"{row['faithfulness']:.2f}"
                ref_s = "YES" if bool(row["refused"]) else "NO"
                print(
                    f"{row['question_id']:<4} | {hit_s:<5} | {rr_s:<4} | {corr_s:<18} | {faith_s:<12} | {ref_s}"
                )
            print()

        naive_s, req_s = summaries[0], summaries[1]
        print("---------- SUMMARY ----------")
        print("Pipeline   | Hit Rate @ 3 | MRR   | Answer Correctness | Faithfulness | Refusal Rate")
        for s in summaries:
            print(
                f"{s.pipeline_name:<10} | {s.hit_rate_at_3:<12.3f} | {s.mrr_at_3:<5.3f} | "
                f"{s.answer_correctness:<18.3f} | {s.faithfulness:<12.3f} | {s.refusal_rate:<12.3f}"
            )
        print(
            f"Wrongly refused in-scope questions: "
            f"Naive {naive_s.wrongly_refused_in_scope} | Required {req_s.wrongly_refused_in_scope}"
        )
        print(
            f"Average time per question: "
            f"Naive {naive_s.avg_time_sec:.2f} s | Required {req_s.avg_time_sec:.2f} s"
        )
        print()

    total_elapsed = time.perf_counter() - run_t0
    print(f"========== RUN COMPLETE: {total_elapsed:.2f} s ==========")


def main():
    parser = argparse.ArgumentParser(description="Image-to-Text RAG Pipeline (Steps 0-8)")
    parser.add_argument("--student", type=str, default=STUDENT_TEAM, help="Student / team name and roll number")
    parser.add_argument("--demo", action="store_true", help="Prompt interactively for 1 instructor question")
    parser.add_argument("--instructor-question", type=str, default=None, help="Provide 1 instructor question via CLI")
    parser.add_argument("--skip-eval", action="store_true", help="Skip Step 8 evaluation")
    parser.add_argument("--skip-llm", action="store_true", help="Run Steps 0-6 only without Step 7-8 generation")
    parser.add_argument(
        "--provider",
        choices=["auto", "anthropic", "ollama", "local"],
        default=LLM_PROVIDER,
        help="Generation backend (auto picks Anthropic if API key is set, else local grounded extractive)",
    )
    parser.add_argument("--save-terminal-log", action="store_true", help="Tee terminal output to terminal_output.txt")
    args = parser.parse_args()

    if args.save_terminal_log:
        buf = io.StringIO()
        tee = _TeeStream(sys.stdout, buf)
        with redirect_stdout(tee):
            run_pipeline(
                student=args.student,
                demo_mode=args.demo,
                instructor_question=args.instructor_question,
                skip_eval=args.skip_eval,
                skip_llm=args.skip_llm,
                provider=args.provider,
            )
        TERMINAL_OUTPUT_PATH.write_text(buf.getvalue(), encoding="utf-8")
    else:
        run_pipeline(
            student=args.student,
            demo_mode=args.demo,
            instructor_question=args.instructor_question,
            skip_eval=args.skip_eval,
            skip_llm=args.skip_llm,
            provider=args.provider,
        )


if __name__ == "__main__":
    main()
