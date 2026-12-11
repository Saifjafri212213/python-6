"""Step 6: Retrieve — Hybrid Search RAG (BM25 + Dense Search + Reciprocal Rank Fusion, Top K=3)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import HYBRID_CANDIDATE_POOL, RRF_K, TOP_K


@dataclass
class RetrievedChunk:
    chunk_id: str
    page_number: int
    text: str
    score: float
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    dense_similarity: float = 0.0
    bm25_score: float = 0.0


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize preserving compound codes (e.g. ERR-429-QUOTA) and also indexing sub-tokens."""
    raw_tokens = re.findall(r"[a-z0-9_.:=-]+", text.lower())
    tokens: List[str] = []
    for tok in raw_tokens:
        cleaned = tok.strip(".:=-")
        if not cleaned:
            continue
        tokens.append(cleaned)
        if any(sep in cleaned for sep in ("-", "_", ".", ":")):
            sub_parts = [p for p in re.split(r"[-_.:=]+", cleaned) if p]
            if len(sub_parts) > 1:
                tokens.extend(sub_parts)
    return tokens


class HybridRetriever:
    """Supports both Pipeline A (plain top-3 dense) and Pipeline B (Hybrid BM25 + Dense + RRF)."""

    def __init__(self, collection: chromadb.Collection, embed_model: SentenceTransformer):
        self.collection = collection
        self.embed_model = embed_model

        stored = self.collection.get(include=["documents", "metadatas", "embeddings"])
        self.ids: List[str] = stored["ids"]
        self.documents: List[str] = stored["documents"]
        self.metadatas: List[Dict] = stored["metadatas"]
        self.embeddings = np.asarray(stored["embeddings"], dtype=np.float32)

        self.id_to_idx: Dict[str, int] = {cid: idx for idx, cid in enumerate(self.ids)}
        tokenized_corpus = [tokenize_for_bm25(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve_dense_only(self, query: str, top_k: int = TOP_K) -> List[RetrievedChunk]:
        """Pipeline A: Plain top-K dense vector search from ChromaDB."""
        q_emb = self.embed_model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        n = min(top_k, len(self.ids))
        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )

        results: List[RetrievedChunk] = []
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]),
            start=1,
        ):
            sim = 1.0 - float(dist)
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    page_number=int(meta["page_number"]),
                    text=doc,
                    score=sim,
                    dense_rank=rank,
                    dense_similarity=sim,
                )
            )
        return results

    def retrieve_hybrid_rrf(
        self,
        query: str,
        top_k: int = TOP_K,
        rrf_k: int = RRF_K,
        candidate_pool: int = HYBRID_CANDIDATE_POOL,
    ) -> List[RetrievedChunk]:
        """Pipeline B: BM25 keyword + dense search merged with Reciprocal Rank Fusion (Top K=3)."""
        total = len(self.ids)
        pool_n = min(candidate_pool, total)

        q_vec = self.embed_model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        dense_res = self.collection.query(
            query_embeddings=[q_vec.tolist()],
            n_results=pool_n,
            include=["distances"],
        )
        dense_ranks: Dict[str, int] = {}
        dense_sims: Dict[str, float] = {}
        for rank, (cid, dist) in enumerate(zip(dense_res["ids"][0], dense_res["distances"][0]), start=1):
            dense_ranks[cid] = rank
            dense_sims[cid] = 1.0 - float(dist)

        q_tokens = tokenize_for_bm25(query)
        bm25_scores = self.bm25.get_scores(q_tokens)
        sorted_bm25_indices = sorted(range(total), key=lambda i: bm25_scores[i], reverse=True)

        bm25_ranks: Dict[str, int] = {}
        bm25_raw: Dict[str, float] = {}
        rank_counter = 1
        for idx in sorted_bm25_indices:
            if bm25_scores[idx] <= 0:
                break
            cid = self.ids[idx]
            bm25_ranks[cid] = rank_counter
            bm25_raw[cid] = float(bm25_scores[idx])
            rank_counter += 1
            if rank_counter > pool_n:
                break

        candidate_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        fused: List[RetrievedChunk] = []
        for cid in candidate_ids:
            rrf_score = 0.0
            if cid in dense_ranks:
                rrf_score += 1.0 / (rrf_k + dense_ranks[cid])
            if cid in bm25_ranks:
                rrf_score += 1.0 / (rrf_k + bm25_ranks[cid])

            idx = self.id_to_idx[cid]
            d_sim = dense_sims.get(cid)
            if d_sim is None:
                d_sim = float(np.dot(q_vec, self.embeddings[idx]))
            fused.append(
                RetrievedChunk(
                    chunk_id=cid,
                    page_number=int(self.metadatas[idx]["page_number"]),
                    text=self.documents[idx],
                    score=rrf_score,
                    dense_rank=dense_ranks.get(cid),
                    bm25_rank=bm25_ranks.get(cid),
                    dense_similarity=d_sim,
                    bm25_score=bm25_raw.get(cid, 0.0),
                )
            )

        fused.sort(key=lambda c: c.score, reverse=True)
        return fused[:top_k]
