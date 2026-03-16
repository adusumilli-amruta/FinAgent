"""
Hybrid retriever with FAISS dense search, BM25 sparse search, and reranking.

Combines dense vector retrieval with term-frequency methods for
robust document search, then applies cross-encoder reranking
for precision.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from finagent.rag.chunker import Chunk
from finagent.rag.embeddings import EmbeddingEngine

try:
    import faiss

    _FAISS_AVAILABLE = True
except ImportError:
    _FAISS_AVAILABLE = False

try:
    from rank_bm25 import BM25Okapi

    _BM25_AVAILABLE = True
except ImportError:
    _BM25_AVAILABLE = False


@dataclass
class RetrievalResult:
    """A single retrieval result with score and metadata."""
    chunk: Chunk
    score: float
    rank: int
    source: str = "hybrid"  # "dense", "sparse", "hybrid", "reranked"

    def __repr__(self) -> str:
        return (
            f"RetrievalResult(rank={self.rank}, score={self.score:.4f}, "
            f"source={self.source}, chunk={self.chunk})"
        )


class HybridRetriever:
    """
    Hybrid retrieval engine combining FAISS dense search and BM25 sparse search.

    Performs reciprocal rank fusion to combine results from both backends,
    then optionally applies cross-encoder reranking for improved precision.

    Args:
        embedding_engine: EmbeddingEngine for dense encoding.
        top_k: Number of results to return.
        score_threshold: Minimum score to include in results.
        hybrid_alpha: Weight for dense (α) vs sparse (1-α) scores.
        use_reranker: Whether to apply cross-encoder reranking.
        reranker_model: Cross-encoder model name for reranking.
    """

    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        top_k: int = 5,
        score_threshold: float = 0.3,
        hybrid_alpha: float = 0.7,
        use_reranker: bool = False,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.embedding_engine = embedding_engine
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.hybrid_alpha = hybrid_alpha
        self.use_reranker = use_reranker
        self.reranker_model_name = reranker_model

        # Stores
        self.chunks: list[Chunk] = []
        self.embeddings: Optional[np.ndarray] = None
        self.faiss_index = None
        self.bm25_index = None
        self.reranker = None

    def index_chunks(self, chunks: list[Chunk], show_progress: bool = False) -> None:
        """
        Build retrieval indices from document chunks.

        Creates both FAISS dense index and BM25 sparse index
        for hybrid retrieval.

        Args:
            chunks: List of Chunk objects to index.
            show_progress: Show progress bar during embedding.
        """
        self.chunks = chunks
        texts = [c.text for c in chunks]

        # Build dense index
        self.embeddings = self.embedding_engine.encode(texts, show_progress=show_progress)
        self._build_faiss_index(self.embeddings)

        # Build sparse index
        if _BM25_AVAILABLE:
            tokenized = [text.lower().split() for text in texts]
            self.bm25_index = BM25Okapi(tokenized)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievalResult]:
        """
        Retrieve relevant chunks for a query using hybrid search.

        Combines dense (FAISS) and sparse (BM25) retrieval via
        reciprocal rank fusion, optionally followed by reranking.

        Args:
            query: Search query string.
            top_k: Override default top_k for this query.

        Returns:
            Ranked list of RetrievalResult objects.
        """
        top_k = top_k or self.top_k

        if not self.chunks:
            return []

        # Dense retrieval
        dense_results = self._dense_search(query, top_k=top_k * 2)

        # Sparse retrieval
        sparse_results = self._sparse_search(query, top_k=top_k * 2)

        # Reciprocal rank fusion
        fused = self._reciprocal_rank_fusion(dense_results, sparse_results, top_k=top_k)

        # Optional reranking
        if self.use_reranker and fused:
            fused = self._rerank(query, fused, top_k=top_k)

        return fused[:top_k]

    # ---- internal search methods ------------------------------------------

    def _build_faiss_index(self, embeddings: np.ndarray) -> None:
        """Build FAISS index from embeddings."""
        dim = embeddings.shape[1]

        if _FAISS_AVAILABLE:
            self.faiss_index = faiss.IndexFlatIP(dim)  # Inner product for cosine sim
            self.faiss_index.add(embeddings.astype(np.float32))
        else:
            # Fallback: brute-force numpy search
            self.faiss_index = None

    def _dense_search(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Dense vector search using FAISS or numpy fallback."""
        query_emb = self.embedding_engine.encode_query(query)

        if _FAISS_AVAILABLE and self.faiss_index is not None:
            query_emb_2d = query_emb.reshape(1, -1).astype(np.float32)
            scores, indices = self.faiss_index.search(query_emb_2d, min(top_k, len(self.chunks)))
            scores = scores[0]
            indices = indices[0]
        else:
            # Numpy fallback
            scores = self.embedding_engine.similarity(query_emb, self.embeddings)
            indices = np.argsort(scores)[::-1][:top_k]
            scores = scores[indices]

        results = []
        for rank, (idx, score) in enumerate(zip(indices, scores)):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append(RetrievalResult(
                chunk=self.chunks[idx],
                score=float(score),
                rank=rank + 1,
                source="dense",
            ))

        return results

    def _sparse_search(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Sparse BM25 search."""
        if not _BM25_AVAILABLE or self.bm25_index is None:
            return []

        tokens = query.lower().split()
        scores = self.bm25_index.get_scores(tokens)

        # Normalize scores to [0, 1]
        max_score = scores.max() if scores.max() > 0 else 1.0
        scores = scores / max_score

        indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(indices):
            if scores[idx] < 0.01:
                continue
            results.append(RetrievalResult(
                chunk=self.chunks[idx],
                score=float(scores[idx]),
                rank=rank + 1,
                source="sparse",
            ))

        return results

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[RetrievalResult],
        sparse_results: list[RetrievalResult],
        top_k: int,
        k: int = 60,
    ) -> list[RetrievalResult]:
        """
        Combine dense and sparse results with reciprocal rank fusion.

        RRF score = α / (k + rank_dense) + (1-α) / (k + rank_sparse)

        Args:
            dense_results: Results from dense search.
            sparse_results: Results from sparse search.
            top_k: Number of results to return.
            k: RRF constant (default 60).
        """
        chunk_scores: dict[int, float] = {}
        chunk_map: dict[int, Chunk] = {}

        for r in dense_results:
            cid = r.chunk.chunk_id
            chunk_map[cid] = r.chunk
            chunk_scores[cid] = chunk_scores.get(cid, 0.0)
            chunk_scores[cid] += self.hybrid_alpha / (k + r.rank)

        for r in sparse_results:
            cid = r.chunk.chunk_id
            chunk_map[cid] = r.chunk
            chunk_scores[cid] = chunk_scores.get(cid, 0.0)
            chunk_scores[cid] += (1 - self.hybrid_alpha) / (k + r.rank)

        # Sort by fused score
        sorted_ids = sorted(chunk_scores.keys(), key=lambda x: chunk_scores[x], reverse=True)

        results = []
        for rank, cid in enumerate(sorted_ids[:top_k]):
            score = chunk_scores[cid]
            if score < self.score_threshold * 0.01:  # Adjusted threshold for RRF
                continue
            results.append(RetrievalResult(
                chunk=chunk_map[cid],
                score=score,
                rank=rank + 1,
                source="hybrid",
            ))

        return results

    def _rerank(
        self, query: str, results: list[RetrievalResult], top_k: int
    ) -> list[RetrievalResult]:
        """
        Cross-encoder reranking for improved precision.

        Uses a cross-encoder model to re-score query-document pairs.
        Falls back to original ranking if model is unavailable.
        """
        try:
            from sentence_transformers import CrossEncoder

            if self.reranker is None:
                self.reranker = CrossEncoder(self.reranker_model_name)

            pairs = [(query, r.chunk.text) for r in results]
            scores = self.reranker.predict(pairs)

            for r, score in zip(results, scores):
                r.score = float(score)
                r.source = "reranked"

            results.sort(key=lambda x: x.score, reverse=True)
            for i, r in enumerate(results):
                r.rank = i + 1

        except (ImportError, Exception):
            pass  # Fall back to current ranking

        return results[:top_k]

    def get_stats(self) -> dict:
        """Return index statistics."""
        return {
            "total_chunks": len(self.chunks),
            "embedding_dim": self.embedding_engine.dimension,
            "faiss_available": _FAISS_AVAILABLE,
            "bm25_available": _BM25_AVAILABLE,
            "has_reranker": self.reranker is not None,
        }
