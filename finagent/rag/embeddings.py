"""
Embedding engine for dense document representations.

Wraps sentence-transformers to produce normalized embeddings with
batch processing and caching for efficient retrieval.
"""

import os
import hashlib
import pickle
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from sentence_transformers import SentenceTransformer

    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False


class EmbeddingEngine:
    """
    Dense embedding engine using sentence-transformers.

    Produces fixed-dimension vector representations of text for
    similarity search. Supports batch encoding and persistent
    cache to avoid redundant computation.

    Args:
        model_name: Sentence-transformer model identifier.
        batch_size: Encoding batch size.
        cache_dir: Directory for embedding cache. None disables caching.
        normalize: If True, L2-normalize embeddings.
        device: Compute device ('cpu', 'cuda', 'mps').
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 64,
        cache_dir: Optional[str] = None,
        normalize: bool = True,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._dimension: Optional[int] = None

        if _ST_AVAILABLE:
            self.model = SentenceTransformer(model_name, device=device)
            self._dimension = self.model.get_sentence_embedding_dimension()
        else:
            self.model = None
            self._dimension = 384  # Default for MiniLM

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def dimension(self) -> int:
        """Embedding vector dimension."""
        return self._dimension

    def encode(
        self,
        texts: list[str],
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode texts into dense vector embeddings.

        Uses batch processing for efficiency and checks cache first
        to avoid redundant computations.

        Args:
            texts: List of text strings to encode.
            show_progress: Show a progress bar during encoding.

        Returns:
            numpy.ndarray of shape (len(texts), dimension).
        """
        if not texts:
            return np.array([]).reshape(0, self.dimension)

        # Check cache
        cache_key = self._cache_key(texts)
        cached = self._load_cache(cache_key)
        if cached is not None:
            return cached

        # Encode
        if self.model is not None:
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
            )
        else:
            # Fallback: random embeddings for demo when no model is available
            rng = np.random.RandomState(42)
            embeddings = rng.randn(len(texts), self.dimension).astype(np.float32)
            if self.normalize:
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                embeddings = embeddings / np.maximum(norms, 1e-8)

        embeddings = np.array(embeddings, dtype=np.float32)

        # Save to cache
        self._save_cache(cache_key, embeddings)

        return embeddings

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a single search query.

        Args:
            query: Query text.

        Returns:
            numpy.ndarray of shape (dimension,).
        """
        return self.encode([query])[0]

    def similarity(self, query_emb: np.ndarray, doc_embs: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between a query and documents.

        Args:
            query_emb: Query embedding (dimension,).
            doc_embs: Document embeddings (n, dimension).

        Returns:
            Similarity scores (n,).
        """
        if self.normalize:
            return doc_embs @ query_emb
        else:
            q_norm = query_emb / np.maximum(np.linalg.norm(query_emb), 1e-8)
            d_norms = doc_embs / np.maximum(
                np.linalg.norm(doc_embs, axis=1, keepdims=True), 1e-8
            )
            return d_norms @ q_norm

    # ---- cache management -------------------------------------------------

    def _cache_key(self, texts: list[str]) -> str:
        content = f"{self.model_name}:{len(texts)}:{texts[0][:100]}:{texts[-1][:100]}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def _load_cache(self, key: str) -> Optional[np.ndarray]:
        if self.cache_dir is None:
            return None
        path = self.cache_dir / f"{key}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                return pickle.load(f)
        return None

    def _save_cache(self, key: str, embeddings: np.ndarray) -> None:
        if self.cache_dir is None:
            return
        path = self.cache_dir / f"{key}.pkl"
        with open(path, "wb") as f:
            pickle.dump(embeddings, f)

    def __repr__(self) -> str:
        return (
            f"EmbeddingEngine(model={self.model_name}, "
            f"dim={self.dimension}, normalize={self.normalize})"
        )
