"""Tests for the retriever system."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finagent.rag.chunker import DocumentChunker, Chunk
from finagent.rag.embeddings import EmbeddingEngine
from finagent.rag.retriever import HybridRetriever, RetrievalResult


def test_embedding_engine():
    """Test embedding engine produces correct dimensions."""
    engine = EmbeddingEngine(model_name="all-MiniLM-L6-v2", cache_dir=None)
    embeddings = engine.encode(["Hello world", "Test document"])
    assert embeddings.shape[0] == 2
    assert embeddings.shape[1] == engine.dimension


def test_single_query_embedding():
    """Test single query encoding."""
    engine = EmbeddingEngine(model_name="all-MiniLM-L6-v2", cache_dir=None)
    emb = engine.encode_query("financial analysis")
    assert emb.shape == (engine.dimension,)


def test_retriever_basic():
    """Test basic retrieval functionality."""
    engine = EmbeddingEngine(model_name="all-MiniLM-L6-v2", cache_dir=None)
    retriever = HybridRetriever(embedding_engine=engine, top_k=2)

    chunks = [
        Chunk(text="Revenue grew 15% year over year", chunk_id=0, doc_id="d1", start_char=0, end_char=30),
        Chunk(text="The weather is sunny today", chunk_id=1, doc_id="d2", start_char=0, end_char=26),
        Chunk(text="Earnings per share increased to $3.50", chunk_id=2, doc_id="d1", start_char=30, end_char=67),
    ]

    retriever.index_chunks(chunks)
    results = retriever.retrieve("What was the revenue growth?", top_k=2)
    assert len(results) > 0
    assert all(isinstance(r, RetrievalResult) for r in results)


def test_retriever_empty():
    """Test retrieval with no indexed documents."""
    engine = EmbeddingEngine(model_name="all-MiniLM-L6-v2", cache_dir=None)
    retriever = HybridRetriever(embedding_engine=engine)
    results = retriever.retrieve("test query")
    assert results == []


def test_retriever_stats():
    """Test retriever statistics reporting."""
    engine = EmbeddingEngine(model_name="all-MiniLM-L6-v2", cache_dir=None)
    retriever = HybridRetriever(embedding_engine=engine)
    stats = retriever.get_stats()
    assert "total_chunks" in stats
    assert "embedding_dim" in stats


if __name__ == "__main__":
    test_embedding_engine()
    test_single_query_embedding()
    test_retriever_basic()
    test_retriever_empty()
    test_retriever_stats()
    print("All retriever tests passed! ✅")
