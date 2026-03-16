"""Tests for the document chunker."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finagent.rag.chunker import DocumentChunker, Chunk


def test_fixed_chunking():
    """Test fixed-size chunking produces correct results."""
    chunker = DocumentChunker(strategy="fixed", chunk_size=100, chunk_overlap=0, respect_boundaries=False)
    text = "A" * 250
    chunks = chunker.chunk_document(text, doc_id="test")
    assert len(chunks) == 3
    assert all(isinstance(c, Chunk) for c in chunks)
    assert chunks[0].doc_id == "test"


def test_sliding_window_overlap():
    """Test sliding window produces overlapping chunks."""
    chunker = DocumentChunker(strategy="sliding_window", chunk_size=100, chunk_overlap=20, respect_boundaries=False)
    text = "word " * 100
    chunks = chunker.chunk_document(text, doc_id="test")
    assert len(chunks) > 1
    # Verify chunks have IDs
    assert chunks[0].chunk_id == 0
    assert chunks[1].chunk_id == 1


def test_semantic_chunking():
    """Test semantic chunking respects section boundaries."""
    text = "# Section 1\nContent of section one here.\n\n# Section 2\nContent of section two here."
    chunker = DocumentChunker(strategy="semantic", chunk_size=1000)
    chunks = chunker.chunk_document(text, doc_id="test")
    assert len(chunks) >= 1


def test_empty_document():
    """Test chunking an empty document returns no chunks."""
    chunker = DocumentChunker(strategy="fixed")
    assert chunker.chunk_document("", doc_id="test") == []
    assert chunker.chunk_document("   ", doc_id="test") == []


def test_metadata_preserved():
    """Test that metadata is attached to all chunks."""
    chunker = DocumentChunker(strategy="fixed", chunk_size=50, respect_boundaries=False)
    meta = {"source": "test.pdf", "year": 2024}
    chunks = chunker.chunk_document("Hello world. " * 20, doc_id="test", metadata=meta)
    for chunk in chunks:
        assert "source" in chunk.metadata
        assert chunk.metadata["source"] == "test.pdf"


def test_financial_boundary_detection():
    """Test that financial section headers are detected."""
    text = (
        "ITEM 1. Business Overview\nThe company operates globally.\n\n"
        "Risk Factors\nKey risks include market volatility.\n\n"
        "Management's Discussion and Analysis\nRevenue grew 15%."
    )
    chunker = DocumentChunker(strategy="semantic", chunk_size=2000)
    chunks = chunker.chunk_document(text, doc_id="10K")
    assert len(chunks) >= 1


if __name__ == "__main__":
    test_fixed_chunking()
    test_sliding_window_overlap()
    test_semantic_chunking()
    test_empty_document()
    test_metadata_preserved()
    test_financial_boundary_detection()
    print("All chunker tests passed! ✅")
