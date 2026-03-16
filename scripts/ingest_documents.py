"""
Document Ingestion Pipeline
============================

Loads, chunks, and indexes financial documents for the RAG pipeline.
"""

import sys
import os
import argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finagent.rag.chunker import DocumentChunker
from finagent.rag.embeddings import EmbeddingEngine
from finagent.rag.retriever import HybridRetriever


def ingest_documents(
    docs_dir: str,
    strategy: str = "sliding_window",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> HybridRetriever:
    """Load, chunk, and index all documents in a directory."""

    print(f"Ingesting documents from: {docs_dir}")

    chunker = DocumentChunker(
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        respect_boundaries=True,
    )

    embeddings = EmbeddingEngine(
        model_name="all-MiniLM-L6-v2",
        cache_dir=None,
        normalize=True,
    )

    retriever = HybridRetriever(
        embedding_engine=embeddings,
        top_k=5,
        hybrid_alpha=0.7,
    )

    all_chunks = []
    docs_path = Path(docs_dir)

    for filepath in sorted(docs_path.glob("**/*")):
        if filepath.suffix in {".md", ".txt", ".csv"}:
            print(f"  Processing: {filepath.name}")
            with open(filepath) as f:
                text = f.read()

            chunks = chunker.chunk_document(
                text,
                doc_id=filepath.stem,
                metadata={"source": str(filepath), "format": filepath.suffix},
            )
            all_chunks.extend(chunks)
            print(f"    → {len(chunks)} chunks")

    print(f"\nTotal chunks: {len(all_chunks)}")
    print("Building retrieval index...")
    retriever.index_chunks(all_chunks, show_progress=True)

    stats = retriever.get_stats()
    print(f"Index built: {stats['total_chunks']} chunks, {stats['embedding_dim']}D embeddings")

    return retriever


def main():
    parser = argparse.ArgumentParser(description="Ingest financial documents")
    parser.add_argument(
        "--docs-dir",
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "documents"),
        help="Directory containing documents to ingest",
    )
    parser.add_argument("--strategy", default="sliding_window", choices=["fixed", "sliding_window", "semantic"])
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)

    args = parser.parse_args()
    retriever = ingest_documents(args.docs_dir, args.strategy, args.chunk_size, args.chunk_overlap)

    # Interactive query mode
    print("\n--- Interactive Query Mode (type 'quit' to exit) ---\n")
    while True:
        query = input("Query: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        results = retriever.retrieve(query, top_k=3)
        for i, r in enumerate(results, 1):
            print(f"\n[{i}] Score: {r.score:.3f} | Doc: {r.chunk.doc_id}")
            print(f"    {r.chunk.text[:200]}...")


if __name__ == "__main__":
    main()
