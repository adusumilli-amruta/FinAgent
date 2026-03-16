"""
FinAgent Demo Script
====================

Demonstrates the complete FinAgent system including:
- RAG pipeline: document ingestion, chunking, embedding, retrieval
- AI Agent: multi-step reasoning with tool calling
- Evaluation: benchmark execution and reporting
"""

import sys
import os

# Ensure package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finagent.llm.mock_llm import MockFinancialLLM
from finagent.rag.chunker import DocumentChunker
from finagent.rag.embeddings import EmbeddingEngine
from finagent.rag.retriever import HybridRetriever
from finagent.rag.generator import RAGGenerator
from finagent.agent.base import FinancialAgent


def print_header(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def demo_rag_pipeline():
    """Demonstrate the RAG pipeline end-to-end."""
    print_header("RAG Pipeline Demo")

    # 1. Initialize components
    print("1. Initializing components...")
    llm = MockFinancialLLM()
    chunker = DocumentChunker(strategy="sliding_window", chunk_size=512, chunk_overlap=64)
    embeddings = EmbeddingEngine(model_name="all-MiniLM-L6-v2", cache_dir=None)
    retriever = HybridRetriever(embedding_engine=embeddings, top_k=3)
    generator = RAGGenerator(llm=llm, citation_mode=True)

    print(f"   ✓ LLM: {llm}")
    print(f"   ✓ Embeddings: {embeddings}")
    print(f"   ✓ Chunker: strategy={chunker.strategy}, chunk_size={chunker.chunk_size}")

    # 2. Load and chunk documents
    print("\n2. Loading and chunking documents...")
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "documents")

    all_chunks = []
    for filename in os.listdir(data_dir):
        if filename.endswith(".md"):
            filepath = os.path.join(data_dir, filename)
            with open(filepath, "r") as f:
                text = f.read()
            chunks = chunker.chunk_document(text, doc_id=filename)
            all_chunks.extend(chunks)
            print(f"   ✓ {filename}: {len(chunks)} chunks")

    print(f"   Total chunks: {len(all_chunks)}")

    # 3. Build retrieval index
    print("\n3. Building retrieval index...")
    retriever.index_chunks(all_chunks)
    stats = retriever.get_stats()
    print(f"   ✓ Indexed {stats['total_chunks']} chunks")
    print(f"   ✓ Embedding dim: {stats['embedding_dim']}")
    print(f"   ✓ FAISS available: {stats['faiss_available']}")
    print(f"   ✓ BM25 available: {stats['bm25_available']}")

    # 4. Query the RAG pipeline
    queries = [
        "What was the revenue growth in Q3 2024?",
        "What are the key risk factors for 2025?",
        "What is the recommended portfolio allocation for moderate risk?",
    ]

    print("\n4. Running RAG queries...")
    for query in queries:
        print(f"\n   Query: \"{query}\"")
        results = retriever.retrieve(query, top_k=2)
        print(f"   Retrieved {len(results)} chunks:")
        for r in results:
            print(f"     - Score: {r.score:.3f} | Doc: {r.chunk.doc_id} | "
                  f"Chunk: {r.chunk.chunk_id}")

        rag_response = generator.generate(query, results)
        print(f"   Answer ({rag_response.citation_count} sources):")
        answer_preview = rag_response.answer[:200]
        print(f"   {answer_preview}...")


def demo_agent():
    """Demonstrate the AI Agent with multi-step reasoning."""
    print_header("AI Agent Demo")

    # Initialize agent
    llm = MockFinancialLLM(reasoning_steps=3)
    agent = FinancialAgent(
        llm=llm,
        max_steps=5,
        enable_planning=True,
        enable_memory=True,
    )

    print(f"Agent initialized with {len(agent.tool_registry)} tools:")
    for name in agent.tool_registry.tool_names:
        print(f"  • {name}")

    # Run agent on sample queries
    queries = [
        "Analyze NVDA's current valuation and compare it to sector averages.",
        "What are the top risks for a technology-heavy portfolio in 2025?",
    ]

    for query in queries:
        print(f"\n{'─'*50}")
        print(f"Query: {query}\n")

        response = agent.run(query)

        print("Reasoning Trace:")
        for step in response.reasoning_steps:
            print(f"  Step {step.step_number}:")
            if step.thought:
                print(f"    💭 Thought: {step.thought[:100]}")
            if step.action:
                print(f"    🔧 Action: {step.action}")
            if step.observation:
                print(f"    👁  Observation: {step.observation[:100]}...")
            if step.is_final:
                print(f"    ✅ Final Answer")

        print(f"\nAnswer:\n{response.answer[:300]}...")
        print(f"\nTools used: {', '.join(response.tools_used) or 'none'}")
        print(f"Total steps: {response.total_steps}")


def main():
    """Run the complete FinAgent demo."""
    print("\n" + "╔" + "═"*58 + "╗")
    print("║" + "  FinAgent: Financial AI Research Agent Demo".center(58) + "║")
    print("║" + "  RAG + AI Agents + Financial Reasoning".center(58) + "║")
    print("╚" + "═"*58 + "╝")

    demo_rag_pipeline()
    demo_agent()

    print_header("Demo Complete!")
    print("For full evaluation, run: python scripts/run_evaluation.py")
    print("For the web demo, open: web/index.html")


if __name__ == "__main__":
    main()
