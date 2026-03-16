<div align="center">

# 🏦 FinAgent

### Financial AI Research Agent

*Retrieval-Augmented Generation • ReAct Agents • Multi-Tool Reasoning*

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-indigo.svg)](LICENSE)
[![Research](https://img.shields.io/badge/type-research-cyan.svg)](#)

[**Documentation**](#architecture) · [**Interactive Demo**](#web-demo) · [**Evaluation**](#evaluation-suite)

</div>

---

## Overview

**FinAgent** is a modular, research-grade financial reasoning system that combines retrieval-augmented generation with a multi-tool AI agent to answer complex financial questions. It demonstrates cutting-edge techniques in:

- **RAG Pipeline** — Document chunking, dense embeddings (sentence-transformers), FAISS + BM25 hybrid retrieval, cross-encoder reranking, and cited generation
- **ReAct-Style AI Agent** — Autonomous Thought → Action → Observation reasoning loop with tool calling, persistent memory, and hierarchical planning
- **Financial Tool Suite** — Built-in tools for financial math (CAGR, DCF, P/E), document search, market data lookup, and multi-document summarization
- **Evaluation Framework** — 10-question financial reasoning benchmark with 5 metrics (accuracy, F1, faithfulness, relevance, numerical accuracy)

> **Runs without API keys** — includes a mock LLM mode with realistic financial reasoning. Optionally connect to OpenAI GPT-4 for production use.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        User Query                           │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   ┌──────────────────────────────────────────────────────┐  │
│   │              ReAct Agent Core                        │  │
│   │  ┌─────────┐  ┌──────────┐  ┌──────────────────┐    │  │
│   │  │ Planner │  │  Memory  │  │ Reasoning Loop   │    │  │
│   │  │(Decomp) │  │(STM/LTM) │  │(Think→Act→Obs)  │    │  │
│   │  └─────────┘  └──────────┘  └──────────────────┘    │  │
│   └──────────────────────────────────────────────────────┘  │
│                           │                                 │
│   ┌───────────┬───────────┼───────────┬───────────────┐     │
│   │           │           │           │               │     │
│   ▼           ▼           ▼           ▼               │     │
│ ┌─────┐  ┌────────┐  ┌────────┐  ┌──────────┐        │     │
│ │Calc │  │ Search │  │  Data  │  │Summarize │        │     │
│ │CAGR │  │  RAG   │  │ Lookup │  │  Multi-  │        │     │
│ │DCF  │  │Pipeline│  │Fin Data│  │   Doc    │        │     │
│ │P/E  │  │        │  │        │  │          │        │     │
│ └─────┘  └───┬────┘  └────────┘  └──────────┘        │     │
│              │                                        │     │
│   ┌──────────┴──────────────────────────────────┐     │     │
│   │            RAG Retrieval Layer               │     │     │
│   │  ┌──────┐  ┌──────┐  ┌─────┐  ┌─────────┐  │     │     │
│   │  │Chunk │  │Embed │  │FAISS│  │Reranker │  │     │     │
│   │  │ er   │  │dings │  │+BM25│  │CrossEnc │  │     │     │
│   │  └──────┘  └──────┘  └─────┘  └─────────┘  │     │     │
│   └─────────────────────────────────────────────┘     │     │
│                                                       │     │
│   ┌───────────────────────────────────────────────┐   │     │
│   │              LLM Layer                        │   │     │
│   │  ┌────────┐  ┌──────┐  ┌───────────────┐     │   │     │
│   │  │ OpenAI │  │ Mock │  │ HuggingFace   │     │   │     │
│   │  │ GPT-4  │  │  LLM │  │   (future)    │     │   │     │
│   │  └────────┘  └──────┘  └───────────────┘     │   │     │
│   └───────────────────────────────────────────────┘   │     │
└───────────────────────────────────────────────────────┘     │
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/FinAgent.git
cd FinAgent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### Run the Demo

```bash
# Full demo: RAG pipeline + Agent reasoning
python scripts/run_demo.py

# Run evaluation benchmarks
python scripts/run_evaluation.py

# Interactive document search
python scripts/ingest_documents.py
```

### Web Demo

Open `web/index.html` in your browser for an interactive visualization:
- RAG pipeline flow diagram
- Agent chat interface with simulated multi-step reasoning
- Evaluation dashboard with Chart.js visualizations
- System architecture overview

## Project Structure

```
FinAgent/
├── finagent/                    # Core Python package
│   ├── rag/                     # RAG pipeline
│   │   ├── chunker.py           # Multi-strategy document chunking
│   │   ├── embeddings.py        # Sentence-transformer embeddings
│   │   ├── retriever.py         # FAISS + BM25 hybrid retrieval
│   │   └── generator.py         # Cited answer generation
│   ├── agent/                   # AI Agent framework
│   │   ├── base.py              # ReAct agent core
│   │   ├── memory.py            # 3-tier memory system
│   │   ├── planner.py           # Hierarchical task planner
│   │   └── tools/               # Tool implementations
│   │       ├── registry.py      # Dynamic tool registration
│   │       ├── calculator.py    # Financial math (CAGR, DCF, P/E)
│   │       ├── search.py        # RAG-powered document search
│   │       ├── data_lookup.py   # Financial data retrieval
│   │       └── summarizer.py    # Multi-doc summarization
│   ├── evaluation/              # Evaluation suite
│   │   ├── benchmarks.py        # Financial QA benchmarks
│   │   ├── metrics.py           # 5 evaluation metrics
│   │   └── runner.py            # Batch evaluation runner
│   └── llm/                     # LLM interface
│       ├── base.py              # Abstract interface
│       ├── mock_llm.py          # Demo mode (no API keys)
│       └── openai_llm.py        # OpenAI GPT-4 backend
├── web/                         # Interactive web demo
├── data/                        # Sample financial documents
├── scripts/                     # Demo & evaluation scripts
├── tests/                       # Unit test suite
└── configs/                     # YAML configuration
```

## Key Components

### RAG Pipeline

| Component | Description | Key Feature |
|-----------|-------------|-------------|
| **Chunker** | Multi-strategy document splitting | Financial-document-aware boundaries |
| **Embeddings** | Dense vector encoding | Batch processing + caching |
| **Retriever** | Hybrid search (FAISS + BM25) | Reciprocal rank fusion + reranking |
| **Generator** | Cited answer generation | Inline source attribution |

### Agent Framework

The agent follows the **ReAct** paradigm (Yao et al., ICLR 2023):

```
Query → [Think] → [Act: tool_call] → [Observe: result] → ... → [Final Answer]
```

Features:
- **Multi-step reasoning** with configurable max steps
- **4 built-in tools**: calculator, document search, data lookup, summarizer
- **Persistent memory**: short-term (conversation), long-term (episodic), working (task state)
- **Hierarchical planning**: Complex queries decomposed into sub-tasks with dependency tracking

### Evaluation Suite

10-question financial reasoning benchmark across 5 categories:
- Financial Math (CAGR, FCF, D/E)
- Valuation (P/E analysis, DCF)
- Portfolio Analysis (Sharpe ratio, allocation)
- Macroeconomics (rate impacts, market dynamics)
- AI-Finance (RAG advantages, risks)

## Configuration

All parameters are configurable via `configs/default.yaml`:

```yaml
rag:
  chunker:
    strategy: "sliding_window"
    chunk_size: 512
  retriever:
    top_k: 5
    use_reranker: true
    hybrid_alpha: 0.7

agent:
  max_steps: 10
  reasoning_strategy: "react"
  enable_memory: true

llm:
  provider: "mock"  # or "openai"
```

## Using with OpenAI

```bash
export OPENAI_API_KEY=your_key_here
# Update configs/default.yaml: llm.provider: "openai"
python scripts/run_demo.py
```

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_tools.py -v

# Run with coverage
python -m pytest tests/ --cov=finagent --cov-report=html
```

## Research References

| Paper | Relevance |
|-------|-----------|
| [ReAct: Synergizing Reasoning and Acting in LMs](https://arxiv.org/abs/2210.03629) (Yao et al., ICLR 2023) | Agent reasoning paradigm |
| [Retrieval-Augmented Generation for Knowledge-Intensive NLP](https://arxiv.org/abs/2005.11401) (Lewis et al., NeurIPS 2020) | RAG architecture |
| [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906) (Karpukhin et al., EMNLP 2020) | Dense retrieval |
| [Reciprocal Rank Fusion](https://dl.acm.org/doi/10.1145/1571941.1572114) (Cormack et al., SIGIR 2009) | Hybrid retrieval fusion |
| [FinQA: Financial Question Answering](https://arxiv.org/abs/2109.00122) (Chen et al., EMNLP 2021) | Financial reasoning benchmarks |
| [Toolformer: LMs Teaching Themselves to Use Tools](https://arxiv.org/abs/2302.04761) (Schick et al., NeurIPS 2023) | Tool-augmented LMs |

## License

MIT License — see [LICENSE](LICENSE) for details.
