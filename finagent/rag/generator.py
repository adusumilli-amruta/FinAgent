"""
RAG generation pipeline with source attribution and citation tracking.

Combines retrieved context with LLM generation, compressing long
contexts and providing inline citations for faithfulness.
"""

from dataclasses import dataclass, field
from typing import Optional

from finagent.llm.base import BaseLLM, LLMResponse
from finagent.rag.retriever import RetrievalResult


@dataclass
class RAGResponse:
    """Structured RAG response with source attribution."""
    answer: str
    sources: list[RetrievalResult]
    context_used: str
    llm_response: LLMResponse
    metadata: dict = field(default_factory=dict)

    @property
    def source_documents(self) -> list[str]:
        """Unique source document IDs."""
        return list({s.chunk.doc_id for s in self.sources})

    @property
    def citation_count(self) -> int:
        """Number of sources cited."""
        return len(self.sources)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------
_RAG_SYSTEM_PROMPT = """You are a financial research analyst AI assistant. 
Answer questions accurately based ONLY on the provided context documents.
If the context does not contain enough information, say so explicitly.
Always cite your sources using [Source N] notation.
Provide quantitative data and specific figures when available."""

_RAG_PROMPT_TEMPLATE = """Context Documents:
{context}

---

Question: {question}

Instructions:
1. Answer based strictly on the context provided above.
2. Cite sources as [Source 1], [Source 2], etc.
3. If the context lacks sufficient information, state: "Based on the available context, I cannot fully answer this question."
4. Include specific numbers, dates, and metrics when present in the context.

Answer:"""

_COMPRESSION_PROMPT = """Summarize the following text, preserving all key financial 
figures, dates, metrics, and factual claims. Remove redundancy but keep specifics.

Text: {text}

Compressed Summary:"""


class RAGGenerator:
    """
    Retrieval-Augmented Generation pipeline with citation tracking.

    Takes retrieval results and generates grounded, cited answers
    using an LLM. Supports context compression for long documents
    and provides detailed source attribution.

    Args:
        llm: Language model backend for generation.
        max_context_length: Maximum character length for combined context.
        citation_mode: If True, include source citations in output.
        compression_ratio: Target compression ratio for long contexts.
    """

    def __init__(
        self,
        llm: BaseLLM,
        max_context_length: int = 4096,
        citation_mode: bool = True,
        compression_ratio: float = 0.5,
    ):
        self.llm = llm
        self.max_context_length = max_context_length
        self.citation_mode = citation_mode
        self.compression_ratio = compression_ratio

    def generate(
        self,
        question: str,
        retrieval_results: list[RetrievalResult],
        system_prompt: Optional[str] = None,
    ) -> RAGResponse:
        """
        Generate an answer from retrieved context and a question.

        Formats retrieved chunks into a numbered context block,
        compresses if necessary, and generates a cited answer.

        Args:
            question: User's query.
            retrieval_results: Ranked list of RetrievalResult from retriever.
            system_prompt: Override default system prompt.

        Returns:
            RAGResponse with answer, sources, and metadata.
        """
        if not retrieval_results:
            return RAGResponse(
                answer="No relevant documents were found to answer this question.",
                sources=[],
                context_used="",
                llm_response=LLMResponse(text="", model=self.llm.model_name),
                metadata={"no_context": True},
            )

        # Build context from retrieved chunks
        context = self._build_context(retrieval_results)

        # Compress if context exceeds limit
        if len(context) > self.max_context_length:
            context = self._compress_context(context)

        # Generate answer
        prompt = _RAG_PROMPT_TEMPLATE.format(
            context=context, question=question
        )
        sys_prompt = system_prompt or _RAG_SYSTEM_PROMPT

        llm_response = self.llm.generate(
            prompt=prompt,
            system_prompt=sys_prompt,
        )

        return RAGResponse(
            answer=llm_response.text,
            sources=retrieval_results,
            context_used=context,
            llm_response=llm_response,
            metadata={
                "question": question,
                "num_sources": len(retrieval_results),
                "context_length": len(context),
                "compressed": len(context) != sum(
                    len(r.chunk.text) for r in retrieval_results
                ),
            },
        )

    def _build_context(self, results: list[RetrievalResult]) -> str:
        """Format retrieved chunks into numbered context blocks."""
        sections = []
        for i, result in enumerate(results, 1):
            header = f"[Source {i}] (Score: {result.score:.3f}, Doc: {result.chunk.doc_id})"
            sections.append(f"{header}\n{result.chunk.text}")
        return "\n\n---\n\n".join(sections)

    def _compress_context(self, context: str) -> str:
        """
        Compress long context using LLM summarization.

        Preserves key financial figures and metrics while reducing
        overall length to fit within context window limits.
        """
        target_length = int(self.max_context_length * self.compression_ratio)

        # Split into sections and compress each
        sections = context.split("\n\n---\n\n")
        compressed = []

        for section in sections:
            if len(section) > target_length // len(sections):
                prompt = _COMPRESSION_PROMPT.format(text=section)
                response = self.llm.generate(prompt=prompt, max_tokens=target_length // len(sections))
                compressed.append(response.text)
            else:
                compressed.append(section)

        return "\n\n---\n\n".join(compressed)
