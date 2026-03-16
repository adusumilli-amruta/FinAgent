"""
Document chunking strategies for financial documents.

Implements multiple chunking approaches tailored for financial text,
including fixed-size, sliding window, and semantic-boundary-aware
splitting that respects document structure.
"""

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Chunk:
    """A single document chunk with metadata."""
    text: str
    chunk_id: int
    doc_id: str
    start_char: int
    end_char: int
    metadata: dict = field(default_factory=dict)

    @property
    def token_estimate(self) -> int:
        """Approximate token count (4 chars ≈ 1 token)."""
        return len(self.text) // 4

    def __repr__(self) -> str:
        preview = self.text[:80].replace("\n", " ")
        return f"Chunk(id={self.chunk_id}, tokens≈{self.token_estimate}, text='{preview}...')"


# ---------------------------------------------------------------------------
# Financial document boundary patterns
# ---------------------------------------------------------------------------
_SECTION_PATTERNS = [
    r"^#{1,4}\s+",                           # Markdown headers
    r"^(?:ITEM|SECTION|PART)\s+\d+",         # SEC filing sections
    r"^(?:Table|Figure|Exhibit)\s+\d+",       # Tables/figures
    r"^(?:Notes? to (?:the )?(?:Consolidated )?Financial Statements)",
    r"^(?:Management.s Discussion and Analysis)",
    r"^(?:Risk Factors)",
    r"^(?:Financial Highlights|Summary)",
    r"^\d+\.\s+[A-Z]",                       # Numbered sections
]
_BOUNDARY_RE = re.compile("|".join(_SECTION_PATTERNS), re.MULTILINE | re.IGNORECASE)


class DocumentChunker:
    """
    Multi-strategy document chunker for financial text.

    Supports three chunking strategies:
      - **fixed**: Fixed-size chunks with optional overlap
      - **sliding_window**: Overlapping windows for context continuity
      - **semantic**: Splits at section/paragraph boundaries

    Args:
        strategy: Chunking strategy to use.
        chunk_size: Target chunk size in characters.
        chunk_overlap: Overlap between consecutive chunks (characters).
        respect_boundaries: If True, avoid splitting mid-sentence or mid-section.
    """

    STRATEGIES = ("fixed", "sliding_window", "semantic")

    def __init__(
        self,
        strategy: str = "sliding_window",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        respect_boundaries: bool = True,
    ):
        if strategy not in self.STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}'. Choose from {self.STRATEGIES}"
            )
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.respect_boundaries = respect_boundaries

    def chunk_document(
        self, text: str, doc_id: str = "doc_0", metadata: Optional[dict] = None
    ) -> list[Chunk]:
        """
        Split a document into chunks using the configured strategy.

        Args:
            text: Full document text.
            doc_id: Unique document identifier.
            metadata: Optional metadata to attach to every chunk.

        Returns:
            List of Chunk objects.
        """
        if not text.strip():
            return []

        metadata = metadata or {}

        if self.strategy == "fixed":
            return self._fixed_chunk(text, doc_id, metadata)
        elif self.strategy == "sliding_window":
            return self._sliding_window_chunk(text, doc_id, metadata)
        else:
            return self._semantic_chunk(text, doc_id, metadata)

    # ---- strategies -------------------------------------------------------

    def _fixed_chunk(
        self, text: str, doc_id: str, metadata: dict
    ) -> list[Chunk]:
        """Split text into non-overlapping fixed-size chunks."""
        chunks = []
        start = 0
        chunk_id = 0

        while start < len(text):
            end = start + self.chunk_size

            # Respect sentence boundaries if enabled
            if self.respect_boundaries and end < len(text):
                end = self._find_boundary(text, end)

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(Chunk(
                    text=chunk_text,
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    start_char=start,
                    end_char=end,
                    metadata={**metadata, "strategy": "fixed"},
                ))
                chunk_id += 1

            start = end

        return chunks

    def _sliding_window_chunk(
        self, text: str, doc_id: str, metadata: dict
    ) -> list[Chunk]:
        """Split text with overlapping sliding windows."""
        chunks = []
        start = 0
        chunk_id = 0
        step = max(1, self.chunk_size - self.chunk_overlap)

        while start < len(text):
            end = start + self.chunk_size

            if self.respect_boundaries and end < len(text):
                end = self._find_boundary(text, end)

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(Chunk(
                    text=chunk_text,
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    start_char=start,
                    end_char=end,
                    metadata={
                        **metadata,
                        "strategy": "sliding_window",
                        "overlap": self.chunk_overlap,
                    },
                ))
                chunk_id += 1

            start += step
            if start >= end:
                start = end

        return chunks

    def _semantic_chunk(
        self, text: str, doc_id: str, metadata: dict
    ) -> list[Chunk]:
        """Split text at semantic boundaries (sections, paragraphs)."""
        # Find all section boundaries
        boundaries = [0]
        for match in _BOUNDARY_RE.finditer(text):
            boundaries.append(match.start())
        boundaries.append(len(text))

        # Merge small sections, split large ones
        raw_sections = []
        for i in range(len(boundaries) - 1):
            section = text[boundaries[i]:boundaries[i + 1]].strip()
            if section:
                raw_sections.append((boundaries[i], boundaries[i + 1], section))

        chunks = []
        chunk_id = 0
        buffer_text = ""
        buffer_start = 0

        for start, end, section in raw_sections:
            if len(buffer_text) + len(section) <= self.chunk_size:
                if not buffer_text:
                    buffer_start = start
                buffer_text += ("\n\n" if buffer_text else "") + section
            else:
                # Flush current buffer
                if buffer_text:
                    chunks.append(Chunk(
                        text=buffer_text,
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        start_char=buffer_start,
                        end_char=buffer_start + len(buffer_text),
                        metadata={**metadata, "strategy": "semantic"},
                    ))
                    chunk_id += 1

                # Handle oversized sections
                if len(section) > self.chunk_size:
                    sub_chunks = self._fixed_chunk(section, doc_id, metadata)
                    for sc in sub_chunks:
                        sc.chunk_id = chunk_id
                        sc.start_char += start
                        sc.end_char += start
                        sc.metadata["strategy"] = "semantic_split"
                        chunks.append(sc)
                        chunk_id += 1
                    buffer_text = ""
                else:
                    buffer_text = section
                    buffer_start = start

        # Flush remaining buffer
        if buffer_text:
            chunks.append(Chunk(
                text=buffer_text,
                chunk_id=chunk_id,
                doc_id=doc_id,
                start_char=buffer_start,
                end_char=buffer_start + len(buffer_text),
                metadata={**metadata, "strategy": "semantic"},
            ))

        return chunks

    # ---- helpers ----------------------------------------------------------

    @staticmethod
    def _find_boundary(text: str, pos: int) -> int:
        """
        Find the nearest sentence or paragraph boundary after `pos`.

        Looks for period+space, newline, or falls back to the original
        position to avoid infinite loops.
        """
        search_window = min(100, len(text) - pos)
        window = text[pos : pos + search_window]

        # Prefer paragraph break
        nl_idx = window.find("\n\n")
        if nl_idx != -1:
            return pos + nl_idx + 2

        # Then sentence break
        for sep in [". ", ".\n", "? ", "! "]:
            idx = window.find(sep)
            if idx != -1:
                return pos + idx + len(sep)

        # Fall back to exact position
        return pos + search_window if search_window > 0 else pos
