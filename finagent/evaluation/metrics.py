"""
Evaluation metrics for financial reasoning tasks.

Implements accuracy, F1, faithfulness, and relevance scoring
for assessing RAG and agent performance on financial QA.
"""

import re
from typing import Optional


class EvaluationMetrics:
    """
    Metrics suite for evaluating financial QA performance.

    Supports:
      - **Exact match**: Strict string comparison
      - **Numerical accuracy**: Tolerance-based numeric comparison
      - **F1 score**: Token-level overlap between prediction and reference
      - **Faithfulness**: How well the answer is grounded in context
      - **Relevance**: How relevant retrieved documents are to the query
    """

    @staticmethod
    def exact_match(prediction: str, reference: str) -> float:
        """Exact string match (normalized)."""
        pred = prediction.strip().lower()
        ref = reference.strip().lower()
        return 1.0 if pred == ref else 0.0

    @staticmethod
    def numerical_accuracy(
        prediction: str, reference: str, tolerance: float = 0.05
    ) -> float:
        """
        Compare numerical values with tolerance.

        Extracts numbers from both strings and checks if they are
        within the specified relative tolerance.
        """
        pred_nums = EvaluationMetrics._extract_numbers(prediction)
        ref_nums = EvaluationMetrics._extract_numbers(reference)

        if not ref_nums:
            return 0.0
        if not pred_nums:
            return 0.0

        # Match each reference number to closest prediction number
        matches = 0
        for ref_num in ref_nums:
            for pred_num in pred_nums:
                if ref_num == 0:
                    if pred_num == 0:
                        matches += 1
                        break
                elif abs(pred_num - ref_num) / abs(ref_num) <= tolerance:
                    matches += 1
                    break

        return matches / len(ref_nums)

    @staticmethod
    def f1_score(prediction: str, reference: str) -> float:
        """
        Token-level F1 score between prediction and reference.

        Measures the harmonic mean of precision and recall at
        the word token level.
        """
        pred_tokens = set(prediction.lower().split())
        ref_tokens = set(reference.lower().split())

        if not pred_tokens or not ref_tokens:
            return 0.0

        common = pred_tokens & ref_tokens
        if not common:
            return 0.0

        precision = len(common) / len(pred_tokens)
        recall = len(common) / len(ref_tokens)

        return 2 * precision * recall / (precision + recall)

    @staticmethod
    def faithfulness_score(
        answer: str,
        context: str,
        key_claims: Optional[list[str]] = None,
    ) -> float:
        """
        Measure how well the answer is grounded in the provided context.

        Uses claim-level overlap: checks if key factual claims in the
        answer can be found in the context.
        """
        if not context:
            return 0.0

        context_lower = context.lower()

        if key_claims:
            matches = sum(1 for claim in key_claims if claim.lower() in context_lower)
            return matches / len(key_claims) if key_claims else 0.0

        # Extract factual claims (sentences with numbers or specific assertions)
        claims = EvaluationMetrics._extract_claims(answer)
        if not claims:
            return 0.5  # Neutral if no specific claims

        grounded = 0
        for claim in claims:
            # Check if key tokens from claim appear in context
            claim_tokens = set(claim.lower().split())
            context_tokens = set(context_lower.split())
            overlap = len(claim_tokens & context_tokens) / len(claim_tokens)
            if overlap > 0.5:
                grounded += 1

        return grounded / len(claims)

    @staticmethod
    def relevance_score(query: str, documents: list[str]) -> float:
        """
        Measure relevance of retrieved documents to the query.

        Uses keyword overlap between query and retrieved documents.
        """
        if not documents:
            return 0.0

        query_tokens = set(query.lower().split())
        # Remove stop words
        stop_words = {"the", "a", "an", "is", "are", "was", "were", "what", "how", "and", "or", "of", "in", "to", "for"}
        query_tokens -= stop_words

        if not query_tokens:
            return 0.5

        scores = []
        for doc in documents:
            doc_tokens = set(doc.lower().split())
            overlap = len(query_tokens & doc_tokens) / len(query_tokens)
            scores.append(min(overlap, 1.0))

        return sum(scores) / len(scores)

    @staticmethod
    def compute_all(
        prediction: str,
        reference: str,
        context: str = "",
        documents: Optional[list[str]] = None,
        query: str = "",
    ) -> dict[str, float]:
        """Compute all available metrics."""
        metrics = {
            "exact_match": EvaluationMetrics.exact_match(prediction, reference),
            "f1": EvaluationMetrics.f1_score(prediction, reference),
            "numerical_accuracy": EvaluationMetrics.numerical_accuracy(prediction, reference),
        }

        if context:
            metrics["faithfulness"] = EvaluationMetrics.faithfulness_score(prediction, context)

        if documents and query:
            metrics["relevance"] = EvaluationMetrics.relevance_score(query, documents)

        return metrics

    # ---- helpers ----------------------------------------------------------

    @staticmethod
    def _extract_numbers(text: str) -> list[float]:
        """Extract numerical values from text."""
        patterns = [
            r'(\d+\.?\d*)\s*%',      # Percentages
            r'\$(\d+\.?\d*)',          # Dollar amounts
            r'(\d+\.?\d*)x',           # Multiples
            r'(\d+\.?\d*)\s*(?:M|B|T)', # Millions/Billions/Trillions
            r'(?<!\w)(\d+\.?\d*)(?!\w)', # Standalone numbers
        ]
        numbers = []
        for pattern in patterns:
            for match in re.finditer(pattern, text):
                try:
                    numbers.append(float(match.group(1)))
                except ValueError:
                    pass
        return numbers

    @staticmethod
    def _extract_claims(text: str) -> list[str]:
        """Extract factual claims from text (sentences with specific data)."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        claims = []
        for sent in sentences:
            # A claim has numbers, percentages, or specific assertions
            if re.search(r'\d', sent) or any(kw in sent.lower() for kw in [
                "increase", "decrease", "growth", "decline", "total",
                "ratio", "margin", "revenue", "profit", "risk",
            ]):
                claims.append(sent.strip())
        return claims
