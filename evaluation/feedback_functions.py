from typing import List, Optional


class RAGFeedbackFunctions:
    """Collection of feedback functions for RAG evaluation."""

    @staticmethod
    def context_relevance(query: str, context: List[str]) -> float:
        """
        Evaluate relevance of retrieved context to the query.
        Higher score means more relevant context.
        """
        if not context or not query:
            return 0.0

        # Simple heuristic: check if query terms appear in context
        query_terms = set(query.lower().split())
        context_text = " ".join(context).lower()

        # Count how many query terms appear in context
        matching_terms = sum(1 for term in query_terms if term in context_text)
        relevance_score = matching_terms / len(query_terms)

        return min(relevance_score, 1.0)

    @staticmethod
    def groundedness(context: List[str], response: str) -> float:
        """
        Evaluate if the response is grounded in the provided context.
        Higher score means response is more supported by context.
        """
        if not context or not response:
            return 0.0

        context_text = " ".join(context).lower()
        response_text = response.lower()

        # Simple heuristic: check if response sentences contain context information
        response_sentences = response_text.split(".")

        grounded_sentences = 0
        for sentence in response_sentences:
            sentence = sentence.strip()
            if sentence and any(word in context_text for word in sentence.split()[:3]):
                grounded_sentences += 1

        if not response_sentences:
            return 0.0

        return grounded_sentences / len(response_sentences)

    @staticmethod
    def answer_relevance(query: str, response: str) -> float:
        """
        Evaluate relevance of the response to the original query.
        Higher score means more relevant answer.
        """
        if not query or not response:
            return 0.0

        # Simple heuristic: check semantic overlap
        query_terms = set(query.lower().split())
        response_terms = set(response.lower().split())

        if not query_terms:
            return 0.0

        overlap = len(query_terms.intersection(response_terms))
        relevance_score = overlap / len(query_terms)

        return min(relevance_score, 1.0)

    @staticmethod
    def rag_triad_score(
        context_relevance: Optional[float],
        groundedness: Optional[float],
        answer_relevance: Optional[float],
    ) -> float:
        """Average individual metrics into a single triad score."""

        scores = [
            score
            for score in [context_relevance, groundedness, answer_relevance]
            if score is not None
        ]
        if not scores:
            return 0.0
        return sum(scores) / len(scores)
