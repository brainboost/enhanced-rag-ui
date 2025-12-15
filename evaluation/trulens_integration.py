import os
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI
from trulens.apps.custom import TruCustomApp
from trulens.core.session import TruSession
from trulens.providers.openai import OpenAI as fOpenAI

from .feedback_functions import RAGFeedbackFunctions


class RAGEvaluator:
    """
    TruLens Integration for RAG evaluation.

    This module provides evaluation capabilities for RAG pipeline using TruLens,
    including context relevance, groundedness, and answer relevance metrics.
    """

    def __init__(self, openai_api_key: Optional[str] = None):
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.tru_session: Optional[TruSession] = None
        self.provider: Optional[fOpenAI] = None
        self.feedback_functions = RAGFeedbackFunctions()

        if self.openai_api_key:
            try:
                openai_client = OpenAI()
                self.provider = fOpenAI(client=openai_client)  # type: ignore
                self.tru_session = TruSession()
            except Exception as exc:
                print(f"Unable to initialize TruSession: {exc}")
        else:
            print(
                "TruLens evaluator initialized in standalone mode (no OpenAI integration)"
            )

        self.feedback_functions = RAGFeedbackFunctions()

        if self.openai_api_key:
            self._setup_trulens_app()

        else:
            print(
                "TruLens evaluator initialized in standalone mode (no OpenAI integration)"
            )

    def _setup_trulens_app(self):
        """Setup TruLens application with feedback functions."""
        try:

            def rag_pipeline(query: str) -> Dict[str, Any]:
                """Mock RAG pipeline for TruLens monitoring."""
                return {
                    "query": query,
                    "response": "Mock response",
                    "context": ["Mock context chunk 1", "Mock context chunk 2"],
                }

            self.app = TruCustomApp(rag_pipeline, app_name="RAG_Evaluator")
            print("TruLens app configured successfully")

        except Exception as e:
            print(f"Error setting up TruLens app: {e}")
            self.app = None

    def evaluate_response(
        self, query: str, response: str, context: List[str], use_trulens: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate a RAG response using TruLens or standalone functions.

        Args:
            query: Original user query
            response: Generated response
            context: Retrieved context chunks
            use_trulens: Whether to use TruLens

        Returns:
            Dictionary with evaluation scores
        """
        evaluation_start = time.time()
        result = {}

        # Use TruLens if available and enabled
        if use_trulens and self.provider:
            context_text = " ".join(context).lower()
            context_relevance = self.provider.context_relevance(
                question=query, context=context_text, max_score_val=1
            )
            groundedness, crits = self.provider.groundedness_measure_with_cot_reasons(
                source=context_text, statement=response, max_score_val=1
            )
            answer_relevance = self.provider.relevance(
                prompt=query, response=response, max_score_val=1
            )
            result["context_relevance_tru"] = context_relevance
            result["groundedness_tru"] = groundedness
            result["groundedness_crt_tru"] = len(crits)
            result["answer_relevance_tru"] = answer_relevance
            feedback_results = {
                "context_relevance": context_relevance,
                "groundedness": groundedness,
                "answer_relevance": answer_relevance,
            }
            result["rag_triad_score_tru"] = self._calculate_triad_score(
                feedback_results
            )

        # add standalone evaluation
        context_relevance = self.feedback_functions.context_relevance(query, context)
        groundedness = self.feedback_functions.groundedness(context, response)
        answer_relevance = self.feedback_functions.answer_relevance(query, response)
        feedback_results = {
            "context_relevance": context_relevance,
            "groundedness": groundedness,
            "answer_relevance": answer_relevance,
        }
        result["context_relevance"] = context_relevance
        result["groundedness"] = groundedness
        result["answer_relevance"] = answer_relevance
        result["rag_triad_score"] = self._calculate_triad_score(feedback_results)

        evaluation_time = time.time() - evaluation_start
        result["evaluation_time_ms"] = evaluation_time * 1000
        return result

    def _calculate_triad_score(self, feedback_results: Dict[str, float]) -> float:
        """Calculate overall RAG triad score."""
        if not feedback_results:
            return 0.0
        context_relevance = feedback_results.get("context_relevance", 0.0)
        groundedness = feedback_results.get("groundedness", 0.0)
        answer_relevance = feedback_results.get("answer_relevance", 0.0)

        return self.feedback_functions.rag_triad_score(
            context_relevance, groundedness, answer_relevance
        )

    def start_dashboard(self, port: int = 8501):
        """Start TruLens dashboard."""
        if not self.tru_session:
            print("TruSession not initialized, cannot start dashboard")
            return
        try:
            self.tru_session.run_dashboard(port=port)
            print(f"TruLens dashboard started on port {port}")
        except Exception as e:
            print(f"Error starting dashboard: {e}")

    def get_evaluation_summary(self) -> Dict[str, Any]:
        """Get summary of all evaluations."""

        if not self.tru_session:
            return {"message": "TruSession not initialized"}
        try:
            records, _columns = self.tru_session.get_records_and_feedback()

            if not records.values:
                return {"message": "No evaluation records found"}

            context_relevance_scores = records["context_relevance"].values
            groundedness_scores = records["groundedness"].values
            answer_relevance_scores = records["answer_relevance"].values
            triad_scores = records["rag_triad_score"].values

            return {
                "total_evaluations": len(records),
                "avg_context_relevance": sum(context_relevance_scores)
                / len(context_relevance_scores)
                if context_relevance_scores
                else 0,
                "avg_groundedness": sum(groundedness_scores) / len(groundedness_scores)
                if groundedness_scores
                else 0,
                "avg_answer_relevance": sum(answer_relevance_scores)
                / len(answer_relevance_scores)
                if answer_relevance_scores
                else 0,
                "avg_rag_triad_score": sum(triad_scores) / len(triad_scores)
                if triad_scores
                else 0,
                "last_evaluation": records[-1].get("timestamp"),
            }

        except Exception as e:
            return {"error": f"Error getting evaluation summary: {e}"}

    def reset_evaluations(self):
        """Reset all evaluation data."""
        if not self.tru_session:
            print("TruSession not initialized, nothing to reset")
            return
        try:
            self.tru_session.reset_database()
            print("Evaluation database reset successfully")
        except Exception as e:
            print(f"Error resetting evaluations: {e}")
