import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class ChatMetrics:
    """Metrics for a single chat interaction."""

    timestamp: datetime
    query: str
    response: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float
    context_relevance: Optional[float] = None
    groundedness: Optional[float] = None
    answer_relevance: Optional[float] = None
    rag_triad_score: Optional[float] = None
    chunks_retrieved: int = 0
    answer_style: str = "balanced"


@dataclass
class AggregatedMetrics:
    """Aggregated metrics over time."""

    total_queries: int = 0
    total_cost_usd: float = 0.0
    avg_latency_ms: float = 0.0
    avg_context_relevance: float = 0.0
    avg_groundedness: float = 0.0
    avg_answer_relevance: float = 0.0
    avg_rag_triad_score: float = 0.0
    total_tokens: int = 0


class MetricsTracker:
    """
    Metrics Tracker for performance monitoring and cost tracking.

    This module tracks latency, token usage, costs, and evaluation scores
    for the RAG application.
    """

    # Cost per 1K tokens for different models (USD)
    MODEL_COSTS = {
        "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
        "gpt-4": {"input": 0.003, "output": 0.006},
        "gpt-4-turbo": {"input": 0.001, "output": 0.003},
        "text-embedding-ada-002": {"input": 0.0001, "output": 0.0},
    }

    def __init__(self, storage_path: str = "data/metrics.json"):
        self.storage_path = storage_path
        self.metrics_history: List[ChatMetrics] = []
        self.session_start = datetime.now()
        self._load_metrics()

    def _load_metrics(self):
        """Load metrics from storage."""
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                # Convert dict back to ChatMetrics objects
                for item in data.get("metrics", []):
                    # Convert timestamp string back to datetime
                    if isinstance(item.get("timestamp"), str):
                        item["timestamp"] = datetime.fromisoformat(item["timestamp"])
                    self.metrics_history.append(ChatMetrics(**item))
        except FileNotFoundError:
            print(f"Metrics file {self.storage_path} not found, starting fresh")
        except Exception as e:
            print(f"Error loading metrics: {e}")

    def _save_metrics(self):
        """Save metrics to storage."""
        try:
            # Convert datetime objects to strings for JSON serialization
            data = {
                "metrics": [
                    {**asdict(metric), "timestamp": metric.timestamp.isoformat()}
                    for metric in self.metrics_history
                ]
            }

            # Ensure directory exists
            import os

            os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)

            with open(self.storage_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving metrics: {e}")

    def track_interaction(
        self,
        query: str,
        response: str,
        latency_ms: float,
        input_tokens: int,
        output_tokens: int,
        model: str = "gpt-3.5-turbo",
        context_relevance: Optional[float] = None,
        groundedness: Optional[float] = None,
        answer_relevance: Optional[float] = None,
        chunks_retrieved: int = 0,
        answer_style: str = "balanced",
    ) -> ChatMetrics:
        """Track a single chat interaction with all metrics."""

        total_tokens = input_tokens + output_tokens

        # Calculate cost
        model_costs = self.MODEL_COSTS.get(model, self.MODEL_COSTS["gpt-3.5-turbo"])
        cost_usd = (
            input_tokens / 1000 * model_costs["input"]
            + output_tokens / 1000 * model_costs["output"]
        )

        # Calculate RAG triad score if all components are available
        rag_triad_score = None
        if (
            context_relevance is not None
            and groundedness is not None
            and answer_relevance is not None
        ):
            rag_triad_score = (context_relevance + groundedness + answer_relevance) / 3

        metric = ChatMetrics(
            timestamp=datetime.now(),
            query=query,
            response=response,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            context_relevance=context_relevance,
            groundedness=groundedness,
            answer_relevance=answer_relevance,
            rag_triad_score=rag_triad_score,
            chunks_retrieved=chunks_retrieved,
            answer_style=answer_style,
        )

        self.metrics_history.append(metric)
        self._save_metrics()

        return metric

    def get_aggregated_metrics(self, limit: Optional[int] = None) -> AggregatedMetrics:
        """Get aggregated metrics for recent interactions."""
        recent_metrics = (
            self.metrics_history[-limit:] if limit else self.metrics_history
        )

        if not recent_metrics:
            return AggregatedMetrics()

        # Calculate averages
        valid_context_relevance = [
            m.context_relevance
            for m in recent_metrics
            if m.context_relevance is not None
        ]
        valid_groundedness = [
            m.groundedness for m in recent_metrics if m.groundedness is not None
        ]
        valid_answer_relevance = [
            m.answer_relevance for m in recent_metrics if m.answer_relevance is not None
        ]
        valid_rag_triad = [
            m.rag_triad_score for m in recent_metrics if m.rag_triad_score is not None
        ]

        return AggregatedMetrics(
            total_queries=len(recent_metrics),
            total_cost_usd=sum(m.cost_usd for m in recent_metrics),
            avg_latency_ms=sum(m.latency_ms for m in recent_metrics)
            / len(recent_metrics),
            avg_context_relevance=sum(valid_context_relevance)
            / len(valid_context_relevance)
            if valid_context_relevance
            else 0.0,
            avg_groundedness=sum(valid_groundedness) / len(valid_groundedness)
            if valid_groundedness
            else 0.0,
            avg_answer_relevance=sum(valid_answer_relevance)
            / len(valid_answer_relevance)
            if valid_answer_relevance
            else 0.0,
            avg_rag_triad_score=sum(valid_rag_triad) / len(valid_rag_triad)
            if valid_rag_triad
            else 0.0,
            total_tokens=sum(m.total_tokens for m in recent_metrics),
        )

    def get_recent_metrics(self, count: int = 10) -> List[ChatMetrics]:
        """Get the most recent metrics."""
        return self.metrics_history[-count:]

    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get a summary of all metrics."""
        if not self.metrics_history:
            return {"message": "No metrics available"}

        aggregated = self.get_aggregated_metrics()

        return {
            "session_duration": str(datetime.now() - self.session_start),
            "total_interactions": len(self.metrics_history),
            "total_cost_usd": round(aggregated.total_cost_usd, 4),
            "avg_latency_ms": round(aggregated.avg_latency_ms, 2),
            "avg_rag_triad_score": round(aggregated.avg_rag_triad_score, 3)
            if aggregated.avg_rag_triad_score > 0
            else None,
            "avg_context_relevance": round(aggregated.avg_context_relevance, 3)
            if aggregated.avg_context_relevance > 0
            else None,
            "avg_groundedness": round(aggregated.avg_groundedness, 3)
            if aggregated.avg_groundedness > 0
            else None,
            "avg_answer_relevance": round(aggregated.avg_answer_relevance, 3)
            if aggregated.avg_answer_relevance > 0
            else None,
            "total_tokens": aggregated.total_tokens,
        }
