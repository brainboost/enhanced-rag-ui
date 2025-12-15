import time
from datetime import datetime
from typing import Any, Dict, Generator, List, Optional, Tuple

import gradio as gr

from evaluation.trulens_integration import RAGEvaluator
from services.rag_pipeline import RAGPipeline
from ui.components import (
    ChatComponents,
    ConfigPanelComponents,
    DashboardComponents,
    IngestionComponents,
    StatusComponents,
    UIComponents,
)
from utils.config_manager import ConfigManager
from utils.metrics_tracker import MetricsTracker


class ChatInterface:
    """
    Chat Interface for RAG application.

    This module provides the main Gradio interface with integrated
    configuration controls, evaluation metrics, and chat functionality.
    """

    def __init__(self, config_path: str = "settings.yaml"):
        self.config_manager = ConfigManager(config_path)
        self.metrics_tracker = MetricsTracker()
        self.rag_evaluator = RAGEvaluator()

        try:
            self.pipeline = RAGPipeline(self.config_manager)
        except Exception as exc:
            print(f"Unable to initialize RAG pipeline: {exc}")
            self.pipeline = None

        self.chat_history: List[Dict[str, Any]] = []
        self.chat_history_format: str = "messages"

    def process_message(
        self,
        message: str,
        history: List[Any],
        enable_rag: bool,
        top_k: int,
        temperature: float,
        max_tokens: int,
        answer_style: str,
        reranking_enabled: bool,
        top_n: int,
    ) -> Generator[List[dict[str, Any]], None, None]:
        """Process user message and generate response with evaluation."""

        if not message.strip():
            return "", history  # type: ignore

        history_pairs, history_format = self._history_to_pairs(history or [])

        self.config_manager.chat_config.top_k = top_k
        self.config_manager.chat_config.temperature = temperature
        self.config_manager.chat_config.max_tokens = max_tokens
        self.config_manager.chat_config.answer_style = answer_style
        self.config_manager.chat_config.reranking_enabled = reranking_enabled
        self.config_manager.chat_config.top_n = top_n

        # Start timing
        start_time = time.time()

        try:
            if not self.pipeline:
                raise RuntimeError(
                    "RAG pipeline is not available. Please check your configuration."
                )

            pipeline_result = self.pipeline.query(
                question=message,
            )
            response_text = pipeline_result.get("answer", "")
            context = pipeline_result.get("context", [])
            sources = pipeline_result.get("sources", [])
            response = self._append_sources(response_text, sources)

            latency_ms = (time.time() - start_time) * 1000

            # Estimate token usage (rough approximation)
            input_tokens = len(message.split()) * 1.3
            output_tokens = len(response_text.split()) * 1.3

            # Evaluate response if enabled
            evaluation_scores: Dict[str, Any] = {}
            evaluation_scores = self.rag_evaluator.evaluate_response(
                query=message,
                response=response_text,
                context=context,
                use_trulens=True,
            )

            # Track metrics
            self.metrics_tracker.track_interaction(
                query=message,
                response=response_text,
                latency_ms=latency_ms,
                input_tokens=int(input_tokens),
                output_tokens=int(output_tokens),
                model=self.config_manager.chat_config.model,
                context_relevance=evaluation_scores.get("context_relevance"),
                groundedness=evaluation_scores.get("groundedness"),
                answer_relevance=evaluation_scores.get("answer_relevance"),
                chunks_retrieved=len(context),
                answer_style=answer_style,
            )

            formatted_response = self._format_response(
                response,
                evaluation_scores,
            )

            self.chat_history.append(
                {
                    "timestamp": datetime.now().isoformat(),
                    "query": message,
                    "response": formatted_response,
                    "evaluation": evaluation_scores,
                }
            )

            updated_pairs = history_pairs + [(message, formatted_response)]
            updated_history = self._pairs_to_history(
                updated_pairs,
            )
            yield updated_history

        except RuntimeError as pipeline_error:
            error_response = f"⚠️ {pipeline_error}"
            updated_pairs = history_pairs + [(message, error_response)]
            updated_history = self._pairs_to_history(
                updated_pairs,
            )
            yield updated_history
        except Exception as e:
            error_response = f"Error processing your request: {str(e)}"
            updated_pairs = history_pairs + [(message, error_response)]
            updated_history = self._pairs_to_history(
                updated_pairs,
            )
            yield updated_history

    def _history_to_pairs(
        self, history: List[Any]
    ) -> Tuple[List[Tuple[str, str]], Optional[str]]:
        """Convert chatbot history into (user, assistant) tuple pairs."""

        if not history:
            return [], None

        first_entry = history[0]
        is_message_format = isinstance(first_entry, dict) or hasattr(
            first_entry, "role"
        )

        if not is_message_format:
            return [(user, assistant) for user, assistant in history], "pairs"

        pairs: List[Tuple[str, str]] = []
        pending_user: Optional[str] = None

        def _get_attr(item: Any, field: str) -> Optional[str]:
            if isinstance(item, dict):
                return item.get(field)
            return getattr(item, field, None)

        for entry in history:
            role = (_get_attr(entry, "role") or "").lower()
            content = _get_attr(entry, "content") or ""

            if role == "user":
                pending_user = content
            elif role == "assistant":
                if pending_user is None:
                    continue
                pairs.append((pending_user, content))
                pending_user = None

        if pending_user is not None:
            pairs.append((pending_user, ""))

        return pairs, "messages"

    def _pairs_to_history(
        self,
        pairs: List[Tuple[str, str]],
    ) -> List[dict[str, Any]]:
        """Convert (user, assistant) pairs back to the desired history format."""

        history: List[Any] = []
        for user_msg, assistant_msg in pairs:
            history.append({"role": "user", "content": user_msg})
            history.append({"role": "assistant", "content": assistant_msg})
        return history

    def _format_response(self, response: str, evaluation_scores: Dict[str, Any]) -> str:
        """Format response with evaluation information."""
        if not evaluation_scores:
            return response

        triad_score = evaluation_scores.get("rag_triad_score", 0.0)
        context_rel = evaluation_scores.get("context_relevance", 0.0)
        grounded = evaluation_scores.get("groundedness", 0.0)
        answer_rel = evaluation_scores.get("answer_relevance", 0.0)
        # Trulens stats
        triad_score_tru = evaluation_scores.get("rag_triad_score_tru", 0.0)
        context_rel_tru = evaluation_scores.get("context_relevance_tru", 0.0)
        groundedness_crit = evaluation_scores.get("groundedness_crt_tru", 0)
        grounded_tru = evaluation_scores.get("groundedness_tru", 0.0)
        answer_rel_tru = evaluation_scores.get("answer_relevance_tru", 0.0)

        eval_info = f"""
**Response:**
{response}

---

| 📊 Metric   |  Plain Evals  | TruLens Evals |
|-------------|---------------|---------------|
| **RAG Triad** | {triad_score:.3f} | {triad_score_tru:.3f} |
| **Context Relevance** | {context_rel:.3f} | {context_rel_tru:.3f} |
| **Groundedness** | {grounded:.3f} | {grounded_tru:.3f}({groundedness_crit}) |
| **Answer Relevance** | {answer_rel:.3f} | {answer_rel_tru:.3f} |

        """
        return eval_info

    def _append_sources(self, response_txt: str, sources: List[Dict[str, Any]]) -> str:
        if not sources:
            return response_txt

        count = len(sources)
        if count == 0:
            return response_txt

        lines = []
        for idx, source in enumerate(sources, start=1):
            snippet = (source.get("snippet") or "").strip().replace("\n", " ")
            score = source.get("score")
            score_text = (
                f" (score {score:.2f})" if isinstance(score, (int, float)) else ""
            )
            lines.append(
                f"- ({idx}) {source.get('title', 'Unknown Source')}{score_text}: {snippet}"
            )

        return f"""
{response_txt}
---

<details>
    <summary><strong>Sources ({count}):</strong></summary>
    <p>
    {"<br/>".join(lines)}
    </p>
</details>
        """

    def reset_configuration(self) -> Dict[str, Any]:
        """Reset configuration to defaults."""
        defaults = {
            "enable_rag": True,
            "chunk_size": 512,
            "chunk_overlap": 50,
            "top_k": 5,
            "temperature": 0.1,
            "max_tokens": 1024,
            "answer_style": "balanced",
            "reranking_enabled": True,
            "top_n": 4,
        }

        self.config_manager.chat_config.enable_rag = defaults.get("enable_rag", True)
        self.config_manager.ingestion_config.chunk_size = defaults.get(
            "chunk_size", 512
        )
        self.config_manager.ingestion_config.chunk_overlap = defaults.get(
            "chunk_overlap", 50
        )
        self.config_manager.chat_config.top_k = defaults.get("top_k", 5)
        self.config_manager.chat_config.temperature = defaults.get("temperature", 0.1)
        self.config_manager.chat_config.max_tokens = defaults.get("max_tokens", 1024)
        self.config_manager.chat_config.answer_style = defaults.get(
            "answer_style", "balanced"
        )
        self.config_manager.chat_config.reranking_enabled = defaults.get(
            "reranking_enabled", True
        )
        self.config_manager.chat_config.top_n = defaults.get("top_n", 4)

        return {
            "status": "Configuration reset to defaults",
            "config": defaults,
        }

    def get_metrics_data(self) -> Dict[str, Any]:
        """Get current metrics data for UI display."""
        recent_metrics = self.metrics_tracker.get_recent_metrics(10)

        if recent_metrics:
            latest = recent_metrics[-1]
            return {
                "context_relevance": latest.context_relevance or 0.0,
                "groundedness": latest.groundedness or 0.0,
                "answer_relevance": latest.answer_relevance or 0.0,
                "rag_triad_score": latest.rag_triad_score or 0.0,
                "latency_ms": latest.latency_ms,
                "cost_usd": latest.cost_usd,
            }

        return {
            "context_relevance": 0.0,
            "groundedness": 0.0,
            "answer_relevance": 0.0,
            "rag_triad_score": 0.0,
            "latency_ms": 0.0,
            "cost_usd": 0.0,
        }

    def get_aggregated_metrics(self) -> Dict[str, Any]:
        """Get aggregated metrics for dashboard."""
        return self.metrics_tracker.get_metrics_summary()

    def ingest_documents(self, files: List[Any]) -> Dict[str, Any]:
        """Ingest uploaded documents into the vector store."""
        if not files:
            return {"status": "No files provided"}

        if not self.pipeline:
            return {"status": "RAG pipeline is unavailable"}

        try:
            result = self.pipeline.ingest_documents(
                files,
                chunk_size=self.config_manager.ingestion_config.chunk_size,
                chunk_overlap=self.config_manager.ingestion_config.chunk_overlap,
            )
            if not result:
                return {"status": "No documents ingested"}
            self.pipeline.reload_index()
            return result
        except Exception as exc:
            return {"status": f"Failed to ingest documents: {exc}"}

    def delete_index(self):
        if self.pipeline:
            self.pipeline.delete_index()

    def get_system_status(self) -> Dict[str, Any]:
        """Get current system status."""
        if self.pipeline:
            return self.pipeline.get_status()
        return {
            "model": self.config_manager.chat_config.model,
            "vector_store": "unavailable",
            "documents": 0,
            "chunks": 0,
        }

    def _status_as_tuple(self) -> Tuple[str, str, int, int]:
        status = self.get_system_status()
        return (
            str(status.get("model", "")),
            str(status.get("vector_store", "")),
            int(status.get("documents", 0) or 0),
            int(status.get("chunks", 0) or 0),
        )

    def create_interface(self) -> gr.Blocks:
        """Create the complete Gradio interface."""

        # Apply custom CSS
        css = UIComponents.create_custom_css()

        with gr.Blocks(
            title="Enhanced RAG Application",
            theme=gr.themes.Glass(),
            css=css,
            analytics_enabled=False,
        ) as interface:
            gr.Markdown("# Enhanced RAG Application with Evaluation")
            gr.Markdown(
                "Ask questions about your documents with real-time RAG triad evaluation."
            )

            with gr.Row():
                # Left panel - Configuration
                config_components = UIComponents.create_configuration_panel()

                # Center panel - Chat interface
                chat_components = UIComponents.create_chat_interface()

                # Right panel - Data ingestion
                data_ingestion = UIComponents.create_ingestion_panel()

            # Bottom panel - Metrics dashboard
            dashboard_components = UIComponents.create_metrics_dashboard()

            # Status panel
            status_components = UIComponents.create_status_panel()

            # Event handlers
            self._setup_event_handlers(
                interface,
                config_components,
                chat_components,
                data_ingestion,
                dashboard_components,
                status_components,
            )
        return interface

    def _setup_event_handlers(
        self,
        interface: gr.Blocks,
        config_components: ConfigPanelComponents,
        chat_components: ChatComponents,
        data_ingestion: IngestionComponents,
        dashboard_components: DashboardComponents,
        status_components: StatusComponents,
    ):
        """Setup event handlers for all UI components."""

        # Configuration references
        enable_rag = config_components.enable_rag
        top_k = config_components.top_k
        temperature = config_components.temperature
        max_tokens = config_components.max_tokens
        answer_style = config_components.answer_style
        reranking_enabled = config_components.reranking_enabled
        top_n = config_components.top_n
        reset_config = config_components.reset_config

        # Chat references
        chatbot = chat_components.chatbot
        msg = chat_components.msg
        submit = chat_components.submit

        # Data ingestion references
        split_type = data_ingestion.split_type
        chunk_size = data_ingestion.chunk_size
        chunk_overlap = data_ingestion.chunk_overlap
        perc_threshold = data_ingestion.perc_threshold
        window_size = data_ingestion.window_size
        file_upload = data_ingestion.file_upload
        ingest_btn = data_ingestion.ingest_btn
        ingest_status = data_ingestion.ingest_status
        clean_btn = data_ingestion.clean_btn

        # Status references
        model_status = status_components.model_status
        vectorstore_status = status_components.vectorstore_status
        documents_count = status_components.documents_count
        chunks_count = status_components.chunks_count
        refresh_status = status_components.refresh_status

        # Chat message handler
        submit.click(
            fn=self.process_message,
            inputs=[
                msg,
                chatbot,
                enable_rag,
                top_k,
                temperature,
                max_tokens,
                answer_style,
                reranking_enabled,
                top_n,
            ],
            outputs=[chatbot],
        )

        # Configuration handlers
        enable_rag.change(
            fn=lambda checked: (
                gr.update(visible=checked),
                gr.update(visible=checked),
                gr.update(visible=checked),
            ),
            inputs=enable_rag,
            outputs=[top_k, reranking_enabled, top_n],
        )
        reset_config.click(
            fn=self.reset_configuration,
            outputs=reset_config,
        )
        reranking_enabled.change(
            fn=lambda checked: gr.update(interactive=checked),
            inputs=reranking_enabled,
            outputs=top_n,
        )

        # Document ingestion handler
        split_type.change(
            fn=lambda item: (
                gr.update(interactive=(item == "Sentence")),
                gr.update(interactive=(item == "Semantic")),
                gr.update(interactive=(item == "SemanticWinfow")),
            ),
            inputs=[split_type],
            outputs=[chunk_overlap, perc_threshold, window_size],
        )
        ingest_btn.click(
            fn=self.ingest_documents, inputs=[file_upload], outputs=[ingest_status]
        )
        clean_btn.click(fn=self.delete_index)

        # Status refresh handler
        refresh_status.click(
            fn=lambda: self._status_as_tuple(),
            outputs=[
                model_status,
                vectorstore_status,
                documents_count,
                chunks_count,
            ],
        )

        # Loader helpers to adapt dict outputs to component values
        def _dashboard_loader():
            aggregated = self.metrics_tracker.get_aggregated_metrics()
            return (
                aggregated.total_queries,
                aggregated.total_cost_usd,
                aggregated.avg_latency_ms,
                aggregated.avg_rag_triad_score,
            )

        def _status_loader():
            return self._status_as_tuple()

        # Auto-refresh dashboard
        interface.load(
            fn=_dashboard_loader,
            outputs=[
                dashboard_components.total_queries,
                dashboard_components.total_cost,
                dashboard_components.avg_latency,
                dashboard_components.avg_triad,
            ],
        )

        # Auto-refresh status
        interface.load(
            fn=_status_loader,
            outputs=[
                model_status,
                vectorstore_status,
                documents_count,
                chunks_count,
            ],
        )


def launch_interface(
    config_path: str = "settings.yaml", server_port: int = 7860, share: bool = False
):
    """Launch the enhanced RAG interface."""

    interface = ChatInterface(config_path)
    app = interface.create_interface()

    app.launch(
        server_port=server_port,
        share=share,
        show_error=True,
        inbrowser=True,
    )


if __name__ == "__main__":
    launch_interface()
