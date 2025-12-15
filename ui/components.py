import gradio as gr

from .data_classes import (
    ChatComponents,
    ConfigPanelComponents,
    DashboardComponents,
    IngestionComponents,
    StatusComponents,
)


class UIComponents:
    """
    UI Components for enhanced Gradio interface.

    This module provides reusable UI components for the RAG application,
    including configuration controls, evaluation displays, and chat interface.
    """

    @staticmethod
    def create_configuration_panel() -> ConfigPanelComponents:
        """Create configuration panel with sliders and controls."""
        with gr.Column(variant="panel", elem_classes="config-panel") as container:
            gr.Markdown("## ⚙️ Configuration")

            with gr.Row():
                enable_rag = gr.Checkbox(
                    label="Enable RAG",
                    value=True,
                    info="Turn on/off RAG pipeline",
                    elem_id="enabl-rag-checkbox",
                )
                top_k = gr.Slider(
                    minimum=1,
                    maximum=20,
                    value=5,
                    step=1,
                    label="Top-K Chunks",
                    info="Number of relevant chunks to retrieve",
                    elem_id="top-k-slider",
                )

            with gr.Row():
                temperature = gr.Slider(
                    minimum=0.0,
                    maximum=2.0,
                    value=0.1,
                    step=0.1,
                    label="Temperature",
                    info="LLM temperature (0.0 = deterministic, 2.0 = creative)",
                    elem_id="temperature-slider",
                )

                max_tokens = gr.Slider(
                    minimum=100,
                    maximum=4000,
                    value=1024,
                    step=100,
                    label="Max Tokens",
                    info="Maximum tokens in LLM response",
                    elem_id="max-tokens-slider",
                )

            answer_style = gr.Radio(
                choices=["concise", "balanced", "explanatory"],
                value="balanced",
                label="Answer Style",
                info="Response style: brief, balanced, or detailed",
                elem_id="answer-style-radio",
            )

            with gr.Row():
                reranking_enabled = gr.Checkbox(
                    label="Enable Re-ranking",
                    value=True,
                    info="Run re-ranking model on RAG results",
                    elem_id="reranking-checkbox",
                )
                top_n = gr.Slider(
                    minimum=1,
                    maximum=20,
                    value=4,
                    interactive=reranking_enabled.value,
                    step=1,
                    label="Top-N in Rerank",
                    info="Number of top chunks after reranking",
                    elem_id="top-n-slider",
                )

            reset_config = gr.Button(
                "Reset to Defaults", variant="secondary", elem_id="reset-config-btn"
            )

        return ConfigPanelComponents(
            container=container,
            enable_rag=enable_rag,
            top_k=top_k,
            temperature=temperature,
            max_tokens=max_tokens,
            answer_style=answer_style,
            reranking_enabled=reranking_enabled,
            top_n=top_n,
            reset_config=reset_config,
        )

    @staticmethod
    def create_ingestion_panel() -> IngestionComponents:
        """Create data ingestion panel with file upload control."""
        with gr.Column(variant="panel", elem_classes="ingestion-panel") as container:
            gr.Markdown("## 📁 Data Ingestion")

            with gr.Row():
                split_type = gr.Radio(
                    choices=["Sentence", "Semantic", "SentenceWindow", "AutoMerging"],
                    interactive=True,
                    value="Sentence",
                    label="Splitter Type",
                    info="Splitter Type: Sentence, Semantic, SentenceWindow or AutoMerging",
                    elem_id="split-type-radio",
                )

            with gr.Row():
                chunk_size = gr.Slider(
                    interactive=True,
                    minimum=100,
                    maximum=2000,
                    value=512,
                    step=50,
                    label="Chunk Size (tokens)",
                    info="Size of document chunks for processing",
                    elem_id="chunk-size-slider",
                )

                chunk_overlap = gr.Slider(
                    interactive=True,
                    minimum=10,
                    maximum=100,
                    value=50,
                    step=5,
                    label="Chunk Overlap (tokens)",
                    info="How many tokens overlapped between chunks",
                    elem_id="chunk-overlap-slider",
                )

            with gr.Row():
                perc_threshold = gr.Slider(
                    interactive=True,
                    minimum=0,
                    maximum=100,
                    value=85,
                    step=5,
                    label="Breakpoint Percentile Threshold (0-100)",
                    info="Similarity threshold, % (academic:75, narrative:90, general:85)",
                    elem_id="perc-threshold-slider",
                )
            with gr.Row():
                window_size = gr.Slider(
                    interactive=True,
                    minimum=1,
                    maximum=5,
                    value=3,
                    step=1,
                    label="Window Size",
                    info="How many sentences on either side to capture",
                    elem_id="window-size-slider",
                )

            with gr.Accordion("📁 Upload Documents", open=False):
                file_upload = gr.File(
                    label="Upload Document",
                    file_types=[".txt", ".pdf", ".docx", ".md"],
                    file_count="multiple",
                    elem_id="file-upload",
                )

                ingest_btn = gr.Button(
                    "Ingest Documents", variant="primary", elem_id="ingest-btn"
                )

                ingest_status = gr.Textbox(
                    label="Ingestion Status",
                    value="No documents ingested",
                    lines=2,
                    autoscroll=True,
                    interactive=True,
                    elem_id="ingest-status",
                )
                clean_btn = gr.Button(
                    "Delete Index", variant="secondary", elem_id="clean-btn"
                )

        return IngestionComponents(
            container=container,
            split_type=split_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            perc_threshold=perc_threshold,
            window_size=window_size,
            file_upload=file_upload,
            ingest_btn=ingest_btn,
            ingest_status=ingest_status,
            clean_btn=clean_btn,
        )

    @staticmethod
    def create_chat_interface() -> ChatComponents:
        """Create main chat interface."""
        with gr.Column(variant="panel", elem_classes="chat-panel") as container:
            gr.Markdown("## 💬 Chat with Documents")

            chatbot = gr.Chatbot(
                type="messages",
                label="Conversation",
                height=400,
                elem_id="chatbot-display",
            )

            with gr.Row():
                msg = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask a question about your documents...",
                    autoscroll=True,
                    lines=4,
                    elem_id="user-input",
                )

            submit = gr.Button("Send", variant="primary", elem_id="submit-btn")

        return ChatComponents(
            container=container,
            chatbot=chatbot,
            msg=msg,
            submit=submit,
        )

    @staticmethod
    def create_metrics_dashboard() -> DashboardComponents:
        """Create comprehensive metrics dashboard."""
        with gr.Column(variant="panel", elem_classes="dashboard-panel") as container:
            gr.Markdown("## 📈 Performance Dashboard")

            with gr.Tabs():
                with gr.TabItem("Overview"):
                    with gr.Row():
                        total_queries = gr.Number(
                            label="Total Queries",
                            value=0,
                            interactive=False,
                            elem_id="total-queries",
                        )

                        total_cost = gr.Number(
                            label="Total Cost ($)",
                            value=0.0,
                            precision=4,
                            interactive=False,
                            elem_id="total-cost",
                        )

                    with gr.Row():
                        avg_latency = gr.Number(
                            label="Avg Latency (ms)",
                            value=0.0,
                            precision=3,
                            interactive=False,
                            elem_id="avg-latency",
                        )

                        avg_triad = gr.Number(
                            label="Avg RAG Triad",
                            value=0.0,
                            minimum=0.0,
                            maximum=1.0,
                            precision=4,
                            interactive=False,
                            elem_id="avg-triad",
                        )

        return DashboardComponents(
            container=container,
            total_queries=total_queries,
            total_cost=total_cost,
            avg_latency=avg_latency,
            avg_triad=avg_triad,
        )

    @staticmethod
    def create_status_panel() -> StatusComponents:
        """Create status panel showing system information."""
        with gr.Column(variant="panel", elem_classes="status-panel") as container:
            gr.Markdown("## 📋 System Status")

            with gr.Row():
                model_status = gr.Textbox(
                    label="LLM Model",
                    value="gpt-5",
                    interactive=False,
                    elem_id="model-status",
                )

                vectorstore_status = gr.Textbox(
                    label="Vector Store",
                    value="Qdrant",
                    interactive=False,
                    elem_id="vectorstore-status",
                )

            with gr.Row():
                documents_count = gr.Number(
                    label="Documents Ingested",
                    value=0,
                    interactive=False,
                    elem_id="docs-count",
                )

                chunks_count = gr.Number(
                    label="Total Chunks",
                    value=0,
                    interactive=False,
                    elem_id="chunks-count",
                )

            refresh_status = gr.Button(
                "Refresh Status", variant="secondary", elem_id="refresh-status-btn"
            )

        return StatusComponents(
            container=container,
            model_status=model_status,
            vectorstore_status=vectorstore_status,
            documents_count=documents_count,
            chunks_count=chunks_count,
            refresh_status=refresh_status,
        )

    @staticmethod
    def create_custom_css() -> str:
        """Create custom CSS for enhanced styling."""
        return """
        /* Enhanced chat styling */
        #chatbot-display {
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        
        /* Button hover effects */
        .gradio-button {
            transition: all 0.3s ease;
        }
        
        .gradio-button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        }
        
        /* Metric value styling */
        .gradio-number {
            font-size: 1.2em;
        }
        
        /* Panel title styling */
        .gradio-markdown h2 {
            color: white;
            text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
            margin-bottom: 15px;
        }
        """
