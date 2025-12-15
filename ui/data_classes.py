from dataclasses import dataclass

import gradio as gr


@dataclass
class ConfigPanelComponents:
    enable_rag: gr.Checkbox
    container: gr.Column
    top_k: gr.Slider
    temperature: gr.Slider
    max_tokens: gr.Slider
    answer_style: gr.Radio
    reranking_enabled: gr.Checkbox
    top_n: gr.Slider
    reset_config: gr.Button


@dataclass
class ChatComponents:
    container: gr.Column
    chatbot: gr.Chatbot
    msg: gr.Textbox
    submit: gr.Button


@dataclass
class IngestionComponents:
    container: gr.Column
    split_type: gr.Radio
    chunk_size: gr.Slider
    chunk_overlap: gr.Slider
    perc_threshold: gr.Slider
    window_size: gr.Slider
    file_upload: gr.File
    ingest_btn: gr.Button
    ingest_status: gr.Textbox
    clean_btn: gr.Button


@dataclass
class DashboardComponents:
    container: gr.Column
    total_queries: gr.Number
    total_cost: gr.Number
    avg_latency: gr.Number
    avg_triad: gr.Number


@dataclass
class StatusComponents:
    container: gr.Column
    model_status: gr.Textbox
    vectorstore_status: gr.Textbox
    documents_count: gr.Number
    chunks_count: gr.Number
    refresh_status: gr.Button
