from dataclasses import dataclass
from typing import Optional


@dataclass
class ChatConfig:
    """
    Configuration Manager for dynamic settings management.

    This module handles runtime configuration changes for chunk size,
    top-k retrieval, answer style, and other parameters.
    """

    enable_rag: bool = True
    mode: str = "openai"
    model: str = "gpt-5"
    top_k: int = 5
    answer_style: str = "balanced"  # concise, balanced, explanatory
    temperature: float = 0.1
    max_tokens: int = 1024
    reranking_enabled: bool = True
    top_n: int = 5


@dataclass
class LLMConfig:
    mode: str = "openai"
    model: str = "gpt-5"
    temperature: float = 0.1
    max_tokens: int = 1024
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    request_timeout: int = 180
    context_window: int = 4096


@dataclass
class EmbeddingConfig:
    mode: str = "openai"
    model: str = "text-embedding-3-small"
    embed_dim: int = 1536
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    request_timeout: int = 180


@dataclass
class VectorStoreConfig:
    database: str = "qdrant"


@dataclass
class QdrantConfig:
    path: Optional[str] = None
    url: Optional[str] = None
    api_key: Optional[str] = None
    prefer_grpc: bool = False
    collection_name: str = "search_queries"
    force_disable_check_same_thread: bool = True


@dataclass
class IngestionConfig:
    """Configuration for evaluation settings."""

    split_type: str = "Sentence"
    chunk_size: int = 512
    chunk_overlap: int = 50
    window_size: int = 3
    perc_threshold: int = 90
