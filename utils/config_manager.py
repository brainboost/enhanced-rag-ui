import os
import re
from dataclasses import asdict
from typing import Any, Dict, Optional

import yaml

from .config_types import (
    ChatConfig,
    EmbeddingConfig,
    IngestionConfig,
    LLMConfig,
    QdrantConfig,
    VectorStoreConfig,
)

ENV_PATTERN = re.compile(r"\$\{([^:}]+)(?::([^}]*))?\}")


class ConfigManager:
    """Manages dynamic configuration for the RAG application."""

    def __init__(self, config_path: str = "settings.yaml"):
        self.config_path = config_path
        self.chat_config = ChatConfig()
        self.llm_config = LLMConfig()
        self.embedding_config = EmbeddingConfig()
        self.vector_store_config = VectorStoreConfig()
        self.qdrant_config = QdrantConfig()
        self.ingestion_config = IngestionConfig()
        self._load_base_config()

    def _resolve_env_value(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        match = ENV_PATTERN.fullmatch(value.strip())
        if not match:
            return value
        env_var, default = match.groups()
        return os.getenv(env_var, default or "")

    def _load_base_config(self):
        """Load base configuration from YAML file."""
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}

            ingestion_config = config.get("ingestion", {})
            self.ingestion_config.split_type = ingestion_config.get(
                "split_type", "Sentence"
            )
            self.ingestion_config.chunk_size = ingestion_config.get("chunk_size", 512)
            self.ingestion_config.chunk_overlap = ingestion_config.get(
                "chunk_overlap", 50
            )
            self.ingestion_config.window_size = ingestion_config.get("window_size", 3)
            self.ingestion_config.perc_threshold = ingestion_config.get(
                "perc_threshold", 90
            )

            llm_cfg = config.get("llm", {})
            self.chat_config.mode = llm_cfg.get("mode", self.chat_config.mode)
            self.chat_config.model = llm_cfg.get("model", self.chat_config.model)
            self.chat_config.temperature = llm_cfg.get(
                "temperature", self.chat_config.temperature
            )
            self.chat_config.max_tokens = llm_cfg.get(
                "max_tokens", self.chat_config.max_tokens
            )
            self.chat_config.reranking_enabled = llm_cfg.get(
                "reranking_enabled", self.chat_config.reranking_enabled
            )
            self.chat_config.top_n = llm_cfg.get("top_n", self.chat_config.top_n)

            self.llm_config = LLMConfig(
                mode=llm_cfg.get("mode", self.llm_config.mode),
                model=llm_cfg.get("model", self.llm_config.model),
                temperature=llm_cfg.get("temperature", self.llm_config.temperature),
                max_tokens=llm_cfg.get("max_tokens", self.llm_config.max_tokens),
                api_base=self._resolve_env_value(llm_cfg.get("api_base")),
                api_key=self._resolve_env_value(llm_cfg.get("api_key"))
                or os.getenv("OPENAI_API_KEY"),
                request_timeout=llm_cfg.get(
                    "request_timeout", self.llm_config.request_timeout
                ),
                context_window=llm_cfg.get(
                    "context_window", self.llm_config.context_window
                ),
            )

            embedding_cfg = config.get("embedding", {})
            self.embedding_config = EmbeddingConfig(
                mode=embedding_cfg.get("mode", self.embedding_config.mode),
                model=embedding_cfg.get("model", self.embedding_config.model),
                embed_dim=embedding_cfg.get(
                    "embed_dim", self.embedding_config.embed_dim
                ),
                api_base=self._resolve_env_value(embedding_cfg.get("api_base")),
                api_key=self._resolve_env_value(embedding_cfg.get("api_key"))
                or self.llm_config.api_key
                or os.getenv("OPENAI_API_KEY"),
                request_timeout=embedding_cfg.get(
                    "request_timeout", self.embedding_config.request_timeout
                ),
            )

            self.vector_store_config = VectorStoreConfig(
                database=config.get("vectorstore", {}).get("database", "qdrant")
            )

            qdrant_cfg = config.get("qdrant", {})
            self.qdrant_config = QdrantConfig(
                path=self._resolve_env_value(qdrant_cfg.get("path")),
                url=self._resolve_env_value(qdrant_cfg.get("url"))
                or os.getenv("QDRANT_URL"),
                api_key=self._resolve_env_value(qdrant_cfg.get("api_key"))
                or os.getenv("QDRANT_API_KEY"),
                prefer_grpc=qdrant_cfg.get("prefer_grpc", False),
                collection_name=qdrant_cfg.get("collection", "rag_documents"),
                force_disable_check_same_thread=qdrant_cfg.get(
                    "force_disable_check_same_thread", True
                ),
            )

        except FileNotFoundError:
            print(f"Config file {self.config_path} not found, using defaults")
        except Exception as e:
            print(f"Error loading config: {e}")

    def update_temperature(self, temperature: float) -> Dict[str, Any]:
        """Update LLM temperature."""
        self.chat_config.temperature = temperature
        self.llm_config.temperature = temperature
        return {"temperature": temperature}

    def update_max_tokens(self, max_tokens: int) -> Dict[str, Any]:
        self.chat_config.max_tokens = max_tokens
        self.llm_config.max_tokens = max_tokens
        return {"max_tokens": max_tokens}

    def save_config(self, path: Optional[str] = None):
        """Save current configuration to file."""
        save_path = path or f"{self.config_path}.dynamic"
        config = {
            "chat": {
                "top_k": self.chat_config.top_k,
                "answer_style": self.chat_config.answer_style,
                "temperature": self.chat_config.temperature,
                "max_tokens": self.chat_config.max_tokens,
                "reranking_enabled": self.chat_config.reranking_enabled,
                "top_n": self.chat_config.top_n,
            },
            "ingestion": {
                "split_type": self.ingestion_config.split_type,
                "chunk_size": self.ingestion_config.chunk_size,
                "chunk_overlap": self.ingestion_config.chunk_overlap,
                "window_size": self.ingestion_config.window_size,
                "perc_threshold": self.ingestion_config.perc_threshold,
            },
            "llm": asdict(self.llm_config),
            "embedding": asdict(self.embedding_config),
            "vectorstore": asdict(self.vector_store_config),
            "qdrant": asdict(self.qdrant_config),
        }

        try:
            with open(save_path, "w", encoding="utf-8") as f:
                yaml.dump(config, f, default_flow_style=False)
        except Exception as e:
            print(f"Error saving config: {e}")
