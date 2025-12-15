from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    NodeParser,
    SemanticSplitterNodeParser,
    SentenceSplitter,
    SentenceWindowNodeParser,
)
from llama_index.core.postprocessor import (
    MetadataReplacementPostProcessor,
    SentenceTransformerRerank,
)
from llama_index.core.prompts import PromptTemplate
from llama_index.core.query_engine import BaseQueryEngine, RetrieverQueryEngine
from llama_index.core.response_synthesizers import (
    ResponseMode,
    get_response_synthesizer,
)
from llama_index.core.retrievers import (
    AutoMergingRetriever,
    BaseRetriever,
    VectorIndexRetriever,
)
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI as LlamaOpenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient, QdrantClient

from utils.config_manager import ConfigManager

logging.basicConfig(level=logging.WARN)


class RAGPipeline:
    """Core RAG pipeline built with LlamaIndex and Qdrant.
    Encapsulates ingestion, storage, retrieval and answering.
    """

    def __init__(self, config_manager: ConfigManager) -> None:
        self.config_manager = config_manager
        self.documents_dir = Path("data/documents")
        self.storage_dir = Path("data/storage")
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.stats_path = self.storage_dir / "stats.json"
        self.collection_name = (
            self.config_manager.qdrant_config.collection_name or "rag_documents"
        )
        self._llm = None
        self._vector_retriever: Optional[VectorIndexRetriever] = None
        self.documents_count, self.chunks_count = self._load_stats()
        self.qdrant_client, self.qdrant_aclient = self._init_qdrant_clients()
        self.vector_store = QdrantVectorStore(
            collection_name=self.collection_name,
            client=self.qdrant_client,
            aclient=self.qdrant_aclient,
            enable_hybrid=False,
            # fastembed_sparse_model="Qdrant/bm25",
            # fastembed_sparse_model="Qdrant/bm42-all-minilm-l6-v2-attentions",
            batch_size=20,
        )

        self.storage_context = StorageContext.from_defaults(
            vector_store=self.vector_store
        )
        self.index = self._load_index()
        self._refresh_counters()

    def _init_qdrant_clients(self) -> tuple[QdrantClient, AsyncQdrantClient]:
        url = self.config_manager.qdrant_config.url
        api_key = self.config_manager.qdrant_config.api_key
        prefer_grpc = self.config_manager.qdrant_config.prefer_grpc
        return QdrantClient(
            url=url, api_key=api_key, prefer_grpc=prefer_grpc
        ), AsyncQdrantClient(url=url, api_key=api_key, prefer_grpc=prefer_grpc)

    def _configure_settings(
        self,
        *,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        # chat_cfg = self.config_manager.chat_config
        llm_cfg = self.config_manager.llm_config
        embedding_cfg = self.config_manager.embedding_config
        ingestion_cfg = self.config_manager.ingestion_config

        chunk_sz = chunk_size or ingestion_cfg.chunk_size
        overlap = chunk_overlap or ingestion_cfg.chunk_overlap
        temp = temperature if temperature is not None else llm_cfg.temperature
        max_toks = max_tokens if max_tokens is not None else llm_cfg.max_tokens

        Settings.embed_model = OpenAIEmbedding(
            model=embedding_cfg.model,
            api_key=embedding_cfg.api_key,
        )

        self._llm = LlamaOpenAI(
            model=llm_cfg.model,
            api_key=llm_cfg.api_key,
            temperature=temp,
            max_tokens=max_toks,
            timeout=llm_cfg.request_timeout,
        )
        Settings.llm = self._llm
        Settings.chunk_size = chunk_sz
        Settings.node_parser = SentenceSplitter(
            chunk_size=chunk_sz, chunk_overlap=overlap
        )

    def _load_index(self) -> Optional[VectorStoreIndex]:
        try:
            if self.qdrant_client.collection_exists(self.collection_name):
                return VectorStoreIndex.from_vector_store(
                    vector_store=self.vector_store,
                    storage_context=self.storage_context,
                )
        except Exception as exc:
            print(f"Failed to load index from Qdrant: {exc}")
        return None

    def _refresh_counters(self) -> None:
        self.chunks_count = self._normalize_count(self.chunks_count)
        self.documents_count = self._normalize_count(self.documents_count)
        self._save_stats()

    def _build_document_parser(self) -> NodeParser:
        if self.config_manager.ingestion_config.split_type == "Semantic":
            return SemanticSplitterNodeParser(
                include_metadata=True,
                include_prev_next_rel=False,
                buffer_size=2,
                embed_model=Settings.embed_model,
                breakpoint_percentile_threshold=self.config_manager.ingestion_config.perc_threshold,
            )
        if self.config_manager.ingestion_config.split_type == "SentenceWindow":
            return SentenceWindowNodeParser.from_defaults(
                window_size=self.config_manager.ingestion_config.window_size,
                window_metadata_key="window",
                original_text_metadata_key="original_text",
            )
        if self.config_manager.ingestion_config.split_type == "AutoMerging":
            chunk_size = self.config_manager.ingestion_config.chunk_size
            chunk_sizes = [
                chunk_size * 4,
                chunk_size,
                round(chunk_size / 4),
            ]  # [2048, 512, 128]
            return HierarchicalNodeParser.from_defaults(chunk_sizes=chunk_sizes)
        return Settings.node_parser or SentenceSplitter(
            chunk_size=self.config_manager.ingestion_config.chunk_size,
            chunk_overlap=self.config_manager.ingestion_config.chunk_overlap,
        )

    def _build_query_engine(
        self, retriever: BaseRetriever, synthesizer: Any
    ) -> BaseQueryEngine:
        postprocessors = []
        if self.config_manager.chat_config.reranking_enabled:
            top_n = self.config_manager.chat_config.top_n
            reranker = SentenceTransformerRerank(
                top_n=top_n,
            )
            postprocessors.append(reranker)

        splitter_type = self.config_manager.ingestion_config.split_type.lower()
        if not self.index:
            raise Exception("There's no vector index initialized")
        if splitter_type == "automerging":
            base_retriever = self.index.as_retriever(
                similarity_top_k=self.config_manager.chat_config.top_k
            )
            retriever = AutoMergingRetriever(
                base_retriever,  # type: ignore
                self.index.storage_context,
                verbose=True,
            )
            return RetrieverQueryEngine.from_args(
                retriever, node_postprocessors=postprocessors
            )
        if splitter_type == "sentencewindow":
            postproc = MetadataReplacementPostProcessor(target_metadata_key="window")
            if postprocessors == []:
                top_n = self.config_manager.chat_config.top_n
                postprocessors.append(SentenceTransformerRerank(top_n=top_n))
            postprocessors.append(postproc)
            return self.index.as_query_engine(
                similarity_top_k=self.config_manager.chat_config.top_k,
                node_postprocessors=postprocessors,
            )
        # Sentence and all others
        return RetrieverQueryEngine(
            retriever=retriever,
            response_synthesizer=synthesizer,
            node_postprocessors=postprocessors,
        )

    def reload_index(self):
        self.index = self._load_index()
        self._save_stats()
        self._refresh_counters()

    def delete_index(self):
        self.vector_store.clear()
        self.reload_index()

    def ingest_documents(
        self,
        files: Sequence[Any],
        *,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not files:
            return {"status": "No files provided"}

        saved_files = self._persist_files(files)
        if not saved_files:
            return {"status": "Unable to read uploaded files"}
        reader = SimpleDirectoryReader(input_files=saved_files)
        documents = reader.load_data()
        if not documents:
            return {"status": "No readable text found in uploaded files"}

        self._configure_settings(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        parser = self._build_document_parser()
        nodes = parser.get_nodes_from_documents(documents)

        if self.index is None:
            self.index = VectorStoreIndex(
                nodes=nodes,
                storage_context=self.storage_context,
                show_progress=True,
            )
        else:
            self.index.insert_nodes(nodes)

        current_docs = self._normalize_count(self.documents_count)
        current_chunks = self._normalize_count(self.chunks_count)
        self.documents_count = current_docs + len(documents)
        self.chunks_count = current_chunks + len(nodes)
        self._save_stats()
        self._refresh_counters()

        return {
            "status": f"Ingested {len(documents)} documents",
            "documents_count": self.documents_count,
            "chunks_count": self.chunks_count,
        }

    def query(
        self,
        question: str,
    ) -> Dict[str, Any]:
        """Query workflow"""

        if not self.index:
            raise RuntimeError("No documents ingested yet. Please upload files first.")

        top_k = self.config_manager.chat_config.top_k
        answer_style = self.config_manager.chat_config.answer_style.lower()
        temperature = self.config_manager.chat_config.temperature
        max_tokens = self.config_manager.chat_config.max_tokens
        self._configure_settings(temperature=temperature, max_tokens=max_tokens)

        prompt_template = self._build_prompt(answer_style)
        retriever = self._build_vector_retriever(top_k)
        response_synthesizer = get_response_synthesizer(
            response_mode=ResponseMode.COMPACT,
            text_qa_template=prompt_template,
            llm=self._llm,
        )

        query_engine = self._build_query_engine(retriever, response_synthesizer)
        query_bundle = QueryBundle(query_str=question)
        retrieved_nodes = query_engine.retrieve(query_bundle=query_bundle)
        response = query_engine.synthesize(
            query_bundle=query_bundle, nodes=retrieved_nodes
        )
        answer = str(response)
        sources = self._format_sources(retrieved_nodes)
        contexts = [
            (node.node.get_content() if node.node is not None else "")
            for node in retrieved_nodes
        ]

        return {
            "answer": answer,
            "sources": sources,
            "context": contexts,
            "raw_response": response,
        }

    def get_status(self) -> Dict[str, Any]:
        return {
            "model": self.config_manager.chat_config.model,
            "vector_store": self.config_manager.vector_store_config.database,
            "documents": self.documents_count,
            "chunks": self.chunks_count,
        }

    def _persist_files(self, files: Sequence[Any]) -> List[str]:
        saved_paths: List[str] = []
        for file in files:
            path = None
            if isinstance(file, (str, Path)):
                path = Path(file)
            elif hasattr(file, "name"):
                path = Path(file.name)
            if path is None or not path.exists():
                continue
            destination = self.documents_dir / path.name
            shutil.copy(path, destination)
            saved_paths.append(str(destination))
        return saved_paths

    def _build_vector_retriever(self, top_k: int) -> VectorIndexRetriever:
        if not self.index:
            raise RuntimeError("Index not initialized")
        if (
            self._vector_retriever is None
            or self._vector_retriever.similarity_top_k != top_k
        ):
            self._vector_retriever = VectorIndexRetriever(
                index=self.index,
                similarity_top_k=top_k,
                # sparse_top_k=top_k,
                # hybrid_top_k=top_k,
                # vector_store_query_mode=VectorStoreQueryMode.HYBRID,
                # alpha=0.5,
            )
        return self._vector_retriever

    def _build_prompt(self, answer_style: str) -> PromptTemplate:
        style_name = answer_style.lower()
        style_prompts = {
            "concise": "Respond in 2-3 sentences focusing only on essential facts.",
            "balanced": "Provide a structured answer summarizing key points with light detail.",
            "explanatory": "Offer a thorough explanation with supporting details and caveats.",
        }
        instruction = style_prompts.get(style_name, style_prompts[answer_style])
        prompt_str = (
            "You are a retrieval-augmented assistant. Use only the provided context to answer.\n"
            f"Answer style: {instruction}\n\n"
            "Context:\n{context_str}\n\nQuestion: {query_str}\nAnswer:"
        )
        return PromptTemplate(prompt_str)

    def _format_sources(self, nodes: Sequence[NodeWithScore]) -> List[Dict[str, Any]]:
        sources: List[Dict[str, Any]] = []
        for idx, node in enumerate(nodes, start=1):
            base_node = node.node
            metadata = getattr(base_node, "metadata", {}) or {}
            title = (
                metadata.get("file_name")
                or metadata.get("file_path")
                or metadata.get("source")
                or f"Chunk {idx}"
            )
            snippet = (base_node.get_content() if base_node else "") or ""
            sources.append(
                {
                    "id": getattr(base_node, "node_id", f"chunk-{idx}"),
                    "title": title,
                    "score": round(node.score or 0.0, 4),
                    "snippet": snippet,
                }
            )
        return sources

    @staticmethod
    def _normalize_count(value: Optional[int]) -> int:
        try:
            if value is None:
                return 0
            return int(value)
        except (TypeError, ValueError):
            return 0

    def _load_stats(self) -> tuple[int, int]:
        if self.stats_path.exists():
            try:
                import json

                with open(self.stats_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return (
                        self._normalize_count(data.get("documents")),
                        self._normalize_count(data.get("chunks")),
                    )
            except Exception:
                pass
        return 0, 0

    def _save_stats(self) -> None:
        try:
            import json

            with open(self.stats_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "documents": self._normalize_count(self.documents_count),
                        "chunks": self._normalize_count(self.chunks_count),
                    },
                    f,
                )
        except Exception:
            pass
