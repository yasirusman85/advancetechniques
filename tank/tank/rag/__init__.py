"""
tank.rag — Retrieval-Augmented Generation pipeline.

Components:
  - Splitter      — splits text into overlapping chunks
  - Embedder      — turns text into vectors using an LLM provider
  - Retriever     — searches a vector DB given a query
  - RAGPipeline   — combines everything: ingest + query

Usage:
    from tank.rag import RAGPipeline
    from tank.providers import openai
    from tank.vectordb import InMemoryVectorDB

    pipeline = RAGPipeline(
        provider=openai(),
        vector_db=InMemoryVectorDB(),
    )

    # Ingest documents
    await pipeline.aingest(["Your text here...", "Another document..."])

    # Query
    answer = await pipeline.aquery("What is the main topic?")
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from tank.providers.base import BaseLLMProvider
from tank.types import Document, Message
from tank.vectordb import BaseVectorDB


# ---------------------------------------------------------------------------
# Text Splitter
# ---------------------------------------------------------------------------


class TextSplitter:
    """
    Splits text into overlapping chunks for ingestion.

    Args:
        chunk_size:    Target number of characters per chunk.
        chunk_overlap: Number of characters of overlap between chunks.
        separator:     Regex pattern to split on (defaults to sentence/paragraph breaks).
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        separator: str = r"\n\n|\n|(?<=[.!?])\s+",
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator

    def split(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Document]:
        """Split text and return a list of Documents."""
        # Split on natural boundaries first
        units = re.split(self.separator, text)
        units = [u.strip() for u in units if u.strip()]

        chunks: List[str] = []
        current = ""

        for unit in units:
            if len(current) + len(unit) + 1 <= self.chunk_size:
                current = f"{current} {unit}".strip() if current else unit
            else:
                if current:
                    chunks.append(current)
                # If single unit is too large, split it hard
                if len(unit) > self.chunk_size:
                    for i in range(0, len(unit), self.chunk_size - self.chunk_overlap):
                        chunks.append(unit[i: i + self.chunk_size])
                    current = ""
                else:
                    # Start new chunk with overlap from previous
                    overlap_text = current[-self.chunk_overlap:] if current else ""
                    current = f"{overlap_text} {unit}".strip() if overlap_text else unit

        if current:
            chunks.append(current)

        return [
            Document(text=chunk, metadata=metadata or {})
            for chunk in chunks
            if chunk.strip()
        ]

    def split_many(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Document]:
        """Split multiple texts."""
        docs: List[Document] = []
        for i, text in enumerate(texts):
            meta = metadatas[i] if metadatas and i < len(metadatas) else {}
            docs.extend(self.split(text, metadata=meta))
        return docs


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------


class Embedder:
    """
    Wraps an LLM provider's embedding capability.
    Handles batching automatically.

    Args:
        provider:    An LLM provider with embed() support.
        model:       Embedding model name (provider-specific).
        batch_size:  How many texts to embed per API call.
    """

    def __init__(
        self,
        provider: BaseLLMProvider,
        model: Optional[str] = None,
        batch_size: int = 100,
    ) -> None:
        self.provider = provider
        self.model = model
        self.batch_size = batch_size

    async def aembed_documents(self, documents: List[Document]) -> List[Document]:
        """Embed a list of Documents in place, returning them with .embedding set."""
        texts = [doc.text for doc in documents]
        vectors = await self._aembed_texts(texts)
        return [
            doc.model_copy(update={"embedding": vec})
            for doc, vec in zip(documents, vectors)
        ]

    async def aembed_query(self, query: str) -> List[float]:
        """Embed a single query string."""
        vectors = await self._aembed_texts([query])
        return vectors[0]

    async def _aembed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed texts in batches."""
        all_vectors: List[List[float]] = []
        kwargs: Dict[str, Any] = {}
        if self.model:
            kwargs["model"] = self.model

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i: i + self.batch_size]
            vectors = await self.provider.aembed(batch, **kwargs)
            all_vectors.extend(vectors)

        return all_vectors

    def embed_documents(self, documents: List[Document]) -> List[Document]:
        from tank.providers.base import _run_sync
        return _run_sync(self.aembed_documents(documents))

    def embed_query(self, query: str) -> List[float]:
        from tank.providers.base import _run_sync
        return _run_sync(self.aembed_query(query))


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------


class Retriever:
    """
    Semantic retriever: embeds a query and searches a vector DB.

    Args:
        embedder:   Embedder instance.
        vector_db:  Vector DB to search.
        top_k:      Number of results to return.
        threshold:  Minimum similarity score (0.0–1.0).
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_db: BaseVectorDB,
        top_k: int = 5,
        threshold: float = 0.0,
        filter: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.embedder = embedder
        self.vector_db = vector_db
        self.top_k = top_k
        self.threshold = threshold
        self.filter = filter

    async def aretrieve(self, query: str) -> List[Document]:
        """Retrieve relevant documents for a query."""
        query_vector = await self.embedder.aembed_query(query)
        results = await self.vector_db.asearch(
            query_vector,
            top_k=self.top_k,
            filter=self.filter,
        )
        if self.threshold > 0:
            results = [d for d in results if (d.score or 0) >= self.threshold]
        return results

    def retrieve(self, query: str) -> List[Document]:
        from tank.providers.base import _run_sync
        return _run_sync(self.aretrieve(query))


# ---------------------------------------------------------------------------
# RAG Pipeline
# ---------------------------------------------------------------------------

RAG_PROMPT_TEMPLATE = """Use the following retrieved context to answer the question.
If the context doesn't contain enough information, say so clearly.

Context:
{context}

Question: {question}

Answer:"""


class RAGPipeline:
    """
    End-to-end RAG pipeline: ingest text → embed → store → retrieve → generate.

    Usage:
        pipeline = RAGPipeline(provider=openai_provider, vector_db=InMemoryVectorDB())

        # Ingest
        await pipeline.aingest(["Document 1 content...", "Document 2..."])

        # Query (returns LLMResponse)
        response = await pipeline.aquery("What is the main topic?")
        print(response.message.content)

        # Or just retrieve documents
        docs = await pipeline.aretrieve("some topic")
    """

    def __init__(
        self,
        provider: BaseLLMProvider,
        vector_db: BaseVectorDB,
        embedding_model: Optional[str] = None,
        llm_model: Optional[str] = None,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        top_k: int = 5,
        score_threshold: float = 0.0,
        prompt_template: str = RAG_PROMPT_TEMPLATE,
        temperature: float = 0.3,
        max_tokens: Optional[int] = None,
    ) -> None:
        self.provider = provider
        self.vector_db = vector_db
        self.llm_model = llm_model
        self.prompt_template = prompt_template
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.splitter = TextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.embedder = Embedder(
            provider=provider,
            model=embedding_model,
        )
        self.retriever = Retriever(
            embedder=self.embedder,
            vector_db=vector_db,
            top_k=top_k,
            threshold=score_threshold,
        )

    async def aingest(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        split: bool = True,
    ) -> List[str]:
        """
        Ingest texts into the vector DB.

        Args:
            texts:     List of raw text strings.
            metadatas: Optional metadata dicts (one per text).
            split:     If True, split texts before embedding.

        Returns:
            List of document IDs added to the vector DB.
        """
        if split:
            docs = self.splitter.split_many(texts, metadatas=metadatas)
        else:
            docs = [
                Document(text=t, metadata=metadatas[i] if metadatas and i < len(metadatas) else {})
                for i, t in enumerate(texts)
            ]

        embedded = await self.embedder.aembed_documents(docs)
        ids = await self.vector_db.aadd(embedded)
        return ids

    async def aretrieve(self, query: str) -> List[Document]:
        """Retrieve relevant documents without generating an answer."""
        return await self.retriever.aretrieve(query)

    async def aquery(
        self,
        question: str,
        extra_context: Optional[str] = None,
        **llm_kwargs: Any,
    ):
        """
        Retrieve context and generate an answer.

        Returns an LLMResponse.
        """
        docs = await self.aretrieve(question)
        context_parts = [f"[{i+1}] {doc.text}" for i, doc in enumerate(docs)]
        if extra_context:
            context_parts.insert(0, extra_context)
        context = "\n\n".join(context_parts)

        prompt = self.prompt_template.format(context=context, question=question)

        return await self.provider.acomplete(
            [Message.user(prompt)],
            model=self.llm_model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **llm_kwargs,
        )

    async def astream_query(self, question: str, **llm_kwargs: Any):
        """Stream the generated answer."""
        docs = await self.aretrieve(question)
        context = "\n\n".join(f"[{i+1}] {doc.text}" for i, doc in enumerate(docs))
        prompt = self.prompt_template.format(context=context, question=question)

        return await self.provider.astream(
            [Message.user(prompt)],
            model=self.llm_model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **llm_kwargs,
        )

    # Sync wrappers
    def ingest(self, texts: List[str], **kwargs: Any) -> List[str]:
        from tank.providers.base import _run_sync
        return _run_sync(self.aingest(texts, **kwargs))

    def query(self, question: str, **kwargs: Any):
        from tank.providers.base import _run_sync
        return _run_sync(self.aquery(question, **kwargs))

    def retrieve(self, query: str) -> List[Document]:
        from tank.providers.base import _run_sync
        return _run_sync(self.aretrieve(query))


__all__ = [
    "TextSplitter",
    "Embedder",
    "Retriever",
    "RAGPipeline",
]
