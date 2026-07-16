"""
tank.vectordb — Unified vector database interface + built-in adapters.

Unified interface works with:
  - In-memory (built-in, no deps)
  - Qdrant
  - Pinecone
  - Weaviate
  - pgvector (via psycopg2)

Usage:
    # In-memory (great for testing)
    db = InMemoryVectorDB()

    # Qdrant
    db = QdrantAdapter(url="http://localhost:6333", collection="docs")

    # Add documents
    await db.aadd(documents)

    # Search
    results = await db.asearch(query_vector, top_k=5)
"""

from __future__ import annotations

import math
import uuid
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from tank.types import Document


# ---------------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------------


class BaseVectorDB(ABC):
    """Abstract interface all vector DB adapters must implement."""

    @abstractmethod
    async def aadd(self, documents: List[Document]) -> List[str]:
        """Add documents to the store. Returns list of IDs."""
        ...

    @abstractmethod
    async def asearch(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """Search for nearest neighbors by vector."""
        ...

    @abstractmethod
    async def adelete(self, ids: List[str]) -> None:
        """Delete documents by ID."""
        ...

    @abstractmethod
    async def aclear(self) -> None:
        """Remove all documents."""
        ...

    # Sync wrappers
    def add(self, documents: List[Document]) -> List[str]:
        from tank.providers.base import _run_sync
        return _run_sync(self.aadd(documents))

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        from tank.providers.base import _run_sync
        return _run_sync(self.asearch(query_vector, top_k=top_k, filter=filter))

    def delete(self, ids: List[str]) -> None:
        from tank.providers.base import _run_sync
        return _run_sync(self.adelete(ids))

    def clear(self) -> None:
        from tank.providers.base import _run_sync
        return _run_sync(self.aclear())


# ---------------------------------------------------------------------------
# In-Memory adapter (no external deps — perfect for development/testing)
# ---------------------------------------------------------------------------


class InMemoryVectorDB(BaseVectorDB):
    """
    Simple in-memory vector store using cosine similarity.
    Supports metadata filtering. Not for production scale.

    Usage:
        db = InMemoryVectorDB()
        await db.aadd([Document(text="hello", embedding=[0.1, 0.2, ...])])
        results = await db.asearch(query_vector, top_k=3)
    """

    def __init__(self) -> None:
        self._store: Dict[str, Document] = {}

    async def aadd(self, documents: List[Document]) -> List[str]:
        ids: List[str] = []
        for doc in documents:
            if not doc.id:
                doc = doc.model_copy(update={"id": uuid.uuid4().hex})
            self._store[doc.id] = doc
            ids.append(doc.id)
        return ids

    async def asearch(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        candidates = list(self._store.values())

        # Metadata filter
        if filter:
            candidates = [
                d for d in candidates
                if all(d.metadata.get(k) == v for k, v in filter.items())
            ]

        # Score by cosine similarity
        scored: List[Tuple[float, Document]] = []
        for doc in candidates:
            if doc.embedding is None:
                continue
            score = _cosine_similarity(query_vector, doc.embedding)
            scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            doc.model_copy(update={"score": score})
            for score, doc in scored[:top_k]
        ]

    async def adelete(self, ids: List[str]) -> None:
        for doc_id in ids:
            self._store.pop(doc_id, None)

    async def aclear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        return f"<InMemoryVectorDB docs={len(self._store)}>"


# ---------------------------------------------------------------------------
# Qdrant adapter
# ---------------------------------------------------------------------------


class QdrantAdapter(BaseVectorDB):
    """
    Qdrant vector database adapter.

    Install: pip install tank[qdrant]

    Usage:
        db = QdrantAdapter(url="http://localhost:6333", collection="my_docs")
        await db.aadd(documents)
    """

    def __init__(
        self,
        url: str = "http://localhost:6333",
        api_key: Optional[str] = None,
        collection: str = "tank",
        vector_size: int = 1536,
        distance: str = "Cosine",
    ) -> None:
        try:
            from qdrant_client import AsyncQdrantClient
            
        except ImportError:
            raise ImportError(
                "qdrant-client is required. Install with: pip install tank[qdrant]"
            )

        self._collection = collection
        self._vector_size = vector_size
        self._distance = distance
        self._client = AsyncQdrantClient(url=url, api_key=api_key)
        self._AsyncQdrantClient = AsyncQdrantClient

    async def _ensure_collection(self) -> None:
        
        dist_map = {"Cosine": Distance.COSINE, "Euclidean": Distance.EUCLID, "Dot": Distance.DOT}
        collections = await self._client.get_collections()
        existing = {c.name for c in collections.collections}
        if self._collection not in existing:
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(
                    size=self._vector_size,
                    distance=dist_map.get(self._distance, Distance.COSINE),
                ),
            )

    async def aadd(self, documents: List[Document]) -> List[str]:
        from qdrant_client.models import PointStruct
        await self._ensure_collection()

        points = []
        ids: List[str] = []
        for doc in documents:
            if doc.embedding is None:
                raise ValueError(f"Document '{doc.id}' has no embedding.")
            doc_id = doc.id or uuid.uuid4().hex
            ids.append(doc_id)
            points.append(PointStruct(
                id=doc_id,
                vector=doc.embedding,
                payload={"text": doc.text, **doc.metadata},
            ))

        await self._client.upsert(collection_name=self._collection, points=points)
        return ids

    async def asearch(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        qdrant_filter = None
        if filter:
            qdrant_filter = Filter(
                must=[FieldCondition(key=k, match=MatchValue(value=v)) for k, v in filter.items()]
            )

        results = await self._client.search(
            collection_name=self._collection,
            query_vector=query_vector,
            limit=top_k,
            query_filter=qdrant_filter,
        )

        return [
            Document(
                id=str(r.id),
                text=r.payload.get("text", ""),
                metadata={k: v for k, v in r.payload.items() if k != "text"},
                score=r.score,
            )
            for r in results
        ]

    async def adelete(self, ids: List[str]) -> None:
        from qdrant_client.models import PointIdsList
        await self._client.delete(
            collection_name=self._collection,
            points_selector=PointIdsList(points=ids),
        )

    async def aclear(self) -> None:
        await self._client.delete_collection(self._collection)


# ---------------------------------------------------------------------------
# Pinecone adapter
# ---------------------------------------------------------------------------


class PineconeAdapter(BaseVectorDB):
    """
    Pinecone vector database adapter.

    Install: pip install tank[pinecone]

    Usage:
        db = PineconeAdapter(api_key="...", index_name="my-index")
    """

    def __init__(
        self,
        api_key: str,
        index_name: str,
        namespace: str = "",
        environment: str = "us-east-1-aws",
    ) -> None:
        try:
            from pinecone import Pinecone
        except ImportError:
            raise ImportError(
                "pinecone-client is required. Install with: pip install tank[pinecone]"
            )

        self._pc = Pinecone(api_key=api_key)
        self._index = self._pc.Index(index_name)
        self._namespace = namespace

    async def aadd(self, documents: List[Document]) -> List[str]:
        vectors = []
        ids: List[str] = []
        for doc in documents:
            if doc.embedding is None:
                raise ValueError(f"Document '{doc.id}' has no embedding.")
            doc_id = doc.id or uuid.uuid4().hex
            ids.append(doc_id)
            vectors.append({
                "id": doc_id,
                "values": doc.embedding,
                "metadata": {"text": doc.text, **doc.metadata},
            })

        await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self._index.upsert(vectors=vectors, namespace=self._namespace),
        )
        return ids

    async def asearch(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        results = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self._index.query(
                vector=query_vector,
                top_k=top_k,
                filter=filter,
                include_metadata=True,
                namespace=self._namespace,
            ),
        )
        return [
            Document(
                id=m.id,
                text=m.metadata.get("text", ""),
                metadata={k: v for k, v in m.metadata.items() if k != "text"},
                score=m.score,
            )
            for m in results.matches
        ]

    async def adelete(self, ids: List[str]) -> None:
        await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self._index.delete(ids=ids, namespace=self._namespace),
        )

    async def aclear(self) -> None:
        await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self._index.delete(delete_all=True, namespace=self._namespace),
        )


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


__all__ = [
    "BaseVectorDB",
    "InMemoryVectorDB",
    "QdrantAdapter",
    "PineconeAdapter",
]
