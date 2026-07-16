"""
tests/unit/test_vectordb.py — In-memory vector DB tests
"""

import pytest
from tank.types import Document
from tank.vectordb import InMemoryVectorDB


def make_doc(text: str, vector: list, **meta) -> Document:
    return Document(text=text, embedding=vector, metadata=meta)


class TestInMemoryVectorDB:
    @pytest.mark.asyncio
    async def test_add_and_search(self):
        db = InMemoryVectorDB()
        docs = [
            make_doc("apple fruit", [1.0, 0.0, 0.0]),
            make_doc("banana fruit", [0.9, 0.1, 0.0]),
            make_doc("car vehicle", [0.0, 0.0, 1.0]),
        ]
        ids = await db.aadd(docs)
        assert len(ids) == 3

        # Query close to apple/banana
        results = await db.asearch([1.0, 0.0, 0.0], top_k=2)
        assert len(results) == 2
        texts = {r.text for r in results}
        assert "apple fruit" in texts

    @pytest.mark.asyncio
    async def test_scores_descending(self):
        db = InMemoryVectorDB()
        await db.aadd([
            make_doc("exact match", [1.0, 0.0]),
            make_doc("partial match", [0.7, 0.7]),
            make_doc("no match", [0.0, 1.0]),
        ])
        results = await db.asearch([1.0, 0.0], top_k=3)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.asyncio
    async def test_metadata_filter(self):
        db = InMemoryVectorDB()
        await db.aadd([
            make_doc("doc A", [1.0, 0.0], category="fruit"),
            make_doc("doc B", [0.9, 0.1], category="fruit"),
            make_doc("doc C", [0.8, 0.2], category="vehicle"),
        ])
        results = await db.asearch([1.0, 0.0], top_k=5, filter={"category": "vehicle"})
        assert len(results) == 1
        assert results[0].text == "doc C"

    @pytest.mark.asyncio
    async def test_delete(self):
        db = InMemoryVectorDB()
        ids = await db.aadd([make_doc("to delete", [1.0, 0.0])])
        assert len(db) == 1
        await db.adelete(ids)
        assert len(db) == 0

    @pytest.mark.asyncio
    async def test_clear(self):
        db = InMemoryVectorDB()
        await db.aadd([make_doc("a", [1.0, 0.0]), make_doc("b", [0.0, 1.0])])
        assert len(db) == 2
        await db.aclear()
        assert len(db) == 0

    @pytest.mark.asyncio
    async def test_empty_search_returns_empty(self):
        db = InMemoryVectorDB()
        results = await db.asearch([1.0, 0.0], top_k=5)
        assert results == []

    @pytest.mark.asyncio
    async def test_top_k_limit(self):
        db = InMemoryVectorDB()
        await db.aadd([make_doc(f"doc {i}", [float(i), 0.0]) for i in range(10)])
        results = await db.asearch([5.0, 0.0], top_k=3)
        assert len(results) == 3
