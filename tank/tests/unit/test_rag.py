"""
tests/unit/test_rag.py — RAG components tests (no LLM calls)
"""

import pytest
from tank.rag import TextSplitter


class TestTextSplitter:
    def test_basic_split(self):
        splitter = TextSplitter(chunk_size=50, chunk_overlap=10)
        text = "Hello world. " * 20
        docs = splitter.split(text)
        assert len(docs) > 1

    def test_each_chunk_within_size(self):
        splitter = TextSplitter(chunk_size=100, chunk_overlap=10)
        text = "Short sentence. " * 30
        docs = splitter.split(text)
        for doc in docs:
            # Allow some slack for sentence boundary logic
            assert len(doc.text) <= 200

    def test_metadata_preserved(self):
        splitter = TextSplitter(chunk_size=50)
        docs = splitter.split("Some text here", metadata={"source": "wiki"})
        for doc in docs:
            assert doc.metadata["source"] == "wiki"

    def test_short_text_single_chunk(self):
        splitter = TextSplitter(chunk_size=512)
        text = "A short text."
        docs = splitter.split(text)
        assert len(docs) == 1
        assert docs[0].text == text

    def test_split_many(self):
        splitter = TextSplitter(chunk_size=100)
        texts = ["Text one. " * 5, "Text two. " * 5]
        docs = splitter.split_many(texts, metadatas=[{"id": 1}, {"id": 2}])
        assert len(docs) >= 2

    def test_no_empty_chunks(self):
        splitter = TextSplitter(chunk_size=50)
        text = "   \n\n   " * 5  # lots of whitespace
        docs = splitter.split(text)
        for doc in docs:
            assert doc.text.strip() != ""

    def test_long_single_unit_split(self):
        splitter = TextSplitter(chunk_size=20, chunk_overlap=5)
        # A single long word-less blob
        text = "x" * 100
        docs = splitter.split(text)
        assert len(docs) > 1
