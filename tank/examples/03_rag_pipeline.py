"""
examples/03_rag_pipeline.py — RAG: ingest documents, then query them
"""

import asyncio
from tank import RAGPipeline, InMemoryVectorDB, stream_to_text
from tank.providers.openai import OpenAIProvider

DOCUMENTS = [
    """
    Python was created by Guido van Rossum and first released in 1991.
    It emphasizes code readability and uses significant indentation.
    Python supports multiple programming paradigms including procedural,
    object-oriented, and functional programming.
    """,
    """
    FastAPI is a modern, fast web framework for building APIs with Python 3.10+
    based on standard Python type hints. It has automatic API documentation,
    supports async/await natively, and is one of the fastest Python frameworks.
    """,
    """
    Pydantic is a data validation library using Python type annotations.
    Version 2 was rewritten in Rust for performance. It's used extensively
    for data validation, settings management, and defining data schemas.
    It is the backbone of FastAPI's request/response handling.
    """,
    """
    LangChain is a framework for building LLM-powered applications.
    It has been criticized for having overly complex abstractions,
    steep learning curves, and too many layers of indirection.
    Many developers have moved to simpler alternatives.
    """,
]


async def main():
    provider = OpenAIProvider()

    pipeline = RAGPipeline(
        provider=provider,
        vector_db=InMemoryVectorDB(),
        chunk_size=256,
        chunk_overlap=32,
        top_k=3,
        temperature=0.2,
    )

    # --- Ingest ---
    print("Ingesting documents...")
    ids = await pipeline.aingest(
        DOCUMENTS,
        metadatas=[
            {"source": "python_wiki"},
            {"source": "fastapi_docs"},
            {"source": "pydantic_docs"},
            {"source": "langchain_review"},
        ],
    )
    print(f"Ingested {len(ids)} chunks\n")

    # --- Query ---
    question = "What are the criticisms of LangChain and what are people using instead?"
    print(f"Question: {question}")

    # Show retrieved docs
    docs = await pipeline.aretrieve(question)
    print(f"\nRetrieved {len(docs)} relevant chunks:")
    for i, doc in enumerate(docs):
        print(f"  [{i+1}] (score={doc.score:.3f}) {doc.text[:80]}...")

    # Get answer
    response = await pipeline.aquery(question)
    print(f"\nAnswer: {response.message.content}")

    # --- Streaming query ---
    print("\n--- Streaming Answer ---")
    stream = await pipeline.astream_query("What is Pydantic v2 written in?")
    await stream_to_text(stream, print_live=True)


if __name__ == "__main__":
    asyncio.run(main())
