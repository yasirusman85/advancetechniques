"""
examples/04_prompt_versioning.py — Prompt registry with version management
"""

from tank import Prompt, PromptRegistry


def main():
    registry = PromptRegistry(persist_path="./prompts.json")

    # --- Register prompts ---
    registry.register(Prompt(
        name="summarize",
        version="1.0",
        template="Summarize the following text:\n\n{text}",
        description="Basic summarization",
        tags=["summarization"],
        author="alice",
    ))

    registry.register(Prompt(
        name="summarize",
        version="1.1",
        template=(
            "Summarize the following text in {style} style, "
            "highlighting the {num_points} most important points:\n\n{text}"
        ),
        description="Enhanced summarization with style control",
        tags=["summarization", "enhanced"],
        author="bob",
    ))

    registry.register(Prompt(
        name="summarize",
        version="2.0",
        template=(
            "You are an expert summarizer.\n\n"
            "Summarize the text below using {style} style.\n"
            "Include exactly {num_points} bullet points.\n"
            "Target audience: {audience}.\n\n"
            "Text:\n{text}"
        ),
        description="Professional summarization with audience targeting",
        tags=["summarization", "professional", "v2"],
        author="charlie",
    ))

    # --- Inspect ---
    print("Registered prompts:", registry.list())
    print("Versions of 'summarize':", registry.versions("summarize"))
    print("Latest version:", registry.latest_version("summarize"))

    # --- Get and render ---
    latest = registry.get("summarize")
    print(f"\nLatest prompt ({latest.version}) variables: {latest.variables}")

    rendered = registry.render(
        "summarize",
        style="concise",
        num_points=3,
        audience="technical developers",
        text="Pydantic v2 was rewritten in Rust for 5-50x performance improvements...",
    )
    print(f"\nRendered:\n{rendered}")

    # --- Get a specific older version ---
    v1 = registry.get("summarize", version="1.0")
    print(f"\nv1.0 variables: {v1.variables}")
    rendered_v1 = v1.render(text="Some text to summarize...")
    print(f"v1.0 rendered:\n{rendered_v1}")

    # --- Diff ---
    diff = registry.diff("summarize", "1.0", "2.0")
    print(f"\n{diff.show()}")

    # --- Persistence ---
    registry.save()
    print("\nRegistry saved to prompts.json")

    # Reload
    new_registry = PromptRegistry(persist_path="./prompts.json")
    print(f"Reloaded registry: {new_registry}")


if __name__ == "__main__":
    main()
