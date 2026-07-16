"""
tank.prompts — Prompt registry with version management.

Prompts are versioned, tagged, and rendered with variable interpolation.
The registry stores prompts in memory but can be persisted to disk (JSON/YAML).

Usage:
    from tank.prompts import PromptRegistry, Prompt

    registry = PromptRegistry()

    # Register a prompt
    registry.register(Prompt(
        name="summarize",
        version="1.0",
        template="Summarize the following text in {style} style:\n\n{text}",
        description="Text summarization prompt",
        tags=["summarization", "text"],
    ))

    # Render it
    prompt = registry.render("summarize", style="bullet-point", text="...")

    # Save newer version
    registry.register(Prompt(
        name="summarize",
        version="1.1",
        template="Please provide a {style} summary of:\n\n{text}\n\nFocus on key points.",
    ))

    # Get specific version
    old = registry.get("summarize", version="1.0")
    latest = registry.get("summarize")  # always gets latest

    # Diff two versions
    diff = registry.diff("summarize", "1.0", "1.1")
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Prompt model
# ---------------------------------------------------------------------------


class Prompt(BaseModel):
    """A versioned prompt template."""

    name: str
    version: str = "1.0"
    template: str
    description: str = ""
    tags: List[str] = Field(default_factory=list)
    author: Optional[str] = None
    created_at: float = Field(default_factory=time.time)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # Auto-computed
    hash: str = ""

    def model_post_init(self, __context: Any) -> None:
        if not self.hash:
            self.hash = hashlib.sha256(self.template.encode()).hexdigest()[:16]

    @property
    def variables(self) -> List[str]:
        """Return list of variable names in the template: {variable_name}."""
        return list(dict.fromkeys(re.findall(r"\{(\w+)\}", self.template)))

    def render(self, **kwargs: Any) -> str:
        """
        Render the template by substituting variables.
        Raises ValueError if required variables are missing.
        """
        missing = [v for v in self.variables if v not in kwargs]
        if missing:
            raise ValueError(
                f"Prompt '{self.name}' v{self.version} is missing variables: {missing}"
            )
        return self.template.format(**kwargs)

    def __repr__(self) -> str:
        return f"<Prompt name={self.name!r} version={self.version!r} vars={self.variables}>"


# ---------------------------------------------------------------------------
# Version comparison helpers
# ---------------------------------------------------------------------------


def _version_tuple(v: str) -> Tuple[int, ...]:
    """Convert '1.2.3' → (1, 2, 3) for comparison."""
    try:
        return tuple(int(x) for x in v.split("."))
    except (ValueError, AttributeError):
        return (0,)


def _latest_version(versions: List[str]) -> str:
    return max(versions, key=_version_tuple)


# ---------------------------------------------------------------------------
# Prompt Registry
# ---------------------------------------------------------------------------


class PromptRegistry:
    """
    Central store for versioned prompts.

    - Prompts are keyed by (name, version).
    - .get(name) always returns the latest version.
    - Supports disk persistence in JSON format.
    - Provides diff between any two versions.
    """

    def __init__(self, persist_path: Optional[str] = None) -> None:
        # {name: {version: Prompt}}
        self._store: Dict[str, Dict[str, Prompt]] = {}
        self._persist_path = Path(persist_path) if persist_path else None

        if self._persist_path and self._persist_path.exists():
            self._load()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, prompt: Prompt, *, overwrite: bool = False) -> Prompt:
        """
        Register a prompt. Raises ValueError if version already exists and overwrite=False.
        """
        if prompt.name not in self._store:
            self._store[prompt.name] = {}

        existing = self._store[prompt.name]
        if prompt.version in existing and not overwrite:
            raise ValueError(
                f"Prompt '{prompt.name}' version '{prompt.version}' already exists. "
                "Use overwrite=True to replace."
            )

        self._store[prompt.name][prompt.version] = prompt

        if self._persist_path:
            self._save()

        return prompt

    def register_many(self, prompts: List[Prompt], **kwargs: Any) -> None:
        for p in prompts:
            self.register(p, **kwargs)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, name: str, version: Optional[str] = None) -> Prompt:
        """
        Get a prompt by name and optional version.
        If version is None, returns the latest version.
        """
        if name not in self._store:
            raise KeyError(f"Prompt '{name}' not found in registry.")

        versions = self._store[name]
        if not versions:
            raise KeyError(f"Prompt '{name}' has no versions.")

        if version is None:
            version = _latest_version(list(versions.keys()))

        if version not in versions:
            available = list(versions.keys())
            raise KeyError(
                f"Prompt '{name}' version '{version}' not found. Available: {available}"
            )

        return versions[version]

    def render(self, prompt_name: str, version: Optional[str] = None, **kwargs: Any) -> str:
        """Get prompt and render it with the given variables."""
        return self.get(prompt_name, version=version).render(**kwargs)

    def list(self) -> List[str]:
        """Return names of all registered prompts."""
        return list(self._store.keys())

    def versions(self, name: str) -> List[str]:
        """Return all available versions of a prompt, sorted."""
        if name not in self._store:
            raise KeyError(f"Prompt '{name}' not found.")
        return sorted(self._store[name].keys(), key=_version_tuple)

    def latest_version(self, name: str) -> str:
        return _latest_version(self.versions(name))

    # ------------------------------------------------------------------
    # Diff
    # ------------------------------------------------------------------

    def diff(self, name: str, version_a: str, version_b: str) -> "PromptDiff":
        """Compare two versions of a prompt."""
        a = self.get(name, version=version_a)
        b = self.get(name, version=version_b)
        return PromptDiff.compare(a, b)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[str] = None) -> None:
        """Save registry to JSON file."""
        target = Path(path) if path else self._persist_path
        if target is None:
            raise ValueError("No persist_path configured.")
        target.parent.mkdir(parents=True, exist_ok=True)
        self._save(target)

    def load(self, path: str) -> None:
        """Load registry from JSON file (merges into current registry)."""
        self._load(Path(path))

    def _save(self, path: Optional[Path] = None) -> None:
        target = path or self._persist_path
        if target is None:
            return
        data: Dict[str, Any] = {}
        for name, versions in self._store.items():
            data[name] = {v: p.model_dump() for v, p in versions.items()}
        target.write_text(json.dumps(data, indent=2))

    def _load(self, path: Optional[Path] = None) -> None:
        target = path or self._persist_path
        if target is None or not target.exists():
            return
        data = json.loads(target.read_text())
        for name, versions in data.items():
            for version, pdata in versions.items():
                prompt = Prompt(**pdata)
                if name not in self._store:
                    self._store[name] = {}
                self._store[name][version] = prompt

    def __len__(self) -> int:
        return sum(len(v) for v in self._store.values())

    def __repr__(self) -> str:
        summary = {k: list(v.keys()) for k, v in self._store.items()}
        return f"<PromptRegistry {summary}>"


# ---------------------------------------------------------------------------
# Diff
# ---------------------------------------------------------------------------


class PromptDiff(BaseModel):
    """Comparison of two prompt versions."""

    name: str
    version_a: str
    version_b: str
    template_changed: bool
    added_variables: List[str]
    removed_variables: List[str]
    description_changed: bool
    tags_added: List[str]
    tags_removed: List[str]
    # Unified diff of the templates
    diff_lines: List[str] = Field(default_factory=list)

    @classmethod
    def compare(cls, a: Prompt, b: Prompt) -> "PromptDiff":
        import difflib

        vars_a = set(a.variables)
        vars_b = set(b.variables)

        diff_lines = list(difflib.unified_diff(
            a.template.splitlines(keepends=True),
            b.template.splitlines(keepends=True),
            fromfile=f"{a.name} v{a.version}",
            tofile=f"{b.name} v{b.version}",
        ))

        return cls(
            name=a.name,
            version_a=a.version,
            version_b=b.version,
            template_changed=a.template != b.template,
            added_variables=sorted(vars_b - vars_a),
            removed_variables=sorted(vars_a - vars_b),
            description_changed=a.description != b.description,
            tags_added=sorted(set(b.tags) - set(a.tags)),
            tags_removed=sorted(set(a.tags) - set(b.tags)),
            diff_lines=diff_lines,
        )

    def show(self) -> str:
        """Human-readable summary of the diff."""
        lines = [
            f"Diff: {self.name}  v{self.version_a} → v{self.version_b}",
            f"  Template changed : {self.template_changed}",
        ]
        if self.added_variables:
            lines.append(f"  Variables added  : {self.added_variables}")
        if self.removed_variables:
            lines.append(f"  Variables removed: {self.removed_variables}")
        if self.tags_added:
            lines.append(f"  Tags added       : {self.tags_added}")
        if self.tags_removed:
            lines.append(f"  Tags removed     : {self.tags_removed}")
        if self.diff_lines:
            lines.append("\nTemplate diff:")
            lines.extend(line.rstrip() for line in self.diff_lines)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.show()


__all__ = ["Prompt", "PromptRegistry", "PromptDiff"]
