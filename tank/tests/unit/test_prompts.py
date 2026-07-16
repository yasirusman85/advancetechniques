"""
tests/unit/test_prompts.py — Prompt registry and versioning tests
"""

import json
import tempfile
from pathlib import Path

import pytest
from tank.prompts import Prompt, PromptRegistry, PromptDiff


class TestPrompt:
    def test_variables_detected(self):
        p = Prompt(name="test", template="Hello {name}, you are {age} years old.")
        assert set(p.variables) == {"name", "age"}

    def test_no_variables(self):
        p = Prompt(name="test", template="Hello world")
        assert p.variables == []

    def test_render_success(self):
        p = Prompt(name="test", template="Hi {name}!")
        assert p.render(name="Alice") == "Hi Alice!"

    def test_render_missing_variable(self):
        p = Prompt(name="test", template="Hi {name}, age {age}!")
        with pytest.raises(ValueError, match="missing variables"):
            p.render(name="Alice")

    def test_hash_auto_set(self):
        p = Prompt(name="test", template="some content")
        assert len(p.hash) == 16

    def test_hash_consistent(self):
        p1 = Prompt(name="a", template="same content")
        p2 = Prompt(name="b", template="same content")
        assert p1.hash == p2.hash


class TestPromptRegistry:
    def setup_method(self):
        self.registry = PromptRegistry()

    def _add_summarize_prompts(self):
        self.registry.register(Prompt(
            name="summarize", version="1.0",
            template="Summarize: {text}",
        ))
        self.registry.register(Prompt(
            name="summarize", version="1.1",
            template="Summarize in {style}: {text}",
        ))
        self.registry.register(Prompt(
            name="summarize", version="2.0",
            template="Expert summary in {style} for {audience}: {text}",
        ))

    def test_register_and_get(self):
        self.registry.register(Prompt(name="p", version="1.0", template="{x}"))
        prompt = self.registry.get("p")
        assert prompt.version == "1.0"

    def test_get_latest(self):
        self._add_summarize_prompts()
        latest = self.registry.get("summarize")
        assert latest.version == "2.0"

    def test_get_specific_version(self):
        self._add_summarize_prompts()
        v11 = self.registry.get("summarize", version="1.1")
        assert v11.version == "1.1"
        assert "style" in v11.variables

    def test_get_missing_name(self):
        with pytest.raises(KeyError):
            self.registry.get("nonexistent")

    def test_get_missing_version(self):
        self.registry.register(Prompt(name="p", version="1.0", template="x"))
        with pytest.raises(KeyError):
            self.registry.get("p", version="9.9")

    def test_duplicate_version_raises(self):
        self.registry.register(Prompt(name="p", version="1.0", template="x"))
        with pytest.raises(ValueError, match="already exists"):
            self.registry.register(Prompt(name="p", version="1.0", template="y"))

    def test_overwrite(self):
        self.registry.register(Prompt(name="p", version="1.0", template="old"))
        self.registry.register(
            Prompt(name="p", version="1.0", template="new"),
            overwrite=True,
        )
        assert self.registry.get("p").template == "new"

    def test_versions_sorted(self):
        self._add_summarize_prompts()
        versions = self.registry.versions("summarize")
        assert versions == ["1.0", "1.1", "2.0"]

    def test_render(self):
        self.registry.register(Prompt(name="greet", version="1.0", template="Hi {name}!"))
        result = self.registry.render("greet", name="Bob")
        assert result == "Hi Bob!"

    def test_list(self):
        self._add_summarize_prompts()
        self.registry.register(Prompt(name="translate", version="1.0", template="{text}"))
        names = self.registry.list()
        assert "summarize" in names
        assert "translate" in names

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "prompts.json")
            r1 = PromptRegistry(persist_path=path)
            r1.register(Prompt(name="p", version="1.0", template="hello {x}"))
            r1.save()

            r2 = PromptRegistry(persist_path=path)
            p = r2.get("p")
            assert p.template == "hello {x}"


class TestPromptDiff:
    def test_no_change(self):
        a = Prompt(name="p", version="1.0", template="same")
        b = Prompt(name="p", version="1.1", template="same")
        diff = PromptDiff.compare(a, b)
        assert diff.template_changed is False

    def test_template_changed(self):
        a = Prompt(name="p", version="1.0", template="old {x}")
        b = Prompt(name="p", version="2.0", template="new {x} {y}")
        diff = PromptDiff.compare(a, b)
        assert diff.template_changed is True
        assert "y" in diff.added_variables
        assert diff.removed_variables == []

    def test_removed_variable(self):
        a = Prompt(name="p", version="1.0", template="old {x} {z}")
        b = Prompt(name="p", version="2.0", template="new {x}")
        diff = PromptDiff.compare(a, b)
        assert "z" in diff.removed_variables

    def test_show_output(self):
        a = Prompt(name="p", version="1.0", template="old")
        b = Prompt(name="p", version="2.0", template="new")
        diff = PromptDiff.compare(a, b)
        output = diff.show()
        assert "1.0" in output
        assert "2.0" in output

    def test_registry_diff(self):
        registry = PromptRegistry()
        registry.register(Prompt(name="p", version="1.0", template="{a}"))
        registry.register(Prompt(name="p", version="2.0", template="{a} {b}"))
        diff = registry.diff("p", "1.0", "2.0")
        assert diff.added_variables == ["b"]
