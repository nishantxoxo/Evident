from pathlib import Path

import pytest

from app.services.generation.prompt_manager import (
    PromptFileError,
    PromptManager,
    PromptTemplateError,
    PromptVariableError,
)


PROMPT_DIRECTORY = (
    Path(__file__).resolve().parents[1]
    / "app"
    / "services"
    / "generation"
    / "prompts"
)


def test_loads_system_and_user_prompts() -> None:
    manager = PromptManager()
    rendered = manager.render(question="What is stated?", evidence="A supported fact.")

    assert "supplied document evidence" in rendered.system_prompt
    assert "Question:\nWhat is stated?" in rendered.user_prompt
    assert "A supported fact." in rendered.user_prompt


def test_render_requires_all_template_variables() -> None:
    manager = PromptManager()

    with pytest.raises(PromptVariableError, match="missing: evidence"):
        manager.render(question="What is stated?")


def test_render_rejects_unexpected_variables() -> None:
    manager = PromptManager()

    with pytest.raises(PromptVariableError, match="unexpected: extra"):
        manager.render(question="Question", evidence="Evidence", extra="value")


def test_missing_prompt_file_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(PromptFileError, match="answer_v1_system.txt"):
        PromptManager(prompt_directory=tmp_path)


def test_malformed_template_fails_during_loading(tmp_path: Path) -> None:
    (tmp_path / "answer_v1_system.txt").write_text(
        "System instructions",
        encoding="utf-8",
    )
    (tmp_path / "answer_v1_user.txt").write_text(
        "Question: {question\nEvidence: {evidence}",
        encoding="utf-8",
    )

    with pytest.raises(PromptTemplateError, match="Malformed user"):
        PromptManager(prompt_directory=tmp_path)


def test_unsupported_field_syntax_fails_during_loading(tmp_path: Path) -> None:
    (tmp_path / "answer_v1_system.txt").write_text(
        "System instructions",
        encoding="utf-8",
    )
    (tmp_path / "answer_v1_user.txt").write_text(
        "{question!r}",
        encoding="utf-8",
    )

    with pytest.raises(PromptTemplateError, match="Unsupported field syntax"):
        PromptManager(prompt_directory=tmp_path)


def test_prompt_version_is_exposed_and_returned() -> None:
    manager = PromptManager(version="v1")

    assert manager.version == "v1"
    assert manager.render(question="Question", evidence="Evidence").version == "v1"


def test_prompt_assets_load_independently_of_current_working_directory(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    manager = PromptManager()

    assert PROMPT_DIRECTORY.is_dir()
    assert "supplied document evidence" in manager.render(
        question="Question",
        evidence="Evidence",
    ).system_prompt


def test_invalid_prompt_version_is_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid prompt version"):
        PromptManager(version="../v1")
