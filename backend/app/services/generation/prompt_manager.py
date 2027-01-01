from dataclasses import dataclass
from pathlib import Path
import re
from string import Formatter


PROMPT_DIRECTORY = Path(__file__).resolve().parent / "prompts"
_PROMPT_VERSION_PATTERN = re.compile(r"v[1-9][0-9]*\Z")


class PromptError(Exception):
    """Base error for loading or rendering prompt templates."""


class PromptFileError(PromptError, FileNotFoundError):
    """A versioned prompt asset could not be loaded."""


class PromptTemplateError(PromptError, ValueError):
    """A prompt template is malformed or cannot be rendered."""


class PromptVariableError(PromptTemplateError):
    """A required template variable is missing or unexpected."""


@dataclass(frozen=True)
class RenderedPrompts:
    system_prompt: str
    user_prompt: str
    version: str


class PromptManager:
    def __init__(
        self,
        version: str = "v1",
        prompt_directory: Path | None = None,
    ) -> None:
        if not _PROMPT_VERSION_PATTERN.fullmatch(version):
            raise ValueError(f"Invalid prompt version: {version!r}")

        self.version = version
        self._prompt_directory = prompt_directory or PROMPT_DIRECTORY
        self._system_template = self._load_template("system")
        self._user_template = self._load_template("user")
        self._system_variables = self._template_variables(
            self._system_template,
            "system",
        )
        self._user_variables = self._template_variables(
            self._user_template,
            "user",
        )
        self._required_variables = self._system_variables | self._user_variables

    def render(self, **variables: str) -> RenderedPrompts:
        self._validate_variables(self._required_variables, variables)
        try:
            system_prompt = self._system_template.format_map(variables)
            user_prompt = self._user_template.format_map(variables)
        except (KeyError, ValueError, IndexError) as exc:
            raise PromptTemplateError(
                f"Unable to render prompt version {self.version}"
            ) from exc

        return RenderedPrompts(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            version=self.version,
        )

    def _load_template(self, role: str) -> str:
        path = self._prompt_directory / f"answer_{self.version}_{role}.txt"
        try:
            template = path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise PromptFileError(
                f"Prompt file for version {self.version} ({role}) was not found: "
                f"{path}"
            ) from exc
        except UnicodeError as exc:
            raise PromptTemplateError(
                f"Prompt file for version {self.version} ({role}) is not valid UTF-8"
            ) from exc
        if not template.strip():
            raise PromptTemplateError(
                f"Prompt file for version {self.version} ({role}) is empty"
            )
        return template

    @staticmethod
    def _template_variables(template: str, role: str) -> frozenset[str]:
        variables: set[str] = set()
        try:
            parts = list(Formatter().parse(template))
        except ValueError as exc:
            raise PromptTemplateError(
                f"Malformed {role} prompt template"
            ) from exc
        for _, field_name, format_spec, conversion in parts:
            if field_name is None:
                continue
            if (
                not field_name.isidentifier()
                or format_spec
                or conversion is not None
            ):
                raise PromptTemplateError(
                    f"Unsupported field syntax in {role} prompt template"
                )
            variables.add(field_name)
        return frozenset(variables)

    def _validate_variables(
        self,
        required: frozenset[str],
        provided: dict[str, str],
    ) -> None:
        missing = required - provided.keys()
        unexpected = provided.keys() - required
        if missing or unexpected:
            details = []
            if missing:
                details.append(f"missing: {', '.join(sorted(missing))}")
            if unexpected:
                details.append(f"unexpected: {', '.join(sorted(unexpected))}")
            raise PromptVariableError(
                f"Invalid prompt variables: {'; '.join(details)}"
            )
