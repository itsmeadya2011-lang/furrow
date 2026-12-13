"""Tests for ``python -m furrow`` and the shipped ``.env.example``.

Both are onboarding surfaces: the module entry point must behave like the
``furrow`` console script, and the example env file must document every
``FURROW_*`` setting ``Settings`` can read, with safe placeholder secrets.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from enum import Enum
from pathlib import Path

import pytest

from furrow.config import Settings

ROOT = Path(__file__).resolve().parents[1]
ENV_EXAMPLE = ROOT / ".env.example"

_PLACEHOLDER_SECRETS = {"", "your-api-key-here"}
# A real Anthropic/OpenAI-style key, or an AWS access key id. The placeholder
# values in .env.example must never match these.
_SECRET_PATTERNS = (
    r"sk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}",
    r"AKIA[0-9A-Z]{16}",
)


def _env_prefix() -> str:
    return str(Settings.model_config["env_prefix"])


def _env_name(field_name: str) -> str:
    return f"{_env_prefix()}{field_name.upper()}"


def _expected_env_names() -> set[str]:
    """Every environment variable ``Settings`` can read, derived from the model."""
    return {_env_name(name) for name in Settings.model_fields}


def _parse_env_example() -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        assert separator, f"not a KEY=VALUE line in .env.example: {raw_line!r}"
        values[key.strip()] = value.strip()
    return values


def test_python_m_furrow_help_exits_zero_and_prints_usage() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "furrow", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Usage:" in result.stdout
    for command in ("start", "status", "web"):
        assert command in result.stdout


def test_python_m_furrow_unknown_command_exits_with_usage_error() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "furrow", "no-such-command"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    # Click reports usage errors with exit code 2; `python -m furrow` must
    # propagate that instead of masking it as success.
    assert result.returncode == 2
    assert "Usage:" in result.stdout + result.stderr


def test_env_example_exists_and_covers_all_settings_env_vars() -> None:
    assert ENV_EXAMPLE.is_file()
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    assert "Copy to .env, never commit .env" in text

    values = _parse_env_example()
    missing = _expected_env_names() - set(values)
    assert not missing, f".env.example is missing variables for: {sorted(missing)}"

    # The headline variables a new user reaches for first.
    for env_name in (
        "FURROW_PROVIDER",
        "FURROW_MODEL",
        "FURROW_ANTHROPIC_API_KEY",
        "FURROW_OPENAI_API_KEY",
        "FURROW_REQUEST_TIMEOUT",
        "FURROW_COMMAND_TIMEOUT",
        "FURROW_TEST_TIMEOUT",
    ):
        assert env_name in values


def test_env_example_uses_settings_defaults_and_safe_secret_placeholders() -> None:
    values = _parse_env_example()

    for field_name, field in Settings.model_fields.items():
        env_name = _env_name(field_name)
        value = values[env_name]
        if field_name in {"anthropic_api_key", "openai_api_key"}:
            # Secrets get placeholders only, never a real key.
            assert value in _PLACEHOLDER_SECRETS, env_name
        elif field_name == "workspace":
            # Default is Path.cwd() (a factory default): "." is its
            # env-file representation of "the current directory".
            assert value == "."
        elif field_name == "test_command":
            # Default is None; a blank value is normalised back to None.
            assert value == ""
        elif field_name == "model_pricing":
            # Default factory is an empty dict: the built-in pricing table.
            assert json.loads(value) == {}
        else:
            default = field.default
            expected = default.value if isinstance(default, Enum) else str(default)
            assert value == expected, f"{env_name}: {value!r} != default {expected!r}"

    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    for pattern in _SECRET_PATTERNS:
        assert not re.search(pattern, text), f"suspicious secret pattern: {pattern}"


def test_env_example_loads_into_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Copying .env.example to .env verbatim must yield valid Settings."""
    for env_name in _expected_env_names():
        monkeypatch.delenv(env_name, raising=False)

    settings = Settings(_env_file=ENV_EXAMPLE)

    assert settings.anthropic_api_key in _PLACEHOLDER_SECRETS
    assert settings.openai_api_key in _PLACEHOLDER_SECRETS
    # The blank test command and empty pricing overrides parse to defaults.
    assert settings.test_command is None
    assert settings.model_pricing == {}
