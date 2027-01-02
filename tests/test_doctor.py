"""Tests for the read-only `furrow doctor` diagnostic command.

Everything here runs offline: doctor never calls a model or executes a test
suite, it only inspects the workspace, the persisted state file, API-key
availability (without reading the key values) and the detected test command.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from furrow.cli.main import main
from furrow.config import Provider, Settings
from furrow.core.state import RunState, StateStore

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _settings(monkeypatch: pytest.MonkeyPatch, workspace: Path, **overrides) -> Settings:
    """Install a deterministic global settings object for the CLI.

    The process cwd is the workspace so a stray ``.env`` in the repository
    cannot leak a provider key into the test.
    """
    monkeypatch.chdir(workspace)
    overrides.setdefault("provider", Provider.OLLAMA)
    settings = Settings(workspace=workspace, **overrides)
    monkeypatch.setattr("furrow.cli.main.settings", settings)
    return settings


def _make_workspace(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_demo.py").write_text(
        "def test_ok():\n    assert True\n", encoding="utf-8"
    )
    return tmp_path


def test_doctor_json_reports_ok(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _make_workspace(tmp_path)
    _settings(monkeypatch, tmp_path)

    result = runner.invoke(main, ["doctor", "--json", "--workspace", str(tmp_path)])

    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["ok"] is True
    assert report["workspace"]["exists"] is True
    assert report["workspace"]["writable"] is True
    assert report["state"]["exists"] is False
    assert report["api_keys"]["ollama"] == "not required"
    assert "pytest" in (report["test_command"] or "")
    assert report["problems"] == []


def test_doctor_text_reports_ok(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _make_workspace(tmp_path)
    _settings(monkeypatch, tmp_path)

    result = runner.invoke(main, ["doctor", "--workspace", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert "Furrow doctor: OK" in result.output
    assert "pytest" in result.output
    assert "API keys:" in result.output


def test_doctor_json_missing_workspace_is_a_problem(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "missing"
    _settings(monkeypatch, tmp_path)

    result = runner.invoke(main, ["doctor", "--json", "--workspace", str(missing)])

    assert result.exit_code == 1
    report = json.loads(result.output)
    assert report["ok"] is False
    assert any("does not exist" in problem for problem in report["problems"])


def test_doctor_missing_api_key_is_a_problem(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _make_workspace(tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _settings(monkeypatch, tmp_path, provider=Provider.ANTHROPIC)

    result = runner.invoke(main, ["doctor", "--json", "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    report = json.loads(result.output)
    assert report["ok"] is False
    assert report["api_keys"]["anthropic"] == "missing"
    assert any("API key" in problem for problem in report["problems"])


def test_doctor_does_not_leak_api_keys(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _make_workspace(tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _settings(
        monkeypatch,
        tmp_path,
        provider=Provider.ANTHROPIC,
        anthropic_api_key="sk-secret-value",
    )

    result = runner.invoke(main, ["doctor", "--json", "--workspace", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert "sk-secret-value" not in result.output
    assert '"anthropic": "set"' in result.output


def test_doctor_json_corrupt_state_is_a_problem(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _make_workspace(tmp_path)
    state_dir = tmp_path / ".furrow"
    state_dir.mkdir()
    (state_dir / "state.json").write_text("{ not json", encoding="utf-8")
    _settings(monkeypatch, tmp_path)

    result = runner.invoke(main, ["doctor", "--json", "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    report = json.loads(result.output)
    assert report["ok"] is False
    assert report["state"]["corrupt"] is True


def test_doctor_text_reports_corrupt_state(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _make_workspace(tmp_path)
    state_dir = tmp_path / ".furrow"
    state_dir.mkdir()
    (state_dir / "state.json").write_text("{ not json", encoding="utf-8")
    _settings(monkeypatch, tmp_path)

    result = runner.invoke(main, ["doctor", "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    assert "corrupt" in result.output
    assert "Problems (1)" in result.output


def test_doctor_reports_persisted_run_summary(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _make_workspace(tmp_path)
    StateStore(tmp_path / ".furrow" / "state.json").save(
        RunState(goal="ship it", original_goal="ship it", cycles=3, last_passed=True)
    )
    _settings(monkeypatch, tmp_path)

    result = runner.invoke(main, ["doctor", "--json", "--workspace", str(tmp_path)])

    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["state"]["cycles"] == 3
    assert report["state"]["last_passed"] is True
    assert report["state"]["last_skipped"] is False


def test_doctor_json_stdout_stays_pure_with_corrupt_state(tmp_path: Path) -> None:
    """A corrupt state file logs a warning, but --json stdout must stay pure JSON.

    This runs the real CLI in a subprocess (not CliRunner) because the logging
    handler writes to the process stdout; in-process pytest logging capture
    used to mask the pollution.
    """
    _make_workspace(tmp_path)
    state_dir = tmp_path / ".furrow"
    state_dir.mkdir()
    (state_dir / "state.json").write_text("{ not json", encoding="utf-8")
    env = {
        **os.environ,
        "FURROW_PROVIDER": "ollama",
        "PYTHONPATH": str(REPO_ROOT),
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "furrow.cli.main",
            "doctor",
            "--json",
            "--workspace",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=120,
    )

    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["ok"] is False
    assert report["state"]["corrupt"] is True


def test_doctor_json_regular_file_workspace_is_not_a_directory(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    afile = tmp_path / "afile"
    afile.write_text("hello", encoding="utf-8")
    _settings(monkeypatch, tmp_path)

    result = runner.invoke(main, ["doctor", "--json", "--workspace", str(afile)])

    assert result.exit_code == 1
    report = json.loads(result.output)
    assert report["ok"] is False
    assert any("not a directory" in problem for problem in report["problems"])