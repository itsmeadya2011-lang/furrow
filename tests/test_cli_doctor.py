"""Tests for the ``furrow doctor`` diagnostic command."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner

from furrow.cli.main import main


def test_doctor_healthy_workspace(tmp_path: Path) -> None:
    """A valid workspace with no state is healthy and exits 0."""
    result = CliRunner().invoke(main, ["doctor", "--workspace", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "Furrow is healthy." in result.output
    assert str(tmp_path) in result.output
    assert "Test runner:" in result.output


def test_doctor_missing_workspace(tmp_path: Path) -> None:
    """A nonexistent workspace is an error and exits 1 without a traceback."""
    missing = tmp_path / "does-not-exist"
    result = CliRunner().invoke(main, ["doctor", "--workspace", str(missing)])
    assert result.exit_code == 1
    assert "MISSING" in result.output
    assert "Traceback" not in result.output


def test_doctor_invalid_setting(monkeypatch, tmp_path: Path) -> None:
    """An out-of-range FURROW setting is reported as an error, not a crash."""
    monkeypatch.setenv("FURROW_MAX_CYCLES", "-1")
    result = CliRunner().invoke(main, ["doctor", "--workspace", str(tmp_path)])
    assert result.exit_code == 1
    assert "Invalid settings" in result.output
    assert "Traceback" not in result.output


def test_doctor_does_not_leak_api_keys(monkeypatch, tmp_path: Path) -> None:
    """API keys are reported as present/absent but their values never printed."""
    sentinel = "sentinel-doctor-key-123"
    monkeypatch.setenv("FURROW_ANTHROPIC_API_KEY", sentinel)
    monkeypatch.setenv("FURROW_OPENAI_API_KEY", sentinel)
    result = CliRunner().invoke(main, ["doctor", "--workspace", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert sentinel not in result.output
    assert "FURROW_ANTHROPIC_API_KEY: set" in result.output
    assert "FURROW_OPENAI_API_KEY: set" in result.output


def test_doctor_corrupt_state_warns(tmp_path: Path) -> None:
    """A corrupt state file is a warning, not a crash, and exits 0."""
    state_dir = tmp_path / ".furrow"
    state_dir.mkdir()
    (state_dir / "state.json").write_text("{not json", encoding="utf-8")
    result = CliRunner().invoke(main, ["doctor", "--workspace", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "could not be read" in result.output
    assert "Traceback" not in result.output