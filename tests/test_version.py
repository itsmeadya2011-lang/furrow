"""Tests for Furrow version reporting."""

from __future__ import annotations

from click.testing import CliRunner

import furrow
from furrow.cli.main import main


def test_furrow_version_attribute() -> None:
    assert hasattr(furrow, "__version__")
    assert furrow.__version__ == "0.1.0"


def test_import_furrow_version_accessible() -> None:
    import furrow as f

    assert f.__version__ == "0.1.0"


def test_cli_version_command() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["version"])
    assert result.exit_code == 0
    assert "furrow 0.1.0" in result.output
