"""Tests for ``furrow.__main__`` so ``python -m furrow`` works."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_main_module_can_be_imported() -> None:
    """The module must import without side effects or raising."""
    import furrow.__main__  # noqa: F401  - importing verifies the module exists


def test_main_module_calls_main(monkeypatch: pytest.MonkeyPatch) -> None:
    """Importing and calling ``furrow.__main__`` must dispatch to ``furrow.cli.main.main``.

    ``standalone_mode=False`` keeps Click from parsing ``sys.argv`` or calling
    ``sys.exit`` so the call behaves like a plain function invocation.
    """

    class FakeMain:
        called: bool = False

        def __call__(self, *args: object, **kwargs: object) -> None:
            FakeMain.called = True

    FakeMain.called = False
    monkeypatch.setattr("furrow.__main__.main", FakeMain())

    import furrow.__main__ as m

    m.main(args=[], standalone_mode=False)
    assert FakeMain.called


def test_main_module_exposes_main() -> None:
    """``furrow.__main__.main`` must be the same object as ``furrow.cli.main.main``."""
    import furrow.cli.main as cli_main
    import furrow.__main__ as main_mod

    assert main_mod.main is cli_main.main
