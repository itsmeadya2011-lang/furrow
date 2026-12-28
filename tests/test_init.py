"""Tests for the package entry point, ``furrow/__init__.py``."""

from furrow import LLMClient, Settings, __version__
from furrow.config import Settings as ConfigSettings
from furrow.llm import LLMClient as LLMClientModule


def test_version_is_string():
    """``__version__`` must be a non-empty string."""
    assert isinstance(__version__, str)
    assert __version__


def test_re_exports_settings():
    """``furrow.Settings`` is the same object as ``furrow.config.Settings``."""
    assert Settings is ConfigSettings


def test_re_exports_llm_client():
    """``furrow.LLMClient`` is the same object as ``furrow.llm.LLMClient``."""
    assert LLMClient is LLMClientModule


def test_all_contains_expected_names():
    """``__all__`` exposes exactly the public API surface."""
    import furrow

    assert furrow.__all__ == ["LLMClient", "Settings", "__version__"]
