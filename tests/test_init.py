"""Tests for the public API exported from the ``furrow`` package."""

from furrow import (
    Event,
    EventBus,
    EventType,
    HistoryEntry,
    LLMClient,
    Orchestrator,
    Plan,
    PlannerAgent,
    RunResult,
    RunState,
    Settings,
    StateStore,
    TaskModel,
    TestResult,
    TesterAgent,
    Usage,
    WorkerAgent,
    WorkerResult,
)


def test_all_exported_names_are_importable():
    """Every name in ``furrow.__all__`` can be imported from the package."""
    from furrow import __all__

    for name in __all__:
        assert name in dir(), f"{name!r} is in __all__ but not importable from furrow"


def test_core_classes_are_exported():
    """Core orchestration classes are available from the package root."""
    assert Orchestrator is not None
    assert PlannerAgent is not None
    assert WorkerAgent is not None
    assert TesterAgent is not None


def test_state_classes_are_exported():
    """State persistence classes are available from the package root."""
    assert StateStore is not None
    assert RunState is not None
    assert HistoryEntry is not None


def test_event_classes_are_exported():
    """Event bus classes are available from the package root."""
    assert EventBus is not None
    assert Event is not None
    assert EventType is not None


def test_config_models_are_exported():
    """Configuration data models are available from the package root."""
    assert Settings is not None
    assert Plan is not None
    assert TaskModel is not None
    assert RunResult is not None
    assert TestResult is not None
    assert WorkerResult is not None
    assert Usage is not None


def test_llm_client_is_exported():
    """The LLM client is available from the package root."""
    assert LLMClient is not None
