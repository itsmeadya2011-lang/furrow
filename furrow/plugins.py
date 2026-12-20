"""Opt-in hook registry for the Furrow plugin system.

Dependency-free extension point. Nothing in Furrow calls these hooks by
default; plugins register callbacks for hook names and :func:`emit_hook`
invokes them. A callback that raises is logged and swallowed so existing
runs are never broken by a plugin.
"""

from __future__ import annotations

from collections.abc import Callable

from furrow.logging import get_logger

logger = get_logger(__name__)

_HOOKS: dict[str, list[Callable[..., None]]] = {}


def register_hook(name: str, callback: Callable[..., None]) -> None:
    """Register *callback* for hook *name*.

    Registering the same ``(name, callback)`` pair twice is idempotent: the
    callback is stored only once. Callbacks are invoked in registration
    order by :func:`emit_hook`.
    """
    callbacks = _HOOKS.setdefault(name, [])
    if callback not in callbacks:
        callbacks.append(callback)


def unregister_hook(name: str, callback: Callable[..., None]) -> None:
    """Remove *callback* from hook *name*. No-op if it was not registered."""
    try:
        _HOOKS[name].remove(callback)
    except (KeyError, ValueError):
        return


def emit_hook(name: str, **kwargs: object) -> None:
    """Call every callback registered for *name* with *kwargs*.

    A silent no-op when nothing is registered. Callbacks are called in
    registration order; an exception raised by a callback is logged and
    swallowed so it never propagates to the caller.
    """
    for callback in list(_HOOKS.get(name, ())):
        try:
            callback(**kwargs)
        except Exception:
            logger.exception("hook %r callback raised", name)
