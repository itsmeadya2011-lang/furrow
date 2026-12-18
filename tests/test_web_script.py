"""Regression test for the inline script in the served page.

Ensures the script is valid JavaScript (no TypeScript annotations) and
catches the specific bug where ``: Record<string, unknown>`` and
``: HTMLInputElement`` were left in the source.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from furrow.config import settings
from furrow.web import server


@pytest.fixture(autouse=True)
def isolated_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Path]:
    """Point the server at a temporary workspace and reset the run registry."""
    run_settings = settings.model_copy(update={"workspace": tmp_path})
    monkeypatch.setattr(server, "settings", run_settings)
    server._reset_registry()
    yield tmp_path
    server._reset_registry()


@pytest.fixture
def client() -> Iterator[TestClient]:
    """A test client bound to the Furrow web app."""
    with TestClient(server.app) as test_client:
        yield test_client


def _inline_script(client: TestClient) -> str:
    """Extract the inline script from the served page."""
    html = client.get("/").text
    return html.split("<script>", 1)[1].rsplit("</script>", 1)[0]


def test_index_script_has_no_typescript_annotations(client: TestClient) -> None:
    """The inline script must not contain TypeScript-only type annotations."""
    script = _inline_script(client)

    # Strip single-line and multi-line comments to avoid false positives
    # from comments like "// Record<string, unknown>"
    no_comments = re.sub(r"/\*.*?\*/", "", script, flags=re.DOTALL)
    no_comments = re.sub(r"//.*$", "", no_comments, flags=re.MULTILINE)

    # Patterns that indicate actual TypeScript syntax (not in comments):
    # - Type annotations: `: <type>` where type is a TS type expression
    # - Interface declarations: `interface Name`
    # - Type aliases: `type Name =`
    # - Type assertions: `as Type` (but not `as` used in destructuring/renaming)
    ts_patterns = [
        # Type annotations with common TS types (including generics)
        r":\s*(string|number|boolean|unknown|never|void|any|object|symbol|bigint)\b",
        r":\s*(Record|Array|Promise|Map|Set|Partial|Required|Readonly|Pick|Omit|Exclude|Extract|NonNullable|ReturnType|InstanceType|Parameters|ConstructorParameters)\s*<",
        r":\s*HTML\w+Element\b",
        r":\s*[A-Z][A-Za-z0-9_]*\s*(?:\[\]|\|)",  # union/array types like `Foo[]` or `Foo | Bar`
        # Interface declarations
        r"\binterface\s+[A-Za-z_$][A-Za-z0-9_$]*\b",
        # Type aliases
        r"\btype\s+[A-Za-z_$][A-Za-z0-9_$]*\s*=",
        # Type assertions (but not `as` in `catch (e as err)` or import renaming)
        r"\bas\s+(?:string|number|boolean|unknown|never|void|any|object|symbol|bigint|Record|Array|Promise|Map|Set|HTML\w+Element|[A-Z][A-Za-z0-9_]*)\b",
    ]

    for pattern in ts_patterns:
        matches = list(re.finditer(pattern, no_comments))
        assert not matches, (
            f"TypeScript annotation found in script: pattern {pattern!r} matched at "
            f"positions {[m.start() for m in matches]}"
        )


@pytest.mark.skipif(
    shutil.which("node") is None,
    reason="node not available; skipping JavaScript syntax check",
)
def test_index_script_is_valid_javascript(client: TestClient, tmp_path: Path) -> None:
    """The inline script must parse as valid JavaScript (node --check)."""
    script = _inline_script(client)

    # Write the script to a temporary file and run `node --check` on it.
    # We wrap it in a function to avoid top-level await issues and to
    # simulate browser global scope (document, window, etc. are stubbed).
    test_script = (
        "// Test stubs for browser globals\n"
        "const document = {\n"
        "  getElementById: () => ({\n"
        "    value: '',\n"
        "    textContent: '',\n"
        "    style: {},\n"
        "    className: '',\n"
        "    id: '',\n"
        "    appendChild: () => {},\n"
        "    removeChild: () => {},\n"
        "    firstChild: null,\n"
        "    scrollTop: 0,\n"
        "    scrollHeight: 0,\n"
        "  }),\n"
        "  createElement: () => ({\n"
        "    className: '',\n"
        "    id: '',\n"
        "    textContent: '',\n"
        "    style: {},\n"
        "    appendChild: () => {},\n"
        "  }),\n"
        "  createTextNode: () => ({}),\n"
        "};\n"
        "const location = { protocol: 'http:', host: 'localhost' };\n"
        "const WebSocket = function () {\n"
        "  this.onopen = null;\n"
        "  this.onmessage = null;\n"
        "  this.onclose = null;\n"
        "  this.onerror = null;\n"
        "  this.send = () => {};\n"
        "  this.close = () => {};\n"
        "};\n"
        "const fetch = async () => ({ json: async () => ({}), ok: true });\n"
        "const console = { log: () => {}, error: () => {} };\n"
        "const setTimeout = (fn) => fn();\n"
        "const clearTimeout = () => {};\n"
        "const Math = globalThis.Math;\n"
        "const Number = globalThis.Number;\n"
        "const Object = globalThis.Object;\n"
        "const JSON = globalThis.JSON;\n"
        "const String = globalThis.String;\n"
        "const Array = globalThis.Array;\n"
        "const RegExp = globalThis.RegExp;\n"
        "const Promise = globalThis.Promise;\n"
        "\n"
        + script
    )

    script_file = tmp_path / "test_script.js"
    script_file.write_text(test_script, encoding="utf-8")

    result = subprocess.run(
        ["node", "--check", str(script_file)],
        capture_output=True,
        timeout=10,
    )

    assert result.returncode == 0, (
        f"node --check failed: {result.stderr.decode().strip()}"
    )


if __name__ == "__main__":
    # Allow running the test directly for quick validation.
    with TestClient(server.app) as client:
        test_index_script_has_no_typescript_annotations(client)
        print("Static annotation check passed")

        if shutil.which("node") is not None:
            test_index_script_is_valid_javascript(client)
            print("node --check passed")
        else:
            print("node not found; skipping syntax check")
