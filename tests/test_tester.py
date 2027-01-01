from __future__ import annotations

import asyncio
import logging
import os
import sys
import time

import pytest

import furrow.agents.tester as tester_module
from furrow.agents.tester import TesterAgent, _looks_like_failure, resolve_test_timeout
from furrow.config import Settings, TestResult


class FakeLLMClient:
    def __init__(self, response="", raises=None):
        self.response = response
        self.raises = raises
        self.prompts = []
        self.models = []

    async def complete(self, prompt, system="", model=None):
        self.prompts.append(prompt)
        self.models.append(model)
        if self.raises:
            raise self.raises
        return self.response


def fake_proc(returncode=0, stdout=b"", stderr=b""):
    """Build a stand-in for an asyncio subprocess with a fixed exit status."""

    class FakeProc:
        pid = 4242

        async def communicate(self):
            return stdout, stderr

        async def wait(self):
            return returncode

        def kill(self):
            return None

    FakeProc.returncode = returncode
    return FakeProc()


def run(coro):
    """Run a coroutine to completion on a fresh event loop."""
    return asyncio.run(coro)


def test_detect_pyproject(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd is not None and "pytest" in cmd


def test_detect_packagejson(tmp_path):
    (tmp_path / "package.json").write_text("{}")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd is not None and "npm" in cmd


def test_detect_command_unreadable_package_json_falls_back(tmp_path):
    """An unreadable / non-UTF-8 package.json must not crash detection.

    Invalid UTF-8 bytes should be logged and the npm/pnpm/yarn fallback
    (based on lockfiles) should still be returned.
    """
    (tmp_path / "package.json").write_bytes(b"\xff\xfe\x00")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd is not None
    assert cmd == ["npm", "test", "--silent"]


def test_detect_command_valid_package_json_with_test_script(tmp_path):
    """A valid package.json with a test script returns the npm fallback."""
    (tmp_path / "package.json").write_text('{"scripts": {"test": "vitest"}}')
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd is not None
    assert cmd == ["npm", "test", "--silent"]


def test_detect_cargo(tmp_path):
    (tmp_path / "Cargo.toml").write_text("[package]\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd == ["cargo", "test", "-q"]


def test_detect_go_mod(tmp_path):
    """A workspace with go.mod and no Node/Cargo/tests markers runs `go test`."""
    (tmp_path / "go.mod").write_text("module example.com/m\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd == ["go", "test", "./..."]


def test_detect_cargo_wins_over_makefile_test_target(tmp_path):
    """Native Cargo runner wins over a generic Makefile `test:` target."""
    (tmp_path / "Cargo.toml").write_text("[package]\n")
    (tmp_path / "Makefile").write_text("test:\n\tcargo test\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd == ["cargo", "test", "-q"]


def test_detect_go_wins_over_makefile_test_target(tmp_path):
    """Native go runner wins over a generic Makefile `test:` target."""
    (tmp_path / "go.mod").write_text("module example.com/m\n")
    (tmp_path / "Makefile").write_text("test:\n\tgo test ./...\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd == ["go", "test", "./..."]


def test_detect_tests_dir_with_pyproject_uses_pytest(tmp_path):
    """tests/ plus pyproject.toml returns pytest (Python markers win)."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_sample.py").write_text("def test_ok(): pass\n")
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd == [sys.executable, "-m", "pytest", "-q"]


def test_detect_packagejson_with_test_script_and_pnpm_lock(tmp_path):
    """package.json test script with pnpm-lock.yaml returns pnpm, not npm."""
    (tmp_path / "package.json").write_text('{"scripts": {"test": "vitest"}}')
    (tmp_path / "pnpm-lock.yaml").write_text("lockfileVersion: 5\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd == ["pnpm", "test", "--silent"]


def test_detect_packagejson_with_test_script_and_yarn_lock(tmp_path):
    """package.json test script with yarn.lock returns yarn."""
    (tmp_path / "package.json").write_text('{"scripts": {"test": "vitest"}}')
    (tmp_path / "yarn.lock").write_text("# yarn lockfile\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd == ["yarn", "test", "--silent"]


def test_detect_empty(tmp_path):
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd is None


def test_detect_command_override_via_settings(tmp_path):
    """Explicit test_command in settings overrides all detection."""
    settings = Settings(_env_file=None, workspace=tmp_path, test_command="pytest -x -v")
    agent = TesterAgent(settings=settings, workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd == ["pytest", "-x", "-v"]


def test_detect_command_override_empty_string_falls_through(tmp_path):
    """Empty test_command falls through to normal detection."""
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    settings = Settings(_env_file=None, workspace=tmp_path, test_command="")
    agent = TesterAgent(settings=settings, workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd is not None and "pytest" in cmd


def test_detect_bare_tests_dir_returns_pytest(tmp_path):
    """A bare tests/ directory with no language markers returns pytest."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_sample.py").write_text("def test_ok(): pass\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd is not None
    assert cmd == [sys.executable, "-m", "pytest", "-q"]


def test_detect_root_level_test_files_uses_pytest(tmp_path):
    """Root-level test_*.py files with no other markers use pytest."""
    (tmp_path / "test_sample.py").write_text("def test_ok(): pass\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd == [sys.executable, "-m", "pytest", "-q"]


def test_detect_root_level_tests_do_not_override_cargo(tmp_path):
    """Cargo.toml still wins over root-level Python test files."""
    (tmp_path / "Cargo.toml").write_text("[package]\n")
    (tmp_path / "test_x.py").write_text("def test_ok(): pass\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd == ["cargo", "test", "-q"]


def test_detect_root_level_tests_do_not_override_makefile_test_target(tmp_path):
    """A Makefile test: target still wins over root-level Python test files."""
    (tmp_path / "Makefile").write_text("test:\n\tpytest\n")
    (tmp_path / "test_x.py").write_text("def test_ok(): pass\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd == ["make", "test"]


def test_detect_makefile_with_test_target(tmp_path):
    """A Makefile containing a `test:` target returns ['make', 'test'].""" 
    (tmp_path / "Makefile").write_text("test:\n\tpytest\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd == ["make", "test"]


def test_detect_makefile_without_test_target_falls_through(tmp_path):
    """A Makefile without a `test:` target does not match."""
    (tmp_path / "Makefile").write_text("build:\n\techo building\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd is None


def test_node_project_with_tests_dir_uses_npm_not_pytest(tmp_path):
    """Node project (package.json) with tests/ dir still returns npm, not pytest."""
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}\n')
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_sample.js").write_text("test('ok', () => {});\n")
    agent = TesterAgent(settings=Settings(_env_file=None, workspace=tmp_path), workspace=tmp_path)
    cmd = run(agent.detect_command())
    assert cmd is not None
    assert "npm" in cmd
    assert "pytest" not in cmd


def test_run_no_runner_is_reported_as_skipped(tmp_path):
    """No detected test runner means a skipped run, not a passed one."""
    agent = TesterAgent(
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )
    res = run(agent.run("goal", []))
    assert isinstance(res, TestResult)
    assert res.passed is True
    assert res.skipped is True
    assert "skipped" in res.summary.lower()
    assert "no test runner" in res.summary.lower()
    assert res.failures == []


def test_run_llm_result(tmp_path):
    client = FakeLLMClient(response='{"passed": false, "summary": "boom", "failures": ["x"]}')
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )
    # create pyproject so detect_command returns pytest; empty workspace -> None.
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    # pytest with no tests collects 0 -> exit 0.
    res = run(agent.run("goal", []))
    assert res.passed is False
    assert res.failures == ["x"]


def test_run_llm_raises_fallback(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    client = FakeLLMClient(raises=RuntimeError("boom"))
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )
    res = run(agent.run("goal", []))
    assert isinstance(res, TestResult)


def test_run_llm_raises_logs_warning_and_falls_back(tmp_path, caplog, monkeypatch):
    """A failing LLM call is logged and the local fallback still returns a TestResult."""
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    client = FakeLLMClient(raises=RuntimeError("boom"))
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )
    # get_logger returns a structlog logger here; swap in a stdlib logger so
    # caplog can capture the warning (see tests/test_costs.py).
    monkeypatch.setattr(
        tester_module,
        "logger",
        logging.getLogger("furrow.agents.tester.test-llm-raises"),
    )
    with caplog.at_level(logging.WARNING):
        res = run(agent.run("goal", []))
    assert isinstance(res, TestResult)
    assert any(
        "tester LLM unavailable, using local fallback" in r.getMessage()
        for r in caplog.records
    )


class NeverResolvingLLMClient:
    """An LLM client whose complete() never resolves, to exercise request_timeout bounding."""

    async def complete(self, prompt, system="", model=None):
        # Intentionally never resolves: the LLM request timeout must bound this call.
        await asyncio.Event().wait()
        return ""


def test_run_llm_never_resolves_falls_back_without_hanging(tmp_path, caplog, monkeypatch):
    """An LLM that never resolves is bounded by request_timeout and falls back locally.

    run() must return a TestResult (never hang) thanks to asyncio.wait_for around
    the LLM call.
    """
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    async def fake_create_subprocess_exec(*args, **kwargs):
        return fake_proc(returncode=0, stdout=b"5 passed in 0.12s\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    # get_logger returns a structlog logger here; swap in a stdlib logger so
    # caplog can capture the warning (see tests/test_costs.py).
    monkeypatch.setattr(
        tester_module,
        "logger",
        logging.getLogger("furrow.agents.tester.test-llm-timeout"),
    )

    client = NeverResolvingLLMClient()
    settings = Settings(_env_file=None, workspace=tmp_path, request_timeout=0.1)
    agent = TesterAgent(client=client, settings=settings, workspace=tmp_path)
    with caplog.at_level(logging.WARNING):
        res = run(agent.run("goal", []))

    assert isinstance(res, TestResult)
    assert any("timed out" in r.getMessage().lower() for r in caplog.records)


def test_run_failed_command_uses_local_fallback_classification(tmp_path, monkeypatch):
    """A failing test command is reported as failed even when the LLM misbehaves.

    The LLM classification raises, so the local fallback in
    ``furrow.agents.tester`` has to decide the outcome from the raw output.
    """
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    stderr_text = (
        "=================================== FAILURES ===================================\n"
        "FAILED tests/test_x.py::test_y - AssertionError: expected 1 got 2\n"
        "=========================== 1 failed, 2 passed in 0.12s ===========================\n"
    )

    class FakeProc:
        pid = 4242
        returncode = 1

        async def communicate(self):
            return b"", stderr_text.encode()

        async def wait(self):
            return self.returncode

        def kill(self):
            self.returncode = -9

    async def fake_create_subprocess_exec(*args, **kwargs):
        return FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    client = FakeLLMClient(raises=RuntimeError("llm down"))
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))

    assert isinstance(res, TestResult)
    assert res.passed is False
    assert res.skipped is False
    assert res.failures
    assert any("test_y" in failure for failure in res.failures)
    assert "test_y" in res.summary


def test_run_timeout_kills_process_group(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    class FakeProc:
        pid = 12345
        returncode = None

        def __init__(self) -> None:
            self.killed = False
            self._wake = asyncio.Event()

        async def communicate(self):
            if self.killed:
                return b"", b""
            await self._wake.wait()
            return b"", b""

        async def wait(self):
            self.returncode = -9
            return self.returncode

        def kill(self):
            self.killed = True
            self._wake.set()
            self.returncode = -9

    async def fake_create_subprocess_exec(*args, **kwargs):
        return FakeProc()

    killed = {"pg": False, "kill": False}

    def fake_killpg(pgid, sig):
        killed["pg"] = True
        raise OSError("no pg")

    def fake_kill(pid, sig=None):
        killed["kill"] = True

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr("os.killpg", fake_killpg)
    monkeypatch.setattr("os.getpgid", lambda pid: pid)
    monkeypatch.setattr("os.kill", fake_kill)

    # The test-suite timeout comes from `test_timeout`, not from the LLM
    # request timeout, so the setting has to be provided explicitly here.
    settings = Settings(_env_file=None, workspace=tmp_path, request_timeout=30)
    settings = settings.model_copy(update={"test_timeout": 1})
    agent = TesterAgent(settings=settings, workspace=tmp_path)
    res = run(agent.run("goal", []))
    assert isinstance(res, TestResult)
    assert res.passed is False
    assert "timed out" in res.summary.lower()
    assert killed["pg"] is True or killed["kill"] is True


def test_run_timeout_keeps_partial_output(tmp_path, monkeypatch):
    """A timed-out suite keeps the output printed before the kill."""
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    class FakeProc:
        pid = 12345
        returncode = None
        partial = b"FAILED tests/test_x.py::test_y - boom\n"

        def __init__(self) -> None:
            self.killed = False
            self._wake = asyncio.Event()

        async def communicate(self):
            if self.killed:
                return self.partial, b""
            await self._wake.wait()
            return self.partial, b""

        async def wait(self):
            self.returncode = -9
            return self.returncode

        def kill(self):
            self.killed = True
            self._wake.set()
            self.returncode = -9

    async def fake_create_subprocess_exec(*args, **kwargs):
        return FakeProc()

    def fake_killpg(pgid, sig):
        raise OSError("no pgid")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr("os.killpg", fake_killpg)
    monkeypatch.setattr("os.getpgid", lambda pid: pid)
    monkeypatch.setattr("os.kill", lambda pid, sig=None: None)

    client = FakeLLMClient(response='{"passed": false, "summary": "failed"}')
    settings = Settings(_env_file=None, workspace=tmp_path, request_timeout=30)
    settings = settings.model_copy(update={"test_timeout": 0.2})
    agent = TesterAgent(client=client, settings=settings, workspace=tmp_path)

    res = run(agent.run("goal", []))

    assert isinstance(res, TestResult)
    assert res.passed is False
    assert "timed out" in res.summary.lower()
    assert any("test_y" in failure and "boom" in failure for failure in res.failures)
    # The partial output reached the analysis prompt, so the failure is actionable.
    assert "test_x.py::test_y" in client.prompts[0]
    assert "timed out after 0.2s" in client.prompts[0]


@pytest.mark.asyncio
async def test_run_cancellation_kills_test_process(tmp_path):
    """Cancelling a running test command kills its process tree (no orphan)."""
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    marker = tmp_path / "orphan.txt"
    settings = Settings(
        _env_file=None,
        workspace=tmp_path,
        request_timeout=30,
        test_command=f"sh -c 'sleep 0.5; touch {marker}'",
        test_timeout=30,
    )
    agent = TesterAgent(
        client=FakeLLMClient(response='{"passed": true}'),
        settings=settings,
        workspace=tmp_path,
    )
    runner = asyncio.create_task(agent.run("goal", []))
    await asyncio.sleep(0.2)
    runner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await runner
    # Give an orphaned process time to create its marker if the kill failed.
    await asyncio.sleep(1.0)
    assert not marker.exists()


@pytest.mark.skipif(os.name != "posix", reason="child-PID polling requires POSIX signals")
def test_run_real_subprocess_timeout_kills_child(tmp_path):
    """A real subprocess that outlives test_timeout is killed and reported as timed out.

    A wrapper script writes its PID (then execs sleep) so the test can poll
    os.kill(pid, 0) and confirm the child is gone after the agent kills it. No
    network is used: a stub LLM client is provided but never consulted.
    """
    pid_file = tmp_path / "child.pid"
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(
        "#!/bin/sh\nprintf '%s' \"$$\" > " + str(pid_file) + "\nexec sleep 5\n",
        encoding="utf-8",
    )
    os.chmod(wrapper, 0o755)

    client = FakeLLMClient(response='{"passed": true, "summary": "all green"}')
    settings = Settings(
        _env_file=None,
        workspace=tmp_path,
        request_timeout=30,
        test_command=str(wrapper),
        test_timeout=0.5,
    )
    agent = TesterAgent(client=client, settings=settings, workspace=tmp_path)
    res = run(agent.run("goal", []))

    assert isinstance(res, TestResult)
    assert res.passed is False
    assert "timed out" in res.summary.lower()

    # The child must be gone, not left running as an orphan.
    pid = int(pid_file.read_text().strip())
    deadline = time.time() + 5.0
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            return  # exists but not signalable by us; treat as gone
        time.sleep(0.05)
    raise AssertionError(f"child process {pid} still alive after test timeout")


def test_failed_command_is_never_reported_as_passed(tmp_path, monkeypatch):
    """A non-zero exit status wins over a green LLM verdict.

    The exit status of the test command is the ground truth: a command that
    exited non-zero ran failing (or crashing) tests, so the result must not be
    reported as passed even when the LLM claims everything is fine.
    """
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    stderr_text = (
        "=================================== FAILURES ===================================\n"
        "FAILED tests/test_x.py::test_y - AssertionError: expected 1 got 2\n"
        "=========================== 1 failed, 2 passed in 0.12s ===========================\n"
    )

    async def fake_create_subprocess_exec(*args, **kwargs):
        return fake_proc(returncode=1, stderr=stderr_text.encode())

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    client = FakeLLMClient(response='{"passed": true, "summary": "everything is fine"}')
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))

    assert res.passed is False
    assert res.skipped is False
    assert "failed" in res.summary.lower()
    assert res.failures
    assert any("test_y" in failure for failure in res.failures)


def test_green_command_with_green_verdict_is_passed(tmp_path, monkeypatch):
    """A zero exit status plus a green LLM verdict is a pass."""
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    async def fake_create_subprocess_exec(*args, **kwargs):
        return fake_proc(returncode=0, stdout=b"5 passed in 0.12s\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    client = FakeLLMClient(response='{"passed": true, "summary": "all green"}')
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))

    assert res.passed is True
    assert res.skipped is False
    assert res.failures == []


def test_green_command_with_failing_verdict_is_not_passed(tmp_path, monkeypatch):
    """A zero exit status does not overrule an LLM that says the suite failed."""
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    async def fake_create_subprocess_exec(*args, **kwargs):
        return fake_proc(returncode=0, stdout=b"no tests ran\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    client = FakeLLMClient(response='{"passed": false, "summary": "the suite did not run"}')
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))

    assert res.passed is False
    assert "did not run" in res.summary.lower()


def test_spawn_failure_is_reported_as_an_infrastructure_error(tmp_path, monkeypatch):
    """A runner that cannot be started is not reported as a test failure."""
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    async def fake_create_subprocess_exec(*args, **kwargs):
        raise FileNotFoundError("pytest")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    client = FakeLLMClient(response='{"passed": true, "summary": "all green"}')
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))

    assert res.passed is False
    assert res.skipped is False
    assert "could not be started" in res.summary.lower()
    assert "did not run" in res.summary.lower()
    assert res.failures
    assert any("could not be started" in failure for failure in res.failures)


def test_test_command_timeout_comes_from_test_timeout(tmp_path, monkeypatch):
    """The test-suite timeout comes from `test_timeout`, not `request_timeout`."""
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    recorded = {}
    real_wait = asyncio.wait

    async def fake_wait(aws, timeout=None):
        recorded["timeout"] = timeout
        return await real_wait(aws, timeout=None)

    async def fake_create_subprocess_exec(*args, **kwargs):
        return fake_proc(returncode=0, stdout=b"5 passed in 0.12s\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(asyncio, "wait", fake_wait)

    settings = Settings(_env_file=None, workspace=tmp_path, request_timeout=1.0)
    settings = settings.model_copy(update={"test_timeout": 600.0})
    agent = TesterAgent(
        client=FakeLLMClient(response='{"passed": true, "summary": "all green"}'),
        settings=settings,
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))

    assert recorded["timeout"] == 600.0
    assert resolve_test_timeout(settings) == 600.0
    assert res.passed is True


def test_test_timeout_defaults_to_a_dedicated_value(tmp_path):
    """Without an explicit `test_timeout` the tester still gets its own timeout."""
    settings = Settings(_env_file=None, workspace=tmp_path, request_timeout=1.0)
    assert resolve_test_timeout(settings) == 600.0


def test_looks_like_failure_ignores_zero_counters():
    """Negated / zero-count phrases are not failure lines."""
    assert _looks_like_failure("5 passed, 0 failed in 0.12s") is False
    assert _looks_like_failure("no failures") is False
    assert _looks_like_failure("0 errors") is False
    assert _looks_like_failure("failed: 0") is False
    assert _looks_like_failure("FAILED (errors=0)") is False
    assert _looks_like_failure("1 failed, 4 passed in 0.12s") is True
    assert _looks_like_failure("FAILED tests/test_x.py::test_y - AssertionError") is True


def test_looks_like_failure_catches_crash_signals():
    """Strong crash signals must be detected even when the LLM is unavailable."""
    assert _looks_like_failure("thread 'main' panicked at src/main.rs:1:1") is True
    assert _looks_like_failure("Segmentation fault (core dumped)") is True
    assert _looks_like_failure("fatal error: unable to open database") is True
    assert _looks_like_failure("0 errors") is False
    assert _looks_like_failure("5 passed, 0 failed in 0.12s") is False


def test_green_summary_line_is_not_reported_as_a_failure(tmp_path, monkeypatch):
    """'5 passed, 0 failed' must not turn into a failure entry."""
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    async def fake_create_subprocess_exec(*args, **kwargs):
        return fake_proc(returncode=0, stdout=b"5 passed, 0 failed in 0.12s\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    client = FakeLLMClient(raises=RuntimeError("llm down"))
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))

    assert res.passed is True
    assert res.failures == []


def test_truncation_keeps_tail_with_summary_marker(tmp_path, monkeypatch):
    """Output longer than 20000 chars keeps the tail (with summary) and adds marker."""
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    head_start = "START_OF_ORIGINAL_OUTPUT_ABCDEFG"
    padding = ("Y" * 10000) + ("Z" * 20000)
    summary = (
        "\n=========================== 2 failed, 3 passed in 1.23s "
        "===========================\n"
    )
    stdout = (head_start + padding + summary).encode()

    async def fake_create_subprocess_exec(*args, **kwargs):
        return fake_proc(returncode=1, stdout=stdout)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    client = FakeLLMClient(raises=RuntimeError("llm down"))
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))
    assert res.passed is False
    assert "[... output truncated ...]" in res.summary
    assert "2 failed" in " ".join(res.failures)
    # Beginning of original output is no longer what is kept
    assert head_start not in res.summary
    assert head_start not in " ".join(res.failures)
    assert client.prompts
    prompt = client.prompts[0]
    assert "[... output truncated ...]" in prompt
    assert "2 failed" in prompt
    assert head_start not in prompt


 
def test_tester_run_exception_includes_message_in_failures(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    async def fake_create_subprocess_exec(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    agent = TesterAgent(
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))
    assert isinstance(res, TestResult)
    assert res.passed is False
    assert "RuntimeError" in res.summary
    assert res.failures
    assert any("RuntimeError" in f for f in res.failures)

    """Old head-only behaviour is gone - beginning of output is not kept."""
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    head_start = "UNIQUE_HEAD_MARKER_111"
    filler = "M" * 25005
    tail = (
        "\n=========================== 2 failed, 5 passed in 1.23s "
        "===========================\nUNIQUE_TAIL_MARKER_777\n"
    )
    stdout = (head_start + filler + tail).encode()

    async def fake_create_subprocess_exec(*args, **kwargs):
        return fake_proc(returncode=1, stdout=stdout)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    client = FakeLLMClient(raises=RuntimeError("llm down"))
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))
    assert res.passed is False
    assert "[... output truncated ...]" in res.summary
    assert "2 failed" in " ".join(res.failures)
    assert head_start not in res.summary
    assert head_start not in " ".join(res.failures)
    assert client.prompts
    prompt = client.prompts[0]
    assert "[... output truncated ...]" in prompt
    assert "2 failed" in prompt
    assert "UNIQUE_TAIL_MARKER_777" in prompt
    assert head_start not in prompt


def test_green_command_contradictory_verdict_is_failed(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    async def fake_create_subprocess_exec(*args, **kwargs):
        return fake_proc(returncode=0, stdout=b"5 passed in 0.12s\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    client = FakeLLMClient(response='{"passed": true, "summary": "all good", "failures": ["boom"]}')
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))

    assert res.passed is False
    assert "boom" in res.failures
    assert "pass" in res.summary.lower()
    assert "fail" in res.summary.lower()


def test_green_command_green_verdict_regression(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    async def fake_create_subprocess_exec(*args, **kwargs):
        return fake_proc(returncode=0, stdout=b"5 passed in 0.12s\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    client = FakeLLMClient(response='{"passed": true, "summary": "all green"}')
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))

    assert res.passed is True


def test_test_command_does_not_inherit_stdin(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    captured = {}

    async def fake_create_subprocess_exec(*args, **kwargs):
        captured.update(kwargs)
        return fake_proc(returncode=0, stdout=b"5 passed in 0.12s\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    client = FakeLLMClient(response='{"passed": true, "summary": "all green"}')
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    run(agent.run("goal", []))

    assert captured.get("stdin") is asyncio.subprocess.DEVNULL


def test_head_failure_is_extracted_despite_tail_truncation(tmp_path, monkeypatch):
    """A failure line in the head of a long log survives output truncation.

    The failure analysis runs on the untruncated output, so a failure printed
    before 20000+ chars of filler is still reported even though the prompt only
    sees the truncated tail.
    """
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    head = "FAILED tests/test_head.py::test_head - AssertionError: expected 1 got 2\n"
    filler = ("x" * 30000).encode()
    tail = (
        "\n=========================== 1 failed, 2 passed in 0.12s "
        "===========================\n"
    )
    stdout = head.encode() + filler + tail.encode()

    async def fake_create_subprocess_exec(*args, **kwargs):
        return fake_proc(returncode=1, stdout=stdout)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    client = FakeLLMClient(raises=RuntimeError("llm down"))
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))

    assert res.passed is False
    assert res.skipped is False
    assert any("test_head" in failure for failure in res.failures)
    assert any("expected 1 got 2" in failure for failure in res.failures)
    # Tail-truncation behaviour is preserved: prompt and summary only see the tail.
    assert "[... output truncated ...]" in res.summary
    assert head not in res.summary
    assert head not in " ".join(res.failures)
    assert client.prompts
    prompt = client.prompts[0]
    assert "[... output truncated ...]" in prompt
    assert "1 failed" in prompt
    assert head not in prompt


def test_llm_fallback_summary_uses_real_tail_when_truncated(tmp_path, monkeypatch):
    """When the LLM is unavailable, the fallback summary shows the real tail.

    The summary must not show the start of the retained 20000-char window
    (which begins with the truncation marker followed by arbitrary filler); it
    must surface the runner's tail summary.  ``passed``/``failures`` are still
    derived from the full, untruncated output.
    """
    (tmp_path / "pyproject.toml").write_text("[project]\n")

    head = (
        "HEADMARKER_UNIQUE\n"
        "FAILED tests/test_head.py::test_head - AssertionError: expected 1 got 2\n"
    )
    filler = "Y" * 30000
    tail = (
        "\n=========================== 1 failed, 2 passed in 0.12s "
        "===========================\nTAILSUMMARY_UNIQUE\n"
    )
    stdout = (head + filler + tail).encode()

    async def fake_create_subprocess_exec(*args, **kwargs):
        return fake_proc(returncode=1, stdout=stdout)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    client = FakeLLMClient(raises=RuntimeError("llm down"))
    agent = TesterAgent(
        client=client,
        settings=Settings(_env_file=None, workspace=tmp_path, request_timeout=30),
        workspace=tmp_path,
    )

    res = run(agent.run("goal", []))

    # The retained tail (where the runner prints its summary) is what the
    # LLM-unavailable fallback shows...
    assert "[... output truncated ...]" in res.summary
    assert "1 failed, 2 passed" in res.summary
    assert "TAILSUMMARY_UNIQUE" in res.summary
    # ...not the start of the original output.
    assert "HEADMARKER_UNIQUE" not in res.summary
    assert head not in res.summary
    # passed/failures still come from the full, untruncated output.
    assert res.passed is False
    assert any("test_head" in failure for failure in res.failures)
    assert any("expected 1 got 2" in failure for failure in res.failures)
