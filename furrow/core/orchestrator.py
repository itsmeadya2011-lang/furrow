from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from typing import Any

from furrow.agents.planner import PlannerAgent
from furrow.agents.tester import TesterAgent
from furrow.agents.worker import WorkerAgent
from furrow.config import Plan, RunResult, Settings, TaskModel, Usage
from furrow.config import settings as global_settings
from furrow.core.events import Event, EventBus, EventType
from furrow.core.state import HistoryEntry, RunState, StateStore
from furrow.llm import LLMClient
from furrow.plugins import ToolPlugin

_UNSET = object()

_MAX_TEXT = 120


class _BudgetExceeded(Exception):
    """Internal signal: the run's cost budget was exhausted before a wave started."""


class Orchestrator:
    def __init__(self, goal: str, client: LLMClient | None = None,
                 settings: Settings | None = None, state_store: StateStore | None = None,
                 event_bus: EventBus | None = None, resume: bool = False, *,
                 quiet: bool = False, plugins: Sequence[ToolPlugin] = ()) -> None:
        self.settings = settings if settings is not None else global_settings
        self.client = client if client is not None else LLMClient(settings=self.settings)
        self.goal = goal
        self.original_goal = goal
        self.plugins = tuple(plugins)
        self.cycles = 0
        self.tasks: list[TaskModel] = []
        self.event_bus = event_bus if event_bus is not None else EventBus()
        self.state_store = (
            state_store if state_store is not None else StateStore(self.settings.state_path())
        )
        self.planner = PlannerAgent(client=self.client, settings=self.settings)
        self.tester = TesterAgent(client=self.client, settings=self.settings,
                                 workspace=self.settings.workspace)
        self.history: list[HistoryEntry] = []
        self._feedback = ""
        self._active_ids: set[str] = set()
        self._prev_sig: str = ""
        self._no_progress = 0
        self._stopped_reason = ""
        self._run_error = ""
        self._resume = resume
        self._quiet = quiet
        self._last_test_passed: bool | None = None
        self._tests_skipped: bool = False
        self._console_obj: Any = _UNSET
        self._resume_state_missing = False
        self._usage: Usage = Usage()
        self._usage_seen: Usage = Usage()
        self._tests_run: int = 0
        self._skip_ids: set[str] = set()
        self._cycle_complete = False
        self._last_summary = ""
        # Metadata of the last cycle that was actually persisted, used when a
        # cancellation arrives before the current cycle finished.
        self._persisted_no_progress = 0
        self._persisted_prev_sig = ""
        self._persisted_last_passed: bool | None = None
        self._persisted_last_skipped = False
        self._persisted_last_summary = ""
        self._resume_rejected = False
        self._resume_stopped_reason = ""
        if resume:
            # The state file is read exactly once, here: `run()` must not load it
            # again, otherwise the values restored at start-up would be silently
            # overwritten by a second (possibly different) read.
            st = self.state_store.load()
            if st is not None:
                self.goal = st.goal
                self.original_goal = st.original_goal
                self.cycles = st.cycles
                self.tasks = list(st.tasks)
                self.history = list(st.history)
                self._usage = st.usage.model_copy()
                # A resumed run starts a fresh client whose counter starts at
                # zero, so the baseline for the per-cycle delta is the client's
                # CURRENT usage, not the persisted total.
                self._usage_seen = self._client_usage()
                # Restore no-progress guard state from persisted run state
                try:
                    self._no_progress = int(getattr(st, "no_progress", 0) or 0)
                except Exception:
                    self._no_progress = 0
                try:
                    self._prev_sig = str(getattr(st, "prev_sig", "") or "")
                except Exception:
                    self._prev_sig = ""
                try:
                    self._tests_run = int(getattr(st, "tests_run", 0) or 0)
                except Exception:
                    self._tests_run = 0
                self._last_test_passed = getattr(st, "last_passed", None)
                self._tests_skipped = bool(getattr(st, "last_skipped", False))
                self._last_summary = str(getattr(st, "last_summary", "") or "")
                # Snapshot the metadata of the last persisted cycle so a
                # cancellation before the current cycle finishes cannot
                # overwrite it with partial, inconsistent values.
                self._persisted_no_progress = self._no_progress
                self._persisted_prev_sig = self._prev_sig
                self._persisted_last_passed = self._last_test_passed
                self._persisted_last_skipped = self._tests_skipped
                self._persisted_last_summary = self._last_summary
                # A persisted plan rejection ("plan rejected: ...") means the
                # last run could not execute its plan. Remember it so run()
                # does not replan/reject the same bad plan forever on resume.
                stopped_reason = str(getattr(st, "stopped_reason", "") or "")
                self._resume_rejected = stopped_reason.startswith("plan rejected")
                self._resume_stopped_reason = stopped_reason
            else:
                self._resume_state_missing = True

    def _client_usage(self) -> Usage:
        """Cumulative usage of the LLM client (zero when the client does not report it)."""
        raw = getattr(self.client, "total_usage", None)
        if raw is None:
            return Usage()
        return Usage(
            input_tokens=getattr(raw, "input_tokens", 0),
            output_tokens=getattr(raw, "output_tokens", 0),
            calls=getattr(raw, "calls", 0),
            cost_usd=getattr(raw, "cost_usd", 0.0),
        )

    def _accumulate_usage(self) -> Usage:
        cumulative = self._client_usage()
        cycle_usage = Usage(
            input_tokens=max(0, cumulative.input_tokens - self._usage_seen.input_tokens),
            output_tokens=max(0, cumulative.output_tokens - self._usage_seen.output_tokens),
            calls=max(0, cumulative.calls - self._usage_seen.calls),
            cost_usd=max(0.0, cumulative.cost_usd - self._usage_seen.cost_usd),
        )
        self._usage.add(cycle_usage)
        self._usage_seen = cumulative
        return cycle_usage

    def _budget_exceeded(self) -> bool:
        """True when the accumulated cost has reached the configured budget.

        A budget of ``None`` (the default) means "no limit". The comparison is
        inclusive: once the spend has reached the cap the run must not start
        another cycle or wave.
        """
        limit = self.settings.max_cost_usd
        if limit is None:
            return False
        return self._usage.cost_usd >= limit

    def _persist_budget_stop(self) -> None:
        """Persist the progress made so far with the cost-budget stop reason.

        The state of the last completed cycle was saved without a stop reason;
        when the budget is exhausted we want the saved file to explain why the
        run ended so `furrow status` and a later resume report the same reason.
        A failed write is reported as an ERROR event and never raises.
        """
        limit = self.settings.max_cost_usd
        assert limit is not None, "budget stop requires a configured limit"
        self.event_bus.emit(
            Event(
                type=EventType.ERROR,
                message=(
                    f"cost budget exceeded: ${self._usage.cost_usd:.6f} spent of "
                    f"${limit:.6f}; stopping"
                ),
            )
        )
        state = RunState(
            goal=self.goal,
            original_goal=self.original_goal,
            cycles=self.cycles,
            tasks=self.tasks,
            history=self.history,
            usage=self._usage,
            no_progress=self._no_progress,
            prev_sig=self._prev_sig,
            tests_run=self._tests_run,
            last_passed=self._last_test_passed,
            last_skipped=self._tests_skipped,
            last_summary=self._last_summary,
            stopped_reason=self._stopped_reason,
            error=self._run_error or None,
        )
        try:
            self.state_store.save(state)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # The run must still stop even if the rejection could not be
            # persisted: report the failure (including the path) and do not
            # emit STATE_SAVED, which would claim the state was saved.
            self.event_bus.emit(
                Event(type=EventType.ERROR,
                      message=f"could not save state to {self.state_store.path}: {e}")
            )
        else:
            self.event_bus.emit(Event(type=EventType.STATE_SAVED,
                                     data={"path": str(self.state_store.path)}))

    def _persist_stop(self) -> None:
        """Persist the current state with the current stopped reason and error.

        Used by the hard-failure paths (planner/execute/tester raised) so the
        stop reason survives a restart instead of living only in memory. A
        failed write is reported as an ERROR event and never raises.
        """
        state = RunState(
            goal=self.goal,
            original_goal=self.original_goal,
            cycles=self.cycles,
            tasks=self.tasks,
            history=self.history,
            usage=self._usage,
            no_progress=self._no_progress,
            prev_sig=self._prev_sig,
            tests_run=self._tests_run,
            last_passed=self._last_test_passed,
            last_skipped=self._tests_skipped,
            last_summary=self._last_summary,
            stopped_reason=self._stopped_reason,
            error=self._run_error or None,
        )
        try:
            self.state_store.save(state)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.event_bus.emit(
                Event(type=EventType.ERROR,
                      message=f"could not save state to {self.state_store.path}: {e}")
            )
        else:
            self.event_bus.emit(Event(type=EventType.STATE_SAVED,
                                     data={"path": str(self.state_store.path)}))

    def _is_goal_complete(self, plan: Plan) -> bool:
        """Return True when the plan is entirely completed/unchanged and tests passed."""
        if not plan.tasks:
            return False
        if self._last_test_passed is not True or self._tests_skipped:
            return False
        return all(t.id in self._skip_ids for t in plan.tasks)

    def _persist_goal_complete_stop(self) -> None:
        """Persist the current state with the ``goal complete`` stop reason.

        A failed write is reported as an ERROR event and never raises, matching
        the other stop paths; the run still stops.
        """
        state = RunState(
            goal=self.goal,
            original_goal=self.original_goal,
            cycles=self.cycles,
            tasks=self.tasks,
            history=self.history,
            usage=self._usage,
            no_progress=self._no_progress,
            prev_sig=self._prev_sig,
            tests_run=self._tests_run,
            last_passed=self._last_test_passed,
            last_skipped=self._tests_skipped,
            last_summary=self._last_summary,
            stopped_reason="goal complete",
            error=self._run_error or None,
        )
        try:
            self.state_store.save(state)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.event_bus.emit(
                Event(type=EventType.ERROR,
                      message=f"could not save state to {self.state_store.path}: {e}")
            )
        else:
            self.event_bus.emit(Event(type=EventType.STATE_SAVED,
                                     data={"path": str(self.state_store.path)}))

    def status(self) -> dict[str, Any]:
        """Return a snapshot of the current run."""
        return {
            "goal": self.goal,
            "original_goal": self.original_goal,
            "cycles": self.cycles,
            "stopped_reason": self._stopped_reason,
            "tasks": [t.model_dump() for t in self.tasks],
            "usage": self._usage.model_dump(),
            "tests_run": self._tests_run,
            "error": self._run_error or None,
            "no_progress": self._no_progress,
            "prev_sig": self._prev_sig,
        }

    def _console(self) -> Any:
        """Return a rich Console, or None when rich is unavailable."""
        if self._console_obj is _UNSET:
            try:
                from rich.console import Console

                self._console_obj = Console()
            except ImportError:  # pragma: no cover - rich is a declared dependency
                self._console_obj = None
        return self._console_obj

    def _say(self, message: str) -> None:
        """Print a progress message; a broken console must never break the run."""
        if self._quiet:
            return
        console = self._console()
        if console is None:
            return
        try:
            console.print(message)
        except Exception:  # pragma: no cover - printing must never break a run
            return

    @staticmethod
    def _one_line(text: str) -> str:
        """Collapse whitespace so *text* fits on a single terminal line."""
        return " ".join(text.split())

    @classmethod
    def _clip(cls, text: str, limit: int = _MAX_TEXT) -> str:
        """Return *text* on a single line, truncated to at most *limit* characters."""
        flat = cls._one_line(text)
        if len(flat) <= limit:
            return flat
        return flat[: limit - 1].rstrip() + "…"

    @staticmethod
    def _escape(text: str) -> str:
        """Escape rich markup so untrusted text is printed verbatim."""
        try:
            from rich.markup import escape
        except ImportError:  # pragma: no cover - rich is a declared dependency
            return text.replace("[", "\\[")
        return str(escape(text))

    async def run(self) -> RunResult:
        """Run the orchestrator, persisting progress if the run is cancelled.

        Cancellation can land anywhere in the loop (planning, execution,
        testing, or the final state write).  Saving the progress made so far
        before re-raising lets ``furrow resume`` skip tasks that already
        finished instead of redoing the aborted cycle.
        """
        try:
            return await self._run()
        except asyncio.CancelledError:
            self._persist_on_cancel()
            raise

    async def _run(self) -> RunResult:
        if self._resume and self._resume_state_missing:
            # The state file was already looked up in __init__; it was missing.
            self._resume_state_missing = False
            self.event_bus.emit(Event(type=EventType.LOG,
                                      message="no state file found, starting fresh"))

        self._run_error = ""
        self._say(f"[bold]Goal:[/bold] {self._escape(self._clip(self.original_goal))}")

        if self._resume_rejected:
            # A previous run rejected an unexecutable plan and persisted that
            # rejection. On resume, do not replan/reject the same bad plan
            # forever: stop now so execution falls through to the RunResult.
            self._stopped_reason = self._resume_stopped_reason
            self._run_error = self._stopped_reason
            self.event_bus.emit(Event(type=EventType.ERROR, message=self._stopped_reason))
            self.event_bus.emit(Event(
                type=EventType.LOG,
                message=(
                    "run stopped: the persisted plan was rejected "
                    f"({self._stopped_reason}). "
                    "Run `furrow reset` or `furrow start` to re-plan."
                ),
            ))

        while not self._resume_rejected:
            self._cycle_complete = False
            # Sync the client's usage before the budget check so a cycle that
            # ended (or a resume with a pre-spent budget) is evaluated on the
            # full cost, not just the usage accumulated at the last cycle end.
            self._accumulate_usage()
            if self._budget_exceeded():
                self._stopped_reason = "cost budget exceeded"
                self._persist_budget_stop()
                break
            if self.settings.max_cycles and self.cycles >= self.settings.max_cycles:
                self._stopped_reason = "max_cycles reached"
                break
            self.cycles += 1
            self._say(f"[bold]═══ Cycle {self.cycles} ═══[/bold]")
            self.event_bus.emit(Event(type=EventType.CYCLE_STARTED, data={"cycle": self.cycles}))
            try:
                plan = await self.planner.plan(self.goal, context=self._context())
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.event_bus.emit(Event(type=EventType.ERROR, message=str(e)))
                self._stopped_reason = f"planner failed: {e}"
                self._run_error = self._stopped_reason
                self.cycles -= 1
                self._accumulate_usage()
                self._persist_stop()
                break
            self.event_bus.emit(Event(type=EventType.PLAN_CREATED,
                                    data={"rationale": plan.rationale, "tasks": len(plan.tasks)}))
            planned = len(plan.tasks)
            unit = "task" if planned == 1 else "tasks"
            self._say(f"Plan: {self._escape(self._clip(plan.rationale))} ({planned} {unit})")
            if not plan.tasks:
                self.event_bus.emit(
                    Event(type=EventType.LOG, message="no tasks planned - goal complete")
                )
                self._stopped_reason = "goal complete"
                break
            # Validate BEFORE mutating state: an invalid plan must not
            # touch self.tasks (honors "rejected before any task runs").
            plan_error = self._plan_problem(plan.tasks)
            if plan_error is not None:
                self._reject_plan(plan_error)
                break
            work_added = self._plan_added_work(plan)
            self._merge_plan(plan)
            if self._is_goal_complete(plan):
                # The planner re-planned work that is already complete: this
                # extra planning pass did not execute a cycle, so don't count it.
                if self.cycles > 1:
                    self.cycles -= 1
                self.event_bus.emit(
                    Event(
                        type=EventType.LOG,
                        message="all planned work is already complete - stopping",
                    )
                )
                self._stopped_reason = "goal complete"
                self._persist_goal_complete_stop()
                break
            waves = self._plan_waves(plan.tasks)
            if plan_error is None and sum(len(wave) for wave in waves) < len(plan.tasks):
                plan_error = "dependency cycle"
            if plan_error is not None:
                self._reject_plan(plan_error)
                break
            before_statuses = {t.id: t.status for t in self.tasks}
            try:
                await self._execute(plan, waves)
            except _BudgetExceeded:
                # The budget was exhausted while a wave was running (or by the
                # plan/first wave): do not start another wave. The partial cycle
                # is not counted, matching the other execute-failure paths.
                self.cycles -= 1
                self._accumulate_usage()
                self._stopped_reason = "cost budget exceeded"
                self._persist_budget_stop()
                break
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.event_bus.emit(Event(type=EventType.ERROR, message=str(e)))
                self._stopped_reason = f"execute failed: {e}"
                self._run_error = self._stopped_reason
                self.cycles -= 1
                self._accumulate_usage()
                self._persist_stop()
                break
            self.event_bus.emit(Event(type=EventType.TEST_STARTED, data={}))
            try:
                test_result = await self.tester.run(self.original_goal, self.tasks)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.event_bus.emit(Event(type=EventType.ERROR, message=str(e)))
                self._stopped_reason = f"tester failed: {e}"
                self._run_error = self._stopped_reason
                self.cycles -= 1
                self._accumulate_usage()
                self._persist_stop()
                break
            skipped = bool(getattr(test_result, "skipped", False))
            if not skipped:
                self._tests_run += 1
            self.event_bus.emit(
                Event(
                    type=EventType.TEST_FINISHED,
                    data={"passed": test_result.passed, "summary": test_result.summary},
                )
            )
            summary = self._escape(self._one_line(test_result.summary))
            if test_result.passed:
                self._say(f"[green]Tests passed: {summary}[/green]")
            else:
                self._say(f"[red]Tests failed: {summary}[/red]")
            self._last_test_passed = test_result.passed
            self._tests_skipped = skipped
            self._last_summary = test_result.summary
            if skipped:
                # A skipped run (e.g. no test runner detected) is not a failure:
                # keep the original goal and drop the stale feedback so the loop
                # does not chase a test runner that does not exist.
                self.goal = self.original_goal
                self._feedback = ""
            elif not test_result.passed:
                failures = [f for f in test_result.failures if f and f.strip()]
                if not failures:
                    failures = [
                        test_result.summary
                        or "the test suite failed without a detailed report"
                    ]
                self._feedback = "\n".join(failures)
                self.goal = (f"{self.original_goal}\n\n"
                             "The previous cycle left failing tests. Fix them:\n"
                             f"{self._feedback}")
            self._cycle_complete = True
            cycle_usage = self._accumulate_usage()
            self.history.append(HistoryEntry(
                cycle=self.cycles, goal=self.goal, plan_rationale=plan.rationale,
                task_summaries=[
                    f"{t.id}: {self._clip(t.description, 60)} ({t.status})"
                    for t in self.tasks
                ],
                tests_passed=test_result.passed, test_summary=test_result.summary,
                timestamp=datetime.now(timezone.utc).isoformat(),
                usage=cycle_usage,
            ))
            self.event_bus.emit(Event(type=EventType.CYCLE_FINISHED, data={"cycle": self.cycles}))
            guard_tripped = False
            sig = "|".join(f"{t.id}:{t.description}" for t in plan.tasks)
            # Progress means new work (new task ids or changed files/dependencies)
            # or a task that newly completed this cycle. A passing test alone is
            # not progress when the plan is otherwise unchanged and the only
            # remaining work is a terminally failed task: resetting the guard
            # there would loop forever with unlimited cycles.
            newly_completed = {
                t.id for t in plan.tasks
                if t.status == "completed" and before_statuses.get(t.id) != "completed"
            }
            if work_added or newly_completed:
                self._no_progress = 0
            else:
                self._no_progress += 1
                if self._no_progress >= 2:
                    # A skipped run (no test runner) reports passed=True but
                    # gives the loop no verification signal, so it must trip
                    # the guard as well - otherwise the loop never stops.
                    self._stopped_reason = (
                        "no test runner detected" if skipped else "no progress"
                    )
                    guard_tripped = True
            self._prev_sig = sig

            state = RunState(goal=self.goal, original_goal=self.original_goal,
                             cycles=self.cycles, tasks=self.tasks, history=self.history,
                             usage=self._usage, no_progress=self._no_progress,
                             prev_sig=self._prev_sig, tests_run=self._tests_run,
                             last_passed=test_result.passed, last_skipped=skipped,
                             last_summary=test_result.summary,
                             error=self._run_error or None)
            try:
                self.state_store.save(state)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                # The state was NOT written: report the failure (including the
                # path that could not be written) and do NOT emit STATE_SAVED,
                # which would tell consumers the state was saved when it was not.
                self.event_bus.emit(
                    Event(type=EventType.ERROR,
                         message=f"could not save state to {self.state_store.path}: {e}")
                )
            else:
                self.event_bus.emit(Event(type=EventType.STATE_SAVED,
                                        data={"path": str(self.state_store.path)}))
                self._persisted_no_progress = self._no_progress
                self._persisted_prev_sig = self._prev_sig
                self._persisted_last_passed = test_result.passed
                self._persisted_last_skipped = skipped
                self._persisted_last_summary = test_result.summary
            if guard_tripped:
                break

        if not self._stopped_reason:
            if self.settings.max_cycles and self.cycles >= self.settings.max_cycles:
                self._stopped_reason = "max_cycles reached"
            else:
                self._stopped_reason = "goal complete"

        self._say(f"Stopped: {self._escape(self._one_line(self._stopped_reason))}")

        active = (
            [t for t in self.tasks if t.id in self._active_ids] if self._active_ids else self.tasks
        )
        completed = sum(1 for t in active if t.status == "completed")
        failed = sum(1 for t in active if t.status == "failed")
        blocked = sum(1 for t in active if t.status == "blocked")
        files_changed = sorted(
            {f for t in active for f in (getattr(t, "files_changed", None) or [])}
        )
        return RunResult(
            passed=bool(self._last_test_passed) and not self._run_error,
            cycles=self.cycles,
            tasks_completed=completed,
            tasks_failed=failed,
            tasks_blocked=blocked,
            tests_run=int(getattr(self, "_tests_run", 0) or 0),
            summary=f"stopped: {self._stopped_reason}",
            stopped_reason=self._stopped_reason,
            skipped=bool(self._tests_skipped),
            error=self._run_error or None,
            usage=self._usage,
            files_changed=files_changed,
        )

    def _persist_on_cancel(self) -> None:
        """Persist the progress made so far when the run is cancelled.

        Cancellation can land anywhere in a cycle.  If the current cycle's
        test result is known, persist it as the current cycle; otherwise
        persist the last completed cycle's metadata together with the tasks
        touched so far.  The write is synchronous, so it still runs while the
        task is being cancelled; a failure is reported as an ERROR event
        instead of being swallowed.
        """
        if self._cycle_complete:
            cycles = self.cycles
            no_progress = self._no_progress
            prev_sig = self._prev_sig
            last_passed = self._last_test_passed
            last_skipped = self._tests_skipped
            last_summary = self._last_summary
        else:
            cycles = len(self.history)
            no_progress = self._persisted_no_progress
            prev_sig = self._persisted_prev_sig
            last_passed = self._persisted_last_passed
            last_skipped = self._persisted_last_skipped
            last_summary = self._persisted_last_summary
        state = RunState(
            goal=self.goal,
            original_goal=self.original_goal,
            cycles=cycles,
            tasks=self.tasks,
            history=self.history,
            usage=self._usage,
            no_progress=no_progress,
            prev_sig=prev_sig,
            tests_run=self._tests_run,
            last_passed=last_passed,
            last_skipped=last_skipped,
            last_summary=last_summary,
            stopped_reason="run cancelled",
            error=self._run_error or None,
        )
        try:
            self.state_store.save(state)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.event_bus.emit(
                Event(type=EventType.ERROR,
                      message=f"could not save state to {self.state_store.path}: {exc}")
            )

    def _context(self) -> str:
        if self._feedback:
            return self._feedback
        return ""

    def _plan_added_work(self, plan: Plan) -> bool:
        """Return True when the plan adds task ids or changes files/dependencies.

        Description-only re-phrasings are deliberately not counted as new work:
        without this, a planner that keeps re-wording a failing task would reset
        the no-progress guard forever while the task never completes.
        """
        previous = {t.id: t for t in self.tasks if t.id in self._active_ids}
        new_ids = {t.id for t in plan.tasks} - set(previous)
        changed_files_or_deps = any(
            t.id in previous
            and (list(previous[t.id].files) != list(t.files)
                 or list(previous[t.id].dependencies) != list(t.dependencies))
            for t in plan.tasks
        )
        return bool(new_ids or changed_files_or_deps)

    def _merge_plan(self, plan: Plan) -> None:
        self._skip_ids = set()
        by_id = {t.id: t for t in self.tasks}
        max_retries = max(0, self.settings.max_task_retries)
        for index, pt in enumerate(plan.tasks):
            old = by_id.get(pt.id)
            if old is not None:
                old_status = old.status
                old_desc = old.description
                old_files = list(old.files)
                old_deps = list(old.dependencies)
                unchanged = (old_desc == pt.description and old_files == pt.files
                             and old_deps == pt.dependencies)
                # Preserve terminal states; only retry-eligible failed tasks may
                # be reset to pending. Blocked tasks must remain blocked so that
                # retry budgets and dependency outcomes are not lost across cycles.
                if old_status == "completed":
                    if unchanged:
                        pt.status = "completed"
                        self._skip_ids.add(pt.id)
                    else:
                        # The work was re-scoped: reset to pending and give the
                        # new version a fresh per-version retry budget. The
                        # cumulative ``attempts`` counter keeps counting.
                        pt.status = "pending"
                elif old_status == "failed":
                    if unchanged:
                        # Same work: the per-version retry budget decides. A
                        # legacy state file may lack ``retry_attempts``; fall
                        # back to the cumulative ``attempts`` counter then.
                        spent = old.retry_attempts or old.attempts
                        pt.status = "pending" if spent <= max_retries else "failed"
                    else:
                        # Re-scoped = new work: reset to pending with a fresh
                        # per-version budget; the cumulative ``attempts``
                        # counter keeps counting.
                        pt.status = "pending"
                elif old.status == "blocked":
                    pt.status = "blocked"
                else:
                    pt.status = "pending"
                old.description = pt.description
                old.files = pt.files
                old.dependencies = pt.dependencies
                old.status = pt.status
                # A freshly planned task carries result=None and error=None,
                # so never let that wipe a result or error already recorded by
                # a previous cycle. Only adopt non-None values from the plan.
                if pt.result is not None:
                    old.result = pt.result
                if pt.error is not None:
                    old.error = pt.error
                # Keep the per-version retry budget consistent: a re-scoped
                # completed task already had its budget reset above; anything
                # else syncs to the cumulative attempts counter, which also
                # repairs budgets restored from state files written by older
                # versions that lack the ``retry_attempts`` field.
                if old_status == "completed" and pt.status == "pending":
                    # Re-scoped completed task: fresh per-version budget, cumulative
                    # ``attempts`` counter keeps counting.
                    old.retry_attempts = 0
                elif old_status == "failed" and not unchanged and pt.status == "pending":
                    # Re-scoped failed task: fresh per-version budget, cumulative
                    # ``attempts`` counter keeps counting.
                    old.retry_attempts = 0
                else:
                    # Normal (non-re-scoped) tasks: sync the per-version budget to
                    # the cumulative attempts counter. This also repairs budgets
                    # restored from state files written by older versions that lack
                    # the ``retry_attempts`` field.
                    old.retry_attempts = old.attempts
                plan.tasks[index] = old
            else:
                # A planner must not be trusted to emit terminal status or
                # attempt fields for a task it is introducing: treat it as new
                # pending work with a fresh budget, otherwise it could be
                # skipped as failed or never executed.
                pt.status = "pending"
                pt.attempts = 0
                pt.retry_attempts = 0
                pt.result = None
                pt.error = None
                pt.files_changed = []
                pt.started_at = None
                pt.finished_at = None
                self.tasks.append(pt)
        self._active_ids = {t.id for t in plan.tasks}

    def _plan_waves(self, tasks: list[TaskModel]) -> list[list[TaskModel]]:
        ids = {t.id for t in tasks}
        waves: list[list[TaskModel]] = []
        done: set[str] = set()
        remaining = list(tasks)
        while remaining:
            wave = [t for t in remaining if all(d in done or d not in ids for d in t.dependencies)]
            if not wave:
                for t in remaining:
                    t.status = "blocked"
                break
            waves.append(wave)
            for t in wave:
                done.add(t.id)
            remaining = [t for t in remaining if t not in wave]
        return waves

    @staticmethod
    def _plan_problem(tasks: list[TaskModel]) -> str | None:
        """Return a human-readable reason the plan cannot be executed, or None.

        Duplicate task ids make a plan unexecutable. Otherwise an iterative DFS
        (white/gray/black colors) over tasks indexed by id detects dependency
        cycles; dependencies not present in the plan are treated as satisfied
        (same as `_plan_waves`). The DFS is iterative because plans can be
        large.
        """
        counts: dict[str, int] = {}
        for t in tasks:
            counts[t.id] = counts.get(t.id, 0) + 1
        duplicates = sorted(tid for tid, n in counts.items() if n > 1)
        if duplicates:
            return f"duplicate task ids: {', '.join(duplicates)}"

        ids = {t.id for t in tasks}
        by_id = {t.id: t for t in tasks}
        # 0 = white (unvisited), 1 = gray (on the current DFS path), 2 = black (done)
        color: dict[str, int] = {}
        for start in tasks:
            if color.get(start.id, 0) != 0:
                continue
            color[start.id] = 1  # gray
            stack: list[Iterator[str]] = [iter(by_id[start.id].dependencies)]
            path: list[str] = [start.id]
            while stack:
                try:
                    dep = next(stack[-1])
                except StopIteration:
                    stack.pop()
                    color[path.pop()] = 2  # black
                    continue
                if dep not in ids:
                    continue  # dependency outside the plan: satisfied
                if color.get(dep, 0) == 1:  # gray dependency: back edge = cycle
                    return f"dependency cycle involving task {path[-1]!r}"
                if color.get(dep, 0) == 0:  # white: descend
                    color[dep] = 1  # gray
                    path.append(dep)
                    stack.append(iter(by_id[dep].dependencies))
                # black dependency: cross edge, nothing to do
        return None

    def _reject_plan(self, reason: str) -> None:
        """Reject an unexecutable plan before anything runs.

        Emits an ERROR event, records the stopped reason and the run error, and
        bumps the cycle count back so a resume replans from the last persisted
        cycle. The rejected plan is never merged, so `self.tasks` is left
        untouched and nothing is executed.

        Unlike a normal cycle, no task ran and no history entry was written, but
        the rejection IS persisted: a RunState carrying the stopped reason is
        saved so that `furrow resume` does not replan the same bad plan and
        loop forever. If the state cannot be written, an ERROR event naming the
        path is emitted and the run stops anyway.
        """
        self.event_bus.emit(Event(type=EventType.ERROR, message=f"plan rejected: {reason}"))
        self._stopped_reason = f"plan rejected: {reason}"
        self._run_error = self._stopped_reason
        self._last_test_passed = None
        self.cycles -= 1
        self._accumulate_usage()

        state = RunState(goal=self.goal, original_goal=self.original_goal,
                         cycles=self.cycles, tasks=self.tasks, history=self.history,
                         usage=self._usage, no_progress=self._no_progress,
                         prev_sig=self._prev_sig, tests_run=self._tests_run,
                         last_passed=None, last_skipped=False, last_summary="",
                         stopped_reason=self._stopped_reason,
                         error=self._run_error or None)
        try:
            self.state_store.save(state)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # The run must still stop even if the rejection could not be
            # persisted: report the failure (including the path) and do not
            # emit STATE_SAVED, which would claim the state was saved.
            self.event_bus.emit(
                Event(type=EventType.ERROR,
                      message=f"could not save state to {self.state_store.path}: {e}")
            )
        else:
            self.event_bus.emit(Event(type=EventType.STATE_SAVED,
                                      data={"path": str(self.state_store.path)}))

    async def _execute(self, plan: Plan, waves: list[list[TaskModel]] | None = None) -> None:
        if waves is None:
            waves = self._plan_waves(plan.tasks)
        sem = asyncio.Semaphore(self.settings.max_parallel_tasks)
        max_retries = max(0, self.settings.max_task_retries)
        workers: dict[str, WorkerAgent] = {}

        def worker_for(task: TaskModel) -> WorkerAgent:
            """Return the worker for *task*, creating it once so retries reuse it."""
            worker = workers.get(task.id)
            if worker is None:
                worker = WorkerAgent(task=task, client=self.client, settings=self.settings,
                                     workspace=self.settings.workspace, goal=self.original_goal,
                                     plugins=self.plugins)
                workers[task.id] = worker
            return worker

        async def run_one(task: TaskModel) -> None:
            if task.id in self._skip_ids:
                self.event_bus.emit(Event(type=EventType.LOG,
                                        message=f"task {task.id} already completed - skipping"))
                return
            async with sem:
                task.status = "running"
                task.started_at = datetime.now(timezone.utc).isoformat()
                self.event_bus.emit(Event(type=EventType.TASK_STARTED, data={"task": task.id}))
                try:
                    result = await worker_for(task).run()
                except asyncio.CancelledError:
                    raise  # cancellation is not a task failure
                except Exception as exc:
                    # A raised exception is handled exactly like a worker that
                    # returned success=False: it consumes one attempt and follows
                    # the same retry / terminal-failure path.
                    task.attempts += 1
                    task.retry_attempts += 1
                    task.error = f"{type(exc).__name__}: {exc}"
                    task.finished_at = datetime.now(timezone.utc).isoformat()
                    task.status = "pending" if task.retry_attempts <= max_retries else "failed"
                    self.event_bus.emit(
                        Event(
                            type=EventType.ERROR,
                            message=f"task {task.id} raised: {task.error}",
                            data={"task": task.id, "error": task.error,
                                  "attempts": task.attempts},
                        )
                    )
                    self.event_bus.emit(
                        Event(
                            type=EventType.TASK_FINISHED,
                            data={
                                "task": task.id,
                                "success": False,
                                "summary": str(task.error or ""),
                            },
                        )
                    )
                    task_id = self._escape(task.id)
                    detail = self._escape(self._one_line(task.error))
                    if task.status == "pending":
                        self._say(f"[yellow]Task {task_id} failed: {detail} - retrying[/yellow]")
                        self.event_bus.emit(
                            Event(type=EventType.LOG,
                                 message=f"task {task.id} failed, retrying "
                                         f"(attempt {task.retry_attempts} of {max_retries + 1})")
                        )
                    else:
                        self._say(f"[red]Task {task_id} failed: {detail}[/red]")
                    return
                try:
                    success = bool(getattr(result, "success", False))
                    task.result = getattr(result, "summary", None)
                    task.error = getattr(result, "error", None)
                    task.attempts += 1
                    task.retry_attempts += 1
                    attempt_files = {str(p) for p in (getattr(result, "files_changed", None) or [])}
                    task.files_changed = sorted(set(task.files_changed) | attempt_files)
                    task.finished_at = datetime.now(timezone.utc).isoformat()
                    if success:
                        task.status = "completed"
                    elif task.retry_attempts <= max_retries:
                        task.status = "pending"
                    else:
                        task.status = "failed"
                    self.event_bus.emit(
                        Event(
                            type=EventType.TASK_FINISHED,
                            data={
                                "task": task.id,
                                "success": task.status == "completed",
                                "summary": str(task.result or ""),
                            },
                        )
                    )
                    task_id = self._escape(task.id)
                    detail = self._escape(self._one_line(task.error or "unknown error"))
                    if task.status == "completed":
                        self._say(f"[green]Task {task_id} completed[/green]")
                    elif task.status == "pending":
                        self._say(f"[yellow]Task {task_id} failed: {detail} - retrying[/yellow]")
                        self.event_bus.emit(
                            Event(type=EventType.LOG,
                                 message=f"task {task.id} failed, retrying "
                                         f"(attempt {task.retry_attempts} of {max_retries + 1})")
                        )
                    else:
                        self._say(f"[red]Task {task_id} failed: {detail}[/red]")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    task.attempts += 1
                    task.retry_attempts += 1
                    task.error = f"{type(exc).__name__}: {exc}"
                    task.finished_at = datetime.now(timezone.utc).isoformat()
                    task.status = "pending" if task.retry_attempts <= max_retries else "failed"
                    self.event_bus.emit(
                        Event(
                            type=EventType.ERROR,
                            message=f"task {task.id} raised: {task.error}",
                            data={"task": task.id, "error": task.error,
                                  "attempts": task.attempts},
                        )
                    )
                    self.event_bus.emit(
                        Event(
                            type=EventType.TASK_FINISHED,
                            data={
                                "task": task.id,
                                "success": False,
                                "summary": str(task.error or ""),
                            },
                        )
                    )
                    task_id = self._escape(task.id)
                    detail = self._escape(self._one_line(task.error))
                    if task.status == "pending":
                        self._say(f"[yellow]Task {task_id} failed: {detail} - retrying[/yellow]")
                        self.event_bus.emit(
                            Event(type=EventType.LOG,
                                 message=f"task {task.id} failed, retrying "
                                         f"(attempt {task.retry_attempts} of {max_retries + 1})")
                        )
                    else:
                        self._say(f"[red]Task {task_id} failed: {detail}[/red]")

        async def run_tasks(tasks: list[TaskModel]) -> None:
            """Run tasks concurrently, never swallowing a cancellation.

            Exceptions raised inside `run_one` are converted into task failures
            there. A ``BaseException`` that is not a cancellation (a bug, or a
            signal the event loop did not re-raise) must still be surfaced
            rather than dropped: it is reported as an ERROR event and consumes
            one attempt so the retry budget cannot be bypassed.
            """
            if not tasks:
                return
            results = await asyncio.gather(*[run_one(t) for t in tasks],
                                           return_exceptions=True)
            for task, res in zip(tasks, results, strict=True):
                if isinstance(res, asyncio.CancelledError):
                    raise res
                if isinstance(res, BaseException):
                    # Consume an attempt exactly like an Exception worker
                    # failure: otherwise `_merge_plan` would see no attempts
                    # spent and reset the task to pending every cycle.
                    task.attempts += 1
                    task.retry_attempts += 1
                    task.status = ("pending" if task.retry_attempts <= max_retries
                                   else "failed")
                    task.error = f"{type(res).__name__}: {res}"
                    task.finished_at = datetime.now(timezone.utc).isoformat()
                    self.event_bus.emit(
                        Event(
                            type=EventType.ERROR,
                            message=f"task {task.id} raised: {task.error}",
                            data={"task": task.id, "error": task.error,
                                  "attempts": task.attempts},
                        )
                    )
                    self.event_bus.emit(
                        Event(
                            type=EventType.TASK_FINISHED,
                            data={"task": task.id, "success": False,
                                  "summary": task.error},
                        )
                    )
                    if task.status == "pending":
                        self.event_bus.emit(
                            Event(type=EventType.LOG,
                                  message=f"task {task.id} failed, retrying "
                                          f"(attempt {task.retry_attempts} of "
                                          f"{max_retries + 1})"))

        async def run_retries(tasks: list[TaskModel]) -> None:
            """Re-run tasks that failed while retries remain, until the budget is spent."""
            retry_queue = [t for t in tasks
                           if t.status == "pending" and t.retry_attempts <= max_retries]
            while retry_queue:
                batch = retry_queue
                retry_queue = []
                await run_tasks(batch)
                for t in batch:
                    if t.status == "pending" and t.retry_attempts <= max_retries:
                        retry_queue.append(t)

        # Outcomes of THIS execution only. A task that fails or is blocked here
        # blocks its dependents; a stale failed task from an earlier cycle (one
        # that is not part of the current plan) must not block a fresh task.
        unavailable: set[str] = set()
        for wave in waves:
            # Keep the accumulated usage current between waves so the budget is
            # enforced before each wave, not only once per cycle.
            self._accumulate_usage()
            if self._budget_exceeded():
                raise _BudgetExceeded
            runnable = []
            for t in wave:
                if t.status == "failed":
                    # The retry budget was exhausted in an earlier cycle and the
                    # plan kept the task unchanged: it stays failed and is not
                    # executed again.
                    self.event_bus.emit(
                        Event(
                            type=EventType.LOG,
                            message=f"task {t.id} already failed - not retrying",
                        )
                    )
                    unavailable.add(t.id)
                    continue
                if any(d in unavailable for d in t.dependencies):
                    blocking = next(d for d in t.dependencies if d in unavailable)
                    t.status = "blocked"
                    unavailable.add(t.id)
                    self.event_bus.emit(
                        Event(type=EventType.LOG,
                              message=(
                                  f"task {t.id} blocked: dependency {blocking} "
                                  "failed or is unavailable"
                              ))
                    )
                    continue
                runnable.append(t)
            await run_tasks(runnable)
            await run_retries(runnable)
            for t in wave:
                if t.status in {"failed", "blocked"}:
                    unavailable.add(t.id)
