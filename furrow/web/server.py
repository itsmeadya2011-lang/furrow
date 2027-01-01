"""Web layer for Furrow.

The server exposes a tiny JSON API plus a websocket that streams every
orchestrator event to the browser:

    GET  /            single page UI (inline HTML/CSS/JS)
    GET  /api/state  persisted run state
    GET  /api/history  persisted cycle history (newest first)
    GET  /api/status status of the currently active run
    POST /api/start  start a background run
    POST /api/stop  cancel the current run (background or websocket) and
                    report whether a run was actually stopped
    WS   /ws         run a goal and stream its events
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Sequence
from typing import Any

import uvicorn
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError

from furrow.config import Provider, RunResult, Settings, settings
from furrow.core.events import Event, EventBus
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import StateStore
from furrow.llm import release_client
from furrow.plugins import ToolPlugin, load_plugins

logger = logging.getLogger(__name__)

app = FastAPI(title="Furrow")

POLL_INTERVAL = 0.05

DEFAULT_CURRENT: dict[str, Any] = {
    "running": False,
    "orchestrator": None,
    "result": None,
    "task": None,
    "error": None,
}

# Registry of the run that is currently active (or of the last one that ran).
_CURRENT: dict[str, Any] = dict(DEFAULT_CURRENT)

# Strong references to background tasks so they are never garbage collected
# while they are still pending.
_TASKS: set[asyncio.Task[RunResult]] = set()

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Furrow</title>
<style>
  :root { color-scheme: dark; }
  body {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    margin: 0; padding: 1.25rem; background: #10131a; color: #d7dae0;
  }
  h1 {
    font-size: 1.3rem; letter-spacing: .14em; text-transform: uppercase;
    margin: 0 0 1rem; color: #f0f2f5;
  }
  .bar { display: flex; gap: .5rem; flex-wrap: wrap; margin-bottom: 1rem; }
  input {
    flex: 1 1 20rem; padding: .55rem .7rem; background: #171b23; color: inherit;
    border: 1px solid #2b3240; border-radius: 6px; font: inherit;
  }
  button {
    padding: .55rem 1.1rem; border-radius: 6px; border: 1px solid #2b3240;
    background: #1d2430; color: inherit; font: inherit; cursor: pointer;
  }
  button:hover { border-color: #4c8dff; }
  #log {
    background: #0b0e13; border: 1px solid #2b3240; border-radius: 6px;
    padding: .75rem; height: 20rem; overflow: auto;
    white-space: pre-wrap; word-break: break-word; margin: 0;
  }
  .header {
    border: 1px solid #2b3240; border-radius: 8px; padding: .75rem 1rem;
    margin-bottom: 1rem; background: #171b23;
  }
  .header .goal {
    font-size: 1.1rem; font-weight: 700; color: #f0f2f5;
    word-break: break-word;
  }
  .header .meta {
    display: flex; gap: 1rem; flex-wrap: wrap; margin-top: .5rem;
    font-size: .9rem; color: #8a93a5;
  }
  .header .meta b { color: #d7dae0; }
  .header .reason { color: #f0b367; }
  .panels { display: flex; flex-direction: column; gap: .5rem; margin-top: 1rem; }
  .panel {
    border: 1px solid #2b3240; border-radius: 8px; padding: .6rem .8rem;
    background: #171b23;
  }
  .panel-head {
    display: flex; gap: .5rem; align-items: baseline; margin-bottom: .3rem;
  }
  .panel-id { font-size: .85rem; color: #8a93a5; }
  .panel-status {
    font-size: .8rem; font-weight: 700; text-transform: uppercase;
    padding: .05rem .4rem; border-radius: 3px;
  }
  .panel-desc {
    margin: 0 0 .4rem; font-size: 1rem; color: #d7dae0;
    word-break: break-word;
  }
  .panel-meta {
    display: flex; gap: .8rem; font-size: .85rem; color: #8a93a5;
    margin-bottom: .4rem; flex-wrap: wrap;
  }
  .panel-result {
    margin: 0 0 .3rem; font-size: .9rem; color: #57d38c;
    white-space: pre-wrap;
  }
  .panel-error {
    margin: 0; font-size: .9rem; color: #e0685f; white-space: pre-wrap;
  }
  .panel-empty {
    color: #8a93a5; font-size: .95rem; margin-top: 1rem; text-align: center;
  }
  .history { margin-top: 1.25rem; border: 1px solid #2b3240; border-radius: 8px; padding: .75rem;
    background: #141821; }
  .history h2 { margin: 0 0 .5rem; font-size: 1rem; color: #f0f2f5; }
  .cycle { border: 1px solid #2b3240; border-left-width: 4px; border-radius: 6px;
    padding: .5rem .7rem; margin-bottom: .5rem; background: #171b23; }
  .cycle-passed { border-left-color: #57d38c; }
  .cycle-failed { border-left-color: #e0685f; }
  .cycle-unknown { border-left-color: #f0b367; }
  .cycle-head { display: flex; justify-content: space-between; align-items: baseline;
    margin-bottom: .3rem; }
  .cycle-title { font-weight: 700; color: #f0f2f5; }
  .cycle-verdict { font-size: .8rem; font-weight: 700; text-transform: uppercase; }
  .cycle-summary { margin: 0 0 .3rem; font-size: .9rem; color: #d7dae0; white-space: pre-wrap; }
  .cycle-meta { font-size: .85rem; color: #8a93a5; margin-bottom: .3rem; }
  .cycle-tasks { margin: 0; padding-left: 1.2rem; font-size: .85rem; color: #8a93a5; }
  .status-pending { color: #8a93a5; }
  .status-running { color: #4c8dff; }
  .status-completed { color: #57d38c; }
  .status-failed { color: #e0685f; }
  .status-blocked { color: #f0b367; }
  .status-skipped { color: #8a93a5; }
  .status-unknown { color: #8a93a5; }
</style>
</head>
<body>
<h1>Furrow</h1>
<div class="bar">
  <input id="goal" placeholder="What should Furrow build?" autofocus />
  <input id="max-cycles" type="number" min="0" placeholder="Max cycles (0 = unlimited)" />
  <input id="max-parallel-tasks" type="number" min="1" placeholder="Max parallel tasks" />
  <input id="max-cost" type="number" min="0.000001" step="any"
         placeholder="Max cost USD (empty = unlimited)" />
  <button id="start">Start</button>
  <button id="resume">Resume</button>
  <button id="stop">Stop</button>
  <button id="clearlog">Clear</button>
</div>
<div class="header" id="header">
  <div class="goal" id="goal-display">\u2014</div>
  <div class="meta" id="header-meta">
    <span>cycle <b id="cycle">\u2014</b></span>
    <span>state <b id="state">idle</b></span>
    <span id="stopped-reason" class="reason"></span>
    <span>usage <b id="usage">0 calls, 0 tokens</b></span>
  </div>
</div>
<pre id="log"></pre>
<div class="panels" id="tasks"></div>
<section class="history" id="history-panel">
  <h2>Cycle history</h2>
  <div id="history-list"></div>
</section><script>
  const logEl = document.getElementById('log');
  const goalEl = document.getElementById('goal');
  const tasksEl = document.getElementById('tasks');
  const goalDisplayEl = document.getElementById('goal-display');
  const cycleEl = document.getElementById('cycle');
  const stateEl = document.getElementById('state');
  const stoppedReasonEl = document.getElementById('stopped-reason');
  const usageEl = document.getElementById('usage');
  const historyListEl = document.getElementById('history-list');
  let socket = null;
  let lastSummary = null;
  let lastPayload = null;
  let reconnectAttempts = 0;
  let reconnectTimer = null;
  let clientStarted = false;

  function append(line) {
    logEl.textContent += line + '\n';
    logEl.scrollTop = logEl.scrollHeight;
  }

  function text(value) {
    return value === undefined || value === null ? '' : String(value);
  }

  function truncate(value, max) {
    const s = text(value);
    return s.length > max ? s.slice(0, max) + '\u2026' : s;
  }

  // All tuning inputs are optional: an empty box means "use the default".
  // Invalid input returns null so the handler can refuse to start instead of
  // sending a value the server would reject (or silently ignore).
  function readTuning() {
    const maxCyclesEl = document.getElementById('max-cycles');
    const maxParallelEl = document.getElementById('max-parallel-tasks');
    let maxCycles = null;
    let maxParallelTasks = null;
    const cyclesText = maxCyclesEl ? maxCyclesEl.value.trim() : '';
    const parallelText = maxParallelEl ? maxParallelEl.value.trim() : '';
    let parsed = 0;
    if (cyclesText === '') {
      maxCycles = null;
    } else {
      parsed = Number(cyclesText);
      if (!Number.isInteger(parsed) || parsed < 0) { return null; }
      maxCycles = parsed;
    }
    if (parallelText === '') {
      maxParallelTasks = null;
    } else {
      parsed = Number(parallelText);
      if (!Number.isInteger(parsed) || parsed < 1) { return null; }
      maxParallelTasks = parsed;
    }
    const maxCostEl = document.getElementById('max-cost');
    let maxCost = null;
    if (maxCostEl && maxCostEl.value.trim() !== '') {
      const parsed = Number(maxCostEl.value);
      if (!Number.isFinite(parsed) || parsed <= 0) return null;
      maxCost = parsed;
    }
    return {
        max_cycles: maxCycles,
        max_parallel_tasks: maxParallelTasks,
        max_cost_usd: maxCost,
    };
  }
  // The task status is planned by the LLM, so it is untrusted input: it is
  // mapped to a known token before it is used to build a class name.
  const SAFE_STATUSES = {
    pending: 'pending',
    running: 'running',
    completed: 'completed',
    failed: 'failed',
    blocked: 'blocked',
    skipped: 'skipped',
    unknown: 'unknown'
  };

  function statusClass(status) {
    const key = text(status).trim().toLowerCase();
    if (Object.prototype.hasOwnProperty.call(SAFE_STATUSES, key)) {
      return SAFE_STATUSES[key];
    }
    return 'unknown';
  }

  function renderStatus(status, result, running) {
    goalDisplayEl.textContent = text(status && status.goal) || '\u2014';
    cycleEl.textContent =
      text(status && status.cycles !== undefined ? status.cycles : '\u2014');
    stateEl.textContent = running ? 'running' : 'stopped';
    const reason =
      text(status && status.stopped_reason) ||
      text(result && result.stopped_reason) || '';
    stoppedReasonEl.textContent = reason;
    stoppedReasonEl.style.display = reason ? '' : 'none';
    const usage = (status && status.usage) || (result && result.usage) || {};
    const calls = Number(usage.calls) || 0;
    const total = (Number(usage.input_tokens) || 0) +
      (Number(usage.output_tokens) || 0);
    const cost = Number(usage.cost_usd) || 0;
    usageEl.textContent = calls + ' calls, ' + total + ' tokens' +
      (cost > 0 ? ', $' + cost.toFixed(6) : '');
  }

  function renderTasks(tasks) {
    while (tasksEl.firstChild) {
      tasksEl.removeChild(tasksEl.firstChild);
    }
    const list = tasks || [];
    if (list.length === 0) {
      const hint = document.createElement('p');
      hint.className = 'panel-empty';
      hint.textContent = 'No run yet \u2014 enter a goal and click Start.';
      tasksEl.appendChild(hint);
      return;
    }
    list.forEach(function (task) {
      const status = text(task.status) || 'pending';

      const panel = document.createElement('div');
      panel.className = 'panel';
      panel.id = 'task-' + text(task.id);

      const head = document.createElement('div');
      head.className = 'panel-head';
      const idEl = document.createElement('span');
      idEl.className = 'panel-id';
      idEl.textContent = '#' + text(task.id);
      const statusEl = document.createElement('span');
      statusEl.className = 'panel-status status-' + statusClass(status);
      statusEl.textContent = status;
      head.appendChild(idEl);
      head.appendChild(statusEl);

      const desc = document.createElement('div');
      desc.className = 'panel-desc';
      desc.textContent = text(task.description);

      const meta = document.createElement('div');
      meta.className = 'panel-meta';
      const attempts = document.createElement('span');
      attempts.textContent = 'attempts: ' + (Number(task.attempts) || 0);
      meta.appendChild(attempts);

      panel.appendChild(head);
      panel.appendChild(desc);
      panel.appendChild(meta);

      const result = text(task.result);
      const error = text(task.error);
      if (result) {
        const resultEl = document.createElement('div');
        resultEl.className = 'panel-result';
        resultEl.textContent = result;
        panel.appendChild(resultEl);
      }
      if (error) {
        const errorEl = document.createElement('div');
        errorEl.className = 'panel-error';
        errorEl.textContent = error;
        panel.appendChild(errorEl);
      }

      tasksEl.appendChild(panel);
    });
  }

  async function loadState() {
    try {
      const res = await fetch('/api/state');
      const body = await res.json();
      if (body.state && body.state.tasks) { renderTasks(body.state.tasks); }
      loadHistory();
    } catch (err) {
      append('! could not load state');
    }
  }

  async function loadStatus() {
    try {
      const res = await fetch('/api/status');
      const body = await res.json();
      const running = body.running === true;
      const status = body.status || null;
      const result = body.result || null;
      renderStatus(status, result, running);
      if (status && status.tasks) { renderTasks(status.tasks); }
      if (body.result) {
        const summary = text(body.result.summary);
        if (summary && summary !== lastSummary) {
          append('-- ' + summary);
          lastSummary = summary;
        }
      }
    } catch (err) {
      append('! could not load status');
    }
  }

  function verdictClass(passed) {
    if (passed === true) { return 'cycle-passed'; }
    if (passed === false) { return 'cycle-failed'; }
    return 'cycle-unknown';
  }

  function renderHistory(entries) {
    while (historyListEl.firstChild) {
      historyListEl.removeChild(historyListEl.firstChild);
    }
    const list = entries || [];
    if (list.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'panel-empty';
      empty.textContent = 'No cycle history yet.';
      historyListEl.appendChild(empty);
      return;
    }
    list.forEach(function (entry) {
      const row = document.createElement('div');
      row.className = 'cycle ' + verdictClass(entry.tests_passed);
      const head = document.createElement('div');
      head.className = 'cycle-head';
      const title = document.createElement('span');
      title.className = 'cycle-title';
      title.textContent = 'Cycle ' + text(entry.cycle);
      const verdict = document.createElement('span');
      verdict.className = 'cycle-verdict';
      verdict.textContent = entry.tests_passed === true ? 'PASSED'
        : (entry.tests_passed === false ? 'FAILED' : 'NOT RUN');
      head.appendChild(title);
      head.appendChild(verdict);
      row.appendChild(head);
      const summary = document.createElement('p');
      summary.className = 'cycle-summary';
      summary.textContent = truncate(entry.test_summary, 200);
      row.appendChild(summary);
      const usage = (entry && entry.usage) || {};
      const calls = Number(usage.calls) || 0;
      const total = (Number(usage.input_tokens) || 0) + (Number(usage.output_tokens) || 0);
      const cost = Number(usage.cost_usd) || 0;
      const meta = document.createElement('div');
      meta.className = 'cycle-meta';
      meta.textContent = calls + ' calls, ' + total + ' tokens'
        + (cost > 0 ? ', $' + cost.toFixed(6) : '');
      row.appendChild(meta);
      const tasks = entry.task_summaries || [];
      if (tasks.length) {
        const ul = document.createElement('ul');
        ul.className = 'cycle-tasks';
        tasks.forEach(function (t) {
          const li = document.createElement('li');
          li.textContent = truncate(t, 200);
          ul.appendChild(li);
        });
        row.appendChild(ul);
      }
      historyListEl.appendChild(row);
    });
  }

  async function loadHistory() {
    try {
      const res = await fetch('/api/history');
      const body = await res.json();
      renderHistory(body.history || []);
    } catch (err) {
      /* keep the last rendered history */
    }
  }

  function connect(payload) {
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
    if (socket) { socket.close(); }
    lastPayload = payload;
    renderHistory([]);
    clientStarted = true;
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    socket = new WebSocket(scheme + '://' + location.host + '/ws');
    socket.onopen = function () {
      append('> connected');
      reconnectAttempts = 0;
      // A new run starts: forget the previous summary so this run always
      // contributes its own summary line to the log.
      lastSummary = null;
      socket.send(JSON.stringify(payload));
    };
    function eventTime(msg) {
      const ts = msg && msg.timestamp;
      if (!ts) { return '--:--:--'; }
      const m = String(ts).match(/T(\d{2}:\d{2}:\d{2})/);
      return m ? m[1] : '--:--:--';
    }

    function renderEvent(msg) {
      const type = msg && msg.type;
      const data = (msg && msg.data) || {};
      const time = eventTime(msg);
      let line = '';
      let color = '#8a93a5';
      if (type === 'cycle_started') {
        line = 'cycle ' + text(data.cycle) + ' started';
      } else if (type === 'cycle_finished') {
        line = 'cycle ' + text(data.cycle) + ' finished';
      } else if (type === 'plan_created') {
        line = 'plan: ' + truncate(data.rationale, 200) + ' (' + text(data.tasks) + ' tasks)';
      } else if (type === 'task_started') {
        line = 'task ' + text(data.task) + ' started';
      } else if (type === 'task_finished') {
        const ok = data.success === true;
        line = 'task ' + text(data.task) + (ok ? ' completed: ' : ' FAILED: ') +
          truncate(data.summary, 200);
        color = ok ? '#57d38c' : '#e0685f';
      } else if (type === 'test_started') {
        line = 'running tests...';
      } else if (type === 'test_finished') {
        const ok = data.passed === true;
        line = (ok ? 'tests passed: ' : 'tests failed: ') + truncate(data.summary, 200);
        color = ok ? '#57d38c' : '#e0685f';
      } else if (type === 'state_saved') {
        line = 'state saved';
      } else if (type === 'log') {
        line = text(msg.message);
      } else if (type === 'error') {
        line = 'ERROR: ' + text(msg.message);
        color = '#e0685f';
      } else if (type === 'done') {
        line = 'finished: ' + text(msg.message);
        color = '#57d38c';
      } else {
        try { line = JSON.stringify(msg); } catch (e) { line = String(msg); }
      }
      const span = document.createElement('span');
      span.style.color = color;
      span.textContent = time + ' ' + line;
      logEl.appendChild(span);
      logEl.appendChild(document.createTextNode('\n'));
      logEl.scrollTop = logEl.scrollHeight;
      return line;
    }

    socket.onmessage = function (ev) {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch (err) {
        append(ev.data);
        return;
      }
      renderEvent(msg);
      if (msg.type === 'task_started' || msg.type === 'task_finished') {
        loadStatus();
      }
      if (msg.type === 'done') {
        clientStarted = false;
        loadStatus();
        loadHistory();
      }
    };
    socket.onclose = function () {
      append('-- closed');
      socket = null;
      if (clientStarted) {
        // Unexpected close (not Stop and not a normal "done"): auto-reconnect
        // with backoff so an in-progress run keeps streaming.
        if (reconnectAttempts < 6) {
          reconnectAttempts += 1;
          const delay = Math.min(1000 * Math.pow(2, reconnectAttempts - 1), 10000);
          append('-- reconnecting (attempt ' + reconnectAttempts + ')');
          reconnectTimer = setTimeout(function () {
            reconnectTimer = null;
            if (lastPayload) { connect(lastPayload); }
          }, delay);
        } else {
          append('-- reconnect attempts exhausted');
          loadStatus();
        }
      } else {
        loadStatus();
      }
    };
    socket.onerror = function () {
      append('!! websocket error');
    };
  }

  document.getElementById('start').onclick = function () {
    const tuning = readTuning();
    if (tuning === null) {
      append('! invalid tuning: cycles must be an integer >= 0, parallel tasks >= 1, cost > 0');
      return;
    }
    connect({
      goal: goalEl.value,
      resume: false,
      max_cycles: tuning.max_cycles,
      max_parallel_tasks: tuning.max_parallel_tasks,
      max_cost_usd: tuning.max_cost_usd
    });
  };
  document.getElementById('resume').onclick = function () {
    // Resume continues the last saved run; the server resolves its goal.
    const tuning = readTuning();
    if (tuning === null) {
      append('! invalid tuning: cycles must be an integer >= 0, parallel tasks >= 1, cost > 0');
      return;
    }
    connect({
      goal: '',
      resume: true,
      max_cycles: tuning.max_cycles,
      max_parallel_tasks: tuning.max_parallel_tasks,
      max_cost_usd: tuning.max_cost_usd
    });
  };
  document.getElementById('stop').onclick = function () {
    clientStarted = false;
    fetch('/api/stop', { method: 'POST' }).then(loadStatus);
  };
  document.getElementById('clearlog').onclick = function () {
    logEl.textContent = '';
  };

  loadState();
  loadStatus();</script>
</body>
</html>
"""


class StartRequest(BaseModel):
    """Body of the ``POST /api/start`` endpoint.

    Accepts the same tuning overrides the CLI exposes (``furrow start``). A
    ``None`` value means "use the default from ``Settings``" and leaves the
    corresponding field untouched.
    """

    goal: str = ""
    max_cycles: int | None = Field(default=None, ge=0)
    model: str | None = None
    max_parallel_tasks: int | None = Field(default=None, ge=1)
    max_worker_iterations: int | None = Field(default=None, ge=1)
    max_retries: int | None = Field(default=None, ge=0)
    max_task_retries: int | None = Field(default=None, ge=0)
    request_timeout: float | None = Field(default=None, gt=0)
    command_timeout: float | None = Field(default=None, gt=0)
    test_timeout: float | None = Field(default=None, gt=0)
    max_tokens: int | None = Field(default=None, ge=1)
    max_cost_usd: float | None = Field(default=None, gt=0)
    planner_model: str | None = None
    worker_model: str | None = None
    tester_model: str | None = None
    planner_provider: Provider | None = None
    worker_provider: Provider | None = None
    tester_provider: Provider | None = None
    test_command: str | None = None
    plugins: list[str] = Field(default_factory=list)  # plugin specs (same forms as --plugin)
    resume: bool = False


class SocketRequest(BaseModel):
    """First (and only) message a websocket client sends.

    Mirrors :class:`StartRequest`: the same tuning overrides the CLI exposes,
    with ``None`` meaning "use the default".
    """

    goal: str = ""
    max_cycles: int | None = Field(default=None, ge=0)
    model: str | None = None
    max_parallel_tasks: int | None = Field(default=None, ge=1)
    max_worker_iterations: int | None = Field(default=None, ge=1)
    max_retries: int | None = Field(default=None, ge=0)
    max_task_retries: int | None = Field(default=None, ge=0)
    request_timeout: float | None = Field(default=None, gt=0)
    command_timeout: float | None = Field(default=None, gt=0)
    test_timeout: float | None = Field(default=None, gt=0)
    max_tokens: int | None = Field(default=None, ge=1)
    max_cost_usd: float | None = Field(default=None, gt=0)
    planner_model: str | None = None
    worker_model: str | None = None
    tester_model: str | None = None
    planner_provider: Provider | None = None
    worker_provider: Provider | None = None
    tester_provider: Provider | None = None
    test_command: str | None = None
    plugins: list[str] = Field(default_factory=list)  # plugin specs (same forms as --plugin)
    resume: bool = False


def _reset_registry() -> None:
    """Forget the active run (used by the tests)."""
    _CURRENT.clear()
    _CURRENT.update(DEFAULT_CURRENT)


def _state_store() -> StateStore:
    """Store for the persisted run state of the current settings."""
    return StateStore(settings.state_path())


def _resolve_run_goal(goal: str, resume: bool) -> tuple[str | None, str | None]:
    """Resolve the goal a request should run with.

    A fresh run uses the supplied goal (it must not be blank). A resumed run
    always continues the saved run with its original goal: any goal in the
    request is ignored, and without a saved run there is nothing to resume,
    so the request is rejected instead of starting a foreign or empty run
    under the ``resume`` flag.
    """
    if not resume:
        stripped = goal.strip()
        if not stripped:
            return None, "goal is required"
        return stripped, None
    state = _state_store().load()
    persisted = (state.original_goal or state.goal) if state is not None else ""
    if not persisted:
        return None, "no goal to resume"
    return persisted, None


def _run_settings(
    max_cycles: int | None = None,
    model: str | None = None,
    max_parallel_tasks: int | None = None,
    max_worker_iterations: int | None = None,
    max_retries: int | None = None,
    max_task_retries: int | None = None,
    request_timeout: float | None = None,
    command_timeout: float | None = None,
    test_timeout: float | None = None,
    max_tokens: int | None = None,
    max_cost_usd: float | None = None,
    planner_model: str | None = None,
    worker_model: str | None = None,
    tester_model: str | None = None,
    planner_provider: Provider | None = None,
    worker_provider: Provider | None = None,
    tester_provider: Provider | None = None,
    test_command: str | None = None,
) -> Settings:
    """Settings for a run, with optional tuning overrides mirroring the CLI.

    The merged settings are *validated*: ``model_copy(update=...)`` skips the
    pydantic validation and would happily build a ``Settings`` object with an
    out-of-range value. The module level ``settings`` object is never modified:
    a new one is built instead.

    Precedence: a provided ``model`` sets all three roles; a non-None
    per-role parameter then wins over ``model`` for that role alone.
    Unspecified roles keep ``model``/default behavior. When no override is
    provided at all (including the per-role ones) the current settings are
    returned unchanged (identity preserved).
    """
    if all(
        value is None
        for value in (
            max_cycles,
            model,
            max_parallel_tasks,
            max_worker_iterations,
            max_retries,
            max_task_retries,
            request_timeout,
            command_timeout,
            test_timeout,
            max_tokens,
            max_cost_usd,
            planner_model,
            worker_model,
            tester_model,
            planner_provider,
            worker_provider,
            tester_provider,
            test_command,
        )
    ):
        return settings
    updates: dict[str, Any] = {}
    if model is not None:
        updates["model"] = model
        updates["planner_model"] = model
        updates["worker_model"] = model
        updates["tester_model"] = model
    if max_cycles is not None:
        updates["max_cycles"] = max_cycles
    if max_parallel_tasks is not None:
        updates["max_parallel_tasks"] = max_parallel_tasks
    if max_worker_iterations is not None:
        updates["max_worker_iterations"] = max_worker_iterations
    if max_retries is not None:
        updates["max_retries"] = max_retries
    if max_task_retries is not None:
        updates["max_task_retries"] = max_task_retries
    if request_timeout is not None:
        updates["request_timeout"] = request_timeout
    if command_timeout is not None:
        updates["command_timeout"] = command_timeout
    if test_timeout is not None:
        updates["test_timeout"] = test_timeout
    if max_tokens is not None:
        updates["max_tokens"] = max_tokens
    if max_cost_usd is not None:
        updates["max_cost_usd"] = max_cost_usd
    if planner_model is not None:
        updates["planner_model"] = planner_model
    if worker_model is not None:
        updates["worker_model"] = worker_model
    if tester_model is not None:
        updates["tester_model"] = tester_model
    if planner_provider is not None:
        updates["planner_provider"] = planner_provider
    if worker_provider is not None:
        updates["worker_provider"] = worker_provider
    if tester_provider is not None:
        updates["tester_provider"] = tester_provider
    if test_command is not None:
        updates["test_command"] = test_command
    merged = {**settings.model_dump(), **updates}
    return Settings.model_validate(merged)


def _describe_validation_error(exc: ValidationError) -> str:
    """Short, human readable reason why a payload was rejected."""
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ()))
        if location == "max_cycles":
            return "max_cycles must be greater than or equal to 0"
        if location == "max_parallel_tasks":
            return "max_parallel_tasks must be greater than or equal to 1"
        if location == "max_worker_iterations":
            return "max_worker_iterations must be greater than or equal to 1"
        if location == "max_retries":
            return "max_retries must be greater than or equal to 0"
        if location == "max_task_retries":
            return "max_task_retries must be greater than or equal to 0"
        if location == "request_timeout":
            return "request_timeout must be greater than 0"
        if location == "command_timeout":
            return "command_timeout must be greater than 0"
        if location == "test_timeout":
            return "test_timeout must be greater than 0"
        if location == "max_tokens":
            return "max_tokens must be greater than or equal to 1"
        if location == "max_cost_usd":
            return "max_cost_usd must be a finite number greater than 0"
        if location == "goal":
            return "goal must be a string"
    return "invalid request payload"


def _on_run_done(task: asyncio.Task[RunResult]) -> None:
    """Finalise the registry when a run ends."""
    _TASKS.discard(task)
    if _CURRENT.get("task") is not task:
        # Another run owns the registry: never clobber its data, but keep the
        # "running" flag in sync with the run that is actually in flight.
        current = _CURRENT.get("task")
        _CURRENT["running"] = bool(current is not None and not current.done())
        return
    _CURRENT["running"] = False
    if task.cancelled():
        _CURRENT["error"] = "run cancelled"
        return
    exc = task.exception()
    if exc is not None:
        logger.error("Furrow run failed: %s", exc)
        _CURRENT["error"] = str(exc)
        return
    _CURRENT["result"] = task.result()
    # The orchestrator reports failures through RunResult.error instead of
    # raising: mirror it onto the top-level error field so GET /api/status
    # reflects them, and clear any stale error on a successful run.
    _CURRENT["error"] = _CURRENT["result"].error


def _clear_running_flag(task: asyncio.Task[RunResult]) -> None:
    """Clear the "running" flag when ``task`` is the run that owns the registry."""
    if _CURRENT.get("task") is task:
        _CURRENT["running"] = False


def _cancel_run(task: asyncio.Task[RunResult]) -> None:
    """Cancel a run and make sure the server does not stay stuck in "running"."""
    task.cancel()
    if _CURRENT.get("task") is task:
        _CURRENT["running"] = False
        _CURRENT["error"] = "run cancelled"


async def _drain(queue: asyncio.Queue[Event]) -> None:
    """Consume events so a background run does not fill its queue forever."""
    while True:
        await queue.get()


async def _run_orchestrator(orchestrator: Orchestrator) -> RunResult:
    """Run an orchestrator and release its LLM client afterwards.

    The client is closed in a ``finally`` block, so its HTTP connections are
    released when the run finishes, when it fails and when it is cancelled
    (e.g. because the websocket client went away).
    """
    try:
        return await orchestrator.run()
    finally:
        await release_client(getattr(orchestrator, "client", None))


async def _run_and_drain(orchestrator: Orchestrator, bus: EventBus) -> RunResult:
    """Run an orchestrator in the background and discard the emitted events."""
    queue = bus.subscribe()
    drain = asyncio.create_task(_drain(queue))
    try:
        return await _run_orchestrator(orchestrator)
    finally:
        drain.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await drain
        bus.unsubscribe(queue)


def _build_orchestrator(
    goal: str,
    resume: bool,
    max_cycles: int | None,
    bus: EventBus,
    model: str | None = None,
    max_parallel_tasks: int | None = None,
    max_worker_iterations: int | None = None,
    max_retries: int | None = None,
    max_task_retries: int | None = None,
    request_timeout: float | None = None,
    command_timeout: float | None = None,
    test_timeout: float | None = None,
    max_tokens: int | None = None,
    max_cost_usd: float | None = None,
    planner_model: str | None = None,
    worker_model: str | None = None,
    tester_model: str | None = None,
    planner_provider: Provider | None = None,
    worker_provider: Provider | None = None,
    tester_provider: Provider | None = None,
    test_command: str | None = None,
    plugins: Sequence[ToolPlugin] = (),
) -> Orchestrator:
    """Create an orchestrator wired to the event bus and the state store.

    The tuning overrides mirror the CLI flags and are applied to the run
    settings through :func:`_run_settings` (validated, never mutating the
    shared ``settings`` object).
    """
    run_settings = _run_settings(
        max_cycles=max_cycles,
        model=model,
        max_parallel_tasks=max_parallel_tasks,
        max_worker_iterations=max_worker_iterations,
        max_retries=max_retries,
        max_task_retries=max_task_retries,
        request_timeout=request_timeout,
        command_timeout=command_timeout,
        test_timeout=test_timeout,
        max_tokens=max_tokens,
        max_cost_usd=max_cost_usd,
        planner_model=planner_model,
        worker_model=worker_model,
        tester_model=tester_model,
        planner_provider=planner_provider,
        worker_provider=worker_provider,
        tester_provider=tester_provider,
        test_command=test_command,
    )
    return Orchestrator(
        goal=goal,
        settings=run_settings,
        state_store=StateStore(run_settings.state_path()),
        event_bus=bus,
        resume=resume,
        plugins=plugins,
    )


async def _send_error(websocket: WebSocket, message: str) -> None:
    """Send an error frame to the client and close the connection."""
    await websocket.send_json({"type": "error", "message": message, "data": {}})
    await websocket.close(code=1008)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    """The single page UI."""
    return HTMLResponse(content=INDEX_HTML)


@app.get("/api/state")
async def api_state() -> dict[str, Any]:
    """The persisted run state, if there is one."""
    store = _state_store()
    state = store.load()
    return {
        "state": state.model_dump(mode="json") if state is not None else None,
        "exists": store.exists(),
    }


@app.get("/api/history")
async def api_history(
    limit: int = Query(default=10, ge=1, le=100),
) -> dict[str, Any]:
    """The persisted cycle history, newest first, capped at ``limit`` entries.

    ``count`` is the total number of recorded cycles and ``exists`` mirrors
    whether a state file is present (a corrupt file yields an empty list while
    still reporting ``exists`` true). Without a readable state the list is
    empty and ``exists`` is false only when the file is missing.
    """
    store = _state_store()
    state = store.load()
    if state is None:
        return {"history": [], "count": 0, "exists": store.exists()}
    entries = [entry.model_dump(mode="json") for entry in reversed(state.history)]
    return {"history": entries[:limit], "count": len(state.history), "exists": True}


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    """Status of the run that is currently active."""
    orchestrator = _CURRENT.get("orchestrator")
    result = _CURRENT.get("result")
    return {
        "running": bool(_CURRENT.get("running")),
        "status": orchestrator.status() if orchestrator is not None else None,
        "result": result.model_dump(mode="json") if result is not None else None,
        "error": _CURRENT.get("error"),
    }


@app.post("/api/start")
async def api_start(request: StartRequest) -> JSONResponse:
    """Start a background run for the given goal."""
    if _CURRENT.get("running"):
        return JSONResponse(
            status_code=409,
            content={"started": False, "error": "a run is already in progress"},
        )
    goal, error = _resolve_run_goal(request.goal, request.resume)
    if error is not None:
        return JSONResponse(status_code=400, content={"started": False, "error": error})
    # A None goal only ever comes together with an error; this keeps the
    # narrowed type for the orchestrator call below.
    assert goal is not None
    try:
        run_plugins = load_plugins(request.plugins)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"started": False, "error": str(exc)})
    bus = EventBus()
    try:
        orchestrator = _build_orchestrator(
            goal,
            request.resume,
            request.max_cycles,
            bus,
            model=request.model,
            max_parallel_tasks=request.max_parallel_tasks,
            max_worker_iterations=request.max_worker_iterations,
            max_retries=request.max_retries,
            max_task_retries=request.max_task_retries,
            request_timeout=request.request_timeout,
            command_timeout=request.command_timeout,
            test_timeout=request.test_timeout,
            max_tokens=request.max_tokens,
            max_cost_usd=request.max_cost_usd,
            planner_model=request.planner_model,
            worker_model=request.worker_model,
            tester_model=request.tester_model,
            planner_provider=request.planner_provider,
            worker_provider=request.worker_provider,
            tester_provider=request.tester_provider,
            test_command=request.test_command,
            plugins=run_plugins,
        )
    except ValidationError as validation_error:
        # Defence in depth: the request model already bounds the overrides,
        # but an invalid run must never start.
        return JSONResponse(
            status_code=400,
            content={"started": False, "error": _describe_validation_error(validation_error)},
        )
    run_task = asyncio.create_task(_run_and_drain(orchestrator, bus))
    _TASKS.add(run_task)
    run_task.add_done_callback(_on_run_done)
    _CURRENT.update(
        {
            "running": True,
            "orchestrator": orchestrator,
            "result": None,
            "task": run_task,
            "error": None,
        }
    )
    return JSONResponse(status_code=200, content={"started": True, "goal": goal})


@app.post("/api/stop")
async def api_stop() -> JSONResponse:
    """Stop the currently running background run, if any."""
    running = _CURRENT.get("running")
    task = _CURRENT.get("task")
    if running and isinstance(task, asyncio.Task) and not task.done():
        _cancel_run(task)
        return JSONResponse(status_code=200, content={"stopped": True})
    return JSONResponse(
        status_code=200, content={"stopped": False, "error": "no run in progress"}
    )


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Run a goal and stream every event it emits to the client."""
    await websocket.accept()
    bus = EventBus()
    queue = bus.subscribe()
    run_task: asyncio.Task[RunResult] | None = None
    try:
        try:
            payload = await websocket.receive_json()
        except WebSocketDisconnect:
            return
        except (RuntimeError, ValueError):
            await _send_error(websocket, "expected a JSON object with a goal")
            return
        try:
            request = SocketRequest.model_validate(payload)
        except ValidationError as validation_error:
            # A rejected payload (an out-of-range ``max_cycles`` for instance)
            # must be answered with an error frame and must never start a run.
            await _send_error(websocket, _describe_validation_error(validation_error))
            return
        except ValueError:
            await _send_error(websocket, "expected a JSON object with a goal")
            return
        if _CURRENT.get("running"):
            # A run is already in flight: refuse to start a second one instead
            # of overwriting the registry entry of the running one.
            await _send_error(websocket, "a run is already in progress")
            return
        goal, error = _resolve_run_goal(request.goal, request.resume)
        if error is not None:
            await _send_error(websocket, error)
            return
        # A None goal only ever comes together with an error; this keeps the
        # narrowed type for the orchestrator call below.
        assert goal is not None
        try:
            run_plugins = load_plugins(request.plugins)
        except ValueError as exc:
            await _send_error(websocket, str(exc))
            return
        try:
            orchestrator = _build_orchestrator(
                goal,
                request.resume,
                request.max_cycles,
                bus,
                model=request.model,
                max_parallel_tasks=request.max_parallel_tasks,
                max_worker_iterations=request.max_worker_iterations,
                max_retries=request.max_retries,
                max_task_retries=request.max_task_retries,
                request_timeout=request.request_timeout,
                command_timeout=request.command_timeout,
                test_timeout=request.test_timeout,
                max_tokens=request.max_tokens,
                max_cost_usd=request.max_cost_usd,
                planner_model=request.planner_model,
                worker_model=request.worker_model,
                tester_model=request.tester_model,
                planner_provider=request.planner_provider,
                worker_provider=request.worker_provider,
                tester_provider=request.tester_provider,
                test_command=request.test_command,
                plugins=run_plugins,
            )
        except ValidationError as validation_error:
            # Defence in depth: the run settings are validated, so an invalid
            # override can never reach the orchestrator.
            await _send_error(websocket, _describe_validation_error(validation_error))
            return
        run_task = asyncio.create_task(_run_orchestrator(orchestrator))
        _TASKS.add(run_task)
        run_task.add_done_callback(_on_run_done)
        _CURRENT.update(
            {
                "running": True,
                "orchestrator": orchestrator,
                "result": None,
                "task": run_task,
                "error": None,
            }
        )
        while True:
            if run_task.done() and queue.empty():
                break
            try:
                event = await asyncio.wait_for(queue.get(), timeout=POLL_INTERVAL)
            except asyncio.TimeoutError:
                continue
            await websocket.send_json(event.to_dict())
        if run_task is None:  # pragma: no cover - defensive
            return
        # The run is over: clear the flag right away instead of waiting for the
        # done-callback to be processed.
        _clear_running_flag(run_task)
        if run_task.cancelled():
            return
        run_exc = run_task.exception()
        if run_exc is not None:
            logger.error("Furrow run failed: %s", run_exc)
            await _send_error(websocket, f"run failed: {run_exc}")
            return
        result = run_task.result()
        await websocket.send_json(
            {
                "type": "done",
                "message": result.summary,
                "data": result.model_dump(mode="json"),
            }
        )
    except asyncio.CancelledError:
        # The client went away (or the server is shutting down): stop the run
        # and make sure the server does not stay stuck in the "running" state.
        if run_task is not None and not run_task.done():
            _cancel_run(run_task)
        raise
    except (WebSocketDisconnect, RuntimeError):
        if run_task is not None and not run_task.done():
            _cancel_run(run_task)
    finally:
        bus.unsubscribe(queue)


def run(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the Furrow web server."""
    uvicorn.run(app, host=host, port=port)
