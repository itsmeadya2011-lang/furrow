"""Web layer for Furrow.

The server exposes a tiny JSON API plus a websocket that streams every
orchestrator event to the browser:

    GET  /            single page UI (inline HTML/CSS/JS)
    GET  /api/state  persisted run state
    GET  /api/status status of the currently active run
    POST /api/start  start a background run
    WS   /ws         run a goal and stream its events
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError

from furrow.config import RunResult, Settings, settings
from furrow.core.events import Event, EventBus
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import StateStore
from furrow.llm import release_client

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
  button:disabled { opacity: 0.5; cursor: not-allowed; }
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
  .progress-bar {
    height: 6px; background: #2b3240; border-radius: 3px; margin: .5rem 0;
    overflow: hidden;
  }
  .progress-bar .fill {
    height: 100%; background: linear-gradient(90deg, #4c8dff, #57d38c);
    transition: width 0.3s ease;
  }
  .cost-breakdown {
    display: flex; gap: 1rem; flex-wrap: wrap; margin-top: .5rem;
    font-size: .85rem; color: #8a93a5;
  }
  .cost-item { display: flex; flex-direction: column; gap: .1rem; }
  .cost-item b { color: #d7dae0; font-size: .8rem; }
  .panels { display: flex; flex-direction: column; gap: .5rem; margin-top: 1rem; }
  .panel {
    border: 1px solid #2b3240; border-radius: 8px; padding: .6rem .8rem;
    background: #171b23; transition: border-color 0.2s;
  }
  .panel:hover { border-color: #4c8dff; }
  .panel.completed { border-left: 3px solid #57d38c; }
  .panel.failed { border-left: 3px solid #e0685f; }
  .panel.running { border-left: 3px solid #4c8dff; }
  .panel.blocked { border-left: 3px solid #f0b367; }
  .panel.pending { border-left: 3px solid #8a93a5; }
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
  .panel-files {
    display: flex; gap: .4rem; flex-wrap: wrap; margin: .3rem 0;
    font-size: .8rem;
  }
  .panel-file {
    background: #2b3240; padding: .1rem .4rem; border-radius: 3px;
    color: #4c8dff; font-family: inherit;
  }
  .panel-deps {
    display: flex; gap: .4rem; flex-wrap: wrap; margin: .3rem 0;
    font-size: .8rem; color: #f0b367;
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
  .status-pending { color: #8a93a5; }
  .status-running { color: #4c8dff; }
  .status-completed { color: #57d38c; }
  .status-failed { color: #e0685f; }
  .status-blocked { color: #f0b367; }
  .status-skipped { color: #8a93a5; }
  .status-unknown { color: #8a93a5; }
  .log-toolbar {
    display: flex; gap: .5rem; margin-bottom: .5rem; flex-wrap: wrap;
  }
  .log-toolbar button {
    padding: .35rem .7rem; font-size: .8rem;
  }
  .log-toolbar select {
    padding: .35rem .5rem; background: #171b23; color: inherit;
    border: 1px solid #2b3240; border-radius: 4px; font: inherit;
  }
  .event-cycle { color: #4c8dff; }
  .event-plan { color: #f0b367; }
  .event-task { color: #57d38c; }
  .event-test { color: #4c8dff; }
  .event-error { color: #e0685f; }
  .event-log { color: #8a93a5; }
  .event-done { color: #57d38c; font-weight: 700; }
  .event-state { color: #8a93a5; }
  .hidden { display: none !important; }
  .sidebar {
    display: none; /* for future use */
  }
  @media (min-width: 900px) {
    .sidebar { display: block; }
  }
</style>
</head>
<body>
<h1>Furrow</h1>
<div class="bar">
  <input id="goal" placeholder="What should Furrow build?" autofocus />
  <button id="start">Start</button>
  <button id="resume">Resume</button>
  <button id="stop" disabled>Stop</button>
  <button id="clearlog">Clear Log</button>
</div>
<div class="header" id="header">
  <div class="goal" id="goal-display">\u2014</div>
  <div class="meta" id="header-meta">
    <span>cycle <b id="cycle">\u2014</b></span>
    <span>state <b id="state">idle</b></span>
    <span id="stopped-reason" class="reason"></span>
    <span>usage <b id="usage">0 calls, 0 tokens</b></span>
  </div>
  <div class="progress-bar" id="progress-bar"><div class="fill" style="width: 0%"></div></div>
  <div class="cost-breakdown" id="cost-breakdown"></div>
</div>
<div class="log-toolbar">
  <button id="filter-all" class="active">All</button>
  <button id="filter-cycle">Cycles</button>
  <button id="filter-plan">Plans</button>
  <button id="filter-task">Tasks</button>
  <button id="filter-test">Tests</button>
  <button id="filter-error">Errors</button>
  <button id="filter-log">Logs</button>
  <select id="log-level">
    <option value="">All Levels</option>
    <option value="info">Info</option>
    <option value="warning">Warning</option>
    <option value="error">Error</option>
  </select>
</div>
<pre id="log"></pre>
<div class="panels" id="tasks"></div>
<script>
  const logEl = document.getElementById('log');
  const goalEl = document.getElementById('goal');
  const tasksEl = document.getElementById('tasks');
  const goalDisplayEl = document.getElementById('goal-display');
  const cycleEl = document.getElementById('cycle');
  const stateEl = document.getElementById('state');
  const stoppedReasonEl = document.getElementById('stopped-reason');
  const usageEl = document.getElementById('usage');
  const progressBarEl = document.getElementById('progress-bar');
  const progressFillEl = progressBarEl.querySelector('.fill');
  const costBreakdownEl = document.getElementById('cost-breakdown');
  const stopBtn = document.getElementById('stop');
  let socket = null;
  let lastSummary = null;
  let lastPayload = null;
  let reconnectAttempts = 0;
  let reconnectTimer = null;
  let statusTimer = null;
  let clientStarted = false;
  let currentCycle = 0;
  let maxCycles = 0;
  let eventFilter = 'all';
  let logLevelFilter = '';
  let eventHistory = [];

  function append(line, type) {
    const entry = { line, type, time: Date.now() };
    eventHistory.push(entry);
    if (eventHistory.length > 1000) eventHistory.shift();
    if (shouldShowEvent(entry)) {
      renderLogEntry(entry);
    }
  }

  function shouldShowEvent(entry) {
    if (eventFilter !== 'all' && entry.type !== eventFilter) return false;
    if (logLevelFilter && entry.type === 'log') return false; // level filtering simplified
    return true;
  }

  function renderLogEntry(entry) {
    const span = document.createElement('span');
    span.className = 'event-' + entry.type;
    span.textContent = entry.line;
    logEl.appendChild(span);
    logEl.appendChild(document.createTextNode('\n'));
    logEl.scrollTop = logEl.scrollHeight;
  }

  function rerenderLog() {
    logEl.textContent = '';
    eventHistory.forEach(entry => {
      if (shouldShowEvent(entry)) renderLogEntry(entry);
    });
  }

  function text(value) {
    return value === undefined || value === null ? '' : String(value);
  }

  const SAFE_STATUSES = {
    pending: 'pending', running: 'running', completed: 'completed',
    failed: 'failed', blocked: 'blocked', skipped: 'skipped', unknown: 'unknown'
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
    cycleEl.textContent = text(status && status.cycles !== undefined ? status.cycles : '\u2014');
    stateEl.textContent = running ? 'running' : 'stopped';
    stopBtn.disabled = !running;
    const reason = text(status && status.stopped_reason) || text(result && result.stopped_reason) || '';
    stoppedReasonEl.textContent = reason;
    stoppedReasonEl.style.display = reason ? '' : 'none';
    const usage = (status && status.usage) || (result && result.usage) || {};
    const calls = Number(usage.calls) || 0;
    const total = (Number(usage.input_tokens) || 0) + (Number(usage.output_tokens) || 0);
    const cost = Number(usage.cost_usd) || 0;
    usageEl.textContent = calls + ' calls, ' + total + ' tokens' + (cost > 0 ? ', $' + cost.toFixed(6) : '');

    // Progress bar
    if (status && status.cycles !== undefined) {
      currentCycle = status.cycles;
    }
    if (status && status.max_cycles !== undefined && status.max_cycles > 0) {
      maxCycles = status.max_cycles;
    }
    const progress = maxCycles > 0 ? Math.min(100, (currentCycle / maxCycles) * 100) : 0;
    progressFillEl.style.width = progress + '%';
    progressBarEl.style.display = running || progress > 0 ? 'block' : 'none';

    // Cost breakdown - using DOM manipulation instead of direct HTML assignment
    while (costBreakdownEl.firstChild) {
      costBreakdownEl.removeChild(costBreakdownEl.firstChild);
    }
    if (usage && usage.calls > 0) {
      const planner = usage.planner_usage || {};
      const worker = usage.worker_usage || {};
      const tester = usage.tester_usage || {};

      function makeCostItem(label, data) {
        const div = document.createElement('div');
        div.className = 'cost-item';
        const b = document.createElement('b');
        b.textContent = label;
        div.appendChild(b);
        const span = document.createElement('span');
        span.textContent = (data.calls || 0) + ' calls, ' + (data.total_tokens || 0) + ' tokens, $' + ((data.cost_usd || 0).toFixed(6));
        div.appendChild(span);
        return div;
      }

      costBreakdownEl.appendChild(makeCostItem('Planner', planner));
      costBreakdownEl.appendChild(makeCostItem('Worker', worker));
      costBreakdownEl.appendChild(makeCostItem('Tester', tester));
      costBreakdownEl.appendChild(makeCostItem('Total', { calls: 0, total_tokens: 0, cost_usd: cost }));
    }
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
      panel.className = 'panel ' + statusClass(status);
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
      if (task.files_changed && task.files_changed.length) {
        const files = document.createElement('span');
        files.textContent = 'files: ' + task.files_changed.length;
        meta.appendChild(files);
      }

      panel.appendChild(head);
      panel.appendChild(desc);
      panel.appendChild(meta);

      // Files changed
      if (task.files_changed && task.files_changed.length) {
        const filesDiv = document.createElement('div');
        filesDiv.className = 'panel-files';
        task.files_changed.forEach(f => {
          const el = document.createElement('span');
          el.className = 'panel-file';
          el.textContent = f;
          filesDiv.appendChild(el);
        });
        panel.appendChild(filesDiv);
      }

      // Dependencies
      if (task.dependencies && task.dependencies.length) {
        const depsDiv = document.createElement('div');
        depsDiv.className = 'panel-deps';
        depsDiv.textContent = 'depends on: ' + task.dependencies.join(', ');
        panel.appendChild(depsDiv);
      }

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
    } catch (err) {
      append('! could not load state', 'log');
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
          append('-- ' + summary, 'done');
          lastSummary = summary;
        }
      }
    } catch (err) {
      append('! could not load status', 'log');
    }
  }

  function connect(payload) {
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
    if (socket) { socket.close(); }
    lastPayload = payload;
    clientStarted = true;
    eventHistory = [];
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    socket = new WebSocket(scheme + '://' + location.host + '/ws');
    socket.onopen = function () {
      append('> connected', 'log');
      reconnectAttempts = 0;
      lastSummary = null;
      socket.send(JSON.stringify(payload));
    };
    function truncate(value, max) {
      const s = text(value);
      return s.length > max ? s.slice(0, max) + '\u2026' : s;
    }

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
      let logType = 'log';
      if (type === 'cycle_started') {
        line = 'cycle ' + text(data.cycle) + ' started';
        logType = 'cycle';
      } else if (type === 'cycle_finished') {
        line = 'cycle ' + text(data.cycle) + ' finished';
        logType = 'cycle';
      } else if (type === 'plan_created') {
        line = 'plan: ' + truncate(data.rationale, 200) + ' (' + text(data.tasks) + ' tasks)';
        logType = 'plan';
      } else if (type === 'task_started') {
        line = 'task ' + text(data.task) + ' started';
        logType = 'task';
      } else if (type === 'task_finished') {
        const ok = data.success === true;
        line = 'task ' + text(data.task) + (ok ? ' completed: ' : ' FAILED: ') + truncate(data.summary, 200);
        color = ok ? '#57d38c' : '#e0685f';
        logType = 'task';
      } else if (type === 'test_started') {
        line = 'running tests...';
        logType = 'test';
      } else if (type === 'test_finished') {
        const ok = data.passed === true;
        line = (ok ? 'tests passed: ' : 'tests failed: ') + truncate(data.summary, 200);
        color = ok ? '#57d38c' : '#e0685f';
        logType = 'test';
      } else if (type === 'state_saved') {
        line = 'state saved';
        logType = 'log';
      } else if (type === 'log') {
        line = text(msg.message);
        logType = 'log';
      } else if (type === 'error') {
        line = 'ERROR: ' + text(msg.message);
        color = '#e0685f';
        logType = 'error';
      } else if (type === 'done') {
        line = 'finished: ' + text(msg.message);
        color = '#57d38c';
        logType = 'done';
      } else {
        try { line = JSON.stringify(msg); } catch (e) { line = String(msg); }
        logType = 'log';
      }
      const finalLine = time + ' ' + line;
      append(finalLine, logType);
      return line;
    }

    socket.onmessage = function (ev) {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch (err) {
        append(ev.data, 'log');
        return;
      }
      renderEvent(msg);
      if (msg.type === 'task_started' || msg.type === 'task_finished') {
        loadStatus();
      }
      if (msg.type === 'done') {
        clientStarted = false;
        loadStatus();
      }
    };
    socket.onclose = function () {
      append('-- closed', 'log');
      socket = null;
      if (clientStarted) {
        if (reconnectAttempts < 6) {
          reconnectAttempts += 1;
          const delay = Math.min(1000 * Math.pow(2, reconnectAttempts - 1), 10000);
          append('-- reconnecting (attempt ' + reconnectAttempts + ')', 'log');
          reconnectTimer = setTimeout(function () {
            reconnectTimer = null;
            if (lastPayload) { connect(lastPayload); }
          }, delay);
        } else {
          append('-- reconnect attempts exhausted', 'log');
          loadStatus();
        }
      } else {
        loadStatus();
      }
    };
    socket.onerror = function () {
      append('!! websocket error', 'error');
    };
  }

  document.getElementById('start').onclick = function () {
    connect({ goal: goalEl.value, resume: false });
  };
  document.getElementById('resume').onclick = function () {
    connect({ goal: goalEl.value, resume: true });
  };
  document.getElementById('stop').onclick = function () {
    clientStarted = false;
    fetch('/api/stop', { method: 'POST' }).then(loadStatus);
  };
  document.getElementById('clearlog').onclick = function () {
    logEl.textContent = '';
    eventHistory = [];
  };

  // Filter buttons
  document.querySelectorAll('.log-toolbar button[id^="filter-"]').forEach(btn => {
    btn.onclick = function () {
      document.querySelectorAll('.log-toolbar button[id^="filter-"]').forEach(b => b.classList.remove('active'));
      this.classList.add('active');
      eventFilter = this.id.replace('filter-', '');
      rerenderLog();
    };
  });

  document.getElementById('log-level').onchange = function () {
    logLevelFilter = this.value;
    rerenderLog();
  };

  // Keyboard shortcuts
  document.addEventListener('keydown', function (e) {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.key === ' ') { e.preventDefault(); document.getElementById('start').click(); }
    if (e.key === 'r') { e.preventDefault(); document.getElementById('resume').click(); }
    if (e.key === 's') { e.preventDefault(); document.getElementById('stop').click(); }
    if (e.key === 'c') { e.preventDefault(); document.getElementById('clearlog').click(); }
    if (e.key === 'l') { e.preventDefault(); goalEl.focus(); }
  });

  loadState();
  loadStatus();
  statusTimer = setInterval(loadStatus, 5000);
</script>
</body>
</html>
"""


class StartRequest(BaseModel):
    """Body of the ``POST /api/start`` endpoint."""

    goal: str = ""
    max_cycles: int | None = Field(default=None, ge=0)
    resume: bool = False


class SocketRequest(BaseModel):
    """First (and only) message a websocket client sends."""

    goal: str = ""
    max_cycles: int | None = Field(default=None, ge=0)
    resume: bool = False


def _reset_registry() -> None:
    """Forget the active run (used by the tests)."""
    _CURRENT.clear()
    _CURRENT.update(DEFAULT_CURRENT)


def _state_store() -> StateStore:
    """Store for the persisted run state of the current settings."""
    return StateStore(settings.state_path())


def _run_settings(max_cycles: int | None) -> Settings:
    """Settings for a run, with an optional ``max_cycles`` override.

    The merged settings are *validated*: ``model_copy(update=...)`` skips the
    pydantic validation and would happily build a ``Settings`` object with an
    out-of-range value (a negative ``max_cycles`` for instance).  The module
    level ``settings`` object is never modified: a new one is built instead.
    """
    if max_cycles is None:
        return settings
    return Settings.model_validate({**settings.model_dump(), "max_cycles": max_cycles})


def _describe_validation_error(exc: ValidationError) -> str:
    """Short, human readable reason why a payload was rejected."""
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ()))
        if location == "max_cycles":
            return "max_cycles must be greater than or equal to 0"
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
    goal: str, resume: bool, max_cycles: int | None, bus: EventBus
) -> Orchestrator:
    """Create an orchestrator wired to the event bus and the state store."""
    run_settings = _run_settings(max_cycles)
    return Orchestrator(
        goal=goal,
        settings=run_settings,
        state_store=StateStore(run_settings.state_path()),
        event_bus=bus,
        resume=resume,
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
    goal = request.goal.strip()
    if not goal and not request.resume:
        return JSONResponse(
            status_code=400,
            content={"started": False, "error": "goal is required"},
        )
    if not goal:
        state = _state_store().load()
        goal = state.original_goal if state is not None else ""
        if not goal:
            return JSONResponse(
                status_code=400,
                content={"started": False, "error": "no goal to resume"},
            )
    bus = EventBus()
    try:
        orchestrator = _build_orchestrator(goal, request.resume, request.max_cycles, bus)
    except ValidationError as validation_error:
        # Defence in depth: the request model already bounds ``max_cycles``,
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
        goal = request.goal.strip()
        resume = request.resume
        if not goal and not resume:
            await _send_error(websocket, "goal is required")
            return
        if _CURRENT.get("running"):
            # A run is already in flight: refuse to start a second one instead
            # of overwriting the registry entry of the running one.
            await _send_error(websocket, "a run is already in progress")
            return
        try:
            orchestrator = _build_orchestrator(goal, resume, request.max_cycles, bus)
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
        exc = run_task.exception()
        if exc is not None:
            logger.error("Furrow run failed: %s", exc)
            await _send_error(websocket, f"run failed: {exc}")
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
