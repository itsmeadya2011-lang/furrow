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
import inspect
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
  .header .progress-bar {
    width: 100%; height: 6px; background: #2b3240; border-radius: 3px;
    margin-top: .5rem; overflow: hidden;
  }
  .header .progress-fill {
    height: 100%; background: #4c8dff; border-radius: 3px;
    transition: width 0.3s ease;
  }
  .layout { display: grid; grid-template-columns: 1fr 350px; gap: 1rem; }
  @media (max-width: 1000px) {
    .layout { grid-template-columns: 1fr; }
  }
  .panels { display: flex; flex-direction: column; gap: .5rem; margin-top: 1rem; }
  .panel {
    border: 1px solid #2b3240; border-radius: 8px; padding: .6rem .8rem;
    background: #171b23;
    transition: all 0.2s ease;
  }
  .panel.running { border-color: #4c8dff; box-shadow: 0 0 8px rgba(76,141,255,0.2); }
  .panel.completed { border-color: #57d38c; }
  .panel.failed { border-color: #e0685f; }
  .panel.blocked { border-color: #f0b367; }
  .panel-head {
    display: flex; gap: .5rem; align-items: baseline; margin-bottom: .3rem;
  }
  .panel-id { font-size: .85rem; color: #8a93a5; }
  .panel-status {
    font-size: .75rem; font-weight: 700; text-transform: uppercase;
    padding: .05rem .4rem; border-radius: 3px;
  }
  .panel-desc {
    margin: 0 0 .4rem; font-size: .95rem; color: #d7dae0;
    word-break: break-word;
  }
  .panel-meta {
    display: flex; gap: .8rem; font-size: .8rem; color: #8a93a5;
    margin-bottom: .4rem; flex-wrap: wrap;
  }
  .panel-files {
    display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .3rem;
    font-size: .75rem; color: #6a9eff;
  }
  .panel-file {
    background: #1d2430; padding: .1rem .4rem; border-radius: 3px;
    border: 1px solid #2b3240;
  }
  .panel-result {
    margin: 0 0 .3rem; font-size: .85rem; color: #57d38c;
    white-space: pre-wrap; max-height: 100px; overflow: auto;
  }
  .panel-error {
    margin: 0; font-size: .85rem; color: #e0685f; white-space: pre-wrap;
    max-height: 100px; overflow: auto;
  }
  .panel-empty {
    color: #8a93a5; font-size: .95rem; margin-top: 1rem; text-align: center;
  }
  .status-pending { background: #2b3240; color: #8a93a5; }
  .status-running { background: #1a3a5c; color: #4c8dff; }
  .status-completed { background: #1a3a2e; color: #57d38c; }
  .status-failed { background: #3a1a1a; color: #e0685f; }
  .status-blocked { background: #3a2e1a; color: #f0b367; }
  .status-skipped { background: #2b3240; color: #8a93a5; }
  .status-unknown { background: #2b3240; color: #8a93a5; }
  .sidebar {
    background: #171b23; border: 1px solid #2b3240; border-radius: 8px;
    padding: 1rem; height: fit-content; max-height: 90vh; overflow: auto;
  }
  .sidebar h2 { font-size: .85rem; text-transform: uppercase; letter-spacing: .1em;
    margin: 0 0 .75rem; color: #8a93a5; }
  .sidebar .stat { display: flex; justify-content: space-between; padding: .4rem 0;
    border-bottom: 1px solid #2b3240; }
  .sidebar .stat:last-child { border-bottom: none; }
  .sidebar .stat-label { color: #8a93a5; }
  .sidebar .stat-value { color: #f0f2f5; font-weight: 600; }
  .cycle-timeline { margin-top: 1rem; }
  .cycle-item {
    padding: .5rem; margin-bottom: .4rem; background: #10131a;
    border: 1px solid #2b3240; border-radius: 6px;
  }
  .cycle-item.passed { border-color: #57d38c; }
  .cycle-item.failed { border-color: #e0685f; }
  .cycle-header { display: flex; justify-content: space-between; margin-bottom: .3rem; }
  .cycle-number { font-weight: 700; color: #4c8dff; }
  .cycle-time { font-size: .75rem; color: #8a93a5; }
  .cycle-tasks { display: flex; flex-wrap: wrap; gap: .3rem; }
  .cycle-task { font-size: .75rem; padding: .1rem .4rem; border-radius: 3px;
    background: #1d2430; border: 1px solid #2b3240; }
  .cycle-task.completed { background: #1a3a2e; border-color: #57d38c; }
  .cycle-task.failed { background: #3a1a1a; border-color: #e0685f; }
  .cycle-task.running { background: #1a3a5c; border-color: #4c8dff; }
  .cycle-task.blocked { background: #3a2e1a; border-color: #f0b367; }
  .cycle-task.pending { background: #2b3240; border-color: #2b3240; }
</style>
</head>
<body>
<h1>Furrow</h1>
<div class="bar">
  <input id="goal" placeholder="What should Furrow build?" autofocus />
  <button id="start">Start</button>
  <button id="resume">Resume</button>
  <button id="stop" disabled>Stop</button>
</div>
<div class="header" id="header">
  <div class="goal" id="goal-display">\u2014</div>
  <div class="meta" id="header-meta">
    <span>cycle <b id="cycle">\u2014</b></span>
    <span>state <b id="state">idle</b></span>
    <span id="stopped-reason" class="reason"></span>
    <span>usage <b id="usage">0 calls, 0 tokens</b></span>
  </div>
  <div class="progress-bar"><div class="progress-fill" id="progress-fill" style="width: 0%"></div></div>
</div>
<div class="layout">
  <div>
    <pre id="log"></pre>
  </div>
  <div class="sidebar" id="sidebar">
    <h2>Run Statistics</h2>
    <div class="stat">
      <span class="stat-label">Total Cycles</span>
      <span class="stat-value" id="stat-cycles">0</span>
    </div>
    <div class="stat">
      <span class="stat-label">Tasks Completed</span>
      <span class="stat-value" id="stat-completed">0</span>
    </div>
    <div class="stat">
      <span class="stat-label">Tasks Failed</span>
      <span class="stat-value" id="stat-failed">0</span>
    </div>
    <div class="stat">
      <span class="stat-label">Tasks Blocked</span>
      <span class="stat-value" id="stat-blocked">0</span>
    </div>
    <div class="stat">
      <span class="stat-label">Tests Run</span>
      <span class="stat-value" id="stat-tests-run">0</span>
    </div>
    <div class="stat">
      <span class="stat-label">LLM Calls</span>
      <span class="stat-value" id="stat-calls">0</span>
    </div>
    <div class="stat">
      <span class="stat-label">Total Tokens</span>
      <span class="stat-value" id="stat-tokens">0</span>
    </div>
    <div class="stat">
      <span class="stat-label">Est. Cost (USD)</span>
      <span class="stat-value" id="stat-cost">$0.000000</span>
    </div>
    <div class="stat">
      <span class="stat-label">Files Changed</span>
      <span class="stat-value" id="stat-files">0</span>
    </div>
    <div class="cycle-timeline" id="cycle-timeline"></div>
  </div>
</div>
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
  const progressFillEl = document.getElementById('progress-fill');
  const startBtn = document.getElementById('start');
  const resumeBtn = document.getElementById('resume');
  const stopBtn = document.getElementById('stop');
  const statCycles = document.getElementById('stat-cycles');
  const statCompleted = document.getElementById('stat-completed');
  const statFailed = document.getElementById('stat-failed');
  const statBlocked = document.getElementById('stat-blocked');
  const statTestsRun = document.getElementById('stat-tests-run');
  const statCalls = document.getElementById('stat-calls');
  const statTokens = document.getElementById('stat-tokens');
  const statCost = document.getElementById('stat-cost');
  const statFiles = document.getElementById('stat-files');
  const cycleTimelineEl = document.getElementById('cycle-timeline');
  let socket = null;
  let lastSummary = null;
  let runHistory = [];

  function append(line) {
    logEl.textContent += line + '\n';
    logEl.scrollTop = logEl.scrollHeight;
  }

  function text(value) {
    return value === undefined || value === null ? '' : String(value);
  }

  function formatNumber(n) {
    return Number(n || 0).toLocaleString();
  }

  function formatCost(cost) {
    return '$' + Number(cost || 0).toFixed(6);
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
    
    // Update sidebar stats
    const cycles = Number(status && status.cycles) || Number(result && result.cycles) || 0;
    const completed = Number(result && result.tasks_completed) || 0;
    const failed = Number(result && result.tasks_failed) || 0;
    const blocked = Number(result && result.tasks_blocked) || 0;
    const testsRun = Number(result && result.tests_run) || 0;
    const filesChanged = (result && result.files_changed) ? result.files_changed.length : 0;
    
    statCycles.textContent = cycles;
    statCompleted.textContent = completed;
    statFailed.textContent = failed;
    statBlocked.textContent = blocked;
    statTestsRun.textContent = testsRun;
    statCalls.textContent = formatNumber(calls);
    statTokens.textContent = formatNumber(total);
    statCost.textContent = formatCost(cost);
    statFiles.textContent = filesChanged;
    
    // Progress bar (approximate based on cycles vs max_cycles)
    // We don't know max_cycles from here, so use a heuristic
    const progress = Math.min(100, cycles * 20); // 5 cycles = 100%
    progressFillEl.style.width = progress + '%';
  }

  function updateCycleTimeline(history) {
    cycleTimelineEl.innerHTML = '';
    if (!history || history.length === 0) return;
    
    // Show last 10 cycles
    const recent = history.slice(-10);
    recent.forEach(function(entry) {
      const item = document.createElement('div');
      item.className = 'cycle-item ' + (entry.tests_passed ? 'passed' : 'failed');
      
      const header = document.createElement('div');
      header.className = 'cycle-header';
      const number = document.createElement('span');
      number.className = 'cycle-number';
      number.textContent = 'Cycle ' + entry.cycle;
      const time = document.createElement('span');
      time.className = 'cycle-time';
      time.textContent = entry.timestamp ? entry.timestamp.slice(11, 19) : '';
      header.appendChild(number);
      header.appendChild(time);
      
      const tasksContainer = document.createElement('div');
      tasksContainer.className = 'cycle-tasks';
      (entry.task_summaries || []).forEach(function(summary) {
        // Parse: "id: description (status)"
        const match = summary.match(/^(\S+):\s+(.+)\s+\((\w+)\)$/);
        const taskEl = document.createElement('span');
        taskEl.className = 'cycle-task';
        if (match) {
          taskEl.textContent = '#' + match[1] + ': ' + match[2].slice(0, 30);
          taskEl.className += ' ' + match[3];
        } else {
          taskEl.textContent = summary;
        }
        tasksContainer.appendChild(taskEl);
      });
      
      item.appendChild(header);
      item.appendChild(tasksContainer);
      cycleTimelineEl.appendChild(item);
    });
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
      panel.className = 'panel ' + status;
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
      if (task.started_at) {
        const started = document.createElement('span');
        started.textContent = 'started: ' + task.started_at.slice(11, 19);
        meta.appendChild(started);
      }
      if (task.finished_at) {
        const finished = document.createElement('span');
        finished.textContent = 'finished: ' + task.finished_at.slice(11, 19);
        meta.appendChild(finished);
      }

      panel.appendChild(head);
      panel.appendChild(desc);
      panel.appendChild(meta);

      // Files changed
      if (task.files_changed && task.files_changed.length > 0) {
        const filesDiv = document.createElement('div');
        filesDiv.className = 'panel-files';
        task.files_changed.forEach(function(f) {
          const fileEl = document.createElement('span');
          fileEl.className = 'panel-file';
          fileEl.textContent = f;
          filesDiv.appendChild(fileEl);
        });
        panel.appendChild(filesDiv);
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
      if (body.state && body.state.history) {
        runHistory = body.state.history;
        updateCycleTimeline(runHistory);
      }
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
      if (status && status.history) {
        runHistory = status.history;
        updateCycleTimeline(runHistory);
      }
      if (body.result) {
        const summary = text(body.result.summary);
        if (summary && summary !== lastSummary) {
          append('-- ' + summary);
          lastSummary = summary;
        }
      }
      // Enable/disable buttons
      startBtn.disabled = running;
      resumeBtn.disabled = running;
      stopBtn.disabled = !running;
    } catch (err) {
      append('! could not load status');
    }
  }

  function connect(payload) {
    if (socket) { socket.close(); }
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    socket = new WebSocket(scheme + '://' + location.host + '/ws');
    socket.onopen = function () {
      append('> connected');
      lastSummary = null;
      socket.send(JSON.stringify(payload));
      startBtn.disabled = true;
      resumeBtn.disabled = true;
      stopBtn.disabled = false;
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
        loadStatus();
      }
    };
    socket.onclose = function () {
      append('-- closed');
      socket = null;
      loadStatus();
    };
    socket.onerror = function () {
      append('!! websocket error');
    };
  }

  document.getElementById('start').onclick = function () {
    connect({ goal: goalEl.value, resume: false });
  };
  document.getElementById('resume').onclick = function () {
    connect({ goal: goalEl.value, resume: true });
  };
  document.getElementById('stop').onclick = function () {
    fetch('/api/stop', { method: 'POST' }).then(loadStatus);
  };

  loadState();
  loadStatus();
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


async def _release_client(client: Any) -> None:
    """Release the HTTP resources of an LLM client, when it supports closing.

    ``LLMClient.aclose()`` may not exist yet and may be a plain or an async
    method, so it is looked up defensively and only awaited when the result
    is awaitable.  A failing close is logged and ignored: closing must never
    turn a successful run into a failed one.
    """
    closer = getattr(client, "aclose", None)
    if closer is None:
        return
    try:
        outcome = closer()
        if inspect.isawaitable(outcome):
            await outcome
    except Exception as exc:
        logger.warning("Could not close the LLM client: %s", exc)


async def _run_orchestrator(orchestrator: Orchestrator) -> RunResult:
    """Run an orchestrator and release its LLM client afterwards.

    The client is closed in a ``finally`` block, so its HTTP connections are
    released when the run finishes, when it fails and when it is cancelled
    (e.g. because the websocket client went away).
    """
    try:
        return await orchestrator.run()
    finally:
        await _release_client(getattr(orchestrator, "client", None))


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
    from furrow.config import validate_settings
    
    run_settings = _run_settings(max_cycles)
    valid, errors, warnings = validate_settings(run_settings)
    if not valid:
        error_msg = "; ".join(errors)
        raise ValueError(f"Invalid configuration: {error_msg}")
    for warning in warnings:
        logger.warning("Configuration warning: %s", warning)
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
