from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from furrow.config import Plan, TaskModel, TestResult
from furrow.logging import get_logger

logger = get_logger(__name__)

# Hardening caps for the JSON candidate scanner. Pathological input such as
# "{" * 100_000 makes every start rescan to EOF, which is quadratic.
#
# - Inputs longer than _MAX_JSON_INPUT_CHARS yield no candidates at all, so
#   callers (parse_json, _first_json_mapping, extract_json) keep raising their
#   documented ValueErrors instead of hanging or crashing.
# - During a candidate scan, if brace+bracket depth exceeds _MAX_JSON_DEPTH,
#   that candidate is aborted and the outer index jumps to the scan position j
#   (not start + 1), so each input character is scanned a bounded number of
#   times and total work stays ~O(n).
#
# Skipping inner starts beyond depth 100 is safe: json.loads hits Python's
# recursion limit far before a depth-100 nest could be a useful plan, and
# planner outputs / test results are shallow. JSON strings and escapes are
# still honored while scanning, so normal inputs keep their exact candidate
# semantics.
_MAX_JSON_INPUT_CHARS = 200_000
_MAX_JSON_DEPTH = 100
_MAX_PLAN_TASKS = 50

def strip_code_fences(text: str) -> str:
    """Remove ```json ... ``` / ``` ... ``` fences. If the text contains exactly one
    fenced block, return that block's inner content (fence info string dropped).
    Otherwise strip fence lines from the text and return the remainder."""
    if not isinstance(text, str):
        text = str(text)

    fence_pattern = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
    matches = fence_pattern.findall(text)
    if len(matches) == 1:
        return matches[0]
    result = re.sub(r"```[^\n]*\n", "", text)
    result = re.sub(r"\n```[ \t]*$", "", result)
    result = re.sub(r"^```[^\n]*\n", "", result)
    result = re.sub(r"```[ \t]*$", "", result)
    return result


def _iter_json_candidates(text: str) -> Iterator[str]:
    """Yield every balanced ``{...}`` / ``[...]`` substring in *text*, in order.

    A candidate starts at a ``{`` or ``[`` and ends at the matching ``}`` /
    ``]`` with all nested braces and brackets balanced; braces inside JSON
    string literals are ignored. Scanning resumes one character after each
    yielded candidate, so a valid object nested inside an invalid outer object
    is still found.

    Inputs longer than _MAX_JSON_INPUT_CHARS yield nothing. A scan that
    exceeds _MAX_JSON_DEPTH nesting is aborted and the outer index advances to
    the scan position, keeping total work linear on pathological input.
    """
    if not isinstance(text, str):
        text = str(text)

    if len(text) > _MAX_JSON_INPUT_CHARS:
        return

    n = len(text)
    i = 0
    while i < n:
        if text[i] not in "{[":
            i += 1
            continue
        start = i
        depth_brace = 0
        depth_bracket = 0
        in_string = False
        j = i
        found: str | None = None
        while j < n:
            c = text[j]
            if in_string:
                if c == "\\":
                    j += 2
                    continue
                if c == '"':
                    in_string = False
                j += 1
                continue
            if c == '"':
                in_string = True
                j += 1
                continue
            if c == "{":
                depth_brace += 1
                j += 1
                if depth_brace + depth_bracket > _MAX_JSON_DEPTH:
                    # Too deep to be a useful plan: abort this candidate and
                    # skip past everything already scanned so total work stays
                    # ~O(n) instead of quadratic.
                    break
                continue
            if c == "}":
                depth_brace -= 1
                j += 1
                if (
                    depth_brace == 0
                    and depth_bracket == 0
                    and text[start] == "{"
                    and text[j - 1] == "}"
                ):
                    found = text[start:j]
                    break
                continue
            if c == "[":
                depth_bracket += 1
                j += 1
                if depth_brace + depth_bracket > _MAX_JSON_DEPTH:
                    break
                continue
            if c == "]":
                depth_bracket -= 1
                j += 1
                if (
                    depth_brace == 0
                    and depth_bracket == 0
                    and text[start] == "["
                    and text[j - 1] == "]"
                ):
                    found = text[start:j]
                    break
                continue
            j += 1
        if found is not None:
            yield found
            i = start + 1
        else:
            # No balanced close for this start: the scan hit the input end
            # (j == n) or was aborted by the depth cap at j. Advancing i to j
            # avoids rescanning the already-scanned prefix — the quadratic
            # behavior on input like "{" * 100_000.
            i = j


def extract_json(text: str) -> str:
    """Return the first balanced JSON object or array substring found in *text*.

    Braces inside JSON string literals are ignored. The first balanced ``{...}``
    / ``[...]`` group is returned even when it is not valid JSON; use
    :func:`parse_json` when the first *parseable* value is needed instead.
    """
    if not isinstance(text, str):
        text = str(text)

    for candidate in _iter_json_candidates(text):
        return candidate
    raise ValueError("No JSON object or array found in output")


def parse_json(text: str) -> Any:
    """Return the first candidate in *text* that parses as JSON.

    Every balanced ``{...}`` / ``[...]`` substring is tried in order, so a stray
    bracket or a leading array in the surrounding prose no longer hides a valid
    object. Raises :class:`ValueError` (never ``json.JSONDecodeError``) when no
    candidate parses or when there is no candidate at all.
    """
    if not isinstance(text, str):
        text = str(text)

    first_error: str | None = None
    for candidate in _iter_json_candidates(text):
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, RecursionError) as exc:
            if first_error is None:
                first_error = str(exc)
    if first_error is not None:
        raise ValueError(first_error)
    raise ValueError("No JSON object or array found in output")


def _first_json_mapping(text: str) -> dict[str, Any]:
    """Return the first plan-shaped candidate in *text* that parses to a JSON object.

    "Plan-shaped" means the object contains a ``"tasks"`` and/or ``"rationale"``
    key: a bare "{}" or an unrelated object (for example a lone task object left
    behind by a trailing-comma payload) is not accepted as a plan. Non-object
    candidates (arrays, scalars) are skipped so a leading array in the prose
    cannot hide the plan object. Raises :class:`ValueError` when nothing
    parses, or when parsed objects are none plan-shaped.
    """
    if not isinstance(text, str):
        text = str(text)

    parsed_object = False
    for candidate in _iter_json_candidates(text):
        try:
            data = json.loads(candidate)
        except (ValueError, RecursionError):
            continue
        if isinstance(data, dict):
            parsed_object = True
            if "tasks" in data or "rationale" in data:
                return data
    if parsed_object:
        raise ValueError("Plan JSON must contain 'tasks' or 'rationale'")
    raise ValueError("No JSON object or array found in output")


def _clean_string_list(values: Any, field_name: str) -> list[str]:
    """Strip string entries, drop empties, dedupe preserving first occurrence.

    Non-list input is rejected outright; non-string entries are passed through
    for pydantic to reject."""
    if not isinstance(values, list):
        raise ValueError(f"task {field_name} must be a list of strings")
    result: list[str] = []
    seen: set[str] = set()
    for entry in values:
        if isinstance(entry, str):
            entry = entry.strip()
        if not entry:
            continue
        if entry in seen:
            continue
        seen.add(entry)
        result.append(entry)
    return result


def parse_plan(text: str) -> Plan:
    """Parse a planner response into Plan.
    - parse the JSON
    - if it is not a mapping raise ValueError
    - accept missing 'rationale' (default '') and missing 'tasks' (default [])
    - validate tasks via TaskModel
    - on any failure raise ValueError whose message includes the underlying reason
      and a short excerpt (first 300 chars) of the original text"""
    try:
        data = _first_json_mapping(text)
        rationale = data.get("rationale", "")
        if rationale is None:
            rationale = ""
        tasks_data = data.get("tasks", [])
        if tasks_data is None:
            tasks_data = []
        tasks = []
        if isinstance(tasks_data, list):
            if len(tasks_data) > _MAX_PLAN_TASKS:
                raise ValueError(
                    f"plan has {len(tasks_data)} tasks; maximum is {_MAX_PLAN_TASKS}"
                )
            seen_ids = set()
            for t in tasks_data:
                if not isinstance(t, dict):
                    raise ValueError("Each task must be an object")
                cleaned = dict(t)
                task_id = cleaned.get("id")
                if isinstance(task_id, str):
                    task_id = task_id.strip()
                    if not task_id:
                        raise ValueError("task id must not be blank")
                description = cleaned.get("description")
                if isinstance(description, str):
                    description = description.strip()
                    if not description:
                        raise ValueError("task description must not be blank")
                cleaned["files"] = _clean_string_list(
                    cleaned.get("files", []), "files"
                )
                cleaned["dependencies"] = _clean_string_list(
                    cleaned.get("dependencies", []), "dependencies"
                )
                if task_id in seen_ids:
                    raise ValueError(f"duplicate task id: {task_id}")
                seen_ids.add(task_id)
                if task_id in cleaned["dependencies"]:
                    raise ValueError(f"task {task_id} depends on itself")
                cleaned["id"] = task_id
                cleaned["description"] = description
                tasks.append(TaskModel(**cleaned))
        else:
            raise ValueError("tasks must be a list")
        return Plan(tasks=tasks, rationale=rationale)
    except (ValueError, TypeError) as e:
        excerpt = text[:300] if isinstance(text, str) else str(text)[:300]
        raise ValueError(f"{e}\nExcerpt: {excerpt}") from e


def parse_test_result(text: str) -> TestResult:
    """Parse a tester response into TestResult. NEVER raise."""
    try:
        try:
            data = parse_json(text)
            if isinstance(data, dict):
                return TestResult(**data)
        except (ValueError, TypeError):
            pass

        s = strip_code_fences(text) if isinstance(text, str) else str(text)
        lower = s.lower()

        passed = False
        m = re.search(r'"passed"\s*:\s*(true|false)', lower)
        if m:
            passed = m.group(1) == "true"
        else:
            m_true = re.search(r"\bpassed\b\s*[:=]\s*(true|yes|success)\b", lower)
            m_false = re.search(r"\b(failed|failure)\b\s*[:=]\s*(true|yes)\b", lower)
            if m_false:
                passed = False
            elif m_true:
                passed = True
            else:
                m_success = re.search(
                    r"\b(no failures?|0 failed|all tests passed|tests passed|success)\b",
                    lower,
                )
                if m_success:
                    passed = True
                else:
                    re.search(
                        r"\b(fail|failure|failed|error|traceback|assertionerror|exception)\b",
                        lower,
                    )
                    # No recognizable signal either way: fail safe.
                    passed = False

        summary = s.strip()[:500]

        failure_words = re.compile(
            r"\b(fail|failure|failed|error|traceback|assertionerror|exception)\b",
            re.IGNORECASE,
        )
        failures = []
        seen = set()
        for line in s.splitlines():
            line_stripped = line.strip()
            if not line_stripped:
                continue
            if failure_words.search(line_stripped):
                if line_stripped not in seen:
                    seen.add(line_stripped)
                    failures.append(line_stripped)
                if len(failures) >= 10:
                    break

        return TestResult(passed=passed, summary=summary, failures=failures)
    except (ValueError, TypeError) as e:
        try:
            s = strip_code_fences(text) if isinstance(text, str) else str(text)
        except (ValueError, TypeError):
            s = str(text) if text is not None else ""
        logger.warning("Could not parse tester response; treating as failed: %s", e)
        return TestResult(
            passed=False,
            summary=(
                "Could not parse tester response; treating as failed. "
                + s.strip()[:500]
            ).strip(),
            failures=[f"Could not parse tester response: {e}"],
        )
