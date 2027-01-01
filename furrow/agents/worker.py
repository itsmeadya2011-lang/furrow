from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shlex
import signal
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from furrow.agents.prompts import WORKER_SYSTEM
from furrow.config import Settings, TaskModel, WorkerResult
from furrow.config import settings as global_settings
from furrow.llm import LLMClient, LLMResponse, ToolCall, role_provider
from furrow.logging import get_logger
from furrow.plugins import ToolPlugin, build_worker_tools

logger = get_logger(__name__)

# Substring patterns that are denied in a command. They are matched
# case-insensitively against the normalized command.
DENIED_COMMANDS = (
    ":(){:|:&};:",
    "mkfs",
    "dd if=",
    "shutdown",
    "reboot",
    "> /dev/sda",
)

# Programs that are denied by name: the basename of the first token of a
# segment. ``mkfs`` variants (``mkfs.ext4`` and friends) are denied as well.
# ``busybox`` and ``toybox`` are multi-call binaries whose first argument is an
# applet (``rm``, ``chmod``, ...): the applet name - not ``busybox``/``toybox``
# itself - is what runs, so applets can bypass every path/token check. Denying
# the binary names closes that applet-dispatch bypass; the worker has direct
# tools for file deletion and does not need either binary.
DENIED_PROGRAMS = frozenset(
    {
        "busybox",
        "dd",
        "eval",
        "fdisk",
        "halt",
        "init",
        "mkfs",
        "parted",
        "poweroff",
        "reboot",
        "shutdown",
        "source",
        "toybox",
    }
)

# Stop reasons that indicate the model response was truncated, so a worker
# turn with no tool calls is a failure rather than a completed task.
TRUNCATED_STOP_REASONS = frozenset({"max_tokens", "length"})

# Maximum number of entries returned by the ``list_files`` tool.
MAX_LIST_ENTRIES = 500

# Maximum number of characters returned by the ``read_file`` tool.
MAX_READ_CHARS = 20000

# Maximum number of matches returned by the ``search`` tool.
MAX_SEARCH_RESULTS = 200

# Maximum number of characters returned per matching line by the ``search``
# tool.
MAX_SEARCH_LINE_CHARS = 300

# Files larger than this are skipped by the ``search`` tool.
MAX_SEARCH_FILE_BYTES = 2_000_000

# Every spelling of the HOME variable. The look-ahead keeps "$HOME_DIR" and
# friends untouched.
_HOME_VAR = r"\$\{?home\}?(?![A-Za-z0-9_])"
_HOME_VAR_RE = re.compile(
    rf'"(?:{_HOME_VAR})"' rf"|'(?:{_HOME_VAR})'" rf"|{_HOME_VAR}",
    re.IGNORECASE,
)

# The target of a redirection: ">> file", ">| file" (clobber override),
# "> file", or ">& file" (combined stdout+stderr). The operator is captured
# so that fd-duplication/close targets (>&2, 2>&1, >&-) can be allowed.
_REDIRECT_RE = re.compile(r"(?P<op>>>|>\|?|>&)\s*([^\s;|&<>]+)")

# How deep command substitutions are followed: a substitution may contain
# another substitution. Past this depth we fail closed (see _text_is_denied)
# instead of silently allowing unchecked nested text, which would let e.g.
# ``echo $(echo $(echo $(rm -rf /)))`` bypass the guard entirely.
_MAX_SUBSTITUTION_DEPTH = 10

# Leading program names that are only wrappers: they run the command that
# follows them, so a dangerous ``rm``/``chmod`` hides behind them.
_WRAPPER_PROGRAMS = frozenset(
    {
        "sudo",
        "doas",
        "command",
        "env",
        "nohup",
        "exec",
        "timeout",
        "nice",
        "stdbuf",
        "time",
        "xargs",
    }
)

# Shell interpreters that run an arbitrary script passed to ``-c``. The script
# is not a separate shell segment, so it is inspected recursively.
_SHELL_PROGRAMS = frozenset({"ash", "bash", "dash", "ksh", "sh", "zsh"})

# Regex for a leading variable assignment such as ``FOO=1`` or ``PATH=/bin``.
_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

# Targets that discard output rather than write a real file.
_SPECIAL_WRITE_TARGETS = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr"})

# Options that consume the following word, per wrapper program.  Shared by
# the effective-command resolver and ``_program_and_args`` so both agree on
# where the real command starts.
VALUE_OPTS = {
    "sudo": {"-u", "--user", "-g", "--group", "-p", "--prompt"},
    "doas": {"-u", "--user", "-g", "--group", "-p", "--prompt"},
    "env": {"-u", "--unset", "-C", "--chdir"},
    "exec": {"-a"},
    "timeout": {"-s", "--signal", "-k", "--kill-after"},
    "nice": {"-n", "--adjustment"},
    "stdbuf": {"-i", "--input", "-o", "--output", "-e", "--error"},
    "time": {"-f", "--format", "-o", "--output"},
    "xargs": {
        "-I",
        "--replace",
        "-L",
        "--max-lines",
        "-l",
        "-P",
        "--max-procs",
        "-s",
        "--max-chars",
        "-n",
        "--max-args",
        "-d",
        "--delimiter",
        "-E",
        "--eof",
        "-a",
        "--arg-file",
    },
}


def _normalize_command(command: str) -> str:
    """Normalize a command so that it can be matched.

    The command is lower-cased, runs of whitespace are collapsed into a
    single space, the quotes around the whole command are removed and every
    spelling of the HOME variable (``$HOME``, ``${HOME}``, ``"$HOME"``,
    ``'$HOME'``, ``$home``, ``${home}``) is canonicalised to the single
    token ``$home``.
    """
    if not command:
        return ""
    cmd = command.strip()
    # Strip surrounding quotes (single/double) of whole command
    while len(cmd) >= 2 and ((cmd[0] == cmd[-1]) and cmd[0] in ('"', "'")):
        cmd = cmd[1:-1].strip()
    cmd = cmd.lower()
    # Canonicalize every spelling of the HOME variable to "$home".
    cmd = _HOME_VAR_RE.sub("$home", cmd)
    # Collapse runs of whitespace to single space
    cmd = re.sub(r'\s+', ' ', cmd)
    return cmd


def _skip_backtick(segment: str, start: int) -> int:
    """Return the index just past the backtick pair starting at ``start``."""
    n = len(segment)
    i = start + 1
    while i < n:
        if segment[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if segment[i] == "`":
            return i + 1
        i += 1
    return n


# Characters that immediately follow ``$`` and introduce a simple parameter
# expansion (``$?``, ``$#``, ``$``/``$$``, ``$!``, ``$@``, ``$*``, ``$-``).
_SIMPLE_EXPANSION_SPECIALS = frozenset("?*#-$!@")


def _skip_paren_group(segment: str, open_index: int) -> int:
    """Return the index just past the ``(...)`` group starting at ``open_index``.

    Nested parentheses, quotes and nested expansions are skipped so that
    whitespace or separators inside the group are not treated as syntax.
    """
    n = len(segment)
    depth = 0
    i = open_index
    while i < n:
        c = segment[i]
        if c == "'":
            end = segment.find("'", i + 1)
            i = n if end == -1 else end + 1
            continue
        if c == '"':
            i = _scan_double_quoted(segment, i)[0]
            continue
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        if c == "$" and i + 1 < n and segment[i + 1] == "(":
            i = _skip_shell_expansion(segment, i)
            continue
        if c == "`":
            i = _skip_backtick(segment, i)
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _skip_brace_group(segment: str, open_index: int) -> int:
    """Return the index just past the ``${...}`` group starting at ``open_index``."""
    n = len(segment)
    depth = 0
    i = open_index
    while i < n:
        c = segment[i]
        if c == "'":
            end = segment.find("'", i + 1)
            i = n if end == -1 else end + 1
            continue
        if c == '"':
            i = _scan_double_quoted(segment, i)[0]
            continue
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        if c == "$" and i + 1 < n and segment[i + 1] in "({":
            i = _skip_shell_expansion(segment, i)
            continue
        if c == "`":
            i = _skip_backtick(segment, i)
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _skip_shell_expansion(segment: str, start: int) -> int:
    """Return the index just past the expansion starting at ``start`` (a ``$``).

    Handles ``$(...)``/``$((...))``, ``${...}`` and simple parameters
    (``$name``, ``$1``, ``$?``, ...).  A ``$`` that does not start an
    expansion returns ``start + 1``.
    """
    n = len(segment)
    j = start + 1
    if j >= n:
        return start + 1
    c = segment[j]
    if c == "(":
        return _skip_paren_group(segment, j)
    if c == "{":
        return _skip_brace_group(segment, j)
    if c.isdigit() or c.isalpha() or c == "_" or c in _SIMPLE_EXPANSION_SPECIALS:
        k = j + 1
        if c.isdigit():
            while k < n and segment[k].isdigit():
                k += 1
        elif c.isalpha() or c == "_":
            while k < n and (segment[k].isalnum() or segment[k] == "_"):
                k += 1
        else:
            k = j + 1
        return k
    return start + 1


def _scan_double_quoted(segment: str, start: int) -> tuple[int, str, bool]:
    """Scan a double-quoted string starting at the opening quote.

    Returns ``(index_after_closing_quote, text_without_quotes, expands)``.
    Expansions inside double quotes still count as expansions, but their text
    (including whitespace) is preserved so callers can inspect it.
    """
    n = len(segment)
    i = start + 1
    buf: list[str] = []
    expands = False
    while i < n:
        c = segment[i]
        if c == "\\" and i + 1 < n:
            nxt = segment[i + 1]
            if nxt in '$`"\\\n':
                if nxt != "\n":
                    buf.append(nxt)
                i += 2
                continue
            buf.append(c)
            i += 1
            continue
        if c == '"':
            return i + 1, "".join(buf), expands
        if c == "$":
            end = _skip_shell_expansion(segment, i)
            if end > i + 1:
                buf.append(segment[i:end])
                expands = True
                i = end
                continue
            buf.append(c)
            i += 1
            continue
        if c == "`":
            end = _skip_backtick(segment, i)
            buf.append(segment[i:end])
            expands = True
            i = end
            continue
        buf.append(c)
        i += 1
    return n, "".join(buf), expands


def _shell_word_objects(segment: str) -> list[tuple[str, bool]]:
    """Split a command segment into ``(word, expands)`` shell words.

    Quotes are removed from the word text (as ``shlex.split`` does) while
    expansions are preserved.  Unlike ``shlex.split``, whitespace inside
    ``$(...)``, backticks, ``${...}`` and ``$((...))`` does not split the
    word, because those constructs are a single shell word.  ``expands`` is
    True when the word contains a command substitution, backtick, parameter
    expansion or ``$((...))`` that can alter its value at execution time.
    """
    words: list[tuple[str, bool]] = []
    buf: list[str] = []
    expands = False

    def flush() -> None:
        nonlocal buf, expands
        if buf or expands:
            words.append(("".join(buf), expands))
            buf = []
            expands = False

    i = 0
    n = len(segment)
    while i < n:
        c = segment[i]
        if c.isspace():
            flush()
            i += 1
            continue
        if c == "'":
            end = segment.find("'", i + 1)
            if end == -1:
                buf.append(c)
                i += 1
                continue
            buf.append(segment[i + 1 : end])
            i = end + 1
            continue
        if c == '"':
            end, text, word_expands = _scan_double_quoted(segment, i)
            buf.append(text)
            expands = expands or word_expands
            i = end
            continue
        if c == "`":
            end = _skip_backtick(segment, i)
            buf.append(segment[i:end])
            expands = True
            i = end
            continue
        if c == "$":
            end = _skip_shell_expansion(segment, i)
            if end > i + 1:
                buf.append(segment[i:end])
                expands = True
                i = end
                continue
            buf.append(c)
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            # A backslash escapes the next character, so it does not separate
            # words and does not introduce an expansion.  A backslash-newline
            # is a line continuation and contributes nothing to the word.
            if segment[i + 1] == "\n":
                i += 2
                continue
            buf.append(segment[i + 1])
            i += 2
            continue
        buf.append(c)
        i += 1
    flush()
    return words


def _shell_tokens(segment: str) -> list[str]:
    """Split a segment into shell words.

    Unlike ``shlex.split`` this keeps ``$(...)``, backticks, ``${...}`` and
    ``$((...))`` together, so whitespace inside an expansion is not treated
    as a word separator.  Quotes are removed from the returned words.
    """
    return [text for text, _ in _shell_word_objects(segment)]


def _skip_wrapper_options(words: list[str], i: int) -> int:
    """Return the index of the first word after a wrapper's options.

    ``i`` points at the wrapper program itself; the returned index points at
    the first non-option word (the command or the next wrapper).
    """
    base = os.path.basename(words[i]).lower()
    i += 1
    value_opts = VALUE_OPTS.get(base, set())
    short_value_opts = {
        opt[1]
        for opt in value_opts
        if opt.startswith("-") and not opt.startswith("--") and len(opt) == 2
    }
    duration_skipped = False
    while i < len(words):
        token = words[i]
        if token == "--":
            i += 1
            if base == "timeout" and i < len(words):
                # ``timeout -- 10 <command>``: -- ends the options, but the
                # DURATION operand still follows it.
                i += 1
                duration_skipped = True
            break
        if base == "env" and _ASSIGNMENT_RE.match(token):
            i += 1
            continue
        if token.startswith("--"):
            if token in value_opts:
                i += 2
                continue
            i += 1
            continue
        if token.startswith("-") and token != "-":
            if token in value_opts:
                i += 2
                continue
            consumed_next = False
            for pos, ch in enumerate(token[1:]):
                if ch in short_value_opts:
                    # Value-taking letter: at the end of the cluster its value
                    # is the next token, otherwise the rest of this token is
                    # the attached value.
                    consumed_next = pos == len(token) - 2
                    break
            i += 2 if consumed_next else 1
            continue
        break
    if base == "timeout" and not duration_skipped and i < len(words):
        # The first non-option token of ``timeout`` is its DURATION operand
        # (``10``, ``5s``, ...); the command follows it.
        i += 1
    return i


# Builtins that take assignments/options but do not execute the words that
# follow them.  They are still skipped conservatively so that a command word
# hidden after them (e.g. ``export FOO=bar rm -rf /``) is not mistaken for
# the arguments of the builtin.
_PREFIX_ASSIGNMENT_KEYWORDS = frozenset(
    {"export", "local", "declare", "readonly", "alias"}
)


def _skip_prefix_keyword(words: list[str], i: int) -> int:
    """Return the index of the first command-like word after a prefix builtin."""
    i += 1
    while i < len(words):
        token = words[i]
        if token == "--":
            i += 1
            continue
        if token.startswith("-"):
            i += 1
            continue
        if _ASSIGNMENT_RE.match(token):
            i += 1
            continue
        break
    return i


def _effective_command_index(words: list[str]) -> int | None:
    """Return the index of the word that is executed as the command.

    Leading variable assignments (``FOO=bar``) and wrapper/prefix builtins
    (``sudo``, ``env``, ``command``, ``export``, ...) are skipped so that the
    real program is reported.  Returns None when the segment contains no
    command word (only assignments/prefix builtins).
    """
    i = 0
    last_keyword: int | None = None
    while i < len(words):
        word = words[i]
        if _ASSIGNMENT_RE.match(word):
            i += 1
            continue
        base = os.path.basename(word).lower()
        if base in _WRAPPER_PROGRAMS:
            last_keyword = i
            i = _skip_wrapper_options(words, i)
            continue
        if base in _PREFIX_ASSIGNMENT_KEYWORDS:
            last_keyword = i
            i = _skip_prefix_keyword(words, i)
            continue
        break
    if i < len(words):
        return i
    return last_keyword


def _skip_shell_construct(segment: str, start: int) -> int:
    """Return the index just past the shell construct starting at ``start``.

    Handles a quoted string, a backtick substitution, a ``$(...)``/``${...}``
    expansion or a ``<(...)``/``>(...)`` process substitution.
    """
    c = segment[start]
    if c == "'":
        end = segment.find("'", start + 1)
        return len(segment) if end == -1 else end + 1
    if c == '"':
        return _scan_double_quoted(segment, start)[0]
    if c == "`":
        return _skip_backtick(segment, start)
    if c == "$" and start + 1 < len(segment) and segment[start + 1] in "({":
        return _skip_shell_expansion(segment, start)
    return start + 1


def _split_command_segments(command: str) -> list[str]:
    """Split a command into segments on the shell separators ``;``, ``&&``,
    ``||``, ``|``, ``&`` (background) and newlines.

    Separators inside quotes, ``$(...)``, backticks, ``${...}`` and process
    substitutions are not separators: the shell treats those as part of a
    single word/command, and the substitution text is inspected separately.
    Splitting there would hide a dangerous command behind an unrelated token.
    """
    if not command:
        return []
    segments: list[str] = []
    start = 0
    i = 0
    n = len(command)
    while i < n:
        c = command[i]
        if c in ("'", '"', "`", "$"):
            if c == "$" and i + 1 < n and command[i + 1] not in "({":
                i += 1
                continue
            if c == "$" and i + 1 < n and command[i + 1] == "(":
                i = _skip_paren_group(command, i + 1)
                continue
            if c == "$" and i + 1 < n and command[i + 1] == "{":
                i = _skip_brace_group(command, i + 1)
                continue
            i = _skip_shell_construct(command, i)
            continue
        if c in "<>" and i + 1 < n and command[i + 1] == "(":
            i = _skip_paren_group(command, i + 1)
            continue
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        if command.startswith("&&", i) or command.startswith("||", i):
            segments.append(command[start:i])
            i += 2
            start = i
            continue
        if c == ";":
            segments.append(command[start:i])
            i += 1
            start = i
            continue
        if c == "&" and not (i > 0 and command[i - 1] == ">"):
            segments.append(command[start:i])
            i += 1
            start = i
            continue
        if c == "|" and not (i > 0 and command[i - 1] == ">"):
            segments.append(command[start:i])
            i += 1
            start = i
            continue
        if c in ("\n", "\r"):
            segments.append(command[start:i])
            i += 1
            start = i
            continue
        i += 1
    segments.append(command[start:])
    return [s for s in segments if s.strip()]


def _get_program_basename(segment: str) -> str | None:
    """Get basename of the effective command in a segment.

    Leading assignments and wrapper/prefix builtins are skipped so that the
    real program that runs is reported (e.g. ``x=1 sudo rm ...`` -> ``rm``).
    Returns None when the segment has no command word.
    """
    words = _shell_tokens(segment.strip())
    if not words:
        return None
    index = _effective_command_index(words)
    if index is None:
        return None
    return os.path.basename(words[index])


def _program_and_args(segment: str) -> tuple[str, list[str]] | None:
    """Split a segment into the effective program and its argument tokens.

    Leading variable assignments (``FOO=1``) and wrapper program names
    (``sudo``, ``env``, ``nohup``, ...) are skipped so that the real program
    that runs is reported, together with the remaining argument tokens.
    Wrapper option flags are skipped too, including the values of options
    that take one (attached as in ``-n10``/``--adjustment=10`` or separate
    as in ``-n 10``). For ``timeout`` the DURATION operand that precedes
    the real command is skipped as well, so ``timeout 10 rm ...`` resolves
    to ``rm``. Short option clusters are handled cluster-aware: a
    value-taking letter at the end of a cluster (``xargs -rn 1 ...``)
    consumes the next token, while one followed by more characters
    (``xargs -n1 ...``) carries its value attached in the same token.

    Assignments/prefix builtins such as ``export``/``local``/``declare``/
    ``readonly``/``alias`` are skipped as well, so ``export FOO=bar rm -rf /``
    is inspected as ``rm -rf /``.  The tokenizer keeps ``$(...)``, backticks,
    ``${...}`` and quotes intact, so an assignment value containing spaces
    (e.g. ``x=$(echo rm) rm -rf /``) is not split into fake words.
    """
    words = _shell_tokens(segment.strip())
    if not words:
        return None
    index = _effective_command_index(words)
    if index is None:
        return None
    return os.path.basename(words[index]).lower(), words[index + 1 :]


def _is_short_flag_cluster(token: str) -> bool:
    """Report whether a token is a short-flag cluster such as ``-rf``.

    A cluster starts with a single ``-`` (not ``--``) and is followed by at
    least one letter.
    """
    if len(token) < 2 or not token.startswith("-") or token.startswith("--"):
        return False
    return any(ch.isalpha() for ch in token[1:])


def _short_cluster_has(token: str, letters: str) -> bool:
    """Report whether a short-flag cluster contains any of the given letters."""
    if not _is_short_flag_cluster(token):
        return False
    return any(ch in letters for ch in token[1:])


def _is_dangerous_rm(args: list[str], workspace: Path) -> bool:
    """Report whether an ``rm`` invocation deletes something outside the workspace.

    Every target is denied when it contains a shell expansion (``$`` or a
    backtick) that cannot be resolved statically, or when it resolves outside
    of the workspace.  Deleting even a single file outside the workspace is
    just as destructive as a recursive ``rm -rf``, so the old
    recursive-and-forced-only rule is replaced by a check on every target.
    """
    targets: list[str] = []
    options_done = False
    for token in args:
        if options_done:
            targets.append(token)
            continue
        if token == "--":
            options_done = True
            continue
        # Options never take a value in ``rm`` (long options such as
        # ``--interactive=once`` carry it attached), so anything starting with
        # ``-`` is an option and not a target.
        if token.startswith("-"):
            continue
        targets.append(token)
    for target in targets:
        if "$" in target or "`" in target:
            return True
        if not _target_inside_workspace(target, workspace):
            return True
    return False


def _is_dangerous_chmod(args: list[str], workspace: Path) -> bool:
    """Report whether a recursive ``chmod`` targets outside the workspace."""
    recursive = False
    targets: list[str] = []
    options_done = False
    for token in args:
        if options_done:
            targets.append(token)
            continue
        if token == "--":
            options_done = True
            continue
        if token == "--recursive":
            recursive = True
            continue
        if token.startswith("--"):
            continue
        if token.startswith("-"):
            if _short_cluster_has(token, "rR"):
                recursive = True
            continue
        targets.append(token)
    if recursive:
        for target in targets:
            if "$" in target or "`" in target:
                return True
            if not _target_inside_workspace(target, workspace):
                return True
    return False


def _is_destructive_find(args: list[str]) -> bool:
    """Report whether a ``find`` invocation uses a destructive action.

    The actions ``-delete``, ``-exec``, ``-execdir``, ``-ok`` and ``-okdir``
    can delete files or run arbitrary commands, potentially outside the
    workspace. Scanning stops at a ``--`` terminator, so a read-only ``find``
    (e.g. ``find . -name '*.py'``) stays allowed.
    """
    destructive = {"-delete", "-exec", "-execdir", "-ok", "-okdir"}
    for token in args:
        if token == "--":
            break
        if token in destructive:
            return True
    return False


def _is_dangerous_cd(args: list[str], workspace: Path) -> bool:
    """Report whether a ``cd`` leaves the workspace or cannot be resolved.

    ``cd`` changes the working directory for the rest of the command, so a
    relative redirection after ``cd /`` escapes the workspace even though the
    target itself looks relative. Only a ``cd`` to a path that statically
    resolves inside the workspace is allowed. A bare ``cd`` (which targets
    ``$HOME``), ``cd -``, and a target that still contains a shell expansion
    (``$`` or a backtick) are denied because they cannot be resolved statically.
    """
    target: str | None = None
    for token in args:
        if token == "--":
            continue
        if token.startswith("-") and token != "-":
            continue
        target = token
        break
    if target is None or target == "-":
        return True
    resolved = target.strip().strip("\"'")
    if not resolved:
        return True
    if "$" in resolved or "`" in resolved:
        return True
    return not _target_inside_workspace(resolved, workspace)


def _shell_script_argument(segment: str) -> str | None:
    """Return the script of a ``shell -c <script>`` segment, or ``None``.

    A shell invoked with ``-c`` runs the next argument as a command. That text
    is not a separate shell segment, so it has to be inspected recursively with
    the same rules as the command itself. Both ``-c script`` and a combined
    short cluster such as ``-lc script`` are recognised; a trailing ``-c`` with
    no script yields an empty string (nothing runs).
    """
    parsed = _program_and_args(segment)
    if parsed is None:
        return None
    name, args = parsed
    if name not in _SHELL_PROGRAMS:
        return None
    for index, token in enumerate(args):
        if token == "--":
            break
        if token == "-c":
            return args[index + 1] if index + 1 < len(args) else ""
        if _is_short_flag_cluster(token) and "c" in token[1:]:
            return args[index + 1] if index + 1 < len(args) else ""
    return None


def _interpreter_kind(name: str) -> str | None:
    """Return the kind of a known interpreter program, or ``None``.

    Only a focused set is recognised: ``python``/``python3``/``python3.x``,
    ``perl``, ``ruby``, ``node``/``nodejs``, ``php`` and
    ``lua``/``lua5.x`` (the trailing version digits are matched loosely).
    """
    if re.fullmatch(r"python\d*(?:\.\d+)*", name):
        return "python"
    if re.fullmatch(r"lua\d*(?:\.\d+)*", name):
        return "lua"
    if name in {"node", "nodejs"}:
        return "node"
    if name in {"perl", "ruby", "php"}:
        return name
    return None


def _has_inline_code_flag(name: str, args: list[str]) -> bool:
    """Report whether an interpreter invocation runs inline code.

    Flags that execute code passed on the command line are denied outright
    (like ``eval``/``source``), because the code is not a separate shell
    segment that could be checked: ``python`` ``-c``, ``perl``/``ruby``/
    ``lua`` ``-e`` (perl also ``-E``), ``node`` ``-e``/``--eval``/``-p``/
    ``--print`` and ``php`` ``-r``. Clustered single-dash flags count too
    (``python3 -uc '...'``, ``perl -ne '...'``). Options before the script
    file are scanned, including the separate or attached values of options
    that take one; scanning stops at the script file itself (or at the
    module named by ``python -m <module>``), so benign uses such as
    ``python3 script.py`` and ``python3 -m pytest`` stay allowed. The
    documented alternative for inline code is ``write_file`` plus running
    the written script file.
    """
    kind = _interpreter_kind(name)
    if kind is None:
        return False
    inline_letters = {
        "python": "c",
        "perl": "eE",
        "ruby": "e",
        "lua": "e",
        "node": "ep",
        "php": "r",
    }[kind]
    # Short options that take a value (separate token, or the rest of the
    # cluster when a letter is followed by more characters).
    value_letters = {
        "python": "mWX",
        "perl": "IMm",
        "ruby": "Ir",
        "lua": "l",
        "node": "r",
        "php": "cd",
    }[kind]
    # Long options that take a separate value token.
    long_value_opts = {
        "python": set(),
        "perl": set(),
        "ruby": {"--require", "--load-path", "--encoding"},
        "lua": set(),
        "node": {
            "--require",
            "--import",
            "--input-type",
            "--loader",
            "--experimental-loader",
            "--conditions",
        },
        "php": {"--define", "--ini"},
    }[kind]
    i = 0
    while i < len(args):
        token = args[i]
        if token == "--":
            break
        if token.startswith("--"):
            key = token.split("=", 1)[0]
            if kind == "node" and key in {"--eval", "--print"}:
                return True
            if "=" not in token and key in long_value_opts:
                i += 2
                continue
            i += 1
            continue
        if token.startswith("-") and token != "-":
            letters = token[1:]
            consumed_next = False
            stop_after = False
            for pos, ch in enumerate(letters):
                if ch in inline_letters:
                    return True
                if ch in value_letters:
                    if pos == len(letters) - 1:
                        consumed_next = True
                    # ``python -m <module>``: everything after the module
                    # name is an argument to that module, not to python.
                    stop_after = kind == "python" and ch == "m"
                    break
                if kind == "php" and ch == "f":
                    # ``php -f <file>``: the file is the script.
                    if pos == len(letters) - 1:
                        consumed_next = True
                    stop_after = True
                    break
            i += 2 if consumed_next else 1
            if stop_after:
                break
            continue
        # The first non-option token is the script file; flags after it
        # belong to the script, not to the interpreter.
        break
    return False


def _append_substitution(substitutions: list[str], text: str) -> None:
    if text.strip():
        substitutions.append(text)


def _extract_double_quoted_substitutions(
    command: str, start: int, substitutions: list[str]
) -> int:
    """Extract substitutions inside a double-quoted string starting at ``start``.

    Returns the index just past the closing quote.  Substitutions inside
    double quotes execute, so they are collected; single quotes are skipped
    wholesale by the caller because their text is literal.
    """
    i = start + 1
    n = len(command)
    while i < n:
        c = command[i]
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        if c == '"':
            return i + 1
        if c == "$" and i + 1 < n and command[i + 1] == "(":
            end = _skip_paren_group(command, i + 1)
            _append_substitution(substitutions, command[i + 2 : end - 1])
            i = end
            continue
        if c == "`":
            end = _skip_backtick(command, i)
            _append_substitution(substitutions, command[i + 1 : end - 1])
            i = end
            continue
        if c in "<>" and i + 1 < n and command[i + 1] == "(":
            end = _skip_paren_group(command, i + 1)
            _append_substitution(substitutions, command[i + 2 : end - 1])
            i = end
            continue
        i += 1
    return n


def _extract_command_substitutions(command: str) -> list[str]:
    """Return the text of every ``$(...)``, backtick and ``<(...)/>(...)`` substitution.

    The shell runs the substituted text, so it has to be checked with the
    very same rules as the command itself.  Quotes are respected: text inside
    single quotes is literal and contains no substitution, while double
    quoted and unquoted substitutions are collected.  Matching parens nest
    and skip quotes, so a ``)`` inside a quoted string does not end the
    substitution early.
    """
    substitutions: list[str] = []
    index = 0
    length = len(command)
    while index < length:
        char = command[index]
        if char == "'":
            index = _skip_shell_construct(command, index)
            continue
        if char == '"':
            index = _extract_double_quoted_substitutions(
                command, index, substitutions
            )
            continue
        if char == "`":
            end = _skip_backtick(command, index)
            _append_substitution(substitutions, command[index + 1 : end - 1])
            index = end
            continue
        if char == "$" and index + 1 < length and command[index + 1] == "(":
            end = _skip_paren_group(command, index + 1)
            _append_substitution(substitutions, command[index + 2 : end - 1])
            index = end
            continue
        if char in "<>" and index + 1 < length and command[index + 1] == "(":
            end = _skip_paren_group(command, index + 1)
            _append_substitution(substitutions, command[index + 2 : end - 1])
            index = end
            continue
        index += 1
    return substitutions


def _expand_home(target: str) -> str:
    """Expand ``~`` and the HOME variable of a redirection target."""
    home = os.path.expanduser("~")
    return os.path.expanduser(_HOME_VAR_RE.sub(home, target))


def _target_inside_workspace(target: str, workspace: Path) -> bool:
    """Resolve a redirection target and report whether it stays in the workspace.

    An absolute target is resolved as it is, a relative one against the
    workspace.
    """
    base = workspace.resolve()
    path = Path(_expand_home(target))
    resolved = path if path.is_absolute() else base / path
    try:
        resolved.resolve().relative_to(base)
    except ValueError:
        return False
    return True


def _redirects_outside_workspace(segment: str, workspace: Path) -> bool:
    """Report whether a segment redirects output outside of the workspace."""
    for match in _REDIRECT_RE.finditer(segment):
        op = match.group("op")
        target = match.group(2).strip().strip("\"'")
        if not target:
            continue
        # /dev/null, /dev/stdout and /dev/stderr discard output rather than
        # write a real file, so they are never a policy violation.
        if target in _SPECIAL_WRITE_TARGETS:
            continue
        # For >& (combined stdout+stderr redirect), a target that is all digits
        # or "-" denotes fd duplication (>&2, 2>&1) or close (>&-), not a file
        # write. These are always allowed.
        if op == ">&" and (target.isdigit() or target == "-"):
            continue
        # A target that still contains a shell expansion cannot be resolved
        # statically: the shell expands it before opening the file.
        if "$" in target or "`" in target:
            return True
        if not _target_inside_workspace(target, workspace):
            return True
    return False


# Programs that write to path arguments rather than via shell redirections.
_WRITE_PATH_PROGRAMS = frozenset({"tee", "cp", "mv", "install"})

# Destructive or path-writing programs that ``xargs`` may run with arguments
# read from stdin. Because xargs builds its argument list from stdin, the
# visible command line carries no targets, so the rm/chmod token checks cannot
# catch ``xargs rm`` etc. Deny xargs whenever its effective command (the
# program after xargs options, as returned by _program_and_args) is one of
# these. Benign wrapped commands such as ``xargs grep`` or ``xargs pytest``
# stay allowed.
_XARGS_DESTRUCTIVE_PROGRAMS = frozenset(
    {
        "chmod",
        "cp",
        "dd",
        "eval",
        "fdisk",
        "halt",
        "init",
        "install",
        "mkfs",
        "mv",
        "parted",
        "poweroff",
        "reboot",
        "rm",
        "shutdown",
        "source",
        "tee",
        "truncate",
    }
)


def _git_subcommand(args: list[str]) -> str | None:
    """Return the git subcommand, skipping global options that take a value."""
    VALUE_OPTS = {"-c", "-C", "--git-dir", "--work-tree", "--namespace",
                  "--exec-path"}
    i = 0
    while i < len(args):
        t = args[i]
        if t == "--":
            i += 1
            continue
        if t.startswith("--"):
            if "=" in t:
                i += 1
                continue
            if t in VALUE_OPTS:
                i += 2
                continue
            i += 1
            continue
        if t.startswith("-"):
            if t in VALUE_OPTS or t in ("-C", "-c"):
                i += 2
                continue
            i += 1
            continue
        return t
    return None


def _is_force_push(segment: str, normalized: str) -> bool:
    """Report whether a segment is a git force push."""
    parsed = _program_and_args(segment)
    if parsed is None:
        return False
    name, args = parsed
    if name != "git":
        return False
    sub = _git_subcommand(args)
    if sub != "push":
        return False
    push_args = args
    # find push args after subcommand? use all args; flags may appear anywhere
    # Covers --force, --force-with-lease and --force-with-lease=<ref>.
    if any(a.lower().startswith("--force") for a in push_args):
        return True
    if any(a.lower() == "-f" for a in push_args):
        return True
    # A "+" refspec forces the update on the remote
    return any(a.startswith("+") or ":+" in a for a in push_args)


def _copy_path_arguments(name: str, args: list[str]) -> tuple[list[str], list[str]]:
    """Split ``cp``/``mv``/``install`` arguments into operands and target dirs.

    Option tokens are skipped, including the values of options that take
    one: long options in ``--opt=value`` or separate-token form
    (``--target-directory``, ``--suffix``, and for ``install`` also
    ``--mode``/``--owner``/``--group``) and short options in clusters, where
    a value-taking letter (``t`` for ``-t``/``--target-directory``, plus
    ``S`` and, for ``install``, ``m``/``o``/``g``) either carries its value
    attached as the rest of the token (``-t/tmp``, ``-t=/tmp``) or takes
    the next token. The value of ``-t``/``--target-directory`` is collected
    as a target directory: it IS a destination, not a mere option value.
    The ``--`` terminator makes every following token an operand.
    """
    short_value_opts = {
        "cp": {"S"},
        "mv": {"S"},
        "install": {"S", "m", "o", "g"},
    }.get(name, set())
    long_value_opts = {
        "cp": {"--suffix"},
        "mv": {"--suffix"},
        "install": {"--suffix", "--mode", "--owner", "--group"},
    }.get(name, set())
    operands: list[str] = []
    target_dirs: list[str] = []
    options_done = False
    i = 0
    while i < len(args):
        token = args[i]
        if options_done:
            operands.append(token)
            i += 1
            continue
        if token == "--":
            options_done = True
            i += 1
            continue
        if token.startswith("--"):
            if "=" in token:
                key, value = token.split("=", 1)
                if key == "--target-directory" and value:
                    target_dirs.append(value)
                i += 1
                continue
            if token == "--target-directory":
                if i + 1 < len(args):
                    target_dirs.append(args[i + 1])
                    i += 2
                else:
                    i += 1
                continue
            if token in long_value_opts:
                i += 2
                continue
            i += 1
            continue
        if token.startswith("-") and token != "-":
            letters = token[1:]
            consumed_next = False
            for pos, ch in enumerate(letters):
                if ch == "t":
                    if pos < len(letters) - 1:
                        attached = letters[pos + 1 :]
                        if attached.startswith("="):
                            attached = attached[1:]
                        if attached:
                            target_dirs.append(attached)
                    elif i + 1 < len(args):
                        target_dirs.append(args[i + 1])
                        consumed_next = True
                    break
                if ch in short_value_opts:
                    # At the end of the cluster the value is the next token;
                    # otherwise the rest of this token is the attached value.
                    consumed_next = pos == len(letters) - 1
                    break
            i += 2 if consumed_next else 1
            continue
        operands.append(token)
        i += 1
    return operands, target_dirs


def _writes_outside_workspace(segment: str, workspace: Path) -> bool:
    """Report whether a segment writes to a path argument outside the workspace.

    This catches programs that write files through arguments rather than shell
    redirections (e.g. ``tee``). Non-option tokens are treated as path
    arguments; a path outside the workspace or one that still contains a shell
    expansion (``$`` or a backtick) is denied. A program with no path argument
    is allowed.

    For ``cp``/``install`` only the destination is validated: the
    ``-t``/``--target-directory`` value when one is given, otherwise the
    last operand (sources are only read). For ``mv`` every operand is
    validated (``target_dirs + operands``), because sources are deleted
    too as well as written to the destination.
    """
    parsed = _program_and_args(segment)
    if parsed is None:
        return False
    name, args = parsed
    if name not in _WRITE_PATH_PROGRAMS:
        return False
    if name in {"cp", "mv", "install"}:
        operands, target_dirs = _copy_path_arguments(name, args)
        if name == "mv":
            targets = target_dirs + operands
        elif target_dirs:
            targets = target_dirs
        else:
            targets = operands[-1:]
    else:
        targets = [token for token in args if not token.startswith("-")]
    for token in targets:
        target = token.strip().strip("\"'")
        if not target:
            continue
        if target in _SPECIAL_WRITE_TARGETS:
            continue
        if "$" in target or "`" in target:
            return True
        if not _target_inside_workspace(target, workspace):
            return True
    return False


def _command_position_has_expansion(segment: str) -> bool:
    """Report whether the effective command can be altered by shell expansion.

    The command word is found by skipping leading variable assignments and
    wrapper/prefix builtins (with their options).  If that word contains an
    unquoted command substitution, backtick or parameter expansion it can be
    replaced by another program, so the segment is rejected outright.

    Note that an assignment value may contain expansion (``x=$(echo ok) ls``)
    without changing which program runs: only the effective command word is
    inspected here.  Assignments whose value contains expansion are still
    skipped as a whole by the tokenizer, so they cannot fake the command word.
    """
    stripped = segment.strip()
    if not stripped:
        return False
    # IFS-based word splitting can reassemble a command name from fragments.
    if re.search(r"\$\{?ifs\}?", stripped, re.IGNORECASE):
        return True
    words = _shell_word_objects(stripped)
    if not words:
        return False
    index = _effective_command_index([text for text, _ in words])
    if index is None:
        return False
    return words[index][1]


def _xargs_target(segment: str) -> tuple[str, list[str]] | None:
    """Return the command that an ``xargs`` in the prefix would execute.

    ``xargs`` runs a command read from stdin, so the visible command line
    carries no targets.  Deny when that command is destructive or
    ``mkfs.*`` even when xargs has no visible operands.  Returns None when
    there is no xargs in the prefix chain or xargs has no command word.
    """
    words = _shell_tokens(segment.strip())
    i = 0
    while i < len(words):
        word = words[i]
        if _ASSIGNMENT_RE.match(word):
            i += 1
            continue
        base = os.path.basename(word).lower()
        if base == "xargs":
            command_index = _skip_wrapper_options(words, i)
            if command_index >= len(words):
                return None
            return os.path.basename(words[command_index]).lower(), words[
                command_index + 1 :
            ]
        if base in _WRAPPER_PROGRAMS:
            i = _skip_wrapper_options(words, i)
            continue
        if base in _PREFIX_ASSIGNMENT_KEYWORDS:
            i = _skip_prefix_keyword(words, i)
            continue
        return None
    return None


def _is_dangerous_segment(segment: str, workspace: Path) -> bool:
    """Report whether a single command segment violates the command policy."""
    if _command_position_has_expansion(segment):
        return True
    normalized = _normalize_command(segment)
    if not normalized:
        return False

    # DENY by PROGRAM NAME (first token)
    program = _get_program_basename(segment)
    if program:
        program = program.lower()
        if program in DENIED_PROGRAMS or program.startswith("mkfs."):
            return True

    # DENY by PATTERN
    if any(denied.lower() in normalized for denied in DENIED_COMMANDS):
        return True

    # DENY dangerous rm/chmod (token-aware, not substring-based). Works even
    # behind wrapper programs such as sudo/env and inside substitutions.
    # Also check the resolved program name against DENIED_PROGRAMS and mkfs.*
    parsed = _program_and_args(segment)
    if parsed is not None:
        name, args = parsed
        if name in DENIED_PROGRAMS or name.startswith("mkfs."):
            return True
        if name == "rm" and _is_dangerous_rm(args, workspace):
            return True
        if name == "chmod" and _is_dangerous_chmod(args, workspace):
            return True
        if name == "cd" and _is_dangerous_cd(args, workspace):
            return True
        if _has_inline_code_flag(name, args):
            return True
        # find: destructive actions delete files or run commands outside the
        # workspace. Read-only find (e.g. ``find . -name '*.py'``) is allowed.
        if name == "find" and _is_destructive_find(args):
            return True
        # xargs: it runs an effective command read from stdin, so the visible
        # command line carries no targets. Deny when that command is
        # destructive or path-writing, even when xargs has no visible operands.
        xargs_target = _xargs_target(segment)
        if xargs_target is not None:
            xargs_name, _xargs_args = xargs_target
            if xargs_name in _XARGS_DESTRUCTIVE_PROGRAMS or xargs_name.startswith(
                "mkfs."
            ):
                return True

    # DENY a force push
    if _is_force_push(segment, normalized):
        return True

    # DENY a redirection or a file-writing argument that escapes the workspace
    if _redirects_outside_workspace(segment, workspace):
        return True
    return bool(_writes_outside_workspace(segment, workspace))


def _text_is_denied(text: str, workspace: Path, depth: int) -> bool:
    """Check a command - or the text of a command substitution - against the policy."""
    normalized = _normalize_command(text)
    # The whole text is checked against the pattern list as well, so that a
    # denied pattern cannot hide in an unusual position (inside quotes, in
    # the middle of a pipeline, ...).
    if any(denied.lower() in normalized for denied in DENIED_COMMANDS):
        return True
    # Every segment of the text is checked on its own.
    for segment in _split_command_segments(text):
        if _is_dangerous_segment(segment, workspace):
            return True
        # A shell invoked with ``-c`` runs its script argument, which is not a
        # separate segment: inspect it recursively with the same rules.
        script = _shell_script_argument(segment)
        if script is not None and script.strip():
            if depth >= _MAX_SUBSTITUTION_DEPTH:
                # Fail closed: this script would not be inspected.
                return True
            if _text_is_denied(script, workspace, depth + 1):
                return True
    # The shell runs the substituted text, so it is checked as well.
    substitutions = _extract_command_substitutions(text)
    if depth >= _MAX_SUBSTITUTION_DEPTH:
        # Fail closed: leftover substitutions would not be inspected, so
        # dangerous text cannot hide past the depth limit. Empty
        # substitutions are already skipped by _extract_command_substitutions.
        return bool(substitutions)
    for substitution in substitutions:
        if _text_is_denied(substitution, workspace, depth + 1):
            return True
    return False


def is_command_denied(command: str, workspace: Path) -> bool:
    """Check if command is denied by security policy."""
    if not command or not command.strip():
        return False
    return _text_is_denied(command, workspace, depth=0)


def resolve_in_workspace(workspace: Path, path: str) -> Path | None:
    """Return the absolute path for `path` inside `workspace`, or None when it escapes."""
    base = Path(workspace).resolve()
    if not path:
        return None
    p = Path(path)
    candidate = (p if p.is_absolute() else base / p).resolve()
    try:
        candidate.relative_to(base)
    except ValueError:
        return None
    return candidate


def resolve_delete_in_workspace(workspace: Path, path: str) -> Path | None:
    """Return the path to delete for ``path`` inside ``workspace``, or None when it escapes.

    Unlike :func:`resolve_in_workspace`, this returns the *original* path
    (not the resolved symlink target) so that deleting a symlink removes the
    link itself while its target stays in place. Containment is checked on the
    resolved parent directory and on the symlink target (or the resolved path
    for non-symlinks).
    """
    base = Path(workspace).resolve()
    if not path:
        return None
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = base / candidate
    # The parent directory must resolve inside the workspace.
    try:
        parent = candidate.parent.resolve()
    except OSError:
        return None
    try:
        parent.relative_to(base)
    except ValueError:
        return None
    # The final component - the symlink target for symlinks, the resolved path
    # otherwise - must stay inside the workspace.
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    try:
        resolved.relative_to(base)
    except ValueError:
        return None
    return candidate


class WorkerAgent:
    def __init__(
        self,
        task: TaskModel,
        client: LLMClient | None = None,
        settings: Settings | None = None,
        workspace: Path | None = None,
        goal: str = "",
        plugins: Sequence[ToolPlugin] = (),
    ) -> None:
        self.task = task
        self.settings = settings if settings is not None else global_settings
        self.workspace = Path(workspace) if workspace is not None else Path(self.settings.workspace)
        self.client = client if client is not None else LLMClient(settings=self.settings)
        self.goal = goal
        self.plugins = tuple(plugins)
        self._plugin_map = {plugin.name: plugin for plugin in self.plugins}
        self.files_changed: set[str] = set()

    async def run(self) -> WorkerResult:
        try:
            return await self._run()
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("worker agent run failed unexpectedly: %s", exc)
            return WorkerResult(summary=str(exc), success=False, error=str(exc), iterations=0)

    async def _run(self) -> WorkerResult:
        max_iters = self.settings.max_worker_iterations
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": self._initial_text(),
            }
        ]
        iterations = 0
        tools = build_worker_tools(self.plugins)
        for i in range(max_iters):
            iterations = i + 1
            chat_kwargs: dict[str, Any] = {
                "messages": messages,
                "tools": tools,
                "system": WORKER_SYSTEM,
                "model": self.settings.worker_model,
            }
            provider = role_provider(self.settings, "worker")
            if provider is not None:
                chat_kwargs["provider"] = provider
            response: LLMResponse = await self.client.chat(**chat_kwargs)
            if not response.tool_calls:
                summary = response.text.strip() if response.text.strip() else "Task completed."
                if response.stop_reason in TRUNCATED_STOP_REASONS:
                    return WorkerResult(
                        summary=summary,
                        success=False,
                        files_changed=sorted(self.files_changed),
                        iterations=iterations,
                        error=f"worker response truncated (stop_reason={response.stop_reason})",
                    )
                return WorkerResult(
                    summary=summary,
                    success=True,
                    files_changed=sorted(self.files_changed),
                    iterations=iterations,
                )
            # append assistant turn
            blocks: list[dict[str, Any]] = []
            if response.text:
                blocks.append({"type": "text", "text": response.text})
            for tc in response.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                )
            messages.append({"role": "assistant", "content": blocks})

            # execute tools
            result_blocks: list[dict[str, Any]] = []
            for tc in response.tool_calls:
                result = await self._execute_tool(tc)
                result_blocks.append(
                    {"type": "tool_result", "tool_use_id": tc.id, "content": result}
                )
            messages.append({"role": "user", "content": result_blocks})

        # budget exhausted: the worker was truncated, so this is NOT a success.
        # Reporting success here would make the orchestrator mark the task as
        # completed instead of retrying it.
        return WorkerResult(
            summary="worker iteration budget exhausted",
            success=False,
            files_changed=sorted(self.files_changed),
            iterations=max_iters,
            error="worker iteration budget exhausted",
        )

    def _initial_text(self) -> str:
        parts = []
        if self.goal:
            parts.append(f"Overall goal: {self.goal}")
        parts.append(f"Task: {self.task.description}")
        parts.append(f"Files to touch: {', '.join(self.task.files) if self.task.files else 'any'}")
        parts.append(f"Workspace: {self.workspace}")
        return "\n".join(parts)

    async def _execute_tool(self, tc: ToolCall) -> str:
        name = tc.name
        args = self._coerce_tool_args(tc.arguments)
        if args is None:
            return "error: invalid tool arguments"
        plugin = self._plugin_map.get(name)
        if plugin is not None:
            try:
                return await plugin.run(args, self.workspace)
            except Exception as exc:
                return f"error: plugin {name!r} failed: {exc}"
        if name == "read_file":
            return await self._read_file(str(args.get("path", "")))
        if name == "write_file":
            if "content" not in args:
                return "error: missing content"
            content = args["content"]
            if not isinstance(content, str):
                return "error: invalid content (expected a string)"
            return await self._write_file(str(args.get("path", "")), content)
        if name == "list_files":
            return await self._list_files(
                str(args.get("path", "")) if args.get("path") is not None else "."
            )
        if name == "run_command":
            return await self._run_command(str(args.get("command", "")))
        if name == "search":
            return await self._search(
                str(args.get("pattern", "")),
                str(args.get("path", "")) if args.get("path") is not None else ".",
            )
        if name == "delete_file":
            return await self._delete_file(str(args.get("path", "")))
        return f"unknown tool: {name}"

    @staticmethod
    def _coerce_tool_args(arguments: Any) -> dict[str, Any] | None:
        if arguments is None:
            return {}
        if isinstance(arguments, dict):
            return arguments
        if isinstance(arguments, str):
            text = arguments.strip()
            if not text:
                return {}
            try:
                parsed = json.loads(text)
            except (ValueError, RecursionError):
                return None
            if isinstance(parsed, dict):
                return parsed
            return None
        return None

    async def _read_file(self, path: str) -> str:
        resolved = resolve_in_workspace(self.workspace, path)
        if resolved is None:
            return "error: path escapes workspace"
        try:
            content = await self.client.read_file(resolved)
        except (OSError, ValueError, RuntimeError) as exc:
            return f"error: {exc}"
        if len(content) > MAX_READ_CHARS:
            content = (
                content[:MAX_READ_CHARS]
                + f"\n[... output truncated ...] ({len(content)} chars total)"
            )
        return content

    async def _write_file(self, path: str, content: str) -> str:
        resolved = resolve_in_workspace(self.workspace, path)
        if resolved is None:
            return "error: path escapes workspace"
        try:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            await self.client.write_file(resolved, content)
        except (OSError, ValueError, RuntimeError) as exc:
            return f"error: {exc}"
        rel = str(resolved.relative_to(self.workspace.resolve()))
        self.files_changed.add(rel)
        return f"wrote {path} ({len(content.encode('utf-8'))} bytes)"

    async def _list_files(self, path: str) -> str:
        resolved = resolve_in_workspace(self.workspace, path)
        if resolved is None:
            return "error: path escapes workspace"
        try:
            entries = await asyncio.to_thread(self.client.list_files, resolved)
        except (OSError, ValueError, RuntimeError) as exc:
            return f"error: {exc}"
        # Cap the listing at MAX_LIST_ENTRIES so huge trees cannot flood the
        # context, and tell the model when entries were left out so it knows
        # to list a subdirectory instead of assuming it saw everything.
        total = len(entries)
        rels = []
        base = self.workspace.resolve()
        # list_files returns paths relative to *resolved*, so entries must be
        # expressed relative to the workspace. resolved was sandboxed against
        # the workspace, so its workspace-relative path is the prefix for
        # relative entries (empty for the workspace root itself, i.e. ".").
        try:
            prefix = str(resolved.relative_to(base))
        except ValueError:
            prefix = ""
        prefix = "" if prefix in ("", ".") else prefix.rstrip("/") + "/"
        for e in entries[:MAX_LIST_ENTRIES]:
            entry = Path(e)
            if entry.is_absolute():
                # Absolute entry: resolve against the workspace as before.
                try:
                    rels.append(str(entry.relative_to(base)))
                except ValueError:
                    rels.append(str(e))
            else:
                # Relative entry: it is relative to the requested directory,
                # so prefix with that directory's workspace-relative path.
                rels.append(str(Path(prefix) / e) if prefix else str(e))
        text = "\n".join(rels)
        omitted = total - len(rels)
        if omitted > 0:
            note = f"[... {omitted} more entries not shown; list a subdirectory ...]"
            text = f"{text}\n{note}" if text else note
        return text

    async def _search(self, pattern: str, path: str) -> str:
        if not pattern.strip():
            return "error: missing pattern"
        resolved = resolve_in_workspace(self.workspace, path)
        if resolved is None:
            return "error: path escapes workspace"
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            return f"error: invalid pattern: {exc}"

        def _scan() -> tuple[list[str], bool]:
            if resolved.is_file():
                files = [resolved]
            else:
                entries = self.client.list_files(resolved)
                files = [
                    Path(entry) if Path(entry).is_absolute() else resolved / entry
                    for entry in entries
                ]
                files = [f for f in files if f.is_file()]
            files.sort()
            base = self.workspace.resolve()
            matches: list[str] = []
            truncated = False
            for file in files:
                # Re-sandbox each candidate: resolve symlinks and skip anything
                # that escapes the workspace, mirroring read_file/write_file.
                sandboxed = resolve_in_workspace(self.workspace, str(file))
                if sandboxed is None:
                    continue
                try:
                    if os.path.getsize(sandboxed) > MAX_SEARCH_FILE_BYTES:
                        continue
                except OSError:
                    continue
                try:
                    with open(sandboxed, encoding="utf-8", errors="replace") as fh:
                        for lineno, line in enumerate(fh, start=1):
                            if regex.search(line):
                                try:
                                    rel = str(sandboxed.relative_to(base))
                                except ValueError:
                                    rel = str(sandboxed)
                                matches.append(
                                    f"{rel}:{lineno}: {line.strip()[:MAX_SEARCH_LINE_CHARS]}"
                                )
                                if len(matches) >= MAX_SEARCH_RESULTS:
                                    truncated = True
                                    return matches, truncated
                except OSError:
                    continue
            return matches, truncated

        matches, truncated = await asyncio.to_thread(_scan)
        if not matches:
            return "no matches"
        text = "\n".join(matches)
        if truncated:
            text = f"{text}\n[... more matches not shown; {len(matches)} shown ...]"
        return text

    async def _delete_file(self, path: str) -> str:
        candidate = resolve_delete_in_workspace(self.workspace, path)
        if candidate is None:
            return "error: path escapes workspace"
        if not candidate.exists():
            return "error: file not found"
        if candidate.is_dir() and not candidate.is_symlink():
            return "error: path is a directory"
        try:
            await asyncio.to_thread(candidate.unlink)
        except OSError as exc:
            return f"error: {exc}"
        rel = str(candidate.relative_to(self.workspace.resolve()))
        self.files_changed.add(rel)
        return f"deleted {path}"

    async def _run_command(self, command: str) -> str:
        if not command.strip():
            return "error: empty command"
        # The hardened check subsumes the legacy pattern list: it normalizes
        # the command, checks every segment against DENIED_COMMANDS and
        # DENIED_PROGRAMS, and denies force pushes and redirections outside
        # the workspace.
        if is_command_denied(command, self.workspace):
            return "error: command denied"
        try:
            shlex.split(command)
        except ValueError:
            return "error: could not parse command"
        timeout = float(getattr(self.settings, "command_timeout", 300.0) or 300.0)
        # On POSIX the command runs in its own session/process group so that a
        # timeout can kill the whole tree (children and grandchildren included)
        # instead of leaking orphans. On other platforms we fall back to
        # killing the direct child only.
        new_session = os.name == "posix"
        spawn_kwargs: dict[str, Any] = {"start_new_session": True} if new_session else {}
        try:
            if os.name == "posix":
                proc = await asyncio.create_subprocess_exec(
                    "/bin/sh", "-c", command,
                    cwd=str(self.workspace),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    **spawn_kwargs,
                )
            else:
                parts = shlex.split(command)
                if not parts:
                    return "error: empty command"
                proc = await asyncio.create_subprocess_exec(
                    *parts,
                    cwd=str(self.workspace),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    **spawn_kwargs,
                )
        except (OSError, ValueError, RuntimeError) as exc:
            return f"error: {exc}"
        communicate_task = asyncio.create_task(proc.communicate())
        try:
            done, _pending = await asyncio.wait({communicate_task}, timeout=timeout)
            if not done:
                # Timed out: kill the whole process tree, then drain whatever output
                # was buffered before the kill instead of discarding it.
                await self._kill_process_tree(proc, new_session)
                try:
                    stdout, stderr = await asyncio.wait_for(communicate_task, timeout=5.0)
                except asyncio.TimeoutError:
                    if not communicate_task.done():
                        communicate_task.cancel()
                    stdout, stderr = b"", b""
            else:
                stdout, stderr = await communicate_task
        except asyncio.CancelledError:
            # The run was cancelled while a command was running: stop the process
            # tree before propagating so a stopped run cannot leave children
            # behind, mutating the workspace after the user asked it to stop.
            if not communicate_task.done():
                communicate_task.cancel()
            await self._kill_process_tree(proc, new_session)
            raise
        combined = self._format_command_output(stdout, stderr)
        if not done:
            # The process was killed by the timeout; its returncode (e.g.
            # -SIGKILL) is not a meaningful exit status, so report only the
            # timeout plus whatever output was produced before the kill.
            if combined:
                return f"command timed out after {timeout:g}s\n{combined}"
            return "command timed out"
        if proc.returncode is not None and proc.returncode != 0:
            combined += f"\n[exit status {proc.returncode}]"
        return combined

    @staticmethod
    def _format_command_output(stdout: bytes, stderr: bytes) -> str:
        """Decode output and apply the same cap/truncation as the success path."""
        out = stdout.decode("utf-8", errors="replace")
        err = stderr.decode("utf-8", errors="replace")
        combined = out + "\n[stderr]\n" + err if err.strip() else out
        cap = 20000
        if len(combined) > cap:
            combined = "[... output truncated ...]\n" + combined[-cap:]
        return combined

    @staticmethod
    async def _kill_process_tree(proc: asyncio.subprocess.Process, new_session: bool) -> None:
        """Kill a timed-out command together with every process it spawned."""
        if new_session:
            try:
                pgid = os.getpgid(proc.pid)
            except (OSError, AttributeError):
                pgid = None
            if pgid is not None:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (OSError, AttributeError):
                    pass
                else:
                    with contextlib.suppress(asyncio.TimeoutError, ProcessLookupError):
                        await asyncio.wait_for(proc.wait(), timeout=5.0)
                    return
        # Fallback: no process group available (or killing it failed).
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        # Reap the killed child so it does not linger as a zombie.
        with contextlib.suppress(ProcessLookupError, OSError):
            await proc.wait()
