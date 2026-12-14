from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shlex
import signal
from pathlib import Path
from typing import Any

from furrow.agents.prompts import WORKER_SYSTEM, WORKER_TOOLS
from furrow.config import Settings, TaskModel, WorkerResult
from furrow.config import settings as global_settings
from furrow.llm import LLMClient, LLMResponse, ToolCall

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
DENIED_PROGRAMS = frozenset(
    {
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

# Shell separators a command is split on. A lone ``&`` backgrounds a command,
# so the command on each side is checked as its own segment.
_SEGMENT_SPLIT_RE = re.compile(r"(?:&&|\|\||;|&|(?<!>)\||\n|\r)+")

# Every spelling of the HOME variable. The look-ahead keeps "$HOME_DIR" and
# friends untouched.
_HOME_VAR = r"\$\{?home\}?(?![A-Za-z0-9_])"
_HOME_VAR_RE = re.compile(
    rf'"(?:{_HOME_VAR})"' rf"|'(?:{_HOME_VAR})'" rf"|{_HOME_VAR}",
    re.IGNORECASE,
)

# The target of a redirection: ">> file", ">| file" (clobber override) or
# "> file". ``&>`` and ``>&`` are caught because their ``>`` is matched here.
_REDIRECT_RE = re.compile(r"(?:>>|>\|?)\s*([^\s;|&<>]+)")

# How deep command substitutions are followed: a substitution may contain
# another substitution.
_MAX_SUBSTITUTION_DEPTH = 3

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


def _split_command_segments(command: str) -> list[str]:
    """Split a command into segments on the shell separators ``;``, ``&&``,
    ``||``, ``|``, ``&`` (background) and newlines."""
    if not command:
        return []
    segments = _SEGMENT_SPLIT_RE.split(command)
    return [s for s in segments if s.strip()]  # Remove empty segments


def _shell_tokens(segment: str) -> list[str]:
    """Split a segment into shell tokens.

    A segment that cannot be parsed (unbalanced quotes, for example) falls
    back to a plain whitespace split.
    """
    try:
        return shlex.split(segment)
    except ValueError:
        return segment.split()


def _get_program_basename(segment: str) -> str | None:
    """Get basename of first token in segment."""
    tokens = _shell_tokens(segment.strip())
    if not tokens:
        return None
    return os.path.basename(tokens[0])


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
    """
    tokens = _shell_tokens(segment.strip())
    if not tokens:
        return None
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
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if _ASSIGNMENT_RE.match(token):
            i += 1
            continue
        base = os.path.basename(token).lower()
        if base in _WRAPPER_PROGRAMS:
            i += 1
            value_opts = VALUE_OPTS.get(base, set())
            short_value_opts = {
                opt[1]
                for opt in value_opts
                if opt.startswith("-") and not opt.startswith("--") and len(opt) == 2
            }
            duration_skipped = False
            while i < len(tokens):
                t = tokens[i]
                if t == "--":
                    i += 1
                    if base == "timeout" and i < len(tokens):
                        # ``timeout -- 10 <command>``: -- ends the options,
                        # but the DURATION operand still follows it.
                        i += 1
                        duration_skipped = True
                    break
                if base == "env" and _ASSIGNMENT_RE.match(t):
                    i += 1
                    continue
                if t.startswith("--"):
                    if "=" in t:
                        i += 1
                        continue
                    if t in value_opts:
                        i += 2
                        continue
                    i += 1
                    continue
                if t.startswith("-") and t != "-":
                    if t in value_opts:
                        i += 2
                        continue
                    consumed_next = False
                    for pos, ch in enumerate(t[1:]):
                        if ch in short_value_opts:
                            # Value-taking letter: at the end of the cluster
                            # its value is the next token, otherwise the rest
                            # of this token is the attached value.
                            consumed_next = pos == len(t) - 2
                            break
                    i += 2 if consumed_next else 1
                    continue
                break
            if base == "timeout" and not duration_skipped and i < len(tokens):
                # The first non-option token of ``timeout`` is its DURATION
                # operand (``10``, ``5s``, ...); the command follows it.
                i += 1
            continue
        break
    if i >= len(tokens):
        return None
    return os.path.basename(tokens[i]).lower(), tokens[i + 1 :]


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
    """Report whether an ``rm`` invocation recursively forces outside the workspace.

    Only a command that is both recursive and forced is dangerous. Each target
    is denied if it contains a shell expansion (``$`` or a backtick) or resolves
    outside of the workspace.
    """
    recursive = False
    force = False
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
        if token == "--force":
            force = True
            continue
        if token.startswith("--"):
            continue
        if token.startswith("-"):
            if _short_cluster_has(token, "rR"):
                recursive = True
            if _short_cluster_has(token, "f"):
                force = True
            continue
        targets.append(token)
    if recursive and force:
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


# Redirection operators, optionally preceded by a file-descriptor number.
# ``_redirect_token_width`` distinguishes a separate operator plus its target
# token from an attached target; process substitutions are not redirections.
_REDIRECT_OPERATOR = r"(?:<<<|<<-|<<|>>|>\||&>>|&>|>&|<&|<>|>|<)"
_REDIRECT_SEPARATE_RE = re.compile(rf"^\d*{_REDIRECT_OPERATOR}$")
_REDIRECT_ATTACHED_RE = re.compile(rf"^\d*{_REDIRECT_OPERATOR}(.+)$")


def _redirect_token_width(token: str) -> int:
    """Return how many tokens a redirection occupies, or 0 if it is not one.

    A separate operator (``>``, ``<<<``, ``2>``, ...) occupies its own token
    plus the target token (width 2); an attached one (``>out``, ``2>&1``,
    ``<<<code``) occupies one token. Process substitutions (``<(...)`` /
    ``>(...)``) are not redirections and report 0.
    """
    if token.startswith(("<(", ">(")):
        return 0
    if _REDIRECT_SEPARATE_RE.match(token):
        return 2
    attached = _REDIRECT_ATTACHED_RE.match(token)
    if attached is not None and not attached.group(1).startswith("("):
        return 1
    return 0


def _reads_program_from_stdin(name: str, args: list[str]) -> bool:
    """Report whether an interpreter or shell invocation reads its program from stdin.

    For the interpreter kinds recognised by ``_interpreter_kind`` the program
    comes from stdin when the script operand is a standalone ``-`` or when
    there is no script/module operand at all (a bare interpreter, possibly
    with value-taking options such as ``python3 -u`` or ``python3 -X utf8``).
    For shell programs it comes from stdin when there is no ``-c`` script and
    no script-file operand (a bare shell, or one forced to stdin by ``-s``);
    a ``-c`` script is inspected recursively by the caller, so it is not
    denied here, and ``bash script.sh`` stays allowed.

    Version/help invocations print information and exit instead of reading
    stdin, so they rescue the no-operand case: ``--version``/``--help`` for
    every recognised program, plus the short spellings that actually mean
    version/help for that program (``python`` ``-V``; ``node``/``perl``/
    ``php``/``ruby``/``lua`` ``-v``; every interpreter's ``-h``). The short
    letters are deliberately per-program: ``python -v`` is verbose and
    ``bash``/``sh`` ``-v``/``-h`` are verbose/hash flags, so a bare invocation
    using them still reads stdin and is denied. An explicit ``-`` operand is
    denied even if an earlier flag looked like version/help. The scan mirrors
    ``_has_inline_code_flag``: it stops at the first operand, consumes the
    values of options that take one (separate or attached, so
    ``python3 -m pytest``, ``python3 -X utf8 -`` and ``php -c php.ini x.php``
    are classified by the token after the value), and skips redirections, so
    ``python3 <<< 'code'`` and ``bash < script.sh`` count as bare while
    ``python3 script.py`` does not.
    """
    kind = _interpreter_kind(name)
    if kind is None and name not in _SHELL_PROGRAMS:
        return False
    long_value_opts: set[str]
    if kind is None:
        # A shell program: only long version/help spellings rescue it (see
        # the docstring); ``-o``/``-O`` take an option name as their value.
        info_letters = ""
        value_letters = "oO"
        inline_letters = ""
        long_value_opts = set()
    else:
        info_letters = {
            "python": "Vh",
            "perl": "Vvh",
            "ruby": "vh",
            "node": "vh",
            "php": "vh",
            "lua": "vh",
        }[kind]
        # Short options that take a value (separate token, or the rest of the
        # cluster). ``python -m`` and ``php -f`` are included because their
        # value is the module/script operand itself, handled specially below.
        value_letters = {
            "python": "mWX",
            "perl": "IMm",
            "ruby": "Ir",
            "lua": "l",
            "node": "r",
            "php": "cdf",
        }[kind]
        # Inline-code flags: their code operand is not read from stdin (the
        # invocation is already denied by ``_has_inline_code_flag``).
        inline_letters = {
            "python": "c",
            "perl": "eE",
            "ruby": "e",
            "lua": "e",
            "node": "ep",
            "php": "r",
        }[kind]
        long_value_opts = {
            "python": {"--check-hash-based-pycs"},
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

    saw_info = False
    saw_stdin_option = False  # a shell ``-s`` flag: stdin is the program source
    options_done = False
    i = 0
    while i < len(args):
        token = args[i]
        # A redirection is parsed by the outer shell wherever it appears
        # before the script operand; it and its target are not operands.
        redirect_width = _redirect_token_width(token)
        if redirect_width:
            i += redirect_width
            continue
        if options_done:
            # The first token after ``--`` is the script operand, even ``-``.
            return token == "-" or saw_stdin_option
        if token == "--":
            options_done = True
            i += 1
            continue
        if token == "-":
            return True
        if token.startswith("--"):
            key = token.split("=", 1)[0]
            if key in {"--version", "--help"}:
                saw_info = True
                i += 1
                continue
            if "=" not in token and key in long_value_opts:
                i += 2
                continue
            i += 1
            continue
        if kind is None and token.startswith("+") and len(token) > 1 and token[1].isalpha():
            # A shell option-disable cluster (``+x``, ``+o <name>``): only the
            # value consumption of ``o``/``O`` matters here.
            consumed_next = False
            for pos, ch in enumerate(token[1:]):
                if ch in value_letters:
                    consumed_next = pos == len(token) - 2
                    break
            i += 2 if consumed_next else 1
            continue
        if token.startswith("-") and token != "-":
            if kind is None and token == "-login":
                # The single-dash long spelling of a login shell; the next
                # token (if any) is still the script operand.
                i += 1
                continue
            letters = token[1:]
            consumed_next = False
            has_operand = False
            for pos, ch in enumerate(letters):
                if ch in info_letters:
                    saw_info = True
                    continue
                if kind is None and ch == "c":
                    # ``shell -c <script>``: the script is checked
                    # recursively by the caller, not read from stdin here.
                    return False
                if kind is None and ch == "s":
                    saw_stdin_option = True
                    continue
                if ch in inline_letters:
                    return False
                if ch in value_letters:
                    if (kind == "python" and ch == "m") or (kind == "php" and ch == "f"):
                        # ``python -m <module>`` / ``php -f <file>``: the
                        # value (attached rest of the cluster, or the next
                        # token) is the module/script operand itself.
                        if pos < len(letters) - 1:
                            operand_value = letters[pos + 1 :]
                        elif i + 1 < len(args):
                            operand_value = args[i + 1]
                        else:
                            operand_value = None
                        if operand_value == "-":
                            return True
                        has_operand = operand_value is not None
                    if pos == len(letters) - 1:
                        consumed_next = True
                    break
            i += 2 if consumed_next else 1
            if has_operand:
                return False
            continue
        # The first non-option token is the script operand. Behind a shell
        # ``-s`` it is only a positional parameter ($0), not a script file:
        # the commands still come from stdin.
        return saw_stdin_option
    # No operand at all: a bare interpreter/shell reads its program from
    # stdin, unless a version/help flag was seen or a shell ``-s`` forces it.
    return saw_stdin_option or not saw_info


def _extract_command_substitutions(command: str) -> list[str]:
    """Return the text of every ``$(...)``, `` `...` `` and ``<(...)/>(...)`` substitution.

    The shell runs the substituted text, so it has to be checked with the
    very same rules as the command itself.
    """
    substitutions: list[str] = []
    index = 0
    length = len(command)
    while index < length:
        char = command[index]
        if char == "`":
            end = command.find("`", index + 1)
            if end == -1:
                break
            text = command[index + 1 : end]
            if text.strip():
                substitutions.append(text)
            index = end + 1
            continue
        if char == "$" and command[index + 1 : index + 2] == "(":
            # Walk to the matching closing parenthesis, nested ones included.
            depth = 0
            cursor = index + 1
            while cursor < length:
                if command[cursor] == "(":
                    depth += 1
                elif command[cursor] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                cursor += 1
            if cursor >= length:
                break  # unbalanced parentheses
            text = command[index + 2 : cursor]
            if text.strip():
                substitutions.append(text)
            index = cursor + 1
            continue
        if char in "<>" and command[index + 1 : index + 2] == "(":
            # Walk to the matching closing parenthesis of a process
            # substitution <(...) or >(...), nested ones included. The
            # `(` of `$(...)` is handled by the `$(` branch above, so it is
            # never mistaken for a process substitution here.
            depth = 0
            cursor = index + 1
            while cursor < length:
                if command[cursor] == "(":
                    depth += 1
                elif command[cursor] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                cursor += 1
            if cursor >= length:
                break  # unbalanced parentheses
            text = command[index + 2 : cursor]
            if text.strip():
                substitutions.append(text)
            index = cursor + 1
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
        target = match.group(1).strip().strip("\"'")
        if not target:
            continue
        # /dev/null, /dev/stdout and /dev/stderr discard output rather than
        # write a real file, so they are never a policy violation.
        if target in _SPECIAL_WRITE_TARGETS:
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


def _is_dangerous_segment(segment: str, workspace: Path) -> bool:
    """Report whether a single command segment violates the command policy."""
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
        if _reads_program_from_stdin(name, args):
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
        if depth < _MAX_SUBSTITUTION_DEPTH:
            script = _shell_script_argument(segment)
            if script is not None and _text_is_denied(script, workspace, depth + 1):
                return True
    # The shell runs the substituted text, so it is checked as well.
    if depth < _MAX_SUBSTITUTION_DEPTH:
        for substitution in _extract_command_substitutions(text):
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


class WorkerAgent:
    def __init__(
        self,
        task: TaskModel,
        client: LLMClient | None = None,
        settings: Settings | None = None,
        workspace: Path | None = None,
        goal: str = "",
    ) -> None:
        self.task = task
        self.settings = settings if settings is not None else global_settings
        self.workspace = Path(workspace) if workspace is not None else Path(self.settings.workspace)
        self.client = client if client is not None else LLMClient(settings=self.settings)
        self.goal = goal
        self.files_changed: set[str] = set()

    async def run(self) -> WorkerResult:
        try:
            return await self._run()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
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
        for i in range(max_iters):
            iterations = i + 1
            response: LLMResponse = await self.client.chat(
                messages, tools=WORKER_TOOLS, system=WORKER_SYSTEM, model=self.settings.worker_model
            )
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
        for e in entries[:MAX_LIST_ENTRIES]:
            try:
                rels.append(str(Path(e).relative_to(base)) if Path(e).is_absolute() else e)
            except ValueError:
                rels.append(str(e))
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
        resolved = resolve_in_workspace(self.workspace, path)
        if resolved is None:
            return "error: path escapes workspace"
        if not resolved.exists():
            return "error: file not found"
        if resolved.is_dir():
            return "error: path is a directory"
        try:
            await asyncio.to_thread(resolved.unlink)
        except OSError as exc:
            return f"error: {exc}"
        rel = str(resolved.relative_to(self.workspace.resolve()))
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
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            await self._kill_process_tree(proc, new_session)
            return "command timed out"
        out = stdout.decode("utf-8", errors="replace")
        err = stderr.decode("utf-8", errors="replace")
        combined = out + "\n[stderr]\n" + err if err.strip() else out
        cap = 20000
        if len(combined) > cap:
            combined = "[... output truncated ...]\n" + combined[-cap:]
        if proc.returncode is not None and proc.returncode != 0:
            combined += f"\n[exit status {proc.returncode}]"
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
