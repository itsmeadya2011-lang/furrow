"""Command security policy for Furrow.

This module implements a defense-in-depth command validation policy that
prevents dangerous commands from being executed by the worker agent.

The policy is organized as a series of checks, each addressing a specific
threat vector. The checks are applied in order, and any violation causes
the command to be denied.

Design principles:
- Fail closed: if a check cannot determine safety, deny the command
- Defense in depth: multiple overlapping checks catch different bypasses
- Token-aware: parsing shell syntax rather than substring matching
- Workspace isolation: all file operations must stay within the workspace
"""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import Final

# Substring patterns that are denied in a command. They are matched
# case-insensitively against the normalized command.
DENIED_COMMANDS: Final[tuple[str, ...]] = (
    ":(){:|:&};:",
    "mkfs",
    "dd if=",
    "shutdown",
    "reboot",
    "> /dev/sda",
)

# Programs that are denied by name: the basename of the first token of a
# segment. ``mkfs`` variants (``mkfs.ext4`` and friends) are denied as well.
DENIED_PROGRAMS: Final[frozenset[str]] = frozenset(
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
TRUNCATED_STOP_REASONS: Final[frozenset[str]] = frozenset({"max_tokens", "length"})

# Maximum number of entries returned by the ``list_files`` tool.
MAX_LIST_ENTRIES: Final[int] = 500

# Maximum number of characters returned by the ``read_file`` tool.
MAX_READ_CHARS: Final[int] = 20000

# Maximum number of matches returned by the ``search`` tool.
MAX_SEARCH_RESULTS: Final[int] = 200

# Maximum number of characters returned per matching line by the ``search``
# tool.
MAX_SEARCH_LINE_CHARS: Final[int] = 300

# Files larger than this are skipped by the ``search`` tool.
MAX_SEARCH_FILE_BYTES: Final[int] = 2_000_000

# How deep command substitutions are followed: a substitution may contain
# another substitution. Past this depth we fail closed instead of silently
# allowing unchecked nested text.
_MAX_SUBSTITUTION_DEPTH: Final[int] = 10

# Leading program names that are only wrappers: they run the command that
# follows them, so a dangerous ``rm``/``chmod`` hides behind them.
_WRAPPER_PROGRAMS: Final[frozenset[str]] = frozenset(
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
_SHELL_PROGRAMS: Final[frozenset[str]] = frozenset({"ash", "bash", "dash", "ksh", "sh", "zsh"})

# Regex for a leading variable assignment such as ``FOO=1`` or ``PATH=/bin``.
_ASSIGNMENT_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

# Targets that discard output rather than write a real file.
_SPECIAL_WRITE_TARGETS: Final[frozenset[str]] = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr"})

# Shell separators a command is split on. A lone ``&`` backgrounds a command,
# so the command on each side is checked as its own segment. The ``&`` in
# ``>&`` (combined stdout+stderr redirect) is not a separator.
_SEGMENT_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"(?:&&|\|\||;|(?<!>)&|(?<!>)\||\n|\r)+")

# Every spelling of the HOME variable. The look-ahead keeps "$HOME_DIR" and
# friends untouched.
_HOME_VAR: Final[str] = r"\$\{?home\}?(?![A-Za-z0-9_])"
_HOME_VAR_RE: Final[re.Pattern[str]] = re.compile(
    rf'"(?:{_HOME_VAR})"' rf"|'(?:{_HOME_VAR})'" rf"|{_HOME_VAR}",
    re.IGNORECASE,
)

# The target of a redirection: ">> file", ">| file" (clobber override),
# "> file", or ">& file" (combined stdout+stderr). The operator is captured
# so that fd-duplication/close targets (>&2, 2>&1, >&-) can be allowed.
_REDIRECT_RE: Final[re.Pattern[str]] = re.compile(r"(?P<op>>>|>\|?|>&)\s*([^\s;|&<>]+)")

# Programs that write to path arguments rather than via shell redirections.
_WRITE_PATH_PROGRAMS: Final[frozenset[str]] = frozenset({"tee", "cp", "mv", "install"})

# Characters that may follow a model-family key when it is used as a prefix.
_PREFIX_SEPARATORS: Final[str] = "-:/@"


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
