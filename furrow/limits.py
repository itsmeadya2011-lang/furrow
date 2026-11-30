"""Centralized limits and constants for Furrow tools and operations.

This module consolidates hardcoded limits that were previously scattered
across multiple files to ensure consistency and make them easily configurable.
"""

import re

# Maximum number of entries returned by the ``list_files`` tool.
MAX_LIST_ENTRIES = 500

# Maximum number of characters returned by the ``read_file`` tool.
MAX_READ_CHARS = 20000

# Maximum number of matches returned by the ``search`` tool.
MAX_SEARCH_RESULTS = 200

# Maximum number of characters returned per matching line by the ``search`` tool.
MAX_SEARCH_LINE_CHARS = 300

# Files larger than this are skipped by the ``search`` tool.
MAX_SEARCH_FILE_BYTES = 2_000_000

# Maximum number of events buffered for a single subscriber in EventBus.
MAX_QUEUE_SIZE = 1000

# Maximum text length for one-line summaries in orchestrator.
MAX_TEXT = 120

# Default timeout for test command when not configured.
DEFAULT_TEST_TIMEOUT = 600.0

# Denied command patterns (substring match, case-insensitive).
DENIED_COMMANDS = (
    ":(){:|:&};:",
    "mkfs",
    "dd if=",
    "shutdown",
    "reboot",
    "> /dev/sda",
)

# Programs denied by name (basename of first token).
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

# Stop reasons that indicate the model response was truncated.
TRUNCATED_STOP_REASONS = frozenset({"max_tokens", "length"})

# Shell separators a command is split on.
_SEGMENT_SPLIT_RE = re.compile(r"(?:&&|\|\||;|&|(?<!>)\||\n|\r)+")

# Every spelling of the HOME variable.
_HOME_VAR = r"\$\{?home\}?(?![A-Za-z0-9_])"
_HOME_VAR_RE = re.compile(
    rf'"(?:{_HOME_VAR})"' rf"|'(?:{_HOME_VAR})'" rf"|{_HOME_VAR}",
    re.IGNORECASE,
)

# The target of a redirection.
_REDIRECT_RE = re.compile(r"(?:>>|>\|?)\s*([^\s;|&<>]+)")

# Maximum command substitution depth.
_MAX_SUBSTITUTION_DEPTH = 3

# Wrapper program names that run the command following them.
_WRAPPER_PROGRAMS = frozenset({"sudo", "doas", "command", "env", "nohup", "exec"})

# Shell interpreters that run a script passed to ``-c``.
_SHELL_PROGRAMS = frozenset({"ash", "bash", "dash", "ksh", "sh", "zsh"})

# Regex for a leading variable assignment.
_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

# Targets that discard output rather than write a real file.
_SPECIAL_WRITE_TARGETS = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr"})

# Programs that write to path arguments rather than via shell redirections.
_WRITE_PATH_PROGRAMS = frozenset({"tee"})

# Git global options that take a value.
_GIT_VALUE_OPTS = {
    "-c",
    "-C",
    "--git-dir",
    "--work-tree",
    "--namespace",
    "--exec-path",
}

# Sudo/doas/env option flags that take a value.
_VALUE_OPTS = {
    "sudo": {"-u", "--user", "-g", "--group", "-p", "--prompt"},
    "doas": {"-u", "--user", "-g", "--group", "-p", "--prompt"},
    "env": {"-u", "--unset", "-C", "--chdir"},
}

# Failure keywords for test output analysis.
_FAILURE_KEYWORDS = (
    "fail",
    "error",
    "traceback",
    "assertion",
    "panic",
    "segfault",
    "segmentation fault",
    "core dumped",
    "fatal error",
)

# Zero-count phrases that mention failure keywords but report zero failures.
_ZERO_COUNT_RE = re.compile(
    r"\b(?:0|no|none|zero)\s+(?:fail(?:ed|ure|ures)?|error(?:s)?)\b"
    r"|\b(?:fail(?:ed|ure|ures)?|error(?:s)?)\b\s*[:=]?\s*(?:0|none|zero)\b"
    r"(?=\s*[,;)]|\s*$)",
    re.IGNORECASE,
)

# All-zero summary blocks.
_ALL_ZERO_SUMMARY_RE = re.compile(
    r"\bfail(?:ed|ure|ures)?\b\s*\(\s*"
    r"(?:\w+\s*[:=]\s*(?:0|none|zero)\s*[,;]?\s*)*\)",
    re.IGNORECASE,
)

# Pre-compiled patterns for parse_test_output
_PYTEST_FAILED_PATTERN = re.compile(
    r"^FAILED\s+([^\s]+)::([^\s]+)\s*-?\s*(.*)$", re.MULTILINE
)
_FILE_LINE_COL_PATTERN = re.compile(r"([^\s:]+\.py):(\d+):(\d+)")
_FILE_LINE_PATTERN = re.compile(r"([^\s:]+\.py):(\d+)(?!\d*:)")
_EXCEPTION_PATTERN = re.compile(r"([A-Za-z]+Error|[A-Za-z]+Exception):\s*(.+)$", re.MULTILINE)