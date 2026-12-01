"""Parse the live supervisor's launch flags the way the shell applies them (shared test helper).

Both launch paths end in `fnox exec ... -- env -u A -u B NAME=VALUE ... <python> ...`. The flags
that reach the process are the `NAME=VALUE` words `env` consumes after that prefix. Comparing raw
text is not enough: a quoted duplicate (`NAME="true"`) placed later would win at run time. So this
helper tokenises with `shlex`, and separately requires each flag name to be assigned exactly once
in the whole unit file and in the whole recipe body.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIT_PATH = REPO_ROOT / "docker" / "systemd" / "tier0-live-supervisor.service"
JUSTFILE_PATH = REPO_ROOT / "justfile"

FNOX_LIVE_EXEC = (
    "fnox exec --profile live --no-defaults -- env -u APCA_API_KEY_ID -u APCA_API_SECRET_KEY"
)
_FNOX_EXEC_RE = re.compile(r"\bfnox\s+exec\b")
_ASSIGNMENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)
_LIVE_FLAG_NAME_RE = re.compile(r"(?<![A-Za-z0-9_])(LIVE_EXECUTION_ENABLED|TIER0_LIVE_[A-Z0-9_]+)=")


def is_live_flag(name: str) -> bool:
    return name == "LIVE_EXECUTION_ENABLED" or name.startswith("TIER0_LIVE_")


def unit_text() -> str:
    return UNIT_PATH.read_text(encoding="utf-8")


def live_up_unix_body(just_txt: str | None = None) -> str:
    text = JUSTFILE_PATH.read_text(encoding="utf-8") if just_txt is None else just_txt
    match = re.search(r"(?m)^\[unix\]\nlive-up[^\n:]*:\n((?:    [^\n]*\n?)+)", text)
    if match is None:
        raise AssertionError("justfile missing [unix] live-up")
    return match.group(1)


def env_assignments_after_fnox(text: str) -> list[tuple[str, str]]:
    """Return the `NAME=VALUE` words `env` consumes after the single fnox live exec prefix."""
    if len(_FNOX_EXEC_RE.findall(text)) != 1 or text.count(FNOX_LIVE_EXEC) != 1:
        raise AssertionError("expected exactly one `fnox exec` with the live profile prefix")
    tail = text.split(FNOX_LIVE_EXEC, 1)[1].replace("\\\n", " ")
    lexer = shlex.shlex(tail, posix=True, punctuation_chars=False)
    lexer.whitespace_split = True
    lexer.commenters = ""
    pairs: list[tuple[str, str]] = []
    try:
        for token in lexer:
            match = _ASSIGNMENT_RE.match(token)
            if match is None:
                break
            pairs.append((match.group(1), match.group(2)))
    except ValueError:
        # The unit wraps the script in single quotes; the closing quote ends the tail.
        pass
    return pairs


def live_flags_after_fnox(text: str) -> dict[str, str]:
    """Return the effective live flags; a name assigned twice is an error, not last-wins."""
    pairs = [
        (name, value) for name, value in env_assignments_after_fnox(text) if is_live_flag(name)
    ]
    names = [name for name, _ in pairs]
    if len(names) != len(set(names)):
        raise AssertionError(f"live flag assigned more than once after fnox exec: {names}")
    return dict(pairs)


def live_flag_name_occurrences(text: str) -> dict[str, int]:
    """Count every textual `NAME=` for a live flag, wherever it is and however it is quoted."""
    counts: dict[str, int] = {}
    for match in _LIVE_FLAG_NAME_RE.finditer(text):
        counts[match.group(1)] = counts.get(match.group(1), 0) + 1
    return counts


def unit_live_flags() -> dict[str, str]:
    return live_flags_after_fnox(unit_text())


def live_up_live_flags() -> dict[str, str]:
    return live_flags_after_fnox(live_up_unix_body())
