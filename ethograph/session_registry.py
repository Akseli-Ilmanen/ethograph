"""The user's registered sessions: a short id for each session file, so one code names a session and a unit.

``ethograph register-sessions a.json b.json`` writes ``{id: session file}`` to
``sessions.json`` in the global settings folder, from each file's own ``id``.
``ethograph unit 20250527010148`` then finds the registered id the code
starts with (``2025052701``) and reads the rest (``0148``) as the unit, 148.
How ids and unit numbers are laid out is the user's business; the only rule is
that the id comes first and the rest is a number. Only the explicit
``register-sessions`` command writes here, never a link.
"""

from __future__ import annotations

import json
from pathlib import Path

from ethograph.io.session_file import SessionFileError, load_session_file
from ethograph.open_request import OpenRequestError
from ethograph.utils.paths import ethograph_home

REGISTRY_FILENAME = "sessions.json"


def registry_path() -> Path:
    return ethograph_home() / REGISTRY_FILENAME


def read_registry() -> dict[str, str]:
    path = registry_path()
    if not path.is_file():
        return {}
    registry = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(registry, dict):
        raise ValueError(f"{path} is not a session registry (expected a JSON object)")
    return {str(key): str(value) for key, value in registry.items()}


def register_sessions(paths: list[str | Path]) -> dict[str, str]:
    """Add the session files at *paths* under their own ``id``; returns what was added.

    Every file is checked before anything is written: one without an ``id``,
    or two with the same one, registers nothing.
    """
    added: dict[str, str] = {}
    for path in paths:
        session = load_session_file(path)
        if not session.id:
            raise SessionFileError(f"{session.path} has no 'id' to register it under")
        if added.get(session.id, str(session.path)) != str(session.path):
            raise SessionFileError(
                f"Two session files share the id {session.id!r}: {added[session.id]}, {session.path}"
            )
        added[session.id] = str(session.path)
    registry = read_registry() | added
    target = registry_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(sorted(registry.items())), indent=2) + "\n", encoding="utf-8")
    return added


def resolve_unit_code(code: str, registry: dict[str, str] | None = None) -> tuple[str, str]:
    """``(session file, unit)`` for a code that is a registered session id followed by a unit number.

    The longest id the code starts with wins; leading zeros of the unit are
    dropped (``0148`` is unit 148).
    """
    registry = read_registry() if registry is None else registry
    matches = [key for key in registry if code.startswith(key) and len(code) > len(key)]
    if not matches:
        raise OpenRequestError(
            f"No registered session id starts {code!r} "
            f"({len(registry)} registered in {registry_path()}; add one with `ethograph register-sessions`)."
        )
    session_id = max(matches, key=len)
    rest = code[len(session_id) :]
    if not rest.isdigit():
        raise OpenRequestError(f"{code!r}: after the session id {session_id!r} comes the unit number, got {rest!r}")
    return registry[session_id], str(int(rest))
