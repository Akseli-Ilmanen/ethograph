"""One request to open a session: from ``ethograph open`` arguments or an ``ethograph://`` link.

Both spellings become the same :class:`OpenRequest`, which is also what one
ethograph process sends to another. A link can come from any page, so the
grammar is closed: the action is ``open``, the parameters are ``session``,
``unit``, ``trial`` and ``time``, and ``session`` must be an existing local
session file. Nothing here is ever executed. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from ethograph.io.session_file import SESSION_FILE_SUFFIX

URL_SCHEME = "ethograph"
URL_ACTION = "open"
URL_PARAMETERS = ("session", "unit", "trial", "time")

USAGE = (
    "ethograph open <session.json> [--unit ID] [--trial ID] [--time S]\n"
    f'       ethograph open "{URL_SCHEME}://{URL_ACTION}?session=<url-encoded path>&unit=ID"'
)


class OpenRequestError(ValueError):
    """The arguments or the link do not name something ethograph may open; the message is for the user."""


@dataclass(frozen=True)
class OpenRequest:
    session: str
    unit: str | None = None
    trial: str | None = None
    time: float | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> OpenRequest:
        """A request another process sent, checked exactly like one typed here."""
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise OpenRequestError(f"Not a request: {exc}") from exc
        if not isinstance(raw, dict) or set(raw) - set(URL_PARAMETERS) or not isinstance(raw.get("session"), str):
            raise OpenRequestError("Not a request: expected session, unit, trial, time")
        return _build(raw["session"], raw.get("unit"), raw.get("trial"), raw.get("time"))


def _build(session: str, unit, trial, time) -> OpenRequest:
    path = Path(session)
    if path.suffix.lower() != SESSION_FILE_SUFFIX:
        raise OpenRequestError(f"Not a session file (expected {SESSION_FILE_SUFFIX}): {session}")
    if not path.is_file():
        raise OpenRequestError(f"Session file not found: {session}")
    if time is not None:
        try:
            time = float(time)
        except (TypeError, ValueError) as exc:
            raise OpenRequestError(f"time must be a number of seconds, got {time!r}") from exc
        if not math.isfinite(time) or time < 0:
            raise OpenRequestError(f"time must be a finite number of seconds ≥ 0, got {time!r}")
    return OpenRequest(
        session=str(path.resolve()),
        unit=None if unit is None else str(unit),
        trial=None if trial is None else str(trial),
        time=time,
    )


def is_url(text: str) -> bool:
    return text.lower().startswith(f"{URL_SCHEME}:")


def parse_url(url: str) -> OpenRequest:
    """``ethograph://open?session=…&unit=…&trial=…&time=…`` → the request; anything else is refused."""
    parts = urlsplit(url)
    if parts.scheme.lower() != URL_SCHEME:
        raise OpenRequestError(f"Not an {URL_SCHEME}:// link: {url}")
    # Browsers may hand over "ethograph://open/?…"; the action is the host either way.
    if parts.netloc.lower() != URL_ACTION or parts.path not in ("", "/") or parts.fragment:
        raise OpenRequestError(f"Only {URL_SCHEME}://{URL_ACTION}?session=... links are supported, got: {url}")
    try:
        query = parse_qs(parts.query, keep_blank_values=True, strict_parsing=bool(parts.query))
    except ValueError as exc:
        raise OpenRequestError(f"Malformed link: {url}") from exc
    unknown = sorted(set(query) - set(URL_PARAMETERS))
    if unknown:
        raise OpenRequestError(
            f"Unknown link parameter(s): {', '.join(unknown)} (allowed: {', '.join(URL_PARAMETERS)})"
        )
    repeated = sorted(key for key, values in query.items() if len(values) > 1)
    if repeated:
        raise OpenRequestError(f"Link parameter(s) given more than once: {', '.join(repeated)}")
    if "session" not in query:
        raise OpenRequestError("The link names no session")
    values = {key: query[key][0] for key in query}
    return _build(values["session"], values.get("unit"), values.get("trial"), values.get("time"))


def parse_open_args(argv: list[str]) -> OpenRequest:
    """The arguments after ``ethograph open`` → the request."""
    parser = argparse.ArgumentParser(prog="ethograph open", usage=USAGE, exit_on_error=False, add_help=False)
    parser.add_argument("target")
    parser.add_argument("--unit")
    parser.add_argument("--trial")
    parser.add_argument("--time")
    try:
        args, extra = parser.parse_known_args(argv)
    except (argparse.ArgumentError, SystemExit) as exc:
        raise OpenRequestError(f"usage: {USAGE}") from exc
    if extra:
        raise OpenRequestError(f"Unexpected argument(s): {' '.join(extra)}\nusage: {USAGE}")
    if is_url(args.target):
        if args.unit is not None or args.trial is not None or args.time is not None:
            raise OpenRequestError("A link carries its own unit, trial and time; do not add options to it")
        return parse_url(args.target)
    return _build(args.target, args.unit, args.trial, args.time)
