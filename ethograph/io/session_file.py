"""The session file: a small JSON that says what a session is, so another tool can open it.

```json
{"version": 1, "name": "2026-04-16_01", "pynapple": "pynapple/", "alignment": ".ethograph/alignment.nwb",
 "video": "videos/", "units": "pynapple/units.npz", "import_labels": true}
```

Paths are absolute or relative to the file itself. An unknown key or a wrong
type is an error; a file that is missing is a *problem* the caller shows the
user, naming the key and the path, while the rest of the session still opens.
Only the data source is needed to open at all. Qt-free, standard library only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ethograph.io.session_layout import LABELS_FILENAME

SESSION_FILE_SUFFIX = ".json"
SESSION_FILE_VERSION = 1

#: key -> the JSON type(s) its value must have. ``video`` is a folder, or a list of files sharing one.
_KEYS: dict[str, type | tuple[type, ...]] = {
    "version": int,
    "id": str,
    "name": str,
    "pynapple": str,
    "dataset": str,
    "alignment": str,
    "metadata": str,
    "video": (str, list),
    "units": str,
    "import_labels": bool,
}
#: The keys that name a data source; exactly one of them is required.
DATA_SOURCE_KEYS = ("pynapple", "dataset")


class SessionFileError(ValueError):
    """The session file cannot be used as one; the message is for the user."""


@dataclass(frozen=True)
class SessionFile:
    path: Path
    #: A short code for the session, unique among the user's: what ``ethograph unit`` looks it up by.
    id: str | None = None
    name: str | None = None
    pynapple: Path | None = None
    #: The session's ``.nc`` dataset, the other kind of data source.
    dataset: Path | None = None
    alignment: Path | None = None
    #: A table of per-trial metadata, joined onto the trials table.
    metadata: Path | None = None
    video: tuple[Path, ...] = ()
    #: The folder the loader looks in for a trial's video: named directly, or the one the ``video`` files share.
    video_folder: Path | None = None
    units: Path | None = None

    @property
    def source(self) -> Path | None:
        """The data source, whichever key named it; ``None`` when its file is missing."""
        return self.pynapple or self.dataset

    #: Whether the labels are loaded with the session; ``None`` leaves it to the user's own preference.
    import_labels: bool | None = None
    #: ``labels.tsv`` beside the session file, when there is one: the labels ``import_labels`` loads.
    labels: Path | None = None
    #: One message per file the session names that does not exist; that key is left unset.
    problems: tuple[str, ...] = ()


def is_session_file_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() == SESSION_FILE_SUFFIX


def load_session_file(path: str | Path) -> SessionFile:
    """Read and validate *path*; raises :class:`SessionFileError` when it is not a usable session file."""
    path = Path(path)
    if not is_session_file_path(path):
        raise SessionFileError(f"{path} is not a session file: expected a {SESSION_FILE_SUFFIX} file")
    if not path.is_file():
        raise SessionFileError(f"Session file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SessionFileError(f"{path} is not a readable JSON file: {exc}") from exc
    if not isinstance(raw, dict):
        raise SessionFileError(f"{path}: a session file is a JSON object")

    unknown = sorted(set(raw) - set(_KEYS))
    if unknown:
        raise SessionFileError(f"{path}: unknown key(s) {', '.join(unknown)} (allowed: {', '.join(_KEYS)})")
    for key, value in raw.items():
        wanted = _KEYS[key]
        # bool is an int to Python, never a version to us.
        if not isinstance(value, wanted) or (isinstance(value, bool) and wanted is not bool):
            names = " or ".join(t.__name__ for t in (wanted if isinstance(wanted, tuple) else (wanted,)))
            raise SessionFileError(f"{path}: '{key}' must be a {names}, got {type(value).__name__}")
    video_raw = raw.get("video", [])
    if isinstance(video_raw, list) and not all(isinstance(item, str) for item in video_raw):
        raise SessionFileError(f"{path}: 'video' must be a folder or a list of paths")
    if "version" not in raw:
        raise SessionFileError(f"{path}: 'version' is required")
    if raw["version"] != SESSION_FILE_VERSION:
        raise SessionFileError(
            f"{path}: version {raw['version']} is not supported (this ethograph reads {SESSION_FILE_VERSION})"
        )
    if sum(key in raw for key in DATA_SOURCE_KEYS) != 1:
        raise SessionFileError(f"{path}: exactly one data source is required ({' or '.join(DATA_SOURCE_KEYS)})")

    problems: list[str] = []

    def resolve(key: str, value: str) -> Path | None:
        candidate = Path(value)
        candidate = candidate if candidate.is_absolute() else path.parent / candidate
        if candidate.exists():
            return candidate.resolve()
        problems.append(f"'{key}' not found: {candidate}")
        return None

    single = {
        key: resolve(key, raw[key]) for key in (*DATA_SOURCE_KEYS, "alignment", "metadata", "units") if key in raw
    }
    videos: tuple[Path, ...] = ()
    video_folder: Path | None = None
    if isinstance(video_raw, str):
        video_folder = resolve("video", video_raw)
        if video_folder is not None and not video_folder.is_dir():
            problems.append(f"'video' is not a folder: {video_folder} (list the files instead)")
            video_folder = None
    else:
        videos = tuple(v for v in (resolve("video", item) for item in video_raw) if v is not None)
        folders = {video.parent for video in videos}
        if len(folders) > 1:
            problems.append("'video' files are in several folders; they have to share one to be found per trial")
        elif folders:
            video_folder = folders.pop()
    beside = path.resolve().parent / LABELS_FILENAME
    return SessionFile(
        import_labels=raw.get("import_labels"),
        labels=beside if beside.is_file() else None,
        path=path.resolve(),
        id=raw.get("id"),
        name=raw.get("name"),
        video=videos,
        video_folder=video_folder,
        problems=tuple(problems),
        **single,
    )
