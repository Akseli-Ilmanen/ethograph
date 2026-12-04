"""Data loading utilities for the ethograph GUI."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import xarray as xr
from movement.io import load_dataset
from movement.kinematics import (
    compute_acceleration,
    compute_pairwise_distances,
    compute_speed,
    compute_velocity,
)

import ethograph as eto
from ethograph.io import schema
from ethograph.io.catalog import (
    DataCatalog,
    SessionLoader,
    catalog_from_pynapple,
    catalog_from_xarray,
)
from ethograph.io.metadata_table import (
    TABULAR_METADATA_EXTS,
    empty_metadata_df,
    load_metadata_df,
    load_metadata_tsv,
    metadata_tsv_path,
)
from ethograph.io.netcdf import netcdf_engine
from ethograph.io.nwb_alignment import (
    EmpytAlignment,
    TableAlignment,
    _coerce_trial_id,
    discover_nwb,
    make_nwb_alignment,
)
from ethograph.io.query import SessionTrials, TrialTreeStore, is_time_dim
from ethograph.io.session_layout import (
    SETTINGS_DIRNAME,
    adopt_legacy_files,
    alignment_path,
    root_nwb_files,
    session_dir_of,
)
from ethograph.io.time_model import SourceCollection
from ethograph.io.trialtree import TrialTree
from ethograph.io.validation import validate_datatree
from ethograph.labels.converters import (
    PynappleLabelConverter,
    resolve_labels_tsv,
)
from ethograph.labels.tsv_store import init_empty_labels

logger = logging.getLogger(__name__)


@dataclass
class LoadResult:
    """Everything ``load_dataset`` returns — no dt.attrs transport."""

    dt: Any = None  # TrialTree (or None for NWB-only path)
    trial_ids: list[int | str] = field(default_factory=lambda: [1])
    nwb_alignment: Any = field(default_factory=EmpytAlignment)
    metadata_df: pd.DataFrame = field(default_factory=lambda: empty_metadata_df([1]))
    metadata_path: str | None = None
    all_labels_df: pd.DataFrame = field(default_factory=lambda: init_empty_labels([]))
    labels_file_path: str | None = None  # Path to the source labels TSV
    catalog: DataCatalog = None
    data_loader: Any = None
    source_collection: SourceCollection = field(default_factory=SourceCollection)
    nwb_local: str | None = None
    nwb_video_folder: str | None = None
    pynapple_data: dict | None = None


def _detect_audio_rate(audio_path: str) -> float:
    """Detect sample rate from an audio file via audioio."""
    from audioio import AudioLoader

    from ethograph.io.audio_extract import resolve_audio_path

    with AudioLoader(resolve_audio_path(audio_path)) as loader:
        return float(loader.rate)


def _is_pynapple_file(file_path: str) -> bool:
    """An ``.npz`` or ``.nwb`` file: read through pynapple. Folders go through the session dispatch."""
    return Path(file_path).suffix.lower() in {".npz", ".nwb"}


def _has_pynapple_files(folder: Path) -> bool:
    """pynapple objects anywhere under *folder*, ignoring the session's own ``.ethograph/``."""
    return any(p for p in folder.glob("**/*.npz") if SETTINGS_DIRNAME not in p.relative_to(folder).parts)


def _resolve_alignment(source_path: str | Path, alignment_path: str | Path | None = None):
    """Resolve alignment source with priority order.

    An explicit ``alignment_path`` (user-specified alignment NWB, e.g. the
    throwaway alignment built for drag-and-dropped media) wins over all
    discovery below.

    For source ``.nwb`` files: use the source NWB directly. Trials and
    ImageSeries (media paths, stream rates) are read from the source.
    Falls back to a sidecar metadata TSV for timing if the source has
    no trials table.

    For other source paths (``.nc``, ``.npz``, pynapple folders):
    1. Sidecar ``.ethograph/alignment.nwb``.
    2. Sidecar metadata TSV with ``start_time`` and ``stop_time``.
    """
    if alignment_path and Path(alignment_path).exists():
        return make_nwb_alignment(alignment_path)

    source = Path(source_path)

    def _tsv_timing_alignment(path: Path):
        try:
            if not path.exists() or not path.is_file():
                return None
            df = load_metadata_tsv(path)
            required = {"start_time", "stop_time"}
            if not required.issubset(df.columns):
                return None
            return TableAlignment(df)
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning("Failed to read timing TSV %s: %s", path, e)
            return None

    if source.suffix.lower() == ".nwb" and source.exists():
        source_alignment = make_nwb_alignment(source)
        if not source_alignment.trials_df.empty:
            return source_alignment
        sidecar_tsv = metadata_tsv_path(source)
        tsv_alignment = _tsv_timing_alignment(sidecar_tsv)
        if tsv_alignment is not None:
            return tsv_alignment
        return source_alignment

    sidecar_nwb = discover_nwb(source)
    if sidecar_nwb is not None and Path(sidecar_nwb).exists():
        return make_nwb_alignment(sidecar_nwb)

    sidecar_tsv = metadata_tsv_path(source)
    tsv_alignment = _tsv_timing_alignment(sidecar_tsv)
    if tsv_alignment is not None:
        return tsv_alignment

    return EmpytAlignment()


# ---------------------------------------------------------------------------
# Pynapple loading (.npz, folders)
# ---------------------------------------------------------------------------


def _trial_ids_from_ep(trials_ep) -> list[int | str]:
    """Trial ids carried on the IntervalSet metadata, else 1-based indices."""
    if trials_ep is None:
        return [1]
    meta = getattr(trials_ep, "metadata", None)
    if meta is not None and "trial" in meta:
        return [_coerce_trial_id(t) for t in meta["trial"]]
    return list(range(1, len(trials_ep) + 1))


def _trials_from_ep(trials_ep, trial_ids: list[int | str], alignment) -> SessionTrials | None:
    """The alignment's trials ``IntervalSet`` as the session's trials; ``None`` when it has none."""
    if trials_ep is None:
        return None
    return SessionTrials.from_intervals(
        trial_ids, trials_ep.start, trials_ep.end, inferred=bool(alignment.timing_inferred)
    )


def trial_durations(dt: TrialTree) -> dict[int | str, float]:
    """How far each trial's data runs on its own clock: the last sample of its longest time coord."""
    durations: dict[int | str, float] = {}
    for trial, ds in dt.trial_items():
        ends = [float(ds[c].values[-1]) for c in ds.coords if is_time_dim(c) and ds[c].ndim == 1 and ds[c].size]
        durations[trial] = max(ends, default=0.0)
    return durations


def tree_loader(dt: TrialTree, catalog: DataCatalog, alignment) -> SessionLoader:
    """The loader of a ``.nc`` session: its tree placed on the session clock by *alignment*."""
    trials = SessionTrials.from_alignment(alignment or EmpytAlignment(), dt.trials, trial_durations(dt))
    return SessionLoader(TrialTreeStore(dt, trials), catalog)


def _pynapple_sidecar_alignment(folder: Path) -> Path | None:
    """``.ethograph/alignment.nwb`` beside a pynapple source, or one folder up.

    A session's pynapple objects often sit in their own subfolder
    (``behav/pynapple/units.npz``) while the session's ``.ethograph/`` — the
    one the ``.nc`` and the GUI settings share — is in ``behav/``. Nearest
    wins; nothing further up is searched, since two folders up is another
    session's territory.
    """
    for candidate in (folder, folder.parent):
        sidecar = candidate / ".ethograph" / "alignment.nwb"
        if sidecar.exists():
            return sidecar
    return None


def _load_pynapple_dataset(
    file_path: str,
    metadata_path: str | None = None,
    alignment_path: str | None = None,
    labels_path: str | None = None,
) -> LoadResult:
    """Load a pynapple .npz file or folder.

    **The alignment NWB is the only trial-timing source.** A trials
    IntervalSet inside the data (``trials.npz``) is never read for timing —
    the cover page offers to convert one into ``.ethograph/alignment.nwb``
    when no alignment exists (see ``alignment_from_trials_ep``). The metadata
    file is purely additive: a tabular file matched on its ``trial`` column;
    anything else is ignored with a log line.
    """
    from ethograph.io.pynapple import load_nap_data

    data, _detected_ep = load_nap_data(file_path)

    sidecar = _pynapple_sidecar_alignment(session_dir_of(file_path))
    if alignment_path and Path(alignment_path).exists():
        nwb_path = alignment_path
    elif sidecar is not None:
        nwb_path = str(sidecar)
    elif Path(file_path).suffix.lower() == ".nwb":
        # .nwb sources are read directly — no sidecar needed.
        nwb_path = file_path
    else:
        nwb_path = None
    if alignment_path and not Path(alignment_path).exists():
        logger.warning(
            "Alignment NWB not found: %s — falling back to %s",
            alignment_path,
            nwb_path or "no alignment",
        )
        # Losing the alignment silently degrades everything downstream (no
        # trial timing, no media) — the user must see it, not just the log.
        fallback = f"sidecar {nwb_path}" if nwb_path else "NO alignment — trial timing and media unavailable"
        from ethograph.gui.notify import notify

        notify(
            f"Alignment NWB not found: {alignment_path}\nFalling back to {fallback}.",
            severity="warning",
        )

    sio = make_nwb_alignment(nwb_path)

    trials_ep = sio.trials_ep
    if trials_ep is not None and len(trials_ep) == 0:
        trials_ep = None

    trial_ids = _trial_ids_from_ep(trials_ep)
    trials = _trials_from_ep(trials_ep, trial_ids, sio)

    catalog = catalog_from_pynapple(data, source_path=file_path)
    loader = SessionLoader.for_pynapple(data, catalog, trials)

    converter = PynappleLabelConverter(data)
    all_labels_df = converter.resolve_labels(
        source_path=file_path,
        trial_ids=trial_ids,
        labels_path=Path(labels_path) if labels_path else None,
    )

    # Metadata: a tabular file joined on its trial column, else whatever
    # extra columns the alignment trials table itself carries. Non-tabular
    # metadata paths (e.g. a stale trials.npz) contribute nothing.
    tabular_metadata_path = metadata_path
    if metadata_path is not None and Path(metadata_path).suffix.lower() not in TABULAR_METADATA_EXTS:
        logger.info(
            "metadata_path %s is not a tabular file — ignored (metadata joins on a 'trial' column)", metadata_path
        )
        tabular_metadata_path = None
    resolved_metadata_df, resolved_metadata_path = load_metadata_df(
        metadata_path=tabular_metadata_path,
        nwb_alignment=sio,
        trial_ids=trial_ids,
    )

    # Determine which labels file path was used
    from ethograph.labels.tsv_store import labels_tsv_path

    tsv_path = Path(labels_path) if labels_path else labels_tsv_path(Path(file_path))
    labels_file_path = str(tsv_path) if tsv_path.exists() else None

    return LoadResult(
        dt=None,
        trial_ids=trial_ids,
        nwb_alignment=sio,
        metadata_df=resolved_metadata_df,
        metadata_path=resolved_metadata_path,
        all_labels_df=all_labels_df,
        labels_file_path=labels_file_path,
        catalog=catalog,
        data_loader=loader,
        source_collection=_build_source_collection_pynapple(data, trials),
        pynapple_data=data,
    )


def _load_trialtree(
    file_path: str,
    metadata_path: str | None = None,
    alignment_path: str | None = None,
    labels_path: str | None = None,
) -> LoadResult:
    """Load a TrialTree or xarray.Dataset from a .nc file."""
    return _load_trialtree_from(file_path, metadata_path, alignment_path, labels_path)


def _check_individuals_against_session(catalog: DataCatalog, sio, file_path: str) -> None:
    """A dataset may name a subset of the session's individuals, never anyone else.

    The session record owns the list; the dim only restricts which individuals a
    feature can show. An unknown name is a typo or the wrong session, so it is a
    load error naming the names.
    """
    declared = [str(v) for v in getattr(sio, "individuals", [])]
    combo = catalog.individual_combo
    if not declared or combo is None:
        return
    unknown = [str(v) for v in catalog.combo_values(combo) if str(v) not in declared]
    if unknown:
        raise ValueError(
            f"{Path(file_path).name} names individuals {unknown} that the session record does not "
            f"declare ({declared}). Edit the session's individuals or the dataset's {combo!r} coordinate."
        )


def _open_trialtree(file_path: str, trials: pd.DataFrame | None = None) -> TrialTree:
    """A ``.nc`` as a TrialTree.

    A plain Dataset (no trial nodes) is on the session clock: given the alignment's
    *trials* table with several distinct starts, it is sliced into those trials
    (one long recording, one video per trial); otherwise it is one trial (a movement
    file, say).
    """
    dt = eto.open(file_path)
    if not dt.children or not any(node.ds is not None and "trial" in node.ds.attrs for node in dt.children.values()):
        ds = xr.open_dataset(file_path, engine=netcdf_engine(file_path))
        if trials is not None and len(trials) > 1 and trials["start_time"].nunique() > 1:
            dt = TrialTree.from_continuous(ds, trials)
        else:
            dt = _wizard_ds_to_continuous_dt(ds)
        dt._source_path = file_path
    return dt


class AmbiguousSessionError(ValueError):
    """A session folder holds several ``.nc`` files: versions of one dataset, and nobody said which.

    The remedy is a line in the user's ``ignore_files`` (``gui_settings.yaml``, on
    the start page); the message spells it out and ``candidates`` lets the GUI
    offer it as a button.
    """

    def __init__(self, folder: Path, candidates: list[Path]) -> None:
        self.folder = folder
        self.candidates = candidates
        names = ", ".join(p.name for p in candidates)
        oldest = min(candidates, key=lambda p: p.stat().st_mtime).name
        super().__init__(
            f"{folder} holds {names}. One session has one dataset, so these are versions of one file. "
            f"Exclude the old ones in gui_settings.yaml, e.g.   ignore_files: [{oldest}]   "
            "(the start page's More tools ▸ Excluded files list… does it for you), or name the one to use with source:."
        )


def _not_ignored(files: list[Path], ignore: Sequence[str]) -> list[Path]:
    return [p for p in files if not any(fnmatch(p.name, pattern) for pattern in ignore)]


def _load_trialtree_from(
    file_path: str,
    metadata_path: str | None,
    alignment_path: str | None,
    labels_path: str | None,
) -> LoadResult:
    sio = _resolve_alignment(file_path, alignment_path=alignment_path)
    dt = _open_trialtree(file_path, sio.trials_df)
    resolved_metadata_df, resolved_metadata_path = load_metadata_df(
        source_path=file_path,
        metadata_path=metadata_path,
        nwb_alignment=sio,
        trial_ids=dt.trials,
    )

    catalog = catalog_from_xarray(dt.itrial(0), dt, nwb_alignment=sio)
    _check_individuals_against_session(catalog, sio, file_path)

    # TODO: ugly, rewreite with better validation, notify code.
    errors = validate_datatree(dt)
    if errors:
        error_msg = "\n".join(f"• {e}" for e in errors)
        suffix_msg = "\n\nSee documentation: XXX"
        msg = "Validation failed:\n" + error_msg + suffix_msg
        from ethograph.gui.notify import notify_dialog

        notify_dialog(msg, "error", "Validation Error")
        raise ValueError(msg)

    # Determine which labels file path was used
    from ethograph.labels.tsv_store import labels_tsv_path

    tsv_path = Path(labels_path) if labels_path else labels_tsv_path(Path(file_path))
    labels_file_path = str(tsv_path) if tsv_path.exists() else None

    all_labels_df = resolve_labels_tsv(file_path, dt.trials, labels_path=tsv_path if labels_path else None)
    loader = tree_loader(dt, catalog, sio)

    return LoadResult(
        dt=dt,
        trial_ids=dt.trials,
        nwb_alignment=sio,
        metadata_df=resolved_metadata_df,
        metadata_path=resolved_metadata_path,
        all_labels_df=all_labels_df,
        labels_file_path=labels_file_path,
        catalog=catalog,
        data_loader=loader,
        source_collection=_build_source_collection_xarray(dt, loader.trials),
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def load_features_dataset(
    file_path: str,
    progress_callback: Callable[[str], None] | None = None,
    metadata_path: str | None = None,
    alignment_path: str | None = None,
    labels_path: str | None = None,
    ignore: Sequence[str] = (),
) -> LoadResult:
    """Load a session from its folder, or from a file in it.

    Supports ``.nc`` (NetCDF), ``.nwb``, ``.npz``, pynapple folders.

    Parameters
    ----------
    metadata_path
        Optional path to a TSV/CSV/Excel file with per-trial metadata,
        joined on its ``trial`` column. Metadata only — trial timing always
        comes from the alignment NWB.
    alignment_path
        Optional explicit alignment NWB. Overrides sidecar discovery — used
        for the user-specified alignment field and drag-and-dropped media.
    labels_path
        Optional explicit labels TSV. Overrides the session folder's
        ``labels.tsv`` — used for the user-specified "Import labels" path.
    ignore
        File-name globs never read from a session folder's root (the user's
        ``ignore_files``): old versions of a dataset. A file named explicitly as
        *file_path* is loaded regardless.

    Returns a :class:`LoadResult` with dt, labels, catalog, and metadata.
    """
    adopt_legacy_files(file_path, labels=labels_path is None, metadata=metadata_path is None)
    kwargs = dict(metadata_path=metadata_path, alignment_path=alignment_path, labels_path=labels_path)

    if Path(file_path).is_dir():
        return _load_session_folder(Path(file_path), ignore=ignore, **kwargs)
    if _is_pynapple_file(file_path):
        return _load_pynapple_dataset(file_path, **kwargs)
    if file_path.endswith(".nc"):
        return _load_trialtree(file_path, **kwargs)

    raise ValueError(
        f"Unsupported file type: {Path(file_path).suffix!r}. Expected a session folder, or a .nc, .nwb or .npz file."
    )


def _load_session_folder(
    folder: Path,
    metadata_path: str | None = None,
    alignment_path: str | None = None,
    labels_path: str | None = None,
    ignore: Sequence[str] = (),
) -> LoadResult:
    """A session folder: its root ``.nwb``, its one ``.nc``, its pynapple files, or its alignment alone.

    One backend per folder: a root ``.nwb`` beside ``.nc`` or ``.npz`` files is refused.
    One dataset per folder: several root ``.nc`` files are versions of one dataset and
    raise :class:`AmbiguousSessionError` until the user's ``ignore_files`` names the
    old ones. A folder with none of these but ``.ethograph/alignment.nwb`` is a
    media-only session — trials from the alignment, no features yet.
    """
    kwargs = dict(metadata_path=metadata_path, alignment_path=alignment_path, labels_path=labels_path)
    nwbs = _not_ignored(root_nwb_files(folder), ignore)
    ncs = _not_ignored(sorted(p for p in folder.glob("*.nc") if p.is_file()), ignore)
    pynapple = _has_pynapple_files(folder)
    if nwbs and (ncs or pynapple):
        others = [p.name for p in ncs] or ["pynapple files"]
        raise ValueError(f"{folder} holds {nwbs[0].name} beside {', '.join(others)}: one backend per session folder")
    if len(nwbs) > 1:
        raise ValueError(f"{folder} holds several .nwb files ({', '.join(p.name for p in nwbs)}); open one of them")
    if nwbs:
        return _load_pynapple_dataset(str(nwbs[0]), **kwargs)
    if len(ncs) > 1:
        raise AmbiguousSessionError(folder, ncs)
    if ncs:
        return _load_trialtree_from(str(ncs[0]), **kwargs)
    if pynapple:
        return _load_pynapple_dataset(str(folder), **kwargs)
    if alignment_path and Path(alignment_path).exists() or alignment_path_of(folder).is_file():
        return _load_alignment_only(folder, **kwargs)
    raise ValueError(
        f"{folder} is not a session: no .ethograph/alignment.nwb, no .nwb, and no .nc or .npz files. "
        "Drop its media on the start page or run the Data wizard to make it one."
    )


def alignment_path_of(folder: Path) -> Path:
    return alignment_path(folder)


def _load_alignment_only(
    folder: Path,
    metadata_path: str | None = None,
    alignment_path: str | None = None,
    labels_path: str | None = None,
) -> LoadResult:
    """A session with media and trials but no features: everything comes from the alignment."""
    nwb_path = alignment_path if alignment_path and Path(alignment_path).exists() else str(alignment_path_of(folder))
    sio = make_nwb_alignment(nwb_path)
    trials_ep = sio.trials_ep
    if trials_ep is not None and len(trials_ep) == 0:
        trials_ep = None
    trial_ids = _trial_ids_from_ep(trials_ep)
    trials = _trials_from_ep(trials_ep, trial_ids, sio)
    data: dict = {}
    catalog = catalog_from_pynapple(data, source_path=folder)
    resolved_metadata_df, resolved_metadata_path = load_metadata_df(
        source_path=str(folder),
        metadata_path=metadata_path,
        nwb_alignment=sio,
        trial_ids=trial_ids,
    )
    from ethograph.labels.tsv_store import labels_tsv_path

    tsv_path = Path(labels_path) if labels_path else labels_tsv_path(folder)
    return LoadResult(
        dt=None,
        trial_ids=trial_ids,
        nwb_alignment=sio,
        metadata_df=resolved_metadata_df,
        metadata_path=resolved_metadata_path,
        all_labels_df=resolve_labels_tsv(folder, trial_ids, labels_path=tsv_path if labels_path else None),
        labels_file_path=str(tsv_path) if tsv_path.exists() else None,
        catalog=catalog,
        data_loader=SessionLoader.for_pynapple(data, catalog, trials),
        source_collection=_build_source_collection_pynapple(data, trials),
        pynapple_data=data,
    )


# ---------------------------------------------------------------------------
# SourceCollection builders
# ---------------------------------------------------------------------------


def _build_source_collection_pynapple(data: dict, trials: SessionTrials | None = None) -> SourceCollection:
    """Build SourceCollection from pynapple objects."""
    import pynapple as nap

    from ethograph.io.time_sources import PynappleSource, TsGroupSource

    sc = SourceCollection()
    for key, obj in data.items():
        if isinstance(obj, (nap.Tsd, nap.TsdFrame, nap.TsdTensor)):
            sc.add(PynappleSource(key, obj))
        elif isinstance(obj, nap.TsGroup):
            # Spikes are not a plotted feature, but they bound the session.
            sc.add(TsGroupSource(key, obj))
    sc.set_trials(trials)
    return sc


def _build_source_collection_xarray(dt: TrialTree, trials: SessionTrials | None = None) -> SourceCollection:
    """Build SourceCollection from a TrialTree's xarray datasets."""
    from ethograph.io.time_sources import XarrayTrialSource
    from ethograph.utils.xr_utils import get_time_coord

    sc = SourceCollection()
    ds = dt.itrial(0)
    for var_name in ds.data_vars:
        da = ds[var_name]
        tc = get_time_coord(da)
        if tc is not None:
            sc.add(XarrayTrialSource(var_name, ds, tc.name))
    sc.set_trials(trials)
    return sc


# ---------------------------------------------------------------------------
# Wizard helpers
# ---------------------------------------------------------------------------


def _wizard_ds_to_continuous_dt(ds: xr.Dataset) -> TrialTree:
    """Wrap a single xr.Dataset as a one-trial TrialTree."""
    trial_ds = ds.copy()
    trial_ds.attrs["trial"] = 1
    return TrialTree.from_datasets([trial_ds], validate=False)


def _wizard_single_media_helper(
    dt,
    video_path=None,
    pose_path=None,
    audio_path=None,
    video_offset: float | None = None,
    audio_offset: float | None = None,
    nwb_dir: Path | None = None,
    duration: float | None = None,
):
    """Create a minimal NWB alignment file for a single-trial wizard.

    Parameters
    ----------
    nwb_dir:
        Directory in which to write ``.ethograph/alignment.nwb``.
        Should be the directory of the output ``.nc`` file so that
        ``discover_nwb`` finds the sidecar on next load.
        Falls back to the media-file parent when not supplied.
    duration:
        Explicit trial length in seconds.  Required when no video/pose/audio
        is supplied (e.g. an ephys-only drop), since the alignment cannot
        then infer timing from media files.
    """
    from ethograph.io.pairing import pair_media

    row: dict = {"trial": 1, "start_time": 0.0}
    if duration is not None:
        row["stop_time"] = float(duration)

    if video_path is not None:
        row["video_cam-1"] = str(video_path)
        if video_offset is not None and video_offset != 0.0:
            row["video_cam-1_start"] = float(video_offset)

    if pose_path is not None:
        row["pose_cam-1"] = str(pose_path)

    if audio_path is not None:
        row["audio_mic-1"] = str(audio_path)
        if audio_offset is not None and audio_offset != 0.0:
            row["audio_mic-1_start"] = float(audio_offset)

    trial_table = pd.DataFrame([row])

    if isinstance(dt, xr.DataTree):
        fps = dt.itrial(0).attrs.get("fps")
    elif isinstance(dt, xr.Dataset):
        fps = dt.attrs.get("fps")
    else:
        fps = None

    stream_rates: dict[str, float] = {}
    if fps is not None:
        if video_path:
            stream_rates["video"] = float(fps)
        if pose_path:
            stream_rates["pose"] = float(fps)
    if audio_path:
        stream_rates["audio"] = _detect_audio_rate(audio_path)

    ref_path = video_path or pose_path or audio_path
    output_dir = nwb_dir if nwb_dir is not None else (Path(ref_path).parent if ref_path else Path.cwd())

    nwb_path = output_dir / ".ethograph" / "alignment.nwb"
    pair_media(
        trial_table,
        stream_rates=stream_rates,
        output_path=nwb_path,
        pose_fps=fps,
    )

    return dt


def wizard_single_from_pose(
    video_path,
    fps,
    pose_path,
    source_software,
    video_offset: float | None = None,
    output_nc_path: str | Path | None = None,
):
    """Create a minimal TrialTree from pose or bounding-box data."""
    try:
        ds = load_dataset(
            pose_path,
            fps=fps,
            source_software=source_software,
        )
    except (OSError, ValueError, KeyError):
        from ethograph.gui.notify import notify_dialog

        notify_dialog(
            f"Failed to load data from {pose_path}. Please check the file and try again.",
            "error",
            "Load Error",
        )
        raise

    ds["velocity"] = schema.describe(compute_velocity(ds.position), schema.KINEMATIC_FEATURE, is_egocentric=False)
    ds["speed"] = schema.describe(compute_speed(ds.position), schema.KINEMATIC_FEATURE, is_egocentric=False)
    ds["acceleration"] = schema.describe(
        compute_acceleration(ds.position), schema.KINEMATIC_FEATURE, is_egocentric=False
    )

    if "keypoint" in ds.coords and len(ds.keypoint) > 1:
        compute_pairwise_distances(ds.position, dim="keypoint", pairs="all")

    if len(ds.individual) > 1:
        compute_pairwise_distances(ds.position, dim="individual", pairs="all")

    nwb_dir = Path(output_nc_path).parent if output_nc_path else None
    _wizard_single_media_helper(
        ds, video_path=video_path, pose_path=pose_path, video_offset=video_offset, nwb_dir=nwb_dir
    )
    return ds


def npy_feature_dataset(npy_path: str | Path, data_sr: float, time_dim: str = "time") -> xr.Dataset:
    """A ``.npy`` array as one ``data`` feature on a ``(time_dim, variable)`` grid.

    The longer axis is time; a 1-D array is a single variable.
    """
    data = np.load(npy_path)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.ndim != 2:
        raise ValueError(f"{Path(npy_path).name}: expected a 1-D or 2-D array, got shape {data.shape}")
    if data.shape[0] < data.shape[1]:
        data = data.T
    time_coords = np.arange(data.shape[0]) / data_sr
    return xr.Dataset(
        data_vars={"data": ([time_dim, "variable"], data)},
        coords={time_dim: time_coords},
    )


def wizard_single_from_npy_file(
    video_path,
    fps,
    npy_path,
    data_sr,
    individuals=None,
    video_motion: bool = False,
    video_offset: float | None = None,
    output_nc_path: str | Path | None = None,
):
    if individuals is None:
        individuals = [
            "individual 1",
            "individual 2",
            "individual 3",
            "individual 4",
        ]

    ds = npy_feature_dataset(npy_path, data_sr).assign_coords(individuals=individuals)
    ds.attrs["fps"] = fps

    if video_motion and video_path is not None:
        from ethograph.features.movement import extract_packet_motion

        ds["video_motion"] = extract_packet_motion(video_path, fps=ds.attrs["fps"], time_coord_name="time_video")

    nwb_dir = Path(output_nc_path).parent if output_nc_path else None
    _wizard_single_media_helper(ds, video_path=video_path, video_offset=video_offset, nwb_dir=nwb_dir)
    return ds


def _ephys_session_duration(
    ephys_path: str | Path | None,
    neurons_path: str | Path | None,
) -> float:
    """Session length for an ephys-only session, read from the recording itself.

    Without video/audio/pose there is nothing else to infer trial timing from,
    so the ephys file (or the Kilosort output) is the only time anchor.
    """
    from ethograph.io.ephys_loader import load_ephys
    from ethograph.utils.stream_durations import get_kilosort_duration, get_units_npz_duration

    duration = None
    if ephys_path:
        # load_ephys (unlike get_ephys_duration) propagates the real reason a
        # format could not be opened, which is what the user needs to see.
        loader = load_ephys(ephys_path)
        duration = len(loader) / loader.rate

    if not duration and neurons_path:
        neurons = Path(neurons_path)
        duration = get_kilosort_duration(str(neurons)) if neurons.is_dir() else get_units_npz_duration(neurons)

    if not duration or duration <= 0:
        raise ValueError(f"Recording has no readable duration: {ephys_path or neurons_path}")
    return duration


def wizard_single_from_ephys(
    video_path: str | None = None,
    fps: int = 30,
    audio_path: str | None = None,
    individuals: list[str] | None = None,
    video_motion: bool = False,
    video_offset: float | None = None,
    audio_offset: float | None = None,
    output_nc_path: str | Path | None = None,
    ephys_path: str | Path | None = None,
    neurons_path: str | Path | None = None,
):
    if individuals is None:
        individuals = [
            "individual 1",
            "individual 2",
            "individual 3",
            "individual 4",
        ]

    ds = xr.Dataset(coords={"individuals": individuals})
    ds.attrs["fps"] = fps

    if video_motion and video_path is not None:
        from ethograph.features.movement import extract_packet_motion

        ds["video_motion"] = extract_packet_motion(video_path, fps=ds.attrs["fps"], time_coord_name="time_video")

    duration = None
    if not (video_path or audio_path):
        duration = _ephys_session_duration(ephys_path, neurons_path)

    nwb_dir = Path(output_nc_path).parent if output_nc_path else None
    _wizard_single_media_helper(
        ds,
        video_path=video_path,
        audio_path=audio_path,
        video_offset=video_offset,
        audio_offset=audio_offset,
        nwb_dir=nwb_dir,
        duration=duration,
    )
    return ds


def wizard_single_from_audio(
    video_path,
    fps,
    audio_path,
    individuals=None,
    video_motion: bool = False,
    audio_sr: int = 44100,
    video_offset: float | None = None,
    output_nc_path: str | Path | None = None,
):
    if individuals is None:
        individuals = [
            "individual 1",
            "individual 2",
            "individual 3",
            "individual 4",
        ]

    ds = xr.Dataset(coords={"individuals": individuals})
    ds.attrs["fps"] = fps

    if video_motion and video_path is not None:
        from ethograph.features.movement import extract_packet_motion

        ds["video_motion"] = extract_packet_motion(video_path, fps=ds.attrs["fps"], time_coord_name="time_video")

    nwb_dir = Path(output_nc_path).parent if output_nc_path else None
    _wizard_single_media_helper(
        ds,
        video_path=video_path,
        audio_path=audio_path,
        video_offset=video_offset,
        nwb_dir=nwb_dir,
    )
    return ds
