"""The catalog (what a session offers) and the loader (how it is read).

- ``DataCatalog``: the features, dims and streams available — builds the combo boxes.
- ``SessionLoader``: feature + dim selections + a window of the plot axis → ``PlotData``.

One loader for every backend: the file readers end at a store
(``ethograph.io.query``) that answers in pynapple objects on the session clock,
and the loader is the one place the plot axis's clock is applied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Protocol, runtime_checkable

import numpy as np

from ethograph.io import schema
from ethograph.io.query import (
    KEYPOINT_DIM,
    POSE_FEATURE,
    DatasetStore,
    PynappleStore,
    SessionTrials,
    TrialTreeStore,
    window,
)

if TYPE_CHECKING:
    import xarray as xr

    from ethograph.io.trialtree import TrialTree


#: Dim spellings that select an individual animal, most-preferred first.
#: movement (v0.17+) is singular; datasets built by the older wizard wrote the
#: plural. **A combo is always named after the dim it selects from** — neither
#: spelling is renamed to the other, so a selection key is always a real dim
#: and ``.sel()`` needs no translation. Renaming one of them is what let a
#: panel's selections look complete to ``_sanitize_selections`` while leaving
#: a dim free in the loader.
INDIVIDUAL_DIMS = ("individual", "individuals")

#: Dim spellings that select a keypoint, most-preferred first — movement's
#: singular and the older plural, read as they are (see ``INDIVIDUAL_DIMS``).
KEYPOINT_DIMS = ("keypoint", "keypoints")


# ---------------------------------------------------------------------------
# PlotData — universal rendering output: (T,) or (T, D)
# ---------------------------------------------------------------------------


@dataclass
class PlotData:
    """Source-agnostic data ready for rendering."""

    time: np.ndarray
    data: np.ndarray  # (T,) or (T, D)
    dim_labels: list[str] | None = None
    title: str = ""
    ylabel: str = ""
    color_data: np.ndarray | None = None
    changepoints: dict[str, np.ndarray] | None = None


# ---------------------------------------------------------------------------
# ComboSpec + DataCatalog — what's available
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ComboSpec:
    """A selectable dimension: name + allowed values.

    ``placeholder`` marks values the catalog invented because the data names
    none (a pynapple folder's ``individual_0``): they fill the combo, but they
    are never what the data *declares*.
    """

    name: str
    values: tuple[str, ...]
    placeholder: bool = False


@dataclass
class DataCatalog:
    """Unified catalog of available features, dimensions, and streams.

    Built by ``catalog_from_xarray`` / ``catalog_from_pynapple`` /
    ``catalog_from_nwb``.  The GUI creates combo boxes from ``combos``
    and uses the loader returned alongside this catalog for data access.
    """

    combos: dict[str, ComboSpec] = field(default_factory=dict)
    features: list[str] = field(default_factory=list)
    changepoints: list[str] = field(default_factory=list)
    cameras: list[str] = field(default_factory=list)
    mics: list[str] = field(default_factory=list)

    def combo_values(self, name: str) -> tuple[str, ...]:
        spec = self.combos.get(name)
        return spec.values if spec else ()

    @property
    def individual_combo(self) -> str | None:
        """Name of the combo selecting an individual, in this dataset's own
        spelling — ``None`` when it has no individual dim. Ask for it rather
        than hardcoding either spelling."""
        return next((n for n in INDIVIDUAL_DIMS if n in self.combos), None)

    def feature_choices(self) -> list[str]:
        """The canonical GUI feature list — the SINGLE source used by the
        features combo, the add-panel popup, and panel creation, so a feature
        offered anywhere is displayable everywhere."""
        spec = self.combos.get("features")
        if spec is not None and spec.values:
            return [str(v) for v in spec.values]
        return [str(f) for f in self.features]

    def to_type_vars_dict(self) -> dict:
        """Backwards-compatible dict for existing GUI combo creation."""
        tvd: dict[str, Any] = {}
        for name, spec in self.combos.items():
            tvd[name] = np.array(spec.values) if spec.values else []
        tvd["features"] = self.features
        if self.changepoints:
            tvd["changepoints"] = self.changepoints
        if self.cameras:
            tvd["cameras"] = np.array(self.cameras)
        if self.mics:
            tvd["mics"] = np.array(self.mics)
        return tvd


# ---------------------------------------------------------------------------
# NWB data records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TimeSeriesRecord:
    """Metadata for one TimeSeries discovered inside an NWB file."""

    path: str
    name: str
    neurodata_type: str
    description: str
    shape: tuple[int, ...]
    dtype: str
    unit: str
    rate: float | None
    starting_time: float | None
    n_timestamps: int | None
    timestamps_range: tuple[float, float] | None

    @property
    def duration(self) -> float | None:
        if self.rate and self.starting_time is not None:
            return self.shape[0] / self.rate
        if self.timestamps_range:
            return self.timestamps_range[1] - self.timestamps_range[0]
        return None

    @property
    def time_range(self) -> tuple[float, float] | None:
        if self.timestamps_range:
            return self.timestamps_range
        if self.rate and self.starting_time is not None:
            end = self.starting_time + self.shape[0] / self.rate
            return (self.starting_time, end)
        return None

    @property
    def is_regularly_sampled(self) -> bool:
        return self.rate is not None

    def time_to_slice(self, t_start: float, t_stop: float) -> slice:
        if self.rate and self.starting_time is not None:
            i0 = int((t_start - self.starting_time) * self.rate)
            i1 = int((t_stop - self.starting_time) * self.rate)
            return slice(max(i0, 0), min(i1, self.shape[0]))
        raise ValueError("Irregular timestamps: use np.searchsorted on the timestamps dataset")


@dataclass(frozen=True, slots=True)
class TimeIntervalsRecord:
    """Metadata for one TimeIntervals table discovered inside an NWB file."""

    path: str
    name: str
    neurodata_type: str
    description: str
    n_rows: int
    column_names: tuple[str, ...]
    time_range: tuple[float, float] | None


# ---------------------------------------------------------------------------
# DataLoader protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class DataLoader(Protocol):
    """Backend-agnostic data access."""

    @property
    def backend(self) -> str: ...

    @property
    def catalog(self) -> DataCatalog: ...

    def select(
        self,
        feature: str,
        selections: dict[str, str],
        t0: float,
        t1: float,
        color_variable: str | None = None,
    ) -> PlotData | None: ...

    def feature_dims(self, feature: str) -> dict[str, list[str]]: ...

    # Convenience properties — delegate to catalog
    @property
    def features(self) -> list[str]: ...

    @property
    def dims(self) -> dict[str, np.ndarray]: ...

    @property
    def changepoint_names(self) -> list[str]: ...

    def get_type_vars(self) -> dict: ...


# ---------------------------------------------------------------------------
# Shared mixin: catalog-backed convenience properties
# ---------------------------------------------------------------------------


class _CatalogMixin:
    """Delegates metadata properties to a DataCatalog."""

    _catalog: DataCatalog

    @property
    def catalog(self) -> DataCatalog:
        return self._catalog

    @property
    def features(self) -> list[str]:
        return self._catalog.features

    @property
    def dims(self) -> dict[str, np.ndarray]:
        return {n: np.array(s.values) for n, s in self._catalog.combos.items() if n != "features"}

    @property
    def changepoint_names(self) -> list[str]:
        return self._catalog.changepoints

    def get_type_vars(self) -> dict:
        return self._catalog.to_type_vars_dict()


# ---------------------------------------------------------------------------
# SessionLoader — the one loader, over either store
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DisplayClock:
    """What the plot axis currently speaks, as the loader needs to know it.

    ``offset`` is added to an axis time to reach session time. ``trial`` is the
    one trial the axis shows (trial / label / sequence windows), or ``None``
    when it spans the session.
    """

    offset: float = 0.0
    trial: int | str | None = None


SESSION_CLOCK = DisplayClock()


def _fired_at(time: np.ndarray, events: np.ndarray) -> np.ndarray:
    """Which samples of *time* an event of *events* falls on (the nearest one)."""
    fired = np.zeros(len(time), dtype=bool)
    if len(events) and len(time):
        right = np.clip(np.searchsorted(time, events), 0, len(time) - 1)
        left = np.clip(right - 1, 0, len(time) - 1)
        fired[np.where(np.abs(time[left] - events) < np.abs(time[right] - events), left, right)] = True
    return fired


def _columns(obj: Any, dims: list[str]) -> tuple[np.ndarray, list[str] | None]:
    """A selected pynapple object as ``(T,)`` / ``(T, D)`` values plus one label per column.

    Columns are named after the dims that still tell them apart; a single
    column is a plain ``(T,)`` series.
    """
    values = np.asarray(obj.values)
    if values.ndim == 1:
        return values, None
    if values.shape[1] == 1:
        return values[:, 0], None
    keys = [k for k in obj.metadata_columns if k in dims]
    labels = {k: [str(v) for v in np.asarray(obj.get_info(k))] for k in keys}
    varying = [k for k in keys if len(set(labels[k])) > 1]
    if not varying:
        return values, [str(c) for c in obj.columns]
    return values, ["_".join(parts) for parts in zip(*(labels[k] for k in varying), strict=True)]


class SessionLoader(_CatalogMixin):
    """Feature access for the GUI and the pipelines, over a session's store.

    The store answers in pynapple objects on the session clock, whatever file
    backs it. Callers pass ``t0, t1`` on the plot axis, which is trial-local
    whenever the window is trial-based (trial / label / sequence) and
    session-absolute only in session scope. **The shift between the two happens
    here and nowhere else**: the query is moved onto the session clock before
    the store is asked, and the answer's times are moved back. The clock is
    *pulled* per call from a provider the GUI installs, so trial and scope
    changes need no re-sync; with no provider the loader speaks the session
    clock.
    """

    def __init__(
        self,
        store: TrialTreeStore | PynappleStore,
        catalog: DataCatalog,
        clock: Callable[[], DisplayClock] | None = None,
    ) -> None:
        self._store = store
        self._catalog = catalog
        self._clock = clock

    @classmethod
    def for_dataset(cls, ds: xr.Dataset, catalog: DataCatalog | None = None) -> SessionLoader:
        """A loader over one bare dataset: a single trial starting at zero."""
        return cls(DatasetStore(ds), catalog if catalog is not None else _auto_catalog_xarray(ds))

    @classmethod
    def for_pynapple(
        cls, data: dict, catalog: DataCatalog | None = None, trials: SessionTrials | None = None
    ) -> SessionLoader:
        """A loader over a session's pynapple objects."""
        if catalog is None:
            catalog = catalog_from_pynapple(data)
        keypoints = catalog.combo_values(KEYPOINT_DIM) if POSE_FEATURE in catalog.features else ()
        return cls(PynappleStore(data, trials, pose_names=keypoints), catalog)

    @property
    def backend(self) -> str:
        return self._store.backend

    @property
    def store(self) -> TrialTreeStore | PynappleStore:
        return self._store

    @property
    def trials(self) -> SessionTrials | None:
        return self._store.trials

    def set_clock(self, provider: Callable[[], DisplayClock] | None) -> None:
        """Install the callable that says which clock the plot axis speaks."""
        self._clock = provider

    def clock(self) -> DisplayClock:
        return SESSION_CLOCK if self._clock is None else self._clock()

    def trial_clock(self, trial: Any) -> DisplayClock:
        """The clock of an axis showing *trial* alone, starting at zero."""
        trials = self._store.trials
        return DisplayClock(0.0 if trials is None else trials.start(trial), trial)

    def at_trial(self, trial: Any) -> SessionLoader:
        """This session read on *trial*'s own clock: ``select(feature, sel)`` is that trial, from zero."""
        clock = self.trial_clock(trial)
        return SessionLoader(self._store, self._catalog, lambda: clock)

    def with_tree(self, dt: TrialTree, catalog: DataCatalog | None = None) -> SessionLoader:
        """This session read from another tree: a downsampled copy, or one that gained variables."""
        return SessionLoader(TrialTreeStore(dt, self.trials), catalog or self._catalog, self._clock)

    def display_offset(self) -> float:
        """Seconds to add to an axis time to reach session time."""
        return self.clock().offset

    def invalidate(self) -> None:
        """The session's data changed under the loader (a feature was added, a trial rewritten)."""
        self._store.invalidate()

    def feature_dims(self, feature: str) -> dict[str, list[str]]:
        return self._store.dims(feature, self.clock().trial)

    def select(
        self,
        feature: str,
        selections: dict[str, str],
        t0: float | None = None,
        t1: float | None = None,
        color_variable: str | None = None,
    ) -> PlotData | None:
        """*feature* at *selections* over ``[t0, t1]`` of the plot axis (the whole axis when ``None``)."""
        clock = self.clock()
        ep = None if t0 is None or t1 is None else window(t0 + clock.offset, t1 + clock.offset)
        obj = self._store.get(feature, selections, ep, clock.trial)
        if obj is None or len(obj) == 0:
            return None
        time = np.asarray(obj.t, dtype=np.float64)
        data, dim_labels = _columns(obj, list(self._store.dims(feature, clock.trial)))

        color_data = None
        changepoints = None
        if data.ndim == 1:
            if color_variable:
                color_data = self._color(color_variable, selections, ep, clock.trial)
            # The same reading a click snaps to (get_cp_times): the changepoints
            # targeting this feature, at this panel's selections.
            fired = self._store.changepoint_times(feature, selections, ep, clock.trial)
            changepoints = {name: _fired_at(time, events) for name, events in fired.items()} or None

        return PlotData(
            time=time - clock.offset,
            data=data,
            dim_labels=dim_labels,
            title=feature,
            ylabel=self._store.ylabel(feature, clock.trial),
            color_data=color_data,
            changepoints=changepoints,
        )

    def _color(self, variable: str, selections: dict[str, str], ep: Any, trial: Any) -> np.ndarray | None:
        """The colour of each sample: *variable* reduced to its colour channels.

        The panel's selections are sanitized against its FEATURE's dims only, so
        a dim the colour variable alone carries arrives unjudged: free, or
        pinned to a value from another dataset. Both are settled the way
        ``_sanitize_selections`` settles extra feature dims — pin to the first
        value. The channels themselves stay free: the dim named ``RGB``, else
        the one 3- or 4-wide dim the panel does not select on.
        """
        dims = self._store.dims(variable, trial)
        channels = [d for d in dims if d.upper() in _HIDDEN_DIMS] or [
            d for d, values in dims.items() if d not in selections and len(values) in (3, 4)
        ][:1]
        pins: dict[str, str] = {}
        for dim, values in dims.items():
            if dim in channels or not values:
                continue
            wanted = selections.get(dim)
            if wanted is not None and str(wanted) in values:
                pins[dim] = wanted
            elif wanted is not None or len(values) > 1:
                pins[dim] = values[0]
        obj = self._store.get(variable, pins, ep, trial)
        if obj is None or len(obj) == 0:
            return None
        return _columns(obj, list(dims))[0]

    def get_cp_times(
        self,
        feature: str | None = None,
        selections: dict[str, Any] | None = None,
        t0: float | None = None,
        t1: float | None = None,
    ) -> np.ndarray:
        """Changepoint times of *feature* at *selections*, on the plot axis.

        Exactly the marks :meth:`select` draws for that feature at those
        selections. ``t0``/``t1`` (plot axis) restrict the answer to a window.
        """
        clock = self.clock()
        ep = None if t0 is None or t1 is None else window(t0 + clock.offset, t1 + clock.offset)
        fired = self._store.changepoint_times(feature, selections or {}, ep, clock.trial)
        if not fired:
            return np.array([], dtype=np.float64)
        return np.unique(np.concatenate(list(fired.values()))).astype(np.float64) - clock.offset


# Dimensions that are internal to color variables — never show as user combos
_HIDDEN_DIMS = frozenset({"RGB", "RGBA"})

# Variables that are never user-selectable features
_EXCLUDED_VARS = frozenset({"onset_s", "offset_s", "labels", "individual", "boundary_events"})


def _feature_vars(ds: xr.Dataset) -> list[str]:
    """All data_vars with a time dimension, minus changepoints and internal vars."""
    features = []
    for name, var in ds.data_vars.items():
        if name in _EXCLUDED_VARS:
            continue
        if schema.is_changepoint(var):
            continue
        if any("time" in str(d).lower() for d in var.dims):
            features.append(name)
    return features


def _auto_catalog_xarray(ds: xr.Dataset) -> DataCatalog:
    """Quick catalog from a Dataset when no TrialTree is available."""
    from ethograph.io.validation import find_temporal_dims

    combos: dict[str, ComboSpec] = {}

    # Named first so the individual leads the combo row; the name is the dim's
    # own, never renamed (see INDIVIDUAL_DIMS).
    _ind_dim = next((n for n in INDIVIDUAL_DIMS if n in ds.coords), None)
    if _ind_dim is not None:
        vals = tuple(ds.coords[_ind_dim].values.astype(str))
        combos[_ind_dim] = ComboSpec(_ind_dim, vals)

    features_list = _feature_vars(ds)
    changepoints_list = schema.changepoint_vars(ds)

    if features_list:
        combos["features"] = ComboSpec("features", tuple(features_list))

    for name in find_temporal_dims(ds):
        if name in combos or name.upper() in _HIDDEN_DIMS:
            continue
        if name in ds.coords:
            coord = ds.coords[name]
            if coord.dtype.kind in ("U", "S", "O"):
                vals = tuple(coord.values.astype(str))
            else:
                vals = tuple(str(v) for v in coord.values)
        else:
            vals = tuple(str(i) for i in range(ds.sizes[name]))
        combos[name] = ComboSpec(name, vals)

    return DataCatalog(
        combos=combos,
        features=features_list,
        changepoints=changepoints_list,
    )


# ---------------------------------------------------------------------------
# Catalog builders
# ---------------------------------------------------------------------------


def catalog_from_xarray(ds: xr.Dataset, dt: TrialTree, nwb_alignment=None) -> DataCatalog:
    """Build a DataCatalog from an xarray Dataset + TrialTree."""
    from ethograph.io.validation import find_temporal_dims

    combos: dict[str, ComboSpec] = {}

    # Named first so the individual leads the combo row; the name is the dim's
    # own, never renamed (see INDIVIDUAL_DIMS).
    _ind_dim = next((n for n in INDIVIDUAL_DIMS if n in ds.coords), None)
    if _ind_dim is not None:
        vals = tuple(ds.coords[_ind_dim].values.astype(str))
        combos[_ind_dim] = ComboSpec(_ind_dim, vals)

    features_list = _feature_vars(ds)
    changepoints_list = schema.changepoint_vars(ds)

    if features_list:
        combos["features"] = ComboSpec("features", tuple(features_list))

    extra_dims = find_temporal_dims(ds)
    for name in extra_dims:
        if name in combos or name.upper() in _HIDDEN_DIMS:
            continue
        if name in ds.coords:
            coord = ds.coords[name]
            if coord.dtype.kind in ("U", "S", "O"):
                vals = tuple(coord.values.astype(str))
            else:
                vals = tuple(str(v) for v in coord.values)
        else:
            vals = tuple(str(i) for i in range(ds.sizes[name]))
        combos[name] = ComboSpec(name, vals)

    sio = nwb_alignment or getattr(dt, "nwb_alignment", None)
    cameras = list(sio.cameras) if sio and sio.cameras else []
    mics = list(sio.mics) if sio and sio.mics else []

    return DataCatalog(
        combos=combos,
        features=features_list,
        changepoints=changepoints_list,
        cameras=cameras,
        mics=mics,
    )


def _find_pose_series_names(nwb_path: str | Path) -> list[str]:
    """Scan an NWB file with h5py and return PoseEstimationSeries leaf names."""
    import h5py

    hits: list[str] = []

    def _visit(name: str, obj: Any) -> None:
        ndt = obj.attrs.get("neurodata_type", "")
        if isinstance(ndt, bytes):
            ndt = ndt.decode()
        if ndt == "PoseEstimationSeries":
            hits.append(name.rsplit("/", 1)[-1])

    with h5py.File(nwb_path, "r") as f:
        f.visititems(_visit)
    return hits


def _discover_pose_keypoints(source_path: str | Path) -> set[str]:
    """Find PoseEstimationSeries names from NWB files at *source_path*.

    *source_path* can be a ``.nwb`` file, a ``.npz`` file (scans sibling
    NWB files), or a folder (scans contained NWB files).
    """
    p = Path(source_path)
    nwb_files: list[Path] = []
    if p.suffix == ".nwb" and p.is_file():
        nwb_files.append(p)
    elif p.is_dir():
        nwb_files.extend(p.glob("*.nwb"))
    elif p.is_file():
        nwb_files.extend(p.parent.glob("*.nwb"))

    keypoint_names: set[str] = set()
    for nwb in nwb_files:
        try:
            keypoint_names.update(_find_pose_series_names(nwb))
        except Exception:
            continue
    return keypoint_names


def catalog_from_pynapple(
    data: dict,
    *,
    source_path: str | Path | None = None,
) -> DataCatalog:
    """Build a DataCatalog from pynapple objects.

    Parameters
    ----------
    source_path
        Path to the original data source (``.nwb``, ``.npz``, or folder).
        When provided, NWB files are scanned for ``PoseEstimationSeries``
        to create a ``keypoint`` combo from matching pynapple keys.
    """
    import pynapple as nap

    pose_names: set[str] = set()
    if source_path is not None:
        pose_names = _discover_pose_keypoints(source_path)

    features: list[str] = []
    changepoints: list[str] = []
    keypoint_names: list[str] = []
    for key, obj in data.items():
        if isinstance(obj, nap.TsGroup):
            if schema.changepoint_units(obj.metadata):
                changepoints.append(key)
        elif isinstance(obj, (nap.Tsd, nap.TsdFrame, nap.TsdTensor)):
            (keypoint_names if key in pose_names else features).append(key)
    keypoint_names = sorted(keypoint_names)
    if keypoint_names:
        features.insert(0, POSE_FEATURE)

    # The store names every dim; the combos are read off it, so every combo
    # the sidebar shows is one ``select()`` actually reads. A dim two features
    # share (x/y/z as ``space``) is one combo, not two fighting over a selection.
    store = PynappleStore(data, pose_names=keypoint_names)
    combos: dict[str, ComboSpec] = {"individual": ComboSpec("individual", ("individual_0",), placeholder=True)}
    for feature in features:
        for dim, values in store.dims(feature).items():
            if dim not in combos or combos[dim].placeholder:
                combos[dim] = ComboSpec(dim, tuple(values))

    if features:
        combos["features"] = ComboSpec("features", tuple(features))

    return DataCatalog(
        combos=combos,
        features=features,
        changepoints=changepoints,
    )
