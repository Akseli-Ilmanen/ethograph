"""The pynapple query layer: what every reader above the file readers speaks.

xarray is storage; a requested variable leaves it as a ``nap.Tsd`` /
``nap.TsdFrame`` on the session clock whose column metadata carries the dim
labels (``individual``, ``keypoint``, ``space``, …). A window is always a
``nap.IntervalSet`` in session-absolute time, and the trials are one of them.
"""

from __future__ import annotations

import warnings
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from typing import Any

import numpy as np
import pynapple as nap
import xarray as xr

from ethograph.features.changepoints import changepoint_mask_times
from ethograph.io import schema

# ---------------------------------------------------------------------------
# xarray → pynapple
# ---------------------------------------------------------------------------


def select_info(obj: nap.Tsd | nap.TsdFrame, **labels: Any) -> nap.Tsd | nap.TsdFrame:
    """The columns of *obj* whose metadata matches every ``key=wanted`` in *labels*.

    The ``.sel`` of the query layer. pynapple has no select-by-metadata-value
    method yet; this is the one place that stands in for it, to be replaced by
    the native method when it exists. A ``Tsd`` has no columns and is returned
    as it is.
    """
    if not isinstance(obj, nap.TsdFrame) or not labels:
        return obj
    mask = np.ones(obj.shape[1], dtype=bool)
    for key, wanted in labels.items():
        mask &= np.isin(np.asarray(obj.get_info(key)), wanted)
    return obj[:, mask]


def is_time_dim(dim: Any) -> bool:
    return "time" in str(dim).lower()


def time_dim_of(da: xr.DataArray) -> str:
    """The dim *da* is sampled along — the one whose name contains ``time``."""
    for dim in da.dims:
        if is_time_dim(dim):
            return str(dim)
    raise ValueError(f"{da.name!r} has no time dim (dims: {da.dims})")


def column_metadata(da: xr.DataArray, time_dim: str) -> dict[str, np.ndarray]:
    """One label per column and per non-time dim of *da*, in C order.

    The order :func:`to_pynapple` flattens the values in, so label ``i`` of
    every dim describes column ``i``. A dim without a coordinate is labelled by
    position, as xarray's ``isel`` would address it.
    """
    dims = [d for d in da.dims if d != time_dim]
    if not dims:
        return {}
    labels = [da.coords[d].values if d in da.coords else np.arange(da.sizes[d]) for d in dims]
    columns = list(product(*labels))
    return {str(d): np.array([c[i] for c in columns]) for i, d in enumerate(dims)}


def to_pynapple(da: xr.DataArray, *, start: float = 0.0) -> nap.Tsd | nap.TsdFrame:
    """*da* as a pynapple object on the session clock.

    *start* is the session time of *da*'s own time zero (a trial's start for a
    trial-local variable). Every non-time dim is flattened into the columns,
    each labelled in the column metadata under its dim's name; a variable with
    a time dim alone becomes a ``Tsd``.
    """
    time_dim = time_dim_of(da)
    da = da.transpose(time_dim, ...)
    t = np.asarray(da.coords[time_dim].values, dtype=np.float64) + start
    values = np.asarray(da.values)
    # One sample spans no time, and pynapple will not derive a support from it.
    support = window(float(t[0]), float(t[0])) if len(t) == 1 else None
    if values.ndim == 1:
        return nap.Tsd(t=t, d=values, time_support=support)
    # Counted, not inferred: a window holding no sample still has its columns.
    flat = values.reshape(len(t), int(np.prod(values.shape[1:])))
    return nap.TsdFrame(t=t, d=flat, time_support=support, metadata=column_metadata(da, time_dim))


def window(t0: float, t1: float) -> nap.IntervalSet:
    """``[t0, t1]`` on the session clock. An ``IntervalSet`` cannot be empty, so a
    zero-width window is a microsecond wide."""
    return nap.IntervalSet(start=t0, end=max(t1, t0 + 1e-6))


# ---------------------------------------------------------------------------
# Trials: one IntervalSet on the session clock
# ---------------------------------------------------------------------------

#: Seconds between consecutive trials on a clock that had to be made up.
SYNTHETIC_GAP_S = 1.0

#: An ``IntervalSet`` joins intervals that touch or overlap, so a trial that
#: runs into the next one ends this long before it.
_EPOCH_GAP_S = 1e-4


def _same_trial(a: Any, b: Any) -> bool:
    return bool(a == b) or str(a) == str(b)


@dataclass(frozen=True, eq=False)
class SessionTrials:
    """Every trial's place on the session clock.

    ``starts`` / ``stops`` are the trials table's own numbers, in the order of
    ``ids``; :attr:`ep` is the same thing as the one ``IntervalSet`` a query is
    restricted by. ``inferred`` says the clock is not a recording's: the times
    were stacked from durations (trials one after another with a gap), either
    by the pairing that wrote the alignment or here, in memory. Such times
    order the trials and are never written out as absolute times.
    ``stops_given`` is ``False`` when a trial's end is the extent of its data
    rather than a number the alignment states.
    """

    ids: tuple[int | str, ...]
    starts: np.ndarray
    stops: np.ndarray
    inferred: bool = False
    stops_given: bool = True

    def __post_init__(self) -> None:
        if not (len(self.ids) == len(self.starts) == len(self.stops)):
            raise ValueError("SessionTrials: ids, starts and stops differ in length")

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def from_intervals(
        cls,
        ids: Sequence[int | str],
        starts: Sequence[float] | np.ndarray,
        stops: Sequence[float] | np.ndarray,
        *,
        inferred: bool = False,
        stops_given: bool = True,
    ) -> SessionTrials:
        return cls(
            tuple(ids),
            np.asarray(starts, dtype=np.float64),
            np.asarray(stops, dtype=np.float64),
            inferred=inferred,
            stops_given=stops_given,
        )

    @classmethod
    def from_alignment(
        cls, alignment: Any, ids: Sequence[int | str], durations: Mapping[int | str, float]
    ) -> SessionTrials:
        """The trials of a session whose data says how long each one is.

        The alignment's start times are the clock when they tell the trials
        apart; a stop it does not state is the end of that trial's data. When
        they do not (no alignment, or every trial starting at the same
        placeholder time), there is no session clock: the trials are laid one
        after another, :data:`SYNTHETIC_GAP_S` apart, and flagged ``inferred``.
        """
        ids = list(ids)
        length = np.array([float(durations[t]) for t in ids], dtype=np.float64)
        starts = np.array([float(alignment.start_time(t)) for t in ids], dtype=np.float64)
        given = np.array([np.nan if (s := alignment.stop_time(t)) is None else float(s) for t in ids])
        if len(ids) > 1 and len(np.unique(starts)) < len(ids):
            known = np.where(np.isnan(given), length, given - starts)
            span = np.where(known > 0, known, length)
            starts = np.concatenate([[0.0], np.cumsum(span + SYNTHETIC_GAP_S)[:-1]])
            return cls.from_intervals(ids, starts, starts + span, inferred=True, stops_given=False)
        stops = np.where(np.isnan(given), starts + length, given)
        return cls.from_intervals(
            ids,
            starts,
            stops,
            inferred=bool(getattr(alignment, "timing_inferred", False)),
            stops_given=not bool(np.isnan(given).any()),
        )

    def index(self, trial: Any) -> int | None:
        """Position of *trial* (int/str tolerant), or ``None`` if it has no place on the clock."""
        return next((i for i, tid in enumerate(self.ids) if _same_trial(tid, trial)), None)

    def start(self, trial: Any) -> float:
        """Session time of *trial*'s own time zero; 0.0 for a trial without a place on the clock."""
        idx = self.index(trial)
        return 0.0 if idx is None else float(self.starts[idx])

    def duration(self, trial: Any) -> float:
        """Seconds from *trial*'s start to its stop."""
        idx = self.index(trial)
        if idx is None:
            raise KeyError(f"trial {trial!r} has no place on the session clock")
        return float(self.stops[idx] - self.starts[idx])

    def window(self, trial: Any) -> nap.IntervalSet | None:
        """*trial* as a window, or ``None`` if it has no place on the clock."""
        idx = self.index(trial)
        if idx is None:
            return None
        return window(float(self.starts[idx]), float(self.stops[idx]))

    def bounds(self) -> list[tuple[int | str, float, float]]:
        """``(trial, start, next start)`` in time order: the span whose samples are that trial's."""
        order = np.argsort(self.starts, kind="stable")
        nxt = np.append(self.starts[order][1:], np.inf)
        return [(self.ids[i], float(self.starts[i]), float(n)) for i, n in zip(order, nxt, strict=True)]

    @cached_property
    def ep(self) -> nap.IntervalSet:
        """Every trial as one ``IntervalSet`` in time order, its trial id in the metadata."""
        order = np.argsort(self.starts, kind="stable")
        starts, stops = self.starts[order], self.stops[order].copy()
        if len(starts) > 1:
            stops[:-1] = np.minimum(stops[:-1], starts[1:] - _EPOCH_GAP_S)
        ids = np.array([self.ids[i] for i in order], dtype=object)
        ep = nap.IntervalSet(start=starts, end=stops, metadata={"trial": ids})
        if len(ep) != len(self.ids):
            raise ValueError("SessionTrials: a trial has no duration on the session clock")
        return ep


# ---------------------------------------------------------------------------
# Stores: a session's variables as pynapple objects on the session clock
# ---------------------------------------------------------------------------

#: movement's name for the x/y/z axis. Pynapple columns spelling exactly that
#: get the same dim name, so a space plot, a panel combo and a saved selection
#: mean the same thing whichever backend the session came from.
SPACE_DIM = "space"
_SPACE_COLUMNS = frozenset({"x", "y", "z"})

#: The feature an NWB's pose series are read as, and the dim that tells them apart.
POSE_FEATURE = "pose_estimation"
KEYPOINT_DIM = "keypoint"

_CACHE_BYTES = 512 * 1024 * 1024

#: pynapple keeps time to the nanosecond; two times closer than that are the same sample.
_TIME_RESOLUTION_S = 1e-9


def _pin_dims(da: xr.DataArray, pins: Mapping[str, Any]) -> xr.DataArray | None:
    """*da* with every dim *pins* names reduced to that one value.

    A key **is** a dim of *da* or it is ignored — combos are named after their
    dim, so there is nothing to translate. A labelled dim is selected by label
    (combos hold strings, so a string naming a number is read as that number),
    an unlabelled one by position. ``None`` when a pin names a value the dim
    does not have: an individual the session declares but this variable never
    tracked has no data here, and nothing is the honest answer.
    """
    for dim, value in pins.items():
        if dim not in da.dims or is_time_dim(dim):
            continue
        if dim not in da.coords:
            da = da.isel({dim: int(value)})
            continue
        coord = da.coords[dim]
        if isinstance(value, str) and coord.dtype.kind in "iuf":
            try:
                value = coord.dtype.type(value)
            except ValueError:
                return None
        if value not in coord.values.tolist():
            return None
        da = da.sel({dim: value})
    return da


def _dim_values(obj: nap.TsdFrame, key: str) -> np.ndarray:
    return np.asarray(obj.get_info(key))


def _pins_key(pins: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((str(k), str(v)) for k, v in pins.items()))


def _nbytes(obj: Any) -> int:
    return 0 if obj is None else int(np.asarray(obj.values).nbytes + obj.t.nbytes)


class _Cache:
    """Whole-session results, most recently used last, bounded by their size."""

    def __init__(self) -> None:
        self._items: OrderedDict[Any, tuple[Any, int]] = OrderedDict()

    def get(self, key: Any, build: Callable[[], Any], size: Callable[[Any], int]) -> Any:
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key][0]
        value = build()
        self._items[key] = (value, size(value))
        while len(self._items) > 1 and sum(n for _, n in self._items.values()) > _CACHE_BYTES:
            self._items.popitem(last=False)
        return value

    def clear(self) -> None:
        self._items.clear()


class TrialTreeStore:
    """A ``TrialTree``'s variables on the session clock.

    Storage is one dataset per trial, each on its own clock starting at zero;
    *trials* places them. Asked for one trial, the store answers with that
    trial's own samples, whatever the trials table says its extent is. Asked
    for the session, it lays every trial's samples at its start and cuts each
    where the next trial begins; that assembly is kept, so panning a session
    is a ``restrict`` and not a read of every trial.
    """

    backend = "xarray"

    def __init__(self, dt: Any, trials: SessionTrials | None = None) -> None:
        self._dt = dt
        self.trials = trials
        self._cache = _Cache()
        self._reference: Any = None

    def invalidate(self) -> None:
        """Forget what was assembled: the tree's data changed."""
        self._cache.clear()

    def dataset(self, trial: Any = None) -> xr.Dataset:
        """*trial*'s dataset; with no trial, the first one's — what a question about the session is answered from."""
        if trial is None:
            if self._reference is None:
                # Looked up once: finding the first trial walks every node of the tree.
                self._reference = self._dt.trials[0]
            trial = self._reference
        return self._dt.trial(trial)

    def _start(self, trial: Any) -> float:
        return 0.0 if self.trials is None or trial is None else self.trials.start(trial)

    def dims(self, feature: str, trial: Any = None) -> dict[str, list[str]]:
        ds = self.dataset(trial)
        if feature not in ds.data_vars:
            return {}
        var = ds[feature]
        return {
            str(d): [str(v) for v in (var.coords[d].values if d in var.coords else range(var.sizes[d]))]
            for d in var.dims
            if not is_time_dim(d)
        }

    def ylabel(self, feature: str, trial: Any = None) -> str:
        ds = self.dataset(trial)
        return str(ds[feature].attrs.get("ylabel", feature)) if feature in ds.data_vars else feature

    def get(
        self, feature: str, pins: Mapping[str, Any], ep: nap.IntervalSet | None = None, trial: Any = None
    ) -> nap.Tsd | nap.TsdFrame | None:
        if trial is not None or self.trials is None:
            return self._trial(trial, feature, pins, ep)
        whole = self._cache.get(("get", feature, _pins_key(pins)), lambda: self._session(feature, pins), _nbytes)
        return whole if whole is None or ep is None else whole.restrict(ep)

    def _trial(
        self, trial: Any, feature: str, pins: Mapping[str, Any], ep: nap.IntervalSet | None
    ) -> nap.Tsd | nap.TsdFrame | None:
        ds = self.dataset(trial)
        if feature not in ds.data_vars or not any(is_time_dim(d) for d in ds[feature].dims):
            return None
        da = _pin_dims(ds[feature], pins)
        if da is None:
            return None
        start = self._start(trial)
        if ep is not None:
            # A bound that went to session time and back is off by a rounding error
            # (30.53 - 30 > 0.53), which would drop the sample sitting on it.
            lo, hi = float(ep.start[0]) - start - _TIME_RESOLUTION_S, float(ep.end[-1]) - start + _TIME_RESOLUTION_S
            da = da.sel({time_dim_of(da): slice(lo, hi)})
        return to_pynapple(da, start=start)

    def _session(self, feature: str, pins: Mapping[str, Any]) -> nap.Tsd | nap.TsdFrame | None:
        assert self.trials is not None
        times: list[np.ndarray] = []
        values: list[np.ndarray] = []
        metadata: dict[str, np.ndarray] | None = None
        for trial, start, stop in self.trials.bounds():
            piece = self._trial(trial, feature, pins, None)
            if piece is None or len(piece) == 0:
                continue
            keep = (piece.t >= start) & (piece.t < stop)
            times.append(piece.t[keep])
            values.append(np.asarray(piece.values)[keep])
            if metadata is None and isinstance(piece, nap.TsdFrame):
                metadata = {key: _dim_values(piece, key) for key in piece.metadata_columns}
        if not times:
            return None
        t, d = np.concatenate(times), np.concatenate(values)
        return nap.Tsd(t=t, d=d) if d.ndim == 1 else nap.TsdFrame(t=t, d=d, metadata=metadata)

    def changepoint_times(
        self, feature: str | None, pins: Mapping[str, Any], ep: nap.IntervalSet | None = None, trial: Any = None
    ) -> dict[str, np.ndarray]:
        """Session times at which each changepoint mask of *feature* fires at *pins* (every mask when ``None``)."""
        if trial is not None or self.trials is None:
            found = self._trial_changepoints(trial, feature, pins)
        else:
            found = self._cache.get(
                ("cp", feature, _pins_key(pins)),
                lambda: self._session_changepoints(feature, pins),
                lambda d: sum(v.nbytes for v in d.values()),
            )
        if ep is None:
            return found
        lo, hi = float(ep.start[0]), float(ep.end[-1])
        return {name: t[(t >= lo) & (t <= hi)] for name, t in found.items()}

    def _trial_changepoints(self, trial: Any, feature: str | None, pins: Mapping[str, Any]) -> dict[str, np.ndarray]:
        ds = self.dataset(trial)
        start = self._start(trial)
        return {
            name: changepoint_mask_times(ds[name], pins) + start
            for name in schema.changepoint_vars(ds)
            if feature is None or ds[name].attrs.get("target_feature") == feature
        }

    def _session_changepoints(self, feature: str | None, pins: Mapping[str, Any]) -> dict[str, np.ndarray]:
        assert self.trials is not None
        found: dict[str, list[np.ndarray]] = {}
        for trial, start, stop in self.trials.bounds():
            for name, t in self._trial_changepoints(trial, feature, pins).items():
                found.setdefault(name, []).append(t[(t >= start) & (t < stop)])
        return {name: np.concatenate(pieces) for name, pieces in found.items()}


class DatasetStore(TrialTreeStore):
    """One bare ``xr.Dataset`` read as a session of a single trial starting at zero."""

    def __init__(self, ds: xr.Dataset) -> None:
        super().__init__(None, None)
        self._ds = ds

    def dataset(self, trial: Any = None) -> xr.Dataset:
        return self._ds


def _label_keys(obj: nap.TsdFrame) -> list[str]:
    """The metadata keys of *obj* that are dims: together they tell every column apart.

    Numbers with a fraction describe a column (a rate, a depth) but do not
    name it, so they never count. Metadata that leaves two columns alike is
    not a way to select one, and the frame is selected by its columns instead.
    """
    keys = [str(k) for k in obj.metadata_columns if _dim_values(obj, k).dtype.kind != "f"]
    # A key that only repeats the column names is the column dim written below, on an
    # earlier pass over the same object: it is that dim again, never one more beside the rest.
    columns = [str(c) for c in obj.columns]
    echo = [k for k in keys if [str(v) for v in _dim_values(obj, k)] == columns]
    keys = [k for k in keys if k not in echo]
    if keys and len(set(zip(*(map(str, _dim_values(obj, k)) for k in keys), strict=True))) == obj.shape[1]:
        return keys
    return echo[:1]


def column_dims(feature_objs: Mapping[str, Any]) -> dict[str, list[str]]:
    """The dims each multi-column pynapple feature is selected by, written into its metadata.

    This is the **single authority** for those names: the catalog builds its
    combos from them, ``feature_dims()`` reports them and ``select()`` reads
    the selection stored under them. A ``TsdFrame`` whose metadata already
    tells its columns apart (``individual``, ``keypoint``, ``space``, …) is
    selected by exactly those keys, like the dims of an xarray variable.
    Any other frame gets one dim for its columns, named as xarray would:
    ``x``/``y``/``z`` columns are movement's ``space``; objects sharing a
    column tuple share one dim; a lone object gets ``{name}_columns``. A
    ``TsdTensor`` has no metadata to write on and is listed only.
    """
    dims: dict[str, list[str]] = {}
    groups: dict[tuple, list[str]] = {}
    for name, obj in feature_objs.items():
        if isinstance(obj, nap.TsdFrame):
            keys = _label_keys(obj)
            if keys:
                dims[name] = keys
                continue
            cols = tuple(obj.columns)
        elif isinstance(obj, nap.TsdTensor):
            # Rendering flattens everything past the time axis, so the axis the
            # user picks from is that flattened one.
            cols = tuple(str(i) for i in range(int(np.prod(obj.shape[1:]))))
        else:
            continue
        groups.setdefault(cols, []).append(name)

    used: set[str] = {key for keys in dims.values() for key in keys}
    for cols, names in groups.items():
        if {str(c) for c in cols} <= _SPACE_COLUMNS:
            dim_name = SPACE_DIM
        elif len(names) == 1:
            dim_name = f"{names[0]}_columns"
        else:
            dim_name = "columns"
        base, suffix = dim_name, 2
        while dim_name in used and dim_name != SPACE_DIM:
            dim_name = f"{base}_{suffix}"
            suffix += 1
        used.add(dim_name)
        for name in names:
            dims[name] = [dim_name]
            obj = feature_objs[name]
            if isinstance(obj, nap.TsdFrame):
                with warnings.catch_warnings():
                    # "columns" is also an attribute of the frame; it is only ever read with get_info.
                    warnings.simplefilter("ignore", UserWarning)
                    obj.set_info(**{dim_name: np.asarray(cols)})
    return dims


class PynappleStore:
    """A session's pynapple objects, already on the session clock.

    *pose_names* are the objects that are one keypoint each (an NWB's
    ``PoseEstimationSeries``): together they are read as the one feature
    :data:`POSE_FEATURE` with a ``keypoint`` dim beside their own.
    """

    backend = "pynapple"

    def __init__(self, data: dict, trials: SessionTrials | None = None, pose_names: Sequence[str] = ()) -> None:
        self.data = data
        self.trials = trials
        self._objs = {k: v for k, v in data.items() if isinstance(v, (nap.Tsd, nap.TsdFrame, nap.TsdTensor))}
        self._dims = column_dims(self._objs)
        self.keypoints = [name for name in pose_names if name in self._objs]

    def invalidate(self) -> None:
        """Nothing is assembled: every answer is a ``restrict`` of the session's own object."""

    def _labels(self, name: str) -> dict[str, np.ndarray]:
        """Per dim of *name*, one label per column."""
        obj = self._objs[name]
        keys = self._dims.get(name, [])
        if isinstance(obj, nap.TsdTensor):
            return {keys[0]: np.array([str(i) for i in range(int(np.prod(obj.shape[1:])))])}
        return {key: _dim_values(obj, key) for key in keys}

    def dims(self, feature: str, trial: Any = None) -> dict[str, list[str]]:
        if feature == POSE_FEATURE:
            if not self.keypoints:
                return {}
            # The keypoints' own dims first: the first dim is the one a panel expands into axis items.
            return {**self.dims(self.keypoints[0]), KEYPOINT_DIM: list(self.keypoints)}
        if feature not in self._objs:
            return {}
        return {key: list(dict.fromkeys(str(v) for v in labels)) for key, labels in self._labels(feature).items()}

    def ylabel(self, feature: str, trial: Any = None) -> str:
        return feature

    def _window(self, ep: nap.IntervalSet | None, trial: Any) -> nap.IntervalSet | None:
        if ep is None and trial is not None and self.trials is not None:
            return self.trials.window(trial)
        return ep

    def get(
        self, feature: str, pins: Mapping[str, Any], ep: nap.IntervalSet | None = None, trial: Any = None
    ) -> nap.Tsd | nap.TsdFrame | None:
        ep = self._window(ep, trial)
        if feature == POSE_FEATURE:
            keypoint = pins.get(KEYPOINT_DIM)
            if keypoint in self.keypoints:
                return self._one(str(keypoint), pins, ep)
            return self._all_keypoints(pins, ep)
        if feature not in self._objs:
            return None
        return self._one(feature, pins, ep)

    def _one(self, name: str, pins: Mapping[str, Any], ep: nap.IntervalSet | None) -> nap.Tsd | nap.TsdFrame | None:
        obj = self._objs[name]
        if ep is not None:
            obj = obj.restrict(ep)
        if isinstance(obj, nap.Tsd):
            return obj
        labels = self._labels(name)
        wanted: dict[str, Any] = {}
        for key, values in labels.items():
            if key not in pins:
                continue
            # Combos hold strings; the label itself may be a number.
            match = next((v for v in values if str(v) == str(pins[key])), None)
            if match is None:
                return None
            wanted[key] = match
        if isinstance(obj, nap.TsdTensor):
            obj = nap.TsdFrame(t=obj.t, d=np.asarray(obj.values).reshape(len(obj), -1), metadata=labels)
        return select_info(obj, **wanted)

    def _all_keypoints(self, pins: Mapping[str, Any], ep: nap.IntervalSet | None) -> nap.TsdFrame | None:
        """Every keypoint side by side: one frame with a ``keypoint`` label per column."""
        time: np.ndarray | None = None
        blocks: list[np.ndarray] = []
        metadata: dict[str, list[Any]] = {KEYPOINT_DIM: []}
        for name in self.keypoints:
            piece = self._one(name, pins, ep)
            if piece is None or len(piece) == 0:
                continue
            if time is None:
                time = piece.t
            values = np.asarray(piece.values).reshape(len(piece), -1)
            blocks.append(values)
            metadata[KEYPOINT_DIM] += [name] * values.shape[1]
            for key in self._dims.get(name, []) if isinstance(piece, nap.TsdFrame) else []:
                metadata.setdefault(key, []).extend(_dim_values(piece, key))
        if time is None:
            return None
        return nap.TsdFrame(t=time, d=np.column_stack(blocks), metadata=metadata)

    def changepoint_times(
        self, feature: str | None, pins: Mapping[str, Any], ep: nap.IntervalSet | None = None, trial: Any = None
    ) -> dict[str, np.ndarray]:
        """Session times of each changepoint ``TsGroup`` targeting *feature* (every group when ``None``).

        A ``TsGroup`` has no keypoint/individual dims to pin, so *pins* is not read.
        """
        ep = self._window(ep, trial)
        found: dict[str, np.ndarray] = {}
        for key, group in self.data.items():
            if not isinstance(group, nap.TsGroup):
                continue
            meta = group.metadata
            units = schema.changepoint_units(meta)
            if not units:
                continue
            target = meta["target_feature"].iloc[0] if "target_feature" in meta.columns else None
            if feature is not None and target is not None and target != feature:
                continue
            times = [np.empty(0, dtype=np.float64)]
            for uid in units:
                ts = group[uid] if ep is None else group[uid].restrict(ep)
                fired = np.asarray(ts.values).astype(bool) if isinstance(ts, nap.Tsd) else slice(None)
                times.append(np.asarray(ts.t, dtype=np.float64)[fired])
            found[key] = np.unique(np.concatenate(times))
        return found
