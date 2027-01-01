"""The trial overview's rows: every trial's labels as rectangles and dashes (Qt-free).

One row per trial, time 0 at the trial's start, so the rows of a session can
be compared at a glance. A state label is a rectangle from onset to offset, a
point label a dash at its onset. Rows are plain values: the panel redraws a
row exactly when it compares unequal to the one on screen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import matplotlib
import pandas as pd

from ethograph.io.metadata_table import MISSING_GROUP, trial_groups
from ethograph.labels.intervals import EVENT_TYPE_POINT, LABELING_AUTOMATED

Rgb = tuple[int, int, int]


@dataclass(frozen=True)
class OverviewRect:
    """A state label: onset to offset, trial-relative seconds."""

    onset_s: float
    offset_s: float
    label_id: int
    name: str
    color: Rgb
    automated: bool


@dataclass(frozen=True)
class OverviewDash:
    """A point label at one trial-relative time."""

    time_s: float
    label_id: int
    name: str
    color: Rgb
    automated: bool


@dataclass(frozen=True)
class OverviewRow:
    trial: int | str
    rects: tuple[OverviewRect, ...] = ()
    dashes: tuple[OverviewDash, ...] = ()

    @property
    def start_s(self) -> float:
        """The earliest label onset in the row (0 for an empty row)."""
        return min([r.onset_s for r in self.rects] + [d.time_s for d in self.dashes], default=0.0)

    @property
    def span_s(self) -> float:
        """From the first label's onset to the last label's end."""
        return self.end_s - self.start_s

    @property
    def is_empty(self) -> bool:
        return not self.rects and not self.dashes

    @property
    def end_s(self) -> float:
        """The latest time anything in the row reaches (0 for an empty row)."""
        ends = [r.offset_s for r in self.rects] + [d.time_s for d in self.dashes]
        return max(ends, default=0.0)


def branches_of(mappings: dict) -> list[int]:
    """The label branches *mappings* has classes in, in order."""
    return sorted({int(info.get("branch", 0)) for label_id, info in mappings.items() if isinstance(label_id, int)})


def branch_mappings(mappings: dict, branch: int | None) -> dict:
    """*mappings* reduced to the classes of *branch*; ``None`` keeps every branch."""
    if branch is None:
        return mappings
    return {label_id: info for label_id, info in mappings.items() if int(info.get("branch", 0)) == branch}


def build_rows(labels_df: pd.DataFrame | None, trials: list, mappings: dict) -> list[OverviewRow]:
    """One row per trial of *trials*, in that order; a trial without labels is an empty row.

    A label whose class is not in *mappings* has no colour and is left out,
    as on the plots. A row is a point label when its class says so or when it
    has no offset.
    """
    rects: dict[str, list[OverviewRect]] = {}
    dashes: dict[str, list[OverviewDash]] = {}
    if labels_df is not None and not labels_df.empty:
        wanted = {str(t) for t in trials}
        methods = labels_df["labeling_method"] if "labeling_method" in labels_df.columns else None
        event_types = labels_df["event_type"] if "event_type" in labels_df.columns else None
        for i, (trial, label, onset, offset) in enumerate(
            zip(labels_df["trial"], labels_df["labels"], labels_df["onset_s"], labels_df["offset_s"], strict=True)
        ):
            key = str(trial)
            label_id = int(label)
            if key not in wanted or label_id == 0 or label_id not in mappings:
                continue
            info = mappings[label_id]
            color: Rgb = tuple(int(c * 255) for c in info["color"][:3])  # type: ignore[assignment]
            name = str(info.get("name", label_id))
            automated = methods is not None and methods.iloc[i] == LABELING_AUTOMATED
            onset, offset = float(onset), float(offset)
            row_type = event_types.iloc[i] if event_types is not None else info.get("event_type")
            if row_type == EVENT_TYPE_POINT or info.get("event_type") == EVENT_TYPE_POINT or not math.isfinite(offset):
                dashes.setdefault(key, []).append(OverviewDash(onset, label_id, name, color, automated))
            else:
                rects.setdefault(key, []).append(OverviewRect(onset, offset, label_id, name, color, automated))
    return [
        OverviewRow(
            trial,
            tuple(sorted(rects.get(str(trial), ()), key=lambda r: (r.onset_s, r.label_id))),
            tuple(sorted(dashes.get(str(trial), ()), key=lambda d: (d.time_s, d.label_id))),
        )
        for trial in trials
    ]


#: How the overview can order its rows, key -> the text shown for it.
SORT_ORDERS = {
    "table": "Trials table order",
    "duration": "Trial duration",
    "label_span": "First to last label",
}


def sort_rows(rows: list[OverviewRow], order: str, durations: dict | None = None) -> list[OverviewRow]:
    """*rows* in the order *order* names (a ``SORT_ORDERS`` key), shortest first, stably.

    ``duration`` reads the trial's own length from *durations* (``{trial: seconds}``);
    ``label_span`` the time from its first label to its last. A trial that has
    no value to sort by (no timing, no labels) goes last, in table order.
    """
    if order not in SORT_ORDERS:
        raise ValueError(f"Unknown trial overview order {order!r} (expected one of {', '.join(SORT_ORDERS)}).")
    if order == "table":
        return list(rows)
    if order == "duration":
        known = durations or {}
        return sorted(rows, key=lambda row: (row.trial not in known, known.get(row.trial, 0.0)))
    return sorted(rows, key=lambda row: (row.is_empty, row.span_s))


@dataclass(frozen=True)
class Condition:
    """A trial's value in the chosen metadata column, and the colour that stands for it."""

    label: str
    color: Rgb


#: The colour of a trial without a value: never one a real value can get.
MISSING_COLOR: Rgb = (205, 205, 205)
#: Up to this many values get distinct hues; more numbers than this are shaded low to high.
_MAX_DISTINCT = 9


def _condition_colors(labels: list[str]) -> list[Rgb]:
    """One colour per value of *labels*, in order."""
    if len(labels) <= _MAX_DISTINCT:
        # tab10 without its grey, which would read as a missing value.
        tab10 = matplotlib.colormaps["tab10"]
        picked = [tab10(i) for i in (0, 1, 2, 3, 4, 5, 6, 8, 9)[: len(labels)]]
    else:
        numbers = pd.to_numeric(pd.Series(labels), errors="coerce")
        if numbers.notna().all() and numbers.abs().max() < math.inf:
            low, high = numbers.min(), numbers.max()
            positions = [(n - low) / ((high - low) or 1.0) for n in numbers]
            picked = [matplotlib.colormaps["viridis"](float(x)) for x in positions]
        else:
            picked = [matplotlib.colormaps["turbo"](i / (len(labels) - 1)) for i in range(len(labels))]
    return [(round(r * 255), round(g * 255), round(b * 255)) for r, g, b, _a in picked]


def _numeric_first(label: str) -> tuple[bool, float, str]:
    number = pd.to_numeric(label, errors="coerce")
    return (True, 0.0, label) if pd.isna(number) else (False, float(number), label)


def trial_conditions(df: pd.DataFrame, column: str, trials: list) -> tuple[list[Condition], list[Condition]]:
    """The condition of each of *trials*, and the legend: every value among them, in order.

    Colours come from the values of the whole table, so filtering the trials
    never recolours the ones that stay.
    """
    every_trial = [*df["trial"], *trials]
    _, labels = trial_groups(df, column, every_trial)
    values = sorted((label for label in labels if label != MISSING_GROUP), key=_numeric_first)
    by_label = {label: Condition(label, color) for label, color in zip(values, _condition_colors(values), strict=True)}
    by_label[MISSING_GROUP] = Condition(MISSING_GROUP, MISSING_COLOR)
    groups, shown = trial_groups(df, column, trials)
    present = set(shown)
    return [by_label[shown[g]] for g in groups], [c for label, c in by_label.items() if label in present]


#: What stretch of a trial a row shows, key -> the text shown for it.
EXTENTS = {
    "labels": "Labelled part",
    "trial": "Whole trial",
}
#: Seconds shown before the first label and after the last one, until the user picks another.
DEFAULT_PAD_S = 1.0


@dataclass(frozen=True)
class RowExtent:
    """The stretch of a trial a row shows, in trial-relative seconds, and the time drawn at x = 0."""

    start_s: float
    end_s: float
    origin_s: float


def row_extent(row: OverviewRow, mode: str, pad_s: float, duration: float | None) -> RowExtent:
    """What *row* shows under *mode* (an ``EXTENTS`` key).

    ``labels``: from *pad_s* before the first label to *pad_s* after the last,
    with the first label's onset at x = 0, so rows line up on where the
    behaviour starts. ``trial``: the whole trial from its start. A trial
    without labels has no labelled part and is shown whole.
    """
    if mode not in EXTENTS:
        raise ValueError(f"Unknown trial overview extent {mode!r} (expected one of {', '.join(EXTENTS)}).")
    if mode == "labels" and not row.is_empty:
        return RowExtent(row.start_s - pad_s, row.end_s + pad_s, row.start_s)
    return RowExtent(0.0, max(duration or 0.0, row.end_s), 0.0)


def spike_unit(selected: list[int]) -> tuple[int | None, str]:
    """The one unit whose spikes the overview draws, and what to tell the user about it.

    One row holds one spike train, so of several selected units only the
    first is drawn, and the note says so.
    """
    if not selected:
        return None, "Select a unit in the neuron table (or filter it down to one) to see its spikes."
    if len(selected) == 1:
        return selected[0], f"Unit {selected[0]}"
    return selected[0], f"{len(selected)} units selected: showing only the first, unit {selected[0]}."


def changed_rows(old: list[OverviewRow], new: list[OverviewRow]) -> list[int] | None:
    """Indices of the rows that differ; ``None`` when the trials themselves changed (rebuild all)."""
    if [r.trial for r in old] != [r.trial for r in new]:
        return None
    return [i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b]


def row_index_at(y: float, n_rows: int) -> int | None:
    """The row under height *y* (row *i* spans ``[i, i + 1)``), or ``None`` outside the rows."""
    index = math.floor(y)
    return index if 0 <= index < n_rows else None


def label_at(row: OverviewRow, t: float, tolerance_s: float = 0.0) -> OverviewRect | OverviewDash | None:
    """What sits at time *t* in *row*: a dash within *tolerance_s* first, else the rectangle under it."""
    near = [d for d in row.dashes if abs(d.time_s - t) <= tolerance_s]
    if near:
        return min(near, key=lambda d: abs(d.time_s - t))
    return next((r for r in row.rects if r.onset_s <= t <= r.offset_s), None)


def describe(item: OverviewRect | OverviewDash) -> str:
    """The hover text of one label."""
    if isinstance(item, OverviewDash):
        return f"{item.name}  ·  at {item.time_s:.3f} s"
    return f"{item.name}  ·  onset {item.onset_s:.3f} s  ·  duration {item.offset_s - item.onset_s:.3f} s"
