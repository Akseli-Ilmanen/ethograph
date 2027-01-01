"""Trial overview: one row of labels per trial, click a row to go there.

A window of its own (**Tools → Labels: Trial overview**) that stays open
while labelling. The rows are the trials the trials table shows — filter the
table and the overview shows that subset — sorted by the time
from the first label to the last, by trial duration, or in the table's order. About fifty
rows are on screen at a time; the wheel and the scroll bar move through the
rest. A row shows the labelled part of its trial — first label to last, with
a padding the user picks, lined up on the first label — or the whole trial
from its start (**Show**); either way every row shares one x
scale, so trials can be compared at a glance. State labels are rectangles in
the label's colour (hover one for its name), point labels
dashes exactly as tall as their row; automated labels are dotted, as on the
plots. The spikes of the unit selected in the neuron table are ticks over
the labels (of several selected units, the first). A click navigates the main GUI to that trial and puts the time
cursor at the time clicked.

What a row holds is decided Qt-free in ``labels/trial_overview.py``; a label
edit redraws only the rows that changed.
"""

from __future__ import annotations

import math
from html import escape

import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import QLineF, QPointF, QRectF, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QPainter
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGraphicsRectItem,
    QHBoxLayout,
    QLabel,
    QScrollBar,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ethograph.io.metadata_table import condition_columns
from ethograph.labels.trial_overview import (
    DEFAULT_PAD_S,
    EXTENTS,
    SORT_ORDERS,
    Condition,
    OverviewRow,
    RowExtent,
    branch_mappings,
    branches_of,
    build_rows,
    changed_rows,
    describe,
    label_at,
    row_extent,
    row_index_at,
    sort_rows,
    spike_unit,
    trial_conditions,
)

from .label_drawing_mixin import _method_style, _point_pen

WINDOW_TITLE = "Trial overview"
_WINDOW_SIZE = (1100, 800)
#: Rows on screen when the overview opens; the rest are a scroll away.
VISIBLE_ROWS = 50
#: Rows one notch of the wheel moves.
_WHEEL_ROWS = 3

#: The part of a row's unit height its labels fill; the rest is the gap between rows.
_ROW_FILL = 0.76
_ROW_MARGIN = (1.0 - _ROW_FILL) / 2.0
_RECT_ALPHA = 180
#: The fewest pixels between two trial ids on the left axis.
_MIN_TICK_PX = 14.0
#: How close (pixels) the cursor has to be to a dash for the hover to name it.
_DASH_HOVER_PX = 4.0
#: Width (pixels) of the strip beside the trial ids that shows each trial's condition.
_STRIP_PX = 14
#: Pixels between the trial ids and what is right of them.
_ID_GAP_PX = 5
#: The most values the legend names; hovering the strip names any of them.
_LEGEND_MAX = 12
_BACKGROUND = "white"
_AXIS_COLOR = (40, 40, 40)
_CURRENT_ROW_COLOR = (0, 0, 0, 28)
#: A rectangle's outline: dark on the white canvas, dotted while the label is automated.
_OUTLINE_COLOR = (60, 60, 60, 200)
_SPIKE_COLOR = (0, 0, 0, 220)
#: Empty time shown left of 0 and right of the longest row, as a fraction of it.
_X_PAD = 0.02


class _RowItem(pg.GraphicsObject):
    """Every label of one trial, painted in one item.

    Painted in the trial's own time; the item sits at ``-origin_s``, so the
    extent's origin lands on x = 0 of the shared axis.
    """

    def __init__(self, index: int, row: OverviewRow, extent: RowExtent):
        super().__init__()
        self._index = index
        self._row = row
        self._extent = extent
        self._spike_times = np.empty(0)
        self._spikes: list[QLineF] = []
        self.setPos(-extent.origin_s, 0.0)

    def set_spikes(self, times: np.ndarray) -> None:
        """Ticks at *times* (seconds from the trial start) inside the row's extent, as tall as its labels."""
        self._spike_times = times
        y0 = self._index + _ROW_MARGIN
        shown = times[(times >= self._extent.start_s) & (times <= self._extent.end_s)]
        self._spikes = [QLineF(t, y0, t, y0 + _ROW_FILL) for t in shown.tolist()]
        self.update()

    def set_row(self, row: OverviewRow, extent: RowExtent) -> None:
        self.prepareGeometryChange()
        self._row = row
        self._extent = extent
        self.setPos(-extent.origin_s, 0.0)
        self.set_spikes(self._spike_times)

    def boundingRect(self) -> QRectF:
        extent = self._extent
        return QRectF(extent.start_s, self._index, max(extent.end_s - extent.start_s, 1e-9), 1.0)

    def paint(self, painter: QPainter, *_args) -> None:
        y0 = self._index + _ROW_MARGIN
        for rect in self._row.rects:
            painter.setPen(pg.mkPen(color=_OUTLINE_COLOR, width=1, style=_method_style(rect.automated)))
            painter.setBrush(QColor(*rect.color, _RECT_ALPHA))
            painter.drawRect(QRectF(rect.onset_s, y0, rect.offset_s - rect.onset_s, _ROW_FILL))
        for dash in self._row.dashes:
            pen = _point_pen(dash.color, dash.automated)
            # Flat caps: a dash ends where its row does, never inside a neighbour.
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            painter.setPen(pen)
            painter.drawLine(QPointF(dash.time_s, y0), QPointF(dash.time_s, y0 + _ROW_FILL))
        if self._spikes:
            painter.setPen(pg.mkPen(color=_SPIKE_COLOR, width=1))
            painter.drawLines(self._spikes)  # type: ignore[call-overload]


#: ``app_state.trial_overview_branch`` when every branch is shown at once.
ALL_BRANCHES = "all"


class _TrialAxis(pg.AxisItem):
    """The left axis: a trial id at the middle of its row, thinned so ids never overlap.

    With conditions set, a strip between the ids and the rows shows each trial's colour.
    """

    def __init__(self):
        super().__init__(orientation="left")
        self.trials: list = []
        self.conditions: list[Condition] = []

    def set_conditions(self, conditions: list[Condition]) -> None:
        """One condition per row, or none at all to hide the strip."""
        self.conditions = conditions
        self.setStyle(tickTextOffset=_ID_GAP_PX + (_STRIP_PX if conditions else 0))

    def drawPicture(self, p, axisSpec, tickSpecs, textSpecs):
        if self.conditions:
            # The rows run downwards, so the axis' range is upside down.
            bottom, top = self.range
            size = self.size()
            row_px = size.height() / (bottom - top)
            strip = QRectF(size.width() - _STRIP_PX, 0.0, _STRIP_PX, size.height())
            for i in range(max(0, math.floor(top)), min(len(self.conditions), math.ceil(bottom))):
                band = QRectF(strip.left(), (i - top) * row_px, _STRIP_PX, row_px)
                p.fillRect(band.intersected(strip), QColor(*self.conditions[i].color))
        super().drawPicture(p, axisSpec, tickSpecs, textSpecs)

    def tickValues(self, minVal, maxVal, size):
        # The rows run downwards, so the axis hands its range over upside down.
        minVal, maxVal = min(minVal, maxVal), max(minVal, maxVal)
        span = maxVal - minVal
        if not self.trials or span <= 0 or size <= 0:
            return []
        step = max(1, math.ceil(_MIN_TICK_PX * span / size))
        first = max(0, math.floor(minVal))
        last = min(len(self.trials), math.ceil(maxVal))
        return [(float(step), [i + 0.5 for i in range(first - first % step, last, step) if i >= first])]

    def tickStrings(self, values, scale, spacing):
        return [str(self.trials[int(v)]) if 0 <= int(v) < len(self.trials) else "" for v in values]


class TrialOverviewPlot(pg.PlotWidget):
    #: Which unit's spikes are drawn, in words; empty while spikes are off.
    spike_note_changed = Signal(str)
    #: The conditions the rows on screen have; empty while no column is chosen.
    legend_changed = Signal(list)

    """The overview itself; ``open_trial_overview`` puts it in its window."""

    def __init__(self, meta, parent=None):
        self._axis = _TrialAxis()
        super().__init__(parent, axisItems={"left": self._axis})
        self.meta = meta
        self.app_state = meta.app_state
        self.rows: list[OverviewRow] = []
        #: A ``SORT_ORDERS`` key.
        self.sort_order = "label_span"
        #: The label branch whose labels the rows hold; ``None`` is every branch at once.
        self.branch: int | None = self._remembered_branch()
        #: An ``EXTENTS`` key: the labelled part of each trial, or the whole of it.
        self.extent_mode = "labels"
        #: Seconds shown either side of the labelled part.
        self.pad_s = DEFAULT_PAD_S
        self.extents: list[RowExtent] = []
        #: Whether the selected units' spikes are drawn over the labels.
        self.show_spikes = True
        self._items: list[_RowItem] = []
        self._x_range = (0.0, 0.0)
        #: What the rows on screen were built from; an unchanged key skips the rebuild.
        self._built_from: tuple | None = None
        #: Rows repainted by the last refresh — every row after a rebuild.
        self.last_redrawn: list[int] = []
        #: What the spike ticks on screen were drawn from.
        self._spikes_from: tuple | None = None
        self.spike_note = ""
        #: The values of the chosen metadata column among the rows, in order.
        self.legend: list[Condition] = []

        self.setBackground(_BACKGROUND)
        for name in ("left", "bottom"):
            axis = self.getPlotItem().getAxis(name)
            axis.setPen(pg.mkPen(_AXIS_COLOR))
            axis.setTextPen(pg.mkPen(_AXIS_COLOR))

        self.plot_item = self.getPlotItem()
        self.vb = self.plot_item.getViewBox()
        self.vb.invertY(True)
        self.plot_item.setMenuEnabled(False)
        self.plot_item.hideButtons()

        self._current_band = QGraphicsRectItem()
        self._current_band.setPen(pg.mkPen(None))
        self._current_band.setBrush(pg.mkBrush(_CURRENT_ROW_COLOR))
        self._current_band.setZValue(-10)
        self._current_band.hide()
        self.plot_item.addItem(self._current_band, ignoreBounds=True)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self.refresh)

        self.scene().sigMouseClicked.connect(self._on_clicked)
        self.scene().sigMouseMoved.connect(self._on_hover)

        # Deferred: a handler sets the current trial's labels before the whole
        # table, and several signals of one edit become one refresh.
        state = self.app_state
        state.trials_changed.connect(self.schedule_refresh)
        state.metadata_df_changed.connect(self.schedule_refresh)
        state.label_intervals_changed.connect(self.schedule_refresh)
        state.trial_changed.connect(self.schedule_refresh)
        meta.plot_container.labels_redraw_needed.connect(self.schedule_refresh)
        ephys = getattr(meta, "ephys_widget", None)
        if ephys is not None:
            ephys.cluster_table.selectionModel().selectionChanged.connect(self.schedule_refresh)
            ephys.unit_rows_changed.connect(self.schedule_refresh)
            ephys.unit_filter_changed.connect(self.schedule_refresh)
            self.app_state.raster_lag_ms_changed.connect(self.schedule_refresh)
        self.refresh()

    # --- Rows ---------------------------------------------------------------

    def schedule_refresh(self, *_args) -> None:
        self._refresh_timer.start()

    def _labels(self):
        """The working labels of the individual the sidebar selects, as the plots draw them."""
        return self.meta.data_widget._subject_intervals(self.app_state._all_labels_df)

    def set_show_spikes(self, show: bool) -> None:
        self.show_spikes = bool(show)
        self._sync_spikes()

    def set_extent(self, mode: str, pad_s: float) -> None:
        """Show the labelled part of every trial (with *pad_s* either side) or the whole trial."""
        self.extent_mode = mode
        self.pad_s = float(pad_s)
        self.refresh()

    def _remembered_branch(self) -> int | None:
        """The branch the user last picked, else (never picked, or not in this mapping) the lowest one shown."""
        saved = self.app_state.get_with_default("trial_overview_branch")
        if saved == ALL_BRANCHES:
            return None
        for branch in branches_of(self.app_state._label_mappings or {}):
            if saved == str(branch):
                return branch
        return min(self.app_state.branch_positions, default=None)

    def set_branch(self, branch: int | None) -> None:
        self.branch = branch
        self.refresh()

    def set_sort_order(self, order: str) -> None:
        self.sort_order = order
        self.refresh()

    def _trial_durations(self, trials: list) -> dict:
        collection = getattr(self.app_state, "source_collection", None)
        if collection is None:
            return {}
        indices = {trial: collection.trial_index(trial) for trial in trials}
        return {trial: collection.trial_range(i).duration for trial, i in indices.items() if i is not None}

    def wheelEvent(self, event) -> None:
        """The wheel moves through the trials; with Ctrl it zooms, as on the other panels."""
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            super().wheelEvent(event)
            return
        notches = event.angleDelta().y() / 120.0
        y0, y1 = self.vb.viewRange()[1]
        shift = -notches * _WHEEL_ROWS
        shift = max(-y0, min(shift, max(len(self.rows), 1) - y1))
        self.vb.setYRange(y0 + shift, y1 + shift, padding=0)
        event.accept()

    def refresh(self) -> None:
        """Bring the rows in line with the labels and the trials table, repainting only what differs."""
        state = self.app_state
        trials = list(state.trials or [])
        mappings = state._label_mappings or {}
        key = (
            id(state._all_labels_df),
            tuple(trials),
            state.selected_individual(),
            id(mappings),
            len(mappings),
            self.sort_order,
            self.branch,
            self.extent_mode,
            self.pad_s,
        )
        if key != self._built_from:
            self._built_from = key
            durations = self._trial_durations(trials)
            shown = branch_mappings(mappings, self.branch)
            rows = sort_rows(build_rows(self._labels(), trials, shown), self.sort_order, durations)
            extents = [row_extent(row, self.extent_mode, self.pad_s, durations.get(row.trial)) for row in rows]
            if changed_rows(self.rows, rows) is None:
                self._rebuild(rows, extents)
            else:
                changed = [
                    i
                    for i, pair in enumerate(zip(rows, extents, strict=True))
                    if pair != (self.rows[i], self.extents[i])
                ]
                for i in changed:
                    self._items[i].set_row(rows[i], extents[i])
                self.rows, self.extents = rows, extents
                self.last_redrawn = changed
            self._fit_x()
        self._sync_conditions()
        self._sync_spikes()
        self._sync_current_row()

    def condition_choices(self) -> list[str]:
        """The metadata columns the trials can be coloured by."""
        df = self.app_state.metadata_df
        return [] if df is None else condition_columns(df)

    def condition_column(self) -> str | None:
        """The chosen metadata column; ``None`` when none is chosen or this table lacks it."""
        saved = self.app_state.get_with_default("trial_overview_condition")
        return saved if saved in self.condition_choices() else None

    def set_condition_column(self, column: str | None) -> None:
        self.app_state.trial_overview_condition = column or ""
        self._sync_conditions()

    def _sync_conditions(self) -> None:
        """Bring the strip in line with the rows, the metadata table and the chosen column."""
        column = self.condition_column()
        conditions: list[Condition] = []
        legend: list[Condition] = []
        if column is not None:
            trials = [row.trial for row in self.rows]
            conditions, legend = trial_conditions(self.app_state.metadata_df, column, trials)
        if conditions != self._axis.conditions:
            self._axis.set_conditions(conditions)
        if legend != self.legend:
            self.legend = legend
            self.legend_changed.emit(legend)

    def _sync_spikes(self) -> None:
        """Draw the selected units' spikes on every row; nothing selected draws none."""
        ephys = getattr(self.meta, "ephys_widget", None)
        units: tuple[int, ...] = ()
        note = ""
        if ephys is not None and self.show_spikes:
            unit, note = spike_unit(ephys.focused_unit_ids())
            units = () if unit is None else (unit,)
        if note != self.spike_note:
            self.spike_note = note
            self.spike_note_changed.emit(note)
        pad_s = self.pad_s if self.extent_mode == "labels" else 0.0
        key = (
            units,
            pad_s,
            self.app_state.get_with_default("raster_lag_ms"),
            tuple(row.trial for row in self.rows),
            id(self._items[0]) if self._items else None,
        )
        if key == self._spikes_from:
            return
        self._spikes_from = key
        trials = [row.trial for row in self.rows]
        spikes = ephys.trial_spikes(list(units), trials, pad_s) if ephys and units else {}
        empty = np.empty(0)
        for item, row in zip(self._items, self.rows, strict=True):
            item.set_spikes(spikes.get(row.trial, empty))

    def _rebuild(self, rows: list[OverviewRow], extents: list[RowExtent]) -> None:
        for item in self._items:
            self.plot_item.removeItem(item)
        self.rows, self.extents = rows, extents
        self._axis.trials = [row.trial for row in rows]
        self._items = [_RowItem(i, row, extent) for i, (row, extent) in enumerate(zip(rows, extents, strict=True))]
        for item in self._items:
            self.plot_item.addItem(item)
        self.last_redrawn = list(range(len(rows)))
        n = max(len(rows), 1)
        self.vb.setLimits(yMin=0.0, yMax=float(n))
        self.vb.setYRange(0.0, float(min(n, VISIBLE_ROWS)), padding=0)
        self._axis.picture = None
        self._axis.update()

    def _fit_x(self) -> None:
        """Show every row's extent on the shared axis, whenever that span changes."""
        lows = [extent.start_s - extent.origin_s for extent in self.extents]
        highs = [extent.end_s - extent.origin_s for extent in self.extents]
        x_range = (min(lows, default=0.0), max(max(highs, default=0.0), 1.0))
        origin = "first label" if self.extent_mode == "labels" else "trial start"
        self.plot_item.setLabel("bottom", f"time from {origin}", units="s")
        if x_range == self._x_range:
            return
        self._x_range = x_range
        pad = (x_range[1] - x_range[0]) * _X_PAD
        self.vb.setLimits(xMin=x_range[0] - pad, xMax=x_range[1] + pad)
        self.vb.setXRange(x_range[0] - pad, x_range[1] + pad, padding=0)

    def _sync_current_row(self) -> None:
        current = str(getattr(self.app_state, "trials_sel", None))
        index = next((i for i, row in enumerate(self.rows) if str(row.trial) == current), None)
        if index is None:
            self._current_band.hide()
            return
        self._current_band.setRect(QRectF(-1e9, float(index), 2e9, 1.0))
        self._current_band.show()

    # --- Interaction --------------------------------------------------------

    def _row_and_time(self, scene_pos) -> tuple[OverviewRow, float] | None:
        """The row under *scene_pos* and the trial-relative time there."""
        if not self.vb.sceneBoundingRect().contains(scene_pos):
            return None
        point = self.vb.mapSceneToView(scene_pos)
        index = row_index_at(point.y(), len(self.rows))
        if index is None:
            return None
        # The axis is each row's own: back to seconds from the trial start.
        return self.rows[index], float(point.x()) + self.extents[index].origin_s

    def _on_clicked(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or event.double():
            return
        hit = self._row_and_time(event.scenePos())
        if hit is None:
            return
        row, t_rel = hit
        event.accept()
        self.go_to(row.trial, max(t_rel, 0.0))

    def go_to(self, trial, t_rel: float) -> None:
        """Make *trial* current in the main GUI with the time cursor at *t_rel* (trial-relative)."""
        self.meta.navigation_widget.navigate_to_trial_time(trial, t_rel)

    def _condition_at(self, scene_pos) -> str | None:
        """What the condition strip says at *scene_pos*, in words; ``None`` off the strip."""
        area = self._axis.sceneBoundingRect()
        if not self._axis.conditions or not area.contains(scene_pos) or scene_pos.x() < area.right() - _STRIP_PX:
            return None
        index = row_index_at(self.vb.mapSceneToView(scene_pos).y(), len(self.rows))
        if index is None:
            return None
        return f"trial {self.rows[index].trial}  ·  {self.condition_column()}: {self._axis.conditions[index].label}"

    def _on_hover(self, scene_pos) -> None:
        condition = self._condition_at(scene_pos)
        if condition is not None:
            QToolTip.showText(self.mapToGlobal(self.mapFromScene(scene_pos)), condition, self)
            return
        hit = self._row_and_time(scene_pos)
        if hit is None:
            QToolTip.hideText()
            return
        row, t = hit
        item = label_at(row, t, tolerance_s=_DASH_HOVER_PX * self.vb.viewPixelSize()[0])
        if item is None:
            QToolTip.hideText()
            return
        view_pos = self.mapFromScene(scene_pos)
        QToolTip.showText(self.mapToGlobal(view_pos), f"trial {row.trial}  ·  {describe(item)}", self)


class TrialOverviewWindow(QWidget):
    """The overview's own window: the sort order above the rows, a scroll bar beside them."""

    def __init__(self, meta, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(*_WINDOW_SIZE)
        self.plot = TrialOverviewPlot(meta, self)

        self.sort_combo = QComboBox()
        for key, text in SORT_ORDERS.items():
            self.sort_combo.addItem(text, key)
        self.sort_combo.setCurrentIndex(self.sort_combo.findData(self.plot.sort_order))
        self.sort_combo.setToolTip("Shortest first. The trials themselves are the ones the trials table shows.")
        self.sort_combo.currentIndexChanged.connect(lambda _i: self.plot.set_sort_order(self.sort_combo.currentData()))
        self.branch_combo = QComboBox()
        self.branch_combo.setToolTip("Which label branch the rows show.")
        self._sync_branches()
        self.branch_combo.currentIndexChanged.connect(self._on_branch_picked)
        self.plot.app_state.label_intervals_changed.connect(self._sync_branches)
        self.condition_combo = QComboBox()
        self.condition_combo.setToolTip(
            "A column of the trials' metadata. Its value is shown as a colour left of every row."
        )
        self._sync_condition_choices()
        self.condition_combo.currentIndexChanged.connect(
            lambda _i: self.plot.set_condition_column(self.condition_combo.currentData())
        )
        self.plot.app_state.metadata_df_changed.connect(self._sync_condition_choices)
        self.legend_label = QLabel()
        self.legend_label.setTextFormat(Qt.TextFormat.RichText)
        self.legend_label.setWordWrap(True)
        self._show_legend(self.plot.legend)
        self.plot.legend_changed.connect(self._show_legend)
        self.extent_combo = QComboBox()
        for key, text in EXTENTS.items():
            self.extent_combo.addItem(text, key)
        self.extent_combo.setCurrentIndex(self.extent_combo.findData(self.plot.extent_mode))
        self.extent_combo.setToolTip(
            "Labelled part: each row runs from its first label to its last, with the padding\n"
            "either side, and the rows line up on the first label.\n"
            "Whole trial: each row is its trial from start to end."
        )
        self.pad_spin = QDoubleSpinBox()
        self.pad_spin.setRange(0.0, 600.0)
        self.pad_spin.setDecimals(2)
        self.pad_spin.setSingleStep(0.25)
        self.pad_spin.setSuffix(" s")
        self.pad_spin.setValue(self.plot.pad_s)
        self.pad_spin.setToolTip("Time shown before the first label and after the last one.")
        self.extent_combo.currentIndexChanged.connect(self._on_extent_changed)
        self.pad_spin.valueChanged.connect(self._on_extent_changed)
        self.spikes_checkbox = QCheckBox("Spikes")
        self.spikes_checkbox.setChecked(self.plot.show_spikes)
        self.spikes_checkbox.setToolTip("Draw the spikes of the units selected in the neuron table over every trial.")
        self.spikes_checkbox.toggled.connect(self.plot.set_show_spikes)
        self.spike_note_label = QLabel(self.plot.spike_note)
        self.plot.spike_note_changed.connect(self.spike_note_label.setText)
        self.count_label = QLabel("")

        self.scroll_bar = QScrollBar(Qt.Orientation.Vertical)
        self.scroll_bar.valueChanged.connect(self._on_scrolled)
        self.plot.vb.sigYRangeChanged.connect(self._sync_scroll)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Sort:"))
        bar.addWidget(self.sort_combo)
        bar.addSpacing(12)
        bar.addWidget(QLabel("Branch:"))
        bar.addWidget(self.branch_combo)
        bar.addSpacing(12)
        bar.addWidget(QLabel("Condition:"))
        bar.addWidget(self.condition_combo)
        bar.addSpacing(12)
        bar.addWidget(QLabel("Show:"))
        bar.addWidget(self.extent_combo)
        self.pad_label = QLabel("Padding:")
        bar.addWidget(self.pad_label)
        bar.addWidget(self.pad_spin)
        bar.addSpacing(12)
        bar.addWidget(self.spikes_checkbox)
        bar.addWidget(self.spike_note_label)
        bar.addStretch()
        bar.addWidget(self.count_label)
        body = QHBoxLayout()
        body.setSpacing(0)
        body.addWidget(self.plot, 1)
        body.addWidget(self.scroll_bar)
        layout = QVBoxLayout(self)
        layout.addLayout(bar)
        layout.addWidget(self.legend_label)
        layout.addLayout(body, 1)
        self._sync_scroll()

    def _sync_branches(self, *_args) -> None:
        """Offer the branches the mapping has; a chosen branch that is gone falls back to all."""
        branches = branches_of(self.plot.app_state._label_mappings or {})
        choices: list[int | None] = [None, *branches]
        if [self.branch_combo.itemData(i) for i in range(self.branch_combo.count())] == choices:
            return
        blocked = self.branch_combo.blockSignals(True)
        self.branch_combo.clear()
        self.branch_combo.addItem("All", None)
        for branch in branches:
            self.branch_combo.addItem(f"Branch {branch}", branch)
        wanted = self.plot.branch if self.plot.branch in branches else None
        self.branch_combo.setCurrentIndex(choices.index(wanted))
        self.branch_combo.blockSignals(blocked)
        if wanted != self.plot.branch:
            self.plot.set_branch(wanted)

    def _sync_condition_choices(self, *_args) -> None:
        """Offer the metadata table's columns, with the chosen one selected if the table has it."""
        blocked = self.condition_combo.blockSignals(True)
        self.condition_combo.clear()
        self.condition_combo.addItem("None", None)
        for column in self.plot.condition_choices():
            self.condition_combo.addItem(column, column)
        chosen = self.plot.condition_column()
        self.condition_combo.setCurrentIndex(0 if chosen is None else self.condition_combo.findData(chosen))
        self.condition_combo.blockSignals(blocked)

    def _show_legend(self, legend: list[Condition]) -> None:
        entries = [f'<span style="color: rgb{c.color}">■</span>&nbsp;{escape(c.label)}' for c in legend[:_LEGEND_MAX]]
        if len(legend) > _LEGEND_MAX:
            entries.append(f"+{len(legend) - _LEGEND_MAX} more (hover the strip)")
        self.legend_label.setText(" &nbsp; ".join(entries))
        self.legend_label.setVisible(bool(legend))

    def _on_branch_picked(self, _index: int) -> None:
        """Show the picked branch and remember it; a fallback in ``_sync_branches`` is not a pick."""
        branch = self.branch_combo.currentData()
        self.plot.app_state.trial_overview_branch = ALL_BRANCHES if branch is None else str(branch)
        self.plot.set_branch(branch)

    def _on_extent_changed(self, *_args) -> None:
        mode = self.extent_combo.currentData()
        self.pad_label.setEnabled(mode == "labels")
        self.pad_spin.setEnabled(mode == "labels")
        self.plot.set_extent(mode, self.pad_spin.value())

    def _sync_scroll(self, *_args) -> None:
        """The scroll bar follows the rows on screen, however the view got there (wheel, drag, zoom, rebuild)."""
        y0, y1 = self.plot.vb.viewRange()[1]
        n = len(self.plot.rows)
        page = max(1, round(y1 - y0))
        blocked = self.scroll_bar.blockSignals(True)
        self.scroll_bar.setRange(0, max(0, n - page))
        self.scroll_bar.setPageStep(page)
        self.scroll_bar.setValue(max(0, round(y0)))
        self.scroll_bar.blockSignals(blocked)
        self.count_label.setText(f"{n} trials")

    def _on_scrolled(self, value: int) -> None:
        y0, y1 = self.plot.vb.viewRange()[1]
        self.plot.vb.setYRange(float(value), float(value) + (y1 - y0), padding=0)


def open_trial_overview(meta, shell) -> TrialOverviewPlot:
    """Show the trial overview window, creating it on first use."""
    window = getattr(shell, "_trial_overview", None)
    if window is None:
        window = TrialOverviewWindow(meta, parent=shell)
        shell._trial_overview = window
    window.show()
    window.raise_()
    window.activateWindow()
    window.plot.refresh()
    return window.plot
