"""The trial overview: what a row holds (Qt-free) and what a click on one does."""

import math

import pandas as pd
import pytest

from ethograph.labels.intervals import EVENT_TYPE_POINT, EVENT_TYPE_STATE, LABELING_AUTOMATED, LABELING_MANUAL
from ethograph.labels.trial_overview import (
    MISSING_COLOR,
    OverviewDash,
    OverviewRect,
    RowExtent,
    branch_mappings,
    branches_of,
    build_rows,
    changed_rows,
    label_at,
    row_extent,
    row_index_at,
    sort_rows,
    spike_unit,
    trial_conditions,
)

MAPPINGS = {
    1: {"name": "hop", "color": (1.0, 0.0, 0.0), "event_type": EVENT_TYPE_STATE},
    2: {"name": "peck", "color": (0.0, 1.0, 0.0), "event_type": EVENT_TYPE_POINT},
}


def _labels(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["trial", "labels", "onset_s", "offset_s", "event_type", "labeling_method"])


def _base() -> pd.DataFrame:
    return _labels(
        [
            (2, 1, 0.5, 1.5, EVENT_TYPE_STATE, LABELING_MANUAL),
            (2, 2, 0.75, 0.75, EVENT_TYPE_POINT, LABELING_AUTOMATED),
            (1, 1, 0.0, 2.0, EVENT_TYPE_STATE, LABELING_AUTOMATED),
            (9, 1, 0.0, 1.0, EVENT_TYPE_STATE, LABELING_MANUAL),  # a trial the table hides
            (1, 7, 0.0, 1.0, EVENT_TYPE_STATE, LABELING_MANUAL),  # a class without a mapping
        ]
    )


def test_rows_follow_the_trial_order_and_split_states_from_points():
    rows = build_rows(_base(), [2, 1, 3], MAPPINGS)

    assert [row.trial for row in rows] == [2, 1, 3]
    assert rows[0].rects == (OverviewRect(0.5, 1.5, 1, "hop", (255, 0, 0), False),)
    assert rows[0].dashes == (OverviewDash(0.75, 2, "peck", (0, 255, 0), True),)
    assert rows[1].rects == (OverviewRect(0.0, 2.0, 1, "hop", (255, 0, 0), True),)
    assert rows[2].rects == () and rows[2].dashes == ()
    assert rows[1].end_s == 2.0


def test_a_label_without_an_offset_is_a_dash_whatever_its_class_says():
    df = _labels([(1, 1, 0.25, math.nan, EVENT_TYPE_STATE, LABELING_MANUAL)])

    (row,) = build_rows(df, [1], MAPPINGS)

    assert row.rects == ()
    assert row.dashes == (OverviewDash(0.25, 1, "hop", (255, 0, 0), False),)


def test_an_edit_changes_only_its_own_row():
    before = build_rows(_base(), [2, 1, 3], MAPPINGS)
    edited = _base()
    edited.loc[2, "offset_s"] = 2.5

    assert changed_rows(before, build_rows(edited, [2, 1, 3], MAPPINGS)) == [1]
    assert changed_rows(before, build_rows(_base(), [1, 2, 3], MAPPINGS)) is None


def test_sorting_is_by_trial_duration_or_by_first_to_last_label():
    rows = build_rows(_base(), [2, 1, 3], MAPPINGS)  # spans: trial 2 → 1.0 s, trial 1 → 2.0 s, trial 3 → none

    assert [r.trial for r in sort_rows(rows, "table")] == [2, 1, 3]
    assert [r.trial for r in sort_rows(rows, "label_span")] == [2, 1, 3]
    assert [r.trial for r in sort_rows(rows, "duration", {1: 4.0, 2: 9.0})] == [1, 2, 3]
    with pytest.raises(ValueError):
        sort_rows(rows, "alphabetical")


def test_of_several_selected_units_only_the_first_is_drawn_and_the_note_says_so():
    assert spike_unit([])[0] is None
    assert spike_unit([7]) == (7, "Unit 7")
    unit, note = spike_unit([7, 3, 9])
    assert unit == 7
    assert "3 units" in note and "unit 7" in note


def test_a_branch_keeps_only_its_own_classes():
    mappings = {1: {"branch": 0}, 2: {"branch": 1}, 3: {}}

    assert branches_of(mappings) == [0, 1]
    assert set(branch_mappings(mappings, 0)) == {1, 3}
    assert set(branch_mappings(mappings, 1)) == {2}
    assert branch_mappings(mappings, None) is mappings


def test_a_row_shows_its_labelled_part_or_the_whole_trial():
    labelled, _, empty = build_rows(_base(), [2, 1, 3], MAPPINGS)  # trial 2: labels from 0.5 to 1.5 s

    assert row_extent(labelled, "labels", 0.25, duration=9.0) == RowExtent(0.25, 1.75, origin_s=0.5)
    assert row_extent(labelled, "trial", 0.25, duration=9.0) == RowExtent(0.0, 9.0, origin_s=0.0)
    assert row_extent(empty, "labels", 0.25, duration=4.0) == RowExtent(0.0, 4.0, origin_s=0.0)
    with pytest.raises(ValueError):
        row_extent(labelled, "syllables", 0.25, duration=9.0)


def test_hit_testing_reads_rows_and_prefers_a_dash():
    row = build_rows(_base(), [2], MAPPINGS)[0]

    assert row_index_at(1.9, 3) == 1
    assert row_index_at(3.0, 3) is None and row_index_at(-0.1, 3) is None
    assert isinstance(label_at(row, 0.76, tolerance_s=0.02), OverviewDash)
    assert isinstance(label_at(row, 1.0, tolerance_s=0.02), OverviewRect)
    assert label_at(row, 1.8) is None


class _Click:
    """The parts of a pyqtgraph MouseClickEvent the overview reads."""

    def __init__(self, scene_pos):
        self._pos = scene_pos

    def button(self):
        from qtpy.QtCore import Qt

        return Qt.MouseButton.LeftButton

    def double(self):
        return False

    def scenePos(self):
        return self._pos

    def accept(self):
        pass


def test_click_on_a_row_navigates_to_that_trial_and_time(moll2025_gui, qtbot):
    pytest.importorskip("qtpy")
    from qtpy.QtCore import QPointF

    from ethograph.gui.plots_trialoverview import open_trial_overview

    shell, meta = moll2025_gui
    state = meta.app_state
    plot = open_trial_overview(meta, shell)
    shell.show()
    qtbot.waitExposed(plot)
    assert {row.trial for row in plot.rows} == set(state.trials)

    index = next(i for i, row in enumerate(plot.rows) if str(row.trial) != str(state.trials_sel))
    target = plot.rows[index].trial
    seen: list[float] = []
    meta.plot_container.time_marker_updated.connect(seen.append)

    # Rows line up on their first label by default: x is seconds from there.
    assert plot.extent_mode == "labels"
    origin = plot.extents[index].origin_s

    plot._on_clicked(_Click(plot.vb.mapViewToScene(QPointF(0.5, index + 0.5))))

    assert str(state.trials_sel) == str(target)
    # A click lands on a pixel, so the time is exact to one pixel of the overview.
    pixel_s = plot.vb.viewPixelSize()[0]
    assert seen[-1] == pytest.approx(state.to_display(target, origin + 0.5), abs=pixel_s)
    plot.refresh()
    assert plot._current_band.rect().top() == index


def test_a_jump_keeps_the_width_on_screen_and_centres_on_the_time(moll2025_gui, qtbot):
    _shell, meta = moll2025_gui
    state, container = meta.app_state, meta.plot_container
    master = meta.navigation_widget._xlink_master()
    x0, _ = container.get_current_xlim()
    master.vb.setXRange(x0, x0 + 0.4, padding=0)
    target = next(t for t in state.trials if str(t) != str(state.trials_sel))
    mid = state.source_collection.trial_range(state.source_collection.trial_index(target)).duration / 2.0

    meta.navigation_widget.navigate_to_trial_time(target, mid)
    qtbot.wait(200)  # a trial change must not reset the range afterwards

    lo, hi = container.get_current_xlim()
    assert hi - lo == pytest.approx(0.4, abs=1e-6)
    assert (lo + hi) / 2.0 == pytest.approx(state.to_display(target, mid), abs=1e-6)


def test_the_overview_shows_the_trials_the_table_shows_and_sorts_them(moll2025_gui):
    from ethograph.gui.plots_trialoverview import open_trial_overview

    shell, meta = moll2025_gui
    state = meta.app_state
    plot = open_trial_overview(meta, shell)
    window = plot.window()

    # The combo must name the order the rows are actually in when the window opens.
    assert window.sort_combo.currentData() == plot.sort_order == "label_span"
    assert plot.rows == sort_rows(plot.rows, "label_span")

    window.sort_combo.setCurrentIndex(window.sort_combo.findData("duration"))
    durations = plot._trial_durations(list(state.trials))
    assert [durations[row.trial] for row in plot.rows] == sorted(durations.values())

    state.trials = list(state.trials)[:2]
    plot.refresh()
    assert sorted(str(row.trial) for row in plot.rows) == sorted(str(t) for t in state.trials)


def test_the_picked_branch_is_remembered_but_a_fallback_is_not(moll2025_gui):
    from ethograph.gui.plots_trialoverview import TrialOverviewWindow

    _shell, meta = moll2025_gui
    state = meta.app_state
    original = state._label_mappings
    spare = max(original) + 1
    state._label_mappings = {**original, spare: {**original[max(original)], "branch": 7}}
    window = TrialOverviewWindow(meta)
    for picked in (None, 7):
        window.branch_combo.setCurrentIndex(window.branch_combo.findText("All" if picked is None else "Branch 7"))
        reopened = TrialOverviewWindow(meta)
        assert reopened.plot.branch == reopened.branch_combo.currentData() == picked

    # A mapping without the branch shows another one, and keeps the choice for the next that has it.
    state._label_mappings = original
    window._sync_branches()
    assert TrialOverviewWindow(meta).plot.branch != 7
    assert state.trial_overview_branch == "7"


def test_condition_colours_survive_filtering_and_missing_values_stay_grey():
    df = pd.DataFrame({"trial": [1, 2, 3, 4], "context": ["a", "b", "c", None]})

    every, legend = trial_conditions(df, "context", [1, 2, 3, 4])
    filtered, _ = trial_conditions(df, "context", [4, 3])

    assert [c.label for c in legend] == ["a", "b", "c", "n/a"]
    assert len({c.color for c in legend}) == 4
    assert filtered == [every[3], every[2]]
    assert every[3].color == MISSING_COLOR


def test_many_numbers_are_ordered_as_numbers():
    df = pd.DataFrame({"trial": range(12), "weight": range(12)})

    _, legend = trial_conditions(df, "weight", list(range(12)))

    assert [c.label for c in legend] == [str(i) for i in range(12)]
    greens = [c.color[1] for c in legend]  # viridis' green only rises
    assert greens == sorted(greens)


def test_the_condition_strip_paints_each_trials_colour_beside_its_row(moll2025_gui, qtbot):
    from ethograph.gui.plots_trialoverview import _STRIP_PX, open_trial_overview

    shell, meta = moll2025_gui
    state = meta.app_state
    trials = list(state.trials)
    plot = open_trial_overview(meta, shell)
    window = plot.window()
    state.metadata_df = pd.DataFrame({"trial": trials, "context": [f"c{i % 2}" for i in range(len(trials))]})
    shell.show()
    qtbot.waitExposed(plot)

    window.condition_combo.setCurrentIndex(window.condition_combo.findData("context"))
    qtbot.wait(50)

    value = dict(zip(state.metadata_df["trial"], state.metadata_df["context"], strict=True))
    image = plot.grab().toImage()
    ratio = image.devicePixelRatio()
    area = plot._axis.sceneBoundingRect()
    for i, row in enumerate(plot.rows[:10]):
        condition = plot._axis.conditions[i]
        assert condition.label == value[row.trial]
        y = plot.vb.mapViewToScene(_point(0.0, i + 0.5)).y()
        at = plot.mapFromScene(_point(area.right() - _STRIP_PX / 2, y))
        assert image.pixelColor(int(at.x() * ratio), int(at.y() * ratio)).getRgb()[:3] == condition.color
    assert "c0" in window.legend_label.text()

    # A table without the column shows no strip, and does not forget the choice.
    state.metadata_df = pd.DataFrame({"trial": trials})
    plot.refresh()
    assert plot._axis.conditions == [] and window.condition_combo.currentData() is None
    assert state.trial_overview_condition == "context"


def _point(x: float, y: float):
    from qtpy.QtCore import QPointF

    return QPointF(x, y)
