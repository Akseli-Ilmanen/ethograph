"""Every shown branch is editable, a hidden one is locked.

The label under a click says which branch is meant, and placing a label trims
only that label's own branch.
"""

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("qtpy")

from ethograph.gui.app_state import ObservableAppState  # noqa: E402
from ethograph.gui.widgets_labels import LabelsWidget  # noqa: E402
from ethograph.labels.intervals import empty_intervals  # noqa: E402
from ethograph.labels.predictions import PredictionSet  # noqa: E402

# Branch 0 holds label 1, branch 1 holds label 2.
MAPPINGS = {
    1: {"name": "hop", "color": (1.0, 0.0, 0.0), "branch": 0},
    2: {"name": "call", "color": (0.0, 1.0, 0.0), "branch": 1},
}


class _State:
    """Just enough app_state, reusing the real branch-set properties."""

    active_label_ids = ObservableAppState.active_label_ids
    other_branch_label_ids = ObservableAppState.other_branch_label_ids
    _shown_branches = ObservableAppState._shown_branches
    branch_positions = ObservableAppState.branch_positions

    def __init__(self, shown: dict[int, bool]):
        self._label_mappings = MAPPINGS
        self._branch_shown = shown
        self.label_intervals = _intervals()
        self.trials_sel = 0
        self.video = None
        self.prediction_sets: list[PredictionSet] = []

    def set_trial_intervals(self, _trial, df):
        self.label_intervals = df

    def record_label_edit(self, _description, trial=None):
        pass


class _Signal:
    def __init__(self):
        self.emitted: list[tuple[float, float]] = []

    def emit(self, *args):
        self.emitted.append(args)


class _Labels:
    """LabelsWidget's click/selection logic without the Qt widget."""

    _check_labels_click = LabelsWidget._check_labels_click
    _click_branch_order = LabelsWidget._click_branch_order
    _check_predictions_click = LabelsWidget._check_predictions_click
    _prediction_rows = LabelsWidget._prediction_rows
    _is_editable_label = LabelsWidget._is_editable_label
    _adopt_clicked_class = LabelsWidget._adopt_clicked_class
    _refuse_hidden_branch = LabelsWidget._refuse_hidden_branch
    _apply_label = LabelsWidget._apply_label
    _delete_label = LabelsWidget._delete_label
    _edit_label = LabelsWidget._edit_label
    _labels_at = LabelsWidget._labels_at

    def __init__(self, state: _State):
        self.app_state = state
        self._mappings = MAPPINGS
        self.plot_container = None
        self.data_widget = None
        self.changepoints_widget = None
        self.frame_labelling = False
        self.first_click = None
        self.second_click = None
        self.meta_widget = None
        self.selected_labels = 1
        self.current_labels = None
        self.current_labels_pos = None
        self.current_labels_is_prediction = False
        self._selected_prediction_path = None
        self.old_labels_pos = None
        self.old_labels = None
        self.ready_for_label_click = False
        self.highlight_spaceplot = _Signal()
        # Every mutation tells the curation panel the trial's verdict may have moved.
        self.curation_panel = type("_Panel", (), {"note_labels_edited": lambda self: None})()

    # Stubs for the surroundings the click path touches.
    def _to_display(self, t_rel):
        return t_rel

    def _current_individual(self):
        return "bird1"

    def _post_label_cleanup(self, *_args):
        pass

    def _seek_to_frame(self, _time_s):
        pass

    def _current_receiver(self):
        return ""

    def _point_click_tolerance_s(self):
        return 0.05

    def _mark_changes_unsaved(self):
        self.unsaved = True

    def refresh_labels_shapes_layer(self):
        pass

    def _reset_label_clicks(self):
        pass


def _intervals() -> pd.DataFrame:
    rows = [
        {"onset_s": 1.0, "offset_s": 2.0, "labels": 1, "individual": "bird1", "event_type": "state"},
        {"onset_s": 3.0, "offset_s": 4.0, "labels": 2, "individual": "bird1", "event_type": "state"},
    ]
    return pd.concat([empty_intervals(), pd.DataFrame(rows)], ignore_index=True)


@pytest.fixture
def widget():
    """Both branches shown, a branch-0 class last used."""
    return _Labels(_State(shown={0: True, 1: True}))


def test_clicking_a_shown_label_makes_its_class_the_one_drawn(widget):
    assert widget._check_labels_click(3.5, "bird1") is True
    assert widget.current_labels_pos == 1
    assert widget.selected_labels == 2


def test_a_click_does_not_change_the_class_of_a_half_placed_label(widget):
    widget.first_click = 0.5
    widget._check_labels_click(3.5, "bird1")
    assert widget.selected_labels == 1


@pytest.mark.parametrize(("t", "row"), [(1.5, 0), (3.5, 1)])
def test_a_label_of_any_shown_branch_can_be_edited_and_deleted(widget, t, row):
    widget._check_labels_click(t, "bird1")
    widget._edit_label()
    assert widget.old_labels_pos == row
    widget._delete_label()
    assert len(widget.app_state.label_intervals) == 1


def test_a_hidden_branch_is_locked():
    w = _Labels(_State(shown={0: True, 1: False}))
    assert w._check_labels_click(3.5, "bird1") is False
    # Selected before its branch was hidden.
    w.current_labels_pos, w.current_labels = 1, 2
    w._delete_label()
    assert len(w.app_state.label_intervals) == 2
    w._edit_label()
    assert w.old_labels_pos is None


@pytest.mark.parametrize("label", [1, 2])
def test_placing_a_label_trims_only_its_own_branch(widget, label):
    other = 3 - label
    widget.selected_labels = label
    widget.first_click, widget.second_click = 0.0, 5.0
    widget._apply_label()
    df = widget.app_state.label_intervals
    before = _intervals()
    kept = df[df["labels"] == other][["onset_s", "offset_s"]].to_numpy().tolist()
    assert kept == before[before["labels"] == other][["onset_s", "offset_s"]].to_numpy().tolist()
    assert df[df["labels"] == label][["onset_s", "offset_s"]].to_numpy().tolist() == [[0.0, 5.0]]


# ---------------------------------------------------------------------------
# Predictions: each imported file is its own panel. A click on that panel
# selects among that file's predictions only; a click elsewhere never does;
# selecting one never lets it be deleted or edited.
# ---------------------------------------------------------------------------

RUN_A = Path("run_a_predictions.tsv")
RUN_B = Path("run_b_predictions.tsv")


class _PredictionPanel:
    panel_type = "predictions"

    def __init__(self, path: Path):
        self.prediction_path = path


def _predictions(label: int = 1) -> pd.DataFrame:
    rows = [
        {"trial": 0, "onset_s": 6.0, "offset_s": 7.0, "labels": label, "individual": "bird1", "event_type": "state"}
    ]
    return pd.concat([empty_intervals(), pd.DataFrame(rows)], ignore_index=True)


@pytest.fixture
def with_predictions(widget):
    widget.app_state.prediction_sets = [PredictionSet(RUN_A, _predictions(1)), PredictionSet(RUN_B, _predictions(2))]
    return widget


def test_a_click_on_a_prediction_panel_selects_that_files_prediction(with_predictions):
    assert with_predictions._check_labels_click(6.5, "bird1", _PredictionPanel(RUN_B)) is True
    assert with_predictions.current_labels_is_prediction is True
    assert with_predictions.current_labels == 2, "the click selected another file's prediction"


def test_a_prediction_is_unclickable_from_a_label_panel(with_predictions):
    assert with_predictions._check_labels_click(6.5, "bird1") is False
    assert with_predictions.current_labels_pos is None


def test_a_selected_prediction_cannot_be_deleted_or_edited(with_predictions):
    widget = with_predictions
    widget._check_labels_click(6.5, "bird1", _PredictionPanel(RUN_A))

    widget._delete_label()
    assert widget.current_labels_pos is not None, "a prediction was deleted"

    widget._edit_label()
    assert widget.old_labels_pos is None, "edit mode was entered for a prediction"
    assert widget.ready_for_label_click is False


# ---------------------------------------------------------------------------
# Branches overlap in time: a click is resolved by the band under the cursor,
# then by the branch last used — never by which row happens to come first.
# ---------------------------------------------------------------------------


class _Bands:
    """A plot container whose every click lands in one position's band."""

    def __init__(self, position: str | None):
        self.position = position

    def label_position_at(self, _plot, _y):
        return self.position


def _overlapping(last_used: int, position: str | None = None) -> _Labels:
    """A branch-0 label (row 2) lying under the longer branch-1 label (row 1)."""
    w = _Labels(_State(shown={0: True, 1: True}))
    w.selected_labels = last_used
    under = {"onset_s": 3.2, "offset_s": 3.8, "labels": 1, "individual": "bird1", "event_type": "state"}
    w.app_state.label_intervals = pd.concat([_intervals(), pd.DataFrame([under])], ignore_index=True)
    w.plot_container = _Bands(position)
    return w


@pytest.mark.parametrize(("last_used", "row"), [(1, 2), (2, 1)])
def test_overlapping_branches_resolve_to_the_one_last_used(last_used, row):
    w = _overlapping(last_used)
    w._check_labels_click(3.5, "bird1")
    assert w.current_labels_pos == row


@pytest.mark.parametrize(("position", "last_used", "row"), [("top1", 1, 1), ("main", 2, 2)])
def test_the_band_under_the_cursor_beats_the_branch_last_used(position, last_used, row):
    w = _overlapping(last_used, position)
    w._check_labels_click(3.5, "bird1", panel=object(), y=0.0)
    assert w.current_labels_pos == row


def test_an_empty_band_falls_back_to_what_is_at_that_time():
    w = _overlapping(last_used=1, position="top1")
    w._check_labels_click(1.5, "bird1", panel=object(), y=0.0)
    assert w.current_labels_pos == 0, "a click above a lone label no longer selects it"


@pytest.mark.parametrize(
    ("shown", "expected"),
    [({0: True, 1: True}, [1, 2]), ({0: True, 1: False}, [1])],
)
def test_the_video_text_names_the_label_of_every_shown_branch(shown, expected):
    w = _Labels(_State(shown=shown))
    df = w.app_state.label_intervals
    df["onset_s"], df["offset_s"] = 1.0, 2.0
    # Stored order must not decide the order on screen.
    w.app_state.label_intervals = df.iloc[::-1].reset_index(drop=True)
    assert w._labels_at(1.5) == expected
    assert w._labels_at(2.5) == []
