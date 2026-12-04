"""Ad-hoc profile of a trial switch.

Example data:  pytest tests/_test_profile_trial_switch.py -s --no-cov
A real session: ETHOGRAPH_PROFILE_DATA=<file or folder> [ETHOGRAPH_PROFILE_SESSION=<folder holding
.ethograph/alignment.nwb, labels.tsv, metadata.tsv>] [ETHOGRAPH_PROFILE_VIDEO=<folder>] pytest ...
"""

import cProfile
import os
import pstats
import time
from pathlib import Path

import pytest
from qtpy.QtWidgets import QApplication

DATA = os.environ.get("ETHOGRAPH_PROFILE_DATA")
SESSION = os.environ.get("ETHOGRAPH_PROFILE_SESSION")
VIDEO = os.environ.get("ETHOGRAPH_PROFILE_VIDEO")
N_SWITCHES = 6


def _switch(meta, trial) -> None:
    meta.app_state.trials_sel = trial
    meta.app_state.trial_changed.emit()
    QApplication.processEvents()


def _profile(meta) -> None:
    trials = list(meta.app_state.trials)
    n_features = meta.data_widget.combos["features"].count()
    print(f"\n{len(trials)} trials, {n_features} features, {meta.app_state.nc_file_path}")
    for trial in trials[:2]:  # warm caches
        _switch(meta, trial)

    profiler = cProfile.Profile()
    t0 = time.perf_counter()
    profiler.enable()
    for i in range(N_SWITCHES):
        _switch(meta, trials[(i + 2) % len(trials)])
    profiler.disable()
    print(f"{(time.perf_counter() - t0) / N_SWITCHES * 1000:.0f} ms per trial switch")
    stats = pstats.Stats(profiler)
    stats.sort_stats("cumulative").print_stats(r"ethograph", 90)
    stats.sort_stats("tottime").print_stats(30)


def test_profile_example(moll2025_gui):
    if DATA:
        pytest.skip("profiling ETHOGRAPH_PROFILE_DATA instead")
    _profile(moll2025_gui[1])


def _load_session(meta) -> None:
    io = meta.io_widget
    io._clear_all_line_edits()
    io.nc_file_path_edit.setText(DATA)
    meta.app_state.nc_file_path = DATA
    if VIDEO:
        io.video_folder_edit.setText(VIDEO)
        meta.app_state.video_folder = VIDEO
    if SESSION:
        session = Path(SESSION)
        meta.app_state.nwb_file_path = str(session / ".ethograph" / "alignment.nwb")
        meta.app_state.metadata_path = str(session / "metadata.tsv")
        meta.app_state.labels_import_path = str(session / "labels.tsv")
        io.import_labels_checkbox.setChecked(True)
    meta.data_widget.on_load_clicked()
    QApplication.processEvents()
    assert meta.app_state.ready


def test_profile_session(gui):
    if not DATA:
        pytest.skip("set ETHOGRAPH_PROFILE_DATA")
    _, meta = gui
    _load_session(meta)
    _profile(meta)


def _reveal(widget) -> None:
    """Bring *widget* to the front of every tab/stack above it."""
    child, parent = widget, widget.parentWidget()
    while parent is not None:
        if hasattr(parent, "setCurrentWidget") and hasattr(parent, "indexOf") and parent.indexOf(child) >= 0:
            parent.setCurrentWidget(child)
        child, parent = parent, parent.parentWidget()


def test_profile_table_click(gui):
    """Clicking rows of the trials table, table visible (run with --show)."""
    if not DATA:
        pytest.skip("set ETHOGRAPH_PROFILE_DATA")
    _, meta = gui
    _load_session(meta)
    widget = meta.trials_widget
    table = widget._table
    _reveal(widget)
    QApplication.processEvents()
    print(f"\ntable visible={table.isVisible()} rows={table.rowCount()} cols={table.columnCount()}")

    def click_rows(rows) -> float:
        t0 = time.perf_counter()
        for row in rows:
            table.cellClicked.emit(row, 0)
            QApplication.processEvents()
        return (time.perf_counter() - t0) / len(rows) * 1000

    click_rows([1, 2])
    print(f"click, edit off: {click_rows(range(3, 9)):.0f} ms")
    widget._edit_checkbox.setChecked(True)
    QApplication.processEvents()
    click_rows([1, 2])
    profiler = cProfile.Profile()
    profiler.enable()
    ms = click_rows(range(3, 9))
    profiler.disable()
    print(f"click, edit on: {ms:.0f} ms")
    for name in ("flush_metadata", "_apply_edit_state", "_sync_selection_to_trial"):
        t0 = time.perf_counter()
        getattr(widget, name)()
        QApplication.processEvents()
        print(f"  {name}: {(time.perf_counter() - t0) * 1000:.0f} ms")
    pstats.Stats(profiler).sort_stats("tottime").print_stats(18)
