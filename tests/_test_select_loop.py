"""Ad-hoc: what the neuron table's selection is after clicks. ``ETHOGRAPH_TEST_SESSION=... pytest -s``."""

import os
from pathlib import Path

import pytest
from qtpy.QtCore import Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from ethograph.gui.plots_trialoverview import open_trial_overview
from ethograph.gui.session_open import SessionOpener
from ethograph.open_request import OpenRequest

SESSION = os.environ.get("ETHOGRAPH_TEST_SESSION")


@pytest.mark.skipif(not SESSION, reason="set ETHOGRAPH_TEST_SESSION to a session file")
def test_select(gui, qtbot):
    shell, meta = gui
    unit = os.environ.get("ETHOGRAPH_TEST_UNIT")
    SessionOpener(meta, shell).handle(OpenRequest(str(Path(SESSION).resolve()), unit=unit))
    ephys = meta.ephys_widget
    plot = open_trial_overview(meta, shell)
    table = ephys.cluster_table

    def report(what):
        qtbot.wait(150)
        n = sum(len(i._spikes) for i in plot._items)
        print(f"{what}: selected={ephys.selected_unit_ids()} note={plot.spike_note!r} spikes={n}")

    report("opened")
    if unit:
        ephys._cluster_proxy.clear_filters()
        ephys._filter_cat_active.clear()
        ephys._update_header_active_filters()
        ephys._on_unit_filter_changed()
        report("filter cleared")
    for row in (2, 5):
        rect = table.visualRect(table.model().index(row, 1))
        QTest.mouseClick(table.viewport(), Qt.LeftButton, Qt.NoModifier, rect.center())
        report(f"clicked row {row}")
    table.clearSelection()
    report("selection cleared")
    ephys.show_only_unit(82)
    table.clearSelection()
    report("filtered to unit 82, nothing selected")
    trial = [t for t in meta.app_state.trials if str(t) != str(meta.app_state.trials_sel)][3]
    plot.go_to(trial, 1.0)
    report("after jump to another trial")
    table.sortByColumn(2, Qt.AscendingOrder)
    report("after sorting the table")
    QApplication.processEvents()
