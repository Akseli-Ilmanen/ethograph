"""Ad-hoc: open a real session file through the opener.

``ETHOGRAPH_TEST_SESSION=path/to/session.json [ETHOGRAPH_TEST_UNIT=id] pytest tests/_test_open_real_session.py -s``
"""

import os
from pathlib import Path

import pytest

from ethograph.gui.session_open import SessionOpener
from ethograph.open_request import OpenRequest

SESSION = os.environ.get("ETHOGRAPH_TEST_SESSION")


@pytest.mark.skipif(not SESSION, reason="set ETHOGRAPH_TEST_SESSION to a session file")
def test_open_real_session(gui):
    shell, meta = gui
    opener = SessionOpener(meta, shell)
    unit = os.environ.get("ETHOGRAPH_TEST_UNIT")

    opener.handle(OpenRequest(str(Path(SESSION).resolve()), unit=unit))

    state = meta.app_state
    assert state.ready
    labels = state._all_labels_df
    print("trials:", len(state.trials), "| labels:", 0 if labels is None else len(labels))
    print("video_folder:", state.video_folder, "| video:", getattr(state, "video_path", None))
    print("metadata:", state.metadata_path, "| columns:", len(getattr(state, "metadata_df", None).columns))
    print("units:", meta.ephys_widget.n_units(), "| selected:", meta.ephys_widget.selected_unit_ids())
    print(
        "raster visible:",
        meta.plot_container._panel_visible["raster"],
        "| units shown:",
        meta.ephys_widget.filtered_unit_ids(),
    )
    from ethograph.gui.plots_trialoverview import open_trial_overview

    plot = open_trial_overview(meta, shell)
    counts = [len(item._spikes) for item in plot._items]
    print("overview rows:", len(plot.rows), "| rows with spikes:", sum(c > 0 for c in counts), "| spikes:", sum(counts))
    window = plot.window()
    window.sort_combo.setCurrentIndex(window.sort_combo.findData(os.environ.get("ETHOGRAPH_TEST_SORT", "table")))
    window.pad_spin.setValue(float(os.environ.get("ETHOGRAPH_TEST_PAD", "1.0")))
    window.spikes_checkbox.setChecked(False)
    assert not any(item._spikes for item in plot._items)
    window.spikes_checkbox.setChecked(True)
    window.grab().save(os.environ.get("ETHOGRAPH_TEST_SHOT", "overview.png"))

    from qtpy.QtWidgets import QApplication

    ephys = meta.ephys_widget
    ephys._cluster_proxy.clear_filters()
    ephys._on_unit_filter_changed()
    for row in (3, 7):
        ephys.cluster_table.selectRow(row)
        for _ in range(5):
            QApplication.processEvents()
        print("row", row, "selected:", ephys.selected_unit_ids(), "| spikes:", sum(len(i._spikes) for i in plot._items))
