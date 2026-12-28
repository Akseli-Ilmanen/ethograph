"""Ad-hoc: do stacked panels share one plotting rectangle + x-range after a trial jump?"""

import pytest
from qtpy.QtWidgets import QApplication


def _dump(pc, tag):
    print(f"\n--- {tag}")
    for plot in pc._visible_plots():
        vb = plot.plotItem.vb
        r = vb.sceneBoundingRect()
        ax = plot.plotItem.getAxis("left")
        print(
            f"{type(plot).__name__:22s} x0={r.left():7.1f} x1={r.right():7.1f} W={plot.width():5d} "
            f"range=({vb.viewRange()[0][0]:.4f},{vb.viewRange()[0][1]:.4f}) "
            f"axW={ax.width():.0f} fixed={ax.fixedWidth} textW={ax.textWidth} vis={ax.isVisible()}"
        )



NC = r"C:\Users\aksel\Documents\Code\ethograph\projects\crowlab\sessions\2026-11-16_19-50-59\session.nc"


def test_align(gui, qtbot):
    shell, meta = gui
    meta.io_widget.nc_file_path_edit.setText(NC)
    meta.app_state.nc_file_path = NC
    meta.data_widget.on_load_clicked()
    QApplication.processEvents()
    assert meta.app_state.ready
    shell.resize(1400, 900)
    shell.show()
    qtbot.wait(800)
    pc = meta.plot_container
    print("has_neurons", meta.app_state.has_neurons, "features", pc.app_state.catalog.feature_choices()[:8] if hasattr(pc.app_state, "catalog") else None)
    meta.app_state.has_neurons = True
    pc._panel_visible["raster"] = True
    pc._update_panel_visibility()
    raster = pc.raster_plot
    raster.sync_y_axis({i: float(i) for i in range(12)}, 1.0, 12)
    raster.set_row_labels({i: f"unit {i * 37}" for i in range(12)})
    pc.add_panel("heatmap")
    pc.add_panel("lineplot")
    qtbot.wait(500)
    _dump(pc, "loaded")
    trials = list(meta.app_state.trials)
    print("trials", trials[:6], meta.app_state.nc_file_path, meta.app_state.dt.trials)
    for trial in trials[1:5]:
        meta.navigation_widget.navigate_to_trial_time(trial, 0.5)
        QApplication.processEvents()
        _dump(pc, f"trial {trial} immediately")
        qtbot.wait(600)
        _dump(pc, f"trial {trial} settled")
