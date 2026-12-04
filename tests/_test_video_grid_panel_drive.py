"""Drive the video grid with a skeleton panel as its source, on a real session.

    python tests/_test_video_grid_panel_drive.py <out_dir> <session.nc> [alignment.nwb] [video_folder]

Opens the main window, adds a skeleton panel with the session's own saved
panel settings (``local_settings.yaml`` → ``skeleton_plots[0]``), generates the
grid from it, saves the first/last frame of every clip on the first page to
*out_dir* and exports the first three clips as ``grid.mp4``. Nothing is
written to the session: settings go to *out_dir*.
"""

from __future__ import annotations

import cProfile
import faulthandler
import os
import pstats
import sys
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import yaml
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication

import ethograph.utils.paths as paths_module

OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
NC = Path(sys.argv[2])
NWB = sys.argv[3] if len(sys.argv) > 3 else None
VIDEO = sys.argv[4] if len(sys.argv) > 4 else None
SAVED = yaml.safe_load((NC.parent / ".ethograph" / "local_settings.yaml").read_text(encoding="utf-8"))
#: The user's own project (meshes, skeletons), read before the settings home moves to OUT.
PROJECT = yaml.safe_load((paths_module.ethograph_home() / "gui_settings.yaml").read_text(encoding="utf-8")).get(
    "project_path"
)
os.environ[paths_module.ETHOGRAPH_HOME_ENV] = str(OUT / "home")

from ethograph.gui.app_state import ObservableAppState  # noqa: E402
from ethograph.gui.dialog_video_grid import VideoGridDialog, write_clips_mp4  # noqa: E402
from ethograph.gui.main_window import EthographMainWindow  # noqa: E402
from ethograph.gui.widgets_meta import MetaWidget  # noqa: E402

PER_PAGE = 6


def pump(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        QApplication.processEvents()
        time.sleep(0.01)


def find(node, key):
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for value in node.values():
            found = find(value, key)
            if found is not None:
                return found
    return None


def main() -> None:
    faulthandler.dump_traceback_later(150, repeat=True)
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication(sys.argv)
    paths_module.seed_defaults(OUT / "home" / paths_module.DEFAULTS_DIRNAME)
    shell = EthographMainWindow()
    meta = MetaWidget(shell)
    shell.attach_meta_widget(meta)
    meta._check_unsaved_changes = lambda event: True
    ObservableAppState._local_settings_path = lambda self: OUT / "local_settings" / "local_settings.yaml"
    meta.app_state._layout_snapshot_provider = None
    shell.resize(1500, 950)
    shell.show()

    state, io = meta.app_state, meta.io_widget
    io._clear_all_line_edits()
    state._suspend_local_autoload = True
    for key, edit, value in (
        ("nc_file_path", io.nc_file_path_edit, str(NC)),
        ("video_folder", io.video_folder_edit, VIDEO),
    ):
        if value:
            edit.setText(value)
            setattr(state, key, value)
    if NWB:
        state.nwb_file_path = NWB
    if PROJECT:
        state.project_path = PROJECT
    state.pose_show_skeleton = True
    state._suspend_local_autoload = False
    meta.data_widget.on_load_clicked()
    pump(2.0)
    assert state.ready, "session did not load"

    settings = (find(SAVED, "skeleton_plots") or [{}])[0]
    print("panel settings:", settings, flush=True)
    plot = meta.data_widget.add_skeleton_plot(view_3d=bool(settings.get("view_3d", True)))
    plot.apply_skeleton_settings(settings)
    camera = settings.get("camera", {})
    plot.set_trajectory_keypoints([camera.get("centre"), camera.get("front")])
    plot.trajectory_window.setValue(0.3)
    print("trajectory:", plot.trajectory_keypoints(), flush=True)
    pump(1.0)
    # The marker inside a label: its stretch of the trajectories takes the label's colour.
    intervals = state.get_display_intervals()
    spans = intervals[np.isfinite(intervals["offset_s"]) & (intervals["offset_s"] - intervals["onset_s"] > 0.3)]
    row = spans.iloc[len(spans) // 2]
    middle = float(row["onset_s"] + row["offset_s"]) / 2
    plot.trajectory_window.setValue(1.0)
    meta.navigation_widget._seek_to_time(middle)
    pump(1.0)
    print(
        "marker in label",
        int(row["labels"]),
        "at",
        round(middle, 2),
        "highlight:",
        plot._highlight,
        "plot t",
        plot._t,
        flush=True,
    )
    plot.canvas.grabFramebuffer().save(str(OUT / "live_skeleton.png"))
    shell.grab().save(str(OUT / "main_window.png"))
    plot.trajectory_window.setValue(0.3)

    labels = state._all_labels_df
    states = labels[np.isfinite(labels["offset_s"]) & (labels["offset_s"] > labels["onset_s"])]
    durations = (states["offset_s"] - states["onset_s"]).groupby(states["labels"]).median()
    label_ids = [int(durations.idxmax())]
    print("label ids:", label_ids, "of", len(labels), "labels", flush=True)
    dialog = VideoGridDialog(meta, parent=shell, label_ids=label_ids)
    dialog.show()
    dialog.source_combo.refill()
    print("sources:", [dialog.source_combo.itemText(i) for i in range(dialog.source_combo.count())], flush=True)
    dialog.source_combo.setCurrentIndex(1)
    dialog.per_page_spin.setValue(PER_PAGE)
    profile = cProfile.Profile()
    started = time.perf_counter()
    profile.runcall(dialog.generate)
    print(f"generate took {time.perf_counter() - started:.1f} s", flush=True)
    pstats.Stats(profile).sort_stats("cumulative").print_stats(28)
    pump(1.0)
    player = dialog.player
    assert player is not None, "no player — nothing generated"
    for i, entry in enumerate(player.page):
        if entry.frames is None:
            print(f"clip {i}: NO FRAMES ({entry.error})", flush=True)
            continue
        background = np.median(entry.frames[0].reshape(-1, 3), axis=0)
        drawn = float((np.abs(entry.frames.astype(int) - background).sum(-1) > 30).mean())
        moved = not np.array_equal(entry.frames[0], entry.frames[-1])
        print(
            f"clip {i}: trial {entry.trial} {entry.name} {entry.frames.shape} fps={entry.fps:.1f} "
            f"drawn={drawn:.3%} moved={moved}",
            flush=True,
        )
        iio.imwrite(OUT / f"clip{i}_first.png", entry.frames[0])
        iio.imwrite(OUT / f"clip{i}_last.png", entry.frames[-1])
    dialog.grab().save(str(OUT / "grid.png"))
    player.minimal_box.setChecked(True)
    pump(0.5)
    dialog.grab().save(str(OUT / "grid_minimal.png"))
    write_clips_mp4(list(player.page), OUT / "minimal.mp4", columns=3, captions=False)
    iio.imwrite(OUT / "minimal_mid.png", iio.imread(OUT / "minimal.mp4", plugin="pyav")[3])
    clips = [e for e in player.page if e.frames is not None][:3]
    write_clips_mp4(clips, OUT / "grid.mp4", columns=3)
    exported = iio.imread(OUT / "grid.mp4", plugin="pyav")
    print("mp4:", exported.shape, flush=True)
    iio.imwrite(OUT / "mp4_mid.png", exported[len(exported) // 2])
    app.processEvents()
    os._exit(0)


if __name__ == "__main__":
    main()
