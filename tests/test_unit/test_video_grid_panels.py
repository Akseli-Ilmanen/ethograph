"""Video-grid clips drawn by a panel, and the grid's MP4 export."""

import imageio.v3 as iio
import numpy as np
import pytest

from ethograph.gui.dialog_video_grid import ClipEntry, write_clips_mp4
from ethograph.gui.video_grid_panels import PANEL_SKELETON, PanelClipRenderer, PanelSource
from ethograph.io.time_model import TimeRange
from tests.test_unit.test_skeleton_plot import _dataset, _state


def _entry(t0: float, t1: float, **kw) -> ClipEntry:
    return ClipEntry(
        trial=1, camera=None, label_id=1, name="peck", event_type="state", onset_s=t0, offset_s=t1, t0=t0, t1=t1, **kw
    )


@pytest.fixture
def live_skeleton(qtbot, tmp_path, monkeypatch):
    from ethograph.gui.app_state import ObservableAppState
    from ethograph.gui.plots_skeleton import SkeletonPlot

    state = ObservableAppState()
    state._yaml_path = str(tmp_path / "gui_settings.yaml")
    state.pose_hide_threshold = 0.0
    state.data_loader = _state(_dataset(["x", "y"])).data_loader
    monkeypatch.setattr(ObservableAppState, "window_bounds", property(lambda _self: TimeRange(0.0, 1.0)))
    plot = SkeletonPlot(shell=None, app_state=state)
    qtbot.addWidget(plot)
    plot.set_store(state.data_loader)
    plot.configure(view_3d=False)
    return plot, state


def test_a_panel_clip_is_rendered_at_the_data_rate_with_the_live_panels_settings(live_skeleton):
    plot, state = live_skeleton
    plot.cb_all_individuals.setChecked(True)
    renderer = PanelClipRenderer(PanelSource("Skeleton", PANEL_SKELETON, plot), state, max_fps=30.0)
    try:
        entry = _entry(0.2, 0.6)
        renderer.render([entry])
        assert entry.error is None
        assert entry.fps == pytest.approx(10.0)  # the pose's own rate, under the cap
        assert entry.frames is not None and entry.frames.shape[0] == 5
        assert entry.frames.shape[-1] == 3
        assert not np.array_equal(entry.frames[0], entry.frames[-1])  # the pose moved
        assert renderer._copy.skeleton_settings() == plot.skeleton_settings()
    finally:
        renderer.close()


def test_the_cap_limits_a_panel_clips_frame_rate(live_skeleton):
    plot, state = live_skeleton
    renderer = PanelClipRenderer(PanelSource("Skeleton", PANEL_SKELETON, plot), state, max_fps=5.0)
    try:
        entry = _entry(0.0, 1.0)
        renderer.render([entry])
        assert entry.fps == 5.0
        assert entry.frames is not None and entry.frames.shape[0] == 6
    finally:
        renderer.close()


def test_the_export_plays_every_clip_over_the_longest_at_the_fastest_rate(tmp_path):
    short = _entry(0.0, 0.5, frames=np.full((6, 30, 41, 3), 200, np.uint8), fps=10.0)
    long = _entry(0.0, 1.0, frames=np.full((21, 30, 41, 3), 50, np.uint8), fps=20.0)
    path = tmp_path / "grid.mp4"
    assert write_clips_mp4([short, long], path, columns=2)
    frames = iio.imread(path, plugin="pyav")
    assert len(frames) == 21
    height, width = frames.shape[1:3]
    assert width % 2 == 0 and height % 2 == 0
    # The short clip holds its last frame: the left half stays bright to the end.
    assert frames[-1][height // 2 :, : width // 2].mean() > frames[-1][height // 2 :, width // 2 :].mean()


def test_a_space_plot_draws_and_highlights_every_ticked_value_of_a_dim(qtbot, tmp_path, monkeypatch):
    from ethograph.gui.app_state import ObservableAppState
    from ethograph.gui.plots_space import SpacePlot

    ds = _dataset(["x", "y"])
    state = ObservableAppState()
    state._yaml_path = str(tmp_path / "gui_settings.yaml")
    state.data_loader = _state(ds).data_loader
    monkeypatch.setattr(ObservableAppState, "window_bounds", property(lambda _self: TimeRange(0.0, 1.0)))
    plot = SpacePlot(shell=None, app_state=state)
    qtbot.addWidget(plot)
    plot.set_store(state.data_loader)
    plot.configure(feature="position", view_3d=False)
    own = plot._dim_combos["keypoint"].currentText()
    other = next(k for k in ds["keypoint"].values if k != own)

    plot._toggle_also("keypoint", other, True)
    plot._toggle_also("keypoint", own, True)  # the combo's own value is not drawn twice
    assert len(plot._extra_trajectories) == 1
    individual = plot._get_dim_selections().get("individual", ds["individual"].values[0])
    expected = ds["position"].sel(keypoint=other, individual=individual, space="x").values
    assert np.allclose(plot._extra_trajectories[0][0], expected)

    plot.highlight_time_segment(0.25, 0.65, (255, 0, 0))
    highlights = [i for i in plot.space_widget.getPlotItem().items if getattr(i, "_is_highlight", False)]
    assert len(highlights) == 2
    assert plot.space_settings()["also"] == {"keypoint": [other, own]}
