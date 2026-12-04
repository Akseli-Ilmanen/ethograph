"""Video-grid clips drawn by a skeleton or space panel instead of a camera.

The video grid normally decodes each label's clip from video. With a panel
as its source it renders the clip instead: an offscreen copy of the chosen
panel is given the live panel's own settings (feature, 2D/3D, individuals,
keypoints, meshes, following camera, colour-by, confidence threshold — the
shared Pose / Space settings come with ``app_state``), read on the clip's
trial clock (:meth:`~ethograph.io.catalog.SessionLoader.at_trial`), and
grabbed frame by frame. The grid then plays, sorts and exports those frames
exactly like decoded video.

Rendering touches Qt widgets and OpenGL, so it runs on the GUI thread only.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtGui import QImage
from qtpy.QtWidgets import QApplication, QVBoxLayout, QWidget

from ethograph.gui.dialog_label_gridview import _dock_label, _parent_dock
from ethograph.gui.plots_skeleton import SkeletonPlot
from ethograph.gui.plots_space import SpacePlot

if TYPE_CHECKING:
    from ethograph.gui.dialog_video_grid import ClipEntry

#: Pixel size panels are rendered at: big enough for an exported slide, small
#: enough that a page of clips stays in memory.
PANEL_RENDER_SIZE = (480, 360)

PANEL_SKELETON = "skeleton"
PANEL_SPACE = "space"


@dataclass(frozen=True)
class PanelSource:
    """An open panel the grid can render clips from."""

    name: str
    kind: str
    plot: SkeletonPlot | SpacePlot


def panel_sources(data_widget) -> list[PanelSource]:
    """Every open skeleton and space panel, named as its dock is titled."""
    sources: list[PanelSource] = []
    for kind, label, plots in (
        (PANEL_SKELETON, "Skeleton plot", getattr(data_widget, "skeleton_plots", None) or []),
        (PANEL_SPACE, "Space plot", getattr(data_widget, "space_plots", None) or []),
    ):
        for i, plot in enumerate(plots, start=1):
            if plot.isVisible():
                sources.append(PanelSource(_dock_label(_parent_dock(plot), f"{label} {i}"), kind, plot))
    return sources


def render_times(t0: float, t1: float, fps: float) -> np.ndarray:
    """Frame instants from *t0* to *t1* inclusive at *fps* — the decoded-video layout."""
    n = int(math.floor(max(0.0, t1 - t0) * fps + 1e-9)) + 1
    return t0 + np.arange(n) / fps


def data_rate(time: np.ndarray | None) -> float | None:
    """The sampling rate of *time*, or ``None`` when it has no regular step."""
    if time is None or len(time) < 2:
        return None
    steps = np.diff(np.asarray(time, dtype=float))
    steps = steps[np.isfinite(steps) & (steps > 0)]
    return float(1.0 / np.median(steps)) if len(steps) else None


def _grab_rgb(widget: QWidget) -> np.ndarray:
    # RGBA rows are exactly 4·w bytes — RGB888 rows are padded to 4 bytes.
    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = image.width(), image.height()
    ptr = image.constBits()
    if hasattr(ptr, "setsize"):  # PyQt hands an unsized pointer; PySide a sized memoryview
        ptr.setsize(h * w * 4)
    pixels = np.frombuffer(ptr, dtype=np.uint8)  # type: ignore[call-overload]
    return pixels.reshape(h, w, 4)[..., :3].copy()


class PanelClipRenderer:
    """Renders clips from an offscreen copy of one panel.

    The copy lives as long as the renderer; ``close()`` drops it.
    """

    def __init__(self, source: PanelSource, app_state, max_fps: float):
        self.source = source
        self._app_state = app_state
        self._max_fps = float(max_fps)
        self._host = QWidget()
        self._host.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        layout = QVBoxLayout(self._host)
        layout.setContentsMargins(0, 0, 0, 0)
        if source.kind == PANEL_SKELETON:
            self._copy: SkeletonPlot | SpacePlot = SkeletonPlot(None, app_state)
            self._settings = source.plot.skeleton_settings()  # type: ignore[union-attr]
        else:
            self._copy = SpacePlot(None, app_state)
            self._settings = source.plot.space_settings()  # type: ignore[union-attr]
        layout.addWidget(self._copy)
        self._host.resize(*PANEL_RENDER_SIZE)
        self._host.show()
        self._trial: object = None

    def close(self) -> None:
        self._host.close()
        self._host.deleteLater()

    def render(self, entries: list[ClipEntry], progress_cb: Callable[[int], bool] | None = None) -> None:
        """Fill ``frames`` / ``fps`` of the clips still lacking them; a ``False``
        from *progress_cb* (called with the clips done) stops early."""
        todo = [e for e in entries if e.frames is None and e.error is None]
        for done, entry in enumerate(sorted(todo, key=lambda e: (str(e.trial), e.t0))):
            if progress_cb is not None and not progress_cb(done):
                return
            self._render_clip(entry)
        if progress_cb is not None:
            progress_cb(len(todo))

    def _bind(self, trial) -> bool:
        """Read the copy on *trial*'s clock, with the live panel's settings."""
        if trial == self._trial:
            return True
        loader = getattr(self._app_state, "data_loader", None)
        if loader is None:
            return False
        copy = self._copy
        copy.set_store(loader.at_trial(trial))
        if isinstance(copy, SkeletonPlot):
            copy.apply_skeleton_settings(self._settings)
        else:
            copy.apply_space_settings(self._settings)
        self._trial = trial
        return True

    def _render_clip(self, entry: ClipEntry) -> None:
        if not self._bind(entry.trial):
            entry.error = "no dataset loaded"
            return
        copy = self._copy
        copy.clip_window = (entry.t0, entry.t1)
        if math.isfinite(entry.offset_s) and entry.offset_s > entry.onset_s:
            # The clip's own label is the highlighted one: its stretch of a trajectory takes its colour.
            rgb = tuple(int(entry.color_hex.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
            copy.highlight_time_segment(entry.onset_s, entry.offset_s, rgb)
        else:
            copy.clear_time_highlight()
        if isinstance(copy, SkeletonPlot):
            copy.set_time(entry.t0)
        else:
            copy.refresh()
        # A canvas swapped in (2D ↔ 3D) shows and lays out on the event loop.
        QApplication.processEvents()
        canvas = copy.canvas_widget
        times = copy.drawn_times
        if canvas is None or times is None or not len(times):
            entry.error = f"{self.source.name} has no data in this clip"
            return
        rate = data_rate(times)
        fps = min(rate, self._max_fps) if rate else self._max_fps
        frames = []
        for t in render_times(entry.t0, entry.t1, fps):
            if isinstance(copy, SkeletonPlot):
                copy.set_time(float(t))
            else:
                copy.seek_now(float(t))
            frames.append(_grab_rgb(canvas))
        entry.frames = np.stack(frames)
        entry.fps = float(fps)
