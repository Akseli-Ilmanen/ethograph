"""Stacked panels show one x-range, whatever limits each of them was left with."""

from __future__ import annotations

import pytest

pytest.importorskip("qtpy")


def test_a_panel_with_stale_x_limits_still_ends_on_the_shared_range(birdpark_gui):
    """Each panel refreshes its own limits when it redraws, and not every panel
    redraws on a trial change: one left with another trial's limits must not
    keep an x-range of its own."""
    _, meta = birdpark_gui
    pc = meta.plot_container
    panels = pc._visible_panel_widgets()
    assert len(panels) >= 2
    master, stale = panels[0], panels[-1]
    t0, t1 = master.vb.viewRange()[0]
    span = t1 - t0
    stale.vb.setLimits(xMin=t0, xMax=t0 + span / 4, maxXRange=span / 4)

    master.vb.setXRange(t0 + span / 2, t0 + span * 0.9, padding=0)

    expected = master.vb.viewRange()[0]
    for panel in panels:
        assert panel.vb.viewRange()[0] == pytest.approx(expected)
