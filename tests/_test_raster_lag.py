"""Ad-hoc: the raster's display lag on a real session. ``ETHOGRAPH_TEST_SESSION=... pytest -s``."""

import os
from pathlib import Path

import numpy as np
import pytest

from ethograph.gui.plots_trialoverview import open_trial_overview
from ethograph.gui.session_open import SessionOpener
from ethograph.open_request import OpenRequest

SESSION = os.environ.get("ETHOGRAPH_TEST_SESSION")


@pytest.mark.skipif(not SESSION, reason="set ETHOGRAPH_TEST_SESSION to a session file")
def test_lag(gui, qtbot):
    shell, meta = gui
    SessionOpener(meta, shell).handle(OpenRequest(str(Path(SESSION).resolve()), unit="148"))
    ephys = meta.ephys_widget
    plot = open_trial_overview(meta, shell)
    raster = meta.plot_container.raster_plot
    drawn: list[np.ndarray] = []
    original = raster.set_multi_cluster_spike_data
    raster.set_multi_cluster_spike_data = lambda entries: (
        drawn.append(np.sort(np.concatenate([e[0] for e in entries]))),
        original(entries),
    )
    trial = meta.app_state.trials_sel

    def overview():
        qtbot.wait(100)
        return ephys.trial_spikes([148], [trial])[trial]

    ephys._draw_raster()
    base_raster, base_overview = drawn[-1], overview()
    for lag in (100, -100):
        ephys.raster_lag_slider.setValue(lag)
        shifted, ov = drawn[-1], overview()
        common = np.intersect1d(np.round(base_raster - lag / 1000, 6), np.round(shifted, 6))
        print(
            f"lag {lag:+d}: label={ephys.raster_lag_label.text()!r} raster {len(base_raster)}->{len(shifted)} spikes,"
            f" {len(common)} of them the same spikes moved by {-lag} ms |"
            f" overview first spike {base_overview[0]:.4f} -> {ov[0]:.4f}"
        )
    ephys.raster_lag_reset.click()
    assert np.array_equal(drawn[-1], base_raster)
    print("reset: back to the unshifted raster; overview spikes drawn:", sum(len(i._spikes) for i in plot._items))
