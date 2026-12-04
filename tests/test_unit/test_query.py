"""The pynapple query layer: one loader over either storage, on one clock.

The references here are plain xarray (``.sel`` on a trial's own dataset) and
plain pynapple (``restrict``), so a window that lands on other samples than it
did before the layer existed fails here.
"""

from __future__ import annotations

import statistics
import time

import numpy as np
import pandas as pd
import pynapple as nap
import pytest
import xarray as xr

from ethograph.io.catalog import (
    SESSION_CLOCK,
    DisplayClock,
    SessionLoader,
    catalog_from_pynapple,
    catalog_from_xarray,
)
from ethograph.io.data_loader import tree_loader
from ethograph.io.nwb_alignment import EmpytAlignment, TableAlignment
from ethograph.io.query import (
    SYNTHETIC_GAP_S,
    SessionTrials,
    TrialTreeStore,
    column_metadata,
    select_info,
    to_pynapple,
)
from ethograph.io.time_model import (
    TimeRange,
    TrialVideoBounds,
    build_label_window,
    build_sequence_window,
    build_trial_window,
)
from ethograph.io.trialtree import TrialTree

FS = 100.0
STARTS = {1: 10.0, 2: 30.0}
LENGTHS = {1: 400, 2: 250}
FEATURES = ("position", "speed", "heading")


def _trial_ds(trial: int) -> xr.Dataset:
    rng = np.random.default_rng(trial)
    n = LENGTHS[trial]
    coords = {
        "time": np.arange(n) / FS,
        "space": ["x", "y"],
        "keypoint": ["beak", "tail", "wing"],
        "individual": ["bird_0", "bird_1"],
    }
    return xr.Dataset(
        {
            "position": (("time", "space", "keypoint", "individual"), rng.normal(size=(n, 2, 3, 2))),
            # Not time-first on purpose: storage order must not leak into the columns.
            "speed": (("keypoint", "individual", "time"), rng.normal(size=(3, 2, n))),
            "heading": (("time",), rng.normal(size=n)),
        },
        coords=coords,
        attrs={"trial": trial},
    )


@pytest.fixture(scope="module")
def tree() -> TrialTree:
    return TrialTree.from_datasets([_trial_ds(1), _trial_ds(2)], validate=False)


@pytest.fixture(scope="module")
def trials() -> SessionTrials:
    stops = [STARTS[t] + (LENGTHS[t] - 1) / FS for t in STARTS]
    return SessionTrials.from_intervals(list(STARTS), list(STARTS.values()), stops)


@pytest.fixture(scope="module")
def xarray_loader(tree, trials) -> SessionLoader:
    return SessionLoader(TrialTreeStore(tree, trials), catalog_from_xarray(tree.itrial(0), tree))


@pytest.fixture(scope="module")
def pynapple_loader(tree, trials) -> SessionLoader:
    """The same session as pynapple objects: every trial at its session time, dims in the column metadata."""
    data: dict = {}
    for feature in FEATURES:
        pieces = [to_pynapple(tree.trial(t)[feature], start=STARTS[t]) for t in STARTS]
        t = np.concatenate([p.t for p in pieces])
        d = np.concatenate([np.asarray(p.values) for p in pieces])
        if d.ndim == 1:
            data[feature] = nap.Tsd(t=t, d=d)
        else:
            da = tree.trial(1)[feature].transpose("time", ...)
            data[feature] = nap.TsdFrame(t=t, d=d, metadata=column_metadata(da, "time"))
    return SessionLoader.for_pynapple(data, catalog_from_pynapple(data), trials)


SELECTIONS = [
    ("position", {"space": "x", "keypoint": "tail", "individual": "bird_1"}),
    ("position", {"keypoint": "wing", "individual": "bird_0"}),
    ("speed", {"keypoint": "beak", "individual": "bird_1"}),
    ("speed", {"individual": "bird_0"}),
    ("heading", {}),
    # A key the feature has no dim for is ignored, on either storage.
    ("heading", {"keypoint": "beak", "individual": "bird_0"}),
]


# ---------------------------------------------------------------------------
# select_info ≡ xarray .sel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pins",
    [
        {"space": "y"},
        {"keypoint": "tail"},
        {"keypoint": ["beak", "wing"], "individual": "bird_1"},
        {"space": "x", "keypoint": "wing", "individual": "bird_0"},
    ],
)
def test_select_info_agrees_with_xarray_sel(pins):
    da = _trial_ds(1)["position"]
    picked = select_info(to_pynapple(da), **pins)
    listed = {k: v if isinstance(v, list) else [v] for k, v in pins.items()}
    expected = da.sel(listed).transpose("time", ...)
    np.testing.assert_array_equal(np.asarray(picked.values), expected.values.reshape(da.sizes["time"], -1))
    for dim, labels in column_metadata(expected, "time").items():
        assert list(picked.get_info(dim)) == list(labels)


# ---------------------------------------------------------------------------
# Both storages, one answer
# ---------------------------------------------------------------------------


def _same(a, b) -> None:
    assert a is not None and b is not None
    np.testing.assert_allclose(a.time, b.time, atol=1e-9)
    np.testing.assert_array_equal(np.asarray(a.data), np.asarray(b.data))
    assert a.dim_labels == b.dim_labels


@pytest.mark.parametrize(("feature", "selections"), SELECTIONS)
@pytest.mark.parametrize("trial", [1, 2])
def test_both_sources_agree_on_a_trial_window(xarray_loader, pynapple_loader, feature, selections, trial):
    # Windows inside the trial: past its end a continuous source shows its neighbour, a per-trial file nothing.
    for t0, t1 in ((None, None), (0.5, 1.25), (0.0, 0.0), (-1.0, 2.0)):
        _same(
            xarray_loader.at_trial(trial).select(feature, selections, t0, t1),
            pynapple_loader.at_trial(trial).select(feature, selections, t0, t1),
        )


@pytest.mark.parametrize(("feature", "selections"), SELECTIONS)
def test_both_sources_agree_on_a_session_window(xarray_loader, pynapple_loader, feature, selections):
    for t0, t1 in ((None, None), (12.0, 31.0), (0.0, 20.0), (29.9, 30.1)):
        _same(xarray_loader.select(feature, selections, t0, t1), pynapple_loader.select(feature, selections, t0, t1))


def test_dropdowns_are_the_same_on_either_source(xarray_loader, pynapple_loader):
    """A pynapple source with column metadata offers the dims a ``.nc`` does, by the same names."""
    for feature in FEATURES:
        ours, theirs = pynapple_loader.feature_dims(feature), xarray_loader.feature_dims(feature)
        assert {dim: sorted(values) for dim, values in ours.items()} == {d: sorted(v) for d, v in theirs.items()}
    for dim in ("individual", "keypoint", "space"):
        assert sorted(pynapple_loader.catalog.combo_values(dim)) == sorted(xarray_loader.catalog.combo_values(dim))
    assert not pynapple_loader.catalog.combos["individual"].placeholder


def test_a_value_the_dim_does_not_have_draws_nothing(xarray_loader, pynapple_loader):
    for loader in (xarray_loader, pynapple_loader):
        assert loader.at_trial(1).select("position", {"individual": "bird_9", "keypoint": "beak"}) is None


# ---------------------------------------------------------------------------
# Trial, label and sequence windows land on the samples they always did
# ---------------------------------------------------------------------------


def _windows(trial: int) -> dict[str, TimeRange]:
    """The window each navigation mode builds for *trial*, in the trial's own time."""
    bounds = TimeRange(0.0, (LENGTHS[trial] - 1) / FS)
    labels = pd.DataFrame(
        {
            "onset_s": [0.73, 1.5],
            "offset_s": [1.21, 1.5],
            "labels": [1, 2],
            "individual": ["bird_0", "bird_0"],
            "trial": trial,
        }
    )
    match = {"onset_s": 0.73, "offset_s": 1.5, "trial": trial}
    return {
        "trial": build_trial_window(TrialVideoBounds(str(trial), bounds), trial).core_range,
        "trial, padded": build_trial_window(TrialVideoBounds(str(trial), bounds), trial, 0.5, 0.5).time_range,
        "label": build_label_window(labels, 0, bounds, 0.2, 0.2).time_range,
        "point label": build_label_window(labels, 1, bounds, 0.1, 0.1).time_range,
        "sequence": build_sequence_window(match, bounds, 0.25, 0.25).time_range,
    }


@pytest.mark.parametrize("mode", ["trial", "trial, padded", "label", "point label", "sequence"])
@pytest.mark.parametrize("trial", [1, 2])
def test_navigation_windows_land_on_the_same_samples(tree, xarray_loader, pynapple_loader, trial, mode):
    win = _windows(trial)[mode]
    ds = tree.trial(trial)
    reference = ds["speed"].sel(keypoint="tail", individual="bird_0", time=slice(win.start_s, win.end_s))
    assert reference.sizes["time"] > 0
    for loader in (xarray_loader, pynapple_loader):
        loader = SessionLoader(loader.store, loader.catalog, lambda: DisplayClock(STARTS[trial], trial))
        got = loader.select("speed", {"keypoint": "tail", "individual": "bird_0"}, win.start_s, win.end_s)
        np.testing.assert_allclose(got.time, reference["time"].values, atol=1e-9)
        np.testing.assert_array_equal(got.data, reference.values)


def test_pynapple_trial_window_is_restrict(pynapple_loader, trials):
    obj = pynapple_loader.store.data["heading"]
    reference = obj.restrict(trials.window(2))
    got = pynapple_loader.at_trial(2).select("heading", {})
    np.testing.assert_array_equal(got.data, reference.values)
    np.testing.assert_allclose(got.time, reference.t - STARTS[2], atol=1e-9)


# ---------------------------------------------------------------------------
# The session clock
# ---------------------------------------------------------------------------


def test_the_display_shift_is_the_only_difference_between_clocks(xarray_loader):
    """Trial basis and session basis show one trial's samples; only the axis they sit on differs."""
    on_trial = xarray_loader.at_trial(2).select("heading", {})
    on_session = xarray_loader.select("heading", {}, STARTS[2], STARTS[2] + 100.0)
    np.testing.assert_array_equal(on_trial.data, on_session.data)
    np.testing.assert_allclose(on_trial.time + STARTS[2], on_session.time, atol=1e-9)
    assert xarray_loader.clock() is SESSION_CLOCK


def test_a_trial_that_overruns_is_cut_on_the_session_clock_only(tree):
    """Trial 1's data runs past trial 2's start: the session shows each sample once, the trial shows them all."""
    trials = SessionTrials.from_intervals([1, 2], [10.0, 12.0], [14.0, 14.5])
    loader = SessionLoader(TrialTreeStore(tree, trials), catalog_from_xarray(tree.itrial(0), tree))
    whole = loader.select("heading", {})
    assert np.all(np.diff(whole.time) > 0)
    assert len(loader.at_trial(1).select("heading", {}).time) == LENGTHS[1]
    np.testing.assert_array_equal(whole.data[whole.time >= 12.0], tree.trial(2)["heading"].values)


def test_alignment_without_a_clock_gets_a_synthetic_one(tree):
    """No session clock: trials one after another with a gap, flagged, each still its own samples from zero."""
    loader = tree_loader(tree, catalog_from_xarray(tree.itrial(0), tree), EmpytAlignment())
    trials = loader.trials
    assert trials.inferred and not trials.stops_given
    assert trials.starts.tolist() == pytest.approx([0.0, (LENGTHS[1] - 1) / FS + SYNTHETIC_GAP_S])
    second = loader.at_trial(2).select("heading", {})
    assert second.time[0] == pytest.approx(0.0)
    np.testing.assert_array_equal(second.data, tree.trial(2)["heading"].values)
    assert len(trials.ep) == 2


def test_alignment_with_a_clock_is_not_inferred(tree):
    table = pd.DataFrame({"trial": [1, 2], "start_time": [100.0, 200.0], "stop_time": [103.0, np.nan]})
    trials = tree_loader(tree, catalog_from_xarray(tree.itrial(0), tree), TableAlignment(table)).trials
    assert not trials.inferred and not trials.stops_given
    assert trials.starts.tolist() == [100.0, 200.0]
    # The stop the table lacks is where that trial's data ends.
    assert trials.stops.tolist() == pytest.approx([103.0, 200.0 + (LENGTHS[2] - 1) / FS])


def test_trials_that_touch_stay_separate_intervals():
    trials = SessionTrials.from_intervals(["a", "b", "c"], [0.0, 5.0, 9.0], [5.0, 11.0, 12.0])
    assert len(trials.ep) == 3
    assert list(trials.ep.get_info("trial")) == ["a", "b", "c"]
    assert trials.window("b").end[0] == 11.0


# ---------------------------------------------------------------------------
# Cost: the adapter runs on every redraw
# ---------------------------------------------------------------------------


def _median_ms(fn, repeat: int) -> float:
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples)


@pytest.fixture(scope="module")
def big_loader() -> SessionLoader:
    """200 trials of 7 s at 200 Hz, 42 columns: the shape of a real pose session."""
    rng = np.random.default_rng(0)
    n = 1400
    coords = {
        "time": np.arange(n) / 200.0,
        "space": list("xyz"),
        "keypoint": [f"k{i}" for i in range(14)],
        "individual": ["a"],
    }
    block = rng.normal(size=(n, 3, 14, 1))
    datasets = [
        xr.Dataset(
            {"position": (("time", "space", "keypoint", "individual"), block)}, coords=coords, attrs={"trial": i + 1}
        )
        for i in range(200)
    ]
    tree = TrialTree.from_datasets(datasets, validate=False)
    return tree_loader(tree, catalog_from_xarray(tree.itrial(0), tree), EmpytAlignment())


def test_a_trial_window_costs_milliseconds(big_loader):
    """Measured ~1.5 ms on a 1.2 GB session; a redraw of six panels must stay inside one frame."""
    loader = big_loader.at_trial(100)
    pins = {"keypoint": "k3", "individual": "a"}
    assert _median_ms(lambda: loader.select("position", pins, 1.0, 6.0), 30) < 15.0


def test_a_session_window_is_read_once(big_loader):
    """Panning the session must not read every trial again: the first call assembles, the rest restrict."""
    pins = {"keypoint": "k3", "individual": "a"}
    start = time.perf_counter()
    first = big_loader.select("position", pins, 0.0, 1e9)
    assembled_ms = (time.perf_counter() - start) * 1e3
    assert first.data.shape == (200 * 1400, 3)
    again_ms = _median_ms(lambda: big_loader.select("position", pins, 500.0, 520.0), 20)
    assert again_ms < 15.0
    assert again_ms < assembled_ms / 5


def test_a_second_loader_over_the_same_objects_names_the_same_dims():
    """Naming a frame's columns writes on the object; reading it again must not find a new dim there."""
    t = np.arange(10.0)
    data = {
        "lfp": nap.TsdFrame(t=t, d=np.zeros((10, 4)), metadata={"location": ["ca1"] * 4}),
        "position": nap.TsdFrame(t=t, d=np.zeros((10, 2)), columns=["x", "y"]),
    }
    first = SessionLoader.for_pynapple(data)
    again = SessionLoader.for_pynapple(data)
    for feature, dims in (("lfp", ["lfp_columns"]), ("position", ["space"])):
        assert list(first.feature_dims(feature)) == list(again.feature_dims(feature)) == dims
