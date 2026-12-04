"""Benchmark the two adapter variants of the pynapple query layer on a real session.

    python tests/_test_bench_query.py <session.nc> [feature]

(a) convert the windowed variable to a ``TsdFrame`` and select by metadata;
(b) select dims in xarray first and convert only the result.

Both are measured cold (first touch of a trial, from disk) and warm, for a
trial-sized and a session-wide window, with several panels and over a run of
playback ticks, with peak memory.
"""

from __future__ import annotations

import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable

import numpy as np
import pynapple as nap
import xarray as xr

from ethograph.io.data_loader import load_features_dataset
from ethograph.io.query import select_info, time_dim_of, to_pynapple

N_PANELS = 6
N_TICKS = 60


def variant_a(da: xr.DataArray, pins: dict, start: float, t0: float, t1: float):
    tdim = time_dim_of(da)
    windowed = da.sel({tdim: slice(t0 - start, t1 - start)})
    return select_info(to_pynapple(windowed, start=start), **pins)


def variant_b(da: xr.DataArray, pins: dict, start: float, t0: float, t1: float):
    tdim = time_dim_of(da)
    picked = da.sel({k: [v] for k, v in pins.items()})
    return to_pynapple(picked.sel({tdim: slice(t0 - start, t1 - start)}), start=start)


def session_wide(variant: Callable, trials: list, pins: dict, feature: str):
    pieces = [variant(ds[feature], pins, start, start, stop) for ds, start, stop in trials]
    t = np.concatenate([p.t for p in pieces])
    d = np.concatenate([np.asarray(p.values) for p in pieces])
    return nap.TsdFrame(t=t, d=d) if d.ndim == 2 else nap.Tsd(t=t, d=d)


def ms(fn: Callable, repeat: int) -> tuple[float, float]:
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1e3)
    return statistics.median(times), max(times)


def peak_mb(fn: Callable) -> float:
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1e6


def main(path: str, feature: str = "position") -> None:
    result = load_features_dataset(path)
    dt, alignment = result.dt, result.nwb_alignment
    trials = [(dt.trial(t), alignment.start_time(t), alignment.stop_time(t)) for t in result.trial_ids]
    da = trials[0][0][feature]
    tdim = time_dim_of(da)
    free = max((d for d in da.dims if d != tdim), key=lambda d: da.sizes[d] if d == "space" else 0)
    pins = {str(d): da.coords[d].values[0] for d in da.dims if d not in (tdim, free)}
    print(f"{path}\n{feature} {dict(da.sizes)}  pins={pins}  free={free}  trials={len(trials)}")
    print(f"total samples {sum(ds.sizes[tdim] for ds, _, _ in trials)}\n")

    for name, variant in (("a: frame then select_info", variant_a), ("b: xarray sel then frame", variant_b)):
        print(name)
        # cold: each call touches a trial nothing has read yet
        cold_trials = iter(trials[1:])

        def cold(variant=variant, cold_trials=cold_trials):
            ds, start, stop = next(cold_trials)
            variant(ds[feature], pins, start, start, stop)

        print("  trial window, cold      median %.2f ms  max %.2f ms" % ms(cold, 20))
        ds, start, stop = trials[1]
        warm = lambda variant=variant: variant(ds[feature], pins, start, start, stop)  # noqa: E731
        print("  trial window, warm      median %.2f ms  max %.2f ms" % ms(warm, 200))
        panels = lambda warm=warm: [warm() for _ in range(N_PANELS)]  # noqa: E731
        print(f"  {N_PANELS} panels, warm          median %.2f ms  max %.2f ms" % ms(panels, 50))
        t = time.perf_counter()
        for _ in range(N_TICKS):
            panels()
        print(f"  playback, {N_TICKS} ticks x {N_PANELS}   {(time.perf_counter() - t) * 1e3 / N_TICKS:.2f} ms per tick")
        print(f"  trial window peak       {peak_mb(warm):.2f} MB")
        wide = lambda variant=variant: session_wide(variant, trials, pins, feature)  # noqa: E731
        t = time.perf_counter()
        peak = peak_mb(wide)
        print(f"  session window, first   {(time.perf_counter() - t) * 1e3:.0f} ms  peak {peak:.1f} MB")
        print("  session window, again   median %.0f ms  max %.0f ms" % ms(wide, 5))
        print()

    # What ships: SessionLoader over the tree, variant (b) plus the kept session assembly.
    print("loader: SessionLoader.select")
    loader = result.data_loader
    sel = {k: str(v) for k, v in pins.items()}
    span = loader.trials.duration(result.trial_ids[1])
    on_trial = loader.at_trial(result.trial_ids[1])
    warm = lambda: on_trial.select(feature, sel, 0.0, span)  # noqa: E731
    print("  trial window            median %.2f ms  max %.2f ms" % ms(warm, 200))
    panels = lambda: [warm() for _ in range(N_PANELS)]  # noqa: E731
    print(f"  {N_PANELS} panels                median %.2f ms  max %.2f ms" % ms(panels, 50))
    print(f"  trial window peak       {peak_mb(warm):.2f} MB")
    end = float(loader.trials.stops.max())
    wide = lambda: loader.select(feature, sel, 0.0, end)  # noqa: E731
    t = time.perf_counter()
    peak = peak_mb(wide)
    print(f"  session window, first   {(time.perf_counter() - t) * 1e3:.0f} ms  peak {peak:.1f} MB")
    print("  session window, again   median %.2f ms  max %.2f ms" % ms(wide, 20))
    pan = lambda: loader.select(feature, sel, end / 2, end / 2 + 30.0)  # noqa: E731
    print("  30 s of the session     median %.2f ms  max %.2f ms" % ms(pan, 100))


if __name__ == "__main__":
    main(*sys.argv[1:])
