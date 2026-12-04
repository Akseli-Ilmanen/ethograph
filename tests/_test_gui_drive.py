"""Drive the real GUI over real sessions and compare what it draws with the storage.

    python tests/_test_gui_drive.py <out_dir> [name ...]

Opens the main window per session, then walks trials, scopes, label and
sequence navigation, extra panels and playback. After every step each line
panel's curve is compared with a direct read of the session's storage
(xarray ``.sel`` / pynapple ``restrict``), and a screenshot is saved to
*out_dir*. Nothing is written to a session: settings go to *out_dir*, labels
are only ever changed in memory, and the process exits without closing.
"""

from __future__ import annotations

import faulthandler
import logging
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from qtpy.QtWidgets import QApplication

import ethograph.utils.paths as paths_module
from ethograph.datasets import dataset_dir, resolve_dataset_paths

OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)


def template(key: str) -> dict:
    return {k: v for k, v in resolve_dataset_paths(key).items() if isinstance(v, str)}


#: Resolved while the example cache is still the user's own; the GUI's settings then go to OUT.
EXAMPLES = {key: template(key) for key in ("moll2025", "lockbox", "philodoptera", "birdpark")}
MOLL_NPZ = dataset_dir("moll2025").parent / "Moll2025_pynapple" / "beakTip_speed.npz"
os.environ[paths_module.ETHOGRAPH_HOME_ENV] = str(OUT / "home")

from ethograph.gui.app_state import ObservableAppState  # noqa: E402
from ethograph.gui.main_window import EthographMainWindow  # noqa: E402
from ethograph.gui.widgets_meta import MetaWidget  # noqa: E402
from ethograph.utils.xr_utils import get_time_coord, sel_valid  # noqa: E402

SESSION_SCOPE = "Session start → Session end"
TRIAL_SCOPE = "Trial start → Trial end"
BIG_NC = Path(
    r"C:\Users\aksel\Documents\AI_data\derivatives\sub-02_id-Poppy\ses-000_date-20260311_01\behav\Trial_data_compare.nc"
)

results: list[tuple[str, str, str]] = []
errors: list[str] = []


class _Errors(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno >= logging.ERROR:
            errors.append(f"{record.name}: {record.getMessage()}")


logging.getLogger().addHandler(_Errors())
sys.excepthook = lambda kind, value, tb: errors.append("".join(traceback.format_exception(kind, value, tb))[-1500:])


def pump(seconds: float = 0.25) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        QApplication.processEvents()
        time.sleep(0.01)


def record(session: str, step: str, ok: bool, detail: str = "") -> None:
    results.append((session, step, "ok  " if ok else "FAIL"))
    print(f"{'ok  ' if ok else 'FAIL'} {session:14s} {step:42s} {detail}", flush=True)


def shot(shell, session: str, step: str) -> None:
    pump(0.3)
    shell.grab().save(str(OUT / f"{session}__{step.replace(' ', '_').replace(',', '')}.png"))


# ---------------------------------------------------------------------------
# Reference reads straight from the storage
# ---------------------------------------------------------------------------


def reference(meta, feature: str, selections: dict, trial, lo: float, hi: float):
    """``(time, values)`` of *feature* in trial-relative ``[lo, hi]`` of *trial*, read without the loader."""
    state = meta.app_state
    if state.dt is not None:
        da = state.dt.trial(trial)[feature]
        pins = {k: v for k, v in selections.items() if k in da.dims}
        coerced = {}
        for k, v in pins.items():
            if k in da.coords and da.coords[k].dtype.kind in "iuf":
                v = da.coords[k].dtype.type(v)
            elif k not in da.coords:
                v = int(v)
            coerced[k] = v
        tname = get_time_coord(da).name
        da = da.sel({tname: slice(lo, hi)})
        values, _ = sel_valid(da, coerced)
        return np.asarray(da[tname].values, dtype=float), np.asarray(values)
    import pynapple as nap

    data = state.data_loader.base.store.data
    obj = data.get(feature)
    if obj is None:
        return None
    start = state.source_collection.to_session(trial, 0.0)
    obj = obj.restrict(nap.IntervalSet(start + lo, max(start + hi, start + lo + 1e-6)))
    values = np.asarray(obj.values)
    return np.asarray(obj.t, dtype=float) - start, values


def check_curves(meta, session: str, step: str) -> None:
    """Every line panel draws the samples the storage holds for its window."""
    state = meta.app_state
    pump(0.4)
    plots = list(meta.plot_container.line_plots)
    if not plots:
        record(session, step, True, "(no line panels)")
        return
    for i, plot in enumerate(plots):
        feature = plot._effective_feature()
        selections = dict(plot._effective_selections())
        if feature is None or state.data_loader.is_derived(feature):
            continue
        curves = [it for it in plot.plot_items if hasattr(it, "xData") and it.xData is not None]
        t0, t1 = plot.get_current_xlim()
        tag = f"{step} [{i}:{feature}]"
        if state.display_basis == "session":
            trial = state.trials_sel
            offset = state.source_collection.to_session(trial, 0.0)
        else:
            trial, offset = state.trials_sel, 0.0
        try:
            ref = reference(meta, feature, selections, trial, t0 - offset, t1 - offset)
        except Exception as exc:  # the reference itself is what failed, not the GUI
            record(session, tag, False, f"reference read raised {exc!r}")
            continue
        if ref is None:
            continue
        ref_t, ref_v = ref
        if ref_v.ndim > 1:
            ref_v = ref_v.reshape(len(ref_v), -1)[:, 0]
        if not curves:
            record(session, tag, len(ref_t) == 0, f"nothing drawn, storage has {len(ref_t)} samples in view")
            continue
        x, y = np.asarray(curves[0].xData, dtype=float), np.asarray(curves[0].yData, dtype=float)
        # The panel may hold more than the viewport (and, on a session axis, other trials).
        keep = (x >= ref_t[0] + offset - 1e-9) & (x <= ref_t[-1] + offset + 1e-9) if len(ref_t) else np.zeros(0, bool)
        x, y = x[keep], y[keep]
        finite = np.isfinite(ref_v)
        same = (
            len(x) == len(ref_t)
            and np.allclose(x, ref_t + offset, atol=1e-6)
            and np.allclose(y[finite], ref_v[finite], rtol=1e-6, atol=1e-9)
        )
        record(
            session, tag, same, f"{len(x)} drawn / {len(ref_t)} stored, view {t0:.2f}..{t1:.2f} ({state.display_basis})"
        )


# ---------------------------------------------------------------------------
# The walk
# ---------------------------------------------------------------------------


def open_window():
    shell = EthographMainWindow()
    meta = MetaWidget(shell)
    shell.attach_meta_widget(meta)
    meta._check_unsaved_changes = lambda event: True
    local = OUT / "local_settings"

    def _local_settings_path(self):
        nc = getattr(self, "nc_file_path", None)
        return None if not nc else local / Path(str(nc)).stem / ObservableAppState.LOCAL_SETTINGS_FILENAME

    ObservableAppState._local_settings_path = _local_settings_path
    meta.app_state._layout_snapshot_provider = None
    shell.resize(1500, 950)
    shell.show()
    return shell, meta


def load(meta, paths: dict) -> None:
    io = meta.io_widget
    io._clear_all_line_edits()
    meta.app_state._suspend_local_autoload = True
    for key, edit in (
        ("nc_file_path", io.nc_file_path_edit),
        ("video_folder", io.video_folder_edit),
        ("audio_folder", io.audio_folder_edit),
        ("pose_folder", io.pose_folder_edit),
    ):
        if paths.get(key):
            edit.setText(paths[key])
            setattr(meta.app_state, key, paths[key])
    meta.app_state._suspend_local_autoload = False
    meta.data_widget.on_load_clicked()
    pump(1.5)


def walk(session: str, paths: dict, *, add_labels: bool) -> None:
    shell, meta = open_window()
    state, nav = meta.app_state, meta.navigation_widget
    try:
        load(meta, paths)
        if not state.ready:
            record(session, "load", False, "app_state.ready is False")
            return
        loader = state.data_loader
        trials = loader.trials
        record(
            session,
            "load",
            True,
            f"{loader.backend}, {len(state.trials)} trials, clock "
            f"{'none' if trials is None else 'inferred' if trials.inferred else 'session'}",
        )
        shot(shell, session, "1 loaded")
        check_curves(meta, session, "first trial")

        # --- every panel type for a second feature --------------------------
        features = [f for f in loader.catalog.feature_choices() if not loader.is_derived(f)]
        for kind in ("lineplot", "heatmap"):
            for feature in features[:3]:
                try:
                    meta.plot_container.add_panel(kind, feature=feature)
                except Exception as exc:
                    record(session, f"add {kind} {feature}", False, repr(exc))
        meta.plot_container.schedule_labels_redraw()
        check_curves(meta, session, "extra panels")
        shot(shell, session, "2 panels")

        # --- trials ---------------------------------------------------------
        picks = state.trials[:: max(1, len(state.trials) // 4)][:5]
        for trial in picks[1:]:
            nav.navigate_to_trial(trial)
            check_curves(meta, session, f"trial {trial}")
        nav.next_trial()
        nav.prev_trial()
        check_curves(meta, session, "next, prev trial")

        # --- zoom and pan inside a trial -------------------------------------
        wb = state.window_bounds
        if wb is not None and wb.duration > 0.5:
            master = meta.plot_container.line_plots[0] if meta.plot_container.line_plots else None
            if master is not None:
                mid = (wb.start_s + wb.end_s) / 2
                master.vb.setXRange(mid - wb.duration / 8, mid + wb.duration / 8, padding=0)
                check_curves(meta, session, "zoomed")
                master.vb.setXRange(wb.start_s, wb.start_s + wb.duration / 4, padding=0)
                check_curves(meta, session, "panned to the start")
                nav.step_window_forward()
                check_curves(meta, session, "window step")

        # --- labels (memory only) -------------------------------------------
        if add_labels and wb is not None:
            for trial in picks[:2]:
                span = trials.duration(trial) if trials is not None and trials.index(trial) is not None else wb.duration
                df = pd.DataFrame(
                    {
                        "onset_s": [0.2 * span, 0.5 * span],
                        "offset_s": [0.3 * span, 0.6 * span],
                        "labels": [1, 2],
                        "individual": ["default", "default"],
                    }
                )
                state.set_trial_intervals(trial, df)
            state.label_intervals = state.get_trial_intervals(state.trials_sel)
            meta.data_widget.update_label_plot()

        have_labels = state._all_labels_df is not None and not state._all_labels_df.empty
        if have_labels:
            nav.navigate_combo.setCurrentText("Label")
            pump(0.5)
            record(session, "label mode", state.navigate_mode == "label" and state.display_basis == "trial")
            check_curves(meta, session, "label window")
            shot(shell, session, "3 label")
            for _ in range(3):
                nav._navigate(1)
                check_curves(meta, session, "next label")
            first = state._all_labels_df["labels"].astype(int).iloc[0]
            second = state._all_labels_df["labels"].astype(int).iloc[1] if len(state._all_labels_df) > 1 else first
            nav.navigate_combo.setCurrentText("Sequence")
            pump(0.3)
            state.sequence_pattern = f"{first}-{second}"
            for edit_name in ("sequence_edit", "pattern_edit", "sequence_input"):
                edit = getattr(nav, edit_name, None)
                if edit is not None:
                    edit.setText(f"{first}-{second}")
            nav._on_sequence_search()
            pump(0.5)
            record(session, "sequence mode", state.navigate_mode == "sequence", f"{len(nav._sequence_matches)} matches")
            check_curves(meta, session, "sequence window")
            nav._navigate(1)
            check_curves(meta, session, "next sequence")
            nav.navigate_combo.setCurrentText("Trial")
            pump(0.5)
            check_curves(meta, session, "back to trial mode")

        # --- session scope ---------------------------------------------------
        model = nav.scope_combo.model()
        idx = nav.scope_combo.findText(SESSION_SCOPE)
        enabled = idx >= 0 and model.item(idx).isEnabled()
        if enabled:
            nav.scope_combo.setCurrentText(SESSION_SCOPE)
            pump(1.0)
            sr = state.source_collection.session_range
            wb = state.window_bounds
            record(
                session,
                "session scope",
                state.display_basis == "session"
                and wb is not None
                and sr is not None
                and abs(wb.end_s - sr.end_s) < 1e-6,
                f"axis {wb}",
            )
            check_curves(meta, session, "session axis")
            shot(shell, session, "4 session")
            for trial in picks[1:3]:
                nav.navigate_to_trial(trial)
                check_curves(meta, session, f"session, trial {trial}")
            view = state.get_display_intervals()
            if view is not None and not view.empty:
                row = view.iloc[0]
                want = state.source_collection.to_session(row["trial"], 0.0)
                stored = state.get_trial_intervals(row["trial"])["onset_s"].min()
                record(session, "labels on the session axis", row["onset_s"] >= want - 1e-9, f"{stored=:.3f}")
            nav.scope_combo.setCurrentText(TRIAL_SCOPE)
            pump(0.8)
            record(session, "back to trial scope", state.display_basis == "trial")
            check_curves(meta, session, "trial scope again")
        else:
            record(session, "session scope", True, "(not offered for this session)")

        # --- changepoints: what a click snaps to is what is drawn -------------
        for plot in meta.plot_container.line_plots:
            feature = plot._effective_feature()
            if feature is None or loader.is_derived(feature):
                continue
            t0, t1 = plot.get_current_xlim()
            drawn = loader.select(feature, plot._effective_selections(), t0, t1)
            snapped = loader.get_cp_times(feature, plot._effective_selections(), t0, t1)
            if drawn is None or not drawn.changepoints:
                continue
            marks = np.unique(np.concatenate([drawn.time[m.astype(bool)] for m in drawn.changepoints.values()]))
            record(
                session,
                f"changepoints [{feature}]",
                len(marks) == len(snapped) and np.allclose(marks, snapped, atol=1e-6),
                f"{len(marks)} drawn, {len(snapped)} snapped",
            )

        # --- playback ---------------------------------------------------------
        before = len(errors)
        try:
            meta.plot_container.toggle_pause_resume()
            pump(1.5)
            meta.plot_container.toggle_pause_resume()
            pump(0.3)
            record(session, "playback", len(errors) == before, "1.5 s")
        except Exception as exc:
            record(session, "playback", False, repr(exc))
        check_curves(meta, session, "after playback")
        shot(shell, session, "5 end")
    except Exception:
        record(session, "walk raised", False, traceback.format_exc()[-1200:])
    finally:
        shell.hide()


SESSIONS = {
    "moll_nc": lambda: (EXAMPLES["moll2025"], True),
    "moll_pynapple": lambda: ({"nc_file_path": str(MOLL_NPZ)}, True),
    "lockbox": lambda: (EXAMPLES["lockbox"], True),
    "philodoptera": lambda: (EXAMPLES["philodoptera"], True),
    "birdpark": lambda: (EXAMPLES["birdpark"], True),
    # A real 209-trial session: read-only, its own labels are walked.
    "big_nc": lambda: ({"nc_file_path": str(BIG_NC)}, False),
}


def main() -> None:
    # A walk that stops moving says where: the stacks are dumped every two minutes.
    faulthandler.dump_traceback_later(120, repeat=True)
    app = QApplication.instance() or QApplication(sys.argv)
    paths_module.seed_defaults(OUT / "home" / paths_module.DEFAULTS_DIRNAME)
    for name in sys.argv[2:] or list(SESSIONS):
        paths, add_labels = SESSIONS[name]()
        if not Path(paths["nc_file_path"]).exists():
            record(name, "load", True, "(not on this machine)")
            continue
        seen = len(errors)
        walk(name, paths, add_labels=add_labels)
        for message in errors[seen:]:
            print(f"ERR  {name:14s} {message[:600]}", flush=True)
    failed = [r for r in results if r[2] == "FAIL"]
    print(f"\n{len(results) - len(failed)} ok, {len(failed)} failed, {len(errors)} logged errors")
    app.processEvents()
    os._exit(1 if failed or errors else 0)


if __name__ == "__main__":
    main()
