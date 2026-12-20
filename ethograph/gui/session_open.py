"""Opening a session file in the GUI: what ``ethograph open`` and an ``ethograph://`` link end in.

The session file's paths go into the same fields the start page fills and
the session loads through the same Load (``IOWidget._on_load_clicked``);
there is no second loader. A request for the session that is already open
only selects the unit and navigates. A request for another session closes
this window (the usual prompt asks about unsaved labels) and starts ethograph
again on the new one: a window holds one session for its whole life.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

from qtpy.QtCore import QObject, Qt

from ethograph.io.session_file import SessionFile, SessionFileError, load_session_file
from ethograph.open_request import OpenRequest

from .notify import notify, notify_dialog

logger = logging.getLogger(__name__)


def relaunch_command(request: OpenRequest) -> list[str]:
    """The command that opens *request* in a new ethograph process: an argument list, never a shell string."""
    command = [sys.executable, "-m", "ethograph", "open", request.session]
    for flag, value in (("--unit", request.unit), ("--trial", request.trial), ("--time", request.time)):
        if value is not None:
            command += [flag, str(value)]
    return command


class SessionOpener(QObject):
    """Handles every :class:`OpenRequest` that reaches this window."""

    def __init__(self, meta, shell, server=None):
        super().__init__(shell)
        self.meta = meta
        self.shell = shell
        self.app_state = meta.app_state
        self._server = server
        #: The session file this window was loaded from, when it was loaded from one.
        self.loaded: Path | None = None
        if server is not None:
            server.request_received.connect(self.handle)

    def handle(self, request: OpenRequest) -> None:
        """Open *request* here: load it, or only select and navigate, or hand over to a new window."""
        try:
            session = load_session_file(request.session)
        except SessionFileError as exc:
            self._to_front()
            notify_dialog(str(exc), "warning", "Cannot open session", self.shell)
            return
        if not self.app_state.ready:
            self._load(session)
        elif self.loaded != session.path:
            self._hand_over(request)
            return
        if self.app_state.ready:
            self._select_and_navigate(request)
            self._to_front()

    # --- Loading ------------------------------------------------------------

    def _load(self, session: SessionFile) -> None:
        if session.source is None:
            notify_dialog("\n".join(session.problems), "warning", "Cannot open session", self.shell)
            return
        io, state = self.meta.io_widget, self.app_state
        io._clear_all_line_edits()
        # The data source first, so the session's own local settings are the
        # ones restored; the session file then overrides what they brought back.
        # A key the file leaves out keeps what the GUI remembers for that source.
        fields = {
            "nc_file_path": session.source,
            "nwb_file_path": session.alignment,
            "metadata_path": session.metadata,
            "video_folder": session.video_folder,
            "neurons_path": session.units,
        }
        for name, value in fields.items():
            if value is None and name != "nc_file_path":
                continue
            getattr(io, f"{name}_edit").setText(str(value))
            setattr(state, name, str(value))
        if session.import_labels is not None:
            io.import_labels_checkbox.setChecked(session.import_labels)
        if session.import_labels and session.labels is not None:
            # The session file sits in the session folder; its labels.tsv is the session's,
            # also when the data source is a subfolder that has none of its own.
            state.labels_import_path = str(session.labels)
        io._on_load_clicked()
        if not state.ready:
            return  # the loader has said why
        self.loaded = session.path
        if session.name:
            self.shell.setWindowTitle(f"ethograph — {session.name}")
        if session.problems:
            notify_dialog(
                "The session opened without:\n" + "\n".join(session.problems),
                "warning",
                "Session opened with missing files",
                self.shell,
            )

    def _hand_over(self, request: OpenRequest) -> None:
        """Another session: close this window (it asks about unsaved labels), then start on the new one."""
        self._to_front()
        if not self.shell.close():
            return  # the user kept this session
        if self._server is not None:
            self._server.close()
        subprocess.Popen(relaunch_command(request))  # noqa: S603 - our own interpreter, a validated request

    # --- The fast path ------------------------------------------------------

    def _select_and_navigate(self, request: OpenRequest) -> None:
        if request.unit is not None:
            ephys = getattr(self.meta, "ephys_widget", None)
            if ephys is None or not ephys.show_only_unit(request.unit):
                notify(f"Unit {request.unit} is not in this session's neuron table.", severity="warning")
            elif not self.meta.plot_container._panel_visible["raster"]:
                # A unit asked for by a link is asked for to be seen: the table is
                # filtered to it, and the raster opens (as from the add-panel
                # popup) unless it is already there.
                self.meta._add_raster_panel(None)
        if request.trial is None and request.time is None:
            return
        nav = self.meta.navigation_widget
        trial = self.app_state.trials_sel
        if request.trial is not None:
            trial = next((t for t in self.app_state.trials if str(t) == request.trial), None)
            if trial is None:
                notify(f"Trial {request.trial} is not among the trials the table shows.", severity="warning")
                return
        if request.time is None:
            nav.navigate_to_trial(trial)
        else:
            nav.navigate_to_trial_time(trial, request.time)

    def _to_front(self) -> None:
        shell = self.shell
        shell.setWindowState((shell.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive)
        shell.show()
        shell.raise_()
        shell.activateWindow()
