"""One ethograph window per user takes the links: a named local socket between processes.

``ethograph open`` first tries to hand its request to a window that is
already open (:func:`send_to_running`) and only starts a GUI of its own when
nobody answers; that GUI then listens (:class:`InstanceServer`). A request on
the wire is one line of JSON and is validated on arrival exactly like one
typed on the command line.
"""

from __future__ import annotations

import getpass
import logging

from qtpy.QtCore import QObject, Signal
from qtpy.QtNetwork import QLocalServer, QLocalSocket

from ethograph.open_request import OpenRequest, OpenRequestError

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT_MS = 500
_WRITE_TIMEOUT_MS = 2000
_ACK = b"ok\n"


def server_name() -> str:
    """The socket's name: one per user, so two accounts on one machine never share a window."""
    return f"ethograph-{getpass.getuser()}"


def send_to_running(request: OpenRequest, name: str | None = None) -> bool:
    """Hand *request* to the ethograph window that is listening; ``False`` when none is."""
    socket = QLocalSocket()
    socket.connectToServer(name or server_name())
    if not socket.waitForConnected(_CONNECT_TIMEOUT_MS):
        return False
    socket.write(request.to_json().encode("utf-8") + b"\n")
    delivered = socket.waitForBytesWritten(_WRITE_TIMEOUT_MS) and socket.waitForReadyRead(_WRITE_TIMEOUT_MS)
    delivered = bool(delivered) and socket.readAll().data() == _ACK
    socket.disconnectFromServer()
    return delivered


class InstanceServer(QObject):
    """Listens for requests from later ``ethograph open`` processes."""

    request_received = Signal(object)

    def __init__(self, name: str | None = None, parent: QObject | None = None):
        super().__init__(parent)
        self.name = name or server_name()
        self._server = QLocalServer(self)
        self._server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self._server.newConnection.connect(self._on_connection)

    def listen(self) -> bool:
        """Become the listener; ``False`` when another window already is."""
        probe = QLocalSocket()
        probe.connectToServer(self.name)
        if probe.waitForConnected(_CONNECT_TIMEOUT_MS):
            probe.disconnectFromServer()
            return False
        # Nobody answered: a socket file left by a crashed process (Unix) is stale.
        QLocalServer.removeServer(self.name)
        listening = self._server.listen(self.name)
        if not listening:
            logger.warning("Cannot listen for ethograph:// links: %s", self._server.errorString())
        return listening

    def close(self) -> None:
        self._server.close()

    def _on_connection(self) -> None:
        while self._server.hasPendingConnections():
            socket = self._server.nextPendingConnection()
            assert socket is not None
            socket.readyRead.connect(lambda s=socket: self._on_ready_read(s))
            socket.disconnected.connect(socket.deleteLater)

    def _on_ready_read(self, socket: QLocalSocket) -> None:
        if not socket.canReadLine():
            return
        line = socket.readLine().data().decode("utf-8", errors="replace").strip()
        if not line:
            return  # a probe from listen()
        try:
            request = OpenRequest.from_json(line)
        except OpenRequestError as exc:
            logger.warning("Refused a request from another process: %s", exc)
            socket.disconnectFromServer()
            return
        socket.write(_ACK)
        socket.flush()
        self.request_received.emit(request)
