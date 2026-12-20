"""Opening a session from a link: the request grammar, the session file, and the running window."""

import json
from urllib.parse import quote

import pytest

from ethograph.io.session_file import SessionFileError, load_session_file
from ethograph.open_request import OpenRequest, OpenRequestError, parse_open_args, parse_url


@pytest.fixture
def session_json(tmp_path):
    (tmp_path / "pynapple").mkdir()
    path = tmp_path / "session.json"
    path.write_text(json.dumps({"version": 1, "pynapple": "pynapple"}), encoding="utf-8")
    return path


def _write(path, **content):
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


# --- The request ------------------------------------------------------------


def test_cli_arguments_and_the_link_make_the_same_request(session_json):
    from_args = parse_open_args([str(session_json), "--unit", "82", "--trial", "3", "--time", "1.5"])
    url = f"ethograph://open?session={quote(str(session_json), safe='')}&unit=82&trial=3&time=1.5"

    assert from_args == parse_open_args([url]) == parse_url(url)
    assert from_args == OpenRequest(str(session_json.resolve()), unit="82", trial="3", time=1.5)
    assert OpenRequest.from_json(from_args.to_json()) == from_args


@pytest.mark.parametrize(
    "url",
    [
        "ethograph://run?session={s}",
        "ethograph://open/extra?session={s}",
        "ethograph://open?session={s}&cmd=calc",
        "ethograph://open?session={s}&unit=1&unit=2",
        "ethograph://open?unit=1",
        "ethograph://open?session={s}&time=soon",
        "ethograph://open?session={s}&time=-1",
        "https://open?session={s}",
    ],
)
def test_a_link_outside_the_grammar_is_refused(session_json, url):
    with pytest.raises(OpenRequestError):
        parse_url(url.format(s=quote(str(session_json), safe="")))


def test_the_session_must_be_an_existing_session_file(tmp_path, session_json):
    other = tmp_path / "script.py"
    other.write_text("", encoding="utf-8")

    for target in (str(other), str(tmp_path / "missing.json")):
        with pytest.raises(OpenRequestError):
            parse_open_args([target])
    with pytest.raises(OpenRequestError):
        parse_open_args([str(session_json), "--shell", "x"])
    with pytest.raises(OpenRequestError):
        OpenRequest.from_json(json.dumps({"session": str(session_json), "run": "x"}))


# --- The session file -------------------------------------------------------


def test_paths_resolve_against_the_file_and_a_missing_optional_file_is_a_problem(tmp_path, session_json):
    (tmp_path / "cam-1.mp4").write_bytes(b"")
    _write(session_json, version=1, name="s1", pynapple="pynapple", video=["cam-1.mp4"], units="pynapple/units.npz")

    session = load_session_file(session_json)

    assert session.source == (tmp_path / "pynapple").resolve()
    with pytest.raises(SessionFileError):
        _write(session_json, version=1, pynapple="pynapple", dataset="data.nc")
        load_session_file(session_json)
    assert session.video_folder == tmp_path.resolve()
    assert session.units is None
    assert len(session.problems) == 1
    assert "'units'" in session.problems[0] and "units.npz" in session.problems[0]


def test_import_labels_names_the_labels_beside_the_session_file(tmp_path, session_json):
    _write(session_json, version=1, pynapple="pynapple", import_labels=True)
    assert load_session_file(session_json).labels is None

    (tmp_path / "labels.tsv").write_text("", encoding="utf-8")
    session = load_session_file(session_json)
    assert session.import_labels is True and session.labels == (tmp_path / "labels.tsv").resolve()
    _write(session_json, version=1, pynapple="pynapple")
    assert load_session_file(session_json).import_labels is None


def test_video_is_a_folder_or_files_sharing_one(tmp_path, session_json):
    (tmp_path / "cam-1.mp4").write_bytes(b"")
    _write(session_json, version=1, pynapple="pynapple", video=".")
    assert load_session_file(session_json).video_folder == tmp_path.resolve()

    _write(session_json, version=1, pynapple="pynapple", video="cam-1.mp4")
    session = load_session_file(session_json)
    assert session.video_folder is None and "not a folder" in session.problems[0]


@pytest.mark.parametrize(
    "content",
    [
        {"version": 1, "pynapple": "pynapple", "command": "x"},
        {"version": 1, "pynapple": 3},
        {"version": 1, "pynapple": "pynapple", "video": 3},
        {"version": 1, "pynapple": "pynapple", "import_labels": "yes"},
        {"version": 1, "pynapple": "pynapple", "video": [1]},
        {"version": True, "pynapple": "pynapple"},
        {"version": 2, "pynapple": "pynapple"},
        {"pynapple": "pynapple"},
        {"version": 1, "name": "no data source"},
    ],
)
def test_an_unknown_key_or_a_wrong_type_is_an_error(session_json, content):
    _write(session_json, **content)

    with pytest.raises(SessionFileError):
        load_session_file(session_json)


def test_one_code_names_a_registered_session_and_a_unit(tmp_path, session_json, monkeypatch):
    from ethograph import session_registry
    from ethograph.utils import paths

    monkeypatch.setenv(paths.ETHOGRAPH_HOME_ENV, str(tmp_path / "home"))
    with pytest.raises(SessionFileError):
        session_registry.register_sessions([session_json])  # no id yet
    _write(session_json, version=1, id="2025052701", pynapple="pynapple")
    session_registry.register_sessions([session_json])

    assert session_registry.resolve_unit_code("20250527010148") == (str(session_json.resolve()), "148")
    for code in ("20260101010148", "2025052701", "2025052701x1"):
        with pytest.raises(OpenRequestError):
            session_registry.resolve_unit_code(code)
    longer = {"20250527": "a.json", "2025052701": "b.json"}
    assert session_registry.resolve_unit_code("20250527010148", longer) == ("b.json", "148")


# --- The running window -----------------------------------------------------


def test_a_request_reaches_the_listening_window_and_nobody_else(qtbot, session_json):
    pytest.importorskip("qtpy")
    from ethograph.gui.single_instance import InstanceServer, send_to_running

    request = OpenRequest(str(session_json.resolve()), unit="7")
    name = f"ethograph-test-{session_json.parent.name}"
    assert not send_to_running(request, name)

    server = InstanceServer(name)
    assert server.listen()
    assert not InstanceServer(name).listen()
    received: list[OpenRequest] = []
    server.request_received.connect(received.append)

    # The sender blocks on the acknowledgement, so it runs beside the event loop.
    import threading

    outcome: list[bool] = []
    thread = threading.Thread(target=lambda: outcome.append(send_to_running(request, name)))
    thread.start()
    qtbot.waitUntil(lambda: bool(received), timeout=5000)
    thread.join(5)
    server.close()

    assert outcome == [True] and received == [request]


def test_a_request_for_the_open_session_only_selects_and_navigates(moll2025_gui, session_json, monkeypatch):
    from ethograph.gui.session_open import SessionOpener

    shell, meta = moll2025_gui
    state = meta.app_state
    opener = SessionOpener(meta, shell)
    opener.loaded = session_json.resolve()
    monkeypatch.setattr(meta.io_widget, "_on_load_clicked", lambda: pytest.fail("the open session was reloaded"))
    monkeypatch.setattr(opener, "_hand_over", lambda request: pytest.fail("the open session was replaced"))
    selected: list[str] = []
    monkeypatch.setattr(meta.ephys_widget, "show_only_unit", lambda unit: selected.append(unit) or True)
    rasters: list = []
    monkeypatch.setattr(meta, "_add_raster_panel", rasters.append)
    target = next(t for t in state.trials if str(t) != str(state.trials_sel))

    opener.handle(OpenRequest(str(session_json.resolve()), unit="82", trial=str(target), time=0.5))

    assert selected == ["82"]
    assert rasters == [None]  # the raster was not open, so the unit's selection opens it
    assert str(state.trials_sel) == str(target)


def test_a_session_file_loads_through_the_ordinary_load(gui, tmp_path):
    from ethograph.gui.session_open import SessionOpener
    from tests.conftest import MOLL_PYNAPPLE_DIR

    source = MOLL_PYNAPPLE_DIR / "beakTip_speed.npz"
    if not source.exists() or not (MOLL_PYNAPPLE_DIR / ".ethograph" / "alignment.nwb").exists():
        pytest.skip("Moll2025_pynapple not set up")
    path = _write(tmp_path / "session.json", version=1, name="moll", pynapple=str(source))
    shell, meta = gui
    opener = SessionOpener(meta, shell)

    opener.handle(OpenRequest(str(path.resolve())))

    assert meta.app_state.ready
    assert opener.loaded == path.resolve()
    assert meta.app_state.nc_file_path == str(source.resolve())
