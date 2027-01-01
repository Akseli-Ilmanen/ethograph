"""A saved panel arrangement must never put the panels where nobody can see them."""

import base64

import pytest


def _name(dock_name: str) -> bytes:
    raw = dock_name.encode("utf-16-be")
    return len(raw).to_bytes(4, "big") + raw


def _saved(container) -> bytes:
    return base64.b64decode(container.layout_state()["dock_state_b64"])


@pytest.fixture
def container(moll2025_gui, qtbot):
    shell, meta = moll2025_gui
    shell.resize(1600, 980)
    shell.show()
    qtbot.waitExposed(shell)
    return meta.plot_container


def test_a_closed_panel_leaves_no_name_behind_for_the_next_one(container, qtbot):
    for _ in range(3):
        container.add_panel("lineplot", feature="speed")
    for plot in container.panels_of_type("lineplot")[:2]:
        container.remove_panel(plot)
    container.add_panel("lineplot", feature="speed")
    qtbot.wait(20)

    saved = _saved(container)

    assert [saved.count(_name(f"panel_lineplot_{i}")) for i in range(4)] == [1, 1, 1, 0]


def test_an_arrangement_naming_a_panel_twice_still_shows_every_panel(container, qtbot):
    container.add_panel("heatmap", feature="speed")
    container.add_panel("lineplot", feature="speed")
    state = container.layout_state()
    # What closing panels used to save: one panel's name on two slots.
    raw = base64.b64decode(state["dock_state_b64"])
    corrupt = raw.replace(_name("panel_lineplot_1"), _name("panel_lineplot_0"))
    assert corrupt.count(_name("panel_lineplot_0")) == 2

    container.apply_layout_state({**state, "dock_state_b64": base64.b64encode(corrupt).decode("ascii")})
    qtbot.wait(100)

    host = container._dock_host.rect()
    docks = list(container._dyn_docks.values())
    assert len(docks) == len(state["panels"])
    assert all(host.contains(dock.geometry()) for dock in docks)
    assert _saved(container).count(_name("panel_lineplot_0")) == 1
