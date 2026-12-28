"""A mapping may hold any number of branches; at most three are drawn at once."""

import pytest

pytest.importorskip("qtpy")


@pytest.fixture
def labels(gui, tmp_path):
    _viewer, meta = gui
    mapping = tmp_path / "mapping.txt"
    mapping.write_text("0 background\n" + "".join(f"{b + 1} class{b} {b}\n" for b in range(6)))
    meta.labels_widget._reload_mapping(str(mapping))
    return meta.labels_widget


def test_every_branch_survives_loading_and_the_first_three_are_shown(labels):
    assert [labels._mappings[b + 1]["branch"] for b in range(6)] == list(range(6))
    assert labels.app_state.branch_positions == {0: "main", 1: "top1", 2: "top2"}


def test_a_fourth_branch_can_only_be_shown_once_one_is_hidden(labels):
    boxes = {b: section["checkbox"] for b, section in labels._branch_sections.items()}

    def tickable(branch: int) -> bool:
        # Relative to its section: with no dataset the whole Labels body is disabled.
        return boxes[branch].isEnabledTo(labels._branch_sections[branch]["widget"])

    assert not tickable(5)

    boxes[1].setChecked(False)
    assert tickable(5)
    boxes[5].setChecked(True)

    assert labels.app_state.branch_positions == {0: "main", 2: "top1", 5: "top2"}
    assert not tickable(1)


def test_hiding_a_branch_disarms_the_class_being_placed(labels):
    labels.selected_labels = 2
    labels.ready_for_label_click = True
    labels.first_click = 0.5

    labels._branch_sections[0]["checkbox"].setChecked(False)
    assert labels.ready_for_label_click, "hiding another branch cancelled the placement"

    labels._branch_sections[1]["checkbox"].setChecked(False)
    assert not labels.ready_for_label_click
    assert labels.first_click is None


def test_showing_a_branch_stops_at_the_last_free_place(labels):
    assert labels.show_branch(0)
    assert not labels.show_branch(5)
    labels._branch_sections[1]["checkbox"].setChecked(False)
    assert labels.show_branch(5)
    assert labels.app_state.branch_positions == {0: "main", 2: "top1", 5: "top2"}
