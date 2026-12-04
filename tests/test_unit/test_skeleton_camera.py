"""A camera set relative to the animal: where it looks and which way the animal faces."""

import numpy as np
import pytest

from ethograph.skeleton.camera import ALL_KEYPOINTS, anchor_track, camera_track, heading_track, smooth_track

KEYPOINTS = ("tail", "back", "beak")


def _walk(headings_deg: np.ndarray) -> np.ndarray:
    """(T, 3, 3) an animal at (t, 0, 1) whose tail -> back -> beak line points along each heading."""
    radians = np.radians(headings_deg)
    forward = np.column_stack([np.cos(radians), np.sin(radians), np.zeros(len(radians))])
    centre = np.column_stack([np.arange(len(radians), dtype=float), np.zeros(len(radians)), np.ones(len(radians))])
    return np.stack([centre - forward, centre, centre + 2 * forward], axis=1)


def test_the_anchor_is_one_keypoint_or_the_mean_of_those_tracked():
    coords = _walk(np.zeros(3))
    np.testing.assert_allclose(anchor_track(coords, KEYPOINTS, "back"), coords[:, 1])
    coords[1, 2] = np.nan
    mean = anchor_track(coords, KEYPOINTS, ALL_KEYPOINTS)
    np.testing.assert_allclose(mean[1], coords[1, :2].mean(axis=0))
    np.testing.assert_allclose(mean[0], coords[0].mean(axis=0))


def test_the_heading_is_the_floor_direction_from_rear_to_front():
    headings = np.array([0.0, 90.0, -135.0])
    np.testing.assert_allclose(heading_track(_walk(headings), KEYPOINTS, "tail", "beak"), headings, atol=1e-9)


def test_smoothing_fills_gaps_and_averages_over_the_window():
    time = np.arange(5) * 0.1
    values = np.array([[0.0], [np.nan], [2.0], [3.0], [10.0]])
    np.testing.assert_allclose(smooth_track(values, time, 0.0)[:, 0], [0, 1, 2, 3, 10])
    np.testing.assert_allclose(smooth_track(values, time, 0.2)[:, 0], [1 / 3, 1, 2, 5, 23 / 3])
    assert np.isnan(smooth_track(np.full((3, 1), np.nan), time[:3], 0.2)).all()


def test_a_heading_that_wraps_is_averaged_as_a_direction():
    time = np.arange(4) * 0.1
    track = camera_track(
        _walk(np.array([170.0, 178.0, -178.0, -170.0])), time, KEYPOINTS, "back", ("tail", "beak"), 0.4
    )
    assert np.all(np.abs(np.abs(track.heading) - 180.0) < 10.0)


def test_without_a_facing_pair_the_camera_does_not_turn():
    time = np.arange(3) * 0.1
    coords = _walk(np.array([0.0, 45.0, 90.0]))
    for facing in (None, ("tail", "tail"), ("tail", "nose")):
        np.testing.assert_array_equal(camera_track(coords, time, KEYPOINTS, "back", facing, 0.0).heading, 0.0)
    turned = camera_track(coords, time, KEYPOINTS, "back", ("tail", "beak"), 0.0)
    np.testing.assert_allclose(turned.heading, [0.0, 45.0, 90.0], atol=1e-9)
    np.testing.assert_allclose(turned.anchor, coords[:, 1])


@pytest.mark.parametrize("seconds", [0.0, 0.3])
def test_a_gap_in_the_anchor_is_bridged(seconds):
    coords = _walk(np.zeros(5))
    coords[2] = np.nan
    track = camera_track(coords, np.arange(5) * 0.1, KEYPOINTS, "back", None, seconds)
    assert np.isfinite(track.anchor).all()
