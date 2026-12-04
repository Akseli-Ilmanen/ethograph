"""A camera that keeps its place relative to the animal, so the same movement looks the same in every clip.

A free camera stands in the room: two clips of one movement differ by where the
animal happened to be and which way it faced. Here the camera is set relative to
the pose instead, as MuJoCo's tracking camera is to its body:

* its centre follows an *anchor* — one keypoint, or the mean of all of them;
* optionally its azimuth follows the animal's *heading* — the direction from
  one keypoint to another, projected on the floor — so the animal is always
  seen from the same side.

Both are smoothed over time (:func:`smooth_track`): a camera that copied every
frame's keypoint noise would shake, and one that turned with every head
movement would hide it. Elevation and distance are never touched, so the scale
is the same in every clip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FREE = "free"
FOLLOW = "follow"
FACING = "facing"
MODES = {FREE: "Free", FOLLOW: "Follow", FACING: "Follow, facing"}
#: The anchor that is no single keypoint.
ALL_KEYPOINTS = "All keypoints"


@dataclass(frozen=True)
class CameraTrack:
    """Where the camera looks, and which way the animal faces, per sample."""

    anchor: np.ndarray  # (T, 3)
    heading: np.ndarray  # (T,) degrees from +x towards +y; zeros when the camera does not turn


def anchor_track(coords: np.ndarray, keypoints: tuple[str, ...], centre: str) -> np.ndarray:
    """``(T, 3)`` the point the camera follows in ``coords`` ``(T, K, 3)``: keypoint *centre*,
    or the mean of the tracked keypoints for :data:`ALL_KEYPOINTS` (or a name the pose lacks)."""
    if centre in keypoints:
        return coords[:, keypoints.index(centre)]
    tracked = np.isfinite(coords).all(axis=-1, keepdims=True)
    count = tracked.sum(axis=1)
    total = np.where(tracked, coords, 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def heading_track(coords: np.ndarray, keypoints: tuple[str, ...], rear: str, front: str) -> np.ndarray:
    """``(T,)`` degrees of the floor direction *rear* -> *front*; NaN where either is missing or they coincide."""
    step = coords[:, keypoints.index(front), :2] - coords[:, keypoints.index(rear), :2]
    heading = np.degrees(np.arctan2(step[:, 1], step[:, 0]))
    return np.where(np.linalg.norm(step, axis=1) > 0, heading, np.nan)


def _fill(values: np.ndarray) -> np.ndarray:
    """``(T, C)`` with NaN samples linearly interpolated per column (edges held); all NaN stays NaN."""
    filled = values.copy()
    index = np.arange(len(values))
    for column in range(values.shape[1]):
        known = np.isfinite(values[:, column])
        if known.any():
            filled[:, column] = np.interp(index, index[known], values[known, column])
    return filled


def smooth_track(values: np.ndarray, time: np.ndarray, seconds: float) -> np.ndarray:
    """``(T, C)`` *values* with gaps interpolated, then averaged over a window of *seconds* (edges held)."""
    filled = _fill(np.asarray(values, dtype=float))
    if len(time) < 2 or seconds <= 0 or not np.isfinite(filled).all():
        return filled
    step = float(np.median(np.diff(time)))
    half = int(round(seconds / step / 2)) if step > 0 else 0
    if half < 1:
        return filled
    padded = np.pad(filled, ((half, half), (0, 0)), mode="edge")
    sums = np.cumsum(np.vstack([np.zeros((1, filled.shape[1])), padded]), axis=0)
    return (sums[2 * half + 1 :] - sums[: -2 * half - 1]) / (2 * half + 1)


def camera_track(
    coords: np.ndarray,
    time: np.ndarray,
    keypoints: tuple[str, ...],
    centre: str,
    facing: tuple[str, str] | None,
    seconds: float,
) -> CameraTrack:
    """The smoothed anchor and heading of one animal's pose ``coords`` ``(T, K, 3)`` on clock *time*.

    *facing* ``(rear, front)`` turns the camera with the animal; ``None`` (or keypoints
    the pose lacks) leaves the heading at zero. The heading is averaged as a direction,
    so it does not jump where the angle wraps.
    """
    anchor = smooth_track(anchor_track(coords, keypoints, centre), time, seconds)
    if facing is None or facing[0] not in keypoints or facing[1] not in keypoints or facing[0] == facing[1]:
        return CameraTrack(anchor, np.zeros(len(coords)))
    radians = np.radians(heading_track(coords, keypoints, *facing))
    direction = smooth_track(np.column_stack([np.cos(radians), np.sin(radians)]), time, seconds)
    return CameraTrack(anchor, np.degrees(np.arctan2(direction[:, 1], direction[:, 0])))
