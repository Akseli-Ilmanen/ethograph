"""Rigid body parts drawn on a pose — e.g. a skull or a stick instead of the bones between their keypoints.

A mesh lives in ``{project}/meshes/`` as a binary PLY beside a
``{stem}.landmarks.yaml`` that names where keypoints sit in the mesh's own
coordinates::

    landmarks:
      beakTip: [32.0, 0.4, -9.2]
      headPost: [-38.0, 0.0, 6.5]
    weights: {leye: 0.2, reye: 0.2}   # optional; 1 for a landmark not listed
    outlier: 10.0                     # optional, in the mesh's units; omitted = none rejected

A mesh is rigid: each frame it is moved by the rotation and shift that best
map its visible landmarks onto the keypoints in the weighted least-squares
sense (Umeyama 1991). ``weights`` says how hard each landmark pulls — a keypoint
that is often occluded and guessed gets a small one. With ``outlier`` set, the
landmark that lands furthest from its keypoint is dropped and the mesh refitted,
one at a time, while that distance exceeds it: one confidently wrong keypoint
then no longer rolls the mesh onto its side. (All above the threshold at once
would not do: a bad point inflates every residual.) Its scale is one number per
animal, the median of the per-frame best scales (:func:`fit_scale`), so the
mesh's units need not match the data's and labelling noise does not make it
breathe. A mesh with only two landmarks is taken as symmetric about the line
through them (a stick), so its roll is not needed; with three or more, a frame
whose remaining landmarks lie on one line is not placed, because the roll about
that line would be arbitrary.
Only a mesh with a landmarks file is offered: without one it cannot be placed.

A dataset that already knows where its parts are says so in two variables, and
the mesh is then drawn there instead of being fitted (:func:`read_frame`,
:func:`place_mesh_in_frame`)::

    frame_rotation  (time, frame, quat)   frame -> world, unit quaternion x, y, z, w (scipy's order)
    frame_origin    (time, frame, space)  the frame's origin in the world

``frame`` names the parts (``head``, ``body``); both variables may also have an
individuals dim. The mesh must be in the frame's own coordinates. Its size is
``scale`` of the landmarks file (mesh units -> data units) when given, else the
scale fitted from the landmarks as above. A sample whose rotation or origin is
not finite is not drawn.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

MESH_DIR = "meshes"
LANDMARKS_SUFFIX = ".landmarks.yaml"
#: Fewer matched landmarks than this leave the rotation undetermined
#: (two suffice for a mesh symmetric about its landmark line).
MIN_LANDMARKS = 3
#: Landmarks whose 2nd singular value is below this fraction of their 1st lie on
#: a line: the roll about it is undetermined.
COLLINEAR_RATIO = 0.05

#: The variables of a dataset that carries its parts' poses, and their dims.
FRAME_ROTATION = "frame_rotation"
FRAME_ORIGIN = "frame_origin"
FRAME_DIM = "frame"
QUAT_ORDER = ("x", "y", "z", "w")
ORIGIN_ORDER = ("x", "y", "z")

_PLY_TYPES = {
    "char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
    "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
    "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8",
}  # fmt: skip


@dataclass(frozen=True)
class MeshModel:
    name: str
    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) int32
    landmarks: dict[str, np.ndarray]
    #: ``(F, 4)`` RGBA in 0..1 from the file's per-face colours; ``None`` draws the default colour.
    face_colors: np.ndarray | None = None
    #: How hard a landmark pulls on the fit; 1 for one not named.
    weights: dict[str, float] = field(default_factory=dict)
    #: A landmark further than this from its keypoint (mesh units) is dropped; ``None`` drops none.
    outlier: float | None = None
    #: Mesh units -> data units; ``None`` fits it from the landmarks.
    scale: float | None = None

    @property
    def vertex_colors(self) -> np.ndarray | None:
        """``(V, 4)`` RGBA: each vertex takes the colour of a face it belongs to.

        Exact when no vertex is shared by faces of different colours — a coloured
        mesh keeps its colour bands on vertices of their own, so the edges stay sharp.
        """
        if self.face_colors is None:
            return None
        colors = np.ones((len(self.vertices), 4), dtype=np.float32)
        colors[self.faces.ravel()] = np.repeat(self.face_colors, 3, axis=0)
        return colors

    @property
    def min_landmarks(self) -> int:
        return min(MIN_LANDMARKS, len(self.landmarks))


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Vertices ``(V, 3)``, triangles ``(F, 3)`` and per-face RGBA ``(F, 4)`` (``None``
    when the faces carry no ``red``/``green``/``blue``) of a binary little-endian PLY."""
    with open(path, "rb") as fh:
        if fh.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        elements: list[tuple[str, int, list[tuple[str, ...]]]] = []
        while (line := fh.readline().decode("ascii").strip()) != "end_header":
            words = line.split()
            if words[0] == "format" and words[1] != "binary_little_endian":
                raise ValueError(f"{path}: only binary_little_endian PLY is supported, not {words[1]}")
            if words[0] == "element":
                elements.append((words[1], int(words[2]), []))
            elif words[0] == "property":
                elements[-1][2].append(tuple(words[1:]))
        body = fh.read()

    vertices = faces = colors = None
    offset = 0
    for name, count, props in elements:
        if props and props[0][0] == "list":
            _, count_type, index_type, _ = props[0]
            n_type, i_type = np.dtype("<" + _PLY_TYPES[count_type]), np.dtype("<" + _PLY_TYPES[index_type])
            extra = [(q[1], "<" + _PLY_TYPES[q[0]]) for q in props[1:]]
            row = np.dtype([("n", n_type), ("i", i_type, 3), *extra])
            data = np.frombuffer(body, dtype=row, count=count, offset=offset)
            if (data["n"] != 3).any():
                raise ValueError(f"{path}: only triangle meshes are supported")
            faces = data["i"].astype(np.int32)
            if {"red", "green", "blue"} <= set(data.dtype.names or ()):
                rgb = np.stack([data["red"], data["green"], data["blue"]], axis=1) / 255.0
                colors = np.hstack([rgb, np.ones((count, 1))]).astype(np.float32)
        else:
            row = np.dtype([(p[1], "<" + _PLY_TYPES[p[0]]) for p in props])
            data = np.frombuffer(body, dtype=row, count=count, offset=offset)
            if name == "vertex":
                vertices = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)
        offset += row.itemsize * count
    if vertices is None or faces is None:
        raise ValueError(f"{path} has no vertex or face element")
    return vertices, faces, colors


def available_meshes(project: Path | None) -> list[Path]:
    """The project's placeable meshes: PLY files with a landmarks file beside them."""
    if project is None or not (project / MESH_DIR).is_dir():
        return []
    return sorted(p for p in (project / MESH_DIR).glob("*.ply") if landmarks_path(p).is_file())


def landmarks_path(ply: Path) -> Path:
    return ply.with_name(ply.stem + LANDMARKS_SUFFIX)


def load_mesh(ply: Path) -> MeshModel:
    vertices, faces, colors = read_ply(ply)
    path = landmarks_path(ply)
    with open(path) as fh:
        config = yaml.safe_load(fh)
    landmarks = {str(k): np.asarray(v, dtype=np.float64) for k, v in config["landmarks"].items()}
    weights = {str(k): float(v) for k, v in (config.get("weights") or {}).items()}
    unknown = sorted(set(weights) - set(landmarks))
    if unknown:
        raise ValueError(f"{path}: weights name {unknown}, which are not landmarks")
    negative = sorted(k for k, v in weights.items() if v < 0)
    if negative:
        raise ValueError(f"{path}: weights of {negative} are negative")
    outlier, scale = config.get("outlier"), config.get("scale")
    if scale is not None and float(scale) <= 0:
        raise ValueError(f"{path}: scale must be positive, not {scale}")
    return MeshModel(
        ply.stem,
        vertices,
        faces,
        landmarks,
        colors,
        weights,
        None if outlier is None else float(outlier),
        None if scale is None else float(scale),
    )


def similarity_fit(
    src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None
) -> tuple[float, np.ndarray, np.ndarray]:
    """``(s, R, t)`` minimising ``sum_i w_i || s R src_i + t - dst_i ||^2`` over ``(N, 3)`` point pairs.

    *weights* ``(N,)`` are non-negative; ``None`` weighs every pair alike.
    """
    w = np.ones(len(src)) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    mu_s, mu_d = w @ src, w @ dst
    a, b = src - mu_s, dst - mu_d
    u, sigma, vt = np.linalg.svd((b * w[:, None]).T @ a)
    d = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1.0
    rotation = u @ np.diag(d) @ vt
    var_s = float(w @ (a**2).sum(axis=1))
    scale = float((sigma * d).sum() / var_s) if var_s > 0 else 1.0
    return scale, rotation, mu_d - scale * rotation @ mu_s


def _pairs(
    model: MeshModel, keypoints: list[str] | tuple[str, ...], xyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """``(src, dst, weights)`` of the landmarks that have a keypoint and pull on the fit."""
    pairs = [
        (model.landmarks[k], xyz[i], model.weights.get(k, 1.0))
        for i, k in enumerate(keypoints)
        if k in model.landmarks and model.weights.get(k, 1.0) > 0 and np.isfinite(xyz[i]).all()
    ]
    if len(pairs) < model.min_landmarks:
        return None
    src, dst, weights = zip(*pairs)
    return np.array(src), np.array(dst), np.array(weights, dtype=float)


def _collinear(points: np.ndarray) -> bool:
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    return bool(singular[1] < COLLINEAR_RATIO * singular[0])


def _determined(model: MeshModel, src: np.ndarray) -> bool:
    """Whether *src* fixes the mesh: enough landmarks, and off one line unless the mesh is a stick."""
    if len(src) < model.min_landmarks:
        return False
    return model.min_landmarks < MIN_LANDMARKS or not _collinear(src)


def fit_scale(model: MeshModel, keypoints: list[str] | tuple[str, ...], coords: np.ndarray) -> float | None:
    """The animal's mesh scale: the median best scale over frames ``coords`` ``(T, K, 3)``."""
    scales = []
    for xyz in coords:
        pairs = _pairs(model, keypoints, xyz)
        if pairs is not None:
            scales.append(similarity_fit(*pairs)[0])
    return float(np.median(scales)) if scales else None


def fit_pose(
    model: MeshModel, keypoints: list[str] | tuple[str, ...], xyz: np.ndarray, scale: float | None = None
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """``(s, R, t)`` placing the mesh on one animal's pose ``xyz`` ``(K, 3)``, or ``None`` when it is undetermined.

    *scale* fixes ``s`` (this frame's best when ``None``). With ``model.outlier``
    set, the landmark furthest from its keypoint is dropped and the fit redone
    while that distance exceeds it and what remains still fixes the mesh.
    """
    pairs = _pairs(model, keypoints, xyz)
    if pairs is None:
        return None
    src, dst, weights = pairs
    while True:
        best, rotation, _ = similarity_fit(src, dst, weights)
        s = best if scale is None else scale
        w = weights / weights.sum()
        shift = w @ dst - s * rotation @ (w @ src)
        if model.outlier is None:
            break
        residual = np.linalg.norm(s * src @ rotation.T + shift - dst, axis=1)
        worst = int(residual.argmax())
        kept = np.arange(len(src)) != worst
        # The threshold is in mesh units, the residual in the data's.
        if residual[worst] <= model.outlier * s or not _determined(model, src[kept]):
            break
        src, dst, weights = src[kept], dst[kept], weights[kept]
    if not _determined(model, src):
        return None
    return s, rotation, shift


def place_mesh(
    model: MeshModel, keypoints: list[str] | tuple[str, ...], xyz: np.ndarray, scale: float | None = None
) -> np.ndarray | None:
    """The mesh's vertices on one animal's pose ``xyz`` ``(K, 3)`` at *scale*
    (this frame's best when ``None``), or ``None`` when its landmarks do not fix it (:func:`fit_pose`)."""
    fit = fit_pose(model, keypoints, xyz, scale)
    if fit is None:
        return None
    s, rotation, shift = fit
    return (s * model.vertices @ rotation.T + shift).astype(np.float32)


@dataclass(frozen=True)
class FrameTrack:
    """One part's pose over time, as the dataset stores it."""

    time: np.ndarray  # (T,)
    rotation: np.ndarray  # (T, 4) quaternions x, y, z, w
    origin: np.ndarray  # (T, 3)


def frame_names(store) -> list[str]:
    """The parts whose pose *store* carries: the ``frame`` values both variables have."""
    if store is None or not hasattr(store, "feature_dims"):
        return []
    rotation = (store.feature_dims(FRAME_ROTATION) or {}).get(FRAME_DIM, ())
    origin = (store.feature_dims(FRAME_ORIGIN) or {}).get(FRAME_DIM, ())
    return [str(name) for name in rotation if name in origin]


def _ordered(plot_data, order: tuple[str, ...], what: str) -> np.ndarray:
    """``(T, len(order))`` with the columns in *order*, by their labels when they are named."""
    data = np.asarray(plot_data.data, dtype=float)
    if data.ndim != 2 or data.shape[1] != len(order):
        raise ValueError(f"{what} selected as {data.shape}, expected {len(order)} columns ({', '.join(order)})")
    labels = [str(label).lower() for label in getattr(plot_data, "dim_labels", None) or []]
    if set(labels) == set(order):
        data = data[:, [labels.index(k) for k in order]]
    return data


def read_frame(
    store, frame: str, selection: dict[str, str] | None = None, t0: float | None = None, t1: float | None = None
) -> FrameTrack | None:
    """The pose of *frame* over ``[t0, t1]``, or ``None`` when *store* does not have it.

    *selection* pins every other dim the two variables have (an individual).
    """
    pins = {**(selection or {}), FRAME_DIM: frame}
    rotation = store.select(FRAME_ROTATION, pins, t0=t0, t1=t1)
    origin = store.select(FRAME_ORIGIN, pins, t0=t0, t1=t1)
    if rotation is None or origin is None or rotation.data is None or origin.data is None:
        return None
    n = min(len(rotation.time), len(origin.time))
    return FrameTrack(
        np.asarray(rotation.time, dtype=float)[:n],
        _ordered(rotation, QUAT_ORDER, FRAME_ROTATION)[:n],
        _ordered(origin, ORIGIN_ORDER, FRAME_ORIGIN)[:n],
    )


def quaternion_matrix(quat: np.ndarray) -> np.ndarray | None:
    """The rotation matrix of quaternion ``(x, y, z, w)``; ``None`` when it is not finite or is zero."""
    quat = np.asarray(quat, dtype=float)
    norm = np.linalg.norm(quat)
    if not np.isfinite(norm) or norm == 0:
        return None
    x, y, z, w = quat / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def place_mesh_in_frame(model: MeshModel, quat: np.ndarray, origin: np.ndarray, scale: float) -> np.ndarray | None:
    """The mesh's vertices where the data says its frame is: rotation *quat* ``(x, y, z, w)``
    frame -> world and *origin*, at *scale*. ``None`` when either is not finite."""
    rotation = quaternion_matrix(quat)
    origin = np.asarray(origin, dtype=float)
    if rotation is None or not np.isfinite(origin).all():
        return None
    return (scale * model.vertices @ rotation.T + origin).astype(np.float32)
