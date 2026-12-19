"""Small geometry helpers shared by the viser scene, viewers and overlays.

Quaternions are wxyz throughout, as viser takes them.
"""

from __future__ import annotations

import numpy as np
import trimesh
import trimesh.visual

_UNIT_SHAFT: trimesh.Trimesh | None = None
_UNIT_HEAD: trimesh.Trimesh | None = None


def yaw_from_wxyz(quat: np.ndarray) -> float:
    """Heading (rotation about world +Z) of a wxyz quaternion."""
    w, x, y, z = quat
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.arctan2(siny_cosp, cosy_cosp))


def quat_shortest_arc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """wxyz quaternion that rotates vector ``a`` onto vector ``b``."""
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    d = float(np.dot(a, b))
    if d > 1.0 - 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if d < -1.0 + 1e-8:  # opposite — any perpendicular axis
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if float(np.linalg.norm(axis)) < 1e-6:
            axis = np.cross(a, np.array([0.0, 1.0, 0.0]))
        axis /= np.linalg.norm(axis)
        return np.array([0.0, *axis])
    c = np.cross(a, b)
    q = np.array([1.0 + d, c[0], c[1], c[2]])
    return q / np.linalg.norm(q)


def quats_from_z(dirs: np.ndarray) -> np.ndarray:
    """Batched wxyz quaternions rotating +Z onto each row of ``dirs`` (unit)."""
    z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    dots = dirs @ z
    crosses = np.cross(np.broadcast_to(z, dirs.shape), dirs)
    quats = np.concatenate([(1.0 + dots)[:, None], crosses], axis=1)
    # Antiparallel rows have w ~ 0 and a zero cross product; any 180-deg
    # flip about a horizontal axis works.
    flipped = quats[:, 0] < 1e-8
    quats[flipped] = np.array([0.0, 1.0, 0.0, 0.0])
    return quats / np.linalg.norm(quats, axis=1, keepdims=True)


def unit_arrow_meshes() -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Arrow parts along +Z, built once and shared (copy before recolouring).

    Shaft: cylinder of radius 1 and height 1 with its base at z=0. Head:
    cone of radius 2 and height 1 with its base at z=0. Scale x/y by the
    radius and z by the length.
    """
    global _UNIT_SHAFT, _UNIT_HEAD
    if _UNIT_SHAFT is None:
        _UNIT_SHAFT = trimesh.creation.cylinder(radius=1.0, height=1.0)
        _UNIT_SHAFT.apply_translation(np.array([0.0, 0.0, 0.5]))
        _UNIT_HEAD = trimesh.creation.cone(radius=2.0, height=1.0)
    return _UNIT_SHAFT, _UNIT_HEAD


def colored(mesh: trimesh.Trimesh, color: tuple[int, int, int]) -> trimesh.Trimesh:
    """A copy of ``mesh`` with every face set to the opaque RGB ``color``."""
    out = mesh.copy()
    r, g, b = color
    out.visual = trimesh.visual.ColorVisuals(mesh=out, face_colors=np.tile([r, g, b, 255], (len(out.faces), 1)))
    return out
