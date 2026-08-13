"""Minimal, convention-explicit URDF forward kinematics.

yourdfpy's own ``get_transform`` has an easy-to-misread frame_to/frame_from
convention; the RB5 work needs unambiguous transforms to compare two URDFs
against each other and against cuRobo, so FK is done here directly from the joint
origins and axes.

All transforms returned are 4x4 homogeneous matrices that map a point expressed in
the child frame into the parent/reference frame.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import yourdfpy


def load(path: str) -> yourdfpy.URDF:
    """Load a URDF for kinematics only -- no mesh resolution, no scene graph."""
    return yourdfpy.URDF.load(path, load_meshes=False, build_scene_graph=False,
                              load_collision_meshes=False,
                              filename_handler=yourdfpy.filename_handler_null)


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    R = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
    T = np.eye(4)
    T[:3, :3] = R
    return T


def _joint_motion(joint: yourdfpy.Joint, q: float) -> np.ndarray:
    if joint.type in ("revolute", "continuous"):
        return _axis_rotation(joint.axis, q)
    if joint.type == "prismatic":
        T = np.eye(4)
        a = np.asarray(joint.axis, dtype=float)
        T[:3, 3] = q * a / np.linalg.norm(a)
        return T
    return np.eye(4)


def parent_map(urdf: yourdfpy.URDF) -> Dict[str, yourdfpy.Joint]:
    """child link name -> the joint that attaches it to its parent."""
    return {j.child: j for j in urdf.joint_map.values()}


def chain(urdf: yourdfpy.URDF, link: str) -> List[yourdfpy.Joint]:
    """Joints from the URDF root down to `link`, root-first."""
    pmap = parent_map(urdf)
    out = []
    cur = link
    while cur in pmap:
        j = pmap[cur]
        out.append(j)
        cur = j.parent
    return out[::-1]


def link_transform(urdf: yourdfpy.URDF, link: str, cfg: Dict[str, float]) -> np.ndarray:
    """T_root_link: pose of `link` in the URDF root frame at joint configuration `cfg`."""
    T = np.eye(4)
    for j in chain(urdf, link):
        origin = j.origin if j.origin is not None else np.eye(4)
        T = T @ origin @ _joint_motion(j, float(cfg.get(j.name, 0.0)))
    return T


def relative_transform(urdf: yourdfpy.URDF, frame: str, link: str,
                       cfg: Dict[str, float]) -> np.ndarray:
    """T_frame_link: pose of `link` expressed in `frame`."""
    return np.linalg.inv(link_transform(urdf, frame, cfg)) @ link_transform(urdf, link, cfg)


def rotation_error(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Geodesic angle between two rotation matrices, in radians."""
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def matrix_to_quat_wxyz(T: np.ndarray) -> np.ndarray:
    """Rotation part of a 4x4 (or a 3x3) as a wxyz quaternion, w >= 0."""
    R = T[:3, :3]
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s,
                      (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s,
                      (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s,
                      0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
                      (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
