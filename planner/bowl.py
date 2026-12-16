"""Rim grasp calibrated for the upright, 162 mm YCB bowl and right XHand."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


# BODex hand root relative to the bowl center, wxyz. The outside thumb sits
# below the lip. Four fingertips enter the cavity before the hand closes.
# Derived from a BODex solution by fitting the five distal collision hulls
# to the inner/outer wall profiles with clearance in the open configuration.
_ROOT = (0.096878, -0.003, 0.099858, 0.233919, -0.025993, 0.028562, -0.971489)
_OPEN = (1.490850, .653435, .570039, 0., .945890, .327277, 1.109408, .335503,
         .998687, .641772, 1.059119, .183616)
_CONTACT = (1.476228, .751883, .587549, 0., 1.019140, .396468, 1.165298, .397429,
            1.056443, .700669, 1.124592, .233671)
SQUEEZE_SCALE = .55
# World azimuths validated in the right-arm workspace. Wrapping around the far
# side of the bowl can pass IK but leave the base or elbow >20 degrees off
# target at grasp or placement. Try different directions before refining.
_YAWS = (140, 170, 110, 200, 155, 125, 185, 95, 148, 162, 132, 178, 118, 192, 102)


def use_bowl_profile(pcfg, scene):
    mode = pcfg.get('bowl_grasp', 'bodex')
    if mode not in ('deep', 'bodex'):
        raise ValueError('planner.bowl_grasp must be deep or bodex')
    if mode != 'deep' or Path(scene.get('object_dir', '')).name != 'ycb_bowl':
        return False
    # Do not reuse a fixed hand opening for a scaled or tilted object.
    up = Rotation.from_quat(scene['object_pose_world'][3:], scalar_first=True).as_matrix()[2, 2]
    return bool(abs(scene['object_scale'] - .1183) < 1e-6 and up >= np.cos(np.deg2rad(1.)))


def bowl_candidates(center, limit):
    """Return world-frame [open, contact, squeeze] poses in the planner layout."""
    angles = np.array(_YAWS[:limit])
    # One axis per rotation. Keep the batch dimension even for a single yaw.
    rotation = Rotation.from_euler('z', angles[:, None], degrees=True)
    root = Rotation.from_quat(_ROOT[3:], scalar_first=True)
    poses = np.empty((len(angles), 1, 3, 19), dtype=np.float32)
    poses[:, 0, :, :3] = (rotation.apply(_ROOT[:3]) + center)[:, None]
    poses[:, 0, :, 3:7] = (rotation * root).as_quat(scalar_first=True)[:, None]
    squeeze = np.array(_CONTACT) + SQUEEZE_SCALE * np.subtract(_CONTACT, _OPEN)
    poses[:, 0, :, 7:] = [_OPEN, _CONTACT, squeeze]
    return poses, angles


def wrist_path_ok(quaternions):
    """Bound rotation from stage start, accounting for quaternion double cover."""
    q = np.asarray(quaternions, dtype=float)
    norms = np.linalg.norm(q, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        return False
    unit = q / norms[:, None]
    return bool(np.all(np.abs(unit @ unit[0]) >= np.cos(np.deg2rad(15.) / 2)))


def close_path_ok(positions):
    """Reject paths that swing into the rim on the final 10 cm approach."""
    offset = np.asarray(positions, dtype=float) - positions[0]
    segment = offset[-1]
    length_sq = segment @ segment
    if not np.isfinite(length_sq) or length_sq == 0:
        return False
    fraction = np.clip(offset @ segment / length_sq, 0., 1.)
    deviation = np.linalg.norm(offset - fraction[:, None] * segment, axis=1)
    return bool(np.all(deviation <= .015))
