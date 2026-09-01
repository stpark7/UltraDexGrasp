"""Pure NumPy helpers for collision-sphere visualization."""

import numpy as np


def assemble_joint_frames(arm_q, hand_q, arm_names, hand_names, target_names):
    source = list(arm_names) + list(hand_names)
    if len(source) != len(set(source)) or set(source) != set(target_names):
        raise ValueError(
            f"joint name mismatch: source={source}, target={list(target_names)}"
        )
    q = np.concatenate([np.asarray(arm_q), np.asarray(hand_q)], axis=-1)
    return q[:, [source.index(name) for name in target_names]]


def validate_sphere_frames(spheres, expected_count=86):
    value = np.asarray(spheres)
    if value.ndim != 3 or value.shape[1:] != (expected_count, 4):
        raise ValueError(f"expected 86 spheres per frame, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("sphere data contains non-finite values")
    if np.any(value[..., 3] <= 0):
        raise ValueError("sphere radii must be positive")


def transform_sphere_centers(spheres, T_world_base, display_offset_xyz):
    value = np.asarray(spheres)
    transform = np.asarray(T_world_base)
    offset = np.asarray(display_offset_xyz)
    centers_h = np.concatenate(
        [value[..., :3], np.ones(value.shape[:-1] + (1,))], axis=-1
    )
    transformed_h = centers_h @ transform.T
    result = value.astype(np.result_type(value, transform, offset, float), copy=True)
    result[..., :3] = transformed_h[..., :3] + offset
    return result


def orbit_camera_poses(frame_count, center_xyz, radius, height):
    center = np.asarray(center_xyz, dtype=float)
    angles = np.linspace(0, 2 * np.pi, frame_count, endpoint=True)
    positions = np.column_stack(
        [
            center[0] + radius * np.cos(angles),
            center[1] + radius * np.sin(angles),
            np.full(frame_count, center[2] + height),
        ]
    )

    quaternions = np.empty((frame_count, 4), dtype=float)
    world_up = np.array([0.0, 0.0, 1.0])
    for index, position in enumerate(positions):
        forward = center - position
        forward /= np.linalg.norm(forward)
        left = np.cross(world_up, forward)
        if np.linalg.norm(left) == 0:
            left = np.cross(np.array([0.0, 1.0, 0.0]), forward)
        left /= np.linalg.norm(left)
        up = np.cross(forward, left)
        rotation = np.column_stack([forward, left, up])
        quaternions[index] = _rotation_to_quat_wxyz(rotation)

    return positions, quaternions


def _rotation_to_quat_wxyz(rotation):
    trace = np.trace(rotation)
    if trace > 0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quaternion = np.array(
            [
                0.25 * scale,
                (rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
            ]
        )
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        quaternion = np.array(
            [
                (rotation[2, 1] - rotation[1, 2]) / scale,
                0.25 * scale,
                (rotation[0, 1] + rotation[1, 0]) / scale,
                (rotation[0, 2] + rotation[2, 0]) / scale,
            ]
        )
    elif rotation[1, 1] > rotation[2, 2]:
        scale = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        quaternion = np.array(
            [
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[0, 1] + rotation[1, 0]) / scale,
                0.25 * scale,
                (rotation[1, 2] + rotation[2, 1]) / scale,
            ]
        )
    else:
        scale = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        quaternion = np.array(
            [
                (rotation[1, 0] - rotation[0, 1]) / scale,
                (rotation[0, 2] + rotation[2, 0]) / scale,
                (rotation[1, 2] + rotation[2, 1]) / scale,
                0.25 * scale,
            ]
        )
    return quaternion / np.linalg.norm(quaternion)
