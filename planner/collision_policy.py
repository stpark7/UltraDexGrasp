"""Small collision-policy helpers shared by the pick-and-place planner tests."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np


def densify_joint_paths(arm_q, hand_q, max_joint_step):
    """Linearly subdivide a paired arm/hand path for collision auditing only."""
    arm_q = np.asarray(arm_q, dtype=float)
    hand_q = np.asarray(hand_q, dtype=float)
    max_joint_step = float(max_joint_step)

    if max_joint_step <= 0.0:
        raise ValueError('max_joint_step must be positive')
    if arm_q.ndim != 2 or hand_q.ndim != 2:
        raise ValueError('arm_q and hand_q must be rank-2 arrays')
    if len(arm_q) != len(hand_q):
        raise ValueError('arm_q and hand_q must have the same number of waypoints')
    if len(arm_q) == 0:
        raise ValueError('joint paths must contain at least one waypoint')

    dense_arm = [arm_q[0].copy()]
    dense_hand = [hand_q[0].copy()]
    for i in range(1, len(arm_q)):
        joint_delta = np.concatenate(
            [arm_q[i] - arm_q[i - 1], hand_q[i] - hand_q[i - 1]])
        substeps = max(
            1,
            int(np.ceil(np.max(np.abs(joint_delta)) / max_joint_step)),
        )
        for step in range(1, substeps + 1):
            alpha = step / substeps
            dense_arm.append((1.0 - alpha) * arm_q[i - 1] + alpha * arm_q[i])
            dense_hand.append((1.0 - alpha) * hand_q[i - 1] + alpha * hand_q[i])

    return np.asarray(dense_arm), np.asarray(dense_hand)


def select_squeeze_scales(q0, q1, scales, self_collides):
    """Per candidate, the largest squeeze extrapolation s with a self-collision-free hand.

    squeeze q = q1 + s * (q1 - q0). ``scales`` is tried in the given (descending) order;
    ``self_collides(q_hand (M, 12)) -> bool (M,)`` is called once on every candidate x scale.
    A candidate whose every scale collides gets the last (smallest) scale — the squeeze
    audit downstream still rejects it. Returns (s (N,), q_squeeze (N, 12)).
    """
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    scales = np.asarray([float(s) for s in scales], dtype=float)
    if scales.ndim != 1 or len(scales) == 0:
        raise ValueError('scales must be a non-empty list')
    if np.any(scales < 0.0) or np.any(np.diff(scales) >= 0.0):
        raise ValueError('scales must be non-negative and strictly descending')
    if q0.shape != q1.shape or q0.ndim != 2:
        raise ValueError('q0 and q1 must be matching (N, dof) arrays')

    n, n_s = len(q1), len(scales)
    q_all = q1[:, None, :] + scales[None, :, None] * (q1 - q0)[:, None, :]
    collides = np.asarray(self_collides(q_all.reshape(n * n_s, -1)), dtype=bool).reshape(n, n_s)
    first_free = np.where(collides.all(axis=1), n_s - 1, np.argmax(~collides, axis=1))
    s = scales[first_free]
    return s, q1 + s[:, None] * (q1 - q0)


@contextmanager
def scoped_collision_activation_distance(motion_gen, distance):
    """Temporarily override all MotionGen world-collision activation margins."""
    saved = []
    term_names = (
        'primitive_collision_cost',
        'primitive_collision_constraint',
    )
    for rollout in motion_gen.get_all_rollout_instances():
        for term_name in term_names:
            term = getattr(rollout, term_name, None)
            if term is None:
                continue
            saved.append((term, term.activation_distance.clone()))
            term.activation_distance.fill_(distance)
    try:
        yield
    finally:
        for term, previous in saved:
            term.activation_distance.copy_(previous)

