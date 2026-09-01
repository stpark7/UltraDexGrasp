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

