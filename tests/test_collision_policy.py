import unittest

import numpy as np

import planner.collision_policy as collision_policy
from planner.collision_policy import densify_joint_paths


class FakeActivationValue:
    def __init__(self, value):
        self.value = float(value)

    def clone(self):
        return FakeActivationValue(self.value)

    def fill_(self, value):
        self.value = float(value)
        return self

    def copy_(self, other):
        self.value = other.value
        return self


class FakeTerm:
    def __init__(self, activation_distance):
        self.activation_distance = FakeActivationValue(activation_distance)


class FakeRollout:
    def __init__(self, activation_distance):
        self.primitive_collision_cost = FakeTerm(activation_distance)
        self.primitive_collision_constraint = FakeTerm(activation_distance)


class FakeMotionGen:
    def __init__(self, rollouts):
        self.rollouts = rollouts

    def get_all_rollout_instances(self):
        return self.rollouts

    def values(self):
        values = []
        for rollout in self.rollouts:
            values.extend([
                rollout.primitive_collision_cost.activation_distance.value,
                rollout.primitive_collision_constraint.activation_distance.value,
            ])
        return values


class DensifyJointPathsTest(unittest.TestCase):
    def test_subdivides_until_every_arm_or_hand_delta_is_bounded(self):
        arm = np.array([[0.0, 0.0], [0.05, 0.0]])
        hand = np.array([[0.0], [0.03]])

        dense_arm, dense_hand = densify_joint_paths(arm, hand, 0.02)

        dense = np.concatenate([dense_arm, dense_hand], axis=-1)
        self.assertLessEqual(np.abs(np.diff(dense, axis=0)).max(), 0.02 + 1e-12)
        np.testing.assert_allclose(dense_arm[[0, -1]], arm)
        np.testing.assert_allclose(dense_hand[[0, -1]], hand)

    def test_rejects_mismatched_lengths_and_nonpositive_step(self):
        with self.assertRaisesRegex(ValueError, "same number"):
            densify_joint_paths(np.zeros((2, 6)), np.zeros((3, 12)), 0.02)
        with self.assertRaisesRegex(ValueError, "positive"):
            densify_joint_paths(np.zeros((2, 6)), np.zeros((2, 12)), 0.0)


class ScopedCollisionActivationDistanceTest(unittest.TestCase):
    def test_sets_every_rollout_term_and_restores_after_success(self):
        motion_gen = FakeMotionGen([FakeRollout(0.01), FakeRollout(0.02)])

        with collision_policy.scoped_collision_activation_distance(motion_gen, 0.001):
            self.assertEqual(motion_gen.values(), [0.001, 0.001, 0.001, 0.001])

        self.assertEqual(motion_gen.values(), [0.01, 0.01, 0.02, 0.02])

    def test_restores_after_exception(self):
        motion_gen = FakeMotionGen([FakeRollout(0.01)])

        with self.assertRaisesRegex(RuntimeError, 'boom'):
            with collision_policy.scoped_collision_activation_distance(motion_gen, 0.001):
                raise RuntimeError('boom')

        self.assertEqual(motion_gen.values(), [0.01, 0.01])


if __name__ == '__main__':
    unittest.main()

